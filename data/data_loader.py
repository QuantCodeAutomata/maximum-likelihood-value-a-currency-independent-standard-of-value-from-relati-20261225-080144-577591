"""Market data for the MLV experiments (Appendix C).

Equity bars come from the QuantX Dataloader, the security universe, unadjusted dollar
volumes and FX quotes from the Massive REST API, FX closes before the quote history from Yahoo Finance, and currency spot
turnover from the BIS triennial survey. All caches are written outside the repository.
"""

import datetime as dt
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars
import numpy as np
import pandas as pd
import requests
import yfinance
from dotenv import load_dotenv
from scipy.sparse import csr_matrix

from src import config

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
BIS_BULK_URL = "https://data.bis.org/static/bulk/WS_DER_OTC_TOV_csv_flat.zip"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent Dataloader requests
INVERTED_QUOTE_PAIRS = ("EUR",)  # served as C:EUR-USD (market convention) rather than C:USD-EUR
FX_THREADS = 32  # concurrent Massive quote requests
RETRY_STATUSES = {429, 500, 502, 503, 504}
CACHE_DIR = Path(tempfile.gettempdir()) / "mlv_data_cache"
NON_COMMON_SUFFIXES = {"V", "WD", "WI", "W", "WS", "U", "R"}  # when-issued, unit, warrant, right
NON_COMMON_NAME = re.compile(
    r"\bETF\b|\bETN\b|\bFUND\b|\bNOTES?\b|\bPFD\b|PREFERRED|\bWARRANTS?\b|\bWTS?\b|\bRIGHTS?\b"
    r"|\bUNITS?\b|DEPOSITARY SH|%|\bINDEX\b|\bDEBENTURES?\b|\bBONDS?\b|WHEN.ISSUED|\bSHARES BENEF",
    re.IGNORECASE,
)

_local = threading.local()


class DataloaderError(RuntimeError):
    """A failed data request or a load in which no ticker succeeded."""


def _keys() -> tuple[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return dataloader_key, massive_key


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def _massive_get(url: str, params: dict | None = None) -> dict:
    """GET a Massive REST endpoint with bounded retries of transient failures."""
    headers = {"Authorization": f"Bearer {_keys()[1]}"}
    for attempt in range(5):
        try:
            response = _session().get(url, params=params, headers=headers, timeout=60)
        except requests.ConnectionError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
            continue
        if response.status_code not in RETRY_STATUSES or attempt == 4:
            break
        time.sleep(float(response.headers.get("Retry-After") or 2**attempt))
    if response.status_code != 200:
        raise DataloaderError(f"Massive {url.split('?')[0]}: HTTP {response.status_code}")
    return response.json()


# --------------------------------------------------------------------------- calendar
def us_sessions(start: str, end: str) -> pd.DatetimeIndex:
    """US trading days between two dates, inclusive (exchange_calendars XNYS)."""
    calendar = exchange_calendars.get_calendar(config.CALENDAR, start=start, end=end)
    return pd.DatetimeIndex(calendar.sessions_in_range(start, end)).tz_localize(None)


# --------------------------------------------------------------------------- equities
def reference_snapshot(date: str, active: bool = True) -> list[dict]:
    """All Massive stock reference records listed (or delisted) as of ``date``."""
    path = CACHE_DIR / "reference" / f"{date}_{active}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"{MASSIVE_ROOT}/v3/reference/tickers"
    params = {"market": "stocks", "date": date, "limit": 1000, "active": str(active).lower()}
    records: list[dict] = []
    seen: set[str] = set()
    while url:
        if url in seen:
            raise DataloaderError("repeated next_url in reference pagination")
        seen.add(url)
        page = _massive_get(url, params)
        records += page.get("results", [])
        url, params = page.get("next_url"), None
    if not records:
        raise DataloaderError(f"empty reference snapshot at {date}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records))
    return records


def snapshot_dates(end: str = config.SAMPLE_END) -> list[str]:
    """Half-yearly reference dates from HISTORY_START, plus the sample end."""
    dates = pd.date_range(config.HISTORY_START, end, freq="6MS").strftime("%Y-%m-%d").tolist()
    return dates + [end]


def classify_candidates(snapshots: dict[str, list[dict]], delisted: list[dict]) -> pd.DataFrame:
    """Common stocks and depositary receipts seen in any snapshot.

    A security is one (ticker, issuer) pair. It is kept when the provider types it CS or
    ADRC in any record; records without a type are kept when they carry a CIK and the name
    does not denote a fund, note, preferred share, warrant, right or unit.

    Returns:
        One row per security with columns ticker, issuer, name, first_seen, last_seen.
    """
    found: dict[tuple[str, str], dict] = {}
    for date, records in sorted(snapshots.items()):
        for record in records:
            ticker, cik = record["ticker"], record.get("cik")
            suffix = ticker.rpartition(".")[2] if "." in ticker else ""
            if ticker != ticker.upper() or suffix in NON_COMMON_SUFFIXES:
                continue  # when-issued and ex-distribution lines
            key = (ticker, cik or "")
            entry = found.setdefault(key, {"types": set(), "first_seen": date, "name": ""})
            entry["types"].add(record.get("type"))
            entry["last_seen"] = date
            entry["name"] = record.get("name") or entry["name"]
    for record in delisted:
        key = (record["ticker"], record.get("cik") or "")
        if key in found and record.get("type"):
            found[key]["types"].add(record["type"])
    rows = []
    for (ticker, cik), entry in found.items():
        types = entry["types"] - {None}
        if types:
            if not types & set(config.EQUITY_TYPES):
                continue
        elif not cik or NON_COMMON_NAME.search(entry["name"]):
            continue
        rows.append(
            {
                "ticker": ticker,
                "issuer": cik or f"ticker:{ticker}",
                "name": entry["name"],
                "first_seen": entry["first_seen"],
                "last_seen": entry["last_seen"],
            }
        )
    if not rows:
        raise DataloaderError("no equity candidates in the reference snapshots")
    return pd.DataFrame(rows).sort_values(["ticker", "issuer"], ignore_index=True)


def equity_candidates(end: str = config.SAMPLE_END) -> pd.DataFrame:
    """Point-in-time equity candidates, including names delisted since."""
    dates = snapshot_dates(end)
    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(reference_snapshot, dates))
    return classify_candidates(dict(zip(dates, records)), reference_snapshot(end, active=False))


# --------------------------------------------------------------------------- turnover
def grouped_dollar_volume(date: pd.Timestamp) -> pd.Series:
    """Unadjusted close x volume of every US stock on one session (Massive grouped daily bars)."""
    answer = _massive_get(
        f"{MASSIVE_ROOT}/v2/aggs/grouped/locale/us/market/stocks/{date.date()}",
        {"adjusted": "false"},
    )
    results = answer.get("results") or []
    if not results:
        raise DataloaderError(f"no grouped daily bars on {date.date()}")
    return pd.Series(
        [bar["c"] * bar["v"] for bar in results], index=[bar["T"] for bar in results], dtype=float
    )


def listing_intervals(candidates: pd.DataFrame, snapshots: list[str]) -> pd.DataFrame:
    """Dates between which each candidate's ticker refers to it.

    A record seen from snapshot f to snapshot l covers the dates after the snapshot before f
    and before the snapshot after l; where two records of one ticker overlap, the dates are
    divided halfway between them.
    """
    dates = pd.DatetimeIndex(snapshots)
    first = pd.to_datetime(candidates["first_seen"])
    last = pd.to_datetime(candidates["last_seen"])
    start = dates[np.maximum(dates.searchsorted(first) - 1, 0)]
    end = dates[np.minimum(dates.searchsorted(last) + 1, len(dates) - 1)]
    table = pd.DataFrame(
        {"ticker": candidates["ticker"], "first": first, "last": last, "start": start, "end": end},
        index=candidates.index,
    ).sort_values(["ticker", "first", "last"])
    same = table["ticker"].eq(table["ticker"].shift(-1))
    middle = table["last"] + (table["first"].shift(-1) - table["last"]) / 2
    overlap = same & (table["end"] > middle)
    table.loc[overlap, "end"] = middle[overlap]
    previous = middle.shift(1).where(same.shift(1, fill_value=False))
    later = previous.notna() & (table["start"] <= previous)
    table.loc[later, "start"] = previous[later] + pd.Timedelta(days=1)
    return table.loc[candidates.index, ["start", "end"]]


def candidate_turnover(candidates: pd.DataFrame, sessions: pd.DatetimeIndex) -> np.ndarray:
    """(T, C) unadjusted dollar volume of each candidate, zero outside its listing interval."""
    key = hashlib.sha256(
        pd.util.hash_pandas_object(candidates).to_numpy().tobytes()
        + f"{sessions[0].date()}{sessions[-1].date()}".encode()
    ).hexdigest()[:16]
    path = CACHE_DIR / f"turnover_{key}.npz"
    if path.exists():
        return np.load(path)["turnover"]
    tickers = pd.Index(sorted(set(candidates["ticker"])))
    by_ticker = np.zeros((len(sessions), len(tickers)), dtype=np.float32)
    with ThreadPoolExecutor(FX_THREADS) as pool:
        for row, volume in enumerate(pool.map(grouped_dollar_volume, sessions)):
            volume = volume[~volume.index.duplicated()]
            by_ticker[row] = volume.reindex(tickers).fillna(0.0).to_numpy(np.float32)
    turnover = by_ticker[:, tickers.get_indexer(candidates["ticker"])]
    del by_ticker
    intervals = listing_intervals(candidates, snapshot_dates(str(sessions[-1].date())))
    for column, (start, end) in enumerate(intervals.itertuples(index=False)):
        turnover[: sessions.searchsorted(start), column] = 0.0
        turnover[sessions.searchsorted(end, side="right") :, column] = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, turnover=turnover)
    return turnover


def screen_candidates(
    candidates: pd.DataFrame, sessions: pd.DatetimeIndex, turnover: np.ndarray, size: int
) -> np.ndarray:
    """Candidates whose issuer is ever among the ``size`` largest by 30-day average turnover.

    At every month-end from the start of the sample, issuers that trade on the day and have
    the required history are ranked by the turnover of their most traded listing.

    Returns:
        Boolean mask over the candidates, including every listing of a selected issuer.
    """
    issuers, names = pd.factorize(candidates["issuer"])
    membership = csr_matrix(
        (np.ones(len(issuers), np.float32), (np.arange(len(issuers)), issuers)),
        shape=(len(issuers), len(names)),
    )
    history = np.zeros((len(sessions), len(names)), dtype=np.int32)
    for first in range(0, len(sessions), 500):
        observed = csr_matrix((turnover[first : first + 500] > 0).astype(np.float32))
        history[first : first + 500] = (observed @ membership).toarray() > 0
    np.cumsum(history, axis=0, out=history)

    month = sessions.to_period("M")
    ends = np.flatnonzero(np.append(month[1:] != month[:-1], True))
    ends = ends[sessions[ends] >= pd.Timestamp(config.BASE_DATE)]
    selected = np.zeros(len(names), dtype=bool)
    for row in ends:
        average = turnover[max(row - config.ADV_WINDOW + 1, 0) : row + 1].mean(axis=0)
        table = pd.DataFrame({"issuer": issuers, "adv": average})
        table = table[(turnover[row] > 0) & (history[row, issuers] >= config.MIN_HISTORY)]
        best = table.groupby("issuer")["adv"].max()
        selected[best.nlargest(size).index] = True
    return selected[issuers]


def turnover_adv(dollar_volume: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Average dollar volume over the last 30 sessions, within the security's trading life."""
    average = pd.Series(dollar_volume).rolling(config.ADV_WINDOW, min_periods=1).mean()
    observed = np.isfinite(returns)
    adv = np.zeros(len(returns), dtype=np.float32)
    if observed.any():
        first = max(int(observed.argmax()) - 1, 0)
        last = len(observed) - 1 - int(observed[::-1].argmax())
        adv[first : last + 1] = average.to_numpy()[first : last + 1]
    return adv


# --------------------------------------------------------------------------- bars
def _dataloader_request(method: str, route: str, body: dict | None = None) -> dict:
    dataloader_key, massive_key = _keys()
    headers = {"Authorization": f"Bearer {dataloader_key}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = massive_key
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        try:
            response = requests.request(
                method, API_ROOT + route, json=body, headers=headers, timeout=900
            )
        except requests.exceptions.SSLError as error:
            raise DataloaderError(
                f"{route}: TLS certificate verification of the Dataloader host failed"
            ) from error
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, label: str) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _dataloader_request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": label,
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    artifact = export["result"]["artifact_id"]
    link = _dataloader_request("GET", f"/artifacts/{artifact}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Wide answer columns to rows of date, ticker, close, volume."""
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    dates = stamps.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in ("close", "volume"):
            for name in (f"{ticker}_{field}", f"{alias}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "date", dates)
        frames.append(bars.dropna(subset=["close"]))  # an absent bar is not a zero bar
    return pd.concat(frames, ignore_index=True)


def _cache_paths(ticker: str, start: str, end: str, identity_date: str) -> tuple[Path, Path]:
    key = hashlib.sha256(f"{ticker}|{start}|{end}|{identity_date}".encode()).hexdigest()[:20]
    return CACHE_DIR / "bars" / f"{key}.csv.gz", CACHE_DIR / "bars" / f"{key}.json"


def _fetch_batch(
    tickers: list[str], start: str, end: str, identity_date: str
) -> tuple[pd.DataFrame, list[dict]]:
    """One ``fetch-ohlcvs`` request; a batch that fails as a whole is retried per ticker."""
    request = {
        "tickers": tickers,
        "timeframe": "1d",
        "start_date": start,
        "end_date": end,
        "source": "massive",
        "adjust_dividends": True,
        "identity_date": identity_date,
        "yahoo_backstop": True,
    }
    empty = pd.DataFrame(columns=["date", "ticker", "close", "volume"])
    try:
        answer = _dataloader_request("POST", "/fetch-ohlcvs", request)
    except DataloaderError as error:
        # HTTP 404/502 is returned when no ticker of the request has bars.
        if not re.search(r"HTTP (404|502)", str(error)):
            raise
        if len(tickers) == 1:
            return empty, [{"ticker": tickers[0], "error": {"message": str(error)}}]
        parts = [_fetch_batch([t], start, end, identity_date) for t in tickers]
        frames = [bars for bars, _ in parts if not bars.empty]
        bars = pd.concat(frames, ignore_index=True) if frames else empty
        return bars, [detail for _, details in parts for detail in details]
    details = answer["result"].get("ticker_details") or []
    if all(detail.get("error") for detail in details):
        return empty, details
    label = hashlib.sha256(json.dumps(request).encode()).hexdigest()[:20]
    return _tidy(_bars_of(answer, request, f"b{label}"), details), details


def load_ohlcv_batch(
    tickers: list[str], start: str, end: str, identity_date: str
) -> tuple[pd.DataFrame, list[dict]]:
    """Daily dividend-adjusted bars, cached per ticker outside the repository.

    Returns:
        Rows of date, ticker, close, volume and one ``ticker_details`` entry per ticker.
        Tickers that fail contribute no rows and carry an ``error`` entry.
    """
    paths = {t: _cache_paths(t, start, end, identity_date) for t in sorted(set(tickers))}
    missing = [t for t, (bars_path, meta_path) in paths.items()
               if not (bars_path.exists() and meta_path.exists())]
    if missing:
        fetched, details = _fetch_batch(missing, start, end, identity_date)
        by_ticker = {detail["ticker"]: detail for detail in details}
        if set(missing) - set(by_ticker):
            raise DataloaderError(f"no ticker_details for {sorted(set(missing) - set(by_ticker))}")
        for ticker in missing:
            bars_path, meta_path = paths[ticker]
            bars_path.parent.mkdir(parents=True, exist_ok=True)
            fetched[fetched["ticker"] == ticker].to_csv(bars_path, index=False)
            meta_path.write_text(json.dumps(by_ticker[ticker], default=str))
    frames = [pd.read_csv(bars_path, parse_dates=["date"], dtype={"ticker": str},
                          keep_default_na=False, na_values=[""])
              for bars_path, _ in paths.values()]
    frames = [frame for frame in frames if not frame.empty]
    bars = (pd.concat(frames, ignore_index=True) if frames
            else pd.DataFrame(columns=["date", "ticker", "close", "volume"]))
    return bars, [json.loads(meta_path.read_text()) for _, meta_path in paths.values()]


def load_equities(
    candidates: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    turnover: np.ndarray,
    progress: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict]:
    """Log returns and 30-day average dollar turnover of every candidate on ``sessions``.

    ``turnover`` is the (T, C) dollar volume of the candidates in their table order.

    Returns are zero on sessions without a bar inside a security's trading life and NaN
    outside it. Securities that share a Dataloader identity are loaded once.

    Returns:
        returns (T, M), adv (T, M), asset table and load notes.
    """
    start, end = str(sessions[0].date()), str(sessions[-1].date())
    groups = candidates.groupby("last_seen")["ticker"].apply(lambda s: sorted(set(s)))
    jobs = [
        (tickers[i : i + BATCH_SIZE], identity)
        for identity, tickers in groups.items()
        for i in range(0, len(tickers), BATCH_SIZE)
    ]
    lookup = candidates.set_index(["ticker", "last_seen"])["issuer"].to_dict()
    position = {
        key: column
        for column, key in enumerate(zip(candidates["ticker"], candidates["last_seen"]))
    }
    returns, volumes, assets = [], [], []
    notes = {"failed": {}, "non_massive_source": {}, "warnings": 0, "duplicate_identity": 0}
    identities: dict[str, int] = {}
    started = time.time()

    def load(job: tuple[list[str], str]):
        return job, load_ohlcv_batch(job[0], start, end, job[1])

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        for done, ((_, identity_date), (bars, details)) in enumerate(pool.map(load, jobs), 1):
            by_ticker = dict(tuple(bars.groupby("ticker")))
            for detail in details:
                ticker = detail["ticker"]
                label = f"{ticker}@{identity_date}"
                if detail.get("error") or ticker not in by_ticker:
                    notes["failed"][label] = (detail.get("error") or {}).get("message", "no bars")
                    continue
                identity = str(detail.get("security_id") or label)
                dollars = turnover[:, position[(ticker, identity_date)]]
                if identity in identities:
                    # Another ticker of the same security: add the dates it traded under.
                    notes["duplicate_identity"] += 1
                    column = identities[identity]
                    volumes[column] = np.where(volumes[column] > 0, volumes[column], dollars)
                    continue
                identities[identity] = len(returns)
                if detail.get("data_source") not in (None, "massive"):
                    notes["non_massive_source"][label] = detail["data_source"]
                notes["warnings"] += bool(detail.get("warnings"))
                returns.append(daily_series(by_ticker[ticker], sessions))
                volumes.append(dollars.copy())
                assets.append(
                    {"asset": label, "kind": "equity", "issuer": lookup[(ticker, identity_date)]}
                )
            if progress and (done % 25 == 0 or done == len(jobs)):
                elapsed = time.time() - started
                print(f"  batch {done}/{len(jobs)} after {elapsed:.0f}s", flush=True)
    if not assets:
        raise DataloaderError("no equity loaded")
    adv = [turnover_adv(volume, column) for volume, column in zip(volumes, returns)]
    return np.column_stack(returns), np.column_stack(adv), pd.DataFrame(assets), notes


def daily_series(bars: pd.DataFrame, sessions: pd.DatetimeIndex) -> np.ndarray:
    """One security's log returns on ``sessions``: zero without a bar, NaN outside its life."""
    bars = bars.drop_duplicates("date", keep="last").set_index("date").sort_index()
    close = bars["close"].where(bars["close"] > 0).reindex(sessions)
    observed = close.notna().to_numpy()
    returns = np.full(len(sessions), np.nan, dtype=np.float32)
    if observed.any():
        first = int(observed.argmax())
        last = len(observed) - 1 - int(observed[::-1].argmax())
        log_close = np.log(close.ffill())
        returns[first + 1 : last + 1] = log_close.diff().iloc[first + 1 : last + 1]
    return returns


# --------------------------------------------------------------------------- currencies
def quote_mid(currency: str, date: dt.date) -> float | None:
    """Units of currency per USD from the last quote at or before the London 4 pm fix (Massive)."""
    fix = dt.datetime.combine(
        date, dt.time(config.FX_FIX_HOUR), tzinfo=ZoneInfo(config.FX_FIX_TIMEZONE)
    )
    earliest = fix - dt.timedelta(hours=config.FX_QUOTE_LOOKBACK_HOURS)
    inverted = currency in INVERTED_QUOTE_PAIRS
    pair = f"C:{currency}-USD" if inverted else f"C:USD-{currency}"
    answer = _massive_get(
        f"{MASSIVE_ROOT}/v3/quotes/{pair}",
        {
            "timestamp.lte": int(fix.timestamp()) * 10**9,
            "timestamp.gte": int(earliest.timestamp()) * 10**9,
            "order": "desc",
            "sort": "timestamp",
            "limit": 1,
        },
    )
    results = answer.get("results") or []
    if not results:
        return None
    bid, ask = results[0].get("bid_price"), results[0].get("ask_price")
    if not bid or not ask or bid <= 0 or ask <= 0:
        return None
    mid = (bid + ask) / 2.0
    return 1.0 / mid if inverted else mid


def quote_window_mid(currency: str, date: dt.date, half_width: int) -> float:
    """Median mid, in units of currency per USD, of all quotes around the London 4 pm fix.

    Args:
        currency: ISO code quoted against the USD.
        date: day of the fix.
        half_width: seconds taken on each side of the fix.
    """
    fix = dt.datetime.combine(
        date, dt.time(config.FX_FIX_HOUR), tzinfo=ZoneInfo(config.FX_FIX_TIMEZONE)
    )
    inverted = currency in INVERTED_QUOTE_PAIRS
    url = f"{MASSIVE_ROOT}/v3/quotes/{'C:' + currency + '-USD' if inverted else 'C:USD-' + currency}"
    params: dict | None = {
        "timestamp.gte": (int(fix.timestamp()) - half_width) * 10**9,
        "timestamp.lte": (int(fix.timestamp()) + half_width) * 10**9,
        "order": "asc",
        "sort": "timestamp",
        "limit": 50000,
    }
    mids: list[float] = []
    seen: set[str] = set()
    while url and url not in seen:
        seen.add(url)
        answer = _massive_get(url, params)
        mids += [
            (row["bid_price"] + row["ask_price"]) / 2
            for row in answer.get("results") or []
            if row.get("bid_price", 0) > 0 and row.get("ask_price", 0) > 0
        ]
        url, params = answer.get("next_url"), None
    if not mids:
        raise DataloaderError(f"{currency}: no quotes around the fix of {date}")
    median = float(np.median(mids))
    return 1.0 / median if inverted else median


def quote_fixes(currencies: list[str], sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Units of currency per USD at the fix on each session from FX_QUOTE_START (cached)."""
    dates = sessions[sessions >= config.FX_QUOTE_START]
    columns = {}
    with ThreadPoolExecutor(FX_THREADS) as pool:
        for currency in currencies:
            prefix = f"{currency}inv" if currency in INVERTED_QUOTE_PAIRS else currency
            name = f"{prefix}_{dates[0].date()}_{dates[-1].date()}.csv"
            path = CACHE_DIR / "fx" / name
            if path.exists():
                columns[currency] = pd.read_csv(path, index_col=0, parse_dates=True)[currency]
                continue
            mids = list(pool.map(lambda d: quote_mid(currency, d.date()), dates))
            series = pd.Series(mids, index=dates, name=currency, dtype=float)
            path.parent.mkdir(parents=True, exist_ok=True)
            series.to_frame().to_csv(path)
            columns[currency] = series
    return pd.DataFrame(columns)


def yahoo_closes(currencies: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily units of currency per USD from Yahoo Finance (``XXX=X``)."""
    path = CACHE_DIR / "fx" / f"yahoo_{start}_{end}_{len(currencies)}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)[currencies]
    table = yfinance.download(
        [f"{c}=X" for c in currencies], start=start,
        end=str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()),
        progress=False, auto_adjust=False, threads=False,
    )
    closes = table["Close"]
    closes.columns = [name[:3] for name in closes.columns]
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None)
    missing = [c for c in currencies if c not in closes or closes[c].notna().sum() == 0]
    if missing:
        raise DataloaderError(f"Yahoo returned no FX data for {missing}")
    path.parent.mkdir(parents=True, exist_ok=True)
    closes.to_csv(path)
    return closes[currencies]


def quote_switch_date(quotes: pd.Series, window: int = 60, share: float = 0.95) -> pd.Timestamp:
    """First session from which at least ``share`` of the next ``window`` sessions have quotes."""
    available = quotes.notna().astype(float)
    ahead = available[::-1].rolling(window, min_periods=window).mean()[::-1]
    good = ahead[(ahead >= share) & quotes.notna()]
    if good.empty:
        raise DataloaderError(f"no usable quote history for {quotes.name}")
    return good.index[0]


def splice_returns(
    closes: pd.DataFrame, quotes: pd.DataFrame, sessions: pd.DatetimeIndex
) -> tuple[pd.DataFrame, dict[str, str]]:
    """USD log changes of each currency, from the quote fixes once they are available.

    Both inputs are units of currency per USD, so the change of the currency's USD value is
    minus the change of the rate. Changes up to the first quoted session come from the daily
    closes. Afterwards a session without a fix has a zero change and the next fix carries the
    accumulated change, so that no change mixes two sources.
    """
    returns, switches = {}, {}
    for currency in closes.columns:
        history = closes[currency].reindex(closes.index.union(sessions)).ffill().reindex(sessions)
        series = -np.log(history).diff()
        switch = quote_switch_date(quotes[currency])
        fixes = quotes[currency].reindex(sessions)
        changes = -np.log(fixes.where(sessions >= switch).ffill()).diff()
        returns[currency] = series.where(sessions <= switch, changes)
        switches[currency] = str(switch.date())
    return pd.DataFrame(returns, index=sessions), switches


def load_currency_returns(
    currencies: list[str], start: str = config.HISTORY_START, end: str = config.SAMPLE_END
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Daily USD log changes of currencies on US sessions and each one's quote start date."""
    sessions = us_sessions(start, end)
    currencies = [c for c in currencies if c != "USD"]
    quotes = quote_fixes(currencies, sessions)
    first = str((sessions[0] - pd.Timedelta(days=10)).date())
    closes = yahoo_closes(currencies, first, end)
    return splice_returns(closes, quotes, sessions)


def load_bis_turnover() -> pd.DataFrame:
    """Average daily spot turnover in USD by currency and survey year (BIS, net-net basis)."""
    path = CACHE_DIR / "bis_spot_turnover.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0).rename(columns=int)
    response = requests.get(BIS_BULK_URL, timeout=600)
    response.raise_for_status()
    wanted = {
        "DER_INSTR": "B", "DER_RISK": "B", "DER_REP_CTY": "5J", "DER_SECTOR_CPY": "A",
        "DER_CPC": "5J", "DER_CURR_LEG2": "TO1", "DER_ISSUE_MAT": "A", "DER_EX_METHOD": "3",
        "DER_BASIS": "C",
    }
    columns = list(wanted) + ["DER_CURR_LEG1", "TIME_PERIOD", "OBS_VALUE", "UNIT_MULT"]
    selected = []
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        with archive.open(archive.namelist()[0]) as handle:
            reader = pd.read_csv(
                handle, chunksize=200_000, dtype=str,
                usecols=lambda name: name.split(":")[0] in columns,
            )
            for chunk in reader:
                chunk.columns = [name.split(":")[0] for name in chunk.columns]
                keep = np.ones(len(chunk), dtype=bool)
                for column, code in wanted.items():
                    keep &= chunk[column].str.split(":").str[0].eq(code).to_numpy()
                selected.append(chunk[keep])
    data = pd.concat(selected)
    if data.empty:
        raise DataloaderError("BIS bulk file returned no spot turnover rows")
    multiplier = data["UNIT_MULT"].str.split(":").str[0].astype(int)
    data = data.assign(
        currency=data["DER_CURR_LEG1"].str.split(":").str[0],
        year=data["TIME_PERIOD"].str[:4].astype(int),
        usd=pd.to_numeric(data["OBS_VALUE"]) * 10.0**multiplier,
    )
    table = data.pivot_table(index="currency", columns="year", values="usd")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)
    return table


# --------------------------------------------------------------------------- panel
def load_panel(progress: bool = False, size: int | None = None):
    """The daily panel of all candidate assets and the load notes (Appendix C).

    Args:
        progress: print download progress.
        size: restrict the equity download to issuers that are among the ``size`` largest by
            turnover at some month-end; ``None`` downloads every candidate.

    Returns:
        (src.universe.Panel, notes).
    """
    from src.universe import Panel

    sessions = us_sessions(config.HISTORY_START, config.SAMPLE_END)
    candidates = equity_candidates(config.SAMPLE_END)
    if progress:
        print(f"equity candidates: {len(candidates)}", flush=True)
    turnover = candidate_turnover(candidates, sessions)
    requested = len(candidates)
    if size is not None:
        selected = screen_candidates(candidates, sessions, turnover, size)
        candidates = candidates[selected].reset_index(drop=True)
        turnover = turnover[:, selected]
        if progress:
            print(f"candidates after the turnover screen: {len(candidates)}", flush=True)
    returns, adv, assets, notes = load_equities(candidates, sessions, turnover, progress)
    codes = [c for c in config.CURRENCIES if c not in config.CURRENCY_GROUPS]
    fx, switches = load_currency_returns(codes)
    fx.insert(codes.index("USD"), "USD", 0.0)
    fx_returns = fx[codes].to_numpy(np.float32)
    currency_assets = pd.DataFrame({"asset": codes, "kind": "currency", "issuer": codes})
    notes["fx_quote_start"] = switches
    notes["equity_candidates"] = requested
    notes["equities_requested"] = len(candidates)
    notes["equities_loaded"] = len(assets)
    panel = Panel(
        dates=sessions,
        returns=np.column_stack([returns, fx_returns]),
        adv=np.column_stack([adv, np.zeros_like(fx_returns)]),
        assets=pd.concat([assets, currency_assets], ignore_index=True),
        currency_turnover=load_bis_turnover(),
    )
    return panel, notes
