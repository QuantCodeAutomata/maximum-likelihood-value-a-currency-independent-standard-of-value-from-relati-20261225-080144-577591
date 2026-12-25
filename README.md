# Maximum-Likelihood Value

Replication of Tomonori Kanno, "Maximum-Likelihood Value: A Currency-Independent Standard of Value
from Relative Market Prices", arXiv:2612.40219v1 [q-fin.ST], 2026.

The paper estimates the change in value of a quotation currency from the relative price changes of
many assets, in three nested steps (Section 4): a geometric normalization over the universe (NV),
inverse-variance weights from the diagonal of Tyler's shape matrix (IVNV), and minimum-variance
weights from the full Tyler shape (MLV).

## What is implemented

| Command | Content | Data |
|---|---|---|
| `python -m exp.exp1` | NV, IVNV and MLV indices, Figure 2, Table 1 | equities and FX |
| `python -m exp.exp2` | Quotation-currency invariance (Proposition 2) | synthetic and FX |
| `python -m exp.exp3` | Kendall's tau-b in five units (Appendix D) | equities and FX |
| `python -m exp.exp4` | Simulated Student-t market (Appendix E, Figure 4) | synthetic |
| `python -m exp.exp5` | Closed forms, Figure 1, overlap identity (Propositions 1 and 4) | synthetic |

Numbers, comparison with the paper, deviations and missing results are in
[`results/RESULTS.md`](results/RESULTS.md). The equity-based results of `exp1` and `exp3` are not
included there, because the equity data could not be downloaded. The equity bar download has not been run
against the live service.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

`exp4` and `exp5` need no keys. The other commands read market data from the QuantX Dataloader and
Massive, FX closes before October 2009 from Yahoo Finance, and currency turnover from the BIS
triennial survey. Downloads are cached in the system's temporary directory.

## Running

```bash
python -m pytest                          # all tests
python -m pytest -m "not market_data"     # without market data
python -m exp.exp2
python -m exp.exp4
python -m exp.exp5
python -m exp.exp1 --currencies-only      # exchange-rate results of Table 1
python -m exp.exp3 --currencies-only      # USD and JPY currency medians of Appendix D
python -m exp.exp1                        # indices on the equity and FX panel
python -m exp.exp3                        # five units, stocks and currencies
```

`./reproduce.sh` runs the tests and every experiment.

The equity universe of `exp1` and `exp3` keeps the 2400 representative issuers with the highest
30-day average turnover, inside the paper's range of 2154 to 2653 assets. With `--full` every
eligible issuer stays in the universe. The equity download is long: about 5 hours is estimated for
it.

## Layout

```
src/     Tyler estimator, universe selection, rolling estimation, evaluation; parameters in config.py
data/    data_loader.py (market data), generate_synthetic.py (simulations)
exp/     one script per experiment
tests/   pytest
results/ summary tables, static figures, RESULTS.md
```
