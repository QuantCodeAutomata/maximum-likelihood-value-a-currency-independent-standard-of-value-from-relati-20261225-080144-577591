"""Experiment parameters. Sections and equations refer to Kanno (2026), arXiv:2612.40219."""

# --- Shared: estimator (Section 4, Eq. 16) -----------------------------------
BLAS_THREADS = 1  # threads per BLAS pool during rolling estimation (runtime only)
TYLER_TOL = 1e-10  # relative Frobenius change stopping the fixed point; not specified in the paper
TYLER_MAX_ITER = 1000  # fixed-point iteration cap; not specified in the paper
TYLER_ZERO_TOL = 1e-10  # observation norm, relative to the largest, treated as zero; not specified in the paper
RESULTS_DIR = "results"  # output directory, relative to the repository root
ANNUALIZATION_DAYS = 252  # trading days per year (Appendix D)

# --- exp1: NV, IVNV and MLV indices (Sections 4-5, Appendix C) ----------------
SAMPLE_START = "2008-08-01"  # first published return date (Appendix C)
SAMPLE_END = "2026-11-20"  # last date of the sample (Appendix C)
BASE_DATE = "2008-07-31"  # date at which index levels equal BASE_LEVEL (Figure 2)
BASE_LEVEL = 100.0  # index level on BASE_DATE (Figure 2)
HISTORY_START = "2004-12-01"  # first price date: 900 sessions before SAMPLE_START plus margin
CALENDAR = "XNYS"  # US trading days (Appendix C)
L1 = 900  # sessions in the IVNV window I_1 (Appendix C)
L2 = 300  # sessions in the MLV window I_2 (Appendix C)
K = 300  # assets in the IVNV stage, set B (Appendix C)
N = 100  # assets in the MLV stage, set A (Appendix C)
MIN_HISTORY = 900  # sessions of history required for eligibility (Appendix C)
UPDATE_INTERVAL = 21  # sessions between scheduled weight updates (Appendix C)
ADV_WINDOW = 30  # sessions in the average dollar turnover (Appendix C)
CURRENCIES = (  # individually reported BIS spot-turnover series (Appendix C, footnote 15)
    "AUD", "BRL", "CAD", "CHF", "CNY", "DKK", "EUR", "GBP", "HKD", "HUF", "INR", "JPY",
    "KRW", "MXN", "NOK", "NZD", "PLN", "RUB", "SEK", "SGD", "TRY", "TWD", "USD", "ZAR",
)
CURRENCY_GROUPS = {"DKK": "EUR", "HKD": "USD"}  # represented currency -> representative (Appendix C)
CURRENCY_EXCLUSIONS = {"RUB": "2022-03-01"}  # excluded from this date (footnote 15)
BIS_TURNOVER_SHARE = 0.5  # share of daily spot turnover used as currency liquidity (Appendix C)
BIS_RELEASE_DATES = {  # publication date of each triennial survey's turnover results (BIS)
    2007: "2007-09-25", 2010: "2010-09-01", 2013: "2013-09-05", 2016: "2016-09-01",
    2019: "2019-09-16", 2022: "2022-10-27", 2025: "2025-09-30",
}
FX_FIX_TIMEZONE = "Europe/London"  # time zone of the FX fixing (Appendix C)
FX_FIX_HOUR = 16  # London 4 pm fixing (Appendix C)
FX_QUOTE_START = "2009-10-01"  # first date served by the quote feed; earlier rates are daily closes
FX_QUOTE_LOOKBACK_HOURS = 16  # oldest quote accepted before the fix; not specified in the paper
FX_SENSITIVITY_HALF_WIDTHS = {"median_30s": 30, "median_5min": 150}  # seconds each side of the fix; not specified in the paper
EVENT_WINDOWS = {  # calendar windows of Table 1
    "Sep 2008-Mar 2009": ("2008-09-01", "2009-03-31"),
    "Mar 2020": ("2020-03-01", "2020-03-31"),
    "2022": ("2022-01-01", "2022-12-31"),
    "Jul-Aug 2024": ("2024-07-01", "2024-08-31"),
}
TABLE1_PAPER = {  # Table 1: (JPY per USD, USD in MLV, JPY in MLV), log changes x 100
    "Sep 2008-Mar 2009": (-9.42, 47.60, 57.02),
    "Mar 2020": (0.08, 10.13, 10.04),
    "2022": (13.61, 18.06, 4.45),
    "Jul-Aug 2024": (-9.96, -3.38, 6.58),
}
FIGURE2_CURRENCIES = ("CHF", "JPY", "USD")  # currencies plotted in Figure 2B
EQUITY_TYPES = ("CS", "ADRC")  # common stocks and depositary receipts of the equity universe
EQUITY_UNIVERSE_SIZE_PAPER = (2154, 2653)  # range of |U| (Appendix C)
EQUITY_UNIVERSE_SIZE_RUN = 2400  # representative equities kept in U, by turnover; inside that range

# --- exp2: quotation-currency invariance (Proposition 2) ----------------------
EXP2_M = 2400  # synthetic universe size |U|, inside the range of Appendix C
EXP2_DAYS = 960  # synthetic sessions, allowing EXP2_DATES evaluation dates after L1
EXP2_DATES = 12  # evaluation dates t; not specified in the paper
EXP2_DATE_STEP = 5  # sessions between evaluation dates; not specified in the paper
EXP2_QUOTE_CURRENCIES = ("JPY", "CHF")  # alternative quotation currencies, besides a synthetic one
EXP2_SYNTHETIC_QUOTE_STD = 0.01  # daily log-change s.d. of the synthetic quotation asset
EXP2_TOLERANCE = 1e-8  # maximum absolute deviation accepted as equality; not specified in the paper
EXP2_SEED = 2  # random seed; not specified in the paper
EXP2_FX_K = 15  # intermediate set size of the currency panel; not specified in the paper
EXP2_FX_N = 8  # final set size of the currency panel; not specified in the paper

# --- exp3: dependence on the unit of quotation (Appendix D) -------------------
EXP3_CURRENCIES = ("EUR", "GBP", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK")  # Appendix D
EXP3_SPLIT_SEED = 3  # seed of the random split of issuers into halves; the paper does not specify the split
EXP3_TOP_STOCKS = 100  # stocks by 30-day average dollar turnover at each month-end (Appendix D)
EXP3_WINDOW = 252  # trailing sessions per window (Figure 3)
EXP3_FIRST_MONTH = "2009-07"  # first monthly window (Figure 3)
EXP3_UNITS = ("USD", "JPY", "NV", "IVNV", "MLV")  # units of quotation (Appendix D)
EXP3_PAPER_STOCKS = {"USD": 0.129, "JPY": 0.210, "NV": 0.002, "IVNV": -0.013, "MLV": -0.010}
EXP3_PAPER_CURRENCIES = {"USD": 0.423, "JPY": 0.504, "NV": 0.483, "IVNV": 0.423, "MLV": 0.422}
EXP3_PAPER_WINDOWS = 209  # number of monthly windows (Appendix D)
EXP3_PAPER_CURRENCY_BELOW_BOTH = 113  # windows with MLV below USD and JPY medians (Appendix D)
EXP3_PAPER_CURRENCY_ABOVE_BOTH = 49  # windows with MLV above USD and JPY medians (Appendix D)
EXP3_PAPER_SPLIT_MEDIAN = -0.003  # pooled median of the issuer-split check (Appendix D)

# --- exp4: simulated Student-t market (Appendix E) ----------------------------
EXP4_FINAL_SIZES = (4, 8, 16, 32, 64, 128)  # N of the final step
EXP4_UNIVERSE_MULTIPLE = 4  # M = 4N
EXP4_INTERMEDIATE_MULTIPLE = 2  # K = 2N
EXP4_L1 = 768  # estimation days for the IVNV stage
EXP4_L2 = 384  # last days of L1 used for the MLV stage
EXP4_TEST_DAYS = 2000  # independent test days
EXP4_TRIALS = 50  # independent trials
EXP4_DF = 5  # degrees of freedom of the chi-square mixing variable
EXP4_STD_CYCLE = (0.005, 0.01, 0.015, 0.02)  # per-asset s.d. of z, cycling
EXP4_QUOTE_STD = 0.01  # s.d. of z for the quotation currency
EXP4_PAIR_CORRELATION = 0.5  # correlation of consecutive disjoint asset pairs
EXP4_SEED = 4  # random seed; not specified in the paper
EXP4_PAPER_MLV_BP = {4: 48.7, 8: 34.2, 16: 24.0, 32: 17.4, 64: 12.6, 128: 9.5}  # Appendix E table
EXP4_PAPER_ORACLE_BP = {4: 47.5, 8: 33.5, 16: 23.5, 32: 16.5, 64: 12.0, 128: 8.5}  # Appendix E

# --- exp5: closed forms, Figure 1 and overlap identity (Propositions 1, 4) ----
EXP5_SEED = 5  # random seed; not specified in the paper
EXP5_DIMENSIONS = (2, 5, 20, 100)  # dimensions of the random shapes for Proposition 1
EXP5_DRAWS = 50  # random (H, p) draws per dimension
EXP5_FIGURE1_PRICES = (2.0, 0.0)  # price changes giving the feasible line v1 - v2 = 2 (Figure 1)
EXP5_FIGURE1_SHAPES = {  # shapes of Figure 1 and their tangency points
    "NV": (((1.0, 0.0), (0.0, 1.0)), (1.00, -1.00)),
    "IVNV": (((4.0, 0.0), (0.0, 1.0)), (1.60, -0.40)),
    "MLV": (((4.0, 1.2), (1.2, 1.0)), (2.15, 0.15)),
}
EXP5_M = 600  # synthetic universe size for Proposition 4
EXP5_K_VALUES = (150, 300, 450)  # intermediate set sizes; K = 300 is the paper's (Appendix C)
EXP5_ALPHA_PAPER = (0.458, 0.418, 0.551)  # median, minimum, maximum of alpha (Appendix B.3)
