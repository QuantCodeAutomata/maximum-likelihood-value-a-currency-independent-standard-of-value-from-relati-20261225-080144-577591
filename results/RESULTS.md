# Results

Tomonori Kanno, "Maximum-Likelihood Value: A Currency-Independent Standard of Value from Relative
Market Prices", arXiv:2612.40219v1 [q-fin.ST], 2026.

Verdicts: **reproduced** (within 10% of the paper's value, same sign), **not reproduced** (opposite
sign or more than 50% away), otherwise **partially reproduced**.

The simulation and verification experiments are complete. Of the two experiments on market data,
only the parts that need exchange rates alone were computed: the daily equity total returns could
not be downloaded (see "Not reproduced"), so the NV, IVNV and MLV indices of the paper are not
constructed here.

## Construction of the NV, IVNV and MLV indices (Sections 4-5, Table 1, Figure 2)

The estimation pipeline, the rolling update schedule and the index construction are implemented
(`src/mlv.py`, `src/universe.py`, `src/rolling.py`, `src/evaluation.py`) and tested on synthetic
panels. They have not been run on the paper's kind of equity and currency panel.

The one column of Table 1 that does not depend on any reference is the log change (x 100) of the yen
per US dollar. Source: `exp1_table1_yen_per_dollar.csv`.

| Window | Trading days | Replication | Paper | Verdict |
|---|---|---|---|---|
| Sep 2008-Mar 2009 | 146 | -9.46 | -9.42 | reproduced |
| Mar 2020 | 22 | 0.00 | 0.08 | not reproduced |
| 2022 | 251 | 13.60 | 13.61 | reproduced |
| Jul-Aug 2024 | 44 | -9.95 | -9.96 | reproduced |

The March 2020 value is close to zero, and its difference of 0.08 exceeds the rounding of the
paper's number. It comes from how the London 4 pm rate is read from quotes, which the paper does not
specify. The same windows under three definitions (`exp1_fix_sensitivity.csv`):

| Window | Last quote at or before 4 pm (used) | Median, 4 pm ± 30 s | Median, 4 pm ± 150 s | Paper |
|---|---|---|---|---|
| Mar 2020 | 0.004 | 0.007 | 0.083 | 0.08 |
| 2022 | 13.604 | 13.596 | 13.604 | 13.61 |
| Jul-Aug 2024 | -9.953 | -9.949 | -9.965 | -9.96 |

With a five-minute median the March 2020 value agrees with the paper.

## Quotation-currency invariance of weights and value changes (Proposition 2)

The NV, IVNV and MLV fits are repeated after adding a common log change to every price change, on a
synthetic elliptical panel (|U| = 2400, K = 300, N = 100) and on a panel of 22 currencies
(K = 15, N = 8) re-quoted in JPY, CHF and a synthetic asset, at 12 dates each. Source:
`exp2_invariance.csv`.

| Panel | Quotation | Largest absolute deviation | Verdict |
|---|---|---|---|
| synthetic | synthetic asset | 1.7e-16 | reproduced |
| currencies | JPY | 2.8e-16 | reproduced |
| currencies | CHF | 3.1e-16 | reproduced |
| currencies | synthetic asset | 4.7e-16 | reproduced |

The deviations cover the IVNV and MLV weights, the fitted asset-value changes, the shift of the
quotation currency's fitted change by exactly minus the added change, and, on the currency panel,
the log change of the yen per dollar. All are at rounding level, as Proposition 2 states.

## Dependence on the unit of quotation (Appendix D)

Median pairwise Kendall's tau-b of the daily log changes of EUR, GBP, CHF, AUD, CAD, NZD, SEK and
NOK (28 pairs) in trailing 252-day windows, median over 209 monthly windows. Only the USD and JPY
units can be computed without the equity panel. Sources: `exp3_currency_usd_jpy.csv`,
`exp3_currency_usd_jpy_counts.csv`, `exp3_currency_usd_jpy.png`.

| Unit | Replication | Paper | Verdict |
|---|---|---|---|
| USD | 0.415 | 0.423 | reproduced |
| JPY | 0.509 | 0.504 | reproduced |

The JPY median exceeded the USD median in 187 of the 209 windows. The paper's ordering of the two
medians across windows (0.504 against 0.423) holds.

## Simulated multivariate Student-t market (Appendix E)

Weights are estimated on 768 days (the last 384 for the MLV stage), held fixed, and evaluated on
2000 independent days; 50 trials per final size N, with M = 4N and K = 2N. RMSE of the estimated
log value change of the quotation currency in basis points. Sources: `exp4_rmse.csv`,
`exp4_figure4.png`.

| N | MLV median | 10th-90th percentile | Paper MLV | Oracle (known covariance) | Paper oracle | Verdict |
|---|---|---|---|---|---|---|
| 4 | 49.15 | 46.45-51.32 | 48.7 | 47.24 | 47.5 | reproduced |
| 8 | 34.29 | 33.12-35.77 | 34.2 | 33.40 | 33.5 | reproduced |
| 16 | 24.20 | 23.32-25.40 | 24.0 | 23.62 | 23.5 | reproduced |
| 32 | 17.36 | 16.65-18.14 | 17.4 | 16.70 | 16.5 | reproduced |
| 64 | 12.54 | 12.06-13.16 | 12.6 | 11.81 | 12.0 | reproduced |
| 128 | 9.42 | 9.05-9.87 | 9.5 | 8.35 | 8.5 | reproduced |

The oracle column is the population benchmark; every value is within 2% of the paper's (verdict:
reproduced for each N).

The median RMSE falls monotonically with N (paper: from 48.7 to 9.5). Individual trials fall below
the population benchmark for N up to 32 (14% to 26% of trials), which the paper notes can happen.
As the paper says, the design establishes neither general convergence nor superiority over other
measures.

## Closed-form weights, tangency geometry and overlap identity (Propositions 1 and 4, Figure 1)

Proposition 1 on 50 random positive definite shapes in each of the dimensions 2, 5, 20 and 100
(`exp5_proposition1.csv`): the closed form agrees with the least-squares minimiser to 3.4e-15 and
with a numerical line search to 2.8e-8 (the precision of that search), the first-order condition
holds to 2.1e-16, and every other feasible weight vector tried gave a larger quadratic form.
Verdict: reproduced.

Tangency points of Figure 1 (`exp5_figure1.csv`, `exp5_figure1.png`):

| Shape | Replication (v1, v2) | Paper | Verdict |
|---|---|---|---|
| NV | (1.000, -1.000) | (1.00, -1.00) | reproduced |
| IVNV | (1.600, -0.400) | (1.60, -0.40) | reproduced |
| MLV | (2.154, 0.154) | (2.15, 0.15) | reproduced |

Proposition 4 on synthetic elliptical panels with |U| = 600, N = 100 and K = 150, 300 and 450
(`exp5_overlap.csv`): the identity w = alpha a + (1 - alpha) g and its corollary hold to 4.6e-13 or
better. Verdict: reproduced. The coefficient alpha was 0.714, 0.394 and 0.288 for the three values
of K. These synthetic values are not comparable with the paper's empirical alpha.

## Deviations from the paper

- **FX data.** The paper uses rates supplied by a financial firm. Here the London 4 pm rate is the
  mid of the last Massive quote at or before the fix, looking back at most 16 hours; the paper does
  not specify this rule. The quote history starts in October 2009 (CNY: usable from July 2011), and
  earlier changes come from Yahoo Finance daily closes, which are stamped at another time of day.
  A session without a quote after that date gets a zero change and the next quote carries the
  accumulated change.
- **Synthetic data in the invariance and proposition checks.** The paper states Propositions 2 and 4
  analytically; they are checked here on synthetic elliptical panels and, for Proposition 2, also on
  currencies with K = 15 and N = 8 instead of 300 and 100. The evaluation dates, the tolerance of
  1e-8 and the random seeds are not specified in the paper.
- **Currency medians of Appendix D.** No delisting-adjustment days are removed, because these days
  come from the equity basket, so every window has 252 days instead of 241-251.
- **Equity universe of the index and stock-pair experiments (implemented, no results here).** The
  paper uses developed and emerging market equities with returns in local currency. The code takes
  common stocks and depositary receipts listed in the United States, including delisted ones, from
  the Massive reference data, with prices in USD. By default it keeps the 2400 issuers with the
  highest 30-day average turnover (the paper's universe has 2154 to 2653 assets); `--full` keeps
  every eligible issuer. The equity download is estimated at about 5 hours, which exceeded the
  replication's time limit.
- **Tyler estimator.** The paper does not specify the starting point, tolerance or iteration limit
  of the fixed-point iteration; the values used are in `src/config.py`.
- **Simulation.** The paper does not specify the random seed. The quotation currency is taken to be
  uncorrelated with the other assets.

## Not reproduced

- **NV, IVNV and MLV indices, Figure 2, and the dollar and yen columns of Table 1 (in MLV units).**
  The daily dividend-adjusted equity bars come from the QuantX Dataloader, whose TLS certificate had
  expired (on 24 December 2026) when the data were to be downloaded. Certificate verification was
  not disabled, so no equity returns were loaded. `python -m exp.exp1` is written to build these
  results once the service is reachable. Its equity bar download has not been run against the live
  service and may need corrections when it is.
- **Weight diagnostics of Appendix C and the empirical alpha of Appendix B.3** (number of updates,
  net and negative weights, condition numbers): they need the same equity panel.
- **Appendix D: all stock-pair results, the currency-pair results in NV, IVNV and MLV units, the
  counts of windows with the MLV median below or above both currency units, the issuer-split check
  and the table of index levels, volatilities, drawdowns and gross weights:** they need the same
  equity panel. `python -m exp.exp3` computes them when the service is reachable.
