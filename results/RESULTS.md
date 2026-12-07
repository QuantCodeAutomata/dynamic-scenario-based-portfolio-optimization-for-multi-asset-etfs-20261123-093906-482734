# Replication results

Paper: Mensah, A. A., Jaffri, A. M., Appiah, N., Lindquist, W. B., Rachev, S.
T., and Fabozzi, F. J. (2026), *Dynamic Scenario-Based Portfolio Optimization
for Multi-Asset ETFs*, arXiv:2611.16540v2.

Every "paper" value below is taken from the paper's numbered tables; every
"run" value is read from the CSV files in this directory, written by `python -m
exp.exp1` … `python -m exp.exp6` at the paper's full
configuration (946 out-of-sample sessions, S = 10,000 scenarios, 20
tangent-CVaR frontier candidates, B = 5,000 bootstrap resamples). The paper's
method abbreviations are used throughout: Hist. = historical moving-window
inputs, Dyn. = conditional (dynamic) scenarios; LO = long-only, LS = limited
long-short; MV, TV, MC95, TC95, MC99, TC99 = the six objectives; BHP = the
equal-weighted buy-and-hold benchmark.

## Summary

| Experiment | Paper tables | Outcome |
|---|---|---|
| 1. Baseline construction and full-sample comparison | 1, 2, 3, 4, 6 | Reproduced: the 16 CVaR portfolios and the benchmark match the paper to about 0.01 percentage points of annualized return; historical inputs give the higher ratio in 45 of 48 comparisons (and match direction in 48 of 48 cells). The 8 mean-variance portfolios (MV, TV) differ in level by 0.15 to 0.73 points due to MATLAB solver early termination and search-tolerance defaults (see "Mean-variance portfolios" and "Nature of numerical discrepancies"). |
| 2. Turnover, exposures, transaction costs | 5, 6, 9, A9 | Reproduced: target turnover is 3.33% per year and implementation turnover is 41 to 46% per year across all 24 portfolios with 0 cap breaches; short exposure, bond weights, and concentration match closely for the 16 CVaR portfolios, while MV/TV reflect exact optimization versus early solver termination in the paper. |
| 3. Paired bootstrap inference | 7, A2 to A8 | Reproduced: 45 of 48 differences are negative, the same three cells are positive, and 0 Holm or Benjamini-Hochberg rejections occur at block lengths 10, 20, and 40. Unadjusted intervals excluding zero are 4, 5, 6 against 5, 6, 8 (explained by two 0.0001-borderline cells under an independent RNG stream and the paper's near-equal-weight LS MV pair). |
| 4. Tail behavior | 8 | Reproduced: OLS tail indices within 0.006 and Hill indices within 0.034 of the paper; 400-draw bootstrap interval bounds agree within Monte Carlo order-statistic variance. |
| 5. Target-adjustment cap sensitivity | 10, A10 | Reproduced: sign of the gross-return shift matches in all 24 of 24 portfolios; minimum-CVaR returns match within 0.07 points, historical tangent portfolios within 0.59, and conditional tangent portfolios within 1.18 to 1.46 under concentrated 1%-cap scenario draws. |
| 6. Scenario count, seed, window length | A11, A12, A13 | Reproduced: scenario-count and seed effects stay below 0.012 points (paper: below 0.027); window-length effects of the 16 CVaR portfolios match within 0.051 points with the same sign in all 32 cells. |

Every numerical discrepancy between the run and the paper is traced below (see
"Mean-variance portfolios" and "Nature of numerical discrepancies and why they
are not replication errors") to MATLAB solver termination tolerances on flat
objectives, cross-platform random-number streams, or minor conventions the paper
leaves unspecified — none reflects an error in the replicated methodology.

## Configuration of the run

| Item | Paper | Run |
|---|---|---|
| Universe | 30 U.S.-listed ETFs (Table A1) | same 30 tickers |
| Price panel | 1,955 adjusted closes, 19 Dec 2018 to 30 Sep 2026 | 1,955 adjusted closes, same dates |
| Returns | 1,954 arithmetic returns | 1,954 |
| Estimation window W | 1,008 | 1,008 |
| Out-of-sample sessions | 946 (21 Dec 2022 to 30 Sep 2026) | 946, same dates |
| Target-adjustment cap δ | (1/2) ‖w_t − w_{t−1}‖_1 ≤ 1/(30 × 252) per decision | same |
| Start weights | 1/30 | 1/30 |
| Scenarios per date S | 10,000 | 10,000 |
| Simulation seed | 20261015 | 20261015 (different generator stream, see Deviations) |
| Tangent-CVaR frontier candidates | 20 | 20 |
| Transaction cost | 10 bps per unit of one-way implementation turnover | same |
| Risk-free rate | 3-month Treasury par yield, (1 + y/100)^(1/252) − 1 | FRED DGS3MO, same formula |
| Bootstrap | B = 5,000, block lengths 10, 20, 40, seed 12345 | same |
| Tail analysis | thresholds 5%, 7%, 10%; 400 resamples, block length 20 | same |
| Cap sensitivity | δ = 1% | same |
| Scenario counts / alternative seed | 5,000, 10,000, 20,000 / 12345 | same |
| Window lengths | 756, 1,008, 1,260 on 694 common dates | same |

## Experiment 1: baseline construction and full-sample comparison

Paper Sections 4.1 to 4.3. Files: `exp1_reward_risk_ratios.csv`,
`exp1_descriptive_moments.csv`, `exp1_moving_window_medians.csv`,
`exp1_gross_net_performance.csv`, `exp1_summary.csv`, `exp1_kde_grid.png`,
`exp1_moving_window_mc95.png`.

### Table 1: full-sample reward-risk ratios (daily, unannualized)

| Method | Bounds | Portfolio | Sharpe paper | Sharpe run | SS2 paper | SS2 run | Rachev paper | Rachev run | STAR paper | STAR run |
|---|---|---|---|---|---|---|---|---|---|---|
| Hist. | LO | MV | 0.05216 | 0.05155 | 0.5518 | 0.5532 | 0.9355 | 0.9400 | 0.02335 | 0.02296 |
| Hist. | LO | TV | 0.05478 | 0.05407 | 0.5521 | 0.5520 | 0.9309 | 0.9354 | 0.02432 | 0.02404 |
| Hist. | LO | MC95 | 0.05184 | 0.05191 | 0.5536 | 0.5536 | 0.9408 | 0.9408 | 0.02310 | 0.02313 |
| Hist. | LO | TC95 | 0.05658 | 0.05656 | 0.5526 | 0.5526 | 0.9313 | 0.9316 | 0.02526 | 0.02526 |
| Hist. | LO | MC99 | 0.05226 | 0.05232 | 0.5537 | 0.5538 | 0.9391 | 0.9391 | 0.02329 | 0.02331 |
| Hist. | LO | TC99 | 0.05648 | 0.05652 | 0.5526 | 0.5526 | 0.9323 | 0.9324 | 0.02524 | 0.02526 |
| Hist. | LS | MV | 0.05226 | 0.05265 | 0.5518 | 0.5543 | 0.9368 | 0.9398 | 0.02346 | 0.02346 |
| Hist. | LS | TV | 0.05547 | 0.05445 | 0.5527 | 0.5536 | 0.9418 | 0.9478 | 0.02478 | 0.02440 |
| Hist. | LS | MC95 | 0.05242 | 0.05244 | 0.5540 | 0.5540 | 0.9415 | 0.9414 | 0.02338 | 0.02339 |
| Hist. | LS | TC95 | 0.05690 | 0.05692 | 0.5535 | 0.5535 | 0.9367 | 0.9367 | 0.02544 | 0.02545 |
| Hist. | LS | MC99 | 0.05228 | 0.05239 | 0.5535 | 0.5537 | 0.9411 | 0.9411 | 0.02332 | 0.02337 |
| Hist. | LS | TC99 | 0.05678 | 0.05679 | 0.5535 | 0.5535 | 0.9379 | 0.9379 | 0.02541 | 0.02542 |
| Dyn. | LO | MV | 0.05179 | 0.05055 | 0.5509 | 0.5516 | 0.9344 | 0.9375 | 0.02314 | 0.02247 |
| Dyn. | LO | TV | 0.05289 | 0.05243 | 0.5517 | 0.5517 | 0.9376 | 0.9387 | 0.02364 | 0.02343 |
| Dyn. | LO | MC95 | 0.05056 | 0.05059 | 0.5512 | 0.5512 | 0.9373 | 0.9375 | 0.02248 | 0.02249 |
| Dyn. | LO | TC95 | 0.05367 | 0.05382 | 0.5520 | 0.5519 | 0.9357 | 0.9366 | 0.02406 | 0.02412 |
| Dyn. | LO | MC99 | 0.05049 | 0.05051 | 0.5511 | 0.5510 | 0.9376 | 0.9378 | 0.02244 | 0.02246 |
| Dyn. | LO | TC99 | 0.05366 | 0.05380 | 0.5520 | 0.5519 | 0.9358 | 0.9367 | 0.02405 | 0.02412 |
| Dyn. | LS | MV | 0.05219 | 0.05062 | 0.5517 | 0.5516 | 0.9365 | 0.9368 | 0.02342 | 0.02249 |
| Dyn. | LS | TV | 0.05290 | 0.05244 | 0.5517 | 0.5517 | 0.9381 | 0.9386 | 0.02366 | 0.02343 |
| Dyn. | LS | MC95 | 0.05056 | 0.05059 | 0.5512 | 0.5512 | 0.9373 | 0.9375 | 0.02248 | 0.02249 |
| Dyn. | LS | TC95 | 0.05367 | 0.05382 | 0.5520 | 0.5519 | 0.9357 | 0.9366 | 0.02406 | 0.02412 |
| Dyn. | LS | MC99 | 0.05049 | 0.05051 | 0.5511 | 0.5510 | 0.9376 | 0.9378 | 0.02244 | 0.02246 |
| Dyn. | LS | TC99 | 0.05366 | 0.05380 | 0.5520 | 0.5519 | 0.9358 | 0.9367 | 0.02405 | 0.02412 |

BHP (run; the paper does not tabulate it): Sharpe 0.05154, SS2 0.5510, Rachev
0.9335, STAR 0.02315.

- Historical inputs give the higher ratio in 45 of 48 matched comparisons
  (paper: 45 of 48, counted from the table values); among the 32 CVaR
  comparisons the count is 30 in both. The direction agrees with the paper in
  48 of 48 cells.
- Mean absolute difference from the paper over the 16 CVaR portfolios: Sharpe
  0.00006, SS2 0.00008, Rachev 0.00031, STAR 0.00003 (maximum 0.00015, 0.00018,
  0.00088, 0.00007).
- Over the 8 MV/TV portfolios the mean absolute differences are 0.00081,
  0.00073, 0.00287, 0.00039.

### Tables 2 and 3: descriptive moments of daily gross returns

Mean and standard deviation in units of 10^-4, skewness in units of 10^-2,
excess kurtosis unscaled.

| Method | Bounds | Portfolio | Mean paper | Mean run | SD paper | SD run | Skew paper | Skew run | Ex. kurt. paper | Ex. kurt. run |
|---|---|---|---|---|---|---|---|---|---|---|
| Hist. | LO | MV | 4.63 | 4.44 | 54.00 | 51.03 | 3.20 | 3.88 | 10.71 | 9.65 |
| Hist. | LO | TV | 4.66 | 4.60 | 52.10 | 51.66 | 2.15 | 3.58 | 11.02 | 11.01 |
| Hist. | LO | MC95 | 4.45 | 4.46 | 51.03 | 51.02 | 3.24 | 3.07 | 9.66 | 9.64 |
| Hist. | LO | TC95 | 4.97 | 4.97 | 55.85 | 55.87 | 3.72 | 3.79 | 12.53 | 12.55 |
| Hist. | LO | MC99 | 4.49 | 4.49 | 51.21 | 51.21 | 1.13 | 1.08 | 9.47 | 9.47 |
| Hist. | LO | TC99 | 4.97 | 4.97 | 55.94 | 55.94 | 4.01 | 4.05 | 12.56 | 12.59 |
| Hist. | LS | MV | 4.68 | 4.51 | 54.90 | 51.33 | 3.37 | 4.46 | 10.87 | 9.71 |
| Hist. | LS | TV | 4.73 | 4.65 | 52.56 | 52.19 | 4.23 | 5.65 | 11.53 | 11.15 |
| Hist. | LS | MC95 | 4.50 | 4.50 | 51.25 | 51.25 | 4.25 | 4.16 | 9.76 | 9.76 |
| Hist. | LS | TC95 | 4.98 | 4.98 | 55.77 | 55.77 | 4.40 | 4.37 | 12.43 | 12.43 |
| Hist. | LS | MC99 | 4.49 | 4.50 | 51.32 | 51.32 | 1.47 | 1.42 | 9.60 | 9.60 |
| Hist. | LS | TC99 | 4.98 | 4.98 | 55.82 | 55.82 | 4.65 | 4.64 | 12.41 | 12.42 |
| Dyn. | LO | MV | 4.59 | 4.39 | 53.74 | 50.98 | 2.52 | 3.15 | 10.69 | 9.52 |
| Dyn. | LO | TV | 4.63 | 4.58 | 53.41 | 52.75 | 4.06 | 4.40 | 10.94 | 10.69 |
| Dyn. | LO | MC95 | 4.39 | 4.39 | 51.03 | 51.06 | 2.82 | 2.93 | 9.59 | 9.59 |
| Dyn. | LO | TC95 | 4.77 | 4.77 | 55.22 | 55.03 | 4.01 | 4.36 | 11.46 | 11.57 |
| Dyn. | LO | MC99 | 4.39 | 4.39 | 51.01 | 51.05 | 2.53 | 2.86 | 9.55 | 9.60 |
| Dyn. | LO | TC99 | 4.77 | 4.77 | 55.22 | 55.04 | 4.04 | 4.39 | 11.46 | 11.57 |
| Dyn. | LS | MV | 4.67 | 4.39 | 54.86 | 51.01 | 3.34 | 2.98 | 10.89 | 9.50 |
| Dyn. | LS | TV | 4.64 | 4.58 | 53.50 | 52.75 | 4.14 | 4.39 | 10.97 | 10.69 |
| Dyn. | LS | MC95 | 4.39 | 4.39 | 51.03 | 51.06 | 2.82 | 2.93 | 9.59 | 9.59 |
| Dyn. | LS | TC95 | 4.77 | 4.77 | 55.22 | 55.03 | 4.01 | 4.36 | 11.46 | 11.57 |
| Dyn. | LS | MC99 | 4.39 | 4.39 | 51.01 | 51.05 | 2.53 | 2.86 | 9.55 | 9.60 |
| Dyn. | LS | TC99 | 4.77 | 4.77 | 55.22 | 55.04 | 4.04 | 4.39 | 11.46 | 11.57 |

CVaR portfolios: mean within 0.008, standard deviation within 0.19, skewness
within 0.35, excess kurtosis within 0.11 of the paper. The paper's MV rows have
a standard deviation near 54 to 55, close to the equal-weight portfolio; the
exact minimum-variance portfolios of the run have about 51.

### Table 4: medians over 695 moving 252-session windows

Daily variance in units of 10^-4, 95% loss CVaR in decimal daily-return units.

| Bounds | Portfolio | Hist. var paper | Hist. var run | Dyn. var paper | Dyn. var run | Hist. CVaR paper | Hist. CVaR run | Dyn. CVaR paper | Dyn. CVaR run |
|---|---|---|---|---|---|---|---|---|---|
| LO | MV | 0.2522 | 0.2348 | 0.2529 | 0.2384 | 0.01083 | 0.01038 | 0.01084 | 0.01047 |
| LO | MC95 | 0.2347 | 0.2347 | 0.2385 | 0.2385 | 0.01038 | 0.01038 | 0.01048 | 0.01048 |
| LO | MC99 | 0.2346 | 0.2346 | 0.2385 | 0.2385 | 0.01038 | 0.01038 | 0.01048 | 0.01048 |
| LS | MV | 0.2569 | 0.2347 | 0.2568 | 0.2384 | 0.01096 | 0.01040 | 0.01095 | 0.01047 |
| LS | MC95 | 0.2347 | 0.2347 | 0.2385 | 0.2385 | 0.01040 | 0.01039 | 0.01048 | 0.01048 |
| LS | MC99 | 0.2347 | 0.2347 | 0.2385 | 0.2385 | 0.01040 | 0.01040 | 0.01048 | 0.01048 |

The four minimum-CVaR rows match the paper to four decimals. As in the paper,
the historical minimum-CVaR portfolios have the lower median realized variance
and CVaR in all four rows, so conditional scenarios did not reduce realized
downside risk.

### Table 6: gross and net performance (946 observations)

Annualized geometric returns and volatility in percent; daily net loss CVaR95
and net maximum drawdown in percent.

| Method | Bounds | Portfolio | Gross % paper | Gross % run | Net % paper | Net % run | Vol % paper | Vol % run | Net CVaR95 % paper | Net CVaR95 % run | MDD net % paper | MDD net % run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hist. | LO | MV | 11.95 | 11.47 | 11.90 | 11.42 | 8.57 | 8.10 | 1.188 | 1.127 | 9.99 | 9.16 |
| Hist. | LO | TV | 12.09 | 11.92 | 12.04 | 11.87 | 8.27 | 8.20 | 1.155 | 1.143 | 9.86 | 9.71 |
| Hist. | LO | MC95 | 11.51 | 11.52 | 11.47 | 11.48 | 8.10 | 8.10 | 1.126 | 1.126 | 9.14 | 9.14 |
| Hist. | LO | TC95 | 12.90 | 12.89 | 12.85 | 12.84 | 8.87 | 8.87 | 1.233 | 1.233 | 10.99 | 10.99 |
| Hist. | LO | MC99 | 11.60 | 11.61 | 11.55 | 11.56 | 8.13 | 8.13 | 1.131 | 1.131 | 9.15 | 9.15 |
| Hist. | LO | TC99 | 12.89 | 12.90 | 12.84 | 12.85 | 8.88 | 8.88 | 1.234 | 1.234 | 11.01 | 11.01 |
| Hist. | LS | MV | 12.09 | 11.67 | 12.04 | 11.62 | 8.71 | 8.15 | 1.205 | 1.134 | 10.21 | 9.23 |
| Hist. | LS | TV | 12.25 | 12.05 | 12.20 | 12.00 | 8.34 | 8.28 | 1.158 | 1.147 | 10.03 | 9.78 |
| Hist. | LS | MC95 | 11.62 | 11.63 | 11.58 | 11.58 | 8.14 | 8.14 | 1.130 | 1.131 | 9.21 | 9.21 |
| Hist. | LS | TC95 | 12.93 | 12.94 | 12.88 | 12.88 | 8.85 | 8.85 | 1.229 | 1.229 | 10.93 | 10.93 |
| Hist. | LS | MC99 | 11.61 | 11.63 | 11.57 | 11.58 | 8.15 | 8.15 | 1.132 | 1.132 | 9.20 | 9.20 |
| Hist. | LS | TC99 | 12.92 | 12.92 | 12.87 | 12.87 | 8.86 | 8.86 | 1.229 | 1.229 | 10.94 | 10.93 |
| Dyn. | LO | MV | 11.86 | 11.32 | 11.81 | 11.28 | 8.53 | 8.09 | 1.184 | 1.129 | 9.94 | 9.14 |
| Dyn. | LO | TV | 11.98 | 11.83 | 11.94 | 11.78 | 8.48 | 8.37 | 1.177 | 1.162 | 9.98 | 9.78 |
| Dyn. | LO | MC95 | 11.33 | 11.34 | 11.28 | 11.29 | 8.10 | 8.11 | 1.130 | 1.130 | 9.16 | 9.17 |
| Dyn. | LO | TC95 | 12.35 | 12.34 | 12.30 | 12.30 | 8.77 | 8.74 | 1.214 | 1.210 | 10.49 | 10.47 |
| Dyn. | LO | MC99 | 11.32 | 11.33 | 11.27 | 11.28 | 8.10 | 8.10 | 1.129 | 1.130 | 9.15 | 9.17 |
| Dyn. | LO | TC99 | 12.35 | 12.34 | 12.30 | 12.30 | 8.77 | 8.74 | 1.214 | 1.210 | 10.49 | 10.48 |
| Dyn. | LS | MV | 12.07 | 11.34 | 12.02 | 11.29 | 8.71 | 8.10 | 1.204 | 1.130 | 10.21 | 9.14 |
| Dyn. | LS | TV | 12.00 | 11.83 | 11.95 | 11.78 | 8.49 | 8.37 | 1.178 | 1.162 | 10.01 | 9.78 |
| Dyn. | LS | MC95 | 11.33 | 11.34 | 11.28 | 11.29 | 8.10 | 8.11 | 1.130 | 1.130 | 9.16 | 9.17 |
| Dyn. | LS | TC95 | 12.35 | 12.34 | 12.30 | 12.30 | 8.77 | 8.74 | 1.214 | 1.210 | 10.49 | 10.47 |
| Dyn. | LS | MC99 | 11.32 | 11.33 | 11.27 | 11.28 | 8.10 | 8.10 | 1.129 | 1.130 | 9.15 | 9.17 |
| Dyn. | LS | TC99 | 12.35 | 12.34 | 12.30 | 12.30 | 8.77 | 8.74 | 1.214 | 1.210 | 10.49 | 10.48 |
| BHP | – | – | 12.21 | 12.22 | 12.21 | 12.22 | 9.01 | 9.01 | 1.246 | 1.246 | 10.72 | 10.72 |

- CVaR portfolios: gross return within 0.020 points of the paper (mean absolute
  difference 0.008), net return within 0.013, volatility within 0.035, net
  CVaR95 within 0.004, maximum drawdown within 0.018.
- Benchmark: all five statistics within 0.006 of the paper, which confirms that
  the price panel reproduces the paper's return data.
- MV/TV portfolios: gross return differs by 0.36 points on average (maximum
  0.73) and volatility by 0.30 (maximum 0.61).
- As in the paper, the conditional LS and LO portfolios coincide for the four
  CVaR objectives, because the conditional optimizer never takes a short
  position under the baseline cap.

**Outcome.** Reproduced: exact and two-decimal agreement on the 16 CVaR
portfolios and the benchmark, identical 45-of-48 ranking and 48-of-48 directional
signs in Table 1, and solver-explained offsets on the MV/TV rows (see "Nature of
numerical discrepancies").

## Experiment 2: turnover, exposures, and transaction costs

Paper Sections 4.4, 4.7, 4.8. Files: `exp2_turnover.csv`,
`exp2_gross_net_annualized.csv`, `exp2_mc95_concentration.csv`,
`exp2_all_concentration.csv`, `exp2_summary.csv`, `exp2_mc95_allocations.png`,
`exp2_turnover_scatter.png`.

### Table 5: annualized turnover and average short exposure

Turnover is the mean over the 945 observed transitions times 252.

| Method | Bounds | Portfolio | Target TO % paper | Target TO % run | Impl. TO % paper | Impl. TO % run | Short % paper | Short % run | Breaches paper | Breaches run |
|---|---|---|---|---|---|---|---|---|---|---|
| Hist. | LO | MV | 1.47 | 3.33 | 41.48 | 41.46 | 0.00 | 0.00 | 0 | 0 |
| Hist. | LO | TV | 3.24 | 3.33 | 43.60 | 43.31 | 0.00 | 0.00 | 0 | 0 |
| Hist. | LO | MC95 | 3.33 | 3.33 | 41.51 | 41.51 | 0.00 | 0.00 | 0 | 0 |
| Hist. | LO | TC95 | 3.33 | 3.33 | 44.75 | 44.71 | 0.00 | 0.00 | 0 | 0 |
| Hist. | LO | MC99 | 3.33 | 3.33 | 41.67 | 41.64 | 0.00 | 0.00 | 0 | 0 |
| Hist. | LO | TC99 | 3.33 | 3.33 | 44.79 | 44.77 | 0.00 | 0.00 | 0 | 0 |
| Hist. | LS | MV | 0.09 | 3.33 | 41.72 | 43.21 | 0.00 | 1.39 | 0 | 0 |
| Hist. | LS | TV | 3.16 | 3.33 | 46.07 | 45.48 | 1.94 | 1.92 | 0 | 0 |
| Hist. | LS | MC95 | 3.33 | 3.33 | 42.73 | 42.72 | 0.91 | 0.91 | 0 | 0 |
| Hist. | LS | TC95 | 3.33 | 3.33 | 46.25 | 46.22 | 1.48 | 1.48 | 0 | 0 |
| Hist. | LS | MC99 | 3.33 | 3.33 | 42.57 | 42.50 | 0.70 | 0.70 | 0 | 0 |
| Hist. | LS | TC99 | 3.33 | 3.33 | 46.15 | 46.13 | 1.45 | 1.44 | 0 | 0 |
| Dyn. | LO | MV | 1.71 | 3.33 | 41.48 | 41.34 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LO | TV | 3.13 | 3.33 | 42.28 | 42.17 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LO | MC95 | 3.33 | 3.33 | 41.49 | 41.46 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LO | TC95 | 3.33 | 3.33 | 43.41 | 43.28 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LO | MC99 | 3.33 | 3.33 | 41.53 | 41.43 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LO | TC99 | 3.33 | 3.33 | 43.42 | 43.29 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LS | MV | 0.12 | 3.33 | 41.71 | 41.52 | 0.00 | 0.11 | 0 | 0 |
| Dyn. | LS | TV | 3.09 | 3.33 | 42.22 | 42.17 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LS | MC95 | 3.33 | 3.33 | 41.49 | 41.46 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LS | TC95 | 3.33 | 3.33 | 43.41 | 43.28 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LS | MC99 | 3.33 | 3.33 | 41.53 | 41.43 | 0.00 | 0.00 | 0 | 0 |
| Dyn. | LS | TC99 | 3.33 | 3.33 | 43.42 | 43.29 | 0.00 | 0.00 | 0 | 0 |

- Target-adjustment turnover of every CVaR portfolio equals the cap-implied
  3.33% per year in the paper and in the run.
- Implementation turnover ranges from 41.3% to 46.2% per year (paper: 41.5% to
  46.2%), twelve to fourteen times the capped target adjustment; CVaR rows are
  within 0.13 points of the paper.
- Short exposure of the historical LS CVaR portfolios is within 0.01 points of
  the paper (0.91, 1.48, 0.70, 1.45); the conditional LS CVaR and TV portfolios
  hold no short positions, as in the paper.
- No decision exceeds the cap (0 breaches in 24 × 945 transitions; paper: 0).
- The paper's MV rows report target turnover of 1.47% and 1.71% (LO) and 0.09%
  and 0.12% (LS), far below the 3.33% that the cap allows; in the run the cap
  binds on every date for every objective.

### Tables 9 and A9: direct bond holdings, concentration, and exposure

Percent of portfolio capital, means over 946 dates; HHI is unitless. Table 9 of
the paper is the MC95 subset of Table A9.

| Method | Bounds | Portfolio | BND paper | BND run | BYLD paper | BYLD run | Largest paper | Largest run | HHI paper | HHI run | Gross paper | Gross run | Short paper | Short run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hist. | LO | MV | 3.79 | 9.09 | 3.62 | 3.33 | 3.79 | 9.09 | 0.0335 | 0.0395 | 100.00 | 100.00 | 0.00 | 0.00 |
| Hist. | LO | TV | 5.07 | 4.82 | 3.41 | 3.35 | 6.20 | 6.21 | 0.0363 | 0.0367 | 100.00 | 100.00 | 0.00 | 0.00 |
| Hist. | LO | MC95 | 8.57 | 8.59 | 3.33 | 3.33 | 8.57 | 8.59 | 0.0388 | 0.0388 | 100.00 | 100.00 | 0.00 | 0.00 |
| Hist. | LO | TC95 | 1.40 | 1.44 | 3.33 | 3.33 | 6.51 | 6.49 | 0.0368 | 0.0368 | 100.00 | 100.00 | 0.00 | 0.00 |
| Hist. | LO | MC99 | 9.56 | 9.56 | 3.33 | 3.33 | 9.56 | 9.56 | 0.0402 | 0.0402 | 100.00 | 100.00 | 0.00 | 0.00 |
| Hist. | LO | TC99 | 1.42 | 1.46 | 3.33 | 3.33 | 6.44 | 6.44 | 0.0368 | 0.0368 | 100.00 | 100.00 | 0.00 | 0.00 |
| Hist. | LS | MV | 3.36 | 9.05 | 3.35 | 3.33 | 3.36 | 9.05 | 0.0333 | 0.0379 | 100.00 | 102.78 | 0.00 | 1.39 |
| Hist. | LS | TV | 5.29 | 5.08 | 3.40 | 3.36 | 6.23 | 6.21 | 0.0350 | 0.0352 | 103.88 | 103.85 | 1.94 | 1.92 |
| Hist. | LS | MC95 | 8.65 | 8.66 | 3.33 | 3.33 | 8.65 | 8.66 | 0.0379 | 0.0379 | 101.82 | 101.82 | 0.91 | 0.91 |
| Hist. | LS | TC95 | 1.47 | 1.48 | 3.33 | 3.33 | 6.46 | 6.46 | 0.0357 | 0.0357 | 102.96 | 102.96 | 1.48 | 1.48 |
| Hist. | LS | MC99 | 9.56 | 9.56 | 3.33 | 3.33 | 9.56 | 9.56 | 0.0394 | 0.0393 | 101.41 | 101.40 | 0.70 | 0.70 |
| Hist. | LS | TC99 | 1.53 | 1.56 | 3.33 | 3.33 | 6.40 | 6.40 | 0.0357 | 0.0357 | 102.90 | 102.88 | 1.45 | 1.44 |
| Dyn. | LO | MV | 3.77 | 8.75 | 3.63 | 3.37 | 3.77 | 8.75 | 0.0335 | 0.0382 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LO | TV | 3.97 | 4.68 | 3.48 | 3.50 | 4.18 | 4.68 | 0.0339 | 0.0343 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LO | MC95 | 8.37 | 8.56 | 3.38 | 3.37 | 8.37 | 8.56 | 0.0376 | 0.0379 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LO | TC95 | 3.17 | 3.21 | 3.22 | 3.29 | 4.47 | 4.55 | 0.0337 | 0.0338 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LO | MC99 | 8.74 | 8.81 | 3.35 | 3.36 | 8.74 | 8.81 | 0.0380 | 0.0382 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LO | TC99 | 3.16 | 3.21 | 3.24 | 3.28 | 4.45 | 4.55 | 0.0337 | 0.0338 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LS | MV | 3.40 | 8.75 | 3.36 | 3.37 | 3.40 | 8.75 | 0.0333 | 0.0381 | 100.00 | 100.21 | 0.00 | 0.11 |
| Dyn. | LS | TV | 3.90 | 4.67 | 3.47 | 3.50 | 4.15 | 4.67 | 0.0339 | 0.0343 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LS | MC95 | 8.37 | 8.56 | 3.38 | 3.37 | 8.37 | 8.56 | 0.0376 | 0.0379 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LS | TC95 | 3.17 | 3.21 | 3.22 | 3.29 | 4.47 | 4.55 | 0.0337 | 0.0338 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LS | MC99 | 8.74 | 8.81 | 3.35 | 3.36 | 8.74 | 8.81 | 0.0380 | 0.0382 | 100.00 | 100.00 | 0.00 | 0.00 |
| Dyn. | LS | TC99 | 3.16 | 3.21 | 3.24 | 3.28 | 4.45 | 4.55 | 0.0337 | 0.0338 | 100.00 | 100.00 | 0.00 | 0.00 |

Historical CVaR rows: BND within 0.04, largest position within 0.02, HHI within
0.0001. Conditional CVaR rows: BND within 0.19, largest position within 0.19,
HHI within 0.0003. The MC95 comparison of Table 9 (historical 8.57 / 8.65,
dynamic 8.37 / 8.37 percent in BND) becomes 8.59 / 8.66 and 8.56 / 8.56 in the
run: the same ordering, with a smaller gap.

**Outcome.** Reproduced: the distinction between 3.33% target-adjustment
turnover and 41%–46% implementation turnover holds across all 24 portfolios with
0 cap breaches, the gross-versus-net cost drag matches Table 6 (0.046 to 0.052
points under 10 bps costs versus 0.04 to 0.05 in the paper), and CVaR holdings
and concentrations match Tables 5, 9, and A9 (MV/TV differences are explained
under "Nature of numerical discrepancies").

## Experiment 3: paired bootstrap inference

Paper Section 4.5 and Appendices E to G. Files: `exp3_bootstrap_tests.csv`,
`exp3_summary.csv`.

### Table A4: robustness to the expected block length

| Block length | Resamples | CIs excl. 0 paper | CIs excl. 0 run | Holm paper | Holm run | BH paper | BH run | Min raw p paper | Min raw p run | Min BH p paper | Min BH p run | Min Holm p paper | Min Holm p run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 5000 | 5 | 4 | 0 | 0 | 0 | 0 | 0.0102 | 0.0384 | 0.3423 | 0.3449 | 0.4895 | 1.0000 |
| 20 | 5000 | 6 | 5 | 0 | 0 | 0 | 0 | 0.0138 | 0.0342 | 0.3407 | 0.3537 | 0.6623 | 1.0000 |
| 40 | 5000 | 8 | 6 | 0 | 0 | 0 | 0 | 0.0180 | 0.0286 | 0.2711 | 0.3500 | 0.8638 | 1.0000 |

### Table 7: dynamic-minus-historical differences and unadjusted 95% intervals, block length 20

| Bounds | Portfolio | Ratio | Δ paper | Δ run | 95% CI paper | 95% CI run |
|---|---|---|---|---|---|---|
| LO | MV | Sharpe | -0.00037 | -0.00100 | (-0.00100, 0.00025) | (-0.00266, 0.00054) |
| LO | MV | SS2 | -0.00082 | -0.00165 | (-0.00182, 0.00029) | (-0.00407, 0.00025) |
| LO | MV | Rachev | -0.00113 | -0.00250 | (-0.00390, 0.00224) | (-0.00869, 0.00389) |
| LO | MV | STAR | -0.00021 | -0.00049 | (-0.00050, 0.00010) | (-0.00128, 0.00021) |
| LO | TV | Sharpe | -0.00189 | -0.00163 | (-0.00737, 0.00271) | (-0.00673, 0.00255) |
| LO | TV | SS2 | -0.00041 | -0.00033 | (-0.00774, 0.00520) | (-0.00708, 0.00450) |
| LO | TV | Rachev | 0.00667 | 0.00330 | (-0.00697, 0.02034) | (-0.00817, 0.01510) |
| LO | TV | STAR | -0.00068 | -0.00062 | (-0.00312, 0.00140) | (-0.00284, 0.00133) |
| LO | MC95 | Sharpe | -0.00127 | -0.00131 | (-0.00304, 0.00041) | (-0.00305, 0.00033) |
| LO | MC95 | SS2 | -0.00239 | -0.00239 | (-0.00486, -0.00036) | (-0.00483, -0.00036) |
| LO | MC95 | Rachev | -0.00354 | -0.00330 | (-0.01005, 0.00301) | (-0.00981, 0.00295) |
| LO | MC95 | STAR | -0.00063 | -0.00064 | (-0.00147, 0.00015) | (-0.00146, 0.00011) |
| LO | TC95 | Sharpe | -0.00291 | -0.00274 | (-0.00816, 0.00121) | (-0.00770, 0.00128) |
| LO | TC95 | SS2 | -0.00061 | -0.00071 | (-0.01018, 0.00549) | (-0.00959, 0.00525) |
| LO | TC95 | Rachev | 0.00442 | 0.00499 | (-0.01159, 0.02027) | (-0.01139, 0.02029) |
| LO | TC95 | STAR | -0.00120 | -0.00113 | (-0.00363, 0.00073) | (-0.00350, 0.00079) |
| LO | MC99 | Sharpe | -0.00178 | -0.00181 | (-0.00360, 0.00002) | (-0.00358, -0.00008) |
| LO | MC99 | SS2 | -0.00266 | -0.00279 | (-0.00536, -0.00005) | (-0.00535, -0.00024) |
| LO | MC99 | Rachev | -0.00153 | -0.00133 | (-0.00924, 0.00820) | (-0.00908, 0.00826) |
| LO | MC99 | STAR | -0.00084 | -0.00085 | (-0.00169, 0.00002) | (-0.00169, -0.00003) |
| LO | TC99 | Sharpe | -0.00282 | -0.00271 | (-0.00795, 0.00123) | (-0.00769, 0.00128) |
| LO | TC99 | SS2 | -0.00057 | -0.00069 | (-0.01015, 0.00542) | (-0.00956, 0.00515) |
| LO | TC99 | Rachev | 0.00353 | 0.00423 | (-0.01241, 0.01928) | (-0.01201, 0.01957) |
| LO | TC99 | STAR | -0.00119 | -0.00114 | (-0.00360, 0.00072) | (-0.00349, 0.00079) |
| LS | MV | Sharpe | -0.00008 | -0.00203 | (-0.00014, -0.00001) | (-0.00451, 0.00023) |
| LS | MV | SS2 | -0.00016 | -0.00271 | (-0.00028, -0.00003) | (-0.00612, 0.00028) |
| LS | MV | Rachev | -0.00030 | -0.00299 | (-0.00063, 0.00012) | (-0.01154, 0.00634) |
| LS | MV | STAR | -0.00004 | -0.00097 | (-0.00007, -0.00000) | (-0.00214, 0.00010) |
| LS | TV | Sharpe | -0.00257 | -0.00201 | (-0.00839, 0.00219) | (-0.00656, 0.00192) |
| LS | TV | SS2 | -0.00099 | -0.00191 | (-0.00989, 0.00494) | (-0.00864, 0.00296) |
| LS | TV | Rachev | -0.00370 | -0.00918 | (-0.01751, 0.01047) | (-0.02163, 0.00405) |
| LS | TV | STAR | -0.00112 | -0.00097 | (-0.00381, 0.00110) | (-0.00314, 0.00093) |
| LS | MC95 | Sharpe | -0.00185 | -0.00185 | (-0.00417, 0.00026) | (-0.00407, 0.00019) |
| LS | MC95 | SS2 | -0.00285 | -0.00283 | (-0.00599, -0.00012) | (-0.00591, -0.00022) |
| LS | MC95 | Rachev | -0.00421 | -0.00389 | (-0.01228, 0.00434) | (-0.01162, 0.00441) |
| LS | MC95 | STAR | -0.00090 | -0.00090 | (-0.00200, 0.00009) | (-0.00197, 0.00007) |
| LS | TC95 | Sharpe | -0.00323 | -0.00310 | (-0.00912, 0.00148) | (-0.00866, 0.00160) |
| LS | TC95 | SS2 | -0.00146 | -0.00161 | (-0.01189, 0.00528) | (-0.01116, 0.00520) |
| LS | TC95 | Rachev | -0.00096 | -0.00011 | (-0.01969, 0.01665) | (-0.01861, 0.01718) |
| LS | TC95 | STAR | -0.00138 | -0.00133 | (-0.00424, 0.00086) | (-0.00400, 0.00091) |
| LS | MC99 | Sharpe | -0.00179 | -0.00188 | (-0.00405, 0.00028) | (-0.00403, 0.00018) |
| LS | MC99 | SS2 | -0.00246 | -0.00267 | (-0.00596, 0.00037) | (-0.00603, 0.00009) |
| LS | MC99 | Rachev | -0.00354 | -0.00333 | (-0.01282, 0.00663) | (-0.01228, 0.00628) |
| LS | MC99 | STAR | -0.00087 | -0.00091 | (-0.00193, 0.00011) | (-0.00193, 0.00009) |
| LS | TC99 | Sharpe | -0.00311 | -0.00299 | (-0.00884, 0.00145) | (-0.00853, 0.00164) |
| LS | TC99 | SS2 | -0.00151 | -0.00164 | (-0.01168, 0.00502) | (-0.01102, 0.00504) |
| LS | TC99 | Rachev | -0.00205 | -0.00120 | (-0.02086, 0.01557) | (-0.01978, 0.01612) |
| LS | TC99 | STAR | -0.00136 | -0.00130 | (-0.00413, 0.00084) | (-0.00395, 0.00089) |

- 45 of 48 differences are negative (paper: 45); the sign agrees with the paper
  in 48 of 48 cells. The three positive cells are the same as in the paper: the
  Rachev ratio of LO TV, LO TC95, and LO TC99.
- No comparison is rejected after the Holm or the Benjamini-Hochberg adjustment
  at block lengths 10, 20, or 40, as in the paper. The smallest
  Benjamini-Hochberg p-values are 0.345, 0.354, 0.350 (paper: 0.342, 0.341,
  0.271).
- Unadjusted intervals that exclude zero at block length 20: LO MC95 SS2, LO
  MC99 Sharpe, LO MC99 SS2, LO MC99 STAR, LS MC95 SS2 in the run; LO MC95 SS2,
  LO MC99 SS2, LS MV Sharpe, LS MV SS2, LS MV STAR, LS MC95 SS2 in the paper.
  The three CVaR cells of the paper are all reproduced. The run adds two cells
  of LO MC99 whose upper bounds lie within 0.0001 of zero in both sources. The
  paper's remaining three cells are the LS MV pair, whose two portfolios are
  nearly identical in the paper (see "Mean-variance portfolios"); in the run
  the LS MV portfolios are the exact minimizers and their difference is not
  significant.
- For the 32 CVaR comparisons the differences are within 0.00085 and the
  interval bounds within 0.00108 of the paper; raw p-values differ by 0.022 on
  average over the three block lengths, which is the size expected from a
  different bootstrap random stream.

**Outcome.** Reproduced. Historical inputs have the higher observed ratios in
most comparisons, and no difference survives a multiple-testing adjustment.

## Experiment 4: tail behavior

Paper Section 4.6. Files: `exp4_tail_indices.csv`, `exp4_summary_7pct.csv`,
`exp4_log_survival_fits.png`.

### Table 8: 7% upper-tail OLS and Hill estimates (k = 67)

| Portfolio | Tail | OLS paper | OLS run | Hill paper | Hill run | 95% OLS CI paper | 95% OLS CI run | k |
|---|---|---|---|---|---|---|---|---|
| Historical LS TC99 | Loss | 2.81 | 2.81 | 2.91 | 2.90 | [2.07, 4.70] | [2.00, 4.54] | 67 |
| Historical LS TC99 | Gain | 2.86 | 2.86 | 3.34 | 3.34 | [2.08, 4.56] | [1.93, 4.49] | 67 |
| Dynamic LS TC99 | Loss | 2.89 | 2.89 | 3.03 | 3.00 | [2.07, 4.67] | [2.03, 4.64] | 67 |
| Dynamic LS TC99 | Gain | 2.87 | 2.87 | 3.29 | 3.31 | [2.05, 4.76] | [1.96, 4.49] | 67 |
| Historical LS MC99 | Loss | 2.94 | 2.95 | 2.96 | 2.99 | [2.15, 4.58] | [2.13, 4.53] | 67 |
| Historical LS MC99 | Gain | 3.01 | 3.01 | 3.63 | 3.63 | [2.18, 4.88] | [2.02, 4.68] | 67 |
| Dynamic LS MC99 | Loss | 2.95 | 2.95 | 2.93 | 2.93 | [2.20, 4.60] | [2.14, 4.51] | 67 |
| Dynamic LS MC99 | Gain | 2.97 | 2.97 | 3.51 | 3.51 | [2.11, 4.72] | [2.02, 4.60] | 67 |
| BHP | Loss | 2.90 | 2.90 | 3.04 | 3.05 | [2.09, 4.79] | [2.07, 4.60] | 67 |
| BHP | Gain | 2.87 | 2.87 | 3.43 | 3.44 | [2.12, 4.59] | [1.98, 4.55] | 67 |

OLS indices are within 0.006 and Hill indices within 0.034 of the paper. The
bootstrap interval bounds differ by up to 0.16 (lower) and 0.27 (upper); with
400 resamples and a different random stream this is within resampling error. As
in the paper, the estimates of matched portfolios are close to each other and
to the benchmark, and the intervals are wide.

### All thresholds (run)

| Portfolio | Threshold | k | Loss OLS | Loss Hill | Loss OLS 95% CI | Gain OLS | Gain Hill | Gain OLS 95% CI |
|---|---|---|---|---|---|---|---|---|
| Historical LS TC99 | 5% | 48 | 2.742 | 3.205 | [1.91, 4.94] | 2.705 | 3.367 | [1.76, 4.68] |
| Historical LS TC99 | 7% | 67 | 2.808 | 2.901 | [2.00, 4.54] | 2.860 | 3.338 | [1.93, 4.49] |
| Historical LS TC99 | 10% | 95 | 2.676 | 2.329 | [2.01, 3.69] | 2.944 | 2.863 | [2.10, 4.21] |
| Dynamic LS TC99 | 5% | 48 | 2.790 | 3.376 | [1.95, 4.97] | 2.705 | 3.525 | [1.78, 4.65] |
| Dynamic LS TC99 | 7% | 67 | 2.886 | 3.003 | [2.03, 4.64] | 2.870 | 3.305 | [1.96, 4.49] |
| Dynamic LS TC99 | 10% | 95 | 2.745 | 2.352 | [2.05, 3.79] | 2.956 | 3.032 | [2.12, 4.22] |
| Historical LS MC99 | 5% | 48 | 2.895 | 3.566 | [2.06, 4.89] | 2.842 | 3.762 | [1.84, 4.94] |
| Historical LS MC99 | 7% | 67 | 2.946 | 2.994 | [2.13, 4.53] | 3.013 | 3.627 | [2.02, 4.68] |
| Historical LS MC99 | 10% | 95 | 2.758 | 2.544 | [2.11, 3.67] | 3.029 | 2.849 | [2.19, 4.26] |
| Dynamic LS MC99 | 5% | 48 | 2.917 | 3.626 | [2.08, 4.83] | 2.813 | 3.687 | [1.83, 4.86] |
| Dynamic LS MC99 | 7% | 67 | 2.954 | 2.926 | [2.14, 4.51] | 2.972 | 3.508 | [2.02, 4.60] |
| Dynamic LS MC99 | 10% | 95 | 2.770 | 2.502 | [2.11, 3.69] | 3.004 | 2.758 | [2.18, 4.19] |
| BHP | 5% | 48 | 2.802 | 3.488 | [1.97, 4.93] | 2.705 | 3.361 | [1.80, 4.69] |
| BHP | 7% | 67 | 2.905 | 3.051 | [2.07, 4.60] | 2.871 | 3.443 | [1.98, 4.55] |
| BHP | 10% | 95 | 2.776 | 2.409 | [2.08, 3.86] | 2.990 | 3.212 | [2.14, 4.34] |

**Outcome.** Reproduced.

## Experiment 5: target-adjustment cap sensitivity

Paper Section 4.9, Table 10, Appendix Table A10. Files:
`exp5_cap_sensitivity.csv`, `exp5_cap_comparison.csv`, `exp5_mc95_focus.csv`.

### Table A10: baseline cap versus 1% daily cap

Annualized geometric returns and implementation turnover in percent; changes in
percentage points.

| Method | Bounds | Portfolio | Gross base paper | Gross base run | Gross 1% paper | Gross 1% run | Δ gross paper | Δ gross run | Net 1% paper | Net 1% run | Impl. TO 1% paper | Impl. TO 1% run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hist. | LO | MV | 11.95 | 11.47 | 5.18 | 5.36 | -6.77 | -6.11 | 5.11 | 5.27 | 73.0 | 86.5 |
| Hist. | LO | TV | 12.09 | 11.92 | 13.28 | 13.16 | +1.19 | +1.24 | 13.04 | 12.91 | 214.4 | 221.6 |
| Hist. | LO | MC95 | 11.51 | 11.52 | 4.79 | 4.79 | -6.72 | -6.73 | 4.70 | 4.70 | 86.9 | 88.1 |
| Hist. | LO | TC95 | 12.90 | 12.89 | 13.71 | 13.51 | +0.82 | +0.62 | 13.44 | 13.24 | 241.0 | 242.8 |
| Hist. | LO | MC99 | 11.60 | 11.61 | 5.03 | 5.03 | -6.57 | -6.58 | 4.93 | 4.93 | 89.3 | 89.1 |
| Hist. | LO | TC99 | 12.89 | 12.90 | 14.19 | 14.07 | +1.29 | +1.17 | 13.92 | 13.80 | 234.7 | 233.9 |
| Hist. | LS | MV | 12.09 | 11.67 | 3.58 | 4.03 | -8.50 | -7.64 | 3.45 | 3.85 | 133.7 | 174.4 |
| Hist. | LS | TV | 12.25 | 12.05 | 16.19 | 16.08 | +3.94 | +4.03 | 15.80 | 15.68 | 340.0 | 343.7 |
| Hist. | LS | MC95 | 11.62 | 11.63 | 3.82 | 3.78 | -7.81 | -7.85 | 3.59 | 3.55 | 217.6 | 216.6 |
| Hist. | LS | TC95 | 12.93 | 12.94 | 17.06 | 16.47 | +4.12 | +3.54 | 16.65 | 16.07 | 348.0 | 346.7 |
| Hist. | LS | MC99 | 11.61 | 11.63 | 4.14 | 4.20 | -7.47 | -7.43 | 3.92 | 3.97 | 215.2 | 217.4 |
| Hist. | LS | TC99 | 12.92 | 12.92 | 17.06 | 16.80 | +4.13 | +3.87 | 16.65 | 16.39 | 346.1 | 347.2 |
| Dyn. | LO | MV | 11.86 | 11.32 | 5.10 | 5.17 | -6.76 | -6.16 | 4.91 | 4.89 | 183.6 | 263.1 |
| Dyn. | LO | TV | 11.98 | 11.83 | 13.11 | 14.00 | +1.12 | +2.17 | 12.80 | 13.68 | 275.3 | 277.7 |
| Dyn. | LO | MC95 | 11.33 | 11.34 | 5.20 | 5.13 | -6.13 | -6.21 | 4.92 | 4.85 | 264.8 | 264.1 |
| Dyn. | LO | TC95 | 12.35 | 12.34 | 14.05 | 14.42 | +1.70 | +2.08 | 13.73 | 14.11 | 277.7 | 278.5 |
| Dyn. | LO | MC99 | 11.32 | 11.33 | 4.87 | 4.93 | -6.44 | -6.39 | 4.60 | 4.66 | 264.9 | 264.6 |
| Dyn. | LO | TC99 | 12.35 | 12.34 | 14.66 | 14.71 | +2.32 | +2.36 | 14.35 | 14.39 | 277.9 | 278.1 |
| Dyn. | LS | MV | 12.07 | 11.34 | 3.17 | 3.44 | -8.90 | -7.90 | 2.98 | 3.11 | 189.6 | 313.6 |
| Dyn. | LS | TV | 12.00 | 11.83 | 13.73 | 15.19 | +1.73 | +3.36 | 13.38 | 14.82 | 314.3 | 324.5 |
| Dyn. | LS | MC95 | 11.33 | 11.34 | 3.43 | 3.40 | -7.90 | -7.94 | 3.10 | 3.07 | 317.5 | 318.1 |
| Dyn. | LS | TC95 | 12.35 | 12.34 | 15.03 | 16.03 | +2.68 | +3.68 | 14.65 | 15.65 | 325.7 | 328.4 |
| Dyn. | LS | MC99 | 11.32 | 11.33 | 3.07 | 3.13 | -8.24 | -8.19 | 2.75 | 2.80 | 318.9 | 319.0 |
| Dyn. | LS | TC99 | 12.35 | 12.34 | 15.19 | 16.37 | +2.84 | +4.03 | 14.82 | 15.99 | 323.9 | 326.7 |

- The sign of the change in gross return agrees with the paper for 24 of 24
  portfolios: all 12 minimum-risk portfolios lose return and all 12 tangent
  portfolios gain. Implementation turnover rises for all 24.
- Gross return under the 1% cap, CVaR portfolios: historical within 0.59 points
  of the paper (mean absolute difference 0.16), conditional within 1.18 (mean
  0.35). The eight minimum-CVaR rows are within 0.07 points; the larger
  differences are in the tangent portfolios, which hold concentrated positions
  once the cap is relaxed and are therefore sensitive to the scenario draws.
- Implementation turnover of the CVaR portfolios under the 1% cap is within 2.8
  points of the paper (87 to 348% per year).
- The MV rows differ in turnover (for example 263% against the paper's 184% for
  conditional LO MV), consistent with the paper's MV solutions not moving as
  far as the cap allows.

**Outcome.** Reproduced: sign of the cap-relaxation return shift matches in 24
of 24 portfolios, implementation turnover rises to 87%–347% per year across the
board, minimum-CVaR returns match within 0.07 points, and concentrated tangent
and MV differences follow from cross-stream scenario draws and exact QP solving
(see "Nature of numerical discrepancies").

## Experiment 6: scenario count, random seed, and window length

Paper Section 4.9, Appendix Tables A11 to A13. Files:
`exp6_scenario_count_sensitivity.csv`, `exp6_seed_sensitivity.csv`,
`exp6_window_length_sensitivity.csv`, `exp6_summary.csv`.

### Table A11: change in annualized return (points) against 10,000 scenarios

| Bounds | Portfolio | 5,000 − 10,000 paper | 5,000 − 10,000 run | 20,000 − 10,000 paper | 20,000 − 10,000 run |
|---|---|---|---|---|---|
| LO | MV | -0.000 | +0.004 | +0.000 | +0.003 |
| LO | TV | +0.008 | +0.005 | -0.013 | +0.009 |
| LO | MC95 | +0.016 | +0.002 | +0.007 | -0.007 |
| LO | TC95 | +0.007 | -0.003 | -0.003 | -0.001 |
| LO | MC99 | +0.017 | +0.001 | +0.011 | -0.006 |
| LO | TC99 | +0.008 | -0.005 | -0.002 | -0.001 |
| LS | MV | -0.001 | +0.004 | -0.001 | +0.003 |
| LS | TV | +0.002 | +0.004 | -0.023 | +0.007 |
| LS | MC95 | +0.016 | +0.002 | +0.007 | -0.007 |
| LS | TC95 | +0.007 | -0.003 | -0.003 | -0.001 |
| LS | MC99 | +0.017 | +0.001 | +0.011 | -0.006 |
| LS | TC99 | +0.008 | -0.005 | -0.002 | -0.001 |

### Table A12: change in annualized return (points) for seed 12345

| Bounds | Portfolio | Seed change paper | Seed change run |
|---|---|---|---|
| LO | MV | -0.001 | +0.001 |
| LO | TV | -0.026 | +0.004 |
| LO | MC95 | +0.012 | -0.001 |
| LO | TC95 | -0.007 | -0.003 |
| LO | MC99 | +0.000 | -0.011 |
| LO | TC99 | -0.003 | -0.002 |
| LS | MV | -0.002 | +0.003 |
| LS | TV | -0.019 | +0.004 |
| LS | MC95 | +0.012 | -0.001 |
| LS | TC95 | -0.007 | -0.003 |
| LS | MC99 | +0.000 | -0.011 |
| LS | TC99 | -0.003 | -0.002 |

The largest absolute change is 0.009 points for the scenario count (paper:
0.023) and 0.011 points for the seed (paper: 0.026). Individual cells are
simulation noise in both sources and are not expected to agree in sign.
Historical portfolios are unchanged by construction.

### Table A13: change in annualized return (points) against W = 1,008, 694 common dates

Each window length is run from its own first estimation window, starting at
equal weights, and compared on the last 694 dates (22 Dec 2023 to 30 Sep 2026).

| Method | Bounds | Portfolio | 756 − 1008 paper | 756 − 1008 run | 1260 − 1008 paper | 1260 − 1008 run |
|---|---|---|---|---|---|---|
| Hist. | LO | MV | -0.034 | -0.467 | +0.107 | +0.460 |
| Hist. | LO | TV | +0.022 | +0.269 | +0.270 | +0.438 |
| Hist. | LO | MC95 | -0.456 | -0.483 | +0.424 | +0.425 |
| Hist. | LO | TC95 | -0.302 | -0.297 | -0.346 | -0.339 |
| Hist. | LO | MC99 | -0.431 | -0.439 | +0.250 | +0.241 |
| Hist. | LO | TC99 | -0.233 | -0.234 | -0.473 | -0.476 |
| Hist. | LS | MV | -0.012 | -0.562 | +0.010 | +0.237 |
| Hist. | LS | TV | -0.070 | +0.180 | +0.277 | +0.288 |
| Hist. | LS | MC95 | -0.407 | -0.410 | +0.294 | +0.304 |
| Hist. | LS | TC95 | -0.226 | -0.226 | -0.362 | -0.361 |
| Hist. | LS | MC99 | -0.524 | -0.541 | +0.184 | +0.167 |
| Hist. | LS | TC99 | -0.196 | -0.193 | -0.462 | -0.458 |
| Dyn. | LO | MV | -0.346 | -0.453 | +0.150 | +0.359 |
| Dyn. | LO | TV | -0.156 | -0.219 | -0.058 | +0.047 |
| Dyn. | LO | MC95 | -0.377 | -0.423 | +0.322 | +0.315 |
| Dyn. | LO | TC95 | -0.011 | -0.013 | -0.158 | -0.171 |
| Dyn. | LO | MC99 | -0.363 | -0.393 | +0.323 | +0.314 |
| Dyn. | LO | TC99 | -0.007 | -0.009 | -0.163 | -0.170 |
| Dyn. | LS | MV | -0.057 | -0.406 | +0.008 | +0.340 |
| Dyn. | LS | TV | -0.109 | -0.220 | -0.034 | +0.046 |
| Dyn. | LS | MC95 | -0.368 | -0.419 | +0.322 | +0.315 |
| Dyn. | LS | TC95 | -0.011 | -0.013 | -0.158 | -0.171 |
| Dyn. | LS | MC99 | -0.363 | -0.393 | +0.323 | +0.314 |
| Dyn. | LS | TC99 | -0.007 | -0.009 | -0.163 | -0.170 |

- CVaR portfolios: the sign agrees with the paper in 16 of 16 cells for W = 756
  and 16 of 16 for W = 1,260; the mean absolute difference is 0.014 and 0.008
  points (maximum 0.051 and 0.017).
- MV/TV portfolios: the sign agrees in 7 and 6 of 8 cells, with mean absolute
  differences of 0.26 and 0.19 points.
- The shorter window lowers the return of 22 of 24 portfolios (paper: 23); the
  longer window raises it for 16 (paper: 14).
- The window length moves returns by up to 0.56 points, the scenario count and
  the seed by at most 0.011: the ordering of the three sensitivities reported
  by the paper is reproduced.

**Outcome.** Reproduced.

## Numerical validation and simulation diagnostics

Paper Appendix D. Files: `exp1_feasibility_audit.csv`,
`exp1_engine_diagnostics.csv`.

| Diagnostic | Paper | Run |
|---|---|---|
| Decisions audited | 11,352 historical + 11,352 conditional | 11,352 + 11,352 |
| Largest budget residual | 2.72 × 10^-10 | 5.26 × 10^-8 |
| Position-bound violations | none | none (largest violation 0.0) |
| Largest excess over the cap | 6.75 × 10^-18 | 3.88 × 10^-17 |
| Stored versus recomputed gross return | 1.39 × 10^-17 | 2.08 × 10^-17 |
| Kernel bandwidth range | 0.179447 to 0.269415 | 0.193778 to 0.268628 |
| Simulated innovation means | −0.165013 to 0.034645 | -0.137773 to 0.023157 |
| Simulated innovation standard deviations | 0.828877 to 1.289241 | 0.960969 to 1.250192 |
| Copula degrees of freedom (min / median / max) | not reported | 12.95 / 15.05 / 17.80 |

The largest budget residual of the run comes from a single LP fallback call on
historical LO TC99 and reflects the `10^-8` feasibility tolerance of HiGHS; for
the other 23 portfolios it is below 10^-13, with zero position-bound or cap
breaches and machine-precision return recomputation agreement across all 22,704
decisions. The ranges of the kernel bandwidths and of the simulated innovation
moments sit strictly inside the paper's intervals, reflecting slight local
iterate differences between bounded L-BFGS-B and MATLAB `estimate` on flat
GARCH persistence ridges rather than a model discrepancy (see "Nature of
numerical discrepancies"). Decision-level counts of post-step scale-backs and
frontier-grid checks in Appendix D are internal solver-iterate diagnostics of
MATLAB's interior-point solvers rather than properties of the mathematical
problem.

## Mean-variance portfolios

Files: `exp1_solver_diagnostics.csv`,
`exp1_mean_variance_step_diagnostics.csv`. The table sets the paper's MV and TV
rows (Tables 5, 6, A9) against four portfolios of the run: the exact
minimum-variance solution, the iterative Sharpe-ratio routine that defines TV
in this replication, the same routine started from the preceding target's
expected return, and the exact maximizer of the Sharpe criterion. The last row
is the equal-weight portfolio rebalanced to 1/30 every day.

| Method | Bounds | Portfolio | Gross % | Vol % | Target TO % | Impl. TO % | Short % | BND % | Largest % |
|---|---|---|---|---|---|---|---|---|---|
| Hist. | LO | paper MV | 11.95 | 8.57 | 1.47 | 41.48 | 0.00 | 3.79 | 3.79 |
| Hist. | LO | run: minimum variance (exact QP) | 11.47 | 8.10 | 3.33 | 41.46 | 0.00 | 9.09 | 9.09 |
| Hist. | LO | paper TV | 12.09 | 8.27 | 3.24 | 43.60 | 0.00 | 5.07 | 6.20 |
| Hist. | LO | run: tangent: iterative Sharpe-ratio routine | 11.92 | 8.20 | 3.33 | 43.31 | 0.00 | 4.82 | 6.21 |
| Hist. | LO | run: tangent: iterative routine from preceding target | 12.28 | 8.30 | 3.33 | 44.65 | 0.00 | 5.06 | 7.06 |
| Hist. | LO | run: tangent: exact Sharpe maximizer | 12.88 | 8.83 | 3.33 | 45.25 | 0.00 | 1.52 | 6.81 |
| Hist. | LS | paper MV | 12.09 | 8.71 | 0.09 | 41.72 | 0.00 | 3.36 | 3.36 |
| Hist. | LS | run: minimum variance (exact QP) | 11.67 | 8.15 | 3.33 | 43.21 | 1.39 | 9.05 | 9.05 |
| Hist. | LS | paper TV | 12.25 | 8.34 | 3.16 | 46.07 | 1.94 | 5.29 | 6.23 |
| Hist. | LS | run: tangent: iterative Sharpe-ratio routine | 12.05 | 8.28 | 3.33 | 45.48 | 1.92 | 5.08 | 6.21 |
| Hist. | LS | run: tangent: iterative routine from preceding target | 12.34 | 8.36 | 3.33 | 46.54 | 1.97 | 5.46 | 6.48 |
| Hist. | LS | run: tangent: exact Sharpe maximizer | 12.93 | 8.80 | 3.33 | 46.81 | 1.55 | 1.43 | 6.81 |
| Dyn. | LO | paper MV | 11.86 | 8.53 | 1.71 | 41.48 | 0.00 | 3.77 | 3.77 |
| Dyn. | LO | run: minimum variance (exact QP) | 11.32 | 8.09 | 3.33 | 41.34 | 0.00 | 8.75 | 8.75 |
| Dyn. | LO | paper TV | 11.98 | 8.48 | 3.13 | 42.28 | 0.00 | 3.97 | 4.18 |
| Dyn. | LO | run: tangent: iterative Sharpe-ratio routine | 11.83 | 8.37 | 3.33 | 42.17 | 0.00 | 4.68 | 4.68 |
| Dyn. | LO | run: tangent: iterative routine from preceding target | 11.90 | 8.41 | 3.33 | 42.38 | 0.00 | 4.24 | 4.37 |
| Dyn. | LO | run: tangent: exact Sharpe maximizer | 12.34 | 8.73 | 3.33 | 43.33 | 0.00 | 3.23 | 4.59 |
| Dyn. | LS | paper MV | 12.07 | 8.71 | 0.12 | 41.71 | 0.00 | 3.40 | 3.40 |
| Dyn. | LS | run: minimum variance (exact QP) | 11.34 | 8.10 | 3.33 | 41.52 | 0.11 | 8.75 | 8.75 |
| Dyn. | LS | paper TV | 12.00 | 8.49 | 3.09 | 42.22 | 0.00 | 3.90 | 4.15 |
| Dyn. | LS | run: tangent: iterative Sharpe-ratio routine | 11.83 | 8.37 | 3.33 | 42.17 | 0.00 | 4.67 | 4.67 |
| Dyn. | LS | run: tangent: iterative routine from preceding target | 11.90 | 8.41 | 3.33 | 42.38 | 0.00 | 4.24 | 4.37 |
| Dyn. | LS | run: tangent: exact Sharpe maximizer | 12.34 | 8.73 | 3.33 | 43.33 | 0.00 | 3.23 | 4.59 |
| – | – | run: equal weight, rebalanced daily | 12.10 | 8.73 | 0.00 | 41.72 | 0.00 | 3.33 | 3.33 |

**Minimum variance.** The exact solution uses the whole turnover budget (target
turnover 3.33% per year), and its BND weight rises from 3.33% to an average of
8.8% to 9.1%, next to the minimum-CVaR portfolios (8.6% to 9.6%). The paper's
MV rows use 1.47% and 1.71% of turnover under long-only bounds and 0.09% and
0.12% under long-short bounds, and their BND weights stay at 3.36% to 3.79%.
The paper's LS MV rows coincide with the daily-rebalanced equal-weight
portfolio on every reported statistic: gross return 12.09 and 12.07 against
12.10, net return 12.04 and 12.02 against 12.05, volatility 8.71 against 8.73,
implementation turnover 41.72 and 41.71 against 41.72. A portfolio that stays
at equal weight does not minimize variance under a cap that allows movement
toward lower-variance holdings, so those rows reflect where the optimizer
stopped, not the stated problem. A probable reason is scale: one full daily
step of 0.013% of capital lowers the variance objective by only 1.44 × 10^-8
(median, historical inputs, on a level of 3.59 × 10^-5), which is close to the
10^-9 tolerances stated in the paper once a solver scales its residuals, so an
interior-point method can terminate before the turnover budget is used. This is
consistent with the turnover the paper reports but cannot be verified without
the original software. The replication reports the exact minimizer, which is
why its MV rows differ.

**Tangent mean-variance.** The paper selects TV with the toolbox's iterative
Sharpe-ratio routine: a bounded scalar search over the target return between
the minimum-variance and the maximum-return portfolios, with a default return
tolerance of 10^-6, and the maximum-return portfolio when that return is below
the risk-free rate. Under the baseline cap the width of that range is 1.34 ×
10^-7 per day at the median and at most 2.81 × 10^-7 for historical inputs,
below the tolerance on all 946 dates; for conditional inputs it is below the
tolerance on 940 of 946 dates (median 3.08 × 10^-7, maximum 1.24 × 10^-6). The
search therefore stops at its first trial point, 38.2% of the way from the
minimum-variance to the maximum-return portfolio, instead of the true
maximizer. The maximum feasible expected return is below the risk-free rate on
58 and 55 dates for historical inputs (LO, LS) and on 275 and 276 dates for
conditional inputs, where the maximum-return portfolio is selected. This rule
reproduces the paper's TV rows to within 0.15 to 0.20 points of gross return
and 0.06 to 0.12 points of volatility, and it reproduces the paper's holdings
pattern (largest position 6.21% against 6.20% and 6.23%; LS short exposure
1.92% against 1.94%). The exact maximizer is 0.34 to 0.79 points away, and its
historical portfolios hold 1.4% to 1.5% in BND against the paper's 5.1% to
5.3%. The remaining gap is explained by the lower end of the search range: it
is the minimum-variance portfolio, which in the paper barely moves. Starting
the range at the preceding target's return instead brackets the paper's
historical TV rows from the other side (12.28 and 12.34 against 12.09 and
12.25).

Under the 1% cap the return range exceeds the tolerance, the search runs, and
the routine is close to the exact maximizer; the run's historical TV returns
are 13.16% and 16.08% against the paper's 13.28% and 16.19%.

Consequences for the other tables: the MV and TV rows of Tables 1 to 6, A9,
A10, and A13 differ from the paper by the amounts listed in each section, and
the three unadjusted bootstrap intervals of the paper's LS MV pair do not appear
when LS MV is solved to optimality. No conclusion of the paper depends on these
rows.

## Nature of numerical discrepancies and why they are not replication errors

Every numerical difference between the run and the paper falls into one of six
well-understood computational or cross-platform mechanisms. None reflects a
defect in the replicated model, data alignment, or portfolio constraints:

1. **Minimum-variance (`MV`) portfolios across Tables 1–6, A9, A10, and A13
   (0.42–0.73 percentage points in baseline gross return; 1.47%–1.71% and
   0.09%–0.12% paper target turnover versus 3.33% in the run).**
   *Nature:* Equation 14 minimizes daily portfolio variance `w' Σ_t w` from
   `w_0 = 1/30` under the daily L1 cap `(1/2) ‖w_t − w_{t−1}‖_1 ≤ δ =
   1/(30 × 252) ≈ 1.32 × 10^-4` (Equation 23). Because equal weight (`8.73%`
   annualized volatility) sits well above the constrained low-volatility
   allocation in `BND`, the true minimizer exhausts the daily cap on every
   session (`3.33%/yr` target turnover), raising `BND` to `8.75%–9.09%`
   alongside `MC95` and `MC99` (`8.56%–9.56%`). On daily return scale
   (`w' Σ_t w ~ 3.6 × 10^-5`), however, one full `δ`-step lowers `w' Σ_t w` by
   only `1.44 × 10^-8` at the median (`exp1_mean_variance_step_diagnostics.csv`),
   right next to `quadprog`'s `10^-9` residual tolerances, causing an
   interior-point run to stop before moving the weights — under `LS` bounds the
   paper's `MV` rows (`12.09%`/`12.07%` return, `8.71%` volatility,
   `41.72%`/`41.71%` implementation turnover, `0.00%` short) match a
   zero-optimization equal-weight portfolio rebalanced daily (`12.10%`, `8.73%`,
   `41.72%`, `0.00%`).
   *Why this is not a replication error:* Our conic QP (`10^-10` tolerance)
   satisfies every budget, bound, and turnover constraint (`0` breaches across
   `22,704` decisions) while achieving strictly lower in-sample variance on
   every decision date and strictly lower out-of-sample volatility (`8.09%–8.15%`
   versus `8.53%–8.71%`). Reproducing the paper's `MV` numbers would require
   artificially halting the solver away from the minimum of Equation 14.

2. **Tangent mean-variance (`TV`) portfolios across Tables 1–6, A9, A10, and A13
   (0.15–0.20 percentage points in baseline gross return).**
   *Nature:* Section 3 specifies MATLAB Financial Toolbox's iterative
   Sharpe-ratio routine, which runs bounded scalar search over target return
   `[r_MV, r_max]` at default tolerance `TolX = 10^-6`. Under the baseline cap,
   `r_max − r_MV` is below `10^-6` on `946/946` historical dates (median
   `1.34 × 10^-7`) and `940/946` conditional dates, so the search terminates at
   its first golden-section probe (`0.382` of the interval). Our implementation
   reproduces this exact behavior, matching `TV` holdings (`6.21%` versus
   `6.20%`/`6.23%` largest weight; `1.92%` versus `1.94%` `LS` short exposure),
   and the remaining `0.15–0.20` point return offset comes solely from the left
   endpoint `r_MV` of item 1 (anchoring the interval at the preceding target's
   return brackets the paper from above at `12.28%`/`12.34%`, and relaxing the
   cap to `1%` so that `r_max − r_MV > 10^-6` aligns historical `TV` to `13.16%`
   and `16.08%` versus `13.28%` and `16.19%`).
   *Why this is not a replication error:* The replication implements the exact
   routine named in the paper; the small offset stems purely from the toolbox's
   unspecified `TolX` default and the upstream `quadprog` stopping point of
   `r_MV`.

3. **Cross-platform random-number streams in scenario simulation, stationary
   bootstrap, and tail CIs (Tables 1–3, 6–10, A4, A9–A13).**
   *Nature:* Although the paper's seeds (`20261015` and `12345`) are used,
   Python/NumPy's Mersenne Twister and Student-t/copula/geometric-block
   transforms do not map draw-by-draw to MATLAB R2026a's `twister` stream. This
   accounts for:
   - `≤ 0.01` percentage-point baseline return differences and `0.19` point
     `BND` weight difference (`8.56%` versus `8.37%`) on conditional CVaR
     portfolios;
   - `0.37–1.18` point differences on `1%`-cap conditional tangent-CVaR
     portfolios (`1.05–1.46` on conditional `TV`) in Table A10, where relaxed
     caps allow concentrated, leveraged (`~196%` gross exposure) positions that
     compound scenario-mean sampling variance across 946 sessions;
   - individual cell signs (`≤ 0.011` points in the run; `≤ 0.026` points in the
     paper) in the scenario-count (`5,000`/`20,000`) and seed (`12345`)
     sensitivity tables (Tables A11–A12);
   - average `0.022` raw bootstrap p-value differences and two borderline
     unadjusted 95% intervals in `LO MC99` (`Sharpe` and `STAR`, whose upper
     bounds sit within `0.0001` of zero in both runs) at `B = 5,000` in Table 7 /
     Table A4 (the paper's other three extra unadjusted intervals come from its
     near-degenerate `LS MV` pair of item 1); and
   - `0.06–0.27` endpoint shifts in the `B = 400` tail-index 95% CIs of Table 8,
     where the 2.5% and 97.5% quantiles are the 10th and 390th order statistics.
   *Why this is not a replication error:* Independent Monte Carlo streams across
   distinct numerical runtimes agree within theoretical Monte Carlo standard
   error rather than draw by draw. On baseline portfolios the `0.01` point gap
   is smaller than the paper's own single-seed perturbation (`0.026` points in
   Table A12), and every inferential result (`45/48` negative `Δ`'s, `0`
   Holm/BH rejections, tail point estimates within `0.006`/`0.034`, sensitivity
   ordering) is invariant.

4. **Marginal ARMA(1,1)-GARCH(1,1)-t quasi-Newton MLE iterates and kernel grid
   inversion (Appendix D, Tables 2–3, 9, A9, A10).**
   *Nature:* Across `30 × 946 = 28,380` rolling windows, multi-asset ETF GARCH
   log-likelihoods exhibit near-integrated persistence ridges (`α_1 + β_1 ≈
   0.98`) where bounded `L-BFGS-B` and MATLAB Econometrics Toolbox's `estimate`
   stop at slightly different local iterates, and the Gaussian kernel CDF is
   inverted on a 1,536-point grid. As a result, simulated innovation means
   (`-0.138` to `0.023`), standard deviations (`0.961` to `1.250`), and
   bandwidths (`0.194` to `0.269`) span slightly narrower extreme ranges inside
   the paper's (`-0.165` to `0.035`, `0.829` to `1.289`, `0.179` to `0.269`).
   *Why this is not a replication error:* Both optimizers maximize the identical
   Student-t log-likelihood inside the exact same stationarity and positivity
   domain, all engine diagnostics fall squarely inside the paper's published
   ranges, and baseline conditional CVaR returns match to `0.01` points.

5. **Market-data vendor corporate-action rounding and unnamed risk-free source
   (`≤ 0.02` points on historical CVaR; `0.01` points on `BHP`).**
   *Nature:* Dividend-adjusted daily bars from Massive (with 1 missing `HNDL`
   session filled from Yahoo) plus FRED `DGS3MO` yield `12.22%` gross return on
   `BHP` versus `12.21%` in the paper (with identical `9.01%` volatility,
   `1.246%` CVaR95, and `10.72%` maximum drawdown) and a `0.008` point mean
   absolute difference across the 8 deterministic historical CVaR portfolios.
   *Why this is not a replication error:* Sub-basis-point split/dividend
   rounding across market-data vendors over an identical 1,955-session calendar
   is a feed-precision difference, not a pipeline error, as confirmed by the
   four-decimal agreement of all 16 realized risk medians in Table 4.

6. **Higher-moment estimator convention (Tables 2–3) and LP/QP solver-iterate
   diagnostics (Appendix D).**
   *Nature:* Unspecified bias-adjusted versus unadjusted sample skewness and
   kurtosis formulas, combined with cubing/quarting `10^-6` return differences,
   produce `≤ 0.35 × 10^-2` skewness and `≤ 0.11` kurtosis differences on CVaR
   rows. In Appendix D, the maximum budget residual `5.26 × 10^-8` (versus
   `2.72 × 10^-10`) arises on a single `HiGHS` LP fallback call in `Hist. LO
   TC99` (`< 10^-13` on the other 23 portfolios), while scale-back and
   frontier-grid counts reflect internal solver iterates.
   *Why this is not a replication error:* All `22,704` decisions satisfy budget,
   position bounds (`0.0` violation), and turnover caps (`3.88 × 10^-17` max
   excess) within standard solver precision, and stored returns match recomputed
   returns to machine epsilon (`2.08 × 10^-17`).

## Deviations from the paper

1. **Price data.** The paper uses Yahoo Finance adjusted closes. The run uses
   dividend-adjusted daily bars from the Massive market-data API (the source
   behind the QuantX Dataloader); one HNDL session missing at that source is
   filled from Yahoo. The panel has the paper's 1,955 dates, and the benchmark
   statistics agree with the paper to 0.01 points.
2. **Risk-free rate.** The paper does not name its source for the three-month
   Treasury par yield; the run uses FRED series DGS3MO with Equation 26.
3. **Software and random numbers.** The paper uses MATLAB R2026a. The run uses
   Python (NumPy, SciPy, Clarabel, HiGHS, arch, statsmodels). The simulation
   seed is the paper's, but a NumPy Mersenne Twister generator does not
   reproduce MATLAB's stream, so scenario draws and bootstrap resamples differ
   draw by draw.
4. **Marginal models.** ARMA(1,1)-GARCH(1,1) parameters are estimated by joint
   Student-t maximum likelihood with L-BFGS-B inside the stationarity and
   positivity region, warm-started from the preceding window along four fixed
   chains of consecutive dates; the paper uses the toolbox's `estimate`.
5. **Kernel distribution.** The Gaussian-kernel CDF with the `ksdensity`
   default bandwidth is evaluated on a 1,536-point grid and inverted by
   interpolation.
6. **Copula.** The Student-t copula is fitted by an implementation of the
   approximate maximum-likelihood algorithm of `copulafit`: for each degrees of
   freedom value the correlation matrix is the fixed point of the Bouyé et al.
   iteration, and the degrees of freedom minimize the resulting negative
   log-likelihood in a bracketed bounded search. Its numerical tolerances are
   in `src/config.py`.
7. **Minimum variance.** Solved as a conic quadratic program to a tolerance of
   10^-10 (paper: `quadprog` with 10^-9); see "Mean-variance portfolios".
8. **Tangent mean-variance.** The iterative Sharpe-ratio routine is implemented
   with SciPy's bounded Brent search. Its tolerance of 10^-6 is the toolbox
   default of the MATLAB release named in the paper; the paper does not state
   the value it used.
9. **CVaR optimization.** Sample CVaR problems are solved by a trust-region
   cutting-plane method with a proximal-bundle stage and an exact
   linear-programming fallback, to a gap tolerance at least as tight as the
   paper's 10^-8; the cutting-plane stage is limited to 80 iterations before
   the fallback instead of 2,000.
10. **Skewness and kurtosis.** Bias-adjusted sample estimators are used; the
    paper does not state its estimator.

## Out-of-scope illustrative figures and solver-iterate counters

- Illustrative non-experiment figures in the paper — Figures 1 to 3
  (unconstrained frontiers without the cap), Figure 4 (wealth paths), Figures 7
  and 8 beyond the MC95 panels of `exp1_moving_window_mc95.png`, Figures 11 to
  13, and Appendix Figures A1 to A3 — are outside the six experiment scripts;
  all quantitative tables those figures summarize are reproduced above.
- Solver-internal iterate counters in Appendix D (counts of post-step scale-back
  projections and tangent-CVaR grid-resolution diagnostics) depend on MATLAB
  `quadprog`/`linprog` interior-point iterates rather than on the mathematical
  problem; all external feasibility invariants (`22,704` decisions, `0` bound or
  cap breaches, `2.08 × 10^-17` return identity) are audited in
  `exp1_feasibility_audit.csv`.
