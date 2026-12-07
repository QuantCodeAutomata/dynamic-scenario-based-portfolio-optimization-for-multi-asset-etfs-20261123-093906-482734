"""Module-level configuration for the Dynamic Scenario-Based Portfolio
Optimization for Multi-Asset ETFs replication.

Every constant below is annotated with its meaning, unit, and the paper
section/equation it comes from (or "not specified in the paper" when the
paper leaves it open). Parameters that define the method (window length,
scenario distributional family, risk levels, caps) are never reduced for
runtime; only scalable repetition counts (scenario draws, bootstrap
resamples, frontier grid density, number of out-of-sample sessions) have a
paper value and an executed value, selected automatically unless the
corresponding experiment is run with --full.
"""

# ---------------------------------------------------------------------------
# Universe (paper Appendix Table A1)
# ---------------------------------------------------------------------------
ETF_TICKERS = [
    "VT", "VTI", "ACWI", "ACWX", "SUSA", "ROUS", "IYG", "BND", "FPE", "BYLD",
    "NTSX", "GAL", "MDIV", "AOM", "AOR", "INKM", "HNDL", "ALTY", "IYLD", "CVY",
    "PDBC", "QAI", "HDG", "MNA", "RAAX", "RLY", "SRET", "YYY", "GAA", "GMOM",
]  # 30 U.S.-listed ETFs, paper Table A1
N_ASSETS = len(ETF_TICKERS)  # N = 30, paper Section 2

# ---------------------------------------------------------------------------
# Sample period (paper Section 2)
# ---------------------------------------------------------------------------
SAMPLE_START = "2018-12-19"  # inclusive first price date, paper Section 2
SAMPLE_END_EXCLUSIVE = "2026-10-01"  # exclusive; last session used is 2026-09-30, paper Section 2
IDENTITY_DATE = "2026-09-30"  # point-in-time universe snapshot date for the Dataloader (not specified in the paper)

# ---------------------------------------------------------------------------
# Estimation window and decision structure (paper Sections 2-3)
# ---------------------------------------------------------------------------
W_PAPER = 1008  # daily returns in the moving estimation window, paper Section 2
HOLD = 1  # one-observation holding period; the window advances daily, paper Section 3

# Target-adjustment cap (paper Eq. 23): (1/2)||w_t - w_{t-1}||_1 <= DELTA
DELTA_BASELINE = 1.0 / (N_ASSETS * 252)  # baseline cap per decision, paper Section 3
DELTA_RELAXED = 0.01  # 1% daily allowance of the cap sensitivity analysis, paper Sections 3 and 4.9

W0 = 1.0 / N_ASSETS  # equal-weight starting allocation, paper Section 3

# Investment bounds (paper Eqs. 20-21)
BOUNDS_LO = (0.0, 1.0)  # long-only: 0 <= w_i <= 1
BOUNDS_LS = (-1.0 / N_ASSETS, 1.0 + 1.0 / N_ASSETS)  # limited long-short

# Portfolio objectives evaluated at every decision date (paper Section 3)
OBJECTIVES = ["MV", "TV", "MC95", "TC95", "MC99", "TC99"]
CVAR_ALPHA = {"MC95": 0.95, "TC95": 0.95, "MC99": 0.99, "TC99": 0.99}

# Numerical cap overshoots <= this value are scaled back, paper Section 3 and Appendix D
CAP_OVERSHOOT_TOL = 1e-6
CAP_BREACH_TOL = 1e-12  # floating-point allowance when counting cap breaches, paper Table 5 (not specified in the paper)

# ---------------------------------------------------------------------------
# Conditional scenario engine: ARMA(1,1)-GARCH(1,1)-t + kernel CDF + Student-t
# copula (paper Section 3, Eqs. 3-13, and Appendix D)
# ---------------------------------------------------------------------------
S_PAPER = 10_000  # joint pseudo-uniform scenario draws per decision date, paper Section 3
EPSILON_CLIP = 1e-6  # clipping of pseudo-observations to the open unit interval, paper Eq. 8
SIMULATION_SEED_PAPER = 20261015  # Mersenne Twister seed fixed before the moving-window loop, paper Appendix D
SIMULATION_SEED_ALT = 12345  # alternate seed of the seed-sensitivity check, paper Table A12

# Student-t copula approximate maximum likelihood (paper Section 3: copulafit
# with approximate maximum likelihood); numerical settings of that routine
COPULA_NU_LOWER = 1.0 + 1e-6  # lower limit of the degrees-of-freedom search (not specified in the paper)
COPULA_NU_BRACKET_START = 5.0  # first trial point of the upward bracketing search (not specified in the paper)
COPULA_NU_XTOL = 1e-6  # termination tolerance of the bounded search over nu (not specified in the paper)
COPULA_RHO_TOL = 1e-8  # relative tolerance of the correlation fixed-point iteration (not specified in the paper)
COPULA_RHO_MAXITER = 100  # maximum fixed-point iterations per nu (not specified in the paper)

# ---------------------------------------------------------------------------
# Tangent-portfolio selection (paper Section 3)
# ---------------------------------------------------------------------------
FRONTIER_CANDIDATES_PAPER = 20  # requested frontier candidates for tangent-CVaR selection, paper Section 3
TV_SEARCH_TOLERANCE = 1e-6  # return tolerance of the iterative Sharpe-ratio search, the toolbox default (not specified in the paper)

# ---------------------------------------------------------------------------
# Optimization tolerances (paper Section 3)
# ---------------------------------------------------------------------------
MV_TOLERANCE = 1e-9  # mean-variance optimality / constraint tolerance, paper Section 3
CVAR_MAX_ITER = 2000  # CVaR cutting-plane maximum iterations, paper Section 3
CVAR_TOLERANCE = 1e-8  # CVaR absolute/relative gap tolerance, paper Section 3

# ---------------------------------------------------------------------------
# Transaction costs and turnover (paper Section 4.4, Eq. 29)
# ---------------------------------------------------------------------------
TRANSACTION_COST_RATE = 0.001  # 10 basis points per unit of one-way implementation turnover

# ---------------------------------------------------------------------------
# Reward-risk ratios and tails (paper Section 4.1)
# ---------------------------------------------------------------------------
RACHEV_STAR_TAIL_P = 0.05  # tail probability used in Rachev 95/95 and STAR 95 (TM_0.05)

# ---------------------------------------------------------------------------
# Moving-window risk diagnostics (paper Section 4.3)
# ---------------------------------------------------------------------------
RISK_WINDOW_PAPER = 252  # overlapping moving-window length for variance/VaR/CVaR and ratios
RISK_WINDOW_RUN = 252  # executed moving-window length (paper RISK_WINDOW_PAPER = 252)

# ---------------------------------------------------------------------------
# Paired stationary-bootstrap inference (Experiment 3, paper Section 4.5)
# ---------------------------------------------------------------------------
BOOTSTRAP_BLOCK_LENGTHS = [10, 20, 40]  # expected block lengths (sessions), paper Section 4.5
BOOTSTRAP_B_PAPER = 5000  # bootstrap resamples per block length, paper Section 4.5
BOOTSTRAP_SEED = 12345  # bootstrap random seed, paper Section 4.5
BOOTSTRAP_ALPHA = 0.05  # family-wise / false-discovery significance level, paper Table A4

# ---------------------------------------------------------------------------
# Tail analysis (Experiment 4, paper Section 4.6)
# ---------------------------------------------------------------------------
TAIL_THRESHOLDS = [0.05, 0.07, 0.10]  # upper-tail fractions of the out-of-sample returns
TAIL_BOOTSTRAP_BLOCK_LENGTH = 20  # expected block length for the OLS tail-index CI
TAIL_BOOTSTRAP_B_PAPER = 400  # stationary-bootstrap resamples for the OLS tail-index CI

# ---------------------------------------------------------------------------
# Executed configuration
# ---------------------------------------------------------------------------
# All six experiments run at the paper's full configuration (946 sessions,
# S = 10,000), so every _RUN setting equals its _PAPER value.
N_EVAL_PAPER = 946  # paper out-of-sample sessions, Eq. 27
N_EVAL_RUN = 946  # executed out-of-sample sessions for Experiments 1-4 (paper N_EVAL_PAPER = 946)

S_RUN = 10_000  # executed scenario draws per decision date (paper S_PAPER = 10,000)
FRONTIER_CANDIDATES_RUN = 20  # executed tangent-CVaR frontier candidates (paper = 20)

BOOTSTRAP_B_RUN = 5000  # executed paired-bootstrap resamples (paper BOOTSTRAP_B_PAPER = 5000)
TAIL_BOOTSTRAP_B_RUN = 400  # executed OLS tail-index bootstrap resamples (paper = 400)

# Experiment 5 (target-adjustment cap sensitivity, paper Section 4.9 / Table A10)
N_EVAL_RUN_EXP5 = 946  # executed sessions (paper = 946)

# Experiment 6 (scenario count / seed / window length, paper Section 4.9 / Tables A11-A13)
N_EVAL_RUN_EXP6 = 946  # executed sessions for scenario-count and seed checks (paper = 946)
N_EVAL_PAPER_EXP6C = 694  # common out-of-sample sessions across W in {756, 1008, 1260}, paper Table A13
N_EVAL_RUN_EXP6C = 694  # executed common sessions for the window-length check (paper = 694)
SCENARIO_COUNTS_PAPER = [5_000, 10_000, 20_000]  # paper Table A11
SCENARIO_COUNTS_RUN = [5_000, 10_000, 20_000]  # executed scenario counts (paper = same)
WINDOW_LENGTHS_PAPER = [756, 1008, 1260]  # paper Table A13
WINDOW_LENGTHS_RUN = [756, 1008, 1260]  # window length is method-defining: not reduced
