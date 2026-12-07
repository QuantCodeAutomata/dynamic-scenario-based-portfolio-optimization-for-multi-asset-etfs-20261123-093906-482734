# Dynamic Scenario-Based Portfolio Optimization for Multi-Asset ETFs

Replication of Mensah, A. A., Jaffri, A. M., Appiah, N., Lindquist, W. B.,
Rachev, S. T., and Fabozzi, F. J. (2026), *Dynamic Scenario-Based Portfolio
Optimization for Multi-Asset ETFs*, arXiv:2611.16540v2 [q-fin.RM].

The paper builds 24 baseline portfolios for 30 U.S.-listed ETFs by combining
two return-input methods (a historical moving-window empirical distribution
and a conditional ARMA(1,1)-GARCH(1,1)-t + Student-t-copula scenario
simulation), two investment-bound regimes (long-only and limited long-short),
and six portfolio objectives (minimum-variance, tangent mean-variance,
minimum-CVaR 95/99, tangent-CVaR 95/99), rebalanced daily over a moving
estimation window with a target-adjustment turnover cap. This repository
reproduces all six experiments: the full-sample reward-risk comparison, the
turnover/transaction-cost analysis, the paired bootstrap inference on
historical-vs-conditional differences, the tail-decay analysis, and two
sensitivity analyses (target-adjustment cap; scenario count, seed, and
estimation-window length).

## Layout

- `src/` — shared library: configuration (`config.py`), data-panel construction
  (`returns.py`), the ARMA-GARCH-copula scenario engine
  (`copula_scenarios.py`), the portfolio optimizers (`optimization.py`:
  minimum variance, the iterative Sharpe-ratio routine for the tangent
  mean-variance portfolio, and cutting-plane CVaR optimizers), the
  rolling-window backtest engine (`backtest.py`), reward-risk/turnover/cost
  metrics (`metrics.py`), the paired stationary-bootstrap inference
  (`bootstrap.py`), and the tail-decay analysis (`tail.py`).
- `exp/` — one script per experiment (`exp1.py` through `exp6.py`), calling
  only the `src/` API.
- `data/` — `data_loader.py` loads dividend-adjusted OHLCV bars for the 30 ETFs
  from QuantX Dataloader or Massive and the U.S. three-month Treasury par
  yield (`DGS3MO`) from FRED. Input series are not distributed with the
  package; downloaded data stay in the ignored `data/cache/`.
- `tests/` — unit tests on synthetic/small fixtures, plus `market_data`-marked
  tests on a cached real-data slice.
- `results/` — tables (CSV), figures (PNG), logs, and `RESULTS.md` written by
  the experiment scripts.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in MASSIVE_API_KEY; add DATALOADER_API_KEY to use QuantX
```

The first experiment run needs network access and a Massive API key to
populate the local data cache. Synthetic tests need neither.

## Tests

```bash
python -m pytest -m "not market_data"   # synthetic unit tests, no network
python -m pytest                         # real-data tests skip without a Massive API key
```

## Experiments

All six experiments execute at the paper's full configuration by default
(`946` out-of-sample sessions, `694` common sessions in Experiment 6c,
`S = 10,000` scenarios, `20` frontier candidates, and `5,000` / `400`
bootstrap resamples; `--full` is also accepted for explicitness):

```bash
python -m exp.exp1   # baseline construction, full-sample comparison, and Appendix-D numerical diagnostics
python -m exp.exp2   # turnover, implementation, concentration, and transaction-cost analysis
python -m exp.exp3   # paired stationary-bootstrap inference
python -m exp.exp4   # tail-decay / Pareto-approximation analysis
python -m exp.exp5   # target-adjustment cap sensitivity (baseline vs 1%)
python -m exp.exp6   # scenario count / seed / estimation-window sensitivity
```

`./reproduce.sh` runs the test suite and every experiment in this order. The
first run fits the conditional model for every decision date and stores the
fits and backtests in `data/cache/`; later runs reuse them. On a four-core
machine the six experiments take about one hour from an empty cache.

See `AGENTS.md` for repository conventions and `results/RESULTS.md` for the
realized numbers, their comparison with the paper, and every deviation.
