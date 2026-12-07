"""Rolling-window portfolio construction and evaluation engine (paper Sections
2-3). Shared by every experiment: the 24 baseline portfolios (2 return-input
methods x 2 investment bounds x 6 objectives), the buy-and-hold benchmark,
every sensitivity variant (cap, scenario count, seed, window length), and the
solver diagnostics are all produced by calling :func:`run_backtest` with
different arguments, never by a private per-experiment loop.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
import os
from pathlib import Path
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from src.config import (
    BOUNDS_LO,
    BOUNDS_LS,
    CVAR_ALPHA,
    DELTA_BASELINE,
    DELTA_RELAXED,
    ETF_TICKERS,
    FRONTIER_CANDIDATES_PAPER,
    FRONTIER_CANDIDATES_RUN,
    IDENTITY_DATE,
    N_ASSETS,
    N_EVAL_PAPER,
    N_EVAL_PAPER_EXP6C,
    N_EVAL_RUN,
    N_EVAL_RUN_EXP5,
    N_EVAL_RUN_EXP6,
    N_EVAL_RUN_EXP6C,
    OBJECTIVES,
    S_PAPER,
    S_RUN,
    SAMPLE_END_EXCLUSIVE,
    SAMPLE_START,
    SIMULATION_SEED_PAPER,
    TV_SEARCH_TOLERANCE,
    W_PAPER,
)
from src.copula_scenarios import (
    ConditionalFit,
    fit_conditional_model,
    sample_conditional_scenarios,
)
from src.optimization import (
    _max_feasible_return_portfolio,
    equal_weight,
    max_sharpe_mean_variance,
    min_cvar,
    min_variance,
    tangent_cvar,
    tangent_mean_variance,
    tangent_mean_variance_from_previous_target,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
CACHE_VERSION = "v2"  # bump whenever the scenario engine or an optimizer changes
N_FIT_CHUNKS = 4  # fixed number of warm-start chains, independent of the CPU count

BOUND_MAP = {"LO": BOUNDS_LO, "LS": BOUNDS_LS}
# Diagnostic objectives outside the paper's six (paper Section 3, Eq. 16):
# "TVX" is the exact maximizer of the Sharpe criterion; "TVP" is the iterative
# routine with its search range starting at the preceding target's return.
DIAGNOSTIC_OBJECTIVE_EXACT_TV = "TVX"
DIAGNOSTIC_OBJECTIVE_PREVIOUS_TARGET_TV = "TVP"
DIAGNOSTIC_OBJECTIVES = (DIAGNOSTIC_OBJECTIVE_EXACT_TV, DIAGNOSTIC_OBJECTIVE_PREVIOUS_TARGET_TV)


@dataclass
class BacktestResult:
    weights: dict  # (method, bound, objective) -> DataFrame (decision_date x ticker)
    returns: dict  # (method, bound, objective) -> Series (realized gross return, indexed by eval date)
    bhp_returns: pd.Series
    risk_free: pd.Series
    eval_dates: pd.DatetimeIndex
    decision_dates: pd.DatetimeIndex


def _solve_one(
    objective: str,
    mean: np.ndarray,
    cov: np.ndarray,
    scenarios: np.ndarray,
    rf: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    frontier_candidates: int,
) -> np.ndarray:
    if objective == "MV":
        return min_variance(cov, w_prev, bounds, delta)
    if objective == "TV":
        return tangent_mean_variance(mean, cov, rf, w_prev, bounds, delta, TV_SEARCH_TOLERANCE)
    if objective == DIAGNOSTIC_OBJECTIVE_EXACT_TV:
        return max_sharpe_mean_variance(mean, cov, rf, w_prev, bounds, delta, frontier_candidates)
    if objective == DIAGNOSTIC_OBJECTIVE_PREVIOUS_TARGET_TV:
        return tangent_mean_variance_from_previous_target(
            mean, cov, rf, w_prev, bounds, delta, TV_SEARCH_TOLERANCE
        )
    if objective in ("MC95", "MC99"):
        alpha = CVAR_ALPHA[objective]
        return min_cvar(scenarios, alpha, w_prev, bounds, delta)
    if objective in ("TC95", "TC99"):
        alpha = CVAR_ALPHA[objective]
        return tangent_cvar(scenarios, alpha, rf, w_prev, bounds, delta, frontier_candidates)
    raise ValueError(f"unknown objective {objective}")


def buy_and_hold_returns(price_panel: pd.DataFrame, eval_dates: pd.DatetimeIndex) -> pd.Series:
    """Equal-weighted (1/N) buy-and-hold benchmark, no rebalancing, initial
    wealth USD 100 (paper Section 2, benchmark)."""
    n_cols = price_panel.shape[1]
    w_eq = 1.0 / n_cols
    start_idx = price_panel.index.get_loc(eval_dates[0]) - 1
    prices = price_panel.iloc[start_idx:].loc[:, :]
    shares = (100.0 * w_eq) / prices.iloc[0]
    wealth = (prices * shares).sum(axis=1)
    bhp_ret = wealth.pct_change().dropna()
    return bhp_ret.loc[eval_dates]


def _fit_conditional_chunk(args: tuple) -> list[tuple[pd.Timestamp, ConditionalFit]]:
    returns_values, columns, index_values, W, positions = args
    out: list[tuple[pd.Timestamp, ConditionalFit]] = []
    prev_fit: ConditionalFit | None = None
    for pos in positions:
        win_df = pd.DataFrame(returns_values[pos - W + 1 : pos + 1], columns=columns)
        fit = fit_conditional_model(win_df, prev_fit=prev_fit)
        prev_fit = fit
        out.append((pd.Timestamp(index_values[pos]), fit))
    return out


def _get_cached_conditional_fits(
    returns: pd.DataFrame, W: int, decision_positions: list[int], use_cache: bool = True
) -> list[ConditionalFit]:
    """Fit (or load from disk cache) one ConditionalFit per decision position."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"cond_fits_W{W}_C{returns.shape[1]}_{CACHE_VERSION}.pkl"
    fit_map: dict[pd.Timestamp, ConditionalFit] = {}
    if use_cache and cache_file.exists():
        try:
            with open(cache_file, "rb") as fh:
                fit_map = pickle.load(fh)
        except Exception:
            fit_map = {}

    missing_positions = [
        pos for pos in decision_positions if pd.Timestamp(returns.index[pos]) not in fit_map
    ]
    if missing_positions:
        vals = returns.to_numpy(copy=True)
        cols = list(returns.columns)
        idx_vals = list(returns.index)
        # The marginal fits are warm-started along each chunk, so the chunk
        # boundaries are fixed here and never depend on the machine.
        n_chunks = N_FIT_CHUNKS if len(missing_positions) >= 8 else 1
        chunks = [list(c) for c in np.array_split(missing_positions, n_chunks) if len(c) > 0]
        n_workers = min(os.cpu_count() or 1, len(chunks))
        if n_workers <= 1:
            chunk_results = [_fit_conditional_chunk((vals, cols, idx_vals, W, ch)) for ch in chunks]
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                chunk_results = list(
                    pool.map(_fit_conditional_chunk, [(vals, cols, idx_vals, W, ch) for ch in chunks])
                )
        for pairs in chunk_results:
            for ts, fit in pairs:
                fit_map[ts] = fit

        if use_cache:
            with open(cache_file, "wb") as fh:
                pickle.dump(fit_map, fh, protocol=pickle.HIGHEST_PROTOCOL)

    return [fit_map[pd.Timestamp(returns.index[pos])] for pos in decision_positions]


def _run_portfolio_worker(args: tuple) -> dict:
    (
        assigned_keys,
        returns_values,
        rf_decision_values,
        decision_positions,
        W,
        S,
        delta,
        seed,
        frontier_candidates,
        cond_fits_or_path,
    ) = args

    n_assets = returns_values.shape[1]
    need_cond = any(k[0] == "conditional" for k in assigned_keys)
    need_hist = any(k[0] == "historical" for k in assigned_keys)

    cond_fits: list[ConditionalFit] | None = None
    if need_cond:
        if isinstance(cond_fits_or_path, (str, Path)):
            with open(cond_fits_or_path, "rb") as fh:
                fit_map = pickle.load(fh)
            cond_fits = [fit_map[pos] for pos in range(len(decision_positions))]
        else:
            cond_fits = cond_fits_or_path

    rng = np.random.Generator(np.random.MT19937(seed))
    w_prev = {key: equal_weight(n_assets) for key in assigned_keys}
    weight_rows = {key: [] for key in assigned_keys}
    return_rows = {key: [] for key in assigned_keys}

    for step, pos in enumerate(decision_positions):
        next_ret = returns_values[pos + 1]
        rf_t = float(rf_decision_values[step])

        if need_hist:
            x_hist = returns_values[pos - W + 1 : pos + 1]
            mean_hist = x_hist.mean(axis=0)
            cov_hist = np.cov(x_hist, rowvar=False)
        else:
            x_hist = mean_hist = cov_hist = None

        if need_cond:
            scen_cond = sample_conditional_scenarios(cond_fits[step], S, rng)
            mean_cond = scen_cond.mean(axis=0)
            cov_cond = np.cov(scen_cond, rowvar=False)
        else:
            scen_cond = mean_cond = cov_cond = None

        for key in assigned_keys:
            method, bound, objective = key
            b = BOUND_MAP[bound]
            mean, cov, scen = (
                (mean_hist, cov_hist, x_hist)
                if method == "historical"
                else (mean_cond, cov_cond, scen_cond)
            )
            w_new = _solve_one(
                objective, mean, cov, scen, rf_t, w_prev[key], b, delta, frontier_candidates
            )
            w_prev[key] = w_new
            weight_rows[key].append(w_new)
            return_rows[key].append(float(w_new @ next_ret))

    return {"weights": weight_rows, "returns": return_rows}


def _partition_keys_balanced(keys: list[tuple[str, str, str]], n_workers: int) -> list[list[tuple[str, str, str]]]:
    """Assign heaviest tangent-CVaR portfolios evenly across workers."""
    cost_weight = {"TC95": 10, "TC99": 9, "MC95": 3, "MC99": 2, "TV": 2, "TVX": 2, "TVP": 2, "MV": 1}
    ordered = sorted(keys, key=lambda k: cost_weight.get(k[2], 5), reverse=True)
    buckets: list[list[tuple[str, str, str]]] = [[] for _ in range(n_workers)]
    loads = [0] * n_workers
    for k in ordered:
        idx = int(np.argmin(loads))
        buckets[idx].append(k)
        loads[idx] += cost_weight.get(k[2], 5) + (2 if k[0] == "conditional" else 0)
    return [b for b in buckets if b]


def run_backtest(
    returns: pd.DataFrame,
    risk_free: pd.Series,
    W: int,
    S: int,
    n_eval: int,
    delta: float,
    seed: int,
    frontier_candidates: int,
    price_panel: pd.DataFrame | None = None,
    bounds: tuple = ("LO", "LS"),
    objectives: tuple = tuple(OBJECTIVES),
    methods: tuple = ("historical", "conditional"),
    progress_every: int = 0,
    conditional_fits: list[ConditionalFit] | None = None,
) -> BacktestResult:
    """Run the rolling-window simulation (paper Sections 2-3)."""
    t_total = len(returns)
    assert t_total >= W + n_eval, f"insufficient history: need {W + n_eval} rows, have {t_total}"
    tickers = returns.columns.tolist()
    n_assets = len(tickers)

    decision_positions = list(range(t_total - n_eval - 1, t_total - 1))
    decision_dates = returns.index[decision_positions]
    eval_dates = returns.index[[p + 1 for p in decision_positions]]

    keys = [(m, b, o) for m in methods for b in bounds for o in objectives]
    returns_values = returns.to_numpy(copy=True)
    rf_decision_values = risk_free.loc[decision_dates].to_numpy(dtype=float)

    if "conditional" in methods and conditional_fits is None:
        # Use disk-cached ConditionalFit models when running on the 30-ETF panel
        use_disk = n_assets == N_ASSETS and tickers == ETF_TICKERS
        conditional_fits = _get_cached_conditional_fits(
            returns, W, decision_positions, use_cache=use_disk
        )

    n_workers = min(os.cpu_count() or 1, 4, len(keys))
    if n_workers <= 1 or n_eval < 20:
        out = _run_portfolio_worker(
            (
                keys,
                returns_values,
                rf_decision_values,
                decision_positions,
                W,
                S,
                delta,
                seed,
                frontier_candidates,
                conditional_fits,
            )
        )
        weight_rows = out["weights"]
        return_rows = out["returns"]
    else:
        buckets = _partition_keys_balanced(keys, n_workers)
        tmp_fit_path: Path | None = None
        fits_arg: list[ConditionalFit] | Path | None = conditional_fits
        if conditional_fits is not None and len(conditional_fits) >= 50:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_fit_path = CACHE_DIR / f"_tmp_worker_fits_{os.getpid()}.pkl"
            with open(tmp_fit_path, "wb") as fh:
                pickle.dump({i: f for i, f in enumerate(conditional_fits)}, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fits_arg = tmp_fit_path

        try:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=len(buckets), mp_context=ctx) as pool:
                worker_args = [
                    (
                        b_keys,
                        returns_values,
                        rf_decision_values,
                        decision_positions,
                        W,
                        S,
                        delta,
                        seed,
                        frontier_candidates,
                        fits_arg if any(k[0] == "conditional" for k in b_keys) else None,
                    )
                    for b_keys in buckets
                ]
                worker_outputs = list(pool.map(_run_portfolio_worker, worker_args))
        finally:
            if tmp_fit_path is not None and tmp_fit_path.exists():
                tmp_fit_path.unlink(missing_ok=True)

        weight_rows, return_rows = {}, {}
        for wo in worker_outputs:
            weight_rows.update(wo["weights"])
            return_rows.update(wo["returns"])

    if progress_every:
        print(f"  backtest completed: {len(decision_positions)}/{len(decision_positions)} decision dates")

    weights_out, returns_out = {}, {}
    for key in keys:
        weights_out[key] = pd.DataFrame(weight_rows[key], index=decision_dates, columns=tickers)
        returns_out[key] = pd.Series(return_rows[key], index=eval_dates, name="_".join(key))

    bhp = buy_and_hold_returns(price_panel, eval_dates) if price_panel is not None else None
    return BacktestResult(
        weights=weights_out,
        returns=returns_out,
        bhp_returns=bhp,
        risk_free=risk_free.loc[eval_dates],
        eval_dates=eval_dates,
        decision_dates=decision_dates,
    )


def load_price_and_returns():
    """The shared price panel and return/risk-free series used by every
    experiment (paper Section 2)."""
    from src.returns import arithmetic_returns, build_price_panel, build_risk_free_returns

    prices, meta, before = build_price_panel(ETF_TICKERS, SAMPLE_START, SAMPLE_END_EXCLUSIVE, IDENTITY_DATE)
    returns = arithmetic_returns(prices)
    risk_free = build_risk_free_returns(returns.index, SAMPLE_START, SAMPLE_END_EXCLUSIVE)
    meta["price_rows_before_dropna"] = before
    meta["price_rows_after_dropna"] = len(prices)
    return prices, returns, risk_free, meta


def slice_result(result: BacktestResult, n: int) -> BacktestResult:
    """The last ``n`` decision/evaluation dates of ``result`` (paper Section
    4.9: runs with different W, S or seed are compared on common evaluation
    dates)."""
    eval_dates = result.eval_dates[-n:]
    decision_dates = result.decision_dates[-n:]
    weights = {k: v.iloc[-n:] for k, v in result.weights.items()}
    returns = {k: v.iloc[-n:] for k, v in result.returns.items()}
    bhp = result.bhp_returns.loc[eval_dates] if result.bhp_returns is not None else None
    return BacktestResult(
        weights=weights,
        returns=returns,
        bhp_returns=bhp,
        risk_free=result.risk_free.loc[eval_dates],
        eval_dates=eval_dates,
        decision_dates=decision_dates,
    )


def _cached_backtest(cache_name: str, use_cache: bool, **kwargs) -> BacktestResult:
    cache_path = CACHE_DIR / f"{cache_name}_{CACHE_VERSION}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)
    prices, returns, risk_free, _ = load_price_and_returns()
    result = run_backtest(returns=returns, risk_free=risk_free, price_panel=prices, **kwargs)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return result


def get_cap_sensitivity_result(
    relaxed: bool, full: bool = False, use_cache: bool = True, progress_every: int = 0
) -> BacktestResult:
    """Experiment 5: baseline vs. relaxed (1%) target-adjustment cap, all 24
    portfolios, common evaluation dates (paper Section 4.9, Table A10)."""
    n_eval = N_EVAL_PAPER if full else N_EVAL_RUN_EXP5
    delta = DELTA_RELAXED if relaxed else DELTA_BASELINE
    if not relaxed:
        base = get_baseline_result(full=full, use_cache=use_cache)
        if len(base.eval_dates) >= n_eval:
            return slice_result(base, n_eval)
    S = S_PAPER if full else S_RUN
    frontier = FRONTIER_CANDIDATES_PAPER if full else FRONTIER_CANDIDATES_RUN
    mode = "full" if (full or (n_eval == N_EVAL_PAPER and S == S_PAPER and frontier == FRONTIER_CANDIDATES_PAPER)) else "run"
    tag = f"exp5_{'relaxed' if relaxed else 'baseline'}_{mode}"
    return _cached_backtest(
        tag,
        use_cache,
        W=W_PAPER,
        S=S,
        n_eval=n_eval,
        delta=delta,
        seed=SIMULATION_SEED_PAPER,
        frontier_candidates=frontier,
        progress_every=progress_every,
    )


def get_scenario_count_result(
    S: int, full: bool = False, use_cache: bool = True, progress_every: int = 0
) -> BacktestResult:
    """Experiment 6a: conditional-method sensitivity to the scenario count S
    (paper Section 4.9, Table A11), resampling the same cached ConditionalFit
    models."""
    n_eval = N_EVAL_PAPER if full else N_EVAL_RUN_EXP6
    default_S = S_PAPER if full else S_RUN
    base = get_baseline_result(full=full, use_cache=use_cache)
    base_tail = slice_result(base, n_eval) if len(base.eval_dates) >= n_eval else None
    if S == default_S and base_tail is not None:
        return base_tail
    frontier = FRONTIER_CANDIDATES_PAPER if full else FRONTIER_CANDIDATES_RUN
    mode = "full" if (full or (n_eval == N_EVAL_PAPER and frontier == FRONTIER_CANDIDATES_PAPER)) else "run"
    tag = f"exp6_scen_{S}_{mode}"
    cond = _cached_backtest(
        tag,
        use_cache,
        W=W_PAPER,
        S=S,
        n_eval=n_eval,
        delta=DELTA_BASELINE,
        seed=SIMULATION_SEED_PAPER,
        frontier_candidates=frontier,
        methods=("conditional",),
        progress_every=progress_every,
    )
    if base_tail is not None:
        cond.weights.update({k: v for k, v in base_tail.weights.items() if k[0] == "historical"})
        cond.returns.update({k: v for k, v in base_tail.returns.items() if k[0] == "historical"})
    return cond


def get_seed_result(
    seed: int, full: bool = False, use_cache: bool = True, progress_every: int = 0
) -> BacktestResult:
    """Experiment 6b: conditional-method sensitivity to the simulation random
    seed (paper Section 4.9, Table A12), resampling the same cached
    ConditionalFit models."""
    n_eval = N_EVAL_PAPER if full else N_EVAL_RUN_EXP6
    base = get_baseline_result(full=full, use_cache=use_cache)
    base_tail = slice_result(base, n_eval) if len(base.eval_dates) >= n_eval else None
    if seed == SIMULATION_SEED_PAPER and base_tail is not None:
        return base_tail
    S = S_PAPER if full else S_RUN
    frontier = FRONTIER_CANDIDATES_PAPER if full else FRONTIER_CANDIDATES_RUN
    mode = "full" if (full or (n_eval == N_EVAL_PAPER and S == S_PAPER and frontier == FRONTIER_CANDIDATES_PAPER)) else "run"
    tag = f"exp6_seed_{seed}_{mode}"
    cond = _cached_backtest(
        tag,
        use_cache,
        W=W_PAPER,
        S=S,
        n_eval=n_eval,
        delta=DELTA_BASELINE,
        seed=seed,
        frontier_candidates=frontier,
        methods=("conditional",),
        progress_every=progress_every,
    )
    if base_tail is not None:
        cond.weights.update({k: v for k, v in base_tail.weights.items() if k[0] == "historical"})
        cond.returns.update({k: v for k, v in base_tail.returns.items() if k[0] == "historical"})
    return cond


def get_window_length_result(
    W: int, full: bool = False, use_cache: bool = True, progress_every: int = 0
) -> BacktestResult:
    """Experiment 6c: both methods across estimation window lengths
    W in {756, 1008, 1260}, where each window length runs from its own initial
    estimation window starting at equal weights (1/N) and all three are compared
    over the common 694 out-of-sample evaluation dates (22 Dec 2023 - 30 Sep
    2026; paper Section 4.9 and Table A13)."""
    n_common = N_EVAL_PAPER_EXP6C if full else N_EVAL_RUN_EXP6C
    if W == W_PAPER:
        base = get_baseline_result(full=full, use_cache=use_cache)
        if len(base.eval_dates) >= n_common:
            return slice_result(base, n_common)

    _prices, returns, _rf, _ = load_price_and_returns()
    n_run = len(returns) - W
    n_common_eff = min(n_common, n_run)

    S = S_PAPER if full else S_RUN
    frontier = FRONTIER_CANDIDATES_PAPER if full else FRONTIER_CANDIDATES_RUN
    mode = "full" if (full or (n_common == N_EVAL_PAPER_EXP6C and S == S_PAPER and frontier == FRONTIER_CANDIDATES_PAPER)) else "run"
    tag = f"exp6_window_{W}_{mode}"
    full_w_res = _cached_backtest(
        tag,
        use_cache,
        W=W,
        S=S,
        n_eval=n_run,
        delta=DELTA_BASELINE,
        seed=SIMULATION_SEED_PAPER,
        frontier_candidates=frontier,
        progress_every=progress_every,
    )
    return slice_result(full_w_res, n_common_eff)


def get_baseline_result(full: bool = False, use_cache: bool = True, progress_every: int = 10) -> BacktestResult:
    """Run (or load from cache) the baseline 24-portfolio backtest shared by
    Experiments 1-4."""
    n_eval = N_EVAL_PAPER if full else N_EVAL_RUN
    S = S_PAPER if full else S_RUN
    frontier = FRONTIER_CANDIDATES_PAPER if full else FRONTIER_CANDIDATES_RUN
    # When _RUN matches _PAPER, share a single canonical baseline cache file
    is_paper_equiv = (
        n_eval == N_EVAL_PAPER and S == S_PAPER and frontier == FRONTIER_CANDIDATES_PAPER
    )
    tag = "full" if (full or is_paper_equiv) else "run"
    cache_path = CACHE_DIR / f"baseline_{tag}_{CACHE_VERSION}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    prices, returns, risk_free, _ = load_price_and_returns()
    result = run_backtest(
        returns=returns,
        risk_free=risk_free,
        W=W_PAPER,
        S=S,
        n_eval=n_eval,
        delta=DELTA_BASELINE,
        seed=SIMULATION_SEED_PAPER,
        frontier_candidates=frontier,
        price_panel=prices,
        progress_every=progress_every,
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return result


def get_tangent_diagnostic_result(
    full: bool = False, use_cache: bool = True, progress_every: int = 0
) -> BacktestResult:
    """Diagnostic run (paper Section 3 and Appendix D): the exact maximizer of
    the Sharpe criterion (Eq. 16) and the iterative routine started from the
    preceding target's return, for both return-input methods and both bounds,
    on the baseline dates, cap, scenarios, and seed."""
    n_eval = N_EVAL_PAPER if full else N_EVAL_RUN
    S = S_PAPER if full else S_RUN
    frontier = FRONTIER_CANDIDATES_PAPER if full else FRONTIER_CANDIDATES_RUN
    mode = "full" if (full or (n_eval == N_EVAL_PAPER and S == S_PAPER and frontier == FRONTIER_CANDIDATES_PAPER)) else "run"
    return _cached_backtest(
        f"diag_tangent_{mode}",
        use_cache,
        W=W_PAPER,
        S=S,
        n_eval=n_eval,
        delta=DELTA_BASELINE,
        seed=SIMULATION_SEED_PAPER,
        frontier_candidates=frontier,
        objectives=DIAGNOSTIC_OBJECTIVES,
        progress_every=progress_every,
    )


def conditional_engine_diagnostics(full: bool = False, use_cache: bool = True) -> pd.DataFrame:
    """Per-decision-date diagnostics of the baseline conditional scenario
    engine (paper Appendix D): fitted copula degrees of freedom, the range of
    kernel bandwidths across the 30 ETFs, and the range across ETFs of the
    sample mean and standard deviation of the simulated standardized
    innovations (drawn with the baseline seed and scenario count, neither
    recentered nor rescaled)."""
    n_eval = N_EVAL_PAPER if full else N_EVAL_RUN
    S = S_PAPER if full else S_RUN
    _prices, returns, _rf, _ = load_price_and_returns()
    t_total = len(returns)
    decision_positions = list(range(t_total - n_eval - 1, t_total - 1))
    use_disk = use_cache and returns.columns.tolist() == ETF_TICKERS
    fits = _get_cached_conditional_fits(returns, W_PAPER, decision_positions, use_cache=use_disk)
    rng = np.random.Generator(np.random.MT19937(SIMULATION_SEED_PAPER))
    rows = []
    for pos, fit in zip(decision_positions, fits):
        scenarios = sample_conditional_scenarios(fit, S, rng)
        z_sim = (scenarios - fit.mus[None, :]) / fit.sigmas[None, :]
        z_mean = z_sim.mean(axis=0)
        z_std = z_sim.std(axis=0, ddof=1)
        bandwidths = np.array([t.bandwidth for t in fit.transforms])
        rows.append({
            "decision_date": returns.index[pos],
            "copula_nu": fit.nu,
            "bandwidth_min": bandwidths.min(),
            "bandwidth_max": bandwidths.max(),
            "innovation_mean_min": z_mean.min(),
            "innovation_mean_max": z_mean.max(),
            "innovation_std_min": z_std.min(),
            "innovation_std_max": z_std.max(),
        })
    return pd.DataFrame(rows).set_index("decision_date")


def mean_variance_step_diagnostics(
    result: BacktestResult, full: bool = False, use_cache: bool = True
) -> pd.DataFrame:
    """Replay of the baseline mean-variance inputs on every decision date
    (paper Section 3 and Appendix D), for both return-input methods and both
    bounds: the width of the expected-return range searched by the iterative
    Sharpe-ratio routine (maximum-return minus minimum-variance portfolio,
    both reachable from the preceding TV target), whether the maximum feasible
    expected return is below the risk-free rate, and the reduction of the
    variance objective achieved by the stored minimum-variance step."""
    S = S_PAPER if full else S_RUN
    _prices, returns, risk_free, _ = load_price_and_returns()
    returns_values = returns.to_numpy()
    decision_positions = [returns.index.get_loc(d) for d in result.decision_dates]
    rf_decision = risk_free.loc[result.decision_dates].to_numpy(dtype=float)
    use_disk = use_cache and returns.columns.tolist() == ETF_TICKERS
    fits = _get_cached_conditional_fits(returns, W_PAPER, decision_positions, use_cache=use_disk)
    rng = np.random.Generator(np.random.MT19937(SIMULATION_SEED_PAPER))
    n_assets = returns_values.shape[1]
    start = equal_weight(n_assets)
    rows = []
    for step, pos in enumerate(decision_positions):
        window = returns_values[pos - W_PAPER + 1 : pos + 1]
        scenarios = sample_conditional_scenarios(fits[step], S, rng)
        inputs = {
            "historical": (window.mean(axis=0), np.cov(window, rowvar=False)),
            "conditional": (scenarios.mean(axis=0), np.cov(scenarios, rowvar=False)),
        }
        for method, (mean, cov) in inputs.items():
            for bound, limits in BOUND_MAP.items():
                tv = result.weights[(method, bound, "TV")].to_numpy()
                mv = result.weights[(method, bound, "MV")].to_numpy()
                tv_prev = tv[step - 1] if step > 0 else start
                mv_prev = mv[step - 1] if step > 0 else start
                w_low = min_variance(cov, tv_prev, limits, DELTA_BASELINE)
                w_high = _max_feasible_return_portfolio(mean, tv_prev, limits, DELTA_BASELINE)
                rows.append({
                    "decision_date": result.decision_dates[step],
                    "method": method,
                    "bound": bound,
                    "return_range": float(mean @ w_high - mean @ w_low),
                    "max_return_below_risk_free": bool(float(mean @ w_high) < rf_decision[step]),
                    "variance_reduction": float(mv_prev @ cov @ mv_prev - mv[step] @ cov @ mv[step]),
                    "variance_level": float(mv[step] @ cov @ mv[step]),
                })
    return pd.DataFrame(rows)
