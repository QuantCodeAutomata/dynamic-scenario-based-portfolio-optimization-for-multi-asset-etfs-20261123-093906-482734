"""Experiment 1: Historical vs Conditional Scenario Portfolio Construction and
Full-Sample Reward-Risk Comparison (paper Sections 2-3 and 4.1-4.3).

Constructs the 24 baseline portfolios (2 return-input methods x 2 investment
bounds x 6 objectives) plus the equal-weight buy-and-hold benchmark, then
reproduces: full-sample reward-risk ratios (Table 1), descriptive moments
(Tables 2-3), kernel density estimates of realized daily returns (Figures
5-6), moving-window risk diagnostics (Table 4), and gross/net annualized
performance (Table 6). It also writes the numerical-validation and
simulation diagnostics of Appendix D: a feasibility audit of every stored
decision, the conditional-engine diagnostics, and two mean-variance solver
diagnostics.

Run: python -m exp.exp1 [--full]
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.backtest import (
    BOUND_MAP,
    DIAGNOSTIC_OBJECTIVE_EXACT_TV,
    DIAGNOSTIC_OBJECTIVE_PREVIOUS_TARGET_TV,
    conditional_engine_diagnostics,
    get_baseline_result,
    get_tangent_diagnostic_result,
    mean_variance_step_diagnostics,
)
from src.config import (
    DELTA_BASELINE, OBJECTIVES, RACHEV_STAR_TAIL_P, RISK_WINDOW_PAPER, RISK_WINDOW_RUN,
    TRANSACTION_COST_RATE, TV_SEARCH_TOLERANCE, N_EVAL_PAPER, N_EVAL_RUN,
)
from src.metrics import (
    reward_risk_ratios, descriptive_moments, moving_window_diagnostics,
    max_drawdown, annualized_geometric_return, annualized_volatility,
    loss_cvar, implementation_turnover, net_returns, sharpe_ratio,
    target_adjustment_turnover, short_exposure,
)
from src.optimization import equal_weight

RESULTS_DIR = "results"
BOUNDS = ("LO", "LS")
METHODS = ("historical", "conditional")


def _keys():
    return [(m, b, o) for b in BOUNDS for o in OBJECTIVES for m in METHODS]


def reward_risk_table(result) -> pd.DataFrame:
    rows = []
    for method, bound, objective in _keys():
        gross = result.returns[(method, bound, objective)]
        excess = gross - result.risk_free
        ratios = reward_risk_ratios(excess.to_numpy(), RACHEV_STAR_TAIL_P)
        rows.append({"method": method, "bound": bound, "objective": objective, **ratios})
    bhp_excess = result.bhp_returns - result.risk_free
    rows.append({"method": "BHP", "bound": "-", "objective": "-",
                 **reward_risk_ratios(bhp_excess.to_numpy(), RACHEV_STAR_TAIL_P)})
    return pd.DataFrame(rows)


def moments_table(result) -> pd.DataFrame:
    rows = []
    for method, bound, objective in _keys():
        gross = result.returns[(method, bound, objective)]
        rows.append({"method": method, "bound": bound, "objective": objective,
                     **descriptive_moments(gross.to_numpy())})
    rows.append({"method": "BHP", "bound": "-", "objective": "-",
                 **descriptive_moments(result.bhp_returns.to_numpy())})
    return pd.DataFrame(rows)


def gross_net_table(result) -> pd.DataFrame:
    rows = []
    for method, bound, objective in _keys():
        weights = result.weights[(method, bound, objective)]
        gross = result.returns[(method, bound, objective)]
        kappa = _implementation_turnover_from_result(result, weights)
        # kappa is indexed by decision date t; gross is indexed by the eval
        # date t+1 the turnover's cost is charged to (paper Eq. 29).
        # Both share the same row order, so realign kappa onto gross's index.
        kappa_aligned = pd.Series(kappa.to_numpy(), index=gross.index)
        net = net_returns(gross, kappa_aligned, TRANSACTION_COST_RATE)
        wealth_gross = np.concatenate([[100.0], 100.0 * (1.0 + gross).cumprod().to_numpy()])
        wealth_net = np.concatenate([[100.0], 100.0 * (1.0 + net).cumprod().to_numpy()])
        rows.append({
            "method": method, "bound": bound, "objective": objective,
            "gross_ann_return_pct": annualized_geometric_return(gross.to_numpy()) * 100,
            "net_ann_return_pct": annualized_geometric_return(net.to_numpy()) * 100,
            "gross_ann_vol_pct": annualized_volatility(gross.to_numpy()) * 100,
            "net_ann_vol_pct": annualized_volatility(net.to_numpy()) * 100,
            "gross_cvar95_daily_pct": loss_cvar(gross.to_numpy()) * 100,
            "net_cvar95_daily_pct": loss_cvar(net.to_numpy()) * 100,
            "gross_max_drawdown_pct": max_drawdown(wealth_gross),
            "net_max_drawdown_pct": max_drawdown(wealth_net),
        })
    bhp = result.bhp_returns
    wealth_bhp = np.concatenate([[100.0], 100.0 * (1.0 + bhp).cumprod().to_numpy()])
    rows.append({
        "method": "BHP", "bound": "-", "objective": "-",
        "gross_ann_return_pct": annualized_geometric_return(bhp.to_numpy()) * 100,
        "net_ann_return_pct": annualized_geometric_return(bhp.to_numpy()) * 100,
        "gross_ann_vol_pct": annualized_volatility(bhp.to_numpy()) * 100,
        "net_ann_vol_pct": annualized_volatility(bhp.to_numpy()) * 100,
        "gross_cvar95_daily_pct": loss_cvar(bhp.to_numpy()) * 100,
        "net_cvar95_daily_pct": loss_cvar(bhp.to_numpy()) * 100,
        "gross_max_drawdown_pct": max_drawdown(wealth_bhp),
        "net_max_drawdown_pct": max_drawdown(wealth_bhp),
    })
    return pd.DataFrame(rows)


def _implementation_turnover_from_result(result, weights: pd.DataFrame) -> pd.Series:
    """kappa_t (paper Eq. 25) needs r_t, the return realized over [t-1, t] by
    the previous target. ``weights`` is indexed by decision date t, and the
    daily arithmetic-return panel row dated t is exactly r_t."""
    return implementation_turnover(weights, _asset_returns().loc[weights.index])


_ASSET_RETURN_CACHE = {}


def _asset_returns() -> pd.DataFrame:
    """The per-asset daily arithmetic-return panel, loaded once and cached."""
    if "panel" not in _ASSET_RETURN_CACHE:
        from src.backtest import load_price_and_returns
        _, returns, _, _ = load_price_and_returns()
        _ASSET_RETURN_CACHE["panel"] = returns
    return _ASSET_RETURN_CACHE["panel"]


def kde_grid(result, path: str) -> None:
    fig, axes = plt.subplots(6, 2, figsize=(10, 18))
    for i, objective in enumerate(OBJECTIVES):
        for j, bound in enumerate(BOUNDS):
            ax = axes[i, j]
            for method, color in (("historical", "tab:blue"), ("conditional", "tab:orange")):
                x = result.returns[(method, bound, objective)].to_numpy()
                grid = np.linspace(x.min(), x.max(), 256)
                density = gaussian_kde(x)(grid)
                ax.plot(grid, density, label=method, color=color)
            ax.set_title(f"{bound} {objective}", fontsize=9)
            ax.set_xlabel("daily return")
            ax.set_ylabel("density")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def moving_window_plot(result, path: str, window: int) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for method, color in (("historical", "tab:blue"), ("conditional", "tab:orange")):
        gross = result.returns[(method, "LO", "MC95")]
        excess = gross - result.risk_free
        diag = moving_window_diagnostics(gross, excess, window, RACHEV_STAR_TAIL_P)
        axes[0].plot(diag.index, diag["CVaR95"] * 100, label=method, color=color)
        axes[1].plot(diag.index, diag["Sharpe"], label=method, color=color)
    axes[0].set_title(f"Moving-window ({window}-session) CVaR95: LO MC95, historical vs conditional")
    axes[0].set_ylabel("CVaR95 (%)")
    axes[0].legend()
    axes[1].set_title(f"Moving-window ({window}-session) Sharpe: LO MC95, historical vs conditional")
    axes[1].set_ylabel("Sharpe")
    axes[1].set_xlabel("window end date")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def moving_window_medians_table(result, window: int) -> pd.DataFrame:
    """Medians across overlapping moving diagnostic windows for minimum-risk
    portfolios (paper Section 4.3, Table 4): daily variance in 1e-4 units and
    daily 95% loss CVaR in decimal return units."""
    rows = []
    for bound in BOUNDS:
        for objective in ("MV", "MC95", "MC99"):
            diag_h = moving_window_diagnostics(
                result.returns[("historical", bound, objective)],
                result.returns[("historical", bound, objective)] - result.risk_free,
                window,
                RACHEV_STAR_TAIL_P,
            )
            diag_d = moving_window_diagnostics(
                result.returns[("conditional", bound, objective)],
                result.returns[("conditional", bound, objective)] - result.risk_free,
                window,
                RACHEV_STAR_TAIL_P,
            )
            rows.append({
                "bound": bound,
                "objective": objective,
                "historical_median_var_1e4": float(diag_h["variance"].median() * 1e4),
                "conditional_median_var_1e4": float(diag_d["variance"].median() * 1e4),
                "historical_median_cvar95": float(diag_h["CVaR95"].median()),
                "conditional_median_cvar95": float(diag_d["CVaR95"].median()),
            })
    return pd.DataFrame(rows)


def feasibility_audit_table(result) -> pd.DataFrame:
    """Feasibility audit of every stored baseline decision (paper Appendix D):
    budget residual, position-bound violation, excess over the
    target-adjustment cap (the first decision is measured from the
    equal-weight start), and the difference between the stored realized gross
    return and its value recomputed from the weights and the ETF returns."""
    next_returns = _asset_returns().loc[result.eval_dates].to_numpy()
    n_assets = next_returns.shape[1]
    rows = []
    for method in METHODS:
        n_decisions = 0
        budget, bound_violation, cap_excess, return_diff = 0.0, 0.0, -np.inf, 0.0
        for bound in BOUNDS:
            lower, upper = BOUND_MAP[bound]
            for objective in OBJECTIVES:
                weights = result.weights[(method, bound, objective)].to_numpy()
                stored = result.returns[(method, bound, objective)].to_numpy()
                n_decisions += weights.shape[0]
                budget = max(budget, float(np.abs(weights.sum(axis=1) - 1.0).max()))
                bound_violation = max(
                    bound_violation,
                    float(np.maximum(lower - weights, 0.0).max()),
                    float(np.maximum(weights - upper, 0.0).max()),
                )
                previous = np.vstack([equal_weight(n_assets)[None, :], weights[:-1]])
                adjustment = 0.5 * np.abs(weights - previous).sum(axis=1)
                cap_excess = max(cap_excess, float((adjustment - DELTA_BASELINE).max()))
                recomputed = (weights * next_returns).sum(axis=1)
                return_diff = max(return_diff, float(np.abs(recomputed - stored).max()))
        rows.append({
            "method": method,
            "n_decisions": n_decisions,
            "max_abs_budget_residual": budget,
            "max_bound_violation": bound_violation,
            "max_excess_over_cap": cap_excess,
            "max_abs_return_recomputation_diff": return_diff,
        })
    return pd.DataFrame(rows)


def engine_diagnostics_table(full: bool) -> pd.DataFrame:
    """Ranges of the saved conditional-engine diagnostics over all ETF-date
    pairs of the baseline run (paper Appendix D)."""
    diag = conditional_engine_diagnostics(full=full)
    rows = [
        ("n_decision_dates", float(len(diag))),
        ("kernel_bandwidth_min", float(diag["bandwidth_min"].min())),
        ("kernel_bandwidth_max", float(diag["bandwidth_max"].max())),
        ("simulated_innovation_mean_min", float(diag["innovation_mean_min"].min())),
        ("simulated_innovation_mean_max", float(diag["innovation_mean_max"].max())),
        ("simulated_innovation_std_min", float(diag["innovation_std_min"].min())),
        ("simulated_innovation_std_max", float(diag["innovation_std_max"].max())),
        ("copula_dof_min", float(diag["copula_nu"].min())),
        ("copula_dof_median", float(diag["copula_nu"].median())),
        ("copula_dof_max", float(diag["copula_nu"].max())),
    ]
    return pd.DataFrame(rows, columns=["diagnostic", "value"])


def _solver_diagnostic_row(result, label: str, method: str, bound: str,
                           weights: pd.DataFrame, gross: pd.Series) -> dict:
    kappa = _implementation_turnover_from_result(result, weights)
    net = net_returns(gross, pd.Series(kappa.to_numpy(), index=gross.index), TRANSACTION_COST_RATE)
    return {
        "portfolio": label, "method": method, "bound": bound,
        "gross_ann_return_pct": annualized_geometric_return(gross.to_numpy()) * 100,
        "net_ann_return_pct": annualized_geometric_return(net.to_numpy()) * 100,
        "gross_ann_vol_pct": annualized_volatility(gross.to_numpy()) * 100,
        "sharpe_daily": sharpe_ratio((gross - result.risk_free).to_numpy()),
        "target_adj_turnover_ann_pct": target_adjustment_turnover(weights).dropna().mean() * 252 * 100,
        "implementation_turnover_ann_pct": kappa.dropna().mean() * 252 * 100,
        "mean_short_exposure_pct": short_exposure(weights).mean() * 100,
        "BND_pct": weights["BND"].mean() * 100,
        "largest_etf_pct": weights.abs().max(axis=1).mean() * 100,
    }


def solver_diagnostics_table(result, full: bool) -> pd.DataFrame:
    """Mean-variance solver diagnostic (paper Section 3 and Appendix D): the
    exact minimum-variance portfolio (MV), the iterative Sharpe-ratio routine
    (TV), the exact Sharpe maximizer, the iterative routine started from the
    preceding target's return, and the daily-rebalanced equal-weight
    portfolio that a mean-variance step leaving the start unchanged would
    hold."""
    diag = get_tangent_diagnostic_result(full=full)
    labels = [
        ("MV", "minimum variance (exact QP)", result),
        ("TV", "tangent: iterative Sharpe-ratio routine", result),
        (DIAGNOSTIC_OBJECTIVE_EXACT_TV, "tangent: exact Sharpe maximizer", diag),
        (DIAGNOSTIC_OBJECTIVE_PREVIOUS_TARGET_TV, "tangent: iterative routine from preceding target", diag),
    ]
    rows = []
    for method in METHODS:
        for bound in BOUNDS:
            for objective, label, source in labels:
                key = (method, bound, objective)
                rows.append(_solver_diagnostic_row(
                    result, label, method, bound, source.weights[key], source.returns[key]
                ))
    template = result.weights[("historical", "LO", "MV")]
    equal = pd.DataFrame(1.0 / template.shape[1], index=template.index, columns=template.columns)
    next_returns = _asset_returns().loc[result.eval_dates]
    equal_gross = pd.Series(next_returns.to_numpy().mean(axis=1), index=result.eval_dates)
    rows.append(_solver_diagnostic_row(
        result, "equal weight, rebalanced daily", "-", "-", equal, equal_gross
    ))
    return pd.DataFrame(rows)


def mean_variance_step_table(result, full: bool) -> pd.DataFrame:
    """Per method and bound, over all decision dates (paper Section 3 and
    Appendix D): the expected-return range searched by the iterative
    Sharpe-ratio routine against its search tolerance, the number of dates on
    which the maximum feasible expected return is below the risk-free rate,
    and the reduction of the variance objective by one minimum-variance step."""
    steps = mean_variance_step_diagnostics(result, full=full)
    rows = []
    for (method, bound), group in steps.groupby(["method", "bound"], sort=False):
        rows.append({
            "method": method,
            "bound": bound,
            "n_dates": len(group),
            "search_tolerance": TV_SEARCH_TOLERANCE,
            "return_range_min": group["return_range"].min(),
            "return_range_median": group["return_range"].median(),
            "return_range_max": group["return_range"].max(),
            "n_dates_range_below_tolerance": int((group["return_range"] < TV_SEARCH_TOLERANCE).sum()),
            "n_dates_max_return_below_risk_free": int(group["max_return_below_risk_free"].sum()),
            "variance_reduction_median": group["variance_reduction"].median(),
            "variance_reduction_max": group["variance_reduction"].max(),
            "variance_level_median": group["variance_level"].median(),
        })
    return pd.DataFrame(rows)


def main(full: bool = False) -> None:
    n_eval = N_EVAL_PAPER if full else N_EVAL_RUN
    window = RISK_WINDOW_PAPER if full else RISK_WINDOW_RUN
    print(f"Experiment 1: n_eval={n_eval}, moving window={window}, full={full}")
    result = get_baseline_result(full=full, progress_every=10)

    rr = reward_risk_table(result)
    rr.to_csv(f"{RESULTS_DIR}/exp1_reward_risk_ratios.csv", index=False)
    print(rr.to_string(index=False))

    mom = moments_table(result)
    mom.to_csv(f"{RESULTS_DIR}/exp1_descriptive_moments.csv", index=False)

    gn = gross_net_table(result)
    gn.to_csv(f"{RESULTS_DIR}/exp1_gross_net_performance.csv", index=False)

    mw_med = moving_window_medians_table(result, window)
    mw_med.to_csv(f"{RESULTS_DIR}/exp1_moving_window_medians.csv", index=False)

    kde_grid(result, f"{RESULTS_DIR}/exp1_kde_grid.png")
    moving_window_plot(result, f"{RESULTS_DIR}/exp1_moving_window_mc95.png", window)

    n_hist_higher = 0
    n_total = 0
    for bound in BOUNDS:
        for objective in OBJECTIVES:
            for ratio in ("Sharpe", "SS2", "Rachev", "STAR"):
                hist = rr[(rr.method == "historical") & (rr.bound == bound) & (rr.objective == objective)][ratio].iloc[0]
                cond = rr[(rr.method == "conditional") & (rr.bound == bound) & (rr.objective == objective)][ratio].iloc[0]
                n_total += 1
                n_hist_higher += int(hist > cond)
    summary = pd.DataFrame([{"n_comparisons": n_total, "n_historical_higher": n_hist_higher,
                              "share_historical_higher": n_hist_higher / n_total}])
    summary.to_csv(f"{RESULTS_DIR}/exp1_summary.csv", index=False)
    print(summary.to_string(index=False))

    audit = feasibility_audit_table(result)
    audit.to_csv(f"{RESULTS_DIR}/exp1_feasibility_audit.csv", index=False)
    print(audit.to_string(index=False))

    engine = engine_diagnostics_table(full)
    engine.to_csv(f"{RESULTS_DIR}/exp1_engine_diagnostics.csv", index=False)
    print(engine.to_string(index=False))

    solver = solver_diagnostics_table(result, full)
    solver.to_csv(f"{RESULTS_DIR}/exp1_solver_diagnostics.csv", index=False)
    print(solver.to_string(index=False))

    mv_steps = mean_variance_step_table(result, full)
    mv_steps.to_csv(f"{RESULTS_DIR}/exp1_mean_variance_step_diagnostics.csv", index=False)
    print(mv_steps.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="paper's full configuration (946 sessions, S=10,000)")
    args = parser.parse_args()
    main(full=args.full)
