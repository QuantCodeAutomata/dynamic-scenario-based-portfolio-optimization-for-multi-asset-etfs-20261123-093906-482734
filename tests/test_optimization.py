import numpy as np
import pytest

from src.optimization import (
    equal_weight,
    max_sharpe_mean_variance,
    min_cvar,
    min_variance,
    tangent_cvar,
    tangent_mean_variance,
    tangent_mean_variance_from_previous_target,
)


def _sharpe(w, mean, cov, rf):
    return float((mean @ w - rf) / np.sqrt(w @ cov @ w))


def _synthetic_scenarios(n_assets=5, n_scen=500, seed=0):
    rng = np.random.default_rng(seed)
    mean = rng.normal(0.0005, 0.0003, n_assets)
    cov = np.diag(rng.uniform(0.0001, 0.0004, n_assets))
    return rng.multivariate_normal(mean, cov, n_scen)


def test_min_variance_respects_budget_and_bounds():
    scen = _synthetic_scenarios()
    cov = np.cov(scen, rowvar=False)
    w_prev = equal_weight(5)
    w = min_variance(cov, w_prev, bounds=(0.0, 1.0), delta=1.0)  # loose cap
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-6).all() and (w <= 1.0 + 1e-6).all()


def test_turnover_cap_is_respected():
    scen = _synthetic_scenarios()
    cov = np.cov(scen, rowvar=False)
    w_prev = equal_weight(5)
    delta = 1e-4
    w = min_variance(cov, w_prev, bounds=(0.0, 1.0), delta=delta)
    change = 0.5 * np.abs(w - w_prev).sum()
    assert change <= delta + 1e-6


def test_min_cvar_feasible_and_budget_one():
    scen = _synthetic_scenarios()
    w_prev = equal_weight(5)
    w = min_cvar(scen, alpha=0.95, w_prev=w_prev, bounds=(0.0, 1.0), delta=1.0)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-6).all()


def test_long_short_bounds_allow_negative_weights():
    scen = _synthetic_scenarios()
    w_prev = equal_weight(5)
    bounds = (-1.0 / 5, 1.0 + 1.0 / 5)
    w = min_cvar(scen, alpha=0.99, w_prev=w_prev, bounds=bounds, delta=1.0)
    assert w.min() >= bounds[0] - 1e-6
    assert w.max() <= bounds[1] + 1e-6


def test_tangent_mean_variance_converges_to_max_sharpe_with_wide_frontier():
    """With a loose cap the frontier return range is far wider than the search
    tolerance, so the iterative routine converges to the exact maximizer."""
    scen = _synthetic_scenarios(seed=1)
    mean, cov = scen.mean(axis=0), np.cov(scen, rowvar=False)
    w_prev = equal_weight(5)
    rf = 0.0
    bounds = (0.0, 1.0)
    w_tv = tangent_mean_variance(mean, cov, rf, w_prev, bounds=bounds, delta=1.0, search_tolerance=1e-9)
    w_mv = min_variance(cov, w_prev, bounds=bounds, delta=1.0)
    w_exact = max_sharpe_mean_variance(mean, cov, rf, w_prev, bounds=bounds, delta=1.0, n_candidates=20)
    assert w_tv.sum() == pytest.approx(1.0, abs=1e-6)
    assert _sharpe(w_tv, mean, cov, rf) >= _sharpe(w_mv, mean, cov, rf) - 1e-9
    assert _sharpe(w_tv, mean, cov, rf) == pytest.approx(_sharpe(w_exact, mean, cov, rf), rel=1e-5)


def test_tangent_mean_variance_selects_max_return_when_risk_free_exceeds_it():
    scen = _synthetic_scenarios(seed=3)
    mean, cov = scen.mean(axis=0), np.cov(scen, rowvar=False)
    w_prev = equal_weight(5)
    bounds = (0.0, 1.0)
    rf = float(mean.max()) + 1e-4
    w_tv = tangent_mean_variance(mean, cov, rf, w_prev, bounds=bounds, delta=1.0, search_tolerance=1e-6)
    assert mean @ w_tv == pytest.approx(mean.max(), abs=1e-9)


def test_tangent_cvar_returns_feasible_weights():
    scen = _synthetic_scenarios(seed=2)
    w_prev = equal_weight(5)
    w = tangent_cvar(scen, alpha=0.95, rf=0.0, w_prev=w_prev, bounds=(0.0, 1.0), delta=1.0, n_candidates=10)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_equal_weight_sums_to_one():
    w = equal_weight(30)
    assert w.sum() == pytest.approx(1.0)
    assert np.allclose(w, 1.0 / 30)


def test_tangent_mean_variance_iterative_routine_under_baseline_cap():
    """Under delta = 1/(30*252) the feasible return range is narrower than the
    search tolerance, so the bounded search returns its first trial point: the
    frontier portfolio at the golden-section fraction of the range."""
    from src.config import DELTA_BASELINE, TV_SEARCH_TOLERANCE
    from src.optimization import _max_feasible_return_portfolio

    scen = _synthetic_scenarios(n_assets=30, n_scen=600, seed=7)
    mean, cov = scen.mean(axis=0), np.cov(scen, rowvar=False)
    w_prev = equal_weight(30)
    rf = 0.0001
    bounds = (0.0, 1.0)

    w_mv = min_variance(cov, w_prev, bounds=bounds, delta=DELTA_BASELINE)
    w_max = _max_feasible_return_portfolio(mean, w_prev, bounds, DELTA_BASELINE)
    r_lo, r_hi = float(mean @ w_mv), float(mean @ w_max)
    assert 0.0 < r_hi - r_lo < TV_SEARCH_TOLERANCE

    w_tv = tangent_mean_variance(mean, cov, rf, w_prev, bounds, DELTA_BASELINE, TV_SEARCH_TOLERANCE)
    assert 0.5 * np.abs(w_tv - w_prev).sum() <= DELTA_BASELINE + 1e-8
    golden = 0.5 * (3.0 - np.sqrt(5.0))
    assert float(mean @ w_tv) == pytest.approx(r_lo + golden * (r_hi - r_lo), abs=0.02 * (r_hi - r_lo))
    assert not np.allclose(w_tv, w_mv, atol=1e-6)

    w_exact = max_sharpe_mean_variance(mean, cov, rf, w_prev, bounds, DELTA_BASELINE, 20)
    assert _sharpe(w_exact, mean, cov, rf) >= _sharpe(w_tv, mean, cov, rf) - 1e-9

    r_prev = float(mean @ w_prev)
    w_tvp = tangent_mean_variance_from_previous_target(
        mean, cov, rf, w_prev, bounds, DELTA_BASELINE, TV_SEARCH_TOLERANCE
    )
    assert float(mean @ w_tvp) == pytest.approx(r_prev + golden * (r_hi - r_prev), abs=0.02 * (r_hi - r_prev))


def test_tangent_cvar_does_not_collapse_to_min_cvar_under_baseline_cap():
    """Under delta = 1/(30*252) feasible portfolio means span a narrow band
    around mean @ w_prev, so tangent_cvar must search [mu_min, mu_max] instead
    of collapsing to min_cvar."""
    from src.config import DELTA_BASELINE
    from src.metrics import tail_mean

    scen = _synthetic_scenarios(n_assets=30, n_scen=600, seed=7)
    mean = scen.mean(axis=0)
    w_prev = equal_weight(30)
    rf = 0.0001
    bounds = (0.0, 1.0)

    for alpha in (0.95, 0.99):
        w_mc = min_cvar(scen, alpha=alpha, w_prev=w_prev, bounds=bounds, delta=DELTA_BASELINE)
        w_tc = tangent_cvar(scen, alpha=alpha, rf=rf, w_prev=w_prev, bounds=bounds, delta=DELTA_BASELINE, n_candidates=20)
        assert 0.5 * np.abs(w_tc - w_prev).sum() <= DELTA_BASELINE + 1e-8
        tc_mc = (mean @ w_mc - rf) / tail_mean(-(scen @ w_mc), 1.0 - alpha)
        tc_tc = (mean @ w_tc - rf) / tail_mean(-(scen @ w_tc), 1.0 - alpha)
        assert tc_tc > tc_mc + 1e-6
        assert not np.allclose(w_tc, w_mc, atol=1e-6)


def test_trcp_cvar_matches_exact_lp():
    from src.optimization import _exact_cvar_lp

    scen = _synthetic_scenarios(n_assets=10, n_scen=400, seed=11)
    w_prev = equal_weight(10)
    bounds = (-0.1, 1.1)
    delta = 0.005
    w_trcp = min_cvar(scen, alpha=0.95, w_prev=w_prev, bounds=bounds, delta=delta)
    w_lp = _exact_cvar_lp(scen, alpha=0.95, w_prev=w_prev, bounds=bounds, delta=delta)
    assert np.allclose(w_trcp, w_lp, atol=1e-6)


def test_conditional_scenario_engine_and_kernel_bandwidth():
    import pandas as pd
    from src.copula_scenarios import KernelTransform, build_conditional_scenarios

    rng = np.random.default_rng(42)
    z = rng.standard_t(df=6, size=1008)
    z = (z - z.mean()) / z.std(ddof=1)
    kt = KernelTransform(z)
    assert 0.15 < kt.bandwidth < 0.30
    assert kt.cdf_grid[0] == 0.0
    assert kt.cdf_grid[-1] == 1.0
    u = np.linspace(0.01, 0.99, 50)
    assert np.allclose(kt.cdf(kt.inverse_cdf(u)), u, atol=2e-3)

    panel = pd.DataFrame(rng.normal(0.0004, 0.01, size=(260, 4)), columns=["A", "B", "C", "D"])
    scen, moments = build_conditional_scenarios(panel, 200, np.random.default_rng(123))
    assert scen.shape == (200, 4)
    assert moments.shape == (4, 2)
    assert np.all(np.isfinite(scen))


def test_student_t_copula_fit_recovers_parameters():
    from scipy import stats
    from src.copula_scenarios import clip_unit_interval, fit_student_t_copula, sample_student_t_copula

    rng = np.random.default_rng(0)
    dim, nu_true = 6, 7.0
    a = rng.normal(size=(dim, dim))
    corr_true = a @ a.T
    d = np.sqrt(np.diag(corr_true))
    corr_true = corr_true / np.outer(d, d)

    u = clip_unit_interval(sample_student_t_copula(corr_true, nu_true, 4000, rng))
    corr_hat, nu_hat = fit_student_t_copula(u)
    assert 5.5 < nu_hat < 9.0
    assert np.allclose(np.diag(corr_hat), 1.0)
    assert np.linalg.eigvalsh(corr_hat).min() > 0.0
    assert np.abs(corr_hat - corr_true).max() < 0.08

    # Uniform margins of the simulated copula sample
    assert stats.kstest(u[:, 0], "uniform").pvalue > 1e-3


@pytest.mark.market_data
def test_real_market_data_slice_loads_cleanly(small_price_panel):
    from src.returns import arithmetic_returns

    assert len(small_price_panel) > 450
    assert list(small_price_panel.columns) == ["VT", "VTI", "ACWI", "BND", "QAI"]
    rets = arithmetic_returns(small_price_panel)
    assert rets.isna().sum().sum() == 0
    assert (rets.abs() < 0.5).all().all()
