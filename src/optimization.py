"""Portfolio optimizers: mean-variance, tangent mean-variance, minimum-CVaR,
and tangent-CVaR, all under budget, position-bound, and target-adjustment-cap
constraints (paper Section 3, Eqs. 14-23).

Mean-variance problems are solved as sparse conic QPs (`clarabel`, with a
`cvxpy` fallback). The tangent mean-variance portfolio follows the iterative
Sharpe-ratio routine named in the paper: a bounded scalar search over the
target return of the turnover-constrained efficient frontier. Sample-average
CVaR problems (Eq. 18) use a trust-region / proximal cutting-plane method
with an exact HiGHS LP fallback.
"""

import clarabel
import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize_scalar

from src.config import CAP_OVERSHOOT_TOL, CVAR_MAX_ITER, CVAR_TOLERANCE, MV_TOLERANCE
from src.metrics import tail_mean


def _apply_cap_safety(w: np.ndarray, w_prev: np.ndarray, delta: float) -> np.ndarray:
    """Scale back numerical cap overshoots <= CAP_OVERSHOOT_TOL toward the
    preceding target; the cap is never enlarged (paper Section 3 and
    Appendix D)."""
    w = np.asarray(w, dtype=float)
    change = 0.5 * float(np.abs(w - w_prev).sum())
    if change > delta and change - delta <= CAP_OVERSHOOT_TOL:
        scale = delta / change
        w = w_prev + scale * (w - w_prev)
    return w


def _is_admissible(w: np.ndarray | None, w_prev: np.ndarray, bounds: tuple, delta: float) -> bool:
    if w is None or not np.all(np.isfinite(w)):
        return False
    if abs(float(w.sum()) - 1.0) > 1e-6:
        return False
    if float(w.min()) < bounds[0] - 1e-6 or float(w.max()) > bounds[1] + 1e-6:
        return False
    if 0.5 * float(np.abs(w - w_prev).sum()) > delta + 1e-7:
        return False
    return True


def _max_feasible_return_portfolio(
    mean: np.ndarray, w_prev: np.ndarray, bounds: tuple, delta: float
) -> np.ndarray:
    """Upper endpoint w_max = argmax_{w in W_t} mean'w on the turnover-constrained
    feasible set W_t = {1'w = 1, l <= w <= u, 0.5*||w - w_prev||_1 <= delta}."""
    n = mean.size
    c = np.concatenate([-mean, np.zeros(2 * n)])
    a_eq = np.zeros((1 + n, 3 * n))
    b_eq = np.zeros(1 + n)
    a_eq[0, :n] = 1.0
    b_eq[0] = 1.0
    idx = np.arange(n)
    a_eq[1 + idx, idx] = 1.0
    a_eq[1 + idx, n + idx] = -1.0
    a_eq[1 + idx, 2 * n + idx] = 1.0
    b_eq[1:] = w_prev

    a_ub = np.zeros((1, 3 * n))
    a_ub[0, n:] = 1.0
    b_ub = np.array([2.0 * delta])
    var_bounds = [bounds] * n + [(0.0, None)] * (2 * n)

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=var_bounds, method="highs")
    if not res.success or res.x is None:
        return w_prev.copy()
    w = _apply_cap_safety(res.x[:n], w_prev, delta)
    return w if _is_admissible(w, w_prev, bounds, delta) else w_prev.copy()


def _solve_mv_qp(
    cov: np.ndarray,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    target_mean: np.ndarray | None = None,
    target_return: float | None = None,
) -> np.ndarray | None:
    """Solve min w'Sigma w s.t. w in W_t (and optionally target_mean'w >= target_return)."""
    n = cov.shape[0]
    cov_sym = 0.5 * (cov + cov.T)
    n_v = 2 * n
    i_n = sparse.eye(n, format="csc")
    z_n = sparse.csc_matrix((n, n))
    p_mat = sparse.block_diag([sparse.csc_matrix(np.triu(2.0 * cov_sym)), z_n], format="csc")
    row_sum = sparse.csc_matrix((np.ones(n), (np.zeros(n, dtype=int), np.arange(n))), shape=(1, n_v))
    blocks = [
        sparse.hstack([i_n, z_n]),
        sparse.hstack([-i_n, z_n]),
        sparse.hstack([i_n, -i_n]),
        sparse.hstack([-i_n, -i_n]),
        sparse.csc_matrix((np.ones(n), (np.zeros(n, dtype=int), np.arange(n, 2 * n))), shape=(1, n_v)),
    ]
    b_parts = [
        np.full(n, bounds[1], dtype=float),
        np.full(n, -bounds[0], dtype=float),
        w_prev.astype(float, copy=True),
        (-w_prev).astype(float, copy=True),
        np.array([2.0 * delta], dtype=float),
    ]
    if target_mean is not None and target_return is not None:
        blocks.append(sparse.csc_matrix((-target_mean, (np.zeros(n, dtype=int), np.arange(n))), shape=(1, n_v)))
        b_parts.append(np.array([-float(target_return)], dtype=float))

    a_mat = sparse.vstack([row_sum] + blocks, format="csc")
    b_vec = np.concatenate([np.array([1.0])] + b_parts)
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(b_vec) - 1)]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = min(MV_TOLERANCE, 1e-10)
    settings.tol_gap_rel = min(MV_TOLERANCE, 1e-10)
    settings.tol_feas = min(MV_TOLERANCE, 1e-10)
    settings.max_iter = 20000

    sol = clarabel.DefaultSolver(p_mat, np.zeros(n_v), a_mat, b_vec, cones, settings).solve()
    if sol.x is not None and len(sol.x) >= n:
        w = np.asarray(sol.x[:n], dtype=float)
        if np.all(np.isfinite(w)):
            w = _apply_cap_safety(w, w_prev, delta)
            if _is_admissible(w, w_prev, bounds, delta):
                return w

    # CVXPY fallback if direct Clarabel did not converge cleanly
    w_var = cp.Variable(n)
    cons = [cp.sum(w_var) == 1, w_var >= bounds[0], w_var <= bounds[1], 0.5 * cp.norm1(w_var - w_prev) <= delta]
    if target_mean is not None and target_return is not None:
        cons.append(target_mean @ w_var >= target_return)
    prob = cp.Problem(cp.Minimize(cp.quad_form(w_var, cp.psd_wrap(cov_sym))), cons)
    try:
        prob.solve(solver=cp.SCS, max_iters=20000, eps=1e-9)
    except cp.error.SolverError:
        return None
    if w_var.value is None:
        return None
    w = _apply_cap_safety(w_var.value, w_prev, delta)
    return w if _is_admissible(w, w_prev, bounds, delta) else None


def min_variance(cov: np.ndarray, w_prev: np.ndarray, bounds: tuple, delta: float) -> np.ndarray:
    """MV: minimize w'Sigma w s.t. 1'w=1, bounds, turnover cap (paper Eq. 14)."""
    w = _solve_mv_qp(cov, w_prev, bounds, delta)
    return w if w is not None else w_prev.copy()


def _charnes_cooper_sharpe(
    mean: np.ndarray, cov: np.ndarray, rf: float, w_prev: np.ndarray, bounds: tuple, delta: float
) -> np.ndarray | None:
    """Exact Charnes-Cooper QP for maximizing (mean'w - rf) / sqrt(w'Sigma w)
    when max_{w in W_t} (mean'w - rf) > 0."""
    n = mean.size
    cov_sym = 0.5 * (cov + cov.T)
    n_v = 2 * n + 1
    i_n = sparse.eye(n, format="csc")
    z_n = sparse.csc_matrix((n, n))
    p_mat = sparse.block_diag([sparse.csc_matrix(np.triu(2.0 * cov_sym)), sparse.csc_matrix((n + 1, n + 1))], format="csc")

    ex_vec = mean - rf
    eq1 = sparse.csc_matrix((ex_vec, (np.zeros(n, dtype=int), np.arange(n))), shape=(1, n_v))
    eq2 = sparse.csc_matrix(
        (np.concatenate([np.ones(n), [-1.0]]), (np.zeros(n + 1, dtype=int), np.concatenate([np.arange(n), [2 * n]]))),
        shape=(1, n_v),
    )
    col_u = sparse.csc_matrix(-np.full((n, 1), bounds[1], dtype=float))
    col_l = sparse.csc_matrix(np.full((n, 1), bounds[0], dtype=float))
    col_wp_neg = sparse.csc_matrix(-w_prev.reshape(-1, 1))
    col_wp_pos = sparse.csc_matrix(w_prev.reshape(-1, 1))
    row_to = sparse.csc_matrix(
        (np.concatenate([np.ones(n), [-2.0 * delta]]), (np.zeros(n + 1, dtype=int), np.arange(n, 2 * n + 1))),
        shape=(1, n_v),
    )
    row_kap = sparse.csc_matrix(([-1.0], ([0], [2 * n])), shape=(1, n_v))
    a_mat = sparse.vstack(
        [
            eq1,
            eq2,
            sparse.hstack([i_n, z_n, col_u]),
            sparse.hstack([-i_n, z_n, col_l]),
            sparse.hstack([i_n, -i_n, col_wp_neg]),
            sparse.hstack([-i_n, -i_n, col_wp_pos]),
            row_to,
            row_kap,
        ],
        format="csc",
    )
    b_vec = np.concatenate([[1.0, 0.0], np.zeros(4 * n + 2)])
    cones = [clarabel.ZeroConeT(2), clarabel.NonnegativeConeT(4 * n + 2)]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-11
    settings.tol_gap_rel = 1e-11
    settings.tol_feas = 1e-11
    settings.max_iter = 20000

    sol = clarabel.DefaultSolver(p_mat, np.zeros(n_v), a_mat, b_vec, cones, settings).solve()
    if sol.x is None or len(sol.x) < n_v:
        return None
    sx = np.asarray(sol.x, dtype=float)
    kappa = sx[2 * n]
    if not np.isfinite(kappa) or kappa <= 1e-12 or not np.all(np.isfinite(sx[:n])):
        return None
    w = sx[:n] / kappa
    w = np.clip(w, bounds[0], bounds[1])
    w = w / float(w.sum())
    w = _apply_cap_safety(w, w_prev, delta)
    return w if _is_admissible(w, w_prev, bounds, delta) else None


def _iterative_sharpe_search(
    mean: np.ndarray,
    cov: np.ndarray,
    rf: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    w_low: np.ndarray,
    search_tolerance: float,
) -> np.ndarray:
    """Bounded Brent search (the `fminbnd` algorithm) for the frontier target
    return that minimizes the negative Sharpe ratio. The search range runs
    from the expected return of ``w_low`` to the maximum feasible expected
    return; when even the maximum return is below the risk-free rate the
    maximum-return portfolio is returned, as in the toolbox routine."""
    w_max = _max_feasible_return_portfolio(mean, w_prev, bounds, delta)
    r_lo = float(mean @ w_low)
    r_hi = float(mean @ w_max)
    if r_hi < rf:
        return w_max
    if not r_hi > r_lo:
        return w_low

    evaluated: dict[float, np.ndarray] = {}

    def negative_sharpe(r: float) -> float:
        w = _solve_mv_qp(cov, w_prev, bounds, delta, target_mean=mean, target_return=float(r))
        if w is None:
            return np.inf
        evaluated[float(r)] = w
        risk = float(np.sqrt(max(float(w @ cov @ w), 1e-300)))
        return -(float(r) - rf) / risk

    result = minimize_scalar(
        negative_sharpe, bounds=(r_lo, r_hi), method="bounded", options={"xatol": search_tolerance}
    )
    r_opt = float(result.x)
    w_opt = evaluated.get(r_opt)
    if w_opt is None:
        w_opt = _solve_mv_qp(cov, w_prev, bounds, delta, target_mean=mean, target_return=r_opt)
    return w_opt if w_opt is not None else w_prev.copy()


def tangent_mean_variance(
    mean: np.ndarray,
    cov: np.ndarray,
    rf: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    search_tolerance: float,
) -> np.ndarray:
    """TV: iterative Sharpe-ratio routine (paper Section 3, Eqs. 15-16).

    The return range [r_min, r_max] of the turnover-constrained efficient
    frontier is spanned by the minimum-variance and the maximum-return
    portfolios. A bounded Brent search minimizes the negative Sharpe ratio of
    the frontier portfolio with target return r over that range and stops
    once its bracket is within ``search_tolerance`` of the candidate return;
    the frontier portfolio at the returned r is the selected target. If the
    maximum feasible expected return is below the risk-free rate, the
    maximum-return portfolio is selected.
    """
    w_min = min_variance(cov, w_prev, bounds, delta)
    return _iterative_sharpe_search(mean, cov, rf, w_prev, bounds, delta, w_min, search_tolerance)


def tangent_mean_variance_from_previous_target(
    mean: np.ndarray,
    cov: np.ndarray,
    rf: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    search_tolerance: float,
) -> np.ndarray:
    """Diagnostic variant of :func:`tangent_mean_variance` whose search range
    starts at the expected return of the preceding target instead of the
    minimum-variance portfolio, i.e. the range a minimum-variance step that
    leaves the preceding target unchanged would produce."""
    return _iterative_sharpe_search(mean, cov, rf, w_prev, bounds, delta, w_prev, search_tolerance)


def max_sharpe_mean_variance(
    mean: np.ndarray,
    cov: np.ndarray,
    rf: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    n_candidates: int,
) -> np.ndarray:
    """Exact maximizer of (mu'w - r_f)/sqrt(w'Sigma w) on the
    turnover-constrained feasible set (paper Eq. 16): Charnes-Cooper conic
    reformulation when a positive excess return is attainable, otherwise the
    best of ``n_candidates`` frontier portfolios. Used to quantify how far the
    iterative routine of :func:`tangent_mean_variance` is from the optimum."""
    w_min = min_variance(cov, w_prev, bounds, delta)
    w_max_raw = _max_feasible_return_portfolio(mean, w_prev, bounds, delta)
    mu_min = float(mean @ w_min)
    mu_max = float(mean @ w_max_raw)
    w_max = (
        _solve_mv_qp(cov, w_prev, bounds, delta, target_mean=mean, target_return=mu_max - 1e-15)
        if mu_max > mu_min + 1e-14
        else None
    )
    if w_max is None:
        w_max = w_max_raw

    candidates = [w_min, w_max]
    need_grid = True
    if mu_max - rf > 1e-9:
        w_cc = _charnes_cooper_sharpe(mean, cov, rf, w_prev, bounds, delta)
        if w_cc is not None:
            candidates.append(w_cc)
            if mu_max - rf > 1e-5:
                need_grid = False
    if need_grid and mu_max > mu_min + 1e-14 and n_candidates > 2:
        for target in np.linspace(mu_min, mu_max, n_candidates)[1:-1]:
            cw = _solve_mv_qp(cov, w_prev, bounds, delta, target_mean=mean, target_return=float(target))
            if cw is not None:
                candidates.append(cw)

    best_w = w_prev.copy()
    best_sharpe = -np.inf
    for cw in candidates:
        vol = float(np.sqrt(max(float(cw @ cov @ cw), 1e-18)))
        sr = (float(mean @ cw) - rf) / vol
        if np.isfinite(sr) and sr > best_sharpe:
            best_sharpe = sr
            best_w = cw
    return best_w


def _cvar_value_and_subgrad(scenarios: np.ndarray, w: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """Exact sample CVaR_alpha(-scenarios @ w) and a subgradient wrt w."""
    losses = -(scenarios @ w)
    m = losses.size
    mp = m * (1.0 - alpha)
    k = int(np.floor(mp))
    if k <= 0:
        idx_max = int(np.argmax(losses))
        return float(losses[idx_max]), -scenarios[idx_max].copy()
    if k >= m:
        return float(losses.mean()), -scenarios.mean(axis=0)
    rem = mp - k
    need = k + (1 if rem > 1e-12 else 0)
    part = np.argpartition(losses, m - need)
    top_k = part[m - k:]
    sum_loss = float(losses[top_k].sum())
    sum_scen = scenarios[top_k].sum(axis=0)
    if rem > 1e-12:
        idx_rem = int(part[m - k - 1])
        sum_loss += rem * float(losses[idx_rem])
        sum_scen = sum_scen + rem * scenarios[idx_rem]
    return sum_loss / mp, -(sum_scen / mp)


def _exact_cvar_lp(
    scenarios: np.ndarray,
    alpha: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    target_mean: np.ndarray | None = None,
    target_return: float | None = None,
) -> np.ndarray | None:
    """Exact Rockafellar-Uryasev LP solved via HiGHS (fallback solver)."""
    m, n = scenarios.shape
    n_vars = 3 * n + 1 + m
    c = np.zeros(n_vars)
    c[3 * n] = 1.0
    c[3 * n + 1:] = 1.0 / ((1.0 - alpha) * m)

    idx = np.arange(n)
    rows_eq = np.concatenate([np.zeros(n, dtype=int), 1 + idx, 1 + idx, 1 + idx])
    cols_eq = np.concatenate([idx, idx, n + idx, 2 * n + idx])
    vals_eq = np.concatenate([np.ones(n), np.ones(n), -np.ones(n), np.ones(n)])
    a_eq = sparse.csc_matrix((vals_eq, (rows_eq, cols_eq)), shape=(1 + n, n_vars))
    b_eq = np.concatenate([[1.0], w_prev])

    top_row = sparse.csc_matrix((np.ones(2 * n), (np.zeros(2 * n, dtype=int), np.arange(n, 3 * n))), shape=(1, n_vars))
    loss_rows = sparse.hstack(
        [
            sparse.csc_matrix(-scenarios),
            sparse.csc_matrix((m, 2 * n)),
            sparse.csc_matrix(-np.ones((m, 1))),
            -sparse.eye(m, format="csc"),
        ],
        format="csc",
    )
    blocks = [top_row, loss_rows]
    b_ub_list = [np.array([2.0 * delta]), np.zeros(m)]
    if target_mean is not None and target_return is not None:
        blocks.append(sparse.csc_matrix((-target_mean, (np.zeros(n, dtype=int), np.arange(n))), shape=(1, n_vars)))
        b_ub_list.append(np.array([-float(target_return)]))

    a_ub = sparse.vstack(blocks, format="csc")
    b_ub = np.concatenate(b_ub_list)
    var_bounds = [bounds] * n + [(0.0, None)] * (2 * n) + [(None, None)] + [(0.0, None)] * m

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=var_bounds, method="highs")
    if not res.success or res.x is None:
        return None
    w = _apply_cap_safety(res.x[:n], w_prev, delta)
    return w if _is_admissible(w, w_prev, bounds, delta) else None


def _proximal_bundle_cvar(
    scenarios: np.ndarray,
    alpha: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    target_mean: np.ndarray | None = None,
    target_return: float | None = None,
    w_start: np.ndarray | None = None,
    cut_pool: tuple[list[np.ndarray], list[float]] | None = None,
) -> np.ndarray | None:
    """Proximal-Kelley bundle solver for CVaR minimization with an exact global
    cutting-plane LP optimality certificate (`f_c - eta_global <= CVAR_TOLERANCE`),
    eliminating corner zig-zagging under wider turnover caps (`delta = 0.01`)."""
    _m, n = scenarios.shape
    n_v = 2 * n + 1
    if w_start is not None:
        w_c = w_start.copy()
    elif target_mean is not None and target_return is not None:
        a_eq_f = np.zeros((1 + n, 3 * n))
        b_eq_f = np.zeros(1 + n)
        a_eq_f[0, :n] = 1.0
        b_eq_f[0] = 1.0
        idx = np.arange(n)
        a_eq_f[1 + idx, idx] = 1.0
        a_eq_f[1 + idx, n + idx] = -1.0
        a_eq_f[1 + idx, 2 * n + idx] = 1.0
        b_eq_f[1:] = w_prev
        a_ub_f = np.zeros((2, 3 * n))
        a_ub_f[0, n:] = 1.0
        a_ub_f[1, :n] = -target_mean
        b_ub_f = np.array([2.0 * delta, -float(target_return)])
        vb_f = [bounds] * n + [(0.0, None)] * (2 * n)
        sol_f = linprog(np.zeros(3 * n), A_ub=a_ub_f, b_ub=b_ub_f, A_eq=a_eq_f, b_eq=b_eq_f, bounds=vb_f, method="highs")
        if not sol_f.success or sol_f.x is None:
            return None
        w_c = sol_f.x[:n].copy()
    else:
        w_c = w_prev.copy()

    cuts_g: list[np.ndarray] = [] if cut_pool is None else [r[:n].copy() for r in cut_pool[0]]
    cuts_b: list[float] = [] if cut_pool is None else list(cut_pool[1])

    def add_cut(w_pt: np.ndarray) -> float:
        val, grad = _cvar_value_and_subgrad(scenarios, w_pt, alpha)
        rhs = float(grad @ w_pt) - val
        cuts_g.append(grad)
        cuts_b.append(rhs)
        if cut_pool is not None:
            row = np.zeros(3 * n + 1)
            row[:n] = grad
            row[3 * n] = -1.0
            cut_pool[0].append(row)
            cut_pool[1].append(rhs)
        return val

    f_c = add_cut(w_c)
    rho = 0.5
    tol = CVAR_TOLERANCE
    i_n = sparse.eye(n, format="csc")
    z_n = sparse.csc_matrix((n, n))
    z_1 = sparse.csc_matrix((n, 1))
    p_zero = sparse.csc_matrix((n_v, n_v))
    q_lp = np.zeros(n_v)
    q_lp[2 * n] = 1.0
    row_eq = sparse.csc_matrix((np.ones(n), (np.zeros(n, dtype=int), np.arange(n))), shape=(1, n_v))
    ineq_list = [
        sparse.hstack([i_n, z_n, z_1]),
        sparse.hstack([-i_n, z_n, z_1]),
        sparse.hstack([i_n, -i_n, z_1]),
        sparse.hstack([-i_n, -i_n, z_1]),
        sparse.csc_matrix((np.ones(n), (np.zeros(n, dtype=int), np.arange(n, 2 * n))), shape=(1, n_v)),
    ]
    b_list = [np.full(n, bounds[1]), np.full(n, -bounds[0]), w_prev, -w_prev, np.array([2.0 * delta])]
    if target_mean is not None and target_return is not None:
        ineq_list.append(sparse.csc_matrix((-target_mean, (np.zeros(n, dtype=int), np.arange(n))), shape=(1, n_v)))
        b_list.append(np.array([-float(target_return)]))
    base_ineq = sparse.vstack(ineq_list, format="csc")
    base_b = np.concatenate(b_list)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-11
    settings.tol_gap_rel = 1e-11
    settings.tol_feas = 1e-11

    for _ in range(200):
        if len(cuts_g) > 85:
            g_all = np.asarray(cuts_g)
            b_all = np.asarray(cuts_b)
            sl = g_all @ w_c - b_all
            keep = np.argsort(sl)[-55:]
            cuts_g = [cuts_g[i] for i in keep]
            cuts_b = [cuts_b[i] for i in keep]

        p_mat = sparse.block_diag([rho * i_n, sparse.csc_matrix((n + 1, n + 1))], format="csc")
        q_vec = np.zeros(n_v)
        q_vec[:n] = -rho * w_c
        q_vec[2 * n] = 1.0
        g_mat = np.asarray(cuts_g)
        cut_mat = sparse.hstack(
            [
                sparse.csc_matrix(g_mat),
                sparse.csc_matrix((len(cuts_g), n)),
                sparse.csc_matrix(-np.ones((len(cuts_g), 1))),
            ],
            format="csc",
        )
        a_mat = sparse.vstack([row_eq, base_ineq, cut_mat], format="csc")
        b_vec = np.concatenate([[1.0], base_b, np.asarray(cuts_b)])
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(b_vec) - 1)]

        sol = clarabel.DefaultSolver(p_mat, q_vec, a_mat, b_vec, cones, settings).solve()
        if sol.x is None or len(sol.x) < n_v or not np.all(np.isfinite(sol.x[:n])):
            return None
        w_new = np.asarray(sol.x[:n], dtype=float)
        eta_new = float(sol.x[2 * n])
        v_nom = f_c - eta_new

        if v_nom <= tol:
            sol_g = clarabel.DefaultSolver(p_zero, q_lp, a_mat, b_vec, cones, settings).solve()
            if sol_g.x is not None and len(sol_g.x) >= n_v and np.all(np.isfinite(sol_g.x[:n])):
                eta_glob = float(sol_g.x[2 * n])
                if f_c - eta_glob <= max(tol, tol * abs(f_c)):
                    w_out = _apply_cap_safety(w_c, w_prev, delta)
                    if _is_admissible(w_out, w_prev, bounds, delta):
                        return w_out
                w_glob = np.asarray(sol_g.x[:n], dtype=float)
                f_glob = add_cut(w_glob)
                if f_glob < f_c:
                    w_c, f_c = w_glob, f_glob
            rho = max(rho * 0.25, 1e-4)
            continue

        f_new = add_cut(w_new)
        if f_c - f_new >= 0.25 * max(v_nom, 1e-15):
            w_c, f_c = w_new, f_new
            rho = max(rho * 0.5, 1e-4)
        else:
            rho = min(rho * 2.0, 1e3)

    return None


def _trcp_cvar(
    scenarios: np.ndarray,
    alpha: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    target_mean: np.ndarray | None = None,
    target_return: float | None = None,
    w_start: np.ndarray | None = None,
    cut_pool: tuple[list[np.ndarray], list[float]] | None = None,
) -> np.ndarray | None:
    """Trust-region cutting-plane solver for sample CVaR minimization (paper
    Eq. 18 and Section 3: PortfolioCVaR with TrustRegionCP)."""
    if delta > 0.001:
        w_pb = _proximal_bundle_cvar(
            scenarios,
            alpha,
            w_prev,
            bounds,
            delta,
            target_mean=target_mean,
            target_return=target_return,
            w_start=w_start,
            cut_pool=cut_pool,
        )
        if w_pb is not None:
            return w_pb
    _m, n = scenarios.shape
    n_v = 3 * n + 1
    c_cp = np.zeros(n_v)
    c_cp[3 * n] = 1.0

    a_eq = np.zeros((1 + n, n_v))
    b_eq = np.zeros(1 + n)
    a_eq[0, :n] = 1.0
    b_eq[0] = 1.0
    idx = np.arange(n)
    a_eq[1 + idx, idx] = 1.0
    a_eq[1 + idx, n + idx] = -1.0
    a_eq[1 + idx, 2 * n + idx] = 1.0
    b_eq[1:] = w_prev

    if cut_pool is None:
        cut_rows: list[np.ndarray] = []
        cut_rhs: list[float] = []
    else:
        cut_rows, cut_rhs = cut_pool

    if w_start is not None:
        w_c = w_start.copy()
    elif target_mean is not None and target_return is not None:
        c_f = np.zeros(3 * n)
        a_ub_f = np.zeros((2, 3 * n))
        a_ub_f[0, n:] = 1.0
        a_ub_f[1, :n] = -target_mean
        b_ub_f = np.array([2.0 * delta, -float(target_return)])
        vb_f = [bounds] * n + [(0.0, None)] * (2 * n)
        sol_f = linprog(c_f, A_ub=a_ub_f, b_ub=b_ub_f, A_eq=a_eq[:, : 3 * n], b_eq=b_eq, bounds=vb_f, method="highs")
        if not sol_f.success or sol_f.x is None:
            return None
        w_c = sol_f.x[:n].copy()
    else:
        w_c = w_prev.copy()

    if len(cut_rows) > 45:
        arr_r = np.asarray(cut_rows)
        arr_b = np.asarray(cut_rhs)
        slack = arr_r[:, :n] @ w_c - arr_b
        keep = np.argsort(slack)[-25:]
        cut_rows[:] = [cut_rows[i] for i in keep]
        cut_rhs[:] = [cut_rhs[i] for i in keep]

    def eval_and_cut(w_pt: np.ndarray) -> float:
        val, grad = _cvar_value_and_subgrad(scenarios, w_pt, alpha)
        row = np.zeros(n_v)
        row[:n] = grad
        row[3 * n] = -1.0
        cut_rows.append(row)
        cut_rhs.append(float(grad @ w_pt) - val)
        return val

    f_c = eval_and_cut(w_c)
    tr_rad = max(min(0.5 * delta, 0.05), 1e-8)
    max_tr = max(2.1 * delta, float(bounds[1] - bounds[0]))

    has_target = target_mean is not None and target_return is not None
    base_rows = np.zeros((2 if has_target else 1, n_v))
    base_rows[0, n : 3 * n] = 1.0
    base_rhs = np.array([2.0 * delta, -float(target_return)] if has_target else [2.0 * delta])
    if has_target:
        base_rows[1, :n] = -target_mean

    tol = min(CVAR_TOLERANCE, 1e-9)
    converged = False
    max_iters = min(CVAR_MAX_ITER, 80)

    for _ in range(max_iters):
        vb_cp = (
            [(max(bounds[0], w_c[j] - tr_rad), min(bounds[1], w_c[j] + tr_rad)) for j in range(n)]
            + [(0.0, None)] * (2 * n)
            + [(-10.0, None)]
        )
        a_ub_cp = np.vstack([base_rows, np.asarray(cut_rows)])
        b_ub_cp = np.concatenate([base_rhs, np.asarray(cut_rhs)])
        sol = linprog(c_cp, A_ub=a_ub_cp, b_ub=b_ub_cp, A_eq=a_eq, b_eq=b_eq, bounds=vb_cp, method="highs")
        if not sol.success or sol.x is None:
            tr_rad *= 2.0
            if tr_rad > 2.0 * max_tr:
                break
            continue

        w_new = sol.x[:n]
        m_new = float(sol.x[3 * n])
        tr_active = bool(np.any(np.abs(w_new - w_c) >= tr_rad - 1e-12))
        pred_dec = f_c - m_new
        f_new = eval_and_cut(w_new)
        act_dec = f_c - f_new

        if pred_dec <= max(tol, tol * abs(f_c)) and (not tr_active or tr_rad >= max_tr):
            if f_new < f_c:
                w_c, f_c = w_new, f_new
            converged = True
            break

        if act_dec >= 0.2 * max(pred_dec, 1e-15):
            w_c, f_c = w_new, f_new
            if act_dec >= 0.7 * max(pred_dec, 1e-15):
                tr_rad = min(tr_rad * 2.0, max_tr)
        else:
            tr_rad = max(tr_rad * 0.5, 1e-12)
            if tr_rad <= 1e-10:
                vb_glob = [bounds] * n + [(0.0, None)] * (2 * n) + [(-10.0, None)]
                sol_g = linprog(
                    c_cp,
                    A_ub=np.vstack([base_rows, np.asarray(cut_rows)]),
                    b_ub=np.concatenate([base_rhs, np.asarray(cut_rhs)]),
                    A_eq=a_eq,
                    b_eq=b_eq,
                    bounds=vb_glob,
                    method="highs",
                )
                if sol_g.success and sol_g.x is not None and f_c - float(sol_g.x[3 * n]) <= max(tol, tol * abs(f_c)):
                    converged = True
                    break

    if converged:
        w_out = _apply_cap_safety(w_c, w_prev, delta)
        if _is_admissible(w_out, w_prev, bounds, delta):
            return w_out

    w_pb = _proximal_bundle_cvar(
        scenarios,
        alpha,
        w_prev,
        bounds,
        delta,
        target_mean=target_mean,
        target_return=target_return,
        w_start=w_c,
        cut_pool=cut_pool,
    )
    if w_pb is not None:
        return w_pb

    return _exact_cvar_lp(scenarios, alpha, w_prev, bounds, delta, target_mean=target_mean, target_return=target_return)


def min_cvar(scenarios: np.ndarray, alpha: float, w_prev: np.ndarray, bounds: tuple, delta: float) -> np.ndarray:
    """MC95/MC99: minimum-CVaR portfolio (paper Eq. 18)."""
    w = _trcp_cvar(scenarios, alpha, w_prev, bounds, delta)
    return w if w is not None else w_prev.copy()


def tangent_cvar(
    scenarios: np.ndarray,
    alpha: float,
    rf: float,
    w_prev: np.ndarray,
    bounds: tuple,
    delta: float,
    n_candidates: int,
) -> np.ndarray:
    """TC95/TC99: maximize (mu'w - r_f)/CVaR(w) across `n_candidates` points on
    the admissible turnover-constrained frontier [mu_min, mu_max], recalculating
    expected return and exact sample CVaR after the cap scale-back (paper
    Eq. 19, Section 3 and Appendix D)."""
    mean = scenarios.mean(axis=0)
    cut_pool: tuple[list[np.ndarray], list[float]] = ([], [])

    w_min = _trcp_cvar(scenarios, alpha, w_prev, bounds, delta, cut_pool=cut_pool)
    if w_min is None:
        return w_prev.copy()
    w_max = _max_feasible_return_portfolio(mean, w_prev, bounds, delta)

    mu_min = float(mean @ w_min)
    mu_max = float(mean @ w_max)

    candidates = [w_min]
    if mu_max > mu_min + 1e-14 and n_candidates >= 2:
        targets = np.linspace(mu_min, mu_max, n_candidates)
        prev_cand = w_min
        for target in targets[1:-1]:
            t_val = float(target)
            denom = mu_max - float(mean @ prev_cand)
            if denom > 1e-16:
                theta = float(np.clip((t_val - float(mean @ prev_cand)) / denom + 1e-9, 0.0, 1.0))
                w_init = (1.0 - theta) * prev_cand + theta * w_max
            else:
                w_init = w_max.copy()
            if float(mean @ w_init) < t_val - 1e-14:
                w_init = None
            cw = _trcp_cvar(
                scenarios,
                alpha,
                w_prev,
                bounds,
                delta,
                target_mean=mean,
                target_return=t_val,
                w_start=w_init,
                cut_pool=cut_pool,
            )
            if cw is not None:
                candidates.append(cw)
                prev_cand = cw
        if mean.size >= 2 and float(np.min(np.diff(np.sort(mean)))) < 1e-12:
            w_top = _trcp_cvar(
                scenarios,
                alpha,
                w_prev,
                bounds,
                delta,
                target_mean=mean,
                target_return=mu_max - 1e-12,
                w_start=w_max,
                cut_pool=cut_pool,
            )
            candidates.append(w_top if w_top is not None else w_max)
        else:
            candidates.append(w_max)

    tail_p = 1.0 - alpha
    best_w = None
    best_ratio = -np.inf
    for cw in candidates:
        cvar_val = tail_mean(-(scenarios @ cw), tail_p)
        if cvar_val <= 0.0 or not np.isfinite(cvar_val):
            continue
        ratio = (float(mean @ cw) - rf) / cvar_val
        if np.isfinite(ratio) and ratio > best_ratio:
            best_ratio = ratio
            best_w = cw

    return best_w if best_w is not None else w_prev.copy()


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)
