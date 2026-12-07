"""Conditional scenario engine: ARMA(1,1)-GARCH(1,1)-t marginals, kernel CDF
transforms, a multivariate Student-t copula, and one-step-ahead scenario
return generation (paper Section 3, Eqs. 3-13, and Appendix D).

- Marginals: joint ARMA(1,1)-GARCH(1,1) maximum likelihood under standardized
  Student-t innovations (Eqs. 3-5), evaluated with `scipy.signal.lfilter` and
  maximized with `L-BFGS-B` inside the stationarity / positivity domain; a
  failed fit reuses the preceding window's parameters (Appendix D).
- Kernel CDF: Gaussian kernel with the `ksdensity` default bandwidth
  `bw = (MAD / 0.6745) * (4 / (3 n))**(1/5)` (Eqs. 6-8, Appendix D).
- Copula: Student-t copula by approximate maximum likelihood, following the
  algorithm of `copulafit(..., 'Method', 'ApproximateML')`: for each degrees
  of freedom value the correlation matrix is the fixed point of the Bouye et
  al. (2000) iteration, and the degrees of freedom minimize the resulting
  negative log-likelihood in a bracketed bounded scalar search.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.special import gammaln, ndtr

from src.config import (
    COPULA_NU_BRACKET_START,
    COPULA_NU_LOWER,
    COPULA_NU_XTOL,
    COPULA_RHO_MAXITER,
    COPULA_RHO_TOL,
    EPSILON_CLIP,
)


@dataclass
class MarginalFit:
    mu_hat: float  # one-step-ahead conditional mean forecast
    sigma_hat: float  # one-step-ahead conditional volatility forecast
    z_hat: np.ndarray  # in-sample standardized residuals
    params: np.ndarray | None = None  # fitted parameter vector for warm-start / fallback


def _filter_arma_garch(y: np.ndarray, y_lag: np.ndarray, var_y: float, mean_y: float, u: np.ndarray):
    c, phi, theta, omega, pers, share, nu = u
    alpha = pers * share
    beta = pers * (1.0 - share)

    rhs = y - c - phi * y_lag
    rhs[0] = y[0] - (c / (1.0 - phi) if abs(1.0 - phi) > 0.05 else mean_y)
    eps = lfilter([1.0], [1.0, theta], rhs)

    eps2_lag = np.empty_like(y)
    eps2_lag[0] = var_y
    eps2_lag[1:] = eps[:-1] ** 2
    v_rhs = omega + alpha * eps2_lag
    v_rhs[0] += beta * var_y
    sigma2 = lfilter([1.0], [1.0, -beta], v_rhs)
    return eps, sigma2, c, phi, theta, omega, alpha, beta, nu


def fit_marginal(returns: np.ndarray, prev_params: np.ndarray | None = None) -> MarginalFit:
    """Fit joint ARMA(1,1)-GARCH(1,1) with standardized Student-t innovations
    to one ETF's return window and return the one-step-ahead mean/volatility
    forecast (Eqs. 10-11) and standardized residuals (Eq. 6)."""
    y = np.asarray(returns, dtype=float) * 100.0
    t_len = y.size
    var_y = float(np.var(y, ddof=1))
    mean_y = float(np.mean(y))
    if var_y < 1e-12 or not np.isfinite(var_y):
        return MarginalFit(mu_hat=mean_y / 100.0, sigma_hat=1e-4, z_hat=np.zeros(t_len), params=prev_params)

    y_lag = np.empty(t_len, dtype=float)
    y_lag[0] = mean_y
    y_lag[1:] = y[:-1]

    def neg_loglik(u: np.ndarray) -> float:
        eps, sigma2, _c, _phi, _th, _om, _al, _be, nu = _filter_arma_garch(y, y_lag, var_y, mean_y, u)
        if np.any(sigma2 <= 1e-12):
            return 1e10
        const = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
        ll = (
            t_len * const
            - 0.5 * float(np.sum(np.log(sigma2)))
            - 0.5 * (nu + 1.0) * float(np.sum(np.log1p((eps ** 2) / ((nu - 2.0) * sigma2))))
        )
        return -ll if np.isfinite(ll) else 1e10

    bounds = [
        (-10.0, 10.0),
        (-0.9999, 0.9999),
        (-0.9999, 0.9999),
        (1e-8 * var_y, 10.0 * var_y),
        (1e-6, 0.999999),
        (1e-6, 0.999999),
        (2.01, 300.0),
    ]
    u_default = np.array([mean_y * 0.95, 0.05, -0.05, var_y * 0.05, 0.93, 0.10, 6.0], dtype=float)
    if prev_params is not None and prev_params.size == 7 and np.all(np.isfinite(prev_params)):
        u0 = np.array(
            [np.clip(prev_params[k], bounds[k][0], bounds[k][1]) for k in range(7)],
            dtype=float,
        )
    else:
        u0 = u_default

    res = minimize(
        neg_loglik, u0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 200}
    )
    u_opt = res.x
    best_fun = float(res.fun) if np.all(np.isfinite(u_opt)) else 1e10
    if (not res.success or best_fun >= 1e9) and prev_params is not None:
        res_cold = minimize(
            neg_loglik, u_default, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 200}
        )
        if np.all(np.isfinite(res_cold.x)) and float(res_cold.fun) < best_fun:
            u_opt = res_cold.x
            best_fun = float(res_cold.fun)
        elif best_fun >= 1e9:
            u_opt = u0
    elif prev_params is None and not res.success:
        u_alt = np.array([mean_y, 0.0, 0.0, var_y * 0.08, 0.90, 0.08, 8.0], dtype=float)
        res_alt = minimize(
            neg_loglik, u_alt, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 200}
        )
        if np.all(np.isfinite(res_alt.x)) and float(res_alt.fun) < best_fun:
            u_opt = res_alt.x

    eps, sigma2, c, phi, theta, omega, alpha, beta, _nu = _filter_arma_garch(y, y_lag, var_y, mean_y, u_opt)
    sigma2 = np.maximum(sigma2, 1e-12)
    mu_hat = float(c + phi * y[-1] + theta * eps[-1]) / 100.0
    sigma2_next = max(float(omega + alpha * (eps[-1] ** 2) + beta * sigma2[-1]), 1e-12)
    sigma_hat = float(np.sqrt(sigma2_next)) / 100.0
    z_hat = eps / np.sqrt(sigma2)
    z_hat = np.where(np.isfinite(z_hat), z_hat, 0.0)
    return MarginalFit(mu_hat=mu_hat, sigma_hat=sigma_hat, z_hat=z_hat, params=u_opt.copy())


class KernelTransform:
    """Gaussian kernel CDF and inverse CDF of the standardized residuals with
    the `ksdensity` automatic bandwidth (paper Section 3, Eqs. 7 and 9, and
    Appendix D)."""

    def __init__(self, z: np.ndarray, grid_size: int = 1536):
        z = np.asarray(z, dtype=float)
        n = z.size
        med = float(np.median(z))
        sig = float(np.median(np.abs(z - med))) / 0.6745
        if sig <= 1e-12 or not np.isfinite(sig):
            sig = float(np.std(z, ddof=1))
        if sig <= 1e-12 or not np.isfinite(sig):
            sig = 1.0
        self.bandwidth = float(sig * ((4.0 / (3.0 * n)) ** 0.2))
        lo = float(z.min() - 6.0 * self.bandwidth)
        hi = float(z.max() + 6.0 * self.bandwidth)
        self.grid = np.linspace(lo, hi, grid_size)
        cdf_grid = ndtr((self.grid[:, None] - z[None, :]) / self.bandwidth).mean(axis=1)
        cdf_grid[0] = 0.0
        cdf_grid[-1] = 1.0
        self.cdf_grid = np.maximum.accumulate(cdf_grid)

    def cdf(self, z: np.ndarray) -> np.ndarray:
        return np.interp(z, self.grid, self.cdf_grid, left=0.0, right=1.0)

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        return np.interp(u, self.cdf_grid, self.grid)


def clip_unit_interval(u: np.ndarray, epsilon: float = EPSILON_CLIP) -> np.ndarray:
    """u* = min(1-epsilon, max(epsilon, u)) (paper Eq. 8)."""
    return np.minimum(1.0 - epsilon, np.maximum(epsilon, u))


def _t_copula_nll(nu: float, corr: np.ndarray, t_scores: np.ndarray) -> float:
    """Negative log-likelihood of a Student-t copula at (nu, corr) for data
    already transformed to the t scale."""
    n, dim = t_scores.shape
    chol = linalg.cholesky(corr, lower=True)
    sol = linalg.solve_triangular(chol, t_scores.T, lower=True)
    quad = np.sum(sol ** 2, axis=0)
    return float(
        -n * gammaln(0.5 * (nu + dim))
        + n * dim * gammaln(0.5 * (nu + 1.0))
        - n * (dim - 1) * gammaln(0.5 * nu)
        + n * np.sum(np.log(np.diag(chol)))
        + 0.5 * (nu + dim) * np.sum(np.log1p(quad / nu))
        - 0.5 * (nu + 1.0) * np.sum(np.log1p(t_scores ** 2 / nu))
    )


def _approx_profile_nll(
    nu: float, pseudo_obs: np.ndarray, corr_start: np.ndarray | None
) -> tuple[float, np.ndarray]:
    """Approximate profile negative log-likelihood of nu: the correlation
    matrix is the fixed point of the Bouye et al. (2000) iteration
    Rho <- ((nu+d)/nu) * mean_i[t_i t_i' / (1 + t_i' Rho^{-1} t_i / nu)],
    renormalized to unit diagonal at every step."""
    n, dim = pseudo_obs.shape
    t_scores = stats.t.ppf(pseudo_obs, df=nu)
    corr = np.corrcoef(t_scores, rowvar=False) if corr_start is None else corr_start
    for _ in range(COPULA_RHO_MAXITER):
        corr_old = corr
        chol = linalg.cholesky(corr, lower=True)
        sol = linalg.solve_triangular(chol, t_scores.T, lower=True)
        quad = np.sum(sol ** 2, axis=0)
        scaled = t_scores / np.sqrt(1.0 + quad / nu)[:, None]
        corr = ((nu + dim) / nu) * (scaled.T @ scaled) / n
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
        if np.linalg.norm(corr - corr_old, 2) < COPULA_RHO_TOL * np.linalg.norm(corr, 2):
            break
    return _t_copula_nll(nu, corr, t_scores), corr


def fit_student_t_copula(pseudo_obs: np.ndarray) -> tuple[np.ndarray, float]:
    """Approximate maximum likelihood fit of a multivariate Student-t copula
    to a (W, N) matrix of clipped pseudo-observations in (0, 1) (paper
    Section 3 and Appendix D): bracket the degrees of freedom by doubling
    from 5 until the approximate profile likelihood deteriorates, then run a
    bounded scalar search inside the bracket."""
    state: dict = {"corr": None}

    def objective(nu: float) -> float:
        nll, corr = _approx_profile_nll(float(nu), pseudo_obs, state["corr"])
        state["corr"] = corr
        return nll

    near = COPULA_NU_LOWER
    bound = COPULA_NU_BRACKET_START
    old_nll = objective(bound)
    old_bound = bound
    far = None
    while bound <= 1e12:
        bound = 2.0 * bound
        nll = objective(bound)
        if nll > old_nll:
            far = bound
            break
        near = old_bound
        old_nll = nll
        old_bound = bound
    if far is None:
        raise RuntimeError("no finite upper bound for the Student-t copula degrees of freedom")

    result = minimize_scalar(objective, bounds=(near, far), method="bounded", options={"xatol": COPULA_NU_XTOL})
    nu_hat = float(result.x)
    _nll, corr = _approx_profile_nll(nu_hat, pseudo_obs, state["corr"])
    np.fill_diagonal(corr, 1.0)
    return corr, nu_hat


def sample_student_t_copula(corr: np.ndarray, nu: float, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n_samples`` joint pseudo-uniform vectors from the fitted
    Student-t copula (multivariate normal draws scaled by an independent
    chi-square mixing variable, mapped through the Student-t CDF), the
    construction used by `copularnd` (paper Section 3 and Appendix D)."""
    dim = corr.shape[0]
    chol_upper = linalg.cholesky(corr, lower=False)
    normals = rng.standard_normal(size=(n_samples, dim)) @ chol_upper
    chi2_scale = np.sqrt(rng.chisquare(df=nu, size=(n_samples, 1)) / nu)
    draws = normals / chi2_scale
    return stats.t.cdf(draws, df=nu)


@dataclass
class ConditionalFit:
    """One day's fitted ARMA-GARCH marginals and Student-t copula, cached so
    that sensitivity analyses over scenario count, random seed, and turnover
    cap reuse the same fitted conditional distribution (paper Section 4.9)."""

    transforms: list
    mus: np.ndarray
    sigmas: np.ndarray
    corr: np.ndarray
    nu: float
    marginal_params: list[np.ndarray | None] | None = None


def fit_conditional_model(
    window_returns: pd.DataFrame, prev_fit: ConditionalFit | None = None
) -> ConditionalFit:
    """Fit ARMA-GARCH-t marginals and Student-t copula on one estimation window."""
    n_assets = window_returns.shape[1]
    z_hats, mus, sigmas, transforms, next_params = [], [], [], [], []
    min_len = None
    prev_params_list = prev_fit.marginal_params if prev_fit is not None else None
    arr = window_returns.to_numpy()
    for i in range(n_assets):
        p_prev = prev_params_list[i] if prev_params_list is not None else None
        fit = fit_marginal(arr[:, i], prev_params=p_prev)
        transform = KernelTransform(fit.z_hat)
        z_hats.append(fit.z_hat)
        mus.append(fit.mu_hat)
        sigmas.append(fit.sigma_hat)
        transforms.append(transform)
        next_params.append(fit.params)
        min_len = fit.z_hat.size if min_len is None else min(min_len, fit.z_hat.size)

    pseudo_obs = np.column_stack(
        [clip_unit_interval(transforms[i].cdf(z_hats[i][-min_len:])) for i in range(n_assets)]
    )
    corr, nu = fit_student_t_copula(pseudo_obs)
    return ConditionalFit(
        transforms=transforms,
        mus=np.asarray(mus, dtype=float),
        sigmas=np.asarray(sigmas, dtype=float),
        corr=corr,
        nu=nu,
        marginal_params=next_params,
    )


def sample_conditional_scenarios(
    fit: ConditionalFit, n_scenarios: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``n_scenarios`` one-step-ahead scenario returns from an already
    fitted conditional model (paper Eqs. 9 and 12)."""
    n_assets = len(fit.transforms)
    u_scenarios = clip_unit_interval(sample_student_t_copula(fit.corr, fit.nu, n_scenarios, rng))
    scenario_returns = np.empty((n_scenarios, n_assets), dtype=float)
    for i in range(n_assets):
        z_sim = fit.transforms[i].inverse_cdf(u_scenarios[:, i])  # NOT recentered or rescaled
        scenario_returns[:, i] = fit.mus[i] + fit.sigmas[i] * z_sim
    return scenario_returns


def build_conditional_scenarios(
    window_returns: pd.DataFrame,
    n_scenarios: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """One-step-ahead conditional scenario returns for all assets in
    ``window_returns`` (paper Eqs. 3-13)."""
    fit = fit_conditional_model(window_returns)
    scenario_returns = sample_conditional_scenarios(fit, n_scenarios, rng)
    moments = np.column_stack([fit.mus, fit.sigmas])
    return scenario_returns, moments
