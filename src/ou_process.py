"""Exact discrete Ornstein-Uhlenbeck process, OU -> Kalman bridge, and profile likelihood."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from src.kalman import KalmanFilterResult, run_kalman_filter


@dataclass(frozen=True)
class OUProfileResult:
    """Profile log-likelihood scan and bounded optimization over mean-reversion rate kappa."""

    kappa_grid: np.ndarray
    profile_ll_grid: np.ndarray
    mu_hat_grid: np.ndarray
    sigma_hat_grid: np.ndarray
    kappa_hat: float
    mu_hat: float
    sigma_hat: float
    max_log_likelihood: float
    half_life_hat: float
    near_boundary_kappa: bool


def _exp_decay_factor(kappa: float, dt: float) -> float:
    """Compute 1 - exp(-kappa * dt) accurately for small |kappa * dt| via expm1."""
    if dt < 0.0:
        raise ValueError("Time step dt must be non-negative.")
    return float(-math.expm1(-kappa * dt))


def ou_transition_params(
    kappa: float,
    mu: float,
    sigma: float,
    dt: float,
    kappa_eps: float = 1e-10,
) -> tuple[float, float, float]:
    """Exact discrete transition parameters for dX_t = kappa (mu - X_t) dt + sigma dW_t:

        X_k = phi_k X_{k-1} + c_k + xi_k,   xi_k ~ N(0, q_k)

    where:
        phi_k = exp(-kappa * dt)
        c_k   = mu * (1 - exp(-kappa * dt))
        q_k   = (sigma^2 / (2 * kappa)) * (1 - exp(-2 * kappa * dt))
    """
    if sigma < 0.0:
        raise ValueError("Volatility parameter sigma must be non-negative.")
    if dt < 0.0:
        raise ValueError("Time increment dt must be non-negative.")
    if dt == 0.0:
        return 1.0, 0.0, 0.0

    if abs(kappa) < kappa_eps:
        # Taylor expansion around kappa -> 0:
        # exp(-k dt) ~ 1 - k dt + 0.5 (k dt)^2
        # (1 - exp(-2 k dt)) / (2 k) ~ dt * (1 - k dt + (2/3)(k dt)^2)
        kdt = kappa * dt
        phi = math.exp(-kdt)
        one_minus_phi = -math.expm1(-kdt)
        drift_offset = mu * one_minus_phi
        var_scale = dt * (1.0 - kdt + (2.0 / 3.0) * (kdt**2))
        q_var = (sigma**2) * max(var_scale, 0.0)
        return float(phi), float(drift_offset), float(q_var)

    phi = math.exp(-kappa * dt)
    one_minus_phi = -math.expm1(-kappa * dt)
    drift_offset = mu * one_minus_phi
    one_minus_phi2 = -math.expm1(-2.0 * kappa * dt)
    q_var = ((sigma**2) / (2.0 * kappa)) * one_minus_phi2
    return float(phi), float(drift_offset), float(max(q_var, 0.0))


def ou_stationary_variance(
    kappa: float,
    sigma: float,
    kappa_eps: float = 1e-10,
) -> float:
    """Stationary variance sigma^2 / (2 * kappa) for kappa > 0."""
    if sigma < 0.0:
        raise ValueError("Volatility parameter sigma must be non-negative.")
    if kappa <= 0.0 or abs(kappa) < kappa_eps:
        raise ValueError("Stationary OU variance requires strictly positive kappa.")
    return float((sigma**2) / (2.0 * kappa))


def ou_half_life(kappa: float, min_kappa: float = 1e-12) -> float:
    """Half-life ln(2) / kappa; returns np.inf when kappa is non-positive or near zero."""
    if kappa <= min_kappa:
        return float("inf")
    return float(math.log(2.0) / kappa)


def simulate_ou_exact(
    n_steps: int,
    kappa: float,
    mu: float,
    sigma: float,
    dt: float | Sequence[float] = 1.0,
    x0: float | None = None,
    stationary_init: bool = True,
    obs_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate an exact discrete OU path x_1..x_T and optional noisy observations y_1..y_T.

    Returns (t_grid, x_path, y_obs) of length n_steps.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    if obs_noise_std < 0.0:
        raise ValueError("obs_noise_std must be non-negative.")
    if isinstance(dt, (int, float)):
        dts = np.full(n_steps, float(dt), dtype=np.float64)
    else:
        dts = np.asarray(list(dt), dtype=np.float64)
        if dts.shape != (n_steps,):
            raise ValueError(f"dt sequence must have length {n_steps}, got {dts.shape}.")
    if np.any(dts < 0.0):
        raise ValueError("All dt values must be non-negative.")

    gen = np.random.default_rng() if rng is None else rng

    if x0 is not None:
        x_curr = float(x0)
    elif stationary_init:
        stat_var = ou_stationary_variance(kappa=kappa, sigma=sigma)
        x_curr = float(mu + math.sqrt(stat_var) * gen.standard_normal())
    else:
        x_curr = float(mu)

    t_grid = np.cumsum(dts)
    x_path = np.zeros(n_steps, dtype=np.float64)

    for k in range(n_steps):
        phi, c_drift, q_var = ou_transition_params(
            kappa=kappa, mu=mu, sigma=sigma, dt=float(dts[k])
        )
        shock = math.sqrt(q_var) * float(gen.standard_normal()) if q_var > 0.0 else 0.0
        x_curr = phi * x_curr + c_drift + shock
        x_path[k] = x_curr

    if obs_noise_std > 0.0:
        y_obs = x_path + obs_noise_std * gen.standard_normal(n_steps)
    else:
        y_obs = x_path.copy()

    return t_grid, x_path, y_obs


def build_ou_state_space_inputs(
    kappa: float,
    mu: float,
    sigma: float,
    obs_noise_std: float,
    dt: float | Sequence[float],
    n_steps: int,
    x0_mean: float | None = None,
    P0_cov: float | None = None,
    stationary_prior: bool = True,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map OU parameters and step increments dt_k into Kalman filter inputs:

        (x0_init, P0_init, F_seq, H_mat, Q_seq, R_mat, B_mat, u_seq)

    where:
        x_k = F_k x_{k-1} + B_k u_k + w_k,   w_k ~ N(0, Q_k)
        y_k = H_k x_k + v_k,               v_k ~ N(0, R_k)
    """
    if obs_noise_std < 0.0:
        raise ValueError("obs_noise_std must be non-negative.")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")

    if isinstance(dt, (int, float)):
        dts = np.full(n_steps, float(dt), dtype=np.float64)
    else:
        dts = np.asarray(list(dt), dtype=np.float64)
        if dts.shape != (n_steps,):
            raise ValueError(f"dt sequence must have length {n_steps}, got {dts.shape}.")

    F_seq = np.zeros((n_steps, 1, 1), dtype=np.float64)
    Q_seq = np.zeros((n_steps, 1, 1), dtype=np.float64)
    u_seq = np.zeros((n_steps, 1), dtype=np.float64)

    for k in range(n_steps):
        phi, c_drift, q_var = ou_transition_params(
            kappa=kappa, mu=mu, sigma=sigma, dt=float(dts[k])
        )
        F_seq[k, 0, 0] = phi
        Q_seq[k, 0, 0] = q_var
        u_seq[k, 0] = c_drift

    H_mat = np.array([[1.0]], dtype=np.float64)
    B_mat = np.array([[1.0]], dtype=np.float64)
    R_mat = np.array([[obs_noise_std**2]], dtype=np.float64)

    x0_init = float(mu if x0_mean is None else x0_mean)
    if P0_cov is not None:
        P0_init = float(P0_cov)
    elif stationary_prior:
        P0_init = ou_stationary_variance(kappa=kappa, sigma=sigma)
    else:
        P0_init = 0.0

    return x0_init, P0_init, F_seq, H_mat, Q_seq, R_mat, B_mat, u_seq


def filter_ou_observations(
    y_obs: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    obs_noise_std: float,
    dt: float | Sequence[float] = 1.0,
    x0_mean: float | None = None,
    P0_cov: float | None = None,
    stationary_prior: bool = True,
) -> KalmanFilterResult:
    """Run the linear-Gaussian Kalman filter on an OU state-space model."""
    y_arr = np.asarray(y_obs, dtype=np.float64).reshape(-1)
    n_steps = y_arr.shape[0]
    x0_init, P0_init, F_seq, H_mat, Q_seq, R_mat, B_mat, u_seq = build_ou_state_space_inputs(
        kappa=kappa,
        mu=mu,
        sigma=sigma,
        obs_noise_std=obs_noise_std,
        dt=dt,
        n_steps=n_steps,
        x0_mean=x0_mean,
        P0_cov=P0_cov,
        stationary_prior=stationary_prior,
    )
    return run_kalman_filter(
        observations=y_arr[:, None],
        x0_mean=np.array([x0_init], dtype=np.float64),
        P0_cov=np.array([[P0_init]], dtype=np.float64),
        F=F_seq,
        H=H_mat,
        Q=Q_seq,
        R=R_mat,
        u=u_seq,
        B=B_mat,
    )


def _concentrated_mu_sigma_at_kappa(
    y_arr: np.ndarray,
    dts: np.ndarray,
    kappa: float,
    obs_noise_std: float,
    stationary_prior: bool = True,
) -> tuple[float, float, float]:
    """Concentrate out (mu, sigma) for fixed kappa > 0 without nested optimizers."""
    y_mean = float(np.mean(y_arr))
    y_span = max(float(np.std(y_arr)) * 2.5, 0.5)
    mu_candidates = np.linspace(y_mean - y_span, y_mean + y_span, 11)
    sigma_candidates = np.geomspace(1e-3, max(float(np.std(y_arr)) * 3.0, 0.5), 12)

    best_ll = -np.inf
    best_mu = y_mean
    best_sigma = max(float(np.std(y_arr)), 1e-3)

    for mu_c in mu_candidates:
        for sig_c in sigma_candidates:
            res = filter_ou_observations(
                y_obs=y_arr,
                kappa=kappa,
                mu=float(mu_c),
                sigma=float(sig_c),
                obs_noise_std=obs_noise_std,
                dt=dts,
                stationary_prior=stationary_prior,
            )
            if math.isfinite(res.log_likelihood) and res.log_likelihood > best_ll:
                best_ll = res.log_likelihood
                best_mu = float(mu_c)
                best_sigma = float(sig_c)

    def neg_ll_sigma(s_val: float) -> float:
        r = filter_ou_observations(
            y_obs=y_arr,
            kappa=kappa,
            mu=best_mu,
            sigma=float(s_val),
            obs_noise_std=obs_noise_std,
            dt=dts,
            stationary_prior=stationary_prior,
        )
        return -r.log_likelihood if math.isfinite(r.log_likelihood) else np.inf

    low_s = max(1e-4, best_sigma * 0.25)
    high_s = max(best_sigma * 3.0, 0.5)
    res_sig = minimize_scalar(neg_ll_sigma, bounds=(low_s, high_s), method="bounded")
    if res_sig.success and math.isfinite(-float(res_sig.fun)):
        best_sigma = float(res_sig.x)
        best_ll = -float(res_sig.fun)

    return best_mu, best_sigma, float(best_ll)


def profile_log_likelihood_kappa(
    y_obs: np.ndarray,
    obs_noise_std: float,
    dt: float | Sequence[float] = 1.0,
    kappa_grid: np.ndarray | None = None,
    stationary_prior: bool = True,
    boundary_tol: float = 1e-3,
) -> OUProfileResult:
    """Compute profile log-likelihood over kappa and inspect near-zero boundary behavior."""
    y_arr = np.asarray(y_obs, dtype=np.float64).reshape(-1)
    n_steps = y_arr.shape[0]
    if isinstance(dt, (int, float)):
        dts = np.full(n_steps, float(dt), dtype=np.float64)
    else:
        dts = np.asarray(list(dt), dtype=np.float64)

    if kappa_grid is None:
        grid = np.geomspace(1e-4, 5.0, 25)
    else:
        grid = np.asarray(kappa_grid, dtype=np.float64)
        if grid.ndim != 1 or grid.size < 2 or np.any(grid <= 0.0):
            raise ValueError("kappa_grid must be a 1D array of positive values with length >= 2.")

    ll_vals = np.zeros_like(grid, dtype=np.float64)
    mu_vals = np.zeros_like(grid, dtype=np.float64)
    sig_vals = np.zeros_like(grid, dtype=np.float64)

    for idx, k_val in enumerate(grid):
        m_hat, s_hat, ll_val = _concentrated_mu_sigma_at_kappa(
            y_arr=y_arr,
            dts=dts,
            kappa=float(k_val),
            obs_noise_std=obs_noise_std,
            stationary_prior=stationary_prior,
        )
        mu_vals[idx] = m_hat
        sig_vals[idx] = s_hat
        ll_vals[idx] = ll_val

    best_idx = int(np.argmax(ll_vals))
    kappa_init = float(grid[best_idx])
    left_k = float(grid[max(best_idx - 1, 0)])
    right_k = float(grid[min(best_idx + 1, grid.size - 1)])

    def neg_profile_ll(k_val: float) -> float:
        _, _, ll_val = _concentrated_mu_sigma_at_kappa(
            y_arr=y_arr,
            dts=dts,
            kappa=float(k_val),
            obs_noise_std=obs_noise_std,
            stationary_prior=stationary_prior,
        )
        return -ll_val if math.isfinite(ll_val) else np.inf

    opt = minimize_scalar(neg_profile_ll, bounds=(left_k, right_k), method="bounded")
    if opt.success and math.isfinite(-float(opt.fun)):
        kappa_hat = float(opt.x)
        mu_hat, sigma_hat, max_ll = _concentrated_mu_sigma_at_kappa(
            y_arr=y_arr,
            dts=dts,
            kappa=kappa_hat,
            obs_noise_std=obs_noise_std,
            stationary_prior=stationary_prior,
        )
    else:
        kappa_hat = kappa_init
        mu_hat = float(mu_vals[best_idx])
        sigma_hat = float(sig_vals[best_idx])
        max_ll = float(ll_vals[best_idx])

    near_boundary = bool(
        kappa_hat <= float(np.min(grid)) * (1.0 + 1e-2) or kappa_hat <= boundary_tol
    )

    return OUProfileResult(
        kappa_grid=grid,
        profile_ll_grid=ll_vals,
        mu_hat_grid=mu_vals,
        sigma_hat_grid=sig_vals,
        kappa_hat=kappa_hat,
        mu_hat=mu_hat,
        sigma_hat=sigma_hat,
        max_log_likelihood=max_ll,
        half_life_hat=ou_half_life(kappa_hat),
        near_boundary_kappa=near_boundary,
    )


def timestamps_to_dts(timestamps: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a strictly increasing sequence of observation timestamps t_1..t_T into step deltas.

    Uses dt_0 = t_0 (assuming t=0 origin) and dt_k = t_k - t_{k-1} for k >= 1.
    """
    t_arr = np.asarray(list(timestamps), dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 1:
        raise ValueError("timestamps must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("timestamps must contain only finite values.")
    dts = np.empty_like(t_arr)
    dts[0] = t_arr[0]
    dts[1:] = np.diff(t_arr)
    if np.any(dts < 0.0):
        raise ValueError("timestamps must be non-decreasing with non-negative increments.")
    return dts


def collapse_missing_observations(
    y_obs: np.ndarray,
    dts: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Omit non-finite (NaN) observation slots while summing elapsed dt across gaps.

    For a single missing observation at index k with step dt_k followed by index k+1 with
    step dt_{k+1}, omitting index k yields a combined transition interval dt_k + dt_{k+1}.
    """
    y_arr = np.asarray(y_obs, dtype=np.float64).reshape(-1)
    dt_arr = np.asarray(list(dts), dtype=np.float64).reshape(-1)
    if y_arr.shape != dt_arr.shape:
        raise ValueError("y_obs and dts must have identical shape.")

    kept_y: list[float] = []
    kept_dt: list[float] = []
    accum_dt = 0.0
    for y_val, dt_val in zip(y_arr, dt_arr):
        accum_dt += float(dt_val)
        if math.isfinite(float(y_val)):
            kept_y.append(float(y_val))
            kept_dt.append(accum_dt)
            accum_dt = 0.0

    return np.asarray(kept_y, dtype=np.float64), np.asarray(kept_dt, dtype=np.float64)


@dataclass(frozen=True)
class OUInferenceSummary:
    """MLE point estimates, observed Fisher information, and delta-method standard errors."""

    kappa_hat: float
    mu_hat: float
    sigma_hat: float
    half_life_hat: float
    log_likelihood: float
    observed_information: np.ndarray   # -H_ll at (kappa_hat, mu_hat, sigma_hat)
    param_cov: np.ndarray              # Pseudo-inverse / regularized inverse of observed info
    se_kappa: float
    se_mu: float
    se_sigma: float
    se_half_life: float
    near_boundary_kappa: bool
    boundary_warning: str | None


def _joint_log_likelihood_ou(
    y_arr: np.ndarray,
    dts: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    obs_noise_std: float,
    stationary_prior: bool = True,
) -> float:
    """Evaluate Kalman prediction-error log-likelihood for given (kappa, mu, sigma)."""
    if kappa <= 0.0 or sigma <= 0.0:
        return -np.inf
    try:
        res = filter_ou_observations(
            y_obs=y_arr,
            kappa=kappa,
            mu=mu,
            sigma=sigma,
            obs_noise_std=obs_noise_std,
            dt=dts,
            stationary_prior=stationary_prior,
        )
        return float(res.log_likelihood) if math.isfinite(res.log_likelihood) else -np.inf
    except (ValueError, np.linalg.LinAlgError):
        return -np.inf


def estimate_ou_fisher_and_delta_se(
    y_obs: np.ndarray,
    obs_noise_std: float,
    dt: float | Sequence[float] = 1.0,
    kappa_grid: np.ndarray | None = None,
    stationary_prior: bool = True,
    boundary_tol: float = 1e-3,
) -> OUInferenceSummary:
    """Compute MLE, observed Fisher information -grad^2 ell(theta_hat), and delta-method SEs."""
    y_arr = np.asarray(y_obs, dtype=np.float64).reshape(-1)
    n_steps = y_arr.shape[0]
    if isinstance(dt, (int, float)):
        dts = np.full(n_steps, float(dt), dtype=np.float64)
    else:
        dts = np.asarray(list(dt), dtype=np.float64)

    prof = profile_log_likelihood_kappa(
        y_obs=y_arr,
        obs_noise_std=obs_noise_std,
        dt=dts,
        kappa_grid=kappa_grid,
        stationary_prior=stationary_prior,
        boundary_tol=boundary_tol,
    )

    theta_hat = np.array([prof.kappa_hat, prof.mu_hat, prof.sigma_hat], dtype=np.float64)
    eps_vec = np.array(
        [
            max(1e-4 * max(abs(theta_hat[0]), 1e-3), 1e-5),
            max(1e-4 * max(abs(theta_hat[1]), 1e-2), 1e-4),
            max(1e-4 * max(abs(theta_hat[2]), 1e-2), 1e-4),
        ],
        dtype=np.float64,
    )

    def f_theta(th: np.ndarray) -> float:
        return _joint_log_likelihood_ou(
            y_arr=y_arr,
            dts=dts,
            kappa=float(th[0]),
            mu=float(th[1]),
            sigma=float(th[2]),
            obs_noise_std=obs_noise_std,
            stationary_prior=stationary_prior,
        )

    hess_ll = np.zeros((3, 3), dtype=np.float64)
    f0 = f_theta(theta_hat)

    for i in range(3):
        ei = np.zeros(3, dtype=np.float64)
        ei[i] = eps_vec[i]
        f_plus = f_theta(theta_hat + ei)
        f_minus = f_theta(theta_hat - ei)
        if math.isfinite(f_plus) and math.isfinite(f_minus) and math.isfinite(f0):
            hess_ll[i, i] = (f_plus - 2.0 * f0 + f_minus) / (eps_vec[i] ** 2)

        for j in range(i + 1, 3):
            ej = np.zeros(3, dtype=np.float64)
            ej[j] = eps_vec[j]
            f_pp = f_theta(theta_hat + ei + ej)
            f_pm = f_theta(theta_hat + ei - ej)
            f_mp = f_theta(theta_hat - ei + ej)
            f_mm = f_theta(theta_hat - ei - ej)
            if all(math.isfinite(val) for val in (f_pp, f_pm, f_mp, f_mm)):
                val_ij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps_vec[i] * eps_vec[j])
                hess_ll[i, j] = val_ij
                hess_ll[j, i] = val_ij

    obs_info = 0.5 * ((-hess_ll) + (-hess_ll).T)
    eigvals, eigvecs = np.linalg.eigh(obs_info)
    # Regularize near-zero or negative curvature directions for numerical stability
    clamped_eigs = np.maximum(eigvals, 1e-8)
    param_cov = eigvecs @ np.diag(1.0 / clamped_eigs) @ eigvecs.T
    param_cov = 0.5 * (param_cov + param_cov.T)

    se_kappa = float(math.sqrt(max(param_cov[0, 0], 0.0)))
    se_mu = float(math.sqrt(max(param_cov[1, 1], 0.0)))
    se_sigma = float(math.sqrt(max(param_cov[2, 2], 0.0)))

    # Delta method for tau_{1/2} = ln(2) / kappa: |d(tau)/d(kappa)| = ln(2) / kappa^2
    if prof.kappa_hat > boundary_tol and math.isfinite(prof.half_life_hat):
        deriv_tau_kappa = math.log(2.0) / (prof.kappa_hat ** 2)
        se_half_life = float(abs(deriv_tau_kappa) * se_kappa)
    else:
        se_half_life = float("inf")

    warning_msg: str | None = None
    if prof.near_boundary_kappa or np.any(eigvals <= 1e-6):
        warning_msg = (
            f"Boundary / weak-curvature warning near kappa_hat={prof.kappa_hat:.4e} "
            f"(min observed info eig={float(np.min(eigvals)):.4e}): "
            "asymptotic normal / delta-method half-life SEs may be unreliable as kappa -> 0+."
        )

    return OUInferenceSummary(
        kappa_hat=prof.kappa_hat,
        mu_hat=prof.mu_hat,
        sigma_hat=prof.sigma_hat,
        half_life_hat=prof.half_life_hat,
        log_likelihood=prof.max_log_likelihood,
        observed_information=obs_info,
        param_cov=param_cov,
        se_kappa=se_kappa,
        se_mu=se_mu,
        se_sigma=se_sigma,
        se_half_life=se_half_life,
        near_boundary_kappa=prof.near_boundary_kappa,
        boundary_warning=warning_msg,
    )
