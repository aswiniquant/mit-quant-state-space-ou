"""Diagnostic checks for innovation MDS vs. cumulative martingale, MMSE collapse, and Joseph stability."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, solve_triangular

from src.kalman import (
    KalmanFilterResult,
    joseph_covariance_update,
    naive_covariance_update,
    run_kalman_filter,
)


@dataclass(frozen=True)
class MartingaleDiagnostics:
    """Comparison between innovation martingale difference sequence {nu_k} and cumulative sum M_n."""

    whitened_innovations: np.ndarray       # Shape: (T, d_y) — L_k^{-1} \nu_k
    cumulative_innovations: np.ndarray     # Shape: (T, d_y) — M_n = \sum_{k=1}^n \nu_k
    cumulative_whitened: np.ndarray        # Shape: (T, d_y) — \tilde{M}_n = \sum_{k=1}^n \tilde{\nu}_k
    innov_mean_norm: float                 # || mean_k(\tilde{\nu}_k) ||_2
    innov_lag1_autocorr_max: float         # Max lag-1 autocorrelation across whitened channels
    cum_variance_ratio: float              # Var(cumulative_innovations) / Var(innovations) mean across channels


@dataclass(frozen=True)
class CollapseComparison:
    """Comparison of general stochastic state-space vs. P_{0|-1}=0, Q_k=0 affine-deterministic collapse."""

    general_filter: KalmanFilterResult
    collapsed_filter: KalmanFilterResult
    max_collapsed_P_pred_norm: float
    max_collapsed_P_filt_norm: float
    collapsed_innovation_rmse: float


@dataclass(frozen=True)
class CovarianceStabilityReport:
    """Numerical comparison between Joseph form and naive (I - K H) P_{k|k-1} covariance updates."""

    joseph_max_skew: float
    naive_max_skew: float
    joseph_min_eig: float
    naive_min_eig: float
    joseph_psd_violations: int
    naive_psd_violations: int


def _whiten_innovations(
    innovations: np.ndarray,
    S_innov: np.ndarray,
    jitter: float = 1e-12,
) -> np.ndarray:
    """Whiten each innovation nu_k via S_k = L_k L_k^T => z_k = L_k^{-1} nu_k."""
    T, d_y = innovations.shape
    whitened = np.zeros((T, d_y), dtype=np.float64)
    eye = np.eye(d_y, dtype=np.float64)

    for k in range(T):
        S_sym = 0.5 * (S_innov[k] + S_innov[k].T)
        try:
            c_fac, _ = cho_factor(S_sym, lower=True, check_finite=True)
        except np.linalg.LinAlgError:
            c_fac, _ = cho_factor(S_sym + jitter * eye, lower=True, check_finite=True)
        L = np.tril(c_fac)
        whitened[k] = solve_triangular(L, innovations[k], lower=True, check_finite=False)

    return whitened


def _lag1_autocorr_1d(series: np.ndarray) -> float:
    """Sample lag-1 autocorrelation of a 1D array; returns 0.0 if variance is negligible."""
    x = np.asarray(series, dtype=np.float64)
    if x.size < 3:
        return 0.0
    x0 = x[:-1] - np.mean(x[:-1])
    x1 = x[1:] - np.mean(x[1:])
    denom = float(np.linalg.norm(x0) * np.linalg.norm(x1))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(x0, x1) / denom)


def evaluate_innovation_martingale(kf_result: KalmanFilterResult) -> MartingaleDiagnostics:
    """Evaluate whitened innovation MDS properties versus cumulative innovation sums M_n."""
    mask = kf_result.obs_mask
    nu = kf_result.innovations[mask]
    S = kf_result.S_innov[mask]
    T, d_y = nu.shape

    whitened = _whiten_innovations(nu, S)
    cum_nu = np.cumsum(nu, axis=0)
    cum_whitened = np.cumsum(whitened, axis=0)

    mean_vec = np.mean(whitened, axis=0) if T > 0 else np.zeros(d_y, dtype=np.float64)
    innov_mean_norm = float(np.linalg.norm(mean_vec))

    lag1_corrs = [_lag1_autocorr_1d(whitened[:, j]) for j in range(d_y)]
    max_lag1 = float(np.max(lag1_corrs)) if lag1_corrs else 0.0

    ratios: list[float] = []
    for j in range(d_y):
        var_nu = float(np.var(nu[:, j], ddof=1)) if T > 1 else 0.0
        var_cum = float(np.var(cum_nu[:, j], ddof=1)) if T > 1 else 0.0
        if var_nu > 1e-15:
            ratios.append(var_cum / var_nu)
    cum_var_ratio = float(np.mean(ratios)) if ratios else 0.0

    return MartingaleDiagnostics(
        whitened_innovations=whitened,
        cumulative_innovations=cum_nu,
        cumulative_whitened=cum_whitened,
        innov_mean_norm=innov_mean_norm,
        innov_lag1_autocorr_max=max_lag1,
        cum_variance_ratio=cum_var_ratio,
    )


def compare_mmse_and_zero_noise_collapse(
    observations: np.ndarray,
    x0_mean: np.ndarray,
    P0_cov: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    u: np.ndarray | None = None,
    B: np.ndarray | None = None,
) -> CollapseComparison:
    """Compare general linear-Gaussian filtering against the P_{0|-1} = 0, Q_k = 0 collapse."""
    general_res = run_kalman_filter(
        observations=observations,
        x0_mean=x0_mean,
        P0_cov=P0_cov,
        F=F,
        H=H,
        Q=Q,
        R=R,
        u=u,
        B=B,
    )

    P0_arr = np.asarray(P0_cov, dtype=np.float64)
    Q_arr = np.asarray(Q, dtype=np.float64)
    zero_P0 = np.zeros_like(P0_arr, dtype=np.float64)
    zero_Q = np.zeros_like(Q_arr, dtype=np.float64)

    collapsed_res = run_kalman_filter(
        observations=observations,
        x0_mean=x0_mean,
        P0_cov=zero_P0,
        F=F,
        H=H,
        Q=zero_Q,
        R=R,
        u=u,
        B=B,
    )

    max_P_pred = float(np.max(np.linalg.norm(collapsed_res.P_pred, ord=2, axis=(-2, -1))))
    max_P_filt = float(np.max(np.linalg.norm(collapsed_res.P_filt, ord=2, axis=(-2, -1))))
    rmse = float(np.sqrt(np.mean(np.square(collapsed_res.innovations))))

    return CollapseComparison(
        general_filter=general_res,
        collapsed_filter=collapsed_res,
        max_collapsed_P_pred_norm=max_P_pred,
        max_collapsed_P_filt_norm=max_P_filt,
        collapsed_innovation_rmse=rmse,
    )


def compare_joseph_vs_naive_covariance(
    P_pred_seq: np.ndarray,
    H_seq: np.ndarray,
    R_seq: np.ndarray,
    K_seq: np.ndarray,
    eig_tol: float = -1e-12,
) -> CovarianceStabilityReport:
    """Audit symmetry skew and PSD eigenvalues across a sequence of covariance updates."""
    T = P_pred_seq.shape[0]
    joseph_skews: list[float] = []
    naive_skews: list[float] = []
    joseph_eigs: list[float] = []
    naive_eigs: list[float] = []
    joseph_violations = 0
    naive_violations = 0

    for k in range(T):
        Pk = P_pred_seq[k]
        Hk = H_seq[k]
        Rk = R_seq[k]
        Kk = K_seq[k]

        Pj = joseph_covariance_update(Pk, Hk, Rk, Kk)
        Pn = naive_covariance_update(Pk, Hk, Kk)

        joseph_skews.append(float(np.linalg.norm(Pj - Pj.T, ord="fro")))
        naive_skews.append(float(np.linalg.norm(Pn - Pn.T, ord="fro")))

        ej = float(np.min(np.linalg.eigvalsh(0.5 * (Pj + Pj.T))))
        en = float(np.min(np.linalg.eigvalsh(0.5 * (Pn + Pn.T))))
        joseph_eigs.append(ej)
        naive_eigs.append(en)

        if ej < eig_tol:
            joseph_violations += 1
        if en < eig_tol:
            naive_violations += 1

    return CovarianceStabilityReport(
        joseph_max_skew=float(np.max(joseph_skews)) if joseph_skews else 0.0,
        naive_max_skew=float(np.max(naive_skews)) if naive_skews else 0.0,
        joseph_min_eig=float(np.min(joseph_eigs)) if joseph_eigs else 0.0,
        naive_min_eig=float(np.min(naive_eigs)) if naive_eigs else 0.0,
        joseph_psd_violations=joseph_violations,
        naive_psd_violations=naive_violations,
    )


@dataclass(frozen=True)
class InnovationSpecificationReport:
    """Diagnostic test results for innovation whiteness and standardized variance."""

    n_valid_steps: int
    mean_abs_z: float
    variance_ratio: float           # Empirical variance of standardized innovations vs. 1.0
    ljung_box_stat: float           # Box-Pierce / Ljung-Box style portmanteau statistic
    ljung_box_pvalue: float         # Chi-square survival p-value (df = lags)
    passes_specification: bool


def assess_innovation_specification(
    kf_result: KalmanFilterResult,
    lags: int = 5,
    alpha: float = 0.05,
) -> InnovationSpecificationReport:
    """Test whether whitened innovations match white noise N(0, I) or show misspecification."""
    from scipy.stats import chi2

    mask = kf_result.obs_mask
    valid_nu = kf_result.innovations[mask]
    valid_S = kf_result.S_innov[mask]
    n_obs = int(valid_nu.shape[0])

    if n_obs < max(lags + 2, 6):
        return InnovationSpecificationReport(
            n_valid_steps=n_obs,
            mean_abs_z=0.0,
            variance_ratio=1.0,
            ljung_box_stat=0.0,
            ljung_box_pvalue=1.0,
            passes_specification=True,
        )

    z_mat = _whiten_innovations(valid_nu, valid_S)
    # Use first channel (or norm/average across channels) for scalar portmanteau check
    z_1d = z_mat[:, 0] if z_mat.shape[1] == 1 else np.linalg.norm(z_mat, axis=1) / np.sqrt(
        z_mat.shape[1]
    )
    z_centered = z_1d - np.mean(z_1d)
    denom = float(np.dot(z_centered, z_centered))

    eff_lags = min(lags, max(1, n_obs // 4))
    lb_stat = 0.0
    if denom > 1e-15:
        for h in range(1, eff_lags + 1):
            rho_h = float(np.dot(z_centered[:-h], z_centered[h:]) / denom)
            lb_stat += float(n_obs * (n_obs + 2) * (rho_h ** 2) / max(n_obs - h, 1))

    lb_pval = float(chi2.sf(lb_stat, df=eff_lags))
    var_ratio = float(np.var(z_1d, ddof=1))
    mean_abs_z = float(abs(np.mean(z_1d)))

    # Well-specified N(0, 1) innovations have mean near 0, variance ratio near 1, and non-significant LB
    passes = bool(
        (lb_pval >= alpha)
        and (mean_abs_z <= 3.0 / np.sqrt(n_obs))
        and (0.65 <= var_ratio <= 1.45)
    )

    return InnovationSpecificationReport(
        n_valid_steps=n_obs,
        mean_abs_z=mean_abs_z,
        variance_ratio=var_ratio,
        ljung_box_stat=float(lb_stat),
        ljung_box_pvalue=lb_pval,
        passes_specification=passes,
    )
