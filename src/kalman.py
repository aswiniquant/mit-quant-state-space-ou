"""Linear-Gaussian Kalman filter, RTS smoother, Joseph update, and prediction-error likelihood."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


@dataclass(frozen=True)
class KalmanFilterResult:
    """Outputs of a forward linear-Gaussian Kalman filter pass over T steps."""

    x_pred: np.ndarray          # Shape: (T, d_x) — \hat{x}_{k|k-1}
    P_pred: np.ndarray          # Shape: (T, d_x, d_x) — P_{k|k-1}
    x_filt: np.ndarray          # Shape: (T, d_x) — \hat{x}_{k|k}
    P_filt: np.ndarray          # Shape: (T, d_x, d_x) — P_{k|k}
    innovations: np.ndarray     # Shape: (T, d_y) — \nu_k = y_k - H_k \hat{x}_{k|k-1} (NaN on missing obs)
    S_innov: np.ndarray         # Shape: (T, d_y, d_y) — S_k = H_k P_{k|k-1} H_k^T + R_k
    kalman_gains: np.ndarray    # Shape: (T, d_x, d_y) — K_k (zeros on missing obs)
    obs_mask: np.ndarray        # Shape: (T,) bool — True where observation y_k is finite
    log_likelihood: float       # \ell(\vartheta) via prediction-error decomposition
    jitter_steps: int           # Count of steps requiring diagonal jitter fallback


@dataclass(frozen=True)
class RTSSmootherResult:
    """Outputs of a backward Rauch-Tung-Striebel (RTS) smoothing pass over T steps."""

    x_smooth: np.ndarray        # Shape: (T, d_x) — \hat{x}_{k|T}
    P_smooth: np.ndarray        # Shape: (T, d_x, d_x) — P_{k|T}
    smoother_gains: np.ndarray  # Shape: (T - 1, d_x, d_x) — G_k for k = 0..T-2
    fallback_steps: int         # Count of backward steps using jitter or lstsq fallback


def _symmetrize(mat: np.ndarray) -> np.ndarray:
    """Return 0.5 * (M + M^T) to eliminate floating-point skew drift."""
    return 0.5 * (mat + mat.T)


def joseph_covariance_update(
    P_pred: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Compute posterior covariance via the Joseph form:

        P_{k|k} = (I - K H) P_{k|k-1} (I - K H)^T + K R K^T

    Preserves symmetry and positive semi-definiteness for any conformable gain K,
    including suboptimal gains or boundary cases where P_pred or R is singular/zero.
    """
    P_arr = np.asarray(P_pred, dtype=np.float64)
    H_arr = np.asarray(H, dtype=np.float64)
    R_arr = np.asarray(R, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)

    d_x = P_arr.shape[0]
    eye = np.eye(d_x, dtype=np.float64)
    ikh = eye - K_arr @ H_arr

    term_state = ikh @ P_arr @ ikh.T
    term_meas = K_arr @ R_arr @ K_arr.T
    return _symmetrize(term_state + term_meas)


def naive_covariance_update(
    P_pred: np.ndarray,
    H: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Standard (I - K H) P_{k|k-1} update (for numerical comparison only)."""
    P_arr = np.asarray(P_pred, dtype=np.float64)
    H_arr = np.asarray(H, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    d_x = P_arr.shape[0]
    return (np.eye(d_x, dtype=np.float64) - K_arr @ H_arr) @ P_arr


def _cholesky_solve_gain_and_likelihood_terms(
    S: np.ndarray,
    H: np.ndarray,
    P_pred: np.ndarray,
    nu: np.ndarray,
    base_jitter: float = 1e-12,
    max_jitter_tries: int = 8,
) -> tuple[np.ndarray, float, float, bool]:
    """Factor S = L L^T (lower triangular) and compute:
    - Kalman gain K via two triangular solves on S K^T = H P_pred^T:
              1) Forward substitution:  L Z = H P_pred^T
              2) Backward substitution: L^T K^T = Z  =>  K = (K^T)^T
    - log(det(S)) = 2 * sum(log(diag(L)))
    - quadratic form nu^T S^{-1} nu via forward substitution L z = nu -> ||z||_2^2

    Falls back to small diagonal jitter if S is numerically near-singular.
    """
    d_y = S.shape[0]
    S_sym = _symmetrize(S)
    rhs_gain = H @ P_pred.T  # Shape: (d_y, d_x)

    used_jitter = False
    for attempt in range(max_jitter_tries):
        jitter = 0.0 if attempt == 0 else base_jitter * (10.0 ** (attempt - 1))
        S_work = S_sym if jitter == 0.0 else S_sym + jitter * np.eye(d_y, dtype=np.float64)
        try:
            c_and_lower = cho_factor(S_work, lower=True, check_finite=True)
            L = np.tril(c_and_lower[0])
            diag_L = np.diag(L)
            if np.any(diag_L <= 0.0):
                raise np.linalg.LinAlgError("Non-positive diagonal in Cholesky factor.")

            log_det_S = float(2.0 * np.sum(np.log(diag_L)))

            # Stage 1 (forward substitution): L Z = H P_pred^T
            Z = solve_triangular(L, rhs_gain, lower=True, unit_diagonal=False, check_finite=False)
            # Stage 2 (backward substitution): L^T K_T = Z
            K_T = solve_triangular(
                L.T, Z, lower=False, unit_diagonal=False, check_finite=False
            )
            K = K_T.T

            # Quadratic term nu^T S^{-1} nu via Cholesky solve
            sol_nu = cho_solve(c_and_lower, nu, check_finite=False)
            quad_term = float(nu.T @ sol_nu)

            used_jitter = attempt > 0
            return K, log_det_S, quad_term, used_jitter
        except np.linalg.LinAlgError:
            continue

    raise np.linalg.LinAlgError(
        f"Innovation covariance S remained non-SPD after {max_jitter_tries} jitter attempts."
    )


def _solve_smoother_gain(
    P_pred_next: np.ndarray,
    F_next: np.ndarray,
    P_filt_curr: np.ndarray,
    base_jitter: float = 1e-12,
    max_jitter_tries: int = 8,
) -> tuple[np.ndarray, bool]:
    """Solve P_{k+1|k} G_k^T = F_{k+1} P_{k|k} for smoother gain G_k without explicit inverse."""
    P_next_sym = _symmetrize(P_pred_next)
    rhs = F_next @ P_filt_curr  # Shape: (d_x, d_x)
    d_x = P_next_sym.shape[0]

    for attempt in range(max_jitter_tries):
        jitter = 0.0 if attempt == 0 else base_jitter * (10.0 ** (attempt - 1))
        P_work = (
            P_next_sym if jitter == 0.0 else P_next_sym + jitter * np.eye(d_x, dtype=np.float64)
        )
        try:
            c_and_lower = cho_factor(P_work, lower=True, check_finite=True)
            G_T = cho_solve(c_and_lower, rhs, check_finite=False)
            return G_T.T, (attempt > 0)
        except np.linalg.LinAlgError:
            continue

    # Least-squares fallback when P_{k+1|k} is singular (e.g., zero process noise & zero initial cov)
    G_T, _, _, _ = np.linalg.lstsq(P_next_sym, rhs, rcond=None)
    return G_T.T, True


def _expand_per_step_matrices(
    mat_or_seq: np.ndarray | Sequence[np.ndarray],
    T: int,
    expected_shape: tuple[int, ...],
) -> list[np.ndarray]:
    """Normalize either a time-invariant array or a length-T sequence of arrays."""
    if isinstance(mat_or_seq, np.ndarray):
        if mat_or_seq.ndim == len(expected_shape) + 1 and mat_or_seq.shape[0] == T:
            mats = [np.asarray(mat_or_seq[k], dtype=np.float64) for k in range(T)]
        else:
            arr = np.asarray(mat_or_seq, dtype=np.float64)
            mats = [arr for _ in range(T)]
    else:
        seq = list(mat_or_seq)
        if len(seq) != T:
            raise ValueError(f"Expected sequence of length {T}, got {len(seq)}.")
        mats = [np.asarray(m, dtype=np.float64) for m in seq]

    for idx, m in enumerate(mats):
        if m.shape != expected_shape:
            raise ValueError(
                f"Step {idx}: expected matrix shape {expected_shape}, got {m.shape}."
            )
    return mats


def run_kalman_filter(
    observations: np.ndarray,
    x0_mean: np.ndarray,
    P0_cov: np.ndarray,
    F: np.ndarray | Sequence[np.ndarray],
    H: np.ndarray | Sequence[np.ndarray],
    Q: np.ndarray | Sequence[np.ndarray],
    R: np.ndarray | Sequence[np.ndarray],
    u: np.ndarray | None = None,
    B: np.ndarray | Sequence[np.ndarray] | None = None,
) -> KalmanFilterResult:
    """Run the linear-Gaussian Kalman filter over T time steps (supporting NaN gaps)."""
    y_arr = np.asarray(observations, dtype=np.float64)
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    if y_arr.ndim != 2:
        raise ValueError("observations must have shape (T, d_y) or (T,).")
    T, d_y = y_arr.shape
    if T < 1:
        raise ValueError("observations must contain at least one time step.")

    x_prev = np.atleast_1d(np.asarray(x0_mean, dtype=np.float64)).reshape(-1)
    d_x = x_prev.shape[0]
    P_prev = _symmetrize(np.atleast_2d(np.asarray(P0_cov, dtype=np.float64)).reshape(d_x, d_x))

    F_list = _expand_per_step_matrices(F, T, (d_x, d_x))
    H_list = _expand_per_step_matrices(H, T, (d_y, d_x))
    Q_list = _expand_per_step_matrices(Q, T, (d_x, d_x))
    R_list = _expand_per_step_matrices(R, T, (d_y, d_y))

    if u is not None:
        u_arr = np.asarray(u, dtype=np.float64)
        if u_arr.ndim == 1:
            u_arr = u_arr[:, None]
        if u_arr.shape[0] != T:
            raise ValueError(f"Control input u must have length {T}, got {u_arr.shape[0]}.")
        d_u = u_arr.shape[1]
        if B is None:
            if d_u != d_x:
                raise ValueError("Must specify B when control dimension d_u != state dimension d_x.")
            B_list = [np.eye(d_x, dtype=np.float64) for _ in range(T)]
        else:
            B_list = _expand_per_step_matrices(B, T, (d_x, d_u))
    else:
        u_arr = None
        B_list = []

    x_pred_out = np.zeros((T, d_x), dtype=np.float64)
    P_pred_out = np.zeros((T, d_x, d_x), dtype=np.float64)
    x_filt_out = np.zeros((T, d_x), dtype=np.float64)
    P_filt_out = np.zeros((T, d_x, d_x), dtype=np.float64)
    innov_out = np.full((T, d_y), np.nan, dtype=np.float64)
    S_out = np.zeros((T, d_y, d_y), dtype=np.float64)
    K_out = np.zeros((T, d_x, d_y), dtype=np.float64)
    obs_mask_out = np.zeros(T, dtype=bool)

    loglik = 0.0
    jitter_steps = 0
    log_2pi = math.log(2.0 * math.pi)

    for k in range(T):
        Fk = F_list[k]
        Hk = H_list[k]
        Qk = _symmetrize(Q_list[k])
        Rk = _symmetrize(R_list[k])

        x_pred = Fk @ x_prev
        if u_arr is not None:
            x_pred = x_pred + B_list[k] @ u_arr[k]
        P_pred = _symmetrize(Fk @ P_prev @ Fk.T + Qk)

        y_k = y_arr[k]
        is_obs_valid = bool(np.all(np.isfinite(y_k)))

        if is_obs_valid:
            nu_k = y_k - (Hk @ x_pred)
            S_k = _symmetrize(Hk @ P_pred @ Hk.T + Rk)

            K_k, log_det_S_k, quad_term_k, used_jitter = _cholesky_solve_gain_and_likelihood_terms(
                S=S_k,
                H=Hk,
                P_pred=P_pred,
                nu=nu_k,
            )
            if used_jitter:
                jitter_steps += 1

            x_filt = x_pred + K_k @ nu_k
            P_filt = joseph_covariance_update(P_pred=P_pred, H=Hk, R=Rk, K=K_k)

            loglik += -0.5 * (d_y * log_2pi + log_det_S_k + quad_term_k)
            innov_out[k] = nu_k
            S_out[k] = S_k
            K_out[k] = K_k
            obs_mask_out[k] = True
        else:
            x_filt = x_pred.copy()
            P_filt = P_pred.copy()

        x_pred_out[k] = x_pred
        P_pred_out[k] = P_pred
        x_filt_out[k] = x_filt
        P_filt_out[k] = P_filt

        x_prev = x_filt
        P_prev = P_filt

    return KalmanFilterResult(
        x_pred=x_pred_out,
        P_pred=P_pred_out,
        x_filt=x_filt_out,
        P_filt=P_filt_out,
        innovations=innov_out,
        S_innov=S_out,
        kalman_gains=K_out,
        obs_mask=obs_mask_out,
        log_likelihood=float(loglik),
        jitter_steps=jitter_steps,
    )


def run_rts_smoother(
    kf_result: KalmanFilterResult,
    F: np.ndarray | Sequence[np.ndarray],
) -> RTSSmootherResult:
    """Run the backward Rauch-Tung-Striebel smoother from a KalmanFilterResult."""
    T, d_x = kf_result.x_filt.shape
    F_list = _expand_per_step_matrices(F, T, (d_x, d_x))

    x_smooth = np.zeros((T, d_x), dtype=np.float64)
    P_smooth = np.zeros((T, d_x, d_x), dtype=np.float64)
    gains = np.zeros((max(T - 1, 0), d_x, d_x), dtype=np.float64)

    x_smooth[-1] = kf_result.x_filt[-1]
    P_smooth[-1] = _symmetrize(kf_result.P_filt[-1])
    fallback_steps = 0

    for k in range(T - 2, -1, -1):
        P_pred_next = kf_result.P_pred[k + 1]
        P_filt_curr = kf_result.P_filt[k]
        F_next = F_list[k + 1]

        G_k, used_fallback = _solve_smoother_gain(
            P_pred_next=P_pred_next,
            F_next=F_next,
            P_filt_curr=P_filt_curr,
        )
        if used_fallback:
            fallback_steps += 1

        x_k_smooth = kf_result.x_filt[k] + G_k @ (x_smooth[k + 1] - kf_result.x_pred[k + 1])
        P_k_smooth = _symmetrize(
            P_filt_curr + G_k @ (P_smooth[k + 1] - P_pred_next) @ G_k.T
        )

        gains[k] = G_k
        x_smooth[k] = x_k_smooth
        P_smooth[k] = P_k_smooth

    return RTSSmootherResult(
        x_smooth=x_smooth,
        P_smooth=P_smooth,
        smoother_gains=gains,
        fallback_steps=fallback_steps,
    )
