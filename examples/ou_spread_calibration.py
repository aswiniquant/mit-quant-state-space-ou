"""Reproducible benchmark: irregular-dt OU spread filtering, RTS smoothing, and calibration."""

from __future__ import annotations

import numpy as np

from src.diagnostics import (
    assess_innovation_specification,
    compare_joseph_vs_naive_covariance,
    compare_mmse_and_zero_noise_collapse,
    evaluate_innovation_martingale,
)
from src.kalman import run_rts_smoother
from src.ou_process import (
    build_ou_state_space_inputs,
    estimate_ou_fisher_and_delta_se,
    filter_ou_observations,
    simulate_ou_exact,
)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(a_arr - b_arr))))


def main() -> None:
    rng = np.random.default_rng(20261220)
    n_steps = 250

    true_kappa = 1.35
    true_mu = 0.0
    true_sigma = 0.30
    obs_noise_std = 0.06

    base_dt = 0.04
    dts = base_dt * rng.lognormal(mean=0.0, sigma=0.45, size=n_steps)

    _, x_latent, y_obs = simulate_ou_exact(
        n_steps=n_steps,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        dt=dts,
        stationary_init=True,
        obs_noise_std=obs_noise_std,
        rng=rng,
    )

    missing_idx = rng.choice(np.arange(1, n_steps - 1), size=15, replace=False)
    y_with_gaps = y_obs.copy()
    y_with_gaps[missing_idx] = np.nan

    kf_res = filter_ou_observations(
        y_obs=y_with_gaps,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=obs_noise_std,
        dt=dts,
        stationary_prior=True,
    )

    _, _, F_seq, H_mat, Q_seq, R_mat, B_mat, u_seq = build_ou_state_space_inputs(
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=obs_noise_std,
        dt=dts,
        n_steps=n_steps,
        stationary_prior=True,
    )
    rts_res = run_rts_smoother(kf_res, F=F_seq)

    kalman_rmse = _rmse(kf_res.x_filt[:, 0], x_latent)
    rts_rmse = _rmse(rts_res.x_smooth[:, 0], x_latent)

    mds_diag = evaluate_innovation_martingale(kf_res)
    spec_diag = assess_innovation_specification(kf_res)
    cov_stab = compare_joseph_vs_naive_covariance(
        P_pred_seq=kf_res.P_pred,
        H_seq=np.broadcast_to(H_mat, (n_steps, 1, 1)),
        R_seq=np.broadcast_to(R_mat, (n_steps, 1, 1)),
        K_seq=kf_res.kalman_gains,
    )
    collapse = compare_mmse_and_zero_noise_collapse(
        observations=y_with_gaps[:, None],
        x0_mean=np.array([true_mu]),
        P0_cov=np.array([[kf_res.P_pred[0, 0, 0]]]),
        F=F_seq,
        H=H_mat,
        Q=Q_seq,
        R=R_mat,
        u=u_seq,
        B=B_mat,
    )

    inf_summary = estimate_ou_fisher_and_delta_se(
        y_obs=y_obs,
        obs_noise_std=obs_noise_std,
        dt=dts,
        kappa_grid=np.geomspace(0.05, 5.0, 12),
        stationary_prior=True,
    )

    print("=== OU Spread State-Space Benchmark ===")
    print(f"Steps: {n_steps} | Valid obs: {int(np.sum(kf_res.obs_mask))}/{n_steps}")
    print(f"Kalman Filter RMSE vs latent X_t: {kalman_rmse:.6f}")
    print(f"RTS Smoother  RMSE vs latent X_t: {rts_rmse:.6f}")
    print(f"Log-likelihood (with NaN gaps):   {kf_res.log_likelihood:.4f}")
    print(
        f"Innovations: mean_norm={mds_diag.innov_mean_norm:.4f}, "
        f"max_lag1_ac={mds_diag.innov_lag1_autocorr_max:.4f}, "
        f"spec_pass={spec_diag.passes_specification} (LB p={spec_diag.ljung_box_pvalue:.4f})"
    )
    print(
        f"Joseph vs Naive PSD violations:   "
        f"Joseph={cov_stab.joseph_psd_violations}, Naive={cov_stab.naive_psd_violations}"
    )
    print(f"Zero-noise collapse P_filt norm:  {collapse.max_collapsed_P_filt_norm:.2e}")
    print(
        f"MLE: kappa_hat={inf_summary.kappa_hat:.4f} (SE={inf_summary.se_kappa:.4f}), "
        f"mu_hat={inf_summary.mu_hat:.4f} (SE={inf_summary.se_mu:.4f}), "
        f"sigma_hat={inf_summary.sigma_hat:.4f} (SE={inf_summary.se_sigma:.4f})"
    )
    print(
        f"Half-life: tau_hat={inf_summary.half_life_hat:.4f} "
        f"(delta-method SE={inf_summary.se_half_life:.4f}), "
        f"near_boundary={inf_summary.near_boundary_kappa}"
    )
    if inf_summary.boundary_warning is not None:
        print(f"Warning: {inf_summary.boundary_warning}")

    print("\n--- Specification Diagnostics Summary ---")
    print(
        f"Well-specified (kappa={true_kappa:.2f}, R_noise={obs_noise_std:.3f}): "
        f"pass={spec_diag.passes_specification} | "
        f"var_ratio={spec_diag.variance_ratio:.4f} | "
        f"mean_|z|={spec_diag.mean_abs_z:.4f} | "
        f"LB_stat={spec_diag.ljung_box_stat:.4f} (p={spec_diag.ljung_box_pvalue:.4f})"
    )
    kf_kappa_miss = filter_ou_observations(
        y_obs=y_with_gaps,
        kappa=true_kappa * 8.0,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=obs_noise_std,
        dt=dts,
        stationary_prior=True,
    )
    spec_kappa_miss = assess_innovation_specification(kf_kappa_miss)
    print(
        f"Misspecified kappa ({true_kappa * 8.0:.2f}x true): "
        f"pass={spec_kappa_miss.passes_specification} | "
        f"var_ratio={spec_kappa_miss.variance_ratio:.4f} | "
        f"mean_|z|={spec_kappa_miss.mean_abs_z:.4f} | "
        f"LB_stat={spec_kappa_miss.ljung_box_stat:.4f} (p={spec_kappa_miss.ljung_box_pvalue:.4f})"
    )


if __name__ == "__main__":
    main()
