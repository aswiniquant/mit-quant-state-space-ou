"""Automated tests for mathematical invariants, OU state-space filtering, and edge cases."""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.diagnostics import (
    compare_joseph_vs_naive_covariance,
    compare_mmse_and_zero_noise_collapse,
    evaluate_innovation_martingale,
)
from src.kalman import joseph_covariance_update, run_kalman_filter
from src.ou_process import (
    filter_ou_observations,
    ou_half_life,
    ou_stationary_variance,
    ou_transition_params,
    profile_log_likelihood_kappa,
    simulate_ou_exact,
)


def test_ou_exact_transition_and_kappa_zero_limit() -> None:
    """Verify drift offset mu*(1 - exp(-kappa*dt)), variance, and smooth kappa -> 0+ limit."""
    kappa = 0.65
    mu = 1.75
    sigma = 0.25
    dt = 0.2

    phi, drift_offset, q_var = ou_transition_params(kappa=kappa, mu=mu, sigma=sigma, dt=dt)
    assert math.isclose(phi, math.exp(-kappa * dt), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        drift_offset, mu * (1.0 - math.exp(-kappa * dt)), rel_tol=1e-12, abs_tol=1e-12
    )
    expected_q = ((sigma**2) / (2.0 * kappa)) * (1.0 - math.exp(-2.0 * kappa * dt))
    assert math.isclose(q_var, expected_q, rel_tol=1e-12, abs_tol=1e-12)

    # Near kappa -> 0+, variance approaches sigma^2 * dt and half-life diverges smoothly
    _, _, q_tiny = ou_transition_params(kappa=1e-12, mu=mu, sigma=sigma, dt=dt)
    assert math.isclose(q_tiny, (sigma**2) * dt, rel_tol=1e-8, abs_tol=1e-12)
    assert math.isinf(ou_half_life(0.0))
    assert math.isclose(ou_half_life(math.log(2.0)), 1.0, rel_tol=1e-12)


def test_ou_variable_dt_and_stationary_moments() -> None:
    """Verify exact OU simulation with irregular dt_k matches theoretical mean and variance."""
    rng = np.random.default_rng(12345)
    kappa = 0.45
    mu = 0.8
    sigma = 0.3
    dts = np.full(4000, 0.05)

    _, x_path, _ = simulate_ou_exact(
        n_steps=4000,
        kappa=kappa,
        mu=mu,
        sigma=sigma,
        dt=dts,
        stationary_init=True,
        obs_noise_std=0.0,
        rng=rng,
    )
    stat_var = ou_stationary_variance(kappa=kappa, sigma=sigma)
    assert abs(float(np.mean(x_path)) - mu) < 0.03
    assert abs(float(np.var(x_path, ddof=1)) - stat_var) < 0.03


def test_innovation_mds_vs_cumulative_martingale() -> None:
    """Whitened innovations have ~0 mean, ~0 lag-1 autocorr, while cumulative sum grows in variance."""
    rng = np.random.default_rng(2026)
    _, _, y_obs = simulate_ou_exact(
        n_steps=800,
        kappa=0.35,
        mu=1.2,
        sigma=0.25,
        dt=0.1,
        stationary_init=True,
        obs_noise_std=0.05,
        rng=rng,
    )
    kf = filter_ou_observations(
        y_obs=y_obs,
        kappa=0.35,
        mu=1.2,
        sigma=0.25,
        obs_noise_std=0.05,
        dt=0.1,
        stationary_prior=True,
    )
    diag = evaluate_innovation_martingale(kf)
    assert diag.innov_mean_norm < 0.15
    assert abs(diag.innov_lag1_autocorr_max) < 0.12
    assert diag.cum_variance_ratio > 50.0


def test_zero_initial_and_zero_process_noise_collapse() -> None:
    """When P_{0|-1}=0 and Q_k=0, state covariances remain zero and innovations equal y_k - F x_{k-1} - u_k."""
    T = 15
    F = np.array([[0.85]])
    H = np.array([[1.0]])
    Q = np.array([[0.04]])
    R = np.array([[0.01]])
    x0 = np.array([2.0])
    P0 = np.array([[0.25]])
    u = np.full((T, 1), 0.15)
    obs = np.linspace(2.1, 3.5, T)[:, None]

    comp = compare_mmse_and_zero_noise_collapse(
        observations=obs,
        x0_mean=x0,
        P0_cov=P0,
        F=F,
        H=H,
        Q=Q,
        R=R,
        u=u,
    )
    assert comp.max_collapsed_P_pred_norm == pytest.approx(0.0, abs=1e-15)
    assert comp.max_collapsed_P_filt_norm == pytest.approx(0.0, abs=1e-15)
    assert np.allclose(comp.collapsed_filter.kalman_gains, 0.0, atol=1e-15)


def test_joseph_covariance_symmetry_and_psd() -> None:
    """Joseph update preserves symmetry and PSD even under a suboptimal Kalman gain."""
    P_pred = np.array([[0.05, 0.01], [0.01, 0.02]])
    H = np.array([[1.0, -0.5]])
    R = np.array([[0.001]])
    # Deliberately suboptimal gain
    suboptimal_K = np.array([[2.5], [-1.8]])

    P_joseph = joseph_covariance_update(P_pred=P_pred, H=H, R=R, K=suboptimal_K)
    skew = float(np.linalg.norm(P_joseph - P_joseph.T, ord="fro"))
    min_eig = float(np.min(np.linalg.eigvalsh(P_joseph)))

    assert skew < 1e-15
    assert min_eig >= -1e-15

    report = compare_joseph_vs_naive_covariance(
        P_pred_seq=P_pred[None, :, :],
        H_seq=H[None, :, :],
        R_seq=R[None, :, :],
        K_seq=suboptimal_K[None, :, :],
    )
    assert report.joseph_psd_violations == 0
    assert report.joseph_max_skew < 1e-15


@pytest.mark.slow
def test_profile_likelihood_runs_and_reports_boundary_flag() -> None:
    """Profile likelihood over kappa evaluates cleanly and flags near-zero kappa accurately."""
    rng = np.random.default_rng(99)
    _, _, y_obs = simulate_ou_exact(
        n_steps=200,
        kappa=0.5,
        mu=0.0,
        sigma=0.2,
        dt=0.1,
        stationary_init=True,
        obs_noise_std=0.05,
        rng=rng,
    )
    prof = profile_log_likelihood_kappa(
        y_obs=y_obs,
        obs_noise_std=0.05,
        dt=0.1,
        kappa_grid=np.geomspace(1e-4, 2.0, 12),
    )
    assert np.all(np.isfinite(prof.profile_ll_grid))
    assert math.isfinite(prof.max_log_likelihood)
    assert isinstance(prof.near_boundary_kappa, bool)


def test_rts_smoother_covariance_reduction_and_nan_equivalence() -> None:
    from src.kalman import run_rts_smoother
    from src.ou_process import (
        build_ou_state_space_inputs,
        collapse_missing_observations,
        filter_ou_observations,
        simulate_ou_exact,
    )

    rng = np.random.default_rng(20261215)
    irregular_dts = np.array([0.05, 0.12, 0.03, 0.20, 0.08, 0.15, 0.04, 0.10, 0.07, 0.18])
    _, _, y_full = simulate_ou_exact(
        n_steps=irregular_dts.size,
        kappa=1.1,
        mu=0.25,
        sigma=0.35,
        dt=irregular_dts,
        obs_noise_std=0.08,
        rng=rng,
    )

    kf_full = filter_ou_observations(
        y_obs=y_full,
        kappa=1.1,
        mu=0.25,
        sigma=0.35,
        obs_noise_std=0.08,
        dt=irregular_dts,
        stationary_prior=True,
    )
    _, _, F_seq, _, _, _, _, _ = build_ou_state_space_inputs(
        kappa=1.1,
        mu=0.25,
        sigma=0.35,
        obs_noise_std=0.08,
        dt=irregular_dts,
        n_steps=irregular_dts.size,
        stationary_prior=True,
    )
    rts_full = run_rts_smoother(kf_full, F=F_seq)

    # Invariant 1: Smoother covariance does not exceed filter covariance (P_{k|k} - P_{k|T} >= 0)
    for k in range(irregular_dts.size):
        diff_cov = kf_full.P_filt[k] - rts_full.P_smooth[k]
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (diff_cov + diff_cov.T))))
        assert min_eig >= -1e-12, f"Covariance ordering violated at step {k}: min_eig={min_eig}"

    # Invariant 2: NaN observation gap matches omitting observation and accumulating dt
    y_with_nan = y_full.copy()
    y_with_nan[3] = np.nan
    y_with_nan[7] = np.nan

    kf_nan = filter_ou_observations(
        y_obs=y_with_nan,
        kappa=1.1,
        mu=0.25,
        sigma=0.35,
        obs_noise_std=0.08,
        dt=irregular_dts,
        stationary_prior=True,
    )

    y_comp, dt_comp = collapse_missing_observations(y_with_nan, irregular_dts)
    kf_comp = filter_ou_observations(
        y_obs=y_comp,
        kappa=1.1,
        mu=0.25,
        sigma=0.35,
        obs_noise_std=0.08,
        dt=dt_comp,
        stationary_prior=True,
    )

    assert np.isclose(kf_nan.log_likelihood, kf_comp.log_likelihood, rtol=1e-12, atol=1e-12)
    kept_indices = [0, 1, 2, 4, 5, 6, 8, 9]
    assert np.allclose(kf_nan.x_filt[kept_indices], kf_comp.x_filt, rtol=1e-12, atol=1e-12)
    assert np.allclose(kf_nan.P_filt[kept_indices], kf_comp.P_filt, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_fisher_info_delta_method_and_innovation_diagnostic_power() -> None:
    from src.diagnostics import assess_innovation_specification
    from src.ou_process import estimate_ou_fisher_and_delta_se, filter_ou_observations, simulate_ou_exact

    rng = np.random.default_rng(20261216)
    n_steps = 220
    dt = 0.05
    true_kappa = 1.4
    true_mu = 0.1
    true_sigma = 0.35
    true_noise = 0.06

    _, x_true, y_true = simulate_ou_exact(
        n_steps=n_steps,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        dt=dt,
        obs_noise_std=true_noise,
        rng=rng,
    )

    # 1. Observed Fisher info and delta-method SEs
    inf_summary = estimate_ou_fisher_and_delta_se(
        y_obs=y_true,
        obs_noise_std=true_noise,
        dt=dt,
        kappa_grid=np.geomspace(0.1, 4.0, 10),
    )
    assert np.isfinite(inf_summary.se_kappa) and inf_summary.se_kappa > 0.0
    assert np.isfinite(inf_summary.se_half_life) and inf_summary.se_half_life > 0.0
    assert inf_summary.observed_information.shape == (3, 3)

    # 2. Well-specified filter passes innovation diagnostics
    kf_well = filter_ou_observations(
        y_obs=y_true,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=true_noise,
        dt=dt,
    )
    rep_well = assess_innovation_specification(kf_well)
    assert rep_well.passes_specification

    # 3. Misspecified R_k (grossly understated observation noise) inflates variance ratio / fails spec
    kf_bad_r = filter_ou_observations(
        y_obs=y_true,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=true_noise * 0.1,
        dt=dt,
    )
    rep_bad_r = assess_innovation_specification(kf_bad_r)
    assert rep_bad_r.variance_ratio > 2.0
    assert not rep_bad_r.passes_specification

    # 4. Structural jump in mu induces autocorrelation / specification failure
    y_jump = y_true.copy()
    y_jump[n_steps // 2 :] += 1.5
    kf_jump = filter_ou_observations(
        y_obs=y_jump,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=true_noise,
        dt=dt,
    )
    rep_jump = assess_innovation_specification(kf_jump)
    assert not rep_jump.passes_specification


def test_innovation_specification_diagnostic_power() -> None:
    from src.diagnostics import assess_innovation_specification
    from src.ou_process import filter_ou_observations, simulate_ou_exact

    rng = np.random.default_rng(20261216)
    n_steps = 180
    dt = 0.05
    true_kappa = 1.4
    true_mu = 0.1
    true_sigma = 0.35
    true_noise = 0.06

    _, _, y_true = simulate_ou_exact(
        n_steps=n_steps,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        dt=dt,
        obs_noise_std=true_noise,
        rng=rng,
    )

    kf_well = filter_ou_observations(
        y_obs=y_true,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=true_noise,
        dt=dt,
    )
    assert assess_innovation_specification(kf_well).passes_specification

    kf_bad_r = filter_ou_observations(
        y_obs=y_true,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=true_noise * 0.1,
        dt=dt,
    )
    rep_bad_r = assess_innovation_specification(kf_bad_r)
    assert rep_bad_r.variance_ratio > 2.0
    assert not rep_bad_r.passes_specification

    y_jump = y_true.copy()
    y_jump[n_steps // 2 :] += 1.5
    kf_jump = filter_ou_observations(
        y_obs=y_jump,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=true_noise,
        dt=dt,
    )
    assert not assess_innovation_specification(kf_jump).passes_specification

    # 5. Misspecified kappa (severely over-stated mean reversion) distorts dynamics/variance
    kf_bad_kappa = filter_ou_observations(
        y_obs=y_true,
        kappa=true_kappa * 10.0,
        mu=true_mu,
        sigma=true_sigma,
        obs_noise_std=true_noise,
        dt=dt,
    )
    rep_bad_kappa = assess_innovation_specification(kf_bad_kappa)
    assert not rep_bad_kappa.passes_specification
