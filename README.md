[![CI](https://github.com/aswiniquant/mit-quant-state-space-ou/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/aswiniquant/mit-quant-state-space-ou/actions/workflows/ci.yml)

# `mit-quant-state-space-ou`

Linear-Gaussian Kalman filtering and Rauch–Tung–Striebel (RTS) smoothing, exact discrete Ornstein–Uhlenbeck (OU) state-space estimation with irregular time steps and missing observations, observed Fisher information with delta-method half-life standard errors, innovation diagnostics, and numerical invariant tests in Python (`NumPy`, `SciPy`).

---

![OU Kalman Filter vs. RTS Smoother](docs/assets/ou_kalman_rts.png)


| Metric | Value | Notes |
| --- | --- | --- |
| Filter / Smoother RMSE | `0.0482` / `0.0380` | vs. latent OU path ($N=250$, 235 valid obs) |
| Innovation diagnostics | `LB p = 0.1751` | Passes specification (`mean_norm=0.0582`) |
| Covariance stability | `0` PSD violations | Joseph vs. naive update; zero-noise norm `0.00e+00` |
| MLE & half-life | `κ = 1.75 (SE 0.66)` | `τ = 0.40` (SE `0.15`), not near boundary |

<details>

  <summary>Sample CLI output (<code>examples/ou_spread_calibration.py</code>)</summary>

```text
$ PYTHONPATH=. .venv/bin/python examples/ou_spread_calibration.py
=== OU Spread State-Space Benchmark ===
Steps: 250 | Valid obs: 235/250
Kalman Filter RMSE vs latent X_t: 0.048231
RTS Smoother  RMSE vs latent X_t: 0.037989
Log-likelihood (with NaN gaps):  214.9314
Innovations: mean_norm=0.0582, max_lag1_ac=-0.1368, spec_pass=True (LB p=0.1751)
Joseph vs Naive PSD violations:  Joseph=0, Naive=0
Zero-noise collapse P_filt norm: 0.00e+00
MLE: kappa_hat=1.7533 (SE=0.6642), mu_hat=-0.0361 (SE=0.0501), sigma_hat=0.2975 (SE=0.0298)
Half-life: tau_hat=0.3953 (delta-method SE=0.1498), near_boundary=False
```

</details>
  
---

## Architecture

| Component | Technical Scope |
| :--- | :--- |
| `THEORY.md` | Filtered probability space and $\text{OU}\to\text{Kalman}$ bridge; Theorem 1A/1B (MMSE optimality, Gaussian-linear collapse, and $P_{0\|-1}=0$, $Q_k=0$ boundary cases); RTS smoothing ($P_{k\|T} \preceq P_{k\|k}$); Theorem 2 (innovation MDS $\{\nu_k\}$, cumulative process $M_n$, and estimation-error orthogonality); Propositions 1–2 (Joseph update and prediction-error log-likelihood); Cholesky linear algebra; observed Fisher information, delta-method standard errors, and $\sqrt{T}$ vs. local-to-unity ($\hat{\kappa} \to 0^+$) asymptotics. |
| `src/kalman.py` | Forward linear-Gaussian filter recursion, RTS backward smoother (`run_rts_smoother`) without explicit covariance inversion, `NaN` missing-observation handling, Joseph-form covariance update, two-stage Cholesky triangular solves for innovation quadratics and gains, jitter fallback, and prediction-error log-likelihood. |
| `src/ou_process.py` | Exact discrete OU transition and path simulation for uniform or irregular $\Delta t_k$, irregular timestamp helpers (`timestamps_to_dts`, `collapse_missing_observations`), drift offset $\mu(1 - e^{-\kappa \Delta t_k})$, `expm1`/small-step expansion near $\kappa \Delta t_k \to 0^+$, half-life $\tau_{1/2} = \frac{\ln 2}{\kappa}$, state-space bridge construction, profile log-likelihood over $\kappa$, and observed Fisher information + delta-method standard errors (`estimate_ou_fisher_and_delta_se`). |
| `src/diagnostics.py` | Empirical checks for innovation martingale difference behavior vs. cumulative sum $M_n$, Ljung–Box / variance / mean specification testing (`assess_innovation_specification`), degenerate prior/process-noise collapse tests, and Joseph vs. naive covariance symmetry/PSD comparisons. |
| `examples/ou_spread_calibration.py` | Reproducible end-to-end calibration and filtering benchmark covering irregular $\Delta t_k$, `NaN` observation gaps, Kalman vs. RTS RMSE against latent $X_t$, innovation diagnostics (well-specified vs. misspecified $\kappa$), and profile likelihood / delta-method standard errors. |
| `tests/test_math_invariants.py` | Tiered `pytest` verification suite (fast default `-m "not slow"` plus `@pytest.mark.slow` calibration/Fisher checks) testing algebraic/probabilistic identities, RTS covariance reduction, `NaN`-gap equivalence, specification power, and boundary limits. |

---

## Core Invariants & Numerical Safeguards

- **Exact OU Discretization & $\kappa \Delta t_k \to 0^+$ Stability:** Models $x_k = e^{-\kappa \Delta t_k} x_{k-1} + \mu(1 - e^{-\kappa \Delta t_k}) + w_k$ with $w_k \sim \mathcal{N}\!\left(0, \frac{\sigma^2}{2\kappa}(1 - e^{-2\kappa \Delta t_k})\right)$, using `expm1` and a small-argument Taylor expansion to avoid cancellation and division by zero as $\kappa \Delta t_k \to 0^+$.
- **Missing Observations (`NaN`) & Irregular $\Delta t_k$:** Handles `NaN` observation steps cleanly in the Kalman filter and RTS smoother, supports irregular step intervals (`timestamps_to_dts` and `collapse_missing_observations`), and verifies `NaN`-gap vs. omitted-timestamp equivalence.
- **Rauch–Tung–Striebel (RTS) Smoothing:** Computes backward smoothed states and covariances via Cholesky/SVD/jitter-backed linear solves for $P_{k+1\|k} G_k^\top = F_{k+1} P_{k\|k}$, satisfying posterior covariance reduction $P_{k\|T} \preceq P_{k\|k}$.
- **Two-Stage Cholesky Solves:** Factors $S_k = L_k L_k^\top$ to compute $\log\det S_k = 2\sum_i \ln (L_k)_{ii}$, innovation quadratic terms $\nu_k^\top S_k^{-1}\nu_k$, and Kalman gains $K_k$ via forward/backward triangular solves with bounded diagonal jitter fallback when needed.
- **Joseph Covariance Preservation:** Updates posterior covariance via $P_{k\|k} = (I - K_k H_k)P_{k\|k-1}(I - K_k H_k)^\top + K_k R_k K_k^\top$ to preserve symmetry and positive semi-definiteness under suboptimal gains or degenerate noise settings.
- **Innovation Diagnostics, Observed Fisher Info & $\hat{\kappa} \to 0^+$ Profiling:** Evaluates innovations $\{\nu_k\}$ alongside cumulative sum $M_n = \sum_{k=1}^n \nu_k$ and Ljung–Box / variance specification checks, computes observed Fisher information $-\nabla^2 \ell(\hat{\vartheta})$ with delta-method half-life standard errors, and flags boundary behavior as $\hat{\kappa} \to 0^+$.

---

## Setup & Verification 

```bash
cd ~/github-staging/mit-quant-state-space-ou
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip numpy scipy pytest
pip install -e . --no-build-isolation
pytest -v -m "not slow"
python3 -m examples.ou_spread_calibration
pytest -v
```

---

## Background & Provenance

An independent, self-directed implementation inspired by publicly available MITx and MIT OpenCourseWare quantitative mathematics materials. It is not affiliated with MIT, and no official course enrollment or certificate is claimed. This repository organizes the discrete Ornstein–Uhlenbeck derivations, stabilized Kalman filter implementations, numerical sanity checks, and documentation cleanly as my own original work for portfolio presentation.

---

