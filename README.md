# mit-quant-state-space-ou

Linear-Gaussian Kalman filtering, exact discrete Ornstein-Uhlenbeck (OU) state-space estimation, innovation martingale diagnostics, and numerical invariant tests in Python (`NumPy`, `SciPy`).

## Architecture

| Component | Technical Scope |
| :--- | :--- |
| `THEORY.md` | Filtered probability space and $\text{OU}\to\text{Kalman}$ bridge; Theorem 1A/1B (MMSE optimality, Gaussian-linear collapse, and $P_{0\|-1}=0$, $Q_k=0$ boundary cases); Theorem 2 (innovation MDS $\{\nu_k\}$, cumulative process $M_n$, and estimation-error orthogonality); Propositions 1–2 (Joseph update and prediction-error log-likelihood); Cholesky linear algebra; $\sqrt{T}$ vs. local-to-unity ($\hat{\kappa} \to 0^+$) asymptotics. |
| `src/kalman.py` | Forward linear-Gaussian filter recursion, Joseph-form covariance update, two-stage Cholesky triangular solves for innovation quadratics and gains, jitter fallback for near-singular matrices, and prediction-error log-likelihood. |
| `src/ou_process.py` | Exact discrete OU transition and path simulation for uniform or irregular $\Delta t_k$, drift offset $\mu(1 - e^{-\kappa \Delta t_k})$, `expm1`/small-step expansion near $\kappa \Delta t_k \to 0^+$, half-life $\tau_{1/2} = \frac{\ln 2}{\kappa}$, state-space bridge construction, and profile log-likelihood over $\kappa$. |
| `src/diagnostics.py` | Empirical checks for innovation martingale difference behavior vs. cumulative sum $M_n$, degenerate prior/process-noise collapse tests, and Joseph vs. naive covariance symmetry/PSD comparisons. |
| `tests/test_math_invariants.py` | `pytest` verification suite checking algebraic/probabilistic identities, boundary limits, and numerical stability across modules. |

## Core Invariants & Numerical Safeguards

- **Exact OU Discretization & $\kappa \Delta t_k \to 0^+$ Stability:** Models $x_k = e^{-\kappa \Delta t_k} x_{k-1} + \mu(1 - e^{-\kappa \Delta t_k}) + w_k$ with $w_k \sim \mathcal{N}\!\left(0, \frac{\sigma^2}{2\kappa}(1 - e^{-2\kappa \Delta t_k})\right)$, using `expm1` and a small-argument Taylor expansion to avoid cancellation and division by zero as $\kappa \Delta t_k \to 0^+$.
- **Two-Stage Cholesky Solves:** Factors $S_k = L_k L_k^\top$ to compute $\log\det S_k = 2\sum_i \ln (L_k)_{ii}$, innovation quadratic terms $\nu_k^\top S_k^{-1}\nu_k$, and Kalman gains $K_k$ via forward/backward triangular solves with bounded diagonal jitter fallback when needed.
- **Joseph Covariance Preservation:** Updates posterior covariance via $P_{k\|k} = (I - K_k H_k)P_{k\|k-1}(I - K_k H_k)^\top + K_k R_k K_k^\top$ to preserve symmetry and positive semi-definiteness under suboptimal gains or degenerate noise settings.
- **Martingale Diagnostics & $\hat{\kappa} \to 0^+$ Profiling:** Evaluates innovations $\{\nu_k\}$ alongside the cumulative sum $M_n = \sum_{k=1}^n \nu_k$, and profiles the prediction-error log-likelihood over $\kappa$ where weak mean reversion or short samples can push $\hat{\kappa} \to 0^+$ with wide half-life dispersion.

## Setup & Verification

```bash
cd ~/github-staging/mit-quant-state-space-ou
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip numpy scipy pytest
pip install -e . --no-build-isolation
pytest -v
