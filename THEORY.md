# `THEORY.md` 
# Linear-Gaussian State-Space Filtering, Martingale Diagnostics & Ornstein-Uhlenbeck Dynamics (with Explicit Asymptotic & Numerical Error Analysis)

---

## 1. Probability Space, Filtration & The $\text{OU} \to \text{Kalman}$ Bridge

### 1.1 Filtered Probability Space & Standing Assumptions
Let $(\Omega, \mathcal{F}, \{\mathcal{F}_t\}_{t \ge 0}, \mathbb{P})$ be a complete filtered probability space satisfying the usual conditions (right-continuity and $\mathbb{P}$-completeness). All random vectors and stochastic processes below are defined on $(\Omega, \mathcal{F}, \mathbb{P})$:

- **State & Noise Independence:** Initial state $x_0 \in \mathbb{R}^{d_x}$ and independent standard Brownian motions $\{W_t\}_{t \ge 0}$, $\{V_t\}_{t \ge 0}$ (or discrete white-noise sequences $\{w_k\}_{k \ge 1}$ and $\{v_k\}_{k \ge 1}$).
- **Observation Filtration:** For discrete observation times $0 = t_0 < t_1 < \dots < t_T$, define $\mathcal{F}_k^y = \sigma(y_1, \dots, y_k)$ for $k \ge 1$, with $\mathcal{F}_0^y = \{\emptyset, \Omega\}$. Notice the nested structure $\mathcal{F}_j^y \subseteq \mathcal{F}_k^y$ for $0 \le j \le k$.
- **Integrability:** Every state and observation random variable below has finite second moments under $\mathbb{P}$ so conditional expectations, covariances, and orthogonal projections are well-defined.
- **Parameter Notation:** Let $\mu \in \mathbb{R}$ denote the long-run mean level of the Ornstein-Uhlenbeck process, $\kappa > 0$ the mean-reversion rate, $\sigma > 0$ the instantaneous diffusion volatility, and $\vartheta \in \Theta \subset \mathbb{R}^p$ the full model parameter vector (e.g., $\vartheta = (\kappa, \mu, \sigma, R)$).

---

### 1.2 Continuous-Time Ornstein-Uhlenbeck Process
Consider a mean-reverting Ornstein-Uhlenbeck (OU) process $\{X_t\}_{t \ge 0}$ governed by:

$$dX_t = \kappa(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \kappa > 0,\ \sigma > 0,\ \mu \in \mathbb{R},\ X_0 \in L^2(\mathbb{P})$$

with mean-reversion half-life $\tau_{1/2} = \frac{\ln 2}{\kappa}$.

Multiplying $dX_t + \kappa X_t\,dt = \kappa\mu\,dt + \sigma\,dW_t$ by the integrating factor $e^{\kappa t}$ and applying Itô's product rule gives, for any $0 \le s \le t$:

$$X_t = \mu + (X_s - \mu)e^{-\kappa(t-s)} + \sigma \int_s^t e^{-\kappa(t-u)}\,dW_u$$

By zero mean of the Itô integral and the Itô isometry, for $\Delta t_k = t_k - t_{k-1} > 0$:

$$\mathbb{E}[X_{t_k} \mid \mathcal{F}_{t_{k-1}}] = \mu + e^{-\kappa \Delta t_k}(X_{t_{k-1}} - \mu), \qquad \mathrm{Var}(X_{t_k} \mid \mathcal{F}_{t_{k-1}}) = \frac{\sigma^2}{2\kappa}\left(1 - e^{-2\kappa \Delta t_k}\right)$$

Writing $x_k = X_{t_k}$, this yields the exact discrete-time OU transition:

$$x_k = e^{-\kappa \Delta t_k} x_{k-1} + \mu\left(1 - e^{-\kappa \Delta t_k}\right) + w_k, \qquad w_k \sim \mathcal{N}\!\left(0,\, \frac{\sigma^2}{2\kappa}\left(1 - e^{-2\kappa \Delta t_k}\right)\right)$$

with independent increments $\{w_k\}_{k \ge 1}$. As $t \to \infty$ with $\kappa > 0$, $X_t \Rightarrow \mathcal{N}\!\left(\mu,\, \frac{\sigma^2}{2\kappa}\right)$.

- **Numerical Stability Remark ($\kappa \Delta t_k \to 0^+$):** In implementation (`src/ou_process.py`), evaluating $1 - e^{-\kappa \Delta t_k}$ directly via `1.0 - np.exp(...)` or dividing by $2\kappa$ near zero risks subtractive cancellation and division by zero. We evaluate $1 - e^{-a}$ using `-math.expm1(-a)` and switch to a small-argument Taylor expansion when $|\kappa \Delta t_k|$ is very small so $\frac{1 - e^{-2\kappa \Delta t_k}}{2\kappa} \to \Delta t_k$ smoothly.

---

### 1.3 Embedding into the Linear-Gaussian State-Space Model
Consider the discrete linear-Gaussian state-space model for $k = 1, \dots, T$:

$$x_k = F_k x_{k-1} + B_k u_k + w_k, \qquad w_k \sim \mathcal{N}(0, Q_k)$$

$$y_k = H_k x_k + v_k, \qquad v_k \sim \mathcal{N}(0, R_k)$$

with $x_0 \sim \mathcal{N}(\hat{x}_{0|-1}, P_{0|-1})$, mutually independent sequences $\{w_k\}_{k \ge 1}$, $\{v_k\}_{k \ge 1}$, and $x_0$, and covariance conditions $Q_k \succeq 0$, $P_{0|-1} \succeq 0$, and $R_k \succ 0$.

- **$\text{OU} \to \text{Kalman}$ Bridge:** For a latent OU state observed through noisy measurements $y_k = H_k x_k + v_k$, set $F_k = e^{-\kappa \Delta t_k}$ and $Q_k = \frac{\sigma^2}{2\kappa}\left(1 - e^{-2\kappa \Delta t_k}\right)$, either with deterministic control offset $u_k = \mu(1 - e^{-\kappa \Delta t_k})$ and $B_k = I$, or via the augmented state $\tilde{x}_k = \begin{bmatrix} x_k \\ 1 \end{bmatrix}$ so the drift offset $\mu(1 - e^{-\kappa \Delta t_k})$ sits inside a homogeneous linear transition matrix.

---
---

## 2. Theorem 1: MMSE Optimality, Gaussian Linearity & Degenerate Covariances

### Theorem 1A (Global MMSE Optimality of Conditional Expectation)
Let $X \in L^2(\Omega, \mathcal{F}, \mathbb{P}; \mathbb{R}^{d_x})$ and let $\mathcal{G} \subseteq \mathcal{F}$ be a sub-$\sigma$-algebra. Over all $\mathcal{G}$-measurable square-integrable estimators $g$, $\hat{X}_{\text{MMSE}} = \mathbb{E}[X \mid \mathcal{G}]$ is the unique ($\mathbb{P}$-a.s.) minimizer of $\mathbb{E}[\|X - g\|_2^2]$:

$$\mathbb{E}\!\left[\|X - g\|_2^2\right] = \mathbb{E}\!\left[\|X - \mathbb{E}[X \mid \mathcal{G}]\|_2^2\right] + \mathbb{E}\!\left[\|\mathbb{E}[X \mid \mathcal{G}] - g\|_2^2\right]$$

Because $\mathbb{E}\langle X - \mathbb{E}[X \mid \mathcal{G}],\, \mathbb{E}[X \mid \mathcal{G}] - g \rangle = 0$ by conditioning on $\mathcal{G}$, no measurable function—linear or nonlinear—can achieve strictly lower MSE than $\mathbb{E}[X \mid \mathcal{G}]$.

### Theorem 1B (Gaussian-Linear Collapse & Kalman Recursion)
Under the linear-Gaussian model with deterministic inputs $\{u_k\}$ (or homogeneous augmented form), $(x_{0:k}, y_{1:k})$ is jointly Gaussian. Hence $p(x_k \mid y_{1:k}) = \mathcal{N}(\hat{x}_{k|k}, P_{k|k})$, and $\hat{x}_{k|k} = \mathbb{E}[x_k \mid \mathcal{F}_k^y]$ is affine in $y_{1:k}$—so the global MMSE estimator coincides with the linear MMSE estimator and evolves via the forward recursion for $k = 1, \dots, T$:

1. **Predict:**
   $$\hat{x}_{k|k-1} = F_k \hat{x}_{k-1|k-1} + B_k u_k, \qquad P_{k|k-1} = F_k P_{k-1|k-1} F_k^\top + Q_k$$
2. **Innovation:**
   $$\nu_k = y_k - H_k \hat{x}_{k|k-1}, \qquad S_k = H_k P_{k|k-1} H_k^\top + R_k$$
3. **Gain & Update:**
   $$K_k = P_{k|k-1} H_k^\top S_k^{-1}, \qquad \hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k \nu_k$$
   with $P_{k|k}$ computed via the Joseph update (Proposition 1).

### Boundary Cases: $P_{0|-1} = 0$ and $Q_k = 0$
- **$P_{0|-1} = 0$:** Initial state is known $\mathbb{P}$-a.s. ($x_0 = \hat{x}_{0|-1}$). Gaussian closure still holds; uncertainty enters through subsequent $Q_k$ and $R_k$.
- **$Q_k = 0$:** Zero process noise on step $k$ ($P_{k|k-1} = F_k P_{k-1|k-1} F_k^\top$). When $R_k \succ 0$, observations still update $\hat{x}_{k|k}$ and refine $P_{k|k}$ when observable; if both $Q_k = 0$ and $R_k \to 0$ on a singular/unobservable system, $S_k$ can become ill-conditioned and requires explicit numerical checks.

---

### 2.1 Rauch–Tung–Striebel (RTS) Fixed-Interval Smoother & Missing Observations
Given forward filtered estimates $(\hat{x}_{k|k}, P_{k|k})$ and one-step predicted covariances $P_{k+1|k}$ for $k = 1, \dots, T$:

- **Missing Observations (`NaN`):** When $y_k$ is missing (`NaN`), the measurement update is skipped so $\hat{x}_{k|k} = \hat{x}_{k|k-1}$ and $P_{k|k} = P_{k|k-1}$, preserving conditional Gaussian linearity across irregular gaps.
- **Backward Smoother Recursion:** Starting at $\hat{x}_{T|T}^s = \hat{x}_{T|T}$ and $P_{T|T}^s = P_{T|T}$, for $k = T-1, \dots, 1$ define the smoother gain $G_k$ via:
  $$P_{k+1|k} G_k^\top = F_{k+1} P_{k|k}$$
  solved via Cholesky/SVD/jitter linear systems rather than explicit inversion of $P_{k+1|k}$, followed by:
  $$\hat{x}_{k|T}^s = \hat{x}_{k|k} + G_k\left(\hat{x}_{k+1|T}^s - \hat{x}_{k+1|k}\right), \qquad P_{k|T}^s = P_{k|k} + G_k\left(P_{k+1|T}^s - P_{k+1|k}\right)G_k^\top$$
- **Covariance Reduction:** Conditioning on the full trajectory $y_{1:T}$ rather than $y_{1:k}$ reduces estimation uncertainty, yielding $P_{k|T}^s \preceq P_{k|k}$.

---
---

## 3. Theorem 2: Martingale Difference Sequence, Cumulative Martingale & Orthogonality

Under the correctly specified linear-Gaussian model with respect to $\{\mathcal{F}_k^y\}_{k \ge 0}$:

- **Innovation Martingale Difference Sequence (MDS):** Because $\hat{y}_{k|k-1} = \mathbb{E}[y_k \mid \mathcal{F}_{k-1}^y]$ and $y_k \in L^1$, the innovations $\{\nu_k\}_{k \ge 1}$ satisfy:
  $$\mathbb{E}[\nu_k \mid \mathcal{F}_{k-1}^y] = 0 \quad \text{a.s. for all } k \ge 1, \qquad \mathbb{E}[\|\nu_k\|_1] < \infty$$
  Iterated expectations immediately give uncorrelatedness across lags: for $j < k$, $\mathbb{E}[\nu_j \nu_k^\top] = \mathbb{E}[\nu_j\,\mathbb{E}[\nu_k^\top \mid \mathcal{F}_{k-1}^y]] = 0$. Under joint Gaussianity, uncorrelatedness upgrades to statistical independence across $\{\nu_k\}_{k \ge 1}$.
- **Cumulative Martingale:** Define $M_0 = 0$ and $M_n = \sum_{k=1}^n \nu_k$ for $n \ge 1$. Then $\mathbb{E}[\|M_n\|_1] < \infty$ and:
  $$\mathbb{E}[M_n \mid \mathcal{F}_{n-1}^y] = M_{n-1} + \mathbb{E}[\nu_n \mid \mathcal{F}_{n-1}^y] = M_{n-1} \quad \text{a.s.}$$
  so $\{M_n\}_{n \ge 0}$ is a martingale with respect to $\{\mathcal{F}_n^y\}_{n \ge 0}$ (whereas $\{\nu_k\}_{k \ge 1}$ is its martingale difference sequence).
- **Orthogonality to Estimation Error:** For any $1 \le j \le k$, $\nu_j$ is $\mathcal{F}_j^y$-measurable, hence $\mathcal{F}_k^y$-measurable since $\mathcal{F}_j^y \subseteq \mathcal{F}_k^y$. Using $\hat{x}_{k|k} = \mathbb{E}[x_k \mid \mathcal{F}_k^y]$:
  $$\mathbb{E}\!\left[(x_k - \hat{x}_{k|k})\nu_j^\top\right] = \mathbb{E}\!\left[\mathbb{E}\!\left[x_k - \hat{x}_{k|k} \,\middle|\, \mathcal{F}_k^y\right]\nu_j^\top\right] = 0$$

---
---

## 4. Propositions: Joseph Covariance Stability & Prediction-Error Log-Likelihood

### Proposition 1 (Joseph-Form Symmetry & PSD Invariance)
For symmetric $P \succeq 0$, symmetric $R \succeq 0$, conformable $H$, and **any** gain matrix $K$ (optimal or suboptimal):

$$P_{\text{Joseph}} = (I - KH)P(I - KH)^\top + K R K^\top$$

is symmetric and positive semi-definite: for any vector $v$, $v^\top P_{\text{Joseph}} v = \|P^{1/2}(I - KH)^\top v\|_2^2 + \|R^{1/2} K^\top v\|_2^2 \ge 0$ (using PSD square roots). Unlike $(I - KH)P$, this quadratic form preserves PSD structure even under gain perturbations or floating-point rounding.

### Proposition 2 (Prediction-Error Log-Likelihood)
By the chain rule $p(y_{1:T}; \vartheta) = \prod_{k=1}^T p(y_k \mid y_{1:k-1}; \vartheta)$ and conditional normality $y_k \mid y_{1:k-1}; \vartheta \sim \mathcal{N}(\hat{y}_{k|k-1}(\vartheta), S_k(\vartheta))$:

$$\ell(\vartheta) = \log p(y_{1:T}; \vartheta) = -\frac{1}{2}\sum_{k=1}^{T}\!\left(d_y \log(2\pi) + \log\det S_k(\vartheta) + \nu_k(\vartheta)^\top S_k(\vartheta)^{-1}\nu_k(\vartheta)\right)$$

---
---

## 5. Asymptotic Error Analysis, Cholesky Numerics & Boundary Behavior

### 5.1 Cholesky-Based $\log\det S_k$ & Two-Stage Triangular Gain Solve
For $S_k \succ 0$ with lower-triangular Cholesky factor $L_k$ ($S_k = L_k L_k^\top$):
- **Log-determinant:** $\log\det S_k = 2\sum_{i=1}^{d_y} \ln (L_k)_{ii}$, avoiding direct determinant overflow/underflow.
- **Innovation quadratic & Kalman gain:** Solve $L_k z_k = \nu_k$ by forward substitution to get $\nu_k^\top S_k^{-1}\nu_k = \|z_k\|_2^2$. To compute $K_k$ from $S_k K_k^\top = H_k P_{k|k-1}^\top$, first solve $L_k Z_k = H_k P_{k|k-1}^\top$ by forward substitution, then solve $L_k^\top K_k^\top = Z_k$ by backward substitution, and transpose.
- **Near-singularity handling:** When $S_k$ is nearly singular or ill-conditioned, small diagonal regularization (and checking conditioning) prevents silent numerical breakdown.

---

### 5.2 Asymptotic Properties & OU Likelihood Profiling ($\hat{\kappa} \to 0^+$)
For evenly spaced OU observations $x_k = \phi x_{k-1} + \mu(1 - \phi) + \varepsilon_k$ with step $\Delta t > 0$, $\phi = e^{-\kappa \Delta t} \in (0, 1)$, and $\varepsilon_k \sim \mathcal{N}\!\left(0, \sigma_\varepsilon^2\right)$ where $\sigma_\varepsilon^2 = \frac{\sigma^2}{2\kappa}(1 - \phi^2)$:

- **Initial-State Convention:** Asymptotic MLE results below apply to the conditional transition likelihood $\prod_{k=1}^T p(x_k \mid x_{k-1}; \kappa, \mu, \sigma)$ given $x_0$, whereas exact state-space filtering in `src/ou_process.py` supports both conditioning on a fixed initial mean/covariance and starting from the stationary prior $x_0 \sim \mathcal{N}\!\left(\mu, \frac{\sigma^2}{2\kappa}\right)$ when $\kappa > 0$.
- **Stationary / Ergodic MLE Asymptotics ($\kappa > 0$ fixed, $T \to \infty$):** Under standard regularity conditions, $(\hat{\mu}_T, \hat{\phi}_T, \hat{\sigma}_{\varepsilon,T}^2)$ is consistent and asymptotically normal at rate $\sqrt{T}$, with:
  $$\sqrt{T}(\hat{\phi}_T - \phi) \xrightarrow{d} \mathcal{N}(0,\, 1 - \phi^2)$$
  By the delta method on $\hat{\kappa}_T = -\frac{1}{\Delta t}\ln\hat{\phi}_T$ and $\widehat{\tau}_{1/2,T} = \frac{\ln 2}{\hat{\kappa}_T}$:
  $$\mathrm{AsyVar}(\hat{\kappa}_T) = \frac{1 - \phi^2}{T\,\phi^2 (\Delta t)^2}, \qquad \mathrm{AsyVar}(\widehat{\tau}_{1/2,T}) = \left(\frac{\ln 2}{\kappa^2}\right)^2 \mathrm{AsyVar}(\hat{\kappa}_T)$$
- **Near-Unit-Root / $\hat{\kappa} \to 0^+$ Regime:** Under local-to-unity scaling ($\kappa_T = c/T$), $\hat{\phi}_T$ converges at rate $T$ to a non-Gaussian functional distribution rather than a normal limit. In finite samples with weak mean reversion ($\kappa \Delta t$ small), $\hat{\phi}_T$ suffers downward persistence bias and $\widehat{\tau}_{1/2} = \frac{\ln 2}{\hat{\kappa}}$ becomes highly unstable/skewed as $\hat{\kappa} \to 0^+$. Profiling $\ell(\kappa, \mu, \sigma)$ over $\kappa$ (optimizing $(\mu, \sigma)$ for candidate $\kappa$) makes this likelihood surface and boundary sensitivity transparent.

- **Observed Fisher Information & Delta-Method Half-Life SEs:** Around $(\hat{\kappa}, \hat{\mu}, \hat{\sigma})$, the negative Hessian of the log-likelihood, $\mathcal{I}_{\text{obs}}(\hat{\vartheta}) = -\nabla^2 \ell(\hat{\vartheta})$ (regularized on near-zero/ill-conditioned directions), provides an approximate parameter covariance $\widehat{\mathrm{Cov}}(\hat{\vartheta})$. By the delta method on $\tau_{1/2}(\kappa) = \frac{\ln 2}{\kappa}$:
  $$\widehat{\mathrm{SE}}(\widehat{\tau}_{1/2}) = \frac{\ln 2}{\hat{\kappa}^2}\,\widehat{\mathrm{SE}}(\hat{\kappa})$$
  with explicit boundary warnings emitted when $\hat{\kappa} \to 0^+$ or curvature is weak.

---
---

## 6. Mathematical-to-`pytest` Invariant Mapping

| Result / Section | Target Module | Core `pytest` Invariant in `tests/test_math_invariants.py` |
| :--- | :--- | :--- |
| **Theorem 1A & 1B** | `src/kalman.py` | Kalman filter MSE is strictly below/equal to alternative estimators on linear-Gaussian draws; matches analytical conditional Gaussian mean/cov. |
| **Theorem 2** | `src/diagnostics.py` | Standardized innovations have near-zero mean, unit covariance, and negligible lag-$h$ ($h \ge 1$) autocorrelation; $M_n$ follows martingale conditional expectation property. |
| **Proposition 1** | `src/kalman.py` | Joseph update preserves symmetry ($\|P_{\text{Joseph}} - P_{\text{Joseph}}^\top\|_F \approx 0$) and PSD ($\lambda_{\min}(P_{\text{Joseph}}) \ge -\epsilon$) even under suboptimal gains or near-singular inputs. |
| **Proposition 2 & Sec. 5.1–5.2** | `src/kalman.py`, `src/ou_process.py` | Cholesky $\log\det S_k$ and two-stage triangular gain solve match reference linear algebra on SPD inputs; OU profile likelihood matches joint MLE; $\widehat{\tau}_{1/2}$ grows sharply as $\hat{\kappa} \to 0^+$. |
| **RTS Smoother & `NaN` Gaps** | `src/kalman.py`, `src/ou_process.py` | Smoothed covariance satisfies $P_{k|T}^s \preceq P_{k|k}$ and `NaN`-injected observation steps match omitted-timestamp filtering/smoothing. |
| **Observed Fisher & Spec Power** | `src/ou_process.py`, `src/diagnostics.py` | Finite-difference observed Fisher info produces finite delta-method half-life SEs with $\hat{\kappa} \to 0^+$ warnings; Ljung–Box / variance checks pass under true parameters and reject misspecified $\kappa$, $R_k$, or $\mu$ jumps. |

---

