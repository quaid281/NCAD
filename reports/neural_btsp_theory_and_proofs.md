# Theoretical Analysis of Two-Population Neural Behavioral Timescale Synaptic Plasticity

This document provides self-contained mathematical propositions and proofs for the two-compartment, two-population differentiable Behavioral Timescale Synaptic Plasticity (BTSP) architecture (`TwoPopNeuralBTSPModel`). Every symbol, gate, normalization, and recurrence matches the implemented forward pass and causal rollout step for step.

## 1. Architecture and Notation

Let $x_{\mathrm{raw}}(t) \in \mathbb{R}^K$ denote the multivariate telemetry observation at discrete time step $t \ge 0$, standardized using training-only moments $(\mu_x, \sigma_x)$ with floor $\sigma_{x,k} \ge 10^{-4}$ into $x(t) = (x_{\mathrm{raw}}(t) - \mu_x) \oslash \sigma_x$. The distal EC3 sensory target applies a smooth logarithmic compression:
$$y_{\mathrm{ec3}}(t) = \operatorname{asinh}(x(t)) \in \mathbb{R}^K.$$

Let $c_k \in \mathbb{R}^{d_{\mathrm{node}}}$ denote the learned embedding for channel $k \in \{1, \dots, K\}$. The CA3 feature encoder constructs a peer context vector $p_k(t) \in \mathbb{R}^{d_{\mathrm{node}}}$ via two regimes:

1. **Multivariate regime ($K \ge 2$).** Each channel forms a node representation $h_j(t) = \mathrm{MLP}_{\mathrm{node}}([y_{\mathrm{ec3}, j}(t);\, c_j]) \in \mathbb{R}^{d_{\mathrm{node}}}$. Let $W_{\mathrm{mix}} \in \mathbb{R}^{K \times K}$ be the channel mixing matrix and define the strictly off-diagonal mask $\mathbf{1}_{K\times K} - I_K$, giving $M = W_{\mathrm{mix}} \odot (\mathbf{1}_{K\times K} - I_K)$ with $M_{kk} = 0$ identically. The peer context is
   $$p_k(t) = \sum_{j=1}^K M_{kj} h_j(t) = \sum_{j \ne k} M_{kj} h_j(t).$$
2. **Univariate regime ($K = 1$).** With $h^{(i)}(0) = 0$ for $i \in \{0, 1\}$ and decay rates $\lambda_{\mathrm{uni}} = \sigma(\ell_{\mathrm{uni}}) \in (0, 1)^2$, the encoder records the pre-update exponential moving average vector $\tilde{h}(t) = [h^{(0)}(t),\, h^{(1)}(t)]^\top$ at step $t$ before updating
   $$h^{(i)}(t+1) = \lambda_{\mathrm{uni}, i}\, h^{(i)}(t) + (1 - \lambda_{\mathrm{uni}, i})\, y_{\mathrm{ec3}}(t), \qquad i \in \{0, 1\},$$
   and projects $p_1(t) = W_{\mathrm{uni}} \tilde{h}(t) + b_{\mathrm{uni}} \in \mathbb{R}^{d_{\mathrm{node}}}$.

In both regimes, the raw CA3 representation $\tilde{\phi}_k(t) = \mathrm{MLP}_{\mathrm{CA3}}([p_k(t);\, c_k]) \in \mathbb{R}^{d_{\mathrm{ca3}}}$ undergoes root-mean-square damping:
$$\phi_k(t) = \frac{\tilde{\phi}_k(t)}{\sqrt{1 + \frac{1}{d_{\mathrm{ca3}}}\|\tilde{\phi}_k(t)\|_2^2}} \in \mathbb{R}^{d_{\mathrm{ca3}}}.$$
The stabilized CA1 population computes $y_{\mathrm{base}, k}(t) = w_{\mathrm{base}, k}^\top \phi_k(t) + b_{\mathrm{base}, k}$, yielding the stabilized residual $d_{\mathrm{st}, k}(t) = y_{\mathrm{ec3}, k}(t) - y_{\mathrm{base}, k}(t)$.

The plastic CA1 population maintains fast synaptic weights $W_{\mathrm{btsp}}(t) \in \mathbb{R}^{K \times d_{\mathrm{ca3}}}$ and biases $b_{\mathrm{btsp}}(t) \in \mathbb{R}^K$, initialized at $W_{\mathrm{btsp}}(0) = 0$ and $b_{\mathrm{btsp}}(0) = 0$, alongside auxiliary state traces $e(-1) = 0$, $V_d(-1) = 0$, and $q(-1) = 0$. Learned biophysical parameters obey $\lambda_d = \sigma(\ell_d) \in (0, 1)^K$, $\lambda_p = \sigma(\ell_p) \in (0, 1)$, $\lambda_e = \sigma(\ell_e) \in (0, 1)^{d_{\mathrm{ca3}}}$, $\eta = \mathrm{ReLU}(\tilde{\eta}) \ge 0$, $\theta = \mathrm{softplus}(\tilde{\theta}) > 0$, $\rho = 0.02\,\sigma(\tilde{\rho}) \in (0, 0.02)$, and hard bound $w_{\max} > 0$. At each step $t \ge 0$:
$$\Delta y_{\mathrm{pl}, k}(t) = \sum_{d=1}^{d_{\mathrm{ca3}}} W_{\mathrm{btsp}, k, d}(t)\,\phi_{k, d}(t) + b_{\mathrm{btsp}, k}(t), \qquad d_{\mathrm{pl}, k}(t) = d_{\mathrm{st}, k}(t) - \Delta y_{\mathrm{pl}, k}(t),$$
$$n_{\mathrm{st}}(t) = \|d_{\mathrm{st}}(t)\|_2^2, \qquad n_{\mathrm{pl}}(t) = \|d_{\mathrm{pl}}(t)\|_2^2, \qquad \mathrm{mix\_g}(t) = \sigma\!\big(6\,(n_{\mathrm{st}}(t) - n_{\mathrm{pl}}(t))\big),$$
$$d_{\mathrm{eff}}(t) = (1 - \mathrm{mix\_g}(t))\,d_{\mathrm{st}}(t) + \mathrm{mix\_g}(t)\,d_{\mathrm{pl}}(t),$$
$$V_{d, k}(t) = \lambda_{d, k}\,V_{d, k}(t-1) + (1 - \lambda_{d, k})\,d_{\mathrm{eff}, k}(t), \qquad e_{k, d}(t) = \lambda_{e, d}\,e_{k, d}(t-1) + (1 - \lambda_{e, d})\,\phi_{k, d}(t).$$
When plasticity is active ($\mathrm{enable\_plasticity} = \mathrm{True}$, $\eta > 0$, and $t > 4$), the dendritic plateau gate and error trace update as:
$$V_{d, \mathrm{rms}}(t) = \sqrt{\frac{1}{K}\sum_{k=1}^K V_{d, k}(t)^2 + 10^{-6}}, \qquad g_{\mathrm{plat}}(t) = \sigma\!\big(4\,(V_{d, \mathrm{rms}}(t) - \theta)\big),$$
$$q_k(t) = \lambda_p\,q_k(t-1) + (1 - \lambda_p)\,g_{\mathrm{plat}}(t)\,d_{\mathrm{pl}, k}(t).$$
Defining the normalized eligibility denominator $e_{\mathrm{sq}, k}(t) = 1 + \sum_{d=1}^{d_{\mathrm{ca3}}} e_{k, d}(t)^2 \ge 1$ and the saturating update fractions
$$a_+(z) = \frac{\mathrm{ReLU}(z)}{1 + \mathrm{ReLU}(z)} \in [0, 1), \qquad a_-(z) = \frac{\mathrm{ReLU}(-z)}{1 + \mathrm{ReLU}(-z)} \in [0, 1),$$
with drives $\mathrm{drive}_{W, k, d}(t) = \eta\,q_k(t)\,e_{k, d}(t) / e_{\mathrm{sq}, k}(t)$ and $\mathrm{drive}_{b, k}(t) = \eta\,q_k(t) / e_{\mathrm{sq}, k}(t)$, the Milstein-Magee bidirectional weight-dependent update yields:
$$w_{\mathrm{dec}, k, d} = (1 - \rho)\,W_{\mathrm{btsp}, k, d}(t),$$
$$W_{\mathrm{btsp}, k, d}(t+1) = w_{\mathrm{dec}, k, d} + (w_{\max} - w_{\mathrm{dec}, k, d})\,a_+\!\big(\mathrm{drive}_{W, k, d}(t)\big) - (w_{\max} + w_{\mathrm{dec}, k, d})\,a_-\!\big(\mathrm{drive}_{W, k, d}(t)\big),$$
$$b_{\mathrm{dec}, k} = (1 - \rho)\,b_{\mathrm{btsp}, k}(t),$$
$$b_{\mathrm{btsp}, k}(t+1) = b_{\mathrm{dec}, k} + (w_{\max} - b_{\mathrm{dec}, k})\,a_+\!\big(\mathrm{drive}_{b, k}(t)\big) - (w_{\max} + b_{\mathrm{dec}, k})\,a_-\!\big(\mathrm{drive}_{b, k}(t)\big).$$

## 2. Proposition 1: Forward-Invariance and BIBO Stability

### Plain-English Intuition

Online synaptic plasticity runs continuously during test-time rollout without gradient clipping or supervisory labels. If an extreme sensor spike or unbounded outlier enters the model, naive Hebbian updates could blow up the plastic weights and destabilize all downstream scores. Proposition 1 proves that this cannot happen: the saturating potentiation and depression fractions rewrite each weight update as a convex interpolation between the decayed weight and the hard boundary $\pm w_{\max}$. As a result, plastic weights and biases stay trapped inside $[-w_{\max}, w_{\max}]$ even under arbitrarily large inputs, and every internal feature, residual, and dendritic voltage remains bounded whenever inputs are bounded.

### Statement

**Proposition 1 (Forward-Invariance and BIBO Stability).** Let $w_{\max} > 0$, $\rho \in (0, 0.02)$, $\lambda_d \in (0, 1)^K$, $\lambda_p \in (0, 1)$, and $\lambda_e \in (0, 1)^{d_{\mathrm{ca3}}}$. Suppose $|W_{\mathrm{btsp}, k, d}(0)| \le w_{\max}$ and $|b_{\mathrm{btsp}, k}(0)| \le w_{\max}$ for all $k, d$ (satisfied by zero initialization). Then:

1. **(Unconditional Synaptic Forward-Invariance.)** For any arbitrary, possibly unbounded input sequence $\{x_{\mathrm{raw}}(t)\}_{t \ge 0} \subset \mathbb{R}^K$,
   $$|W_{\mathrm{btsp}, k, d}(t)| \le w_{\max} \quad \text{and} \quad |b_{\mathrm{btsp}, k}(t)| \le w_{\max} \qquad \forall\, t \ge 0,\; k \in \{1,\dots,K\},\; d \in \{1,\dots,d_{\mathrm{ca3}}\}.$$
   In fact, starting from $W_{\mathrm{btsp}}(0) = 0$ and $b_{\mathrm{btsp}}(0) = 0$, the strict inequalities $|W_{\mathrm{btsp}, k, d}(t)| < w_{\max}$ and $|b_{\mathrm{btsp}, k}(t)| < w_{\max}$ hold for all finite $t \ge 0$.
2. **(Uniform Input-Independent Feature and Correction Bounds.)** For all $t \ge 0$ and arbitrary inputs $x_{\mathrm{raw}}(t) \in \mathbb{R}^K$,
   $$\|\phi_k(t)\|_2 < \sqrt{d_{\mathrm{ca3}}}, \qquad \|\Phi(t)\|_F < \sqrt{K d_{\mathrm{ca3}}}, \qquad \|e_k(t)\|_2 < d_{\mathrm{ca3}},$$
   $$\|y_{\mathrm{base}}(t)\|_2 \le B_{\mathrm{base}} := \|W_{\mathrm{base}}\|_F \sqrt{d_{\mathrm{ca3}}} + \|b_{\mathrm{base}}\|_2, \qquad \|\Delta y_{\mathrm{pl}}(t)\|_2 < \sqrt{K}\,w_{\max}(d_{\mathrm{ca3}} + 1).$$
3. **(Uniform BIBO Bounds on Residuals and Dendritic Voltage.)** If the standardized input satisfies $\sup_{t \ge 0} \|x(t)\|_2 \le M_x < \infty$, then $y_{\mathrm{ec3}}(t)$ satisfies $\|y_{\mathrm{ec3}}(t)\|_2 \le B_y := \min\!\big(M_x,\, \sqrt{K}\,\operatorname{asinh}(M_x)\big)$, and for all $t \ge 0$:
   $$\|d_{\mathrm{st}}(t)\|_2 \le B_{\mathrm{st}} := B_y + B_{\mathrm{base}}, \qquad \|d_{\mathrm{pl}}(t)\|_2 \le B_{\mathrm{pl}} := B_{\mathrm{st}} + \sqrt{K}\,w_{\max}(d_{\mathrm{ca3}} + 1),$$
   $$\|d_{\mathrm{eff}}(t)\|_2 \le B_{\mathrm{pl}}, \qquad \|q(t)\|_2 < B_{\mathrm{pl}}, \qquad \|V_d(t)\|_2 \le \min\!\left(\sqrt{K},\; \frac{1 - \lambda_{d, \min}}{1 - \lambda_{d, \max}}\right) B_{\mathrm{pl}},$$
   where $\lambda_{d, \min} = \min_k \lambda_{d, k}$ and $\lambda_{d, \max} = \max_k \lambda_{d, k}$.

### Proof

**Part 1 (Inductive Proof of Synaptic Forward-Invariance).** We proceed by induction on $t \ge 0$. The base case $t = 0$ holds because $W_{\mathrm{btsp}}(0) = 0$ and $b_{\mathrm{btsp}}(0) = 0$, so $|W_{\mathrm{btsp}, k, d}(0)| = 0 < w_{\max}$ and $|b_{\mathrm{btsp}, k}(0)| = 0 < w_{\max}$.

Assume the inductive hypothesis $|W_{\mathrm{btsp}, k, d}(t)| < w_{\max}$ (or $\le w_{\max}$) holds at step $t$. If plasticity is disabled, $\eta = 0$, or $t \le 4$, then $W_{\mathrm{btsp}}(t+1) = W_{\mathrm{btsp}}(t)$ and $b_{\mathrm{btsp}}(t+1) = b_{\mathrm{btsp}}(t)$, preserving the bound immediately. Otherwise, let $w = W_{\mathrm{btsp}, k, d}(t)$ and $z = \mathrm{drive}_{W, k, d}(t) \in \mathbb{R}$. Because $\rho = 0.02\,\sigma(\tilde{\rho}) \in (0, 0.02)$, we have $1 - \rho \in (0.98, 1)$, so $w_{\mathrm{dec}} = (1 - \rho) w$ satisfies $|w_{\mathrm{dec}}| \le (1 - \rho) |w| < w_{\max}$.

Observe the algebraic properties of $a_+(z)$ and $a_-(z)$:
- For any $u \ge 0$, $u / (1 + u) \in [0, 1)$, so $a_+(z) \in [0, 1)$ and $a_-(z) \in [0, 1)$ for all $z \in \mathbb{R}$.
- Because $\mathrm{ReLU}(z)$ and $\mathrm{ReLU}(-z)$ cannot both be positive, $a_+(z)\,a_-(z) = 0$ identically.
- Consequently, $a_+(z) + a_-(z) = |z| / (1 + |z|) \in [0, 1)$, and $1 - a_+(z) - a_-(z) = 1 / (1 + |z|) > 0$.

Expanding the weight update directly yields:
$$W_{\mathrm{btsp}, k, d}(t+1) = w_{\mathrm{dec}}\big(1 - a_+(z) - a_-(z)\big) + a_+(z)\,w_{\max} + a_-(z)\,(-w_{\max}).$$
Define the coefficients $\alpha_0 = 1 - a_+(z) - a_-(z)$, $\alpha_+ = a_+(z)$, and $\alpha_- = a_-(z)$. All three satisfy $\alpha_0 > 0$, $\alpha_+ \ge 0$, $\alpha_- \ge 0$, and $\alpha_0 + \alpha_+ + \alpha_- = 1$. Hence $W_{\mathrm{btsp}, k, d}(t+1)$ is a convex combination of $\{w_{\mathrm{dec}},\, w_{\max},\, -w_{\max}\} \subset [-w_{\max}, w_{\max}]$ with strictly positive weight $\alpha_0 > 0$ on the interior point $w_{\mathrm{dec}} \in (-w_{\max}, w_{\max})$. By convexity of the interval $[-w_{\max}, w_{\max}]$,
$$|W_{\mathrm{btsp}, k, d}(t+1)| \le \alpha_0 |w_{\mathrm{dec}}| + (\alpha_+ + \alpha_-) w_{\max} < \alpha_0 w_{\max} + (1 - \alpha_0) w_{\max} = w_{\max}.$$
Replacing $(W_{\mathrm{btsp}, k, d}, \mathrm{drive}_{W, k, d})$ with $(b_{\mathrm{btsp}, k}, \mathrm{drive}_{b, k})$ repeats the identical convex combination argument, establishing $|b_{\mathrm{btsp}, k}(t+1)| < w_{\max}$ for all $t \ge 0$. Notice that this holds regardless of the magnitude of $z$, and thus holds for arbitrary unbounded inputs.

**Part 2 (Uniform Feature and Correction Bounds).** For each channel $k$, let $u = \tilde{\phi}_k(t) \in \mathbb{R}^{d_{\mathrm{ca3}}}$. By definition of the CA3 root-mean-square normalization,
$$\|\phi_k(t)\|_2^2 = \frac{\|u\|_2^2}{1 + \|u\|_2^2 / d_{\mathrm{ca3}}} = d_{\mathrm{ca3}} \left(1 - \frac{1}{1 + \|u\|_2^2 / d_{\mathrm{ca3}}}\right) < d_{\mathrm{ca3}}.$$
Taking square roots gives $\|\phi_k(t)\|_2 < \sqrt{d_{\mathrm{ca3}}}$, and summing squares across $k = 1, \dots, K$ gives $\|\Phi(t)\|_F < \sqrt{K d_{\mathrm{ca3}}}$. For the eligibility trace $e_{k, d}(t)$ initialized at $e_{k, d}(-1) = 0$, unrolling the recursion gives
$$e_{k, d}(t) = \sum_{s=0}^t (1 - \lambda_{e, d}) \lambda_{e, d}^{t-s} \phi_{k, d}(s).$$
Since $\lambda_{e, d} \in (0, 1)$, the weights satisfy $\sum_{s=0}^t (1 - \lambda_{e, d}) \lambda_{e, d}^{t-s} = 1 - \lambda_{e, d}^{t+1} < 1$. Because $|\phi_{k, d}(s)| \le \|\phi_k(s)\|_2 < \sqrt{d_{\mathrm{ca3}}}$, it follows that $|e_{k, d}(t)| < \sqrt{d_{\mathrm{ca3}}}$ for every $d$, and hence $\|e_k(t)\|_2 = (\sum_{d=1}^{d_{\mathrm{ca3}}} e_{k, d}(t)^2)^{1/2} < d_{\mathrm{ca3}}$.

Next, Cauchy-Schwarz applied to $y_{\mathrm{base}, k}(t) = w_{\mathrm{base}, k}^\top \phi_k(t) + b_{\mathrm{base}, k}$ gives $|y_{\mathrm{base}, k}(t)| \le \|w_{\mathrm{base}, k}\|_2 \|\phi_k(t)\|_2 + |b_{\mathrm{base}, k}|$, and Minkowski's inequality across $k$ yields $\|y_{\mathrm{base}}(t)\|_2 \le \|W_{\mathrm{base}}\|_F \sqrt{d_{\mathrm{ca3}}} + \|b_{\mathrm{base}}\|_2 = B_{\mathrm{base}}$. Likewise, by Part 1, $\|W_{\mathrm{btsp}, k}(t)\|_2 \le w_{\max}\sqrt{d_{\mathrm{ca3}}}$ and $|b_{\mathrm{btsp}, k}(t)| < w_{\max}$, so
$$|\Delta y_{\mathrm{pl}, k}(t)| \le \|W_{\mathrm{btsp}, k}(t)\|_2 \|\phi_k(t)\|_2 + |b_{\mathrm{btsp}, k}(t)| < w_{\max} d_{\mathrm{ca3}} + w_{\max} = w_{\max}(d_{\mathrm{ca3}} + 1),$$
and $\|\Delta y_{\mathrm{pl}}(t)\|_2 < \sqrt{K}\,w_{\max}(d_{\mathrm{ca3}} + 1)$.

**Part 3 (BIBO Bounds on Residuals and Dendritic Voltage).** For all $u \in \mathbb{R}$, $|\operatorname{asinh}(u)| \le |u|$ and $|\operatorname{asinh}(u)|$ is increasing in $|u|$. Thus $\|x(t)\|_2 \le M_x$ implies $\|y_{\mathrm{ec3}}(t)\|_2 \le \|x(t)\|_2 \le M_x$ as well as $|y_{\mathrm{ec3}, k}(t)| \le \operatorname{asinh}(M_x)$, giving $\|y_{\mathrm{ec3}}(t)\|_2 \le B_y$. By the triangle inequality,
$$\|d_{\mathrm{st}}(t)\|_2 \le \|y_{\mathrm{ec3}}(t)\|_2 + \|y_{\mathrm{base}}(t)\|_2 \le B_y + B_{\mathrm{base}} = B_{\mathrm{st}},$$
$$\|d_{\mathrm{pl}}(t)\|_2 \le \|d_{\mathrm{st}}(t)\|_2 + \|\Delta y_{\mathrm{pl}}(t)\|_2 \le B_{\mathrm{st}} + \sqrt{K}\,w_{\max}(d_{\mathrm{ca3}} + 1) = B_{\mathrm{pl}}.$$
Since $\mathrm{mix\_g}(t) \in (0, 1)$, $d_{\mathrm{eff}}(t)$ is a convex combination of $d_{\mathrm{st}}(t)$ and $d_{\mathrm{pl}}(t)$, so $\|d_{\mathrm{eff}}(t)\|_2 \le \max(\|d_{\mathrm{st}}(t)\|_2, \|d_{\mathrm{pl}}(t)\|_2) \le B_{\mathrm{pl}}$. Because $g_{\mathrm{plat}}(t) \in (0, 1)$ and $\lambda_p \in (0, 1)$ with $q(-1) = 0$, unrolling $q(t)$ gives $\|q(t)\|_2 \le (1 - \lambda_p^{t+1}) \sup_{0 \le s \le t} \|d_{\mathrm{pl}}(s)\|_2 < B_{\mathrm{pl}}$.

Finally, for $V_d(t)$ with $V_d(-1) = 0$, coordinate-wise unrolling gives $|V_{d, k}(t)| \le (1 - \lambda_{d, k}^{t+1}) \sup_{0 \le s \le t} |d_{\mathrm{eff}, k}(s)| \le B_{\mathrm{pl}}$, so $\|V_d(t)\|_2 \le \sqrt{K} B_{\mathrm{pl}}$. Simultaneously, applying Minkowski's inequality directly to the vector recursion $V_d(t) = \lambda_d \odot V_d(t-1) + (1 - \lambda_d) \odot d_{\mathrm{eff}}(t)$ gives
$$\|V_d(t)\|_2 \le \lambda_{d, \max} \|V_d(t-1)\|_2 + (1 - \lambda_{d, \min}) \|d_{\mathrm{eff}}(t)\|_2.$$
Induction on $t \ge 0$ with $V_d(-1) = 0$ yields $\|V_d(t)\|_2 \le \frac{1 - \lambda_{d, \min}}{1 - \lambda_{d, \max}} \sup_{0 \le s \le t} \|d_{\mathrm{eff}}(s)\|_2 \le \frac{1 - \lambda_{d, \min}}{1 - \lambda_{d, \max}} B_{\mathrm{pl}}$. Taking the minimum of the two bounds completes the proof. $\square$

## 3. Proposition 2: Exact Zero-Self-Leakage and Causal Non-Degeneracy

### Plain-English Intuition

An autoencoder or predictor that can see a channel's own current value $x_k(t)$ when predicting channel $k$ at time $t$ can cheat during training: it learns the identity function $y_{\mathrm{base}, k}(t) = \operatorname{asinh}(x_k(t))$, driving nominal residuals to zero and becoming blind to future anomalies on channel $k$. Proposition 2 proves that the architecture blocks this shortcut structurally. In multivariate streams ($K \ge 2$), the zero-diagonal peer mask deletes every algebraic path from $x_k(t)$ into the CA3 representation $\phi_k(t)$. In univariate streams ($K = 1$), no peer channels exist, so the encoder feeds strictly past exponential traces $\tilde{h}(t)$ into CA3, guaranteeing zero dependence on present or future inputs $x(\tau)$ for all $\tau \ge t$. Consequently, the instantaneous sensitivity of the residual to a fresh shock on channel $k$ is strictly positive everywhere.

### Statement

**Proposition 2 (Exact Zero-Self-Leakage and Causal Non-Degeneracy).** For any parameter state of `TwoPopNeuralBTSPModel` and any input trajectory $\{x_{\mathrm{raw}}(\tau)\}_{\tau = 0}^{T-1}$:

1. **(Multivariate Zero Self-Leakage, $K \ge 2$).** For every channel $k \in \{1, \dots, K\}$ and every pair of time indices $t, \tau \in \{0, \dots, T-1\}$,
   $$\frac{\partial \phi_k(t)}{\partial x_{\mathrm{raw}, k}(\tau)} \equiv 0 \in \mathbb{R}^{d_{\mathrm{ca3}}} \qquad \text{and} \qquad \frac{\partial y_{\mathrm{base}, k}(t)}{\partial x_{\mathrm{raw}, k}(\tau)} \equiv 0 \in \mathbb{R}.$$
   In particular, at $\tau = t$, $\partial \phi_k(t) / \partial x_k(t) = 0$ and $\partial y_{\mathrm{base}, k}(t) / \partial x_k(t) = 0$.
2. **(Univariate Strict Temporal Lag, $K = 1$).** For $K = 1$ and every $t \in \{0, \dots, T-1\}$,
   $$\frac{\partial \phi(t)}{\partial x_{\mathrm{raw}}(\tau)} \equiv 0 \in \mathbb{R}^{d_{\mathrm{ca3}}} \qquad \text{and} \qquad \frac{\partial y_{\mathrm{base}}(t)}{\partial x_{\mathrm{raw}}(\tau)} \equiv 0 \in \mathbb{R} \qquad \forall\, \tau \ge t.$$
3. **(Causal Plasticity and Non-Degenerate Instantaneous Sensitivity.)** In both regimes ($K \ge 2$ and $K = 1$), the plastic weights $(W_{\mathrm{btsp}}(t), b_{\mathrm{btsp}}(t))$ active at step $t$ depend exclusively on $\{x_{\mathrm{raw}}(\tau)\}_{\tau < t}$. Hence the instantaneous Jacobian of both the stabilized and plastic residuals with respect to the current standardized channel value $x_k(t)$ equals
   $$\frac{\partial d_{\mathrm{st}, k}(t)}{\partial x_k(t)} = \frac{\partial d_{\mathrm{pl}, k}(t)}{\partial x_k(t)} = \frac{1}{\sqrt{1 + x_k(t)^2}} > 0,$$
   so neither compartment can collapse to a degenerate identity mapping.

### Proof

**Part 1 ($K \ge 2$).** Fix channel $k$ and time $t$. Because standardization $x_j(t) = (x_{\mathrm{raw}, j}(t) - \mu_{x, j}) / \sigma_{x, j}$ and compression $y_{\mathrm{ec3}, j}(t) = \operatorname{asinh}(x_j(t))$ act element-wise in both channel $j$ and time $t$, we have
$$\frac{\partial y_{\mathrm{ec3}, j}(t)}{\partial x_{\mathrm{raw}, k}(\tau)} = \frac{\delta_{jk}\,\delta_{t\tau}}{\sigma_{x, k}\sqrt{1 + x_k(t)^2}}.$$
The node embedding $h_j(t) = \mathrm{MLP}_{\mathrm{node}}([y_{\mathrm{ec3}, j}(t);\, c_j])$ depends on the input trajectory solely through $y_{\mathrm{ec3}, j}(t)$, so $\partial h_j(t) / \partial x_{\mathrm{raw}, k}(\tau) = 0$ whenever $j \ne k$. In the peer aggregation step, the mask $(\mathbf{1}_{K\times K} - I_K)$ enforces $M_{kk} = 0$ identically, so
$$p_k(t) = \sum_{j \ne k} M_{kj} h_j(t).$$
Differentiating with respect to $x_{\mathrm{raw}, k}(\tau)$ for any $\tau \in \{0, \dots, T-1\}$ yields
$$\frac{\partial p_k(t)}{\partial x_{\mathrm{raw}, k}(\tau)} = \sum_{j \ne k} M_{kj} \frac{\partial h_j(t)}{\partial x_{\mathrm{raw}, k}(\tau)} = 0.$$
Since $\tilde{\phi}_k(t) = \mathrm{MLP}_{\mathrm{CA3}}([p_k(t);\, c_k])$, $\phi_k(t) = \tilde{\phi}_k(t) / \sqrt{1 + \|\tilde{\phi}_k(t)\|_2^2 / d_{\mathrm{ca3}}}$, and $y_{\mathrm{base}, k}(t) = w_{\mathrm{base}, k}^\top \phi_k(t) + b_{\mathrm{base}, k}$ depend on the input exclusively through $p_k(t)$, the chain rule gives $\partial \phi_k(t) / \partial x_{\mathrm{raw}, k}(\tau) \equiv 0$ and $\partial y_{\mathrm{base}, k}(t) / \partial x_{\mathrm{raw}, k}(\tau) \equiv 0$ for all $\tau$. Setting $\tau = t$ and applying the nonzero scale factor $\sigma_{x, k}$ gives $\partial \phi_k(t) / \partial x_k(t) = 0$ and $\partial y_{\mathrm{base}, k}(t) / \partial x_k(t) = 0$.

**Part 2 ($K = 1$).** By induction on the causal trace recurrence, $h^{(i)}(0) = 0$ for $i \in \{0, 1\}$, and for any $t \ge 1$,
$$h^{(i)}(t) = (1 - \lambda_{\mathrm{uni}, i}) \sum_{s=0}^{t-1} \lambda_{\mathrm{uni}, i}^{t - 1 - s} \operatorname{asinh}(x(s)).$$
Because the encoder writes $\tilde{h}(t) = [h^{(0)}(t),\, h^{(1)}(t)]^\top$ before ingesting $y_{\mathrm{ec3}}(t)$, the vector $\tilde{h}(t)$ is a function strictly of $\{x_{\mathrm{raw}}(s)\}_{s=0}^{t-1}$ (empty at $t = 0$). Therefore $\partial \tilde{h}(t) / \partial x_{\mathrm{raw}}(\tau) \equiv 0$ for every $\tau \ge t$. Since $p_1(t) = W_{\mathrm{uni}}\tilde{h}(t) + b_{\mathrm{uni}}$ and $(\phi(t), y_{\mathrm{base}}(t))$ depend on the input solely through $p_1(t)$, the chain rule gives $\partial \phi(t) / \partial x_{\mathrm{raw}}(\tau) \equiv 0$ and $\partial y_{\mathrm{base}}(t) / \partial x_{\mathrm{raw}}(\tau) \equiv 0$ for all $\tau \ge t$.

**Part 3 (Causal Non-Degeneracy).** By construction of the sequential rollout loop, at step $t$ the plastic prediction $\Delta y_{\mathrm{pl}, k}(t)$ uses $(W_{\mathrm{btsp}}(t), b_{\mathrm{btsp}}(t))$, which are updated only after step $t - 1$ using variables from indices $s \le t - 1$. By Parts 1 and 2, for all $s \le t - 1$, $\phi(s)$ and $y_{\mathrm{base}}(s)$ depend only on $\{x_{\mathrm{raw}}(\tau)\}_{\tau \le s}$ (and never on $x_{\mathrm{raw}}(t)$), so $\partial W_{\mathrm{btsp}}(t) / \partial x_k(t) = 0$ and $\partial b_{\mathrm{btsp}}(t) / \partial x_k(t) = 0$. Combining this with $\partial \phi_k(t) / \partial x_k(t) = 0$ from Parts 1 and 2 gives $\partial \Delta y_{\mathrm{pl}, k}(t) / \partial x_k(t) = 0$. Differentiating $d_{\mathrm{st}, k}(t) = \operatorname{asinh}(x_k(t)) - y_{\mathrm{base}, k}(t)$ and $d_{\mathrm{pl}, k}(t) = d_{\mathrm{st}, k}(t) - \Delta y_{\mathrm{pl}, k}(t)$ with respect to $x_k(t)$ yields
$$\frac{\partial d_{\mathrm{st}, k}(t)}{\partial x_k(t)} = \frac{\partial d_{\mathrm{pl}, k}(t)}{\partial x_k(t)} = \frac{\mathrm{d}}{\mathrm{d}x_k(t)}\operatorname{asinh}(x_k(t)) = \frac{1}{\sqrt{1 + x_k(t)^2}} > 0.$$
Because $\mathrm{mix\_g}(t) \in (0, 1)$, neither $d_{\mathrm{st}}$ nor $d_{\mathrm{pl}}$ can annihilate current-step anomalies via an identity shortcut. $\square$

## 4. Proposition 3: Stability-Plasticity Absorption Boundary and Algebraic Energy Conservation

### Plain-English Intuition

Plastic adaptation introduces a fundamental trade-off for anomaly detection. When an unseen nominal operating regime appears, fast plasticity cancels the discrepancy so the somatic residual $d_{\mathrm{eff}}(t)$ stays quiet. When a slow incipient ramp fault $\mu(t) = \dot{\mu}\,t$ arrives, however, that same plasticity can absorb the ramp before the somatic residual crosses the alarm threshold. Proposition 3 shows that the anomaly energy does not vanish during absorption: an exact conservation identity transfers the missing stabilized residual into the plastic prediction $\Delta y_{\mathrm{pl}}(t)$, forcing growth in the synaptic displacement $\|W_{\mathrm{btsp}}(t)\|_F$ and $\|b_{\mathrm{btsp}}(t)\|_2$. A linearized small-signal analysis then derives the critical ramp rate $\dot{\mu}_{\mathrm{crit}}(\eta, \theta, \rho, \lambda_d, \lambda_p)$ separating ultra-slow absorption from fast-onset somatic escape.

### Statement

**Proposition 3 (Algebraic Energy Conservation and Linearized Absorption Boundary).**

1. **(Exact Pointwise Conservation Identity.)** At every step $t \ge 0$ and channel $k \in \{1, \dots, K\}$,
   $$d_{\mathrm{st}, k}(t) \equiv d_{\mathrm{pl}, k}(t) + \Delta y_{\mathrm{pl}, k}(t), \qquad \text{where } \Delta y_{\mathrm{pl}, k}(t) = W_{\mathrm{btsp}, k}(t)^\top \phi_k(t) + b_{\mathrm{btsp}, k}(t).$$
   In vector form across channels, $\|d_{\mathrm{st}}(t)\|_2^2 = \|d_{\mathrm{pl}}(t)\|_2^2 + \|\Delta y_{\mathrm{pl}}(t)\|_2^2 + 2\langle d_{\mathrm{pl}}(t), \Delta y_{\mathrm{pl}}(t)\rangle$, and synaptic displacement satisfies the exact lower bound
   $$\sqrt{d_{\mathrm{ca3}}}\,\|W_{\mathrm{btsp}}(t)\|_F + \|b_{\mathrm{btsp}}(t)\|_2 \ge \|\Delta y_{\mathrm{pl}}(t)\|_2 \ge \|d_{\mathrm{st}}(t)\|_2 - \|d_{\mathrm{pl}}(t)\|_2.$$
2. **(Linearized Small-Signal Ramp Dynamics.)** Consider a linear ramp perturbation $d_{\mathrm{st}, k}(t) = \mu(t) = \dot{\mu}\,t$ ($\dot{\mu} > 0$) on a fraction $\gamma^2 = K_{\mathrm{aff}} / K \in (0, 1]$ of channels with constant CA3 feature $\phi_k(t) \equiv \bar{\phi}_k$ (so $e_k(t) \to \bar{\phi}_k$ and $e_{\mathrm{sq}, k} \to 1 + \|\bar{\phi}_k\|_2^2$), uniform dendritic decay $\lambda_{d, k} = \lambda_d$, and active plasticity ($\eta > 0$). In the small-signal unsaturated regime ($|W_{\mathrm{btsp}}|, |b_{\mathrm{btsp}}| \ll w_{\max}$, $|\mathrm{drive}| \ll 1$, and $\mathrm{mix\_g} \to 1$ under plastic cancellation), let $g^* \in [g_0, \frac{1}{2}]$ be the effective plateau conductance where $g_0 = \sigma(-4\theta)$, and define the effective plasticity gain $\kappa = w_{\max}\,\eta\,g^*$. Then for $t \gg \max\big((1-\lambda_d)^{-1},\, (1-\lambda_p)^{-1}\big)$, the asymptotic plastic residual and dendritic voltage follow
   $$d_{\mathrm{pl}}(t) = c_1 t + c_0 + O(r^t), \qquad V_d(t) = c_1\!\left(t - \frac{\lambda_d}{1 - \lambda_d}\right) + c_0 + O(\max(\lambda_d, r)^t),$$
   with closed-form slope and velocity-lag offset
   $$c_1 = \frac{\rho}{\rho + \kappa}\,\dot{\mu}, \qquad c_0 = \frac{\kappa}{(\rho + \kappa)^2}\!\left(1 + \frac{\rho\,\lambda_p}{1 - \lambda_p}\right)\dot{\mu},$$
   where $r \in (0, 1)$ is the spectral radius of the linearized $(q, \Delta y_{\mathrm{pl}})$ feedback loop.
3. **(Critical Ramp Rate Separating Escape and Absorption.)** Over an observation horizon $T$ before synaptic capacity saturation ($\Delta y_{\max, k} = w_{\max}(1 + \|\bar{\phi}_k\|_1)$), the linearized threshold condition $V_{d, \mathrm{rms}}(T) = \gamma |V_d(T)| = \theta$ defines the critical ramp rate
   $$\dot{\mu}_{\mathrm{crit, lin}}(\eta, \theta, \rho, \lambda_d, \lambda_p; T) = \frac{\theta / \gamma}{\dfrac{\rho}{\rho + \kappa}\!\left(T - \dfrac{\lambda_d}{1 - \lambda_d}\right) + \dfrac{\kappa}{(\rho + \kappa)^2}\!\left(1 + \dfrac{\rho\,\lambda_p}{1 - \lambda_p}\right)}, \qquad \kappa = w_{\max}\,\eta\,g^*.$$
   Accounting for the hard capacity ceiling of Proposition 1, $\dot{\mu}_{\mathrm{cap}}(T) = (\Delta y_{\max} + \theta/\gamma) / T$, the overall boundary is $\dot{\mu}_{\mathrm{crit}} = \min(\dot{\mu}_{\mathrm{crit, lin}}, \dot{\mu}_{\mathrm{cap}})$. For $\dot{\mu} < \dot{\mu}_{\mathrm{crit}}$, the ramp remains absorbed below $\theta$ with small $d_{\mathrm{eff}}(t) = O(\dot{\mu} / \kappa)$ (in the low-leak regime $\rho T \ll \kappa / \dot{\mu}$) while transferring $\Delta y_{\mathrm{pl}}(t) \approx \frac{\kappa}{\rho + \kappa}\dot{\mu}\,t$ into synaptic displacement $\|W_{\mathrm{btsp}}(t)\|_F$ and $\|b_{\mathrm{btsp}}(t)\|_2$. For $\dot{\mu} > \dot{\mu}_{\mathrm{crit}}$, somatic voltage escapes past $\theta$ before plasticity compensates.

### Proof

**Part 1 (Exact Conservation Identity).** By definition of $d_{\mathrm{pl}, k}(t)$ in the causal rollout, $d_{\mathrm{pl}, k}(t) = d_{\mathrm{st}, k}(t) - \Delta y_{\mathrm{pl}, k}(t)$, which rearranges identically to $d_{\mathrm{st}, k}(t) = d_{\mathrm{pl}, k}(t) + \Delta y_{\mathrm{pl}, k}(t)$. Taking the squared $\ell_2$ norm over $k = 1, \dots, K$ yields $\|d_{\mathrm{st}}(t)\|_2^2 = \|d_{\mathrm{pl}}(t)\|_2^2 + \|\Delta y_{\mathrm{pl}}(t)\|_2^2 + 2\langle d_{\mathrm{pl}}(t), \Delta y_{\mathrm{pl}}(t)\rangle$. Applying the reverse triangle inequality gives $\|\Delta y_{\mathrm{pl}}(t)\|_2 \ge \|d_{\mathrm{st}}(t)\|_2 - \|d_{\mathrm{pl}}(t)\|_2$. Simultaneously, by Cauchy-Schwarz on each channel and Proposition 1's uniform bound $\|\phi_k(t)\|_2 < \sqrt{d_{\mathrm{ca3}}}$,
$$\|\Delta y_{\mathrm{pl}}(t)\|_2 \le \left(\sum_{k=1}^K \|W_{\mathrm{btsp}, k}(t)\|_2^2 \|\phi_k(t)\|_2^2\right)^{1/2} + \|b_{\mathrm{btsp}}(t)\|_2 \le \sqrt{d_{\mathrm{ca3}}}\,\|W_{\mathrm{btsp}}(t)\|_F + \|b_{\mathrm{btsp}}(t)\|_2.$$
Combining the two inequalities yields the exact displacement lower bound.

**Part 2 (Linearized Small-Signal Ramp Analysis).** On an affected channel $k$ with constant $\phi_k(t) \equiv \bar{\phi}_k$, the eligibility trace converges exponentially as $e_k(t) = (1 - \lambda_e^{t+1}) \odot \bar{\phi}_k \to \bar{\phi}_k$, so $e_{\mathrm{sq}, k}(t) \to 1 + \|\bar{\phi}_k\|_2^2$. In the small-signal regime ($|W|, |b| \ll w_{\max}$ and $|\mathrm{drive}| \ll 1$), first-order expansion of $a_+(z) - a_-(z) = z / (1 + |z|) = z + O(z^2)$ and $(w_{\max} \mp w_{\mathrm{dec}})$ in the Milstein-Magee update gives:
$$W_{\mathrm{btsp}, k, d}(t+1) = (1 - \rho) W_{\mathrm{btsp}, k, d}(t) + w_{\max}\,\eta\,\frac{q_k(t)\,\bar{\phi}_{k, d}}{1 + \|\bar{\phi}_k\|_2^2} + O(\eta^2 q_k^2 + \rho |W| \eta |q_k|),$$
$$b_{\mathrm{btsp}, k}(t+1) = (1 - \rho) b_{\mathrm{btsp}, k}(t) + w_{\max}\,\eta\,\frac{q_k(t)}{1 + \|\bar{\phi}_k\|_2^2} + O(\eta^2 q_k^2 + \rho |b| \eta |q_k|).$$
Taking the inner product of the first equation with $\bar{\phi}_k$ and adding the second equation cancels the $1 + \|\bar{\phi}_k\|_2^2$ denominator exactly:
$$\Delta y_{\mathrm{pl}, k}(t+1) = (1 - \rho)\,\Delta y_{\mathrm{pl}, k}(t) + w_{\max}\,\eta\,q_k(t) \left(\frac{\|\bar{\phi}_k\|_2^2 + 1}{1 + \|\bar{\phi}_k\|_2^2}\right) = (1 - \rho)\,\Delta y_{\mathrm{pl}, k}(t) + w_{\max}\,\eta\,q_k(t).$$
Notice that this exact cancellation renders the linearized plastic loop gain independent of $\|\bar{\phi}_k\|_2$.

Now fix a constant linearized plateau gate $g^* \in [g_0, \frac{1}{2}]$ where $g_0 = \sigma(-4\theta)$ at $V_d = 0$ and $g^* = \frac{1}{2}$ at $V_{d, \mathrm{rms}} = \theta$, and set $\kappa = w_{\max}\,\eta\,g^*$. Drop the channel index $k$. The coupled linear system for $(q(t), \Delta y_{\mathrm{pl}}(t))$ under $d_{\mathrm{st}}(t) = \dot{\mu}\,t$ reads:
$$q(t) = \lambda_p\,q(t-1) + (1 - \lambda_p)\,g^* \big(\dot{\mu}\,t - \Delta y_{\mathrm{pl}}(t)\big), \qquad \Delta y_{\mathrm{pl}}(t+1) = (1 - \rho)\,\Delta y_{\mathrm{pl}}(t) + w_{\max}\,\eta\,q(t).$$
To obtain the asymptotic linear trajectory, substitute the ansatz $d_{\mathrm{pl}}(t) = c_1 t + c_0$ and $\Delta y_{\mathrm{pl}}(t) = (\dot{\mu} - c_1) t - c_0$. First, solving the $q(t)$ recurrence for a linear input $c_1 t + c_0$ gives
$$q(t) = g^* \left(c_1 t + c_0 - \frac{\lambda_p}{1 - \lambda_p} c_1\right) + O(\lambda_p^t),$$
which is verified directly by substituting into $\lambda_p q(t-1) + (1 - \lambda_p) g^* (c_1 t + c_0)$. Next, substituting $q(t)$ and $\Delta y_{\mathrm{pl}}(t)$ into the $\Delta y_{\mathrm{pl}}(t+1)$ update gives
$$(\dot{\mu} - c_1)(t + 1) - c_0 = (1 - \rho)\big[(\dot{\mu} - c_1) t - c_0\big] + \kappa \left(c_1 t + c_0 - \frac{\lambda_p}{1 - \lambda_p} c_1\right).$$
Equating the coefficient of $t^1$ on both sides yields $\dot{\mu} - c_1 = (1 - \rho)(\dot{\mu} - c_1) + \kappa c_1$, so $\rho(\dot{\mu} - c_1) = \kappa c_1$, giving
$$c_1 = \frac{\rho}{\rho + \kappa}\,\dot{\mu}.$$
Equating the constant $t^0$ term yields $\dot{\mu} - c_1 - c_0 = -(1 - \rho) c_0 + \kappa (c_0 - \frac{\lambda_p}{1 - \lambda_p} c_1)$, which rearranges to
$$(\rho + \kappa)\,c_0 = (\dot{\mu} - c_1) + \kappa\,\frac{\lambda_p}{1 - \lambda_p}\,c_1 = \frac{\kappa}{\rho + \kappa}\,\dot{\mu} + \frac{\kappa\,\rho\,\lambda_p}{(\rho + \kappa)(1 - \lambda_p)}\,\dot{\mu},$$
yielding the closed-form velocity-lag offset
$$c_0 = \frac{\kappa}{(\rho + \kappa)^2}\!\left(1 + \frac{\rho\,\lambda_p}{1 - \lambda_p}\right)\dot{\mu}.$$
When plastic tracking reduces $n_{\mathrm{pl}}(t) < n_{\mathrm{st}}(t)$, $\mathrm{mix\_g}(t) \to 1$ and $d_{\mathrm{eff}}(t) \to d_{\mathrm{pl}}(t) = c_1 t + c_0$. Filtering $d_{\mathrm{eff}}(t)$ through $V_d(t) = \lambda_d V_d(t-1) + (1 - \lambda_d) d_{\mathrm{eff}}(t)$ yields the same lag identity as for $q(t)$:
$$V_d(t) = c_1\!\left(t - \frac{\lambda_d}{1 - \lambda_d}\right) + c_0 + O(\max(\lambda_d, r)^t),$$
where $r < 1$ is the spectral radius of the damped $(q, \Delta y_{\mathrm{pl}})$ transition matrix (whose determinant is $\lambda_p(1 - \rho) < 1$ and trace is $\lambda_p + 1 - \rho - (1 - \lambda_p)\kappa$).

**Part 3 (Critical Absorption Boundary).** When $\gamma^2 = K_{\mathrm{aff}} / K$ of the channels experience the ramp (and nominal channels remain near zero), $V_{d, \mathrm{rms}}(t) = \gamma |V_d(t)| + O(10^{-3})$. Setting $\gamma V_d(T) = \theta$ in the Part 2 expression and factoring out $\dot{\mu}$ yields $\dot{\mu}_{\mathrm{crit, lin}}(\eta, \theta, \rho, \lambda_d, \lambda_p; T)$ immediately. Note that in the low-leak limit $\rho \to 0$, $c_1 \to 0$ and $c_0 \to \dot{\mu} / \kappa$, so $\dot{\mu}_{\mathrm{crit, lin}} \to (\theta / \gamma)\, w_{\max}\,\eta\,g^*$, which is independent of $T$. Conversely, if the horizon $T$ is long enough that the total ramp excursion exceeds the bounded plastic capacity $\Delta y_{\max} = w_{\max}(1 + \|\bar{\phi}_k\|_1)$ from Proposition 1, the weights saturate at $\pm w_{\max}$ and $d_{\mathrm{pl}}(t) \ge \dot{\mu} t - \Delta y_{\max}$ escapes once $\dot{\mu} T > \Delta y_{\max} + \theta/\gamma$, giving $\dot{\mu}_{\mathrm{cap}}(T)$. Taking $\min(\dot{\mu}_{\mathrm{crit, lin}}, \dot{\mu}_{\mathrm{cap}})$ yields the complete boundary. By Part 1, whenever $\dot{\mu} < \dot{\mu}_{\mathrm{crit}}$ keeps $\|d_{\mathrm{pl}}(t)\|_2$ absorbed below threshold, the missing ramp energy $\Delta y_{\mathrm{pl}}(t) \approx \frac{\kappa}{\rho + \kappa}\dot{\mu}\,t$ is conserved inside $\|W_{\mathrm{btsp}}(t)\|_F$ and $\|b_{\mathrm{btsp}}(t)\|_2$. $\square$
