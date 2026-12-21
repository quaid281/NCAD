# Galilean Quotient Normal-Memory: Verified BibTeX Catalog, Code-Exact Mathematical Specification, and TNNLS Blueprint

This technical brief provides the authoritative reference specification for the non-NCAD **Galilean Quotient Normal-Memory** IEEE TNNLS manuscript pivot (`paper/Fluid Dynamic Inspired NN/`). Every BibTeX entry was verified against primary publisher records and compiled cleanly via `IEEEtran.bst` (v1.14), and every equation, constant, layer dimension, and parameter count was extracted directly from `src/models/invariant_attractor/quotient_score.py`, `src/models/invariant_attractor/gauge_subspace.py`, `src/models/_jepa_utils.py`, `scripts/run_invariant_attractor_frozen_eval.py`, and `scripts/ablate_invariant_attractor_dev19.py`.

> **Manuscript Guardrails for Drafting Agents (`AGENTS.md` / `GEMINI.md` / `tnnls-paper-patterns`):**
> - **`[INV-NO-PROOFS]`:** Never emit `\begin{theorem}`, `\begin{proposition}`, `\begin{lemma}`, `\begin{corollary}`, `\begin{proof}`, or step-by-step prose derivations. State operational properties (exact offset invariance, $W = 64$ step recovery, persistent DC plateau identifiability boundary) concisely in plain English with key equations and back them with empirical stress probes.
> - **`[INV-HONEST-NAMING]` & Plain-English First:** Open every subsection with plain-English intuition before equations. Frame the score head honestly as a **multi-scale denoising score field** (whose norm corresponds to the equilibrium restoring drift of a Fokker--Planck / Langevin density) rather than claiming numerical PDE integration.
> - **`[INV-MAX-5-TABLES]` & `[INV-MAX-3-POSTHOC]`:** Stay at or below **5 tables** and **13 pages**. Both `Quotient-ZCA` and `Quotient-DSM` use **0 post-hoc transforms** after the frozen forward pass (only the shared static threshold rule on $\mathcal{X}_{\mathrm{cal}}$).
> - **Zero `\texttt{}` in prose:** Typeset model names (`Quotient-ZCA`, `Quotient-DSM`), dataset names, and metrics in regular upright Roman text.

---

## 1. Verified BibTeX Curation (`paper/Fluid Dynamic Inspired NN/export.bib`)

### 1.1 Validation Summary
- **Total entries in `paper/Fluid Dynamic Inspired NN/export.bib`:** `108` (`100` pre-existing + `8` newly added).
- **Duplicate keys / duplicate DOIs / duplicate titles:** `0` / `0` / `0`.
- **Brace-balance & syntax audit:** `108/108` parsed cleanly.
- **Full `bibtex` / `IEEEtran.bst` v1.14 compilation check (`\nocite{*}` via Tectonic):** `0` errors, `0` warnings; all 9 core theoretical keys confirmed in generated `.bbl`.

### 1.2 Core Theoretical BibTeX Keys for Galilean Quotient Normal-Memory

| Role in Manuscript | BibTeX Key | Status | Verified Citation Metadata |
| :--- | :--- | :--- | :--- |
| **Denoising Score Matching (DSM)** | `vincent2011connection` | Pre-existing (verified) | P. Vincent, "A Connection Between Score Matching and Denoising Autoencoders," *Neural Computation*, vol. 23, no. 7, pp. 1661--1674, 2011. DOI: `10.1162/NECO_a_00142` |
| **Original Score Matching** | `hyvarinen2005estimation` | **Added (verified)** | A. Hyv{\"a}rinen, "Estimation of Non-Normalized Statistical Models by Score Matching," *Journal of Machine Learning Research*, vol. 6, no. 24, pp. 695--709, 2005. URL: `https://jmlr.org/papers/v6/hyvarinen05a.html` |
| **Multi-Scale Noise-Conditional Score Matching (NCSN)** | `song2019generative` | **Added (verified)** | Y. Song and S. Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, pp. 11895--11907, 2019. DOI: `10.48550/arXiv.1907.05600` |
| **Score-Based SDE / Fokker--Planck Connection** | `song2021scorebased` | **Added (verified)** | Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole, "Score-Based Generative Modeling through Stochastic Differential Equations," in *ICLR*, 2021. DOI: `10.48550/arXiv.2011.13456` |
| **Fokker--Planck Equilibrium Drift Reference** | `risken1996fokker` | **Added (verified)** | H. Risken, *The Fokker--Planck Equation: Methods of Solution and Applications*, 2nd ed., Springer Series in Synergetics, vol. 18. Berlin, Heidelberg: Springer-Verlag, 1996. DOI: `10.1007/978-3-642-61544-3` |
| **VICReg Anti-Collapse Regularization** | `bardes2022vicreg` | **Added (verified)** | A. Bardes, J. Ponce, and Y. LeCun, "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning," in *ICLR*, 2022. DOI: `10.48550/arXiv.2105.04906` |
| **Deep One-Class / Hyperspherical Normal Memory** | `ruff2018deep` | **Added (verified)** | L. Ruff, R. A. Vandermeulen, N. G{\"o}rnitz, L. Deecke, S. A. Siddiqui, A. Binder, E. M{\"u}ller, and M. Kloft, "Deep One-Class Classification," in *Proc. 35th ICML*, PMLR, vol. 80, pp. 4393--4402, 2018. URL: `https://proceedings.mlr.press/v80/ruff18a.html` |
| **Mahalanobis / Precision-Whitened OOD Detection** | `lee2018simple` | **Added (verified)** | K. Lee, K. Lee, H. Lee, and J. Shin, "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 31, pp. 7167--7177, 2018. DOI: `10.48550/arXiv.1807.03888` |
| **Optimal ZCA / Mahalanobis Whitening** | `kessy2018optimal` | **Added (verified)** | A. Kessy, A. Lewin, and K. Strimmer, "Optimal Whitening and Decorrelation," *The American Statistician*, vol. 72, no. 4, pp. 309--314, 2018. DOI: `10.1080/00031305.2016.1277159` |

### 1.3 Useful Existing Complementary Keys Already in `export.bib`
- **Normalization & Optimization:** `ba2016layernormalization` (LayerNorm), `loshchilov2017decoupled` (AdamW), `kim2022revin` (RevIN contrast).
- **Covariance, SPC, & Calibration:** `ledoit2004shrinkage`, `hotelling1947multivariate`, `page1954continuous`, `lowry1992multivariate`, `siffer2017anomaly` (SPOT), `balkema1974residual`, `grimshaw1993computing`, `barber2023conformal`, `xu2023spci`, `angelopoulos2023conformalpid`.
- **Baselines & TSAD Evaluation Rigor:** `carmona2021neural` (NCAD), `xu2022anomaly` (AnomalyTransformer), `tuli2022tranad` (TranAD), `wu2023timesnet` (TimesNet), `yang2023dcdetector` (DCdetector), `wu2025catch` (CATCH), `goswami2024moment` (MOMENT), `shentu2025dada` (DADA), `dempster2020rocket` (ROCKET random features), `mou2026roca` (RoCA one-class TSAD), `kim2022towards`, `wu2023flawed`, `liu2024tsbad`, `zhou2026mtsbench`, `garg2022evaluation`, `paparrizos2022volume`, `sorbo2024navigating`.
- **Statistical Testing:** `holm1979simple`, `benjamini1995controlling`, `efron1993introduction`, `kunsch1989jackknife`.

---

## 2. Code-Exact Mathematical & Architectural Specification

### 2.1 Causal Streaming Setup, Disjoint 5-Block Split, and Window Budget
Given a $K$-channel telemetry stream $\{\mathbf{x}_t\}_{t=1}^{T}$ with $\mathbf{x}_t \in \mathbb{R}^K$, each step $t \ge W$ observes strictly the causal trailing window (window length $W = 64$, $5\times$ shorter than the $W = 320$ context-plus-target horizon of context-prediction architectures):
$$
\mathbf{X}_t = \bigl[\mathbf{x}_{t-W+1},\, \dots,\, \mathbf{x}_t\bigr]^\top \in \mathbb{R}^{W \times K}.
$$
Each nominal sequence of length $T_{\mathrm{nom}}$ partitions chronologically across $64$-step isolation gaps into five strictly disjoint blocks matching `_split_nominal_5block_post` (`run_r4_audit_experiments.py:207–229`) and `make_tr64_windows` (`run_invariant_attractor_frozen_eval.py:75–84`):
- $n_{\mathrm{val}} = \lfloor 0.35\, T_{\mathrm{nom}} \rfloor$, $n_{\mathrm{tr}} = T_{\mathrm{nom}} - n_{\mathrm{val}}$, $\Delta_{\mathrm{va}} = \max(416, \lfloor 0.22\, T_{\mathrm{nom}} \rfloor)$, and $n_{\mathrm{fit}} = n_{\mathrm{tr}} - \Delta_{\mathrm{va}}$.
- **Training split $\mathcal{X}_{\mathrm{tr}}$ (`train[:n_fit]`):** Fits the train-only float64 safe channel scaler ($\mu_k^{\mathrm{tr}}$, $\sigma_k^{\mathrm{tr}} = 1.0$ if $\mathrm{std}_k < 10^{-8}$ else $\max(\mathrm{std}_k, 0.01)$). Extracts at most $N_{\mathrm{tr}} \le 1{,}536$ strided $64$-step windows using stride $s_{\mathrm{tr}} = \max(1, \lfloor (n_{\mathrm{fit}} - W) / 1536 \rfloor)$ and uniform index subsampling if the resulting count exceeds $1{,}536$.
- **Early-stopping split $\mathcal{X}_{\mathrm{sel}}$:** Trailing $64$-step slices of `val_mon_w` ($n_{\mathrm{sel}} = \max(96, \lfloor 0.38(\Delta_{\mathrm{va}} - 128) \rfloor)$, strided by $\max(1, \min(8, \lfloor n_{\mathrm{sel}}/32 \rfloor))$), used strictly for `Quotient-DSM` early stopping (`Quotient-ZCA` does not require $\mathcal{X}_{\mathrm{sel}}$).
- **Auxiliary holdout split $\mathcal{X}_q$:** Used *only* by the Dev-19 Gem 2 / Gem 3 ablation (`q_end = offset_va - 64`, `q_start = max(n_sel_w + 64, q_end - 2048)`); **unused** by both `Quotient-ZCA` and `Quotient-DSM`.
- **Static calibration ($\mathcal{X}_{\mathrm{cal}}$) and nominal verification ($\mathcal{X}_{\mathrm{hold}}$):** Equal halves of the trailing $35\%$ nominal tail separated by a $64$-step isolation gap. A single scalar threshold $\tau$ (empirical $p_{99.5}$ strict exceedance `cal0.005`, or static POT EVT `SPOT` at $u = p_{98}$, $q = 10^{-3}$ with zero online updates) freezes on $\mathcal{X}_{\mathrm{cal}}$. Deployment emits $a_t = \mathbb{I}(s_t > \tau)$ at trailing timestamp $t$ with zero future lookahead and zero test-time parameter updates.

---

### 2.2 Finite-Window Additive Translation Group and Float64 Quotient Map
Source: `galilean_window_center` (`src/models/invariant_attractor/quotient_score.py:30–40`).

Consider the finite-window additive channel-translation group acting on $\mathbb{R}^{W \times K}$:
$$
G_{\mathbf{c}}(\mathbf{X}) = \mathbf{X} + \mathbf{1}_W \mathbf{c}^\top, \qquad \mathbf{c} \in \mathbb{R}^K.
$$
Before any neural operation, each window $\mathbf{X}_t$ is cast to IEEE-754 float64, centered by its exact within-window channel mean, and cast back to float32:
$$
\boldsymbol{\mu}_{W,t} = \frac{1}{W}\sum_{i=1}^{W} \mathbf{X}_{t,i}^{(64)} \in \mathbb{R}^K,
\qquad
\tilde{\mathbf{X}}_t = \operatorname{fp32}\!\left(\mathbf{X}_t^{(64)} - \mathbf{1}_W \boldsymbol{\mu}_{W,t}^\top\right) \in \mathbb{R}^{W \times K},
\qquad W = 64.
$$
Evaluating the subtraction in float64 prevents catastrophic mantissa cancellation when a large DC drift (e.g., $+15\sigma$) overlays small high-frequency fluctuations.

**Built-In Operational Properties (state concisely in prose, zero formal theorem/proof blocks per `[INV-NO-PROOFS]`):**
1. **Exact Constant-Offset Invariance:** For any $\mathbf{c} \in \mathbb{R}^K$, $\boldsymbol{\mu}_W(G_{\mathbf{c}}(\mathbf{X}_t)) = \boldsymbol{\mu}_{W,t} + \mathbf{c}$, so $\widetilde{G_{\mathbf{c}}(\mathbf{X}_t)} = \tilde{\mathbf{X}}_t$ algebraically (empirically $\le 10^{-13}$ in float64 and $\le 10^{-6}$ relative score difference after float32 cast under $+15\sigma$ shifts). Every downstream embedding $\mathbf{z}_t$ and anomaly score $s_t$ depends only on the quotient coordinate $\tilde{\mathbf{X}}_t$.
2. **Exact Finite-Support Step Perturbation Bound ($W = 64$ steps):** Under a permanent step shift $\mathbf{x}'_\tau = \mathbf{x}_\tau + \mathbf{c}\,\mathbb{I}(\tau \ge t_0)$, the discontinuity sits inside the trailing window for $t \in [t_0, t_0 + W - 1]$ (producing a sharp piecewise step in $\tilde{\mathbf{X}}'_t$ that triggers an onset alarm). For every step $t \ge t_0 + W$ ($64$ steps post-onset), all $W$ samples inside $\mathbf{X}'_t$ share the identical offset $\mathbf{c}$, so $\mathbf{X}'_t = G_{\mathbf{c}}(\mathbf{X}_t)$ and $\tilde{\mathbf{X}}'_t = \tilde{\mathbf{X}}_t$. The shift-induced score perturbation vanishes algebraically, restoring exact counterfactual scores $s'_t = s_t$ ($5\times$ faster than $W = 320$ context-prediction windows).
3. **Explicit Identifiability Boundary for Persistent DC Plateaus ($> 64$ steps):** By the same algebraic identity, a pure constant DC shift that persists beyond $64$ steps without altering within-window dynamics or cross-channel fluctuations becomes indistinguishable from nominal telemetry for $t \ge t_0 + 64$. Single-window quotient detectors detect abrupt step *onsets* ($[t_0, t_0 + 64)$) with high recall, while structurally forfeiting sustained plateau detection beyond step $64$.
4. **Why Permanent Normal Memory Differs Structurally from Context$\to$Target Prediction (Non-NCAD Separation):** A context-to-target predictor (such as NCAD or Galilean-JEPA) compares $\mathbf{X}_{\mathrm{tgt}}$ against its own recent $256$-step context $\mathbf{X}_{\mathrm{ctx}}$; when a *dynamic* regime fault (such as a $2\times$ frequency or coupling shift) persists beyond $320$ steps, the abnormal regime fills $\mathbf{X}_{\mathrm{ctx}}$ and self-normalizes the predictive residual. By contrast, Galilean Quotient Normal Memory scores every single $64$-step quotient window $\tilde{\mathbf{X}}_t$ directly against a **permanent training-only normal memory** on $\mathbb{S}^{31}$ ($\boldsymbol{\Omega}$ or $\mathbf{s}_\phi$). Consequently, pure additive DC offsets vanish cleanly after $64$ steps, whereas sustained *dynamic* shifts (frequency, amplitude, variance, or waveform changes) remain elevated for the entire fault duration.

---

### 2.3 `QuotientMultiscaleEncoder` Architecture
Source: `CausalDilatedDSBlock` and `QuotientMultiscaleEncoder` (`src/models/invariant_attractor/quotient_score.py:56–134`).

Default hyperparameters (frozen on Dev-19, `[INV-FROZEN-DEV-ONLY]`): $W = 64$, hidden width $F = 32$, kernel size $k = 3$, dilations $(d_1, d_2, d_3) = (1, 4, 16)$, latent sphere dimension $d = 32$ ($\mathbb{S}^{d-1} = \mathbb{S}^{31}$).

1. **Channel Lift ($1 \times 1$ Convolution):**
   Transposing $\tilde{\mathbf{X}}_t$ to $(K, W)$, a $1 \times 1$ convolution with bias lifts $K$ channels to width $F = 32$:
   $$
   \mathbf{H}^{(0)} = \operatorname{Conv1d}_{1\times 1}(\tilde{\mathbf{X}}_t^\top) \in \mathbb{R}^{F \times W}.
   $$

2. **Three Pre-Norm Strictly Causal Dilated Depthwise-Separable Residual Blocks:**
   For $\ell \in \{1, 2, 3\}$ with $k = 3$ and $d_\ell \in \{1, 4, 16\}$, each block applies per-timestep channel-wise `LayerNorm(F)` (zero cross-time or cross-batch coupling), left-only causal zero padding of width $p_\ell = (k - 1)d_\ell = 2d_\ell$ (right pad $= 0$), depthwise dilated `Conv1d(F, F, k=3, dilation=d_l, groups=F)`, GELU activation, pointwise `Conv1d(F, F, k=1)`, and residual addition:
   $$
   \mathbf{H}^{(\ell)} = \mathbf{H}^{(\ell-1)} + \operatorname{PWConv}^{(\ell)}_{1\times 1}\!\left(\operatorname{GELU}\!\left(\operatorname{DWConv}^{(\ell)}_{k=3,\, d_\ell}\!\left(\operatorname{LeftPad}_{2d_\ell}\!\left(\operatorname{LN}^{(\ell)}\!\left(\mathbf{H}^{(\ell-1)}\right)\right)\right)\right)\right).
   $$
   **Exact Causal Receptive Field:**
   $$
   R = 1 + \sum_{\ell=1}^{3} (k - 1)d_\ell = 1 + 2(1 + 4 + 16) = 43 \le W = 64.
   $$
   Every receptive-field tap lies strictly within the $64$-step causal window with zero future leakage and zero boundary truncation.

3. **Seven-Statistic Multiscale Readout ($7F = 224 \to d - 1 = 31$):**
   To preserve instantaneous shocks, short-tail bursts, window-wide energy, and high-frequency roughness across both shallow ($\mathbf{H}^{(0)}$) and deep ($\mathbf{H}^{(3)}$) representations, `_pool_multiscale` (`quotient_score.py:96–103`) concatenates 7 causal vector statistics ($\epsilon_r = 10^{-6}$, tail length $W_{\mathrm{tail}} = \min(8, W) = 8$):
   $$
   \begin{aligned}
   \mathbf{h}_{0,\mathrm{end}} &= \mathbf{H}^{(0)}_{:,W}, \qquad
   \mathbf{h}_{3,\mathrm{end}} = \mathbf{H}^{(3)}_{:,W}, \\
   \mathbf{r}_{0,\mathrm{tail}} &= \sqrt{\frac{1}{8}\sum_{i=W-7}^{W} \bigl(\mathbf{H}^{(0)}_{:,i}\bigr)^2 + \epsilon_r}, \\
   \mathbf{r}_{m} &= \sqrt{\frac{1}{W}\sum_{i=1}^{W} \bigl(\mathbf{H}^{(m)}_{:,i}\bigr)^2 + \epsilon_r}, \qquad
   \mathbf{v}_{m} = \frac{1}{W-1}\sum_{i=2}^{W} \bigl|\mathbf{H}^{(m)}_{:,i} - \mathbf{H}^{(m)}_{:,i-1}\bigr|, \quad m \in \{0, 3\}.
   \end{aligned}
   $$
   The concatenated vector $\mathbf{p}_t = [\mathbf{h}_{0,\mathrm{end}},\, \mathbf{r}_{0,\mathrm{tail}},\, \mathbf{r}_0,\, \mathbf{v}_0,\, \mathbf{h}_{3,\mathrm{end}},\, \mathbf{r}_3,\, \mathbf{v}_3]^\top \in \mathbb{R}^{7F} = \mathbb{R}^{224}$ (guarded by `nan_to_num`) passes through a linear projection `nn.Linear(224, 31)` to yield pre-sphere coordinates $\mathbf{u}_t = \mathbf{W}_{\mathrm{out}}\mathbf{p}_t + \mathbf{b}_{\mathrm{out}} \in \mathbb{R}^{31}$.

4. **Training-Only Scalar-RMS Standardization and Bijective Inverse-Gnomonic Lift onto $\mathbb{S}^{31}$:**
   After freezing encoder weights, one pass over $\mathcal{X}_{\mathrm{tr}}$ computes float64 mean and **scalar** RMS (`fit_lift_scale`, `quotient_score.py:121–129`):
   $$
   \bar{\mathbf{u}} = \frac{1}{N_{\mathrm{tr}}}\sum_{n=1}^{N_{\mathrm{tr}}} \mathbf{u}_n \in \mathbb{R}^{d-1},
   \qquad
   \rho_u = \max\!\left(10^{-2},\; \sqrt{\frac{1}{N_{\mathrm{tr}}(d-1)}\sum_{n=1}^{N_{\mathrm{tr}}} \|\mathbf{u}_n - \bar{\mathbf{u}}\|_2^2 + 10^{-4}}\right).
   $$
   Using a single scalar $\rho_u$ rather than per-coordinate standard deviation avoids inflating dormant coordinates under test-time drift. The standardized vector $\mathbf{u}_t^{\mathrm{s}} = (\mathbf{u}_t - \bar{\mathbf{u}}) / \rho_u \in \mathbb{R}^{d-1}$ is lifted bijectively onto the open upper hemisphere $\mathbb{S}_+^{d-1} \subset \mathbb{S}^{31}$ using fixed anchor $a = \sqrt{d - 1} = \sqrt{31}$ (`lift_to_sphere`, `quotient_score.py:113–119`):
   $$
   \mathbf{z}_t = \frac{\bigl[\mathbf{u}_t^{\mathrm{s}};\; \sqrt{d - 1}\bigr]}{\max\!\bigl(\bigl\|\bigl[\mathbf{u}_t^{\mathrm{s}};\; \sqrt{d - 1}\bigr]\bigr\|_2,\; 10^{-6}\bigr)} \in \mathbb{S}^{d-1}.
   $$
   **Plain-English Geometric Role:** Standard $L_2$ normalization $\mathbf{u}/\|\mathbf{u}\|_2$ destroys radial magnitude information, collapsing an amplitude surge ($5\mathbf{u}$) onto the exact same point as nominal telemetry ($\mathbf{u}$) and becoming singular at sensor flatlines ($\mathbf{u} \to \mathbf{0}$). Appending the constant coordinate $\sqrt{d-1}$ implements the inverse-gnomonic map from the tangent hyperplane $z_d = \sqrt{d-1}$ to the open upper hemisphere: nominal telemetry ($\|\mathbf{u}^{\mathrm{s}}\|_2 \approx \sqrt{d-1}$) concentrates near latitude $45^\circ$ ($z_{32} \approx 1/\sqrt{2}$), amplitude surges shift smoothly toward the equator ($z_{32} \to 0$), and flatline collapses pull cleanly toward the north pole ($z_{32} \to 1$), while every latent remains bounded on $\|\mathbf{z}_t\|_2 = 1$.

---

### 2.4 Stage 1 Training: Anti-Collapse VICReg Conditioning
Source: `vicreg_var_cov_loss` and `fit_nominal` (`src/models/invariant_attractor/quotient_score.py:43–53, 239–264`).

To prevent dimensional collapse without contrastive negative pairs or synthetic anomaly injection, Stage 1 applies the variance-covariance terms of VICReg (`bardes2022vicreg`) directly to pre-sphere minibatches $\mathbf{U} \in \mathbb{R}^{B \times (d-1)}$ strictly on $\mathcal{X}_{\mathrm{tr}}$ ($N_{\mathrm{tr}} \le 1{,}536$ strided windows):
$$
\begin{aligned}
\mathbf{U}_{\mathrm{c}} &= \mathbf{U} - \mathbf{1}_B \bar{\mathbf{u}}_B^\top, \qquad
s_j = \sqrt{\frac{1}{B}\sum_{b=1}^{B} U_{\mathrm{c},bj}^2 + \epsilon_{\mathrm{v}}}, \qquad
\mathbf{C} = \frac{1}{\max(B - 1, 1)} \mathbf{U}_{\mathrm{c}}^\top \mathbf{U}_{\mathrm{c}}, \\
\mathcal{L}_{\mathrm{VICReg}}(\mathbf{U}) &= \frac{1}{d - 1}\sum_{j=1}^{d-1}\max(0,\, 1 - s_j) + \lambda_{\mathrm{cov}}\,\frac{1}{d - 1}\sum_{i \neq j} C_{ij}^2,
\end{aligned}
$$
with $\epsilon_{\mathrm{v}} = 10^{-4}$ and $\lambda_{\mathrm{cov}} = 0.04$.
- **Optimization:** `AdamW(lr=1e-3, weight_decay=1e-2)`, gradient-norm clipping at `1.0`, batch size $B = \min(128, \max(8, N_{\mathrm{tr}}))$ (skipping trailing batches with $B < 2$), for `vicreg_epochs = 6` epochs.
- **Freezing:** After epoch 6, `encoder.eval()` freezes all weights, fits $(\bar{\mathbf{u}}, \rho_u)$ on $\mathcal{X}_{\mathrm{tr}}$ once, and caches frozen spherical latents $\mathcal{Z}_{\mathrm{tr}} = \{\mathbf{z}_n\}_{n=1}^{N_{\mathrm{tr}}} \subset \mathbb{S}^{31}$.
- **0-Epoch Encoder Ablation (`FrozenEnc`):** Sets `vicreg_epochs = 0`, skipping backpropagation entirely and running only the single gradient-free `fit_lift_scale` pass on $\mathcal{X}_{\mathrm{tr}}$.

---

### 2.5 Stage 2 Normal-Memory Head A: `Quotient-ZCA` (`Control_QuotientGaussian`)
Source: `QuotientGaussianControl` (`src/models/invariant_attractor/quotient_score.py:307–333`) and `resolvent_precision`, `symmetric_sqrt_precision` (`src/models/_jepa_utils.py:140–166`).

Head A models the frozen nominal hyperspherical distribution $\mathcal{Z}_{\mathrm{tr}} \subset \mathbb{S}^{31}$ via a closed-form, training-only precision-whitened quadratic normal memory in float64:
$$
\bar{\mathbf{z}} = \frac{1}{N_{\mathrm{tr}}}\sum_{n=1}^{N_{\mathrm{tr}}} \mathbf{z}_n \in \mathbb{R}^d,
\qquad
\hat{\boldsymbol{\Sigma}} = \frac{1}{\max(N_{\mathrm{tr}} - 1, 1)} \sum_{n=1}^{N_{\mathrm{tr}}} (\mathbf{z}_n - \bar{\mathbf{z}})(\mathbf{z}_n - \bar{\mathbf{z}})^\top = \mathbf{V}\operatorname{diag}(\lambda_1, \dots, \lambda_d)\mathbf{V}^\top.
$$
To prevent standard ridge inversion $(\hat{\boldsymbol{\Sigma}} + u\mathbf{I})^{-1}$ from amplifying near-zero noise eigenvalues by $1/u$, Head A applies the **resolvent-purified precision operator** ($u = 10^{-3}$, $\lambda_i^+ = \max(\lambda_i, 0)$):
$$
\boldsymbol{\Omega} = \mathbf{V}\operatorname{diag}\!\left(\frac{\lambda_i^+}{(\lambda_i^+ + u)^2}\right)\mathbf{V}^\top,
\qquad
\boldsymbol{\Omega}^{1/2} = \mathbf{V}\operatorname{diag}\!\left(\frac{\sqrt{\lambda_i^+}}{\lambda_i^+ + u}\right)\mathbf{V}^\top.
$$
For well-supported nominal modes ($\lambda_i \gg u$), $\lambda_i/(\lambda_i + u)^2 \to \lambda_i^{-1}$ (exact ZCA / Mahalanobis whitening, `kessy2018optimal`, `lee2018simple`). For near-null modes ($\lambda_i \ll u$), the filter decays smoothly as $\lambda_i/u^2 \to 0$ with bounded spectral ceiling $(4u)^{-1} = 250$ at $\lambda_i = u$.

**Deployment Score (0 post-hoc transforms):**
$$
s_t^{\mathrm{ZCA}} = \left\|\boldsymbol{\Omega}^{1/2}(\mathbf{z}_t - \bar{\mathbf{z}})\right\|_2 = \sqrt{(\mathbf{z}_t - \bar{\mathbf{z}})^\top \boldsymbol{\Omega}(\mathbf{z}_t - \bar{\mathbf{z}})}.
$$
Head A requires zero Stage-2 gradient steps, zero validation early-stopping split ($\mathcal{X}_{\mathrm{sel}}$), zero $\mathcal{X}_q$ stabilizer, and zero saliency pooling.

---

### 2.6 Stage 2 Normal-Memory Head B: `Quotient-DSM` (`QuotientScoreAttractor`)
Source: `DenoisingScoreMLP` and `QuotientScoreAttractor` (`src/models/invariant_attractor/quotient_score.py:136–305`).

When nominal telemetry occupies a multi-modal, curved, or hollow manifold on $\mathbb{S}^{31}$ (e.g., cyclic machinery or cardiac attractors where the Euclidean mean $\bar{\mathbf{z}}$ lies inside an empty low-density hole), a single unimodal covariance matrix $\hat{\boldsymbol{\Sigma}}$ under-scores anomalies near $\bar{\mathbf{z}}$. Head B replaces the unimodal Gaussian memory with a compact multi-scale denoising score field.

1. **Score Network (`DenoisingScoreMLP`, 8,416 parameters):**
   A 2-hidden-layer SiLU MLP (`fc1`: $33 \to 64$, `fc2`: $64 \to 64$, `out`: $64 \to 32$) takes $[\mathbf{z};\, \tilde{\sigma}] \in \mathbb{R}^{d+1}$ and outputs the noise-scaled score $\mathbf{f}_\phi(\mathbf{z}, \sigma) \approx \sigma \nabla_{\mathbf{z}} \log p_\sigma(\mathbf{z})$:
   $$
   \tilde{\sigma} = \frac{\log\sigma - \tfrac{1}{2}(\log\sigma_{\min} + \log\sigma_{\max})}{\tfrac{1}{2}(\log\sigma_{\max} - \log\sigma_{\min})} \in [-1, 1],
   \qquad
   \mathbf{s}_\phi(\mathbf{z}, \sigma) = \frac{\mathbf{f}_\phi(\mathbf{z}, \sigma)}{\sigma},
   $$
   over noise range $[\sigma_{\min}, \sigma_{\max}] = [0.05, 0.30]$.

2. **Single-Term Multi-Scale DSM Training Objective (`vincent2011connection`, `song2019generative`):**
   Given frozen nominal latents $\mathbf{z} \in \mathcal{Z}_{\mathrm{tr}}$, sample $v \sim \mathcal{U}(0, 1)$, $\sigma = \exp(\log\sigma_{\min} + v(\log\sigma_{\max} - \log\sigma_{\min}))$, and isotropic perturbation $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$. Because $\sigma \nabla_{\tilde{\mathbf{z}}} \log q_\sigma(\tilde{\mathbf{z}} \mid \mathbf{z}) = -\boldsymbol{\varepsilon}$ at $\tilde{\mathbf{z}} = \mathbf{z} + \sigma\boldsymbol{\varepsilon}$, minimizing the coordinate-averaged MSE (`F.mse_loss`) yields a strictly single-term objective:
   $$
   \mathcal{L}_{\mathrm{DSM}}(\phi) = \mathbb{E}_{\mathbf{z} \sim \mathcal{Z}_{\mathrm{tr}},\, \log\sigma,\, \boldsymbol{\varepsilon}} \!\left[\frac{1}{d}\left\|\mathbf{f}_\phi(\mathbf{z} + \sigma\boldsymbol{\varepsilon},\, \sigma) + \boldsymbol{\varepsilon}\right\|_2^2\right].
   $$
   - **Optimization & Early Stopping:** `AdamW(lr=2e-3, weight_decay=1e-4)`, grad-norm clip `1.0`, `CosineAnnealingLR(T_max=60, eta_min=1e-4)`, batch size $\min(128, \max(8, N_{\mathrm{tr}}))$, up to `60` epochs, early-stopping patience `12` (minimum improvement `1e-4`) monitored on disjoint $\mathcal{X}_{\mathrm{sel}}$ with fixed deterministic seed `seed + 7919`, restoring the best host-CPU state dict.

3. **Deployment Score (0 post-hoc transforms):**
   At deployment, Head B evaluates the Euclidean norm of the estimated restoring score at the finest scale $\sigma_{\min} = 0.05$:
   $$
   s_t^{\mathrm{DSM}} = \left\|\mathbf{s}_\phi(\mathbf{z}_t, \sigma_{\min})\right\|_2 = \frac{1}{\sigma_{\min}}\left\|\mathbf{f}_\phi(\mathbf{z}_t, \sigma_{\min})\right\|_2.
   $$
   Under the stationary Fokker--Planck / Langevin relation (`risken1996fokker`, `song2021scorebased`), $\nabla_{\mathbf{z}} \log p_{\sigma_{\min}}(\mathbf{z})$ vanishes near high-density nominal modes and grows as a restoring force wherever $\mathbf{z}_t$ departs the nominal support (including empty interior holes of non-Gaussian attractors).

---

### 2.7 Exact Closed-Form Parameter Counts and Asymptotic Complexity

#### Layer-by-Layer Closed-Form Parameter Breakdown
For general channel count $K$, hidden width $F = 32$, kernel size $k = 3$, $B = 3$ dilated blocks, latent dimension $d = 32$, and score hidden width $H = 64$:

| Module | Layer Formula | Exact Count ($F=32, d=32, H=64$) | Example $K=9$ (GECCO) |
| :--- | :--- | :--- | ---: |
| `encoder.in_proj` | $F(K + 1)$ | $32K + 32$ | 320 |
| `encoder.blocks[0..2]` ($\times 3$) | $3\bigl(2F + (k+1)F + (F+1)F\bigr) = 3(F^2 + 7F)$ | $3 \times 1{,}248 = 3{,}744$ | 3,744 |
| `encoder.readout` | $(7F + 1)(d - 1)$ | $225 \times 31 = 6{,}975$ | 6,975 |
| **Total Encoder (`Quotient-ZCA` `nn.Parameter`s)** | **$P_{\mathrm{enc}}(K) = F(K+1) + 3(F^2 + 7F) + (7F+1)(d-1)$** | **$32K + 10{,}751$** | **11,039** |
| `score_net.fc1` ($33 \to 64$) | $(d + 2)H$ | $34 \times 64 = 2{,}176$ | 2,176 |
| `score_net.fc2` ($64 \to 64$) | $(H + 1)H$ | $65 \times 64 = 4{,}160$ | 4,160 |
| `score_net.out` ($64 \to 32$) | $(H + 1)d$ | $65 \times 32 = 2{,}080$ | 2,080 |
| **Total Score MLP (`DenoisingScoreMLP`)** | **$P_{\mathrm{MLP}} = (d+2)H + (H+1)H + (H+1)d$** | **$8{,}416$** (independent of $K$) | **8,416** |
| **Total `Quotient-DSM` (`nn.Parameter`s)** | **$P_{\mathrm{DSM}}(K) = P_{\mathrm{enc}}(K) + P_{\mathrm{MLP}}$** | **$32K + 19{,}167$** | **19,455** |

*Non-gradient state buffers (reported separately for full transparency):* `QuotientMultiscaleEncoder` stores `u_mean` ($31$ floats), `u_rms` ($1$ float), and `scale_fitted` ($1$ bool). `Quotient-ZCA` stores closed-form float64 statistics $\bar{\mathbf{z}} \in \mathbb{R}^{32}$ ($32$ scalars) and symmetric $\boldsymbol{\Omega}^{1/2} \in \mathbb{R}^{32 \times 32}$ ($528$ unique / $1{,}024$ matrix floats).

#### Cohort Mean Parameter Verification (100% Exact Against Frozen CSVs)

| Cohort | $n$ | $\sum K$ | $\bar{K}$ ($K$ range) | `Quotient-ZCA` Mean (Range) | `Quotient-DSM` Mean (Range) | Galilean-JEPA Ref. | Ratio vs. JEPA (ZCA / DSM) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dev-19** | 19 | 485 | 25.526 (5--55) | **11,567.84** (`11,568`; 10,911--12,511) | **19,983.84** (`19,984`; 19,327--20,927) | 245,260 | $21.2\times$ / $12.3\times$ smaller |
| **Archive-118** | 118 | 3,322 | 28.153 (9--55) | **11,651.88** (`11,652`; 11,039--12,511) | **20,067.88** (`20,068`; 19,455--20,927) | 247,489 | $21.2\times$ / $12.3\times$ smaller |
| **Holdout-131** | 131 | 682 | 5.206 (2--72) | **10,917.60** (`10,918`; 10,815--13,055) | **19,333.60** (`19,334`; 19,231--21,471) | 235,771 | $21.6\times$ / $12.2\times$ smaller |

*(Compare also against `Centered-TimesNet` at `648,859` mean Archive-118 params — $55.7\times$ larger than `Quotient-ZCA` and $32.3\times$ larger than `Quotient-DSM` — and `Centered-CATCH` at `48,128` params.)*

#### Exact Asymptotic Complexity and Per-Step MACs

| Phase | `Quotient-ZCA` | `Quotient-DSM` | Notes |
| :--- | :--- | :--- | :--- |
| **Stage 1: Encoder VICReg (Training)** | $O\!\left(E_{\mathrm{v}} N_{\mathrm{tr}} (WKF + WF^2 + d^2)\right)$ | $O\!\left(E_{\mathrm{v}} N_{\mathrm{tr}} (WKF + WF^2 + d^2)\right)$ | $E_{\mathrm{v}} = 6$, $N_{\mathrm{tr}} \le 1{,}536$; **`0` for `FrozenEnc`** |
| **Stage 2: Normal Memory Fit (Training)** | $O\!\left(N_{\mathrm{tr}} d^2 + d^3\right)$ | $O\!\left(E_{\mathrm{d}} N_{\mathrm{tr}} (dH + H^2)\right)$ | `ZCA`: $O(d^3)$ eigendecomposition ($d=32$) is **training-only**; `DSM`: $E_{\mathrm{d}} \le 60$ on frozen $\mathcal{Z}_{\mathrm{tr}}$ |
| **Per-Step Deployment Time** | $O\!\left(WKF + WF^2 + d^2\right)$ | $O\!\left(WKF + WF^2 + dH + H^2\right)$ | Strictly $O(1)$ in stream length $T$; **no $O(d^3)$ at deployment** |
| **Exact Deployment MACs / Step** | $2{,}048K + 223{,}008$ | $2{,}048K + 230{,}240$ | At $K=9$: `241.4k` (ZCA) vs. `248.7k` (DSM) MACs/step |
| **Deployment Activation Memory** | $O(W(K + F))$ | $O(W(K + F))$ | $< 10$ KB/window in fp32 (independent of $T$) |

---

### 2.8 Gem 2 (`GaugeSubspaceLevel`) and Gem 3 (`TwoTimescaleInvariantFusion`) — Equations & Honest Ablation Summary
Source: `src/models/invariant_attractor/gauge_subspace.py:31–212` and `reports/invariant_attractor_dev19_ablation.json`.

To test whether the $W = 64$ persistent-DC identifiability boundary can be bridged safely without breaking benign drift invariance, we evaluated a linear cross-channel level monitor (Gem 2) and parameter-free two-timescale fusion (Gem 3) on controlled synthetic probes and Dev-19 prior to freezing the final architecture (`[INV-FROZEN-DEV-ONLY]`):

1. **Gem 2 (`GaugeSubspaceLevel`, 2 free scalars: $\eta = 0.95$, $\rho_{\max} = 0.50$):**
   From float64 training window means $\mathbf{M}_{\mathrm{tr}} = \{\boldsymbol{\mu}_{W,n}\}_{n=1}^{N_{\mathrm{tr}}} \subset \mathbb{R}^K$, compute grand mean $\bar{\boldsymbol{\mu}}$ and short-circuit to $s_t^{\mathrm{lvl}} \equiv 0$ if $K \le 1$. For $K \ge 2$, construct an orthonormal benign-drift subspace $\mathbf{B}_{\mathrm{drift}} \in \mathbb{R}^{K \times r}$ with $r \le r_{\max} = \min(K - 1, \max(1, \lfloor 0.50 K \rfloor))$ by:
   - seeding column 1 with the uniform common-mode vector $\mathbf{q}_0 = K^{-1/2}\mathbf{1}_K$ and deflating $\mathbf{R} = (\mathbf{M}_{\mathrm{tr}} - \mathbf{1}\bar{\boldsymbol{\mu}}^\top)(\mathbf{I}_K - \mathbf{q}_0\mathbf{q}_0^\top)$;
   - appending the top SVD right singular vectors of $\mathbf{R}$ needed to explain $\eta = 0.95$ of residual variance (capped at $r_{\max} - 1$, Gram--Schmidt re-orthogonalized).

   The float64 orthogonal level residual and its $\mathcal{X}_q$-standardized score are
   $$
   r_t^{\mathrm{lvl}} = \left\|(\mathbf{I}_K - \mathbf{B}_{\mathrm{drift}}\mathbf{B}_{\mathrm{drift}}^\top)(\boldsymbol{\mu}_{W,t} - \bar{\boldsymbol{\mu}})\right\|_2,
   \qquad
   s_t^{\mathrm{lvl}} = \frac{r_t^{\mathrm{lvl}} - \bar{r}_q}{\max(\sigma_{r,q}, 10^{-6})}.
   $$

2. **Gem 3 (`TwoTimescaleInvariantFusion`, 0 free scalars):**
   Over all active score channels $\mathcal{A} = \{k : \sigma_{q,k} > 10^{-8}\}$ (automatically excluding inactive $K \le 1$ level channels), standardize each score strictly using $\mathcal{X}_q$ mean/std as $\tilde{s}_{t,k} = (s_{t,k} - \bar{s}_{q,k})/\sigma_{q,k}$ and pool via parameter-free maximum or positive-excess RMS:
   $$
   s_t^{\max} = \max_{k \in \mathcal{A}} \tilde{s}_{t,k},
   \qquad
   s_t^{\mathrm{rms}} = \sqrt{\frac{1}{|\mathcal{A}|}\sum_{k \in \mathcal{A}} \max(\tilde{s}_{t,k}, 0)^2}.
   $$

3. **Auxiliary Zero-Param Control (`local_galilean_multilag_residual`):**
   Computes lag-normalized finite differences $\Delta_d \tilde{\mathbf{X}}_t = (\tilde{\mathbf{X}}_{t,d:} - \tilde{\mathbf{X}}_{t,:-d})/d$ on float64-centered $W = 64$ windows across lags $d \in \{1, 4, 16\}$, normalized by training-only trailing-16 scalar RMS $\rho_d$, and averages trailing-4 channel-RMS across lags ($0$ parameters, $0$ epochs).

4. **Honest Empirical Verdict (Synthetic Success vs. Real-World Nonlinear Drift Falsification):**
   - **Synthetic Probe A2 (800-step single-channel $+5\sigma$ DC shift, $K=9$, 3 seeds, cal0.005):** Gem 2 and Gem 3 achieve **100.0% post-320 plateau recall** (`Pt-F1 = 0.959`, `PR-AUC = 0.983–0.984`) while retaining **0.00 pp FPR shift** on both $+15\sigma$ common-mode and fitted-subspace drift (`max_abs_diff <= 2.2e-5`). Meanwhile `Quotient-ZCA` and `Quotient-DSM` achieve `100.0%` onset event recall (`pA@5 = 0.924 / 0.918`) and drop cleanly back to nominal baseline rate on the post-$W$ plateau (`0.69% / 0.44%`), confirming the exact $W = 64$ boundary.
   - **Dev-19 Real-Telemetry Ablation (Why Gem 2 & Gem 3 Were Pruned Before Untouched Testing):** On wearable inertial measurement unit (IMU) streams (**Daphnet**, 6 Dev-19 streams), 3D body-posture rotations move the static gravity projection along a nonlinear manifold ($SO(3)$) that leaves any linear training subspace $\mathbf{B}_{\mathrm{drift}}$. `Gem2_GaugeSubspaceLevel` suffers catastrophic drift collapse on Daphnet (`pA@5 = 0.000`, `tFPR = 47.04%`), dragging Dev-19 mean `pA@5` down from `0.782` (`Quotient-DSM`) / `0.758` (`Quotient-ZCA`) to `0.298` (`Gem2`) and `0.421–0.422` (`Gem3` Max/RMS, `tFPR = 17.93–18.02%`). We therefore pruned Gems 2--3 on Dev-19 and report this ablation honestly in Section V as a concrete boundary condition showing that linear cross-channel subspace monitoring succeeds for linear physical conservation laws but fails under nonlinear sensor rotations.

---

## 3. Recommended IEEE Acronym Table (`audit_acronyms.py`-Compliant)

`scripts/audit_acronyms.py` enforces IEEE first-use expansion (`Full Name (ACR)`) **independently in the Abstract and in the Body**. Acronyms in `COMMON` (`IEEE, TNNLS, AUC, ROC, CPU, GPU, MSE, MLP, RMS, SVD, PCA, EMA, FFT, CNN, TCN, AdamW, GELU, SiLU, ReLU`) and `PROPER` (`VICReg, JEPA, NCAD, SMAP, MSL, SMD, GHL, GECCO, SWAN, OPPORTUNITY, PSM, CreditCard, MITDB, SVDB, CICIDS, TimesNet, TranAD, CATCH, DCdetector, MOMENT, DADA, PyTorch, CUDA`) are exempt; **every acronym below must be expanded at first appearance in the Body (and again in the Abstract if used there):**

| Acronym | Recommended First-Use IEEE Expansion | Used in Abstract? |
| :--- | :--- | :--- |
| `TSAD` | time-series anomaly detection (TSAD) | Optional (spell out if used) |
| `ZCA` | zero-phase component analysis (ZCA) | Yes |
| `DSM` | denoising score matching (DSM) | Yes |
| `FPR` | false-positive rate (FPR) | Yes |
| `tFPR` | test false-positive rate (tFPR) | Body (define at first table/Sec. IV) |
| `hFPR` | holdout false-positive rate (hFPR) | Body (Table I / Sec. IV) |
| `ER` | event recall (ER) | Yes |
| `Exc.ER` | permutation-excess event recall (Exc.ER) | Body (Table I / Sec. IV) |
| `pA@5`, `pA@1` | partial event-recall area up to 5% / 1% FPR (pA@5, pA@1) | Yes (`pA@5`) |
| `PR-AUC` | precision--recall area under the curve (PR-AUC) | Yes |
| `Pt-F1` | raw pointwise F1 without point adjustment (Pt-F1) | Body (Table I / Sec. IV) |
| `SPOT` | streaming peaks-over-threshold (SPOT) | Body (Sec. IV / Table I) |
| `POT` | peaks-over-threshold (POT) | Body (Sec. IV) |
| `EVT` | extreme value theory (EVT) | Body (Sec. IV) |
| `LN` | layer normalization (LN) | Body (Sec. III) |
| `DC` | direct-current (DC) | Body (Sec. I / III) |
| `SDE` | stochastic differential equation (SDE) | Body (Sec. II / III) |
| `OOD` | out-of-distribution (OOD) | Body (Sec. II) |
| `SVDD` | support vector data description (SVDD) | Body (Sec. II) |
| `IMU` | inertial measurement unit (IMU) | Body (Sec. V, Daphnet) |
| `ECG` | electrocardiogram (ECG) | Body (Sec. IV / V, MITDB/SVDB) |
| `CI` | confidence interval (CI) | Body (Sec. IV / V) |
| `BH` | Benjamini--Hochberg (BH) | Body (Sec. IV / V) |
| `MAC` | multiply--accumulate (MAC) | Body (Sec. III-E) |
| `MB` | megabytes (MB) | Body (Sec. III-E / V) |

*(Verify with `C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/audit_acronyms.py --paper-dir "paper/Fluid Dynamic Inspired NN" --master-tex <master>.tex` after drafting!)*

---

## 4. Recommended 5-Table / 5-Figure IEEE TNNLS Structure ($\le 13$ Pages)

Aligned with `.agents/skills/tnnls-paper-patterns/SKILL.md`, `[INV-MAX-5-TABLES]`, and the verified 13-page IEEEtran layout budget:

### 4.1 Section & Page Budget (`13.0` Pages Total)
1. **Title, Abstract ($\le 250$ words), Index Terms (4--5 alphabetical), First Footnote + Section I: Introduction** (~1.7 pages)
   - 4-move TNNLS funnel: non-stationary causal telemetry $\to$ 3 concrete gaps (offset-shift collapse of standard detectors, context-adaptation blindness & heavy budgets of context-to-target predictors, post-hoc heuristic pipelines) $\to$ Galilean Quotient Normal-Memory paradigm (two zero-post-hoc heads on $\mathbb{S}^{31}$: `Quotient-ZCA` and `Quotient-DSM`) $\to$ 4 enumerated contributions (`1)`--`4)`).
2. **Section II: Related Work** (~1.1 pages)
   - Three thematic pillars: `A.` Reconstruction, Prediction, and Centered SOTA TSAD; `B.` One-Class, Mahalanobis, and Score-Based Normal Memory (`ruff2018deep`, `lee2018simple`, `vincent2011connection`, `song2019generative`, `song2021scorebased`); `C.` Strict Causal Evaluation and Static Calibration (`kim2022towards`, `wu2023flawed`, `siffer2017anomaly`, `barber2023conformal`). Ends with an explicit gap bridge into Section III.
3. **Section III: Methodology** (~2.6 pages; includes **Fig. 1** and **Algorithm 1**)
   - Plain-English single-window walkthrough $\to$ `III-A` Problem Formulation & 5-Block Protocol $\to$ `III-B` Finite-Window Galilean Quotient Map & Built-In Horizon Properties (zero proofs!) $\to$ `III-C` `QuotientMultiscaleEncoder` & Inverse-Gnomonic Sphere Lift (`VICReg` conditioning) $\to$ `III-D` Zero-Post-Hoc Normal-Memory Heads (`Quotient-ZCA` vs. `Quotient-DSM`) $\to$ `III-E` Closed-Form Parameter Budget, Asymptotic Complexity, & Latency.
4. **Section IV: Datasets and Experimental Protocol** (~1.2 pages; includes **Table I**)
   - 268 disjoint streams across 15 benchmarks (Dev-19 freeze-only, Archive-118 primary unseen, Holdout-131 prospective unseen), strict non-point-adjusted metrics, grouped baselines (including centered SOTA factorials and Galilean-JEPA), paired Wilcoxon / Holm / BH / exact cluster-permutation protocol.
5. **Section V: Experimental Results and Analysis** (~4.3 pages; includes **Tables II--V** and **Figs. 2--5**)
   - `V-A` Primary Untouched Archive-118 Comparison (**Table II**, **Fig. 2**)
   - `V-B` Prospective Holdout-131 Generalization (**Table III**)
   - `V-C` Controlled Component Knockouts (`FrozenEnc`, `Untrained-DSM`, `Quotient-ZCA` vs. `Quotient-DSM`, and Honest Gem 2 / Gem 3 Dev-19 Falsification) (**Table IV**, **Fig. 3**)
   - `V-D` Synthetic Physical Stress Probes (A1--A3 including long-horizon frequency shift plateau vs. Context$\to$Target JEPA, B1 $+15\sigma$ offset invariance, B2 $W = 64$ counterfactual step recovery) & Statistical Significance (**Table V**, **Fig. 4**)
   - `V-E` Calibration Reliability, Operational Latency/Memory, Per-Dataset Breakdown, and Honest Limitations (**Fig. 5**)
6. **Section VI: Conclusion** (~0.4 pages) + **References** (~1.7 pages, ~55--65 strictly supportive citations) = **13.0 pages total**.

### 4.2 Strict 5-Table Roster (`[INV-MAX-5-TABLES]`)

| Table | Label | Scope & Multi-Panel Design |
| :--- | :--- | :--- |
| **Table I** | `tab:datasets` | **Two-panel Dataset & Protocol Summary:** `(a)` 268 disjoint streams across 15 benchmarks (Dev-19 / Archive-118 / Holdout-131, $K$, Train/Cal/Test pts, Events, anomaly rates); `(b)` Operational metric definitions (`pA@5`, `pA@1`, `PR-AUC`, `Pt-F1`, `ER`, `Exc.ER`, `tFPR`, `hFPR`, `cal0.005`, static `SPOT`). |
| **Table II** | `tab:arch118` | **Primary Untouched Archive-118 Comparison ($n=118$, 3-seed stream means, `cal0.005`):** Groups proposed `Quotient-DSM` (20.1k) & `Quotient-ZCA` (11.7k) plus `FrozenEnc` & `Untrained-DSM` knockouts against `Galilean-JEPA` (247.5k), `Centered-MultiLag` (0 params), `Centered-TimesNet` (648.9k), `Centered-CATCH` (48.1k), and uncentered SOTA baselines across Ranking (`pA@5`, `pA@1`, `PR-AUC`), `cal0.005` (`ER`, `Exc.ER`, `Pt-F1`, `tFPR`), and Balance/Drift (`Macro9`, `Ex.SMAP`, `GECCO%`). (Static `SPOT` summarized concisely in prose + Fig. 5.) |
| **Table III** | `tab:holdout131` | **Prospective Holdout-131 Generalization ($n=131$: 47 MITDB, 78 SVDB, 6 CICIDS; 3-seed means):** Overall (`pA@5`, `pA@1`, `PR-AUC`, `ER`, `Exc.ER`, `Pt-F1`, `tFPR`), Subgroup (`ECG pA@5/PR-AUC/tFPR`, `CICIDS pA@5`), and `Macro3` + static `SPOT` (`ER`, `Exc.ER`, `tFPR`) for `Quotient-ZCA`, `Quotient-DSM`, `FrozenEnc`, `Untrained-DSM`, `Galilean-JEPA`, `Centered-CATCH`, and baselines. |
| **Table IV** | `tab:ablations` | **Two-panel Controlled Dev-19 Ablations & Efficiency:** `(a)` Encoder/Head knockouts (`Quotient-DSM`, `Quotient-ZCA`, `FrozenEnc` variants, `Untrained-DSM`) + **Honest Gem 2 (`GaugeSubspaceLevel`) & Gem 3 (`TwoTimescaleInvariantFusion`) ablation** showing Daphnet nonlinear posture-drift collapse (`pA@5 = 0.000`, `tFPR = 47.0%`) vs. pure single-window quotient stability; `(b)` Batch-1 streaming latency (RTX 5090 GPU & 1-thread CPU ms/step), peak GPU memory (MB), and exact `GECCO` ($K=9$) parameter counts across `Quotient-ZCA`, `Quotient-DSM`, `Galilean-JEPA`, `Centered-CATCH`, `Centered-TimesNet`, and `Centered-MultiLag`. |
| **Table V** | `tab:probes_stats` | **Two-panel Synthetic Stress Probes & Paired Statistical Inference:** `(a)` Probes A1--A3 (including A2 onset vs. post-320 plateau for Gem 1 vs. Gem 2 and A3 sustained frequency-shift plateau vs. Context$\to$Target `Galilean-JEPA`), Probe B1 ($+15\sigma$ offset `0.00 pp` parity), and Probe B2 ($W = 64$ vs. $W = 320$ step recovery); `(b)` Paired contrasts (4,000-boot 95% CIs, Wilcoxon, Holm/BH full-family adjusted $p$, exact $G = 9$/$G = 3$ cluster-permutation $p$) for `Quotient-ZCA` and `Quotient-DSM` vs. key comparators on Archive-118 and Holdout-131. |

### 4.3 Strict 5-Figure Roster (100% Pure Vector `.svg`/`.pdf`, External Legends, $\le 1.5\%$ Borders)

| Figure | Label | Visual Story & Exact Panels |
| :--- | :--- | :--- |
| **Fig. 1** | `fig:arch` | **Galilean Quotient Normal-Memory Architecture (`figure*`):** Left-to-right data flow separating offline training (dashed) from zero-post-hoc frozen deployment (solid): `(1)` Float64 $W=64$ Quotient Frame $\to$ `(2)` 3-Block Causal Dilated DS Encoder ($R=43$, 7-stat readout) + Inverse-Gnomonic Lift to $\mathbb{S}^{31}$ (6-epoch VICReg) $\to$ `(3)` Dual Zero-Post-Hoc Normal-Memory Heads: Head A `Quotient-ZCA` ($\|\boldsymbol{\Omega}^{1/2}(\mathbf{z}-\bar{\mathbf{z}})\|_2$, 11.7k) and Head B `Quotient-DSM` ($\|\mathbf{s}_\phi(\mathbf{z}, \sigma_{\min})\|_2$, 20.1k) $\to$ Frozen Static Threshold $\tau$. |
| **Fig. 2** | `fig:pareto` | **Efficiency--Accuracy--Calibration Pareto Frontier (`figure*`):** `(a)` Archive-118 `pA@5` vs. `tFPR` (marker size / color encodes parameter scale: 11.7k/20.1k Quotient vs. 247.5k JEPA vs. 648.9k Centered-TimesNet); `(b)` Holdout-131 `pA@5` vs. `Macro3 PR-AUC` (or `tFPR`) highlighting the $12\text{--}21\times$ parameter compression at competitive or superior low-FPR ranking. |
| **Fig. 3** | `fig:knockouts` | **Mechanism Decomposition: VICReg Conditioning, Trained Score vs. ZCA, and Non-Gaussian Geometry (`figure*`):** `(a)` Paired Archive-118 & Holdout-131 knockout bars (`Quotient-DSM`, `Quotient-ZCA`, `FrozenEnc` variants, `Untrained-DSM`, `Galilean-JEPA`) proving DSM training is essential (`+0.213` pA@5 over `Untrained-DSM` on Arch-118) and exposing honest ZCA vs. DSM trade-offs; `(b)` Dev-19 Daphnet vs. Synthetic A2 diagnostic illustrating why Gem 2 / Gem 3 were pruned. |
| **Fig. 4** | `fig:probes` | **Controlled Physical Stress Traces & Real GECCO Drift (`figure*`):** `(a)` Probe B2 counterfactual step recovery showing exact $W = 64$ return vs. $W = 320$ for Context$\to$Target JEPA; `(b)` Probe A3 800-step frequency-shift trace contrasting permanent normal-memory detection against Context$\to$Target adaptation decay; `(c)` Real `GECCO` water-quality non-stationary drift trace comparing `Quotient-ZCA` / `Quotient-DSM` against uncentered SOTA collapse. |
| **Fig. 5** | `fig:calibration` | **Per-Dataset Breakdown & Static Calibration Reliability (`figure*`):** `(a)` Grouped per-dataset `pA@5` across all 12 Archive-118 + Holdout-131 datasets (`Quotient-DSM`, `Quotient-ZCA`, `Galilean-JEPA`, `Centered-MultiLag`, `Centered-CATCH`); `(b)` Empirical `tFPR` tail CDF / quantile compliance (`<= 0.5%, <= 1%, <= 5%`) under frozen `cal0.005` and static `SPOT`. |
