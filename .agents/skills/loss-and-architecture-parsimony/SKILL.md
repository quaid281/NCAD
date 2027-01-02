---
name: loss-and-architecture-parsimony
description: Enforce strict mathematical parsimony in neural network loss functions, geometric architectures, scoring heads, regime routers, and memory modules. Use this skill whenever designing, modifying, auditing, or reviewing model forward passes, geometric layers, or compute_objective / training loss functions in src/models/, or scoring/routing/memory modules in src/scoring/.
---

# Loss Function, Scoring & Architectural Parsimony Skill

Whenever designing, editing, or auditing models in `src/models/` or scoring/routing/memory modules in `src/scoring/` (including `ReynoldsStressJEPAModel`, geometric layers in `src/models/geometric_layers.py`, and post-hoc panels), enforce the following rules without exception:

## 1. Architectural Invariants Over Loss Penalties
- **Never add auxiliary regularizer soup to `compute_objective`** when an invariant can be parameterized structurally inside a layer:
  - **Contractivity & Numerical Range:** Enforce via Cayley-Crouzeix parameterization $\mathbf{W} = (\mathbf{I} + \mathbf{S} + \mathbf{D}_{\text{visc}})^{-1}(\mathbf{I} - \mathbf{S} - \mathbf{D}_{\text{visc}})$ (`CrouzeixDissipativePredictor`), never via per-batch SVD penalties in the loss.
  - **Orthogonality:** Enforce via QR retraction on $\mathrm{St}(d_s, D)$ (`StiefelLinear`), never via $\|\mathbf{P}\mathbf{P}^\top - \mathbf{I}\|_F^2$ loss penalties.
  - **Positive-Definite Stress Cone ($\mathcal{S}_+^{d_s}$):** Enforce via Stiefel shear modes with positive weights $\sum_k c_k(z) v_k v_k^\top + \gamma \mathbf{I}$ (`AdmissibleStressConeProjection`), never via eigenvalue hinge penalties (`cone_defect == 0.0` identically).
  - **Fourier Positivity & Moment Bounds:** Enforce via positive normalized quadrature weights (`CohnElkiesFilter`) and similarity-invariant `eigvalsh` resolvent traces (`HankelMomentFilter`), never via hard `torch.clamp` cutoffs.

## 2. Two-Term Objective Parsimony (`ReynoldsStressJEPAModel`)
- The training objective of `ReynoldsStressJEPAModel.compute_objective` must consist exclusively of the two physical Reynolds decomposition alignment terms:
  $$\mathcal{L}_{\text{Reynolds}} = \underbrace{\|z_{\text{pred}} - \operatorname{sg}(z_{\text{tgt}})\|_2^2}_{\text{1st-Order Mean-Flow Alignment}} + \alpha_{\text{stress}} \underbrace{\|\boldsymbol{\Sigma}_{\text{pred}} - \operatorname{sg}(\boldsymbol{\Sigma}_{\text{obs}})\|_F^2}_{\text{2nd-Order Stress Closure Alignment}}$$
- **Prohibited in `compute_objective`:**
  1. Importing loss functions from other JEPA variants (e.g., `spectral_operator_entropy_loss` or `compute_empirical_covariance`).
  2. Running duplicate forward passes (e.g., calling `self._predict(z_ctx.detach())` a second time).
  3. Adding trace bonuses or zero-gradient terms on stop-gradient targets (e.g., `rayleigh_capture`).

## 3. Zero Redundant Clamps & Zero Duplicate Submodule Calls
- Every leaf submodule must execute **at most once** per forward pass (`hankel_filter` on context only, `cohn_elkies` on predictor only, `stress_proj` once).
- Never stack a heuristic `torch.tanh` or `torch.clamp` on top of an operator that is already algebraically bounded (such as resolvent eigenvalues $\lambda / (|\lambda| + \gamma) \in (-1, 1)$ or non-positive Mellin-Fourier envelopes $h_\epsilon(\zeta) \in [-2, 0]$).
- Maintain **degree-1 scale homogeneity** ($D(c \cdot e) = c \cdot D(e)$ for all $c > 0$) in `CoordinateSaliencyGate` by normalizing coordinate magnitudes by the coordinate RMS before softmax weighting.

## 4. Zero Layer, Depth, and Structural Redundancy (`[INV-NO-REDUNDANCY]`)
- **No Back-to-Back / Algebraically Redundant Layers:** Never stack consecutive normalizations (`nn.LayerNorm` followed immediately by `F.layer_norm` without an intervening nonlinear transformation), consecutive linear projections without a nonlinearity ($\mathbf{W}_2 \mathbf{W}_1 \equiv \mathbf{W}$), or dead identity branches.
- **Activation-Trace Functional Necessity:** Every depth block or projection head must justify its existence in `LayerActivationTracer` by preserving or increasing effective rank ($R_{\text{stab}}$) or anomaly Fisher separation. Layers that attenuate anomaly divergence without improving representation conditioning must be bypassed via multi-depth taps or pruned.
- **Canonical Operator Reuse (Zero Copy-Paste Boilerplate):** Shared multi-horizon whitening, envelope scoring, covariance fitting, and fast-weight rollouts must be factored into single canonical primitives rather than duplicated across model classes. Never invoke `self.forward(c, t)` twice in a lambda (`f(x)[1] - f(x)[2]`) when a single forward pass suffices.

## 5. Zero Heuristic Soup, Dev-Only Freezing & Honest Naming (`[INV-ZERO-HEURISTIC-SOUP]`)
Reviewers at IEEE TNNLS immediately reject multi-gate rule engines tuned iteratively against benchmark errors. Before adding or merging any scoring head, regime router, or memory module in `src/scoring/` or `src/models/`, pass every item below:

- **Magic-Constant Cap ($\le 4$ Free Thresholds per Module):**
  - Count every hard-coded cutoff, variance floor, settling fraction, cooldown ratio, and routing boundary in `__init__` and `fit`/`forward` (excluding standard optimizer args and `1e-6`/`1e-4` numerical stabilizers).
  - Never stack multi-branch `if/elif` routers keyed on heuristic scalars (e.g., `ICC_tot = 0.25`, `ramp_max_drift = 0.15`, `switch_max_drift = 1.15`, `rel_settle_frac = 0.35`, `q_thresh = 0.80`, `max_top1_var = 0.80`).
  - Replace magic cutoffs with scale-free ratios, exact empirical quantiles on nominal calibration splits, or continuous soft weights; verify every surviving free parameter stays flat across a $\pm 30\text{--}50\%$ sensitivity sweep on development streams.
- **Strict Dev-Only Freezing (`[INV-FROZEN-DEV-ONLY]`):**
  - **Ban post-hoc evaluation-set iteration:** Never adjust a threshold, eviction rule, settling fraction, or router boundary after inspecting failures on primary/evaluation streams (`archive118`, `act11`, `rem24`, `GECCO`, `Exathlon`, or holdout sets). Fixing an error on evaluation streams ("V1 failed on GECCO/Exathlon so V2 added Ring24 + DR_macro <= 1.15") turns the benchmark into a training set and invalidates generalization claims.
  - Lock all hyperparameters strictly on the small development subset (`dev19`) or synthetic fault probes *before* running evaluation benchmarks.
  - **Multi-Dataset Gate ($G \ge 2$):** Never claim regime-generalization gains from a single dataset ($G = 1$, such as GHL slow ramps alone); validate across at least two untouched, independent datasets covering that fault regime.
- **Fair Input-Matched Classical Control:**
  - If a proposed module inspects an input signal discarded by neural baselines (for instance, raw unnormalized channel levels bypassed by per-window `LayerNorm`), always evaluate the simplest classical statistical control on those exact same inputs (e.g., minor-subspace PCA-CUSUM or raw univariate EWMA) so raw-signal visibility is not misattributed to algorithmic complexity.
- **Honest Mechanism Naming (`[INV-HONEST-NAMING]`):**
  - Method names and abstractions must match implemented mathematics 1-to-1. Do **not** label PCA subspace projections, ring buffers, EMA trackers, or 1D differencing with physics or neuroscience names (*Laminar*, *Turbulence*, *BTSP*, *Synaptic Plasticity*) unless the actual physical/biological operator governs the computation.
- **Post-Hoc Mechanism Cap (`[INV-MAX-3-POSTHOC]`):**
  - Any new or refactored scoring pipeline in `src/scoring/` or `src/models/` may chain **at most 3 distinct post-hoc mechanisms** after the frozen neural forward pass (excluding the shared threshold rule such as `p99.5` or `SPOT`).
  - Every post-hoc transform (covariance whitening, whitened-vs.-raw ratio blending, monitor expansion, baseline tracking, peer subtraction, drift damping, episodic memory lookup, or nonlinear pooling) counts toward the cap of 3.
  - Every surviving post-hoc stage must independently prove statistically significant value in a drop-one development ablation; null dampers (`p^BH >= 0.05`) and defensive ratio blends must be pruned or absorbed structurally into the neural architecture.

### Pre-Merge Audit Checklist
- [ ] Module contains `<= 4` hand-tuned scalar thresholds (remaining constants replaced by exact quantiles or continuous weighting).
- [ ] Post-freeze scoring pipeline chains `<= 3` distinct post-hoc mechanisms, each independently justified by a drop-one development ablation.
- [ ] Zero constants were tuned after inspecting primary or holdout evaluation outcomes (`[INV-FROZEN-DEV-ONLY]`).
- [ ] Cross-domain/regime claims are verified on `>= 2` unseen independent datasets (never extrapolate from a single $G=1$ dataset).
- [ ] An input-matched classical control runs on the exact same extracted representation.
- [ ] Module and operator names literally match the mathematics implemented in code (`[INV-HONEST-NAMING]`).

## Gotchas

- **Do not patch evaluation failures with downstream gates:** Adding a rule or cutoff after inspecting failures on `archive118`, `GECCO`, or `Exathlon` turns the benchmark into a training set and breaks `[INV-FROZEN-DEV-ONLY]`.
- **Never stack back-to-back normalizations or redundant clamps:** `nn.LayerNorm` followed immediately by `F.layer_norm`, or `torch.tanh`/`torch.clamp` wrapped around an already algebraically bounded resolvent, violates `[INV-NO-REDUNDANCY]`.
- **Do not duplicate forward passes inside `compute_objective`:** Every leaf submodule must execute at most once per forward pass; reuse detached tensors instead of re-calling `self._predict(...)`.
- **No physics or neuroscience branding for classical statistics:** Never call PCA subspace projections, EMA trackers, or ring buffers *Laminar*, *Turbulence*, or *BTSP* unless that actual operator governs the layer.
