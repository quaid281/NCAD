# Reproducibility Guide: NeuralBTSP and CA-NeuralBTSP

This guide documents exact data-split index ranges, synthetic probe specifications, single-population bounding conventions, pAUC integration verification, and CLI commands to reproduce all tables, figures, and unit tests in `paper/BTSP Inspired NN/NeuralBTSP.tex`.

## 1. Environment

- Python 3.10, PyTorch 2.10 (CUDA 13.0), Numba 0.64, NumPy, SciPy, Pandas, Pytest.
- Hardware reference: NVIDIA RTX 5090 (31.8 GB VRAM), Intel Core i9-14900KF (127.8 GB RAM).

## 2. Exact Chronological Five-Block Raw and Scored Index Ranges

### mTSBench (`scripts/tnnls_revision/run_r4_audit_experiments.py::_split_nominal_5block_post`)
Given healthy training series `train` of length $N$ and test series `test` of length $N_{\text{te}}$, window length $W = 320$, gap $G = 64$, and fit fraction $0.65$:
- `n_fit_total = floor(0.65 * N)`
- `n_post = max(W + 96, floor(0.22 * N))` (capped so `n_fit = max(W + 32, n_fit_total - n_post)`)
- **Independent raw arrays (zero shared raw observations):**
  - `tr_raw = train[0 : n_fit]` (stride-16 windows ending at `16*i + 319`; training mean/std fit strictly on `tr_raw`).
  - `post_raw = train[n_fit : n_fit_total]` (stride-1 windows ending at `n_fit + i + 319`).
  - `va_raw = train[n_fit_total : N]` (stride-1 windows ending at `n_fit_total + i + 319`).
  - `te_raw = test[0 : N_te]` (stride-1 windows ending at `i + 319`, aligned to labels `y[319:]`).
- **Internal 64-step target-disjoint splits:**
  - Inside `post_raw` (`L_p = len(post_w)` windows): `X_sel = post_w[max(0, n_sel - 2048) : n_sel]` and `X_q = post_w[q_start : q_end]` with `q_start = n_sel + 64` (capped at 2,048 trailing windows).
  - Inside `va_raw` (`L_v = len(va_w)` windows): `X_cal = va_w[0 : L_v // 2]` and `X_hold = va_w[L_v // 2 + 64 : L_v]` (dropping 64 opening holdout targets).
  - **Context disclosure:** For 320-step windowed baselines, windows immediately following the 64-step internal gaps inside `post_raw` (`X_sel`/`X_q`) and `va_raw` (`X_cal`/`X_hold`) share historical lookback context while keeping all target timestamps disjoint. Online models read only each window's final timestamp (`[:, -1, :]`) with zero-reset state per block, sharing zero raw observations across all five blocks.

### HAI 22.04 (`scripts/run_btsp_hai2204_eval.py::build_hai_5block_split`)
Frozen configuration: `reports/btsp_hai2204_frozen_config.json` (`F = 0`, `p1_epochs = 30`, `p2_epochs = 45`, seeds `{42, 123, 456}`).
- `X_tr`: healthy files 1--3 (`421,201` rows; 18 constant sensors zeroed via training mean; std `< 1e-6` mapped to denominator `1.0`).
- `X_sel` / `X_q`: healthy file 4 split across a 64-step gap (capped at 2,048 trailing windows each).
- `X_cal`: healthy file 5 (`237,600` raw rows).
- `X_hold`: healthy file 6 (`259,200` raw rows).
- `X_te`: test files 1--4 (`361,200` raw / `359,924` aligned rows after dropping 319 warmup steps per file; `347,894` healthy, `12,030` anomalous, 58 attacks pooled).

## 3. Exact Synthetic Slow-Ramp Probe (Figure 3)

Implemented in `scripts/run_neural_btsp_theory_and_displacement_probe.py::run_theory_validation`:
- Dimensions & horizon: $K = 4$, $d_{\text{ca3}} = 8$, $T = 160$, $W_{\max} = 2.5$, ramping channel fraction $\chi = 1.0$.
- Constant peer features: $\phi_{t,k,0} = 0.5$ and $\phi_{t,k,d>0} = 0$, giving $\|\bar{\boldsymbol{\phi}}_k\|_1 = 0.5$ and capacity ceiling $C_k = W_{\max}(1 + 0.5) = 3.75$.
- Fixed biophysical constants: $\lambda_d = 0.90$, $\lambda_p = 0.92$, $\lambda_e = 0.80$, $\theta_{\text{plat}} = 0.40$, $\rho = 0.002$, and midpoint gate $g_{\text{mid}} = \frac{1}{2}(\sigma(-4\theta_{\text{plat}}) + 0.5)$.
- Sweep grid: 8 plasticity rates $\eta \in \{0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20, 0.25\}$ $\times$ 16 log-spaced compressed residual slopes $\dot{\mu} \in [10^{-4}, 5 \times 10^{-2}]$ (`128` configurations).
- Empirical boundary extraction: 28-step bisection on $\dot{\mu} \in [10^{-5}, 0.2]$ locating the exact crossing where $\max_{0 \le t < T}\sqrt{\frac{1}{K}\|\mathbf{V}_d(t)\|_2^2 + 10^{-6}} \ge \theta_{\text{plat}}$.
- Verified output: boundary Pearson $r = 0.974$, regime classification agreement $= 95.3\%$.

## 4. Single-Population Controls & pAUC Integration Verification

- **Single-population bounds** (`src/models/btsp_audit_controls.py::CASinglePopPlasticBTSP` and `src/models/tnnls_revision_controls.py::SinglePopPlasticBTSP`): Both controls initialize the complete mutable readout unclipped at $(\mathbf{W}_{\text{base}}, \mathbf{b}_{\text{base}})$, apply forgetting decay toward zero, and bound the complete mutable readout inside $[-W_{\text{bound}}, +W_{\text{bound}}]$ via Eq. (3), with $W_{\text{bound}} = \max(W_{\max}, c \max(|\mathbf{W}_{\text{base}}|, |\mathbf{b}_{\text{base}}|))$ ($c = 1.5$ for CA Single-Pop., $c = 1.05$ for V1 True Single-Pop.; verified $W_{\text{bound}} = 2.5$ across all evaluated Pooled-35, GHL-14, and switching runs).
- **Exact pAUC integration parity** (`scripts/tnnls_revision/r9_revision/metrics_r9.py::exact_pauc_er`): Unmodified numerically since commit `81b3c23` (predating all NeuralBTSP evaluations). Vertical zero-width segments at duplicate FPRs are preserved without collapsing prior segments (yielding `0.800` rather than `0.900` on the duplicate-FPR test path), verified by `tests/experiments/test_pauc_integration.py`.
- **Alarm episode precision** (`src/models/btsp_audit_controls.py::alarm_episode_stats`): Returns `NaN` when zero alarm episodes fire (`TP_ep + FP_ep == 0`), excluded from stream-seed means.

## 5. Key Verification & Reproduction Commands

```bash
# 1. Run all 25 unit tests (NeuralBTSP, CA clipped delta, HAI 22.04 split/eval, duplicate-FPR exact pAUC & Early-64)
python -m pytest tests/experiments/test_pauc_integration.py tests/models/test_ca_clipped_delta.py tests/models/test_neural_btsp.py tests/experiments/test_btsp_hai2204.py -v

# 2. Recompute slow-ramp phase boundary (Fig. 3) and regenerate results figures
python scripts/run_neural_btsp_theory_and_displacement_probe.py
python scripts/generate_neural_btsp_results_figures.py

# 3. Recompute 50-shift model-specific circular-shift nulls & dispersion (Pooled-35, HAI 22.04, Archive-118/TE-131 NLMS)
python scripts/run_btsp_r4_null_dispersion.py

# 4. Run Pooled-35 peer-only off-diagonal mask ablation (NeuralBTSP and CA-NeuralBTSP)
python scripts/run_btsp_peer_mask_ablation.py

# 5. Compile NeuralBTSP.tex and run full IEEE TNNLS quality gates (<=13 pages, 0 Overfull hbox, 0 AI/readability warnings, 0 undefined acronyms)
python scripts/build_and_verify_manuscript.py --paper-dir "paper/BTSP Inspired NN" --enforce-page-limit
python .agents/skills/beautiful-research-tables/scripts/audit_latex_tables.py "paper/BTSP Inspired NN"
```
