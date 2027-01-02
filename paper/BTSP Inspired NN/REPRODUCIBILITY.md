# Reproducibility Guide: NeuralBTSP and CA-NeuralBTSP

This guide documents exact data-split index ranges, versioned mTSBench-348 manifest reconciliation, upstream NASA preprocessing and class alignment, algebraic notes for Eqs. (6)--(7), synthetic probe and multi-regime switching specifications, all ablation/rate-cap/single-population configurations, pAUC/Early-64 integration audits, statistical Holm families, saved trajectory status, and CLI commands to reproduce all tables, figures, and unit tests in `paper/BTSP Inspired NN/NeuralBTSP.tex`.

## 1. Environment & 16-Item Reproducibility Checklist Index

- Python 3.10, PyTorch 2.10 (CUDA 13.0), Numba 0.64, NumPy, SciPy, Pandas, Pytest.
- Hardware reference: NVIDIA RTX 5090 (31.8 GB VRAM), Intel Core i9-14900KF (127.8 GB RAM).

| # | Reproducibility Component | Primary Artifact / Code | Section |
| :-: | :--- | :--- | :---: |
| 1 | Versioned mTSBench-348 manifest (`282 + 66 = 348`) | `reports/btsp_mtsbench_348_manifest.csv` | Sec. 2 |
| 2 | Upstream NASA preprocessing & two-stage variance-floor audit | `reports/btsp_upstream_nasa_and_manifest_audit.json`, `reports/btsp_pass3_audit_checks.json` | Sec. 2 |
| 3 | Exact chronological five-block split indices | `scripts/tnnls_revision/run_r4_audit_experiments.py::_split_nominal_5block_post` | Sec. 3 |
| 4 | Pre-specified HAI 22.04 protocol & post-fix rerun | `reports/btsp_hai2204_frozen_config.json`, `reports/btsp_t3_hai2204_seeded.csv` | Sec. 3, 9 |
| 5 | Full Eq. (7) derivation & $(1-\gamma^*)\kappa \ll \rho$ sensitivity | `reports/btsp_r5_audit_fixes.json`, `reports/btsp_pass4_audit_checks.json` | Sec. 4 |
| 6 | Synthetic slow-ramp (plotted here only), archived Residual Split (formerly Table V(a)), & 8-ch switching (Fig. 3) generators | `scripts/run_neural_btsp_theory_and_displacement_probe.py`, `scripts/run_tnnls_r2_scale_and_regime.py` | Sec. 5 |
| 7 | All ablation configs, rate-cap audit, & single-pop bounds | `src/models/`, `scripts/run_tnnls_r2_ca_isolation.py`, `reports/btsp_pass4_audit_checks.json` | Sec. 4, 6 |
| 8 | Complete 60-row 3-way spacecraft scoring table (`joint`/`raw_l2`/`ch0_only`) | `reports/btsp_postfix_table6_smap_msl_3rules.csv`, `reports/btsp_pass2_raw_norm_audit.csv`, `reports/btsp_postfix_sync_summary.json` | Sec. 6 |
| 9 | Statistical test families & Holm-adjusted $p$-values | `reports/btsp_postfix_sync_summary.json`, `reports/tnnls_r2_scale_audit.json`, `reports/tnnls_rev_pooled35_summary.json` | Sec. 6 |
| 10 | Automated pAUC, clipped-delta, NeuralBTSP, HAI, & audit-fix unit tests (30/30) | `tests/experiments/test_pauc_integration.py` (+ 4 model/HAI/audit test files) | Sec. 8 |
| 11 | Saved score trajectories status & deterministic regeneration | `reports/tnnls_r2_multiregime.json`, `reports/btsp_r3_fig4_trajectories.json`, `reports/tnnls_rev_aba_trajectories.csv` | Sec. 6 |
| 12 | End-to-end reproduction & manuscript verification CLI commands | `scripts/run_*.py`, `scripts/build_and_verify_manuscript.py` | Sec. 8 |
| 13 | Complete Experiment Provenance Manifest (Tables I--VI, Figs. 1--4), Bug-Fix Taxonomy & UnboundedLMS Distribution | `reports/btsp_experiment_provenance_manifest.json`, `reports/btsp_postfix_sync_summary.json`, `reports/btsp_postfix_fig_and_unbounded.json` | Sec. 9--10 |
| 14 | Supporting Follow-Up Audits: Variance-Damped Cauchy Score, `DiagWeighted_L2` Middle Ablation, Matched HAI 22.04 Controls, 249-Stream Scale, & `BinPCA` | `reports/diag_l2_control_{p35,hai}.json`, `reports/cauchynll_scale_{main118,te131}.json`, `reports/ablation_binary_compress_{smap_msl,hai,cicids}.json` | Sec. 11 |
| 15 | Real Recurring-Regime 23-Episode Roster, Active Parameter Breakdown, `w/o asinh` & `w/o Eligibility Traces` Retraining Provenance, & SMAP/MSL Floor Sensitivity | `scripts/tnnls_r10_review/eval_{real_recurring_regimes,missing_ablations}.py`, `reports/tnnls_r10_{real_recurring_regimes,missing_ablations}.{csv,json}` | Sec. 12 |
| 16 | Per-Dataset Real Recurring-Regime Dispersion (Track 1 & Track 2), Learned Slow-Error Gate Diagnostics, & Controlled Transition-Fault Visibility Audit (Track S & Track R) | `scripts/eval_transition_fault_visibility.py`, `reports/transition_fault_visibility.csv`, `reports/tnnls_r10_real_recurring_regimes.csv`, `reports/tnnls_r10_missing_ablations.json` | Sec. 12.3, 12.5, 13 |

## 2. Versioned mTSBench-348 Manifest, Upstream Preprocessing & Class Alignment

### mTSBench-348 Snapshot Manifest (`reports/btsp_mtsbench_348_manifest.csv`)
- **Pinned HuggingFace snapshot:** `PLAN-Lab/mTSBench`, commit `9ea52adfa86373576f446a7f3f26395e506f1b8b` (verified across all 724 cached metadata records).
- **348 vs. 344 reconciliation:** The hosted snapshot holds **348 paired `(train, test)` series** across 19 datasets (plus one unpaired train-only file `SMAP_P-7_train.csv` and 19 duplicate `*_val.csv` files), four more than the 344 reported in Zhou et al. (TMLR 2026).
- **Exact `282 + 66 = 348` partition:**
  - `282` evaluated: `Dev-19` (19) + `Main-118` (118, containing `Pooled-35` and its subset `Active-11`) + `Tuning-Excluded-131` (131) + `GHL-14` (14).
  - `66` excluded: `30` synthetic `GutenTAG`, `32` short streams with `n_train < 1,600` (`13` Exathlon, `8` MSL, `4` Daphnet, `4` SMAP, `2` room-occupancy, `1` CalIt2; max excluded `n_train = 1,587` vs. min included `1,920`), and `4` dev streams removed from Main-118 (`Daphnet:S09R01E2`, `MSL:P-10`, `OPPORTUNITY:S1-ADL3`, `SMAP:T-2`).
- **Warmup fault-loss handling (`Daphnet:S09R01E4`):** `Daphnet:S09R01E4` loses its sole fault `[41, 309)` to the `W = 320` warmup. In Main-118 (Table II), `pAUC@5%`, `pAUC@1%`, `Early-64`, and `Event Rec.` are `NaN` on this stream and average over `n = 117` streams (`14/15` Daphnet streams in `Mac.@5%`), whereas `Test FPR`, `Hold FPR`, and `Point F1` (recorded as `0.0` with zero true positives) average over all `n = 118` streams.

### Upstream NASA Telemanom Preprocessing, Two-Stage Standardization Cancellation & Point-FPR Breakdown (`reports/btsp_upstream_nasa_and_manifest_audit.json`, `reports/btsp_pass2_audit_checks.json`, `reports/btsp_pass3_audit_checks.json`)
- **Upstream `[-1, 1]` min-max scaling:** Across the 53 Main-118 SMAP+MSL streams, **46/53** (`40/40` SMAP, `6/13` MSL; `34/36` point, `10/15` contextual, `2/2` mixed) retain exact `min(test_ch0) = -1.0` and `max(test_ch0) = +1.0` (`48/53` hit `-1.0`), whereas binary commands `1..K-1` remain `{0, 1}`.
- **Two-stage standardization blocks, algebraic cancellation law & variance-floor map:**
  - *mTSBench Stage 1* (`scripts/run_laminar_paired_benchmarks.py:71,76`, `_standardize_arrays`, called by `_split_nominal_5block_post` in `scripts/tnnls_revision/run_r4_audit_experiments.py:207,214-215`): fits float64 moments on `tr_raw = train[0 : n_fit]` with divisor `a_1 = 1.0 if sd_1 < 1e-8 else max(sd_1, 0.01)`. Static baselines (`TimesNet`, `TranAD`, `AnomalyTransformer`, `CATCH`, `DCdetector`, `NCAD`, `PCA-LinPred-LN`) consume these intermediate Stage-1 arrays directly (retaining the `0.01` floor on all 5 low-variance non-constant point streams, capping `max|x_te^(1)| ~ 200`, and `1.0` on the 10 constant point streams, giving `max|x_te^(1)| = 2.0`).
  - *Stage 2 online standardization* (`src/models/neural_btsp.py:335,342,364`, `_fit_standardizer` on `_training_tail(tr_w)`; reused in `src/models/ca_neural_btsp.py:333` and `src/models/online_adaptive_baselines.py:26`): shared identically by `TwoPopNeuralBTSPModel`, `CellAutonomousNeuralBTSPModel` (`CA_NeuralBTSP_V2`), `NeuralDeltaFWP` (`Delta-Rule Control`), `BoundedDeltaFWP`, `OnlineLOO_NLMS`, `OnlineLOO_RLS`, and `OnlinePAST_PCA`. Fits float32 moments with divisor `a_2 = max(sd_2, 1e-4)` on `_training_tail(tr_w) = tr_w[:, -16:, :].reshape(-1, K)`, which tiles `tr_s[304 : 304 + 16*N_w]` **contiguously at stride 1** (dropping only opening 304 warmup steps and `< 16` trailing remainder steps).
  - *Exact effective two-stage divisor law:* `a_1 * a_2 = max(sd_tail_raw, 1e-4 * a_1)`.
  - *53 SMAP+MSL channel-0 partition (`0/15` contextual, min `sd_fit = 0.1436`; `0/2` mixed, min `sd_fit = 0.1737`; `21/36` point unaffected, min `sd_fit = 0.0156`):*
    1. **10 constant-in-train point streams (`sd_fit == 0`):** `MSL:T-5`, `SMAP:B-1, D-2, D-7, D-8, D-9, G-2, G-3, P-4, R-1`. Stage 1 divides by `a_1 = 1.0`, then Stage 2 hits `a_2 = 1e-4` -> effective divisor `1e-4`, amplifying online test deviations `10^4x` (`max|x_te^(2)| = 19,990--20,000`, `asinh ~ 10.60`), matching single-stage `1e-4`-floored standardization on the training tail (`max_abs_diff <= 1.82e-3`, post-`asinh <= 9.13e-8`).
    2. **5 low-variance non-constant point streams (`1e-8 <= sd_fit < 0.01`):** `MSL:P-14` (`sd_fit = 8.19e-5`, `sd_tail_raw = 8.39e-5`, `a_2 = 8.39e-3`), `SMAP:D-5` (`2.35e-4`, `2.42e-4`, `2.42e-2`), `SMAP:E-6` (`3.34e-3`, `3.50e-3`, `0.350`), `SMAP:D-4` (`4.01e-3`, `3.97e-3`, `0.397`), `SMAP:G-4` (`8.80e-3`, `8.73e-3`, `0.873`). Stage 1 applies `a_1 = 0.01` (retained by static baselines), while **Stage 2 algebraically cancels Stage 1's `0.01` floor on all 5 streams** (`a_1 * a_2 == sd_tail_raw`, max rel err `3.22e-6`; post-`asinh max_abs_diff <= 3.34e-6` vs. unfloored single-stage). On the 4 SMAP streams (`sd_tail_raw >= 1e-4`), this matches single-stage `1e-4`-floored inputs (`<= 3.34e-6` post-`asinh`); on `MSL:P-14` (`sd_tail_raw = 8.39e-5 < 1e-4`), the effective two-stage floor drops to `1e-4 * 0.01 = 1e-6`, dividing by unfloored `8.39e-5` instead of `1e-4` (`max_abs_diff = 3.84e3` pre-`asinh` / `0.176` post-`asinh`).
  - *HAI 22.04 Stage 1* (`scripts/run_btsp_hai2204_eval.py:86-90`, `standardizer_sd_floor=1e-6`): `sd = np.where(sd_raw < 1e-6, 1.0, sd_raw)` (**no `0.01` floor**), followed by Stage-2 `1e-4`. Of `K=86` channels, `18` are `< 1e-6` (trigger Stage-2 `1e-4`), `0` in `[1e-6, 1e-4)`, and `3` in `[1e-4, 0.01)` (`idx 44: 0.00482, idx 75: 0.00209, idx 79: 0.00164`, scaled to unit variance `1.0`).
- **Point-anomaly FPR breakdown (`n = 36` pure-point streams, CA-NeuralBTSP vs. Delta-Rule Control, `reports/btsp_pass3_audit_checks.json`):**

| Point Stratum | $n$ | Joint CA FPR (%) (Med) | Joint DR FPR (%) (Med) | `raw_l2` CA FPR (%) | `raw_l2` DR FPR (%) | `ch0_only` CA FPR (%) (Med) | `ch0_only` DR FPR (%) (Med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All pure-point streams | 36 | 6.84 (0.47) | 0.68 (0.56) | 7.17 | 1.54 | 9.20 (0.56) | 4.66 (0.42) |
| 3 short-cal SMAP outliers (`R-1`, `D-5`, `B-1`) | 3 | 75.75 (87.78) | 1.49 (1.40) | 71.42 | 10.69 | 79.22 (99.17) | 46.27 (38.44) |
| Remaining non-outlier point streams | 33 | 0.58 (0.43) | 0.61 (0.53) | 1.33 | 0.71 | 2.83 (0.31) | 0.88 (0.38) |
| 10 constant-ch0 (Stage-2 `1e-4` floored) | 10 | 14.53 (0.68) | 0.98 (0.62) | 14.65 | 3.88 | 14.99 (1.30) | 15.24 (1.75) |
| 5 low-var non-const (Stage-1 `0.01` canceled) | 5 | 18.05 (0.67) | 0.78 (0.71) | 20.07 | 0.95 | 25.15 (1.10) | 0.31 (0.36) |
| All 15 Stage-1 safeguarded point streams | 15 | 15.70 (0.67) | 0.91 (0.65) | 16.46 | 2.91 | 18.38 (1.29) | 10.26 (0.99) |
| 12 non-outlier safeguarded point streams | 12 | 0.69 (0.56) | 0.77 (0.61) | 2.71 | 0.96 | 3.17 (1.08) | 1.26 (0.91) |
| 21 completely unaffected point streams | 21 | 0.52 (0.25) | 0.51 (0.23) | 0.54 | 0.57 | 2.64 (0.13) | 0.66 (0.15) |

  Under joint scoring (`p_raw = 0.695` across all 36; `p_raw = 0.569` across remaining 33), the entire mean FPR excess stems from the three short-calibration SMAP capacity-saturating outliers (`SMAP:R-1` `n_cal=343`, `SMAP:D-5` `n_cal=288`, `SMAP:B-1` `n_cal=266`: CA `100.00%, 87.78%, 39.48%` at `max|W|=2.43--2.50` vs. Delta-Rule `1.40%, 1.35%, 1.70%` at `max|W|=2.83--10.00`). Under target-aware `ch0_only` (`p_raw = 0.581` across all 36), both saturate on `R-1` (`100.00%` vs. `100.00%`) and `B-1` (`38.49%` vs. `38.44%`), while CA remains higher on `D-5` (`99.17%` vs. `0.36%`) plus two capacity-limited MSL streams (`MSL:P-15` `44.33%` vs. `0.91%`; `MSL:P-14` `25.48%` vs. `0.38%`).
- **Event-to-stream class assignment:** Using NASA's official `labeled_anomalies.csv` event classes, streams whose events are exclusively `point` form the `36` pure-point cohort (`29` SMAP, `7` MSL), streams whose events are exclusively `contextual` form the `15` pure-contextual cohort (`9` SMAP, `6` MSL), and two streams containing both classes (`SMAP:G-7`, `SMAP:T-1`) form the mixed cohort. The 319-step warmup removes zero streams and alters zero stream classes.

## 3. Exact Chronological Five-Block Raw and Scored Index Ranges

### mTSBench (`scripts/tnnls_revision/run_r4_audit_experiments.py::_split_nominal_5block_post`)
Given healthy training series `train` of length $N$ and test series `test` of length $N_{\text{te}}$, window length $W = 320$, gap $S = 64$, and validation holdout fraction `0.35`:
- `n_val = int(0.35 * N)` and `n_tr = N - n_val` (`ceil(0.65 * N)`)
- `offset_va = max(416, int(0.22 * N))` and `n_fit = n_tr - offset_va`
- **Stage-1 standardized arrays (`_standardize_arrays` fit strictly on `train[:n_fit]`):**
  - `tr_s` from `train[:n_fit]`: stride-16 windows `tr_w` ending at `16*i + 319`.
  - `post_s` from `train[n_fit:]`: stride-1 windows `post_w` ending at `n_fit + i + 319`.
  - `va_s` from `train[-n_val:]` (starting at `n_tr`): stride-1 windows `va_w` ending at `n_tr + i + 319`.
  - `te_s` from `test[:N_te]`: stride-1 windows `te_w` ending at `i + 319`, aligned to labels `y[319:]`.
- **Internal 64-step target-disjoint splits:**
  - Inside `post_w`: `avail = offset_va - 2 * 64`, `n_sel_w = max(96, int(0.38 * avail))`, Phase-1 early-stopping monitor `val_mon_w = post_w[:n_sel_w:sel_step]` (`sel_step = max(1, min(8, n_sel_w // 32))`), `X_sel = post_w[max(0, n_sel_w - 2048) : n_sel_w]`, and `X_q = post_w[q_start : q_end]` with `q_end = offset_va - 64` and `q_start = max(n_sel_w + 64, q_end - 2048)`. Thus `X_q`'s final window ends at raw index `n_fit + (offset_va - 65) + 319 = n_tr + 254`, leaving an exact **64-step target gap** before `X_cal`'s first window target at `n_tr + 319`.
  - Inside `va_w` (`L_v = len(va_w)` windows): `X_cal = va_w[0 : L_v // 2]` and `X_hold = va_w[L_v // 2 + 64 : L_v]` (dropping 64 opening holdout targets).
  - **Context disclosure:** For 320-step windowed baselines, windows immediately following the 64-step internal gaps inside `post_w` (`X_sel`/`X_q`/`X_cal`) and `va_w` (`X_cal`/`X_hold`) share historical lookback context while keeping all target timestamps disjoint. Online models read only each window's final timestamp (`[:, -1, :]`) with zero-reset state per block, sharing zero raw observations across all five blocks.

### HAI 22.04 (`scripts/run_btsp_hai2204_eval.py::build_hai_5block_split`)
Frozen configuration: `reports/btsp_hai2204_frozen_config.json` (`F = 0`, `p1_epochs = 30`, `p2_epochs = 45`, seeds `{42, 123, 456}`).
- `X_tr`: healthy files 1--3 (`421,201` rows; 18 constant sensors zeroed via training mean; std `< 1e-6` mapped to denominator `1.0`).
- `X_sel` / `X_q`: healthy file 4 split across a 64-step gap (capped at 2,048 trailing windows each).
- `X_cal`: healthy file 5 (`237,600` raw rows).
- `X_hold`: healthy file 6 (`259,200` raw rows).
- `X_te`: test files 1--4 (`361,200` raw / `359,924` aligned rows after dropping 319 warmup steps per file; `347,894` healthy, `12,030` anomalous, 58 attacks pooled).

## 4. Algebraic Notes for Eq. (6), Eq. (7), and Quadratic Score Decomposition

### Eq. (6) Centered Anomaly-Score Lower Bound
Since fast weights and biases remain in $[-W_{\max}, +W_{\max}]$ and $\|\boldsymbol{\phi}_{t,k}\|_1 < d_{\mathrm{ca3}} = 24$, $|\Delta y_{t,k}^{\mathrm{pl}}| \le C_{t,k} = W_{\max}(1 + \|\boldsymbol{\phi}_{t,k}\|_1) \le 62.5$. Using $d_{t,k}^{\mathrm{eff}} = d_{t,k}^{\mathrm{st}} - \gamma_{t,k}\Delta y_{t,k}^{\mathrm{pl}}$ and the reverse triangle inequality:
$$|d_{t,k}^{\mathrm{eff}} - \mu_{d,k}| \ge |d_{t,k}^{\mathrm{eff}}| - |\mu_{d,k}| \ge |d_{t,k}^{\mathrm{st}}| - \gamma_{t,k} C_{t,k} - |\mu_{d,k}|,$$
so $|d_{t,k}^{\mathrm{eff}} - \mu_{d,k}| \ge L_{t,k} = \max(0, |d_{t,k}^{\mathrm{st}}| - \gamma_{t,k} C_{t,k} - |\mu_{d,k}|)$ and
$$s_t = \|(\mathbf{d}_t^{\mathrm{eff}} - \boldsymbol{\mu}_d)\mathbf{W}_d\|_2 \ge \sigma_{\min}(\mathbf{W}_d)\|\mathbf{d}_t^{\mathrm{eff}} - \boldsymbol{\mu}_d\|_2 \ge \sigma_{\min}(\mathbf{W}_d)\sqrt{\sum_{k=1}^{K} L_{t,k}^2}.$$
A strictly positive lower bound requires both $\sigma_{\min}(\mathbf{W}_d) > 0$ and at least one $L_{t,k} > 0$; when $F = 0$ mutes a zero-variance direction, $\sigma_{\min}(\mathbf{W}_d) = 0$ and the bound is vacuous.

### Exact Parameter Constraints, Learning-Rate Cap Audit, CA $\sigma_{\mathrm{nom},k}$ Floor, Ablation Configs, & Mutable State (`reports/btsp_pass3_audit_checks.json`, `reports/btsp_pass4_audit_checks.json`)
- **Learned parameter constraints & learning-rate parameterization across all models (post-`f8fce07` corrected implementation):**
  - **Sigmoid-capped rate $\eta = 0.95\,\sigma(\alpha_\eta) \in (0, 0.95)$ (strictly positive; `0.0%` dead-ReLU stalls across all post-fix suites):**
    - *`NeuralBTSP`* (`TwoPopNeuralBTSPModel`, `src/models/neural_btsp.py`), *`AblationNeuralBTSPModel` / `LinearLOONeuralBTSPModel`* (`src/models/neural_btsp_ablations.py`), and *`SinglePopPlasticBTSP`* (`True Single-Pop.`, `src/models/tnnls_revision_controls.py`): EMA decays $\lambda_{d,k}, \lambda_p, \lambda_{e,j} \in (0, 1)$ (plus univariate $\lambda_{\mathrm{uni}} \in (0, 1)^2$ at $K = 1$); threshold $\theta_{\mathrm{plat}} = \operatorname{softplus}(\alpha_\theta) > 0$; forgetting leak $\rho = 0.02\,\sigma(\alpha_\rho) \in (0, 0.02)$; global sigmoid rate $\eta = 0.95\,\sigma(\alpha_\eta) \in (0, 0.95)$ initialized at $\alpha_\eta = -2.3865$ ($\eta_0 \approx 0.08$) with a separate AdamW optimizer parameter group `lr = 0.1` (`lr = 0.02` on all other Phase-2 parameters, `weight_decay = 0.01`). Replaces the historical ReLU rate (`F.relu(raw_eta)`), eliminating dead-ReLU stalls (`0/354` Main-118, `0/393` TE-131, `0/105` Pooled-35, `0/9` HAI 22.04 vs. historical `114/354 [32.2%]` Main-118, `149/393 [37.9%]` TE-131, `1/105 [0.95%]` Pooled-35, `0/3` HAI 22.04; historical `VARIANT_H` ReLU also hit `3/105 > 0.95` on Pooled-35 and `130/393 > 0.95` on TE-131).
    - *`CA-NeuralBTSP`* (`CellAutonomousNeuralBTSPModel`, `src/models/ca_neural_btsp.py`): per-sensor `(K,)` sigmoid rate $\eta_k \in (0, 0.95)$; sigmoid EMA decays in $(0, 1)$; forgetting leak $\rho = 0.02\,\sigma(\alpha_\rho) \in (0, 0.02)$; per-sensor threshold $\theta_k = \operatorname{softplus}(\alpha_{\theta,k})\,\sigma_{\mathrm{nom},k}$ with **floored validation static RMS** $\sigma_{\mathrm{nom},k} = \sqrt{\operatorname{mean}_{t \ge w_s}((y_{t,k} - \hat{y}_{t,k}^{\mathrm{base}})^2) + 10^{-4}} \ge 0.01$ on $\mathcal{X}_{\mathrm{sel}}$ (cannot reach zero even on constant sensors; verified on real `SMAP:B-1` seed 42 where raw `X_sel` ch0 RMS $7.87 \times 10^{-5}$ floors to $\sigma_{\mathrm{nom},0} = 0.0100003$ and $\theta_0 = 0.004712$, and across all channels $\min \sigma_{\mathrm{nom},k} = 0.0100003$, $\min \theta_k = 0.001607$). The CA plateau gate evaluates $\sigma\bigl(4(\sqrt{V_{d,k}(t)^2 + 10^{-6}} - \theta_k)\bigr)$ at slope 4.
    - *`CA Single-Pop.`* (`CASinglePopPlasticBTSP`, `src/models/btsp_audit_controls.py`): per-sensor `(K,)` sigmoid rate (`max_channel_eta = 0.5109` on Pooled-35).
    - *`H_sig`* (`VARIANT_H_SIGETA`, `scripts/run_btsp_ca_controls.py` + `scripts/run_tnnls_r2_ca_isolation.py`, identical to corrected `NeuralBTSP + Revised Phase-2 + Per-Channel Competition`), *`H_sig-Clip`* (`scripts/run_btsp_r2_audit_addons.py` + `src/models/ca_clipped_delta.py`), *`Delta-Rule Control`* (`NeuralDeltaFWP`, `src/models/online_adaptive_baselines.py`), and *`Bounded Delta-Rule Control`* (`BoundedDeltaFWP`, `src/models/tnnls_revision_controls.py`): scalar sigmoid rate $\eta \in (0, 0.95)$ and leak $\rho = 0.02\,\sigma(\alpha_\rho) \in (0, 0.02)$.
- **Warmup convention audit (`reports/btsp_experiment_provenance_manifest.json`):**
  - *Five-step online initialization (`t > 4` 0-indexed = `t > 5` 1-indexed in Algorithm 1):* **Never changed in `f8fce07`** (`git log -S "t > 4"` traces to initial commit `6f09131`). Applies identically across EVERY BTSP model, ablation, clipped-delta variant, single-population control, 8-arm isolation run, calibration/scoring pass (`X_sel`, `X_q`, `X_cal`, `X_hold`, `X_te`), slow-ramp probe (`_btsp_rollout_disp_numba`), and multi-regime switching run: $(\mathbf{V}_d, \mathbf{e}_t)$ update from step 1 (`t=0`), while $(g_{\mathrm{plat}}, \mathbf{q}_t, \mathbf{W}_{\mathrm{btsp}}, \mathbf{b}_{\mathrm{btsp}})$ first update at step 6 (`t=5`). Earlier prose said "after four steps" by reading 0-indexed `t > 4` literally; Algorithm 1 (`t > 5`) aligns 1-indexed notation with unchanged code. Non-gated controls (`NeuralDeltaFWP`, `BoundedDeltaFWP`, NLMS, RLS, PAST-PCA) have no slow-error gate and update from step 1 (`t=0`).
  - *Distinct Phase-2 loss warmups (`w_0`) and whitener warmup:* Phase-2 BPTT excludes the opening `w_0 = min(8, L_ep // 4)` steps of each episode in `NeuralBTSP`, drop-one ablations, `LinearLOO`, and `TrueSinglePop` (`stride=4, L_ep<=128`), and `w_0 = min(12, L_ep // 4)` steps in `CA-NeuralBTSP`, matched `Delta-Rule` / `Bounded Delta-Rule` controls, `H_sig`, `H_sig-Clip`, and `CA_SinglePop` (`stride=1, L_ep<=192`). Covariance filter fitting `(mu_d, W_d)` and `sigma_{nom,k}` exclude `min(16, len(block) // 4)` opening steps of `X_sel` and `X_q`.
- **8-Arm CA isolation & revised Phase-2 schedule matrix (`scripts/run_tnnls_r2_ca_isolation.py::ARM_CONFIGS`, `scripts/run_btsp_ca_controls.py`, `scripts/run_btsp_r2_audit_addons.py`):**
  - *Original stride-4 Phase-2 schedule* (`V1_Base` Arm A, single-change stride-4 edits Arms B--E: `V1_SigmoidOnly`, `V1_PerChanEtaOnly`, `V1_PerChanThetaOnly`, `V1_PerChanCompOnly`): `stride = 4`, `L_ep <= 128`, `cap_32_eps = False`, `warm = 8`, `lr = 0.02`, `eta_l1 = 0.05`, logit/raw inits `(2.4, 2.6, 1.6, eta=0.08, theta=-0.3, rho=-4.5)` (`93.3k` total Pooled-35 steps). Budget-matched `CA_BudgetMatched_s4` (Arm `G_s4`) applies CA controls under `stride = 4`, `L_ep <= 128`, `warm = 8`, `lr = 0.03`, `eta_l1 = 0.01`, inits `(0.4, 0.0, 0.0, -1.2, -0.5, -4.5)`.
  - *Revised Phase-2 schedule* (`V1_RevisedP2Only` Arm F, `VARIANT_H`, `H_sig` / `VARIANT_H_SIGETA`, `H_sig-Clip`, `CA_ClippedDelta`, `CA_Full` Arm G): changes stride `4 -> 1`, episode length `128 -> 192` (`cap_32_eps = True`, `warm = 12`), AdamW `lr = 0.03`, `eta_l1 = 0.01`, initializations `(0.4, 0.0, 0.0, eta_init=0.22 [raw -1.2 sigmoid], theta=-0.5, rho=-4.5)`, totaling `428.9k` steps (`4.6x` stride-4 steps).
- **Phase-2 initial values (decoded from the logit/raw inits above):**
  - *`NeuralBTSP`*: $\lambda_d = 0.917$, $\lambda_e = 0.832$, $\lambda_p = 0.931$, $\eta = 0.08$, $\theta_{\mathrm{plat}} = 0.554$, $\rho = 0.00022$.
  - *`CA-NeuralBTSP`*: $\lambda_d = 0.599$, $\lambda_e = 0.500$, $\lambda_p = 0.500$, $\eta_k = 0.220$, $\theta_k = 0.474\,\sigma_{\mathrm{nom},k}$, $\rho = 0.00022$.
  - *Warm-up:* the gate, `q`, and fast weights start updating at zero-based index `t > 4`, so the first five readings of each block are skipped.
- **Mutable adaptation state (`51` scalars per sensor for $K \ge 2$):** `24` fast weights $\mathbf{w}_{\mathrm{btsp},k}$ + `1` fast bias $b_{\mathrm{btsp},k}$ + `24` eligibility traces $\mathbf{e}_k$ + `1` persistent error $V_{d,k}$ + `1` gated error $q_k$ (`+2` univariate EMA traces when $K = 1$), totaling `28.69 KiB` at $K = 72$ and `34.27 KiB` at $K = 86$ in `float64` (excluding frozen network parameters, covariance filter $(\boldsymbol{\mu}_d, \mathbf{W}_d)$, and univariate buffers). Exact parameter counts (programmatically verified against PyTorch `numel()` across $K \in \{1, 2, 25, 38, 86\}$): $K^2 + 42K + 3{,}348$ (`NeuralBTSP`: **`14,356`** at $K = 86$), $K^2 + 44K + 3{,}346$ (`CA-NeuralBTSP`: **`14,526`** at $K = 86$, exact difference $2(K-1) = 170$), and `3,441` for both at $K = 1$.

### Eq. (7) Complete Step-by-Step Algebraic Derivation (Reduced Linear Recursion, Schur Stability, $\dot{\mu}_{\mathrm{crit,lin}}$, $\dot{\mu}_{\mathrm{cap}}$, and Partial $\gamma^*$)
1. **Linearization from Eqs. (1)--(3):** Assume: (i) small update drives ($|\Delta_{t,k,j}| \ll 1$), so $a_{t,k,j}^{\pm} = \operatorname{ReLU}(\pm\Delta_{t,k,j})/(1 + \operatorname{ReLU}(\pm\Delta_{t,k,j})) \approx \operatorname{ReLU}(\pm\Delta_{t,k,j})$ and $a_{t,k,j}^+ - a_{t,k,j}^- \approx \Delta_{t,k,j}$; (ii) fast-weight magnitudes small relative to saturation cap ($|\bar{w}_{t,k,j}| \ll W_{\max}$), so $W_{\max} \mp \bar{w}_{t,k,j} \approx W_{\max}$, reducing Eq. (3) to $\mathbf{w}_{\mathrm{btsp},k}(t+1) \approx (1-\rho)\mathbf{w}_{\mathrm{btsp},k}(t) + W_{\max}\eta q_{t,k}\mathbf{e}_{t,k}/(1 + \|\mathbf{e}_{t,k}\|_2^2)$ (and similarly for $b_{\mathrm{btsp},k}$); (iii) settled constant eligibility traces $\mathbf{e}_{t,k} \approx \bar{\boldsymbol{\phi}}_k$ whose projected gain $(\|\bar{\boldsymbol{\phi}}_k\|_2^2 + 1)/(1 + \|\bar{\boldsymbol{\phi}}_k\|_2^2) = 1$ yields the scalar correction recursion $c_{t+1} = (1-\rho)c_t + W_{\max}\eta q_t$; (iv) competition strongly favoring the adaptive predictor ($\gamma^* \approx 1$), giving $d_t^{\mathrm{eff}} \approx d_t^{\mathrm{pl}} = r_t - c_t$; (v) equal ramp $r_t = \dot{\mu}t$ across fraction $\chi$ of channels with negligible unaffected channels; and (vi) constant effective gate $g^*$ (evaluated at the midpoint $g_{\mathrm{mid}} = \frac{1}{2}(\sigma(-4\theta_{\mathrm{plat}}) + 0.5)$) with effective gain $\kappa = W_{\max}\eta g^*$:
   $$q_t = \lambda_p q_{t-1} + (1 - \lambda_p) g^*(r_t - c_t), \qquad c_{t+1} = (1 - \rho)c_t + W_{\max}\eta q_t.$$
2. **State matrix & Schur stability:** Substituting $q_t$ into $c_{t+1}$ for state $\mathbf{z}_t = (q_{t-1}, c_t)^\top$ yields the autonomous transition matrix
   $$\mathbf{A} = \begin{pmatrix} \lambda_p & -(1-\lambda_p)g^* \\ W_{\max}\eta\lambda_p & 1 - \rho - (1-\lambda_p)\kappa \end{pmatrix}.$$
   Its trace and determinant are $\mathrm{tr}(\mathbf{A}) = \lambda_p + 1 - \rho - (1-\lambda_p)\kappa$ and $\det(\mathbf{A}) = (1-\rho)\lambda_p \in (0, 1)$. For $P(z) = z^2 - \mathrm{tr}(\mathbf{A})z + \det(\mathbf{A})$, $P(1) = (\rho + \kappa)(1 - \lambda_p) > 0$ and $P(-1) = (2 - \rho)(1 + \lambda_p) - \kappa(1 - \lambda_p)$. By the Jury/Schur criterion for $2 \times 2$ discrete systems ($|\det(\mathbf{A})| < 1$, $P(1) > 0$, $P(-1) > 0$), all eigenvalues lie strictly inside the unit circle iff $\kappa(1 - \lambda_p) < (2 - \rho)(1 + \lambda_p)$.
3. **Asymptotic ramp response & $\dot{\mu}_{\mathrm{crit,lin}}$:** Assuming Schur stability and horizon $T$ long enough for homogeneous transients $\mathbf{A}^t \mathbf{z}_0$ to decay, substitute the particular linear ansatz $c_t = a t + b$ and $q_t = \alpha t + \beta$ for $r_t = \dot{\mu}t$:
   - Matching $t$-coefficients gives $\alpha = g^*(\dot{\mu} - a)$ and $a = (1-\rho)a + W_{\max}\eta\alpha \implies \rho a = \kappa(\dot{\mu} - a) \implies a = \frac{\kappa}{\rho + \kappa}\dot{\mu}$, leaving residual slope $\dot{\mu} - a = \frac{\rho}{\rho + \kappa}\dot{\mu}$ and $\alpha = \frac{\rho g^*}{\rho + \kappa}\dot{\mu}$.
   - Matching constant terms gives $(1-\lambda_p)\beta = -\lambda_p \alpha - (1-\lambda_p)g^* b \implies \beta = -g^* b - \frac{\lambda_p}{1-\lambda_p}\alpha$, and $a + b = (1-\rho)b + W_{\max}\eta\beta \implies (\rho + \kappa)b = -a - W_{\max}\eta\frac{\lambda_p}{1-\lambda_p}\alpha = -\frac{\kappa}{\rho+\kappa}\bigl(1 + \frac{\rho\lambda_p}{1-\lambda_p}\bigr)\dot{\mu}$.
   - Thus the asymptotic plastic residual is $r_t - c_t = \frac{\rho}{\rho+\kappa}\dot{\mu}t + \frac{\kappa}{(\rho+\kappa)^2}\bigl(1 + \frac{\rho\lambda_p}{1-\lambda_p}\bigr)\dot{\mu}$.
   - Passing an affine sequence $u_t = m t + n$ through the $V_d$ EMA filter $V_d(t) = \lambda_d V_d(t-1) + (1-\lambda_d) u_t$ introduces asymptotic lag $-\lambda_d/(1-\lambda_d)$, yielding $V_d(T) \approx m\bigl(T - \frac{\lambda_d}{1-\lambda_d}\bigr) + n = \dot{\mu}\,D(T)$ where
     $$D(T) = \frac{\rho}{\rho + \kappa}\left(T - \frac{\lambda_d}{1 - \lambda_d}\right) + \frac{\kappa}{(\rho + \kappa)^2}\left(1 + \frac{\rho\lambda_p}{1 - \lambda_p}\right).$$
   - Requiring $D(T) > 0$ and solving the RMS gate midpoint condition $\sqrt{\chi}\,|V_d(T)| = \theta_{\mathrm{plat}}$ (omitting the $10^{-6}$ RMS stabilizer in Eq. (2), negligible near $\theta_{\mathrm{plat}} \approx 0.5$ but potentially noticeable for very small CA thresholds) gives $\dot{\mu}_{\mathrm{crit,lin}} = (\theta_{\mathrm{plat}} / \sqrt{\chi}) / D(T)$.
4. **Sufficient capacity-ceiling midpoint condition $\dot{\mu}_{\mathrm{cap}}$:** Under $\gamma^* = 1$, zero-initialized $V_d(0) = 0$, and the steady-feature (or uniform supremum) correction bound $|c_t| \le C_k = \sup_{1 \le t \le T} C_{t,k}$, we have $d_t^{\mathrm{eff}} = r_t - c_t \ge \dot{\mu}t - C_k$ for $1 \le t \le T$. Unrolling the $V_d$ EMA from $V_d(0) = 0$ yields
   $$V_d(T) = (1-\lambda_d)\sum_{t=1}^{T}\lambda_d^{T-t} d_t^{\mathrm{eff}} \ge \dot{\mu}\left(T - \frac{\lambda_d(1-\lambda_d^T)}{1-\lambda_d}\right) - C_k(1 - \lambda_d^T).$$
   Setting the right-hand side equal to $\theta_{\mathrm{plat}}/\sqrt{\chi}$ gives $\dot{\mu}_{\mathrm{cap}}$ as a **sufficient** midpoint-crossing condition: any ramp with $\dot{\mu} \ge \dot{\mu}_{\mathrm{cap}}$ guarantees $\sqrt{\chi}\,V_d(T) \ge \theta_{\mathrm{plat}}$ under the stated assumptions even if the online predictor saturates at full capacity $C_k$.
5. **Partial competition ($\gamma^* < 1$) and stronger asymptotic-slope condition:** Replacing $d_t^{\mathrm{eff}} = (1-\gamma^*)r_t + \gamma^*(r_t - c_t)$ scales the asymptotic effective residual slope by $[\rho + (1-\gamma^*)\kappa]/(\rho+\kappa)$. Consequently, approximating the asymptotic slope by its $\gamma^* = 1$ limit $\rho/(\rho + \kappa)$ requires the **stronger condition** $(1 - \gamma^*)\kappa \ll \rho$ rather than merely $\gamma^* \approx 1$. At $\rho = 0.00022, \kappa = 0.2$ (`reports/btsp_r5_audit_fixes.json`, `reports/btsp_pass4_audit_checks.json`):
   - $\gamma^* = 1.000$: slope factor `0.110%` (`0.001099`, `1.00x`).
   - $\gamma^* = 0.990$: $(1 - \gamma^*)\kappa = 0.002 \gg \rho$, lifting the slope factor to **`1.109%`** (`0.011088`, **`10.09x`** the $\gamma^*=1$ value).
   - $\gamma^* = 0.950$: `5.104%` (`0.051044`, `46.45x`).
   - $\gamma^* = 0.515$: `48.557%` (`0.485566`, `441.91x`, matching 5,000-step linear simulation to `7.0e-13`).

### Quadratic Score Decomposition & Remaining Two Contextual Streams (Section V-E)
With centered residual $\mathbf{u}_t = \mathbf{d}_t^{\mathrm{eff}} - \boldsymbol{\mu}_d = (\mathbf{u}_c, \mathbf{u}_b)$ and $\mathbf{A} = \mathbf{W}_d^2$ (symmetric PSD), $s_t^2 = \mathbf{u}_t^\top \mathbf{A} \mathbf{u}_t = \mathbf{u}_c^\top \mathbf{A}_{cc}\mathbf{u}_c + 2\mathbf{u}_c^\top \mathbf{A}_{cb}\mathbf{u}_b + \mathbf{u}_b^\top \mathbf{A}_{bb}\mathbf{u}_b$, verified to `max err = 1.36e-12` in `reports/btsp_smap_msl_telemetry_target_audit.json`. Completing the 15-stream contextual cohort outside the 4 failures and 9 winners (`reports/btsp_pass2_audit_checks.json`):
- `SMAP:A-4` (null `0.822`, `1` event, `0` unseen commands, `9` active seen commands): CA 3-seed `pAUC@5%` `0.811` joint / `0.979` `ch0_only` (Delta `0.787` / `1.000`, NLMS `0.854` / `0.746`, NB `0.765` / `0.130`); top-5% quadratic shares: `12.2%` tel, `87.8%` cmd, `-0.001%` cross (`|cross| = 0.67%`).
- `SMAP:E-12` (null `0.802`, `2` events, `6` unseen commands `[4, 15, 16, 20, 23, 24]` muted at `F=0`): CA 3-seed `pAUC@5%` `0.784` joint / `0.905` `ch0_only` (`0.932` at `F=1.0`, seed 42; Delta `0.856` / `0.970`, NLMS `0.838` / `0.849`, NB `0.844` / `0.752`); top-5% quadratic shares: `58.6%` tel, `41.5%` cmd, `-0.17%` cross (`|cross| = 1.04%`).

## 5. Synthetic Generators: Slow-Ramp Probe & Multi-Regime Switching (Fig. 3)

### 5.1 Synthetic Slow-Ramp Probe (Eq. (7) Boundary Plot)
**Plot:** [`figures/theory_phase_boundary.pdf`](figures/theory_phase_boundary.pdf). Panel (a) compares the Eq. (7) boundary (solid) with the measured gate-crossing boundary (dashed). Panel (b) shows slow and steep ramps at $\eta = 0.12$ and a frozen run ($\eta = 0$). The paper reports the summary statistics (Section V-D); the plot was replaced there by the real plant traces. It was drawn by `build_fig4_theory_and_ghl` in `scripts/generate_neural_btsp_results_figures.py` at commit `ae5f05f`. The boundary marks the internal gate midpoint, not an alarm.

Implemented in `scripts/run_neural_btsp_theory_and_displacement_probe.py::run_theory_validation`:
- Dimensions & horizon: $K = 4$, $d_{\text{ca3}} = 8$, $T = 160$, $W_{\max} = 2.5$, ramping channel fraction $\chi = 1.0$.
- Constant peer features: $\phi_{t,k,0} = 0.5$ and $\phi_{t,k,d>0} = 0$, giving $\|\bar{\boldsymbol{\phi}}_k\|_1 = 0.5$ and capacity ceiling $C_k = W_{\max}(1 + 0.5) = 3.75$.
- Fixed biophysical constants: $\lambda_d = 0.90$, $\lambda_p = 0.92$, $\lambda_e = 0.80$, $\theta_{\text{plat}} = 0.40$, $\rho = 0.002$, and midpoint gate $g_{\text{mid}} = \frac{1}{2}(\sigma(-4\theta_{\text{plat}}) + 0.5)$.
- Sweep grid: 8 plasticity rates $\eta \in \{0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20, 0.25\}$ $\times$ 16 log-spaced compressed residual slopes $\dot{\mu} \in [10^{-4}, 5 \times 10^{-2}]$ (`128` configurations).
- Empirical boundary extraction: 28-step bisection on $\dot{\mu} \in [10^{-5}, 0.2]$ locating the exact crossing where $\max_{0 \le t < T}\sqrt{\frac{1}{K}\|\mathbf{V}_d(t)\|_2^2 + 10^{-6}} \ge \theta_{\text{plat}}$.
- Verified output: boundary Pearson $r = 0.974$, regime classification agreement $= 95.3\%$.

### 5.2 Multi-Regime Switching Generator (Figure 3)
Implemented in `scripts/run_tnnls_r2_scale_and_regime.py::_gen_regime_series`, `_inject_fault_pair`, and `_build_multiregime_episodes` (10 seeds `s = 0..9`; data RNGs `np.random.default_rng(1000 + s)` for splits/`aba_4000` and `2000 + s` for `abcab_5800`; model seeds `42 + s`):
- **Latent drivers & noise ($K = 8$):** Random phases $p_1, p_2, p_3 \sim \mathcal{U}(0, 2\pi)$ generate $u_1(t) = 1.4\sin(2\pi t/240 + p_1) + 0.4\sin(2\pi t/83 + p_2)$, $u_2(t) = 1.2\cos(2\pi t/190 + p_2) + 0.3\sin(2\pi t/61 + p_3)$, $u_3(t) = 1.1\sin(2\pi t/310 + p_3)$, plus i.i.d.\ Gaussian sensor noise $\mathcal{N}(0, 0.04^2)$ on all 8 channels.
- **Nonlinear coupled channels & regimes (`A`, `B`, `C`):** Channels `0..2` equal `(u1, u2, u3)`; channels `3..7` are nonlinear couplings $c_{3a}u_1^2 + c_{3b}u_2 + o_3$, $\sin(u_1+u_2) + c_4 u_3 + o_4$, $c_{5a}u_1 u_2 + c_{5b}u_3 + o_5$, $\tanh(u_1-u_2) + c_6 u_3 + o_6$, and $c_{7a}(u_1^2+u_2^2) + c_{7b}u_3 + o_7$. Regime `A` uses zero offsets; Regimes `B` and `C` shift both coupling coefficients and opposite-sign channel offsets (`±1.50` to `±1.85`).
- **Training/calibration splits:** `X_tr` = `2,400` steps (`A`), `X_sel` = `1,600` steps (`A` + `[0.95, -0.85, 0.80, -0.75, 0.85]` on ch `3..7`), `X_q` = `1,600` steps (`A` + `[-0.90, 0.80, -0.75, 0.80, -0.85]` on ch `3..7`), `X_cal` = `1,600` steps (`A`).
- **Test sequences & injected faults:** `aba_4000` (`800 A -> 1200 B -> 1000 A -> 1000 A+Faults`, reported here only) and `abcab_5800` (`800 A -> 1000 B -> 1000 C -> 1000 A -> 1000 B -> 1000 B+Faults`, Fig. 3). The final 1,000-step segment injects a moderate fault at `[100:350]` (`ch 3: +1.5, ch 5: -1.3, ch 6: +1.1`) and a sharp fault at `[550:750]` (`ch 0: +3.8, ch 4: -3.2, ch 7: +3.4`), followed by a 250-step post-fault recovery window `[750:1000]`.

### 5.3 Residual Split Diagnostic Audit (Formerly Table V(a), Section V-D.1)
Archived from the manuscript when Table V(a) was promoted to the controlled transition-fault visibility comparison (`scripts/run_neural_btsp_theory_and_displacement_probe.py`, seed 42, single fixed `NeuralBTSP` pass; `reports/nbtsp_theory_probe_{dev19,act11,ghl14}_real.csv`):

| Scored Signal | Dev-19 pAUC@5% | Dev-19 ER | Dev-19 FPR (%) | Active-11 pAUC@5% | Active-11 ER | Active-11 FPR (%) | GHL-14 pAUC@5% | GHL-14 ER | GHL-14 FPR (%) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Blended residual ($\mathbf{d}_t^{\mathrm{eff}}$)** | **0.732** | 0.632 | **2.50** | **0.877** | **0.816** | **1.22** | 0.000 | 0.000 | **0.58** |
| Online correction ($\|\Delta \mathbf{y}_t^{\mathrm{pl}}\|_2$) | 0.175 | 0.191 | 8.81 | 0.299 | 0.624 | 46.60 | **0.391** | **0.421** | 7.90 |
| Weight displacement ($\|\mathbf{W}_{\mathrm{btsp}}\|_F$) | 0.113 | 0.177 | 9.86 | 0.137 | 0.521 | 45.46 | 0.114 | 0.137 | 4.01 |
| Fusion (residual + correction) | 0.671 | **0.660** | 10.83 | 0.626 | **0.816** | 39.82 | 0.351 | 0.264 | 6.41 |

*(Note: Dev-19 $n = 19$, Active-11 $n = 11$, GHL-14 $n = 14$; ER = event recall; FPR = test FPR. Scoring the online correction or weight displacement partially recovers absorbed GHL-14 ramps but elevates Active-11 test FPR from `1.22%` to `46.60%` and `45.46%`; fusion retains `39.82%` FPR.)*

## 6. Single-Population Controls, Bounded Delta + Competition, Statistical Families, Metric Integration, & Saved Trajectories

- **Single-population bounds & initialization audit (`reports/btsp_pass4_audit_checks.json`):** Neither single-population control clips frozen readout weights at initialization; both initialize unclipped at $(\mathbf{W}_{\text{base}}, \mathbf{b}_{\text{base}})$, decay toward zero (not $\mathbf{W}_{\text{base}}$), and cap the complete mutable readout inside $[-W_{\text{bound}}, +W_{\text{bound}}]$ via Eq. (3) using distinct expansion rules:
  - *`True Single-Pop.`* (`SinglePopPlasticBTSP`, `src/models/tnnls_revision_controls.py:479,482`): piecewise `w_bound = 2.5 if init_max <= 2.5 else 1.05 * init_max` (where `init_max = max(|W_base|, |b_base|)`).
  - *`CA Single-Pop.`* (`CASinglePopPlasticBTSP`, `src/models/btsp_audit_controls.py:275,279`): `w_bound = max(2.5, 1.5 * init_max)` (expands above `2.5` if `init_max > 2.5 / 1.5 = 1.6667`).
  - *Empirical verification (100% `w_bound == 2.5`):* Pooled-35 `TrueSinglePop` (`105/105` runs, `w_bound == 2.5`, `max|W| <= 2.4999`), Pooled-35 `CA_SinglePop` (`105/105` runs, `w_bound == 2.5`, `max|W| <= 2.4998`, proving `init_max <= 1.6667 < 2.5`), GHL-14 `TrueSinglePop` (`14/14` runs, `w_bound == 2.5`, `max|W| <= 2.4931`), and 10-seed synthetic switching Phase-1 measured directly (`init_max in [0.5524, 0.7735] << 1.6667 < 2.5`, both `w_bound == 2.5` on `10/10` seeds). Thus `|w_0| <= 2.5` and `w_bound = 2.5` held across every evaluated run.
- **Unified 12-model post-fix multi-regime switching & Fig. 4 reconciliation** (`reports/btsp_t3_switching_seeded.json` [8 core models] + `reports/btsp_postfix_switching_companions.json` [4 companions + trajectories; exact `0.0` anchor parity on `CA_NeuralBTSP` and `BoundedDeltaFWP` across all 10 CUDA pre-`__init__`-seeded runs], summarized in `reports/btsp_postfix_fig_and_unbounded.json`):
  - *`aba_4000` (reported here only, Ret.-A / Post-Fault):* `CA-NeuralBTSP` `1.5% / 0.8%` (`0.76%`), `H_sig-Clip` `1.4% / 1.2%`, `NeuralBTSP` `2.0% / 1.2%`, `B-Delta + Ch. Comp.` `2.7% / 1.0%` (`1.04%`), `B-Delta + Global Comp.` `3.7% / 4.5%` (`4.52%`), `BoundedRef NLMS` `3.7% / 4.9%`, `CA Single-Pop.` `4.5% / 3.2%` (vs. CA: Ret.-A `p_raw = 0.0039`, Post-Fault `p_raw = 0.0020`, `4.2x` lower), `Online LOO NLMS` `4.6% / 5.6%`, `Bounded Delta-Rule` `7.9% / 9.7%` (`9.72%`), `No Competition` `8.3% / 6.7%` (`6.68%`), `True Single-Pop.` `14.9% / 10.5%` (`10.52%`).
  - *`abcab_5800` (Fig. 4, Ret.-A / Ret.-B / Post-Fault):* `CA-NeuralBTSP` `0.7% / 3.4% / 0.6%` (`0.56%`), `H_sig-Clip` `0.7% / 3.0% / 0.6%` (`0.56%`, `p_raw >= 0.50` vs. CA), `B-Delta + Ch. Comp.` `0.8% / 7.7% / 1.4%` (`1.44%`; vs. B-Delta Ret.-A `p_raw = 0.0020`; vs. CA Ret.-B `p_raw = 0.0020`, Post-Fault `p_raw = 0.0020`), `B-Delta + Global Comp.` `3.7% / 7.8% / 2.4%` (`2.36%`; vs. B-Delta Ret.-A `p_raw = 0.0078`), `CA Single-Pop.` `3.8% / 3.9% / 1.2%` (vs. CA: Ret.-A `p_raw = 0.0039`, Post-Fault `p_raw = 0.0078`, Ret.-B `p_raw = 0.56`), `Bounded Delta-Rule` `10.2% / 7.0% / 2.3%` (`2.28%`), `NeuralBTSP` `0.7% / 35.1% / 18.7%` (`18.68%`), `No Competition` `7.4% / 8.5% / 3.2%`, `True Single-Pop.` `13.7% / 25.8% / 18.6%`.
- **HAI 22.04 single-step CPU latency & batched timing** (`reports/btsp_r2_single_step_latency.json`): `NeuralBTSP` median `183.4 us` (`5.60x` RLS; mean `315.3 us`; batched `19.95 s`, `43.28x`), `CA-NeuralBTSP` median `422.2 us` (`2.43x` RLS; mean `464.0 us`; batched `23.52 s`, `36.71x`), `Online LOO NLMS` median `28.2 us` (`36.40x` RLS; batched `31.20 s`, `27.68x`), `Online LOO RLS` median `1026.5 us` (`1.00x`; batched `863.45 s`).
- **Separate calibration & complete 3-way SMAP+MSL scoring table (`joint` vs. `raw_l2` vs. `ch0_only`)** (`scripts/run_btsp_postfix_sync.py`, `reports/btsp_postfix_table6_smap_msl_3rules.csv`, `reports/btsp_postfix_sync_summary.json`, `reports/btsp_pass2_raw_norm_audit.csv`): All three rules evaluate identical frozen residuals across 53 streams $\times$ 3 seeds $\times$ 5 models (`2,385` rows; `0.0` joint parity for corrected `NeuralBTSP` vs. `btsp_t3_nbtsp_sigmoid_main118.csv`), each with its own separately calibrated causal `X_cal` `p99.5` cutoff (zero reuse of multidimensional thresholds, zero leakage). Paired Wilcoxon tests (`m=5` Holm): replacing the filter with `raw_l2` raises point-stream FPR for all 5 models (`CA 0.038, NB 0.0010 [p_raw=0.0002], NoPlast 0.0088, Delta 0.012, NLMS 0.0053`) while leaving ranking flat (`pAUC@5%`: `p_Holm >= 0.61` point [`0.6076`], `>= 0.48` contextual [`0.481`], `1.0` all 53; `pAUC@1%`: `p_Holm >= 0.48` point [`0.4822`], `1.0` contextual and all 53). Target selection (`ch0_only` vs. `raw_l2`) lifts point `pAUC@1%` for all 5 models (`p_Holm = 0.028`) and contextual Delta-Rule `pAUC@5%` (`+0.112`, `p_raw = 0.030, p_Holm = 0.151`).

| Stratum ($n$) | Model | Rule | pAUC@5% (Med) | pAUC@1% | Early-64 (exact) | ER | Point F1 | Test FPR (%) | Hold FPR (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Point (36) | CA-NeuralBTSP | `joint` | 0.956 (0.991) | 0.792 | 0.856 | 0.819 | 0.057 | 6.84 | 0.87 |
| Point (36) | CA-NeuralBTSP | `raw_l2` | 0.955 (0.998) | 0.806 | 0.854 | 0.787 | 0.097 | 7.17 | 0.89 |
| Point (36) | CA-NeuralBTSP | `ch0_only` | 0.987 (1.000) | 0.941 | 0.834 | 0.880 | 0.184 | 9.20 | 0.64 |
| Point (36) | NeuralBTSP | `joint` | 0.914 (0.993) | 0.736 | 0.818 | 0.806 | 0.062 | 5.57 | 1.18 |
| Point (36) | NeuralBTSP | `raw_l2` | 0.936 (0.999) | 0.794 | 0.830 | 0.843 | 0.100 | 8.22 | 1.18 |
| Point (36) | NeuralBTSP | `ch0_only` | 0.956 (1.000) | 0.894 | 0.796 | 0.907 | 0.164 | 13.27 | 0.90 |
| Point (36) | NeuralBTSP (No Plast.) | `joint` | 0.835 (0.992) | 0.646 | 0.728 | 0.843 | 0.104 | 12.35 | 6.39 |
| Point (36) | NeuralBTSP (No Plast.) | `raw_l2` | 0.865 (1.000) | 0.751 | 0.754 | 0.889 | 0.178 | 16.34 | 6.42 |
| Point (36) | NeuralBTSP (No Plast.) | `ch0_only` | 0.883 (1.000) | 0.822 | 0.693 | 0.972 | 0.212 | 23.64 | 6.48 |
| Point (36) | Delta-Rule Control | `joint` | 0.958 (0.994) | 0.796 | 0.853 | 0.849 | 0.055 | 0.68 | 0.99 |
| Point (36) | Delta-Rule Control | `raw_l2` | 0.966 (0.998) | 0.838 | 0.858 | 0.861 | 0.068 | 1.54 | 1.02 |
| Point (36) | Delta-Rule Control | `ch0_only` | 0.987 (1.000) | 0.951 | 0.822 | 0.926 | 0.218 | 4.66 | 0.52 |
| Point (36) | Online LOO NLMS | `joint` | 0.872 (0.983) | 0.693 | 0.799 | 0.708 | 0.026 | 0.52 | 0.60 |
| Point (36) | Online LOO NLMS | `raw_l2` | 0.965 (1.000) | 0.838 | 0.860 | 0.861 | 0.078 | 0.75 | 0.97 |
| Point (36) | Online LOO NLMS | `ch0_only` | 0.987 (1.000) | 0.936 | 0.817 | 0.833 | 0.163 | 8.87 | 0.37 |
| Contextual (15) | CA-NeuralBTSP | `joint` | 0.807 (0.876) | 0.529 | 0.693 | 0.604 | 0.020 | 0.63 | 0.82 |
| Contextual (15) | CA-NeuralBTSP | `raw_l2` | 0.796 (0.927) | 0.494 | 0.707 | 0.389 | 0.016 | 0.63 | 0.92 |
| Contextual (15) | CA-NeuralBTSP | `ch0_only` | 0.893 (0.919) | 0.584 | 0.749 | 0.456 | 0.020 | 0.48 | 0.76 |
| Contextual (15) | NeuralBTSP | `joint` | 0.810 (0.865) | 0.544 | 0.684 | 0.596 | 0.024 | 0.71 | 0.91 |
| Contextual (15) | NeuralBTSP | `raw_l2` | 0.782 (0.902) | 0.470 | 0.685 | 0.422 | 0.013 | 0.72 | 0.95 |
| Contextual (15) | NeuralBTSP | `ch0_only` | 0.759 (0.850) | 0.464 | 0.581 | 0.711 | 0.054 | 1.63 | 2.54 |
| Contextual (15) | NeuralBTSP (No Plast.) | `joint` | 0.806 (0.865) | 0.545 | 0.683 | 0.581 | 0.010 | 2.32 | 0.92 |
| Contextual (15) | NeuralBTSP (No Plast.) | `raw_l2` | 0.766 (0.927) | 0.473 | 0.636 | 0.422 | 0.011 | 1.95 | 0.92 |
| Contextual (15) | NeuralBTSP (No Plast.) | `ch0_only` | 0.628 (0.841) | 0.449 | 0.458 | 0.511 | 0.056 | 6.15 | 4.88 |
| Contextual (15) | Delta-Rule Control | `joint` | 0.803 (0.895) | 0.532 | 0.686 | 0.581 | 0.018 | 0.66 | 0.77 |
| Contextual (15) | Delta-Rule Control | `raw_l2` | 0.775 (0.918) | 0.483 | 0.666 | 0.444 | 0.018 | 0.70 | 0.92 |
| Contextual (15) | Delta-Rule Control | `ch0_only` | 0.887 (0.970) | 0.687 | 0.647 | 0.667 | 0.035 | 1.72 | 2.10 |
| Contextual (15) | Online LOO NLMS | `joint` | 0.796 (0.863) | 0.530 | 0.645 | 0.567 | 0.015 | 0.62 | 0.52 |
| Contextual (15) | Online LOO NLMS | `raw_l2` | 0.759 (0.869) | 0.499 | 0.629 | 0.478 | 0.016 | 0.71 | 0.98 |
| Contextual (15) | Online LOO NLMS | `ch0_only` | 0.831 (0.845) | 0.422 | 0.634 | 0.567 | 0.033 | 2.32 | 2.85 |
| Mixed (2) | CA-NeuralBTSP | `joint` | 0.748 (0.748) | 0.739 | 0.722 | 0.750 | 0.140 | 8.18 | 20.64 |
| Mixed (2) | CA-NeuralBTSP | `raw_l2` | 0.727 (0.727) | 0.636 | 0.702 | 0.750 | 0.128 | 8.28 | 20.40 |
| Mixed (2) | CA-NeuralBTSP | `ch0_only` | 0.748 (0.748) | 0.739 | 0.722 | 0.750 | 0.140 | 8.18 | 20.64 |
| Mixed (2) | NeuralBTSP | `joint` | 0.862 (0.862) | 0.621 | 0.760 | 0.500 | 0.045 | 45.77 | 50.00 |
| Mixed (2) | NeuralBTSP | `raw_l2` | 0.807 (0.807) | 0.509 | 0.700 | 0.500 | 0.046 | 46.23 | 50.00 |
| Mixed (2) | NeuralBTSP | `ch0_only` | 0.862 (0.862) | 0.621 | 0.760 | 0.500 | 0.045 | 45.77 | 50.00 |
| Mixed (2) | NeuralBTSP (No Plast.) | `joint` | 0.950 (0.950) | 0.749 | 0.950 | 0.500 | 0.236 | 0.40 | 0.98 |
| Mixed (2) | NeuralBTSP (No Plast.) | `raw_l2` | 0.908 (0.908) | 0.541 | 0.908 | 0.500 | 0.236 | 0.61 | 0.98 |
| Mixed (2) | NeuralBTSP (No Plast.) | `ch0_only` | 0.950 (0.950) | 0.749 | 0.950 | 0.500 | 0.236 | 0.40 | 0.98 |
| Mixed (2) | Delta-Rule Control | `joint` | 0.997 (0.997) | 0.986 | 0.966 | 1.000 | 0.128 | 14.14 | 36.37 |
| Mixed (2) | Delta-Rule Control | `raw_l2` | 0.914 (0.914) | 0.568 | 0.881 | 1.000 | 0.128 | 14.01 | 35.07 |
| Mixed (2) | Delta-Rule Control | `ch0_only` | 0.996 (0.996) | 0.981 | 0.965 | 1.000 | 0.128 | 14.14 | 36.37 |
| Mixed (2) | Online LOO NLMS | `joint` | 0.995 (0.995) | 0.975 | 0.982 | 1.000 | 0.099 | 17.66 | 39.87 |
| Mixed (2) | Online LOO NLMS | `raw_l2` | 0.938 (0.938) | 0.690 | 0.919 | 1.000 | 0.098 | 18.01 | 39.87 |
| Mixed (2) | Online LOO NLMS | `ch0_only` | 0.995 (0.995) | 0.975 | 0.982 | 1.000 | 0.099 | 17.66 | 39.87 |
| All (53) | CA-NeuralBTSP | `joint` | 0.906 (0.986) | 0.716 | 0.805 | 0.756 | 0.049 | 5.14 | 1.60 |
| All (53) | CA-NeuralBTSP | `raw_l2` | 0.902 (0.969) | 0.712 | 0.807 | 0.673 | 0.075 | 5.36 | 1.64 |
| All (53) | CA-NeuralBTSP | `ch0_only` | 0.951 (0.997) | 0.832 | 0.806 | 0.755 | 0.136 | 6.69 | 1.43 |
| All (53) | NeuralBTSP | `joint` | 0.883 (0.986) | 0.677 | 0.778 | 0.735 | 0.050 | 5.71 | 2.95 |
| All (53) | NeuralBTSP | `raw_l2` | 0.888 (0.974) | 0.692 | 0.784 | 0.711 | 0.074 | 7.53 | 2.95 |
| All (53) | NeuralBTSP | `ch0_only` | 0.896 (1.000) | 0.762 | 0.733 | 0.836 | 0.128 | 11.20 | 3.21 |
| All (53) | NeuralBTSP (No Plast.) | `joint` | 0.831 (0.965) | 0.621 | 0.724 | 0.756 | 0.083 | 9.06 | 4.64 |
| All (53) | NeuralBTSP (No Plast.) | `raw_l2` | 0.839 (0.971) | 0.665 | 0.727 | 0.742 | 0.133 | 11.67 | 4.65 |
| All (53) | NeuralBTSP (No Plast.) | `ch0_only` | 0.813 (0.997) | 0.713 | 0.636 | 0.824 | 0.169 | 17.82 | 5.82 |
| All (53) | Delta-Rule Control | `joint` | 0.916 (0.987) | 0.729 | 0.810 | 0.779 | 0.048 | 1.18 | 2.26 |
| All (53) | Delta-Rule Control | `raw_l2` | 0.910 (0.978) | 0.727 | 0.805 | 0.748 | 0.056 | 1.78 | 2.28 |
| All (53) | Delta-Rule Control | `ch0_only` | 0.959 (1.000) | 0.877 | 0.778 | 0.855 | 0.163 | 4.19 | 2.32 |
| All (53) | Online LOO NLMS | `joint` | 0.855 (0.969) | 0.658 | 0.763 | 0.679 | 0.026 | 1.19 | 2.06 |
| All (53) | Online LOO NLMS | `raw_l2` | 0.906 (0.989) | 0.737 | 0.797 | 0.758 | 0.061 | 1.39 | 2.44 |
| All (53) | Online LOO NLMS | `ch0_only` | 0.943 (1.000) | 0.792 | 0.772 | 0.764 | 0.123 | 7.35 | 2.57 |

  *Four failing contextual streams (`joint -> raw_l2 -> ch0_only` pAUC@5%):* CA `0.485 -> 0.425 -> 0.877`, NB (corrected sigmoid) `0.492 -> 0.394 -> 0.639`, Delta `0.450 -> 0.357 -> 0.805`, NLMS `0.436 -> 0.315 -> 0.789`, No Plast. `0.473 -> 0.330 -> 0.573` (analytical chance `0.829`). *Fully-seeded-matched sensitivity (`reports/btsp_postfix_table6_smap_msl_3rules.csv`, matched CA P2 `Delta-Rule` + pre-`__init__` seeded `CA`):* confirms identical conclusions (`CA` point `0.956 / 7.06%`, contextual `0.805 / 0.61%`, `ch0` `0.900 / 0.46%`; matched `Delta-Rule` point `0.958 / 0.69%`, `ch0` `0.993 / 4.76%`, contextual `0.797 / 0.63%`, `ch0` `0.867 / 1.76%`). Note that mixed stream `SMAP:G-7` stalled at `0.40%` FPR under historical ReLU `NeuralBTSP` and adapts to `91.54%` Test / `100.0%` Hold FPR under corrected sigmoid `NeuralBTSP` (explaining the Main-118 `+0.76 pp` Test / `+0.96 pp` Hold FPR shift).
- **Complete Holm-Bonferroni family index across all tables & follow-ups:**
  - *Table II (Main-118 & TE-131, `m = 4`):* `reports/tnnls_r2_scale_audit.json`.
  - *Tables III--IV (Pooled-35 controls & ablations, `m = 14`):* `reports/tnnls_rev_pooled35_summary.json`.
  - *CA-NeuralBTSP 8-arm isolation (`m = 8`) & `VARIANT_H` / `H_sig` / `H_sig-Clip` / `CA Single-Pop.` follow-ups (`m = 2..13`):* `reports/tnnls_r2_ca_isolation.json`, `reports/tnnls_r3_variant_h.json`, `reports/btsp_r2_hsig_clip_casingle_pooled35.json`, `reports/btsp_pass2_audit_checks.json`, `reports/btsp_pass3_audit_checks.json`.
  - *Table VI contextual Holm-Bonferroni table (`exact_pauc_05`, `n = 15`, `reports/btsp_postfix_sync_summary.json` & `reports/btsp_postfix_table6_smap_msl_3rules.csv`):* Primary family `F1b_all_static_7` (`m = 7`); sensitivity families `F1_static_deep_6` (`m = 6`), `F2_input_controls_2` (`m = 2`), `F3_matched_controls_3` (`m = 3`), omnibus `m = 13`.

| Candidate | Family | Comparator | Mean Diff | 95% Boot. CI | W/T/L | `p_raw` | `p_Holm` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| CA-NeuralBTSP | `m=7` (prim.) | TimesNet | +0.491 | [+0.311, +0.666] | 12/2/1 | 0.00187 | 0.00561 |
| CA-NeuralBTSP | `m=7` (prim.) | TranAD | +0.486 | [+0.310, +0.658] | 14/0/1 | 0.00120 | 0.00481 |
| CA-NeuralBTSP | `m=7` (prim.) | AnomalyTrans. | +0.467 | [+0.346, +0.588] | 15/0/0 | 6.10e-5 | 4.27e-4 |
| CA-NeuralBTSP | `m=7` (prim.) | CATCH | +0.410 | [+0.265, +0.566] | 15/0/0 | 6.53e-4 | 0.00327 |
| CA-NeuralBTSP | `m=7` (prim.) | DCdetector | +0.467 | [+0.326, +0.614] | 15/0/0 | 6.10e-5 | 4.27e-4 |
| CA-NeuralBTSP | `m=7` (prim.) | NCAD | +0.159 | [+0.048, +0.285] | 11/0/4 | 0.0256 | 0.0511 |
| CA-NeuralBTSP | `m=7` (prim.) | PCA-LinPred-LN | +0.108 | [+0.006, +0.207] | 12/0/3 | 0.0479 | 0.0511 |
| CA-NeuralBTSP | `m=2` (sens.) | `Obs_Ch0_AbsZ` | +0.293 | [+0.085, +0.493] | 10/2/3 | 0.0231 | 0.0463 |
| CA-NeuralBTSP | `m=2` (sens.) | `Obs_MaxAbsZ` | +0.016 | [-0.040, +0.074] | 9/1/5 | 0.551 | 0.551 |
| CA-NeuralBTSP | `m=3` (sens.) | No Plast. | +0.001 | [-0.027, +0.037] | 5/5/5 | 0.657 | 1.000 |
| CA-NeuralBTSP | `m=3` (sens.) | Delta-Rule | +0.004 | [-0.027, +0.049] | 3/4/8 | 0.328 | 0.984 |
| CA-NeuralBTSP | `m=3` (sens.) | NLMS | +0.011 | [-0.016, +0.050] | 6/4/5 | 1.000 | 1.000 |
| NeuralBTSP | `m=7` (prim.) | TimesNet | +0.494 | [+0.315, +0.669] | 12/2/1 | 0.00187 | 0.00561 |
| NeuralBTSP | `m=7` (prim.) | TranAD | +0.489 | [+0.313, +0.664] | 14/0/1 | 0.00120 | 0.00481 |
| NeuralBTSP | `m=7` (prim.) | AnomalyTrans. | +0.469 | [+0.349, +0.592] | 15/0/0 | 6.10e-5 | 4.27e-4 |
| NeuralBTSP | `m=7` (prim.) | CATCH | +0.413 | [+0.267, +0.567] | 15/0/0 | 6.48e-4 | 0.00389 |
| NeuralBTSP | `m=7` (prim.) | DCdetector | +0.469 | [+0.334, +0.615] | 15/0/0 | 6.53e-4 | 0.00389 |
| NeuralBTSP | `m=7` (prim.) | NCAD | +0.162 | [+0.044, +0.291] | 11/0/4 | 0.0256 | 0.0511 |
| NeuralBTSP | `m=7` (prim.) | PCA-LinPred-LN | +0.111 | [+0.017, +0.208] | 12/0/3 | 0.0353 | 0.0511 |
| NeuralBTSP | `m=2` (sens.) | `Obs_Ch0_AbsZ` | +0.296 | [+0.101, +0.491] | 10/2/3 | 0.0159 | 0.0318 |
| NeuralBTSP | `m=2` (sens.) | `Obs_MaxAbsZ` | +0.019 | [-0.044, +0.078] | 9/1/5 | 0.363 | 0.363 |
| NeuralBTSP | `m=3` (sens.) | No Plast. | +0.004 | [-0.005, +0.014] | 6/4/5 | 0.374 | 0.748 |
| NeuralBTSP | `m=3` (sens.) | Delta-Rule | +0.007 | [-0.008, +0.027] | 7/2/6 | 0.972 | 0.972 |
| NeuralBTSP | `m=3` (sens.) | NLMS | +0.014 | [-0.007, +0.033] | 11/2/2 | 0.0640 | 0.192 |
- **Secondary $p$-values kept here instead of the main text (Section V, synchronized with `reports/btsp_postfix_sync_summary.json`):**

| Comparison | Outcome | $p$-value |
| :--- | :--- | :---: |
| NeuralBTSP, Main-118 | Holdout calibration error vs. length (Spearman `r = -0.118`) | `p = 0.204` |
| CA-NeuralBTSP vs. Delta-Rule Control, Pooled-35 | Peak weight | `p_Holm < 1e-8` |
| NeuralBTSP w/o weight bounds | Peak weight (`p_raw = 1.7e-10`) | `p_Holm = 1.4e-9` |
| Linear peer encoder vs. NeuralBTSP | Ranking | `p_raw = 0.396` |
| Self-visible encoder vs. peer-only | Phase-1 MSE (`42.6x` drop) | `p_raw = 5.8e-11` |
| `H_sig` vs. full CA | Ranking; Test FPR (`1.03%` vs. `0.99%`) | `p_Holm = 1.0`; `p_Holm9 = 0.010` |
| Stride-4 CA vs. full CA | Test FPR | `p_Holm9 = 0.0094` |
| `H_sig-Clip`, Pooled-35 and switching | Phase-2 training time | `p_Holm < 1e-9` |
| CA Single-Pop. vs. CA | Ranking; event recall; test FPR | `p_Holm9 = 0.596`; `0.022`; `p_raw = 0.037` |
| CA vs. `H_sig-Clip`, switching (`abcab_5800`) | Return-A, Return-B, Post-Fault FPR | `p_raw >= 0.50` |
| CA vs. No Competition, switching (`abcab_5800`) | Return-A burst (`0.7%` vs. `7.4%`) | `p_raw = 0.0020` |
| Bounded Delta-Rule + global / per-channel competition | Return-A burst (`10.2% -> 3.7% / 0.8%`) | `p_raw = 0.0078` / `0.0020` |
| Per-channel competition alone vs. CA, switching (`abcab_5800`) | Return-B (`7.7%` vs. `3.4%`); Post-Fault (`1.4%` vs. `0.6%`) | `p_raw = 0.0020`; `0.0020` |
| Energy blending vs. residual blending | Event recall | `p_Holm = 1.0` |
| `W_max` sweep, Pooled-35 | Ranking | `p_Holm >= 0.96` |
| `W_max = 3.75`, NeuralBTSP | Holdout FPR | `p_Holm = 0.031` |
| Eight score filters | Ranking | `p_Holm >= 0.36` |
| Damped filter vs. whitening and diagonal scaling, NeuralBTSP | Test FPR | `p_Holm <= 0.014` |
| Damped filter vs. raw L2 norm | Test FPR (paired) | `p_raw >= 0.58` |
| Ungated moving threshold, frozen model | Test FPR | `p_raw < 1e-9` |
| Ungated moving threshold, adaptive models | Ranking | `p_Holm4 >= 0.072` (`>= 0.157` BTSP) |
| Gated moving threshold | Test FPR increase (`m=4` Holm) | `p_Holm4 <= 7.8e-6` |
| Chance level, point vs. contextual streams | pAUC@5% (Mann-Whitney) | `p = 0.984` |
| BTSP models vs. five deep baselines (`m = 7`), contextual | pAUC@5% (`12--15` wins) | `p_Holm <= 0.0056` |
| Adaptive vs. frozen NeuralBTSP, contextual | Ranking; test FPR | `p_Holm >= 0.74`; `>= 0.35` |
| Raw norm vs. covariance filter (`m = 5` Holm) | pAUC@5% contextual; point; pAUC@1% | `p_Holm5 >= 0.48`; `>= 0.61`; `>= 0.48` |
| Adaptation gain vs. static $R^2$, Main-118 | Corrected NeuralBTSP (`r = +0.224`) / CA (`r = +0.191`) | `p = 0.015` / `0.039` |
- **Results detail kept here instead of the main text (Section V, post-bug-fix synchronized):**

| Section V topic | Detail |
| :--- | :--- |
| Main-118 | Macro gain CI uses 10,000 resamples (`+0.147`, CI `[+0.048, +0.254]`); Delta-Rule Control's peak weight passes 32 on its worst stream; Main-118 tail FPR p95: `NeuralBTSP 26.80%` (`11 >5%`, `8 >10%`), `CA 16.25%` (`8 >5%`, `7 >10%`), `Delta-Rule 4.33%`, `NLMS 4.10%`. |
| Tuning-Excluded-131 | Median fault length on MITDB is 367 steps; CICIDS `pAUC@5%`: BTSP variants `0.088`--`0.193`, NLMS `0.242`, chance `0.265`. |
| Onset and calibration | Onset timing uses seeds `{123, 456}`; the 76 short-calibration streams (`n_cal < 1000`) have a median of `493.5` calibration points and are all SMAP/MSL. |
| HAI 22.04, 1% FPR margins (seed 42, post-fix) | Corrected NeuralBTSP `+0.375` (`0.711 vs 0.336`); CA-NeuralBTSP `+0.117` (`0.628 vs 0.510`), Delta-Rule Control `+0.156` (`0.614 vs 0.458`), NLMS `+0.177` (`0.630 vs 0.452`). |
| HAI 22.04, 3-seed peak weights (mean / max) | `2.50 / 2.50` NeuralBTSP, `2.49 / 2.50` CA-NeuralBTSP, `4.29 / 4.29` NLMS, `8.69 / 9.56` Delta-Rule Control, `38.78 / 38.78` RLS. |
| Peer-mask ablation | Phase-1 MSE falls `42.6x` from `0.1519` to `0.0036`; Test FPR rises `4.0x` (NB, `p_raw = 0.025`) and `6.4x` (CA, `p_raw = 0.0025`). |
| Slow-error gate & `H_sig` stalls | Under historical ReLU, `w/o Slow-Error Gate` stalled in `16.2%` and `VARIANT_H` in `21.1%` of runs; under corrected sigmoid, both drop to `0.0%` (`0/105`). |
| `W_max` sweep, Pooled-35 | `W_max` in `{1.25, 1.75, 2.5, 3.75}`: CA `0.888`--`0.890`, NeuralBTSP `0.861`--`0.867`; `3.75` trims CA FPR to `0.93%` and raises NeuralBTSP holdout FPR. |
| Gate slope and rate sweep, Active-11 | FPR shifts by at most `0.06` percentage points; cancellation damps under `0.3%` of NeuralBTSP residuals. |
| Diagonal scaling vs. damped filter | CA-NeuralBTSP FPR `6.10%`. |
| Moving threshold | Episode precision rises past `22%` with adaptive predictors (`NeuralBTSP` `24.1%` ungated, `CA` `22.5%`, `NLMS` `23.5%`). |
| Contextual streams, 1% FPR | Corrected NeuralBTSP (`0.544`) beats `max|z|` (`p_Holm = 0.037`); CA-NeuralBTSP (`0.529`) does not (`p_Holm = 0.056`). |
| Contextual streams, raw-input norm | L2 norm of all standardized channels scores `0.801` `pAUC@5%`. |
| Point vs. contextual, CA-NeuralBTSP | Between-class gap `+0.149` `pAUC@5%` (`p_Holm = 0.023`). |
| Command-channel attribution | Nine strong streams: MSL:F-8, M-2, M-3, M-4, M-5; SMAP:E-10, E-11, F-3, P-1. Telemetry supplies `14.2%` (failing) and `20.5%` (strong); interaction terms average `+0.03%` and `-0.40%` (magnitude `1.1%`--`1.2%`). At most two of 15 beat chance on the failing streams. |
| Command-channel attribution, unusual commands | From `scripts/diagnose_btsp_contextual_failures.py`: `const_selq_act_anom_mean` is the mean number of binary command channels per stream that were constant on `X_sel`/`X_q` (`std <= 1e-8`) and changed value during a fault, `3.0` on the nine strong and `0.0` on the four failing streams. `ca_s42_cmd_wh_p05_mean` is seed-42 CA-NeuralBTSP `pAUC@5%` from the covariance-filtered command coordinates `1..K-1` alone, with their own causal `X_cal` cutoff: `0.948` strong, `0.511` failing. |
| Why a damped constant command still moves the joint score | The filter is fitted on residuals, so a constant command keeps a tiny nonzero residual (`std` `1.75e-4`--`4.22e-3` on SMAP:F-3 and MSL:F-8) and a small gain (`||W_d[b,:]||` `0.005`--`0.12` vs. `2.0`--`3.2` for active channels). A `0 -> 1` flip is divided by the `1e-4` training floor (`asinh(1e4) = 9.90`) and enters every other channel's prediction through the peer encoder. Author trace on SMAP:F-3 at the fault peak (step `5295`): it shifts active-channel baselines by up to `4.80`, and zeroing only the eight validation-constant inputs cuts the frozen score from `18.44` to `9.62`. MSL:M-4 and M-5 have `0` such flips and `1.000` command-only `pAUC@5%`. |
| CA-NeuralBTSP vs. `H_sig-Clip`, regime switching | No significant difference (`p_raw >= 0.50`). |
| The four failing contextual streams | MSL:F-7, SMAP:G-1, SMAP:E-13, SMAP:A-3. |
| Independent synthetic check of that mechanism | `TwoPopNeuralBTSPModel`, `K = 8` with two constant channels, frozen readout, seeds `{0, 1, 2}`: flipping one constant channel raises the mean score to `10.1`, `9.1`, `7.7` (healthy p95 `3.4`--`3.6`). Keeping only the leak into other channels gives the same values; keeping only the flipped channel's own error gives `1.2`--`1.6`. |
| Target-aware scoring | Beats `|z_0|` on contextual streams (`p_Holm = 0.017`); on mixed SMAP:T-1, CA-NeuralBTSP absorbs the fault (`0.500` vs. `0.935`). |
| Main-118, CA-NeuralBTSP vs. NeuralBTSP | Median test FPR is lower for CA-NeuralBTSP (`0.45%` vs. `0.65%`, `p_Holm = 1.7e-10`). |
| Main-118 timing | Mean fit times: `11.1 s` (p95 `26.0 s`, max `32.4 s`) for NeuralBTSP, `33.4 s` (max `135.1 s`) for CA-NeuralBTSP; mean scoring `< 0.28 s`. |
| Table II note | Shift-null SD `0.022`--`0.024` (Main-118) and `0.004`--`0.009` (TE-131); 12-point grid gap about `0.005` at 5% and `0.011` at 1% FPR; mean parameters NeuralBTSP / CA `5,481` / `5,536` (Main-118) and `3,808` / `3,816` (TE-131). |
| Table III note | (a) Global peak weight at most `2.500` for bounded models, `21.44` Delta-Rule, `4.14` NLMS, `40.64` RLS. (b) Holdout FPR `0.43%`--`0.48%` adaptive, `0.00%` static. (c) Shift-null SD `0.020`--`0.029` (Pooled-35) and `0.028`--`0.051` (HAI). |
| Table V note | Trailing threshold step 16; probe direction counts `n = 22` (zero), `34` (low), `35` (high, also requiring a nonzero median). |
| Table I note | Warmup omits 12 Main-118 and 85 TE-131 fault intervals; minimum `n_tr` 1,920 and raw `n_te` 2,038. |
| Table VI note | Chance on the two mixed streams is `0.750`. |
- **Exact pAUC, Early-64 late-anomaly exclusion & analytical Early-64 expectations** (`scripts/tnnls_revision/r9_revision/metrics_r9.py:61,120,131,157`, `reports/btsp_pass3_audit_checks.json`):
  - *Exact integration parity:* `exact_pauc_er` is unmodified numerically since commit `81b3c23`; vertical zero-width segments at duplicate FPRs are preserved without collapsing prior segments (`tests/experiments/test_pauc_integration.py`). Comparing exact all-threshold Early-64 against the 10-point FPR grid yields a signed mean difference of `+0.0049` (`MAE 0.0075`, max `0.0398`) on Pooled-35 and `+0.0054` (`MAE 0.0112`) on Main-118 NLMS.
  - *Late-anomaly exclusion (`> 64` steps):* In `early_and_stratified_er`, fault observations beyond offset 64 (`[gs+64, ge)`) retain `y_tl == 1` and are **excluded** from the healthy FPR denominator `nom = scores[y_tl == 0]` (never relabeled as normal) and excluded from the truncated event peak `max(scores[gs : min(ge, gs+64)])`. Live perturbation (`+1e6` / `-1e6` on `[gs+64, ge)`) yields exact `0.0` delta on both 10-point grid and exact all-threshold Early-64.
  - *Analytical i.i.d. random Early-64 expectation ($A_{\mathrm{rand}}^{\mathrm{early}}(0.05)$ using $L_m^{\mathrm{early}} = \min(L_m, 64)$, raw-label recomputation err `1.11e-16`):*

| Suite | Ana. E64 (Mac) | Shift E64 (Mac) | CA-NeuralBTSP | NeuralBTSP | Delta-Rule | NLMS | Beats Ana.? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Main-118 (`n=117`, 3-seed 10-pt grid) | 0.615 (0.511) | 0.410 (0.340) | 0.703 (0.701) | 0.673 (0.684) | 0.708 (0.709) | 0.696 (0.713) | Yes (all 4 adaptive) |
| Tuning-Excluded-131 (`n=131`, 3-seed 10-pt grid) | 0.681 (0.539) | 0.412 (0.301) | 0.539 (0.357) | 0.541 (0.359) | 0.531 (0.347) | 0.489 (0.351) | **No** (all 4 `< 0.681`, `> 0.412` shift) |
| Pooled-35 (`n=35`, 3-seed 10-pt grid / s42 exact) | 0.495 (0.542) | 0.270--0.388 | 0.743 / 0.751 | 0.676 / 0.674 | 0.722 / 0.719 | 0.726 / 0.731 | Yes (all 8 models) |
| HAI 22.04 (`58` attacks, 3-seed grid / s42 exact) | 0.697 | 0.480--0.618 | 0.727 / 0.730 | 0.764 / 0.780 | 0.721 / 0.727 | 0.736 / 0.744 | Yes (all 5 adaptive; RLS `0.792`) |

    *(Static No Plast. 3-seed grid E64: `0.577` Main-118 `< 0.615`, `0.515` TE-131 `< 0.681`, `0.330` HAI `< 0.697`. Seed-42 vs. 3-seed `{42, 123, 456}` parity verified in `reports/btsp_pass4_audit_checks.json`: Main-118 CA `0.706 -> 0.703`, Delta-Rule `0.711 -> 0.708`; TE-131 CA `0.540 -> 0.539`, Delta-Rule `0.534 -> 0.531`. On TE-131, MITDB/SVDB analytical E64 is `0.703` and CICIDS is `0.211`; temporal score dependence is consistent with fewer effective threshold-crossing opportunities per 64-step onset than independent random scoring, so all models beat the dynamic circular-shift null while trailing analytical i.i.d. random.)*
- **Alarm episode precision** (`src/models/btsp_audit_controls.py::alarm_episode_stats`): Returns `NaN` when zero alarm episodes fire (`TP_ep + FP_ep == 0`), excluded from stream-seed means.
- **Saved score trajectories status (`reports/btsp_pass4_audit_checks.json`):** Synthetic regime-switching and slow-ramp trajectories are saved on disk (`reports/tnnls_r2_multiregime.json`, `reports/btsp_r3_fig4_trajectories.json`, `reports/tnnls_rev_aba_trajectories.csv`). The directory `reports/score_dumps/` contains only `4,074` legacy static/JEPA `.npz` arrays (`0` BTSP files); per-timestep real-stream BTSP score trajectories across 282 mTSBench streams + HAI 22.04 are omitted from disk due to storage size and reproduced deterministically via the Section 8 CLI commands below.

- **Values moved out of the main text in the December 30 readability pass (Sections IV--V).** All come from the synchronized post-bug-fix artifacts indexed in Section 10 and the follow-up audits in Section 11:

| Topic | Value |
| :--- | :--- |
| Main-118 peak online weight (stream mean) | CA-NeuralBTSP `2.03`, Delta-Rule Control `4.20` |
| w/o weight bounds, peak weight | `p_Holm < 1e-8` |
| Revised Phase-2 schedule alone, `pAUC@5%` | `p_raw = 0.010` |
| Stride-4 single-change edits, `pAUC@5%` | `0.849`--`0.868` vs. `0.890` for all CA controls at stride 4 |
| CA Single-Pop. vs. CA-NeuralBTSP, event recall | `p_Holm = 0.022` |
| Tighter `W_max` caps, CA-NeuralBTSP test FPR | `p_Holm <= 1.4e-5` |
| Gate and rate sweeps, Active-11 `pAUC@5%` | shift at most `0.005` |
| Ungated moving threshold, frozen model | ranking trails CA-NeuralBTSP by `0.130` |
| Cauchy vs. resolvent, six-metric family, Pooled-35 | `pAUC@5%` and Early-64 `p_Holm <= 0.042`; FPR `p_Holm = 0.052` (vs. diagonal L2, FPR `p_Holm = 0.011`) |
| Circular-shift reference by table | Tables II and VI use one shared reference made from Online LOO NLMS scores; Table III(c) shifts each model's own seed-42 scores. Both average 50 random offsets, which disrupts systematic alignment with faults but cannot rule out chance or periodic overlap. |
| Constant sensors on HAI 22.04 | `18` of `86` channels |
| SMAP:F-3 command intervention | The eight validation-constant channels are set to `0` in the raw input at the fault-peak step, before standardization and the peer encoder. One stream, retrospective: evidence that the pathway exists, not that it explains every contextual fault. |
| Cauchy, HAI 22.04, NeuralBTSP `pAUC@1%` (highest of the five adaptive models) | `0.733` |
| Cauchy, TE-131, CA-NeuralBTSP | vs. Delta-Rule Control `p_Holm = 0.0046`; vs. NLMS `p_Holm < 1e-3` |
| Cauchy, Main-118 by dataset, CA-NeuralBTSP `pAUC@5%` | SMD `+0.039`, GECCO `+0.022`, MSL `-0.059`, OPPORTUNITY `-0.030`, SMAP `-0.011` |
| Diagonal-weighted L2, HAI 22.04, five predictors | `pAUC@5%` `0.850`--`0.899` |
| BinPCA + Cauchy, HAI 22.04, CA-NeuralBTSP | `45.3` attacks, delay `43.6` s, FPR `0.58%` |
| Target-aware scoring, point faults, five models | ranking `p_Holm <= 0.022` at higher FPR |
| Unfiltered norm `s_raw`, point-stream FPR | `p_Holm <= 0.038`; also lowers ranking on the four failing contextual streams |
| Adaptation gain vs. static `R^2` | NeuralBTSP `p = 0.015`, CA-NeuralBTSP `p = 0.039` |
| Tuning-Excluded-131, CA-NeuralBTSP test FPR vs. the other adaptive models | `p_Holm <= 0.0047` |
| Main-118, CA-NeuralBTSP holdout calibration error vs. calibration length | Spearman `r = -0.249`, `p = 0.0066` |
| Peer-only mask removed, ranking | `p_raw >= 0.053` |
| w/o slow-error gate, Pooled-35 test FPR | `1.75%` vs. `1.67%` |
| CA Single-Pop. vs. CA-NeuralBTSP, Pooled-35 test FPR | `1.08%` vs. `0.99%`, `p_raw = 0.037` |
| Cauchy, Pooled-35, CA-NeuralBTSP | Early-64 rises to `0.788`; event recall `0.776` to `0.750`; test FPR `0.99%` to `0.80%` |
| Cauchy, TE-131, CA-NeuralBTSP `pAUC@5%` | `0.842` to `0.849`, `p_raw = 0.034` |
| Contextual ranking vs. NCAD and PCA-LinPred-LN | `p_Holm = 0.051` (not significant) |
| Contextual test FPR, adaptive vs. frozen | `0.63%` vs. `2.32%`, `p_Holm >= 0.35` (not significant) |
| Telemetry-only scoring, CA-NeuralBTSP `pAUC@5%` | `0.890` on the nine strong streams; `0.893` across all 15 |
| BinPCA, CA-NeuralBTSP, four failing contextual streams | `pAUC@5%` rises to `0.665` |
| BinPCA and Cauchy, CICIDS, CA-NeuralBTSP | `pAUC@5%` `0.201` (default filter, raw channels), `0.206` (BinPCA alone), `0.257` (Cauchy alone), `0.278` (both), chance `0.265`; BinPCA lowers `pAUC@1%` under either score (`0.093` to `0.061`, `0.129` to `0.078`) |
| Eligibility traces | Superseded by single-part ablation `CA_NoElig` (`\lambda_e = 0`, Table IV and Sec. 12.3): Pooled-35 `pAUC@5%` `0.890` vs. `0.889` (`p_raw = 0.065`), `0.99%` Test FPR, `5,529` active trained parameters. |
| Holm family sizes | four tests in Table II, seven or 14 in Table III, nine in Table IV, two to 13 in follow-ups |

## 7. Submission & Companion-Manuscript Disclosure Checklist

Before final IEEE TNNLS ScholarOne submission, verify the following editorial items in the cover letter and submission metadata:
1. **Companion-manuscript disclosure:** Explicitly disclose in the cover letter if any concurrent or previously submitted manuscript shares the `mTSBench` chronological five-block splitting harness or static baseline evaluation infrastructure, detailing exact methodological and scope non-overlap (online dual-memory fast-weight adaptation without test-time backpropagation vs. any separate offline or representation-learning study) and uploading the companion manuscript as related material if under review concurrently.
2. **Self-contained main manuscript:** Confirm zero supplementary PDFs are attached; all core claims, tables (6/6), equations (8/8), and figures (3) appear directly in `NeuralBTSP.pdf` ($\le 13$ pages), with this reproducibility package providing full reproduction commands, manifests, and audit logs.
3. **Evaluation-role transparency:** Confirm that `Dev-19` guided design, `Main-118` and `SMAP+MSL` target-aware analyses are explicitly labeled retrospective/exploratory, and `HAI 22.04` ($G = 1$ plant) is accurately characterized as an external testbed with a pre-specified evaluation protocol and a subsequently corrected implementation (zero hyperparameters tuned to HAI).

## 8. Key Verification & Reproduction Commands

```bash
# 1. Run all 30 unit tests (4 pAUC integration + 9 CA clipped delta + 11 NeuralBTSP + 2 HAI 22.04 + 4 audit fixes)
python -m pytest tests/experiments/test_pauc_integration.py tests/models/test_ca_clipped_delta.py tests/models/test_neural_btsp.py tests/experiments/test_btsp_hai2204.py tests/models/test_audit_fixes.py -v

# 2. Core scale benchmarks, multi-regime switching, Pooled-35 ablations, CA isolation, & HAI 22.04 evaluation
python scripts/run_neural_btsp_scale_eval.py
python scripts/run_ca_neural_btsp_benchmark.py
python scripts/run_tnnls_r2_scale_and_regime.py
python scripts/run_tnnls_reviewer_controls.py
python scripts/run_tnnls_r2_ca_isolation.py
python scripts/run_tnnls_r3_controls_and_audit.py
python scripts/run_btsp_ca_controls.py
python scripts/run_btsp_r2_audit_addons.py
python scripts/run_btsp_hai2204_eval.py
python scripts/run_btsp_adaptive_thresholds.py
python scripts/run_btsp_wmax_sensitivity.py

# 3. Recompute slow-ramp phase boundary (Section 5.1) and regenerate results figures
python scripts/run_neural_btsp_theory_and_displacement_probe.py
python scripts/generate_neural_btsp_results_figures.py

# 4. Recompute 50-shift model-specific circular-shift nulls & dispersion (Pooled-35, HAI 22.04, Archive-118/TE-131 NLMS)
python scripts/run_btsp_r4_null_dispersion.py

# 5. Run Pooled-35 peer-only off-diagonal mask ablation (NeuralBTSP and CA-NeuralBTSP)
python scripts/run_btsp_peer_mask_ablation.py

# 6. Run NASA SMAP+MSL point-vs-contextual stratification (Table VI), target-aware ch0 scoring, & quadratic decomposition
python scripts/analyze_btsp_point_vs_contextual.py
python scripts/diagnose_btsp_contextual_failures.py
python scripts/run_btsp_smap_msl_telemetry_target_audit.py

# 7. Run mTSBench-348 manifest, upstream NASA preprocessing, & Early-64 integration consistency audits
python scripts/run_btsp_upstream_nasa_and_manifest_audit.py

# 8. Run Table VI Holm-Bonferroni audit, Bounded Delta-Rule + Competition control, & Section 9 numerical audits
python scripts/run_btsp_r5_audit_fixes.py

# 9. Run pass-2 3-rule SMAP+MSL audit (joint vs. raw_l2 vs. ch0_only), variance-floor audit, & Section 10 verifications
python scripts/run_btsp_pass2_audit_checks.py

# 10. Run pass-3 two-stage cancellation, point-FPR breakdown, CA sigma_nom floor, analytical Early-64, & 3-way table audit
python scripts/run_btsp_pass3_audit_checks.py

# 11. Run pass-4 learning-rate cap, single-pop init bounds, Early-64 3-seed parity, & 12/12 reproducibility audit
python scripts/run_btsp_pass4_audit_checks.py

# 12. Post-bug-fix Tier-3 reruns, secondary sync (Tables III(c), IV, V(c), VI, switching companions), & unified stats/manifest
python scripts/run_btsp_t3_reruns.py
python scripts/run_btsp_postfix_sync.py
python scripts/analyze_btsp_postfix_stats.py

# 13. Supporting follow-up audits: DiagWeighted_L2 middle ablation, Cauchy scoring (Pooled-35, HAI 22.04, 249-stream scale), directional probes, & BinPCA
python scripts/run_diag_l2_control.py all
python scripts/run_cauchynll_directional_probe.py
python scripts/run_alien_cauchynll_untouched_eval.py m118
python scripts/run_alien_cauchynll_untouched_eval.py hai
python scripts/run_cauchynll_scale_249.py run --suite main118
python scripts/run_cauchynll_scale_249.py run --suite te131
python scripts/run_binary_channel_ablation.py nasa
python scripts/run_binary_channel_ablation.py hai
python scripts/run_binary_channel_ablation.py cicids

# 14. Missing single-part ablations (w/o eligibility traces, w/o asinh), 23-episode real recurring-regime audit, & controlled transition-fault visibility audit
python scripts/tnnls_r10_review/eval_missing_ablations.py
python scripts/tnnls_r10_review/eval_real_recurring_regimes.py
python scripts/eval_transition_fault_visibility.py

# 15. Compile NeuralBTSP.tex and run full IEEE TNNLS quality gates (<=13 pages, 0 Overfull hbox, 0 AI/readability warnings, 0 undefined acronyms)
python scripts/build_and_verify_manuscript.py --paper-dir "paper/BTSP Inspired NN" --enforce-page-limit
python .agents/skills/beautiful-research-tables/scripts/audit_latex_tables.py "paper/BTSP Inspired NN" --strict
```

## 9. Code-Audit Remediation: Tier 1 Fixes, Hard-Select Gate, and Tier 3 Reruns

### Tier 1 Source Fixes & Unit Tests (`30/30` passing)
- **Sigmoid `eta` in `NeuralBTSP` (`src/models/neural_btsp.py`):** Replaced `F.relu(self.raw_eta)` with `0.95 * torch.sigmoid(self.raw_eta)` (matched init `raw_eta = -2.3865`, `eta_0 ≈ 0.08`; separate AdamW group `lr = 0.1` so `eta` spans `[0.001, 0.85]` in 45 epochs without dead-ReLU stalls). Parameter count `K^2 + 42K + 3,348` unchanged. Removed stale `"OLM feedback"` docstring note.
- **`phase1_source` `allow_self` sync (`src/models/ca_neural_btsp.py`):** Explicitly syncs `self.allow_self` and `self.backbone.allow_self` when loading a `phase1_source` checkpoint.
- **Matched-gain `UnboundedLMS` (`src/models/neural_btsp_ablations.py`):** Deduplicated rollout kernels by delegating to `_btsp_rollout_{jit,numba}` with `unbounded_clamp=1e6, unbounded_scale=w_max`, removing the old `2.5x` small-drive gain confound.
- **Matched Phase-2 delta-rule controls (`src/models/online_adaptive_baselines.py`, `src/models/tnnls_revision_controls.py`):** `NeuralDeltaFWP` and `BoundedDeltaFWP` share `_stride1_phase2_episodes` matching `CA_NeuralBTSP_V2` (`stride=1, L_ep <= 192, warm <= 12, lr=3e-2, wd=1e-2, eta_l1=0.01`).
- **Pre-`__init__` deterministic seeding:** Added `torch.manual_seed(sd); np.random.seed(sd)` immediately before model instantiation in `scripts/run_ca_neural_btsp_benchmark.py`, `scripts/run_btsp_hai2204_eval.py`, and `scripts/run_tnnls_r2_scale_and_regime.py`.
- **Unit tests:** `tests/models/test_audit_fixes.py` covers sigmoid `eta` liveness/init/param count, `allow_self` sync, matched-gain `UnboundedLMS` parity, Torch/Numba parity, and pre-`__init__` seeding (`pytest`: `30 passed in 27.54s`).

### Existing Hard-Select Gate Verification (`reports/tnnls_r2_gate_matchedfpr.json`)
On Pooled-35 (3 seeds, 315 rows), elementwise hard selection (`CA_HardArgmin`: pick whichever residual has smaller squared error) eliminates exact-zero signed-blending cancellation with no significant ranking loss vs. `CA_SignedMix`:
- `CA_SignedMix`: `pAUC@5% = 0.8890`, `pAUC@1% = 0.7066`, `Early-64 = 0.7433`, `ER = 0.7761`, `F1 = 0.0797`, `Test FPR = 0.99%`, `Hold FPR = 0.73%`.
- `CA_HardArgmin`: `pAUC@5% = 0.8872` (`p_Holm = 0.568`), `pAUC@1% = 0.7061` (`p_Holm = 1.0`), `Early-64 = 0.7423`, `ER = 0.7795`, `F1 = 0.0775`, `Test FPR = 0.98%` (`p_Holm = 0.087`), `Hold FPR = 0.73%`.
- `CA_EnergyMix`: `pAUC@5% = 0.8876`, `Test FPR = 2.91%` (`+1.92 pp`, `p_Holm = 5.02e-7`).

### Historical ReLU-vs-Sigmoid Stall Comparison & Tier 3 Rerun Artifacts (`reports/btsp_t3_rerun_summary.json`)
All Tier 3 reruns (`scripts/run_btsp_t3_reruns.py`, seeds `{42, 123, 456}`) write to separate `reports/btsp_t3_*.{csv,json}` artifacts without overwriting historical ReLU CSVs:
- **Dead-ReLU stalls (`learned_eta == 0`):** Historical ReLU `NeuralBTSP` stalled on `114/354 (32.2%)` Main-118, `149/393 (37.9%)` TE-131, and `1/105 (0.95%)` Pooled-35 runs (`0/15` HAI). Sigmoid `NeuralBTSP` achieves **`0/354`, `0/393`, `0/105`, and `0/9` (`0.0%`)** stalls across all suites.
- **`reports/btsp_t3_nbtsp_sigmoid_main118.csv` (354 rows):** `pAUC@5% = 0.825` (`Mac.@5% = 0.805`), `pAUC@1% = 0.625`, `ER = 0.694`, `F1 = 0.069`, `Test FPR = 4.48%`, `Hold FPR = 2.52%`, `Early-64 = 0.673`.
- **`reports/btsp_t3_nbtsp_sigmoid_te131.csv` (393 rows):** `pAUC@5% = 0.861` (`Mac.@5% = 0.629`), `pAUC@1% = 0.643` (`+0.012`, `p_Holm = 0.018`), `ER = 0.680`, `F1 = 0.054`, `Test FPR = 0.69%` (`-0.13 pp`, `p_Holm = 0.00025`), `Hold FPR = 0.58%`, `Early-64 = 0.541`.
- **`reports/btsp_t3_nbtsp_sigmoid_pooled35.csv` (105 rows):** `pAUC@5% = 0.867`, `pAUC@1% = 0.665`, `ER = 0.811`, `F1 = 0.128`, `Test FPR = 1.67%`, `Hold FPR = 1.34%`, `Early-64 = 0.676`, `max|W| = 2.20`.
- **`reports/btsp_t3_unbounded_matched_pooled35.csv` (105 rows, matched `w_max * drive`):** `pAUC@5% = 0.848`, `pAUC@1% = 0.654`, `ER = 0.802`, `F1 = 0.124`, `Test FPR = 3.20%`, `Hold FPR = 1.53%`, `Early-64 = 0.658`, **`max|W| = 28,578.12`** (vs. `6.40` before gain matching).
- **`reports/btsp_t3_delta_matched_pooled35.csv` (210 rows, matched CA Phase-2 schedule):** `BoundedDeltaFWP` `pAUC@5% = 0.893`, `pAUC@1% = 0.704`, `ER = 0.820`, `F1 = 0.102`, `Test FPR = 1.13%`, `Delay = 87.2`, `max|W| = 2.38`; `NeuralDeltaFWP` `pAUC@5% = 0.893`, `pAUC@1% = 0.704`, `ER = 0.817`, `F1 = 0.101`, `Test FPR = 1.13%`, `Delay = 126.5`, `max|W| = 5.42`.
- **`reports/btsp_t3_hai2204_seeded.csv` (45 rows / 9 `pooled_58`, pre-`__init__` seeded):** `NeuralBTSP` `pAUC@5% = 0.870`, `pAUC@1% = 0.708`, `ER = 0.747` (`43.3/58`), `F1 = 0.121`, `Test FPR = 0.47%`, `Delay = 52.5`; `CA-NeuralBTSP` `0.860 / 0.624 / 0.649 (37.7/58) / 0.022 / 0.46% / 67.1`; `Delta-Rule` `0.849 / 0.609 / 0.632 (36.7/58) / 0.033 / 0.42% / 55.4`. (`Score (s)` in Table III(b) remains from the uncontended timing run; 3-seed `max|W|` values `2.50`, `2.49`, `8.69` are freshly computed from the post-fix seeded runs in `reports/btsp_postfix_null_shift_table3c.json`.)
- **`reports/btsp_t3_switching_seeded.json` + `reports/btsp_postfix_switching_companions.json` (10 seeds, CUDA, pre-`__init__` seeded):** Unified 12-model switching suite with exact `0.0` anchor parity on `CA_NeuralBTSP` and `BoundedDeltaFWP`; regenerated `paper/BTSP Inspired NN/figures/aba_regime_switching.{svg,pdf}` (see Section 6 and Section 10).
- **Behavioral constants note:** `neural_btsp.py` and `ca_neural_btsp.py` contain 8 frozen behavioral constants (no per-stream tuning), noted transparently against the `[INV-ZERO-HEURISTIC-SOUP]` cap of 4.

## 10. Post-Bug-Fix Synchronization: Bug-Fix Taxonomy, UnboundedLMS Distribution, & Complete Experiment Provenance Manifest

### 10.1 Exact Bug-Fix vs. Architectural-Change Inventory (`f8fce07` -> `e3d5b86`) & HAI Independence
All changes originated from a static code audit and mTSBench control-fairness review conducted **independently of HAI 22.04 performance** (original HAI already had `0/3` dead-ReLU stalls, and re-running HAI with the corrected implementation slightly lowered `NeuralBTSP` `pAUC@5%` `0.877 -> 0.870` and `pAUC@1%` `0.722 -> 0.708`, confirming zero tuning to HAI). Accordingly, HAI 22.04 is an **external industrial testbed ($G = 1$) with a pre-specified evaluation protocol and a subsequently corrected implementation**.

| ID | Category | Files Modified | Exact Change & Rationale |
| :--- | :--- | :--- | :--- |
| **BUG-1** | Implementation bug fix | `scripts/run_ca_neural_btsp_benchmark.py`, `scripts/run_btsp_hai2204_eval.py`, `scripts/run_tnnls_r2_scale_and_regime.py` | Added `torch.manual_seed(sd); np.random.seed(sd)` immediately before model `__init__` so initial backbone weights are invariant to prior RNG calls. |
| **BUG-2** | Implementation bug fix | `src/models/ca_neural_btsp.py`, `src/models/neural_btsp.py` | Synchronized `self.allow_self` and `self.backbone.allow_self` when loading a `phase1_source` checkpoint; removed stale `"OLM feedback"` docstring note. |
| **BUG-3** | Control-fairness bug fix | `src/models/neural_btsp_ablations.py`, `src/models/neural_btsp.py` | Matched small-drive gain of `UnboundedLMS` (`w_dec + w_max * drive`, cap `1e6`) to Eq. (3) bounded updates (eliminating a `2.5x` gain confound); deduplicated rollout kernels. |
| **BUG-4** | Control-fairness bug fix | `src/models/online_adaptive_baselines.py`, `src/models/tnnls_revision_controls.py` | Aligned `NeuralDeltaFWP` and `BoundedDeltaFWP` to `_stride1_phase2_episodes` (`stride=1, L_ep<=192, warm=12, lr=3e-2, wd=1e-2, eta_l1=0.01`) matching `CA-NeuralBTSP` (also `eta_l1=0.01` in `SinglePopPlasticBTSP`). |
| **ARCH-1** | Deliberate architectural update | `src/models/neural_btsp.py`, `src/models/neural_btsp_ablations.py` | Replaced global `ReLU(raw_eta)` with `0.95 * sigmoid(raw_eta)` (`raw_eta_0 = -2.3865`, `eta_0 ~= 0.08`, separate AdamW param-group `lr = 0.1` vs. `0.02` on others). Eliminated dead-ReLU stalls (`32.2%` Main-118, `37.9%` TE-131 -> `0.0%` everywhere). Parameter count `K^2 + 42K + 3,348` unchanged. |

### 10.2 UnboundedLMS Weight-Growth Distribution (`reports/btsp_postfix_fig_and_unbounded.json`)
Across Pooled-35 (`35` streams $\times$ `3` seeds $= 105$ runs, safety cap $10^6$), removing weight bounds with matched small-drive gain causes rare catastrophic tail blowups that drive the `28,578` mean peak weight and `3.20%` Test FPR, whereas both smooth BTSP saturation and hard clipping prevent divergence:

| Model / Subset (`n`) | Mean $\max|\mathbf{W}|$ | Median | IQR (p25--p75) | p90 | p95 | Max | Runs at $10^6$ Cap | Test FPR (%) | pAUC@5% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UnboundedLMS` (all `105` runs) | 28,578.12 | 4.86 | 2.64--10.06 | 16.25 | 22.36 | 1,000,000 | `3/105` (`2.86%`) | 3.20 | 0.848 |
| `UnboundedLMS` (`35` stream means) | 28,578.12 | 5.11 | 2.70--10.67 | 23.61 | 333,337.44 | 333,343.15 | `3/35` streams (`8.57%` $\ge 1$ seed) | 3.20 | 0.848 |
| `UnboundedLMS` (`102` non-cap runs) | 6.88 | 4.80 | 2.54--9.78 | 13.85 | 18.03 | 33.87 | `0/102` (`0.0%`) | 1.58 | 0.863 |
| `UnboundedLMS` (`3` cap runs only) | 1,000,000 | 1,000,000 | -- | -- | -- | 1,000,000 | `3/3` (`100%`) | 58.17 | 0.352 |
| Bounded `NeuralBTSP` (smooth, `105`) | 2.20 | 2.39 | 1.96--2.50 | 2.50 | 2.50 | 2.50 | `0/105` (`0.0%`) | 1.67 | 0.867 |
| `BoundedDeltaFWP` (hard clip, `105`) | 2.38 | 2.50 | 2.50--2.50 | 2.50 | 2.50 | 2.50 | `0/105` (`0.0%`) | 1.13 | 0.893 |
| `H_sig-Clip` (hard clip, `105`) | 2.40 | 2.50 | 2.50--2.50 | 2.50 | 2.50 | 2.50 | `0/105` (`0.0%`) | 0.93 | 0.893 |

*Exact three diverging runs hitting the $10^6$ safety cap (`0/35` streams hit on all 3 seeds):* `GECCO:water_quality` s123 (`Test FPR 93.43%`, `pAUC@5% 0.247` vs. bounded `1.58% / 0.928`), `Exathlon:8_4_1000000_77` s42 (`53.28% / 0.488` vs. bounded `0.69% / 0.940`), and `Exathlon:8_3_200000_73` s123 (`27.79% / 0.321` vs. bounded `3.88% / 0.876`). By dataset (`runs at cap`): `GECCO` (`1/3`), `Exathlon` (`2/39`), `Daphnet` (`0/3`), `OPPORTUNITY` (`0/6`), `PSM` (`0/3`), `SMD` (`0/51`).

### 10.3 Complete Experiment Provenance Manifest (`reports/btsp_experiment_provenance_manifest.json`)
Every table (I--VI) and figure (1--3) in `NeuralBTSP.tex` maps to verified code revisions, runners, and on-disk artifacts (`0` missing files):

| Table / Figure | Code Rev. | Seeds | Status | Runner Script(s) | Primary Artifact(s) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Table I** (Datasets) | `e3d5b86` | -- | Verified unaffected (data-only snapshot `9ea52ad`) | `run_btsp_upstream_nasa_and_manifest_audit.py` | `btsp_mtsbench_348_manifest.csv`, `dataset_manifest_282.csv`, `btsp_hai2204_frozen_config.json` |
| **Table II** (Main-118 & TE-131) | `f8fce07` / `e3d5b86` | `42,123,456` | `NeuralBTSP` freshly rerun (sigmoid); CA/NLMS/static/nulls verified unaffected (Delta-Rule retains Main-118/TE-131 archive run; matched-schedule parity verified on Pooled-35, HAI, Table VI) | `run_btsp_t3_reruns.py`, `run_ca_neural_btsp_benchmark.py`, `analyze_btsp_postfix_stats.py` | `btsp_t3_nbtsp_sigmoid_{main118,te131}.csv`, `ca_neural_btsp_v2_{archive118,prospective131}_real.csv`, `tnnls_r2_multiseed_scale.csv`, `btsp_postfix_sync_summary.json` |
| **Table III(a)** (Pooled-35 & GHL-14) | `f8fce07` / `e3d5b86` | `42,123,456` (`42` GHL) | `NeuralBTSP`, `BoundedDeltaFWP`, `Delta-Rule` freshly rerun; CA & deterministic classical filters verified unaffected | `run_btsp_t3_reruns.py`, `run_tnnls_reviewer_controls.py`, `analyze_btsp_postfix_stats.py` | `btsp_t3_nbtsp_sigmoid_pooled35.csv`, `btsp_t3_delta_matched_pooled35.csv`, `tnnls_rev_pooled35_canonical_real.csv`, `tnnls_rev_ghl14_controls_real.csv` |
| **Table III(b)** (HAI 22.04) | `f8fce07` / `e3d5b86` | `42,123,456` | All 3 neural models freshly rerun (pre-`__init__` seeded + 3-seed `max|W|`); RLS/NLMS/frozen & uncontended timings verified unaffected | `run_btsp_t3_reruns.py`, `run_btsp_postfix_sync.py`, `run_btsp_hai2204_eval.py` | `btsp_t3_hai2204_seeded.csv`, `btsp_postfix_null_shift_table3c.json`, `btsp_hai2204_eval.csv`, `btsp_r2_single_step_latency.json` |
| **Table III(c)** (Shift Nulls) | `f8fce07` / `e3d5b86` | `42` | All 4 models freshly rerun on both Pooled-35 & HAI 22.04 (`<= 1.5e-13` exact seed-42 parity) | `run_btsp_postfix_sync.py` | `btsp_postfix_null_shift_table3c.json`, `btsp_postfix_sync_summary.json` |
| **Table IV** (Ablations & `H_sig`) | `f8fce07` / `e3d5b86` | `42,123,456` | All Part I ablations, `V1Sig_RevisedP2Only`, `H_sig` (exact `0.0` bit-identity to saved `btsp_variant_h_sigeta_pooled35.csv`), `CA_Full`/`CA_HardArgmin`/`CA_AllowSelf`, and 3 stride-4 sigmoid edits freshly rerun; clipped & CA Single-Pop verified unaffected | `run_btsp_postfix_sync.py`, `run_btsp_t3_reruns.py`, `run_btsp_ca_controls.py`, `run_btsp_r2_audit_addons.py` | `btsp_postfix_table4_{ablations,hsig}.csv`, `btsp_t3_{nbtsp_sigmoid,unbounded_matched}_pooled35.csv`, `btsp_clipped_delta_pooled35.csv`, `btsp_r2_hsig_clip_casingle_pooled35.csv` |
| **Table V(a)** (Transition-Fault Visibility) | current | `0..9` (S), `42,123,456` (R) | 6-model controlled switch-time injection audit (Track R $\pm 4\sigma$ & Track S `S_mod`; `0.0` causality & anchor parity) | `eval_transition_fault_visibility.py` | `transition_fault_visibility.csv` |
| **Table V(b)** (Spectral Probe) | `e3d5b86` | `42,123,456` | Verified unaffected (uses frozen Pooled-35 `CA-NeuralBTSP` residuals; `0.0` parity) | `run_btsp_spectral_fault_probe.py` | `btsp_spectral_fault_probe_{real,dir}.csv`, `btsp_spectral_fault_probe_summary.json` |
| **Table V(c)** (Adaptive Cutoffs) | `f8fce07` / `e3d5b86` | `42,123,456` | Corrected `NeuralBTSP` freshly rerun (matches Table III(a) verbatim); CA/NoPlast `0.0` parity verified; NLMS deterministic | `run_btsp_postfix_sync.py`, `run_btsp_r2_audit_addons.py` | `btsp_postfix_table5c_adapt_z.csv`, `btsp_r2_adapt_z_and_episodes_pooled35.csv` |
| **Table VI** (SMAP+MSL) | `f8fce07` / `e3d5b86` | `42,123,456` | Corrected `NeuralBTSP`, matched-schedule `Delta-Rule`, and seeded `CA`/`NoPlast` freshly rerun across `joint`/`raw_l2`/`ch0_only` (`0.0` joint parity vs. Main-118) | `run_btsp_postfix_sync.py`, `analyze_btsp_postfix_stats.py` | `btsp_postfix_table6_smap_msl_3rules.csv`, `btsp_t3_nbtsp_sigmoid_main118.csv`, `btsp_pass2_raw_norm_audit.csv`, `btsp_postfix_sync_summary.json` |
| **Fig. 1** (Architecture) | `f8fce07` / `e3d5b86` | -- | Updated post-bug-fix (removed ReLU/zero-stop; global vs. per-sensor sigmoid rate) | `generate_neural_btsp_architecture_figure.py` | `figures/neural_btsp_architecture.{svg,pdf}`, `btsp_postfix_fig_and_unbounded.json` |
| **Fig. 2** (Real Plant Traces) | current | `42` | Seed-42 real-data traces on `GHL:43_Lev_corr_Temp_fault_seed_189_vars_23` (`HT_temperature.T`, `dur=863`) and `HAI 22.04` `test4` attack `#8` (`dur=64 s`, `Frozen` vs. `Resolvent` vs. `Cauchy`); synthetic Eq. (7) probe remains verified (`r = 0.974`, `95.3%`) in `nbtsp_theory_probe_summary.json` | `generate_neural_btsp_results_figures.py` | `figures/real_plant_traces.{svg,pdf}`, `btsp_fig3_real_traces.json` |
| **Fig. 3** (Regime Switching) | `f8fce07` / `e3d5b86` | `0..9` | Regenerated post-bug-fix from unified 12-model CUDA pre-`__init__`-seeded runs (`0.0` anchor parity), 2 matched panels on `abcab_5800` | `run_btsp_t3_reruns.py`, `run_btsp_postfix_sync.py`, `generate_neural_btsp_results_figures.py` | `figures/aba_regime_switching.{svg,pdf}`, `btsp_t3_switching_seeded.json`, `btsp_postfix_switching_companions.json` |
| *Archive:* Scale Frontier | `f8fce07` / `e3d5b86` | `42,123,456` | Omitted from final manuscript (redundant with Table II); retained as archived reproducibility plot | `generate_neural_btsp_results_figures.py` | `figures/scale_frontier.{svg,pdf}`, `btsp_t3_nbtsp_sigmoid_{main118,te131}.csv` |
| *Archive:* Residual Split (formerly Table V(a)) | `e3d5b86` | `42` | Preserved in Section 5.3; summarized in Section V-D.1 prose (`0/75` dead-ReLU stalls on Act-11/GHL-14) | `run_neural_btsp_theory_and_displacement_probe.py` | `nbtsp_theory_probe_{dev19,act11,ghl14}_real.csv` |

## 11. Supporting Follow-Up Audits: Variance-Damped Cauchy Score, `DiagWeighted_L2` Control, Matched HAI 22.04 Controls, 249-Stream Scale, & `BinPCA`

All scoring rules below evaluate identical causal residuals within each run and lock independent $\tau_{99.5}$ calibration thresholds on $\mathcal{X}_{\mathrm{cal}}$ (seeds `{42, 123, 456}`). Bit-exact parity between `scripts/run_diag_l2_control.py` and the earlier Cauchy artifacts (`reports/cauchynll_spectral_probe_summary.json`, `reports/alien_cauchynll_untouched_hai.json`) is verified to max diff `0.00e+00` on Pooled-35 and `1.65e-07` on HAI 22.04.

### 11.1 `DiagWeighted_L2` Middle Ablation on Pooled-35 (`reports/diag_l2_control_p35.{csv,json}`, `n = 35`, 3 Seeds)

To separate diagonal variance damping ($w_k = \sigma_k^2 / (\sigma_k^2 + \delta_c)^2$, $\delta_c = \max(0.02, 0.05\,\mathrm{median}_{\sigma_k^2 > 10^{-12}}\,\sigma_k^2)$) from logarithmic heavy-tail compression, we compare `Resolvent_L2` ($\|(\mathbf{d}_t^{\mathrm{eff}}-\boldsymbol{\mu}_d)\mathbf{W}_d\|_2$), `DiagWeighted_L2` ($\sqrt{\sum_k w_k u_{t,k}^2}$), and `CoordDamp_CauchyNLL` ($\sum_k \log(1 + w_k u_{t,k}^2)$). Removing covariance mixing via `DiagWeighted_L2` gives zero improvement over `Resolvent_L2` (`CA-NeuralBTSP` all $p_{\mathrm{raw}} \ge 0.724$, $p_{\mathrm{Holm}} = 1.00$); the entire Pooled-35 gain comes from logarithmic aggregation.

**Bounded influence and fallback.** Each Cauchy term $\log(1 + w_k u^2)$ has slope $2 w_k u / (1 + w_k u^2)$, whose magnitude peaks at $\sqrt{w_k}$ when $|u| = 1/\sqrt{w_k}$ and then decays, so one extreme sensor has bounded pull. If no channel has variance above $10^{-12}$, the median term is set to zero and $\delta_c = 0.02$ (`_fit_three_heads` in `scripts/run_diag_l2_control.py`).

| Predictor | Scoring Rule | pAUC@5% | pAUC@1% | Early-64 | ER | Point F1 | Test FPR (%) | p95 FPR (%) | Hold FPR (%) | Delay |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CA-NeuralBTSP | `Resolvent_L2` | 0.8890 | 0.7066 | 0.7433 | 0.7761 | 0.0797 | 0.99 | 3.49 | 0.73 | 103.9 |
| CA-NeuralBTSP | `DiagWeighted_L2` | 0.8853 | 0.6956 | 0.7423 | 0.7744 | 0.0806 | 1.01 | 3.80 | 0.76 | 102.2 |
| CA-NeuralBTSP | `CoordDamp_CauchyNLL` | 0.9034 | 0.7435 | 0.7881 | 0.7497 | 0.0921 | 0.80 | 2.65 | 0.76 | 147.6 |
| NeuralBTSP | `Resolvent_L2` | 0.8667 | 0.6646 | 0.6763 | 0.8112 | 0.1280 | 1.67 | 4.70 | 1.34 | 110.9 |
| NeuralBTSP | `DiagWeighted_L2` | 0.8597 | 0.6628 | 0.6658 | 0.8029 | 0.1347 | 1.80 | 5.81 | 1.34 | 114.0 |
| NeuralBTSP | `CoordDamp_CauchyNLL` | 0.8544 | 0.6719 | 0.6875 | 0.7119 | 0.1381 | 1.35 | 3.29 | 1.35 | 152.1 |
| Delta-Rule Control | `Resolvent_L2` | 0.8933 | 0.7038 | 0.7224 | 0.8170 | 0.1007 | 1.13 | 3.52 | 0.97 | 126.5 |
| Delta-Rule Control | `DiagWeighted_L2` | 0.8837 | 0.6947 | 0.7212 | 0.7952 | 0.1003 | 1.10 | 3.39 | 0.99 | 133.8 |
| Delta-Rule Control | `CoordDamp_CauchyNLL` | 0.8852 | 0.7241 | 0.7498 | 0.7963 | 0.1078 | 0.93 | 2.86 | 1.00 | 88.7 |
| Online LOO NLMS | `Resolvent_L2` | 0.8889 | 0.7169 | 0.7263 | 0.8283 | 0.0931 | 1.02 | 4.12 | 0.96 | 163.1 |
| Online LOO NLMS | `DiagWeighted_L2` | 0.8886 | 0.7192 | 0.7232 | 0.8289 | 0.0913 | 0.82 | 1.88 | 0.90 | 157.4 |
| Online LOO NLMS | `CoordDamp_CauchyNLL` | 0.8942 | 0.7229 | 0.7330 | 0.7233 | 0.0975 | 0.53 | 1.56 | 0.97 | 320.1 |

- **Equal-Norm Directional Probe on Frozen Pooled-35 `CA-NeuralBTSP` Residuals (`%` detected at $\tau_{99.5}$, Table V(b)):**
  - `Resolvent_L2`: Zero ($A=2$) `1.02%`, Zero ($A=4$) `1.02%`, Low ($A=2$) `19.81%`, High ($A=2$) `46.27%`.
  - `DiagWeighted_L2`: Zero ($A=2$) `1.02%`, Zero ($A=4$) `1.07%`, Low ($A=2$) `23.50%`, High ($A=2$) `45.62%`.
  - `CoordDamp_CauchyNLL`: Zero ($A=2$) `1.24%`, Zero ($A=4$) `2.42%`, Low ($A=2$) `44.92%`, High ($A=2$) `43.94%`.
- **`CA-NeuralBTSP` Paired Wilcoxon & Holm-Bonferroni Families on Pooled-35 (`3-metric = {pAUC@5%, Early-64, Test FPR}`; `6-metric` adds `{pAUC@1%, ER, F1}`):**

| Comparison | Metric | Mean Diff | W/T/L | `p_raw` | `p_Holm3` | `p_Holm6` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Cauchy` vs. `DiagWeighted_L2` | `pAUC@5%` | +0.0182 | 23/3/9 | 0.0018 | 0.0036 | 0.0090 |
| `Cauchy` vs. `DiagWeighted_L2` | `Early-64` | +0.0458 | 28/3/4 | 0.00027 | 0.00080 | 0.0016 |
| `Cauchy` vs. `DiagWeighted_L2` | `Test FPR` | -0.21 pp | 9/0/26 | 0.0027 | 0.0036 | 0.0107 |
| `Cauchy` vs. `DiagWeighted_L2` | `pAUC@1%` | +0.0480 | 22/4/9 | 0.0048 | -- | 0.0143 |
| `Cauchy` vs. `Resolvent_L2` | `pAUC@5%` | +0.0144 | 22/3/10 | 0.0084 | 0.0168 | 0.0419 |
| `Cauchy` vs. `Resolvent_L2` | `Early-64` | +0.0448 | 26/3/6 | 0.0010 | 0.0030 | 0.0060 |
| `Cauchy` vs. `Resolvent_L2` | `Test FPR` | -0.19 pp | 12/0/23 | 0.0130 | 0.0168 | 0.0521 |
| `Cauchy` vs. `Resolvent_L2` | `pAUC@1%` | +0.0369 | -- | 0.0282 | -- | 0.0805 |
| `DiagWeighted_L2` vs. `Resolvent_L2` | All 6 metrics | null | -- | $\ge 0.724$ | 1.000 | 1.000 |

### 11.2 Matched HAI 22.04 Scoring Comparison (`reports/diag_l2_control_hai.{csv,json}`, `K = 86`, 58 Attacks, 3 Seeds)

Evaluating all five adaptive predictors under identical `Resolvent_L2`, `DiagWeighted_L2`, and `CoordDamp_CauchyNLL` heads confirms that `DiagWeighted_L2` fails to lift HAI performance, while logarithmic Cauchy scoring improves every adaptive predictor. Under the matched Cauchy head, `CA-NeuralBTSP` (`0.9113` at `0.55%` FPR) slightly edges matched `Online LOO RLS` (`0.9048` at `0.93%` FPR) and `Online LOO NLMS` (`0.9028` at `0.79%` FPR) in `pAUC@5%`, whereas `RLS` and `NLMS` catch more attacks (`48.0`) at higher FPR.

| Predictor | Scoring Rule | pAUC@5% | pAUC@1% | Early-64 | Caught (/58, ER) | F1 | Test FPR (%) | Hold FPR (%) | Delay (s) | $\max\|\mathbf{W}\|$ (test / all) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CA-NeuralBTSP | `Resolvent_L2` | 0.8604 | 0.6237 | 0.7267 | 37.7 (0.649) | 0.022 | 0.46 | 0.48 | 67.1 | 2.49 / 2.49 |
| CA-NeuralBTSP | `DiagWeighted_L2` | 0.8601 | 0.6205 | 0.7352 | 38.0 (0.655) | 0.024 | 0.47 | 0.49 | 65.9 | 2.49 / 2.49 |
| CA-NeuralBTSP | `CoordDamp_CauchyNLL` | 0.9113 | 0.7094 | 0.8094 | 44.0 (0.759) | 0.066 | 0.55 | 0.48 | 48.8 | 2.49 / 2.49 |
| NeuralBTSP | `Resolvent_L2` | 0.8700 | 0.7084 | 0.7645 | 43.3 (0.747) | 0.121 | 0.47 | 0.43 | 52.5 | 2.50 / 2.50 |
| NeuralBTSP | `DiagWeighted_L2` | 0.8499 | 0.6717 | 0.7198 | 43.7 (0.753) | 0.131 | 0.58 | 0.41 | 58.8 | 2.50 / 2.50 |
| NeuralBTSP | `CoordDamp_CauchyNLL` | 0.8843 | 0.7329 | 0.8145 | 45.3 (0.782) | 0.218 | 0.59 | 0.39 | 33.7 | 2.50 / 2.50 |
| Online LOO RLS | `Resolvent_L2` | 0.9093 | 0.7038 | 0.7919 | 42.0 (0.724) | 0.063 | 0.48 | 0.48 | 58.5 | 38.78 / 45.88 |
| Online LOO RLS | `DiagWeighted_L2` | 0.8992 | 0.6789 | 0.7770 | 41.0 (0.707) | 0.062 | 0.48 | 0.47 | 59.7 | 38.78 / 45.88 |
| Online LOO RLS | `CoordDamp_CauchyNLL` | 0.9048 | 0.7279 | 0.8384 | 48.0 (0.828) | 0.121 | 0.93 | 0.49 | 28.1 | 38.78 / 45.88 |
| Delta-Rule Control | `Resolvent_L2` | 0.8494 | 0.6087 | 0.7206 | 36.7 (0.632) | 0.033 | 0.42 | 0.47 | 55.4 | 8.69 / 8.69 |
| Delta-Rule Control | `DiagWeighted_L2` | 0.8521 | 0.6046 | 0.7165 | 37.0 (0.638) | 0.035 | 0.44 | 0.47 | 56.8 | 8.69 / 8.69 |
| Delta-Rule Control | `CoordDamp_CauchyNLL` | 0.8918 | 0.6883 | 0.7831 | 42.3 (0.730) | 0.089 | 0.53 | 0.52 | 45.3 | 8.69 / 8.69 |
| Online LOO NLMS | `Resolvent_L2` | 0.8648 | 0.6296 | 0.7359 | 37.0 (0.638) | 0.032 | 0.49 | 0.48 | 58.1 | 4.29 / 6.91 |
| Online LOO NLMS | `DiagWeighted_L2` | 0.8630 | 0.6326 | 0.7279 | 37.0 (0.638) | 0.032 | 0.49 | 0.46 | 50.4 | 4.29 / 6.91 |
| Online LOO NLMS | `CoordDamp_CauchyNLL` | 0.9028 | 0.7014 | 0.8175 | 48.0 (0.828) | 0.082 | 0.79 | 0.49 | 34.3 | 4.29 / 6.91 |

*Weight-peak conventions:* Table III(b) reports the 3-seed mean of per-seed test-block (`test1..4`) peak weights (`Delta-Rule`: `[9.102, 7.400, 9.559]` -> mean `8.69`, global max `9.56`; `CA-NeuralBTSP`: mean `2.49`, max `2.50`; `NeuralBTSP`: mean `2.50`, max `2.50`; `RLS`: `38.78` on `test1..4` vs. `45.88` across `cal+hold+test1..4`; `NLMS`: `4.29` vs. `6.91`).

### 11.3 249-Stream Scale Check (`reports/cauchynll_scale_{main118,te131}.{csv,json}`, 3 Seeds) & Main-118 Refit Reconciliation

| Suite (`n`) | Predictor | Scoring Rule | pAUC@5% | Mac.@5% | pAUC@1% | Early-64 | ER | Point F1 | Test FPR (%) | p95 FPR (%) | Hold FPR (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Main-118 (`118`) | CA-NeuralBTSP | `Resolvent_L2` | 0.8499 | 0.8195 | 0.6600 | 0.7044 | 0.6964 | 0.0534 | 3.79 | 15.53 | 1.62 |
| Main-118 (`118`) | CA-NeuralBTSP | `CoordDamp_CauchyNLL` | 0.8413 | 0.8127 | 0.6304 | 0.7043 | 0.6293 | 0.0557 | 3.03 | 9.82 | 1.60 |
| Main-118 (`118`) | NeuralBTSP | `Resolvent_L2` | 0.8251 | 0.8051 | 0.6248 | 0.6727 | 0.6939 | 0.0695 | 4.48 | 26.80 | 2.52 |
| Main-118 (`118`) | NeuralBTSP | `CoordDamp_CauchyNLL` | 0.8255 | 0.8017 | 0.6298 | 0.6732 | 0.6453 | 0.0697 | 3.95 | 13.40 | 2.47 |
| Main-118 (`118`) | Delta-Rule Control | `Resolvent_L2` | 0.8632 | 0.8355 | 0.6633 | 0.7102 | 0.7284 | 0.0586 | 2.15 | 4.40 | 2.13 |
| Main-118 (`118`) | Delta-Rule Control | `CoordDamp_CauchyNLL` | 0.8334 | 0.8031 | 0.6336 | 0.6806 | 0.6526 | 0.0590 | 1.92 | 3.39 | 2.12 |
| Main-118 (`118`) | Online LOO NLMS | `Resolvent_L2` | 0.8455 | 0.8375 | 0.6603 | 0.6963 | 0.7081 | 0.0480 | 2.02 | 4.10 | 1.79 |
| Main-118 (`118`) | Online LOO NLMS | `CoordDamp_CauchyNLL` | 0.8352 | 0.8337 | 0.6377 | 0.6650 | 0.6435 | 0.0480 | 1.68 | 2.59 | 1.87 |
| TE-131 (`131`) | CA-NeuralBTSP | `Resolvent_L2` | 0.8416 | 0.6496 | 0.5616 | 0.5383 | 0.5947 | 0.0160 | 0.60 | 1.30 | 0.55 |
| TE-131 (`131`) | CA-NeuralBTSP | `CoordDamp_CauchyNLL` | 0.8486 | 0.6712 | 0.5645 | 0.5499 | 0.5959 | 0.0145 | 0.55 | 1.16 | 0.54 |
| TE-131 (`131`) | NeuralBTSP | `Resolvent_L2` | 0.8610 | 0.6289 | 0.6427 | 0.5406 | 0.6800 | 0.0540 | 0.69 | 1.56 | 0.58 |
| TE-131 (`131`) | NeuralBTSP | `CoordDamp_CauchyNLL` | 0.8598 | 0.6454 | 0.6314 | 0.5477 | 0.6717 | 0.0511 | 0.65 | 1.44 | 0.58 |
| TE-131 (`131`) | Delta-Rule Control | `Resolvent_L2` | 0.8375 | 0.6460 | 0.5762 | 0.5193 | 0.6443 | 0.0223 | 0.69 | 1.42 | 0.57 |
| TE-131 (`131`) | Delta-Rule Control | `CoordDamp_CauchyNLL` | 0.8349 | 0.6613 | 0.5474 | 0.5296 | 0.5886 | 0.0186 | 0.60 | 1.14 | 0.54 |
| TE-131 (`131`) | Online LOO NLMS | `Resolvent_L2` | 0.7979 | 0.6340 | 0.5081 | 0.4887 | 0.5813 | 0.0201 | 0.69 | 1.43 | 0.55 |
| TE-131 (`131`) | Online LOO NLMS | `CoordDamp_CauchyNLL` | 0.7970 | 0.6437 | 0.4947 | 0.4974 | 0.5394 | 0.0169 | 0.60 | 1.23 | 0.51 |

- **Main-118 `CA-NeuralBTSP` refit reconciliation (`0.8513 / 16.25%` in Table II vs. `0.8499 / 15.53%` above):** Both tables aggregate across the exact same `117` rankable streams (excluding `Daphnet:S09R01E4`) for `pAUC@5%` and all `118` stream-averaged streams for `Test FPR` and `p95 FPR`. Table II merged `ca_neural_btsp_v2_archive118_real.csv` (seed 42) with earlier `tnnls_r2_multiseed_scale.csv` checkpoints (seeds 123, 456), whereas `run_cauchynll_scale_249.py` ran a fresh paired 3-seed Phase-1 refit so `Resolvent_L2` and `CoordDamp_CauchyNLL` score identical residuals. That refit shifts `SMAP:G-7` from `16.22%` to `15.40%` (`Daphnet:S05R02E1` `16.41%` -> `16.28%`), moving the 118-stream linear p95 (`0.85 * rank_7 + 0.15 * rank_6`) from `16.25%` to `15.53%` (`-0.0014` `pAUC@5%`).

### 11.4 Unsupervised `BinPCA` Specification & Multi-Domain Tables (`scripts/run_binary_channel_ablation.py`)

- **Exact `fit_binary_compressor` & `transform_array` rule (fitted strictly on $\mathcal{X}_{\mathrm{tr}}$ in `float64`):**
  1. Compute exact `{0, 1}` mask `is_01 = all((x == 0.0) | (x == 1.0)) & ~all(x == 1.0)` (no float tolerance; all-ones excluded).
  2. If `sum(is_01) >= 3`: `is_active_bin = is_01 & (n_uniq == 2)` and `is_const_zero = is_01 & (n_uniq == 1)` (nonzero constant analog, all-ones, and non-`{0, 1}` columns remain intact). Otherwise (e.g., pre-standardized HAI 22.04): `is_active_bin = (n_uniq == 2)` and `is_const_zero = (n_uniq == 1) & (|x[0,j]| < 1e-12)`. If no columns remain outside `is_active_bin | is_const_zero`, `keep_all01` falls back to `~is_const_zero`, then all columns.
  3. PCA runs only when `n_active_bin >= 3`: standardize active flags on $\mathcal{X}_{\mathrm{tr}}$ (`ddof=0`, `sd < 1e-12 -> 1.0`), compute sample covariance `(bc.T @ bc) / max(1, N - 1)`, filter positive eigenvalues `> 1e-12` (avoiding `0/0`), compute $R_{\mathrm{eff}} = (\sum \lambda_i)^2 / \sum \lambda_i^2$, $m = \max(1, \min(|\mathrm{pos}|, \lceil R_{\mathrm{eff}} \rceil))$, and project without whitening (`z_pca = bc @ eigvecs[:, :m]`). Otherwise `m = 0` (`BinPCA_Active` is a no-op; `BinPCA_All01` retains only `keep_all01` without appending PCA coordinates).
  4. `BinPCA_All01` (referred to as `BinPCA` in the main text) discards training-constant-zero flags upstream (so dormant flags activating only in test are unseen) and retrains Phase 1, Phase 2, score heads, and $\tau_{99.5}$ from scratch. `BinExog_ScoreCont` keeps the raw-trained predictor and restricts Stage-2 scoring to `keep_all01`.
- **SMAP+MSL (`n = 53`, `reports/ablation_binary_compress_smap_msl.{csv,json}`, 3 seeds):**

| Predictor | Head | Arm | Mean $K_{\mathrm{in}}$ / $K_{\mathrm{sc}}$ | pAUC@5% | pAUC@1% | Early-64 | ER | Point F1 | Test FPR (%) | p95 FPR (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CA-NeuralBTSP | `Resolvent_L2` | `Raw` | 32.4 / 32.4 | 0.9056 | 0.7185 | 0.8060 | 0.7505 | 0.0510 | 5.26 | 24.84 |
| CA-NeuralBTSP | `Resolvent_L2` | `BinExog_ScoreCont` | 32.4 / 1.0 | 0.9536 | 0.8383 | 0.8083 | 0.7579 | 0.1350 | 6.47 | 35.42 |
| CA-NeuralBTSP | `Resolvent_L2` | `BinPCA_Active` | 27.0 / 27.0 | 0.9210 | 0.7290 | 0.8273 | 0.7631 | 0.0599 | 4.41 | 25.09 |
| CA-NeuralBTSP | `Resolvent_L2` | `BinPCA_All01` | 8.2 / 8.2 | 0.9276 | 0.7156 | 0.8345 | 0.7830 | 0.0557 | 4.86 | 21.73 |
| CA-NeuralBTSP | `CoordDamp_CauchyNLL` | `Raw` | 32.4 / 32.4 | 0.8825 | 0.6472 | 0.7765 | 0.6688 | 0.0489 | 3.55 | 7.85 |
| CA-NeuralBTSP | `CoordDamp_CauchyNLL` | `BinExog_ScoreCont` | 32.4 / 1.0 | 0.9536 | 0.8384 | 0.8089 | 0.7579 | 0.1351 | 6.46 | 35.42 |
| CA-NeuralBTSP | `CoordDamp_CauchyNLL` | `BinPCA_Active` | 27.0 / 27.0 | 0.8918 | 0.6818 | 0.8053 | 0.7285 | 0.0531 | 3.61 | 8.28 |
| CA-NeuralBTSP | `CoordDamp_CauchyNLL` | `BinPCA_All01` | 8.2 / 8.2 | 0.9057 | 0.7008 | 0.8129 | 0.7421 | 0.0548 | 3.52 | 6.62 |
| Delta-Rule Control | `Resolvent_L2` | `Raw` | 32.4 / 32.4 | 0.9141 | 0.7289 | 0.8067 | 0.7631 | 0.0457 | 1.23 | 1.94 |
| Delta-Rule Control | `Resolvent_L2` | `BinPCA_All01` | 8.2 / 8.2 | 0.9320 | 0.7409 | 0.8126 | 0.8333 | 0.0578 | 1.09 | 1.96 |
| Delta-Rule Control | `CoordDamp_CauchyNLL` | `Raw` | 32.4 / 32.4 | 0.8895 | 0.6911 | 0.7440 | 0.6887 | 0.0448 | 1.21 | 2.32 |
| Delta-Rule Control | `CoordDamp_CauchyNLL` | `BinPCA_All01` | 8.2 / 8.2 | 0.9045 | 0.6825 | 0.7902 | 0.7652 | 0.0547 | 1.11 | 1.97 |
| Online LOO NLMS | `Resolvent_L2` | `Raw` | 32.4 / 32.4 | 0.8550 | 0.6576 | 0.7591 | 0.6792 | 0.0258 | 1.19 | 1.91 |
| Online LOO NLMS | `Resolvent_L2` | `BinPCA_All01` | 8.2 / 8.2 | 0.8414 | 0.6229 | 0.7203 | 0.6887 | 0.0313 | 0.80 | 1.53 |
| Online LOO NLMS | `CoordDamp_CauchyNLL` | `Raw` | 32.4 / 32.4 | 0.8274 | 0.6149 | 0.6945 | 0.6667 | 0.0257 | 1.31 | 2.13 |
| Online LOO NLMS | `CoordDamp_CauchyNLL` | `BinPCA_All01` | 8.2 / 8.2 | 0.8155 | 0.6031 | 0.7161 | 0.6321 | 0.0267 | 0.84 | 1.97 |

- **Additional Mixed-Binary Domains (`G = 2`): HAI 22.04 (`K = 86 -> 63`, `7` active binary -> `m = 2` PCs, `18` const-zero dropped, `reports/ablation_binary_compress_hai.json`) and CICIDS (`n = 6`, `K = 72 -> 59`, `reports/ablation_binary_compress_cicids.json`):**

| Domain | Predictor | Head | Arm | $K_{\mathrm{in}}$ / $K_{\mathrm{sc}}$ | pAUC@5% | pAUC@1% | Early-64 | ER (or /58) | F1 | Test FPR (%) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HAI 22.04 | CA-NeuralBTSP | `Resolvent_L2` | `Raw` / `BinPCA_All01` | 86 / 63 | 0.8604 / 0.8685 | 0.6237 / 0.6354 | 0.7267 / 0.7428 | 37.7 / 39.7 | 0.022 / 0.021 | 0.46 / 0.47 |
| HAI 22.04 | CA-NeuralBTSP | `CoordDamp_CauchyNLL` | `Raw` / `BinPCA_All01` | 86 / 63 | 0.9113 / 0.9093 | 0.7094 / 0.7141 | 0.8094 / 0.8066 | 44.0 / 45.3 | 0.066 / 0.064 | 0.55 / 0.58 |
| HAI 22.04 | Delta-Rule Control | `Resolvent_L2` | `Raw` / `BinPCA_All01` | 86 / 63 | 0.8494 / 0.8539 | 0.6087 / 0.6315 | 0.7206 / 0.7369 | 36.7 / 38.7 | 0.033 / 0.032 | 0.42 / 0.43 |
| HAI 22.04 | Delta-Rule Control | `CoordDamp_CauchyNLL` | `Raw` / `BinPCA_All01` | 86 / 63 | 0.8918 / 0.8917 | 0.6883 / 0.6852 | 0.7831 / 0.7819 | 42.3 / 42.3 | 0.089 / 0.086 | 0.53 / 0.55 |
| HAI 22.04 | Online LOO NLMS | `Resolvent_L2` | `Raw` / `BinPCA_All01` | 86 / 63 | 0.8648 / 0.8624 | 0.6296 / 0.6252 | 0.7359 / 0.7272 | 37.0 / 37.0 | 0.032 / 0.032 | 0.49 / 0.49 |
| HAI 22.04 | Online LOO NLMS | `CoordDamp_CauchyNLL` | `Raw` / `BinPCA_All01` | 86 / 63 | 0.9028 / 0.9015 | 0.7014 / 0.6979 | 0.8175 / 0.8126 | 48.0 / 48.0 | 0.082 / 0.081 | 0.79 / 0.79 |
| CICIDS (`n=6`) | CA-NeuralBTSP | `Resolvent_L2` | `Raw` / `BinPCA_All01` | 72 / 59 | 0.2012 / 0.2057 | 0.0934 / 0.0611 | 0.0848 / 0.1296 | 0.120 / 0.075 | 0.001 / 0.003 | 0.85 / 0.60 |
| CICIDS (`n=6`) | CA-NeuralBTSP | `CoordDamp_CauchyNLL` | `Raw` / `BinPCA_All01` | 72 / 59 | 0.2567 / 0.2776 | 0.1287 / 0.0781 | 0.1612 / 0.2054 | 0.131 / 0.077 | 0.004 / 0.004 | 0.45 / 0.50 |
| CICIDS (`n=6`) | Delta-Rule Control | `Resolvent_L2` | `Raw` / `BinPCA_All01` | 72 / 59 | 0.1988 / 0.2278 | 0.0905 / 0.0909 | 0.0826 / 0.1388 | 0.140 / 0.115 | 0.001 / 0.003 | 1.06 / 0.82 |
| CICIDS (`n=6`) | Delta-Rule Control | `CoordDamp_CauchyNLL` | `Raw` / `BinPCA_All01` | 72 / 59 | 0.2605 / 0.2956 | 0.1157 / 0.1138 | 0.1685 / 0.2235 | 0.100 / 0.119 | 0.004 / 0.004 | 0.52 / 0.53 |
| CICIDS (`n=6`) | Online LOO NLMS | `Resolvent_L2` | `Raw` / `BinPCA_All01` | 72 / 59 | 0.2415 / 0.2592 | 0.0795 / 0.0855 | 0.1691 / 0.1867 | 0.050 / 0.058 | 0.007 / 0.006 | 0.43 / 0.39 |
| CICIDS (`n=6`) | Online LOO NLMS | `CoordDamp_CauchyNLL` | `Raw` / `BinPCA_All01` | 72 / 59 | 0.2862 / 0.2992 | 0.1636 / 0.1668 | 0.2124 / 0.2241 | 0.100 / 0.096 | 0.010 / 0.010 | 0.36 / 0.34 |

## 12. Real-World Recurring-Regime 23-Episode Roster & Third-Pass Audit Provenance

### 12.1 Complete 23-Episode Real-World Recurring-Regime Roster (`scripts/tnnls_r10_review/eval_real_recurring_regimes.py`)

- **Saved artifacts:** `reports/tnnls_r10_real_recurring_regimes.csv` (`483` rows = `23` episodes $\times$ `3` seeds `{42, 123, 456}` $\times$ `7` models) and `reports/tnnls_r10_real_recurring_regimes.json` (manifest, summaries, paired Wilcoxon tests, and causality audit `max_prefix_diff = 0.0`).
- **Exact 14-file reconciliation across both tracks (`12 + 11 - 9 = 14` distinct source files):**
  - *Track 1 (`native_continuous`, 12 episodes, 12 unique files):* `4` HAI (`train1,2,3,5`), `5` SMD (`machine-1-8, 2-2, 2-4, 2-5, 3-10`), `1` Daphnet (`S05R02E0_test`), `1` OPPORTUNITY (`S1-ADL2_test`), `1` GECCO (`water_quality_train`).
  - *Track 2 (`real_block_spliced`, 11 episodes, 11 unique files):* `7` non-HAI excursions from Track 1 (`4` SMD dropping `m2-2` whose return drifts to `shift_raw_ret = 3.42 > shift_raw_b = 2.63`, plus Daphnet, OPPORTUNITY, GECCO) trimming the opening `150`-step gradual return ramp (`[r0:r0+150)`) plus `4` HAI hardware PLC Auto/Manual runs (`train2,3,4,6`).
  - *Shared files (`9`):* `7` non-HAI files (identical `X_tr..B` spans) plus `2` HAI files (`train2.csv`, `train3.csv`) drawn from completely disjoint timestamp spans (`train2`: `[166730:171206)` vs. `[22215:28265)`; `train3`: `[28800:33511)` vs. `[58190:64240)`). Track-1-only (`3`): `HAI train1.csv, train5.csv`, `SMD machine-2-2_train.csv`. Track-2-only (`2`): `HAI train4.csv, train6.csv`.
- **Regime selection & diagnostic disclosures:**
  - All `23` index tuples are hardcoded in `build_episode_roster()` (`L109--145`), strictly verified zero-anomaly (`_verify_zero_anomalies`) and sample-disjoint with `ISO_GAP = 64` steps between `X_tr`, `X_sel`, `X_q`, `X_cal`, and `A0` (`build_episode_blocks`, `L210--285`).
  - *Track 1 (no mode labels):* `HAI P2_ManualGO == 0` throughout all four Track 1 HAI spans, and mTSBench CSVs for SMD, Daphnet, OPPORTUNITY, and GECCO contain only numeric sensors plus `timestamp`/`is_anomaly`. Regimes are verified model-blind by a frozen Leave-One-Out Ridge cross-sensor criterion (`_loo_ridge_diagnostics`, $\alpha = 10^{-2}$, $\tau_{99.5}$ on `X_cal`: `ridge_fpr_b = 0.227--0.964` dropping to `ridge_fpr_ret100 = 0.000--0.390`) and active-channel standardized shift (`shift_raw_b = 1.38--13.02`, `shift_asinh_b = 0.74--1.79`).
  - *Track 2 HAI pre-Manual `Ret-A` disclosure & `train2` LOO-Ridge note:* The four HAI switches are grounded in hardware PLC Auto/Manual flags (`P2_AutoGO`, `P2_ManualGO`, `P2_MASW`, `P2_ATSW_Lamp`, `P2_MASW_Lamp`), with `B` (`1,200` steps) starting at the exact Auto$\to$Manual flip (`shift_raw_b = 106.72--198.01`, `Frozen_Ref B_FPR = 100.0%`). Because HAI Manual runs last `6,849--7,445` s (~2 h), `Ret-A` (`1,000` steps) is not taken post-Manual; it is a strictly disjoint unused Auto block *immediately preceding* the Manual flip (`[b0+64 : b_blk0)`), separated from `A0` by a `64`-step gap and spliced after `B` in `[A0 | B | Ret-A]`. On `HAI_spl_train2_AM`, `ridge_fpr_b = 0.000` solely because a calibration spike lifted LOO-Ridge $\tau_{99.5} = 24.25 > \max_B 23.33$, while `shift_raw_b = 169.58` and `Frozen_Ref B_FPR = 100.0%`.

| Track | Dataset | Recording / Stream ID (`source_file`, $K$) | Selection Criterion | Calibration Interval (`X_tr` / `X_cal`) | Regime A/B/A Boundaries (Eval Interval) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Track 1 (Native) | HAI 22.04 | `HAI_nat_train1` (`train1.csv`, $K=86$) | LOO-Ridge + raw shift (`ridgeB=0.954`, `R100=0.200`, `rawB=1.88`) | `tr=[48000:49141)` / `cal=[49893:50431)` | `A0=[50495:50800)`, `B=[50800:53000)`, `RetA=[53000:54000)` |
| Track 1 (Native) | HAI 22.04 | `HAI_nat_train2` (`train2.csv`, $K=86$) | LOO-Ridge + raw shift (`ridgeB=0.548`, `R100=0.000`, `rawB=3.90`) | `tr=[166730:167752)` / `cal=[168504:168985)` | `A0=[169049:169330)`, `B=[169330:170206)`, `RetA=[170206:171206)` |
| Track 1 (Native) | HAI 22.04 | `HAI_nat_train3` (`train3.csv`, $K=86$) | LOO-Ridge + raw shift (`ridgeB=0.585`, `R100=0.030`, `rawB=1.38`) | `tr=[28800:30203)` / `cal=[30955:31616)` | `A0=[31680:32000)`, `B=[32000:32511)`, `RetA=[32511:33511)` |
| Track 1 (Native) | HAI 22.04 | `HAI_nat_train5` (`train5.csv`, $K=86$) | LOO-Ridge + raw shift (`ridgeB=0.227`, `R100=0.010`, `rawB=4.94`) | `tr=[106800:107881)` / `cal=[108633:109143)` | `A0=[109207:109500)`, `B=[109500:109980)`, `RetA=[109980:110980)` |
| Track 1 (Native) | SMD | `SMD_nat_m1_8` (`machine-1-8_train.csv`, $K=38$) | LOO-Ridge + raw shift (`ridgeB=0.956`, `R100=0.000`, `rawB=1.97`) | `tr=[500:1357)` / `cal=[2087:2491)` | `A0=[2555:2800)`, `B=[2800:3166)`, `RetA=[3166:4166)` |
| Track 1 (Native) | SMD | `SMD_nat_m2_2` (`machine-2-2_train.csv`, $K=38$) | LOO-Ridge + raw shift (`ridgeB=0.740`, `R100=0.020`, `rawB=2.63`) | `tr=[2000:2731)` / `cal=[3383:3727)` | `A0=[3791:4000)`, `B=[4000:5137)`, `RetA=[5137:6137)` |
| Track 1 (Native) | SMD | `SMD_nat_m2_4` (`machine-2-4_train.csv`, $K=38$) | LOO-Ridge + raw shift (`ridgeB=0.778`, `R100=0.000`, `rawB=1.53`) | `tr=[16500:17293)` / `cal=[17985:18359)` | `A0=[18423:18650)`, `B=[18650:18988)`, `RetA=[18988:19988)` |
| Track 1 (Native) | SMD | `SMD_nat_m2_5` (`machine-2-5_train.csv`, $K=38$) | LOO-Ridge + raw shift (`ridgeB=0.855`, `R100=0.390`, `rawB=1.92`) | `tr=[500:1357)` / `cal=[2087:2491)` | `A0=[2555:2800)`, `B=[2800:3104)`, `RetA=[3104:4104)` |
| Track 1 (Native) | SMD | `SMD_nat_m3_10` (`machine-3-10_train.csv`, $K=38$) | LOO-Ridge + raw shift (`ridgeB=0.964`, `R100=0.010`, `rawB=13.02`) | `tr=[16000:16731)` / `cal=[17383:17727)` | `A0=[17791:18000)`, `B=[18000:18978)`, `RetA=[18978:19978)` |
| Track 1 (Native) | Daphnet | `Daph_nat_S05R02E0` (`S05R02E0_test.csv`, $y=0$, $K=9$) | LOO-Ridge + raw shift (`ridgeB=0.825`, `R100=0.050`, `rawB=4.83`) | `tr=[22632:23363)` / `cal=[24015:24359)` | `A0=[24423:24632)`, `B=[24632:24884)`, `RetA=[24884:25884)` |
| Track 1 (Native) | OPPORTUNITY | `OPP_nat_S1_ADL2` (`S1-ADL2_test.csv`, $y=0$, $K=32$) | LOO-Ridge + raw shift (`ridgeB=0.562`, `R100=0.000`, `rawB=2.97`) | `tr=[13000:13731)` / `cal=[14383:14727)` | `A0=[14791:15000)`, `B=[15000:15607)`, `RetA=[15607:16607)` |
| Track 1 (Native) | GECCO | `GECCO_nat_train` (`water_quality_train.csv`, $K=9$) | LOO-Ridge + raw shift (`ridgeB=0.392`, `R100=0.270`, `rawB=1.44`) | `tr=[19000:19752)` / `cal=[20416:20771)` | `A0=[20835:21050)`, `B=[21050:21405)`, `RetA=[21405:22405)` |
| Track 2 (Spliced) | HAI 22.04 | `HAI_spl_train2_AM` (`train2.csv`, $K=86$) | PLC `P2_AutoGO`/`P2_ManualGO` flip @ `27065` (`rawB=169.58`, pre-B Auto `RetA`) | `tr=[22215:24015)` / `cal=[24767:25617)` | `A0=[25681:26001)`, `B=[27065:28265)`, `RetA=[26065:27065)` |
| Track 2 (Spliced) | HAI 22.04 | `HAI_spl_train3_AM` (`train3.csv`, $K=86$) | PLC `P2_AutoGO`/`P2_ManualGO` flip @ `63040` (`ridgeB=1.000`, `rawB=177.21`, pre-B Auto `RetA`) | `tr=[58190:59990)` / `cal=[60742:61592)` | `A0=[61656:61976)`, `B=[63040:64240)`, `RetA=[62040:63040)` |
| Track 2 (Spliced) | HAI 22.04 | `HAI_spl_train4_AM` (`train4.csv`, $K=86$) | PLC `P2_AutoGO`/`P2_ManualGO` flip @ `5785` (`ridgeB=0.939`, `rawB=106.72`, pre-B Auto `RetA`) | `tr=[935:2735)` / `cal=[3487:4337)` | `A0=[4401:4721)`, `B=[5785:6985)`, `RetA=[4785:5785)` |
| Track 2 (Spliced) | HAI 22.04 | `HAI_spl_train6_AM` (`train6.csv`, $K=86$) | PLC `P2_AutoGO`/`P2_ManualGO` flip @ `23433` (`ridgeB=0.999`, `rawB=198.01`, pre-B Auto `RetA`) | `tr=[18583:20383)` / `cal=[21135:21985)` | `A0=[22049:22369)`, `B=[23433:24633)`, `RetA=[22433:23433)` |
| Track 2 (Spliced) | SMD | `SMD_spl_m1_8` (`machine-1-8_train.csv`, $K=38$) | Same A/B as Track 1; drop 150-step ramp `[3166:3316)` (`ridgeB=0.956`, `R100=0.000`) | `tr=[500:1357)` / `cal=[2087:2491)` | `A0=[2555:2800)`, `B=[2800:3166)`, `RetA=[3316:4166)` |
| Track 2 (Spliced) | SMD | `SMD_spl_m2_4` (`machine-2-4_train.csv`, $K=38$) | Same A/B as Track 1; drop 150-step ramp `[18988:19138)` (`ridgeB=0.778`, `R100=0.000`) | `tr=[16500:17293)` / `cal=[17985:18359)` | `A0=[18423:18650)`, `B=[18650:18988)`, `RetA=[19138:19988)` |
| Track 2 (Spliced) | SMD | `SMD_spl_m2_5` (`machine-2-5_train.csv`, $K=38$) | Same A/B as Track 1; drop 150-step ramp `[3104:3254)` (`ridgeB=0.855`, `R100=0.000`) | `tr=[500:1357)` / `cal=[2087:2491)` | `A0=[2555:2800)`, `B=[2800:3104)`, `RetA=[3254:4104)` |
| Track 2 (Spliced) | SMD | `SMD_spl_m3_10` (`machine-3-10_train.csv`, $K=38$) | Same A/B as Track 1; drop 150-step ramp `[18978:19128)` (`ridgeB=0.964`, `R100=0.000`) | `tr=[16000:16731)` / `cal=[17383:17727)` | `A0=[17791:18000)`, `B=[18000:18978)`, `RetA=[19128:19978)` |
| Track 2 (Spliced) | Daphnet | `Daph_spl_S05R02E0` (`S05R02E0_test.csv`, $y=0$, $K=9$) | Same A/B as Track 1; drop 150-step ramp `[24884:25034)` (`ridgeB=0.825`, `R100=0.030`) | `tr=[22632:23363)` / `cal=[24015:24359)` | `A0=[24423:24632)`, `B=[24632:24884)`, `RetA=[25034:25884)` |
| Track 2 (Spliced) | OPPORTUNITY | `OPP_spl_S1_ADL2` (`S1-ADL2_test.csv`, $y=0$, $K=32$) | Same A/B as Track 1; drop 150-step ramp `[15607:15757)` (`ridgeB=0.562`, `R100=0.000`) | `tr=[13000:13731)` / `cal=[14383:14727)` | `A0=[14791:15000)`, `B=[15000:15607)`, `RetA=[15757:16607)` |
| Track 2 (Spliced) | GECCO | `GECCO_spl_train` (`water_quality_train.csv`, $K=9$) | Same A/B as Track 1; drop 150-step ramp `[21405:21555)` (`ridgeB=0.392`, `R100=0.010`) | `tr=[19000:19752)` / `cal=[20416:20771)` | `A0=[20835:21050)`, `B=[21050:21405)`, `RetA=[21555:22405)` |

*(Note: All intervals are 0-indexed half-open `[start:end)`. Full `X_sel` and `X_q` intervals sit chronologically between `X_tr` and `X_cal` with exact `64`-step isolation gaps on all 23 episodes, deterministically computed by `build_episode_blocks` in `eval_real_recurring_regimes.py:210--250`.)*

### 12.2 Active Parameter Count Breakdown & Pooled-35 Table IV Mean Reconciliation

In both `TwoPopNeuralBTSPModel` (`src/models/neural_btsp.py:492--497`) and `CellAutonomousNeuralBTSPModel` (`src/models/ca_neural_btsp.py:263--268`), `logit_lam_d` has shape `(K,)` (sensor-specific), `logit_lam_e` has shape `(24,)` = `(d_ca3,)` (feature-specific), and `logit_lam_p` and `raw_rho` are shared scalars `()`. Only `raw_eta` ($\eta \to \eta_k$) and `raw_theta` ($\theta_{\mathrm{plat}} \to \alpha_{\theta,k}$) expand from `()` to `(K,)`, explaining the exact $+2(K - 1)$ active parameter difference (`14,356` vs. `14,526` at $K = 86$; `6,388` vs. `6,462` at $K = 38$). Because `CellAutonomousNeuralBTSPModel` wraps `self.backbone = TwoPopNeuralBTSPModel(...)`, naive `sum(p.numel() for p in ca.parameters())` includes $K + 28$ unused frozen `backbone.*` Phase-2 scalars (`14,640` at $K = 86$); `ca.param_count()` (`ca_neural_btsp.py:276--279`) and all benchmark tables report active parameters only.

| Component ($d_{\mathrm{node}} = 16, d_{\mathrm{ca3}} = 24, K \ge 2$) | NeuralBTSP shape (numel at $K=86$ / $38$) | CA-NeuralBTSP active shape (numel) | Active Diff |
| :--- | :--- | :--- | :---: |
| Phase-1 backbone (`ch_emb`, `mix_w`, `node_mlp`, `ca3_mlp`, `w_base`, `b_base`) | $K^2 + 41K + 3{,}320$ (`14,242` / `6,322`) | identical (`backbone.*`) | `0` |
| `logit_lam_d` ($\lambda_{d,k}$) | `(K,)` (`86` / `38`) | `(K,)` (`86` / `38`) | `0` |
| `logit_lam_p` ($\lambda_p$) | `()` (`1` / `1`) | `()` (`1` / `1`) | `0` |
| `logit_lam_e` ($\boldsymbol{\lambda}_e$) | `(24,)` (`24` / `24`) | `(24,)` (`24` / `24`) | `0` |
| `raw_eta` ($\eta / \eta_k$) | `()` (`1` / `1`) | `(K,)` (`86` / `38`) | `+(K-1)` (`+85` / `+37`) |
| `raw_theta` ($\theta_{\mathrm{plat}} / \alpha_{\theta,k}$) | `()` (`1` / `1`) | `(K,)` (`86` / `38`) | `+(K-1)` (`+85` / `+37`) |
| `raw_rho` ($\rho$) | `()` (`1` / `1`) | `()` (`1` / `1`) | `0` |
| **Active Total** | $K^2 + 42K + 3{,}348$ (**`14,356`** / **`6,388`**) | $K^2 + 44K + 3{,}346$ (**`14,526`** / **`6,462`**) | **`+2(K-1)` (`+170` / `+74`)** |

- **Table IV Pooled-35 stream-averaged `Params`:** Across the 35 Pooled-35 streams ($K \in [9, 38]$, $\bar{K} = 1014/35 = 28.9714$, $\overline{K^2} = 32634/35 = 932.4$), stream-averaged active counts are $932.4 + 42\bar{K} + 3{,}348 = 5{,}497.20 \to 5{,}497$ (`NeuralBTSP`), $932.4 + 44\bar{K} + 3{,}346 = 5{,}553.14 \to 5{,}553$ (`CA-NeuralBTSP`), and $5{,}553.14 - 24 = 5{,}529.14 \to 5{,}529$ (`w/o Eligibility Traces`, excluding `logit_lam_e` from active trained parameters).

### 12.3 `w/o asinh` & `w/o Eligibility Traces` Retraining Provenance (`scripts/tnnls_r10_review/eval_missing_ablations.py`)

- **Saved artifacts:** `reports/tnnls_r10_missing_ablations.csv` (`315` rows = `35` streams $\times$ `3` seeds $\times$ `3` arms) and `reports/tnnls_r10_missing_ablations.json` (`CA_Canonical` bit-matches `btsp_postfix_table4_hsig.csv` `CA_Full` to $\le 8.9 \times 10^{-16}$ across all 105 runs).
- **`w/o asinh (Linear z-Score)` (`CA_NoAsinh`):** Retrained **100% from scratch across every stage** (zero `asinh` checkpoint reuse): fresh `_LinearZScoreBackbone` (`y_ec3 = x_seq`, identical `1e-4` std floor) trains Phase 1 for `30` epochs (`p1_val_mse` differs from `CA_Canonical` on `105/105` runs, median `0.324` vs. `0.114`), re-encodes all five blocks and $\sigma_{\mathrm{nom}}$, retrains Phase-2 BPTT (`45` epochs), and refits $\mathbf{W}_d$ and $\tau_{99.5}$ from scratch.
- **`w/o Eligibility Traces (\lambda_e = 0)` (`CA_NoElig`):** Shares the frozen `asinh` Phase-1 checkpoint with `CA_Canonical` (`max |p1_val_mse diff| == 0.0` across all 105 runs), retrains Phase-2 BPTT with `lam_e` clamped to `0.0` (`logit_lam_e` omitted from trained parameters, yielding `5,529` active params), and refits $\mathbf{W}_d$ and $\tau_{99.5}$.
- **Complete 19-row Table IV Phase-1 audit:** Four rows retrain Phase 1 from scratch (`Linear Peer Encoder`, `w/o Peer-Only Mask`, `CA w/o Peer-Only Mask`, and `w/o asinh`); the remaining 15 rows share the canonical frozen `asinh` Phase-1 checkpoints.
- **Learned Slow-Error Gate Parameters & Transient-Spike Spillover (`diag2_transient_gate_probe` in `reports/tnnls_r10_missing_ablations.json`):** Across 18 synthetic transient-spike cells (`L in {1, 2, 4, 8, 16, 32}`, `A in {3.0, 6.0, 10.0}`, 10 seeds), Phase-2 relative loss (Eq. (4)) rewards lowering healthy online error rather than preserving transient disturbances, driving `CA_Canonical` to fast decay (`learned_lam_d_mean = 0.3652 +/- 0.0037`), low threshold (`learned_theta_mean = 0.1329 +/- 0.0105`), elevated resting gate (`resting_g_plat_mean = 0.4534 +/- 0.0173`), and high rate (`learned_eta_mean = 0.4199 +/- 0.0019`). On single-step transients (`L = 1`), `g_plat` opens to `0.9865` on step 1 (`transient_g_plat_max = 0.9980`), yielding `1.86%` vs. `1.80%` 50-step spillover FPR against the retrained gate-free ablation (`p_raw = 0.547`, `dw_fro = 1.945` vs. `1.811`).

### 12.4 SMAP/MSL Upstream Scaling Sensitivity Across Preprocessing Floors (`0.01` vs. `10^{-4}`)

The `15` affected point-fault streams reflect the conservative Stage-1 static floor (`0.01`). Under the implemented two-stage online pipeline (`a_1 * a_2 = max(sd_tail_raw, 1e-4 * a_1)`), Stage 2 algebraically cancels Stage 1's `0.01` floor on all five low-variance non-constant streams (`MSL:P-14`, `SMAP:D-5, E-6, D-4, G-4`), so only the `10` constant streams trigger Stage-2 clamping (`11` under a single-stage raw `10^{-4}` floor including `MSL:P-14`). Zero of `15` contextual (`min sd_fit = 0.1436`) and zero of `2` mixed (`min sd_fit = 0.1737`) streams hit either floor.

| Floor Criterion (Channel 0) | Point (`n=36`) | Contextual (`n=15`) | Mixed (`n=2`) | Unaffected (`n_pt / n_all`) | CA-Resolvent PT `pAUC@5%` (FPR) | CA-Resolvent ALL `pAUC@5%` (FPR) | FCF PT `pAUC@5%` (FPR) | FCF ALL `pAUC@5%` (FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Stage-1 (`sd_fit < 0.01`) | 15 (10 const + 5 low-var) | 0 | 0 | `21 / 38` | `0.953` (`0.52%`) | `0.884` (`0.94%`) | `0.951` (`1.12%`) | `0.910` (`1.29%`) |
| Single-stage online (`raw sd_fit < 1e-4`) | 11 (10 const + `MSL:P-14`) | 0 | 0 | `25 / 42` | `0.958` (`4.31%`) | `0.893` (`3.15%`) | `0.936` (`3.79%`) | `0.905` (`2.86%`) |
| Implemented Stage-2 (`sd2 < 1e-4`) | 10 (10 const only) | 0 | 0 | `26 / 43` | `0.957` (`4.20%`) | `0.894` (`3.11%`) | `0.938` (`4.04%`) | `0.907` (`3.04%`) |

### 12.5 Per-Dataset Paired Return-FPR Breakdown (`reports/tnnls_r10_real_recurring_regimes.csv`)

Seed-averaged first-100-step return-to-A FPR (`return_a_burst100_fpr`, %) per dataset across Track 1 (`native_continuous`, `n = 12` episodes) and Track 2 (`real_block_spliced`, `n = 11` sharp switches), together with paired reductions `BD - CA` (`Bounded Delta-Rule Control` minus `CA-NeuralBTSP`) and `BD - PerCh` (`Bounded Delta-Rule Control` minus `Bounded Delta-Rule + Per-Sensor Comp.`) in percentage points (pp):

**Track 1 (`native_continuous`, `n = 12` episodes across `G = 5` datasets):**

| Dataset | `n` | CA-NeuralBTSP | B-Delta + PerCh | B-Delta + Shared | B-Delta Control | CA Single-Pop. | Online LOO NLMS | `BD - CA` (pp) | `BD - PerCh` (pp) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| HAI 22.04 | 4 | 0.00 | 0.00 | 0.33 | 0.42 | 0.00 | 0.00 | +0.42 | +0.42 |
| SMD | 5 | 1.40 | 0.87 | 2.47 | 4.87 | 3.73 | 7.00 | +3.47 | +4.00 |
| Daphnet | 1 | 0.00 | 0.00 | 2.00 | 1.00 | 3.67 | 11.00 | +1.00 | +1.00 |
| GECCO | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| OPPORTUNITY | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| **Episode Mean (`n=12`)** | **12** | **0.67** | **0.44** | **1.39** | **2.33** | **1.94** | **3.92** | **+1.67** | **+1.89** |
| **Dataset Macro (`G=5`)** | **5** | **0.48** | **0.37** | **1.16** | **1.46** | **1.68** | **3.80** | **+0.98** | **+1.08** |

- *Track 1 spread & exact tie-preserving Wilcoxon note:* `BD - CA` spans `0.00` to `+3.47` pp (`BD - PerCh`: `0.00` to `+4.00` pp); episode-level wins/ties/losses vs. `B-Delta Control`: `CA` `6/5/1` (`-1.00` to `+10.00` pp), `PerCh` `7/5/0` (`0.00` to `+10.00` pp). SMD carries most of the native gain. Because 3-seed first-100-step FPRs are exact multiples of `1/300`, `SMD_nat_m2_5` (`CA` `18/300 = 0.06` vs. `B-Delta` `15/300 = 0.05`, exact diff `+3/300`) ties `Daph_nat_S05R02E0` (`-3/300`) and `SMD_nat_m3_10` (`-3/300`); evaluating Wilcoxon on exact rational counts (avoiding float64 `0.06 - 0.05 = 0.009999999999999995 < 0.01` tie-breaking) yields `p_raw = 0.0625` (`0.063`) for `CA` vs. `B-Delta` (vs. `0.03125` unrounded), `p_raw = 0.015625` (`0.016`, unchanged) for `PerCh` vs. `B-Delta`, and `p_raw = 0.71875` (`0.719`, vs. `0.84375` unrounded) for `Shared` vs. `B-Delta`. Track 2 Wilcoxon `p_raw` values are identical under exact and float64 arithmetic (`CA` `0.0195`, `PerCh` `0.0078`, `Shared` `0.5313`).

**Track 2 (`real_block_spliced`, `n = 11` sharp switches across `G = 5` datasets):**

| Dataset | `n` | CA-NeuralBTSP | B-Delta + PerCh | B-Delta + Shared | B-Delta Control | CA Single-Pop. | Online LOO NLMS | `BD - CA` (pp) | `BD - PerCh` (pp) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| HAI 22.04 | 4 | 0.08 | 0.67 | 7.83 | 7.58 | 3.08 | 1.00 | +7.50 | +6.92 |
| SMD | 4 | 0.67 | 0.67 | 0.50 | 2.00 | 1.42 | 3.50 | +1.33 | +1.33 |
| Daphnet | 1 | 4.67 | 3.00 | 3.67 | 4.00 | 8.67 | 9.00 | -0.67 | +1.00 |
| GECCO | 1 | 0.00 | 1.00 | 4.33 | 1.67 | 1.00 | 1.00 | +1.67 | +0.67 |
| OPPORTUNITY | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| **Episode Mean (`n=11`)** | **11** | **0.70** | **0.85** | **3.76** | **4.00** | **2.52** | **2.55** | **+3.30** | **+3.15** |
| **Dataset Macro (`G=5`)** | **5** | **1.08** | **1.07** | **3.27** | **3.05** | **2.83** | **2.90** | **+1.97** | **+1.98** |

- *Track 2 spread:* `BD - CA` spans `-0.67` to `+7.50` pp (`BD - PerCh`: `0.00` to `+6.92` pp; on Daphnet `CA` `4.67%` > `B-Delta` `4.00%`, yet still beats `CA Single-Pop.` `8.67%` and `NLMS` `9.00%`); episode-level W/T/L vs. `B-Delta Control`: `CA` `7/2/2` (`-0.67` to `+10.00` pp), `PerCh` `8/3/0` (`0.00` to `+9.33` pp). Per-sensor competition lowers the mean burst in `3/5` datasets on Track 1 (`GECCO`/`OPPORTUNITY` tied) and `4/5` on Track 2 (`OPPORTUNITY` zero under every adaptive model), with SMD leading native gains and HAI leading sharp-switch gains.

## 13. Controlled Transition-Fault Visibility Audit (`scripts/eval_transition_fault_visibility.py`)

- **Saved artifacts:** `scripts/eval_transition_fault_visibility.py` (`708` LOC) and `reports/transition_fault_visibility.csv` (`774` rows = `180` Track S + `594` Track R; zero NaNs in core columns).
- **Causality, parity, & timing verification:** `+100` future-shock causality `max_prefix_diff = 0.0` across all 6 models on both Track S (`t_cut = 2825`) and Track R (`SMD_spl_m1_8`, `t_cut = r_off + 25`); stock `score_block` parity `0.0`; matched healthy-return `H100%` parity against `btsp_postfix_switching_companions.json`, `btsp_t3_switching_seeded.json`, and `tnnls_r10_real_recurring_regimes.csv` is exact `0.00e+00` on all `11/11` overlapping model-track anchors. Wall time: `1936.6 s` (`causality = 63.8 s`, `Track_S = 436.3 s`, `Track_R = 1427.4 s` on RTX 5090 + i9-14900KF).
- **Protocol:** Models (`CA-NeuralBTSP`, `B-Delta + PerCh`, `H_sig-Clip`, `CA Single-Pop.`, `B-Delta Control`, `Online LOO NLMS`), covariance filters, and $\tau_{99.5}$ cutoffs are frozen before test. Each injection condition (`Healthy`, `Pre`, `During`, `Post`) runs an independent causal rollout from the same frozen checkpoint (zero cross-window contamination, verified `0.0` prefix diff prior to each fault onset).
  - *Track S (`A->B->C->A`, `n = 10` seeds, `K = 8`, `t_ret = 2800`):* 50-step faults at `Pre [2650, 2700)`, `During [2800, 2850)`, `Post [2900, 2950)`. Specs: `S_std` (`ch3 +1.5, ch5 -1.3, ch6 +1.1`, matching the Section 5.2 moderate fault), `S_mod` (`0.5x`: `+0.75, -0.65, +0.55`), `S_adv_C` (`ch3 -1.5, ch5 -1.3, ch6 +1.1`, all three channels aligned with the just-left Regime C).
  - *Track R (Real Track-2 sharp switches, `n = 11` episodes across 5 datasets, 3 seeds `{42, 123, 456}`):* Deterministic `X_tr`-only selection of the median-variance active continuous channel `k*` (`sd_tr > 1e-3`, `> 2` unique values): `HAI train2/3/6: ch21 (P1_LCV01Z, sd = 2.45 / 2.04 / 1.39)`, `HAI train4: ch19 (P1_FT03Z, sd = 4.96)`, `SMD m1_8/m2_4/m2_5/m3_10: ch30/2/19/14 (sd = 0.0557 / 0.0487 / 0.0295 / 0.0355)`, `Daphnet: ch0 (ankle_horiz_fwd, sd = 9.01)`, `OPPORTUNITY: ch23 (R-SHOE Body_Ay, sd = 114)`, `GECCO: ch0 (Tp, sd = 0.114)`. Independent 50-step single-channel offsets at `Pre [t_ret - 100, t_ret - 50)`, `During [t_ret, t_ret + 50)`, `Post [t_ret + 50, t_ret + 100)` at `R_3x` (`+3.0 sd`), `R_4x` (`+4.0 sd`), and `R_4x_neg` (`-4.0 sd`).
- **Metric definitions:** `H100%` = healthy return first-100-step FPR; `H50Ep%` = % of matched fault-free `[t_ret, t_ret + 50)` windows raising $\ge 1$ false alarm; `Pre/Dur/Pst ER%` = event recall at frozen $\tau_{99.5}$; `J` = net excess detection `DurER - H50Ep%` (pp); `DurDl` = mean delay (steps over caught faults); `H50Pk / PrePk / DurPk` = peak `s_t / tau_99.5`; `D/H50` = peak during-fault / peak matched-healthy ratio; `D/Pre` = during / pre peak ratio (attenuation check); `pAUC5` = per-episode event `pAUC@5%` vs. matched 100-step healthy return; `ChAUC` = cohort event-peak AUROC (`DurPk` vs. `H50Pk`).

### 13.1 Track S Summary (`n = 10` seeds; all `PreDl = DurDl = PstDl = 0.00` steps)

| Spec | Model | H100% | H50Ep% | Pre / Dur / Pst ER% | `J` (pp) | H50Pk | PrePk | DurPk | `D/H50` | `D/Pre` | `pAUC5` | `ChAUC` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `S_std` | **CA-NeuralBTSP** | 0.70 | 50.0 | 100 / 100 / 100 | +50.0 | 0.98 | 2.94 | 3.73 | **3.88** | 1.34 | **1.000** | **1.000** |
| `S_std` | **B-Delta + PerCh** | 0.80 | 40.0 | 100 / 100 / 100 | +60.0 | 0.93 | 2.53 | 3.06 | **3.34** | 1.27 | **1.000** | **1.000** |
| `S_std` | **H_sig-Clip** | 0.70 | 40.0 | 100 / 100 / 100 | +60.0 | 0.98 | 2.66 | 3.29 | **3.43** | 1.28 | **1.000** | **1.000** |
| `S_std` | CA Single-Pop. | 3.80 | 100.0 | 100 / 100 / 100 | 0.0 | 4.66 | 3.06 | 5.41 | 1.17 | 1.78 | 0.960 | 0.760 |
| `S_std` | B-Delta Control | 10.20 | 100.0 | 100 / 100 / 100 | 0.0 | 3.58 | 2.78 | 4.21 | 1.20 | 1.55 | 0.940 | 0.640 |
| `S_std` | Online LOO NLMS | 3.60 | 100.0 | 100 / 100 / 100 | 0.0 | 2.90 | 3.08 | 4.60 | 1.69 | 1.54 | 1.000 | 0.830 |
| `S_mod` | **CA-NeuralBTSP** | 0.70 | 50.0 | 80 / 100 / 90 | +50.0 | 0.98 | 1.51 | 2.14 | **2.22** | 1.59 | **1.000** | **0.990** |
| `S_mod` | **B-Delta + PerCh** | 0.80 | 40.0 | 70 / 100 / 90 | +60.0 | 0.93 | 1.35 | 1.85 | **2.00** | 1.53 | **1.000** | **0.940** |
| `S_mod` | **H_sig-Clip** | 0.70 | 40.0 | 70 / 100 / 90 | +60.0 | 0.98 | 1.39 | 1.95 | **2.02** | 1.56 | **1.000** | **0.930** |
| `S_mod` | CA Single-Pop. | 3.80 | 100.0 | 100 / 100 / 100 | 0.0 | 4.66 | 1.57 | 4.54 | **0.98** | 2.96 | 0.880 | **0.430** |
| `S_mod` | B-Delta Control | 10.20 | 100.0 | 100 / 100 / 100 | 0.0 | 3.58 | 1.48 | 3.37 | **0.96** | 2.44 | 0.860 | **0.390** |
| `S_mod` | Online LOO NLMS | 3.60 | 100.0 | 100 / 100 / 100 | 0.0 | 2.90 | 1.56 | 3.49 | 1.23 | 2.27 | 0.980 | 0.630 |
| `S_adv_C` | **CA-NeuralBTSP** | 0.70 | 50.0 | 100 / 100 / 100 | +50.0 | 0.98 | 1.97 | 2.57 | **2.72** | 1.40 | **1.000** | **1.000** |
| `S_adv_C` | **B-Delta + PerCh** | 0.80 | 40.0 | 100 / 100 / 100 | +60.0 | 0.93 | 1.76 | 2.23 | **2.49** | 1.39 | **1.000** | **1.000** |
| `S_adv_C` | **H_sig-Clip** | 0.70 | 40.0 | 100 / 100 / 100 | +60.0 | 0.98 | 1.87 | 2.39 | **2.57** | 1.41 | **1.000** | **1.000** |
| `S_adv_C` | CA Single-Pop. | 3.80 | 100.0 | 100 / 100 / 100 | 0.0 | 4.66 | 2.09 | 5.01 | 1.08 | 2.59 | 0.960 | 0.700 |
| `S_adv_C` | B-Delta Control | 10.20 | 100.0 | 100 / 100 / 100 | 0.0 | 3.58 | 1.89 | 3.79 | 1.09 | 2.20 | 0.880 | 0.620 |
| `S_adv_C` | Online LOO NLMS | 3.60 | 100.0 | 100 / 100 / 100 | 0.0 | 2.90 | 1.95 | 4.48 | 1.60 | 2.44 | 1.000 | 0.810 |

- *Track S paired Wilcoxon (`n = 10`, two-sided):* Across `S_std`, `S_mod`, and `S_adv_C`, both `CA-NeuralBTSP` and `B-Delta + PerCh` significantly lift `D/H50` over `B-Delta Control`, `CA Single-Pop.`, and `Online LOO NLMS` (`p_raw = 0.0020` across 16 of 18 pairs, and on `S_adv_C` vs. `Online LOO NLMS` `p_raw = 0.0039` for `CA-NeuralBTSP` and `p_raw = 0.0137` for `B-Delta + PerCh`). On `S_mod`, uncompeted `CA Single-Pop.` (`D/H50 = 0.98`, `ChAUC = 0.430`) and `B-Delta Control` (`0.96`, `0.390`) spike higher on fault-free returns than on during-return faults, whereas `CA-NeuralBTSP` and `B-Delta + PerCh` reach `pAUC@5% = 1.000` (`p_raw = 0.0156` vs. `B-Delta Control` `0.860`; `p_raw = 0.0312` `CA` vs. `CA Single-Pop.` `0.880`). `D/Pre >= 1.27` across all three specs confirms zero return-time attenuation.

### 13.2 Track R Summary (`n = 11` real Track-2 sharp switches, seed-averaged per episode before Wilcoxon)

| Spec | Model | H100% | H50Ep% | Pre / Dur / Pst ER% | `J` (pp) | DurDl | H50Pk | PrePk | DurPk | `D/H50` | `D/Pre` | `pAUC5` | `ChAUC` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `R_4x` | **CA-NeuralBTSP** | 0.70 | 24.2 | 51.5 / 60.6 / 36.4 | **+36.4** | 3.62 | 0.87 | 1.16 | 1.12 | 1.32 | 1.03 | 0.952 | 0.702 |
| `R_4x` | **B-Delta + PerCh** | 0.85 | 51.5 | 66.7 / 87.9 / 39.4 | **+36.4** | 0.80 | 0.96 | 1.27 | 1.23 | 1.34 | 1.03 | 0.927 | 0.769 |
| `R_4x` | **H_sig-Clip** | 0.76 | 27.3 | 48.5 / 66.7 / 36.4 | **+39.4** | 3.75 | 0.86 | 1.14 | 1.11 | 1.32 | 1.04 | 0.952 | 0.711 |
| `R_4x` | CA Single-Pop. | 2.52 | 87.9 | 54.5 / 90.9 / 42.4 | +3.0 | 0.00 | 1.49 | 1.19 | 1.76 | 1.30 | 1.62 | 0.994 | 0.678 |
| `R_4x` | B-Delta Control | 4.00 | 81.8 | 72.7 / 90.9 / 45.5 | +9.1 | 3.20 | 1.63 | 1.38 | 1.91 | 1.33 | 1.59 | 0.945 | 0.620 |
| `R_4x` | Online LOO NLMS | 2.55 | 81.8 | 72.7 / 90.9 / 63.6 | +9.1 | 0.60 | 1.09 | 1.47 | 1.47 | 1.39 | 1.18 | 1.000 | 0.843 |
| `R_4x_neg` | **CA-NeuralBTSP** | 0.70 | 24.2 | 45.5 / 63.6 / 42.4 | **+39.4** | 0.00 | 0.87 | 1.07 | 1.14 | 1.32 | 1.10 | 0.982 | 0.694 |
| `R_4x_neg` | **B-Delta + PerCh** | 0.85 | 51.5 | 66.7 / 84.8 / 39.4 | **+33.3** | 1.20 | 0.96 | 1.17 | 1.27 | 1.36 | 1.11 | 0.976 | 0.860 |
| `R_4x_neg` | **H_sig-Clip** | 0.76 | 27.3 | 45.5 / 63.6 / 39.4 | **+36.4** | 0.29 | 0.86 | 1.05 | 1.16 | 1.35 | 1.11 | 0.982 | 0.727 |
| `R_4x_neg` | CA Single-Pop. | 2.52 | 87.9 | 42.4 / 87.9 / 42.4 | 0.0 | 0.00 | 1.49 | 1.08 | 1.65 | 1.17 | 1.60 | 0.939 | 0.570 |
| `R_4x_neg` | B-Delta Control | 4.00 | 81.8 | 69.7 / 90.9 / 45.5 | +9.1 | 0.00 | 1.63 | 1.26 | 1.87 | 1.27 | 1.61 | 0.952 | 0.603 |
| `R_4x_neg` | Online LOO NLMS | 2.55 | 81.8 | 63.6 / 81.8 / 45.5 | 0.0 | 0.00 | 1.09 | 1.29 | 1.48 | 1.40 | 1.28 | 0.964 | 0.752 |
| `R_3x` | **CA-NeuralBTSP** | 0.70 | 24.2 | 48.5 / 60.6 / 36.4 | **+36.4** | 3.62 | 0.87 | 1.09 | 1.06 | 1.24 | 1.03 | 0.921 | 0.686 |
| `R_3x` | **B-Delta + PerCh** | 0.85 | 51.5 | 66.7 / 69.7 / 36.4 | +18.2 | 0.78 | 0.96 | 1.20 | 1.17 | 1.26 | 1.02 | 0.927 | 0.752 |
| `R_3x` | **H_sig-Clip** | 0.76 | 27.3 | 45.5 / 66.7 / 36.4 | **+39.4** | 3.75 | 0.86 | 1.09 | 1.06 | 1.24 | 1.02 | 0.909 | 0.694 |
| `R_3x` | CA Single-Pop. | 2.52 | 87.9 | 51.5 / 90.9 / 36.4 | +3.0 | 0.00 | 1.49 | 1.12 | 1.71 | 1.24 | 1.63 | 0.988 | 0.645 |
| `R_3x` | B-Delta Control | 4.00 | 81.8 | 69.7 / 90.9 / 45.5 | +9.1 | 3.20 | 1.63 | 1.32 | 1.85 | 1.28 | 1.59 | 0.952 | 0.612 |
| `R_3x` | Online LOO NLMS | 2.55 | 81.8 | 54.5 / 90.9 / 54.5 | +9.1 | 0.60 | 1.09 | 1.36 | 1.39 | 1.32 | 1.20 | 0.982 | 0.785 |

**Sign-symmetric Track R (`+/-4.0 sd` averaged per episode, `n = 11`, $N = 66$ paired windows/model; promoted to Table V(a)):**

| Model | H100% | H50Ep% (`H-Win`) | Pre / Dur / Pst ER% | `D_net` (`J`, pp) | `Dl_raw` / `Dl_ep` | `D/H50` | `D/Pre` | `pAUC5` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **CA-NeuralBTSP** | 0.70 | 24.2 | 48.5 / 62.1 / 39.4 | **+37.9** | 0.76 / 3.56 | 1.32 | 1.06 | 0.967 |
| **B-Delta + PerCh** | 0.85 | 51.5 | 66.7 / 86.4 / 39.4 | **+34.8** | 1.00 / 0.96 | 1.35 | 1.07 | 0.952 |
| **H_sig-Clip** | 0.76 | 27.3 | 47.0 / 65.2 / 37.9 | **+37.9** | 0.93 / 3.75 | 1.33 | 1.07 | 0.967 |
| CA Single-Pop. | 2.52 | 87.9 | 48.5 / 89.4 / 42.4 | +1.5 | 0.00 / 0.00 | 1.23 | 1.61 | 0.967 |
| B-Delta Control | 4.00 | 81.8 | 71.2 / 90.9 / 45.5 | +9.1 | 1.60 / 1.60 | 1.30 | 1.60 | 0.948 |
| Online LOO NLMS | 2.55 | 81.8 | 68.2 / 86.4 / 54.5 | +4.5 | 0.32 / 0.30 | 1.40 | 1.23 | 0.982 |

*(Note on `Delay`: `Dl_raw` [reported in Table V(a), matching Section IV-D's per-caught-fault definition] averages steps from fault onset to first alarm over all detected runs [`41/66` CA, `57/66` PerCh, `43/66` `H_sig-Clip`, `59/66` Single-Pop., `60/66` B-Delta, `57/66` NLMS; median `0.0` for all six models]. `Dl_ep` averages episode means over episodes with $\ge 1$ detection [`8/11` CA & `H_sig-Clip`, `10/11` others], yielding `3.56 / 3.75` solely because `GECCO_spl_train` detects `1/6` run at delay `28.0`; all other CA detected runs fire at delay `0.0` [`37` runs] or `1.0` [`3` runs].)*

### 13.3 Exact $2 \times 2$ Paired Window Outcome Tables (`Both / Fault-only / Healthy-only / Neither`)

Binary indicator verification confirms `0/774` mismatches between `(healthy_ret50_fpr > 0)` and `(healthy_ret50_peak_norm > 1.0)` and `0/774` mismatches between `(dur_er == 1)` and `(dur_peak_norm > 1.0)`. On every model and split below, `(Fault-only - Healthy-only) / N` matches $D_{\mathrm{net}}$ to `< 1e-14`.

**Track R Paired Windows (`+/-4.0 sd` pooled `N = 66`; per-spec `R_4x`, `R_4x_neg`, `R_3x` each `N = 33`):**

| Split (`N`) | Model | Both (`1,1`) | Fault-only (`1,0`) | Healthy-only (`0,1`) | Neither (`0,0`) | $D_{\mathrm{net}}$ (pp) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `+/-4 sd` (`66`) | **CA-NeuralBTSP** | 16 | **25** | **0** | 25 | **+37.88** |
| `+/-4 sd` (`66`) | **B-Delta + PerCh** | 32 | **25** | 2 | 7 | **+34.85** |
| `+/-4 sd` (`66`) | **H_sig-Clip** | 18 | **25** | **0** | 23 | **+37.88** |
| `+/-4 sd` (`66`) | CA Single-Pop. | 57 | 2 | 1 | 6 | +1.52 |
| `+/-4 sd` (`66`) | Bounded Delta-Rule | 54 | 6 | 0 | 6 | +9.09 |
| `+/-4 sd` (`66`) | Online LOO NLMS | 51 | 6 | 3 | 6 | +4.55 |
| `R_4x` (`33`) | CA / PerCh / `H_sig-Clip` | 8 / 16 / 9 | 12 / 13 / 13 | 0 / 1 / 0 | 13 / 3 / 11 | +36.36 / +36.36 / +39.39 |
| `R_4x` (`33`) | Single-Pop. / B-Delta / NLMS | 29 / 27 / 27 | 1 / 3 / 3 | 0 / 0 / 0 | 3 / 3 / 3 | +3.03 / +9.09 / +9.09 |
| `R_4x_neg` (`33`) | CA / PerCh / `H_sig-Clip` | 8 / 16 / 9 | 13 / 12 / 12 | 0 / 1 / 0 | 12 / 4 / 12 | +39.39 / +33.33 / +36.36 |
| `R_4x_neg` (`33`) | Single-Pop. / B-Delta / NLMS | 28 / 27 / 24 | 1 / 3 / 3 | 1 / 0 / 3 | 3 / 3 / 3 | 0.00 / +9.09 / 0.00 |
| `R_3x` (`33`) | CA / PerCh / `H_sig-Clip` | 8 / 14 / 9 | 12 / 9 / 13 | 0 / 3 / 0 | 13 / 7 / 11 | +36.36 / +18.18 / +39.39 |
| `R_3x` (`33`) | Single-Pop. / B-Delta / NLMS | 29 / 27 / 27 | 1 / 3 / 3 | 0 / 0 / 0 | 3 / 3 / 3 | +3.03 / +9.09 / +9.09 |

**Track S Paired Windows (`S_mod`, `S_std`, `S_adv_C`; `N = 10` seeds each, identical binary counts across all three specs):**

| Model | Both (`1,1`) | Fault-only (`1,0`) | Healthy-only (`0,1`) | Neither (`0,0`) | $D_{\mathrm{net}}$ (pp) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **CA-NeuralBTSP** | 5 | 5 | 0 | 0 | +50.0 |
| **B-Delta + PerCh** | 4 | 6 | 0 | 0 | +60.0 |
| **H_sig-Clip** | 4 | 6 | 0 | 0 | +60.0 |
| CA Single-Pop. | 10 | 0 | 0 | 0 | 0.0 |
| Bounded Delta-Rule | 10 | 0 | 0 | 0 | 0.0 |
| Online LOO NLMS | 10 | 0 | 0 | 0 | 0.0 |

### 13.4 Explicit Testing Families, Raw & Holm-Adjusted $p$-Values, Win/Tie/Loss, & 95% Bootstrap CIs

All $p$-values use exact two-sided tie-preserving paired Wilcoxon signed-rank tests (exact $2^{n_{\mathrm{nz}}}$ mid-rank permutation evaluated on exact integer multiples of $1/6$ on Track R to avoid IEEE 754 float64 ULP tie-breaking, as in Section 12.5), Holm--Bonferroni adjusted within each declared family. Bootstrap 95% CIs use `10,000` resamples (episode-level `ep-boot` and 5-dataset cluster-level `ds-cl` on Track R; seed-level on Track S).

| Family (`m`, Metric, $n$) | Comparison | Mean Diff | W / T / L | Paired Range | 95% Ep./Seed Boot CI | 95% Dataset-Clustered CI | $p_{\mathrm{raw}}$ | $p_{\mathrm{Holm}}$ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **R-Comp** ($m=2$, $D_{\mathrm{net}}$, $n=11$) | `CA-NeuralBTSP` vs. `CA Single-Pop.` | +36.36 pp | 6 / 5 / 0 | [0.0, +100.0] | [+15.15, +57.58] | [+6.67, +51.52] | 0.03125 | 0.06250 |
| **R-Comp** ($m=2$, $D_{\mathrm{net}}$, $n=11$) | `B-Delta + PerCh` vs. `Bounded Delta-Rule` | +25.76 pp | 6 / 4 / 1 | [-16.67, +66.67] | [+9.09, +42.42] | [-6.67, +36.67] | 0.03125 | 0.06250 |
| **R-CA** ($m=3$, $D_{\mathrm{net}}$, $n=11$) | `CA-NeuralBTSP` vs. `CA Single-Pop.` | +36.36 pp | 6 / 5 / 0 | [0.0, +100.0] | [+15.15, +57.58] | [+6.67, +51.52] | 0.03125 | 0.09375 |
| **R-CA** ($m=3$, $D_{\mathrm{net}}$, $n=11$) | `CA-NeuralBTSP` vs. `Bounded Delta-Rule` | +28.79 pp | 5 / 6 / 0 | [0.0, +100.0] | [+7.58, +51.52] | [+3.33, +37.25] | 0.06250 | 0.12500 |
| **R-CA** ($m=3$, $D_{\mathrm{net}}$, $n=11$) | `CA-NeuralBTSP` vs. `Online LOO NLMS` | +33.33 pp | 5 / 6 / 0 | [0.0, +100.0] | [+12.12, +57.58] | [+13.33, +45.45] | 0.06250 | 0.12500 |
| **R-PerCh** ($m=3$, $D_{\mathrm{net}}$, $n=11$) | `B-Delta + PerCh` vs. `CA Single-Pop.` | +33.33 pp | 8 / 2 / 1 | [-16.67, +66.67] | [+15.15, +50.00] | [-3.33, +45.10] | 0.01172 | **0.03516** |
| **R-PerCh** ($m=3$, $D_{\mathrm{net}}$, $n=11$) | `B-Delta + PerCh` vs. `Bounded Delta-Rule` | +25.76 pp | 6 / 4 / 1 | [-16.67, +66.67] | [+9.09, +42.42] | [-6.67, +36.67] | 0.03125 | 0.06250 |
| **R-PerCh** ($m=3$, $D_{\mathrm{net}}$, $n=11$) | `B-Delta + PerCh` vs. `Online LOO NLMS` | +30.30 pp | 7 / 2 / 2 | [-33.33, +100.0] | [+7.58, +53.03] | [+3.33, +40.48] | 0.03906 | 0.06250 |
| **S-CA** ($m=3$, `S_mod` `D/H50`, $n=10$) | `CA-NeuralBTSP` (2.22) vs. `CA Single-Pop.` (0.98) | +1.24x | 10 / 0 / 0 | [+0.43, +2.56] | [+0.88, +1.65] | -- | 0.00195 | **0.00586** |
| **S-CA** ($m=3$, `S_mod` `D/H50`, $n=10$) | `CA-NeuralBTSP` (2.22) vs. `Bounded Delta-Rule` (0.96) | +1.26x | 10 / 0 / 0 | [+0.44, +2.55] | [+0.92, +1.66] | -- | 0.00195 | **0.00586** |
| **S-CA** ($m=3$, `S_mod` `D/H50`, $n=10$) | `CA-NeuralBTSP` (2.22) vs. `Online LOO NLMS` (1.23) | +0.99x | 10 / 0 / 0 | [+0.40, +1.66] | [+0.74, +1.26] | -- | 0.00195 | **0.00586** |
| **S-PerCh** ($m=3$, `S_mod` `D/H50`, $n=10$) | `B-Delta + PerCh` (2.00) vs. `CA Single-Pop.` (0.98) | +1.02x | 10 / 0 / 0 | [+0.26, +2.13] | [+0.67, +1.40] | -- | 0.00195 | **0.00586** |
| **S-PerCh** ($m=3$, `S_mod` `D/H50`, $n=10$) | `B-Delta + PerCh` (2.00) vs. `Bounded Delta-Rule` (0.96) | +1.04x | 10 / 0 / 0 | [+0.43, +2.13] | [+0.71, +1.41] | -- | 0.00195 | **0.00586** |
| **S-PerCh** ($m=3$, `S_mod` `D/H50`, $n=10$) | `B-Delta + PerCh` (2.00) vs. `Online LOO NLMS` (1.23) | +0.77x | 10 / 0 / 0 | [+0.24, +1.62] | [+0.50, +1.08] | -- | 0.00195 | **0.00586** |

- *Companion competition parity & per-dataset $D_{\mathrm{net}}$ (`+/-4.0 sd`, Track R):* `CA-NeuralBTSP` vs. `H_sig-Clip` (`0.00 pp`, `0/11/0` W/T/L, `p_raw = 1.000`); `CA-NeuralBTSP` vs. `B-Delta + PerCh` (`+3.03 pp`, `4/5/2`, `p_raw = 0.8125`). Per-dataset mean $D_{\mathrm{net}}$ (`CA` vs. `Single-Pop. / B-Delta / NLMS`): `SMD` `66.7` vs. `8.3 / 25.0 / 25.0`, `HAI` `33.3` vs. `0.0 / 0.0 / 0.0`, `GECCO` `16.7` vs. `-16.7 / 0.0 / -50.0`, `Daphnet` and `OPPORTUNITY` `0.0` vs. `0.0`.
- *Protocol invariants verified directly in `scripts/eval_transition_fault_visibility.py`:* `select_track_r_channel` chooses the $\mathcal{X}_{\mathrm{tr}}$-only median-variance active continuous channel (`sd_tr > 1e-3`, `> 2` unique values; `0/11` fallback triggers). Perturbations add `mult * sd_tr[k*]` to raw unstandardized observations *before* standardization and $\operatorname{asinh}$ compression, using identical injected arrays, frozen checkpoints/filters/$\tau_{99.5}$ cutoffs, and independent rollouts from identical zero fast-weight initial states (`0.0` pre-onset prefix diff).

- *Track R paired Wilcoxon (`n = 11`, two-sided) & honest caveats:*
  - Net excess detection `J = DurER - H50Ep%`: `CA-NeuralBTSP` beats `CA Single-Pop.` across every spec (`R_3x`: `+33.3 pp`, `R_4x`: `+33.3 pp`, `R_4x_neg`: `+39.4 pp`, sign-avg: `+36.4 pp`; all `p_raw = 0.0312`), with `p_raw = 0.0625--0.125` vs. `B-Delta Control` and `Online LOO NLMS`; `B-Delta + PerCh` beats `B-Delta Control` on `R_4x` (`+27.3 pp`, `p_raw = 0.0469`) and sign-avg (`+25.8 pp`, `p_raw = 0.0312`).
  - Peak separation `D/H50` and `pAUC5`: `CA-NeuralBTSP` beats `CA Single-Pop.` on `R_4x_neg` (`1.32` vs. `1.17`, `p_raw = 0.0186`); otherwise on `+/-4.0 sd` sign-averaged runs `D/H50` (`1.32--1.35`) and `pAUC@5%` (`0.952--0.967`) for the three competition models (full Track R ranges including `R_3x`: `D/H50` `1.24--1.36`, `pAUC@5%` `0.909--0.982`) show no significant loss vs. uncompeted controls (`p_raw >= 0.083` across all three competition models and Track R specs; `p_raw >= 0.125` for `CA-NeuralBTSP` on `+/-4.0 sd`), and `H_sig-Clip` matches `CA-NeuralBTSP` (`p_raw >= 0.465` across `J`, `D/H50`, and `pAUC5` on all Track R specs; `p_raw = 0.320` on `R_4x` `D/Pre` and `0.175` on sign-averaged `D/Pre`).
  - Interpretation: (1) Per-sensor competition avoids return-time fault attenuation relative to calm Regime B (`D/Pre = 1.03--1.11`, with `DurER > PreER, PostER` on every spec); (2) uncompeted controls' higher raw `DurER` (`86.4--90.9%` vs. `62.1%` CA) largely reflects healthy-return false-alarm carryover (`H50Ep% = 81.8--87.9%` vs. `24.2%` CA; restricted to quiet healthy returns, `CA Single-Pop.` catches `25.0%` [1/4] vs. `48--52%` [12--13/25] CA and `75--81%` [12--13/16] `B-Delta + PerCh`); (3) single-channel `4x`-std recall stays moderate (`62.1%` CA, `86.4%` PerCh) because 1-of-86 (`HAI`) and 1-of-32 (`OPPORTUNITY`, `0%` across all 6 models) offsets dilute inside joint $L_2$ covariance scoring across Pre, During, and Post alike (whereas `SMD` hits `100%` `DurER` across all 6 models, with `CA` `J = +66.7 pp` vs. `Single-Pop.` `+8.3 pp`); and (4) `Online LOO NLMS` retains strong threshold-free separation (`D/H50 = 1.39--1.40`, `ChAUC = 0.843 / 0.752`, `pAUC5 = 1.000 / 0.964`) despite its `81.8%` healthy-return false-alarm rate.
