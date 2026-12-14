# IEEE TNNLS Revision Tracker

**Manuscript:** *Signal, Threshold, or Drift? Latent-Predictive Anomaly Detection in Multivariate Telemetry*  
**Target Venue:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS)  
**Active Build Snapshot (`dev`):** `14` pages (hard page-limit gate temporarily suspended during revision; final submission ceiling `<= 13` pages via `--enforce-page-limit`), `5/5` tables (`[INV-MAX-5-TABLES]`), `0` unresolved references or `[?]` citations, `0` `Overfull \hbox > 1.0pt`, `0` AI-writing P0/P1/P2 violations (`0` em-dashes), `0` undefined acronyms.

---

## 1. Peer-Review Technical Concerns & Priorities

| ID | Priority | Technical Concern | Status | Implementation & Manuscript Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Concern 1** | Critical (P1) | **Theoretical novelty vs. conventional MSPC** (why clamped tracking + peer subtraction outperform Hotelling $T^2$, MEWMA, and CUSUM) | **Addressed** | Added Section IV-E (`paper/NCAD_CS/sections/07_method.tex`): exact additive offset invariance, multiplicative attenuation bound (`\ref{eq:mult_attenuation}`), and clamped baseline non-absorption guarantee (`\ref{eq:non_absorption}`). Paired same-checkpoint Hotelling $T^2$, MEWMA, CUSUM, and unclamped $128$-monitor EWMA controls reported in Tables I and IV (`RQ1`, `RQ3`). |
| **Concern 2** | High (P4) | **Prospective holdout cohort composition & external baselines** (`125/131` ECG vs. `6` CICIDS; dataset-clustered $G{=}3$ CI crossing zero) | **Partially Addressed** | Added uniform 3-seed external baselines (`PCA Linear`, reduced-capacity `CATCH`, `NCAD`) on all `131` streams (Table V(a)). Tightened claims across Abstract (`03_abstract.tex`), Section VI-D (`RQ4`), and Limitations (`11_future.tex`) to distinguish ECG replication (`125` streams) from unestablished network traffic (`6` `CICIDS` streams) and the $G{=}3$ clustering floor ($p_c{=}0.25$). *Remaining option:* add additional independent non-ECG multichannel infrastructure/industrial holdout streams, or retain the current scoped claim. |
| **Concern 3** | High (P5) | **Operational false-alarm burden & deployment framework** (SMAP `15.2%`, Exathlon `22.2%`, archive mean `9.7%` vs. `1.2%` median) | **Addressed** | Added 5-rule proposed deployment policy in Section VII-A (`11_future.tex`): budget breach triage, localized vs. global $D_{\text{KS}}$ discrimination, quarantine entry (freeze $\bar{\mathbf{d}}(t)$, keep $\theta_{99.5}$, buffer `400` windows), ambiguous-state abstention, and heuristic recalibration gate ($N_{\text{eff}} \ge 100$, $\mathrm{HW}_{95} \le 15\%$). Marked explicitly as a proposed policy not executed in offline benchmarks. |
| **Concern 4** | Standard | **Prospective evaluation vs. live prospective data collection** | **Addressed** | Standardized terminology to *frozen prospective holdout* across Sections I, III, V, VI, Table V, and Section VIII, clarifying that the `131` streams are previously excluded public recordings rather than live field collection. |
| **Concern 5** | Standard | **Reproducibility & disjoint partition leakage details** (EMA updates, scaling, early stopping, gap width, end-to-end latency) | **Addressed** | Documented exact $\mathbf{X}_{\text{fit}}$ scaling, AdamW budget, early stopping on $\mathbf{X}_{\text{sel}}$, EMA target encoder tracking ($\beta_{\text{ema}}{=}0.996$, zero dropout, frozen at calibration), non-finite value handling, five leakage guards (including `64` to `320` gap sensitivity $\le 0.003$), and full CPU/GPU latency (`8.26–13.52 ms` CPU, `0.23–0.38 ms` GPU) across Sections IV, V-B, and VI-B. |
| **Concern 6** | Critical (P2) | **Finite-sample $p_{99.5}$ reliability under autocorrelation** (median $N_{\text{eff}}{=}63.9$, risk of threshold underestimation) | **Addressed** | Added stationary calibration-length reliability sweep ($N_{\text{cal}}{=}250\text{--}4{,}000$, Fig. 4(a)), whole-score $\tau_{\text{int}}$ vs. tail-exceedance $\tau_{\text{tail}}{=}1.43$ / extremal index `0.933`, moving-block bootstrap `HW_95` bands, and paired quantile/gating comparison (`p99.0`, `p99.5`, `p99.9`, `MBB-90%`, `Gated p99.5/MBB` routing `86/118` streams) in Section VI-C (`RQ3`) and Table V(b). |
| **Concern 7** | Standard | **Separating ranking quality, deployed calibration, and temporal drift** | **Addressed** | Separated fixed-cutoff operational KPIs from label-swept ranking KPIs in Table I super-headers, Section V-A (*Evaluation Metrics: Table Reading Guide*), Abstract, and Discussion. |
| **Exp. Design §4.1–4.2** | Standard | **Dataset-level clustering & baseline capacity qualification** | **Addressed** | Added exact sign-flip cluster floors ($p_c$, $G{=}9$ archive, $G{=}3$ holdout), LODO dataset exclusions (Table II(b)), `4x2` backbone-by-head factorial (Table I), and full-capacity `CATCH` & `Anomaly Transformer` evaluations on the `37` zero-tuning external streams (Table I). Explicitly distinguished reduced-capacity from full-capacity controls in Section V-B and Limitations. |
| **Additional Exp.** | Critical (P3) | **Controlled chronological drift benchmark** (mean, covariance, variance, abrupt step + plateau absorption) | **Addressed** | Implemented four controlled shifts (`Mean`, `Covariance Rotation`, `Variance`, `Abrupt Step`, plus post-drift fault burst and recovery steps) on the `19` development streams across `Rel.-Trans.`, `ZCA Softmax`, `Unclamped EWMA`, `MEWMA`, and `CUSUM` (Fig. 4(b), Table IV, Section VI-C `RQ3`), plus `L=600` sustained-plateau absorption verification (`7x` recall preservation vs. unclamped EWMA). |

---

## 2. Structural, Editorial & Legacy-Cleanup Revisions Completed

1. **Single Unified Architecture (`Laminar-JEPA` / `L-JEPA`):**
   - Consolidated the manuscript, codebase (`src/models/laminar_jepa.py`, `src/scoring/laminar_panel.py`), tables, and figures on the single `128`-monitor, `3`-horizon architecture.
   - Retired legacy `Laminar-JEPA-Lite` / `\emph{Lite}`, `$Q_{\text{Lite}}$`, and `224`-monitor variants across all `.tex` files and figures.
2. **Abstract & Conclusion Rewrite + Portable Skill:**
   - Rewrote `paper/NCAD_CS/sections/03_abstract.tex` (`224` words, qualitative results profile with zero raw empirical numbers, external-framework framing covering Problem → Existing Frameworks/Gaps → Proposed Approach, plain-English 3-factor benchmark explanation) aligned with `paper/NCAD_CS/sections/11_future.tex`.
   - Created portable `.agents/skills/abstract-and-conclusions/SKILL.md` encoding Andrade (2011, PMC3136027) and a 5-point Abstract-to-Conclusion Alignment Matrix.
3. **Section III Datasets Reorganization (`06_dataset.tex`) & `GHL` Stress-Test Separation:**
   - Reorganized datasets into **Short Streams** (`< 8,000` healthy steps) vs. **Longer Streams** (`15,000–130,000` healthy steps plus mixed-length `Exathlon`), moved citations to bullet ends, and removed `"prefix"` and inline clutter.
   - Eliminated `"non-GHL"` and pooled `"33 development"` naming across `06_dataset.tex`, Table III (`tab_ablations.tex`), and `11_future.tex`; separated the `19`-stream **Development tier** from the `14`-stream **`GHL` Slow-Onset Stress Test**.
4. **IEEE TNNLS `RQ1`–`RQ5` Restructure (`08_experiments.tex`, `10_results.tex`, `tab_ablations.tex`):**
   - Adopted the published TNNLS empirical structure (**Question → Setup/KPIs/Diagnostics → Main-First Results**).
   - **Section V (`08_experiments.tex`):** Opens with `RQ1`–`RQ5`, provides a plain-English **Evaluation Metrics (Table Reading Guide)** explaining what each KPI measures, why it is used, and expected optimal values, groups baselines cleanly, and explains **Block Shuffling**, **Controlled Drift**, and **Bootstrap Uncertainty** upfront as diagnostic experiments.
   - **Section VI (`10_results.tex`):** Reordered to **Main Benchmark First (`RQ1`) → Ablations & Footprint (`RQ2`) → Drift & Cutoff Reliability (`RQ3`) → Frozen Holdout (`RQ4`) → Failure Modes & Horizon Attribution (`RQ5`)**, stating plain-English intuition before numbers in each subsection.
5. **Legacy Removal Across Prose, Tables, and Figures:**
   - Removed retired binary voting, quorum counters (`Q_{128}`, `N_{128}`), LODO binary-routing fallback (`w in [0.80, 1.02]`, Table II(c)), and legacy 4-block/multiplicity micro-ablation clutter across Sections I–VIII and Tables I, II, IV, and V.
   - Regenerated **Fig. 2** (`operating_and_horizon_tradeoffs.{svg,pdf}`) without Binary Voting, and upgraded **Fig. 3** (`panel_interpretability_case_studies.{svg,pdf}`) from `PositionDriftPanel` vote counts to `RelationalTransitionDialPanel` (`Rel.-Trans.`, $p_{99.5}$) horizon surprise $\sum u_j(\tau)$ and threshold ratios (`4.07x` `GECCO`, `1.14x` `SMAP A-7`, `0.06x` `GHL-44`).
6. **Figure Layout & Manuscript Build Hygiene:**
   - Fixed Fig. 4 (`r8_calibration_and_drift.{svg,pdf}`) internal title/legend spacing, increased float separation in `01_preamble.tex`, removed negative post-caption `\vspace`, and verified `5/5` tables pass `audit_latex_tables.py` (`P0=0 | P1=0 | P2=0`).
   - Added `--enforce-page-limit` toggle in `scripts/build_and_verify_manuscript.py` (`ENFORCE_PAGE_BUDGET = False` while revising).

---

## 3. Open Pre-Submission Checklist

- [ ] **Readability polish on earlier sections:** Review Sections I (`04_intro.tex`), II (`05_related.tex`), and IV (`07_method.tex`) so plain-English framing matches the revised Abstract and Sections III, V, and VI.
- [ ] **Page-by-page PDF visual inspection:** Inspect all compiled pages of `paper/NCAD_CS/NCAD_CS.pdf` (including Fig. 1 and Tables I–V in the reordered `RQ1`–`RQ5` flow).
- [ ] **Holdout domain decision (Concern 2 / P4):** Confirm whether to add non-ECG multichannel industrial/infrastructure holdout streams or submit with the explicitly scoped ECG-replication / unestablished-network qualification.
- [ ] **Page-budget tightening (`14` → `<= 13` pages):** Condense prose/float tightness back within the `13`-page IEEE TNNLS target and verify with `scripts/build_and_verify_manuscript.py --enforce-page-limit`.
- [ ] **Final release verification & git sync:** Re-run full `pytest tests/ -q`, `build_and_verify_manuscript.py --enforce-page-limit`, `audit_latex_tables.py`, and commit/push final submission state to `dev` and `main`.
