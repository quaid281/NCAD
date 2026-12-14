# Sections IV–VI (Experiments, Results, Discussion) — TNNLS Playbook

Derived from all `11` regular research papers in IEEE TNNLS Vol. 37, No. 12 (Dec 2026).

---

## 1. Section Organization Options

Published TNNLS papers use one of two clean organizational patterns:
1. **Unified Experiments Section (`8/11` regular papers):** `IV. EXPERIMENTS` (or `EXPERIMENTAL RESULTS` / `EVALUATION`) containing `A. Experimental Setup`, `B. Performance Comparison`, `C. Ablation Study`, `D.–G.` specialized diagnostics/sensitivity/complexity/case studies, optionally followed by `V. DISCUSSION` or `V. MODEL COMPLEXITY AND RUNTIME ANALYSES`.
2. **Split Settings + Analysis (`2/11` regular papers):** `IV. EXPERIMENTAL SETTINGS` (`A. Datasets`, `B. Baselines`, `C. Implementation`) followed by `V. RESULTS AND ANALYSIS` and `VI. DISCUSSION` (e.g., *WMLTC-CLP*, *DS-MADDPG*).

**RQ-Driven Variant (MENDNet, `1/27` regular papers):** Declare `3–7` concise Research Questions (`RQ1`–`RQk`) at the start of Section IV and map subsections `B.` through `H.` 1-to-1 to each RQ. Because `26/27` regular papers across Vol. 37 Nos. 11–12 instead use direct thematic subsections, reserve explicit `RQ` framing for studies testing multiple orthogonal hypotheses (benchmark accuracy, ablations, drift robustness, causal calibration, and domain diagnostics).

---

## 2. Subsection A — The Experimental Setup Quartet

Use IEEE `\subsubsection` numbered run-ins (`1) Datasets:`, `2) Baselines:`, `3) Evaluation Metrics:`, `4) Implementation Details:`):
- **`1) Datasets:`** Summarize benchmark scope (domain, stream/sample count, dimensionality, train/val/test split, isolation/gap protocol) and provide a compact **Dataset Summary Table (`7/11` regular papers)** when covering $\ge 4$ datasets.
- **`2) Baselines:`** Group competitors by algorithmic family (e.g., classical statistical, reconstruction-based, predictive/contrastive, recent SOTA) and document fair-comparison parity (shared splits, tuning budgets, and causal vs. buffered scoring rules).
- **`3) Evaluation Metrics:`** Define exact metrics, note directionality ($\uparrow$ higher is better, $\downarrow$ lower is better), and state aggregation/statistical testing rules (per-stream seed averaging, Wilcoxon signed-rank test, bootstrap $95\%$ CIs).
- **`4) Implementation Details:`** State hardware, PyTorch/framework versions, optimizer, learning rate, batch size, seed count, and hyperparameter search grids (or a compact search-range list/table).

---

## 3. Main Comparison Table & 3-Step Commentary Anatomy

### Table Formatting Norms in TNNLS
- **Winner highlighting:** Boldface for best (`1st`), underline for second-best (`2nd`) (`5/11` explicitly state this convention in table captions).
- **Variance & Significance:** Report `mean ± std` across seeds or paired statistical significance markers (`p < 0.05` / bootstrap CIs) (`5/11` papers).
- **Clean multi-regime separation:** Never pool incompatible evaluation regimes (e.g., strictly causal trailing scoring vs. buffered/smeared scoring) into one ambiguous number—report them in separate columns or blocks with explicit labels.

### 3-Step Results Prose Pattern
Never transcribe every cell of a table into prose. Follow the 3-step structure observed across *MENDNet*, *MAN*, *ERL-Net*, *RDD*, and *WMLTC-CLP*:
1. **Headline takeaway (`1–2` sentences):** State the aggregate cross-dataset pattern, including honest ties, regime dependence, or exceptions.
2. **Targeted quantitative highlights (`2–3` sentences):** Cite `2–3` representative margins or regime contrasts (avoiding parenthetical number-piling of `> 3` metrics in a single clause).
3. **Mechanistic attribution (`1–2` sentences):** Explain *why* the proposed model achieves the observed gain—or why it ties/underperforms in a specific regime—by linking directly to `Section III` components.

---

## 4. Core Validation Pillars Expected by TNNLS Reviewers

| Validation Pillar | Issue Prevalence | What Reviewers Expect |
| :--- | :--- | :--- |
| **Ablation Study** | `10/11` (`91%`) | Remove/replace every claimed module (`w/o Module A`, `w/o Loss B`) in a dedicated table/chart; report null or negative module effects honestly |
| **Complexity & Runtime** | `10/11` (`91%`) | Pair asymptotic Big-$O$ bounds with measured training time, inference latency, parameter count, or GPU memory vs. key baselines |
| **Hyperparameter Sensitivity** | `8/11` (`73%`) | Sweep critical hyperparameters across grids; demonstrate flat stability plateaus rather than fragile single-point tuning |
| **Qualitative / Diagnostic / Case Study** | `8/11` (`73%`) | Visual or mechanistic proof the model works for the right reason (convergence curves, latent separation, tail diagnostics, error inspection, or real-world case study) |

---

## 5. Discussion & Honest Limitations

Include either a dedicated `Discussion` subsection/section (*DS-MADDPG*, *WMLTC-CLP*, *UltraDiffEdit*) or explicit limitation paragraphs before `Conclusion`:
- **Trade-offs & failure modes:** Discuss computational overhead, sensitivity to non-stationarity or domain imbalance, and specific regimes where simpler baselines tie or win.
- **Null results & negative controls:** Explicitly state when an auxiliary regularizer, branch, or design hypothesis yielded no reliable aggregate gain.
- **Scope boundaries:** Clearly separate what was tested (e.g., stream/domain composition, window lengths) from untested regimes.

---

## 6. Sections IV–VI Audit Checklist

1. Does `Experimental Setup` cover the full quartet (`Datasets`, `Baselines`, `Metrics`, `Implementation Details`) with fair-comparison parity documented?
2. Are incompatible scoring regimes or calibration settings kept strictly separated and labeled?
3. Does the main comparison commentary follow **Headline $\rightarrow$ Targeted Evidence $\rightarrow$ Mechanistic Attribution** without reciting every table row or piling parenthetical numbers?
4. Is every claimed module from `Section III` tested in the **Ablation Study** (with honest reporting of neutral/null terms)?
5. Are **efficiency/runtime**, **hyperparameter sensitivity**, and **qualitative/diagnostic or case-study evidence** present?
6. Are statistical rigor details (`seeds`, `std`, paired tests, $95\%$ CIs) reported consistently?
7. Does `Discussion` candidly surface limitations, null findings, and domain-composition caveats?
8. Do all tables comply with `beautiful-research-tables` (`booktabs`, no vertical pipes, no `\resizebox` distortion) and local manuscript table caps?
