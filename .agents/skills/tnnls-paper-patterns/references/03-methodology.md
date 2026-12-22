# Section III (Methodology) — TNNLS Playbook

Derived from all `11` regular research papers in IEEE TNNLS Vol. 37, No. 12 (Dec 2026).

---

## 1. Structural Role & Length

- **Heading:** Usually `III. METHODOLOGY` (or `III. PROPOSED METHOD` / named after the framework, e.g., `III. LANET` or `III. BI-LLP FOR SEMI-SUPERVISED TIME SERIES`).
- **Word Budget:** `1,057–3,422` words (median **`2,755`** words), forming the technical core of the manuscript.

---

## 2. Canonical 5-Stage Blueprint

### Stage 1 — `A. Problem Formulation` (or `Problem Definition`)
- Open with `1–2` plain-English sentences defining the task, input-output mapping, and operational constraints (e.g., strictly causal streaming inference vs. offline batch processing).
- Formalize the data space, notation, and objective concisely (`Let X ∈ ℝ^{T × K} denote...`).
- Ensure **every** variable used in subsequent subsections is defined here or at first appearance.

### Stage 2 — `B. Overall Framework` + Architecture Overview Figure (`9/11` regular papers)
- Anchor the methodology on a full-width (`figure*`) block diagram (`Fig. 1` or `Fig. 2`) depicting inputs, named modules, tensor/information flow, and loss heads.
- Walk the reader through the complete pipeline in **one short paragraph** following the **exact left-to-right order** of the diagram (`As illustrated in Fig. 2, [Method] comprises three sequential stages: ...`).
- Use consistent module names and mathematical symbols across the figure, caption, and subsection titles.

### Stage 3 — `C.–E. Module-by-Module Subsections`
Dedicate one lettered subsection per major architectural or algorithmic component, ordered **identically** to both the Overview paragraph and Section I's enumerated contributions. Inside each module subsection:
1. **Plain-English intuition first:** State *what* failure mode or statistical artifact the module addresses and *why* the chosen mathematical mechanism works before writing equations.
2. **Numbered `\subsubsection` run-ins:** Break multi-step modules into clean italic run-in blocks (`1) Feature Tokenization:`, `2) Dual-Branch Attention:`, `3) Residual Scoring:`).
3. **Grammatical equations:** Integrate display equations as parts of sentences (`...computed as (1) followed by... where W denotes...`). Define every term immediately after the equation (`where ... represents ...`).
4. **Long equation wrapping:** Break multi-term sums or nested expressions across lines using `aligned` so two-column equations never spill into margins (`Overfull \hbox`).

5. **Formula parsimony (`~6–11` core display equations):** Only promote a formula to a numbered display equation when it defines a core contribution, training objective, or central design trade-off referenced later in the paper. Keep trivial scalar transforms, near-duplicate per-channel variants of prior equations, and one-off intermediate matrices in concise plain English, and never use `\scriptsize` or `\tiny` font sizes inside display equations.

### Stage 4 — Objective Function, Training vs. Inference & Algorithm Block
- Present the unified training objective explicitly, stating what each term optimizes and how balancing coefficients behave.
- Explicitly separate **training-time operations** from **inference-time operations** (critical for causal streaming models, teacher-student frameworks, or calibration pipelines).
- **Algorithm Pseudocode (`5/11` regular papers):** Include a compact `Algorithm 1` (`algorithm`/`algorithmic`) block with `Require:`/`Ensure:` and numbered steps whenever training or inference involves iterative updates, multi-stage calibration, or alternating optimization.

### Stage 5 — Design Properties & Complexity Analysis (`10/11` include complexity; **No Formal Proofs**)
- **Asymptotic Complexity:** Provide Big-$O$ time and space complexity (distinguishing dynamic recurrent state from total deployment memory) with respect to sequence length $T$, dimension $K$, latent width $d$, or batch size, either as the closing subsection of Section III or paired with empirical runtime in Experiments.
- **No Formal Proofs or Theorem Environments (`[INV-NO-PROOFS]`):** Do **not** include `\begin{proof}`, `\begin{theorem}`, `\begin{proposition}`, `\begin{lemma}`, `\begin{corollary}`, `\newtheorem`, or step-by-step prose derivations (induction, Cauchy--Schwarz, Jacobian differentiation proofs). Instead, summarize built-in design properties and operational blind spots in `2–4` plain-English sentences with the key governing equations, and verify them empirically via controlled stress tests in Experiments/Results.

---

## 3. Section III Audit Checklist

1. Does `Section III` open with a crisp `Problem Formulation` defining all core symbols and operational constraints (e.g., causality)?
2. Does an **Overview Figure** anchor the section, and does the narrative follow its exact left-to-right order?
3. Do module subsection names (`C.`, `D.`, `E.`) match the Overview Figure labels and Section I's contribution list 1-to-1?
4. Does every module subsection and design-property block open with **plain-English motivation** before equations, with **zero formal proof/theorem/proposition environments**?
5. Are all display equations numbered `(1)`, `(2)`, integrated into sentences, wrapped cleanly for two-column width, and immediately followed by symbol definitions (`where ...`)?
6. Are training-time and inference-time workflows unambiguously distinguished (with an `Algorithm` block if multi-stage)?
7. Is Big-$O$ time/memory complexity explicitly derived and matched to empirical runtime measurements later in the paper?
