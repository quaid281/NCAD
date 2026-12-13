# Frontmatter & Section I (Introduction) — TNNLS Playbook

Derived from all `11` regular research papers in IEEE TNNLS Vol. 37, No. 12 (Dec 2026).

---

## 1. Title, Index Terms & First Footnote

### Title Patterns
Published TNNLS regular papers rely on two clean title forms:
1. **Named Framework / Catchphrase + Colon (`6/11` regular papers):**
   - `LANet: A Lightweight and Accurate Balanced Network Based on State Space Models for Real-Time Semantic Segmentation`
   - `MENDNet: Memory-Enhanced Dependency Network for Multistock Movement Prediction`
   - `Not All, but the Right Ones: Energy-Guided Representation Learning for Incomplete Multiview Clustering`
   - `Toward Robust Weakly Supervised Text Classification: Weak Supervision Generation and Correlation-Aware Supervision Propagation`
2. **Direct Descriptive Phrase (`5/11` regular papers):**
   - `An Adaptive Dynamic Programming Framework for Pursuit–Evasion Games in Nonaffine Nonlinear Systems`
   - `Tuning-Free Latent Diffusion Models for Ultrahigh-Resolution Image Editing`

**Rule:** Prefer a specific, descriptive title or `MethodName: Descriptive Task` format. **Omit** words like `"Novel"` or `"New"` per official IEEE TNNLS submission guidelines (even though `1/11` published issue papers included `"Novel"`).

### Index Terms
- **Count:** `3–5` terms (median `4–5` across regular papers).
- **Formatting:** Alphabetical order, capitalized first letter only (unless proper noun/acronym), acronyms defined in parentheses inside the keyword if helpful (`sequential recommendation (SR)`), separated by commas, ending with a period.

### First Footnote (Unnumbered `\thanks`)
Include the three standard IEEE paragraphs:
1. Submission/revision/acceptance dates, funding grants, and corresponding author name.
2. Full department, institution, city/postal code, country, and email of authors.
3. IEEE color-figure notice (omit any external supplementary material note if the manuscript is strictly self-contained).

---

## 2. Section I: The 4-Move Introduction Funnel

Across the `11` regular papers, Introductions range from **`674` to `1,465` words** (median **`1,007`** words; roughly `1.0–1.5` two-column pages). Every strong paper follows a 4-move funnel (plus an optional 5th roadmap move):

### Move 1 — Domain Context & Current Paradigm (`1–2` short paragraphs)
- Establish why the problem matters operationally or scientifically in `2–3` crisp sentences (no textbook history).
- Summarize the dominant existing paradigm(s) and introduce key domain terminology cleanly.

### Move 2 — Concrete Failure Modes / Gaps (`1–2` paragraphs + optional `Fig. 1`)
- Pinpoint **`2–3` specific, named technical limitations** in prior external work (never inflate internal prior iterations as external state of the art).
- **Observed TNNLS technique:** Number or explicitly signpost the bottlenecks inside prose (`First, ... Second, ...` or `1) ... 2) ...`) so the reader can track them directly into Move 4.
- **Motivational `Fig. 1` (`5/11` regular papers):** Nearly half of regular papers anchor Section I with a high-impact `Fig. 1` on page 1 or 2:
  - *Failure case illustration* (MENDNet, UltraDiffEdit: showing visually where standard models fail).
  - *Pareto / accuracy-vs-speed trade-off plot* (LANet: positioning the proposed method on the frontier).
  - *Conceptual contrast diagram* (MAN, ERL-Net: contrasting prior paradigms against the proposed mechanism at a glance).

### Move 3 — Proposed Mechanism Narrative (`1` paragraph)
- Name the proposed framework/method and explain **in plain English** how its core design choices solve Move 2's gaps.
- Keep heavy equations out of Section I; focus on causal intuition (*why* module X fixes bottleneck Y).

### Move 4 — Enumerated Contributions (`11/11` regular papers = `100%`)
Every single regular paper in the issue closes its Introduction pitch with a numbered contribution list (`1)`, `2)`, `3)`, occasionally `4)`), introduced by a short stem such as `"The main contributions of this work are summarized as follows."`

Structure each bullet as a **3-part micro-claim**:
1. **What** was built or formulated (`We propose [Method/Module]...` or `We formulate...`).
2. **Mechanism** — *how* it works (`...that/which [mechanism] to resolve [Gap #k]...`).
3. **Evidence scope** — *what* experiments verify (`Extensive experiments on [scope] demonstrate...` — strictly matching measured results, including honest bounds).

### Move 5 — Optional Organization Roadmap (`5/11` regular papers)
- One `2–3` sentence paragraph at the very end of Section I: `"The remainder of this article is organized as follows. Section II reviews..."`
- Keep if helpful for a multi-part architecture or theory paper; omit if tight on page budget.

---

## 3. Section I Audit Checklist

1. Does the title avoid `"novel"`/`"new"` and state both the method/mechanism and problem domain?
2. Are there `3–5` alphabetical Index Terms ending with a period?
3. Is Introduction length disciplined (`~750–1,350` words) without textbook background padding?
4. Are `2–3` concrete, external-literature failure modes explicitly named before introducing the solution?
5. Does `100%` of the enumerated contribution list (`1)`, `2)`, `3)`) map 1-to-1 to those stated gaps and stay inside verified experimental claims?
6. If `Fig. 1` is cited in Section I, does it clarify a concrete failure mode, trade-off, or conceptual contrast rather than duplicating the Section III architecture diagram?
