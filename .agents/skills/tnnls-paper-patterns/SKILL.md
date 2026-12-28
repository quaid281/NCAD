---
name: tnnls-paper-patterns
description: >
  Use this skill whenever drafting, outlining, refactoring, or auditing body sections of an IEEE TNNLS manuscript
  (Introduction, Related Work, Methodology, Experiments, Results, Discussion)—even if the user just asks to "match
  TNNLS style," "structure the results section," or "check IEEEtran formatting." Do not use for Abstract/Conclusion
  alignment alone (use abstract-and-conclusions), LaTeX tables (use beautiful-research-tables), or line-level prose
  readability rewrites (use edit-for-readability).
version: 1.1.0
license: MIT
compatibility: Any AI coding or writing assistant supporting agentskills.io SKILL.md format. Zero project-specific dependencies.
metadata:
  tags: ieee-tnnls academic-writing paper-structure methodology experiments scientific-publishing
  agentskills_spec: "1.0"
  corpus: "IEEE TNNLS Vol. 37, Nos. 11-12 (Nov-Dec 2026), 29 articles (27 regular, 2 surveys)"
---

# IEEE TNNLS Paper Patterns — Section Architecture & House-Style Skill

Use this skill when drafting, refactoring, or auditing the body sections of a manuscript targeting *IEEE Transactions on Neural Networks and Learning Systems* (TNNLS). Structural frequencies, rhetorical moves, and formatting rules are derived from **29 published articles across IEEE TNNLS Vol. 37, Nos. 11–12 (Nov–Dec 2026)** (`27` regular research papers and `2` comprehensive surveys; deep prose/word-count audit on the `13` Dec 2026 articles).

This skill uses a unified entry point with section-level playbooks in `references/` so cross-section narrative threads stay intact while keeping context lean via progressive disclosure.

---

## Modes

- **`audit`** (report only): Check a section or full manuscript against the corresponding section playbook, the **TNNLS Golden Thread**, and IEEEtran house conventions. Return concrete passes, structural gaps, and surgical fixes without modifying files.
- **`align`** / **`refactor`**: Restructure or revise a target `.tex` section to match TNNLS patterns while preserving verified claims, citations, equations, and local repository constraints (`AGENTS.md`, `GEMINI.md`).
- **`blueprint`**: Produce a subsection-by-subsection outline (headings, figures, tables, equations, and claim links) before drafting prose.

---

## Section Routing & Companion Skills

Load **only** the reference playbook needed for the section under review, and hand off specialized tasks to existing workspace skills:

| Target Section or Task | Playbook / Skill to Load | Scope |
| :--- | :--- | :--- |
| **Title, Footnote, Keywords, Introduction** | [01-frontmatter-and-intro.md](./references/01-frontmatter-and-intro.md) | Frontmatter, 4-move intro funnel, teaser `Fig. 1`, enumerated contributions |
| **Related Work & Preliminaries** | [02-related-work-and-preliminaries.md](./references/02-related-work-and-preliminaries.md) | Thematic grouping, gap bridge, threat/graph preliminaries, nomenclature |
| **Methodology / Proposed Framework** | [03-methodology.md](./references/03-methodology.md) | Formulation, overview figure, modules, objective, algorithms, design properties, complexity |
| **Experiments, Results, Discussion** | [04-experiments-results-discussion.md](./references/04-experiments-results-discussion.md) | Setup quartet, RQ framing, tables/commentary, ablations, sensitivity, limits |
| **House Style & Corpus Benchmarks** | [05-tnnls-house-style-and-benchmarks.md](./references/05-tnnls-house-style-and-benchmarks.md) | Nov–Dec 2026 metrics (`n=29`), corpus roster, IEEEtran refs, author-habit vs. hygiene rules |
| **Abstract & Conclusions** | `abstract-and-conclusions` | Standalone abstract, keywords, 4-move conclusion, 5-point alignment check |
| **Figures & Charts** | `beautiful-research-figures` | Vector `.svg`/`.pdf`, external legends, IEEE two-column font scaling |
| **LaTeX Tables** | `beautiful-research-tables` | `booktabs`, `siunitx` alignment, hierarchical headers, zero `\resizebox` |
| **Prose Hygiene & Anti-AI Audit** | `avoid-ai-writing` | Eliminating AI-isms, formulaic transitions, em-dashes, and copula padding |
| **Citations & BibTeX** | `citation-management` | Reference validation, metadata accuracy, BibTeX hygiene |

---

## The TNNLS Golden Thread (5-Link Cross-Section Contract)

Published TNNLS papers read as a single tightly coupled argument rather than disconnected sections. Verify these five 1-to-1 links whenever iterating on any section:

| Link | Upstream Anchor | Downstream Target | Failure Mode to Fix |
| :--- | :--- | :--- | :--- |
| **1. Gap $\leftrightarrow$ Contribution** | Concrete prior-work pain points (`2–4`) in **Section I** | Numbered contribution list (`1) ... 2) ... 3) ...`) at end of **Section I** | Contributions claim features whose motivating failure mode was never established |
| **2. Taxonomy $\leftrightarrow$ Bridge** | Thematic subsections (`A.`, `B.`, `C.`) in **Section II** | Closing contrast/bridge sentence(s) into **Section III** | Laundry-list citations with no explicit statement of what prior families miss |
| **3. Diagram $\leftrightarrow$ Modules** | Architecture overview figure (`Fig. 1` or `Fig. 2`) in **Section III** | Lettered subsections (`III-B`–`III-E`) in exact pipeline order | Diagram names or arrows differ from subsection order, symbol names, or equations |
| **4. Modules $\leftrightarrow$ Ablations** | Each proposed module or loss term in **Section III** | Dedicated ablation row (`w/o ...`) + diagnostic plot in **Section IV/V** | Proposed module is never ablated, or an extra baseline/ablation appears unmotivated |
| **5. Evidence $\leftrightarrow$ Ceiling** | Main comparison table, statistical tests, and null/tie results | **Discussion / Limitations** and **Abstract / Conclusions** | Prose claims universal superiority while tables show ties, null gains, or narrow scope |

---

## Style Hygiene & Precedence Guardrail

Adopt **structural, organizational, and IEEEtran house-style patterns** from the published TNNLS corpus, **not** every prose habit of individual authors. Local project rules (`AGENTS.md`, `GEMINI.md`, `avoid-ai-writing`) and official IEEE TNNLS submission guidelines **always override** observed author habits:

1. **No `"Novel"` / `"New"` in titles or unanchored hype:** Official IEEE TNNLS submission rules discourage `"novel"`/`"new"` in titles even though `1/27` corpus papers used it.
2. **Zero AI-ism filler or formulaic transitions:** Reject published author tics such as `"leverage"`, `"robust"` as generic filler, `"Moreover,"`, `"Furthermore,"`, `"Additionally,"`, `"In conclusion,"`, and copula avoidance (`"serves as"`, `"boasts"`).
3. **Strict honesty on ties and null results:** Never inflate neutral ablations, domain-skewed benchmarks, or statistically tied baselines into unqualified SOTA claims.
4. **Local resource caps win:** If your project sets a stricter page ceiling (e.g., $\le 13$ pages vs. the TNNLS `15`-page overlength cap) or table cap (e.g., $\le 5$ tables), obey the project cap and consolidate secondary breakdowns in prose or multi-panel tables.
5. **Plain-English mechanism first:** State the physical or statistical intuition in plain English before equations or raw table numbers.
6. **No monospace (`\texttt{...}`) in prose:** Typeset datasets, model/method names, metrics, and `RQ` labels in regular upright Roman body text (`0/13` deep-audited Dec 2026 TNNLS papers use `\texttt` for these); reserve math italics (`$...$`) strictly for mathematical variables.
7. **Target-audience ML vocabulary:** When borrowing terminology from another discipline (e.g., neuroscience or physics), map each borrowed term to its plain ML/engineering equivalent at first mention and use the plain ML phrasing in subsequent prose so a general TNNLS reader never has to decode specialist jargon.
8. **Concrete data-flow walkthrough before equations:** Open multi-stage Methodology sections with a short plain-English walkthrough of one input example (naming tensor shapes and explicitly separating offline-trained modules, online-adaptive loops, and post-hoc scoring) before presenting detailed equations.
9. **No formal proofs or theorem blocks (`[INV-NO-PROOFS]`):** Even though `9/27` corpus papers include `Theorem`/`Proposition`/`Proof` blocks, **never** include `\begin{proof}`, `\begin{theorem}`, `\begin{proposition}`, `\begin{lemma}`, `\begin{corollary}`, `\newtheorem`, or disguised step-by-step prose proof derivations in our manuscripts (see `avoid-ai-writing` Rule 26). State built-in design properties and operational blind spots concisely in plain English with key equations, and validate them with empirical stress probes.
10. **Strict formula parsimony (`<= 8` core numbered display equations):** Reserve numbered display equations strictly for core proposed mechanisms, primary training objectives, and key operational guarantees (target **`6–8` numbered display equations total** in applied ML papers; flag `> 8` as math bloat and never chase the corpus upper tail of `20–66`). **Never** spend a numbered display equation on:
    - administrative dataset/train-val-test split arithmetic (`floor`/`max` index rules),
    - textbook or off-the-shelf cited losses/layers copied verbatim from prior literature (e.g., standard VICReg, LayerNorm, or residual conv-block boilerplate already drawn in Fig. 1),
    - trivial scalar normalization/clamping formulas (e.g., RMS scaling, $\operatorname{asinh}$, or z-scoring), or
    - near-duplicate per-channel variants or auxiliary intermediate matrices used only once.
    Explain those in 1–2 plain-English sentences so non-specialist readers focus on the genuinely novel math.

See [05-tnnls-house-style-and-benchmarks.md](./references/05-tnnls-house-style-and-benchmarks.md) for the full **Adopt vs. Reject** matrix.

---

## 10-Point Global TNNLS Structural Audit Checklist

1. **Title & Index Terms:** Concise descriptive or `Acronym: Subtitle` title without `"novel"`/`"new"`; `3–5` standardized alphabetical Index Terms ending with a period.
2. **4-Move Introduction:** Moves cleanly from context $\rightarrow$ concrete gaps $\rightarrow$ high-level mechanism $\rightarrow$ `3–4` enumerated contributions (`1)`, `2)`, `3)`), optionally closing with a short roadmap.
3. **Thematic Related Work:** Organized into `2–4` conceptual pillars (`A.`, `B.`, `C.`) synthesizing method families and ending with an explicit gap bridge (never a chronological citation dump).
4. **Notation Discipline:** Every mathematical symbol is introduced in `Problem Formulation` (or an explicit `Nomenclature` block) before appearing in equations or tables.
5. **Pipeline Anchor:** `Section III` includes an overall architecture/framework figure walked through in exact left-to-right module order.
6. **Clean Subsection Flow:** Module subsections open with plain-English motivation, use `\subsubsection` numbered run-ins (`1) ...:`), and integrate numbered equations `(1)` into grammatical sentences.
7. **Complete Experimental Setup:** Covers datasets (ideally with a compact statistics table), grouped baselines, metrics, and exact implementation/hyperparameter details.
8. **Core TNNLS Validation Pillars:** Includes main comparison with statistics (`mean ± std` or paired tests, bold/underline), **ablation study**, **efficiency/complexity analysis**, and **sensitivity or qualitative/case-study diagnostics**.
9. **Honest Discussion & Limitations:** Explicitly surfaces failure modes, boundary conditions, null findings, and practical trade-offs before `Conclusion`.
10. **IEEEtran Micro-Style:** Consistent `Fig. X`, `Table I`, `Section III-A`, `(1)` equation refs, centered small-caps table captions above tables, figure captions below figures, zero `\texttt{}` monospace on datasets/models/metrics/RQs, and zero unresolved `??` or `Overfull \hbox`.

---

## Gotchas

- **Table cap (`[INV-MAX-5-TABLES]`) and page ceiling (`<= 13` pages):** Consolidate secondary breakdowns into existing multi-panel tables or concise prose before adding a 6th table, and check compiled PDF page count via `scripts/build_and_verify_manuscript.py --enforce-page-limit`.
- **No formal proofs (`[INV-NO-PROOFS]`):** Never add `\begin{theorem}` / `\begin{proof}` blocks in applied manuscripts; state operational properties in plain prose + key equations and validate empirically.
- **Canonical IEEE section titles stay intact:** Keep top-level `\section{Introduction}`, `\section{Related Work}`, `\section{Methodology}`, `\section{Experimental Results}`, and `\section{Conclusion}` venue-standard; put descriptive signposting into `\subsection` headings and opening topic sentences.
