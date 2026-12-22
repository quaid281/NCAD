# TNNLS House Style, Benchmarks & Corpus Reference

Empirical benchmarks and house conventions extracted from **`29` published articles** across *IEEE Transactions on Neural Networks and Learning Systems*, **Vol. 37, Nos. 11–12 (Nov–Dec 2026)** (`27` regular research papers: `16` Nov + `11` Dec; `2` surveys in Dec). Section word-count distributions below come from deep prose parsing of the `13` Dec 2026 articles.

---

## 1. Empirical Corpus Benchmarks (Nov–Dec 2026 Issues)

| Metric | Regular Papers (`n = 27`, Nos. 11–12) | Surveys (`n = 2`, No. 12) | Submission / Hygiene Target |
| :--- | :--- | :--- | :--- |
| **Total Pages** | `11–15` (median `14.0`, mean `13.9`) | `20–21` | `10` std / `15` max (`≤ 13` local target) |
| **Abstract Words** *(Dec `n=11`)* | `159–289` (median `197`, mean `207.3`) | `190–215` | `≤ 250` words, single paragraph, zero math/citations |
| **Index Terms** *(Dec `n=11`)* | `3–5` (median `4–5`) | `3–6` | `3–5` standardized alphabetical keywords |
| **Intro Words** *(Dec `n=11`)* | `674–1,465` (median `1,007`) | `1,151–2,645` | `~800–1,300` words |
| **Related Work Words** *(Dec `n=11`)* | `399–1,691` (median `1,065`) | `1,668–1,715` | `~700–1,300` words |
| **Method Words** *(Dec `n=11`)* | `1,057–3,422` (median `2,755`) | `2,519–3,499` | Scaled to clarity; plain-English motivation first |
| **Conclusion Words** *(Dec `n=11`)* | `104–265` (median `146`) | `97–557` | `~120–220` words, `1–2` paragraphs |
| **Numbered Formulas / Equations** | `4–66` (median `20.0`, mean `24.2`, `n = 26` with numbered eqs) | `4–15` | `~6–11` core numbered equations (formula parsimony); plain-English intuition first; zero `\scriptsize`/`\tiny` math blocks |
| **Figures (Total)** | `4–26` (median `8.0`, mean `9.4`) | `7` (`0–5` plots + `2–7` diagrams) | `~6–10` total (`1–2` diagrams + `5–8` quantitative graphs); vector `.pdf`/`.svg`, external legends |
| **Tables** | `1–14` (median `6.0`, mean `6.3`; typical cluster `5–8`) | `3–6` | Focused core tables (`≤ 5` if locally capped) |
| **References** | `34–105` (median `52.0`, mean `54.7`) | `170–242` | Strictly supportive, zero citation padding |

### Structural Feature Prevalence (`27` Regular Papers, Nos. 11–12)
- Complexity / runtime / efficiency analysis: **`25/27` (`93%`)**
- Enumerated contributions in Section I: **`23/27` (`85%`)**
- Dedicated ablation study: **`21/27` (`78%`)** *(control/filtering papers substitute stability proofs + simulation checks)*
- Formal `Algorithm` block: **`15/27` (`56%`)**
- Intro teaser/problem `Fig. 1`: **`15/27` (`56%`)**
- Intro organization roadmap paragraph: **`10/27` (`37%`)**
- Formal theorems / propositions / lemmas: **`9/27` (`33%`)** *(concentrated in control, filtering, dynamic-graph, and statistical-refinement papers)*
- Explicit `RQ1`–`RQk` framing: **`1/27` (`4%`)** *(`26/27` use direct thematic experiment subsections)*
- `"Novel"` / `"New"` in title: **`1/27` (`4%`)**
- Dec-only deep-parsed markers (`n = 11`): explicit Section II gap bridge **`10/11` (`91%`)**, dataset summary table **`7/11` (`64%`)**; author biographies appear in **`20/27` (`74%`)** regular papers overall.

---

## 2. Corpus Roster (Vol. 37, Nos. 11–12, Nov–Dec 2026)

### Vol. 37, No. 12 (Dec 2026, `11` Regular + `2` Surveys)

| Short Name | Type / Pages | Domain | Notable Structural Pattern to Emulate |
| :--- | :--- | :--- | :--- |
| **DS-MADDPG** | Regular (`12` pp) | Multi-agent RL | Split Settings/Results + `Table I` conceptual MARL comparison + `Further Discussion` |
| **ADP-PE** | Regular (`14` pp) | Nonlinear Control | `Preliminaries` + formal `Theorem`/`Lemma`/`Proof` stability rigor |
| **CoT-Driving** | Survey (`20` pp) | Autonomous Driving | Taxonomy tables + empirical evidence synthesis + challenges/future split |
| **Chameleon** | Regular (`15` pp) | AI Security | Clean `Preliminaries` + `Threat Model` + adaptive defense evaluation |
| **LANet** | Regular (`12` pp) | Real-Time Vision | Trade-off `Fig. 1` in Intro + module-named subsections + speed/accuracy Pareto |
| **MENDNet** | Regular (`15` pp) | Financial Time Series | `2 × 2` Related Work grid + explicit `RQ1`–`RQ7` experiment structure |
| **MAN / GCN-MAN** | Regular (`15` pp) | Dynamic Graphs | Synthetic $n$-body sanity check before real-world temporal benchmarks |
| **NCO-VRP** | Survey (`21` pp) | Combinatorial Opt. | Clear solver taxonomy (`L2C`, `L2I`, `L2P`) + standardized inadequacy taxonomy |
| **ERL-Net** | Regular (`14` pp) | Incomplete Multiview | Page-1 `Nomenclature` + bold/underline tables + `mean ± std` stability analysis |
| **RDD** | Regular (`11` pp) | Sequential Rec. | Crisp `11`-page compactness + dedicated `V. Model Complexity and Runtime` |
| **Bi-LLP** | Regular (`15` pp) | Time Series Forecasting | Benchmark suite + industrial case study + `Appendix` ELBO/theory derivations |
| **WMLTC-CLP** | Regular (`15` pp) | Weakly Sup. Text | Separate `Experimental Settings` / `Results` + dedicated `Discussion` & `Limitations` |
| **UltraDiffEdit** | Regular (`15` pp) | Diffusion Editing | Visual failure `Fig. 1` + runtime/OOM memory comparison in `Discussion` |

### Vol. 37, No. 11 (Nov 2026, `16` Regular Papers)

Closest domain exemplars for multivariate time series, resilient filtering, and representation learning lead the roster:

| Short Name | Pages / Tables / Figs | Domain | Notable Structural Feature |
| :--- | :--- | :--- | :--- |
| **ACTFormer** | `14` pp (`10`T / `6`F) | Traffic Flow Forecasting | Adaptive complexity-aware Transformer + `Algorithm` + ablation + efficiency |
| **MoADL-TLSTM** | `13` pp (`6`T / `9`F) | Time-Series Load Forecasting | Hybrid Transformer-LSTM + `Algorithm` + runtime + compact `34` refs |
| **Koopman Resilient Filtering** | `11` pp (`1`T / `6`F) | Stochastic Nonlinear Filtering | Contaminative resilience + `Theorem`/`Proof` + `Algorithm` (`41` eqs) |
| **Statistical Refinement** | `13` pp (`7`T / `7`F) | Statistical Denoising | Formal statistical `Theorem` rigor + complexity comparison |
| **Hawkes Dynamic Graph** | `11` pp (`6`T / `6`F) | Self-Supervised Dynamic Graphs | Compact `11`-page layout + `Theorem` + `Algorithm` + ablation + efficiency |
| **TAFNet** | `15` pp (`6`T / `10`F) | Dynamic Brain Networks | Multiview associative fusion + `Algorithm` + ablation + runtime |
| **Additional No. 11 Regulars (`n = 10`)** | `13–15` pp | Control / RL / Vision | *Output Feedback Control* (`15`p), *Sliding Integral NN* (`13`p), *Multi-AUV RL* (`15`p, `26`F), *Temporal Logic RL* (`15`p, `13`T), *Reward Recovery* (`15`p, `66` eqs), *Manipulation Features* (`14`p, `17`F), *Dual Transformers* (`15`p, `13`T, `105` refs), *MALFM-Captioner* (`13`p, `9`T), *Physically Guided Diffusion* (`14`p, `37` eqs), *Few-Shot SAR Detection* (`15`p, `8`T) |

---

## 3. IEEEtran House-Style Micro-Conventions

### Document Class & Typography
- **Class & Layout:** `\documentclass[journal]{IEEEtran}` (two-column, `10` pt Times Roman body, `8` pt `\footnotesize` for captions, footnotes, and references).
- **Section Hierarchy:**
  - `\section{...}` $\rightarrow$ `I. ALL CAPS`
  - `\subsection{...}` $\rightarrow$ `A. Title Case`
  - `\subsubsection{...}` $\rightarrow$ `1) Run-In Italic:` (ends with colon)
- **Captions:**
  - Table captions centered **above** the table in uppercase/small-caps; define abbreviations and highlight rules (`Bold` / `underline`) inside the caption.
  - Figure captions **below** the figure starting with `Fig. X.` and explaining panel labels `(a)`, `(b)`.

### Text Style, Voice & Cross-References
- **Voice & Tense:** Active first-person plural (`we propose`, `we evaluate` — `9/11` regular papers); present tense for framework mechanics, figures, and tables; past tense for completed experimental runs.
- **Acronym Discipline:** Spell out every acronym as `Full Name (ACR)` at first use independently inside the Abstract and again at first use in the body.
- **No Monospace Font (`0/13` papers):** Never wrap dataset names, model names, metrics, or `RQ1–RQk` in `\texttt{...}`—use plain upright Roman body text (`SMAP`, `MENDNet`, `pA@5`, `RQ1–RQ5`) and reserve `$...$` italics strictly for mathematical variables (`$p_{99.5}$`, `$\ell_2$`, `$K$`).
- **Cross-References (observed `11/11`):**
  - Figures: Always `Fig. 1`, `Fig. 2(a)` (`Figure 1` only if unavoidable at sentence start).
  - Tables: `Table I`, `Table II` (Roman numerals, never `Tab.`).
  - Sections: `Section III-A` (`8/11` vs. `0/11` for `Sec.`).
  - Equations: `(1)`, `(2)` in prose (`Equation (1)` only at sentence start; avoid `Eq. (1)`).

### Citations & Reference Section (`IEEEtran`)
- **In-Text Citations:** Numeric IEEE order-of-appearance brackets via `\usepackage{cite}`: `[1]`, `[1], [2]` (`11/11`), or compressed ranges `[1]–[4]`. Use `Author et al. [N]` (`7/11` regular papers) or concept-led phrasing (`Contrastive methods [12], [13]...`); avoid awkward bare-bracket subjects (`"In [12], it is shown..."`).
- **Reference Section (`\bibliographystyle{IEEEtran}`):** Unnumbered `REFERENCES` heading, `8` pt `\footnotesize`, hanging numeric labels `[1]`, `[2]`, ... strictly in order of appearance.
  - Author format: Initials before surname (`F. Lateef and Y. Ruichek`), `et al.` for `> 6` authors.
  - Title & venue: Sentence-case article titles in double quotes with comma inside (`“Title here,”`); italicized standard IEEE venue abbreviations (`IEEE Trans. Neural Netw. Learn. Syst.`, `in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)`), followed by `vol.`, `no.`, `pp.`, abbreviated month, and year.
- **End Matter:** `Acknowledgments` (funding/reviewers) $\rightarrow$ `Appendix` (if needed, before References) $\rightarrow$ `References` $\rightarrow$ `Author Biographies` (`20/27` regular papers include IEEE bios for camera-ready).

---

## 4. Author-Habit vs. Hygiene Precedence Matrix

Follow **structure** from published TNNLS authors, while obeying **prose hygiene and local project rules** (`AGENTS.md`, `avoid-ai-writing`, `abstract-and-conclusions`):

| Dimension | Published Author Habit in Issue | Action in Our Manuscripts |
| :--- | :--- | :--- |
| **Intro Contribution List** | `23/27` (`85%`) enumerate contributions | **ADOPT** — align 1-to-1 with Intro gaps and ablations |
| **Gap Bridge & Overview Fig** | `10/11` (Dec) bridge Related Work; `9/11` (Dec) show overview fig | **ADOPT** — anchor Section III on `Fig. 1`/`2` and bridge Section II |
| **Setup Quartet & Complexity** | `25/27` (`93%`) measure runtime/cost; `21/27` (`78%`) ablate | **ADOPT** — pair asymptotic bounds with measured latency/cost and dedicated ablations |
| **Title `"Novel"` / `"New"`** | `1/27` used `"Novel"` in title | **REJECT** — forbidden by IEEE TNNLS author guidelines |
| **AI-ism & Transition Tics** | Several papers use `"leverage"`, `"Moreover,"`, `"Furthermore,"`, `"robust"` filler, `"In conclusion,"` | **REJECT** — violates `avoid-ai-writing` and `AGENTS.md` |
| **Em-Dashes in Prose** | Rare/mixed in issue PDFs | **REJECT** — zero em-dashes allowed in prose per local rules |
| **Table Count & Layout** | Up to `14` tables in vision/security papers | **DEFER TO LOCAL CAP** — obey `≤ 5` tables (`[INV-MAX-5-TABLES]`) and `booktabs` (`beautiful-research-tables`) |
| **SOTA / Equivalence Claims** | Some authors generalize gains broadly | **REJECT** — report exact scope, ties, null results, and $95\%$ CIs honestly |
| **Monospace (`\texttt`) in Prose** | `0/13` issue papers use monospace for datasets/models/metrics/RQs | **ADOPT (No `\texttt`)** — use plain upright Roman text; reserve math italics for symbols |
| **Formal Proofs / Theorems** | `9/27` (`33%`) include formal `Theorem`/`Proposition`/`Proof` blocks | **REJECT (`[INV-NO-PROOFS]`)** — omit `\begin{proof}`, `Theorem`/`Proposition`/`Lemma`/`Corollary`, and step-by-step prose proofs; state concise operational design properties and verify empirically |
| **Dense / Redundant Display Math** | Corpus spans up to `66` equations, often displaying routine preprocessing or intermediate matrices | **REJECT (Formula Parsimony)** — target `~6–11` core numbered equations; keep trivial transforms, duplicate per-channel variants, and auxiliary matrices in plain English, with zero `\scriptsize`/`\tiny` equation dumps |
