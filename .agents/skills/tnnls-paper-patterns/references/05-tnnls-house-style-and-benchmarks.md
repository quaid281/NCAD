# TNNLS House Style, Benchmarks & Corpus Reference

Empirical benchmarks and house conventions extracted from all `13` published articles in *IEEE Transactions on Neural Networks and Learning Systems*, Vol. 37, No. 12, December 2026.

---

## 1. Empirical Corpus Benchmarks (Dec 2026 Issue)

| Metric | Regular Papers (`n = 11`) | Surveys (`n = 2`) | Submission / Hygiene Target |
| :--- | :--- | :--- | :--- |
| **Total Pages** | `11–15` (median `15`, mean `13.9`) | `20–21` | `10` std / `15` max (`≤ 13` local target) |
| **Abstract Words** | `159–289` (median `197`, mean `207.3`) | `190–215` | `≤ 250` words, single paragraph, zero math/citations |
| **Index Terms** | `3–5` (median `4–5`) | `3–6` | `3–5` standardized alphabetical keywords |
| **Intro Words** | `674–1,465` (median `1,007`) | `1,151–2,645` | `~800–1,300` words |
| **Related Work Words** | `399–1,691` (median `1,065`) | `1,668–1,715` | `~700–1,300` words |
| **Method Words** | `1,057–3,422` (median `2,755`) | `2,519–3,499` | Scaled to clarity; plain-English motivation first |
| **Conclusion Words** | `104–265` (median `146`) | `97–557` | `~120–220` words, `1–2` paragraphs |
| **Numbered Formulas / Equations** | `4–62` (median `20.0`, mean `21.9`; excl. control outlier: median `16.5`, mean `17.9`, typical `11–27`) | `4–15` | `~11–27` numbered equations; plain-English intuition before equations |
| **Figures (Total / Plots / Diagrams)** | `6–15` total (median `9.0`, mean `9.4`): `5–14` data graphs/plots (median `7.0`, mean `7.7`) + `0–4` diagrams (median `2.0`, mean `1.6`) | `7` (`0–5` plots + `2–7` diagrams) | `~6–10` total (`1–2` diagrams + `5–8` quantitative graphs); vector `.pdf`/`.svg`, external legends |
| **Tables** | `1–14` (median `5.0`, mean `6.3`; typical cluster `4–6`) | `3–6` | Focused core tables (`≤ 5` if locally capped) |
| **References** | `36–88` (median `55`, mean `57.5`) | `170–242` | Strictly supportive, zero citation padding |

### Structural Feature Prevalence (`11` Regular Papers)
- Enumerated contributions in Section I: **`11/11` (`100%`)**
- Explicit gap/contrast bridge in Section II: **`10/11` (`91%`)**
- Dedicated ablation study: **`10/11` (`91%`)**
- Complexity / runtime / efficiency analysis: **`10/11` (`91%`)**
- Overall architecture / pipeline figure: **`9/11` (`82%`)**
- Hyperparameter sensitivity analysis: **`8/11` (`73%`)**
- Qualitative / diagnostic viz / case study: **`8/11` (`73%`)**
- Dataset summary table: **`7/11` (`64%`)**
- Intro teaser/problem `Fig. 1`: **`5/11` (`45%`)**
- Intro organization roadmap paragraph: **`5/11` (`45%`)**
- Formal `Algorithm` block: **`5/11` (`45%`)**
- Formal theorems & proofs: **`2/11` (`18%`)** (plus appendix derivations in `Bi-LLP`)

---

## 2. Corpus Roster (Vol. 37, No. 12, Dec 2026)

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
- **End Matter:** `Acknowledgments` (funding/reviewers) $\rightarrow$ `Appendix` (if needed, before References) $\rightarrow$ `References` $\rightarrow$ `Author Biographies` (`12/13` issue papers include IEEE bios for camera-ready).

---

## 4. Author-Habit vs. Hygiene Precedence Matrix

Follow **structure** from published TNNLS authors, while obeying **prose hygiene and local project rules** (`AGENTS.md`, `avoid-ai-writing`, `abstract-and-conclusions`):

| Dimension | Published Author Habit in Issue | Action in Our Manuscripts |
| :--- | :--- | :--- |
| **Intro Contribution List** | `11/11` use `1)`, `2)`, `3)` list | **ADOPT** — align 1-to-1 with Intro gaps and ablations |
| **Gap Bridge & Overview Fig** | `10/11` bridge Related Work; `9/11` show overview fig | **ADOPT** — anchor Section III on `Fig. 1`/`2` and bridge Section II |
| **Setup Quartet & Complexity** | `10/11` pair ablations + Big-$O$/runtime | **ADOPT** — pair asymptotic bounds with measured latency/cost |
| **Title `"Novel"` / `"New"`** | `1/11` used `"Novel"` in title | **REJECT** — forbidden by IEEE TNNLS author guidelines |
| **AI-ism & Transition Tics** | Several papers use `"leverage"`, `"Moreover,"`, `"Furthermore,"`, `"robust"` filler, `"In conclusion,"` | **REJECT** — violates `avoid-ai-writing` and `AGENTS.md` |
| **Em-Dashes in Prose** | Rare/mixed in issue PDFs | **REJECT** — zero em-dashes allowed in prose per local rules |
| **Table Count & Layout** | Up to `14` tables in vision/security papers | **DEFER TO LOCAL CAP** — obey `≤ 5` tables (`[INV-MAX-5-TABLES]`) and `booktabs` (`beautiful-research-tables`) |
| **SOTA / Equivalence Claims** | Some authors generalize gains broadly | **REJECT** — report exact scope, ties, null results, and $95\%$ CIs honestly |
| **Monospace (`\texttt`) in Prose** | `0/13` issue papers use monospace for datasets/models/metrics/RQs | **ADOPT (No `\texttt`)** — use plain upright Roman text; reserve math italics for symbols |
