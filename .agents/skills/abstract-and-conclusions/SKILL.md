---
name: abstract-and-conclusions
description: >
  Use this skill whenever drafting, revising, auditing, or aligning a research paper's Abstract and Conclusions—even if
  the user just asks to "tighten the abstract," "make the abstract and conclusion match," or "check the 250-word limit."
  Enforces Andrade (2011) structure, IEEE standalone acronym rules, quantitative vs. qualitative profiles, and 5-point
  Abstract-to-Conclusion alignment. Do not use for full body-section structure (use tnnls-paper-patterns) or general
  prose readability rewrites (use edit-for-readability).
version: 1.0.0
license: MIT
compatibility: Any AI coding or writing assistant supporting agentskills.io SKILL.md format. Zero project-specific dependencies.
metadata:
  tags: academic-writing abstract conclusions scientific-publishing pmc3136027
  agentskills_spec: "1.0"
---

# Abstract and Conclusions — Scientific Writing & Alignment Skill

Use this skill to draft, audit, or revise a manuscript's **Abstract** and **Conclusions** together so they function as a coherent, honest, standalone pair. Its core abstract rules are adapted from Chittaranjan Andrade (*"How to write a good abstract for a scientific paper or conference presentation"*, *Indian Journal of Psychiatry*, 2011, **PMC3136027**), paired with engineering/IEEE journal conventions and explicit Conclusion-to-Abstract alignment.

---

## Core Principle: Shop Front & Echo Pair

- **The Abstract is the "shop front" (PMC3136027):** Most readers—and searchers on indexing databases—read only the title and abstract. It must stand completely alone without requiring lookup of the main text, figures, or tables.
- **Draft last, verify continuously:** Draft or finalize the abstract and conclusion only after the methodology and final experimental results are settled so every claim matches verified evidence.
- **Link Abstract $\leftrightarrow$ Conclusions without copy-pasting:** Readers and reviewers often read Abstract $\rightarrow$ Figures/Tables $\rightarrow$ Conclusions first. The Conclusions section must answer the exact questions posed in the Abstract's Background, match its evidence ceiling, and synthesize implications and limitations in fresh prose rather than repeating abstract sentences verbatim.

---

## Modes

- **`audit`** (flag only): Check an existing Abstract (and optionally Conclusions + Introduction) against every rule in the Checklist and Alignment Matrix below. Report concrete passes, violations, and surgical fixes without modifying files.
- **`rewrite`** / **`edit`**: Revise the Abstract and Conclusions together (or edit the target file in place), then re-run the checklist.
- **Parameters (ask or infer cleanly from the user/venue):**
  - `--format structured | paragraph` (default: `paragraph` for IEEE/CS journals; `structured` with bold **Background**, **Methods**, **Results**, **Conclusions** headings for clinical/biomedical journals per PMC3136027).
  - `--results-profile quantitative | qualitative` (default: `quantitative` per PMC3136027; switch to `qualitative` when venue or advisor instructs omitting empirical numbers from the abstract).
  - `--word-limit N` (default: `250`, or strict journal cap such as `150`–`250`).

---

## 1. Abstract Rules (PMC3136027 Framework)

Every abstract—whether structured with explicit headings or written as a single flowing paragraph—must cover **four required beats** in order:

### Beat 1 — Background & Gap (`2–3` sentences max)
1. State what is already known and why the problem matters (broad context in one crisp sentence, zero textbook history).
2. Pinpoint what is unknown or broken—the **specific gap** or failure mode in **external prior work**.
3. **Never misclassify internal prior iterations as external state of the art:** Distinguish clearly between *external existing frameworks* (published baselines you compare against) and *internal components or prior design iterations* (which belong in Beat 2 as part of your method/design evolution, if included at all).

### Beat 2 — Methods / Proposed Approach
1. State the primary objective/hypothesis and study design (or proposed architecture/protocol).
2. Name the experimental setting, cohorts/datasets, sample scope, interventions/components, and evaluation or statistical design concisely—omit secondary implementation minutiae and parameter soup.
3. Explain *why* each proposed component exists in plain English without unnecessary internal jargon.

### Beat 3 — Results (Core Weight of the Abstract)
1. **Longest beat of the abstract:** Allocate roughly `35%–45%` of the word budget here.
2. Lead with the **primary outcome** answering the core research question, followed by key secondary or scope-limiting outcomes (including important null results or domain caveats).
3. Respect the active **`--results-profile`**:
   - **`quantitative` (PMC3136027 default):** Report exact primary statistics—sample sizes ($n$), effect magnitudes, percentages, $95\%$ confidence intervals, and exact $p$-values—matching the manuscript tables verbatim. Never use unanchored intensifiers (*"significantly higher"*) without numbers.
   - **`qualitative` (Advisor / IEEE high-level option):** Report exact directional outcomes, dataset/cohort scope, comparative winners/ties, and boundary conditions cleanly without packing raw metrics or percentages into the abstract.
4. Report only results explicitly backed by the manuscript text/tables.

### Beat 4 — Conclusions (`1–2` sentences)
1. Answer the research question directly based **strictly** on Beat 3's findings—never exaggerate significance or extrapolate beyond tested domains/conditions.
2. State the practical, scientific, or clinical takeaway (why a practitioner or researcher should act differently based on this work).

### Hard Formatting & Hygiene Rules for Abstracts (PMC3136027)
- **Word budget:** Strictly $\le$ journal limit (typically `200–250` words for full articles; check exact count programmatically).
- **Zero citations, equations, or footnotes:** Never include `\cite{...}`, displayed equations, raw mathematical formulas, footnotes, or pointers like *"see Table II"*.
- **Acronym discipline:** Avoid abbreviations whenever plain words fit cleanly. Any essential acronym must be spelled out as `Full Name (ACR)` at its first use inside the abstract itself (because the abstract stands alone independently of the body). Limit to $\le 3\text{--}4$ abbreviations.
- **Keywords / Index Terms:** Provide `3–5` (or up to `10` if journal allows) standardized indexing keywords below the abstract (no overlap with title words unless essential per venue rules).

---

## 2. Conclusions Section Architecture

The manuscript's **Conclusions** (or **Conclusion and Future Work**) section should follow this 4-move flow, typically in `1`–`2` concise paragraphs:

1. **Core Answer (`1–2` sentences):** Directly resolve the central question/hypothesis motivated in the Introduction and Abstract's Background, summarizing what the evidence established as a unified narrative.
2. **Synthesized Takeaways Across Evidence Tiers (`2–3` sentences):** Group findings by scientific role (primary comparisons, controls/ablations, generalization boundaries) rather than re-listing raw table rows—unless quantitative headline deltas reinforce an engineering trade-off clearly.
3. **Honest Boundaries & Limitations (`1–2` sentences):** State explicitly where the method failed, tied, or rested on narrow assumptions (dataset composition, capacity constraints, non-stationarity), matching the manuscript's Discussion and keeping claims strictly within measured evidence.
4. **Actionable Future Directions (`1–2` sentences):** Name concrete technical extensions that directly attack the stated limitations (no vague *"explore more datasets"* filler).

**Avoid in Conclusions:**
- Verbatim copy-paste from the Abstract or Introduction.
- Introducing any *new* dataset, metric, experiment, or claim not already proved in Results.
- Generic celebratory closers (*"paves the way for a paradigm shift..."*, *"opens exciting avenues..."*).

---

## 3. The 5-Point Abstract $\leftrightarrow$ Conclusion Alignment Matrix

When auditing or editing both sections together, verify all five invariants:

| Invariant | Check Question | Failure Mode to Fix |
| :--- | :--- | :--- |
| **1. Claim Parity** | Does every takeaway and limitation in the Abstract's Beat 4 match the Conclusions' scope and caveats? | Abstract omits a tie/negative scope condition stated in Conclusions (or vice versa). |
| **2. Zero Orphaned Entities** | Is every baseline family, internal module, or cohort mentioned in the Abstract consistently framed in the Conclusions and Results? | Abstract highlights a retired component removed from the paper, or Conclusions introduces a headline winner missing from the Abstract. |
| **3. Evidence Ceiling** | Do causal verbs (*establishes, demonstrates, shows*) stay within what the study design proved (e.g., correlation vs. causation; ECG-dominated vs. universal)? | Abstract claims "cross-domain generalization" while Conclusions admits 95% of holdout streams come from one domain. |
| **4. Distinct Phrasing** | Are Abstract Beat 4 and Conclusions written with fresh synthesis rather than copy-pasted text? | Identical consecutive sentences across Abstract and Section IX. |
| **5. Terminology & Acronym Lock** | Do both use the exact same model name, baseline labels, and defined terms? | Mixing legacy model nicknames with final names, or assuming body acronyms carry over into the Abstract. |

---

## 4. 12-Point Audit Checklist

Run through these checks before finalizing:
1. Standalone test: Would an outside specialist understand the whole paper from the Abstract alone?
2. Background brief (`2–3` sentences) and pinpoints the concrete gap in external literature?
3. Zero confusion between external baselines and internal prior design iterations?
4. Proposal and experimental setup clear without jargon or implementation clutter?
5. Results beat is the longest segment and prioritizes primary over secondary findings?
6. Results match the chosen `--results-profile` (`quantitative` exact numbers vs. `qualitative` zero numbers)?
7. Conclusions beat (`1–2` sentences) closes the Abstract directly from the stated results?
8. Abstract stays strictly within the journal word limit (`<= 250` words default)?
9. Zero citations, equations, or footnotes inside the Abstract?
10. Zero undefined acronyms inside the Abstract (each `Full Name (ACR)` defined independently of body)?
11. `3–5` (or journal-compliant) standardized Keywords / Index Terms included?
12. All 5 rows of the **Abstract $\leftrightarrow$ Conclusion Alignment Matrix** pass against the manuscript Results/Tables?

---

## Gotchas

- **Abstract acronyms stand completely alone:** Even if `FPR`, `ZCA`, or `ECG` is defined in Section I, `scripts/audit_acronyms.py` audits the Abstract separately—every acronym used inside `\begin{abstract}` must be defined as `Full Name (ACR)` inside the Abstract itself.
- **Count words strictly inside `\begin{abstract}...\end{abstract}`:** Do not count `\begin{IEEEkeywords}` toward the 250-word IEEE TNNLS limit, and keep zero citations, footnotes, or inline math inside the Abstract.
- **Avoid stacked parentheticals in dense abstracts:** Packing `(ZCA)`, `(11.7k weights)`, `(DSM)`, and `(20.1k)` into one sentence trips `scan_ai_writing.py` P2 readability (`>= 3` parentheticals)—split flagship and companion detectors into two crisp sentences.
