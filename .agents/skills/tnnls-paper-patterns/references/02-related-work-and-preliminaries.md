# Section II (Related Work & Preliminaries) — TNNLS Playbook

Derived from all `11` regular research papers in IEEE TNNLS Vol. 37, No. 12 (Dec 2026).

---

## 1. Structural Role & Length

- **Standard Section Heading:** `II. RELATED WORK` (`9/11` regular papers).
- **Preliminaries Variant (`2/11` regular papers):** Use `II. PRELIMINARIES` when formal background definitions, graph theory, diffusion equations, or a security threat model must precede the method (e.g., *An Adaptive Dynamic Programming Framework* and *Chameleon*).
- **Word Budget:** `399–1,691` words across standard Related Work sections (median **`1,065`** words; up to `~2,390` words when full mathematical Preliminaries + Problem Formulation sit in Section II).

---

## 2. Thematic Partitioning (`2–4` Subsections)

Never write Section II as a flat wall of citations. Partition it into **`2–4` lettered subsections (`A.`, `B.`, `C.`, optionally `D.`)**, where each subsection corresponds directly to one methodological pillar of your paper:

| Example Paper | Section II Subsections | How It Maps to the Method |
| :--- | :--- | :--- |
| **ERL-Net** | `A. Incomplete MVC`, `B. Energy-Based Models` | Task domain + core modeling tool |
| **RDD** | `A. Contrastive Learning in SR`, `B. Overcorrelation and Oversmoothing`, `C. Debiasing in SR` | Architecture family + two targeted failure modes |
| **MENDNet** | `A.`–`D.` (`2 × 2` grid: Individual vs. Correlated × Price-Only vs. Multi-Source) | Clean taxonomy placing proposed model in empty quadrant |
| **Chameleon** | `A. Backdoor Attacks`, `B. Backdoor Defenses`, `C. Diffusion Models`, `D. Threat Model` | Literature + foundational math + threat scope |

When a subsection covers two distinct sub-approaches, use IEEE `\subsubsection` run-ins (e.g., `1) Imputation-Free Methods:` and `2) Imputation-Based Methods:`).

---

## 3. Synthesis Over Laundry-List Rule

Reviewers penalize *"Author A [1] proposed X. Author B [2] proposed Y."* citation dumps. Published TNNLS papers follow three synthesis rules:
1. **Group by mechanism:** Cluster works sharing the same design assumption (`[12]–[15]`) and summarize their common strength and shared failure mode in `1–2` sentences.
2. **Reserve individual callouts for key baselines:** Mention specific named methods only when they are direct competitors in your Section IV/V tables or represent a turning point in the taxonomy.
3. **Point to surveys for exhaustive catalogs:** Cite recent surveys (`For a comprehensive overview, readers are referred to [X]`) instead of listing `30` peripheral papers.

---

## 4. The Explicit Contrast / Gap Bridge (`10/11` regular papers)

End each thematic subsection—or dedicate the closing paragraph of Section II—to an explicit **contrast bridge** connecting literature limitations to your Section III design:
- **Per-subsection mini-bridge:** State in `1–2` sentences why that family falls short under your target regime (e.g., assumes stationary distributions, requires future context, or lacks causal calibration).
- **Section-end synthesis:** Contrast the proposed approach against the closest baseline family cleanly without overclaiming.
- **Optional Conceptual Comparison Table (`Table I`):** Three papers (`DS-MADDPG`, `MAN`, `Chameleon`) use a compact `Table I` summarizing methodological properties (`✓`/`✗` across dimensions like *causal*, *memory-efficient*, *assumption-free*). Only add one if your manuscript table cap permits it; otherwise keep the contrast in concise prose.

---

## 5. Preliminaries & Nomenclature Placement

If your paper introduces dense mathematical notation:
- **Option A (`Nomenclature` block):** Place a compact two-column `NOMENCLATURE` table/list on page 1 or at the start of Section II/III (seen in `ERL-Net`).
- **Option B (`Section III-A` Problem Formulation):** Keep Section II purely for Related Work and establish all inputs, spaces, operators, and symbol conventions cleanly at the start of `Section III-A` (`7/11` regular papers).

---

## 6. Section II Audit Checklist

1. Are subsections (`A.`, `B.`, `C.`) organized by **methodological theme/pillar** rather than chronological order?
2. Are citations grouped into mechanism families rather than one-sentence-per-paper laundry lists?
3. Does every major baseline family tested in `Section IV/V` appear and get fairly contextualized in `Section II`?
4. Does `Section II` close with a concrete contrast/gap bridge motivating `Section III`?
5. Is every acronym and technical term defined at first use in the body independently of the Abstract?
