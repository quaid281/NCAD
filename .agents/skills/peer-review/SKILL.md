---
name: peer-review
description: >
  Use this skill whenever the user asks for a rigorous peer review, mock referee report, methodological/statistical
  critique, grant review, or pre-submission red-team audit of a research paper, manuscript, preprint, or scientific
  slide deck—even if they just say "roast my paper," "what will IEEE reviewers complain about," or "check my
  methodology and stats." Do not use for copyediting prose readability (use edit-for-readability) or AI-pattern cleanup
  (use avoid-ai-writing).
license: MIT
---

# Scientific Critical Evaluation and Peer Review

Conduct structured, constructive, evidence-grounded peer reviews of scientific manuscripts, preprints, grants, and
presentations. Evaluate every claim against methodological rigor, statistical validity, reproducibility, figure
integrity, and venue reporting standards.

## Reference Loading Guide (Progressive Disclosure)

Load reference files on demand for the current manuscript type or evaluation stage:

| Reference | When to read |
| :--- | :--- |
| [references/review_stages.md](references/review_stages.md) | **Always** when running a full manuscript review (detailed checklists for Stages 2–7: section-by-section audit, statistics, reproducibility, figures, ethics, and clarity). |
| [references/common_issues.md](references/common_issues.md) | When diagnosing methodological flaws, statistical errors, data leakage, or p-hacking patterns. |
| [references/reporting_standards.md](references/reporting_standards.md) | When reviewing clinical, biomedical, or observational studies requiring CONSORT, STROBE, PRISMA, ARRIVE, STARD, or TRIPOD compliance. |
| [references/manuscript_types_and_slides.md](references/manuscript_types_and_slides.md) | When reviewing a **review/meta-analysis, methods paper, short letter, preprint, or presentation slide deck**. |

## 7-Stage Review Workflow

Progress checklist:
- [ ] **Stage 1 — Initial Assessment:** Confirm scope, novelty, central claim, and whether a fatal methodological flaw
      exists before diving into line-by-line edits.
- [ ] **Stage 2 — Section-by-Section Audit:** Check Abstract, Introduction, Methods, Results, Discussion, and References
      using `references/review_stages.md`.
- [ ] **Stage 3 — Methodological & Statistical Rigor:** Verify experimental unit, sample size/power, test assumptions,
      multiple-testing correction, effect sizes + CIs, and zero data leakage.
- [ ] **Stage 4 — Reproducibility & Transparency:** Verify data/code availability, hyperparameters, software versions, and
      whether an independent team could reproduce the main table.
- [ ] **Stage 5 — Figure & Table Integrity:** Check axis scales, error-bar definitions, legibility, and 100% numeric
      consistency between prose, tables, and figures.
- [ ] **Stage 6 — Ethics & Scope Honesty:** Verify IRB/ethics statements (if applicable), honest reporting of null
      results and limitations, and absence of overstated claims.
- [ ] **Stage 7 — Writing Clarity & Structure:** Flag ambiguities, undefined acronyms, or structural bottlenecks that
      obscure the scientific contribution.

## Peer Review Report Template

Structure every formal review with these five sections:

```markdown
## Summary Statement
[3–5 sentences: main objective/methods, key findings, overall significance, and high-level assessment of rigor.]

## Major Comments (Must Address)
1. **[Issue Title — Section/Page/Figure]:**
   - *Concern:* [Exact scientific or statistical gap with concrete evidence from the manuscript.]
   - *Impact:* [Why this affects validity or conclusions.]
   - *Actionable fix:* [Specific experiment, control, analysis, or revision that resolves it.]

## Minor Comments (Clarifications & Polish)
- [Page/Section]: [Specific typo, notation ambiguity, figure label fix, or missing citation.]

## Questions for Authors
1. [Focused question targeting an ambiguous methodological decision or missing detail.]

## Overall Recommendation & Verification Checklist
- **Verdict:** Accept / Minor Revision / Major Revision / Reject (with concise rationale).
```

## Tone & Review Standards

- **Critique the work, never the authors:** Use neutral, objective phrasing (*"The manuscript does not address..."* rather
  than *"The authors failed to..."*).
- **Be specific and actionable:** Every major critique must name the exact section/table/figure and propose a realistic
  remedy.
- **Distinguish fatal flaws from nice-to-haves:** Separate major issues (validity, leakage, unsupported claims) from
  minor clarifications; do not demand unbounded extra experiments outside the paper's scope.
- **Check both strengths and weaknesses:** Acknowledge genuinely strong controls, honest limitations, and solid design
  choices alongside gaps.

## Gotchas

- **Verify numbers across prose, tables, and figures:** One of the highest-yield catches in real reviews is a silent
  mismatch between an abstract headline number, a table cell, and a figure label.
- **Watch for invalid equivalence claims from null p-values:** A non-significant difference ($p > 0.05$) shows no
  statistically significant gap, not statistical equivalence—flag any claim of "identical" or "equivalent" without an
  equivalence test or tight CI.
- **Check the independent statistical unit:** In multi-seed or multi-stream benchmarks, pooling seeds as independent
  samples inflates power; verify seeds are averaged within stream or modeled hierarchically.
- **Never invent missing reviewer citations:** Only recommend specific references you have verified or name the topic
  area generically.
