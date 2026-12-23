---
name: explanation-guidance
description: >
  Surfaces Han's shared standard for explaining technical work to a reader who will not implement it, so questions,
  confirmations, and explanations state a concrete observable outcome rather than an internal mechanism or unintroduced
  jargon. Use when explaining a technical consequence, asking a decision question, or summarizing trade-offs for a
  reader who will not open the code.
---

# Explanation Guidance

You have loaded `explanation-guidance` to source Han's shared explanation standard before writing a conversational turn
to a person. Apply it as you write, then continue your workflow.

## Step 1: Read the standard

Read [explanation-rule.md](../../references/explanation-rule.md) in full so its concrete-outcome requirement, four-part
form, unintroduced-term test, and consequence-before-detail rule enter your context.

## Step 2: Hold the reader while you write

- Write for a capable reader who knows the problem domain but will not open the code.
- Name something they could observe rather than the internal mechanism that produces it.
- Before using a term, check whether it appears in the user's request or this conversation; if not, replace it with a
  concrete outcome instead of defining jargon mid-turn.
- Put the consequence first; put file paths, identifiers, and line numbers below it or omit them.
