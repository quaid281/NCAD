---
name: readability-guidance
description: >
  Surfaces Han's shared Human-Readable Output Standard — the readability rule and the writing-voice profile — into your
  own context before drafting prose, so you draft in voice and run the standardized 8-criterion self-check against one
  canonical copy. Use before drafting a paper section, technical report, specification, or explanation that a human
  will read end to end. Does not run the adversarial rewrite pass — use edit-for-readability for that.
---

# Readability Guidance

You have loaded `readability-guidance` to source Han's shared readability standard before drafting prose. Apply what it
surfaces while you draft and self-check, then continue your main workflow.

## Step 1: Resolve the writing-voice source, then read the standard

1. Check `.han/config.md` in the workspace root (and optionally `~/.gemini/.han/config.md` or `~/.claude/.han/config.md`)
   via `read_file`. Follow [config-rule.md](../../references/config-rule.md) for precedence (project wins over personal)
   and path resolution.
   - If `writing-voice` is set and the file exists, use it in place of the built-in voice profile.
   - If `writing-voice` is set and missing, warn the user (naming which config file declared it) and ask whether to use
     the built-in profile or skip voice rules.
   - If unset, use the built-in profile at [writing-voice.md](../../references/writing-voice.md).
2. Read the canonical reference files in full so their content enters your context:
   - [readability-rule.md](../../references/readability-rule.md)
   - The resolved writing-voice profile (configured file or [writing-voice.md](../../references/writing-voice.md)).

## Step 2: Hold the audience frame while you draft

Write for a capable reader who did not do this work and lacks the author's context—or for the specific expert reader
named by the user (such as an IEEE TNNLS peer reviewer). The frame governs *how* facts are presented (main point first,
plain framing, progressive disclosure), never whether required technical specifics appear.

## Step 3: Apply the standard in stages

1. **Draft with structure built in**: main point first, descriptive headings (respecting canonical venue section titles
   in manuscripts), one idea per paragraph, short active sentences, progressive disclosure, technical detail after
   plain-English intuition.
2. **Run the standardized 8-criterion self-check** from [readability-rule.md](../../references/readability-rule.md) over
   prose regions only—never modifying code fences, diagrams, LaTeX math/macros, or citation identifiers.
3. **For existing drafts or final polish**, dispatch `edit-for-readability` so the dedicated `readability-editor`
   subagent runs an adversarial rewrite pass with a fact-preservation ledger.
