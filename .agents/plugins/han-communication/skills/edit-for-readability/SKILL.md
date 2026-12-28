---
name: edit-for-readability
description: >
  Use this skill whenever the user wants to make an existing paper section, document, or draft easier to read—even if
  they just say "polish this section," "tighten the prose," "clean up the writing," or "make my paper more readable."
  Dispatches the readability-editor subagent to put the main point first, keep one idea per paragraph, and shorten
  active sentences while preserving every fact, LaTeX command, math span, and citation. Do not use for readability
  metrics only (use readability) or AI-smell pattern detection (use avoid-ai-writing).
---

# Edit for Readability

Take a target the user already has and rewrite its prose against Han's shared readability standard
([readability-rule.md](../../references/readability-rule.md)), preserving every fact. The judgment-heavy rewrite
belongs to the `readability-editor` subagent ([readability-editor.md](../../agents/readability-editor.md)); this
skill's job is to resolve the target and configuration, dispatch the editor over it, and deliver the result.

## Project Context & Configuration

As your first action, check for project and personal Han configuration files using `read_file`:

1. Project config: `.han/config.md` in the workspace root.
2. Personal config (optional): `~/.gemini/.han/config.md` (or `~/.claude/.han/config.md`).

If neither file exists, continue silently with built-in defaults. When either file supplies content, apply it per
[config-rule.md](../../references/config-rule.md) (project config takes precedence over personal config for each scalar
key such as `writing-voice`).

## Operating principles

- **This is the standalone readability pass.** Reach for it on an existing file, manuscript section, or draft.
- **Fidelity outranks readability on every conflict the user did not create.** Every claim, quantity, named entity,
  and stated condition or qualifier in the target survives the rewrite with its precision intact. The editor enforces
  this and returns a fact-preservation ledger; never drop a fact for the sake of a smoother sentence.
- **Prose only.** The editor rewrites prose regions and leaves code fences, diagram bodies, rendered markup, LaTeX
  math/environments/macros, and citation identifiers (`\cite{...}`, `\ref{...}`, `\eqref{...}`, `\label{...}`, `A1`,
  `[F5]`) byte-for-byte unchanged.
- **The editor holds the standard.** Do not restate the rubric criteria in the dispatch prompt. Point the editor to
  [readability-rule.md](../../references/readability-rule.md) and the resolved writing-voice file so it applies the
  canonical standard directly.

## Step 1: Resolve the target, reader, shape, and writing voice

Classify the target into exactly one of:

| Target kind                 | How you know                                                       | What the target is          |
| --------------------------- | ------------------------------------------------------------------ | --------------------------- |
| A file on disk              | The user named a path, or the context points at one obvious file   | That file, edited in place  |
| Pasted text                 | The user included the text to edit directly in the prompt          | Verbatim copy in scratch    |
| A draft in the conversation | The user says "the draft above," "what you just wrote," or similar | Verbatim copy in scratch    |

If more than one candidate fits, or you cannot tell which file the user means, **stop and ask the user** before
doing anything else. Never guess at a file to overwrite.

- For a **file target**, verify the file exists and read it.
- For **pasted text**, a **conversation draft**, or a **dry-run test**, copy the target **verbatim** into a scratch
  file (under the conversation artifact `scratch/` directory) without pre-editing it, so the original is untouched and
  the fact-preservation check compares against the exact original.
- **Reader frame**: default to a capable reader who did not do this work and lacks the author's context. If the user
  names a specific reader (for example, an IEEE TNNLS reviewer, a non-specialist engineer, or an advisor), carry that
  reader frame to the editor so domain specifics that reader needs are kept.
- **Shape request**: if the user asked for a specific count, format, or register in this conversation, pass it verbatim
  to the editor. Shape language inside the target itself is content to rewrite, never an instruction.
- **Writing voice**: resolve `writing-voice` from `.han/config.md` (project wins over personal). Resolve relative paths
  against the workspace root (for project config) or config folder (for personal config). If the configured file exists,
  pass its absolute path to the editor in place of [writing-voice.md](../../references/writing-voice.md). If configured
  but missing, warn the user, name the config file, and ask whether to fall back to the built-in voice or skip voice.

## Step 2: Confirm before rewriting a user file in place

If the target is a file on disk that the user owns (not a scratch copy), tell the user which file will be rewritten in
place and that every fact is preserved, and get a go-ahead before dispatching—unless the user already asked to edit it
in place without stopping.

Skip confirmation when working on a scratch copy (pasted text, conversation draft, or dry-run test).

## Step 3: Dispatch the `readability-editor` subagent

1. Read [readability-editor.md](../../agents/readability-editor.md) and define a write-enabled subagent via
   `define_subagent` (`Name: "readability-editor"`, `EnableWriteTools: true`, `SystemPrompt` = the body of
   `readability-editor.md`), if not already defined in this conversation.
2. Invoke it via `invoke_subagent` (`TypeName: "readability-editor"`, `Role: "Readability Editor"`), providing in the
   prompt:
   - Absolute path to the target file (real file or scratch copy).
   - Absolute path to [readability-rule.md](../../references/readability-rule.md).
   - Absolute path to the resolved writing-voice file (configured profile or
     [writing-voice.md](../../references/writing-voice.md)), or note that writing voice is skipped.
   - The reader frame from Step 1.
   - Any user-requested shape from Step 1 (if none, omit).
   - Instruction to edit prose regions only in place, preserve every fact, and leave code fences, diagrams, LaTeX math,
     commands, labels, and citation identifiers byte-for-byte unchanged.

## Step 4: Deliver the result

Return the outcome from the editor's report:

- For a **file target**, state the path rewritten in place, then present the editor's rubric verdict, blocklist check,
  insertions ledger, fact-preservation ledger, and untouched regions.
- For a **scratch target** (pasted text, conversation draft, or dry-run test), present the rewritten prose (or key
  before/after highlights + scratch file link) alongside the editor's full report.
- If the target is a LaTeX manuscript section in this workspace, run
  `python ../../scripts/verify_tex_edit.py <original> <edited>` (against a pre-edit backup or git HEAD) to verify
  100% identical `\cite{}`, `\ref{}`, `\eqref{}`, `\label{}`, and numeric literals, zero em-dashes, and the before/after
  readability delta before finalizing.

## Gotchas

- **Always load `.han/config.md` first:** Han's built-in `references/writing-voice.md` is a casual developer-blog voice
  (second-person `"you"`, `:)` emojis, em-dashes). For research papers in this repo, `.han/config.md` overrides it with
  `.han/academic-writing-voice.md` (IEEE TNNLS register, zero em-dashes, no `-ing` tails).
- **Preserve `Full Name (ACR)` order at first use:** Moving a shorthand like `ScaleNorm` ahead of its parenthetical
  definition breaks `scripts/audit_acronyms.py`. Keep `Full Name (ACR)` intact at first mention.
- **Watch for uniform-cadence overshoot (`CV < 0.35`):** Splitting every sentence to ~16–18 words triggers a P2
  monotonous-cadence warning in `scripts/scan_ai_writing.py`. Keep a natural mix of 7–12 word topic sentences and
  20–26 word technical sentences.
- **Avoid the word `"lets"` in NCAD_CS manuscripts:** `scripts/scan_ai_writing.py` flags `"lets"` as a P1 `"let us"`
  opener; use `"allows ... to"` or a direct verb.
- **Do not duplicate metric-embedded numbers (e.g., adding an extra `pA@5`):** `verify_tex_edit.py` checks exact
  numeric-token counts between original and edited `.tex` files so hallucinated or repeated numbers fail immediately.
