---
name: readability
description: >
  Use this skill when the user asks to compute objective readability scores (Flesch Reading Ease, Flesch-Kincaid Grade,
  Gunning Fog, SMOG, average sentence length, and sentence-length burstiness) for a file or passage. Computes metrics
  and diagnostics only—do not use to rewrite prose for readability (use edit-for-readability instead).
---

# Analyze Readability

Compute deterministic readability metrics using the bundled Python script rather than estimating syllable or word
counts by hand.

## Workflow

1. **Run the bundled scorer** on the user's file (or pipe pasted text via stdin; `.tex` files strip LaTeX commands,
   citations, equations, and figure/table environments automatically):
   ```powershell
   & "C:/Users/andre/anaconda3/envs/alpha/python.exe" .agents/skills/readability/scripts/compute_readability.py <path>
   ```
   Pass `--tex` when piping raw LaTeX snippets via stdin, or `--json` for structured output.
2. **Present the results** using the output format below, pairing the scores with 2–4 concrete, text-grounded
   recommendations (e.g., splitting sentences `> 30` words or raising sentence-length `CV` above `0.35`).

## Output Format

```markdown
## Readability Analysis

### Scores
| Metric | Score | Meaning |
| :--- | :---: | :--- |
| Flesch Reading Ease | [X] | [interpretation] |
| Flesch-Kincaid Grade | [X] | [grade level] |
| Gunning Fog Index | [X] | [years of education] |
| SMOG Index | [X] | [grade level] |

### Statistics
- Words: [X] | Sentences: [X]
- Sentence length: avg [X] words, max [X] words, >30w: [X], CV: [X]
- Complex words (3+ syllables): [X] ([Y]%) | Est. passive sentences: [X]

### Recommendations
1. [Specific text-grounded suggestion]
2. [Specific text-grounded suggestion]
```

## Interpretation Guide (Flesch Reading Ease)

| Score | Grade | Typical Audience |
| :--- | :--- | :--- |
| 90–100 | 5th | Very easy |
| 70–89 | 6th–7th | Easy / conversational |
| 50–69 | 8th–12th | Standard / plain technical |
| 30–49 | College | Dense technical / scientific |
| 0–29 | Graduate | Heavy academic (expect 20–45 for IEEE Transactions prose) |

## Gotchas

- **Never count syllables or compute Flesch/Fog/SMOG mentally:** Always run `scripts/compute_readability.py`; manual LLM
  estimates drift significantly on technical vocabulary.
- **Do not chase consumer-blog Flesch targets on IEEE papers:** Multi-syllable domain nouns (*covariance*, *calibration*,
  *electrocardiogram*) keep Flesch Ease around 20–45 even in very clear IEEE prose—prioritize average sentence length
  (15–22 words), `0` sentences `> 30` words, and cadence `CV >= 0.35`.
- **Keep this skill read-only:** Return scores and recommendations only; if the user wants prose rewritten, switch to
  `edit-for-readability`.
