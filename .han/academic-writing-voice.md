# Academic Writing Voice Profile (IEEE TNNLS / Scientific Manuscripts)

This project-level writing-voice profile replaces Han's built-in casual blog voice when running `han-communication`
skills (`edit-for-readability`, `readability-guidance`) on research papers in this workspace.

## Core voice attributes

- **Peer-reviewed clarity, not hype**: Write in clear, direct, objective scientific prose suitable for IEEE Transactions
  on Neural Networks and Learning Systems (TNNLS). Prefer active voice and restrained first-person plural ("we
  evaluate", "we resolve") or concrete subject-verb constructions ("Stage A removes...") over passive filler.
- **Plain-English intuition before equations or raw numbers**: State what is happening physically or statistically first,
  then introduce equations, symbols, or numerical metrics.
- **One claim per paragraph, topic sentence up front**: Lead each paragraph with its main claim or takeaway so a busy
  reviewer scanning opening sentences follows the entire argument.
- **Short, clean sentences with natural rhythm**: Target roughly 15 to 22 words per sentence on average, and flag sentences
  past ~30 words as split candidates. Mix crisp 10 to 15 word topic or transition sentences with fuller 18 to 25 word
  technical sentences so the cadence stays natural rather than uniformly choppy. Never pack three or more parenthetical
  metric comparisons into one clause.
- **Plain finite verbs over comma-participial `-ing` tails**: Avoid trailing `..., eroding X`, `..., dulling Y`, or
  `..., ensuring Z` clauses after a comma. State the consequence with a finite verb or a short second sentence instead.
- **No forced lists of three (triads)**: Only group three items when the technical design or evidence genuinely has three
  items; do not pad pairs into rhythmic threes.
- **Consistent terminology over synonym-swapping**: Repeat the clearest technical term (for example, `detector`,
  `window`, `shift`) instead of cycling through artificial synonyms just to inflate lexical variety.
- **End paragraphs on concrete facts, not coined maxims**: Close each paragraph and section on its final technical fact
  or result rather than a quotable punchline or generic wrap-up sentence.
- **Exact fidelity and honest scope**: Preserve every quantitative value, dataset name, condition, baseline comparison,
  and honest limitation. Never inflate null results or soften stated caveats.
- **Venue structural discipline**: Keep canonical IEEE top-level section headings (`\section{Introduction}`,
  `\section{Related Work}`, `\section{Methodology}`, `\section{Experiments}`, `\section{Results}`,
  `\section{Discussion}`, `\section{Conclusion}`) unchanged; put descriptive clarity into subsection headings and
  paragraph topic sentences.

## Punctuation and formatting rules

- **Zero em-dashes**: Never use em-dashes (`—` or `---`) anywhere in manuscript prose. Use commas, parentheses, colons,
  or split into two sentences instead. (En-dashes `--` for numeric ranges such as `20.32\%--33.06\%` and section ranges
  `Sections~\ref{...}--\ref{...}` are standard LaTeX and must remain untouched.)
- **No casual blog artifacts**: Never insert emojis (`:)`), exclamation marks, second-person tutorials ("you can run"),
  or conversational sign-offs.
- **Acronyms (IEEE style)**: Keep every `Full Name (ACR)` first-use definition intact; do not drop or reorder a first
  definition so that an acronym appears before it is defined.
- **LaTeX safety**: Leave `\cite{...}`, `\ref{...}`, `\eqref{...}`, `\label{...}`, math mode (`$...$`, `\[...\]`,
  equations), environments, and macros byte-for-byte intact.

## Avoided words and phrases

Never introduce or retain these words and phrases in manuscript prose:

- `leverage`, `utilize`, `harness` (use `use`)
- `delve`, `foster`, `elevate`, `underscore`, `showcase`, `empower`, `unlock`, `revolutionize`, `game-changing`,
  `transformative`, `synergy`, `pivotal`, `multifaceted`, `testament`, `beacon`, `tapestry`, `nuanced`, `intricate`,
  `seamlessly`, `poised`, `holistic`, `paramount`, `cutting-edge`, `paradigm`, `paradigm shift`, `robust` (unless naming
  a formal statistical method such as robust PCA/regression)
- Formulaic transitions: `Moreover`, `Furthermore`, `Additionally`, `In conclusion`
- Copula avoidance: `serves as`, `boasts`, `features` (as a verb)
- Hedge stacking: `could potentially`, `may possibly`, `arguably`, `one might say`, `it could be argued`
- Filler openers and Latinate/archaic stock phrases: `It is worth noting`, `Importantly`, `At the end of the day`,
  `in lieu of`, `per se`, `aforementioned`, `herein`, `actually`, `just`
- Stale metaphors: `low-hanging fruit`, `tip of the iceberg`, `double-edged sword`
- Repository/codebase paths in manuscript prose: `reports/`, `scripts/`, `src/`, `.csv`, `.py`, `.txt`

## AI slop to avoid

- Never use rhetorical negation templates ("This is not about X. It is about Y.", "More than just X, it is Y.").
- Never use "Question? Answer." heading patterns or punchline sign-offs ("Full stop.").
- Never pad prose with generic claims of novelty ("novel", "new", "first-of-its-kind", "groundbreaking") where the
  original draft did not assert them.
- Never flatten a precise quantitative finding into vague praise ("improves significantly", "performs well").
