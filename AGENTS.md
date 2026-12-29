# AGENTS.md — NCAD_CS

## Hard Rules

- **Page limit (temporarily suspended during advisor-revision expansion):**
  Target venue is IEEE Transactions on Neural Networks and Learning Systems
  (TNNLS). Standard full paper length is 10 pages; over-length charge is
  $200/page beyond 10 pages up to a 15-page cap (author budget allows at most
  3 extra pages, i.e., a **final submission target of 13 pages total**). The
  hard page-limit gate is temporarily lifted so new advisor-requested material
  can be drafted first and condensed back to $\le 13$ pages prior to final
  submission (`--enforce-page-limit` re-enables enforcement). Compile
  `paper/NCAD_CS/NCAD_CS.tex` (the sectioned master that Overleaf also builds)
  before committing to verify clean compilation and other quality gates. Everything
  must fit directly in the main manuscript.
- **Table cap (`[INV-MAX-6-TABLES]`): the manuscript must contain at most 6 tables total.** Do not exceed 6 `\begin{table}` / `\begin{table*}` environments in the compiled manuscript (`paper/NCAD_CS/NCAD_CS.tex` and its `sections/` inputs). Consolidate secondary breakdowns into existing multi-panel tables or summarize them concisely in prose before adding a new table.
- **No supplementary papers (fully self-contained manuscript):** There must be
  no companion supplement paper (no `NCAD_CS_supplement.tex` or external
  S-sections). Reviewers evaluate the main paper alone; central claims, causal
  vs. buffered evaluation tables, drift analyses, baseline comparisons
  (including NCAD), and core ablations must never depend on an external
  supplement. All claims, evidence, and methodology must be addressed
  directly within the main manuscript (`paper/NCAD_CS/NCAD_CS.tex`
  built from `sections/`) while targeting the final 13-page TNNLS ceiling prior to submission. Never
  defer reviewer-facing findings to a supplement. Non-manuscript artifacts and
  raw diagnostic logs belong in repository `reports/`, not in a submitted
  supplement document.
- **Never let manuscript claims exceed the measured evidence.** Latent
  predictive residuals reduce false alarms; the physics-inspired
  regularizers show no reliable aggregate benefit — report them as honest
  null results, not advantages. The held-out calibration benchmark
  (65/17.5/17.5 + 64-step isolation gap, standard SPOT u=0.98, q=1e-3) is
  the primary evidence; buffered ("smear") and strictly causal ("trailing")
  mappings must always be reported separately and labeled.
- **Strict Loss & Architectural Parsimony (.agents/skills/loss-and-architecture-parsimony/SKILL.md):** Never bloat compute_objective with multi-term penalty soup or redundant regularizers. Geometric, spectral, and manifold constraints (Crouzeix numerical-range contractivity, Stiefel orthogonality $\mathrm{St}(d_s, D)$, Admissible Stress Cone $\mathcal{S}_+^{d_s}$, Littlewood-Paley partition of unity, Hankel resolvent trace, Cohn-Elkies Fourier positivity) must be enforced **structurally inside the architectural layers**, not via ad-hoc loss penalties. In ReynoldsStressJEPAModel, the training objective must remain strictly parsimonious ($\mathcal{L} = \mathcal{L}_{\text{pred}} + \alpha_{\text{stress}}\mathcal{L}_{\text{stress}}$) with zero duplicate forward passes, zero imported SVD/Lyapunov penalties, and zero heuristic box clamps where algebraic bounds already hold. Enforce **`[INV-NO-REDUNDANCY]`**: never stack back-to-back normalizations (`nn.LayerNorm` immediately before `F.layer_norm`), consecutive linear projections without a nonlinearity, or depth blocks that attenuate anomaly divergence without improving effective rank ($R_{\text{stab}}$) in `LayerActivationTracer`.
- **Zero Heuristic Soup, Dev-Only Freezing & Honest Naming (`[INV-ZERO-HEURISTIC-SOUP]`, `.agents/skills/loss-and-architecture-parsimony/SKILL.md`):** Prevent ad-hoc rule engineering and benchmark overfitting across scoring heads, routers, and memory modules (`src/scoring/`, `src/models/`):
  1. *Magic-constant cap ($\le 4$ free thresholds per module):* Never build multi-branch `if/elif` decision trees gated by hand-tuned constants (e.g., `ICC_tot`, `g_slow`, `ramp_max_drift`, `switch_max_drift`, `rel_settle_frac`, `q_thresh`, `max_top1_var`). Prefer scale-free or data-derived normalization (exact empirical quantiles, parameter-free spectral splits); every surviving threshold must show flat behavior across a $\pm 30\text{--}50\%$ sensitivity sweep.
  2. *Strict dev-only freezing (`[INV-FROZEN-DEV-ONLY]`):* Never tune gates, eviction rules, or router cutoffs after inspecting per-stream failures on evaluation benchmarks (`archive118`, `act11`, `rem24`, `GECCO`, `Exathlon`, or holdout sets). Freeze all hyperparameters on a small development subset (or synthetic probes) *before* touching primary or holdout benchmarks, and require $\ge 2$ independent untouched datasets before claiming cross-domain generalization (never extrapolate from a single $G=1$ dataset such as GHL).
  3. *Fair input-matched classical control:* Whenever a module reads inputs that neural baselines discard (e.g., raw unnormalized channel levels before `LayerNorm`), benchmark it against the simplest matching classical control on those identical inputs (e.g., minor-subspace PCA-CUSUM).
  4. *Honest mechanism naming (`[INV-HONEST-NAMING]`):* Never brand classical statistical or signal-processing rules with physics or neuroscience terminology (*Laminar*, *Turbulence*, *BTSP*, *Synaptic Plasticity*) unless the stated mathematical mechanism is genuinely implemented in code.
  5. *Post-hoc mechanism cap (`[INV-MAX-3-POSTHOC]`):* Any new or refactored scoring/monitoring pipeline in `src/scoring/` or `src/models/` may chain **at most 3 distinct post-hoc mechanisms** after the frozen neural forward pass (excluding the shared threshold rule such as `p99.5` or `SPOT`). Every transform (whitening, ratio blending, expansion, baseline tracking, peer subtraction, damping, memory lookup, or nonlinear pooling) counts toward this cap; defensive blends and null-effect dampers must be pruned whenever drop-one ablation shows no significant gain, shifting representation conditioning into the neural model rather than stacking downstream patches.
- **Code & Test Hygiene, Modularization & Anti-Bloat Guard (.agents/skills/code-hygiene-and-modularization/SKILL.md):** Enforce $\le 800$ LOC per file (`[INV-800LOC]`, Facade package pattern), $\le 20$ files per directory across `src/` and `tests/`, root-cause solution elegance (`[INV-ELEGANCE]`), zero structural or copy-paste redundancy across model classes (`[INV-NO-REDUNDANCY]`), autograd/CUDA/DataFrame memory hygiene (`.detach()`, host-CPU checkpoint snapshots, `try/finally` hook removal, no `df.iterrows()`), and 100% passing `pytest` verification.
- **Do not commit large CSV artifacts** (gitignored) except the reviewer-
  facing diagnostics whitelisted in `.gitignore` (`stream_manifest.csv`,
  `evt_tail_diagnostics.csv`, `lp_filterbank_*.csv`,
  `heldout_reynolds_covmodes.csv`).
- **No Proofs Policy (`[INV-NO-PROOFS]`):** Never include formal `\begin{proof}`, `\begin{theorem}`, `\begin{proposition}`, `\begin{lemma}`, `\begin{corollary}`, `\newtheorem`, `\usepackage{amsthm}`, or step-by-step prose proof derivations (induction, Cauchy--Schwarz/triangle-inequality proofs, Jacobian differentiation proofs) in any manuscript. Present architectural design properties and operational blind spots in concise plain English with key equations, and validate them via controlled empirical stress probes (enforced automatically by `scripts/scan_ai_writing.py` and `.agents/skills/avoid-ai-writing/SKILL.md` Rule 26).
- **Readability, Plain-English Motivation, Anti-Clutter & Zero Formula/Margin Spills Invariant:** Readability is a top-tier priority whenever writing or editing the manuscript. The paper must be easy to read, digest, and follow from start to finish:
  1. *Plain-English mechanism first:* Every design property, equation, table analysis, and architectural subsection must first state its plain-English physical or statistical intuition ("what is happening and why") before introducing equations or raw numbers.
  2. *No parenthetical number-piling or defensive table clutter:* Never stuff three or more parenthetical metric comparisons into a single clause, and never bloat tables with redundant threshold variants, legacy ablations, or pooled sub-tables when a concise 1–2 sentence summary in prose is clearer. Keep tables focused on the core scientific comparisons.
  3. *Equation layout:* Never cram three or more multi-term formulas (`\sum`, `\frac`, `\int`) inline into a single run-on paragraph. Multi-term display equations must be broken cleanly across lines (`aligned`) so that the compiled PDF has **zero `Overfull \hbox` margin spills** (enforced automatically by `scripts/build_and_verify_manuscript.py` and `scripts/scan_ai_writing.py`).
- **Always scan the manuscript with `.agents/skills/avoid-ai-writing/SKILL.md`:** Before committing any
  manuscript or documentation changes, always audit all paper sections
  against `.agents/skills/avoid-ai-writing/SKILL.md`
  via `C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/scan_ai_writing.py`
  (also enforced automatically by `scripts/build_and_verify_manuscript.py`).
  Zero tolerance for P0 credibility killers (including codebase relative paths in
  manuscript prose: `reports/`, `scripts/`, `src/`, `.csv`, `.py`, `.txt`; readers
  lack repository access), P1 word-list violations (`delve`,
  `leverage`, `harness`, `robust`, `pivotal`, `multifaceted`, `testament`,
  `beacon`, `tapestry`, `foster`, `elevate`, `underscore`, `nuanced`,
  `intricate`, `seamlessly`, `poised`, `holistic`, `paramount`, `cutting-edge`,
  `paradigm`), formulaic transitions (`Moreover`, `Furthermore`, `Additionally`,
  `In conclusion`), copula avoidance (`serves as`, `boasts`, `features` as verb),
  and hedge stacking (`could potentially`). Zero em-dashes are allowed in prose
  (0 total).
- **Define acronyms at first use (IEEE style):** Before committing any
  manuscript change, run
  `C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/audit_acronyms.py`.
  Every acronym must be spelled out in the form `Full Name (ACR)` at its
  first use, and the abstract must define its own acronyms because it stands
  alone. Dataset, model, and product proper names (SMAP, TimesNet, PyTorch)
  are exempt via the allowlists in the script. Fix every reported item. The
  check is also enforced automatically by `scripts/build_and_verify_manuscript.py`.
  Add a new false positive to the allowlist in the script instead of ignoring
  the report.
- **Git:** work on `dev`; the user syncs/pushes `main`. Use the standard
  Devin commit trailer (`Generated with [Devin]` / Co-Authored-By).
- **Overleaf Sync & Heavy Binaries:** Never link Overleaf to `quaid281/NCAD`
  (historical pack exceeds Overleaf's GitHub sync limit). Mirror each paper to
  its lightweight companion repo (`main`) via
  `scripts/sync_btsp_overleaf.py --paper <btsp|galilean> --push`:
  `paper/BTSP Inspired NN/` $\rightarrow$ `https://github.com/quaid281/NeuralBTSP-paper.git`;
  `paper/Fluid Dynamic Inspired NN/` $\rightarrow$ `https://github.com/quaid281/Galilean-Quotient-paper.git`
  (copies root `.tex`, `latexmkrc`, `.bib`, optional `REPRODUCIBILITY.md`,
  `sections/*.tex`, and `figures/*.pdf`; excludes compiled PDFs, `.svg`
  duplicates, and LaTeX build caches). Never commit `*.mp4`, `*.blend`, or
  `*.blend1` animation binaries to `quaid281/NCAD`.

## IEEE TNNLS Guidelines & Article Structure

Guidelines references:
- Submission guidelines: https://cis.ieee.org/publications/t-neural-networks-and-learning-systems/tnnls-guidelines-for-paper-submission
- Article structure: https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-the-text-of-your-article/structure-your-article/

Key requirements:
- **Page Limits (Full Papers):** Standard length is 10 pages. Overlength cap
  is 15 pages ($200 per page over 10 pages). Final submission target is
  $\le 13$ pages (temporarily suspended during active drafting/expansion).
- **Title:** Specific, concise, and descriptive. Avoid assertions of novelty
  such as "new" or "novel".
- **Abstract:** Exactly one paragraph, up to 250 words. Self-contained:
  no math symbols, equations, footnotes, or citations. Include 3–5 standardized
  keywords from the IEEE Thesaurus.
- **First Footnote (Unnumbered):** Structured into three mandatory paragraphs:
  1. Dates (received, revised, accepted); corresponding author name;
     financial support and funding sources; disclosure of any prior
     conference presentation (with DOI) or thesis material.
  2. Author affiliations: department, institution, city, state/province,
     country, and corresponding author email address.
  3. IEEE-provided notice for color figures (omit supplementary materials
     notice; the manuscript is fully self-contained without a supplement).
- **Section Ordering:** Title $\rightarrow$ Abstract $\rightarrow$ Keywords
  $\rightarrow$ First Footnote $\rightarrow$ Introduction $\rightarrow$
  Methodology $\rightarrow$ Equations (typeset via IEEE guidelines)
  $\rightarrow$ Results (tables for numerical values, figures for trends)
  $\rightarrow$ Discussion $\rightarrow$ Conclusion (no inflated claims)
  $\rightarrow$ References (strictly supportive, no citation padding)
  $\rightarrow$ Acknowledgments.

## Environment

- **Python:** `C:/Users/andre/anaconda3/envs/alpha/python.exe` (the system
  `python` = Python 3.13 has no torch). Run all scripts with this
  interpreter.
- Data lives in `mTSBench_data/<dataset>/`; stream manifests in
  `reports/streams_*.txt`.

## Key Commands

```bash
# Compile and verify manuscript (compiles paper/NCAD_CS/NCAD_CS.tex, which \input's sections/;
# scans for unresolved '??' / '[?]' markers, audits SKILL.md anti-AI rules; pass --enforce-page-limit for <= 13-page check)
C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/build_and_verify_manuscript.py

# Audit acronyms: each must be defined (Full Name (ACR)) before first use
C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/audit_acronyms.py

# Audit manuscript prose against anti-AI writing patterns (docs/SKILL.md)
C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/scan_ai_writing.py

# Primary held-out benchmark (adds rows per stream x seed x model x
# mapping x calibrator; checkpoints CSV after each stream)
C:/Users/andre/anaconda3/envs/alpha/python.exe \
  scripts/run_multiseed_heldout_benchmark.py \
  --seeds 42 123 456 --streams reports/streams_19_nonghl.txt \
  --out reports/<out>.csv

# Aggregate/paired statistics (filter calibrator=='SPOT', mapping smear|trailing)
C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/analyze_multiseed.py \
  --inputs reports/heldout_45stream.csv <more.csv> ...

# Stream manifest (dataset, K, lengths, role, actual seed coverage)
C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/build_stream_manifest.py

# Sync clean Overleaf sources to companion repos (btsp | galilean)
C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/sync_btsp_overleaf.py --paper btsp --push
C:/Users/andre/anaconda3/envs/alpha/python.exe scripts/sync_btsp_overleaf.py --paper galilean --push
```

## Project Facts (verified)

- 45 streams = 33 primary (19 non-GHL at 5 seeds {42,123,456,7,2024};
  14 GHL at 1–3 seeds, >1M obs each) + 12 case studies. 11 datasets.
- Independent statistical unit = telemetry stream; seeds averaged within
  stream before paired Wilcoxon tests; no equivalence/noninferiority
  claims — report effect sizes + 95% bootstrap CIs.
- Deployed pipeline uses *latent* coordinate saliency; the input-channel
  `CausalChannelSaliencyGate` is auxiliary (fault-type study only) and has
  an explicit `K<=1` identity short-circuit.
- The "Littlewood–Paley" front-end is a smooth rFFT-domain dyadic-shell
  split (exact amplitude PoU, err 1.2e-7) + per-shell causal convs —
  *less* frequency-localized than Haar/DB4 DWT bands; described as a
  multiscale front-end, not an exact LP decomposition.
- Reynolds `compute_observed_stress` supports `cov_mode` in
  {instant, temporal, batch}; estimator choice does not change the null
  regularizer result.
- SPOT overshoots its design risk primarily due to inter-block drift
  (tail diagnostics: KS rejects in only ~22–30% of cells while held-out
  FPR spans 0–0.67); empirical p99.5 ≈ SPOT reliability.
