# Bibliography & Claim-Level Citation Audit (`Galilean_Quotient_TNNLS`)

**Auditor:** `rev3-citations`  
**Manuscript:** `paper/Fluid Dynamic Inspired NN/Galilean_Quotient_TNNLS.tex` (`sections/*.tex`)  
**Bibliography:** `paper/Fluid Dynamic Inspired NN/export.bib`  
**Structured Machine-Readable Log:** `reports/quotient_rev3_citation_audit.json`  
**External Verification Sources:** CrossRef REST API, OpenAlex REST API, DataCite REST API, arXiv API (including full-text HTML checks for `arXiv:2509.25449` and `arXiv:2602.04643`), and targeted Web Search.

---

## 1. Executive Summary & Audit Counts

| Audit Dimension | Count / Result | Status |
|---|---:|---|
| Total entries in `export.bib` | 108 | Clean |
| Unique cited keys across `sections/*.tex` | 57 | **57 / 57 verified** |
| Unused entries in `export.bib` (preserved; 36 non-arXiv DOIs checked) | 51 | 0 broken DOIs |
| Missing / undefined `\cite{...}` keys | 0 | Pass |
| Duplicate BibTeX keys | 0 | Pass |
| BibTeX syntax / brace-balance errors | 0 | Pass |
| Cited entries externally verified | 57 | **100%** |
| Cited entries unverified or fabricated | 0 | Pass |
| Cited arXiv preprints needing published-venue upgrade | 0 | Pass |
| Verified metadata / IEEE casing fixes applied to `export.bib` | 11 | Applied & verified |
| BibTeX 0.99d + `IEEEtran.bst` 1.14 scratch-build check | 0 errors / 0 warnings | Pass (`exit 0`) |
| Claim sentences with `\cite{...}` audited | 36 | 25 supported, 11 queued |
| Wave-2 `.tex` fixes queued for `rev3-writer` | 11 (1 HIGH, 4 MEDIUM, 6 LOW) | Queued (no `.tex` touched) |

---

## 2. External Metadata Verification Highlights

All **57 unique cited entries** were verified against external bibliographic registries (CrossRef, OpenAlex, DataCite, arXiv, and Web Search). Zero fabricated, mismatched, or unresolvable references were found. Key edge cases verified:

- **2026-dated entries are genuine published works:**
  - `mou2026roca`: Verified via CrossRef (`10.1109/TNNLS.2026.3702237`) and OpenAlex — *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 37, no. 11, pp. 6207–6221, Nov. 2026.
  - `he2026scjepa`: Verified via CrossRef (`10.1137/1.9781611979329.19`), OpenAlex, and `arXiv:2602.04643` — *Proc. 2026 SIAM Int. Conf. Data Mining (SDM)*, pp. 252–267.
  - `zhou2026mtsbench`: Verified via OpenAlex, `arXiv:2506.21550` (`journal_ref`: TMLR 2026), and OpenReview (`8LfB8HD1WU`) — *Transactions on Machine Learning Research (TMLR)*, Mar. 2026.
- **No arXiv-to-published venue upgrades are pending among cited entries:**
  - `ba2016layernormalization` (`arXiv:1607.06450`) and `lecun2022path` (OpenReview `BZ5a1r-kVsf`, v0.9.2, Jun. 2022) remain canonical preprint-only works.
  - `ennadir2025tsjepa` (`arXiv:2509.25449`, posted Sep. 2025) explicitly states acceptance at the *NeurIPS 2024 Workshop on Time Series in the Age of Large Models (TSALM)*; `year={2024}` matches the workshop year, and the key name `ennadir2025tsjepa` is preserved to prevent LaTeX breakage.
  - All ICLR (`xu2022anomaly`, `wu2023timesnet`, `wu2025catch`, `bardes2022vicreg`, `lipman2023flow`, `loshchilov2017decoupled`, `kim2022revin`, `song2021scorebased`), NeurIPS (`lee2018simple`, `song2019generative`, `liu2024tsbad`), and IJCAI (`carmona2021neural`) entries already list their published peer-reviewed conference venues. (Preserved keys `carmona2021neural` and `loshchilov2017decoupled` retain original preprint years in the key name while citing 2022/2019 published proceedings.)
- **Registry quirks confirmed accurate in `export.bib`:**
  - `wu2023flawed`: CrossRef retains an un-updated 2021 IEEE Early Access stub (`p. 1-1`), whereas IEEE TKDE print publication (`vol. 35, no. 3, pp. 2421--2429, Mar. 2023`, DOI `10.1109/TKDE.2021.3112126`) was independently confirmed.
  - `garg2022evaluation`: Fourth author `Savitha, Ramasamy` renders as `R. Savitha`, matching the official IEEE Xplore / CrossRef citation (`A. Garg, W. Zhang, J. Samaran, R. Savitha, and C.-S. Foo`).
  - `moritz2018gecco` (`10.5281/zenodo.3884397`) and `hogue2019metro` (`10.24432/C5X60B`): Both return HTTP 200 via DataCite API with matching authors, titles, publishers, and years.
  - `holm1979simple` and `hotelling1947multivariate`: Classic pre-DOI publications verified via OpenAlex and Web Search (JSTOR `10.2307/4615733` returned 404 on CrossRef, so no unverified DOI was inserted).
- **Unused entries (51):** Preserved intact in `export.bib` (zero syntax errors, zero duplicate keys, and 0 broken DOIs across all 36 non-arXiv unused DOIs checked; `dutta2026charm` `arXiv:2605.31580` also verified live on arXiv).

---

## 3. Verified Metadata & IEEE Casing Fixes Applied to `export.bib`

Eleven surgical edits were applied to `paper/Fluid Dynamic Inspired NN/export.bib` (all existing cited keys preserved unchanged) and verified with an isolated scratch Tectonic/BibTeX build (`BibTeX 0.99d` + `IEEEtran.bst 1.14`, exit code `0`, `0` errors, `0` warnings):

| # | Citation Key | Field | Fix Type | Before -> After | Verification Evidence |
|---|---|---|---|---|---|
| 1 | `xu2022anomaly` | `title` | IEEE casing brace | `Anomaly transformer:` -> `{Anomaly Transformer}:` | Proper method name was lowercased by `IEEEtran.bst`; matches `{TimesNet}`, `{TranAD}`, `{CATCH}`, `{DCdetector}`. |
| 2 | `bhatia2013helmholtz` | `title` | IEEE casing brace | `Decomposition---A Survey` -> `Decomposition---{A} Survey` | `IEEEtran.bst` lowercased `A` after em-dash (`---a survey`); CrossRef `10.1109/TVCG.2012.316`. |
| 3 | `moody2001impact` | `title` | IEEE casing brace | `{MIT-BIH} Arrhythmia Database` -> `{MIT-BIH Arrhythmia Database}` | Protects proper database title under `IEEEtran.bst`; CrossRef `10.1109/51.932724`. |
| 4 | `hogue2019metro` | `title` | IEEE casing brace | `Metro Interstate Traffic Volume` -> `{Metro Interstate Traffic Volume}` | Protects official UCI dataset proper title (`Metro interstate...` before); DataCite `10.24432/C5X60B`. |
| 5 | `siffer2017anomaly` | `author` | Diacritic spelling | `Largouet, Christine` -> `Largou{\"e}t, Christine` | Official French surname `Largouët` verified via OpenAlex & HAL KDD 2017 record. |
| 6 | `carmona2021neural` | `author` | Initial period | `Carmona, Chris U` -> `Carmona, Chris U.` | CrossRef `10.24963/ijcai.2022/394`. |
| 7 | `tuli2022tranad` | `author` | Initial period | `Jennings, Nicholas R` -> `Jennings, Nicholas R.` | CrossRef `10.14778/3514061.3514067`. |
| 8 | `ba2016layernormalization` | `author` | Initial period | `Hinton, Geoffrey E` -> `Hinton, Geoffrey E.` | OpenAlex & `arXiv:1607.06450`. |
| 9 | `balkema1974residual` | `author` | Initial period | `Balkema, August A` -> `Balkema, August A.` | CrossRef `10.1214/aop/1176996548` & OpenAlex. |
| 10 | `grimshaw1993computing` | `author` | Initial period | `Grimshaw, Scott D` -> `Grimshaw, Scott D.` | CrossRef `10.1080/00401706.1993.10485040`. |
| 11 | `bachlin2010wearable` | `author` | Initial period | `Hausdorff, Jeffrey M` -> `Hausdorff, Jeffrey M.` | CrossRef `10.1109/TITB.2009.2036165` & OpenAlex. |

---

## 4. Claim-to-Citation Audit: Actionable Queue for Wave-2 `rev3-writer`

All **36** sentences containing `\cite{...}` across `sections/*.tex` were audited against the cited papers (including full-text verification of `TS-JEPA` and `SC-JEPA`, confirming both genuinely use EMA momentum-updated encoders without negative pairs, and 1-to-1 verification of all 15 benchmark origins in `07_datasets.tex`). **25 sentences are cleanly supported**; **11 sentences** have recommended `.tex` adjustments queued below (no `.tex` files were edited by `rev3-citations`).

### Priority 1 — HIGH (Must Fix: Over-Attribution)

1. **`paper/Fluid Dynamic Inspired NN/sections/05_related_work.tex`, Line 11**
   - **Current text:**
     > `Centered flow and dissipative dynamical models \cite{brenier1991polar, lipman2023flow, bhatia2013helmholtz, vanderschaft2014port} also suppress additive drift on 64-step horizons.`
   - **Issue:** None of Brenier (1991, polar factorization / OT theory), Lipman et al. (2023, Flow Matching), Bhatia et al. (2013, Helmholtz–Hodge survey), or van der Schaft & Jeltsema (2014, Port-Hamiltonian theory) propose centered TSAD models or evaluate additive drift on 64-step horizons. Those references are the mathematical foundations adapted into this paper's own custom comparators (`Centered-Brenier`, `Centered-Helmholtz`).
   - **Recommended fix:**
     > `Optimal-transport flow matching \cite{brenier1991polar, lipman2023flow} and dissipative Helmholtz--Hodge or port-Hamiltonian dynamical formulations \cite{bhatia2013helmholtz, vanderschaft2014port} can likewise be paired with 64-step centering to suppress additive drift (evaluated as custom neural comparators in Section~\ref{sec:exp}).`

---

### Priority 2 — MEDIUM (Should Fix: Attribution & Citation-Syntax Defects)

2. **`paper/Fluid Dynamic Inspired NN/sections/05_related_work.tex`, Line 9** *(Adjacent `\cite` bug)*
   - **Current text:**
     > `...including TimesNet \cite{wu2023timesnet}, TranAD \cite{tuli2022tranad}, Anomaly Transformer \cite{xu2022anomaly}, and CATCH \cite{wu2025catch} \cite{liu2024tsbad, zhou2026mtsbench}.`
   - **Issue:** Adjacent `\cite{wu2025catch} \cite{liu2024tsbad, zhou2026mtsbench}` renders as `[9] [4], [21]`, visually misattaching benchmark suites `TSB-AD` and `mTSBench` to `CATCH`.
   - **Recommended fix:**
     > `...including TimesNet \cite{wu2023timesnet}, TranAD \cite{tuli2022tranad}, Anomaly Transformer \cite{xu2022anomaly}, and CATCH \cite{wu2025catch}, as benchmarked in \cite{liu2024tsbad, zhou2026mtsbench}.`

3. **`paper/Fluid Dynamic Inspired NN/sections/04_intro.tex`, Line 14** *(Acronym/scope precision for `VICReg`)*
   - **Current text:**
     > `Six training-only epochs of variance-covariance regularization (VICReg) \cite{bardes2022vicreg} condition the representation without negative pairs, after which frozen windows score directly against a permanent training-only memory.`
   - **Issue:** `VICReg` expands to *Variance-Invariance-Covariance Regularization* (Bardes et al., 2022). Eq.~\eqref{eq:vicreg} legitimately uses only the variance and covariance terms (omitting the augmented-pair invariance term), so the acronym definition in the introduction should not drop "Invariance".
   - **Recommended fix:**
     > `Six training-only epochs of the variance-covariance terms of Variance-Invariance-Covariance Regularization (VICReg) \cite{bardes2022vicreg} condition the representation without positive or negative pairs, after which frozen windows score directly against a permanent training-only memory.`

4. **`paper/Fluid Dynamic Inspired NN/sections/04_intro.tex`, Line 14** *(Scope precision for Resolvent ZCA)*
   - **Current text:**
     > `We position closed-form resolvent zero-phase component analysis (ZCA) \cite{kessy2018optimal, lee2018simple} as our flagship model (Quotient-ZCA, 11.7k weights, zero Stage-2 gradients)...`
   - **Issue:** Kessy et al. (2018) formalize exact ZCA whitening and Lee et al. (2018) introduce Mahalanobis precision OOD scoring; neither introduces the resolvent-damped eigen-weighting $\sqrt{\lambda_i^+}/(\lambda_i^+ + u)$ in Eq.~\eqref{eq:qzca}.
   - **Recommended fix:**
     > `We position a closed-form resolvent-damped variant of zero-phase component analysis (ZCA) whitening \cite{kessy2018optimal} and Mahalanobis OOD scoring \cite{lee2018simple} as our flagship model (Quotient-ZCA, 11.7k weights, zero Stage-2 gradients)...`

5. **`paper/Fluid Dynamic Inspired NN/sections/06_methodology.tex`, Line 118** *(Scope precision for Resolvent ZCA — mirrors item 4)*
   - **Current text:**
     > `On $\mathcal{Z}_{\mathrm{tr}}$ in float64, we compute mean $\bar{\mathbf{z}}$ and eigendecomposition $\hat{\boldsymbol{\Sigma}} = \mathbf{V}\operatorname{diag}(\lambda_1, \dots, \lambda_d)\mathbf{V}^\top$, forming the resolvent square-root precision ($u = 10^{-3}$, $\lambda_i^+ = \max(\lambda_i, 0)$) \cite{kessy2018optimal, lee2018simple}:`
   - **Recommended fix:**
     > `On $\mathcal{Z}_{\mathrm{tr}}$ in float64, we compute mean $\bar{\mathbf{z}}$ and eigendecomposition $\hat{\boldsymbol{\Sigma}} = \mathbf{V}\operatorname{diag}(\lambda_1, \dots, \lambda_d)\mathbf{V}^\top$, forming a resolvent-damped square-root precision generalizing ZCA whitening \cite{kessy2018optimal} and Mahalanobis OOD scoring \cite{lee2018simple} ($u = 10^{-3}$, $\lambda_i^+ = \max(\lambda_i, 0)$):`

---

### Priority 3 — LOW (Optional Precision & Style Polish)

6. **`paper/Fluid Dynamic Inspired NN/sections/04_intro.tex`, Line 8:** `assran2023self` (I-JEPA) predicts masked spatial image blocks rather than a temporal suspect slice; cite temporal JEPA works alongside foundational JEPA:
   - *Suggested:* `...Neural Contextual Anomaly Detection (NCAD) \cite{carmona2021neural} and temporal adaptations \cite{ennadir2025tsjepa, he2026scjepa} of predictive embedding frameworks \cite{lecun2022path, assran2023self} compare a suspect slice against its recent context.`
7. **`paper/Fluid Dynamic Inspired NN/sections/05_related_work.tex`, Line 16:** Precision stabilization specifically belongs to Ledoit–Wolf shrinkage (`ledoit2004shrinkage`), whereas Hotelling's $T^2$, ZCA whitening, and Lee et al. apply covariance-normalized / Mahalanobis scoring:
   - *Suggested:* `Classical covariance monitoring via Hotelling's $T^2$ \cite{hotelling1947multivariate}, Ledoit--Wolf shrinkage \cite{ledoit2004shrinkage}, and ZCA whitening \cite{kessy2018optimal} underpins Mahalanobis out-of-distribution (OOD) detection \cite{lee2018simple}.`
8. **`paper/Fluid Dynamic Inspired NN/sections/05_related_work.tex`, Line 18:** `song2019generative, song2021scorebased` link multi-scale *score fields* (vector-valued gradients), rather than scalar *score norms*, to Fokker–Planck / reverse-SDE drift:
   - *Suggested:* `...linking multi-scale score fields \cite{song2019generative, song2021scorebased} to Fokker--Planck drift \cite{risken1996fokker}, though symmetric stationary points can yield small norms.`
9. **`paper/Fluid Dynamic Inspired NN/sections/06_methodology.tex`, Line 6:** Align with Section III-C line 89 (`VICReg variance-covariance loss`):
   - *Suggested:* `In Stage~1, six training-only epochs of VICReg variance-covariance regularization \cite{bardes2022vicreg} spread nominal pre-sphere coordinates without negative pairs...`
10. **`paper/Fluid Dynamic Inspired NN/sections/08_experiments.tex`, Line 10:** Clarify explicitly that `Centered-Brenier` and `Centered-Helmholtz` are custom comparators based on those mathematical formalisms rather than published TSAD baselines:
    - *Suggested:* `Three custom comparators train from scratch on centered $W = 64$ windows: Centered-Brenier based on optimal transport (OT) flow matching \cite{brenier1991polar, lipman2023flow}, Centered-Helmholtz based on dissipative Helmholtz--Hodge and port-Hamiltonian ordinary differential equations (ODEs) \cite{bhatia2013helmholtz, vanderschaft2014port}, and an autoencoder (Centered-AE).`
11. **`paper/Fluid Dynamic Inspired NN/sections/08_experiments.tex`, Line 21:** Move `\cite{efron1993introduction}` outside the `(CI)` acronym parenthesis:
    - *Suggested:* `...and 4{,}000-resample bootstrap 95\% confidence intervals (CI) \cite{efron1993introduction}.`

*(Optional dataset-companion note for `07_datasets.tex` Line 9: All 15 benchmarks + `mTSBench` are already validly cited; if desired, `dalpozzolo2015calibrating` [original ULB CreditCard SSCI 2015 paper] and `goldberger2000physiobank` [PhysioNet platform for MITDB/SVDB] are already verified in `export.bib` and available as optional companion citations.)*
