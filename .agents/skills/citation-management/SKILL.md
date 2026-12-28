---
name: citation-management
description: >
  Use this skill whenever the user needs to build, clean, format, deduplicate, or validate a BibTeX bibliography
  (`.bib`), convert DOIs/PMIDs/arXiv IDs/URLs into BibTeX entries, or verify citation accuracy before submitting a
  LaTeX paper—even if they just say "fix my references," "clean up export.bib," or "convert these DOIs." For general
  literature discovery or full-text claim fact-checking, prefer the scientific-literature plugin skills
  (literature-search-openalex, literature-search-arxiv, citation-checker) alongside this BibTeX toolkit.
license: MIT
---

# Citation Management

Search Google Scholar and PubMed, extract authoritative metadata (CrossRef, PubMed, arXiv), format clean BibTeX files,
and validate every citation and DOI before manuscript submission.

## Reference Loading Guide (Progressive Disclosure)

Load reference files only when the task reaches that step:

| Reference | When to read |
| :--- | :--- |
| [references/cli_workflows_and_examples.md](references/cli_workflows_and_examples.md) | Whenever you need full CLI flags, search operators, common pitfalls, or multi-step example pipelines. |
| [references/google_scholar_search.md](references/google_scholar_search.md) | When searching Google Scholar, applying rate-limit etiquette, or using advanced operators. |
| [references/pubmed_search.md](references/pubmed_search.md) | When constructing MeSH queries or E-utilities filters for biomedical papers. |
| [references/metadata_extraction.md](references/metadata_extraction.md) | When resolving tricky identifiers, API fallbacks, or batch metadata extraction. |
| [references/bibtex_formatting.md](references/bibtex_formatting.md) | When fixing entry types, capitalization braces (`{CRISPR}`), page ranges (`--`), or author formatting. |
| [references/citation_validation.md](references/citation_validation.md) | When diagnosing broken DOIs, incomplete fields, or running `assets/citation_checklist.md`. |

## Core 5-Phase Workflow

1. **Discover papers:** Run `scripts/search_google_scholar.py` or `scripts/search_pubmed.py` (or use `scientific-literature`
   OpenAlex/arXiv skills) and save candidate identifiers/DOIs.
2. **Extract authoritative metadata:** Convert DOIs, PMIDs, arXiv IDs, or URLs directly from primary APIs (never rely
   only on hand-copied Google Scholar BibTeX):
   ```bash
   python scripts/doi_to_bibtex.py 10.1038/s41586-021-03819-2 -o refs.bib
   python scripts/extract_metadata.py --input identifiers.txt --format bibtex -o refs.bib
   ```
3. **Format and deduplicate BibTeX:** Standardize citation keys (`AuthorYearKeyword`), sort, and drop duplicates:
   ```bash
   python scripts/format_bibtex.py refs.bib --deduplicate --sort year --descending -o clean.bib
   ```
4. **Validate before compiling (validation loop):** Check syntax, required fields, duplicates, and live DOI resolution:
   ```bash
   python scripts/validate_citations.py clean.bib --verify-dois --auto-fix --report validation_report.json
   ```
   Fix every reported error and re-run until validation exits clean.
5. **Integrate with LaTeX:** Reference the verified `.bib` in `\bibliography{...}`, recompile the manuscript, and
   confirm zero `[?]` citations and zero BibTeX warnings.

## Bundled Scripts Quick Reference

All scripts live in `scripts/` inside this skill directory (dependencies: `requests`; optional: `scholarly`,
`bibtexparser`, `pylatexenc`):

- `scripts/search_google_scholar.py` — query Google Scholar with year/limit filters and JSON/BibTeX export.
- `scripts/search_pubmed.py` — query PubMed via NCBI E-utilities (`NCBI_API_KEY` raises limit to 10 req/s).
- `scripts/doi_to_bibtex.py` — fast single/batch DOI-to-BibTeX conversion via CrossRef.
- `scripts/extract_metadata.py` — unified extractor for DOI, PMID, PMCID, arXiv ID, and publisher URLs.
- `scripts/format_bibtex.py` — clean formatting, key standardization, sorting, and deduplication.
- `scripts/validate_citations.py` — syntax, field completeness, duplicate, and live DOI verification.

## Gotchas

- **Never trust raw Google Scholar BibTeX blindly:** It frequently drops DOIs, mangles page ranges, and strips title
  capitalization. Always re-fetch via DOI (`doi_to_bibtex.py`) or CrossRef (`extract_metadata.py`).
- **Protect proper nouns and acronyms in BibTeX titles:** Wrap `IEEE`, `CNN`, `ZCA`, `DNA`, `Bayesian`, etc. in braces
  (`{IEEE}`, `{ZCA}`) so BibTeX styles like `IEEEtran` do not lowercase them.
- **Check arXiv preprints for published versions:** Before citing an arXiv entry, verify whether a peer-reviewed journal
  or conference version exists and cite the published version instead.
- **Never invent citation keys or DOIs:** Every `\cite{key}` added to a manuscript must exist in the verified `.bib`
  file and resolve to a real publication.
- **Use en-dashes (`--`) for page ranges** (`123--145`, not `123-145`) and separate authors with `and` (never commas
  or `&`).
