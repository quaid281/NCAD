"""
scan_ai_writing.py - Automated anti-AI writing pattern scanner based on docs/SKILL.md.

Enforces zero-tolerance for P0 credibility killers, P1 word-list violations,
formulaic transitions, copula avoidance, hedge stacking, and stylistic cadence
across manuscript prose.
"""

import argparse
import math
import os
import re
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SECTIONS_DIR = WORKSPACE_ROOT / "paper" / "NCAD_CS" / "sections"
SKILL_MD_PATH = WORKSPACE_ROOT / ".agents" / "skills" / "avoid-ai-writing" / "SKILL.md"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manuscript_source import (  # noqa: E402
    add_manuscript_args,
    discover_paper_dirs,
    input_files,
    resolve_manuscript_paths,
)

# P0: Credibility Killers (Zero tolerance)
P0_PATTERNS = {
    "Cutoff disclaimer": r"\b(?:as\s+of\s+(?:my|the)\s+(?:knowledge\s+cutoff|last\s+update)|knowledge\s+cutoff)\b",
    "Chatbot artifact": r"\b(?:i\s+hope\s+this\s+helps|great\s+question|as\s+an\s+ai|language\s+model|feel\s+free\s+to)\b",
    "Vague unsourced attribution": r"\b(?:experts\s+believe|researchers\s+have\s+shown|studies\s+suggest|widely\s+considered\s+to\s+be|experts\s+agree|it\s+is\s+believed\s+that)\b",
    "Codebase relative path": r"\b(?:reports|scripts|src|mTSBench_data|data|benchmarks|tests)[\/\\][a-zA-Z0-9_\-\.\/\\]+",
    "Raw artifact filename": r"\b[a-zA-Z0-9_\-]+\.(?:csv|tsv|py|sh|json|pt|pth)\b",
    "Significance inflation": r"\b(?:game[- ]changer|groundbreaking|revolutionary|unprecedented|paradigm\s+shift|transformative)\b",
    "Meta-prompting phrasing": r"\b(?:plain[- ]english|in\s+plain\s+language|in\s+simple\s+terms)\b",
}

# P0: Unanchored comparative assertions (comparatives without numerical evidence on the line)
UNANCHORED_COMPARATIVE_PATTERNS = [
    r"\b(?:significantly|drastically|substantially)\s+(?:outperforms?|improves?|reduces?|increases?|superior|better|higher|lower)\b",
    r"\b(?:vastly\s+superior|marginal\s+degradation)\b",
]

# Allowed statistical/mathematical compounds for "robust"
ROBUST_TECHNICAL_COMPOUND_REGEX = re.compile(
    r"\brobust\s+(?:covariance|estimation|estimators?|statistics|loss(?:es)?|scales?|dispersions?|regressions?|m-estimators?)\b",
    re.IGNORECASE
)

# P1: Obvious AI Smell & Blacklisted Vocabulary (GEMINI.md & docs/SKILL.md)
P1_WORD_LIST = {
    "delve": r"\bdelv(?:e|es|ed|ing)\b",
    "leverage": r"\bleverag(?:e|es|ed|ing)\b",
    "harness": r"\bharness(?:es|ed|ing)?\b",
    "robust": r"\brobust\b",
    "pivotal": r"\bpivotal\b",
    "multifaceted": r"\bmultifaceted\b",
    "testament": r"\btestaments?\s+to\b",
    "beacon": r"\bbeacons?\b",
    "tapestry": r"\btapestr(?:y|ies)\b",
    "foster": r"\bfoster(?:s|ed|ing)?\b",
    "elevate": r"\belevat(?:e|es|ed|ing)\b",
    "underscore": r"\bunderscore(?:s|d|ing)?\b",
    "nuanced": r"\bnuanced?\b",
    "intricate": r"\bintricate\b",
    "seamlessly": r"\bseamless(?:ly)?\b",
    "poised": r"\bpoised(?:\s+to)?\b",
    "holistic": r"\bholistic(?:ally)?\b",
    "paramount": r"\bparamount\b",
    "paradigm": r"\bparadigms?\b",
    "cutting-edge": r"\bcutting[- ]edge\b",
    "game-changer": r"\bgame[- ]chang(?:er|ing)\b",
    "deep dive": r"\bdeep[- ]dives?\b",
    "unpack": r"\bunpack(?:s|ed|ing)?\b",
    "ever-evolving": r"\bever[- ]evolving\b",
    "synergy": r"\bsynerg(?:y|ies)\b",
    "interplay": r"\binterplay\b",
    "at its core": r"\bat\s+its\s+core\b",
    "best practices": r"\bbest[- ]practices\b",
    "realm": r"\brealms?\b",
    "embark": r"\bembarks?\b",
    "meticulous": r"\bmeticulous(?:ly)?\b",
    "plethora": r"\bplethora\b",
    "myriad": r"\bmyriad\b",
    "symphony": r"\bsymphony\b",
    "treasure trove": r"\btreasure\s+trove\b",
    "linchpin": r"\blinchpin\b",
    "cornerstone": r"\bcornerstone\b",
}

# P1: Formulaic Openings & Transitions
P1_TRANSITIONS = {
    "moreover": r"\bmoreover\b",
    "furthermore": r"\bfurthermore\b",
    "additionally": r"\badditionally\b",
    "in conclusion": r"\bin\s+conclusion\b",
    "in summary": r"\bin\s+summary\b",
    "it is worth noting that": r"\bit(?:\'?s|\s+is)\s+worth\s+noting(?:\s+that)?\b",
    "it is important to note that": r"\bit(?:\'?s|\s+is)\s+important\s+to\s+note(?:\s+that)?\b",
    "not only X but also Y": r"\bnot\s+only\b.*?\bbut\s+also\b",
    "rapidly evolving world": r"\bin\s+the\s+rapidly\s+evolving\s+world\s+of\b",
    "at the end of the day": r"\bat\s+the\s+end\s+of\s+the\s+day\b",
    "crucially": r"\bcrucially\b",
    "key findings emerge": r"\bkey\s+findings?\s+emerge\b",
    "let us opener": r"\blet\'?s\b|\blet\s+us\b",
    "performative concession": r"\bwhile\s+promising,?\s+challenges\s+remain\b",
    "call to adventure": r"\b(?:paving\s+the\s+way|opens?\s+up\s+exciting\s+avenues|promising\s+avenues\s+for\s+future|a\s+promising\s+step\s+forward)\b",
    "dual mechanism reflex": r"\bdue\s+to\s+both\b.*?\band\b",
}

# P1: Copula Avoidance
P1_COPULA = {
    "serves as": r"\bserves\s+as\b",
    "boasts": r"\bboasts\b",
    "features (verb)": r"\b(?:model|pipeline|architecture|framework|method|baseline|approach|system)\s+features\b",
}

# P1: Hedge-Stacked Predictions
P1_HEDGES = {
    "could potentially": r"\bcould\s+potentially\b",
    "may eventually": r"\bmay\s+eventually\b",
    "might ultimately": r"\bmight\s+ultimately\b",
    "may potentially": r"\bmay\s+potentially\b",
    "could possibly": r"\bcould\s+possibly\b",
}

# P1: Em-Dashes (zero tolerance)
EM_DASH_PATTERN = r"---|[\u2014]"
P1_EM_DASH = {
    "em-dash": EM_DASH_PATTERN,
}

# P1: No Proofs Policy ([INV-NO-PROOFS], avoid-ai-writing Rule 26)
P1_NO_PROOFS = {
    "formal proof/theorem environment": r"\\begin\{(?:proof|theorem|proposition|lemma|corollary)\*?\}|\\newtheorem\b|\\usepackage(?:\[[^\]]*\])?\{amsthm\}",
}

def extract_clean_sentences(text: str):
    """Segment prose into sentences, handling standard academic abbreviations."""
    # Remove LaTeX comments
    text = re.sub(r"(?<!\\)%.*$", "", text, flags=re.MULTILINE)
    # Remove LaTeX display environments (tables, figures, equations, algorithms)
    text = re.sub(r"\\begin\{(?:table|figure|equation|align|gather|tabular|algorithm)\*?\}.*?\\end\{(?:table|figure|equation|align|gather|tabular|algorithm)\*?\}", " ", text, flags=re.DOTALL)
    # Remove math display and inline blocks
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.DOTALL)
    text = re.sub(r"\$.*?\$", " ", text)
    # Remove section/caption/label macros
    text = re.sub(r"\\(?:section|subsection|subsubsection|paragraph|caption|label)\*?\{.*?\}", " ", text)
    # Remove enumerate/itemize optional bracket options before stripping macros
    text = re.sub(r"\\begin\{(?:enumerate|itemize)\}\[[^\]]*\]", " ", text)
    # Remove citation and cross-reference macros
    text = re.sub(r"\\[a-zA-Z]+\{.*?\}", " ", text)
    # Remove standalone LaTeX commands
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    # Protect common academic abbreviations
    abbreviations = [
        (r"\be\.g\.", "eg_placeholder"),
        (r"\bi\.e\.", "ie_placeholder"),
        (r"\bet\s+al\.", "etal_placeholder"),
        (r"\bFig\.", "fig_placeholder"),
        (r"\bTab\.", "tab_placeholder"),
        (r"\bEq\.", "eq_placeholder"),
        (r"\bSec\.", "sec_placeholder"),
        (r"\bvs\.", "vs_placeholder"),
        (r"\bref\.", "ref_placeholder"),
        (r"\bno\.", "no_placeholder"),
    ]
    for pattern, placeholder in abbreviations:
        text = re.sub(pattern, placeholder, text, flags=re.IGNORECASE)

    # Split on sentence boundaries
    raw_sentences = re.split(r"[.!?]+(?:\s+|\n+|$)", text)
    sentences = []
    for s in raw_sentences:
        s_clean = s.strip()
        words = re.findall(r"\b[A-Za-z0-9_-]+\b", s_clean)
        # Consider complete sentences between 4 and 100 words
        if 4 <= len(words) <= 120:
            sentences.append((s_clean, len(words)))
    return sentences

def compute_cadence_cv(sentence_lengths):
    """Compute coefficient of variation (sigma / mu) for sentence lengths."""
    if not sentence_lengths or len(sentence_lengths) < 5:
        return None, 0.0, 0.0
    n = len(sentence_lengths)
    mu = sum(sentence_lengths) / n
    variance = sum((x - mu) ** 2 for x in sentence_lengths) / n
    sigma = math.sqrt(variance)
    cv = sigma / mu if mu > 0 else 0.0
    return cv, mu, sigma

def _extract_caption_text(fig_block: str) -> str | None:
    """Extract balanced {...} content of \\caption{...} inside a figure environment."""
    m = re.search(r"\\caption\s*(?:\[[^\]]*\])?\s*\{", fig_block)
    if not m:
        return None
    pos = m.end()
    depth = 1
    start = pos
    while pos < len(fig_block) and depth > 0:
        ch = fig_block[pos]
        if ch == "{" and fig_block[pos - 1] != "\\":
            depth += 1
        elif ch == "}" and fig_block[pos - 1] != "\\":
            depth -= 1
            if depth == 0:
                return fig_block[start:pos]
        pos += 1
    return fig_block[start:]


def scan_file(file_path: Path, active_tabs: set[str] | None = None):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    lines = content.splitlines()
    prose_lines = []
    for line in lines:
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        prose_lines.append(cleaned)

    prose = "\n".join(prose_lines)
    word_count = len(re.findall(r"\b[A-Za-z0-9_-]+\b", prose))
    em_dash_matches = re.findall(EM_DASH_PATTERN, prose)
    em_dash_count = len(em_dash_matches)

    issues = []

    for line_idx, line in enumerate(prose_lines, start=1):
        if not line.strip():
            continue

        # Skip raw table data rows containing numbers/delimiters
        is_tabular_data = bool(re.search(r"^\s*[\w\.-]+\s*&", line))

        def check_category(category_name, patterns_dict):
            for label, pattern in patterns_dict.items():
                for m in re.finditer(pattern, line, re.IGNORECASE):
                    matched_span = m.group(0)
                    start, end = m.span()
                    prefix = line[max(0, start-15):start]
                    # Exclude citation keys, labels, or cross refs
                    if any(cmd in prefix for cmd in ["cite", "label", "ref", "eqref"]):
                        continue
                    # Carve out technical compound terms for "robust"
                    if label == "robust":
                        context_snippet = line[start:min(len(line), start+35)]
                        if ROBUST_TECHNICAL_COMPOUND_REGEX.search(context_snippet):
                            continue
                        if is_tabular_data:
                            continue
                    issues.append({
                        "file": file_path.name,
                        "line": line_idx,
                        "category": category_name,
                        "label": label,
                        "match": matched_span,
                        "context": line.strip()[:120]
                    })

        check_category("P0 Credibility Killer", P0_PATTERNS)
        check_category("P1 Banned Word", P1_WORD_LIST)
        check_category("P1 Formulaic Transition", P1_TRANSITIONS)
        check_category("P1 Copula Avoidance", P1_COPULA)
        check_category("P1 Hedge Stacking", P1_HEDGES)
        check_category("P1 Em-Dash", P1_EM_DASH)
        check_category("P1 No Proofs Policy", P1_NO_PROOFS)

        # Check P2 Readability: slash-compressed metric pairs (e.g. 3.2%/17.0% or median/mean)
        for m in re.finditer(r"\b(?:\d+(?:\.\d+)?\\?%\s*/\s*\d+(?:\.\d+)?\\?%|median/mean|mean/median)\b", line, re.IGNORECASE):
            issues.append({
                "file": file_path.name,
                "line": line_idx,
                "category": "P2 Readability",
                "label": "Slash-compressed metric pair",
                "match": m.group(0),
                "context": line.strip()[:120]
            })

        # Check P2 Readability: nested prose parentheses e.g. (floor 6.0 median absolute deviation (MAD))
        if not is_tabular_data:
            line_no_math = re.sub(r"\$[^$]*\$", "MATH", line)
            line_no_sub = re.sub(r"\((?:[a-d]|i{1,3}|1D|\d+|\\[a-zA-Z]+\{[^{}]*\})\)", "", line_no_math)
            for m in re.finditer(r"\([^()]{4,}\([A-Za-z]{2,}\)[^()]*\)", line_no_sub):
                issues.append({
                    "file": file_path.name,
                    "line": line_idx,
                    "category": "P2 Readability",
                    "label": "Nested prose parentheses ((...))",
                    "match": m.group(0)[:60],
                    "context": line.strip()[:120]
                })

        # Check P1 Wall-of-math inline cramming (>= 3 inline math blocks containing \sum, \frac, or \int on one prose line)
        inline_math_blocks = re.findall(r"\$([^$]+)\$", line)
        heavy_inline = [m for m in inline_math_blocks if re.search(r"\\(?:sum|frac|int|prod)\b", m)]
        if len(heavy_inline) >= 3:
            issues.append({
                "file": file_path.name,
                "line": line_idx,
                "category": "P1 Readability / Wall-of-Math",
                "label": "Inline formula overload (>=3 multi-term inline equations in one paragraph)",
                "match": f"{len(heavy_inline)} heavy inline formulas",
                "context": line.strip()[:120]
            })

        # Check P0 Unanchored Comparative Claims
        for pat in UNANCHORED_COMPARATIVE_PATTERNS:
            for m in re.finditer(pat, line, re.IGNORECASE):
                # Check whether there is an immediate numerical anchor in the line
                has_num = bool(re.search(r"(?:\d+|%|\$p\s*[<>=]|p\s*[<>=]|\\pm|\\times|\bCI\b|\bAUROC\b|\bF1\b)", line))
                if not has_num:
                    issues.append({
                        "file": file_path.name,
                        "line": line_idx,
                        "category": "P0 Credibility Killer",
                        "label": "Unanchored quantitative claim",
                        "match": m.group(0),
                        "context": line.strip()[:120]
                    })

    # Sentence cadence analysis
    sentences = extract_clean_sentences(prose)
    sentence_lengths = [length for _, length in sentences]
    cv, mu, sigma = compute_cadence_cv(sentence_lengths)
    if cv is not None and cv < 0.35 and len(sentence_lengths) >= 8:
        issues.append({
            "file": file_path.name,
            "line": 1,
            "category": "P2 Stylistic Polish",
            "label": "Low sentence length variance",
            "match": f"CV={cv:.2f} (< 0.35)",
            "context": f"Monotonous sentence lengths (mean: {mu:.1f} words, std: {sigma:.1f}, N={len(sentence_lengths)})"
        })

    # P2 Readability (Rule 2 & Rule 5): number-dense (>5), stacked parens (>=3), stacked semicolons (>=2)
    if not file_path.name.startswith("tab_") and file_path.name not in ("01_preamble.tex", "02_title.tex"):
        for s_text, s_len in sentences:
            nums = re.findall(r"(?<![A-Za-z0-9_@,-])\d+(?:,\d{3})*(?:\.\d+)?%?", s_text)
            if len(nums) > 5:
                issues.append({
                    "file": file_path.name,
                    "line": 1,
                    "category": "P2 Readability",
                    "label": f"Number-dense sentence ({len(nums)} numbers > 5)",
                    "match": s_text[:60] + "...",
                    "context": s_text[:120]
                })
            s_no_markers = re.sub(r"\((?:[a-z]|i{1,3}|iv)\)", "", s_text)
            prose_parens = re.findall(r"\([^()]{2,}\)", s_no_markers)
            if len(prose_parens) >= 3:
                issues.append({
                    "file": file_path.name,
                    "line": 1,
                    "category": "P2 Readability",
                    "label": f"Stacked parentheticals ({len(prose_parens)} in one sentence >= 3)",
                    "match": s_text[:60] + "...",
                    "context": s_text[:120]
                })
            if s_text.count(";") >= 2:
                issues.append({
                    "file": file_path.name,
                    "line": 1,
                    "category": "P2 Readability",
                    "label": f"Stacked semicolons ({s_text.count(';')} in one sentence >= 2)",
                    "match": s_text[:60] + "...",
                    "context": s_text[:120]
                })

    # P2 Readability (Rules 14-16 & 29): captions (>55 words), \tiny footnotes (>85 words), bullets (>155 words), tiny equations
    is_active_file = (
        not file_path.name.startswith("tab_")
        or active_tabs is None
        or file_path.name in active_tabs
    )
    if is_active_file:
        for tiny_eq in re.finditer(
            r"\\(?:scriptsize|tiny)\b[^{}\n]{0,40}\\begin\{(?:equation|align|gather)\*?\}|\\begin\{(?:equation|align|gather)\*?\}\s*\\(?:scriptsize|tiny)\b",
            prose,
            re.DOTALL,
        ):
            issues.append({
                "file": file_path.name,
                "line": prose[:tiny_eq.start()].count("\n") + 1,
                "category": "P2 Readability",
                "label": "Microscopic display equation (\\scriptsize/\\tiny, Rule 29)",
                "match": tiny_eq.group(0).replace("\n", " ")[:60],
                "context": tiny_eq.group(0).replace("\n", " ")[:120],
            })
        for fig_m in re.finditer(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", prose, re.DOTALL):
            cap_text = _extract_caption_text(fig_m.group(0))
            if cap_text is not None:
                cap_clean = re.sub(r"\\[a-zA-Z]+\*?|\$[^$]*\$|[{}_^~]", " ", cap_text)
                cap_words = [w for w in cap_clean.split() if len(w) > 1]
                if len(cap_words) > 55:
                    issues.append({
                        "file": file_path.name,
                        "line": 1,
                        "category": "P2 Readability",
                        "label": f"Overlong figure caption ({len(cap_words)} words > 55)",
                        "match": " ".join(cap_words[:10]) + "...",
                        "context": cap_text.strip()[:120],
                    })
        for idx_l, raw_l in enumerate(prose_lines, start=1):
            if "\\tiny" in raw_l:
                fn_clean = re.sub(r"\\[a-zA-Z]+\*?|\$[^$]*\$|[{}_^~&%]", " ", raw_l)
                fn_words = [w for w in fn_clean.split() if any(ch.isalpha() for ch in w)]
                if len(fn_words) > 85:
                    issues.append({
                        "file": file_path.name,
                        "line": idx_l,
                        "category": "P2 Readability",
                        "label": f"Overlong table footnote ({len(fn_words)} words > 85)",
                        "match": " ".join(fn_words[:10]) + "...",
                        "context": raw_l.strip()[:120],
                    })
            if raw_l.lstrip().startswith("\\item "):
                it_clean = re.sub(r"\\[a-zA-Z]+\*?|\$[^$]*\$|[{}_^~]", " ", raw_l)
                it_words = it_clean.split()
                if len(it_words) > 155:
                    issues.append({
                        "file": file_path.name,
                        "line": idx_l,
                        "category": "P2 Readability",
                        "label": f"Wall-of-text bullet ({len(it_words)} words > 155)",
                        "match": " ".join(it_words[:10]) + "...",
                        "context": raw_l.strip()[:120],
                    })

    # P2 Readability (Rule 23): paragraph length (>165 words), inline-math density (>15/100 words), long sentences (>45 words)
    if not file_path.name.startswith("tab_") and file_path.name not in ("01_preamble.tex", "02_title.tex"):
        for s_text, s_len in sentences:
            if s_len > 45:
                issues.append({
                    "file": file_path.name,
                    "line": 1,
                    "category": "P2 Readability",
                    "label": f"Long sentence ({s_len} words > 45)",
                    "match": s_text[:60] + "...",
                    "context": s_text[:120],
                })
        clean_body = re.sub(
            r"\\begin\{(?:table|figure|equation|align|gather|tabular|algorithm)\*?\}.*?\\end\{(?:table|figure|equation|align|gather|tabular|algorithm)\*?\}",
            "\n\n",
            prose,
            flags=re.DOTALL,
        )
        _NON_PROSE_PREFIX = re.compile(
            r"^\\(?:section|subsection|subsubsection|paragraph|label|input|include|"
            r"begin|end|centering|caption|bibliographystyle|bibliography|vspace|hspace|"
            r"clearpage|newpage|item|title|author|thanks|maketitle)\b"
        )
        for para in re.split(r"\n\s*\n", clean_body):
            p_str = para.strip()
            if not p_str or _NON_PROSE_PREFIX.match(p_str):
                continue
            n_math = len(re.findall(r"\$[^$]+\$", p_str))
            p_plain = re.sub(r"\\(?:noindent|emph|textbf|textit|IEEEPARstart)\b", " ", p_str)
            p_plain = re.sub(r"\$[^$]+\$|\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", p_plain)
            p_words = re.findall(r"\b[A-Za-z0-9_-]+\b", p_plain)
            nw = len(p_words)
            if nw > 165:
                issues.append({
                    "file": file_path.name,
                    "line": 1,
                    "category": "P2 Readability",
                    "label": f"Overlong paragraph ({nw} words > 165)",
                    "match": " ".join(p_words[:10]) + "...",
                    "context": p_str[:120],
                })
            if nw >= 25 and (100.0 * n_math / nw) > 15.0:
                issues.append({
                    "file": file_path.name,
                    "line": 1,
                    "category": "P2 Readability",
                    "label": f"Math-dense paragraph ({100.0 * n_math / nw:.1f} inline-math / 100w > 15)",
                    "match": " ".join(p_words[:10]) + "...",
                    "context": p_str[:120],
                })

    numbered_eq_count = len(re.findall(r"\\begin\{equation\}", prose)) if is_active_file else 0
    return issues, word_count, em_dash_count, sentence_lengths, numbered_eq_count

def _resolve_target_files(
    sections_dir: str | Path | None = None,
    paper_dir: str | Path | None = None,
    master_tex: str | Path | None = None,
) -> tuple[str, list[Path], set[str] | None]:
    if sections_dir is not None and paper_dir is None and master_tex is None:
        sec_path = Path(sections_dir)
        if not sec_path.is_absolute() and not sec_path.exists():
            sec_path = WORKSPACE_ROOT / sec_path
        files = sorted(sec_path.glob("*.tex")) if sec_path.exists() else []
        return str(sec_path), files, None

    paths = resolve_manuscript_paths(paper_dir=paper_dir, master_tex=master_tex)
    if sections_dir is not None:
        sec_path = Path(sections_dir)
        if not sec_path.is_absolute() and not sec_path.exists():
            sec_path = WORKSPACE_ROOT / sec_path
        files = sorted(sec_path.glob("*.tex")) if sec_path.exists() else []
        return str(sec_path), files, None

    if paths.main_tex.exists():
        reached = [p for p in input_files(main=paths.main_tex) if p != paths.main_tex and p.exists()]
        active_tabs = {p.name for p in reached if p.name.startswith("tab_")}
        return paths.paper_dir.name, sorted(reached), active_tabs

    files = sorted(paths.sections_dir.glob("*.tex")) if paths.sections_dir.exists() else []
    return paths.paper_dir.name, files, None


def run_scan(
    sections_dir: str | Path | None = None,
    paper_dir: str | Path | None = None,
    master_tex: str | Path | None = None,
):
    if sections_dir is None and paper_dir is None and master_tex is None and not SECTIONS_DIR.exists():
        discovered = discover_paper_dirs()
        if not discovered:
            print("\n[FAILED] No manuscript directories with sections/*.tex found under paper/.")
            return False
        return all(run_scan(paper_dir=pdir) for pdir in discovered)

    label, target_files, active_tabs = _resolve_target_files(
        sections_dir=sections_dir,
        paper_dir=paper_dir,
        master_tex=master_tex,
    )
    print("=" * 70)
    print(f" Manuscript AI Writing & Plain-English Scanner ({label})")
    print("=" * 70)

    if not SKILL_MD_PATH.exists():
        print(f"[!] Warning: avoid-ai-writing SKILL.md not found at {SKILL_MD_PATH}")

    if not target_files:
        print("\n[FAILED] No .tex section files found for scanning.")
        return False

    total_words = 0
    total_em_dashes = 0
    total_numbered_eqs = 0
    all_issues = []
    all_sentence_lengths = []

    for fpath in target_files:
        issues, words, em_dashes, s_lengths, eq_count = scan_file(fpath, active_tabs=active_tabs)
        total_words += words
        total_em_dashes += em_dashes
        total_numbered_eqs += eq_count
        all_issues.extend(issues)
        all_sentence_lengths.extend(s_lengths)

    if total_numbered_eqs > 8:
        all_issues.append({
            "file": label,
            "line": 1,
            "category": "P2 Readability",
            "label": f"Excess numbered display equations ({total_numbered_eqs} > 8, Rule 29)",
            "match": f"{total_numbered_eqs} \\begin{{equation}} blocks",
            "context": "Keep <= 8 core numbered display equations; move secondary steps inline.",
        })

    em_dash_rate = total_em_dashes / (total_words / 1000) if total_words > 0 else 0
    global_cv, global_mu, global_sigma = compute_cadence_cv(all_sentence_lengths)

    print(f"\n[+] Scanned {len(target_files)} section files.")
    print(f"    Total prose words: {total_words}")
    print(f"    Total em-dashes: {total_em_dashes} (guideline: 0)")
    print(f"    Numbered display equations: {total_numbered_eqs} (guideline: <= 8)")
    if global_cv is not None:
        print(f"    Sentence Cadence (Burstiness): CV = {global_cv:.2f} (mean: {global_mu:.1f} words, std: {global_sigma:.1f}, N={len(all_sentence_lengths)})")

    p0_issues = [i for i in all_issues if i["category"].startswith("P0")]
    p1_issues = [i for i in all_issues if i["category"].startswith("P1")]
    p2_issues = [i for i in all_issues if i["category"].startswith("P2")]

    print(f"\n[+] Total AI Writing Violations Found: {len(all_issues)}")
    print(f"    - P0 Credibility Killers: {len(p0_issues)}")
    print(f"    - P1 Obvious AI Smells / Banned Words: {len(p1_issues)}")
    print(f"    - P2 Stylistic Polish Warnings: {len(p2_issues)}")

    if all_issues:
        print("\n" + "-" * 70)
        for issue in all_issues:
            print(f"[{issue['file']}:{issue['line']}] ({issue['category']}) \"{issue['match']}\" [{issue['label']}]")
            print(f"    Context: {issue['context']}")
        print("-" * 70)

    if p0_issues or p1_issues:
        print("\n[FAILED] Manuscript prose contains prohibited AI writing patterns.")
        return False
    else:
        print("\n[PASSED] Zero P0/P1 AI writing pattern violations found!")
        return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scan LaTeX manuscript sections for AI writing and readability issues.")
    add_manuscript_args(parser)
    parser.add_argument("--sections-dir", type=Path, default=None, help="Explicit sections/ directory override.")
    args = parser.parse_args()
    success = run_scan(
        sections_dir=args.sections_dir,
        paper_dir=args.paper_dir,
        master_tex=args.master_tex,
    )
    sys.exit(0 if success else 1)
