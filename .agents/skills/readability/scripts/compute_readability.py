#!/usr/bin/env python3
"""Deterministic readability scorer (Flesch, FK Grade, Gunning Fog, SMOG, CV).

Supports plain text, Markdown, and LaTeX (.tex) files using Python stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys

PASSIVE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:[a-z]+ly\s+)?[a-z]+(?:ed|en|wn|ht|lt|nt|pt|st)\b",
    re.IGNORECASE,
)


def strip_markup(text: str, is_tex: bool) -> str:
    if is_tex:
        text = re.sub(r"(?<!\\)%.*", "", text)
        text = re.sub(r"\\begin\{(?:equation|align|aligned|table|table\*|figure|figure\*|algorithm|IEEEkeywords)\*?\}.*?\\end\{(?:equation|align|aligned|table|table\*|figure|figure\*|algorithm|IEEEkeywords)\*?\}", " ", text, flags=re.S)
        text = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]", " ", text, flags=re.S)
        text = re.sub(r"\$[^$]*\$", " ", text)
        text = re.sub(r"\\(?:cite|ref|eqref|label|section|subsection|subsubsection|input|bibliography|bibliographystyle)\*?\{[^}]*\}", "", text)
        text = re.sub(r"\\begin\{[^}]*\}(?:\[[^\]]*\])?|\\end\{[^}]*\}|\\item\b|\\noindent\b", "", text)
        text = re.sub(r"\\(?:emph|textbf|textit|texttt|underline)\{([^}]*)\}", r"\1", text)
        text = text.replace("~", " ").replace(r"\%", "%").replace("``", '"').replace("''", '"')
    else:
        text = re.sub(r"```.*?```", " ", text, flags=re.S)
        text = re.sub(r"`[^`]*`", " ", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"^#{1,6}\s+.*$", "", text, flags=re.M)
    return text


def count_syllables(word: str) -> int:
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return 0
    if len(clean) <= 3:
        return 1
    clean = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", clean)
    clean = re.sub(r"^y", "", clean)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", clean)))


def analyze_text(raw: str, is_tex: bool = False) -> dict[str, object]:
    plain = strip_markup(raw, is_tex=is_tex)
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", plain)
        if len(re.findall(r"[A-Za-z]+", s)) >= 3
    ]
    if not sentences:
        return {"error": "No prose sentences with >= 3 words found."}

    sent_word_counts: list[int] = []
    all_words: list[str] = []
    passive_sents = 0
    for s in sentences:
        w = re.findall(r"[A-Za-z][A-Za-z'-]*", s)
        if not w:
            continue
        sent_word_counts.append(len(w))
        all_words.extend(w)
        if PASSIVE_RE.search(s):
            passive_sents += 1

    n_words = len(all_words)
    n_sents = len(sent_word_counts)
    syl_counts = [count_syllables(w) for w in all_words]
    total_syls = sum(syl_counts)
    complex_words = sum(1 for c in syl_counts if c >= 3)

    avg_sent_len = n_words / n_sents
    std_sent_len = statistics.pstdev(sent_word_counts) if n_sents > 1 else 0.0
    cv_sent_len = std_sent_len / avg_sent_len if avg_sent_len else 0.0
    avg_word_len = sum(len(w) for w in all_words) / n_words

    fre = 206.835 - 1.015 * avg_sent_len - 84.6 * (total_syls / n_words)
    fkg = 0.39 * avg_sent_len + 11.8 * (total_syls / n_words) - 15.59
    fog = 0.4 * (avg_sent_len + 100.0 * (complex_words / n_words))
    smog = 1.043 * math.sqrt(complex_words * (30.0 / n_sents)) + 3.1291

    return {
        "words": n_words,
        "sentences": n_sents,
        "avg_sentence_length": round(avg_sent_len, 1),
        "max_sentence_length": max(sent_word_counts),
        "sentences_over_30_words": sum(1 for c in sent_word_counts if c > 30),
        "sentence_length_cv": round(cv_sent_len, 2),
        "avg_word_length": round(avg_word_len, 2),
        "complex_words": complex_words,
        "complex_words_pct": round(100.0 * complex_words / n_words, 1),
        "passive_sentences_est": passive_sents,
        "flesch_reading_ease": round(fre, 1),
        "flesch_kincaid_grade": round(fkg, 1),
        "gunning_fog": round(fog, 1),
        "smog_index": round(smog, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute deterministic readability scores.")
    parser.add_argument("path", nargs="?", type=pathlib.Path, help="Input file (.tex, .md, .txt); reads stdin if omitted.")
    parser.add_argument("--tex", action="store_true", help="Strip LaTeX commands, math, and environments before scoring.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    if args.path:
        raw = args.path.read_text(encoding="utf-8", errors="replace")
        is_tex = args.tex or args.path.suffix.lower() == ".tex"
    else:
        raw = sys.stdin.read()
        is_tex = args.tex

    result = analyze_text(raw, is_tex=is_tex)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    if "error" in result:
        print(f"Error: {result['error']}", file=sys.stderr)
        return 1

    print(f"Words: {result['words']} | Sentences: {result['sentences']}")
    print(
        f"Sentence Length: avg={result['avg_sentence_length']}w, max={result['max_sentence_length']}w, "
        f">30w={result['sentences_over_30_words']}, CV={result['sentence_length_cv']}"
    )
    print(
        f"Complex Words (3+ syl): {result['complex_words']} ({result['complex_words_pct']}%) | "
        f"Est. Passive Sentences: {result['passive_sentences_est']}"
    )
    print(
        f"Flesch Reading Ease: {result['flesch_reading_ease']} | "
        f"FK Grade: {result['flesch_kincaid_grade']} | "
        f"Gunning Fog: {result['gunning_fog']} | SMOG: {result['smog_index']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
