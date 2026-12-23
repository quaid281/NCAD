#!/usr/bin/env python3
"""Deterministic LaTeX fidelity and readability verifier for han-communication edits.

Compares an original and rewritten .tex file to verify:
  1. Identical \\cite{...}, \\ref{...}, \\eqref{...}, and \\label{...} tags.
  2. Identical numeric literals (no dropped or invented numbers).
  3. Zero em-dashes (Unicode em-dash or LaTeX ---) introduced.
  4. Sentence length and Flesch readability summary (before vs. after).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys


def _strip_tex(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\(?:cite|ref|eqref|label|section|subsection|subsubsection)\{[^}]*\}", "", text)
    text = re.sub(r"\\begin\{[^}]*\}(?:\[[^\]]*\])?|\\end\{[^}]*\}|\\item\b", "", text)
    text = re.sub(r"\\(?:emph|textbf|textit|texttt)\{([^}]*)\}", r"\1", text)
    return text.replace("~", " ").replace(r"\%", "%")


def _syllables(word: str) -> int:
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return 0
    if len(clean) <= 3:
        return 1
    clean = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", clean)
    clean = re.sub(r"^y", "", clean)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", clean)))


def _readability_stats(text: str) -> dict[str, float | int]:
    plain = _strip_tex(text)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", plain) if len(s.split()) >= 3]
    if not sents:
        return {"words": 0, "sents": 0, "avg_len": 0.0, "max_len": 0, "over30": 0, "fre": 0.0, "fkg": 0.0}
    words = [w for s in sents for w in re.findall(r"[A-Za-z0-9@.-]+", s)]
    lens = [len(re.findall(r"[A-Za-z0-9@.-]+", s)) for s in sents]
    syls = sum(_syllables(w) for w in words)
    nw, ns = len(words), len(sents)
    fre = 206.835 - 1.015 * (nw / ns) - 84.6 * (syls / nw)
    fkg = 0.39 * (nw / ns) + 11.8 * (syls / nw) - 15.59
    return {
        "words": nw,
        "sents": ns,
        "avg_len": nw / ns,
        "max_len": max(lens),
        "over30": sum(1 for n in lens if n > 30),
        "fre": fre,
        "fkg": fkg,
    }


def _extract(pattern: str, text: str) -> list[str]:
    return sorted(re.findall(pattern, text))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LaTeX fidelity and readability delta.")
    parser.add_argument("original", type=pathlib.Path, help="Original .tex file")
    parser.add_argument("edited", type=pathlib.Path, help="Rewritten .tex file")
    args = parser.parse_args()

    orig = args.original.read_text(encoding="utf-8")
    edit = args.edited.read_text(encoding="utf-8")

    checks = [
        ("citations", r"\\cite\{[^}]+\}"),
        ("refs", r"\\(?:eq)?ref\{[^}]+\}"),
        ("labels", r"\\label\{[^}]+\}"),
        ("numbers", r"\b\d+(?:\.\d+)?k?\b"),
    ]

    failed = False
    for name, pat in checks:
        o_vals, e_vals = _extract(pat, orig), _extract(pat, edit)
        ok = o_vals == e_vals
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: orig={len(o_vals)}, edit={len(e_vals)}")
        if not ok:
            failed = True
            missing = sorted(set(o_vals) - set(e_vals))
            added = sorted(set(e_vals) - set(o_vals))
            if missing:
                print(f"  missing: {missing}")
            if added:
                print(f"  added:   {added}")

    em_count = edit.count("\u2014") + len(re.findall(r"(?<!-)---(?!-)", edit))
    em_status = "PASS" if em_count == 0 else "FAIL"
    print(f"[{em_status}] em-dashes in edit: {em_count}")
    if em_count:
        failed = True

    for label, text in (("ORIG", orig), ("EDIT", edit)):
        st = _readability_stats(text)
        print(
            f"{label}: words={st['words']}, sents={st['sents']}, "
            f"avg_len={st['avg_len']:.1f}, max_len={st['max_len']}, "
            f">30w={st['over30']}, FleschEase={st['fre']:.1f}, FKGrade={st['fkg']:.1f}"
        )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
