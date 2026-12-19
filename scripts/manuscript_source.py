"""manuscript_source.py - Locate and expand a sectioned LaTeX manuscript.

Supports any paper directory and master ``.tex`` file via ``--paper-dir`` and
``--master-tex``, defaulting to ``paper/NCAD_CS/NCAD_CS.tex`` for backward
compatibility.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper" / "NCAD_CS"
SECTIONS_DIR = PAPER_DIR / "sections"
MAIN_TEX = PAPER_DIR / "NCAD_CS.tex"
MAIN_PDF = MAIN_TEX.with_suffix(".pdf")
MAIN_LOG = MAIN_TEX.with_suffix(".log")

_INPUT_RE = re.compile(r"^(?P<lead>[^%\n]*?)\\input\{(?P<path>[^}]+)\}", re.M)
_BIB_RE = re.compile(r"\\bibliography\{([^}]+)\}")
_LATEXMK_DEFAULT_RE = re.compile(r"@default_files\s*=\s*\(\s*['\"]([^'\"]+\.tex)['\"]")


@dataclass(frozen=True)
class ManuscriptPaths:
    paper_dir: Path
    sections_dir: Path
    main_tex: Path
    main_pdf: Path
    main_log: Path


def _resolve_cli_path(raw: str | Path, base: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    if (base / path).exists():
        return (base / path).resolve()
    if path.exists():
        return path.resolve()
    return (base / path).resolve()


def _detect_master_tex(paper_dir: Path) -> Path:
    latexmkrc = paper_dir / "latexmkrc"
    if latexmkrc.exists():
        m = _LATEXMK_DEFAULT_RE.search(latexmkrc.read_text(encoding="utf-8", errors="ignore"))
        if m:
            candidate = paper_dir / m.group(1)
            if candidate.exists():
                return candidate.resolve()

    default_tex = paper_dir / "NCAD_CS.tex"
    if default_tex.exists():
        return default_tex.resolve()

    candidates = sorted(paper_dir.glob("*.tex"))
    if len(candidates) == 1:
        return candidates[0].resolve()
    if len(candidates) > 1:
        sectioned = [
            p for p in candidates
            if "\\documentclass" in p.read_text(encoding="utf-8", errors="ignore")
        ]
        if len(sectioned) == 1:
            return sectioned[0].resolve()
        names = ", ".join(p.name for p in candidates)
        raise ValueError(f"Multiple .tex files in {paper_dir} ({names}); pass --master-tex explicitly.")
    return default_tex.resolve()


def resolve_manuscript_paths(
    paper_dir: str | Path | None = None,
    master_tex: str | Path | None = None,
) -> ManuscriptPaths:
    """Resolve paper directory, sections directory, master .tex, PDF, and log."""
    if paper_dir is None and master_tex is None:
        return ManuscriptPaths(PAPER_DIR, SECTIONS_DIR, MAIN_TEX, MAIN_PDF, MAIN_LOG)

    if master_tex is not None:
        if paper_dir is not None:
            resolved_dir = _resolve_cli_path(paper_dir, ROOT)
            mt = Path(master_tex)
            if mt.is_absolute():
                resolved_tex = mt.resolve()
            elif (resolved_dir / mt).exists():
                resolved_tex = (resolved_dir / mt).resolve()
            elif (ROOT / mt).exists():
                resolved_tex = (ROOT / mt).resolve()
            elif mt.exists():
                resolved_tex = mt.resolve()
            else:
                resolved_tex = (resolved_dir / mt).resolve()
        else:
            resolved_tex = _resolve_cli_path(master_tex, ROOT)
            resolved_dir = resolved_tex.parent
    else:
        resolved_dir = _resolve_cli_path(paper_dir, ROOT)
        resolved_tex = _detect_master_tex(resolved_dir)

    return ManuscriptPaths(
        paper_dir=resolved_dir,
        sections_dir=resolved_dir / "sections",
        main_tex=resolved_tex,
        main_pdf=resolved_tex.with_suffix(".pdf"),
        main_log=resolved_tex.with_suffix(".log"),
    )


def add_manuscript_args(parser: argparse.ArgumentParser) -> None:
    """Register standard --paper-dir and --master-tex CLI flags."""
    parser.add_argument(
        "--paper-dir",
        type=str,
        default=None,
        help="Path to manuscript directory (default: paper/NCAD_CS).",
    )
    parser.add_argument(
        "--master-tex",
        type=str,
        default=None,
        help="Path or filename of master .tex file (default: NCAD_CS.tex or auto-detected in --paper-dir).",
    )


def _resolve(rel: str, paper_dir: Path = PAPER_DIR) -> Path:
    path = paper_dir / rel
    return path if path.suffix == ".tex" else path.with_suffix(".tex")


def expanded_source(recursive: bool = True, main: Path = MAIN_TEX) -> str:
    """Return the master file with ``\\input`` lines inlined.

    With ``recursive=False`` only the master file's own inputs (the section files)
    are inlined, leaving nested table inputs in place.
    """
    paper_dir = main.parent
    text = main.read_text(encoding="utf-8")

    def inline(src: str, depth: int) -> str:
        def repl(m: re.Match) -> str:
            path = _resolve(m.group("path"), paper_dir=paper_dir)
            if not path.exists():
                return m.group(0)
            body = path.read_text(encoding="utf-8")
            if recursive and depth < 4:
                body = inline(body, depth + 1)
            return f"{m.group('lead')}{body}"

        return _INPUT_RE.sub(repl, src)

    return inline(text, 0)


def input_files(main: Path = MAIN_TEX) -> list[Path]:
    """All ``.tex`` files reachable from the master file (master first)."""
    paper_dir = main.parent
    seen: list[Path] = [main]
    queue = [main]
    while queue:
        cur = queue.pop(0)
        for m in _INPUT_RE.finditer(cur.read_text(encoding="utf-8")):
            path = _resolve(m.group("path"), paper_dir=paper_dir)
            if path.exists() and path not in seen:
                seen.append(path)
                queue.append(path)
    return seen


def find_bib_files(main: Path = MAIN_TEX) -> list[Path]:
    """Locate .bib files referenced by \\bibliography{...} (fallback to *.bib)."""
    paper_dir = main.parent
    if main.exists():
        src = re.sub(r"(?m)(?<!\\)%.*$", "", expanded_source(recursive=True, main=main))
        bibs: list[Path] = []
        for m in _BIB_RE.finditer(src):
            for entry in m.group(1).split(","):
                name = entry.strip()
                if not name:
                    continue
                cand = paper_dir / (name if name.endswith(".bib") else f"{name}.bib")
                if cand not in bibs:
                    bibs.append(cand)
        if bibs:
            return bibs
    existing = sorted(paper_dir.glob("*.bib"))
    return existing if existing else [paper_dir / "export.bib"]


def discover_paper_dirs() -> list[Path]:
    """Return active manuscript directories under paper/ containing sections/*.tex."""
    paper_root = ROOT / "paper"
    if not paper_root.exists():
        return []
    return [
        p for p in sorted(paper_root.iterdir())
        if p.is_dir() and (p / "sections").is_dir() and any((p / "sections").glob("*.tex"))
    ]
