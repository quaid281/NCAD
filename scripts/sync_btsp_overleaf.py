#!/usr/bin/env python3
"""Sync clean TNNLS Overleaf sources to lightweight companion GitHub repos.

Copies only the files Overleaf needs to compile each manuscript (no compiled PDF,
no unused SVG duplicates, and no LaTeX build intermediates) into a shallow clone of
its companion Overleaf repo (or initializes an empty remote on first push).

Usage:
    # Preview staged files and total size without touching the remote:
    python scripts/sync_btsp_overleaf.py --paper btsp --dry-run
    python scripts/sync_btsp_overleaf.py --paper galilean --dry-run

    # Push clean updates to the companion Overleaf repo (main):
    python scripts/sync_btsp_overleaf.py --paper btsp --push
    python scripts/sync_btsp_overleaf.py --paper galilean --push
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PaperSpec:
    """Configuration for one lightweight Overleaf companion mirror."""

    key: str
    source_dir: Path
    remote_url: str
    root_files: tuple[str, ...]
    compiled_pdf: str
    branch: str = "main"

    @property
    def gitignore(self) -> str:
        return (
            "*.aux\n*.bbl\n*.blg\n*.log\n*.out\n"
            f"*.synctex.gz\n*.fls\n*.fdb_latexmk\n{self.compiled_pdf}\n"
        )


PAPERS: dict[str, PaperSpec] = {
    "btsp": PaperSpec(
        key="btsp",
        source_dir=ROOT / "paper" / "BTSP Inspired NN",
        remote_url="https://github.com/quaid281/NeuralBTSP-paper.git",
        root_files=("NeuralBTSP.tex", "latexmkrc", "references.bib", "REPRODUCIBILITY.md"),
        compiled_pdf="NeuralBTSP.pdf",
    ),
    "galilean": PaperSpec(
        key="galilean",
        source_dir=ROOT / "paper" / "Fluid Dynamic Inspired NN",
        remote_url="https://github.com/quaid281/Galilean-Quotient-paper.git",
        root_files=("Galilean_Quotient_TNNLS.tex", "latexmkrc", "export.bib"),
        compiled_pdf="Galilean_Quotient_TNNLS.pdf",
    ),
}


def _run_git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, text=True, capture_output=True, check=False
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"git {' '.join(args)} failed (exit {proc.returncode}): {msg}")
    return proc.stdout.strip()


def _remote_has_branch(remote_url: str, branch: str) -> bool:
    proc = subprocess.run(
        ["git", "ls-remote", "--heads", remote_url, branch],
        text=True, capture_output=True, check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"git ls-remote failed for {remote_url}: {msg}")
    return bool(proc.stdout.strip())


def _collect_sources(spec: PaperSpec, src_dir: Path) -> list[tuple[Path, Path]]:
    """Return ``(src_path, rel_dest)`` pairs for the clean Overleaf snapshot."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    pairs: list[tuple[Path, Path]] = []
    for name in spec.root_files:
        path = src_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Required manuscript file missing: {path}")
        pairs.append((path, Path(name)))

    for tex_file in sorted((src_dir / "sections").glob("*.tex")):
        pairs.append((tex_file, Path("sections") / tex_file.name))

    for pdf_fig in sorted((src_dir / "figures").glob("*.pdf")):
        pairs.append((pdf_fig, Path("figures") / pdf_fig.name))

    return pairs


def _write_snapshot(spec: PaperSpec, src_dir: Path, dst_dir: Path) -> tuple[int, int]:
    """Replace non-.git contents of ``dst_dir`` with clean Overleaf sources."""
    for entry in list(dst_dir.iterdir()):
        if entry.name == ".git":
            continue
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()

    pairs = _collect_sources(spec, src_dir)
    total_bytes = 0
    for src_path, rel_dest in pairs:
        target = dst_dir / rel_dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, target)
        total_bytes += target.stat().st_size

    gi_path = dst_dir / ".gitignore"
    gi_path.write_text(spec.gitignore, encoding="utf-8")
    total_bytes += gi_path.stat().st_size
    return len(pairs) + 1, total_bytes


def sync_overleaf(
    spec: PaperSpec,
    src_dir: Path | None = None,
    remote_url: str | None = None,
    branch: str | None = None,
    push: bool = False,
    message: str | None = None,
) -> None:
    """Preview or push a clean snapshot of ``spec`` to its Overleaf mirror repo."""
    source = src_dir or spec.source_dir
    remote = remote_url or spec.remote_url
    target_branch = branch or spec.branch

    if not push:
        pairs = _collect_sources(spec, source)
        total_bytes = sum(p.stat().st_size for p, _ in pairs) + len(spec.gitignore.encode("utf-8"))
        print(f"[DRY RUN:{spec.key}] Would sync {len(pairs) + 1} files ({total_bytes / 1e3:.1f} KB) to {remote} ({target_branch})")
        for _, rel_dest in pairs:
            print(f"  + {rel_dest.as_posix()}")
        print("  + .gitignore")
        return

    src_sha = _run_git(ROOT, "rev-parse", "--short", "HEAD")
    commit_msg = message or f"Sync clean {spec.key} Overleaf manuscript (from NCAD {src_sha})"
    has_branch = _remote_has_branch(remote, target_branch)

    with tempfile.TemporaryDirectory(prefix=f"{spec.key}_overleaf_") as tmp:
        clone_dir = Path(tmp) / "repo"
        if has_branch:
            _run_git(Path(tmp), "clone", "--depth", "1", "--branch", target_branch, remote, str(clone_dir))
        else:
            clone_dir.mkdir()
            _run_git(clone_dir, "init", "-b", target_branch)
            _run_git(clone_dir, "remote", "add", "origin", remote)

        n_files, total_bytes = _write_snapshot(spec, source, clone_dir)
        _run_git(clone_dir, "add", "-A")
        status = _run_git(clone_dir, "status", "--short")
        if has_branch and not status:
            print(f"[{spec.key}] Already up to date ({n_files} files, {total_bytes / 1e3:.1f} KB) with {remote} ({target_branch}).")
            return
        print(f"[{spec.key}] Staged {n_files} files ({total_bytes / 1e3:.1f} KB):\n{status}")
        _run_git(clone_dir, "commit", "-m", commit_msg)
        _run_git(clone_dir, "push", "-u", "origin", target_branch)
        new_sha = _run_git(clone_dir, "rev-parse", "--short", "HEAD")
        print(f"[{spec.key}] Pushed {new_sha} to {remote} ({target_branch}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", choices=sorted(PAPERS), default="btsp", help="Manuscript preset to sync.")
    parser.add_argument("--source", type=Path, default=None, help="Override paper source directory.")
    parser.add_argument("--remote", default=None, help="Override companion Overleaf GitHub remote URL.")
    parser.add_argument("--branch", default=None, help="Override target branch on Overleaf remote.")
    parser.add_argument("--message", default=None, help="Optional commit message.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="List files and size without pushing (default).")
    mode.add_argument("--push", action="store_true", help="Clone/init, commit changes, and push to Overleaf remote.")
    args = parser.parse_args()
    sync_overleaf(
        spec=PAPERS[args.paper],
        src_dir=args.source,
        remote_url=args.remote,
        branch=args.branch,
        push=args.push,
        message=args.message,
    )


if __name__ == "__main__":
    main()
