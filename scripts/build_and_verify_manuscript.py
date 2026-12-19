"""
build_and_verify_manuscript.py - Compile a sectioned manuscript with tectonic,
and exhaustively scan for unresolved cross-references (??), missing citations ([?]),
Overfull \\hbox spills, table cap ([INV-MAX-5-TABLES]), AI-writing rules, and acronyms.
"""

import argparse
import re
import shutil
import sys
import subprocess
import difflib
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = WORKSPACE_ROOT / "paper" / "NCAD_CS"
SECTIONS_DIR = PAPER_DIR / "sections"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manuscript_source import (  # noqa: E402
    MAIN_LOG,
    MAIN_PDF,
    MAIN_TEX,
    ManuscriptPaths,
    add_manuscript_args,
    expanded_source,
    find_bib_files,
    input_files,
    resolve_manuscript_paths,
)

BIB_FILE = PAPER_DIR / "export.bib"

MAX_PAGE_BUDGET = 13
ENFORCE_PAGE_BUDGET = False
MAX_TABLES = 5


def step(msg):
    print(f"\n[+] {msg}")


def warn(msg):
    print(f"  [!] WARNING: {msg}")


def err(msg):
    print(f"  [x] ERROR: {msg}")


def _default_paths() -> ManuscriptPaths:
    return ManuscriptPaths(PAPER_DIR, SECTIONS_DIR, MAIN_TEX, MAIN_PDF, MAIN_LOG)


def check_section_inputs(paths: ManuscriptPaths | None = None):
    p = paths or _default_paths()
    step(f"1. Checking that {p.main_tex.name} inputs every numbered section file...")
    used = {f.name for f in input_files(main=p.main_tex)}
    missing = sorted(f.name for f in p.sections_dir.glob("[0-9]*.tex") if f.name not in used)
    if missing:
        warn(f"Section files not reached from {p.main_tex.name}: {', '.join(missing)}")
    else:
        print(f"  [OK] {p.main_tex.name} reaches all {len(used) - 1} section/table files.")


def run_tectonic(target_file, paper_dir: Path = PAPER_DIR):
    tectonic_bin = shutil.which("tectonic") or "tectonic"
    cmd = [tectonic_bin, "--keep-intermediates", "--keep-logs", str(target_file)]
    res = subprocess.run(cmd, cwd=str(paper_dir), capture_output=True, text=True)
    if res.returncode != 0:
        err(f"Tectonic compilation failed for {target_file.name if hasattr(target_file, 'name') else target_file}:")
        print(res.stderr or res.stdout)
        return False
    return True


def compile_documents(paths: ManuscriptPaths | None = None):
    p = paths or _default_paths()
    step(f"2. Compiling {p.main_tex.name} from sections/ via Tectonic (--keep-intermediates)...")
    return run_tectonic(p.main_tex.name, paper_dir=p.paper_dir)


def scan_pdf_for_markers(pdf_path):
    import pypdf

    issues = []
    if not pdf_path.exists():
        return [f"PDF not found: {pdf_path}"]

    reader = pypdf.PdfReader(str(pdf_path))
    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        text = page.extract_text() or ""
        for line in text.split("\n"):
            if "??" in line:
                issues.append(f"Page {page_num} [unresolved reference '??']: {line.strip()}")
            if re.search(r"\[\?+\]|\[\?+,\s*\?+\]", line):
                issues.append(f"Page {page_num} [unresolved citation '[?]']: {line.strip()}")
    return issues


def scan_bib_keys(paths: ManuscriptPaths | None = None):
    p = paths or _default_paths()
    keys = set()
    for bib_path in find_bib_files(main=p.main_tex):
        if not bib_path.exists():
            continue
        content = bib_path.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r"@\w+\s*\{\s*([^,\s\}]+)\s*,", content):
            keys.add(match.group(1).strip())
    return keys


def scan_tex_crossrefs(paths: ManuscriptPaths | None = None):
    p = paths or _default_paths()
    step("3. Scanning .tex files for unresolved labels, citations, and placeholders...")

    labels = set()
    tex_files = input_files(main=p.main_tex)

    label_def_pattern = re.compile(r"\\label\{([^}]+)\}")
    ref_pattern = re.compile(r"\\(ref|eqref|cref|Cref|autoref)\{([^}]+)\}")
    cite_pattern = re.compile(r"\\cite[a-zA-Z]*(?:\[[^\]]*\])?\{([^}]+)\}")
    placeholder_pattern = re.compile(r"(?<![\w\\])\?\?(?![\w])")

    file_contents = {}
    for tf in tex_files:
        if tf.exists():
            text = tf.read_text(encoding="utf-8", errors="ignore")
            file_contents[tf] = text
            for m in label_def_pattern.finditer(text):
                labels.add(m.group(1).strip())

    bib_keys = scan_bib_keys(p)

    errors = []
    warnings = []

    for tf, text in file_contents.items():
        rel_name = tf.relative_to(WORKSPACE_ROOT) if tf.is_relative_to(WORKSPACE_ROOT) else tf.name
        for line_no, line in enumerate(text.splitlines(), start=1):
            if line.strip().startswith("%"):
                continue

            code_line = re.sub(r"(?<!\\)%.*$", "", line)

            if placeholder_pattern.search(code_line):
                warnings.append(f"{rel_name}:{line_no}: Contains literal '??' placeholder: '{code_line.strip()}'")

            for rm in ref_pattern.finditer(code_line):
                ref_entries = [r.strip() for r in rm.group(2).split(",")] if rm.group(1) in ("cref", "Cref") else [rm.group(2).strip()]
                for ref_key in ref_entries:
                    if ref_key and ref_key not in labels:
                        matches = difflib.get_close_matches(ref_key, list(labels), n=3, cutoff=0.6)
                        hint = f" (did you mean: {', '.join(matches)}?)" if matches else ""
                        errors.append(f"{rel_name}:{line_no}: Undefined reference '\\{rm.group(1)}{{{ref_key}}}'{hint}")

            for cm in cite_pattern.finditer(code_line):
                for ck in (c.strip() for c in cm.group(1).split(",")):
                    if ck and ck not in bib_keys:
                        matches = difflib.get_close_matches(ck, list(bib_keys), n=3, cutoff=0.6)
                        hint = f" (did you mean: {', '.join(matches)}?)" if matches else ""
                        errors.append(f"{rel_name}:{line_no}: Undefined citation '\\cite{{{ck}}}'{hint}")

    return errors, warnings


def check_page_budget(enforce=ENFORCE_PAGE_BUDGET, paths: ManuscriptPaths | None = None, max_pages: int = MAX_PAGE_BUDGET):
    p = paths or _default_paths()
    step("4. Checking page count against IEEE TNNLS budget...")
    import pypdf

    reader = pypdf.PdfReader(str(p.main_pdf))
    page_count = len(reader.pages)
    if not enforce:
        print(f"  -> Manuscript page count: {page_count} pages")
        print(f"  [INFO] Page-budget enforcement is temporarily suspended for drafting/expansion (final IEEE TNNLS target: <= {max_pages} pages).")
        return True

    print(f"  -> Manuscript page count: {page_count} pages (Hard ceiling: {max_pages} pages)")
    if page_count > max_pages:
        warn(f"Page count ({page_count}) exceeds hard budget of {max_pages} pages! Over by {page_count - max_pages} page(s).")
        return False
    print(f"  [OK] Page count is within budget ({page_count}/{max_pages} pages).")
    return True


def check_overfull_hboxes(paths: ManuscriptPaths | None = None):
    p = paths or _default_paths()
    step("4b. Checking LaTeX log for formula or table margin spills (Overfull \\hbox)...")
    if not p.main_log.exists():
        warn(f"{p.main_log.name} not found; skipping Overfull \\hbox check.")
        return True
    log_text = p.main_log.read_text(encoding="utf-8", errors="ignore")
    spills = []
    for line in log_text.splitlines():
        m = re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", line)
        if m and float(m.group(1)) > 1.0:
            spills.append(line.strip())
    if spills:
        err(f"Found {len(spills)} formula/table margin spill(s) (> 1.0pt):")
        for s in spills:
            print(f"    {s}")
        return False
    print("  [OK] Zero Overfull \\hbox margin spills detected (0 spills > 1.0pt).")
    return True


def check_table_cap(paths: ManuscriptPaths | None = None):
    p = paths or _default_paths()
    step(f"4c. Checking manuscript table cap (<= {MAX_TABLES} tables)...")
    text = re.sub(r"(?m)(?<!\\)%.*$", "", expanded_source(recursive=True, main=p.main_tex))
    n_tables = len(re.findall(r"\\begin\{table\*?\}", text))
    print(f"  -> Active tables in manuscript: {n_tables} (Hard ceiling: {MAX_TABLES})")
    if n_tables > MAX_TABLES:
        warn(f"Table count ({n_tables}) exceeds [INV-MAX-5-TABLES] cap of {MAX_TABLES}!")
        return False
    print(f"  [OK] Table count is within [INV-MAX-5-TABLES] ({n_tables}/{MAX_TABLES}).")
    return True


def main():
    parser = argparse.ArgumentParser(description="Compile and verify a sectioned IEEE TNNLS manuscript.")
    add_manuscript_args(parser)
    parser.add_argument(
        "--enforce-page-limit",
        action="store_true",
        help=f"Enforce the final IEEE TNNLS <= {MAX_PAGE_BUDGET}-page ceiling (off during drafting/expansion).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=MAX_PAGE_BUDGET,
        help=f"Page ceiling used when --enforce-page-limit is active (default: {MAX_PAGE_BUDGET}).",
    )
    args = parser.parse_args()

    paths = resolve_manuscript_paths(paper_dir=args.paper_dir, master_tex=args.master_tex)
    paper_label = paths.paper_dir.name

    print("=" * 70)
    print(f" {paper_label} Manuscript Build, Reference Scanner & Quality Verifier")
    print("=" * 70)

    if not paths.main_tex.exists():
        err(f"Master .tex file not found: {paths.main_tex}")
        sys.exit(1)

    check_section_inputs(paths)

    tex_errors, tex_warnings = scan_tex_crossrefs(paths)

    if tex_warnings:
        print(f"\nFound {len(tex_warnings)} placeholder warnings in .tex source:")
        for w in tex_warnings[:10]:
            warn(w)
        if len(tex_warnings) > 10:
            warn(f"... and {len(tex_warnings) - 10} more.")

    if tex_errors:
        print(f"\nFound {len(tex_errors)} undefined reference/citation errors in .tex source:")
        for e in tex_errors:
            err(e)

    if not compile_documents(paths):
        err("Compilation failed. Fix LaTeX syntax errors above.")
        sys.exit(1)

    step("5. Scanning generated PDFs for rendered '??' and '[?]' markers...")
    pdf_issues = scan_pdf_for_markers(paths.main_pdf)

    has_pdf_issues = False
    if pdf_issues:
        has_pdf_issues = True
        err(f"Found {len(pdf_issues)} rendered reference issues in {paths.main_pdf.name}:")
        for issue in pdf_issues:
            print(f"    {issue}")
    else:
        print(f"  [OK] {paths.main_pdf.name}: 0 rendered '??' or '[?]' issues.")

    enforce = args.enforce_page_limit or ENFORCE_PAGE_BUDGET
    budget_ok = check_page_budget(enforce=enforce, paths=paths, max_pages=args.max_pages)
    spill_ok = check_overfull_hboxes(paths)
    table_ok = check_table_cap(paths)

    step("6. Auditing manuscript prose against anti-AI writing rules (avoid-ai-writing)...")
    from scan_ai_writing import run_scan
    ai_audit_ok = run_scan(paper_dir=paths.paper_dir, master_tex=paths.main_tex)

    step("7. Auditing acronym definitions at first use (IEEE style)...")
    from audit_acronyms import run_audit
    acronym_ok = run_audit(verbose=True, paper_dir=paths.paper_dir, master_tex=paths.main_tex)

    print("\n" + "=" * 70)
    if not tex_errors and not has_pdf_issues and budget_ok and spill_ok and table_ok and ai_audit_ok and acronym_ok:
        print(" [SUCCESS] All cross-references, page budget, and avoid-ai-writing rules verified cleanly!")
        print("=" * 70)
        sys.exit(0)
    else:
        if not budget_ok:
            print(f" [ACTION REQUIRED] Reduce text/figures to satisfy the <= {args.max_pages} page ceiling.")
        if not table_ok:
            print(f" [ACTION REQUIRED] Reduce tables to satisfy [INV-MAX-5-TABLES] (<= {MAX_TABLES} tables).")
        if not spill_ok:
            print(" [ACTION REQUIRED] Eliminate Overfull \\hbox (> 1.0pt) formula or table margin spills.")
        if not ai_audit_ok:
            print(" [ACTION REQUIRED] Eliminate identified AI writing patterns per avoid-ai-writing.")
        if not acronym_ok:
            print(" [ACTION REQUIRED] Define each acronym as Full Name (ACR) at first use.")
        if tex_errors or has_pdf_issues:
            print(" [ACTION REQUIRED] Resolve broken cross-references or citations.")
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
