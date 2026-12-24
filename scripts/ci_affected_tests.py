#!/usr/bin/env python3
"""Select the test files a PR's change can affect.

PRs run only these; the merge queue, nightly and manual runs still run every
test, so nothing reaches master without the whole suite (gptme/gptme#7033).

A test file is selected when it is changed itself, imports a changed module,
imports a module that imports one (two import hops), or names a changed module
or file in its source (tests that load scripts, docs or workflows by path).
Some changes reach every test (``conftest.py``, dependencies, the workflow):
those print ``ALL`` instead of a list, and so does any failure, so a broken
selection can only make a PR run more tests.

Prints one selected path per line (or ``ALL``) on stdout and the reason for
each choice on stderr, so a surprise in the merge queue is easy to trace.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_shard_tests import (
    DEFAULT_ROOTS,
    _should_skip_dir,
    analyze_file,
    discover_test_files,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

ALL = "ALL"

#: A change to one of these can affect any test, so the PR runs all of them.
FULL_RUN_PATHS: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "Makefile",
        ".github/workflows/test.yml",
        "gptme/__init__.py",
        "scripts/ci_affected_tests.py",
        "scripts/ci_shard_tests.py",
    }
)
FULL_RUN_BASENAMES: frozenset[str] = frozenset({"conftest.py"})

#: Basenames too common to mean a test reads that particular file.
GENERIC_BASENAMES: frozenset[str] = frozenset({"__init__.py", "README.md"})


def module_name(rel_path: str) -> str | None:
    """Dotted module name for a repo-relative ``.py`` path, else None."""
    if not rel_path.endswith(".py"):
        return None
    parts = rel_path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def discover_python_files(roots: Iterable[str], base: Path) -> list[str]:
    found: list[str] = []
    for root in roots:
        top = base / root
        if not top.is_dir():
            continue
        for path in sorted(top.rglob("*.py")):
            rel = path.relative_to(base).as_posix()
            dirs = rel.split("/")[:-1]
            if any(
                _should_skip_dir(d, "/".join(dirs[: i + 1])) for i, d in enumerate(dirs)
            ):
                continue
            found.append(rel)
    return found


def imported_modules(rel_path: str, source: str, known: set[str]) -> set[str]:
    """Known modules *rel_path* imports, resolved to the longest known name."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    own = module_name(rel_path) or ""
    package = own if rel_path.endswith("__init__.py") else own.rpartition(".")[0]

    def longest_known(name: str) -> str | None:
        while name:
            if name in known:
                return name
            name = name.rpartition(".")[0]
        return None

    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if hit := longest_known(alias.name):
                    found.add(hit)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = package.split(".") if package else []
                if node.level > 1:
                    anchor = anchor[: len(anchor) - (node.level - 1)]
                base = ".".join(anchor + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            for alias in node.names:
                hit = longest_known(f"{base}.{alias.name}" if base else alias.name)
                if hit is None and base:
                    hit = longest_known(base)
                if hit:
                    found.add(hit)
    found.discard(own)
    return found


def names_for(rel_path: str) -> set[str]:
    """Strings whose appearance in a test's source means it reads *rel_path*."""
    names = {rel_path}
    if (mod := module_name(rel_path)) and "." in mod:
        names.add(mod)
    basename = rel_path.rsplit("/", 1)[-1]
    if basename not in GENERIC_BASENAMES:
        names.add(basename)
    parts = rel_path.split("/")
    # Tests that walk a directory (docs/lessons/) name the directory, not the file.
    for i in range(2, len(parts)):
        names.add("/".join(parts[:i]))
    return names


def select(
    changed: Sequence[str], base: Path, roots: Sequence[str] = DEFAULT_ROOTS
) -> tuple[list[str] | None, list[str]]:
    """Return (selected test files or None for all, reasons)."""
    reasons: list[str] = []
    for path in changed:
        if path in FULL_RUN_PATHS or path.rsplit("/", 1)[-1] in FULL_RUN_BASENAMES:
            return None, [f"{path}: can affect every test, running all"]

    files = discover_python_files(roots, base)
    known = {m for f in files if (m := module_name(f))}
    tests = set(discover_test_files(roots))
    sources = {f: (base / f).read_text(errors="replace") for f in files}
    imports = {f: imported_modules(f, sources[f], known) for f in files}
    importers: dict[str, set[str]] = defaultdict(set)
    for f, mods in imports.items():
        for m in mods:
            importers[m].add(f)

    why: dict[str, str] = {}

    def pick(test: str, reason: str) -> None:
        if test in tests and test not in why:
            why[test] = reason

    changed_mods = sorted({m for p in changed if (m := module_name(p)) and m in known})
    for path in changed:
        pick(path, "changed")
    for mod in changed_mods:
        for f in sorted(importers.get(mod, ())):
            pick(f, f"imports {mod}")
    for mod in changed_mods:
        for mid in sorted(importers.get(mod, ())):
            mid_mod = module_name(mid)
            for f in sorted(importers.get(mid_mod or "", ())):
                pick(f, f"imports {mid_mod}, which imports {mod}")
    for path in changed:
        needles = names_for(path)
        for test in sorted(tests - why.keys()):
            text = sources.get(test) or ""
            if hit := next((n for n in sorted(needles) if n in text), None):
                pick(test, f"names {hit}")

    reasons.extend(f"{t}: {why[t]}" for t in sorted(why))
    return sorted(why), reasons


def changed_files(base_ref: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", base_ref, "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def selected_fraction(selected: Sequence[str], *, include_slow: bool = False) -> float:
    """Share of the whole suite's static weight the selection carries."""
    total = sum(
        analyze_file(p).weight(include_slow=include_slow)
        for p in discover_test_files(DEFAULT_ROOTS)
    )
    part = sum(analyze_file(p).weight(include_slow=include_slow) for p in selected)
    return part / total if total else 1.0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", help="git ref to diff HEAD against")
    src.add_argument("--changed", nargs="*", help="changed paths (for testing)")
    parser.add_argument(
        "--fraction",
        action="store_true",
        help="print the selection's share of suite weight instead of paths",
    )
    args = parser.parse_args(argv)

    try:
        changed = args.changed if args.base is None else changed_files(args.base)
        selected, reasons = select(changed, Path.cwd())
    except Exception as exc:  # any doubt runs everything
        print(f"selection failed ({exc!r}), running all", file=sys.stderr)
        selected, reasons = None, []

    for line in reasons:
        print(line, file=sys.stderr)
    if args.fraction:
        print("1.0" if selected is None else f"{selected_fraction(selected):.3f}")
    elif selected is None:
        print(ALL)
    else:
        print(f"{len(selected)} test files selected", file=sys.stderr)
        sys.stdout.write("".join(f"{p}\n" for p in selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
