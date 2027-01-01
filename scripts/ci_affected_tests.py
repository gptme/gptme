#!/usr/bin/env python3
"""Select the test files a PR's change can affect.

PRs run only these; the merge queue, nightly and manual runs still run every
test, so nothing reaches master without the whole suite (gptme/gptme#7033).

A test file is selected when it is changed itself, imports a changed (or
deleted) module, imports a module that imports one (two import hops), or names a
changed module or file in its source (tests that load scripts, docs or workflows
by path). A change in ``gptme/`` also selects the tests that start gptme in a
subprocess, since they have no import to follow. A changed data file inside
``gptme/`` or ``tests/`` counts as a change of the modules and test helpers that
name it.

It prints ``ALL`` instead of a list for changes that reach every test
(``conftest.py`` and what it loads, dependencies, the workflow), for a change in
``TESTED_ROOTS`` that no test can be found for, and when anything here fails. The
rest is a good guess, not a proof: a test further away than two imports first
runs in the merge queue.

Prints one selected path per line (or ``ALL``) on stdout and the reason for
each choice on stderr, so a surprise in the merge queue is easy to trace.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_shard_tests import (
    DEFAULT_ROOTS,
    _is_test_filename,
    _should_skip_dir,
    analyze_file,
    discover_test_files,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

ALL = "ALL"
TOUCH_MAP_VERSION = 1
TOUCH_MAP_MAX_AGE_DAYS = 3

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

#: What the tests read (the ``code`` filter in test.yml). A change here that no test
#: can be found for runs all of them.
TESTED_ROOTS = (
    "gptme/",
    "tests/",
    "scripts/",
    "docs/",
    ".github/workflows/",
    "tauri/scripts/",
)

#: Basenames too common to mean a test reads that particular file.
GENERIC_BASENAMES: frozenset[str] = frozenset(
    {"__init__.py", "__main__.py", "README.md"}
)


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


def helper_modules(paths: Iterable[str]) -> dict[str, str]:
    """Bare name -> module for files in ``tests/``, which pytest puts on sys.path."""
    return {
        mod.removeprefix("tests."): mod
        for p in paths
        if p.startswith("tests/") and p.count("/") == 1 and (mod := module_name(p))
    }


def loaded_for_every_test(
    files: Sequence[str],
    sources: Mapping[str, str],
    imports: Mapping[str, set[str]],
    known: set[str],
    helpers: Mapping[str, str],
) -> dict[str, str]:
    """Modules a conftest.py loads, itself or through test helpers -> that conftest.py.

    Of ``gptme`` only imports at the top of these files count. With the ones inside
    fixtures too, 26 instead of 8 of 100 master commits would run everything.
    Each module brings its parent packages: Python runs their ``__init__.py`` first.
    """
    helper_files = {m: f for f in files if (m := module_name(f)) in helpers.values()}
    loaded: dict[str, str] = {}

    def load(mod: str, conftest: str) -> None:
        loaded.setdefault(mod, conftest)
        while mod := mod.rpartition(".")[0]:
            if mod in known:
                loaded.setdefault(mod, conftest)

    for conftest in files:
        if conftest.rsplit("/", 1)[-1] not in FULL_RUN_BASENAMES:
            continue
        load(module_name(conftest) or "", conftest)
        queue, queued = [conftest], set()
        while queue:
            f = queue.pop()
            at_top = imported_modules(f, sources[f], known, helpers, at_top=True)
            for mod in at_top | (imports[f] & set(helpers.values())):
                load(mod, conftest)
                if mod in helper_files and mod not in queued:
                    queued.add(mod)
                    queue.append(helper_files[mod])
    return loaded


def imported_modules(
    rel_path: str,
    source: str,
    known: set[str],
    helpers: Mapping[str, str] | None = None,
    *,
    at_top: bool = False,
) -> set[str]:
    """Known modules *rel_path* imports, resolved to the longest known name.

    *at_top* leaves out imports inside functions, classes and blocks.
    """
    helpers = helpers or {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    own = module_name(rel_path) or ""
    package = own if rel_path.endswith("__init__.py") else own.rpartition(".")[0]

    def longest_known(name: str) -> str | None:
        name = helpers.get(name, name)
        while name:
            if name in known:
                return name
            name = name.rpartition(".")[0]
        return None

    found: set[str] = set()
    for node in tree.body if at_top else ast.walk(tree):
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
    # ROOT / "docs" / "lessons", or ROOT / "scripts" on sys.path. Not for gptme/: most
    # of its 53 matches are a config directory of that name, and imports cover it.
    if len(parts) > 1 and parts[0] != "gptme":
        names.add(f'/ "{parts[0]}"')
    return names


def _is_gptme_module(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and re.fullmatch(r"gptme(\.\w+)*", node.value) is not None
    )


def starts_gptme(source: str) -> bool:
    """Whether the code builds an ``-m gptme`` command: the test runs all of gptme and
    imports none of it.

    Reads the syntax tree, not the text: a fixture that quotes such a command in a
    string (this module's own tests) does not start anything.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        # ["-m", "gptme"] in an argv list or tuple, or f(..., "-m", "gptme", ...).
        if isinstance(node, (ast.List, ast.Tuple, ast.Call)):
            elts = node.args if isinstance(node, ast.Call) else node.elts
            for flag, module in zip(elts, elts[1:]):
                if (
                    isinstance(flag, ast.Constant)
                    and flag.value == "-m"
                    and _is_gptme_module(module)
                ):
                    return True
        # f"{python} -m gptme" in a command line (any interpreter expression).
        elif isinstance(node, ast.JoinedStr):
            values = node.values
            for head, tail in zip(values, values[1:]):
                if (
                    isinstance(head, ast.FormattedValue)
                    and isinstance(tail, ast.Constant)
                    and isinstance(tail.value, str)
                    and re.match(r" -m gptme\b", tail.value)
                ):
                    return True
    return False


def select(
    changed: Sequence[str], base: Path, roots: Sequence[str] = DEFAULT_ROOTS
) -> tuple[list[str] | None, list[str]]:
    """Return (selected test files or None for all, reasons)."""
    reasons: list[str] = []
    for path in changed:
        if path in FULL_RUN_PATHS or path.rsplit("/", 1)[-1] in FULL_RUN_BASENAMES:
            return None, [f"{path}: can affect every test, running all"]

    files = discover_python_files(roots, base)
    # Changed paths too: a deleted module is gone from disk, its importers are not.
    known = {m for f in [*files, *changed] if (m := module_name(f))}
    helpers = helper_modules([*files, *changed])
    tests = set(discover_test_files(roots))
    sources = {
        f: (base / f).read_text(encoding="utf-8", errors="replace") for f in files
    }
    imports = {f: imported_modules(f, sources[f], known, helpers) for f in files}
    importers: dict[str, set[str]] = defaultdict(set)
    for f, mods in imports.items():
        for m in mods:
            importers[m].add(f)

    # Python runs a package's __init__.py for every import below the package, so a
    # changed one counts as imported there. Doing this for unchanged packages too
    # would add every user of gptme.tools.* to any module gptme/tools/__init__.py loads.
    for path in changed:
        if path.endswith("/__init__.py") and (pkg := module_name(path)):
            below = [m for m in importers if m.startswith(f"{pkg}.")]
            importers[pkg].update(*(importers[m] for m in below))

    starts_gptme_tests = {t for t in tests if starts_gptme(sources.get(t) or "")}
    every = loaded_for_every_test(files, sources, imports, known, helpers)
    why = {path: "changed" for path in changed if path in tests}
    for path in changed:
        needles = names_for(path)
        own = module_name(path)
        reached = [own] if own else []
        if not own and path.startswith(("gptme/", "tests/")):
            # Tests reach a template or data file through the modules that read it.
            reached = [
                m
                for f in files
                if f not in tests and any(n in sources[f] for n in needles)
                if (m := module_name(f))
            ]
            if not reached and path.startswith("gptme/"):
                return None, [f"{path}: no module names it, running all"]
        found: dict[str, str] = {}
        for mod in reached:
            if conftest := every.get(mod):
                return None, [f"{mod}: loaded by {conftest}, running all"]
            for f in importers.get(mod, ()):
                found.setdefault(f, f"imports {mod}")
        for mod in reached:
            for mid in sorted(importers.get(mod, ())):
                mid_mod = module_name(mid)
                for f in importers.get(mid_mod or "", ()):
                    found.setdefault(f, f"imports {mid_mod}, which imports {mod}")
        for test in tests - found.keys():
            text = sources.get(test) or ""
            if hit := next((n for n in sorted(needles) if n in text), None):
                found[test] = f"names {hit}"
        found = {f: reason for f, reason in found.items() if f in tests}
        if (
            not found
            and path.startswith(TESTED_ROOTS)
            and not _is_test_filename(path.rsplit("/", 1)[-1])
        ):
            return None, [f"{path}: no test found for it, running all"]
        # After the check above: these few tests alone are no reason to skip the rest.
        if path.startswith("gptme/") and path not in tests:
            for test in starts_gptme_tests:
                found.setdefault(test, "starts gptme in a subprocess")
        for test, reason in found.items():
            why.setdefault(test, reason)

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


def _ls_tree_files(ref: str, cwd: Path) -> set[str]:
    out = subprocess.run(
        ["git", "-C", str(cwd), "ls-tree", "-r", "-z", "--name-only", ref],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return set(out.split("\0")) - {""}


def _commit_timestamp(ref: str, cwd: Path) -> int:
    out = subprocess.run(
        [
            "git",
            "-C",
            str(cwd),
            "show",
            "-s",
            "--format=%ct",
            "--end-of-options",
            f"{ref}^{{commit}}",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return int(out.strip())


def touch_map_too_old(
    touch_map: Any,
    head: str,
    cwd: Path,
    *,
    fallback_ref: str | None = None,
) -> bool:
    """Whether the map was recorded over TOUCH_MAP_MAX_AGE_DAYS before ``head``."""
    if not isinstance(touch_map, dict):
        return True
    commit = touch_map.get("commit")
    if not isinstance(commit, str) or not commit:
        return True
    try:
        now = _commit_timestamp(head, cwd)
    except (ValueError, subprocess.CalledProcessError):
        return True
    recorded: int | None = None
    for ref in (commit, fallback_ref):
        if not ref:
            continue
        try:
            recorded = _commit_timestamp(ref, cwd)
            break
        except (ValueError, subprocess.CalledProcessError):
            continue
    if recorded is None:
        return True
    return now - recorded > TOUCH_MAP_MAX_AGE_DAYS * 86400


def _with_parents(paths: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for path in paths:
        while path and path != "." and path not in found:
            found.add(path)
            path = os.path.dirname(path)
    return found


def select_from_touch_map(
    touch_map: Any,
    changed: Sequence[str],
    before: set[str],
    after: set[str],
    tests: Sequence[str],
) -> tuple[list[str] | None, list[str]] | None:
    """Select tests using a recorded touch map, or return None if the map is unusable."""
    for path in sorted(changed):
        if (
            path in FULL_RUN_PATHS
            or path.rsplit("/", 1)[-1] in FULL_RUN_BASENAMES
            or path.startswith(".github/actions/")
        ):
            return None, [f"{path}: can affect every test, running all"]
    if (
        not isinstance(touch_map, dict)
        or touch_map.get("version") != TOUCH_MAP_VERSION
        or not isinstance(touch_map.get("tests"), dict)
    ):
        return None

    changed_set = set(changed)
    came_or_went = _with_parents(before) ^ _with_parents(after)
    chosen: dict[str, str] = {}
    covered: set[str] = set()
    for test in sorted(tests):
        touched = touch_map["tests"].get(test)
        if touched is None:
            chosen[test] = "not in the map"
        elif touched == "always":
            chosen[test] = "always runs"
        elif isinstance(touched, dict):
            paths = _with_parents(touched.get("touched") or ())
            listed = set(touched.get("listed") or ())
            listed_changes = {
                p for p in came_or_went if (os.path.dirname(p) or ".") in listed
            }
            covered.update(paths & changed_set)
            covered.update(
                p for p in changed_set if _with_parents([p]) & listed_changes
            )
            if hits := sorted(paths & (changed_set | came_or_went)):
                chosen[test] = f"touches {hits[0]}"
            elif hits := sorted(listed_changes):
                chosen[test] = f"lists the directory of {hits[0]}"
        else:
            chosen[test] = "unrecognized map entry"
        if test in changed_set:
            chosen.setdefault(test, "changed itself")
    # Always/unmapped tests are not evidence that a changed file is covered.
    for path in sorted(changed_set - covered):
        if path.startswith(TESTED_ROOTS) and not _is_test_filename(
            path.rsplit("/", 1)[-1]
        ):
            return None, [f"{path}: no test found for it, running all"]
    reasons = [f"{t}: {chosen[t]}" for t in sorted(chosen)]
    return sorted(chosen), reasons


def selected_fraction(selected: Sequence[str], *, include_slow: bool = False) -> float:
    """Share of the whole suite's static weight the selection carries."""
    total = sum(
        analyze_file(p).weight(include_slow=include_slow)
        for p in discover_test_files(DEFAULT_ROOTS)
    )
    part = sum(analyze_file(p).weight(include_slow=include_slow) for p in selected)
    return part / total if total else 1.0


def ran_nothing(junit: Path) -> bool:
    """True when a pytest run failed only because it had no test to run.

    A selection can hold nothing but slow tests, which PRs leave out, or files
    skipped as a whole. pytest then exits 5, and ``make`` hides that code. A
    crash counts as an error in the file, and a test that ran and skipped is no
    reason for a failure, so something else failed.
    """
    suite = ET.parse(junit).getroot().find("testsuite")
    if suite is None or suite.get("errors") != "0" or suite.get("failures") != "0":
        return False
    skips = [case.find("skipped") for case in suite.iter("testcase")]
    return all(
        skip is not None and skip.get("message") == "collection skipped"
        for skip in skips
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", help="git ref to diff HEAD against")
    src.add_argument("--changed", nargs="*", help="changed paths (for testing)")
    src.add_argument(
        "--ran-nothing",
        type=Path,
        metavar="JUNIT_XML",
        help="exit 0 if that pytest run had no test to run, else 1",
    )
    parser.add_argument(
        "--fraction",
        action="store_true",
        help="print the selection's share of suite weight instead of paths",
    )
    parser.add_argument(
        "--touch-map",
        type=Path,
        help="optional touch-map JSON recorded from strace; falls back to static selection if unusable",
    )
    parser.add_argument(
        "--touch-map-ref",
        help="optional git ref (e.g. FETCH_HEAD) whose commit timestamp is used if the map's commit is not in a shallow clone",
    )
    args = parser.parse_args(argv)
    if args.ran_nothing:
        return 0 if ran_nothing(args.ran_nothing) else 1

    try:
        changed = args.changed if args.base is None else changed_files(args.base)
        tm_result: tuple[list[str] | None, list[str]] | None = None
        if args.touch_map is not None and args.base is not None:
            try:
                touch_map = json.loads(args.touch_map.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                touch_map = None
            if touch_map is not None and not touch_map_too_old(
                touch_map, "HEAD", Path.cwd(), fallback_ref=args.touch_map_ref
            ):
                tm_result = select_from_touch_map(
                    touch_map,
                    changed,
                    _ls_tree_files(args.base, Path.cwd()),
                    _ls_tree_files("HEAD", Path.cwd()),
                    discover_test_files(DEFAULT_ROOTS),
                )
            if tm_result is None:
                print(
                    "touch map unusable or stale; falling back to static selection",
                    file=sys.stderr,
                )
        if tm_result is not None:
            selected, reasons = tm_result
        else:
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
