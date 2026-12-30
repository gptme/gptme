#!/usr/bin/env python3
"""Deterministically partition pytest test files across balanced CI shards.

Discovers test files matching pytest's default naming rules across the project's
source directories (``gptme``, ``tests``, ``scripts``) and assigns them to
``--total`` disjoint shards via Longest-Processing-Time-first (LPT) bin packing.
Weights are derived statically from each file's AST (test count, ``parametrize``
table sizes, ``@pytest.mark.slow`` markers, and file size) so no external timing
cache is needed and every test file is guaranteed to land in exactly one shard.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DEFAULT_ROOTS: tuple[str, ...] = ("gptme", "tests", "scripts")

# Match pytest's default norecursedirs plus repo-specific non-test trees.
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        "venv",
        "_darcs",
        "CVS",
        "Kokoro-82M",
    }
)
SKIP_REL_DIRS: frozenset[str] = frozenset({"tests/output"})

SLOW_CASE_WEIGHT = 5000
FAST_CASE_WEIGHT = 100
MAX_PARAMETRIZE_MULT = 50


@dataclass(frozen=True)
class FileWeight:
    """Static complexity estimate for a single test file."""

    path: str
    fast_cases: int
    slow_cases: int
    size_bytes: int
    module_slow: bool

    def weight(self, *, include_slow: bool) -> int:
        if include_slow:
            return (
                self.slow_cases * SLOW_CASE_WEIGHT
                + self.fast_cases * FAST_CASE_WEIGHT
                + max(1, self.size_bytes // 100)
            )
        if self.module_slow and self.fast_cases == 0:
            # File is still assigned to a shard (never dropped), with minimal
            # weight so slow-only modules don't skew fast PR shard balance.
            return 1
        return self.fast_cases * FAST_CASE_WEIGHT + max(1, self.size_bytes // 100)


def _is_test_filename(name: str) -> bool:
    return name.endswith(".py") and (
        name.startswith("test_") or name.endswith("_test.py")
    )


def _should_skip_dir(dirname: str, rel_posix: str) -> bool:
    if dirname.startswith("."):
        return True
    if dirname in SKIP_DIR_NAMES:
        return True
    if dirname.endswith((".egg", ".egg-info")):
        return True
    return rel_posix in SKIP_REL_DIRS


def discover_test_files(
    roots: Sequence[Path | str] = DEFAULT_ROOTS,
    *,
    base_dir: Path | None = None,
) -> list[str]:
    """Discover all pytest test files under *roots* as sorted POSIX paths."""
    cwd = (base_dir or Path.cwd()).resolve()
    found: set[str] = set()

    for raw_root in roots:
        root = Path(raw_root)
        full_root = root if root.is_absolute() else cwd / root
        if not full_root.exists():
            continue
        if full_root.is_file():
            if _is_test_filename(full_root.name):
                found.add(full_root.relative_to(cwd).as_posix())
            continue

        for dirpath, dirnames, filenames in os.walk(full_root):
            cur = Path(dirpath)
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                rel_d = (cur / d).relative_to(cwd).as_posix()
                if not _should_skip_dir(d, rel_d):
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fn in sorted(filenames):
                if _is_test_filename(fn):
                    rel_f = (cur / fn).relative_to(cwd).as_posix()
                    found.add(rel_f)

    return sorted(found)


def _node_references_mark(node: ast.AST, mark_name: str) -> bool:
    """Return True if an AST expression references a ``<mark_name>`` pytest mark."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == mark_name:
            return True
    return False


def _node_references_slow(node: ast.AST) -> bool:
    """Return True if an AST expression references a ``slow`` pytest mark."""
    return _node_references_mark(node, "slow")


def discover_perf_test_files(
    roots: Sequence[Path | str] = DEFAULT_ROOTS,
    *,
    base_dir: Path | None = None,
) -> list[str]:
    """Return sorted test files under *roots* that reference a ``perf`` pytest mark."""
    cwd = (base_dir or Path.cwd()).resolve()
    matched: list[str] = []
    for rel_path in discover_test_files(roots, base_dir=cwd):
        full_path = cwd / rel_path
        try:
            raw = full_path.read_bytes()
        except OSError:
            continue
        if b"perf" not in raw:
            continue
        try:
            tree = ast.parse(raw.decode("utf-8", errors="ignore"), filename=rel_path)
        except SyntaxError:
            # Fail open so pytest reports syntax errors instead of silently skipping.
            matched.append(rel_path)
            continue
        if _node_references_mark(tree, "perf"):
            matched.append(rel_path)
    return matched


def _has_slow_decorator(decorators: Sequence[ast.expr]) -> bool:
    return any(_node_references_slow(dec) for dec in decorators)


def _parametrize_multiplier(decorators: Sequence[ast.expr]) -> int:
    """Estimate static parametrize fan-out from literal list/tuple argvalues."""
    mult = 1
    for dec in decorators:
        if not isinstance(dec, ast.Call):
            continue
        func = dec.func
        is_param = (isinstance(func, ast.Attribute) and func.attr == "parametrize") or (
            isinstance(func, ast.Name) and func.id == "parametrize"
        )
        if not is_param:
            continue
        argvalues: ast.expr | None = None
        if len(dec.args) >= 2:
            argvalues = dec.args[1]
        else:
            for kw in dec.keywords:
                if kw.arg == "argvalues":
                    argvalues = kw.value
                    break
        if isinstance(argvalues, (ast.List, ast.Tuple)) and argvalues.elts:
            mult *= min(len(argvalues.elts), MAX_PARAMETRIZE_MULT)
    return min(mult, MAX_PARAMETRIZE_MULT)


def _has_module_slow_mark(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if "pytestmark" in targets and _node_references_slow(stmt.value):
                return True
        elif isinstance(stmt, ast.AnnAssign):
            if (
                isinstance(stmt.target, ast.Name)
                and stmt.target.id == "pytestmark"
                and stmt.value is not None
                and _node_references_slow(stmt.value)
            ):
                return True
    return False


def analyze_file(rel_path: str, *, base_dir: Path | None = None) -> FileWeight:
    """Estimate fast/slow test counts and byte size for *rel_path*."""
    full_path = (base_dir or Path.cwd()) / rel_path
    try:
        raw = full_path.read_bytes()
    except OSError:
        return FileWeight(
            path=rel_path,
            fast_cases=0,
            slow_cases=0,
            size_bytes=0,
            module_slow=False,
        )

    size_bytes = len(raw)
    try:
        tree = ast.parse(raw.decode("utf-8", errors="ignore"), filename=rel_path)
    except SyntaxError:
        return FileWeight(
            path=rel_path,
            fast_cases=0,
            slow_cases=0,
            size_bytes=size_bytes,
            module_slow=False,
        )

    module_slow = _has_module_slow_mark(tree)
    fast_cases = 0
    slow_cases = 0

    def _visit_body(
        stmts: Sequence[ast.stmt], *, inherited_slow: bool, class_mult: int = 1
    ) -> None:
        nonlocal fast_cases, slow_cases
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                if stmt.name.startswith("Test"):
                    cls_slow = inherited_slow or _has_slow_decorator(
                        stmt.decorator_list
                    )
                    cls_mult = min(
                        class_mult * _parametrize_multiplier(stmt.decorator_list),
                        MAX_PARAMETRIZE_MULT,
                    )
                    _visit_body(stmt.body, inherited_slow=cls_slow, class_mult=cls_mult)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt.name.startswith("test_"):
                    is_slow = inherited_slow or _has_slow_decorator(stmt.decorator_list)
                    mult = min(
                        class_mult * _parametrize_multiplier(stmt.decorator_list),
                        MAX_PARAMETRIZE_MULT,
                    )
                    if is_slow:
                        slow_cases += mult
                    else:
                        fast_cases += mult

    _visit_body(tree.body, inherited_slow=module_slow)
    return FileWeight(
        path=rel_path,
        fast_cases=fast_cases,
        slow_cases=slow_cases,
        size_bytes=size_bytes,
        module_slow=module_slow,
    )


def partition_files(
    weights: Sequence[FileWeight],
    total_shards: int,
    *,
    include_slow: bool = False,
    reserves: Mapping[int, float] | None = None,
) -> list[list[str]]:
    """Partition *weights* into *total_shards* balanced, disjoint lists of paths.

    ``reserves`` maps 1-indexed shard numbers to a non-negative fraction of total
    suite weight pre-loaded onto that shard (for example, to give shard 1 headroom
    when it also runs serial performance tests).
    """
    if total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")

    shards: list[list[str]] = [[] for _ in range(total_shards)]
    scored = [(fw.weight(include_slow=include_slow), fw.path) for fw in weights]
    total_weight = sum(w for w, _ in scored)

    loads: list[float] = [0.0] * total_shards
    if reserves:
        for shard_num, frac in reserves.items():
            if not 1 <= shard_num <= total_shards:
                raise ValueError(
                    f"reserve shard {shard_num} out of range 1..{total_shards}"
                )
            if frac < 0:
                raise ValueError(f"reserve fraction must be >= 0, got {frac}")
            loads[shard_num - 1] += total_weight * frac

    # Longest Processing Time first, deterministic tie-break on path.
    for w, path in sorted(scored, key=lambda item: (-item[0], item[1])):
        best = min(range(total_shards), key=lambda i: (loads[i], len(shards[i]), i))
        shards[best].append(path)
        loads[best] += w

    return [sorted(bucket) for bucket in shards]


def parse_reserves(raw_reserves: Sequence[str]) -> dict[int, float]:
    """Parse ``SHARD=FRACTION`` CLI arguments into a mapping."""
    reserves: dict[int, float] = {}
    for spec in raw_reserves:
        if "=" not in spec:
            raise ValueError(f"Invalid --reserve {spec!r}; expected SHARD=FRACTION")
        shard_str, frac_str = spec.split("=", 1)
        shard_num = int(shard_str)
        frac = float(frac_str)
        reserves[shard_num] = reserves.get(shard_num, 0.0) + frac
    return reserves


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically shard pytest test files across CI jobs."
    )
    parser.add_argument(
        "--shard",
        type=int,
        help="1-indexed shard number to output (required unless --summary).",
    )
    parser.add_argument(
        "--total",
        type=int,
        help="Total number of shards (required unless --perf-files).",
    )
    parser.add_argument(
        "--perf-files",
        action="store_true",
        help="Output only test files referencing a @pytest.mark.perf mark.",
    )
    parser.add_argument(
        "--slow",
        action="store_true",
        help="Include @pytest.mark.slow weights (for SLOW=true runs).",
    )
    parser.add_argument(
        "--reserve",
        action="append",
        default=[],
        metavar="SHARD=FRACTION",
        help="Pre-load SHARD with FRACTION of total weight for extra steps.",
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        default=list(DEFAULT_ROOTS),
        help="Root directories to scan (default: gptme tests scripts).",
    )
    parser.add_argument(
        "--format",
        choices=("lines", "space"),
        default="lines",
        help="Output separator for test paths (default: lines).",
    )
    parser.add_argument(
        "--only",
        metavar="FILE",
        help="Shard only the test paths listed in FILE, one per line "
        "(ci_affected_tests.py output for a PR).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print per-shard balance summary instead of a single shard's paths.",
    )
    args = parser.parse_args(argv)

    if args.perf_files:
        perf_files = discover_perf_test_files(args.roots)
        sep = "\n" if args.format == "lines" else " "
        if perf_files:
            sys.stdout.write(sep.join(perf_files) + "\n")
        return 0

    if args.total is None or args.total < 1:
        parser.error("--total must be >= 1")
    if not args.summary:
        if args.shard is None:
            parser.error("--shard is required unless --summary is set")
        if not 1 <= args.shard <= args.total:
            parser.error(f"--shard must be in 1..{args.total}, got {args.shard}")

    try:
        reserves = parse_reserves(args.reserve)
    except ValueError as exc:
        parser.error(str(exc))

    files = discover_test_files(args.roots)
    if args.only:
        wanted = set(Path(args.only).read_text(encoding="utf-8").split())
        files = [f for f in files if f in wanted]
    weights = [analyze_file(p) for p in files]
    weight_by_path = {fw.path: fw for fw in weights}

    try:
        shards = partition_files(
            weights,
            args.total,
            include_slow=args.slow,
            reserves=reserves,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.summary:
        for idx, bucket in enumerate(shards, start=1):
            w = sum(weight_by_path[p].weight(include_slow=args.slow) for p in bucket)
            fast = sum(weight_by_path[p].fast_cases for p in bucket)
            slow = sum(weight_by_path[p].slow_cases for p in bucket)
            print(
                f"shard {idx}/{args.total}: files={len(bucket):3d} "
                f"fast={fast:5d} slow={slow:3d} weight={w:8d}"
            )
        return 0

    selected = shards[args.shard - 1]
    sep = "\n" if args.format == "lines" else " "
    if selected:
        sys.stdout.write(sep.join(selected) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
