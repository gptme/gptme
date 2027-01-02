"""Pytest plugin to restrict directory collection to a listed set of test files.

Passing hundreds of explicit ``tests/test_*.py`` arguments on the pytest
command line triggers quadratic collection in pytest: for every explicit file
argument, pytest walks the containing directory and evaluates
``pytest_ignore_collect`` / ``pytest_collect_file`` for every sibling file.
Passing the root directories (``gptme tests scripts``) together with
``--shard-file`` avoids that quadratic rescan while collecting the exact same
set of test files and pruning unrelated directories immediately.

A listed file that the directory walk never reaches (it is outside the roots, or
its name does not match ``python_files``) is an error: a shard must not pass
without running it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest


@dataclass(frozen=True)
class _ShardFilterState:
    allowed_files: frozenset[Path]
    allowed_dirs: frozenset[Path]
    collected: set[Path] = field(default_factory=set)


_STATE_KEY = pytest.StashKey[_ShardFilterState | None]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--shard-file",
        action="store",
        default=None,
        help="Path to a newline-delimited list of test files to collect.",
    )


def _load_shard_state(shard_file: Path, root: Path) -> _ShardFilterState:
    if not shard_file.is_file():
        raise pytest.UsageError(f"--shard-file not found: {shard_file}")

    allowed_files: set[Path] = set()
    allowed_dirs: set[Path] = set()
    resolved_root = root.resolve()

    for raw_line in shard_file.read_text(encoding="utf-8").splitlines():
        entry = raw_line.strip()
        if not entry or entry.startswith("#"):
            continue
        candidate = Path(entry)
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (resolved_root / candidate).resolve()
        )
        if not resolved.is_file():
            raise pytest.UsageError(
                f"--shard-file entry does not exist or is not a file: {entry}"
            )
        allowed_files.add(resolved)
        cur = resolved.parent
        while True:
            if cur in allowed_dirs:
                break
            allowed_dirs.add(cur)
            if cur == resolved_root or cur.parent == cur:
                break
            cur = cur.parent

    if not allowed_files:
        raise pytest.UsageError(f"--shard-file contains no test files: {shard_file}")

    return _ShardFilterState(
        allowed_files=frozenset(allowed_files),
        allowed_dirs=frozenset(allowed_dirs),
    )


def pytest_configure(config: pytest.Config) -> None:
    raw_path = config.getoption("--shard-file")
    if not raw_path:
        config.stash[_STATE_KEY] = None
        return
    root = Path(config.rootpath)
    shard_path = Path(raw_path)
    if not shard_path.is_absolute():
        shard_path = (Path.cwd() / shard_path).resolve()
    config.stash[_STATE_KEY] = _load_shard_state(shard_path, root)


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    state = config.stash.get(_STATE_KEY, None)
    if state is None:
        return None
    if collection_path.name == "conftest.py":
        return None
    resolved = collection_path.resolve()
    if collection_path.is_dir():
        return resolved not in state.allowed_dirs
    return resolved not in state.allowed_files


def pytest_collectstart(collector: pytest.Collector) -> None:
    # Modules, not test items: a module may skip itself while it is imported.
    state = collector.config.stash.get(_STATE_KEY, None)
    if state is not None and isinstance(collector, pytest.Module):
        state.collected.add(collector.path.resolve())


def pytest_collection_modifyitems(config: pytest.Config) -> None:
    state = config.stash.get(_STATE_KEY, None)
    if state is None:
        return
    missing = sorted(map(str, state.allowed_files - state.collected))
    if missing:
        raise pytest.UsageError(
            f"--shard-file entries were not collected: {', '.join(missing)}"
        )
