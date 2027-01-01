#!/usr/bin/env python3
"""Check that a PR's changed tests fail without its fix and pass with it.

CONTRIBUTING asks a bug fix for "a test that fails without your change". This
checks that claim so a reviewer does not have to (gptme/gptme#8162):

1. run the test files the PR adds or changes against the PR itself: they must pass;
2. put every other file the PR changed back to its version at BASE (files the
   PR adds are removed), keeping the PR's tests and everything under ``tests/``,
   and run the same test files again: they must fail;
3. put the PR's files back.

It reports one verdict, in the job summary on GitHub Actions:

==============  ====  ===================================================
verified        0     a changed test fails without the fix and passes with it
not_caught      1     they pass without the fix too, so they prove nothing
fix_broken      1     they fail with the fix
cannot_import   0     they don't even load without the fix (they import
                      something the PR adds), which proves no behaviour
no_tests        0     the PR changes no test file, or only tests
inconclusive    2     the runs gave no usable answer (timeout, nothing ran)
==============  ====  ===================================================

It works in place and puts the files back afterwards, also on Ctrl-C or
SIGTERM, so the checkout's environment keeps working. Run nothing else in the
checkout meanwhile. Timeouts and interruptions kill pytest's process group
before the files are put back, which needs POSIX: it refuses to run on Windows.
Submodules, links and file/directory replacements are left in place; passing
tests then report inconclusive. It reviews no code and judges nothing but the
claim.

Usage::

    python3 scripts/ci_test_fails_without_fix.py --base origin/master
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

VERIFIED = "verified"
NOT_CAUGHT = "not_caught"
FIX_BROKEN = "fix_broken"
CANNOT_IMPORT = "cannot_import"
NO_TESTS = "no_tests"
INCONCLUSIVE = "inconclusive"

EXIT_CODES = {
    VERIFIED: 0,
    CANNOT_IMPORT: 0,
    NO_TESTS: 0,
    NOT_CAUGHT: 1,
    FIX_BROKEN: 1,
    INCONCLUSIVE: 2,
}

HEADLINES = {
    VERIFIED: "Verified: changed tests fail without the fix and pass with it",
    NOT_CAUGHT: "Not verified: the changed tests pass without the fix too, so they prove nothing",
    FIX_BROKEN: "Not verified: the changed tests fail with the fix",
    CANNOT_IMPORT: "Not verified: without the fix the changed tests don't load, "
    "they import something the PR adds",
    NO_TESTS: "Nothing to check",
    INCONCLUSIVE: "Inconclusive: the test runs gave no usable answer",
}

#: Putting these back does not put the installed packages back.
_DEPENDENCY_FILES = {"pyproject.toml", "uv.lock"}
DEFAULT_MARKERS = "not eval and not perf"
#: pytest exit codes: 0 passed, 1 tests failed, 2 interrupted (collection
#: error), 3 internal error, 4 usage error, 5 no tests collected.
_PYTEST_PASSED, _PYTEST_FAILED, _PYTEST_NOTHING = 0, 1, 5
_SIGNALS = (signal.SIGINT, signal.SIGTERM) + (
    (signal.SIGHUP,) if sys.platform != "win32" else ()
)
_TEST_DEF_RE = re.compile(r"^([+-])\s*(?:async\s+)?def\s+(test_\w+)", re.MULTILINE)


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True
    ).stdout


def is_test_path(path: str) -> bool:
    """Tests and their fixtures: everything in a ``tests`` directory.

    Membership of a directory named literally ``tests``, at any depth, is the
    whole rule (``tests/data/case.json``, ``gptme/tools/tests/helpers.py``). Any
    other path is the fix and is reverted; a helper named like a test, or a
    ``conftest.py`` outside such a directory, is reverted with it.
    """
    return "tests" in PurePosixPath(path).parts[:-1]


def is_test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return is_test_path(path) and name.startswith("test_") and name.endswith(".py")


def changed_paths(root: Path, base: str, head: str) -> dict[str, str]:
    """``{path: status}`` for the change from the merge base of BASE to HEAD."""
    out = _git(
        root, "diff", "--name-status", "--no-renames", "-z", f"{base}...{head}"
    ).decode()
    parts = out.split("\0")
    return {parts[i + 1]: parts[i][0] for i in range(0, len(parts) - 1, 2)}


def new_test_names(
    root: Path, base: str, head: str, files: list[str]
) -> set[tuple[str, str]]:
    """``(module, name)`` of each test function the PR adds.

    A ``def`` line that is also removed was only edited (a new fixture, say).
    """
    names = set()
    for file in files:
        diff = _git(root, "diff", "-U0", f"{base}...{head}", "--", file)
        module = file.removesuffix(".py").replace("/", ".")
        defs = set(_TEST_DEF_RE.findall(diff.decode(errors="replace")))
        names |= {
            (module, n) for sign, n in defs if sign == "+" and ("-", n) not in defs
        }
    return names


@dataclass
class Run:
    exit_code: int | None  # None: timed out
    seconds: float
    failed: list[str] = field(default_factory=list)
    collection_errors: list[str] = field(default_factory=list)
    passed: list[str] = field(default_factory=list)
    tail: str = ""

    @property
    def ran_tests(self) -> bool:
        return bool(self.passed or self.failed)


def parse_junit(path: Path) -> tuple[list[str], list[str], list[str]]:
    """(passed test ids, failed test ids, files that failed to load) from a JUnit XML."""
    try:
        tree = ET.parse(path)
    except (ET.ParseError, OSError):
        return [], [], []
    passed, failed, collection = [], [], []
    for case in tree.iter("testcase"):
        classname, name = case.get("classname", ""), case.get("name", "")
        bad = case.find("failure")
        if bad is None:
            bad = case.find("error")
        if bad is None:
            if case.find("skipped") is None:
                passed.append(f"{classname}::{name}")
            continue
        # pytest's own words, on an <error>; a test's assertion is a <failure>.
        unloaded = bad.tag == "error" and bad.get("message") == "collection failure"
        if unloaded or not classname:
            collection.append(name or classname)
        else:
            failed.append(f"{classname}::{name}")
    return passed, failed, collection


def run_pytest(root: Path, files: list[str], extra: list[str], timeout: float) -> Run:
    with tempfile.TemporaryDirectory(prefix="fails-without-fix-") as tmp:
        junit = Path(tmp) / "junit.xml"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            *files,
            "-p",
            "no:cacheprovider",
            # Names each test before it runs: after a timeout, the last line is
            # the test that hung.
            "-v",
            "-rfE",
            # One file that doesn't load must not keep the others from running.
            "--continue-on-collection-errors",
            f"--junitxml={junit}",
            *extra,
        ]
        env = dict(os.environ)
        # The checkout's own files win over an installed copy.
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(root), env.get("PYTHONPATH", "")) if p
        )
        # Fresh bytecode. A file written in the same second as its cached .pyc,
        # with the same size (a one-character fix), would otherwise pass Python's
        # mtime check and run the other version; and no bytecode of the reverted
        # files outlives the run.
        env["PYTHONPYCACHEPREFIX"] = str(Path(tmp) / "pycache")
        start = time.monotonic()
        try:
            with subprocess.Popen(
                cmd,
                cwd=root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            ) as proc:
                try:
                    stdout, stderr = proc.communicate(timeout=timeout)
                except BaseException:
                    # Stop tests' children too, before Reverted restores source
                    # they may still be using.
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    raise
        except subprocess.TimeoutExpired as e:
            # Bytes despite text=True.
            raw = e.stdout or b""
            out = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
            return Run(None, time.monotonic() - start, tail=_tail(out))
        seconds = time.monotonic() - start
        passed, failed, collection = parse_junit(junit)
        return Run(
            proc.returncode,
            seconds,
            failed=failed,
            collection_errors=collection,
            passed=passed,
            tail=_tail(stdout + stderr),
        )


def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.rstrip().splitlines()[-lines:])


@contextmanager
def interruptible() -> Iterator[None]:
    """Turn the first signal into a KeyboardInterrupt, and ignore later ones.

    Covers both runs, so pytest's process group never outlives this script. A
    second signal (GitHub sends SIGINT, then SIGTERM) must not stop the cleanup
    that the first one started.
    """

    def interrupt(signum: int, frame: object) -> None:
        for sig in _SIGNALS:
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt(f"signal {signum}")

    old = {sig: signal.signal(sig, interrupt) for sig in _SIGNALS}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


class Reverted:
    """Put *paths* back to BASE for the duration of a ``with`` block."""

    def __init__(self, root: Path, base: str, paths: list[str]):
        self.root, self.base, self.paths = root, base, paths
        self.saved: dict[str, tuple[bytes, os.stat_result] | None] = {}
        self.created_dirs: list[Path] = []
        self.left: list[str] = []  # unsupported paths, still as in the PR

    def __enter__(self) -> Reverted:
        try:
            for rel in self.paths:
                self._revert(rel)
        except BaseException:
            self._restore()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self._restore()

    def _revert(self, rel: str) -> None:
        path = self.root / rel
        if path.is_dir() or path.is_symlink():
            self.left.append(rel)
            return
        entry = _git(self.root, "ls-tree", "-z", self.base, "--", rel)
        mode = entry.split(b" ", 1)[0] if entry else b""
        # Don't write a tree listing or link target as regular-file content, or
        # traverse a parent that the PR replaced with a file or symlink.
        if mode in {b"040000", b"120000", b"160000"} or any(
            (self.root / p).is_file() or (self.root / p).is_symlink()
            for p in Path(rel).parents
            if p != Path(".")
        ):
            self.left.append(rel)
            return
        if path.is_file():
            self.saved[rel] = (path.read_bytes(), path.stat())
        else:
            self.saved[rel] = None
        try:
            content = _git(self.root, "show", f"{self.base}:{rel}")
        except subprocess.CalledProcessError:
            path.unlink(missing_ok=True)  # the PR adds it
            return
        missing = [p for p in [path.parent, *path.parent.parents] if not p.exists()]
        path.parent.mkdir(parents=True, exist_ok=True)
        self.created_dirs.extend(missing)
        path.write_bytes(content)
        os.chmod(path, 0o755 if mode == b"100755" else 0o644)

    def _restore(self) -> None:
        # A signal that arrives now waits until every file is back. (A signal mask
        # would not do: it covers one thread, and Python runs the handler anyway.)
        arrived: list[int] = []
        old = {s: signal.signal(s, lambda n, _: arrived.append(n)) for s in _SIGNALS}
        try:
            self._put_back()
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
        if arrived:
            raise KeyboardInterrupt(f"signal {arrived[0]}")

    def _put_back(self) -> None:
        for rel, saved in self.saved.items():
            path = self.root / rel
            # Whatever is there goes first: a test can leave a directory, or a link
            # that writing would follow, where the file was taken out.
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
            if saved is None:
                continue
            content, st = saved
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            # Same mode and mtime as before, so cached bytecode stays valid.
            os.chmod(path, st.st_mode)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
        for d in sorted(set(self.created_dirs), key=lambda p: -len(p.parts)):
            try:
                d.rmdir()
            except OSError:
                pass
        self.saved.clear()


@dataclass
class Result:
    verdict: str
    tests: list[str]
    reverted: list[str]
    base_sha: str = ""
    head: Run | None = None
    without_fix: Run | None = None
    new_tests: set[tuple[str, str]] = field(default_factory=set)
    #: Tests that pass with the fix and fail without it.
    caught: list[str] = field(default_factory=list)
    note: str = ""


def check(
    root: Path,
    base: str,
    *,
    pytest_args: list[str] | None = None,
    timeout: float = 1200,
) -> Result:
    head = "HEAD"  # the checked-out tree is what runs
    extra = pytest_args if pytest_args is not None else ["-m", DEFAULT_MARKERS]
    merge_base = _git(root, "merge-base", base, head).decode().strip()
    changes = changed_paths(root, merge_base, head)
    tests = sorted(
        p
        for p, status in changes.items()
        if status != "D" and is_test_file(p) and (root / p).is_file()
    )
    reverted = sorted(p for p in changes if not is_test_path(p))
    result = Result(NO_TESTS, tests, reverted, base_sha=merge_base[:12])
    if not tests:
        result.note = "The PR adds or changes no test file."
        return result
    if not reverted:
        result.note = "The PR changes only tests, so there is no fix to take out."
        return result
    result.new_tests = new_test_names(root, merge_base, head, tests)
    with interruptible():
        _compare(root, merge_base, result, extra, timeout)
    return result


def _compare(
    root: Path, base: str, result: Result, extra: list[str], timeout: float
) -> None:
    """Run the tests with and without the fix, and set the verdict."""
    tests = result.tests
    result.head = run_pytest(root, tests, extra, timeout)
    if result.head.exit_code == _PYTEST_NOTHING or (
        result.head.exit_code == _PYTEST_PASSED and not result.head.ran_tests
    ):
        result.verdict = INCONCLUSIVE
        result.note = "The changed test files ran no test (all skipped or deselected)."
        return
    if result.head.exit_code != _PYTEST_PASSED:
        if result.head.exit_code is None:
            result.verdict = INCONCLUSIVE
            result.note = f"The run with the fix timed out after {timeout:.0f}s."
        elif result.head.failed:
            result.verdict = FIX_BROKEN
        elif result.head.collection_errors:
            result.verdict = FIX_BROKEN
            result.note = "A changed test file doesn't load, so its tests never ran."
        else:
            result.verdict = INCONCLUSIVE
            result.note = f"pytest exited {result.head.exit_code} with the fix."
        return

    with Reverted(root, base, result.reverted) as tree:
        run = run_pytest(root, tests, extra, timeout)
    result.without_fix = run
    passed = set(result.head.passed)
    result.caught = [t for t in run.failed if t in passed]
    if run.exit_code is None:
        result.verdict = INCONCLUSIVE
        result.note = f"The run without the fix timed out after {timeout:.0f}s."
    elif tree.left:
        # A tree that is neither the PR's nor the base proves nothing either way:
        # a link the PR changed may now point at a file that is gone.
        result.verdict = INCONCLUSIVE
        result.note = "These paths could not be taken out: " + ", ".join(
            f"`{p}`" for p in tree.left
        )
    elif result.caught:
        result.verdict = VERIFIED
    elif run.failed:
        result.verdict = INCONCLUSIVE
        result.note = (
            "No test that fails without the fix passed with it (skipped there, or "
            "under another name): " + ", ".join(f"`{t}`" for t in run.failed[:5])
        )
    elif run.collection_errors:
        result.verdict = CANNOT_IMPORT
        result.note = (
            "A test that imports a new name at the top of the file cannot fail "
            "for the bug itself. Import it inside the test to let it fail there."
        )
    elif run.exit_code == _PYTEST_PASSED and not run.ran_tests:
        result.verdict = INCONCLUSIVE
        result.note = "Without the fix, every changed test was skipped."
    elif run.exit_code == _PYTEST_PASSED and _DEPENDENCY_FILES & set(result.reverted):
        result.verdict = INCONCLUSIVE
        result.note = (
            "The tests pass, but the PR changes dependencies and the installed "
            "packages were not taken out."
        )
    elif run.exit_code == _PYTEST_PASSED:
        result.verdict = NOT_CAUGHT
    else:
        result.verdict = INCONCLUSIVE
        result.note = f"pytest exited {run.exit_code} without the fix."


def _describe(run: Run | None) -> str:
    if run is None:
        return "not run"
    if run.exit_code is None:
        return f"timed out after {run.seconds:.0f}s"
    parts = [f"exit {run.exit_code} in {run.seconds:.1f}s", f"{len(run.passed)} passed"]
    if run.failed:
        parts.append(f"{len(run.failed)} failed")
    if run.collection_errors:
        parts.append(f"{len(run.collection_errors)} failed to load")
    return ", ".join(parts)


def _is_new(test_id: str, new_tests: set[tuple[str, str]]) -> bool:
    """Whether the PR adds this test; its id is ``module[.Class]::name[params]``."""
    classname, _, name = test_id.partition("::")
    name = name.split("[", 1)[0]
    return any(
        name == new and f"{classname}.".startswith(f"{module}.")
        for module, new in new_tests
    )


def render(result: Result, max_list: int = 15) -> str:
    lines = [f"### {HEADLINES[result.verdict]}", ""]
    if result.note:
        lines += [result.note, ""]
    if result.head is not None:
        lines += [
            "| Check | Result |",
            "| --- | --- |",
            f"| With the fix | {_describe(result.head)} |",
            f"| Without the fix (source at {result.base_sha}) | {_describe(result.without_fix)} |",
            f"| Tests run | {', '.join(f'`{t}`' for t in result.tests)} |",
            f"| Taken out | {len(result.reverted)} changed file(s) outside `tests/` |",
            "",
        ]
    run = result.without_fix
    if result.caught:
        lines += ["Failing without the fix, passing with it:", ""]
        for test_id in result.caught[:max_list]:
            new = " (added by this PR)" if _is_new(test_id, result.new_tests) else ""
            lines.append(f"- `{test_id}`{new}")
        if len(result.caught) > max_list:
            lines.append(f"- ... and {len(result.caught) - max_list} more")
        lines.append("")
        if result.new_tests and not any(
            _is_new(t, result.new_tests) for t in result.caught
        ):
            lines += [
                "None of the tests this PR adds is among them: check that the new "
                "test is the one that catches the bug.",
                "",
            ]
    shown = run if run is not None and result.verdict != FIX_BROKEN else result.head
    if shown is not None and shown.tail and result.verdict != VERIFIED:
        label = "without" if shown is run else "with"
        lines += [
            f"<details><summary>pytest output {label} the fix (tail)</summary>",
            "",
            "```",
            shown.tail,
            "```",
            "",
            "</details>",
            "",
        ]
    lines.append(
        "<sub>Informational, it does not block the PR. "
        "`scripts/ci_test_fails_without_fix.py`</sub>"
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="origin/master", help="base ref")
    parser.add_argument("--timeout", type=float, default=1200, help="per run")
    parser.add_argument(
        "pytest_args",
        nargs="*",
        help=f"after --: pytest arguments (default: -m '{DEFAULT_MARKERS}')",
    )
    args = parser.parse_args(argv)
    if sys.platform == "win32":
        parser.error("needs POSIX process groups and signals; run it on Linux or macOS")
    root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip())
    try:
        result = check(
            root, args.base, pytest_args=args.pytest_args or None, timeout=args.timeout
        )
    except KeyboardInterrupt:
        print("Interrupted; the PR's files are back in place.", file=sys.stderr)
        return 130
    report = render(result)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    return EXIT_CODES[result.verdict]


if __name__ == "__main__":
    sys.exit(main())
