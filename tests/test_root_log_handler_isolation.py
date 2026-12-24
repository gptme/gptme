"""Regression test: root-logger handlers installed by one test must not leak.

``init_logging`` (run by every ``gptme.cli.main`` invocation) replaces the root
handlers with a Rich handler. In interactive mode it writes to the shared Rich
console, which resolves ``sys.stdout`` at emit time, so a leaked handler sends
later warnings into another test's ``CliRunner`` stdout. The autouse
``restore_root_log_handlers`` fixture in ``conftest.py`` undoes that.

Like ``test_session_allowlist_isolation.py``, this drives the fixture's own
generator in one process: CI's ``--dist load`` can put two sibling tests on
different xdist workers, which would make a two-test check pass vacuously.
"""

import contextlib
import inspect
import logging

import pytest
from conftest import restore_root_log_handlers

from gptme.init import init_logging


def test_restore_fixture_is_autouse(request: pytest.FixtureRequest) -> None:
    assert "restore_root_log_handlers" in request.fixturenames


def test_restore_fixture_removes_leaked_init_logging_handler() -> None:
    root = logging.getLogger()
    pre_existing = logging.NullHandler()
    root.addHandler(pre_existing)
    original_level = root.level
    root.setLevel(logging.WARNING)
    try:
        gen = inspect.unwrap(restore_root_log_handlers)()
        next(gen)

        # What a CLI test does: basicConfig(force=True) drops pre_existing and
        # installs a stdout-bound Rich handler.
        init_logging(False, stderr=False)
        leaked = [h for h in root.handlers if h is not pre_existing]
        assert leaked
        assert pre_existing not in root.handlers
        assert root.level == logging.INFO

        with contextlib.suppress(StopIteration):
            next(gen)

        assert not any(h in root.handlers for h in leaked)
        assert pre_existing in root.handlers
        assert root.level == logging.WARNING
    finally:
        root.removeHandler(pre_existing)
        root.setLevel(original_level)
