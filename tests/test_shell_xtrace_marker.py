"""Regression tests for completion-marker parsing under ``set -x``/``set -v``.

With xtrace or verbose mode enabled, bash echoes gptme's injected completion
``printf 'ReturnCode:%s ... <delimiter>'`` command to stderr. The reader used
to treat that unexpanded source line as the completion marker, yielding
``returncode=None`` and mis-capturing the echoed text as stdout, which made
``_run_commands`` skip the rest of a block.
"""

import os

import pytest

from gptme.tools.shell import ShellSession


@pytest.mark.skipif(os.name == "nt", reason="POSIX bash xtrace semantics")
def test_xtrace_does_not_break_completion(tmp_path):
    shell = ShellSession(cwd=str(tmp_path))
    try:
        subdir = tmp_path / "subdir"
        marker = subdir / "step1.txt"
        ret, out, err = shell.run(
            "set -euxo pipefail\nmkdir subdir\ncd subdir\n"
            "echo STEP1 > step1.txt\necho STEP2",
            output=False,
            timeout=10.0,
        )
        assert ret == 0, (ret, out, err)
        assert out.strip() == "STEP2", (ret, out, err)
        assert marker.read_text().strip() == "STEP1"
        assert shell.get_cwd() == subdir, (ret, out, err)
    finally:
        shell.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX bash xtrace semantics")
def test_xtrace_reports_real_failure_code():
    shell = ShellSession()
    try:
        ret, out, err = shell.run(
            "set -x\necho hello\nfalse", output=False, timeout=10.0
        )
        assert ret == 1, (ret, out, err)
        assert out.strip() == "hello", (ret, out, err)
    finally:
        shell.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX bash verbose semantics")
def test_verbose_mode_does_not_break_completion():
    shell = ShellSession()
    try:
        ret, out, err = shell.run(
            "set -v\necho verbose-out\nset +v\necho after",
            output=False,
            timeout=10.0,
        )
        assert ret == 0, (ret, out, err)
        assert "verbose-out" in out, (ret, out, err)
        assert "after" in out, (ret, out, err)
    finally:
        shell.close()
