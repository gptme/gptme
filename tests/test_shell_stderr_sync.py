"""Tests for in-band stderr completion synchronization in ShellSession."""

import sys
from pathlib import Path

import pytest

from gptme.tools.shell import ShellSession, _split_stderr_marker

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash transport")


def test_split_stderr_marker_basic():
    marker = "StderrEnd:END_OF_STDERR_12345\n"
    assert _split_stderr_marker("hello\n" + marker, marker) == ("hello\n", "", True)
    assert _split_stderr_marker("no-nl" + marker, marker) == ("no-nl", "", True)
    assert _split_stderr_marker(marker, marker) == ("", "", True)
    assert _split_stderr_marker("plain stderr\n", marker) == (
        "plain stderr\n",
        "",
        False,
    )


def test_split_stderr_marker_every_chunk_boundary():
    """Marker split at any character offset across chunks must still match cleanly."""
    marker = "StderrEnd:END_OF_STDERR_98765\n"
    prefix = "before S Stderr text"
    full = prefix + marker
    for cut in range(len(prefix), len(full)):
        chunk1 = full[:cut]
        chunk2 = full[cut:]
        e1, pending, matched1 = _split_stderr_marker(chunk1, marker)
        assert not matched1
        e2, pending2, matched2 = _split_stderr_marker(pending + chunk2, marker)
        assert matched2
        assert pending2 == ""
        assert e1 + e2 == prefix


def test_split_stderr_marker_false_prefix_and_repeated_lead_char():
    marker = "StderrEnd:END_OF_STDERR_1\n"
    # False prefix at end of chunk 1, followed by ordinary text in chunk 2
    e1, pending, m1 = _split_stderr_marker("abcStderr", marker)
    assert (e1, pending, m1) == ("abc", "Stderr", False)
    e2, pending2, m2 = _split_stderr_marker(pending + " output\n", marker)
    assert (e2, pending2, m2) == ("Stderr output\n", "", False)

    # Repeated leading 'S' right before a real partial marker
    e1, pending, m1 = _split_stderr_marker("fooSStderrEnd:", marker)
    assert (e1, pending, m1) == ("fooS", "StderrEnd:", False)
    e2, pending2, m2 = _split_stderr_marker(pending + "END_OF_STDERR_1\n", marker)
    assert (e2, pending2, m2) == ("", "", True)


def test_stderr_sync_preserves_output_and_large_multichunk_stderr():
    """Stderr across multiple 64 KiB read chunks (without trailing newline) stays intact."""
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            "printf 'out-no-nl'; printf 'err-no-nl' >&2", output=False
        )
        assert (rc, out, err) == (0, "out-no-nl", "err-no-nl")

        # >128 KiB on stderr without trailing newline exercises multi-chunk reads
        rc, out, err = shell.run(
            "python3 -c 'import sys; sys.stderr.write(\"E\" * 150000)'", output=False
        )
        assert rc == 0
        assert out == ""
        assert len(err) == 150000
        assert err == "E" * 150000
        assert "StderrEnd" not in err
        assert "END_OF_STDERR" not in err
    finally:
        shell.close()


def test_stderr_sync_fallback_on_redirected_fd2(tmp_path: Path):
    """Redirecting persistent shell fd 2 must not leak markers into files or stdout."""
    err_file = tmp_path / "redirected_err.log"

    # Case 1: exec 3>&2 2>/tmp/file (keeps pipe open on fd 3 so shell doesn't
    # treat pipe EOF as a closed output pipe) — marker must NOT be written to err_file.
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            f"exec 3>&2 2>{err_file}; echo ok; echo to-file >&2", output=False
        )
        assert rc == 0
        assert out == "ok"
        assert err == ""
        file_text = err_file.read_text(encoding="utf-8")
        assert file_text == "to-file\n"
        assert "StderrEnd" not in file_text
    finally:
        shell.close()

    # Case 2: exec 3>&2 2>&1 — marker must NOT leak into stdout
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            "exec 3>&2 2>&1; echo out-line; echo err-merged >&2", output=False
        )
        assert rc == 0
        assert out == "out-line\nerr-merged"
        assert err == ""
        assert "StderrEnd" not in out
    finally:
        shell.close()

    # Case 3: set -e with exec 3>&2 2>/dev/null — protocol must not abort under errexit
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            "set -e; exec 3>&2 2>/dev/null; echo survived", output=False
        )
        assert rc == 0
        assert out == "survived"
        assert err == ""
    finally:
        shell.close()


def test_stderr_sync_xtrace_does_not_leak_marker():
    """Under set -x, xtrace lines must not match the marker prematurely or leak it."""
    shell = ShellSession()
    try:
        rc, out, err = shell.run("set -x; echo traced; set +x", output=False)
        assert rc == 0
        assert out == "traced"
        assert "echo traced" in err
        assert "StderrEnd:END_OF_STDERR" not in err
    finally:
        shell.close()


def test_stderr_sync_marker_excluded_from_byte_cap(monkeypatch: pytest.MonkeyPatch):
    """The injected stderr sync marker must not push exact-cap stderr over max_output_bytes."""
    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "1000")
    shell = ShellSession()
    try:
        # Exactly 1000 bytes on stderr: must succeed (marker bytes excluded)
        rc, out, err = shell.run(
            "python3 -c 'import sys; sys.stderr.write(\"x\" * 1000)'", output=False
        )
        assert rc == 0
        assert out == ""
        assert err == "x" * 1000

        # 1001 bytes on stderr: must trip the byte cap (-125)
        rc2, out2, _err2 = shell.run(
            "python3 -c 'import sys; sys.stderr.write(\"y\" * 1001)'", output=False
        )
        assert rc2 == -125
        assert "output truncated" in out2
    finally:
        shell.close()


@pytest.mark.parametrize(
    "command",
    [
        "(sleep 0.05; echo late-error >&2) &",
        "serve() { (sleep 0.05; echo late-error >&2) & }; serve",
        "bash -c 'echo late-error >&2' 2> >(sleep 0.03; cat >&2)",
        "bash -c 'echo late-error >&2' 2> >(sleep 0.03; cat >&2) | cat",
    ],
)
def test_stderr_just_after_return_is_still_captured(command: str):
    """A server failing at startup or a stderr filter writes after the command returns."""
    shell = ShellSession()
    try:
        _rc, _out, err = shell.run(command, output=False)
        assert err == "late-error"
        # The next foreground command is back on the marker.
        assert shell.run("echo ok; echo e >&2", output=False) == (0, "ok", "e")
    finally:
        shell.close()


def test_drained_stderr_has_no_marker():
    """Closed stdout: the shell exits and the leftovers on stderr are drained."""
    shell = ShellSession()
    try:
        _rc, _out, err = shell.run("exec 1>&-; echo x >&2", output=False)
        assert "END_OF_STDERR" not in err
    finally:
        shell.close()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stderr marker is Linux-only"
)
def test_foreground_command_skips_the_timed_drain(monkeypatch: pytest.MonkeyPatch):
    """No 0.1s stderr polls once the marker has arrived."""
    import gptme.tools.shell as shell_module

    shell = ShellSession()
    timeouts: list[float | None] = []
    real = shell_module._wait_readable

    def spy(fds: list[int], timeout: float | None) -> list[int]:
        ready = real(fds, timeout)
        if fds == [shell.stderr_fd] and not ready:
            timeouts.append(timeout)
        return ready

    try:
        monkeypatch.setattr(shell_module, "_wait_readable", spy)
        assert shell.run("echo hi; echo e >&2", output=False) == (0, "hi", "e")
        assert timeouts.count(0.1) == 0
    finally:
        shell.close()


def test_marker_stays_out_of_a_persistent_stderr_filter(tmp_path: Path):
    """After `exec 2> >(filter)`, fd 2 is a pipe but not gptme's: no marker into it."""
    log = tmp_path / "filtered.log"
    shell = ShellSession()
    try:
        shell.run(f"exec 3>&2 2> >(cat >{log})", output=False)
        assert shell.run("echo ok; echo e >&2", output=False) == (0, "ok", "")
        shell.run("exec 2>&3 3>&-", output=False)
        assert shell.run("echo e2 >&2", output=False) == (0, "", "e2")
    finally:
        shell.close()
    assert "StderrEnd" not in log.read_text(encoding="utf-8")
    assert "END_OF_STDERR" not in log.read_text(encoding="utf-8")


def test_split_stderr_marker_keeps_bytes_after_the_marker():
    marker = "StderrEnd:END_OF_STDERR_7\n"
    assert _split_stderr_marker("a\n" + marker + "late\n", marker) == (
        "a\nlate\n",
        "",
        True,
    )


def test_user_printf_function_does_not_break_completion():
    shell = ShellSession()
    try:
        shell.run("printf() { echo hijack >&2; }", output=False)
        assert shell.run("echo ok; echo e >&2", output=False) == (0, "ok", "e")
    finally:
        shell.close()


def test_background_job_started_by_an_earlier_function_still_captured():
    """`$!` changes even when the `&` is not in this command's text."""
    shell = ShellSession()
    try:
        shell.run("serve() { (sleep 0.05; echo late-error >&2) & }", output=False)
        _rc, _out, err = shell.run("serve", output=False)
        assert err == "late-error"
    finally:
        shell.close()


@pytest.mark.parametrize(
    ("command", "lone"),
    [
        ("server &", True),
        ("(server &)", True),
        ("bash -c 'server &'", True),
        ("a && b", False),
        ("cmd 2>&1", False),
        ("cmd &>log", False),
        ("cmd |& cat", False),
        ("cmd <&3", False),
    ],
)
def test_lone_ampersand_detection(command: str, lone: bool):
    from gptme.tools.shell import _LONE_AMPERSAND_RE

    assert bool(_LONE_AMPERSAND_RE.search(command)) is lone
