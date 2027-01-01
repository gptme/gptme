"""Document and exercise the foreground/explicit-background state boundary."""

import os
import shlex
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from gptme.tools.shell import (
    ShellSession,
    _shell_var,
    _workspace_cwd,
    execute_shell,
    instructions,
    tool,
)
from gptme.tools.shell_background import (
    list_background_jobs,
    reset_background_jobs,
    start_background_job,
)

pytestmark = pytest.mark.skipif(
    os.name == "nt" or sys.platform == "darwin",
    reason="Platform uses the documented collection fallback",
)


def test_shell_guidance_says_what_a_background_job_starts_with() -> None:
    assert "the foreground's cwd and variables" in instructions
    assert "automatic promotion" in instructions
    assert "Bash `&`" in instructions
    background = next(p for p in tool.parameters if p.name == "background")
    assert background.description is not None
    assert "foreground shell's cwd and variables" in background.description


@pytest.mark.slow
@pytest.mark.parametrize("workspace", [True, False], ids=["workspace", "cli"])
def test_foreground_and_background_state_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workspace: bool
) -> None:
    parent = tmp_path / "parent"
    foreground = tmp_path / "foreground"
    checkout = tmp_path / "intended checkout"
    for directory in (parent, foreground, checkout):
        directory.mkdir()
    (checkout / "checkout-marker").write_text("intended-checkout", encoding="utf-8")
    monkeypatch.chdir(parent)
    monkeypatch.setenv("GPTME_TEST_PARENT_STATE", "parent-value")
    monkeypatch.delenv("GPTME_TEST_FOREGROUND_STATE", raising=False)
    monkeypatch.delenv("GPTME_TEST_LOCAL_STATE", raising=False)
    monkeypatch.delenv("GPTME_TEST_JOB_STATE", raising=False)
    # Construct in the caller's real context, then exercise the captured flag
    # without that context, as happens on a foreground-promotion worker thread.
    token = _workspace_cwd.set(str(parent) if workspace else None)
    try:
        shell = ShellSession(cwd=str(parent))
    finally:
        _workspace_cwd.reset(token)
    worker_token = _workspace_cwd.set(None)
    reset_background_jobs()
    try:
        assert (
            shell.run(
                f"cd {shlex.quote(str(foreground))}; "
                "export GPTME_TEST_FOREGROUND_STATE=foreground-value; "
                "GPTME_TEST_LOCAL_STATE=local-value",
                output=False,
            )[0]
            == 0
        )
        rc, out, err = shell.run(
            'printf "%s|%s|%s|%s" "$PWD" "$GPTME_TEST_PARENT_STATE" '
            '"$GPTME_TEST_FOREGROUND_STATE" "$GPTME_TEST_LOCAL_STATE"',
            output=False,
        )
        assert (rc, out, err) == (
            0,
            f"{foreground}|parent-value|foreground-value|local-value",
            "",
        )
        expected_job_cwd = parent if workspace else foreground
        assert Path.cwd() == expected_job_cwd
        job = start_background_job(
            'printf "%s|%s|%s|%s" "$PWD" "$GPTME_TEST_PARENT_STATE" '
            '"${GPTME_TEST_FOREGROUND_STATE-unset}" "${GPTME_TEST_LOCAL_STATE-unset}"',
            shell_state=shell.variables(),
        )
        assert job.process.wait(timeout=5) == 0
        assert job._reader_thread is not None
        job._reader_thread.join(timeout=5)
        assert job.get_output() == (
            f"{foreground}|parent-value|foreground-value|local-value",
            "",
        )
        # A job can go elsewhere; nothing of that reaches the foreground.
        job = start_background_job(
            f"cd {shlex.quote(str(checkout))} && "
            "test -f checkout-marker && "
            "export GPTME_TEST_JOB_STATE=job-value && "
            'printf "%s|%s|" "$PWD" "$GPTME_TEST_JOB_STATE" && cat checkout-marker',
            shell_state=shell.variables(),
        )
        assert job.process.wait(timeout=5) == 0
        assert job._reader_thread is not None
        job._reader_thread.join(timeout=5)
        assert job.get_output() == (f"{checkout}|job-value|intended-checkout", "")
        assert "GPTME_TEST_JOB_STATE" not in os.environ
        assert shell.run(
            'printf "%s|%s" "$PWD" "${GPTME_TEST_JOB_STATE-unset}"', output=False
        ) == (0, f"{foreground}|unset", "")
    finally:
        reset_background_jobs()
        shell.close()
        _workspace_cwd.reset(worker_token)


def _run_in_background(command: str) -> tuple[str, str]:
    """Start ``command`` the way a model does and return the job's output."""
    messages = list(
        execute_shell(None, None, {"command": command, "background": "true"})
    )
    assert "Started background shell job" in messages[0].content, messages
    job = list_background_jobs()[-1]
    job.process.wait(timeout=10)
    assert job._reader_thread is not None
    job._reader_thread.join(timeout=5)
    return job.get_output()


@pytest.fixture
def foreground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ShellSession]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_TEST_GONE", "inherited")
    reset_background_jobs()
    shell = ShellSession()
    token = _shell_var.set(shell)
    try:
        yield shell
    finally:
        reset_background_jobs()
        shell.close()
        _shell_var.reset(token)


def test_background_call_sees_what_the_foreground_set(
    foreground: ShellSession, tmp_path: Path
) -> None:
    (tmp_path / "check out").mkdir()
    foreground.run(
        "cd 'check out'; ROOT=$PWD; export EXPORTED=$'two\\nlines \"$x\"'; "
        "LIST=(one 'two three'); unset GPTME_TEST_GONE; SECONDS=500",
        output=False,
    )
    out, err = _run_in_background(
        'printf "%s|" "$ROOT" "$PWD" "$EXPORTED" "${LIST[1]}" '
        '"${GPTME_TEST_GONE-unset}" "$((SECONDS < 60))"; '
        'env | grep -c "^EXPORTED="; env | grep -ci "__gptme" || :'
    )
    here = tmp_path / "check out"
    assert (out, err) == (
        f'{here}|{here}|two\nlines "$x"|two three|unset|1|1\n0\n',
        "",
    )


def test_unset_nonexported_defaults_stay_unset(foreground: ShellSession) -> None:
    foreground.run("unset IFS OPTERR PS4", output=False)
    command = 'printf "%s|%s|%s" "${IFS+set}" "${OPTERR+set}" "${PS4+set}"'
    assert foreground.run(command, output=False) == (0, "||", "")
    assert _run_in_background(command) == ("||", "")


def test_a_foreground_ifs_does_not_split_the_cleanup(
    foreground: ShellSession,
) -> None:
    """Split at `_`, the helper's own name becomes names of the user's variables."""
    foreground.run("state=mine; seed=mine; gptme=mine; IFS=_", output=False)
    assert _run_in_background(
        'printf "%s|" "${state-unset}" "${seed-unset}" "${gptme-unset}" "$IFS" '
        '"${!__gptme_@}"'
    ) == ("mine|mine|mine|_|", "")


def test_a_job_does_not_repeat_the_random_numbers_of_the_foreground(
    foreground: ShellSession,
) -> None:
    # Bash lists RANDOM among the variables once something has used it.
    foreground.run(": $RANDOM", output=False)
    state = foreground.variables()
    assert state is not None
    assert b" RANDOM=" not in state
    outputs = []
    for _ in range(2):
        job = start_background_job("echo $RANDOM $RANDOM $RANDOM", shell_state=state)
        job.process.wait(timeout=10)
        assert job._reader_thread is not None
        job._reader_thread.join(timeout=5)
        outputs.append(job.get_output()[0])
    assert len(outputs[0].split()) == 3
    assert outputs[0] != outputs[1]


def test_starting_a_job_leaves_the_foreground_as_it_was(
    foreground: ShellSession,
) -> None:
    foreground.run("X=1; : last-argument", output=False)
    _run_in_background("X=2; cd /; export NEW=1")
    assert foreground.run('echo "$_|$X|${NEW-unset}"', output=False)[1] == (
        "last-argument|1|unset"
    )


def test_a_job_has_no_trace_of_how_it_got_the_variables(
    foreground: ShellSession,
) -> None:
    """The transport adds no environment values, even with long user values."""
    foreground.run(
        "printf -v BIG '%200000s' x; "
        "printf -v GPTME_TEST_LONG_ENV '%5000s' x; export GPTME_TEST_LONG_ENV",
        output=False,
    )
    out, err = _run_in_background(
        'echo "${#BIG}" "${#GPTME_TEST_LONG_ENV}"; cat; '
        "env | awk -F= '$1 == \"BIG\" || tolower($1) ~ /^__gptme_/' | wc -l"
    )
    assert (out.split(), err) == (["200000", "5000", "0"], "")


@pytest.mark.skipif(os.name == "nt", reason="Windows variables are text")
def test_variables_keep_bytes_that_are_not_utf8(foreground: ShellSession) -> None:
    foreground.run("RAW=$'caf\\xe9'", output=False)
    out, _ = _run_in_background('printf %s "$RAW" | od -An -tx1')
    assert out.split() == ["63", "61", "66", "e9"]


def test_variables_do_not_reach_the_log(
    foreground: ShellSession, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("DEBUG"):
        state = foreground.variables()
    assert state is not None
    # No payload crosses the command output reader, even in hex.
    assert "Last stdout before delimiter: " not in caplog.text


def test_a_foreground_path_without_any_tools(foreground: ShellSession) -> None:
    foreground.run("X=1; export PATH=/nonexistent", output=False)
    assert _run_in_background('builtin printf "%s|" "$X" "$PATH"') == (
        "1|/nonexistent|",
        "",
    )


@pytest.mark.parametrize("noise", ["log line\n", "00", "abc123\n"])
def test_output_of_another_job_is_not_taken_for_variables(
    foreground: ShellSession, monkeypatch: pytest.MonkeyPatch, noise: str
) -> None:
    """A Bash `&` job writes to the same pipe, at any moment."""
    foreground.run("X=1", output=False)
    real = foreground.run
    at = 0

    def run(*args, **kwargs):
        rc, out, err = real(*args, **kwargs)
        return rc, out[:at] + noise + out[at:], err

    monkeypatch.setattr(foreground, "run", run)
    state = foreground.variables()
    assert state is not None and b'declare -- X="1"' in state
    at = 400
    assert foreground.variables() == state


@pytest.mark.parametrize("out", ["", "end\nof\nvariables", "6578\nend"])
def test_a_job_starts_when_the_variables_cannot_be_read(
    foreground: ShellSession, monkeypatch: pytest.MonkeyPatch, out: str
) -> None:
    monkeypatch.setattr(foreground, "run", lambda *_, **__: (0, out, ""))
    call = {"command": "echo started", "background": "true"}
    message = next(iter(execute_shell(None, None, call))).content
    assert "Started background shell job" in message
    assert "variables could not be passed on" in message


def test_a_job_starts_when_the_foreground_had_tracing_on(
    foreground: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`set -x` echoes the dump to stderr, which the reader counts as output."""
    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "100000")
    foreground.run("set -x; SMALL=1; printf -v BIG '%200000s' x", output=False)
    pid = foreground.process.pid
    call = {"command": 'echo "${SMALL-unset}"', "background": "true"}
    message = next(iter(execute_shell(None, None, call))).content
    assert "Started background shell job" in message
    assert "variables could not be passed on" in message
    job = list_background_jobs()[-1]
    job.process.wait(timeout=10)
    assert job._reader_thread is not None
    job._reader_thread.join(timeout=5)
    assert job.get_output() == ("unset\n", "")
    # The trace of the oversized dump must not have reached the cap: that kills
    # the whole foreground process group, jobs and unexported state included.
    assert foreground.process.pid == pid
    rc, out, _ = foreground.run('set +x; echo "$SMALL"', output=False)
    assert (rc, out) == (0, "1")


def test_a_job_that_cannot_enter_the_directory_does_not_run(
    foreground: ShellSession, tmp_path: Path
) -> None:
    """A missing foreground directory must not send the job to a guess."""
    gone = tmp_path / "gone"
    gone.mkdir()
    foreground.run(f"cd {shlex.quote(str(gone))}; X=1", output=False)
    state = foreground.variables()
    assert state is not None
    gone.rmdir()
    job = start_background_job("echo RAN > ran-here; echo ran", shell_state=state)
    assert job.process.wait(timeout=10) == 1
    assert job._reader_thread is not None
    job._reader_thread.join(timeout=5)
    out, err = job.get_output()
    assert out == ""
    assert "could not enter the directory of the foreground shell" in err
    assert str(gone) in err
    assert not (tmp_path / "ran-here").exists()


def test_variables_too_large_to_pass_on(
    foreground: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job says so, and the foreground survives: its output cap kills."""
    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "100000")
    foreground.run("SMALL=1; printf -v BIG '%200000s' x", output=False)
    pid = foreground.process.pid
    call = {"command": 'echo "${SMALL-unset}"', "background": "true"}
    message = next(iter(execute_shell(None, None, call))).content
    assert "variables could not be passed on" in message
    job = list_background_jobs()[-1]
    job.process.wait(timeout=10)
    assert job._reader_thread is not None
    job._reader_thread.join(timeout=5)
    assert job.get_output() == ("unset\n", "")
    assert foreground.process.pid == pid
    assert foreground.run('echo "$SMALL"', output=False) == (0, "1", "")


@pytest.mark.slow
def test_incomplete_restore_does_not_run_the_command(tmp_path: Path) -> None:
    """Use the real job launcher with a failed assignment after restoring PWD."""
    state = (
        f"declare -- PWD={shlex.quote(str(tmp_path))}\n"
        'declare -r LOCK="first"\n'
        'declare -- LOCK="second"\n'
    ).encode()
    job = start_background_job(
        "echo ran; echo ran > should-not-exist", shell_state=state
    )
    job.process.wait(timeout=10)
    job._capture_finished.wait(timeout=10)
    assert job.process.returncode != 0
    out, err = job.get_output()
    assert out == ""
    assert "could not restore" in err
    assert not (tmp_path / "should-not-exist").exists()


@pytest.mark.slow
def test_variable_collection_does_not_use_the_command_output(
    foreground: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual foreground reader must not receive the variable payload."""
    shell = foreground
    shell.run("PRIVATE_VALUE=state-must-not-be-in-output", output=False)
    captured = []
    run = shell.run

    def record(*args, **kwargs):
        result = run(*args, **kwargs)
        captured.append(result[1])
        return result

    monkeypatch.setattr(shell, "run", record)
    state = shell.variables()
    assert state and b"state-must-not-be-in-output" in state
    assert captured
    assert b"state-must-not-be-in-output".hex() not in "".join(captured)
    assert "state-must-not-be-in-output" not in "".join(captured)


@pytest.mark.slow
def test_only_supported_variables_are_collected(foreground: ShellSession) -> None:
    shell = foreground
    shell.run("ORDINARY=kept; declare -n REFERENCE=ORDINARY", output=False)
    state = shell.variables()
    assert state
    assert b'declare -- ORDINARY="kept"' in state
    assert b"declare -n REFERENCE=" not in state
    assert b" BASH_VERSINFO=" not in state
    assert b" RANDOM=" not in state
    assert b" SECONDS=" not in state
    assert b" __gptme_" not in state


@pytest.mark.slow
def test_collecting_a_large_variable_keeps_the_foreground(
    foreground: ShellSession,
) -> None:
    shell = foreground
    shell.run("SMALL=kept; printf -v BIG '%10000000s' x", output=False)
    process = shell.process
    assert shell.variables() is None
    assert shell.process is process and process.poll() is None
    rc, out, _ = shell.run('echo "$SMALL:${#BIG}"', output=False)
    assert (rc, out) == (0, "kept:10000000")


@pytest.mark.slow
def test_supported_attributes_and_runtime_exclusions(foreground: ShellSession) -> None:
    foreground.run(
        "declare -i COUNT=7; declare -u UPPER=hello; "
        "declare -A MAP=([key]='two words'); readonly OMIT=private; "
        "declare -n REFERENCE=COUNT; __gptme_user=omitted",
        output=False,
    )
    out, err = _run_in_background(
        'COUNT+=2; UPPER=goodbye; printf "%s|%s|%s|%s|%s|%s" '
        '"$COUNT" "$UPPER" "${MAP[key]}" "${OMIT-unset}" '
        '"${REFERENCE-unset}" "${__gptme_user-unset}"'
    )
    assert (out, err) == ("9|GOODBYE|two words|unset|unset|unset", "")


@pytest.mark.slow
@pytest.mark.parametrize("wrapped", [False, True])
def test_private_collection_file_is_removed(
    foreground: ShellSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrapped: bool,
) -> None:
    """The file is in the temp folder, and git ignores it while it exists.

    Only a sandboxed shell, which can't see that folder, gets it in the workspace.
    """
    import gptme.tools.shell_state as shell_state

    workspace, temp = tmp_path / "workspace", tmp_path / "temp"
    workspace.mkdir()
    temp.mkdir()
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.setattr(shell_state, "get_sandbox_root", lambda: workspace)
    monkeypatch.setattr(shell_state.tempfile, "tempdir", str(temp))
    # A shell that really is sandboxed can't write to this test's temp folder.
    wrapped = wrapped or foreground._shell_wrapped
    monkeypatch.setattr(foreground, "_shell_wrapped", wrapped)
    used, other = (workspace, temp) if wrapped else (temp, workspace)
    run = foreground.run
    observed = []

    def record(*args, **kwargs):
        result = run(*args, **kwargs)
        assert not list(other.iterdir())
        (directory,) = used.iterdir()
        assert directory.stat().st_mode & 0o777 == 0o700
        assert (directory / "variables").stat().st_mode & 0o777 == 0o600
        status = subprocess.run(
            ["git", "-C", str(tmp_path), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert status.stdout == ""
        observed.append(directory)
        return result

    monkeypatch.setattr(foreground, "run", record)
    assert foreground.variables()
    assert len(observed) == 1
    assert not observed[0].exists()


@pytest.mark.slow
def test_a_real_stdout_writer_cannot_change_collected_variables(
    foreground: ShellSession,
) -> None:
    foreground.run(
        "X=kept; (while :; do printf 'abc123\\n'; sleep 0.01; done) &",
        output=False,
    )
    try:
        for _ in range(5):
            out, err = _run_in_background('printf "%s" "$X"')
            assert (out, err) == ("kept", "")
    finally:
        foreground.run('kill "$!"; wait "$!" 2>/dev/null || :', output=False)


@pytest.mark.slow
@pytest.mark.parametrize("change", ["PWD=/", "unset PWD"])
def test_job_uses_the_actual_directory_not_a_pwd_assignment(
    foreground: ShellSession, change: str
) -> None:
    here = foreground.get_cwd()
    foreground.run(change, output=False)
    out, err = _run_in_background('builtin pwd -P; builtin printf "%s" "$PWD"')
    assert (out, err) == (f"{here}\n{here}", "")


@pytest.mark.slow
@pytest.mark.parametrize("unset", [False, True])
def test_setting_up_the_directory_preserves_oldpwd(
    foreground: ShellSession, tmp_path: Path, unset: bool
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    foreground.run(
        f"cd {shlex.quote(str(first))}; cd {shlex.quote(str(second))}"
        + ("; unset OLDPWD" if unset else ""),
        output=False,
    )
    out, err = _run_in_background('printf "%s" "${OLDPWD-unset}"')
    assert (out, err) == ("unset" if unset else str(first), "")


@pytest.mark.slow
def test_macos_uses_fallback_without_an_enforced_memory_bound(
    foreground: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gptme.tools.shell as shell_module

    monkeypatch.setattr(shell_module.sys, "platform", "darwin")
    assert foreground.variables() is None
