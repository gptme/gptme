"""The typed ``jobs`` tool, the shell's legacy-control pointer and the self-kill guard (#6410)."""

from unittest.mock import patch

import pytest

from gptme.hooks.confirm import ConfirmationResult
from gptme.tools.jobs import (
    _timeout_text,
    job_output,
    job_stop,
    job_wait,
    jobs_list,
    tool,
)
from gptme.tools.shell import (
    _legacy_job_control_pointer,
    _legacy_pointer_shown,
    execute_shell,
    reset_background_jobs,
    start_background_job,
)


@pytest.fixture(autouse=True)
def _clean_jobs():
    reset_background_jobs()
    _legacy_pointer_shown.clear()
    yield
    reset_background_jobs()
    _legacy_pointer_shown.clear()


@pytest.fixture
def jobs_reachable(monkeypatch):
    """Pin `jobs` as callable instead of relying on the global tool registry (#6421)."""
    monkeypatch.delenv("GPTME_SANDBOX", raising=False)
    with patch("gptme.tools.has_tool", return_value=True):
        yield


def _run_shell(command: str):
    """Run through the public entry point; return (messages, bash executions)."""
    with (
        patch(
            "gptme.hooks.get_confirmation", return_value=ConfirmationResult.confirm()
        ),
        patch("gptme.tools.shell.execute_shell_impl", return_value=iter([])) as bash,
    ):
        messages = list(execute_shell(command, [], None))
    return messages, bash


def test_jobs_tool_exposes_typed_functions():
    names = {f.fn.__name__ for f in tool.functions or []}
    assert names == {"jobs_list", "job_output", "job_wait", "job_stop"}


def test_jobs_tool_controls_a_job_without_parsing_shell_text():
    assert "No background jobs" in jobs_list().content
    job = start_background_job("printf hello; sleep 30")
    assert f"#{job.id}" in jobs_list().content

    assert "Running" in job_output(job.id).content
    assert "still running" in job_wait(job.id, timeout=0.05).content
    assert f"Terminated job #{job.id}" in job_stop(job.id).content
    job.process.wait(timeout=5)
    assert "already finished" in job_stop(job.id).content
    assert "Finished" in job_wait(job.id, timeout="5s").content


@pytest.mark.parametrize("timeout", [1e-05, 5e-07])
def test_job_wait_accepts_floats_that_repr_in_scientific_notation(timeout):
    # str(1e-05) == '1e-05' is rejected by the wait grammar; the typed API
    # advertises float seconds, so any float must reach the wait itself.
    job = start_background_job("sleep 30")
    try:
        text = job_wait(job.id, timeout=timeout).content
        assert "Invalid timeout" not in text
        assert "still running" in text
    finally:
        job_stop(job.id)
        job.process.wait(timeout=5)


@pytest.mark.parametrize(
    ("timeout", "text"),
    [
        (1e-05, "0.00001"),
        (5e-07, "0.0000005"),
        (1e16, "10000000000000000"),
        (0.5, "0.5"),
    ],
)
def test_float_timeouts_keep_every_digit_in_fixed_point(timeout, text):
    assert _timeout_text(timeout) == text
    assert _timeout_text("30s") == "30s"


def test_unknown_job_is_reported():
    assert "No job with ID #999" in job_stop(999).content


@pytest.mark.usefixtures("jobs_reachable")
@pytest.mark.parametrize("command", ["job-kill 1", "job-kill 999"])
def test_job_kill_text_is_never_run_as_bash(command):
    messages, bash = _run_shell(command)
    assert "`jobs` tool" in messages[-1].content
    bash.assert_not_called()


@pytest.mark.parametrize(
    ("command", "use"),
    [
        ("kill 1", "job_stop(1)"),
        ("wait 1", "job_wait(1)"),
        ("wait 1 20m", "job_wait(1, timeout='20m')"),
        ("output 1", "job_output(1)"),
        ("output 1 --new", "job_output(1, new=True)"),
        ("jobs", "jobs_list()"),
    ],
)
@pytest.mark.usefixtures("jobs_reachable")
def test_legacy_control_naming_a_managed_job_gets_one_pointer_then_runs(
    monkeypatch, command, use
):
    # PID 1 is guarded by the self-kill check; this test is about the pointer.
    monkeypatch.setattr("gptme.tools.shell_selfkill.protected_pids", lambda: {999999})
    start_background_job("sleep 30")

    messages, bash = _run_shell(command)
    assert use in messages[-1].content
    bash.assert_not_called()

    # The same command again is Bash's, not a silent state-dependent switch.
    _, bash = _run_shell(command)
    bash.assert_called_once()
    assert bash.call_args.args[0] == command


@pytest.mark.usefixtures("jobs_reachable")
@pytest.mark.parametrize(
    "command", ["wait 1 2", "wait 1 2 3", "wait 1 %2", "wait 1 $!"]
)
def test_legacy_wait_with_several_pids_is_plain_bash(monkeypatch, command):
    """`wait 1 2` is Bash waiting on two PIDs, not a timeout for job #1 (#6421 item 9)."""
    monkeypatch.setattr("gptme.tools.shell_selfkill.protected_pids", lambda: {999999})
    start_background_job("sleep 30")
    messages, bash = _run_shell(command)
    bash.assert_called_once()
    assert bash.call_args.args[0] == command
    assert messages == []


@pytest.mark.parametrize("reachable", [True, False])
@pytest.mark.parametrize("command", ["kill 7", "wait 7", "output 7", "jobs"])
def test_legacy_control_without_a_matching_job_is_plain_bash(
    monkeypatch, command, reachable
):
    """No managed job #7: plain Bash, whether or not `jobs` is loaded."""
    monkeypatch.delenv("GPTME_SANDBOX", raising=False)
    with patch("gptme.tools.has_tool", return_value=reachable):
        messages, bash = _run_shell(command)
    bash.assert_called_once()
    assert bash.call_args.args[0] == command
    assert messages == []


@pytest.mark.parametrize(
    "script",
    [
        "kill 2 2>/dev/null || true; true",  # the incident command
        "kill 2",
        "kill -9 2",
        "kill -s KILL -- 2",
        "kill -TERM 2 99999",
        "touch ran; kill 2",
        "touch ran\nkill 2",
        "if true; then kill 2; fi",
        "echo $(kill 2)",
        "f() { kill 2; }; f",
        "kill -- -2",
        "kill '2'",
        "kill $'2'",  # bob-ai-review on gptme/gptme#6413: ANSI-C quoting
        'kill $"2"',
        "kill -9 $'2'",
        "kill 1",
        "kill -9 -1",
        "/bin/kill 2",  # greptile-apps on gptme/gptme#6413: path spellings
        "/usr/bin/kill -9 2",
        "command kill 2",
        "builtin kill 2",
        "sudo -n kill 2",
        "env FOO=1 kill 2",
        "sudo -u root kill 2",  # wrapper options that take a separate value
        "sudo -g wheel kill 2",
        "sudo -a passwd kill 2",
        "sudo -c staff kill 2",
        "sudo -r sysadm_r kill 2",
        "sudo -t sysadm_t kill 2",
        "sudo --login-class staff kill 2",
        "sudo --auth-type passwd kill 2",
        "env -u FOO kill 2",
        "exec -a name kill 2",
        "timeout 5 kill 2",
        "timeout -s KILL 5 kill 2",
        "nice -n 5 kill 2",
        "timeout --signal KILL 5 kill 2",  # bob-ai-review on gptme/gptme#6413: long options with a separate value
        "timeout --kill-after 3 5 kill 2",
        "sudo --user root kill 2",
        "env --unset FOO kill 2",
        "nice --adjustment 5 kill 2",
        "kill -s $(printf TERM) 2",  # greptile-apps on gptme/gptme#6413: computed signal keeps its slot
        "kill -s $SIG 2",
        "kill -s ${SIG} 2",
        "kill -$(echo 9) 2",
        "kill -- -0 2",  # after `--`, `-0` is a group target, not signal zero
        "kill -s KILL -- -0 2",
        "kill -9 -0 2",  # bob-ai-review on gptme/gptme#6413: signal is -9, so -0 is a group target
        "kill -TERM -0 2",
        "kill -KILL -0 2",
        "\\kill 2",  # gptme/gptme#6421 item 6: bash decodes the command word
        "k'i'll 2",
        'k"i"ll 2',
        "/bin/k\\ill 2",
        "command \\kill 2",
        "$'\\x6b'ill 2",
        "kill $'\\x32'",  # gptme/gptme#6421 round 6: ANSI-C escapes in the PID
        "kill $'\\062'",
        "kill -9 $'\\x2d\\x32'",
        "kill \\2",
        # greptile-apps on gptme/gptme#6712: bash removes line continuations
        "ki\\\nll 2",
        "k\\\nill 2",
        "kill \\\n2",
        "kill -9 \\\n2",
        'kill "2\\\n"',
        "kill\\\n -9 2",
        # bash does not splice a comment, so the next line still runs
        "# foo\\\nkill 2",
        # a quoted here-doc body does not swallow the command after the delimiter
        "cat <<'EOF'\nfoo\\\nEOF\nkill 2",
        # the command line that opens a here-doc is still spliced
        "cat <<EOF && \\\nkill 2\nbody\nEOF",
        # greptile-apps on gptme/gptme#6712: an unquoted here-doc body is
        # expanded, so a command substitution in it still runs
        "cat <<EOF\n$(kill 2)\nEOF",
        "cat <<EOF\nfoo\nEOF\n$(kill 2)",
        # greptile-apps on gptme/gptme#6712: `<<` in an arithmetic expansion is
        # a shift, not a here-document, so it must not swallow later lines
        "echo $((1 << 2))\nkill 2\n2",
        "((1 << 2))\nkill 2\n2",
        # bob-ai-review on gptme/gptme#6712: a bare delimiter line after a shift
        # must not turn the following lines into a here-doc body
        "echo $((1 << 2))\nki\\\nll 2\n2",
        "((1 << 2))\nki\\\nll 2\n2",
    ],
)
@pytest.mark.usefixtures("jobs_reachable")
def test_bash_kill_of_gptme_itself_is_refused(script):
    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        messages, bash = _run_shell(script)
    assert "would signal" in messages[-1].content
    assert "`job_stop(N)`" in messages[-1].content
    bash.assert_not_called()


@pytest.mark.parametrize(
    "script",
    [
        "kill 3",
        "kill -9 424242",
        "kill -2",  # signal 2, no target
        "kill %1",
        "echo kill 2",
        "echo 'kill 2'",
        "cat <<EOF\nkill 2\nEOF",
        "echo hi # kill 2",
        "kill -l 2",
        "kill -l 9 2",  # greptile-apps on gptme/gptme#6413: listing takes many numbers
        "kill -L 2 15",
        "kill --list 1 2",
        "kill -l 2; echo done",
        "kill -0 2",  # signal 0 only tests that the process exists
        "kill -s 0 2",
        "/bin/kill -0 2",
        "echo /bin/kill 2",
        "kill --signal 1 12345",  # long-form signal option takes the `1` as its value
        "\\kill 99999",  # decoding finds kill, but the target is not protected
        "kill $'\\x33'",
        "echo \\kill 2",
        # line continuations inside single quotes and $'...' are literal, so
        # these words are not `kill` / a PID
        "echo ki\\\nll 2",
        "echo 'ki\\\nll' 2",
        "$'ki\\\nll' 2",
        "kill '2\\\n'",
        # a comment's backslash-newline is literal; the next line is `ll 2`
        "# ki\\\nll 2",
        # `$'kill 2'` is one word: the command named "kill 2", not `kill`
        "$'\\x6b\\x69\\x6c\\x6c 2'",
        # a here-doc body is data, not a command line
        "cat <<'EOF'\nki\\\nll 2\nEOF",
        # a quoted here-doc delimiter disables expansion, so this body is inert
        "cat <<'EOF'\n$(kill 2)\nEOF",
        # `<<` inside an arithmetic expansion is a shift, not a here-document
        "echo $((1 << 2)); kill 3",
        "((1 << 2))\nkill 3",
        # an escaped space keeps `#` mid-word, so it is not a comment and the
        # spliced line stays part of the same command
        "echo foo\\ # bar \\\nkill 2",
    ],
)
def test_other_kill_commands_run(script):
    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        messages, bash = _run_shell(script)
    assert messages == []
    bash.assert_called_once()


def test_ansi_c_surrogate_does_not_crash_the_guard():
    # greptile-apps on gptme/gptme#6712: `_decode_ansi_c` can yield a lone
    # surrogate, which `.encode(errors="surrogateescape")` rejects. That raises
    # UnicodeEncodeError (a ValueError), so the guard falls back to the raw
    # source instead of raising, and an ordinary command still reaches bash.
    from gptme.tools.shell import _parse_bash
    from gptme.tools.shell_selfkill import _decode_word, find_self_kill

    assert find_self_kill("printf '%s' $'\\ud800'") is None
    assert find_self_kill("kill $'\\ud800'") is None
    assert find_self_kill("kill $'\\ud800' 2") is None

    # Pin the fallback: if the encode failure escaped, or the surrogate reached
    # shlex.split, the decoded word would be the surrogate character. The raw
    # source proves the ValueError handler took over.
    command = _parse_bash(b"kill $'\\ud800'").children[0]
    ansi = next(n for n in command.children if n.type == "ansi_c_string")
    assert _decode_word(ansi) == "\\ud800"


def test_protected_pids_cover_self_ancestors_and_init():
    import os

    from gptme.tools.shell_selfkill import protected_pids

    pids = protected_pids()
    assert {1, os.getpid(), os.getppid()} <= pids


def test_edited_command_is_checked_for_self_kill():
    """The user edits a harmless command into `kill 2` at the confirmation prompt."""
    with (
        patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}),
        patch(
            "gptme.hooks.get_confirmation",
            side_effect=[
                ConfirmationResult.edit("kill 2 2>/dev/null || true; true"),
                ConfirmationResult.confirm(),
            ],
        ),
        patch("gptme.tools.shell.execute_shell_impl", return_value=iter([])) as bash,
    ):
        messages = list(execute_shell("sleep 1", [], None))
    assert any("would signal" in m.content for m in messages)
    bash.assert_not_called()


def test_edited_command_is_checked_before_a_background_job_starts():
    with (
        patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}),
        patch(
            "gptme.hooks.get_confirmation",
            side_effect=[
                ConfirmationResult.edit("kill 2"),
                ConfirmationResult.confirm(),
            ],
        ),
        patch("gptme.tools.shell.start_background_job") as start,
    ):
        messages = list(execute_shell("sleep 1", [], {"background": "true"}))
    assert any("would signal" in m.content for m in messages)
    start.assert_not_called()


def test_no_pointer_when_the_jobs_tool_is_not_loaded(monkeypatch):
    """With nothing to point at (an allowlist without `jobs`), `kill N` is Bash's."""
    monkeypatch.setattr("gptme.tools.shell_selfkill.protected_pids", lambda: {999999})
    start_background_job("sleep 30")
    with patch("gptme.tools.has_tool", return_value=False):
        messages, bash = _run_shell("kill 1")
    assert messages == []
    bash.assert_called_once()


def test_promotion_and_background_messages_do_not_name_a_missing_jobs_tool(
    monkeypatch,
):
    """With `jobs` outside the allowlist, `job_stop` would be a NameError."""
    from gptme.tools.shell_background import control_commands_help

    with patch("gptme.tools.has_tool", return_value=False):
        text = control_commands_help(3)
    assert "job_stop" not in text
    assert "No job controls are reachable" in text
    with patch("gptme.tools.has_tool", return_value=True):
        assert "job_stop(3)" in control_commands_help(3)


@pytest.mark.parametrize("sandbox", ["docker", "wasmtime"])
def test_jobs_calls_are_not_named_when_the_python_sandbox_cannot_reach_them(
    monkeypatch, sandbox
):
    """Greptile P1 on gptme/gptme#6413: ipython under docker/wasmtime has no `jobs`."""
    from gptme.tools.shell_background import control_commands_help

    monkeypatch.setattr("gptme.tools.shell_selfkill.protected_pids", lambda: {999999})
    start_background_job("sleep 30")
    # Set after the job starts: the backend itself is not installed here.
    monkeypatch.setenv("GPTME_SANDBOX", sandbox)
    with patch("gptme.tools.has_tool", return_value=True):  # jobs and ipython loaded
        text = control_commands_help(1)
        pointer = _legacy_job_control_pointer("kill 1")
    assert "job_stop" not in text
    assert "No job controls are reachable" in text
    assert pointer is None  # no pointer at an unreachable call

    # Without ipython the direct-call path works even when GPTME_SANDBOX is set.
    with patch("gptme.tools.has_tool", side_effect=lambda name: name == "jobs"):
        assert "job_stop(1)" in control_commands_help(1)


def test_pointer_memory_is_dropped_with_the_conversation(monkeypatch):
    monkeypatch.setattr("gptme.tools.shell_selfkill.protected_pids", lambda: {999999})
    start_background_job("sleep 30")
    _run_shell("wait 1")
    assert _legacy_pointer_shown
    ((conversation_id, _),) = _legacy_pointer_shown  # the id the shell tool keyed on
    reset_background_jobs(conversation_id, all_conversations=False)
    assert not _legacy_pointer_shown


@pytest.mark.parametrize("name", ["computer-use", "browser-use"])
def test_profiles_with_shell_also_load_jobs(name):
    """Profiles allowlist their tools, so `shell` without `jobs` loses job control."""
    from gptme.profiles import BUILTIN_PROFILES

    tools = BUILTIN_PROFILES[name].tools or []
    assert "shell" in tools
    assert "jobs" in tools


def test_legacy_pointer_bookkeeping_takes_the_job_lock():
    """reset_background_jobs iterates the shown-set under _job_lock (SESSION_END)."""
    import threading

    from gptme.tools.shell import _legacy_job_control_pointer
    from gptme.tools.shell_background import _job_lock

    held, release, done = threading.Event(), threading.Event(), threading.Event()

    def holder():
        with _job_lock:
            held.set()
            release.wait(5)

    def caller():
        with patch("gptme.tools.has_tool", return_value=True):
            assert (
                _legacy_job_control_pointer("job-kill 7") is not None
            )  # always answered
        done.set()

    t = threading.Thread(target=holder)
    t.start()
    assert held.wait(5)
    c = threading.Thread(target=caller)
    c.start()
    try:
        assert not done.wait(0.3), "pointer bookkeeping ran without the job lock"
    finally:
        release.set()
        t.join()
        c.join()
    assert done.is_set()


@pytest.mark.parametrize(
    ("loaded", "shown"),
    [
        (None, True),  # docs rendering assumes every tool is loaded
        ({"shell", "jobs", "ipython"}, True),
        ({"shell", "ipython"}, False),  # instructions say "No job controls"
        ({"shell", "jobs"}, False),  # the example's ipython calls do not exist
    ],
)
def test_shell_examples_show_job_controls_only_when_callable(loaded, shown):
    """gptme/gptme#6421 item 5: the examples must not contradict the instructions."""
    from gptme.tools.shell import tool as shell_tool

    with patch("gptme.tools.base._loaded_tool_names", return_value=loaded):
        text = shell_tool.get_examples("markdown")
    assert ("job_output(1)" in text) is shown
    assert ('job_wait(1, timeout="20m")' in text) is shown
    assert "Create a new vue project" in text  # the rest of the examples stay
    assert "{%" not in text


def test_self_kill_refusal_does_not_name_unreachable_job_controls(monkeypatch):
    """Without a callable `jobs` tool the refusal must not point at job_stop (#6421 item 8)."""
    monkeypatch.delenv("GPTME_SANDBOX", raising=False)
    with (
        patch("gptme.tools.has_tool", return_value=False),
        patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}),
    ):
        messages, bash = _run_shell("kill 2")
    bash.assert_not_called()
    assert "would signal" in messages[-1].content
    assert "job_stop" not in messages[-1].content


def test_protected_pids_walks_ancestors_without_proc(monkeypatch):
    """Off Linux the ancestor chain comes from `ps`, not just the parent (#6421 item 7)."""
    import os

    from gptme.tools import shell_selfkill

    parents = {os.getppid(): 4242, 4242: 4141, 4141: 1}
    monkeypatch.setattr(shell_selfkill.sys, "platform", "darwin")
    monkeypatch.setattr(shell_selfkill, "_ps_ppid", parents.get)
    assert {os.getppid(), 4242, 4141, 1, os.getpid()} <= shell_selfkill.protected_pids()


def test_ps_ppid_reads_the_parent_from_ps():
    import os
    import shutil
    import subprocess

    from gptme.tools.shell_selfkill import _ps_ppid

    if shutil.which("ps") is None:
        pytest.skip("no ps binary")
    # BusyBox ps (Alpine) has no `-p`; skip when this host's ps rejects the form.
    probe = subprocess.run(
        ["ps", "-o", "ppid=", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        pytest.skip("ps here does not support `-o ppid= -p PID`")
    assert _ps_ppid(os.getpid()) == os.getppid()
    assert _ps_ppid(2**22 + 12345) is None  # no such process
