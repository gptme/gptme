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
def test_kill_naming_a_running_job_never_signals_a_pid(monkeypatch):
    """A repeated `kill 1` still means the job; PID 1 needs the explicit spelling."""
    monkeypatch.setattr("gptme.tools.shell_selfkill.protected_pids", lambda: {999999})
    job = start_background_job("sleep 30")

    for _ in range(3):
        messages, bash = _run_shell("kill 1")
        assert "job_stop(1)" in messages[-1].content
        assert "command kill 1" in messages[-1].content
        assert "again" not in messages[-1].content
        bash.assert_not_called()
    assert job.is_running()

    _, bash = _run_shell("command kill 1")
    bash.assert_called_once()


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
        # Grouped short options: the value letter is last, so the next word is
        # the value and the word after it is the command.
        "sudo -Ec staff kill 2",
        "sudo -Eu root kill 2",
        "env -iu FOO kill 2",
        # Attached values leave the next word as the command.
        "sudo -uroot kill 2",
        "sudo -Euroot kill 2",
        "sudo -cstaff kill 2",
        # `env -S` re-splits its value into the command line it runs (gptme#6829).
        "env -a foo kill 2",  # `-a` takes a value; kill is the command
        "env --argv0 foo kill 2",
        "env -aSx kill 2",  # `-a` takes the attached `Sx`
        "env -S 'kill 2'",
        "env -S 'nice -n 5' kill 2",
        "env -Skill 2",
        "env '-Skill 2'",
        'env "--split-string=kill 2"',
        "env --split-string 'sudo -u root' kill 2",
        "env -iS 'kill 2'",
        "env -S 'kill\\_2'",  # `\_` is a word separator inside an env -S value
        "env -S 'kill 2\\c junk'",  # `\c` ends the command line; the kill is before it
        "env -S 'FOO=1 kill 2'",
        # A comment or `\\c` ends the split string; the outer words still run.
        "env -S '#x' kill 2",
        "env -S '\\c ignored' kill 2",
        "env -S 'FOO=a#b kill 2'",  # `#` inside a word is not a comment
        # Quotes and backslashes can also split the command word itself.
        'k"i"ll 2',
        "k$'i'll 2",
        "k\\ill 2",
        """env -S "k'i'll 2" """,
        # Quotes inside an option word do not hide it from the option tables.
        'sudo -E"u" root kill 2',
        'sudo --us"er" root kill 2',
        'env -"u" FOO kill 2',
        'env --un"set" FOO kill 2',
        'exec -"a" name kill 2',
        'nice -"n" 5 kill 2',
        'timeout -"s" KILL 5 kill 2',
        # getopt_long accepts an unambiguous prefix of a long option.
        "sudo --us root kill 2",
        "timeout --sig KILL 5 kill 2",
        "nice --adj 5 kill 2",
        "env --uns FOO kill 2",
        "env --sp 'kill 2'",
        "env --split='kill 2'",
        "sudo --login kill 2",  # a flag, although `--login-class` takes a value
        "sudo -- kill 2",
        # Whitespace and quote characters inside quotes stay literal: sudo's
        # prompt is `-p ` (a space), so `kill 2` is the command that follows.
        "sudo '-p ' kill 2",
        'sudo -p"\'" kill 2',
        "sudo -p'x y' kill 2",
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
        "kill -0 -s KILL 2",  # a later -s overrides the -0 probe
        "kill -0 -n 9 2",
        "kill -s 0 -s KILL 2",  # the -s 0 probe is overridden the same way
        # bash's builtin has no long options: after a selection these are bad
        # operands that end option parsing, so the earlier signal still fires.
        "kill -9 --signal=0 2",
        "kill -9 --signal 0 2",
        "kill -s 9 --signal=0 2",
        "kill -KILL --signal=0 2",
        "kill -9 --bogus -s 0 2",
        "kill -KILL -TERM -s 0 2",
        # bash's kill.def records a leading `--word` as the invalid sigspec
        # `-word` and keeps parsing, so a later -s/-n replaces it and the
        # signal is sent (erbot on gptme/gptme#6899).
        "kill --signal=9 -s 9 2",
        "kill --signal=9 -n 9 2",
        "kill --bogus -sKILL 2",
        "kill --bogus -s 9 2",
        "kill -TERM --signal 0 2",
        "kill -SIGKILL --signal=0 2",
        "kill -n 0 -n 9 2",
        "kill -9 2 -s 0",  # the first target ends option parsing: signal stays 9
        "kill 2 -s 0",
        "kill -9 -1 -s 0",
        'kill 2$""',  # locale strings inside a word: bash drops the `$`
        'k$"i"ll 2',
        'kill -9 -- $"-"1',
        # Reviewer inputs from gptme/gptme#6712: scripts the word decoder must
        # not hide. Multiline continuation splicing stays deferred to #6421.
        "cat <<EOF\n$(kill 2)\nEOF",
        "echo $((1 << 2))\nkill 2\n",
        "echo $((1 << 2))\nkill 2\n2",
        "echo $(( $(printf 1; : '(') ))\n# comment\\\nkill 2",
        # bash's legal_number(): a leading `+` and surrounding whitespace are
        # accepted, so these all signal PID 2.
        "kill +2",
        "kill ' 2'",
        "kill '2 '",
        "kill $'\\x202'",
        "kill -9 +1",
        "kill -9 ' -2'",
        # gptme/gptme#6852: the procps `kill` binary (path or non-builtin
        # wrapper) keeps parsing options after targets and a later signal wins.
        "/bin/kill -0 --signal 9 1",
        "env kill -0 --signal 9 1",
        "/usr/bin/kill -0 --signal=9 2",
        "sudo kill -0 -s9 2",
        "/bin/kill -0 2 -s 9",
        "nohup kill -s 0 --signal KILL 2",
        "env kill -9 --signal 0 2",  # implementations differ on which wins
        # gptme/gptme#6856: GNU getopt_long prefixes of --signal.
        "/bin/kill -0 --sig 9 2",
        "/bin/kill -0 --si=9 2",
        # gptme/gptme#6856: every `time` is treated as GNU time (the keyword
        # is only the unquoted first word; quoting/assignments run the binary).
        "/usr/bin/time kill -0 --signal 9 2",
        "/bin/time kill -0 --signal 9 2",
        "command time kill -0 --signal 9 2",
        "time kill -0 --signal 9 2",
        "\\time kill -0 --signal 9 2",
        "'time' kill -0 --signal 9 2",
        "FOO=1 time kill -0 --signal 9 2",
        # env -S can expand one option into more words than it consumed, so the
        # wrapper prefix is not `words[:len(words)-len(stripped)]`.
        "env '-Skill -0 --signal 9 2'",
        "env -S 'kill -0 --signal 9 2 2'",
        # env -S can also split into exactly as many words as it consumed.
        "env -S 'kill -0 --signal' 9 2",
        "env '-Skill -0' --signal 9 2",
        "command env -S 'kill -0 --signal' 9 2",
        # POSIXLY_CORRECT stops getopt at the first target: the tail is operands
        # and the binary sends TERM. Never read a trailing -s 0 as a probe.
        "/bin/kill 2 -s 0",
        "/bin/kill -0 2 -s 0",
        # util-linux --timeout MS SIGNAL sends a follow-up signal; procps -q
        # takes a value that can be `--`.
        "/usr/bin/kill -0 --timeout 1 KILL 2",
        # getopt_long accepts a unique prefix of --timeout: it eats the next two
        # words, and the PID after them is still a target (consensus on gptme/gptme#6899).
        "/bin/kill -0 --ti 1 KILL 2",
        # `-si` runs a shell (`s` comes before any valued letter): its builtin reads the line.
        "sudo -si kill -9 --signal 2",
        # An unresolved word after the first target is an operand for the binary
        # (util-linux, POSIXLY_CORRECT procps), so the literal PID before it is a target.
        "/bin/kill 2 $X",
        "/bin/kill -0 -q -- --signal 9 2",
        "/bin/kill -0 --queue -- --signal 9 2",
        "/bin/kill -0 --qu -- --signal 9 2",
        # Cases from gptme/gptme#6819 not covered above.
        "kill $'\\t1'",
        "kill -9 -- ' 2'",
        "kill -9 '-2 '",
        "kill -s 9 '-2 '",
        # After a signal, a later `-s`/`--signal` is a target, not an option
        # that consumes the PID (bob-ai-review on gptme/gptme#6855).
        "kill -9 --bogus -s 2",
        "kill -9 --signal 2",
        "kill -9 --list 2",
        "kill -9 --table 2",
        "kill -9 --list -s 0 2",
        "kill -9 --table -s 0 2",
        # The attached `-sNAME`/`-nNUM` forms re-select the signal and override
        # a signal-0 probe, as in bash's kill.def (bob-ai-review on #6855).
        "kill -0 -sKILL 2",
        "kill -0 -n9 2",
        "kill -s 0 -n9 2",
        "kill -s 0 -sKILL 2",
        # gptme/gptme#6886: bash's builtin has no long options. After a signal
        # selection any other dash word is an operand, and so is every word
        # after it; `-sNAME`/`-nDIGITS` still re-select.
        "time kill -9 --signal 2",
        "sudo -i kill -9 --signal 2",  # sudo runs a shell: its builtin
        "sudo -Es kill -9 --signal 2",
        "sudo --shell kill -9 --signal 2",
        # gptme/gptme#6886: an unresolved expansion before `--` can split into
        # options (`X='-s 9'`, `OPT=--signal=9`), so it voids the probe.
        "kill -0 $X 2",
        'kill -0 "$X" 2',
        "/bin/kill -0 2 $OPT",
        "/bin/kill -0 $X 2",
        "/bin/kill -0 $(printf -- --signal=9) 2",
        "time kill -0 2 $OPT",
        # An expansion as a signal value can split too: `S='9 2'`.
        "kill -s $S -s 9 2",
        "/bin/kill -q $V 2",
        # `-q VALUE`/`--queue VALUE` set only the sigqueue payload: the signal
        # stays SIGTERM, so a legal PID 0 in the value slot is not a probe
        # (greptile on gptme/gptme#6899).
        "/bin/kill -q 0 2",
        "/bin/kill --queue 0 2",
        "env kill --queue 0 2",
        "time kill --queue 0 2",
        "/bin/kill -q 0 2 4242",
        # A spelling that resolves to a bare `kill` can be the builtin, so it is
        # read with both parsers: bash stops at `-9` and signals PID 2
        # (bob-ai-review on gptme/gptme#6899).
        "${X}kill -9 --signal 2",
        # A slash that sits only inside an expansion is not a path when it is
        # unset: bash then runs the bare `kill` builtin (bob-ai-review on
        # gptme/gptme#6899).
        "${X:+/bin/}kill -9 --signal 2",
        "${X-/bin/}kill -9 -q 2",
        "$(:||echo /)kill -9 --signal 2",
        # An unquoted expansion before the slash can split the word:
        # `K="kill "` makes `$K/bin/kill` the builtin followed by `/bin/kill`
        # as a word (erbot review on gptme/gptme#6899).
        "$K/bin/kill -9 --signal 2",
        # An unresolved value slot may split into more words, so the literal
        # options behind it cannot be skipped as values (bob-ai-review and
        # greptile on gptme/gptme#6899).
        "/bin/kill -s $S -q 2",
        "/bin/kill -s $S -s 9 2",
        "/bin/kill --timeout $X 2 4242",
        "/bin/kill --timeout 1 $X 2",
        # The attached `env -S` forms keep the outer expansion unresolved.
        'env "-Skill -0 $X 2"',
        'env "--split-string=kill -0 $X 2"',
        # POSIXLY_CORRECT stops option parsing at the first operand: the
        # trailing listing word is an operand and PID 2 still gets TERM.
        "POSIXLY_CORRECT=1 /bin/kill 2 -l",
        "/bin/kill 2 -l",
        "/bin/kill -9 2 --list",
        # After the first target the later words are operands (util-linux,
        # procps under POSIXLY_CORRECT): the value words are targets too.
        "/bin/kill 4242 -q 2",
        "/bin/kill 4242 -s 1",
        "/bin/kill 4242 --timeout 1 2",
        # gptme/gptme#6840: globs and braces can spell the command word.
        "/bin/k?ll 2",
        "/bin/kil[l] 2",
        "/bin/k*ll 2",
        "/bin/k[^x]ll 2",
        # POSIX classes are globs in bash; fnmatch alone closes the set early.
        "/bin/k[[:alpha:]]ll 2",
        "/bin/k[[:lower:]x]ll 2",
        "/bin/k[[=i=]]ll 2",
        "/bin/k[[.i.]]ll 2",
        "/bin/k[![:digit:]]ll 2",
        "/bin/k[[:graph:]]ll 2",  # a leading `!` in the range would negate the set
        "/bin/k[:i:]ll 2",  # a plain set of `:` and `i`, not a class
        "/bin/ki[:l:]l 2",
        # A glob can spell a wrapper too: `/usr/bin/e?v` is env.
        "/usr/bin/e?v kill 2",
        "/usr/bin/sud? kill 2",
        "/usr/bin/e[n]v /bin/k?ll 2",
        # A glob that fits several wrappers is read as each: `exec` has no `-u`.
        "/usr/bin/e[nx]* -u FOO kill 2",
        "/usr/bin/e[nx]* -S 'kill 2'",
        "{kill,2}",
        "k{i,}ll 2",
        "/bin/{kill,x} 2",
        # Brace expansion in the targets.
        # A repeated word still counts: `kill -s 2 2` signals PID 2 (6861 review).
        "kill -s {2,2}",
        # A heredoc apostrophe or a comment is not a quote; a `$(...)` body expands.
        "cat <<EOF\ndon't\nEOF\nkill {1,2}",
        "# don't\nkill {1,2}",
        "echo $(kill {1,2})",
        'x="$(kill {1,2})"',
        # gptme/gptme#6922: a brace command word as the first word inside $(...)
        # or backticks is an ERROR spanning the substitution, so brace expansion
        # never sees it. Same text without the substitution ({kill,2}) is refused.
        "echo $({kill,2})",
        "echo $(true; {kill,2})",
        "echo `{kill,2}`",
        "kill {1,2}",
        "kill {0..9}",
        "kill -- {-3..-1}",
        "kill {1..100000}",  # past the sequence cap: protected PIDs are kept
        "kill {-1..300}2",  # the interior 0 makes `02`, which is PID 2
        'kill {"$(echo ")")",2}',  # quotes inside a `$(...)` in a word
        # A backslash-newline inside a word joins it, outside a comment.
        "k\\\nill 2",
        "ki\\\nll 2",
        "kill \\\n2",
        # An expansion beside a literal can be empty or split into words.
        "kill $'\\x32'$SIG",
        "kill 2$SIG",
        "kill ${X}2",
        'kill "2$X"',
        "kill -9 1$(true)",
        "${X}kill 2",
        # A whole command word that can be empty vanishes, and a prefix can sit
        # on a wrapper too (6861 review).
        "$SUDO kill 2",
        "${X}sudo kill 2",
        "${X}env kill 2",
        # Braces in an earlier word do not use up the expansion budget.
        "echo " + "{a,b} " * 40 + "; kill {1,2}",
        "echo " + "{a,b,c,d} " * 20 + "; {kill,2}",
        # A comment's apostrophe does not open a quote for the lines after it.
        "# don't stop the server\n{kill,2}",
        # Many alternatives in one word must not push the kill out.
        "{kill,2,{a..z}{a..z}}",
        # A `#` an alternative produces is a literal, not a comment.
        "echo {a,#} ; kill {1,2}",
        # Bash reads a command substitution inside braces as one unit.
        "kill {$(echo 3),2}",
        "kill {$((0)),2}",  # arithmetic closes with `))`
        "kill {$(echo $(echo 1)),2}",
        "kill {`echo 3`,2}",
        "kill {${X:-a b},2}",
        "echo ok # it's fine\nkill {1,2}",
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
        # A hole at a word's edge never makes the literal part vanish (6861).
        "X=; ${X}echo kill 2",
        "$HOME/bin/tool kill 2",
        "echo 'kill 2'",
        "cat <<EOF\nkill 2\nEOF",
        "echo hi # kill 2",
        "kill -l 2",
        "kill -l 9 2",  # greptile-apps on gptme/gptme#6413: listing takes many numbers
        "kill -L 2 15",
        "kill --list 1 2",
        "kill -l 2; echo done",
        "./k[[:punct:]]ll 2",  # punctuation never matches `i` (6861 review)
        "kill -0 2",  # signal 0 only tests that the process exists
        "kill -s 0 2",
        "/bin/kill -0 2",
        "echo /bin/kill 2",
        "kill --signal 1 12345",  # long-form signal option takes the `1` as its value
        "\\kill 99999",  # decoding finds kill, but the target is not protected
        "kill $'\\x33'",
        "echo \\kill 2",
        # `--` ends option parsing: these only probe PID 2 for existence.
        "kill -0 -- -s 2",
        "kill -s 0 -- -n 2",
        # A later `-s`/`-n` that re-selects signal 0 is still an existence probe.
        "kill -0 -s 0 2",
        "kill -0 -n 0 2",
        "kill -s 0 -s 0 2",
        "kill -s 0 --signal 0 2",
        "kill -0 2 -s KILL",  # the trailing -s is an operand: still only a probe
        "kill --signal=0 2",
        "env -S 'echo kill 2'",  # the split command is echo, not kill
        "env -S 'FOO=kill 2' true",
        "env -S 'echo #' kill 2",  # echo runs; `kill 2` is its argument
        "env -S 'true \\c' kill 2",
        "sudo --us kill echo 2",  # `kill` is the user name
        "sudo -cu root kill 2",  # login class `u`; the command is `root`
        "env -u S echo kill 2",  # `S` is the value of -u, not split-string
        "sudo '-p kill' echo 2",  # the quoted value swallows `kill`; echo runs
        'sudo -p"\'" echo kill 2',
        # bash's builtin ignores the long option; `command` keeps the builtin.
        "kill -0 --signal 9 2",
        "command kill -0 --signal 9 2",
        "time kill -0 2",  # keyword; no later signal, so still a probe
        "/bin/kill -s 0 --signal 0 2",
        "/bin/kill -0 -- --signal 9 2",  # `--` ends option parsing in procps too
        "/bin/kill -0 --sig 0 2",  # a prefix of --signal 0 is still a probe
        "/bin/kill -s0 2",
        "/bin/kill --signal=0 2 3",
        # gptme/gptme#6884: the binary consumes the value of a --signal prefix,
        # so it is not a target.
        "/bin/kill --sig 1 4242",
        # The literal MS of `--timeout` is consumed before an unresolved word.
        "/bin/kill --timeout 1 $SIG 4242",
        # The builtin reads `-q 1 4242` as operands of a probe, the binary takes
        # `1` as -q's value; neither signals PID 1.
        "time kill -0 -q 1 4242",
        "/bin/kill --si 2 4242",
        "/bin/kill -q 2 4242",  # -q takes a value in procps and util-linux
        "/bin/kill -l 2",  # a leading listing option prints and exits
        "/bin/kill -9 -l 2",
        # bash 5.2.21: `-l`/`-L` anywhere in the option prefix still lists, so
        # nothing is signaled. Measured: `kill -9 -l 2` prints `INT`, and
        # `kill -9 -s 0 -l 2` prints `INT`; the process stays alive. Only after
        # an operand (`kill 2 -l`) does `-l` become a target
        # (bob-ai-review on gptme/gptme#6899).
        "kill -9 -l 2",
        "kill -9 -L 2",
        "kill -9 -s 0 -l 2",
        "kill -9 -l -s 0 2",
        "/bin/kill -s 9 --list 2",
        # `--signal 1` takes its value; only the `${PID}` word holds an expansion.
        "env -S 'kill --signal 1 ${PID}'",
        "kill -0 -s9 2",  # `-s9` is no selection in bash: an operand, probe
        "kill --signal=9 2",  # the invalid sigspec `-signal=9`: nothing sent
        "kill --bogus 2",  # the invalid sigspec `-bogus` is still selected
        # gptme/gptme#6886: expansions as targets are not resolved.
        "kill -0 $PID",
        "/bin/kill -0 $PID",
        "kill -9 $PID",
        "kill -0 -- $X 2",  # after `--` an expansion is only an operand
        # After the first operand bash reads no more options, so an expansion
        # there cannot split into one: this is still a signal-0 probe
        # (bob-ai-review on gptme/gptme#6899).
        "kill -0 2 $X",
        "kill -0 2 $PID",
        # gptme/gptme#6840: braces and globs that do not produce a protected kill.
        "echo {kill,2}",
        "echo '{kill,2}'",
        "kill '{1,2}'",
        "{ kill 3; }",
        "kill {3,4}",
        "kill {10..20}",
        "/bin/k?ll 3",
        "/bin/k[[:digit:]]ll 2",
        "/bin/k[:x:]ll 2",
        "/bin/k[[:upper:]]ll 2",
        "/usr/bin/e?v echo 2",
        "/usr/bin/e?v kill 3",
        "ls *.py",
        "find . -exec echo {} \\;",
        "echo ${X,,}",
        # A quoted word is never split around an expansion: it is PID 123.
        'kill "1${X}23"',
        "kill -s {3,3}",
        "cat <<EOF\ndon't\nEOF\nkill {3,4}",
        "kill 1\\\n2",  # one word: PID 12
        "kill $PID",
        "kill -9 $!",
        # `--ti` is `--timeout`: its two value words are not targets, so no PID is
        # signalled (a procps `kill` rejects the option and signals nothing).
        "/bin/kill --ti 1 KILL 4242",
        "/bin/kill --ti 1 2",
        # `-u` takes the user name `i`; it is not `-i`, so sudo runs the binary.
        "sudo -ui kill -9 --signal 2",
        # A spelling that may be the builtin or the binary is a probe only when
        # both parsers read it as one: `-0 2` is, `-0 --signal 9 2` is not.
        "${X}kill -0 2",
        # Bash leaves a mixed numeric and letter sequence literal.
        "kill {1..a}",
        "echo # {kill,2}\nkill 3",
        # A step past Python's int-string limit is no sequence, and must not raise.
        "echo {a..z.." + "9" * 5000 + "}",
    ],
)
def test_other_kill_commands_run(script):
    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        messages, bash = _run_shell(script)
    assert messages == []
    bash.assert_called_once()


def test_continuation_joined_expansion_words_are_capped():
    """`1$X\\<NL>` words join into 2**n spellings; n=25 must not hang or run out of memory."""
    import time

    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={2}):
        start = time.monotonic()
        script = "echo " + "1$X\\\n" * 25 + "1 {a,b}"
        assert "too many to check" in (find_self_kill(script) or "")
        # A few joins stay under the cap and are still checked.
        assert find_self_kill("echo 1$X\\\n1$X\\\n1 {a,b}") is None
        assert find_self_kill("echo ok; kill 2 1$X\\\n1") is not None
        assert time.monotonic() - start < 5


@pytest.mark.parametrize("scans", [0, 1, 2])
@patch("gptme.tools.shell.check_with_shellcheck", return_value=(False, False, ""))
def test_subshell_recovery_budget_refuses_before_execution(_shellcheck, scans):
    """Recovery charges cumulative suffix lengths before copying or scanning them."""
    import re

    from gptme.tools import shell_selfkill

    # The brace command word triggers parser recovery. Everything here is benign.
    script = "echo kill; ((1+2)); ((3+4)); {echo,ok}"
    costs = [len(script) - m.start() for m in re.finditer(r"\(\(", script)]
    messages, bash = _run_shell(script)
    assert not any("Not run:" in m.content for m in messages)
    bash.assert_called_once()

    with patch.object(shell_selfkill, "_SUBSHELL_SCAN_MAX", sum(costs[:scans])):
        with patch.object(
            shell_selfkill, "_is_arithmetic", wraps=shell_selfkill._is_arithmetic
        ) as arithmetic:
            if scans < len(costs):
                with pytest.raises(shell_selfkill._SubshellOverflow):
                    shell_selfkill._split_subshells(
                        script, shell_selfkill._ScanBudget()
                    )
            else:
                assert (
                    shell_selfkill._split_subshells(
                        script, shell_selfkill._ScanBudget()
                    )
                    == script
                )
            assert arithmetic.call_count == scans
        messages, bash = _run_shell(script)
    if scans < len(costs):
        assert any("too much parsing work" in m.content for m in messages)
        bash.assert_not_called()
    else:
        assert not any("Not run:" in m.content for m in messages)
        bash.assert_called_once()


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        ("$(( (1+2) ))", True),
        ("$(((1+2)*3))", True),
        ("$((1+(2*(3+4))))", True),
        ("$(( (1+2) )", False),
    ],
)
def test_arithmetic_classification_counts_nested_parentheses(span, expected):
    from gptme.tools.shell_selfkill import _is_arithmetic

    assert _is_arithmetic(span) is expected


@pytest.mark.parametrize(
    ("script", "runs_kill"),
    [
        # A subshell inside `$(...)`, with and without a leading space.
        ("x=$( (kill 2) ); echo $x", True),
        ("x=$( ((kill 2); true) ); echo $x", True),
        ("echo $( ((kill 2); true) )", True),
        # `$((` that closes late is a substitution that starts with a subshell.
        ("echo $((kill 2; true) )", True),
        ("echo $((echo ')'; kill 2) )", True),
        ('echo $((echo ")"; kill 2); true)', True),
        ("echo $((cd /; kill 2) | cat)", True),
        ("echo $((kill 2)\n)", True),
        ("echo $(((1)); kill 2)", True),
        ("echo $(((1+1)) ); kill 2", True),
        # Arithmetic syntax errors: bash never reaches the kill.
        ("echo $(( (kill 2) ))", False),
        ("echo $(((kill 2); true))", False),
        ("echo $(( 1 + 2 )) $((3))", False),
    ],
)
def test_substitution_subshell_matches_bash(script, runs_kill):
    """The inputs of the consensus-gate findings on the PR, checked against bash."""
    import shutil
    import subprocess

    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={2}):
        assert bool(find_self_kill(script)) is runs_kill
    if shutil.which("bash"):
        # `kill` is a function, so nothing is signalled.
        out = subprocess.run(
            ["bash", "-c", f"kill(){{ echo KILLED; }}; {script}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert ("KILLED" in out.stdout) is runs_kill


@pytest.mark.timeout(5)
def test_subshell_recovery_default_budget():
    import re

    from gptme.tools import shell_selfkill

    script = "echo kill; " + "((1+2)); " * 2000 + "{echo,ok}"
    # The script must exceed the default budget, whatever its value is.
    cost = sum(len(script) - m.start() for m in re.finditer(r"\(\(", script))
    assert cost > shell_selfkill._SUBSHELL_SCAN_MAX
    messages, bash = _run_shell(script)
    assert any("too much parsing work" in m.content for m in messages)
    bash.assert_not_called()


@pytest.mark.timeout(10)
def test_subshell_recovery_budget_covers_all_nesting_levels():
    """Every level is under the budget; scanned level by level they are far over it."""
    import re

    from gptme.tools import shell_selfkill

    script = "echo kill\n" + "echo aaaaaaaaaaaaaaaa\n" * 800
    for _ in range(20):
        script = f"((( x + $({{echo,b}}; {script}\n))))\n"
    cost = sum(len(script) - m.start() for m in re.finditer(r"\((?=\()", script))
    assert cost < shell_selfkill._SUBSHELL_SCAN_MAX
    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={2}):
        refusal = shell_selfkill.find_self_kill(script)
    assert "too much parsing work" in (refusal or "")


def test_subshell_recovery_budget_covers_both_readings():
    """A closed descriptor makes the script be read twice, out of one budget."""
    import re

    from gptme.tools import shell_selfkill

    script = "echo kill >&-; ((1+2)); {echo,ok}"
    assert shell_selfkill.find_self_kill(script) is None
    cost = sum(len(script) - m.start() for m in re.finditer(r"\(\(", script))
    with patch.object(shell_selfkill, "_SUBSHELL_SCAN_MAX", cost):
        # Enough for the first reading only.
        assert shell_selfkill.find_self_kill(script.replace(" >&-", "    ")) is None
        assert "too much parsing work" in (shell_selfkill.find_self_kill(script) or "")


def test_text_shared_by_both_readings_is_not_scanned_again():
    from gptme.tools import shell_selfkill

    def scans(script: str) -> int:
        with patch.object(
            shell_selfkill, "_split_subshells", wraps=shell_selfkill._split_subshells
        ) as split:
            assert shell_selfkill.find_self_kill(script) is None
        return [c.args[0] for c in split.call_args_list].count("{echo,b}; ((1+2))")

    rest = "; {echo,ok} $({echo,b}; ((1+2)))"
    assert scans("echo kill >&-" + rest) == scans("echo kill" + rest) > 0


def test_selfkill_parser_recursion_is_reported_as_a_refusal():
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.guards._bash_parse.without_closes", side_effect=RecursionError):
        assert "too many to check" in (find_self_kill("echo [x]") or "")


def test_deeply_nested_substitution_is_refused_not_a_traceback():
    from gptme.tools.shell_selfkill import find_self_kill

    script = "echo {a,b} " + "$(echo " * 1200 + ")" * 1200
    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={2}):
        assert "too many to check" in (find_self_kill(script) or "")


@pytest.mark.parametrize(
    ("script", "refused"),
    [
        # `SUDO=sudo` makes this the procps binary, which reads `--signal 9`.
        ("$SUDO kill -0 --signal 9 2", True),
        ("sudo kill -0 --signal 9 2", True),
        ("$SUDO kill -0 2", False),
        ("$SUDO echo kill 2", False),
    ],
)
def test_expansion_that_may_be_a_wrapper_reads_kill_as_binary(script, refused):
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={2}):
        assert (find_self_kill(script) is not None) is refused


def test_chained_glob_wrappers_are_not_enumerated():
    """Each `e[nx]*` names two wrappers; 30 of them must not make 2**30 readings."""
    import time

    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={2}):
        start = time.monotonic()
        assert find_self_kill("/usr/bin/e[nx]* " * 30 + "echo ok") is None
        assert find_self_kill("/usr/bin/e[nx]* " * 30 + "kill 2") is not None
        assert time.monotonic() - start < 5


@pytest.mark.parametrize(
    ("protected", "script", "refused"),
    [
        # Zero padding is kept: `1{01..02}` is 101 102, not 11 12.
        ({1, 102}, "kill 1{01..02}", True),
        ({11}, "kill 1{01..02}", False),
        # A long sequence keeps the middle pieces of a protected PID.
        ({1, 42}, "kill {1..300}2", True),
        ({1, 99}, "kill {1..300}2", False),
        ({1, 42}, "kill -{1..300}", True),
        ({1, 42}, "kill {1..300}0", False),
        ({42}, "kill {1..300}", True),
    ],
)
def test_brace_sequence_words_match_bash(protected, script, refused):
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value=protected):
        assert (find_self_kill(script) is not None) is refused


@pytest.mark.parametrize(
    "script",
    [
        "echo " + "{a,b}" * 13,
        "echo " + "{,x}" * 30,  # 2**30 words, repeats kept
        "echo {a..z}{a..z}{a..z}",
        "{kill,2}" + "{a,b}" * 13,
        # Each word is small, but together they re-parse as ~10 MB.
        "echo " + " ".join(["{a,b}" * 12] * 200),
    ],
)
def test_brace_word_too_large_to_check_is_refused(script):
    """Dropping alternatives could drop the `kill`, so an oversized word is refused."""
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert "too many to check" in (find_self_kill(script) or "")


def test_nested_substitutions_with_braces_are_parsed_once_per_level():
    """`echo {a,b} $(echo {a,b} $(...))` re-parsed each level once per enclosing
    level, 2**n parses (consensus finding on gptme/gptme#6861)."""
    from gptme.guards import _bash_parse
    from gptme.tools.shell_selfkill import find_self_kill

    def nested(depth: int, innermost: str) -> str:
        cmd = innermost
        for _ in range(depth):
            cmd = f"echo {{a,b}} $({cmd})"
        return cmd

    def nested_quoted(depth: int, innermost: str) -> str:
        cmd = innermost
        for _ in range(depth):
            cmd = f'echo {{a,b}} "$({cmd})"'
        return cmd

    parses = 0
    parse = _bash_parse._parse_bash

    def counting_parse(src):
        nonlocal parses
        parses += 1
        return parse(src)

    with (
        patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}),
        patch.object(_bash_parse, "_parse_bash", counting_parse),
    ):
        assert find_self_kill(nested(30, "echo ok")) is None
        # The self-kill walk reads the parser from guards._bash_parse; a patch on
        # another module leaves the count at 0 and the bound below meaningless.
        assert 0 < parses < 100  # was 2**30
        # The kill at the bottom is still found, through every level's copy.
        assert find_self_kill(nested(30, "kill 2")) is not None
        assert find_self_kill(nested(30, "kill {1,2}")) is not None
        assert find_self_kill(nested(30, "kill {1,2}; echo ok")) is not None
        assert find_self_kill(nested(30, "echo ok; kill 2 {a,b}")) is not None
        parses = 0
        assert find_self_kill(nested_quoted(30, "echo ok")) is None
        assert parses < 100
        assert find_self_kill(nested_quoted(30, "kill 2")) is not None
        assert find_self_kill(nested_quoted(30, "{kill,2}")) is not None


@pytest.mark.parametrize(
    ("script", "refused"),
    [
        # A leading brace parses as an ERROR; the kill is only a clean command in
        # its expanded copy, so that copy must still enter the substitution.
        ("{echo,x} $(kill {1,2} $({echo,x}))", True),
        ('{echo,x} `{ echo {a,b} "$(kill {1,2} $({echo,x}))"; }`', True),
        ("{echo,x} $(echo {a,b})", False),
        # `$'` inside "..." is two plain characters, so it does not open an
        # ANSI-C string that would swallow the braces up to the next apostrophe.
        ('X="$\'" kill {1,2} "it\'s"', True),
        ('echo "$\'" kill {1,2} "it\'s"', False),
    ],
)
def test_brace_expanded_copy_keeps_the_kill_in_view(script, refused):
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert (find_self_kill(script) is not None) is refused


@pytest.mark.parametrize(
    ("script", "refused"),
    [
        # gptme/gptme#6922: tree-sitter-bash recovers `{kill,2}` inside $(...) /
        # backticks as an ERROR whose text starts at the substitution delimiter.
        ("echo $({kill,2})", True),
        ("echo $(true; {kill,2})", True),
        ("echo `{kill,2}`", True),
        ("echo $( {kill,2} )", True),
        ("echo $(true; {kill,2}; echo ok)", True),
        ("echo $(echo $({kill,2}))", True),
        ("echo `echo $({kill,2})`", True),
        ("$({kill,2})", True),
        ("`{kill,2}`", True),
        # The same substitution with a brace that is not a protected kill.
        ("echo $({echo,ok})", False),
        ("echo $(true; {echo,ok})", False),
        ("echo `{echo,ok}`", False),
        ("echo $({kill,3})", False),
        ("echo $(true; {kill,3})", False),
        ("echo `{kill,3}`", False),
        ("echo $( { echo, ok } )", False),
        # Double-quoted substitutions and ${...} still expand the brace (6950).
        ('x="$({kill,2})"', True),
        ('echo "$({kill,2})"', True),
        ('echo "`{kill,2}`"', True),
        ("echo ${x:-$({kill,2})}", True),
        ('echo "${x:-$({kill,2})}"', True),
        ('echo "$(echo $({kill,2}))"', True),
        ("echo \"${x:-'$({kill,2})'}\"", True),
        ('x="$({echo,hi})"', False),
        (r'echo "\$({kill,2})"', False),
        ("echo '${x:-$({kill,2})}'", False),
        ("echo ${x:-'$({kill,2})'}", False),
        # Arithmetic evaluates the substitutions inside it, in `"..."` and `${...}` too.
        ('echo "$(( $(kill 2) ))"', True),
        ("echo ${x:-$(( $(kill 2) ))}", True),
        ('echo "$(( $({kill,2}) ))"', True),
        ("echo ${x:-$(( $({kill,2}) ))}", True),
        ('echo "$(( $(kill 3) ))"', False),
        ("echo '$(( $(kill 2) ))'", False),
        # `$((` is a subshell in a substitution unless the last two `)` are adjacent
        # and close it.
        ("echo $((true); {kill,2})", True),
        ('echo "$((true); {kill,2})"', True),
        ('x="$((true); {kill,2})"', True),
        ("echo ${x:-$((true); {kill,2})}", True),
        ('echo "$((kill 2) )"', True),
        ("echo $((true); ({kill,2}))", True),
        ('x="$(((kill 2); true) )"', True),
        ("echo $((true); {kill,3})", False),
        ('echo "$((true); {echo,ok})"', False),
        # Real arithmetic: bash reports a syntax error and never runs the kill.
        ('echo "$((kill 2))"', False),
        ('x="$((kill 2))"', False),
        # The same `((` anywhere a command can start, not only right after `$(`.
        ('echo "$( ((kill 2); true) )"', True),
        ('echo "$(true; ((kill 2); true))"', True),
        ("((kill 2); true)", True),
        ("if true; then\n((kill 2) )\nfi", True),
        ("((kill 2))", False),
        ("((kill 3); true)", False),
        # tree-sitter reads this as an unclosed `{ ...; }` group.
        ("{kill,2} # it's\n", True),
        ("{kill,3} # it's\n", False),
        ("{ kill 3; } # it's\n", False),
        # An unquoted heredoc expands substitutions.
        ("cat <<EOF\ndon't `{kill,2}`\nEOF", True),
        ("cat <<-EOF\n\t$( ((kill 2); true) )\n\tEOF", True),
        ("cat <<'EOF'\ndon't `{kill,2}`\nEOF", False),
        ("cat <<EOF\ndon't $({kill,2})\nEOF\n # it's\n", True),
        # ... and also a quoted one that bash reads twice because of the `((`.
        ("((cat <<'EOF'\n$({kill,2})\nEOF\n) )", True),
        # A quote in a heredoc body is text, not the start of a quoted span.
        ("cat <<EOF\ndon't\nEOF\nx=\"$(((kill 2); true) )\" # it's", True),
        ("echo '$((true); {kill,2})'", False),
        # A `)` that bash does not read as the end of the substitution.
        ('echo "$(case x in x) kill 2;; esac)"', True),
        ('echo "$(echo a # )\nkill 2)"', True),
        ('echo "$(cat <<EOF\n)\nEOF\nkill 2)"', True),
    ],
)
def test_brace_command_word_inside_substitution_is_self_kill(script, refused):
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert (find_self_kill(script) is not None) is refused


def test_error_substitution_unwrap_is_bounded():
    """Nested `$($({kill,2}))` ERRORs must shrink and not recurse forever."""
    import time

    from gptme.tools.shell_selfkill import find_self_kill

    inner = "{kill,2}"
    nested = "$(" * 40 + inner + ")" * 40
    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        start = time.monotonic()
        assert find_self_kill(f"echo {nested}") is not None
        assert find_self_kill(f'echo "{nested}"') is not None
        assert find_self_kill(f"echo ${{x:-{nested}}}") is not None
        assert find_self_kill("$(" * 40 + "{echo,ok}" + ")" * 40) is None
        # Unterminated / malformed: no hang, no traceback.
        find_self_kill("echo $({kill,2}")
        assert time.monotonic() - start < 5


@pytest.mark.parametrize(
    ("script", "refused"),
    [
        # A quoted empty expansion is an empty command name, not a vanished word.
        ('"$X" kill 2', False),
        ('"${SUDO}" kill 2', False),
        ('"$X"$Y kill 2', False),
        ('"$X"kill 2', True),
        ("$X kill 2", True),
    ],
)
def test_quoted_empty_expansion_does_not_vanish_from_command_position(script, refused):
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert (find_self_kill(script) is not None) is refused


def test_brace_sequence_command_word_runs_its_first_word():
    """`{j..l}ill 2` is `jill kill lill 2`: bash runs `jill`, not kill."""
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert find_self_kill("{j..l}ill 2") is None


def test_non_ascii_digit_is_not_a_pid():
    """A fullwidth digit is not a number for bash's strtoimax."""
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert find_self_kill("kill $'\\xef\\xbc\\x92'") is None


def test_non_ascii_whitespace_target_does_not_raise_in_the_guard():
    """`\\x1c` is not whitespace for bash's strtoimax, so it is not a PID.

    The guard must return no refusal instead of raising `ValueError` on the
    operand (greptile-apps on gptme/gptme#6712).
    """
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert find_self_kill("kill $'\\x1c2' || true") is None


def test_oversized_digit_target_does_not_raise_in_the_guard():
    """A digit string past Python's int limit overflows bash too: not a PID."""
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert find_self_kill("kill " + "9" * 5000 + " || true") is None
        # Leading zeros are not an overflow in bash: still PID 2.
        assert find_self_kill("kill " + "0" * 5000 + "2") is not None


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

    # Above Linux's highest PID: the walk stops early at our own PID, so a fake
    # ancestor that equals it (4242 did, once in CI) cuts the chain short.
    grandparent, great_grandparent = 2**22 + 1, 2**22 + 2
    parents = {
        os.getppid(): grandparent,
        grandparent: great_grandparent,
        great_grandparent: 1,
    }
    monkeypatch.setattr(shell_selfkill.sys, "platform", "darwin")
    monkeypatch.setattr(shell_selfkill, "_ps_ppid", parents.get)
    assert shell_selfkill.protected_pids() == {
        1,
        os.getpid(),
        os.getppid(),
        grandparent,
        great_grandparent,
    }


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


@pytest.mark.parametrize(
    ("script", "refused"),
    [
        ("k?ll 2", True),
        ("kil[l] 2", True),
        ("k[i]ll 2", True),
        ("k?l[l] 2", True),
        ("kil[[:lower:]] 2", True),
        ("k?ll -9 2", True),
        ("k?ll -9 --list 2", True),
        ("kil[l] -9 --list 2", True),
        ("echo ok && k?ll 2", True),
        ("k?ll 2 && echo ok", True),
        ("kil[l] 2 | cat", True),
        ("echo ok | k?ll 2", True),
        ("k?ll 2 >/dev/null", True),
        ("FOO=1 k?ll 2", True),
        ("FOO=1 kil[l] 2", True),
        ("$(k?ll 2)", True),
        ("$(kil[l] 2)", True),
        ("if true; then k?ll 2; fi", True),
        ("! k?ll 2", True),
        ("e?v kill 2", True),
        ("en[v] kill 2", True),
        ("k?ll {1,2}", True),
        # A redirect in the middle takes the words after it along.
        ("k?ll 2>/dev/null 2", True),
        ("kil[l] 2>/dev/null 2", True),
        ("kil[l] >/dev/null 2", True),
        ("k?ll 2>/dev/null -9 2", True),
        ("k?ll 999 2>/dev/null 2", True),
        ("k?ll 2>/dev/null {1,2}", True),
        ("FOO=1 k?ll 2>/dev/null 2", True),
        ("echo ok && k?ll 2>/dev/null 2", True),
        ("echo ok | k?ll 2>/dev/null 2", True),
        ("k?ll 2>/dev/null 2 && echo ok", True),
        ("! k?ll 2>/dev/null 2", True),
        ("k?ll 2>/dev/null 999", False),
        ("k?ll 2>/dev/null -0 2", False),
        ("k?ll 999 2>/dev/null; echo 2", False),
        ("cat file? 2>/dev/null 2", False),
        # Safe / non-matching forms must not be refused.
        ("k?ll -0 2", False),
        ("kil[l] -0 2", False),
        ("k?ll 999", False),
        ("kil[l] 999", False),
        ("k?ll\n2", False),
        ("k?ll; echo 2", False),
        ("k?ll 2>/dev/null", False),
        ("echo k?ll 2", False),
        ("cat file? 2", False),
    ],
)
def test_bare_glob_command_word_self_kill(script, refused):
    """tree-sitter-bash splits bare-glob command words (k?ll, kil[l]) into ERROR + command."""
    from gptme.tools.shell_selfkill import find_self_kill

    with patch("gptme.tools.shell_selfkill.protected_pids", return_value={1, 2}):
        assert (find_self_kill(script) is not None) is refused


def test_printing_a_job_result_in_ipython_shows_all_of_it(monkeypatch):
    """`print(jobs_list())` used to show `<Message role=system content=...>`."""
    from gptme.tools.python import execute_python

    # The job lives in this process. This checkout is a uv project, so auto mode
    # picks the separate kernel, whose own import of `jobs` knows no jobs, unless
    # an earlier test on the same worker froze the choice.
    monkeypatch.setattr("gptme.tools.python._resolve_kernel_backend", lambda: False)

    job = start_background_job("echo a-marker-well-past-the-first-twenty-characters")
    assert job.process.wait(timeout=10) == 0

    shown = "\n".join(
        m.content
        for m in execute_python(
            f"from gptme.tools.jobs import job_wait\nprint(job_wait({job.id}))",
            [],
            None,
        )
        if hasattr(m, "content")
    )
    assert "<Message role" not in shown
    assert "a-marker-well-past-the-first-twenty-characters" in shown
