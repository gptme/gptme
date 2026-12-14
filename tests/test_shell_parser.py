"""Bash parser: source fidelity, boundaries, and error handling."""

import shutil
import subprocess

import pytest

from gptme.tools.shell import split_commands

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="Requires Bash")


@pytest.mark.parametrize(
    "command",
    [
        "[[ -f /etc/hostname ]] && echo yes",
        "echo $((6*7))",
        "case x in x) echo a;; esac",
        "time (\n echo a\n echo b\n)",
        "cat <<-'EOF'\n\tbody\n\tEOF",
        "diff <(ls) <(ls)",
        "coproc cat",
        "select x in a b; do echo $x; done",
        "for ((i=0;i<2;i++)); do echo $i; done",
    ],
)
def test_extended_grammar_splits_surrounding_commands(command: str) -> None:
    assert split_commands(f"echo before\n{command}\necho after") == [
        "echo before",
        command,
        "echo after",
    ]


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("echo a\necho b", ["echo a", "echo b"]),
        ("echo a; echo b\necho c", ["echo a; echo b", "echo c"]),
        ("sleep 1 &\necho done", ["sleep 1 &", "echo done"]),
        ("sleep 1 & echo done", ["sleep 1 & echo done"]),
        ("ls &&\n pwd\necho end", ["ls &&\n pwd", "echo end"]),
        ("ls |\n wc -l\necho end", ["ls |\n wc -l", "echo end"]),
        ("f() {\n echo hi\n}\nf", ["f() {\n echo hi\n}", "f"]),
        ("(echo a\necho b)\necho c", ["(echo a\necho b)", "echo c"]),
        ("{ echo a\necho b; }\necho c", ["{ echo a\necho b; }", "echo c"]),
        (
            "for x in a b; do\n echo $x\ndone\necho c",
            ["for x in a b; do\n echo $x\ndone", "echo c"],
        ),
        (
            "if true; then\n echo a\nfi\necho c",
            ["if true; then\n echo a\nfi", "echo c"],
        ),
        ("echo héj\necho 世界", ["echo héj", "echo 世界"]),
        (
            "cat <<'EOF' > out\nbody\nEOF\necho end",
            ["cat <<'EOF' > out\nbody\nEOF", "echo end"],
        ),
        (
            "# before\necho a # inline\n# between\necho b",
            ["echo a", "echo b"],
        ),
    ],
)
def test_split_commands_corpus(script: str, expected: list[str]) -> None:
    """Top-level command boundaries, not just bash-valid fragments."""
    commands = split_commands(script)
    assert commands == expected
    for command in commands:
        subprocess.run(
            ["bash", "-n"],
            input=command,
            text=True,
            capture_output=True,
            check=True,
        )


def test_quoted_heredocs_preserve_source_and_expansion() -> None:
    # The old rewrite/restore path changes literal <<EOF inside a quoted body
    # and can also change an unquoted heredoc sharing the same delimiter.
    first = "cat << 'EOF'\nliteral <<EOF and $HOME\nEOF"
    second = "cat <<EOF\nexpanded $((6*7))\nEOF"
    assert split_commands(first + "\n" + second) == [first, second]
    outputs = [
        subprocess.run(
            ["bash"], input=command, text=True, capture_output=True, check=True
        ).stdout
        for command in split_commands(first + "\n" + second)
    ]
    assert outputs == ["literal <<EOF and $HOME\n", "expanded 42\n"]


@pytest.mark.parametrize(
    "script",
    [
        "time {\n echo a\n echo b\n}\necho done",
        "cat <<A <<B\na\nA\nb\nB\necho done",
    ],
)
def test_grammar_gaps_keep_complete_commands(script: str) -> None:
    """Unparseable-but-valid scripts stay intact instead of splitting into fragments."""
    commands = split_commands(script)
    assert commands == [script]
    subprocess.run(
        ["bash", "-n"], input=script, text=True, capture_output=True, check=True
    )


@pytest.mark.parametrize("script", ["echo 'unclosed", "ls |", "if true; then\necho x"])
def test_error_recovery_never_executes_partial_tree(script: str) -> None:
    with pytest.raises(ValueError, match="Shell syntax error"):
        split_commands(script)


@pytest.mark.parametrize(
    "script",
    [
        "cat > out.txt <<EOF\nline1\n  EOF\n",  # indented terminator
        "cat > out.txt <<EOF\nline1\n",  # missing terminator
    ],
)
def test_unterminated_heredoc_is_rejected(script: str) -> None:
    """An unterminated here-document must not reach the persistent shell.

    ``bash -n`` exits 0 for it (only warning that the document is delimited by
    end-of-file), so accepting it would let the open heredoc swallow the
    completion trailer into the target file and hang until the timeout
    (gptme/gptme#6152).
    """
    with pytest.raises(ValueError, match="here-document"):
        split_commands(script)


def test_heredoc_closed_by_command_substitution_is_accepted() -> None:
    """A here-document closed by a surrounding ``$(...)`` is not unterminated.

    bash still warns that it was "delimited by end-of-file" because the
    delimiter line ends in ``)``, but the rest of the script parses normally, so
    rejecting it would break a common idiom.
    """
    from gptme.tools import shell as shell_module

    script = 'msg=$(cat <<EOF\nhello\nEOF)\necho "[$msg]"\n'
    assert shell_module._bash_syntax_error(script, fallback=None) is None


@pytest.mark.parametrize(
    ("script", "swallows"),
    [
        ("cat > out.txt <<EOF\nline1\n", True),  # missing terminator
        ("cat > out.txt <<EOF\nline1\n  EOF\n", True),  # indented terminator
        ('msg=$(cat <<EOF\nhello\nEOF)\necho "[$msg]"\n', False),
    ],
)
def test_heredoc_trailer_probe_with_real_bash(script: str, swallows: bool) -> None:
    """The trailer probe itself, against the installed Bash.

    Unlike the end-to-end tests above, this does not depend on whether the host
    Bash emits the "delimited by end-of-file" warning: it checks only that an
    appended top-level syntax error is swallowed by a really-open here-document
    and rejected after one a ``$(...)`` already closed.
    """
    from gptme.tools import shell as shell_module

    bash = shutil.which("bash")
    assert bash is not None
    env = {"LC_ALL": "C", "LANG": "C", "LANGUAGE": "C", "PATH": "/usr/bin:/bin"}
    assert shell_module._heredoc_swallows_trailer(bash, script, env) is swallows


_EOF_WARNING = (
    "/usr/bin/bash: line 3: warning: here-document at line 1 "
    "delimited by end-of-file (wanted `EOF')\n"
)


def _fake_bash_n(monkeypatch, *, warning: str, probe):
    """Replace ``bash -n`` with a scripted fake, independent of the host Bash.

    The first call is the syntax check (exit 0 with ``warning`` on stderr); a
    second call is the trailer probe and is answered by ``probe``: an int return
    code, or an exception instance to raise. Returns the list of probe inputs.
    """
    from gptme.tools import shell as shell_module

    monkeypatch.setattr(shell_module.shutil, "which", lambda _name: "/fake/bash")
    calls: list[str] = []

    def fake_run(args, **kwargs):
        assert args == ["/fake/bash", "-n"]
        assert kwargs["env"]["LC_ALL"] == "C"
        calls.append(kwargs["input"])
        if len(calls) == 1:
            return subprocess.CompletedProcess(args, 0, "", warning)
        assert len(calls) == 2, "the trailer probe must run at most once"
        if isinstance(probe, BaseException):
            raise probe
        stderr = "" if probe == 0 else "bash: line 4: syntax error near `}'\n"
        return subprocess.CompletedProcess(args, probe, "", stderr)

    monkeypatch.setattr(shell_module.subprocess, "run", fake_run)
    return calls


_SCRIPT = "cat > out.txt <<EOF\nline1\n"


def test_heredoc_warning_and_swallowed_trailer_is_rejected(monkeypatch) -> None:
    """Warning + probe still accepted: the here-document really runs to EOF."""
    from gptme.tools import shell as shell_module

    calls = _fake_bash_n(monkeypatch, warning=_EOF_WARNING, probe=0)
    error = shell_module._bash_syntax_error(_SCRIPT, fallback=None)
    assert error is not None
    assert "here-document" in error
    assert not error.startswith("/usr/bin/bash")
    assert calls == [_SCRIPT, _SCRIPT + "\n}\n"]


def test_heredoc_warning_and_rejected_trailer_is_accepted(monkeypatch) -> None:
    """Warning + probe syntax error: ``$(...)`` closed the document, accept it."""
    from gptme.tools import shell as shell_module

    calls = _fake_bash_n(monkeypatch, warning=_EOF_WARNING, probe=2)
    assert shell_module._bash_syntax_error(_SCRIPT, fallback=None) is None
    assert calls == [_SCRIPT, _SCRIPT + "\n}\n"]


@pytest.mark.parametrize(
    "failure",
    [OSError("bash vanished"), subprocess.TimeoutExpired(cmd="bash", timeout=10)],
)
def test_heredoc_trailer_probe_failure_fails_closed(
    monkeypatch, failure: BaseException
) -> None:
    """A probe that cannot run must not turn the warning into acceptance."""
    from gptme.tools import shell as shell_module

    calls = _fake_bash_n(monkeypatch, warning=_EOF_WARNING, probe=failure)
    error = shell_module._bash_syntax_error(_SCRIPT, fallback=None)
    assert error is not None
    assert "here-document" in error
    assert len(calls) == 2
    calls.clear()
    with pytest.raises(ValueError, match="here-document"):
        shell_module._require_valid_bash(_SCRIPT)


def test_no_heredoc_warning_skips_trailer_probe(monkeypatch) -> None:
    """Without the warning there is nothing to disambiguate: no probe runs."""
    from gptme.tools import shell as shell_module

    calls = _fake_bash_n(monkeypatch, warning="", probe=0)
    assert shell_module._bash_syntax_error(_SCRIPT, fallback=None) is None
    assert calls == [_SCRIPT]


def test_bash_n_check_pins_locale(monkeypatch) -> None:
    """The `bash -n` subprocess must run under a C locale.

    The unterminated-heredoc diagnostic is matched by its English message text,
    which bash localizes through gettext under a non-English LANG/LC_MESSAGES;
    an inherited locale would silently restore the gptme/gptme#6152 failure.
    """
    import os

    from gptme.tools import shell as shell_module

    monkeypatch.setenv("LANG", "de_DE.UTF-8")
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    monkeypatch.setenv("LANGUAGE", "de_DE:de")
    monkeypatch.setenv("SystemRoot", "/test/windows")
    real_run = subprocess.run
    seen_env: dict = {}

    def spy_run(*args, **kwargs):
        seen_env.update(kwargs.get("env") or {})
        return real_run(*args, **kwargs)

    monkeypatch.setattr(shell_module.subprocess, "run", spy_run)
    assert shell_module._bash_syntax_error("echo hi\n", fallback=None) is None
    assert seen_env.get("LC_ALL") == "C"
    assert seen_env.get("LANG") == "C"
    assert seen_env.get("LANGUAGE") == "C"
    assert seen_env.get("SystemRoot") == "/test/windows"
    assert seen_env.get("PATH") == os.environ.get("PATH")
    assert os.environ["LC_ALL"] == "de_DE.UTF-8"  # caller's env untouched


def test_logical_line_continuation_and_comment_boundaries() -> None:
    continued = "echo a; " + "\\\n" + "echo b"
    assert split_commands(continued + "\necho c") == [continued, "echo c"]
    commented = "echo a # comment " + "\\\n" + "echo b"
    assert split_commands(commented) == ["echo a", "echo b"]


def test_split_commands_bash_check_failure_fails_closed(monkeypatch) -> None:
    """bash present but `bash -n` itself fails must not read as "bash accepted".

    With fallback=None, a check failure (OSError/timeout) used to be
    indistinguishable from acceptance, sending a tree-sitter-error script
    whole to the persistent shell. strict mode raises instead.
    """
    from gptme.tools import shell as shell_module

    monkeypatch.setattr(shell_module.shutil, "which", lambda _name: "/usr/bin/bash")

    def _fail(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="bash", timeout=10)

    monkeypatch.setattr(shell_module.subprocess, "run", _fail)
    with pytest.raises(ValueError, match="Cannot validate shell syntax"):
        split_commands("echo before\nls |")


def test_rejected_fragment_with_invalid_script_fails_closed() -> None:
    """A rejected fragment must not let a genuinely broken script run whole.

    ``time { ... }`` has no tree-sitter ERROR node, so the splitter produces the
    unterminated fragment ``time {`` and the boundary check rejects it. Returning
    the script unchanged would execute its leading command before bash ever sees
    the syntax error, so the whole script is checked with ``bash -n`` first.
    """
    with pytest.raises(ValueError, match="Shell syntax error"):
        split_commands("echo before\ntime { echo x")


def test_split_commands_without_bash_still_returns_script(monkeypatch) -> None:
    """bash unavailable stays benign: unparseable scripts run whole."""
    from gptme.tools import shell as shell_module

    monkeypatch.setattr(shell_module.shutil, "which", lambda _name: None)
    assert split_commands("echo a\ntime { echo b; }") == ["echo a\ntime { echo b; }"]
