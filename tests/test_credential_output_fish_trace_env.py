"""`fish_trace=` smuggled behind sudo/doas `VAR=value` operands (#5624)."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "command",
    [
        # Env-prefix launch and switch/case body tracing (#5624).
        "fish_trace=1 fish -c 'true $API_KEY'",
        "env fish_trace=1 fish -c 'true $API_KEY'",
        "sudo env fish_trace=1 fish -c 'true $API_KEY'",
        "nohup env fish_trace=1 fish -c 'true $API_KEY'",
        "command env fish_trace=1 fish -c 'true $API_KEY'",
        "timeout 5 env fish_trace=1 fish -c 'true $API_KEY'",
        "sudo fish_trace=1 fish -c 'true $API_KEY'",
        "fish -c 'switch x; case x; set fish_trace 1; true $API_KEY; end'",
        "fish -c 'switch x; case x; env; end'",
        # sudo/doas leave every `VAR=value` operand in the unwrapped words, so
        # the trace assignment is not the first leftover word (reviewer's input).
        "sudo FOO=1 fish_trace=1 fish -c 'true $API_KEY'",
        "sudo -u root FOO=1 BAR=2 fish_trace=1 fish -c 'true $API_KEY'",
        "doas FOO=1 fish_trace=1 fish -c 'true $API_KEY'",
        "sudo FOO=1 env fish_trace=1 fish -c 'true $API_KEY'",
        "sudo FOO=1 BASH_XTRACEFD=2 bash -x -c 'true $API_KEY'",
        # Wrapper options, path-qualified env, nested wrappers, multi-action find.
        "sudo FOO=1 env -i fish_trace=1 fish -c 'true $API_KEY'",
        "sudo FOO=1 /usr/bin/env fish_trace=1 fish -c 'true $API_KEY'",
        "sudo FOO=1 nohup env fish_trace=1 fish -c 'true $API_KEY'",
        # A spaced redirect truncates the command words at the redirect token.
        "sudo < /dev/null fish_trace=1 fish -c 'true $API_KEY'",
        "env 2>/dev/null fish_trace=1 fish -c 'true $API_KEY'",
        "fish_trace=1 fish < /dev/null -c 'true $API_KEY'",
        # ANSI-C / locale quoting: shlex leaves a `$` ahead of the assignment.
        "sudo FOO=1 env -v fish_trace=1 fish -c 'true $API_KEY'",
        "sudo FOO=1 env --debug fish_trace=1 fish -c 'true $API_KEY'",
        "env a-b=1 BASH_XTRACEFD=2 bash -x -c 'true $API_KEY'",
        "env a-b=1 fish_trace=1 fish -c 'true $API_KEY'",
        "env $'fish_trace=1' fish -c 'true $API_KEY'",
        "env $'fish_trace'=1 fish -c 'true $API_KEY'",
        "env $\"fish_trace=1\" fish -c 'true $API_KEY'",
        "sudo env $'BASH_XTRACEFD=2' bash -x -c 'true $API_KEY'",
        "find . -maxdepth 0 -exec env fish_trace=1 fish -c 'true $API_KEY' \\; -exec true \\;",
    ],
)
def test_trace_env_behind_sudo_assignments_is_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "fish -c 'switch x; case x; echo hello; end'",
        "sudo FOO=1 fish -c 'echo hello'",
        "sudo FOO=1 env BAR=2 echo hello",
        # Data arguments that merely contain the text are not launches (#6566 P1).
        "grep 'fish_trace=' config.fish",
        "grep fish_trace= config.fish",
        "echo 'BASH_XTRACEFD=2'",
        "git commit -m 'fish_trace=1 is now refused'",
        "sudo grep 'fish_trace=' /etc/fish/config.fish",
        "env FOO=1 grep 'BASH_XTRACEFD=' notes.txt",
        "find . -exec grep 'fish_trace=' {} \\;",
    ],
)
def test_sudo_assignments_without_trace_are_allowed(command: str) -> None:
    assert credential_output_reason(command) is None
