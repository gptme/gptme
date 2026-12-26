"""Token boundaries of the shell denylist."""

import pytest

from gptme.guards import denylist


@pytest.mark.parametrize("after", [">log", ">|log", ">>log", "<in", "<(ls)", "|&cat"])
@pytest.mark.parametrize(
    "command", ["git add .", "git add -A", "git commit -a", "git commit --all"]
)
def test_a_redirect_or_pipe_ends_the_denied_word(command: str, after: str) -> None:
    assert denylist.detect(command + after)
    assert denylist.detect(command + " " + after)


@pytest.mark.parametrize("pipe", ["|", "|&", " | ", " |& "])
@pytest.mark.parametrize("after", ["", ">log", ">|log", "</dev/stdin", "|&cat"])
@pytest.mark.parametrize("shell", ["bash", "sh"])
def test_a_shell_fed_by_a_pipe_may_be_followed_by_a_redirect(
    shell: str, pipe: str, after: str
) -> None:
    assert denylist.detect(f"cat setup.sh{pipe}{shell}{after}")


@pytest.mark.parametrize(
    "command",
    [
        "git add .gitignore>log",
        "git commit --amend>|log",
        "echo 'git add .>log'",
        "ls>|bash",
        "cat a |& grep b >|out",
        "diff <(ls a) <(ls b)",
        "cat a | python3 script.py>|out",
    ],
)
def test_redirects_next_to_harmless_commands_are_allowed(command: str) -> None:
    assert denylist.detect(command) is None


def test_an_escaped_redirect_does_not_hide_the_pipe_after_it() -> None:
    assert denylist.detect("echo \\>|bash")
