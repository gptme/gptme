"""Regression tests for secret-reach scanning across redirect and heredoc nodes."""

from pathlib import Path

import pytest

from gptme.guards.secret_path import _find_secret_path_in_cmd
from gptme.tools.shell_validation import is_allowlisted


@pytest.mark.parametrize(
    "command",
    [
        "rg . < a.txt s",
        "cat < a.txt notes",
        "cat <<EOF notes\nhello\nEOF",
        "ls && cat < notes",
        "ls || cat < notes",
        "echo hi | cat < notes",
        "< notes cat",
        "cat < a.txt *",
        "grep -r SECRET < a.txt *",
        "cat <<EOF *\nhello\nEOF",
        # Closing a descriptor takes no operand: every word after it is argv.
        "cat <&- a.txt *",
        "nl <&- a.txt *",
        "cat <&- -n a.txt *",
        "cat 0<&- a.txt *",
        "cat 2>&- a.txt *",
        "cat {fd}<&- a.txt *",
        "cat a.txt <&- a.txt * 2>&- a.txt",
        "cat <&- a.txt * | wc -l",
        "bash -c 'cat <&- a.txt *'",
        "grep 2>&- SECRET a.txt notes",
        # Two nested scripts whose commands have the same byte offsets.
        "bash -c 'grep -r SECRET s'; bash -c 'cat aaaaaaaaaaaa < /dev/null -l'",
    ],
)
def test_redirect_and_heredoc_operands_reach_secrets(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "a.txt").write_text("plain\n", encoding="utf-8")
    (tmp_path / "s" / "t").mkdir(parents=True)
    (tmp_path / "s" / "t" / "prod.env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / ".x").mkdir()
    (tmp_path / ".x" / "prod.env").write_text("SECRET=2\n", encoding="utf-8")
    (tmp_path / "notes").symlink_to(".x/prod.env")

    assert _find_secret_path_in_cmd(command, tmp_path) is not None
    assert not is_allowlisted(command, cwd=tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "cat < a.txt",
        "cat <<EOF\nhello\nEOF",
        "cat < a.txt *",
        "ls && cat < a.txt",
    ],
)
def test_plain_redirects_and_heredocs_stay_approved(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "a.txt").write_text("plain\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("also plain\n", encoding="utf-8")

    assert _find_secret_path_in_cmd(command, tmp_path) is None
    assert is_allowlisted(command, cwd=tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "cat <&- a.txt *",
        "cat 2>&- a.txt *",
        # The pattern is not a file, whatever is glued to the redirect.
        "grep 2>&- prod.env a.txt b.txt",
        "echo 'cat <&- a.txt' prod.env",
    ],
)
def test_closed_descriptors_do_not_refuse_plain_files(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "a.txt").write_text("plain\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("also plain\n", encoding="utf-8")

    assert _find_secret_path_in_cmd(command, tmp_path) is None
