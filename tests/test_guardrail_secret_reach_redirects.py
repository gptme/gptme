"""Regression tests for secret-reach scanning across redirect and heredoc nodes."""

import time
from pathlib import Path

import pytest

from gptme.guards._bash_parse import without_closes
from gptme.guards._credential_output import credential_output_reason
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
        "cat 2>&1<&- *",
        # A glob glued to a digit in front of a redirect.
        "cat *2>&1",
        "cat *2>/dev/null",
        "cat a.txt ?2>/dev/null",
        "cat >&2<&- notes",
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
    (tmp_path / "b2").symlink_to(".x/prod.env")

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
        "cat 2>&1 $'\\cé' a.txt",
        "cat <<EOF $'\\cé' a.txt\nx\nEOF",
    ],
)
def test_unsplittable_word_after_a_redirect_fails_closed(
    tmp_path: Path, command: str
) -> None:
    # The words after a redirect are split apart from the command's own words.
    (tmp_path / "a.txt").write_text("plain\n", encoding="utf-8")
    assert _find_secret_path_in_cmd(command, tmp_path) is not None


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


@pytest.mark.parametrize(
    ("command", "blanked"),
    [
        ("cat 2>&- a", "cat      a"),
        ("2>&- cat a", "     cat a"),
        ("cat 10<&- {fd}>&- a", "cat               a"),
        ("cat \\\n2<&- a", "cat        a"),
        # A command can start right after a backtick.
        ("echo `2>&- env`", "echo `     env`"),
        # These digits belong to the word before them.
        (r"cat a\ 2<&- b", r"cat a\ 2    b"),
        (r"cat a\\ 2<&- b", r"cat a\\      b"),
        ("cat a2<&- b", "cat a2    b"),
        ("cat $(ls)2<&- b", "cat $(ls)2    b"),
        ("cat {9}<&- b", "cat {9}    b"),
        ("cat 2147483648<&- b", "cat 2147483648    b"),
        ("printf " + "9" * 5000 + "<&- b", "printf " + "9" * 5000 + "    b"),
        ("cat {a[1]}<&- b", "cat           b"),
        ("cat 'a 2'<&- b", "cat 'a 2'    b"),
        ("cat a\\\n2<&- b", "cat a\\\n2    b"),
        # ... or are the target of the redirect before them.
        ("cat 2>&1<&- b", "cat 2>&1    b"),
        ("cat >&2<&- b", "cat >&2    b"),
        ("cat >& 2<&- b", "cat >& 2    b"),
        ("cat a &2>&- cat b", "cat a &     cat b"),
        ("echo '2>&- a'", "echo '2>&- a'"),
        ("cat <&3 a", "cat <&3 a"),
    ],
)
def test_without_closes_blanks_only_the_redirect(command: str, blanked: str) -> None:
    assert without_closes(command.encode()).decode() == blanked


@pytest.mark.parametrize("length", [253, 254, 255, 256, 300, 1024])
@pytest.mark.parametrize("suffix", ["", "[1]"])
def test_long_descriptor_names_are_blanked(length: int, suffix: str) -> None:
    descriptor = "{" + "a" * length + suffix + "}"
    command = f"printf {descriptor}<&- ready"
    assert without_closes(command.encode()) == (
        b"printf " + b" " * (len(descriptor) + 3) + b" ready"
    )


@pytest.mark.parametrize(
    ("directory", "command"),
    [
        ("backup 2", r"grep -r SECRET backup\ 2<&-"),
        ("{9}", "grep -r SECRET {9}<&- a.txt"),
    ],
)
def test_a_name_that_looks_like_a_descriptor_is_read(
    tmp_path: Path, directory: str, command: str
) -> None:
    (tmp_path / directory).mkdir()
    (tmp_path / directory / ".env").write_text("SECRET=1\n", encoding="utf-8")

    assert _find_secret_path_in_cmd(command, tmp_path) is not None
    assert not is_allowlisted(command, cwd=tmp_path)


def test_a_descriptor_of_thousands_of_digits_is_not_an_internal_error() -> None:
    # int() refuses more than 4,300 digits; bash reads that as a word.
    command = f"cat {'1' * 5000}>&- a.txt"
    assert _find_secret_path_in_cmd(command, Path(".")) is None
    assert credential_output_reason(command) is None


def test_many_closed_redirects_take_linear_time() -> None:
    # 4,000 took 1.1 s and 16,000 took 18 s when each one read all the text before it.
    command = "cat " + "2>&- " * 16000 + "a.txt"
    started = time.monotonic()
    blanked = without_closes(command.encode())
    assert time.monotonic() - started < 5
    assert b"&-" not in blanked
