"""The shell scanners end a word where bash does: at a space, tab or newline."""

import shutil
import subprocess

import pytest

from gptme.guards._bash_parse import _split_lines
from gptme.guards._shell_heredoc import _starts_shell_comment
from gptme.tools.shell_validation import is_allowlisted

BASH_BLANKS = " \t\n"
# Everything Python calls whitespace and bash does not.
OTHER_BLANKS = [
    char
    for char in map(chr, range(0x3001))
    if char.isspace() and char not in BASH_BLANKS
]


def _ids(char: str) -> str:
    return f"U+{ord(char):04X}"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("blank", OTHER_BLANKS + list(BASH_BLANKS), ids=_ids)
def test_comment_starts_where_bash_starts_it(blank: str) -> None:
    cmd = f"echo a{blank}#; echo RAN"
    out = subprocess.run(
        ["bash", "-c", cmd], capture_output=True, stdin=subprocess.DEVNULL, check=False
    ).stdout
    # After a newline bash reads the rest as a comment too.
    is_comment = b"RAN" not in out
    assert _starts_shell_comment(cmd, cmd.index("#")) is is_comment
    assert ("RAN" not in "".join(_split_lines(cmd))) is is_comment


@pytest.mark.parametrize("blank", OTHER_BLANKS, ids=_ids)
@pytest.mark.parametrize(
    "template",
    [
        "cat x{}#; touch y",
        "{}#; touch y",
        "cat x{}#| touch y",
        "echo x{}#; rg --pre=./p y",
        "cat <<E{}x\nhi\nE\ntouch y\nE{}x",
        "cat{}x",
    ],
)
def test_other_blanks_are_never_auto_approved(template: str, blank: str) -> None:
    assert not is_allowlisted(template.replace("{}", blank))


@pytest.mark.parametrize(
    "cmd", ["cat x # note; touch y", "cat x\t# note", "ls;# note", "ls\n# note\nls"]
)
def test_real_comments_stay_auto_approved(cmd: str) -> None:
    assert is_allowlisted(cmd)
