"""Square brackets in a path or a command are text, not Rich markup.

Next.js names folders "[slug]", which Rich drops as an unknown style, and "[/]"
in a command raises a MarkupError.
"""

from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.doctor import CheckResult, CheckStatus, print_results
from gptme.cli.util import main
from gptme.prompts.context_cmd import get_project_context_cmd_output


def test_context_tree_shows_folders_with_brackets(tmp_path: Path):
    for name in ["[slug]", "[id]", "[...all]", "plain"]:
        (tmp_path / "blog [x]" / name).mkdir(parents=True)
    root = tmp_path / "blog [x]"

    result = CliRunner().invoke(main, ["context", "tree", "--path", str(root)])

    assert result.exit_code == 0, result.output
    # The path can be wrapped at the width of the terminal.
    assert "blog [x]" in result.output.replace("\n", "")
    names = [
        line.split("━━ ")[1] for line in result.output.splitlines() if "━━" in line
    ]
    assert sorted(names) == ["[...all]/", "[id]/", "[slug]/", "plain/"]


@pytest.mark.skipif("sys.platform == 'win32'", reason="needs a POSIX shell")
def test_context_cmd_with_a_closing_bracket_pattern_runs(tmp_path: Path, capsys):
    output = get_project_context_cmd_output("echo 'a/b[c]' | tr '[/]' '<+>'", tmp_path)

    assert output is not None
    assert "a+b<c>" in output
    # One word, so that it is never wrapped.
    assert "'[/]'" in capsys.readouterr().out


def test_doctor_shows_brackets_in_names_and_messages(capsys):
    result = CheckResult(
        name="MCP: [srv]",
        status=CheckStatus.ERROR,
        message="Cannot read /app/[slug]",
        details="closing [/] tag",
    )

    print_results([result], {"ok": 0, "warning": 0, "error": 1, "skipped": 0}, True)

    out = capsys.readouterr().out
    assert "[srv]" in out
    assert "/app/[slug]" in out
    assert "closing [/] tag" in out
