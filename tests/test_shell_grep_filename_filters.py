"""Filename selectors are not files that grep reads as option values."""

from pathlib import Path

import pytest

from gptme.tools.shell_validation import is_allowlisted


@pytest.mark.parametrize(
    "selector",
    [
        "--include=*",
        "--include='*'",
        "--include '*'",
        "--include=*.py",
        "--exclude=*",
        "--exclude '*'",
        "--exclude=.env*",
        "--exclude-dir=*",
        "--exclude-dir '*'",
    ],
)
def test_grep_filename_filter_in_source_tree(selector: str, tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("add = 1\n")
    assert is_allowlisted(f"grep -rn add {selector} src", cwd=tmp_path)


@pytest.mark.parametrize("selector", ["--include=.env*", "--include '.env*'"])
def test_grep_selected_env_file_still_asks(selector: str, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("KEY=placeholder\n")
    assert not is_allowlisted(f"grep -rn KEY {selector} .", cwd=tmp_path)


def test_grep_excluded_env_file_does_not_ask(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("KEY=placeholder\n")
    (tmp_path / "notes.txt").write_text("KEY=ordinary text\n")
    assert is_allowlisted("grep -rn KEY --exclude=.env* .", cwd=tmp_path)
