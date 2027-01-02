"""grep accepts any unique start of a long option, and so does its guard."""

from pathlib import Path

import pytest

from gptme.hooks.guardrails import _find_secret_path_in_cmd


@pytest.fixture
def secret_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "# synthetic fixture\nOPENROUTER_API_KEY=synthetic\n"
    )
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / ".env.local").write_text("TOKEN=synthetic\n")
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        "grep --recurs OPENROUTER .",
        "grep --deref OPENROUTER .",
        "grep --dir=recurse OPENROUTER .",
        # So may the value.
        "grep --dir=rec OPENROUTER .",
        "grep -d rec OPENROUTER .",
        "grep -drecu OPENROUTER .",
        "grep -r --regex=TOKEN nested",
        "grep -r --regex 'TOK'EN nested",
        "grep -r --ignore openrouter .",
        "grep --aft=1 synthetic .env",
        "grep --inv zzz .env",
        # Two names of one option are not ambiguous.
        "grep -r --fixed OPENROUTER .",
        # The value belongs to the option and is not the search pattern.
        "grep -r --max 1 OPENROUTER .",
        "grep -r --colo=never OPENROUTER .",
    ],
)
def test_grep_long_option_may_be_shortened(secret_tree: Path, command: str) -> None:
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --files-with-m OPENROUTER .",
        "grep -r --cou OPENROUTER .",
        "grep -r --inc='*.py' OPENROUTER .",
        "grep -r --exclude-d=nested TOKEN .",
        # grep refuses an ambiguous start and reads nothing.
        "grep --re OPENROUTER .",
        "grep -d re OPENROUTER .",
        "grep -r -d sk OPENROUTER .",
        # rg refuses every shortened name.
        "rg --hid OPENROUTER",
    ],
)
def test_shortened_long_option_that_prints_no_secret(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is None
