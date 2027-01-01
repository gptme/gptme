"""An ``@file`` next to quotes, brackets or ``*`` is attached (gptme/gptme#7953)."""

from pathlib import Path

import pytest

from gptme.message import Message
from gptme.util.context import include_paths


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "main.py").write_text("print('the main file')\n")
    return tmp_path


@pytest.fixture(autouse=True, params=["append-only", "fresh-context", "auto-include"])
def mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    # A shell that sets one of these would make a case pass without testing it
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_AUTO_INCLUDE_PATHS", raising=False)
    fresh = request.param == "fresh-context"
    monkeypatch.setattr("gptme.util.context.use_fresh_context", lambda: fresh)
    if request.param == "auto-include":
        monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1")


def _expand(text: str) -> tuple[str, list[str]]:
    msg = include_paths(Message("user", text))
    return msg.content, [Path(str(f)).name for f in msg.files]


def _attached(text: str, name: str, content: str) -> bool:
    expanded, files = _expand(text)
    return content in expanded or name in files


@pytest.mark.parametrize(
    "ref",
    [
        "(@main.py)",
        "[@main.py]",
        "{@main.py}",
        '"@main.py"',
        "'@main.py'",
        "“@main.py”",
        "**@main.py**",
        "@main.py's",
        "@main.py’s",
        '("@main.py").',
        "(@main.py.)",
        # An earlier attempt took this for a pasted JSON key and dropped it
        '"@main.py":',
    ],
)
def test_marks_around_a_reference_are_ignored(ref: str) -> None:
    assert _attached(f"fix {ref} please", "main.py", "the main file")


@pytest.mark.parametrize("name", ["main.py's", "main.py)", "notes-[old]", "main.py!"])
def test_a_file_with_such_a_character_in_its_name_wins(folder: Path, name: str) -> None:
    (folder / name).write_text("the odd file")
    content, files = _expand(f"read (@{name}) now")

    assert "the odd file" in content or name in files
    assert "the main file" not in content
    assert "main.py" not in files


@pytest.mark.parametrize(
    "text",
    [
        '{"@types/node": "^22.0.0"}',
        '"@src/utils": ["./lib"]',  # a path alias, though the folder exists
        "ask (@main) about it",
        "mail (me@main.py) about it",
        "(@)",
        "@main.py" + '"' * 100,  # only a few marks are tried, each costs a file lookup
    ],
)
def test_pasted_names_that_are_no_file_stay_text(folder: Path, text: str) -> None:
    (folder / "src" / "utils").mkdir(parents=True)
    (folder / "src" / "utils" / "secret.txt").write_text("x")

    content, files = _expand(text)

    assert files == []
    assert "the main file" not in content
    assert "secret.txt" not in content
