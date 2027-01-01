"""Explicit @paths followed by prose punctuation are still discovered."""

from pathlib import Path

import pytest

from gptme.message import Message
from gptme.util.context import (
    _find_potential_paths,
    _strip_trailing_prose_punctuation,
    extract_urls,
    include_paths,
)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n")
    (tmp_path / "main.py").write_text("print('hi')\n")
    (tmp_path / "notes(1).md").write_text("n\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Look at @main.py: it crashes", "main.py"),
        ("fix @src/app.py: it crashes", "src/app.py"),
        ("fix @src/app.py; then rerun", "src/app.py"),
        ("(see @src/app.py)", "src/app.py"),
        ("did you read @main.py?!", "main.py"),
        ("Look at @main.py, it crashes", "main.py"),
    ],
)
def test_trailing_punctuation_is_not_part_of_the_path(
    workspace: Path, prompt: str, expected: str
) -> None:
    assert _find_potential_paths(prompt) == [expected]


def test_balanced_parenthesis_in_filename_is_kept(workspace: Path) -> None:
    assert _find_potential_paths("open @notes(1).md") == ["notes(1).md"]


def test_backtick_quoted_name_keeps_its_punctuation(workspace: Path) -> None:
    (workspace / "meeting notes)").write_text("quoted\n")
    assert _find_potential_paths("read `@meeting notes)`") == ["meeting notes)"]


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/search?q=end;",
        "https://example.com/search?q=end:",
        "https://example.com/wiki/Foo_(bar)",
        "https://example.com/wiki/Foo_(bar);",
        "https://example.com/wiki/Foo_(bar):",
    ],
)
def test_url_keeps_query_and_paren_characters(workspace: Path, url: str) -> None:
    assert extract_urls(f"see {url}") == [url]
    assert extract_urls(f"see `{url}`") == [url]


@pytest.mark.parametrize("tail", ["?!", "!?", ".,", ",.", "?.", "!!", "...", "?!?"])
def test_url_drops_mixed_sentence_punctuation(workspace: Path, tail: str) -> None:
    """Trailing ``?.,!`` come off in any order, bare or backtick-quoted."""
    url = "https://example.com/x"
    assert extract_urls(f"did you read {url}{tail}") == [url]
    assert extract_urls(f"did you read `{url}{tail}`") == [url]


@pytest.mark.parametrize(
    "prompt",
    ["Look at @main.py: it crashes", "(see @notes(1))", "fix @src/app.py; rerun"],
)
def test_explicit_reference_is_attached(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, prompt: str
) -> None:
    (workspace / "notes(1)").write_text("NOTES-CONTENT\n")
    monkeypatch.delenv("GPTME_AUTO_INCLUDE_PATHS", raising=False)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_FRESH", raising=False)
    expected = {
        "Look at @main.py: it crashes": "print('hi')",
        "(see @notes(1))": "NOTES-CONTENT",
        "fix @src/app.py; rerun": "x = 1",
    }[prompt]
    message = include_paths(Message("user", prompt), workspace)
    assert expected in message.content


def test_long_punctuation_run_is_linear() -> None:
    word = "@a.py" + ")" * 50_000 + ":" * 50_000
    assert _strip_trailing_prose_punctuation(word) == "@a.py"


@pytest.mark.parametrize("name", ["report;", "notes:", "draft)"])
def test_existing_name_with_trailing_punctuation_is_kept(
    workspace: Path, name: str
) -> None:
    """An autocompleted @name that exists exactly is not trimmed to another file."""
    (workspace / name).write_text("exact\n")
    (workspace / name[:-1]).write_text("other\n")
    assert _find_potential_paths(f"see @{name} please") == [name]


def test_missing_name_with_trailing_punctuation_is_still_trimmed(
    workspace: Path,
) -> None:
    assert _find_potential_paths("fix @main.py; then rerun") == ["main.py"]


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("(see https://example.com/a)", "https://example.com/a"),
        ("(see https://example.com/a).", "https://example.com/a"),
        ("(a https://example.com/a), then", "https://example.com/a"),
        ("(see https://example.com/a); then retry", "https://example.com/a"),
        ("(docs https://x.io/p): read it", "https://x.io/p"),
        ("(see https://example.com/a);:?!", "https://example.com/a"),
        ("(see https://example.com/a;)", "https://example.com/a;"),
        ("read `(see https://example.com/a)`", "https://example.com/a"),
        ("read `(see https://example.com/a); then retry`", "https://example.com/a"),
        (
            "(see https://en.wikipedia.org/wiki/Foo_(bar))",
            "https://en.wikipedia.org/wiki/Foo_(bar)",
        ),
        (
            "see https://en.wikipedia.org/wiki/Foo_(bar).",
            "https://en.wikipedia.org/wiki/Foo_(bar)",
        ),
    ],
)
def test_url_drops_unbalanced_closing_parenthesis(
    workspace: Path, prompt: str, expected: str
) -> None:
    """A parenthesis that closes prose around the URL is not part of the URL (#5130)."""
    assert extract_urls(prompt) == [expected]


def test_backtick_url_keeps_literal_unbalanced_parenthesis(workspace: Path) -> None:
    url = "https://example.com/a)"
    assert extract_urls(f"read `{url}`") == [url]


def test_long_url_parenthesis_run_is_linear(workspace: Path) -> None:
    url = "https://example.com/a"
    assert extract_urls(url + ")" * 50_000 + ":" * 50_000) == [url]


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("请总结 https://example.com/a。", ["https://example.com/a"]),
        ("请看 https://example.com/a，谢谢", ["https://example.com/a"]),
        ("これは何？ https://example.com/a？", ["https://example.com/a"]),
        (
            "https://example.com/a、https://example.com/b を比べて",
            ["https://example.com/a", "https://example.com/b"],
        ),
        ("要約して https://example.com/a（英語）", ["https://example.com/a"]),
        # After a non-ASCII character it may be part of the address itself
        (
            "https://zh.wikipedia.org/wiki/你好，李焕英",
            ["https://zh.wikipedia.org/wiki/你好，李焕英"],
        ),
        # Backticks say where the address ends
        ("`https://example.com/a，b`", ["https://example.com/a，b"]),
    ],
)
def test_fullwidth_punctuation_ends_a_url(
    workspace: Path, prompt: str, expected: list[str]
) -> None:
    """Chinese and Japanese put no space after ``，`` or ``。``."""
    assert extract_urls(prompt) == expected


@pytest.mark.parametrize("auto_include", [False, True])
@pytest.mark.parametrize(
    "prompt",
    ["看看 @main.py，谢谢", "直して @main.py。", "@main.py、@src/app.py を直して"],
)
def test_fullwidth_punctuation_ends_a_reference(
    workspace: Path, prompt: str, auto_include: bool
) -> None:
    expected = ["main.py", "src/app.py"] if "app.py" in prompt else ["main.py"]
    assert _find_potential_paths(prompt, auto_include=auto_include) == expected


def test_existing_name_with_fullwidth_punctuation_is_kept(workspace: Path) -> None:
    (workspace / "main.py（1）.txt").write_text("exact\n", encoding="utf-8")
    assert _find_potential_paths("看看 @main.py（1）.txt") == ["main.py（1）.txt"]


@pytest.mark.parametrize(
    "prompt", ["看看 @main.py（1）.txt。", "看看 @main.py（1）.txt，谢谢"]
)
def test_punctuation_after_an_existing_fullwidth_name(
    workspace: Path, prompt: str
) -> None:
    (workspace / "main.py（1）.txt").write_text("exact\n", encoding="utf-8")
    assert _find_potential_paths(prompt) == ["main.py（1）.txt"]


@pytest.mark.parametrize(
    "prompt", ["@main.py、@main.py（1）.txt を比べて", "@main.py、@main.py（1）.txt。"]
)
def test_list_with_an_existing_fullwidth_name(workspace: Path, prompt: str) -> None:
    (workspace / "main.py（1）.txt").write_text("exact\n", encoding="utf-8")
    assert _find_potential_paths(prompt) == ["main.py", "main.py（1）.txt"]
