"""The menu a bare ``gptme`` shows before the first prompt."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.cli.conversation_picker import pick_log


def make_convs(logs: Path, count: int) -> None:
    for i in range(count):
        conv = logs / f"conv-{i:03d}"
        conv.mkdir(parents=True)
        (conv / "conversation.jsonl").write_text(
            '{"role": "user", "content": "hi", "timestamp": "2026-01-01T00:00:00"}\n'
        )


@pytest.fixture
def logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "logs"
    path.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(path))
    return path


@pytest.fixture
def menus(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Fake the ``pick`` menu: record what is offered and choose the last entry once."""
    shown: list[list[str]] = []

    def pick(options, title):
        shown.append(options)
        index = len(options) - 1 if len(shown) == 1 else 0
        return options[index], index

    monkeypatch.setitem(sys.modules, "pick", SimpleNamespace(pick=pick))
    return shown


def test_no_menu_without_conversations(logs, menus):
    logdir = pick_log()

    assert menus == []
    assert logdir.parent == logs


def test_no_load_more_when_everything_is_listed(logs, menus):
    make_convs(logs, 2)

    logdir = pick_log(limit=2)

    assert len(menus) == 1
    assert menus[0][0] == "New conversation"
    assert len(menus[0]) == 3
    # the last entry is a conversation, so choosing it opens it
    assert logdir.name.startswith("conv-")


def test_load_more_lists_the_rest(logs, menus):
    make_convs(logs, 3)

    pick_log(limit=2)

    assert menus[0][-1] == "Load more"
    assert len(menus[0]) == 4
    assert "Load more" not in menus[1]
    assert len(menus[1]) == 4


@pytest.mark.parametrize(
    ("answers", "opens_listed"),
    [
        ([""], False),
        (["0"], False),
        (["1"], True),
        # not on the list: ask again
        (["x", "-1", "99", "2", " 1 "], True),
    ],
)
def test_numbered_menu_without_pick(logs, monkeypatch, answers, opens_listed):
    """On Windows ``pick`` is not installed, so the menu asks for a number."""
    make_convs(logs, 1)
    monkeypatch.setitem(sys.modules, "pick", None)
    left = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _: next(left))

    logdir = pick_log()

    assert list(left) == []
    assert (logdir.name == "conv-000") is opens_listed
