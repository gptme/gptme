"""A same-count edit merged with a concurrent tail must survive the original
writer's next stale append (gptme/gptme#6138, finding r4933858477 on #6273)."""

import json
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.message import Message


def _contents(path: Path) -> list[str]:
    return [json.loads(line)["content"] for line in path.read_text().splitlines()]


@pytest.mark.parametrize(
    "api", ["manager.edit(list)", "manager.edit(Log)", "Log.write_jsonl"]
)
def test_same_count_edit_merged_with_concurrent_tail(tmp_path: Path, api: str):
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    writer.append(Message("user", "c"))

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    if api == "manager.edit(list)":
        editor.edit(rows)
    elif api == "manager.edit(Log)":
        editor.edit(Log(rows))
    else:
        editor.log = editor.log.pop().pop().append(rows[0]).append(rows[1])
        editor.write()
    assert _contents(path) == ["a longer edit", "b", "c"]

    writer.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", "b", "c", "d"]


def test_edit_then_stale_append_keeps_edit(tmp_path: Path):
    """The issue's own repro: edit [a,b,c] then a stale writer appends d."""
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b"), Message("user", "c")],
        logdir=logdir,
        lock=False,
    ).write()
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)
    writer.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", "b", "c", "d"]
