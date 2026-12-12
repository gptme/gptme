"""Regression coverage for retrying failed transcript writes."""

from pathlib import Path

import pytest

from gptme.logmanager import Log
from gptme.message import Message


@pytest.mark.parametrize("unsaved_count", [1, 2])
def test_write_jsonl_retry_after_undo_does_not_resurrect_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsaved_count: int
):
    """A failed post-replace sync must not undo another manager's undo on retry.

    Another manager replaces the file with a shorter history (it undid ``x``).
    Our rebased write lands, but ``sync_directory`` raises afterwards, so our
    cursor still holds the stale ``[p, x]`` prefix plus the unsaved suffix. The
    retry must accept the on-disk prefix followed by that suffix (which may be
    longer than ``persisted``) instead of rewriting ``[p, x, ...]`` and
    resurrecting ``x``.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    prompt = Message("user", "p")
    undone = Message("assistant", "x")
    unsaved = [Message("user", f"y{index}") for index in range(unsaved_count)]
    stale = Log([prompt, undone]).write_jsonl(jsonl_file, append=True)

    # Another manager undoes ``x`` by atomically replacing the file.
    Log([prompt]).write_jsonl(jsonl_file)
    for message in unsaved:
        stale = stale.append(message)

    failures: list[Path] = []

    def fail_sync_once(path: Path) -> None:
        if not failures:
            failures.append(path)
            raise OSError("injected directory I/O failure")

    monkeypatch.setattr("gptme.logmanager.manager.sync_directory", fail_sync_once)
    with pytest.raises(OSError, match="injected directory I/O failure"):
        stale.write_jsonl(jsonl_file, append=True)

    # The caller keeps its pre-write cursor; retry after the failed barrier.
    recovered = stale.write_jsonl(jsonl_file, append=True)

    expected = ["p", *(message.content for message in unsaved)]
    assert [m.content for m in Log.read_jsonl(jsonl_file)] == expected
    assert [m.content for m in recovered.messages] == expected
    assert failures == [jsonl_file.parent]
