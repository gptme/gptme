"""An edit attempt that loses the drift check must not publish its lineage
marker (gptme/gptme#6364 item 4).

The marker sidecar is shared by every writer of the transcript. If another
manager replaces the transcript after our ``before`` stat, our marker write
cannot inherit that writer's ancestry (the file is no longer the one we
loaded), so it overwrites the other writer's fresh marker. When every retry
then loses the drift check too, the other writer's edit stays on disk with a
marker that does not describe it, and a stale writer rewrites over the edit.
"""

import json
import os
from pathlib import Path

import pytest

import gptme.logmanager.manager as manager_module
from gptme.logmanager import Log
from gptme.message import Message


def _contents(path: Path) -> list[str]:
    return [
        json.loads(line)["content"]
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_drifted_edit_attempt_keeps_the_other_writers_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "conversation.jsonl"
    Log([Message("user", "prompt"), Message("assistant", "x")]).write_jsonl(path)
    stale = Log.read_jsonl(path)
    editor = Log.read_jsonl(path)
    other = [Log.read_jsonl(path)]

    real_fsync = os.fsync
    edits = iter(range(1, 10))
    busy = False

    def fsync_then_concurrent_edit(fd: int) -> None:
        # Another manager edits the transcript right after our temp file is
        # durable, i.e. after our ``before`` stat and before our replace.
        nonlocal busy
        real_fsync(fd)
        if busy:
            return
        busy = True
        try:
            content = f"other-{next(edits)}"
            other[0] = (
                other[0]
                .pop()
                .append(Message("assistant", content))
                .write_jsonl(path, append=True)
            )
        finally:
            busy = False

    monkeypatch.setattr(manager_module.os, "fsync", fsync_then_concurrent_edit)
    with pytest.raises(BlockingIOError):
        editor.pop().append(Message("assistant", "mine")).write_jsonl(path, append=True)
    monkeypatch.setattr(manager_module.os, "fsync", real_fsync)

    on_disk = _contents(path)
    assert on_disk[0] == "prompt" and on_disk[1].startswith("other-")
    # The stale writer must recognize the other manager's edit, not
    # rewrite the transcript from its own copy.
    stale.append(Message("user", "y")).write_jsonl(path, append=True)
    assert _contents(path) == [*on_disk, "y"]
