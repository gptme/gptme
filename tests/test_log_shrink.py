"""No-op saves preserve concurrent growth but repair a shortened transcript."""

from pathlib import Path

import pytest

from gptme.logmanager import LogManager
from gptme.logmanager.manager import Log
from gptme.message import Message


@pytest.mark.parametrize("partial", [False, True])
def test_unchanged_log_repairs_truncated_file(tmp_path: Path, partial: bool) -> None:
    path = tmp_path / "conversation.jsonl"
    Log([Message("user", "one"), Message("assistant", "two")]).write_jsonl(path)
    original = path.read_bytes()
    log = Log.read_jsonl(path)
    path.write_bytes(original[: len(original) // 2] if partial else b"")

    log.write_jsonl(path, append=True)

    assert path.read_bytes() == original


@pytest.mark.parametrize("branch", ["main", "dev"])
@pytest.mark.parametrize("operation", ["undo", "edit"])
def test_inactive_branch_preserves_concurrent_shortening(
    tmp_path: Path, branch: str, operation: str
) -> None:
    setup = LogManager(logdir=tmp_path, lock=False)
    setup.append(Message("user", "one"))
    setup.append(Message("assistant", "two"))
    setup.branch("dev")
    setup.write()
    stale = LogManager.load(
        tmp_path, branch="dev" if branch == "main" else "main", lock=False
    )
    editor = LogManager.load(tmp_path, branch=branch, lock=False)
    if operation == "undo":
        editor.undo(quiet=True)
    else:
        editor.edit([Message("user", "edited")])
    path = (
        tmp_path / "conversation.jsonl"
        if branch == "main"
        else tmp_path / "branches" / "dev.jsonl"
    )
    saved = path.read_bytes()

    stale.append(Message("user", "unrelated append"))

    assert path.read_bytes() == saved


@pytest.mark.parametrize("legacy_attachment", [False, True])
def test_noop_log_preserves_replaced_shorter_file(
    tmp_path: Path, legacy_attachment: bool
) -> None:
    path = tmp_path / "conversation.jsonl"
    attachment = tmp_path / "notes.txt"
    attachment.write_text("original bytes")
    Log(
        [
            Message("user", "one", files=[attachment] if legacy_attachment else []),
            Message("assistant", "two"),
        ]
    ).write_jsonl(path)
    manager = LogManager.load(tmp_path, lock=False)
    Log([Message("user", "replacement")]).write_jsonl(path)
    saved = path.read_bytes()

    manager.write()

    assert path.read_bytes() == saved


def test_inactive_branch_repairs_truncated_file(tmp_path: Path) -> None:
    manager = LogManager(logdir=tmp_path, lock=False)
    manager.append(Message("user", "one"))
    manager.branch("dev")
    manager.append(Message("assistant", "two"))
    manager = LogManager.load(tmp_path, branch="dev", lock=False)
    path = tmp_path / "conversation.jsonl"
    original = path.read_bytes()
    path.write_bytes(b"")

    manager.write()

    assert path.read_bytes() == original
