"""Attachment snapshot hashes are keyed as ``files`` persist (gptme/gptme#5991)."""

import json
from pathlib import Path

from gptme.logmanager import LogManager
from gptme.message import Message


def _symlinked_attachment(tmp_path: Path) -> tuple[Path, Path]:
    """An attachment reached through a symlinked directory, like macOS /tmp."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "proj"
    link.symlink_to(real, target_is_directory=True)
    attachment = link / "notes.txt"
    attachment.write_text("VERSION 1 (attached)\n")
    return attachment, real / "notes.txt"


def test_symlinked_attachment_snapshot_survives_reload(tmp_path: Path):
    """#5991: the hash is keyed as files persist (resolved), so reload finds it."""
    from gptme.util.context import embed_attached_file_content

    attachment, resolved = _symlinked_attachment(tmp_path)
    logdir = tmp_path / "conversation"
    manager = LogManager.load(logdir, create=True, lock=False)
    manager.append(Message("user", "look at this", files=[attachment], quiet=True))
    assert set(manager.log[-1].file_hashes) == {str(resolved)}
    # Same session: the message still carries the path as typed.
    assert "VERSION 1" in embed_attached_file_content(manager.log[-1]).content

    attachment.write_text("VERSION 2 (edited later)\n")
    reloaded = LogManager.load(logdir, lock=False)
    msg = reloaded.log[-1]
    assert msg.files == [resolved]
    assert set(msg.file_hashes) == {str(resolved)}
    rendered = embed_attached_file_content(msg).content
    assert "VERSION 1" in rendered
    assert "VERSION 2" not in rendered


def test_reload_recovers_attachment_hash_from_unresolved_legacy_key(tmp_path: Path):
    """A log written before #5991 keyed the attach-time hash by the typed path.

    Its first reload then snapshotted the edited file under the resolved key.
    Loading adopts the attach-time hash, so the attached version is sent again.
    """
    from gptme.util.context import embed_attached_file_content
    from gptme.util.file_storage import store_file

    attachment, resolved = _symlinked_attachment(tmp_path)
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    attached_hash, _ = store_file(logdir, attachment)
    attachment.write_text("VERSION 2 (edited later)\n")
    wrong_hash, _ = store_file(logdir, attachment)
    row = Message(
        "user",
        "look at this",
        files=[attachment],
        file_hashes={str(attachment): attached_hash, str(resolved): wrong_hash},
    ).to_dict()
    (logdir / "conversation.jsonl").write_text(json.dumps(row) + "\n")

    msg = LogManager.load(logdir, lock=False).log[-1]
    assert msg.file_hashes[str(resolved)] == attached_hash
    rendered = embed_attached_file_content(msg).content
    assert "VERSION 1" in rendered
    assert "VERSION 2" not in rendered


def test_file_symlink_with_other_suffix_keeps_attached_version(tmp_path: Path):
    """A link stored as ``<hash>.txt`` is found when reloaded as its ``.md`` target."""
    from gptme.util.context import embed_attached_file_content

    target = tmp_path / "notes.md"
    target.write_text("VERSION 1 (attached)\n")
    link = tmp_path / "notes.txt"
    link.symlink_to(target)
    logdir = tmp_path / "conversation"
    manager = LogManager.load(logdir, create=True, lock=False)
    manager.append(Message("user", "look at this", files=[link], quiet=True))
    attached_hash = manager.log[-1].file_hashes[str(target)]

    target.write_text("VERSION 2 (edited later)\n")
    msg = LogManager.load(logdir, lock=False).log[-1]
    assert msg.file_hashes[str(target)] == attached_hash
    rendered = embed_attached_file_content(msg).content
    assert "VERSION 1" in rendered
    assert "VERSION 2" not in rendered


def test_symlink_loop_attachment_does_not_break_load_or_render(tmp_path: Path):
    """An attachment that became a symlink loop is skipped, not fatal."""
    from gptme.util.context import embed_attached_file_content

    loop_a = tmp_path / "a.txt"
    loop_b = tmp_path / "b.txt"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    row = {"role": "user", "content": "see file", "files": [str(loop_a)]}
    (logdir / "conversation.jsonl").write_text(json.dumps(row) + "\n")

    manager = LogManager.load(logdir, lock=False)
    msg = manager.log[-1]
    assert msg.file_hashes == {}
    embed_attached_file_content(msg)
    manager.append(Message("user", "again", files=[loop_a], quiet=True))
