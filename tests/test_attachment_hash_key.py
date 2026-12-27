"""Attachment snapshot hashes are keyed as ``files`` persist (gptme/gptme#5991)."""

import json
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("delete_original", [False, True])
def test_retargeted_legacy_alias_does_not_override_other_attachment(
    tmp_path: Path, delete_original: bool
):
    """A legacy alias that now resolves to a different attached file is not adopted.

    The message attached ``link.txt -> a.txt`` and ``b.txt`` directly. If the
    link is retargeted to ``b.txt`` before reload, present-day resolution makes
    the link's hash look like an alias of ``b.txt``. ``a.txt`` has no hash of
    its own, so the link's hash is accounted for by ``a.txt``; ``b.txt`` keeps
    the hash it was attached with.
    """
    from gptme.util.context import embed_attached_file_content
    from gptme.util.file_storage import store_file

    a = tmp_path / "a.txt"
    a.write_text("A CONTENT\n")
    b = tmp_path / "b.txt"
    b.write_text("B CONTENT\n")
    link = tmp_path / "link.txt"
    link.symlink_to(a)
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    a_hash, _ = store_file(logdir, link)
    b_hash, _ = store_file(logdir, b)
    row = Message(
        "user",
        "look at these",
        files=[link, b],
        file_hashes={str(link): a_hash, str(b): b_hash},
    ).to_dict()
    assert row["files"] == [str(a), str(b)]
    (logdir / "conversation.jsonl").write_text(json.dumps(row) + "\n")

    link.unlink()
    link.symlink_to(b)
    if delete_original:
        a.unlink()
    msg = LogManager.load(logdir, lock=False).log[-1]
    assert msg.file_hashes[str(b)] == b_hash
    rendered = embed_attached_file_content(msg).content
    assert "B CONTENT" in rendered


def test_two_legacy_aliases_are_both_adopted(tmp_path: Path):
    """Two symlinked attachments from a pre-#5991 log each keep their own hash."""
    from gptme.util.file_storage import store_file

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "proj"
    link.symlink_to(real, target_is_directory=True)
    x, y = link / "x.txt", link / "y.txt"
    x.write_text("X VERSION 1\n")
    y.write_text("Y VERSION 1\n")
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    x_hash, _ = store_file(logdir, x)
    y_hash, _ = store_file(logdir, y)
    x.write_text("X VERSION 2\n")
    y.write_text("Y VERSION 2\n")
    x_wrong, _ = store_file(logdir, x)
    y_wrong, _ = store_file(logdir, y)
    real_x, real_y = real / "x.txt", real / "y.txt"
    row = Message(
        "user",
        "look at these",
        files=[x, y],
        file_hashes={
            str(x): x_hash,
            str(y): y_hash,
            str(real_x): x_wrong,
            str(real_y): y_wrong,
        },
    ).to_dict()
    (logdir / "conversation.jsonl").write_text(json.dumps(row) + "\n")

    msg = LogManager.load(logdir, lock=False).log[-1]
    assert msg.file_hashes[str(real_x)] == x_hash
    assert msg.file_hashes[str(real_y)] == y_hash


def test_missing_attachment_blocks_ambiguous_legacy_alias_repair(tmp_path: Path):
    """A missing attachment may own the alias, so keep the resolved hash instead."""
    from gptme.util.file_storage import store_file

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "proj"
    link.symlink_to(real, target_is_directory=True)
    x = link / "x.txt"
    x.write_text("X VERSION 1\n")
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    x_hash, _ = store_file(logdir, x)
    x.write_text("X VERSION 2\n")
    x_wrong, _ = store_file(logdir, x)
    missing = tmp_path / "missing.txt"
    real_x = real / "x.txt"
    row = Message(
        "user",
        "look at these",
        files=[x, missing],
        file_hashes={str(x): x_hash, str(real_x): x_wrong},
    ).to_dict()
    (logdir / "conversation.jsonl").write_text(json.dumps(row) + "\n")

    msg = LogManager.load(logdir, lock=False).log[-1]
    assert msg.file_hashes[str(real_x)] == x_wrong


def test_inaccessible_attachment_does_not_break_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An inaccessible unhashed attachment must not stop loading other files."""
    from gptme.util.context import embed_attached_file_content
    from gptme.util.file_storage import store_file

    blocked = tmp_path / "blocked.txt"
    blocked.write_text("BLOCKED CONTENT\n")
    readable = tmp_path / "readable.txt"
    readable.write_text("ATTACHED VERSION\n")
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    digest, _ = store_file(logdir, readable)
    row = Message(
        "user",
        "look at these",
        files=[blocked, readable],
        file_hashes={str(readable): digest},
    ).to_dict()
    (logdir / "conversation.jsonl").write_text(json.dumps(row) + "\n")
    readable.write_text("EDITED VERSION\n")
    original_is_file = Path.is_file

    def is_file(path: Path) -> bool:
        if path == blocked:
            raise PermissionError("attachment directory is not searchable")
        return original_is_file(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    msg = LogManager.load(logdir, lock=False).log[-1]
    assert str(blocked) not in msg.file_hashes
    assert msg.file_hashes[str(readable)] == digest
    # Render only the accessible attachment; loading did not discard its snapshot.
    from dataclasses import replace

    rendered = embed_attached_file_content(replace(msg, files=[readable])).content
    assert "ATTACHED VERSION" in rendered
    assert "EDITED VERSION" not in rendered


def test_loading_many_attachments_resolves_each_stored_path_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A message with hundreds of files made every load take many seconds."""
    import gptme.logmanager.manager as manager_mod

    count = 40
    files = [tmp_path / f"file{i}.txt" for i in range(count)]
    for i, file in enumerate(files):
        file.write_text(f"content {i}\n")
    logdir = tmp_path / "conversation"
    manager = LogManager.load(logdir, create=True, lock=False)
    manager.append(Message("user", "look at these", files=[*files], quiet=True))

    calls = 0
    original = manager_mod.attachment_hash_key

    def counted(path: Path) -> str:
        nonlocal calls
        calls += 1
        return original(path)

    monkeypatch.setattr(manager_mod, "attachment_hash_key", counted)
    msg = LogManager.load(logdir, lock=False).log[-1]
    assert len(msg.file_hashes) == count
    # A few per file. Comparing every file with every stored path is count**2.
    assert 0 < calls <= 10 * count
