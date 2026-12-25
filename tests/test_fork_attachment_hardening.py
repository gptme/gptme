"""Tests for path traversal, symlink escape, and non-regular file hardening in fork.py."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_chats import chats_fork
from gptme.logmanager import Log
from gptme.logmanager.fork import copy_logdir_tree, copy_messages_for_fork
from gptme.message import Message

_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")


def test_relative_traversal_does_not_read_or_overwrite_outside_logdir(
    tmp_path: Path,
) -> None:
    """attachments/../../secret.txt must not read outside source or write outside dest."""
    src = tmp_path / "a" / "src"
    dst = tmp_path / "b" / "dst"
    (src / "attachments").mkdir(parents=True)
    (tmp_path / "a" / "secret.txt").write_text("SECRET_A", encoding="utf-8")
    (tmp_path / "b").mkdir(parents=True)
    (tmp_path / "b" / "secret.txt").write_text("SAFE_B", encoding="utf-8")

    msg = Message("user", "x", files=[Path("attachments/../../secret.txt")])
    copied = copy_messages_for_fork([msg], src, dst)

    assert (tmp_path / "b" / "secret.txt").read_text(encoding="utf-8") == "SAFE_B"
    assert copied[0].files == [Path("attachments/../../secret.txt")]


def test_absolute_lexical_traversal_does_not_read_or_overwrite_outside_logdir(
    tmp_path: Path,
) -> None:
    """source_attachments / '../../secret.txt' must not bypass relative_to."""
    src = tmp_path / "a" / "src"
    dst = tmp_path / "b" / "dst"
    (src / "attachments").mkdir(parents=True)
    (tmp_path / "a" / "secret.txt").write_text("SECRET_A", encoding="utf-8")
    (tmp_path / "b").mkdir(parents=True)
    (tmp_path / "b" / "secret.txt").write_text("SAFE_B", encoding="utf-8")

    evil = src / "attachments" / ".." / ".." / "secret.txt"
    msg = Message("user", "x", files=[evil])
    copied = copy_messages_for_fork([msg], src, dst)

    assert (tmp_path / "b" / "secret.txt").read_text(encoding="utf-8") == "SAFE_B"
    assert copied[0].files == [evil]


def test_bare_attachments_reference_does_not_copy_unreferenced_files(
    tmp_path: Path,
) -> None:
    """Bare Path('attachments') must not trigger a full directory copy."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "attachments").mkdir(parents=True)
    (src / "attachments" / "unreferenced.txt").write_text("secret", encoding="utf-8")

    msg = Message("user", "x", files=[Path("attachments")])
    copy_messages_for_fork([msg], src, dst)

    assert not (dst / "attachments" / "unreferenced.txt").exists()


@_POSIX_ONLY
def test_symlink_escape_attachment_file_is_not_copied(tmp_path: Path) -> None:
    """A symlink inside attachments/ pointing outside must not be dereferenced."""
    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE_SECRET", encoding="utf-8")
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "attachments").mkdir(parents=True)
    (src / "attachments" / "link.txt").symlink_to(outside)

    (src / "files").mkdir()
    (src / "files" / "aaaa1111.txt").write_text("snapshot", encoding="utf-8")

    msg = Message(
        "user",
        "x",
        files=[Path("attachments/link.txt")],
        file_hashes={"attachments/link.txt": "aaaa1111"},
    )
    copied = copy_messages_for_fork([msg], src, dst)

    assert not os.path.lexists(dst / "attachments" / "link.txt")
    # No dangling reference to the skipped file, not even with a snapshot.
    assert copied[0].files == []
    assert copied[0].file_hashes == {}
    assert not (dst / "files").exists()


@_POSIX_ONLY
def test_symlink_escape_and_loop_inside_attached_dir_are_skipped(
    tmp_path: Path,
) -> None:
    """An attached subdirectory copies regular files but skips symlinks and loops."""
    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE_SECRET", encoding="utf-8")
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    sub = src / "attachments" / "bundle"
    sub.mkdir(parents=True)
    (sub / "ok.txt").write_text("OK", encoding="utf-8")
    (sub / "escape.txt").symlink_to(outside)
    (sub / "loop_a").symlink_to(sub / "loop_b")
    (sub / "loop_b").symlink_to(sub / "loop_a")

    msg = Message("user", "x", files=[Path("attachments/bundle")])
    copy_messages_for_fork([msg], src, dst)

    assert (dst / "attachments" / "bundle" / "ok.txt").read_text(
        encoding="utf-8"
    ) == "OK"
    # lexists: a copied loop or dangling link would pass a plain exists() check
    assert not os.path.lexists(dst / "attachments" / "bundle" / "escape.txt")
    assert not os.path.lexists(dst / "attachments" / "bundle" / "loop_a")


@_POSIX_ONLY
def test_symlinked_attachments_root_is_refused(tmp_path: Path) -> None:
    """A symlinked attachments/ directory itself must not be traversed."""
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("SECRET", encoding="utf-8")
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "attachments").symlink_to(outside_dir)

    msg = Message("user", "x", files=[Path("attachments/secret.txt")])
    copy_messages_for_fork([msg], src, dst)

    assert not (dst / "attachments" / "secret.txt").exists()


@_POSIX_ONLY
def test_fifo_and_socket_attachments_are_skipped_without_hanging_or_crashing(
    tmp_path: Path,
) -> None:
    """FIFOs and Unix sockets in attachments/ or attached subdirs must be skipped."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    sub = src / "attachments" / "bundle"
    sub.mkdir(parents=True)
    (sub / "ok.txt").write_text("OK", encoding="utf-8")
    os.mkfifo(src / "attachments" / "pipe")
    os.mkfifo(sub / "nested_pipe")

    sock_path = src / "attachments" / "s.sock"
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.bind(str(sock_path))
        msg = Message(
            "user",
            "x",
            files=[
                Path("attachments/pipe"),
                Path("attachments/s.sock"),
                Path("attachments/bundle"),
            ],
        )
        copy_messages_for_fork([msg], src, dst)
    finally:
        s.close()

    assert not (dst / "attachments" / "pipe").exists()
    assert not (dst / "attachments" / "s.sock").exists()
    assert not (dst / "attachments" / "bundle" / "nested_pipe").exists()
    assert (dst / "attachments" / "bundle" / "ok.txt").read_text(
        encoding="utf-8"
    ) == "OK"


@_POSIX_ONLY
def test_snapshot_copies_refuse_symlink_escape_fifo_and_symlinked_files_root(
    tmp_path: Path,
) -> None:
    """Snapshot copies in files/ must refuse escaping symlinks, FIFOs, and symlinked root."""
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET", encoding="utf-8")
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "files").mkdir(parents=True)
    (src / "files" / "aaaa1111.txt").symlink_to(outside)
    os.mkfifo(src / "files" / "bbbb2222.txt")
    (src / "files" / "cccc3333.txt").write_text("GOOD", encoding="utf-8")

    msg = Message(
        "user",
        "x",
        files=[Path("/tmp/a.txt"), Path("/tmp/b.txt"), Path("/tmp/c.txt")],
        file_hashes={
            "/tmp/a.txt": "aaaa1111",
            "/tmp/b.txt": "bbbb2222",
            "/tmp/c.txt": "cccc3333",
        },
    )
    copied = copy_messages_for_fork([msg], src, dst)

    assert not (dst / "files" / "aaaa1111.txt").exists()
    assert not (dst / "files" / "bbbb2222.txt").exists()
    assert (dst / "files" / "cccc3333.txt").read_text(encoding="utf-8") == "GOOD"
    assert copied[0].file_hashes == {"/tmp/c.txt": "cccc3333"}

    # Symlinked files/ root must also be refused
    src2 = tmp_path / "src2"
    dst2 = tmp_path / "dst2"
    src2.mkdir()
    outside_files = tmp_path / "outside_files"
    outside_files.mkdir()
    (outside_files / "dddd4444.txt").write_text("OUTSIDE", encoding="utf-8")
    (src2 / "files").symlink_to(outside_files)
    msg2 = Message(
        "user", "x", files=[Path("/tmp/d.txt")], file_hashes={"/tmp/d.txt": "dddd4444"}
    )
    copied2 = copy_messages_for_fork([msg2], src2, dst2)
    assert not (dst2 / "files" / "dddd4444.txt").exists()
    assert copied2[0].file_hashes == {}


def test_failed_snapshot_copy_fails_the_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy error must reach the caller, which discards the incomplete fork."""
    src = tmp_path / "src"
    (src / "files").mkdir(parents=True)
    (src / "files" / "cccc3333.txt").write_text("GOOD", encoding="utf-8")
    msg = Message(
        "user", "x", files=[Path("/tmp/c.txt")], file_hashes={"/tmp/c.txt": "cccc3333"}
    )

    def denied(*args: object, **kwargs: object) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr("gptme.logmanager.fork.shutil.copy2", denied)
    with pytest.raises(PermissionError):
        copy_messages_for_fork([msg], src, tmp_path / "dst")


@_POSIX_ONLY
def test_symlinked_source_logdir_remaps_resolved_attachment_ref(
    tmp_path: Path,
) -> None:
    """Resolved attachment path under a symlinked logs_dir must still remap & copy."""
    real_logs = tmp_path / "real_logs"
    link_logs = tmp_path / "link_logs"
    src_real = real_logs / "src"
    (src_real / "attachments").mkdir(parents=True)
    note = src_real / "attachments" / "note.txt"
    note.write_text("hello", encoding="utf-8")
    link_logs.symlink_to(real_logs)

    src_via_link = link_logs / "src"
    dst = link_logs / "dst"
    msg = Message("user", "x", files=[note.resolve()])
    copied = copy_messages_for_fork([msg], src_via_link, dst)

    assert copied[0].files == [dst / "attachments" / "note.txt"]
    assert (dst / "attachments" / "note.txt").read_text(encoding="utf-8") == "hello"


@_POSIX_ONLY
def test_cli_chats_fork_skips_fifo_and_symlink_in_attachments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gptme-util chats fork must skip FIFOs and symlinks in attachments/ and files/."""
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET", encoding="utf-8")
    logs_dir = tmp_path / "logs"
    src = logs_dir / "src"
    (src / "attachments").mkdir(parents=True)
    (src / "attachments" / "ok.txt").write_text("OK", encoding="utf-8")
    (src / "attachments" / "escape.txt").symlink_to(outside)
    os.mkfifo(src / "attachments" / "pipe")
    Log([Message("user", "hi"), Message("assistant", "hello")]).write_jsonl(
        src / "conversation.jsonl"
    )
    monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

    result = CliRunner().invoke(
        chats_fork, ["src", "--at-turn", "1", "--name", "forked"]
    )

    assert result.exit_code == 0, result.output
    fork_att = logs_dir / "forked" / "attachments"
    assert (fork_att / "ok.txt").read_text(encoding="utf-8") == "OK"
    assert not (fork_att / "escape.txt").exists()
    assert not (fork_att / "pipe").exists()


@_POSIX_ONLY
def test_copy_logdir_tree_refuses_symlinked_root(tmp_path: Path) -> None:
    """copy_logdir_tree must refuse a symlinked root directory."""
    from gptme.logmanager.fork import copy_logdir_tree

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET", encoding="utf-8")
    link = tmp_path / "attachments"
    link.symlink_to(outside)
    dst = tmp_path / "dst_attachments"

    copy_logdir_tree(link, dst)
    assert not dst.exists()


@_POSIX_ONLY
@pytest.mark.parametrize("files_already_copied", [True, False], ids=["cli", "server"])
def test_attachment_below_an_internal_directory_link_is_kept(
    tmp_path: Path, files_already_copied: bool
) -> None:
    """The tree copy skips the link, but the image behind it must not go missing."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "attachments" / "real").mkdir(parents=True)
    dst.mkdir()
    (src / "attachments" / "real" / "image.png").write_bytes(b"png")
    (src / "attachments" / "bundle").symlink_to("real")
    if files_already_copied:
        copy_logdir_tree(src / "attachments", dst / "attachments")

    (msg,) = copy_messages_for_fork(
        [Message("user", "x", files=[src / "attachments" / "bundle" / "image.png"])],
        src,
        dst,
        files_already_copied=files_already_copied,
    )

    kept = dst / "attachments" / "bundle" / "image.png"
    assert msg.files == [kept]
    assert kept.read_bytes() == b"png"
    assert not kept.parent.is_symlink()
