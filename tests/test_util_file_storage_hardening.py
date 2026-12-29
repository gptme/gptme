"""Hardening tests for gptme.util.file_storage."""

from __future__ import annotations

import errno
import os
import threading
from pathlib import Path

import pytest

from gptme.logmanager.fork import copy_messages_for_fork
from gptme.message import Message
from gptme.util.file_storage import (
    compute_file_hash,
    get_stored_path,
    read_stored_content,
    store_file,
)


def _run_fifo_call(fn, fifo_path: Path, timeout: float = 1.0) -> tuple[str, object]:
    """Run fn(fifo_path) on a daemon thread and unblock the FIFO if it hangs."""
    outcome: dict[str, object] = {}

    def target() -> None:
        try:
            outcome["value"] = fn(fifo_path)
            outcome["status"] = "returned"
        except BaseException as exc:
            outcome["error"] = exc
            outcome["status"] = "raised"

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        try:
            wfd = os.open(fifo_path, os.O_WRONLY | os.O_NONBLOCK)
            os.close(wfd)
        except OSError:
            pass
        thread.join(1.0)
        return ("hung", None)
    return (str(outcome.get("status")), outcome.get("error", outcome.get("value")))


class TestGetStoredPathContainment:
    """Path traversal, glob injection, symlink escape, and non-regular file checks."""

    def test_rejects_relative_path_traversal_in_hash(self, tmp_path: Path) -> None:
        logdir = tmp_path / "conv"
        (logdir / "files").mkdir(parents=True)
        (logdir / "conversation.jsonl").write_text("private\n", encoding="utf-8")
        (tmp_path / "secret.txt").write_text("secret\n", encoding="utf-8")

        assert get_stored_path(logdir, "../conversation.jsonl") is None
        assert get_stored_path(logdir, "../../secret.txt") is None

    def test_rejects_absolute_path_in_hash(self, tmp_path: Path) -> None:
        logdir = tmp_path / "conv"
        (logdir / "files").mkdir(parents=True)
        secret = tmp_path / "secret.txt"
        secret.write_text("secret\n", encoding="utf-8")

        assert get_stored_path(logdir, str(secret)) is None

    @pytest.mark.parametrize(
        ("file_hash", "suffix"),
        [
            (".", "/../../secret.txt"),
            ("abc", "/../secret.txt"),
            ("abc", "\\..\\secret.txt"),
        ],
    )
    def test_rejects_path_traversal_in_suffix(
        self, tmp_path: Path, file_hash: str, suffix: str
    ) -> None:
        logdir = tmp_path / "conv"
        (logdir / "files").mkdir(parents=True)
        (tmp_path / "secret.txt").write_text("secret\n", encoding="utf-8")

        assert get_stored_path(logdir, file_hash, suffix) is None

    @pytest.mark.parametrize("pattern", ["*", "?", "[0-9a-f]*", "*.*"])
    def test_rejects_glob_metacharacters_in_hash(
        self, tmp_path: Path, pattern: str
    ) -> None:
        logdir = tmp_path / "conv"
        sample = tmp_path / "hello.py"
        sample.write_text("print('hi')\n", encoding="utf-8")
        store_file(logdir, sample)

        assert get_stored_path(logdir, pattern) is None

    @pytest.mark.parametrize("bad_hash", ["", ".", ".."])
    def test_rejects_empty_and_dot_hash(self, tmp_path: Path, bad_hash: str) -> None:
        logdir = tmp_path / "conv"
        (logdir / "files").mkdir(parents=True)

        assert get_stored_path(logdir, bad_hash) is None

    def test_rejects_nul_byte_in_hash_and_suffix(self, tmp_path: Path) -> None:
        logdir = tmp_path / "conv"
        (logdir / "files").mkdir(parents=True)

        assert get_stored_path(logdir, "abc\x00") is None
        assert get_stored_path(logdir, "abc", ".txt\x00") is None

    def test_rejects_symlink_escaping_files_dir(
        self, tmp_path: Path, requires_symlinks: None
    ) -> None:
        logdir = tmp_path / "conv"
        files_dir = logdir / "files"
        files_dir.mkdir(parents=True)
        secret = tmp_path / "secret.txt"
        secret.write_text("secret\n", encoding="utf-8")

        (files_dir / "deadbeef00000001.txt").symlink_to(secret)
        assert get_stored_path(logdir, "deadbeef00000001", ".txt") is None
        # Fallback scan must also reject the escaping symlink
        assert get_stored_path(logdir, "deadbeef00000001", ".py") is None

    def test_rejects_directory_in_files_dir(self, tmp_path: Path) -> None:
        logdir = tmp_path / "conv"
        files_dir = logdir / "files"
        files_dir.mkdir(parents=True)
        (files_dir / "deadbeef00000002.txt").mkdir()

        assert get_stored_path(logdir, "deadbeef00000002", ".txt") is None
        assert get_stored_path(logdir, "deadbeef00000002", ".py") is None

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
    def test_rejects_fifo_in_files_dir(self, tmp_path: Path) -> None:
        logdir = tmp_path / "conv"
        files_dir = logdir / "files"
        files_dir.mkdir(parents=True)
        os.mkfifo(files_dir / "deadbeef00000003.txt")

        assert get_stored_path(logdir, "deadbeef00000003", ".txt") is None
        assert get_stored_path(logdir, "deadbeef00000003", ".py") is None

    def test_rejects_symlink_loop_in_files_dir(
        self, tmp_path: Path, requires_symlinks: None
    ) -> None:
        logdir = tmp_path / "conv"
        files_dir = logdir / "files"
        files_dir.mkdir(parents=True)
        loop_a = files_dir / "deadbeef00000004.txt"
        loop_b = files_dir / "deadbeef00000005.txt"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)

        assert get_stored_path(logdir, "deadbeef00000004", ".txt") is None
        assert get_stored_path(logdir, "deadbeef00000004", ".py") is None

    def test_fallback_skips_escaping_symlink_and_finds_regular_file(
        self, tmp_path: Path, requires_symlinks: None
    ) -> None:
        logdir = tmp_path / "conv"
        sample = tmp_path / "hello.py"
        sample.write_text("print('hi')\n", encoding="utf-8")
        file_hash, stored_name = store_file(logdir, sample)

        secret = tmp_path / "secret.txt"
        secret.write_text("secret\n", encoding="utf-8")
        # Sorts lexicographically before .py
        (logdir / "files" / f"{file_hash}.aaa").symlink_to(secret)

        result = get_stored_path(logdir, file_hash, ".md")
        assert result is not None
        assert result.name == stored_name

    def test_symlinked_logdir_still_resolves_valid_stored_file(
        self, tmp_path: Path, requires_symlinks: None
    ) -> None:
        real_logdir = tmp_path / "real-conv"
        link_logdir = tmp_path / "link-conv"
        real_logdir.mkdir()
        link_logdir.symlink_to(real_logdir)

        sample = tmp_path / "hello.py"
        sample.write_text("print('hi')\n", encoding="utf-8")
        file_hash, stored_name = store_file(link_logdir, sample)

        result = get_stored_path(link_logdir, file_hash, ".py")
        assert result is not None
        assert result.name == stored_name


class TestNonRegularFileRejection:
    """FIFOs, character devices, directories, and end-to-end callers."""

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
    def test_compute_file_hash_rejects_fifo_without_blocking(
        self, tmp_path: Path
    ) -> None:
        fifo = tmp_path / "pipe.txt"
        os.mkfifo(fifo)

        status, detail = _run_fifo_call(compute_file_hash, fifo)
        assert status == "raised", f"Expected OSError, got {status}: {detail!r}"
        assert isinstance(detail, OSError)
        assert detail.errno == errno.EINVAL

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
    def test_store_file_rejects_fifo_without_blocking(self, tmp_path: Path) -> None:
        logdir = tmp_path / "conv"
        fifo = tmp_path / "pipe.txt"
        os.mkfifo(fifo)

        status, detail = _run_fifo_call(lambda p: store_file(logdir, p), fifo)
        assert status == "raised", f"Expected OSError, got {status}: {detail!r}"
        assert isinstance(detail, OSError)
        assert detail.errno == errno.EINVAL

    @pytest.mark.skipif(not Path("/dev/null").exists(), reason="/dev/null unavailable")
    def test_compute_file_hash_rejects_char_device(self) -> None:
        with pytest.raises(OSError, match="Not a regular file") as exc_info:
            compute_file_hash(Path("/dev/null"))
        assert exc_info.value.errno == errno.EINVAL

    def test_compute_file_hash_rejects_directory(self, tmp_path: Path) -> None:
        with pytest.raises(IsADirectoryError):
            compute_file_hash(tmp_path)

    def test_read_stored_content_rejects_traversal_and_symlink_escape(
        self, tmp_path: Path, requires_symlinks: None
    ) -> None:
        logdir = tmp_path / "conv"
        files_dir = logdir / "files"
        files_dir.mkdir(parents=True)
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP_SECRET\n", encoding="utf-8")
        (files_dir / "deadbeef00000009.txt").symlink_to(secret)

        assert read_stored_content(logdir, str(secret)) is None
        assert read_stored_content(logdir, "../../secret.txt") is None
        assert read_stored_content(logdir, "deadbeef00000009", ".txt") is None

    @pytest.mark.skipif(
        not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW (not on Windows)"
    )
    def test_read_stored_content_does_not_follow_a_link_swapped_in_after_validation(
        self, tmp_path: Path, requires_symlinks: None, monkeypatch
    ) -> None:
        """The path is validated, then opened again: a link put there in between must not be followed."""
        from gptme.util import file_storage

        logdir = tmp_path / "conv"
        files_dir = logdir / "files"
        files_dir.mkdir(parents=True)
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP_SECRET\n", encoding="utf-8")
        entry = files_dir / "deadbeef00000010.txt"
        entry.write_text("real\n", encoding="utf-8")

        def swap_after_validation(*args, **kwargs):
            validated = get_stored_path(*args, **kwargs)
            entry.unlink()
            entry.symlink_to(secret)
            return validated

        monkeypatch.setattr(file_storage, "get_stored_path", swap_after_validation)

        assert read_stored_content(logdir, "deadbeef00000010", ".txt") is None

    def test_get_stored_path_rejects_symlink_even_inside_files_dir(
        self, tmp_path: Path, requires_symlinks: None
    ) -> None:
        logdir = tmp_path / "conv"
        files_dir = logdir / "files"
        files_dir.mkdir(parents=True)
        (files_dir / "real.txt").write_text("x\n", encoding="utf-8")
        (files_dir / "deadbeef00000011.txt").symlink_to(files_dir / "real.txt")

        assert get_stored_path(logdir, "deadbeef00000011", ".txt") is None

    def test_fork_does_not_exfiltrate_traversed_file_hash(self, tmp_path: Path) -> None:
        source_logdir = tmp_path / "source"
        (source_logdir / "files").mkdir(parents=True)
        (source_logdir / "conversation.jsonl").write_text("private\n", encoding="utf-8")
        dest_logdir = tmp_path / "dest"
        dest_logdir.mkdir()

        msg = Message(
            "user",
            "hi",
            files=[Path("note.txt")],
            file_hashes={"note.txt": "../conversation.jsonl"},
        )
        copied = copy_messages_for_fork([msg], source_logdir, dest_logdir)

        assert not (dest_logdir / "files" / "conversation.jsonl").exists()
        assert copied[0].file_hashes == {}
