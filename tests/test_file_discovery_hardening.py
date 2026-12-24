"""Tests for active context file-discovery hardening.

Covers:
- get_mentioned_files() with symlink loops, unreadable parents, NotADirectoryError,
  and NUL-byte paths
- FileItem.content bounded reads, binary MIME/NUL rejection under permissive locales
- active_context.context_hook bounded reads, non-regular file (FIFO/dir) safety,
  and binary detection under permissive locales
- get_workspace_files() fallback in non-git workspaces under hidden ancestor dirs
"""

from __future__ import annotations

import builtins
import locale
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.context.selector.file_integration import FileItem
from gptme.context.selector.file_selector import get_workspace_files
from gptme.hooks.active_context import context_hook
from gptme.message import Message
from gptme.util.context import get_mentioned_files

requires_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX symlinks/permissions/FIFOs"
)


class TestGetMentionedFilesHardening:
    @requires_symlinks
    def test_symlink_loop_in_files_is_skipped(self, tmp_path: Path):
        good = tmp_path / "good.py"
        good.write_text("x = 1\n")
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)

        res = get_mentioned_files(
            [Message("user", "hi", files=[loop_a, good])], tmp_path
        )
        assert good.resolve() in res
        assert loop_a not in res

    @requires_symlinks
    def test_symlink_loop_skipped_and_missing_file_kept(self, tmp_path: Path):
        # Python >= 3.13 resolves a loop without raising; it must still be dropped.
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        missing = tmp_path / "gone.py"

        res = get_mentioned_files(
            [Message("user", "hi", files=[loop_a, loop_b, missing])], tmp_path
        )
        assert set(res) == {missing.resolve()}

    @requires_symlinks
    def test_symlink_loop_workspace_does_not_crash(self, tmp_path: Path):
        good = tmp_path / "good.py"
        good.write_text("x = 1\n")
        loop_a = tmp_path / "ws_a"
        loop_b = tmp_path / "ws_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)

        res = get_mentioned_files([Message("user", "hi", files=[good])], loop_a)
        assert good.resolve() in res

    @requires_symlinks
    def test_unresolvable_workspace_skips_relative_mention(self, tmp_path: Path):
        # A looping workspace symlink cannot be resolved. A relative mention must
        # not fall back to the process cwd and pick an unrelated file there.
        loop_a = tmp_path / "ws_a"
        loop_b = tmp_path / "ws_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        (tmp_path / "good.py").write_text("x = 1\n")

        res = get_mentioned_files(
            [Message("user", "hi", files=[Path("good.py")])], loop_a
        )
        assert res == {}

    @requires_symlinks
    def test_permission_error_in_file_score_does_not_crash(self, tmp_path: Path):
        if os.geteuid() == 0:
            pytest.skip("root bypasses chmod 000")
        good = tmp_path / "good.py"
        good.write_text("x = 1\n")
        locked = tmp_path / "locked"
        locked.mkdir()
        secret = locked / "secret.py"
        secret.write_text("x = 1\n")
        locked.chmod(0o000)
        try:
            res = get_mentioned_files(
                [Message("user", "hi", files=[secret, good])], tmp_path
            )
            assert good.resolve() in res
        finally:
            locked.chmod(0o755)

    def test_not_a_directory_error_does_not_crash(self, tmp_path: Path):
        good = tmp_path / "good.py"
        good.write_text("x = 1\n")
        impossible = good / "child.py"

        res = get_mentioned_files(
            [Message("user", "hi", files=[impossible, good])], tmp_path
        )
        assert good.resolve() in res

    def test_nul_byte_path_is_skipped(self, tmp_path: Path):
        good = tmp_path / "good.py"
        good.write_text("x = 1\n")
        bad = Path(f"{tmp_path}/bad\x00name.py")

        res = get_mentioned_files([Message("user", "hi", files=[bad, good])], tmp_path)
        assert good.resolve() in res
        assert len(res) == 1

    def test_deleted_mentioned_file_still_kept_with_zero_mtime(self, tmp_path: Path):
        missing = tmp_path / "deleted.py"
        res = get_mentioned_files([Message("user", "hi", files=[missing])], tmp_path)
        assert missing.resolve() in res
        assert res[missing.resolve()] == 1


class TestFileItemHardening:
    def test_large_file_read_is_capped(self, tmp_path: Path):
        big = tmp_path / "big.log"
        big.write_text("a" * 200_000)
        chars_read = [0]
        orig_open = Path.open

        def tracking_open(self: Path, *args, **kwargs):
            fh = orig_open(self, *args, **kwargs)
            if self == big:
                orig_read = fh.read

                def tracked_read(size=-1):
                    data = orig_read(size)
                    chars_read[0] += len(data)
                    return data

                fh.read = tracked_read
            return fh

        with patch.object(Path, "open", tracking_open):
            out = FileItem(big).content

        assert 0 < chars_read[0] <= 2001
        assert out.startswith("a" * 1000 + "...")
        assert "[File size: 200000 bytes]" in out

    def test_exact_threshold_not_truncated(self, tmp_path: Path):
        exact = tmp_path / "exact.txt"
        exact.write_text("x" * 2000)
        assert FileItem(exact).content == "x" * 2000

        over = tmp_path / "over.txt"
        over.write_text("x" * 2001)
        assert "[File size: 2001 bytes]" in FileItem(over).content

    def test_binary_png_rejected_under_cp1252(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "cp1252")
        png = tmp_path / "img.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x80\xff\xfe")

        assert FileItem(png).content == "<.png file>"

    def test_pdf_and_nul_bytes_rejected_under_utf8(self, tmp_path: Path):
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")
        assert FileItem(pdf).content == "<.pdf file>"

        nul_bin = tmp_path / "data.txt"
        nul_bin.write_bytes(b"HEADER\x00\x01\x02PAYLOAD")
        assert FileItem(nul_bin).content == "<.txt file>"


class TestActiveContextHookHardening:
    def test_large_file_read_is_capped_before_skip(self, tmp_path: Path):
        big = tmp_path / "huge.txt"
        big.write_text("b" * 300_000)
        chars_read = [0]
        orig_path_open = Path.open
        orig_builtin_open = builtins.open

        def wrap_fh(fh):
            orig_read = fh.read

            def tracked_read(size=-1):
                data = orig_read(size)
                chars_read[0] += len(data)
                return data

            fh.read = tracked_read
            return fh

        def tracking_path_open(self: Path, *args, **kwargs):
            fh = orig_path_open(self, *args, **kwargs)
            return wrap_fh(fh) if self == big else fh

        def tracking_builtin_open(file, *args, **kwargs):
            fh = orig_builtin_open(file, *args, **kwargs)
            try:
                if Path(file) == big:
                    return wrap_fh(fh)
            except TypeError:
                pass
            return fh

        with (
            patch("gptme.util.context.use_fresh_context", return_value=True),
            patch(
                "gptme.hooks.active_context.select_relevant_files", return_value=[big]
            ),
            patch("gptme.hooks.active_context.git_status", return_value=None),
            patch.object(Path, "open", tracking_path_open),
            patch("builtins.open", tracking_builtin_open),
        ):
            msgs = list(context_hook([Message("user", "hi")], workspace=tmp_path))

        assert msgs == []
        assert 0 < chars_read[0] <= 100_001

    @requires_symlinks
    def test_fifo_is_skipped_without_hanging(self, tmp_path: Path):
        fifo = tmp_path / "pipe.fifo"
        os.mkfifo(fifo)
        code = (
            "from pathlib import Path\n"
            "from unittest.mock import patch\n"
            "from gptme.hooks.active_context import context_hook\n"
            "from gptme.message import Message\n"
            f"ws = Path({str(tmp_path)!r})\n"
            f"fifo = Path({str(fifo)!r})\n"
            "with (\n"
            "    patch('gptme.util.context.use_fresh_context', return_value=True),\n"
            "    patch('gptme.hooks.active_context.select_relevant_files', return_value=[fifo]),\n"
            "    patch('gptme.hooks.active_context.git_status', return_value=None),\n"
            "):\n"
            "    msgs = list(context_hook([Message('user', 'hi')], workspace=ws))\n"
            "assert msgs == []\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
            env={**os.environ},
        )
        assert res.returncode == 0, res.stderr

    @requires_symlinks
    def test_unreadable_selected_file_is_skipped_not_fatal(self, tmp_path: Path):
        if os.geteuid() == 0:
            pytest.skip("root bypasses chmod 000")
        good = tmp_path / "good.py"
        good.write_text("x = 1\n")
        locked = tmp_path / "locked"
        locked.mkdir()
        secret = locked / "secret.py"
        secret.write_text("x = 2\n")
        locked.chmod(0o000)
        try:
            with (
                patch("gptme.util.context.use_fresh_context", return_value=True),
                patch(
                    "gptme.hooks.active_context.select_relevant_files",
                    return_value=[secret, good],
                ),
                patch("gptme.hooks.active_context.git_status", return_value=None),
            ):
                msgs = list(context_hook([Message("user", "hi")], workspace=tmp_path))
        finally:
            locked.chmod(0o755)

        assert len(msgs) == 1
        assert isinstance(msgs[0], Message)
        assert "x = 1" in msgs[0].content
        assert "x = 2" not in msgs[0].content

    def test_binary_files_marked_under_cp1252_and_utf8(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "cp1252")
        png = tmp_path / "img.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x80\xff\xfe")
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")
        nul_bin = tmp_path / "data.txt"
        nul_bin.write_bytes(b"HEADER\x00\x01\x02PAYLOAD")

        with (
            patch("gptme.util.context.use_fresh_context", return_value=True),
            patch(
                "gptme.hooks.active_context.select_relevant_files",
                return_value=[png, pdf, nul_bin],
            ),
            patch("gptme.hooks.active_context.git_status", return_value=None),
        ):
            msgs = list(context_hook([Message("user", "hi")], workspace=tmp_path))

        assert len(msgs) == 1
        assert isinstance(msgs[0], Message)
        assert msgs[0].content.count("<binary file>") == 3
        assert "\x00" not in msgs[0].content
        assert "%PDF-1.4" not in msgs[0].content


class TestGetWorkspaceFilesHiddenAncestor:
    def test_non_git_workspace_under_hidden_dir_discovers_files(self, tmp_path: Path):
        ws = tmp_path / ".hidden_parent" / "project"
        ws.mkdir(parents=True)
        app = ws / "app.py"
        app.write_text("print(1)\n")
        nested = ws / "src" / "mod.py"
        nested.parent.mkdir()
        nested.write_text("x = 2\n")
        dotfile = ws / ".env"
        dotfile.write_text("SECRET=1\n")
        dotdir_file = ws / ".cache" / "x.py"
        dotdir_file.parent.mkdir()
        dotdir_file.write_text("y = 3\n")

        found = get_workspace_files(ws)
        assert app.resolve() in found
        assert nested.resolve() in found
        assert dotfile.resolve() not in found
        assert dotdir_file.resolve() not in found
