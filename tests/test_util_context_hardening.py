"""Hardening tests for gptme.util.context file reads, symlinks, and path handling."""

from __future__ import annotations

import errno
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gptme.message import Message
from gptme.util.context import (
    _is_too_broad_directory,
    _resolved_or_none,
    _resource_to_codeblock,
    embed_attached_file_content,
    file_to_display_path,
    get_mentioned_files,
    include_paths,
)

requires_posix_fifo = pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason="os.mkfifo not available"
)
requires_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="symlink semantics differ on Windows"
)


def _make_symlink_loop(tmp_path: Path) -> Path:
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    return loop_a


class TestNonRegularFileGuard:
    """FIFOs, character devices, and directories must never hang or be mislabeled."""

    @requires_posix_fifo
    def test_embed_check_modified_skips_fifo(self, tmp_path: Path):
        fifo = tmp_path / "pipe.txt"
        os.mkfifo(fifo)
        old_ts = datetime.now(tz=timezone.utc) - timedelta(minutes=5)
        msg = Message("user", "check pipe", files=[fifo], timestamp=old_ts)
        result = embed_attached_file_content(
            msg, workspace=tmp_path, check_modified=True
        )
        assert "<file was modified after message>" not in result.content
        # Provider readers call read_bytes(); a FIFO left in files would stall them
        assert fifo not in result.files
        assert "<not a regular file, contents not read>" in result.content

    def test_embed_leaves_placeholder_for_directory(self, tmp_path: Path):
        d = tmp_path / "somedir"
        d.mkdir()
        for check_modified in (False, True):
            msg = Message("user", "see dir", files=[d])
            result = embed_attached_file_content(
                msg, workspace=tmp_path, check_modified=check_modified
            )
            assert d not in result.files
            assert "<not a regular file, contents not read>" in result.content


class TestPathResolution:
    """``~`` in mentions, and symlink loops, which raise RuntimeError before Python 3.13."""

    def test_get_mentioned_files_expands_tilde(self, tmp_path: Path):
        msgs = [Message("user", "see home", files=[Path("~/example.txt")])]
        result = get_mentioned_files(msgs, tmp_path)
        expected = Path("~/example.txt").expanduser().resolve()
        assert expected in result

    @requires_symlinks
    def test_resolved_or_none_and_broad_dir_handle_symlink_loop(self, tmp_path: Path):
        loop = _make_symlink_loop(tmp_path)
        if sys.version_info < (3, 13):
            assert _resolved_or_none(loop) is None
            assert _is_too_broad_directory(loop) is True
        else:
            # 3.13+ returns the loop path; the next fs call raises ELOOP.
            assert _resolved_or_none(loop) is not None
            assert isinstance(_is_too_broad_directory(loop), bool)


class TestFileToDisplayPathSymlinks:
    """file_to_display_path should handle symlinked workspaces without losing symlink names."""

    @requires_symlinks
    def test_symlinked_workspace_with_real_file_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        real_ws = tmp_path / "real_ws"
        (real_ws / "src").mkdir(parents=True)
        target = real_ws / "src" / "app.py"
        target.write_text("x = 1\n")
        link_ws = tmp_path / "link_ws"
        link_ws.symlink_to(real_ws)

        monkeypatch.chdir(real_ws)
        assert file_to_display_path(target, workspace=link_ws) == Path("src/app.py")

    @requires_symlinks
    def test_real_workspace_with_symlinked_file_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        real_ws = tmp_path / "real_ws"
        (real_ws / "src").mkdir(parents=True)
        target = real_ws / "src" / "app.py"
        target.write_text("x = 1\n")
        link_ws = tmp_path / "link_ws"
        link_ws.symlink_to(real_ws)

        monkeypatch.chdir(real_ws)
        assert file_to_display_path(
            link_ws / "src" / "app.py", workspace=real_ws
        ) == Path("src/app.py")

    @requires_symlinks
    def test_symlinked_file_keeps_symlink_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        outside = tmp_path / "outside.txt"
        outside.write_text("secret")
        real_ws = tmp_path / "real_ws"
        real_ws.mkdir()
        alias = real_ws / "alias.txt"
        alias.symlink_to(outside)
        link_ws = tmp_path / "link_ws"
        link_ws.symlink_to(real_ws)

        monkeypatch.chdir(real_ws)
        assert file_to_display_path(link_ws / "alias.txt", workspace=real_ws) == Path(
            "alias.txt"
        )


class TestResourceToCodeblockLongProse:
    """Multi-word prose containing an overlong token must still include sibling files."""

    def test_fallback_scans_valid_file_alongside_enametoolong_token(
        self, tmp_path: Path
    ):
        good = tmp_path / "good.txt"
        good.write_text("hello world")
        long_token = "a" * 300
        result = _resource_to_codeblock(
            f"{good} {long_token}", confirmed_urls=[], literal_path=False
        )
        assert result is not None
        assert "hello world" in result

    def test_overlong_url_token_is_still_tried_as_url(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # A signed S3 link's last component (obj + query) exceeds NAME_MAX, so
        # exists() raises ENAMETOOLONG on Python 3.11-3.13 (3.14+ swallows it,
        # so emulate the older behaviour here). The token is not a path, but it
        # is a URL and must still reach the URL fetch.
        url = "https://bucket.s3.amazonaws.com/obj?X-Amz-Signature=" + "a" * 300
        real_exists = Path.exists

        def exists_or_enametoolong(self: Path) -> bool:
            if len(self.name.encode()) > 255:
                raise OSError(errno.ENAMETOOLONG, "File name too long", str(self))
            return real_exists(self)

        monkeypatch.setattr(Path, "exists", exists_or_enametoolong)
        monkeypatch.setattr(
            "gptme.util.context.has_tool", lambda name: name == "browser"
        )
        monkeypatch.setattr("gptme.tools.browser.read_url", lambda _url: "remote body")
        result = _resource_to_codeblock(
            f"please read {url} for me", confirmed_urls=[url], literal_path=False
        )
        assert result is not None
        assert "remote body" in result

    def test_bare_overlong_url_is_still_tried_as_url(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # Same emulation as above, but the prompt is the URL alone (one token).
        url = "https://bucket.s3.amazonaws.com/obj?X-Amz-Signature=" + "a" * 300
        real_exists = Path.exists

        def exists_or_enametoolong(self: Path) -> bool:
            if len(self.name.encode()) > 255:
                raise OSError(errno.ENAMETOOLONG, "File name too long", str(self))
            return real_exists(self)

        monkeypatch.setattr(Path, "exists", exists_or_enametoolong)
        monkeypatch.setattr(
            "gptme.util.context.has_tool", lambda name: name == "browser"
        )
        monkeypatch.setattr("gptme.tools.browser.read_url", lambda _url: "remote body")
        result = _resource_to_codeblock(url, confirmed_urls=[url], literal_path=False)
        assert result is not None
        assert "remote body" in result

    def test_bare_overlong_non_url_token_is_not_a_resource(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        real_exists = Path.exists

        def exists_or_enametoolong(self: Path) -> bool:
            if len(self.name.encode()) > 255:
                raise OSError(errno.ENAMETOOLONG, "File name too long", str(self))
            return real_exists(self)

        monkeypatch.setattr(Path, "exists", exists_or_enametoolong)
        assert _resource_to_codeblock("a" * 300, confirmed_urls=[]) is None


class TestIncludePathsLongToken:
    """The production path (_include_paths) must reach the per-word scan."""

    def test_auto_include_keeps_sibling_file_next_to_overlong_token(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1")
        monkeypatch.delenv("GPTME_FRESH", raising=False)
        monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
        good = tmp_path / "good.txt"
        good.write_text("hello world")
        long_token = "a" * 300
        msg = Message("user", f"look at `{good} {long_token}`")
        result = include_paths(msg, workspace=tmp_path)
        assert "hello world" in result.content
