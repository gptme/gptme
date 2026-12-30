"""Tests for the read tool."""

import io
import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.tools.pruner import PrunePlan
from gptme.tools.read import _read_line_range, _read_one, examples, execute_read


def test_examples_show_plain_output_without_hashline_tags():
    rendered = examples("markdown")
    # Examples should not contain hashline tags — they represent a plain read session.
    assert "[hello.py#" not in rendered
    assert "[goodbye.py#" not in rendered


def test_read_file(tmp_path: Path):
    """Test reading an entire file."""
    path = tmp_path / "test.txt"
    path.write_text("line 1\nline 2\nline 3\n")

    messages = list(execute_read(None, [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "line 1" in messages[0].content
    assert "line 2" in messages[0].content
    assert "line 3" in messages[0].content


def test_read_file_with_line_numbers(tmp_path: Path):
    """Test that output includes line numbers."""
    path = tmp_path / "test.py"
    path.write_text('print("hello")\nprint("world")\n')

    messages = list(execute_read(None, [str(path)], None))
    assert len(messages) == 1
    content = messages[0].content
    assert "1\t" in content
    assert "2\t" in content


def test_read_file_no_hashline_tag_without_hashline_tool(tmp_path: Path):
    """Without hashline_edit loaded, read output must not contain a [path#tag] header."""
    from gptme.tools import get_tools, set_tools

    path = tmp_path / "test.py"
    path.write_text('print("hello")\n')

    prev = get_tools()
    set_tools([])
    try:
        messages = list(execute_read(None, [str(path)], None))
    finally:
        set_tools(prev)
    assert len(messages) == 1
    assert "[" + str(path) + "#" not in messages[0].content


def test_read_file_includes_hashline_tag_when_hashline_tool_active(tmp_path: Path):
    """With hashline_edit loaded, read output must include a [path#tag] header."""
    from gptme.tools import get_tools, set_tools
    from gptme.tools.hashline_edit import tool as hashline_tool

    path = tmp_path / "test.py"
    path.write_text('print("hello")\n')

    prev = get_tools()
    set_tools([hashline_tool])
    try:
        messages = list(execute_read(None, [str(path)], None))
    finally:
        set_tools(prev)

    assert len(messages) == 1
    assert "[" + str(path) + "#" in messages[0].content


def test_read_file_hashline_snapshot_preserves_newline_normalization(tmp_path: Path):
    """Bounded reads normalize CRLF but keep a lone CR (gptme#5126).

    The snapshot must equal hashline_edit's live read (``read_text_lf``), and a
    lone CR is line content that an edit elsewhere must not turn into a newline.
    """
    from gptme.tools import get_tools, set_tools
    from gptme.tools._hashline_snapshot import lookup_snapshot
    from gptme.tools.base import read_text_lf
    from gptme.tools.hashline_edit import tool as hashline_tool

    path = tmp_path / "windows.txt"
    path.write_bytes(b"first\r\nsecond\rthird\n")

    prev = get_tools()
    set_tools([hashline_tool])
    try:
        message = list(execute_read(None, [str(path)], None))[0]
    finally:
        set_tools(prev)

    marker = f"[{path.resolve()}#"
    tag = message.content.split(marker, 1)[1].split("]", 1)[0]
    matched, snapshot = lookup_snapshot(str(path.resolve()), tag)
    assert matched
    assert snapshot == read_text_lf(path) == "first\nsecond\rthird\n"


def test_read_file_line_range_kwargs(tmp_path: Path):
    """Test reading a line range via kwargs."""
    path = tmp_path / "test.txt"
    path.write_text("line 1\nline 2\nline 3\nline 4\nline 5\n")

    messages = list(
        execute_read(
            None,
            None,
            {"path": str(path), "start_line": "2", "end_line": "4"},
        )
    )
    assert len(messages) == 1
    content = messages[0].content
    assert "line 2" in content
    assert "line 3" in content
    assert "line 4" in content
    assert "line 1" not in content
    assert "line 5" not in content
    assert "lines 2-4 of 5" in content


def test_read_file_start_line_only(tmp_path: Path):
    """Test reading from a specific start line to end via kwargs."""
    path = tmp_path / "test.txt"
    path.write_text("line 1\nline 2\nline 3\n")

    messages = list(
        execute_read(
            None,
            None,
            {"path": str(path), "start_line": "2"},
        )
    )
    assert len(messages) == 1
    content = messages[0].content
    assert "line 2" in content
    assert "line 3" in content
    assert "line 1" not in content


def test_read_start_line_past_the_end_says_so(tmp_path: Path):
    """A range that starts after the last line must not render an empty block."""
    path = tmp_path / "short.txt"
    path.write_text("one\ntwo\nthree\n")

    messages = list(execute_read(None, None, {"path": str(path), "start_line": "99"}))

    assert len(messages) == 1
    content = messages[0].content
    assert "past the end" in content
    assert "99" in content
    assert "3 lines" in content
    assert "lines 99-" not in content


def test_read_end_line_before_start_line_says_so(tmp_path: Path):
    """An inverted or empty range is reported instead of an empty code block."""
    path = tmp_path / "short.txt"
    path.write_text("one\ntwo\nthree\n")

    # execute_read() rejects an inverted range before this point, but the
    # function is also called directly.
    messages = list(_read_one(path, start_line=3, end_line=1))

    assert len(messages) == 1
    content = messages[0].content
    assert "end_line=1 is before start_line=3" in content
    assert "3 lines" in content


def test_read_nonexistent_file(tmp_path: Path):
    """Test reading a file that doesn't exist."""
    path = tmp_path / "nonexistent.txt"
    messages = list(execute_read(None, [str(path)], None))
    assert len(messages) == 1
    assert "File not found" in messages[0].content


def test_read_directory(tmp_path: Path):
    """Test reading a directory shows a listing."""
    # Create some files and a subdirectory
    (tmp_path / "hello.py").write_text("print('hello')")
    (tmp_path / "readme.md").write_text("# Hello")
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir" / "nested.txt").write_text("nested")

    messages = list(execute_read(None, [str(tmp_path)], None))
    assert len(messages) == 1
    content = messages[0].content
    # Directories listed with trailing slash, sorted first
    assert "subdir/" in content
    assert "hello.py" in content
    assert "readme.md" in content
    assert "3 entries" in content


def test_read_empty_directory(tmp_path: Path):
    """Test reading an empty directory."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    messages = list(execute_read(None, [str(empty_dir)], None))
    assert len(messages) == 1
    assert "empty directory" in messages[0].content


def test_read_binary_file(tmp_path: Path):
    """Test reading a binary file."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"\x00\x01\x02\xff\xfe")
    messages = list(execute_read(None, [str(path)], None))
    assert len(messages) == 1
    assert "Cannot read binary file" in messages[0].content


@pytest.mark.parametrize("vision_loaded", [True, False])
def test_read_image_points_at_vision_when_loaded(tmp_path: Path, vision_loaded: bool):
    """A picture read as text names view_image, but only when vision can show it."""
    path = tmp_path / "photo.PNG"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\xfe")
    with patch("gptme.tools.has_tool", side_effect=lambda name: vision_loaded):
        messages = list(execute_read(None, [str(path)], None))
    assert len(messages) == 1
    assert "Cannot read binary file" in messages[0].content
    assert ("view_image" in messages[0].content) == vision_loaded


def test_read_file_query_prunes_output(tmp_path: Path):
    path = tmp_path / "test.txt"
    path.write_text("keep 1\ndrop 2\nkeep 3\ndrop 4\n")
    plan = PrunePlan(
        ranges=((1, 1), (3, 3)),
        total_lines=4,
        kept_lines=2,
        original_tokens=40,
        kept_tokens=10,
        model="mock/echo",
    )

    with (
        patch("gptme.tools.read.plan_tool_output_prune", return_value=plan),
        patch("gptme.tools.read._current_logdir", return_value=tmp_path / "logdir"),
    ):
        messages = list(execute_read(None, [str(path)], None))

    assert len(messages) == 1
    content = messages[0].content
    assert "Pruned to 2 of 4 lines" in content
    assert "1\tkeep 1" in content
    assert "3\tkeep 3" in content
    assert "2\tdrop 2" not in content


def test_read_empty_file(tmp_path: Path):
    """Test reading an empty file."""
    path = tmp_path / "empty.txt"
    path.write_text("")
    messages = list(execute_read(None, [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"


def test_read_via_kwargs(tmp_path: Path):
    """Test reading with only kwargs (tool format)."""
    path = tmp_path / "test.txt"
    path.write_text("hello\nworld\n")

    messages = list(execute_read(None, None, {"path": str(path)}))
    assert len(messages) == 1
    assert "hello" in messages[0].content
    assert "world" in messages[0].content


@pytest.mark.parametrize("kwargs", [None, {}, {"path": ""}])
def test_read_without_a_path_lists_the_working_directory(
    tmp_path: Path, monkeypatch, kwargs
):
    """Models call read with ``{}`` to see what is in the folder."""
    (tmp_path / "expenses.csv").write_text("a,b\n")
    monkeypatch.chdir(tmp_path)

    messages = list(execute_read(None, None, kwargs))
    assert len(messages) == 1
    assert "expenses.csv" in messages[0].content


@pytest.mark.parametrize(
    ("code", "kwargs"), [(None, {"start_line": "5"}), ("# just a comment", None)]
)
def test_read_with_the_path_missing(code, kwargs):
    messages = list(execute_read(code, None, kwargs))
    assert len(messages) == 1
    assert "No path provided" in messages[0].content


def test_read_multiple_files_via_code(tmp_path: Path):
    """Test batch reading: multiple paths in the code block, one per line."""
    p1 = tmp_path / "a.txt"
    p2 = tmp_path / "b.txt"
    p1.write_text("alpha 1\nalpha 2\n")
    p2.write_text("beta 1\nbeta 2\n")

    code = f"{p1}\n{p2}\n"
    messages = list(execute_read(code, None, None))

    # One message per file.
    assert len(messages) == 2
    assert "alpha 1" in messages[0].content
    assert "alpha 2" in messages[0].content
    assert "beta 1" in messages[1].content
    assert "beta 2" in messages[1].content


def test_read_multiple_files_skips_blanks_and_comments(tmp_path: Path):
    """Test batch reading ignores blank lines and # comments."""
    p1 = tmp_path / "a.txt"
    p2 = tmp_path / "b.txt"
    p1.write_text("alpha\n")
    p2.write_text("beta\n")

    code = f"\n# header comment\n{p1}\n\n# another comment\n{p2}\n"
    messages = list(execute_read(code, None, None))

    assert len(messages) == 2
    assert "alpha" in messages[0].content
    assert "beta" in messages[1].content


def test_read_multiple_files_partial_failure(tmp_path: Path):
    """Test batch reading: missing files don't abort the whole batch."""
    p1 = tmp_path / "exists.txt"
    p1.write_text("hello\n")
    missing = tmp_path / "missing.txt"
    p3 = tmp_path / "also-exists.txt"
    p3.write_text("world\n")

    code = f"{p1}\n{missing}\n{p3}\n"
    messages = list(execute_read(code, None, None))

    assert len(messages) == 3
    assert "hello" in messages[0].content
    assert "File not found" in messages[1].content
    assert "world" in messages[2].content


def test_read_unresolvable_path_reports_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires_symlinks
):
    """An unresolvable path yields a per-path diagnostic; later batch paths still read.

    Python <=3.12 raises RuntimeError from ``Path.resolve()`` on a symlink loop
    (3.13 no longer does), so simulate that for the loop path on every version.
    """
    loop = tmp_path / "loop.txt"
    loop.symlink_to(loop)
    good = tmp_path / "ok.txt"
    good.write_text("KNOWN_GOOD\n")

    real_resolve = Path.resolve

    def resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "loop.txt":
            raise RuntimeError(f"Symlink loop from '{self}'")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)

    single = list(execute_read(None, [str(loop)], None))
    assert len(single) == 1
    assert "Cannot resolve path" in single[0].content
    assert str(loop) in single[0].content

    messages = list(execute_read(f"{loop}\n{good}\n", None, None))
    assert len(messages) == 2
    assert "Cannot resolve path" in messages[0].content
    assert "KNOWN_GOOD" in messages[1].content
    assert good.read_text() == "KNOWN_GOOD\n"


def test_read_ordinary_symlink_still_reads(tmp_path: Path, requires_symlinks):
    target = tmp_path / "target.txt"
    target.write_text("via link\n")
    link = tmp_path / "link.txt"
    link.symlink_to(target)

    messages = list(execute_read(None, [str(link)], None))
    assert "via link" in messages[0].content


def test_read_multiple_files_ignores_line_range(tmp_path: Path):
    """Test that start_line/end_line is ignored when reading multiple files."""
    p1 = tmp_path / "a.txt"
    p2 = tmp_path / "b.txt"
    p1.write_text("a1\na2\na3\n")
    p2.write_text("b1\nb2\nb3\n")

    code = f"{p1}\n{p2}\n"
    messages = list(execute_read(code, None, {"start_line": "2"}))

    # First message is the notice, then one per file (full content).
    assert len(messages) == 3
    assert "ignored when reading multiple paths" in messages[0].content
    assert "a1" in messages[1].content and "a3" in messages[1].content
    assert "b1" in messages[2].content and "b3" in messages[2].content


def test_read_single_path_via_code_unchanged(tmp_path: Path):
    """Single-path code block keeps existing behavior."""
    p = tmp_path / "test.txt"
    p.write_text("only line\n")

    messages = list(execute_read(str(p), None, None))
    assert len(messages) == 1
    assert "only line" in messages[0].content


def test_read_invalid_start_line(tmp_path: Path):
    """Test that a non-integer start_line returns an error message."""
    path = tmp_path / "test.txt"
    path.write_text("line 1\n")

    messages = list(execute_read(None, None, {"path": str(path), "start_line": "abc"}))
    assert len(messages) == 1
    assert "Invalid start_line" in messages[0].content


def test_read_invalid_end_line(tmp_path: Path):
    """Test that a non-integer end_line returns an error message."""
    path = tmp_path / "test.txt"
    path.write_text("line 1\n")

    messages = list(execute_read(None, None, {"path": str(path), "end_line": "xyz"}))
    assert len(messages) == 1
    assert "Invalid end_line" in messages[0].content


def test_read_invalid_line_range(tmp_path: Path):
    """Test that an inverted range (start_line > end_line) returns an error."""
    path = tmp_path / "test.txt"
    path.write_text("\n".join(f"line {i}" for i in range(1, 11)) + "\n")

    messages = list(
        execute_read(
            None,
            None,
            {"path": str(path), "start_line": "8", "end_line": "3"},
        )
    )
    assert len(messages) == 1
    # Value-anchored substrings pin the diagnostic: the bare digits "8"/"3"
    # also appear in the broken-master label "(lines 8-3 of 10)".
    assert "Invalid line range" in messages[0].content
    assert "start_line (8)" in messages[0].content
    assert "end_line (3)" in messages[0].content


def test_read_nonpositive_start_line(tmp_path: Path):
    """A non-positive start_line is rejected instead of silently clamping.

    Regression: start_line <= 0 was silently clamped to line 1 by
    ``max(0, start_line - 1)``, hiding the bad input from the caller.
    """
    path = tmp_path / "test.txt"
    path.write_text("\n".join(f"line {i}" for i in range(1, 11)) + "\n")

    for bad in ("0", "-2"):
        messages = list(
            execute_read(None, None, {"path": str(path), "start_line": bad})
        )
        assert len(messages) == 1
        assert "Invalid line range" in messages[0].content
        assert f"start_line ({bad})" in messages[0].content


def test_read_nonpositive_end_line(tmp_path: Path):
    """A non-positive end_line is rejected instead of silently truncating.

    Regression: end_line=0 yielded an empty codeblock mislabeled with the
    requested range (``lines[N:0] == []``), and end_line=-1 silently dropped
    the last line (``lines[N:-1]``).  Same mislabel class as the inverted
    range fixed in #3494.
    """
    path = tmp_path / "test.txt"
    path.write_text("\n".join(f"line {i}" for i in range(1, 11)) + "\n")

    for bad in ("0", "-1"):
        messages = list(execute_read(None, None, {"path": str(path), "end_line": bad}))
        assert len(messages) == 1
        assert "Invalid line range" in messages[0].content
        assert f"end_line ({bad})" in messages[0].content
        assert "line 1" not in messages[0].content


def test_read_line_range_start_equals_end(tmp_path: Path):
    """A single-line range (start_line == end_line) is valid, not inverted."""
    path = tmp_path / "test.txt"
    path.write_text("\n".join(f"line {i}" for i in range(1, 11)) + "\n")

    messages = list(
        execute_read(
            None,
            None,
            {"path": str(path), "start_line": "3", "end_line": "3"},
        )
    )
    assert len(messages) == 1
    assert "line 3" in messages[0].content
    assert "lines 3-3 of 10" in messages[0].content


def test_read_invalid_line_range_before_file_check(tmp_path: Path):
    """The inverted-range check runs before the file is read/existence-checked."""
    missing = tmp_path / "does-not-exist.txt"
    messages = list(
        execute_read(
            None,
            None,
            {"path": str(missing), "start_line": "8", "end_line": "3"},
        )
    )
    assert len(messages) == 1
    # The malformed request is rejected before any filesystem access, so the
    # range error wins over the usual "File not found" message.
    assert "Invalid line range" in messages[0].content


def test_read_path_traversal(tmp_path: Path, monkeypatch):
    """Test that relative paths traversing outside cwd are blocked."""
    external = tmp_path / "external.txt"
    external.write_text("secret\n")
    subdir = tmp_path / "workdir"
    subdir.mkdir()

    monkeypatch.chdir(subdir)

    # "../external.txt" resolves outside cwd → path traversal
    messages = list(execute_read(None, ["../external.txt"], None))
    assert len(messages) == 1
    assert "Path traversal detected" in messages[0].content


def test_read_root_resolves_relative_paths_from_root(tmp_path: Path, monkeypatch):
    """Confinement need not make the untrusted tree the process cwd."""
    root = tmp_path / "checkout"
    runtime = tmp_path / "runtime"
    root.mkdir()
    runtime.mkdir()
    (root / "source.py").write_text("safe = True\n")
    monkeypatch.setenv("GPTME_READ_ROOT", str(root))
    monkeypatch.chdir(runtime)

    messages = list(execute_read(None, ["source.py"], None))

    assert len(messages) == 1
    assert "safe = True" in messages[0].content
    assert str(root / "source.py") in messages[0].content


def test_read_root_confines_absolute_paths(tmp_path: Path, monkeypatch):
    """Configured confinement applies to absolute paths, not only ``..``."""
    root = tmp_path / "checkout"
    root.mkdir()
    allowed = root / "source.py"
    allowed.write_text("allowed\n")
    secret = tmp_path / "secret.txt"
    secret.write_text("do not disclose\n")
    monkeypatch.setenv("GPTME_READ_ROOT", str(root))

    inside = list(execute_read(None, [str(allowed)], None))
    outside = list(execute_read(None, [str(secret)], None))

    assert "allowed" in inside[0].content
    assert "Path traversal detected" in outside[0].content
    assert "do not disclose" not in outside[0].content
    assert "configured read root" in outside[0].content


def test_read_root_blocks_symlink_escape(
    tmp_path: Path, monkeypatch, requires_symlinks
):
    """Resolving before containment prevents an in-root symlink escaping."""
    root = tmp_path / "checkout"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("do not disclose\n")
    (root / "link.txt").symlink_to(secret)
    monkeypatch.setenv("GPTME_READ_ROOT", str(root))

    messages = list(execute_read(None, [str(root / "link.txt")], None))

    assert "Path traversal detected" in messages[0].content
    assert "do not disclose" not in messages[0].content


def test_invalid_read_root_fails_closed(tmp_path: Path, monkeypatch):
    target = tmp_path / "target.txt"
    target.write_text("do not disclose\n")
    monkeypatch.setenv("GPTME_READ_ROOT", "relative-root")

    messages = list(execute_read(None, [str(target)], None))

    assert "Read denied" in messages[0].content
    assert "must be an absolute path" in messages[0].content
    assert "do not disclose" not in messages[0].content


skip_if_no_chmod_perms = pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "getuid", lambda: -1)() == 0,
    reason="chmod cannot deny read permissions on Windows or when running as root",
)


@skip_if_no_chmod_perms
def test_read_permission_denied_file(tmp_path: Path):
    """Test that a file with no read permission returns Permission denied."""
    path = tmp_path / "secret.txt"
    path.write_text("top secret\n")
    path.chmod(0o000)

    try:
        messages = list(execute_read(None, [str(path)], None))
        assert len(messages) == 1
        assert "Permission denied" in messages[0].content
    finally:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)


@skip_if_no_chmod_perms
def test_read_permission_denied_directory(tmp_path: Path):
    """Test that a directory with no read permission returns Permission denied."""
    subdir = tmp_path / "locked"
    subdir.mkdir()
    (subdir / "file.txt").write_text("content")
    subdir.chmod(0o000)

    try:
        messages = list(execute_read(None, [str(subdir)], None))
        assert len(messages) == 1
        assert "Permission denied" in messages[0].content
    finally:
        subdir.chmod(stat.S_IRWXU)


def test_read_directory_truncated(tmp_path: Path):
    """Test that directories with >100 entries show a truncation notice."""
    for i in range(101):
        (tmp_path / f"file_{i:03d}.txt").write_text("")

    messages = list(execute_read(None, [str(tmp_path)], None))
    assert len(messages) == 1
    assert "more entries" in messages[0].content


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs not supported on Windows")
def test_read_not_a_file(tmp_path: Path):
    """Test that a named pipe (non-file, non-dir) returns 'Not a file'."""
    fifo = tmp_path / "myfifo"
    os.mkfifo(str(fifo))

    messages = list(execute_read(None, [str(fifo)], None))
    assert len(messages) == 1
    assert "Not a file" in messages[0].content


def test_read_large_file_without_range_is_refused(tmp_path: Path):
    """A file over the size cap is not loaded whole; the reply asks for a range."""
    path = tmp_path / "big.log"
    path.write_text("x\n" * 50)

    reader = _BoundedReader(path.read_bytes(), max_read=11)
    with (
        patch("gptme.tools.read._MAX_READ_BYTES", 10),
        patch.object(Path, "open", return_value=reader),
    ):
        messages = list(execute_read(None, [str(path)], None))

    assert len(messages) == 1
    assert "too large to read whole" in messages[0].content
    assert "start_line/end_line" in messages[0].content
    assert reader.tell() == 11


def test_read_large_file_range_streams_without_loading_whole(tmp_path: Path):
    """A ranged read of a large file streams lines instead of reading it all."""
    path = tmp_path / "big.log"
    path.write_text("".join(f"row {i}\n" for i in range(1, 101)))

    with (
        patch("gptme.tools.read._MAX_READ_BYTES", 20),
        patch("gptme.tools.notify_file_read") as notify,
    ):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "5", "end_line": "6"})
        )

    content = messages[0].content
    assert "(lines 5-6)" in content
    assert "row 5" in content and "row 6" in content
    assert "row 7" not in content
    # A partial snapshot cannot satisfy hashline_edit's full-file stale check.
    notify.assert_not_called()


def test_read_small_file_that_grows_during_read_uses_streaming(tmp_path: Path):
    """A file crossing the size limit after inspection is never read unbounded."""
    path = tmp_path / "growing.log"
    path.write_text("small\n")
    original_open = Path.open
    grew = False

    def growing_open(self: Path, *args, **kwargs):
        nonlocal grew
        if self == path and not grew:
            grew = True
            with original_open(path, "w", encoding="utf-8") as f:
                f.write("row 1\nrow 2\n" + "x" * 100)
        return original_open(self, *args, **kwargs)

    with (
        patch("gptme.tools.read._MAX_READ_BYTES", 20),
        patch.object(Path, "open", growing_open),
        patch("gptme.tools.notify_file_read") as notify,
    ):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "1"})
        )

    assert "row 1" in messages[0].content
    assert "row 2" not in messages[0].content
    notify.assert_not_called()


def test_read_large_file_range_handles_disappearance_between_opens(tmp_path: Path):
    """Rotation after the bounded probe returns a clean not-found result."""
    path = tmp_path / "rotated.log"
    path.write_text("row 1\nrow 2\n" + "x" * 100)
    original_open = Path.open
    opens = 0

    def disappearing_open(self: Path, *args, **kwargs):
        nonlocal opens
        if self == path:
            opens += 1
            if opens == 2:
                path.unlink()
        return original_open(self, *args, **kwargs)

    with (
        patch("gptme.tools.read._MAX_READ_BYTES", 20),
        patch.object(Path, "open", disappearing_open),
    ):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "1"})
        )

    assert len(messages) == 1
    assert f"File not found: {path.resolve()}" in messages[0].content


def test_read_large_file_range_stops_inside_physical_line(tmp_path: Path):
    """A logical separator inside a physical line can end the requested range."""
    path = tmp_path / "big.log"
    path.write_text("first\rsecond" + "x" * 100)

    with patch("gptme.tools.read._MAX_READ_BYTES", 10):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "1"})
        )

    content = messages[0].content
    assert "first" in content
    assert "second" not in content
    assert "exceeds" not in content


def test_read_large_file_range_truncated_at_cap(tmp_path: Path):
    """A huge requested range stops at the cap and says where to continue."""
    path = tmp_path / "big.log"
    path.write_text("abcd\n" * 100)

    with patch("gptme.tools.read._MAX_READ_BYTES", 15):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "100"})
        )

    content = messages[0].content
    assert "(lines 1-2)" in content
    assert "continue with start_line=3" in content


def test_read_large_file_range_cap_matches_rendered_utf8_bytes(tmp_path: Path):
    """The byte cap includes separators but not a nonexistent trailing newline."""
    path = tmp_path / "big.log"
    path.write_text("é\né\né\n", encoding="utf-8")

    with patch("gptme.tools.read._MAX_READ_BYTES", 8):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "3"})
        )

    content = messages[0].content
    assert "(lines 1-1)" in content
    assert "continue with start_line=2" in content


def test_read_large_file_range_cap_includes_numbering_overhead(tmp_path: Path):
    """Many empty lines cannot expand past the cap when line numbers are added."""
    path = tmp_path / "empty-lines.log"
    path.write_bytes(b"\n" * 100)

    with patch("gptme.tools.read._MAX_READ_BYTES", 20):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "100"})
        )

    content = messages[0].content
    assert "continue with start_line=8" in content
    assert "\n 8\t" not in content
    assert len(content) < 500


def test_read_large_file_oversized_first_line_is_refused(tmp_path: Path):
    """An oversized first selected line never enters the tool result."""
    path = tmp_path / "minified.json"
    path.write_text("x" * 100)

    with patch("gptme.tools.read._MAX_READ_BYTES", 10):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "1"})
        )

    content = messages[0].content
    assert "first line in the requested range exceeds" in content
    assert "x" * 11 not in content


def test_read_large_file_range_cap_counts_replacement_bytes(tmp_path: Path):
    """Invalid bytes count as the rendered three-byte replacement character."""
    path = tmp_path / "invalid.log"
    path.write_bytes(b"\xff\xff\n" + b"padding\n")

    with patch("gptme.tools.read._MAX_READ_BYTES", 5):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "1", "end_line": "1"})
        )

    content = messages[0].content
    assert "first line in the requested range exceeds" in content
    assert "��" not in content


def test_read_large_file_warns_on_invalid_utf8_in_selected_range(tmp_path: Path):
    """Replacement of selected invalid bytes is explicit to the agent."""
    path = tmp_path / "invalid.log"
    path.write_bytes(b"ok\ninvalid:\xff\nafter\n")

    with patch("gptme.tools.read._MAX_READ_BYTES", 13):
        messages = list(
            execute_read(None, [str(path)], {"start_line": "2", "end_line": "2"})
        )

    content = messages[0].content
    assert "invalid:�" in content
    assert "contains invalid UTF-8 bytes" in content
    assert "does not exactly match the file" in content


def test_read_large_file_counts_unselected_unterminated_final_line(tmp_path: Path):
    """An unterminated final line is counted even when it precedes the range."""
    path = tmp_path / "short.log"
    path.write_bytes(b"first\ntail")

    selected, total, truncated, total_exact, has_invalid_utf8 = _read_line_range(
        path, 2, 3
    )

    assert selected == []
    assert total == 2
    assert not truncated
    assert total_exact
    assert not has_invalid_utf8


def test_read_large_file_stream_matches_whole_file_line_boundaries(tmp_path: Path):
    """Streamed ranges split lines exactly like str.splitlines() on the content."""
    text = "a\r\nb\rc\x0bd\x0ce\x1cf\x1dg\x1eh\x85i\u2028j\u2029\nk"
    path = tmp_path / "mixed.txt"
    path.write_bytes(text.encode())

    selected, total, truncated, total_exact, has_invalid_utf8 = _read_line_range(
        path, 0, None
    )
    assert selected == text.splitlines()
    assert total == len(text.splitlines())
    assert not truncated
    assert total_exact
    assert not has_invalid_utf8


class _BoundedReader(io.BytesIO):
    """Reject unbounded reads and expose how far the scanner consumed."""

    def __init__(self, content: bytes, max_read: int):
        super().__init__(content)
        self.max_read = max_read

    def read(self, size: int | None = -1) -> bytes:
        assert size is not None and 0 < size <= self.max_read
        return super().read(size)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


def test_read_large_file_stops_before_rest_of_long_physical_line():
    """A logical separator ends the range without buffering its huge tail."""
    reader = _BoundedReader("ok\u2028".encode() + b"x" * 10_000, max_read=4)

    with (
        patch("gptme.tools.read._READ_CHUNK_BYTES", 4),
        patch.object(Path, "open", return_value=reader),
    ):
        selected, total, truncated, total_exact, invalid = _read_line_range(
            Path("unused"), 0, 1
        )

    assert selected == ["ok"]
    assert total == 1
    assert not truncated
    assert not total_exact
    assert not invalid
    assert reader.tell() <= 8


def test_read_large_file_stops_scanning_as_soon_as_output_is_full():
    """A broad range does not scan to EOF after hitting the output cap."""
    reader = _BoundedReader(b"abcd\nefgh\n" + b"tail\n" * 10_000, max_read=4)

    with (
        patch("gptme.tools.read._MAX_READ_BYTES", 6),
        patch("gptme.tools.read._READ_CHUNK_BYTES", 4),
        patch.object(Path, "open", return_value=reader),
    ):
        selected, total, truncated, total_exact, invalid = _read_line_range(
            Path("unused"), 0, 1_000_000
        )

    assert selected == ["abcd"]
    assert total == 1
    assert truncated
    assert not total_exact
    assert not invalid
    assert reader.tell() <= 12


def test_read_nul_byte_path_reports_and_continues(tmp_path: Path):
    """A NUL byte in one batch path must not fail the whole batch (#5152)."""
    good = tmp_path / "ok.txt"
    good.write_text("KNOWN_GOOD\n")
    bad = f"{tmp_path}/bad\x00name.txt"

    messages = list(execute_read(f"{bad}\n{good}\n", None, None))
    assert len(messages) == 2
    assert "Cannot resolve path" in messages[0].content
    assert "KNOWN_GOOD" in messages[1].content
