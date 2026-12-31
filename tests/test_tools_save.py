"""Tests for the save and append tools."""

import os
import time
import tracemalloc
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gptme.constants import DECLINED_CONTENT
from gptme.hooks import ConfirmationResult, HookType
from gptme.message import Message
from gptme.tools import save as save_tool
from gptme.tools.base import ToolUse, detect_newline
from gptme.tools.save import (
    _READ_CHUNK_BYTES,
    _AppendTarget,
    _get_preview_lang,
    _read_text_safe,
    _SaveBaseline,
    execute_append,
    execute_append_impl,
    execute_save,
    execute_save_impl,
    preview_append,
    preview_save,
)


def test_save_tool(tmp_path: Path):
    """Test the save tool."""
    # Test saving a new file
    path = tmp_path / "test.txt"
    content = "Hello, world!\n"
    messages = list(execute_save(content, [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert path.read_text() == content

    # Test saving an existing file
    content = "Hello again!\n"
    messages = list(execute_save(content, [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert path.read_text() == content

    # Test saving to a non-existent directory
    path = tmp_path / "subdir" / "test.txt"
    content = "Hello, world!\n"
    messages = list(execute_save(content, [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert path.read_text() == content


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("final_newline", [False, True])
@pytest.mark.parametrize(
    "content",
    ["third\nfourth", "third\nfourth\n", "third\r\nfourth", "third\r\nfourth\r\n"],
)
def test_save_preserves_line_endings(
    tmp_path: Path, newline: bytes, final_newline: bool, content: str
) -> None:
    path = tmp_path / "existing.txt"
    original = newline.join([b"first", b"second"])
    if final_newline:
        original += newline
    path.write_bytes(original)

    messages = list(execute_save(content, [str(path)], None))

    assert len(messages) == 1
    assert "Saved to" in messages[0].content
    assert path.read_bytes() == newline.join([b"third", b"fourth", b""])


@pytest.mark.parametrize("original", [None, b""])
@pytest.mark.parametrize("content", ["first\nsecond\n", "first\r\nsecond\r\n"])
def test_save_without_text_convention(
    tmp_path: Path, original: bytes | None, content: str
) -> None:
    path = tmp_path / "new.txt"
    if original is not None:
        path.write_bytes(original)

    list(execute_save(content, [str(path)], None))

    assert path.read_bytes() == content.encode("utf-8")


@pytest.mark.parametrize("original", [None, b"", b"old\r\ncontent\r\n", b"\xff\xfe"])
@pytest.mark.parametrize("native", [False, True])
def test_save_explicit_empty_content(
    tmp_path: Path, monkeypatch, original: bytes | None, native: bool
) -> None:
    path = tmp_path / "empty.txt"
    if original is not None:
        path.write_bytes(original)
    previews: list[str] = []

    def confirm(**kwargs):
        previews.append(kwargs["preview"])
        # Confirmation must happen before creation or truncation.
        assert path.exists() == (original is not None)
        if original is not None:
            assert path.read_bytes() == original
        return ConfirmationResult.confirm()

    monkeypatch.setattr("gptme.hooks.get_confirmation", confirm)
    messages = list(
        execute_save(
            "ignored fallback" if native else "",
            None if native else [str(path)],
            {"path": str(path), "content": ""} if native else None,
        )
    )

    assert any("Saved to" in message.content for message in messages)
    assert path.read_bytes() == b""
    assert len(previews) == 1
    if original == b"old\r\ncontent\r\n":
        assert "-old" in previews[0]
        assert "-content" in previews[0]
    else:
        assert previews == [""]


@pytest.mark.parametrize("original", [None, b"keep me\n"])
def test_empty_save_can_be_declined(tmp_path: Path, monkeypatch, original) -> None:
    path = tmp_path / "declined.txt"
    if original is not None:
        path.write_bytes(original)
    monkeypatch.setattr(
        "gptme.hooks.get_confirmation", lambda **_: ConfirmationResult.skip("declined")
    )

    messages = list(execute_save(None, None, {"path": str(path), "content": ""}))

    assert [m.content for m in messages] == ["declined"]
    assert path.exists() == (original is not None)
    if original is not None:
        assert path.read_bytes() == original


@pytest.mark.parametrize("content", [None, 0, False, [], {}])
def test_save_missing_or_invalid_content(tmp_path: Path, monkeypatch, content) -> None:
    path = tmp_path / "unchanged.txt"
    path.write_bytes(b"keep me\n")

    def unexpected_confirmation(**_):
        pytest.fail("missing/invalid content must not request confirmation")

    monkeypatch.setattr("gptme.hooks.get_confirmation", unexpected_confirmation)
    kwargs = {"path": str(path)}
    if content is not None:
        kwargs["content"] = content
    messages = list(execute_save(None, None, kwargs))

    assert [m.content for m in messages] == ["No content provided"]
    assert path.read_bytes() == b"keep me\n"


@pytest.mark.parametrize("native", [False, True])
def test_empty_append_remains_rejected(tmp_path: Path, native: bool) -> None:
    path = tmp_path / "unchanged.txt"
    path.write_bytes(b"no final newline")

    messages = list(
        execute_append(
            None if native else "",
            None if native else [str(path)],
            {"path": str(path), "content": ""} if native else None,
        )
    )

    assert [m.content for m in messages] == ["No content provided"]
    assert path.read_bytes() == b"no final newline"


@pytest.mark.parametrize("native", [False, True])
def test_empty_save_through_tool_use(tmp_path: Path, native: bool) -> None:
    path = tmp_path / "empty.txt"
    tool_use = (
        ToolUse("save", None, None, kwargs={"path": str(path), "content": ""})
        if native
        else ToolUse("save", [str(path)], "")
    )

    messages = list(tool_use.execute())

    assert any("Saved to" in message.content for message in messages)
    assert path.read_bytes() == b""


@pytest.mark.parametrize("original", [None, b"original\n"])
def test_empty_save_markdown_parsing(tmp_path: Path, original: bytes | None) -> None:
    path = tmp_path / "parsed.txt"
    if original is not None:
        path.write_bytes(original)
    calls = list(
        ToolUse.iter_from_content(
            f"```save {path}\n\n```", tool_format_override="markdown"
        )
    )
    assert len(calls) == 1
    assert calls[0].content == ""

    messages = list(calls[0].execute())

    assert any("Saved to" in message.content for message in messages)
    assert path.read_bytes() == b""


def test_empty_save_edited_replacement_can_be_declined(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "declined-edit.txt"
    path.write_bytes(b"original\n")
    results = iter(
        [
            ConfirmationResult.edit("replacement"),
            ConfirmationResult.skip("declined edit"),
        ]
    )
    monkeypatch.setattr("gptme.hooks.get_confirmation", lambda **_: next(results))

    messages = list(execute_save(None, None, {"path": str(path), "content": ""}))

    assert [m.content for m in messages] == ["declined edit"]
    assert path.read_bytes() == b"original\n"


@pytest.mark.parametrize("edited", ["replacement", ""])
def test_empty_save_confirmation_edits(
    tmp_path: Path, monkeypatch, edited: str
) -> None:
    path = tmp_path / "edited.txt"
    path.write_bytes(b"original\n")
    previews: list[str] = []

    def confirm(**kwargs):
        previews.append(kwargs["preview"])
        if len(previews) == 1:
            return ConfirmationResult.edit(edited)
        return ConfirmationResult.confirm()

    monkeypatch.setattr("gptme.hooks.get_confirmation", confirm)
    messages = list(execute_save(None, None, {"path": str(path), "content": ""}))

    if edited:
        assert path.read_bytes() == b"replacement\n"
        assert len(previews) == 2
        assert "+replacement" in previews[1]
        assert messages[-1].content == "(content was edited by user)"
    else:
        # Keep the shared confirmation contract: an empty edit cancels.
        assert path.read_bytes() == b"original\n"
        assert len(previews) == 1
        assert "Editing returned no content" in messages[0].content


@pytest.mark.parametrize("target_kind", ["directory", "fifo", "escape"])
def test_empty_save_path_safeguards(
    tmp_path: Path, monkeypatch, target_kind: str
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "target"
    if target_kind == "escape":
        path = "../escape.txt"
    else:
        path = str(target)
        if target_kind == "directory":
            target.mkdir()
        elif hasattr(os, "mkfifo"):
            os.mkfifo(target)
        else:
            pytest.skip("FIFOs not supported on Windows")

    messages = list(execute_save("", [path], None))

    assert not any("Saved to" in message.content for message in messages)
    if target_kind == "escape":
        assert "Path traversal" in messages[0].content
        assert not (tmp_path.parent / "escape.txt").exists()
    else:
        assert "not a regular file" in messages[0].content


@pytest.mark.parametrize("approve_parent", [False, True])
def test_empty_save_missing_parent(
    tmp_path: Path, monkeypatch, approve_parent: bool
) -> None:
    path = tmp_path / "missing" / "empty.txt"
    monkeypatch.setattr(
        "gptme.hooks.get_confirmation", lambda **_: ConfirmationResult.confirm()
    )
    prompts: list[str] = []

    def confirm(preview: str) -> ConfirmationResult:
        prompts.append(preview)
        if approve_parent:
            return ConfirmationResult.confirm()
        return ConfirmationResult.skip()

    monkeypatch.setattr(save_tool, "get_confirmation", confirm)
    messages = list(execute_save(None, None, {"path": str(path), "content": ""}))

    assert len(prompts) == 1
    if approve_parent:
        assert path.read_bytes() == b""
        assert "created missing folder" in messages[0].content
    else:
        assert not path.parent.exists()
        assert [m.content for m in messages] == [DECLINED_CONTENT]


def test_save_tool_placeholders(tmp_path: Path):
    """Test that the save tool detects placeholder lines."""
    path = tmp_path / "test.txt"
    placeholders = [
        "# ... rest of content goes here",
        "// ... rest of content goes here",
        "# ...",
        "// ...",
        '""" ... """',
        "# ... rest of the content is the same ...",
    ]
    for placeholder in placeholders:
        content = f"First line\n{placeholder}\nLast line\n"
        messages = list(execute_save(content, [str(path)], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "placeholder lines" in messages[0].content


def test_append_tool(tmp_path: Path):
    """Test the append tool."""
    path = tmp_path / "test.txt"

    # Test appending to a new file
    content = "First line\n"
    messages = list(execute_append(content, [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert path.read_text() == content

    # Test appending to existing file
    content2 = "Second line\n"
    messages = list(execute_append(content2, [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert path.read_text() == content + content2


def test_append_tool_placeholders(tmp_path: Path):
    """Test that the append tool detects placeholder lines."""
    path = tmp_path / "test.txt"
    path.write_text("Existing content\n")

    placeholders = [
        "# ... rest of content goes here",
        "// ... rest of content goes here",
        "# ...",
        "// ...",
        '""" ... """',
        "# ... rest of the content is the same ...",
    ]
    for placeholder in placeholders:
        content = f"First line\n{placeholder}\nLast line\n"
        messages = list(execute_append(content, [str(path)], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "placeholder lines" in messages[0].content


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("final_newline", [False, True])
@pytest.mark.parametrize(
    "content",
    ["third\nfourth", "third\nfourth\n", "third\r\nfourth", "third\r\nfourth\r\n"],
)
def test_append_preserves_line_endings(
    tmp_path: Path, newline: bytes, final_newline: bool, content: str
) -> None:
    path = tmp_path / "existing.txt"
    original = newline.join([b"first", b"second"])
    if final_newline:
        original += newline
    path.write_bytes(original)

    messages = list(execute_append(content, [str(path)], None))

    assert len(messages) == 1
    assert "Appended to" in messages[0].content
    assert path.read_bytes() == newline.join(
        [b"first", b"second", b"third", b"fourth", b""]
    )


def test_save_tool_path_traversal_relative(tmp_path: Path):
    """Test that path traversal via relative paths is blocked."""
    import os

    # Change to tmp_path so we can test relative paths
    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        # Create a subdirectory to work from
        subdir = tmp_path / "work"
        subdir.mkdir()
        os.chdir(subdir)

        # Try to escape with ../ - should return error message
        messages = list(execute_save("test", ["../../escape.txt"], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Path traversal detected" in messages[0].content
    finally:
        os.chdir(original_cwd)


def test_save_tool_path_traversal_symlink(tmp_path: Path, requires_symlinks):
    """Test that symlink-based path traversal is blocked."""
    import os

    # Change to tmp_path so cwd is known
    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        # Create a directory outside the cwd
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()

        # Create work directory
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        os.chdir(work_dir)

        # Create a symlink in work_dir pointing to outside_dir
        symlink = work_dir / "escape_link"
        symlink.symlink_to(outside_dir)

        # Try to save through symlink - should return error message
        messages = list(execute_save("test", ["escape_link/secret.txt"], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Path traversal detected" in messages[0].content
    finally:
        os.chdir(original_cwd)


def test_append_tool_path_traversal_relative(tmp_path: Path):
    """Test that path traversal via relative paths is blocked for append."""
    import os

    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        subdir = tmp_path / "work"
        subdir.mkdir()
        os.chdir(subdir)

        # Should return error message (matches save tool behavior)
        messages = list(execute_append("test", ["../../escape.txt"], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Path traversal" in messages[0].content
    finally:
        os.chdir(original_cwd)


def test_append_outside_the_workspace_reads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The refusal must not tell what is in the file, or that there is one."""
    outside = tmp_path / "bank.csv"
    outside.write_bytes("Käse\n".encode("cp1252"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    def no_read(*args, **kwargs):
        raise AssertionError("read before the path was checked")

    monkeypatch.setattr("gptme.tools.save._read_tail_text", no_read)
    monkeypatch.setattr("gptme.tools.save._AppendTarget.inspect", no_read)
    (message,) = execute_append("Brötchen", ["../bank.csv"], None)
    assert "Path traversal detected" in message.content
    assert "UTF-8" not in message.content


def test_append_tool_path_traversal_symlink(tmp_path: Path, requires_symlinks):
    """Test that symlink-based path traversal is blocked for append."""
    import os

    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        os.chdir(work_dir)

        # Create a symlink in work_dir pointing to outside_dir
        symlink = work_dir / "escape_link"
        symlink.symlink_to(outside_dir)

        # Try to append through symlink - should return error message
        messages = list(execute_append("test", ["escape_link/secret.txt"], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Path traversal" in messages[0].content
    finally:
        os.chdir(original_cwd)


def test_read_text_safe_utf8(tmp_path: Path):
    """Test _read_text_safe with normal UTF-8 file."""
    path = tmp_path / "normal.txt"
    path.write_text("hello world\n")
    assert _read_text_safe(path) == "hello world\n"


def test_read_text_safe_binary(tmp_path: Path):
    """Test _read_text_safe returns None for binary files."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
    assert _read_text_safe(path) is None


def test_read_text_safe_nonexistent(tmp_path: Path):
    """Test _read_text_safe returns None for missing files."""
    path = tmp_path / "missing.txt"
    assert _read_text_safe(path) is None


def test_preview_save_binary_file(tmp_path: Path):
    """Test that preview_save handles binary files gracefully."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
    # When overwriting a binary file with text, show the full new content
    result = preview_save("new text content", path)
    assert result == "new text content"


def test_preview_append_binary_file(tmp_path: Path):
    """Test that preview_append handles binary files gracefully."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
    result = preview_append("appended text", path)
    assert result == "appended text"


def test_append_reads_only_the_end_of_a_large_file(tmp_path: Path):
    """Appending a line to a large log must not load the whole log."""
    path = tmp_path / "big.log"
    line = b"2026-12-24 12:00:00 worker finished a job\n"
    path.write_bytes(line * (20_000_000 // len(line)))
    size = path.stat().st_size

    tracemalloc.start()
    try:
        preview = preview_append("one more line\n", path)
        list(execute_append_impl("one more line\n", path))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < size / 4
    assert preview is not None
    text = line.decode().rstrip()
    assert preview.splitlines()[-4:] == [f" {text}"] * 3 + ["+one more line"]
    assert path.stat().st_size == size + len("one more line\n")


@pytest.mark.parametrize(
    "data",
    [
        b"x" * 200_000,
        "\u20ac".encode() * 60_000,
        b"x" * 200_000 + b"\n",
        b"first\n" + b"y" * 200_000 + b"\nlast",
    ],
)
def test_preview_append_file_with_very_long_lines(tmp_path: Path, data: bytes):
    path = tmp_path / "oneline.json"
    path.write_bytes(data)
    preview = preview_append("added\n", path)
    assert preview is not None
    assert preview.splitlines()[-1] == "+added"
    assert "-" not in {line[0] for line in preview.splitlines()}


@pytest.mark.parametrize("chunk", [1, 2, 3, 1024])
@pytest.mark.parametrize(
    "data",
    [b"", b"a", b"a\n", b"a\r\nb\r\n", b"a\r\nb\nc\n", b"a\r\nb\n", b"\r", b"a\rb\r\n"],
)
def test_line_endings_are_counted_across_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: bytes, chunk: int
):
    monkeypatch.setattr("gptme.tools.save._READ_CHUNK_BYTES", chunk)
    path = tmp_path / "f"
    path.write_bytes(data)
    target = _AppendTarget.inspect(path)
    assert target.newline == (detect_newline(data) if data else "")
    assert target.last_line_ended == (not data or data.endswith(b"\n"))


@pytest.mark.parametrize(
    "original",
    [
        # Read as Windows-1252, the "ž" is a "¾", and a save would keep it that way.
        "žltý kôň\r\n".encode("iso8859-2"),
        b"\xff\xfe" + "Empfänger\r\n".encode("utf-16-le"),
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe",
    ],
)
def test_save_refuses_file_in_other_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, original: bytes
) -> None:
    """Saving text read through a guessed encoding would make its errors permanent."""
    path = tmp_path / "bank.csv"
    path.write_bytes(original)

    def confirm(**kwargs):
        pytest.fail("asked to approve a save that is refused")

    monkeypatch.setattr("gptme.hooks.get_confirmation", confirm)
    messages = list(
        execute_save(original.decode("cp1252", "replace"), [str(path)], None)
    )

    assert path.read_bytes() == original
    assert len(messages) == 1
    assert "Save aborted" in messages[0].content
    assert "not valid UTF-8" in messages[0].content
    assert messages[0].metadata is not None
    assert messages[0].metadata["tool_status"] == "failed"


def test_save_refuses_other_encoding_before_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bank.csv"
    path.write_bytes(b"Empf\xe4nger\r\n")

    def hook(*args, **kwargs):
        pytest.fail("ran a hook for a save that is refused")

    monkeypatch.setattr("gptme.hooks.trigger_hook", hook)
    messages = list(save_tool.execute_save_impl("Empfänger", path))

    assert "Save aborted" in messages[0].content
    assert path.read_bytes() == b"Empf\xe4nger\r\n"


def test_append_to_binary_file(tmp_path: Path):
    """Test that append handles binary files without crashing."""
    path = tmp_path / "test.txt"
    # Write valid text first, then corrupt it with binary
    path.write_bytes(b"existing\xff\xfe")
    messages = list(execute_append("new line", [str(path)], None))
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "Appended to" in messages[0].content
    assert path.read_bytes() == b"existing\xff\xfe\nnew line\n"


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (b"caf\xe9", b"caf\xe9\nmore\nnext\n"),
        (b"caf\xe9\n", b"caf\xe9\nmore\nnext\n"),
        (b"caf\xe9\r\n", b"caf\xe9\r\nmore\r\nnext\r\n"),
        (b"caf\xe9\r\nold", b"caf\xe9\r\nold\r\nmore\r\nnext\r\n"),
    ],
)
def test_append_to_non_utf8_file_separates_and_preserves_line_endings(
    tmp_path: Path, original: bytes, expected: bytes
) -> None:
    """Appending must not treat a non-UTF-8 file as empty or mix its line endings."""
    path = tmp_path / "non-utf8.txt"
    path.write_bytes(original)

    messages = list(execute_append("more\nnext", [str(path)], None))

    assert len(messages) == 1
    assert "Appended to" in messages[0].content
    assert path.read_bytes() == expected


@pytest.mark.parametrize(
    ("original", "content", "reason"),
    [
        ("Empfänger;Betrag\r\n".encode("cp1252"), "Bäckerei;-7,40", "not valid UTF-8"),
        ("Получатель\n".encode("cp1251"), "Кафе", "not valid UTF-8"),
        (b"\xff\xfe" + "Empfänger\r\n".encode("utf-16-le"), "Bäckerei", "utf-16-le"),
        (b"\xfe\xff" + "plain\r\n".encode("utf-16-be"), "plain", "utf-16-be"),
        (b"\xff\xfe\0\0" + "plain\n".encode("utf-32-le"), "plain", "utf-32-le"),
        (b"\0\0\xfe\xff" + "plain\n".encode("utf-32-be"), "plain", "utf-32-be"),
        # The byte that isn't UTF-8 comes late, behind a character cut by a chunk.
        (b"x" + "ä".encode() * _READ_CHUNK_BYTES + b"\xe4\n", "ä", "not valid UTF-8"),
    ],
)
def test_append_does_not_mix_encodings(
    tmp_path: Path, original: bytes, content: str, reason: str
) -> None:
    """UTF-8 text at the end of a file in another encoding is garbled for its reader."""
    path = tmp_path / "bank.csv"
    path.write_bytes(original)

    messages = list(execute_append(content, [str(path)], None))

    assert path.read_bytes() == original
    assert len(messages) == 1
    assert "Append aborted" in messages[0].content
    assert reason in messages[0].content
    assert messages[0].metadata is not None
    assert messages[0].metadata["tool_status"] == "failed"


def test_append_to_large_utf8_file_with_characters_across_chunks(
    tmp_path: Path,
) -> None:
    path = tmp_path / "log.txt"
    original = b"x" + "ä".encode() * _READ_CHUNK_BYTES + b"\n"
    path.write_bytes(original)

    messages = list(execute_append("ö", [str(path)], None))

    assert "Appended to" in messages[0].content
    assert path.read_bytes() == original + "ö\n".encode()


def test_append_refuses_other_encoding_before_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bank.csv"
    path.write_bytes(b"Empf\xe4nger\r\n")

    def confirm(**kwargs):
        pytest.fail("asked to approve an append that is refused")

    monkeypatch.setattr("gptme.hooks.get_confirmation", confirm)
    messages = list(execute_append("Bäckerei", [str(path)], None))

    assert "Append aborted" in messages[0].content


def test_append_refuses_other_encoding_before_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also when the text only became a problem by an edit at the prompt."""
    path = tmp_path / "bank.csv"
    path.write_bytes(b"Empf\xe4nger\r\n")

    def hook(*args, **kwargs):
        pytest.fail("ran a hook for an append that is refused")

    monkeypatch.setattr("gptme.hooks.trigger_hook", hook)
    seen = _AppendTarget.inspect(path)
    assert seen.encoding_conflict("Baeckerei") is None
    messages = list(execute_append_impl("Bäckerei", path, seen=seen))

    assert len(messages) == 1
    assert "Append aborted" in messages[0].content
    assert path.read_bytes() == b"Empf\xe4nger\r\n"


@pytest.mark.parametrize(
    ("rewritten", "expected"),
    [
        # The same size, and the times don't move either: only the content tells.
        (b"K\xe4se\n", None),
        (b"abc\r\n", b"abc\r\n" + "Öl\r\n".encode()),
        # Another size.
        (b"abcd", b"abcd\n" + "Öl\n".encode()),
    ],
)
def test_append_looks_again_when_a_hook_changed_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rewritten: bytes,
    expected: bytes | None,
) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes(b"abcd\n")
    real_fstat = os.fstat
    long_ago = int(time.time()) - 10

    def fstat(fd: int) -> SimpleNamespace:
        """Times that stay in the past, as on a share whose clock is behind."""
        stat = real_fstat(fd)
        fields: dict[str, Any] = {
            n: getattr(stat, n) for n in ("st_mode", "st_dev", "st_ino", "st_size")
        }
        for name in ("st_mtime", "st_ctime"):
            fields |= {name: long_ago, f"{name}_ns": long_ago * 10**9}
        return SimpleNamespace(**fields)

    monkeypatch.setattr(save_tool.os, "fstat", fstat)

    def hook(hook_type: HookType, **kwargs: object) -> Iterator[Message]:
        if hook_type == HookType.FILE_SAVE_PRE:
            path.write_bytes(rewritten)
        yield from ()

    monkeypatch.setattr("gptme.hooks.trigger_hook", hook)
    messages = list(execute_append("Öl", [str(path)], None))

    assert path.read_bytes() == (expected or rewritten)
    assert ("Append aborted" in messages[0].content) == (expected is None)


def test_append_looks_again_when_the_file_changed_during_the_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes(b"abcd\n")

    def confirm(**kwargs: object) -> ConfirmationResult:
        path.write_bytes(b"K\xe4se\n")
        return ConfirmationResult.confirm()

    monkeypatch.setattr("gptme.hooks.get_confirmation", confirm)
    messages = list(execute_append("Öl", [str(path)], None))

    assert "Append aborted" in messages[0].content
    assert path.read_bytes() == b"K\xe4se\n"


@pytest.mark.parametrize("content", ["plain", "Bäckerei"])
def test_append_reads_the_whole_file_before_the_approval_and_before_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    """Each time once, for the encoding and the line endings together."""
    path = tmp_path / "big.log"
    path.write_bytes("Käse\n".encode() * 1000)
    reads: list[str] = []
    real_decoder = save_tool.codecs.getincrementaldecoder

    def decoder(encoding: str) -> Any:
        reads.append(encoding)
        return real_decoder(encoding)

    monkeypatch.setattr(save_tool.codecs, "getincrementaldecoder", decoder)
    messages = list(execute_append(content, [str(path)], None))

    assert "Appended to" in messages[0].content
    assert len(reads) == 2


@pytest.mark.parametrize("original", [b"old", b"first\r\nold"])
def test_append_refuses_unreadable_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, original: bytes
) -> None:
    """An inspection failure must not change existing bytes or run a hook."""
    path = tmp_path / "unreadable.txt"
    path.write_bytes(original)
    real_open = Path.open
    events: list[HookType] = []

    def fake_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == path:
            raise PermissionError("denied")
        return real_open(self, *args, **kwargs)

    def record_hook(hook_type: HookType, **kwargs: object) -> Iterator[Message]:
        events.append(hook_type)
        yield from ()

    def refuse(path: Path) -> int:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "open", fake_open)
    monkeypatch.setattr(save_tool, "_open_without_waiting", refuse)
    monkeypatch.setattr("gptme.hooks.trigger_hook", record_hook)

    messages = list(execute_append("more", [str(path)], None))

    with real_open(path, "rb") as f:
        assert f.read() == original
    assert events == []
    assert len(messages) == 1
    assert "cannot inspect" in messages[0].content
    metadata = messages[0].metadata
    assert metadata is not None
    assert metadata.get("tool_status") == "failed"


def test_get_preview_lang_binary_file(tmp_path: Path):
    """Test that binary files don't get diff preview highlighting."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
    assert _get_preview_lang(path) is None


def test_execute_save_skips_diff_preview_for_binary_file(tmp_path: Path, monkeypatch):
    """Test that save passes no preview language for binary files."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
    captured: dict[str, str | None] = {}

    def fake_execute_with_confirmation(*args, **kwargs):
        captured["preview_lang"] = kwargs["preview_lang"]
        yield Message("system", "stub")

    monkeypatch.setattr(
        save_tool, "execute_with_confirmation", fake_execute_with_confirmation
    )

    messages = list(save_tool.execute_save("", [str(path)], None))

    assert len(messages) == 1
    assert messages[0].content == "stub"
    assert captured["preview_lang"] is None


@pytest.mark.timeout(10)
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs not supported on Windows")
@pytest.mark.parametrize("execute", [execute_save, execute_append])
def test_save_append_refuse_fifo(tmp_path: Path, execute):
    """Writing to (or previewing) a FIFO blocks forever; the tool must refuse it."""
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    messages = list(execute("hello\n", [str(fifo)], None))
    assert len(messages) == 1
    assert "not a regular file" in messages[0].content


@pytest.mark.parametrize("execute", [execute_save, execute_append])
def test_save_append_refuse_directory(tmp_path: Path, execute):
    """A directory target gets a clear message, not an IsADirectoryError."""
    target = tmp_path / "adir"
    target.mkdir()
    messages = list(execute("hello\n", [str(target)], None))
    assert len(messages) == 1
    assert "not a regular file" in messages[0].content
    assert target.is_dir()


@pytest.mark.timeout(10)
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs not supported on Windows")
@pytest.mark.parametrize("execute_impl", [execute_save_impl, execute_append_impl])
def test_impl_rechecks_target_after_confirmation(tmp_path: Path, execute_impl):
    """A target swapped for a FIFO after confirmation must not hang the write."""
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    messages = list(execute_impl("hello\n", fifo))
    assert len(messages) == 1
    assert "not a regular file" in messages[0].content


@pytest.mark.timeout(10)
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs not supported on Windows")
def test_append_rechecks_target_after_create_confirmation(tmp_path: Path, monkeypatch):
    """A FIFO created during append's second confirmation is refused."""
    target = tmp_path / "pipe"

    def create_fifo(preview: str) -> ConfirmationResult:
        os.mkfifo(target)
        return ConfirmationResult.confirm()

    monkeypatch.setattr(save_tool, "get_confirmation", create_fifo)
    messages = list(execute_append_impl("hello\n", target))
    assert len(messages) == 1
    assert "not a regular file" in messages[0].content


@pytest.mark.timeout(10)
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs not supported on Windows")
def test_append_does_not_wait_for_a_fifo_swapped_in_before_the_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first check saw a regular file; the inspection must not open a FIFO."""
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    monkeypatch.setattr(save_tool, "_is_non_regular", lambda path: False)
    monkeypatch.setattr(save_tool, "_get_preview_lang", lambda *args: None)
    messages = list(execute_append("hello\n", [str(fifo)], None))
    assert len(messages) == 1
    assert "not a regular file" in messages[0].content


def test_failed_save_preview_is_marked_failed(tmp_path: Path) -> None:
    """A save that cannot even be previewed carries tool_status=failed (#5152)."""
    blocker = tmp_path / "file"
    blocker.write_text("")
    target = blocker / "x.txt"  # parent is a regular file

    messages = list(execute_save("content\n", [str(target)], None))
    assert messages[-1].content.startswith("Cannot preview save")
    assert (messages[-1].metadata or {}).get("tool_status") == "failed"


def test_execute_with_confirmation_marks_swallowed_error_failed(
    tmp_path: Path, monkeypatch
) -> None:
    """An exception caught by execute_with_confirmation carries tool_status=failed.

    The error used to be a plain system message, so the server reported a
    failed save as completed (#5152).
    """
    from gptme.util.ask_execute import execute_with_confirmation

    # Production behavior: the helper only re-raises under pytest.
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    target = tmp_path / "x.txt"

    def fail(content, path):
        raise FileNotFoundError(2, "No such file or directory", str(path))

    messages = list(
        execute_with_confirmation(
            "content\n",
            [str(target)],
            None,
            execute_fn=fail,
            get_path_fn=lambda code, args, kwargs: target,
            allow_edit=False,
        )
    )
    assert messages[-1].content.startswith("Error during execution:")
    assert (messages[-1].metadata or {}).get("tool_status") == "failed"


def test_save_keeps_the_byte_order_mark(tmp_path: Path):
    """Windows PowerShell 5.1 and Excel need the mark to read a file as UTF-8."""
    path = tmp_path / "a.ps1"
    path.write_bytes("\ufeffWrite-Host 'Grüße'\r\nexit 0\r\n".encode())
    content = "Write-Host 'Grüße'\nexit 1\n"

    # The first line hasn't changed, so neither preview shows it as removed
    for preview in (
        preview_save(content, path),
        _SaveBaseline.capture(path).preview(content, path),
    ):
        assert preview and "+exit 1" in preview
        assert "-\ufeffWrite-Host" not in preview

    list(execute_save(content, [str(path)], None))
    assert path.read_bytes() == "\ufeffWrite-Host 'Grüße'\r\nexit 1\r\n".encode()

    # The mark itself is not doubled, and a new file gets none
    list(execute_save("\ufeff" + content, [str(path)], None))
    assert path.read_bytes() == "\ufeffWrite-Host 'Grüße'\r\nexit 1\r\n".encode()
    new = tmp_path / "b.ps1"
    list(execute_save(content, [str(new)], None))
    assert new.read_bytes() == content.encode()
