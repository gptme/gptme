from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.constants import IMAGE_EXTS
from gptme.util.context import _find_potential_paths


def test_prompt_input_uses_prompt_toolkit(monkeypatch):
    from gptme.chat import prompt_input

    prompts: list[str] = []

    def get_input(prompt: str) -> str:
        prompts.append(prompt)
        return "hello"

    monkeypatch.setattr("gptme.util.prompt.get_input", get_input)
    assert prompt_input(" User ") == "hello"
    assert prompts == ["User: "]


def test_prompt_user_records_history(monkeypatch):
    import importlib

    chat = importlib.import_module("gptme.chat")
    history: list[str] = []
    monkeypatch.setattr(chat, "prompt_input", lambda *args: "hello")
    monkeypatch.setattr(chat, "print_bell", lambda: None)
    monkeypatch.setattr(chat, "flush_stdin", lambda: None)
    monkeypatch.setattr("gptme.util.prompt.add_history", history.append)

    assert chat.prompt_user() == "hello"
    assert history == ["hello"]


def test_find_potential_paths(tmp_path, monkeypatch):
    # Create some test files
    (tmp_path / "test.txt").touch()
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir/file.py").touch()

    # Change to temp directory for testing
    monkeypatch.chdir(tmp_path)

    # Test various path formats
    content = """
Here are some paths:
/absolute/path
~/home/path
./relative/path
test.txt
subdir/file.py
http://example.com
https://example.com/path

```python
# This path should be ignored
ignored_path = "/path/in/codeblock"
```

More text with `wrapped/path` and path.with.dots
        """

    paths = _find_potential_paths(content)

    # Check expected paths are found
    assert "/absolute/path" in paths
    assert "~/home/path" in paths
    assert "./relative/path" in paths
    assert "test.txt" in paths  # exists in tmp_path
    assert "subdir/file.py" in paths  # exists in tmp_path
    assert "http://example.com" in paths
    assert "https://example.com/path" in paths
    assert "wrapped/path" in paths

    # Check paths in codeblocks are ignored
    assert "/path/in/codeblock" not in paths

    # Check non-paths are ignored
    assert "path.with.dots" not in paths


def test_find_potential_paths_empty():
    # Test with empty content
    assert _find_potential_paths("") == []

    # Test with no paths
    assert _find_potential_paths("just some text") == []


def test_find_potential_paths_deduplication():
    """Paths mentioned multiple times should appear only once in the result."""
    content = """
    See `./scripts/foo.py --flag` for details.
    Also `./scripts/foo.py --other` does the same.
    And again: `./scripts/foo.py`
    The plain word /abs/path appears twice: /abs/path
    """
    paths = _find_potential_paths(content)

    # Each unique path must appear exactly once, even if mentioned multiple times
    assert paths.count("./scripts/foo.py --flag") == 1
    assert paths.count("/abs/path") == 1

    # All unique paths should still be present
    assert "./scripts/foo.py --flag" in paths
    assert "/abs/path" in paths


def test_include_paths_no_duplicate_embeddings(tmp_path, monkeypatch):
    """include_paths must not embed the same file content multiple times."""
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    data_file = tmp_path / "data.txt"
    data_file.write_text("unique-content-marker")

    # Reference the same file four times
    msg = Message(
        "user",
        "See data.txt and `@data.txt`. Then `@data.txt` again and @data.txt.",
    )
    result = include_paths(msg)

    # The unique marker should appear exactly once, not four times
    assert result.content.count("unique-content-marker") == 1


def test_include_paths_disabled_via_env_var(tmp_path, monkeypatch):
    """Test that GPTME_DISABLE_PATH_INCLUDE skips all path expansion."""
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.chdir(tmp_path)
    data_file = tmp_path / "data.txt"
    data_file.write_text("sensitive-content-should-not-appear")

    monkeypatch.setenv("GPTME_DISABLE_PATH_INCLUDE", "1")

    msg = Message("user", "See `@data.txt` for details")
    result = include_paths(msg)

    # The file content should NOT appear when the env var is set
    assert "sensitive-content-should-not-appear" not in result.content
    assert result.files == []


@pytest.mark.parametrize("falsy_val", ["0", "false", "False", "no", "off", ""])
def test_include_paths_not_disabled_by_falsy_env_var(tmp_path, monkeypatch, falsy_val):
    """Test that GPTME_DISABLE_PATH_INCLUDE=false/0/no/off does NOT disable expansion."""
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.chdir(tmp_path)
    data_file = tmp_path / "data.txt"
    data_file.write_text("content-should-appear")

    if falsy_val:
        monkeypatch.setenv("GPTME_DISABLE_PATH_INCLUDE", falsy_val)
    else:
        monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)

    msg = Message("user", "See `@data.txt` for details")
    result = include_paths(msg)

    # Content SHOULD appear — falsy values must not disable expansion
    assert "content-should-appear" in result.content


def test_is_interactive_mode_false_inside_async_loop():
    """A running event loop must override the registered interactive CLI hook."""
    import asyncio

    from gptme.hooks import HookType, register_hook, unregister_hook
    from gptme.hooks.cli_confirm import cli_confirm_hook
    from gptme.util.context import _is_interactive_mode

    register_hook("cli_confirm", HookType.TOOL_CONFIRM, cli_confirm_hook)
    try:
        assert _is_interactive_mode() is True

        async def _check():
            assert _is_interactive_mode() is False

        asyncio.run(_check())
    finally:
        unregister_hook("cli_confirm", HookType.TOOL_CONFIRM)


def test_include_paths_skips_system_messages():
    """Test that include_paths skips role=system messages (tool output) entirely."""
    from gptme.message import Message
    from gptme.util.context import include_paths

    # A system message with path-like content (e.g. tool output)
    content = """
<tool_use>
<cmd>cat /path/inside/tool/output.txt</cmd>
</tool_use>

<result>
Content from /path/in/result/data.csv
</result>

Also /some/path/in/system/message.txt
    """

    msg = Message("system", content)
    result = include_paths(msg)

    # system messages should be returned unchanged (no paths extracted)
    assert result == msg
    assert result.files == []


def test_find_potential_paths_punctuation():
    # Test paths with trailing punctuation
    content = """
    Look at ~/file.txt!
    Check /path/to/file?
    See ./local/path.
    Visit https://example.com,
    """

    paths = _find_potential_paths(content)
    assert "~/file.txt" in paths
    assert "/path/to/file" in paths
    assert "./local/path" in paths
    assert "https://example.com" in paths


def test_find_potential_paths_ignores_unknown_user_tilde():
    """`~x/2` (no user x) is prose, and expanduser() raises on it (crashed TUI)."""
    from gptme.message import Message
    from gptme.util.context import include_paths

    # an unlikely user name, so the test holds on hosts that have a user "x"
    content = "Inhale ~nosuchuser-gptme/2 seconds, then check ~/file.txt"
    assert _find_potential_paths(content) == ["~/file.txt"]
    include_paths(Message("user", content))


def test_include_paths_error_sends_prompt_as_typed(tmp_path, monkeypatch):
    """Any error while attaching paths must not crash the chat and lose the prompt."""
    from gptme.message import Message
    from gptme.util import context

    calls: list[str] = []

    def boom(word: str, **kwargs) -> str:
        calls.append(word)
        raise RuntimeError("boom")

    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.setattr(context, "use_fresh_context", lambda: False)
    monkeypatch.setattr(context, "_resource_to_codeblock", boom)
    path = tmp_path / "source.txt"
    path.write_text("source")
    msg = Message("user", f"look at @{path}")
    assert context.include_paths(msg) is msg
    assert calls == [str(path)]


def test_find_potential_paths_bare_names(tmp_path, monkeypatch):
    """A bare cwd entry counts only as a filename with an extension: "journal"
    in prose must not attach the journal/ listing."""
    (tmp_path / "journal").mkdir()
    (tmp_path / "README.md").write_text("x")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.archive").mkdir()
    (tmp_path / "Makefile").write_text("x")
    content = "journal and persist, see README.md, notes.archive and `journal`"
    assert _find_potential_paths(content) == ["README.md"]
    # explicit @-references attach any existing entry
    assert _find_potential_paths("see @journal and @Makefile") == [
        "journal",
        "Makefile",
    ]
    assert _find_potential_paths("see journal/ and ./journal") == [
        "journal/",
        "./journal",
    ]


def test_find_potential_paths_ignores_lone_slash():
    """Prose/markdown ' / ' is not a filesystem path (#3758)."""
    assert _find_potential_paths("**Still open / not done:**") == []
    assert _find_potential_paths("also file the rm -rf / false-positive") == []
    assert "/" not in _find_potential_paths("use `/` as the separator")
    assert "//" not in _find_potential_paths("see // for details")
    # Real absolute paths must still be detected
    assert "/tmp/foo" in _find_potential_paths("clean /tmp/foo afterwards")
    assert "/tmp" in _find_potential_paths("rm -rf /tmp,")


def test_find_potential_paths_at_prefix(tmp_path, monkeypatch):
    """Test that @-prefixed paths are detected and the @ is stripped."""
    (tmp_path / "main.py").touch()
    (tmp_path / "src").mkdir()
    (tmp_path / "src/utils.py").touch()
    monkeypatch.chdir(tmp_path)

    content = """
    Check @src/utils.py for the implementation.
    Also look at @/absolute/path and @./relative/path.
    In backticks: `@main.py` and `@~/home/config`.
    """

    paths = _find_potential_paths(content)

    # @ prefix should be stripped in the returned paths
    assert "src/utils.py" in paths
    assert "/absolute/path" in paths
    assert "./relative/path" in paths
    assert "main.py" in paths
    assert "~/home/config" in paths

    # Original @-prefixed forms should NOT be in the result
    assert "@src/utils.py" not in paths
    assert "@main.py" not in paths


def test_find_potential_paths_at_prefix_bare_at():
    """Test that bare @ without a path is not detected."""
    content = "Send email to bob@ or use @ symbol"
    paths = _find_potential_paths(content)
    # bare @ or email-like should not be matched
    assert not any("@" in p or p == "" for p in paths)


def test_find_potential_paths_at_prefix_handles(tmp_path, monkeypatch):
    """Test that @username-style social handles are NOT treated as path references."""
    monkeypatch.chdir(tmp_path)  # clean dir with no matching files
    content = "Thanks @alice and @bob, see @charlie for details"
    paths = _find_potential_paths(content)
    # Social handles without slash should not be matched
    assert "alice" not in paths
    assert "bob" not in paths
    assert "charlie" not in paths
    assert "@alice" not in paths


def test_include_paths_at_prefix(tmp_path, monkeypatch):
    """Integration test: @file.txt in user prompt → file content included."""
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    test_file = tmp_path / "config.toml"
    test_file.write_text("[settings]\nkey = 'value'\n")

    msg = Message("user", "Please review @config.toml")
    result = include_paths(msg)

    # File content should be included in the message
    assert "key = 'value'" in result.content


def test_embed_attached_file_content_separator(tmp_path):
    """File contents should be separated from message content by double newlines."""
    from gptme.message import Message
    from gptme.util.context import embed_attached_file_content

    # Create a test file
    test_file = tmp_path / "test.py"
    test_file.write_text("print('hello')")

    # Message with content and an attached file
    msg = Message("user", "Check this file", files=[test_file])
    result = embed_attached_file_content(msg, workspace=tmp_path)

    # The file content should be separated from the message content
    assert result.content.startswith("Check this file\n\n")
    assert "print('hello')" in result.content
    # File should be removed from files list (embedded as text)
    assert test_file not in result.files


def test_embed_attached_file_content_multiple_files(tmp_path):
    """Multiple embedded files should each be separated by double newlines."""
    from gptme.message import Message
    from gptme.util.context import embed_attached_file_content

    # Create test files
    file_a = tmp_path / "a.py"
    file_a.write_text("code_a")
    file_b = tmp_path / "b.py"
    file_b.write_text("code_b")

    msg = Message("user", "Review these", files=[file_a, file_b])
    result = embed_attached_file_content(msg, workspace=tmp_path)

    # Both files should be embedded with proper separation
    assert result.content.startswith("Review these\n\n")
    assert "code_a" in result.content
    assert "code_b" in result.content
    # The two codeblocks should be separated by double newlines
    assert "\n\n````" in result.content


def test_embed_attached_file_content_no_files():
    """Message without files should be returned unchanged."""
    from gptme.message import Message
    from gptme.util.context import embed_attached_file_content

    msg = Message("user", "No files here")
    result = embed_attached_file_content(msg)

    assert result.content == "No files here"


def test_parse_prompt_files_long_string():
    """Long strings that exceed filesystem limits should return None, not raise."""
    from gptme.util.context import _parse_prompt_files

    # A string that's too long to be a valid path (most systems limit to ~4096 chars)
    long_string = "/" + "a" * 5000

    # Should return None (not a path), not raise OSError
    result = _parse_prompt_files(long_string)
    assert result is None


def test_find_potential_paths_ignores_xml_tags():
    """Paths inside XML tags should not be extracted (e.g. user pastes tool output)."""
    content = """
Here is some user text mentioning /real/path/to/file.txt.

<tool_use>
<cmd>cat /path/inside/xml/tag.txt</cmd>
</tool_use>

<result>
Contents from /another/xml/path.csv
</result>

Also check `./outside/xml.py` which should be found.
"""
    paths = _find_potential_paths(content)

    # Paths outside XML tags should be found
    assert "/real/path/to/file.txt" in paths
    assert "./outside/xml.py" in paths

    # Paths inside XML tags should be ignored
    assert "/path/inside/xml/tag.txt" not in paths
    assert "/another/xml/path.csv" not in paths


def test_include_paths_image_auto_attach(tmp_path, monkeypatch):
    """Explicit image references should be attached to msg.files.

    This verifies the full pipeline: _find_potential_paths detects the path,
    _parse_prompt_files validates it as a supported binary format, and
    include_paths adds it to msg.files (not embedded as text content).
    """
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    # Create a minimal PNG file (valid header)
    img_file = tmp_path / "test.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    # User message with an explicit image reference
    msg = Message("user", f"@{img_file}")
    result = include_paths(msg, workspace=None)

    # Image should be in msg.files (not embedded as text)
    assert len(result.files) == 1
    assert Path(str(result.files[0])).name == "test.png"
    # Original content should be preserved (not modified)
    assert str(img_file) in result.content


@pytest.mark.parametrize("ext", IMAGE_EXTS)
def test_every_sendable_image_type_can_be_attached(tmp_path, monkeypatch, ext):
    """An image type the providers accept must not be dropped without a word."""
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    img_file = tmp_path / f"picture.{ext}"
    img_file.write_bytes(b"\xff\xfe\x80\x00" * 20)

    result = include_paths(Message("user", f"what is this? @{img_file}"))

    assert [Path(str(f)).name for f in result.files] == [img_file.name]


def test_include_paths_image_in_text(tmp_path, monkeypatch):
    """Explicit image references embedded in natural language should attach.

    Simulates the scenario where a user types 'View this image @~/test.png'
    or a paste handler inserts 'View this image: @/path/to/image.png'.
    """
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    # Create a minimal PNG file
    img_file = tmp_path / "screenshot.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    # User message with image path embedded in text (like paste handler output)
    msg = Message("user", f"View this image: @{img_file}")
    result = include_paths(msg, workspace=None)

    # Image should be auto-attached to msg.files
    assert len(result.files) == 1
    assert Path(str(result.files[0])).name == "screenshot.png"


def test_include_paths_per_message_size_budget(tmp_path, monkeypatch, caplog):
    """include_paths must stop embedding files once the per-message budget is exceeded."""
    import logging

    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)

    # Create several moderately sized files that collectively exceed the budget
    # INCLUDE_PATHS_MAX_CONTENT = 200_000. Create 3 files at ~80KB each (~240KB total)
    chunk_size = 80_000
    files = []
    for i in range(3):
        f = tmp_path / f"doc_{i}.txt"
        # Use unique per-file content so dedup doesn't interfere
        body = f"marker_{i}_" + "x" * (chunk_size - len(f"marker_{i}_"))
        f.write_text(body)
        files.append(f)

    # Reference all three files in the message
    refs = "\n".join(f"`@{f.name}`" for f in files)
    msg = Message("user", f"Read these:\n{refs}")
    caplog.set_level(logging.WARNING)

    result = include_paths(msg)

    # First two files should be embedded (~160KB), third should be skipped
    assert "marker_0_" in result.content
    assert "marker_1_" in result.content
    assert "marker_2_" not in result.content

    # Warning should be logged about the skipped paths
    log_messages = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("per-message content budget reached" in m for m in log_messages)
    assert any("doc_2.txt" in m for m in log_messages)

    # Skipped file must not be attached via msg.files (budget bypass via _parse_prompt_files)
    attached_names = [f.name for f in (result.files or []) if isinstance(f, Path)]
    assert "doc_2.txt" not in attached_names


def test_embed_attached_preserves_image_files(tmp_path):
    """Images in msg.files should survive embed_attached_file_content.

    Text files get embedded as codeblocks and removed from msg.files.
    Image files (binary) should remain in msg.files for provider-specific
    handling (base64 encoding in _process_file).
    """
    from gptme.message import Message
    from gptme.util.context import embed_attached_file_content

    # Create both a text file and an image file
    text_file = tmp_path / "readme.txt"
    text_file.write_text("hello world")

    img_file = tmp_path / "photo.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    msg = Message("user", "Check these files", files=[text_file, img_file])
    result = embed_attached_file_content(msg, workspace=tmp_path)

    # Text file should be embedded in content and removed from files
    assert "hello world" in result.content
    assert not any(Path(str(f)).name == "readme.txt" for f in result.files)

    # Image file should remain in files (not embedded)
    assert any(Path(str(f)).name == "photo.png" for f in result.files)


def test_image_auto_attach_end_to_end(tmp_path, monkeypatch):
    """End-to-end test: image path in user text → include_paths → embed → msgs2dicts.

    Verifies that an image mentioned by path in a user message survives the
    full message processing pipeline and appears in the final dict's files list.
    """
    from gptme.message import Message, msgs2dicts
    from gptme.util.context import embed_attached_file_content, include_paths

    # Ensure GPTME_DISABLE_PATH_INCLUDE does not interfere
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)

    # Create a minimal PNG
    img_file = tmp_path / "paste_20260225.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    # Step 1: include_paths extracts the image path
    msg = Message("user", f"@{img_file}")
    msg = include_paths(msg, workspace=None)
    assert len(msg.files) == 1, "include_paths should detect and attach image"

    # Step 2: embed_attached_file_content preserves images
    msg = embed_attached_file_content(msg, workspace=None)
    assert len(msg.files) == 1, (
        "embed should preserve image in files (not embed as text)"
    )

    # Step 3: msgs2dicts preserves files for provider processing
    dicts = msgs2dicts([msg])
    assert "files" in dicts[0], "files should be present in message dict"
    assert len(dicts[0]["files"]) == 1, "image file should survive serialization"


def test_chained_prompts_continue_after_complete():
    """When the complete tool fires mid-way through chained prompts, remaining
    prompts should still be processed.

    Regression test for: gptme 'prompt1' - 'prompt2' exits after prompt1 if
    the LLM calls the complete tool, never processing prompt2.
    """
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.message import Message
    from gptme.tools.complete import SessionCompleteException

    # gptme/__init__.py does `from .chat import chat`, which shadows the
    # gptme.chat MODULE attribute with the chat FUNCTION on the gptme package.
    # patch("gptme.chat.X") resolves gptme.chat via getattr(gptme, 'chat') and
    # gets the function, not the module. Use sys.modules to get the real module.
    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = Path("/tmp")
    manager.logdir = Path("/tmp/logdir")

    call_count = 0

    def mock_process(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First prompt: LLM calls complete tool
            raise SessionCompleteException("first prompt done")
        # Second prompt: completes normally

    prompt_queue = [Message("user", "first prompt"), Message("user", "second prompt")]

    with (
        patch.object(
            _chat_mod, "_process_message_conversation", side_effect=mock_process
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
    ):
        # Should NOT raise — queue has a second prompt, so complete should not exit
        _run_chat_loop(
            manager=manager,
            prompt_queue=prompt_queue,
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=False,
        )

    assert call_count == 2, "Both chained prompts should have been processed"


def test_chained_prompts_complete_exits_when_last():
    """When complete fires on the last (or only) chained prompt, exit normally."""
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.message import Message
    from gptme.tools.complete import SessionCompleteException

    # See test_chained_prompts_continue_after_complete for why we use sys.modules.
    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = Path("/tmp")
    manager.logdir = Path("/tmp/logdir")

    def mock_process(*args, **kwargs):
        raise SessionCompleteException("done")

    prompt_queue = [Message("user", "only prompt")]

    with (
        patch.object(
            _chat_mod, "_process_message_conversation", side_effect=mock_process
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
        pytest.raises(SessionCompleteException),
    ):
        # Should raise — no more prompts in queue after this one
        _run_chat_loop(
            manager=manager,
            prompt_queue=prompt_queue,
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=False,
        )


@pytest.mark.parametrize("mode", ["plain", "explicit", "legacy"])
def test_chained_prompt_paths_are_read_when_executed(tmp_path, monkeypatch, mode):
    """Queued prompts read current contents only when attachment was requested."""
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1" if mode == "legacy" else "0")
    reference = "@notes.txt" if mode == "explicit" else "notes.txt"

    data_file = tmp_path / "notes.txt"
    data_file.write_text("before")

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = tmp_path
    manager.logdir = tmp_path / "logdir"

    appended_messages: list[Message] = []
    manager.append.side_effect = appended_messages.append

    call_count = 0

    def mock_process(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            data_file.write_text("after")

    with (
        patch.object(
            _chat_mod, "_process_message_conversation", side_effect=mock_process
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[
                Message("user", "update the file"),
                Message("user", reference),
            ],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=False,
        )

    assert call_count == 2, "Both chained prompts should have been processed"
    assert len(appended_messages) == 2
    if mode == "plain":
        assert appended_messages[1].content == reference
    else:
        assert "after" in appended_messages[1].content
    assert "before" not in appended_messages[1].content


def test_external_queued_prompts_are_drained_between_turns(tmp_path):
    """Queued prompts on disk should be picked up by the next loop iteration."""
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.prompt_queue import get_prompt_queue_path, queue_prompt

    _chat_mod = sys.modules["gptme.chat"]

    logdir = tmp_path / "chat"
    logdir.mkdir()
    queue_prompt(logdir, "queued prompt")

    manager = MagicMock(current_branch="main")
    manager.log = MagicMock()
    manager.workspace = tmp_path
    manager.logdir = logdir

    processed: list[str] = []

    def mock_append(msg):
        processed.append(msg.content)

    manager.append.side_effect = mock_append

    with (
        patch.object(_chat_mod, "_process_message_conversation", return_value=None),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=False,
        )

    assert processed == ["queued prompt"]
    assert not get_prompt_queue_path(logdir).exists()


def test_turn_pre_hook_runs_once_per_prompt():
    """TURN_PRE should fire once when a queued prompt becomes an active turn."""
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.hooks import HookType
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = Path("/tmp")
    manager.logdir = Path("/tmp/logdir")

    seen_hooks = []

    def track_hooks(hook_type, *args, **kwargs):
        del args, kwargs
        seen_hooks.append(hook_type)
        return []

    with (
        patch.object(_chat_mod, "_process_message_conversation", return_value=None),
        patch.object(_chat_mod, "trigger_hook", side_effect=track_hooks),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "queued prompt")],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=False,
        )

    assert seen_hooks.count(HookType.TURN_PRE) == 1


def test_complete_checks_external_queue_before_exiting(tmp_path):
    """External queued prompts should keep the loop alive after complete."""
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.message import Message
    from gptme.prompt_queue import get_prompt_queue_path, queue_prompt
    from gptme.tools.complete import SessionCompleteException

    _chat_mod = sys.modules["gptme.chat"]

    logdir = tmp_path / "chat"
    logdir.mkdir()
    queue_prompt(logdir, "queued follow-up")

    manager = MagicMock(current_branch="main")
    manager.log = MagicMock()
    manager.workspace = tmp_path
    manager.logdir = logdir

    call_count = 0

    def mock_process(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise SessionCompleteException("first prompt done")

    with (
        patch.object(
            _chat_mod, "_process_message_conversation", side_effect=mock_process
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "first prompt")],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=False,
        )

    assert call_count == 2
    assert not get_prompt_queue_path(logdir).exists()


def test_complete_hook_does_not_refire_on_next_prompt():
    """complete_hook must not raise when the complete tool call is in a prior turn.

    Regression: complete_hook scanned the entire conversation history and would
    re-raise SessionCompleteException on the second chained prompt because the
    last assistant message still contained the `complete` tool call from turn 1.
    Fix: only look at assistant messages AFTER the most recent user message.
    """
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.complete import complete_hook

    # complete tool is disabled_by_default — init with it enabled so
    # ToolUse.iter_from_content can recognise the ```complete``` block.
    init_tools(allowlist=["complete"])

    # Simulate message history after processing the first chained prompt:
    #   user1 → assistant1 (calls `complete`) → system ("Task complete") → user2
    # When GENERATION_PRE fires for user2, these are the messages in the log.
    messages = [
        Message("system", "You are an assistant."),
        Message("user", "first prompt"),
        Message("assistant", "```complete\n```"),
        Message("system", "Task complete. Autonomous session finished."),
        Message("user", "second prompt"),  # current turn starts here
    ]

    # complete_hook must NOT raise — the complete call belongs to the previous turn.
    result = list(complete_hook(messages))
    assert result == []


def test_complete_hook_fires_in_current_turn():
    """complete_hook must raise when the complete tool call is in the current turn."""
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.complete import SessionCompleteException, complete_hook

    # complete tool is disabled_by_default — init with it enabled.
    init_tools(allowlist=["complete"])

    # Simulate history where LLM has just called `complete` in the current turn:
    #   user1 → assistant1 (calls `complete`) → system ("Task complete")
    # When GENERATION_PRE fires again (loop continuing), these are the messages.
    messages = [
        Message("system", "You are an assistant."),
        Message("user", "first prompt"),
        Message("assistant", "```complete\n```"),
        Message("system", "Task complete. Autonomous session finished."),
    ]

    # complete_hook MUST raise — complete was called in the current turn.
    with pytest.raises(SessionCompleteException):
        list(complete_hook(messages))


def _rate_limit_error(*, tagged: bool = True):
    """An openai RateLimitError like the one in issue #3668.

    Tagged errors simulate the provider call inside ``reply()``; untagged
    errors simulate a tool or hook using the OpenAI SDK.
    """
    from openai import RateLimitError

    from gptme.llm import mark_llm_reply_origin

    response = MagicMock()
    response.status_code = 429
    err = RateLimitError("upstream rate-limited", response=response, body=None)
    if tagged:
        mark_llm_reply_origin(err)
    return err


def test_should_prompt_after_provider_error_system_message():
    """A trailing LLM-failure system message must return control to the user.

    Crash recovery still auto-continues on a trailing *user* message. The
    provider-error path must not take that branch — otherwise the loop
    immediately re-calls the provider and hammers a still-down API.
    """
    from gptme.chat import _should_prompt_for_input
    from gptme.constants import INTERRUPT_CONTENT, LLM_REQUEST_FAILED_PREFIX
    from gptme.logmanager import Log
    from gptme.message import Message

    failed = Log(
        [
            Message("user", "hello"),
            Message("system", f"{LLM_REQUEST_FAILED_PREFIX} RateLimitError"),
        ]
    )
    assert _should_prompt_for_input(failed) is True

    # Existing crash-recovery path: trailing user message auto-generates.
    assert _should_prompt_for_input(Log([Message("user", "hello")])) is False

    # A newer user turn supersedes the failure marker. Scanning past it
    # would stall crash-recovery / queued follow-ups (P2 6fc9a6d00154).
    recovered = Log(
        [
            Message("user", "hello"),
            Message("system", f"{LLM_REQUEST_FAILED_PREFIX} RateLimitError"),
            Message("user", "try again"),
        ]
    )
    assert _should_prompt_for_input(recovered) is False

    # Hook system messages after the marker must still return to the user.
    hooked = Log(
        [
            Message("user", "hello"),
            Message("system", f"{LLM_REQUEST_FAILED_PREFIX} RateLimitError"),
            Message("system", "cost: $0.01"),
        ]
    )
    assert _should_prompt_for_input(hooked) is True
    interrupted_then_user = Log(
        [
            Message("user", "hello"),
            Message("assistant", "hi"),
            Message("system", INTERRUPT_CONTENT),
            Message("user", "continue"),
        ]
    )
    assert _should_prompt_for_input(interrupted_then_user) is False

    # Tool results are also system messages. A tool whose output happens to
    # start with the failure prefix must not steal control from the turn.
    tool_result = Log(
        [
            Message("user", "hello"),
            Message("assistant", "calling tool"),
            Message(
                "system",
                f"{LLM_REQUEST_FAILED_PREFIX} fake tool output",
                call_id="call_1",
            ),
        ]
    )
    assert _should_prompt_for_input(tool_result) is False

    # A hook-appended system message after a completed assistant turn (e.g. the
    # budget reminder from the autocompact TURN_POST hook) must NOT start an
    # unrequested model turn. The underlying turn ended on assistant, so we
    # should still prompt for user input.
    with_budget_reminder = Log(
        [
            Message("user", "do something"),
            Message("assistant", "done"),
            Message(
                "system",
                "Context is approaching its compaction budget. ...",
                metadata={"compaction_reminder_view": ""},
            ),
        ]
    )
    assert _should_prompt_for_input(with_budget_reminder) is True

    # Idle child/watch notices after an assistant turn must still prompt, so
    # Ctrl-D exits instead of crash-recovering into an unrequested generation.
    with_idle_notice = Log(
        [
            Message("user", "delegate"),
            Message("assistant", "done"),
            Message(
                "system",
                "⏳ Subagent 'child' progress: working",
                metadata={"idle_notification": True},
            ),
        ]
    )
    assert _should_prompt_for_input(with_idle_notice) is True


def test_should_prompt_after_max_steps_stop():
    """A trailing GPTME_MAX_STEPS stop message must return control to the user.

    Without this, the scan sees a system message that doesn't match the
    assistant/decline/error control markers and auto-generates another turn,
    bypassing the step limit on every call (Greptile P1 on PR #4174).
    """
    from gptme.chat import _should_prompt_for_input
    from gptme.constants import MAX_STEPS_STOP_PREFIX
    from gptme.logmanager import Log
    from gptme.message import Message

    stop = Message(
        "system", f"{MAX_STEPS_STOP_PREFIX} (3)", metadata={"max_steps_stop": True}
    )
    stopped = Log(
        [
            Message("user", "do it"),
            Message("assistant", "```shell\npwd\n```"),
            Message("system", "/home/user"),
            stop,
        ]
    )
    assert _should_prompt_for_input(stopped) is True

    # A newer user turn supersedes the stop marker.
    resumed = Log(
        [
            Message("user", "do it"),
            Message("assistant", "working..."),
            stop,
            Message("user", "continue"),
        ]
    )
    assert _should_prompt_for_input(resumed) is False

    # Hook system messages after the marker must still return to the user.
    hooked = Log(
        [
            Message("user", "do it"),
            Message("assistant", "working..."),
            stop,
            Message("system", "cost: $0.01"),
        ]
    )
    assert _should_prompt_for_input(hooked) is True


def test_max_steps_stop_is_tagged_and_survives_reload(tmp_path, monkeypatch):
    import importlib

    from gptme.chat import _process_message_conversation, _should_prompt_for_input
    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager([Message("user", "run tools")], logdir=tmp_path / "chat")
    monkeypatch.setenv("GPTME_MAX_STEPS", "1")
    monkeypatch.setattr(
        chat_module, "step", lambda *_a, **_k: iter([Message("assistant", "working")])
    )
    monkeypatch.setattr(chat_module, "trigger_hook", lambda *_a, **_k: [])
    monkeypatch.setattr(chat_module, "_run_post_tool_compaction", lambda *_a: False)
    monkeypatch.setattr(chat_module, "get_default_model", lambda: None)
    _process_message_conversation(manager, False, "markdown", None)

    assert manager.log[-1].metadata == {"max_steps_stop": True}
    manager.write()
    reloaded = LogManager.load(manager.logdir)
    assert reloaded.log[-1].metadata == {"max_steps_stop": True}
    assert _should_prompt_for_input(reloaded.log) is True


@pytest.mark.parametrize("with_reminder", [False, True])
@pytest.mark.parametrize("metadata", [None, {"tool": "shell"}])
def test_step_limit_text_in_tool_output_does_not_stop_turn(with_reminder, metadata):
    from gptme.chat import _should_prompt_for_input
    from gptme.constants import MAX_STEPS_STOP_PREFIX
    from gptme.logmanager import Log
    from gptme.message import Message

    messages = [
        Message("user", "read the issue"),
        Message("assistant", "```shell\ngh api --jq .body\n```"),
        Message("system", f"{MAX_STEPS_STOP_PREFIX} (3)", metadata=metadata),
    ]
    if with_reminder:
        messages.append(
            Message(
                "system", "Budget reminder", metadata={"compaction_reminder_view": ""}
            )
        )
    assert _should_prompt_for_input(Log(messages)) is False


@pytest.mark.parametrize("with_reminder", [False, True])
def test_should_resume_after_markdown_tool_result(with_reminder):
    from gptme.chat import _should_prompt_for_input
    from gptme.logmanager import Log
    from gptme.message import Message

    messages = [
        Message("user", "run pwd"),
        Message("assistant", "```shell\npwd\n```"),
        # Markdown-format results have no call_id, including older saved logs.
        Message("system", "Ran command: pwd\n/home/user"),
    ]
    if with_reminder:
        messages.append(
            Message(
                "system", "Budget reminder", metadata={"compaction_reminder_view": ""}
            )
        )
    assert _should_prompt_for_input(Log(messages)) is False


@pytest.mark.parametrize("with_reminder", [False, True])
def test_decline_not_masked_by_later_tool_result(with_reminder):
    from gptme.chat import _should_prompt_for_input
    from gptme.constants import DECLINED_CONTENT
    from gptme.logmanager import Log
    from gptme.message import Message

    messages = [
        Message("user", "run the tools"),
        Message("assistant", "calling tools"),
        Message("system", DECLINED_CONTENT),
        Message("system", "later tool result", call_id="call_1"),
    ]
    if with_reminder:
        messages.append(
            Message(
                "system", "Budget reminder", metadata={"compaction_reminder_view": ""}
            )
        )
    assert _should_prompt_for_input(Log(messages)) is True
    # A new user turn supersedes the decline, even with a trailing reminder.
    messages.append(Message("user", "continue"))
    assert _should_prompt_for_input(Log(messages)) is False


@pytest.mark.parametrize("call_id", [None, "call_1"])
@pytest.mark.parametrize("tool", ["shell", "save", "ipython"])
def test_no_to_a_tool_call_returns_to_the_prompt(tmp_path, monkeypatch, tool, call_id):
    """gptme/gptme#7684: the model answered at once after the person said no."""
    from gptme.chat import _should_prompt_for_input
    from gptme.hooks import HookType, clear_hooks, register_hook
    from gptme.hooks.confirm import ConfirmationResult
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools import ToolUse, init_tools

    monkeypatch.chdir(tmp_path)
    init_tools([tool])
    clear_hooks()
    decline = ConfirmationResult.skip("Declined by user")
    register_hook(
        "test_decline", HookType.TOOL_CONFIRM, lambda *_args, **_kwargs: decline
    )
    args = ["made.txt"] if tool == "save" else []
    content = "touch made.txt" if tool == "shell" else "open('made.txt', 'w')"
    try:
        result = list(ToolUse(tool, args, content, call_id=call_id).execute())
        # A hook's own reason is for the model to read.
        decline = ConfirmationResult.skip("Blocked: use another folder")
        blocked = list(ToolUse(tool, args, content, call_id=call_id).execute())
    finally:
        clear_hooks()

    asked = [Message("user", "do it"), Message("assistant", "calling the tool")]
    assert _should_prompt_for_input(Log([*asked, *result])) is True
    assert all((m.metadata or {}).get("tool_status") == "denied" for m in result)
    assert not (tmp_path / "made.txt").exists()
    if tool != "ipython":  # its decline follows the reason, see decline_messages()
        assert [m.content for m in blocked] == ["Blocked: use another folder"]
        assert _should_prompt_for_input(Log([*asked, *blocked])) is False


@pytest.mark.parametrize("call_id", [None, "call_1"])
@pytest.mark.parametrize(
    ("tool", "args", "content", "yes_first"),
    [
        ("save", ["missing/new.txt"], "hi", 1),
        ("append", ["missing/new.txt"], "hi", 1),
        ("append", ["new.txt"], "hi", 1),
        ("gh", ["issue", "close", "5"], "", 0),
        ("mcp", [], "unload some-server", 0),
        ("restart", [], "", 0),
    ],
)
def test_no_to_a_tools_own_question_returns_to_the_prompt(
    tmp_path, monkeypatch, tool, args, content, yes_first, call_id
):
    """The same for a question that a tool asks itself, often after a first yes."""
    from gptme.chat import _should_prompt_for_input
    from gptme.hooks import HookType, clear_hooks, register_hook
    from gptme.hooks.confirm import ConfirmationResult
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools import ToolUse, init_tools
    from gptme.tools.gh import tool as gh_tool

    monkeypatch.chdir(tmp_path)
    # Whether gh is installed is decided at import; the spec itself is frozen.
    monkeypatch.setitem(vars(gh_tool), "available", True)
    monkeypatch.setattr("gptme.tools.gh.subprocess.run", None)  # must not be reached
    init_tools([tool])

    def run(refusal: str) -> list[Message]:
        answers = [ConfirmationResult.confirm()] * yes_first
        answers.append(ConfirmationResult.skip(refusal))
        clear_hooks()
        register_hook(
            "test_answer", HookType.TOOL_CONFIRM, lambda *_, **__: answers.pop(0)
        )
        result = list(ToolUse(tool, args, content, call_id=call_id).execute())
        assert not answers
        assert all((m.metadata or {}).get("tool_status") == "denied" for m in result)
        return result

    try:
        declined = run("Declined by user")
        blocked = run("Blocked: use another folder")
    finally:
        clear_hooks()

    asked = [Message("user", "do it"), Message("assistant", "calling the tool")]
    assert _should_prompt_for_input(Log([*asked, *declined])) is True
    assert [m.content for m in blocked] == ["Blocked: use another folder"]
    assert _should_prompt_for_input(Log([*asked, *blocked])) is False
    assert not list(tmp_path.rglob("new.txt"))


def test_tool_output_that_quotes_a_decline_goes_to_the_model():
    from gptme.chat import _should_prompt_for_input
    from gptme.constants import DECLINED_CONTENT
    from gptme.logmanager import Log
    from gptme.message import Message

    messages = [
        Message("user", "print it"),
        Message("assistant", "calling the tool"),
        Message("system", DECLINED_CONTENT, call_id="call_1"),
    ]
    assert _should_prompt_for_input(Log(messages)) is False


@pytest.mark.parametrize("context_limit", [False, True])
def test_interactive_survives_provider_error(tmp_path, context_limit):
    """A 429 returns control to the user, not a crash or retry loop.

    Must not patch ``_should_prompt_for_input``: the previous version of this
    test did, which hid an infinite retry when the last message is the
    LLM-failure system message. Regression for gptme/gptme#3668 and
    AI-review P1 0cb85cacfd0f.
    """
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.logmanager import Log
    from gptme.message import Message

    # See test_chained_prompts_continue_after_complete for why we use sys.modules.
    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = Log()
    manager.workspace = tmp_path
    manager.logdir = tmp_path

    def _append(msg: Message) -> None:
        manager.log = manager.log.append(msg)

    manager.append.side_effect = _append

    process_calls = 0

    def _process(*args, **kwargs):
        nonlocal process_calls
        process_calls += 1
        if process_calls > 3:
            raise RuntimeError("provider-error recovery re-entered the LLM call")
        if context_limit:
            from gptme.util.reduce import ContextLimitError

            raise ContextLimitError("Shorten the request or select a larger model")
        raise _rate_limit_error()

    with (
        patch.object(_chat_mod, "_process_message_conversation", side_effect=_process),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
        # After the failure the loop asks the user for input; simulate exit.
        # Do NOT patch _should_prompt_for_input — that was masking the retry loop.
        patch.object(_chat_mod, "_get_user_input", return_value=None),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "hello")],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=True,
        )

    assert process_calls == 1, (
        f"expected one LLM call then a user prompt, got {process_calls}"
    )
    assert any(
        msg.role == "system" and "LLM request failed" in msg.content
        for msg in manager.log
    ), f"expected an error message in the log, got: {list(manager.log)}"


def test_non_interactive_still_raises_provider_error():
    """Non-interactive runs must keep failing loudly so exit codes stay useful."""
    import sys

    from openai import RateLimitError

    from gptme.chat import _run_chat_loop
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = Path("/tmp")
    manager.logdir = Path("/tmp/logdir")

    with (
        patch.object(
            _chat_mod,
            "_process_message_conversation",
            side_effect=_rate_limit_error(),
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
        pytest.raises(RateLimitError),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "hello")],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=False,
        )


def test_interactive_still_raises_non_provider_errors():
    """Bugs in gptme itself must not be swallowed as recoverable API errors."""
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = Path("/tmp")
    manager.logdir = Path("/tmp/logdir")

    with (
        patch.object(
            _chat_mod,
            "_process_message_conversation",
            side_effect=ValueError("bug in gptme"),
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
        pytest.raises(ValueError, match="bug in gptme"),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "hello")],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=True,
        )


def _httpx_connect_error():
    import httpx

    return httpx.ConnectError("tool network failed")


def test_interactive_does_not_swallow_untagged_sdk_errors():
    """OpenAI SDK errors from tools/hooks must not recover as LLM failures."""
    import sys

    from openai import RateLimitError

    from gptme.chat import _run_chat_loop
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = Path("/tmp")
    manager.logdir = Path("/tmp/logdir")

    with (
        patch.object(
            _chat_mod,
            "_process_message_conversation",
            side_effect=_rate_limit_error(tagged=False),
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
        pytest.raises(RateLimitError, match="upstream rate-limited"),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "hello")],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=True,
        )


def test_interactive_recovers_from_detected_degeneration(tmp_path):
    """A failed degenerate response returns control to the interactive prompt.

    Must not patch ``_should_prompt_for_input``: patching it masks a retry
    loop if the failure marker doesn't return control to the prompt.
    Regression for AI-review P2 bed8f1f13089.
    """
    import sys

    from gptme.chat import _run_chat_loop
    from gptme.constants import LLM_REQUEST_FAILED_PREFIX
    from gptme.llm import mark_llm_reply_origin
    from gptme.llm.llm_openai import DegenerationDetected
    from gptme.logmanager import Log
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = Log()
    manager.workspace = tmp_path
    manager.logdir = tmp_path

    def _append(msg: Message) -> None:
        manager.log = manager.log.append(msg)

    manager.append.side_effect = _append

    process_calls = 0

    def _process(*args, **kwargs):
        nonlocal process_calls
        process_calls += 1
        if process_calls > 3:
            raise RuntimeError("degeneration recovery re-entered the LLM call")
        error = DegenerationDetected("together", 0.95)
        mark_llm_reply_origin(error, output_emitted=True, visible_output_emitted=True)
        raise error

    with (
        patch.object(_chat_mod, "_process_message_conversation", side_effect=_process),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
        # After the failure the loop asks the user for input; simulate exit.
        # Do NOT patch _should_prompt_for_input — that was masking the retry loop.
        patch.object(_chat_mod, "_get_user_input", return_value=None),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "hello")],
            stream=True,
            tool_format="markdown",
            model=None,
            interactive=True,
        )

    assert process_calls == 1, (
        f"expected one LLM call then a user prompt, got {process_calls}"
    )
    assert any(
        msg.role == "system" and LLM_REQUEST_FAILED_PREFIX in msg.content
        for msg in manager.log
    ), "expected a system failure message in the log"


def test_interactive_does_not_swallow_tool_httpx_errors():
    """httpx errors from tools/hooks must not be recovered as LLM failures."""
    import sys

    import httpx

    from gptme.chat import _run_chat_loop
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.workspace = Path("/tmp")
    manager.logdir = Path("/tmp/logdir")

    with (
        patch.object(
            _chat_mod,
            "_process_message_conversation",
            side_effect=_httpx_connect_error(),
        ),
        patch.object(_chat_mod, "trigger_hook", return_value=[]),
        patch.object(_chat_mod, "include_paths", side_effect=lambda msg, ws: msg),
        patch.object(_chat_mod, "execute_cmd", return_value=False),
        pytest.raises(httpx.ConnectError, match="tool network failed"),
    ):
        _run_chat_loop(
            manager=manager,
            prompt_queue=[Message("user", "hello")],
            stream=False,
            tool_format="markdown",
            model=None,
            interactive=True,
        )


@pytest.mark.slow
@pytest.mark.parametrize("transport", ["httpx", "httpx2"])
def test_step_marks_httpx_from_reply_as_provider_error(transport):
    """Both SDK transports are recoverable only at the provider boundary."""
    import importlib

    httpx = importlib.import_module(transport)

    from gptme.llm import is_provider_error, mark_llm_reply_origin
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    llm_module = importlib.import_module("gptme.llm")

    with (
        patch.object(llm_module, "init_llm", return_value=None),
        patch("gptme.hooks.trigger_hook", return_value=iter([])),
        patch.object(
            llm_module, "_chat_complete", side_effect=httpx.ConnectError("upstream")
        ),
        pytest.raises(httpx.ConnectError) as ei,
    ):
        list(
            chat_module.step(
                [Message("user", "hello")],
                stream=False,
                model="openai/gpt-4",
            )
        )

    assert is_provider_error(ei.value)
    # Untagged twin of the same exception class is a tool failure.
    tool_err = httpx.ConnectError("browser failed")
    assert not is_provider_error(tool_err)
    mark_llm_reply_origin(tool_err)
    assert is_provider_error(tool_err)


def test_step_compacts_and_retries_once_after_context_overflow(tmp_path, monkeypatch):
    """A provider overflow creates a compacted view and retries exactly once."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.autocompact.events import read_compaction_events

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message("system", "system prompt"),
            Message("user", "original task"),
            Message("system", "large tool result " * 1000),
        ],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow)
    replies = iter([overflow, Message("assistant", "recovered")])

    def fake_reply(*_args, **_kwargs):
        result = next(replies)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(chat_module, "reply", fake_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages[:2],
    )

    yielded = list(
        chat_module.step(
            manager.log,
            stream=False,
            model="openai/gpt-4",
            logdir=manager.logdir,
        )
    )

    assert [msg.content for msg in yielded] == ["recovered"]
    assert manager.current_view == "compacted-001"
    assert manager.master_log.messages[-1].content.startswith("large tool result")
    assert len(manager.log.messages) == 2
    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["trigger"] == "overflow"
    assert events[0]["retry_success"] is True


def test_step_overflow_recovery_uses_compacted_log_for_tool_execution(
    tmp_path, monkeypatch
):
    """Recovered tool execution must see the active compacted view, not stale history."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message("system", "system prompt"),
            Message("user", "task"),
            Message("system", "stale large output " * 100),
        ],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow)
    replies = iter(
        [
            overflow,
            Message("assistant", "```shell\nprintf recovered\n```\n"),
        ]
    )
    seen_logs = []

    def fake_reply(*_args, **_kwargs):
        result = next(replies)
        if isinstance(result, Exception):
            raise result
        return result

    def fake_execute(_msg, *, log, **_kwargs):
        seen_logs.append(log)
        return iter([])

    monkeypatch.setattr(chat_module, "reply", fake_reply)
    monkeypatch.setattr(chat_module, "execute_msg", fake_execute)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages[:2],
    )

    list(
        chat_module.step(
            manager.log,
            stream=False,
            model="openai/gpt-4",
            logdir=manager.logdir,
        )
    )

    assert seen_logs == [manager.log]
    assert "stale large output" not in " ".join(
        msg.content for msg in seen_logs[0].messages
    )


def test_step_streaming_context_overflow_before_output_is_retried(
    tmp_path, monkeypatch
):
    """A streaming request rejected before its first chunk is safe to retry."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [Message("system", "system prompt"), Message("user", "task")],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow)
    replies = iter([overflow, Message("assistant", "recovered")])

    def fake_reply(*_args, **_kwargs):
        result = next(replies)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(chat_module, "reply", fake_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages[:1],
    )

    yielded = list(
        chat_module.step(
            manager.log,
            stream=True,
            model="openai/gpt-4",
            logdir=manager.logdir,
        )
    )

    assert [msg.content for msg in yielded] == ["recovered"]
    assert manager.current_view == "compacted-001"


def test_step_headless_streaming_overflow_after_buffered_output_is_retried(
    tmp_path, monkeypatch
):
    """Buffered output with no display/callback has not reached a consumer."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [Message("system", "system prompt"), Message("user", "task")],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow, output_emitted=True, visible_output_emitted=False)
    replies = iter([overflow, Message("assistant", "recovered")])

    def fake_reply(*_args, **_kwargs):
        result = next(replies)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(chat_module, "reply", fake_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages[:1],
    )

    yielded = list(
        chat_module.step(
            manager.log,
            stream=True,
            model="openai/gpt-4",
            logdir=manager.logdir,
        )
    )

    assert [msg.content for msg in yielded] == ["recovered"]
    assert manager.current_view == "compacted-001"


def test_step_streaming_context_overflow_after_output_is_not_retried(
    tmp_path, monkeypatch
):
    """Retrying after a visible stream prefix would duplicate output."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [Message("system", "system prompt"), Message("user", "task")],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow, output_emitted=True)
    calls = 0

    def fail_reply(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise overflow

    monkeypatch.setattr(chat_module, "reply", fail_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)

    with pytest.raises(httpx.HTTPStatusError, match="maximum context length"):
        list(
            chat_module.step(
                manager.log,
                stream=True,
                model="openai/gpt-4",
                logdir=manager.logdir,
            )
        )

    assert calls == 1
    assert manager.current_view is None


def test_step_skips_retry_when_prepared_provider_input_does_not_shrink(
    tmp_path, monkeypatch
):
    """Compare provider-bound input, including evidence replay, before retrying."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message("system", "system prompt"),
            Message("user", "task"),
            Message("system", "large output " * 100),
        ],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow)
    calls = 0

    def fail_reply(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise overflow

    original_provider_input = manager.log.messages.copy()
    monkeypatch.setattr(chat_module, "reply", fail_reply)
    monkeypatch.setattr(
        chat_module,
        "prepare_messages",
        lambda _msgs, *_a, **_k: original_provider_input,
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages[:2],
    )

    with pytest.raises(httpx.HTTPStatusError, match="maximum context length"):
        list(
            chat_module.step(
                manager.log,
                stream=False,
                model="openai/gpt-4",
                logdir=manager.logdir,
            )
        )

    assert calls == 1
    assert manager.current_view is None


def test_step_restores_master_when_retry_preparation_fails(tmp_path, monkeypatch):
    """A failed retry preparation must not leave the compacted view active."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.autocompact.events import read_compaction_events

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message("system", "system prompt"),
            Message("user", "task"),
            Message("system", "large output " * 100),
        ],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow)
    calls = 0

    def fail_reply(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise overflow

    prepare_calls = 0

    def fail_retry_preparation(msgs, *_args, **_kwargs):
        nonlocal prepare_calls
        prepare_calls += 1
        if prepare_calls == 1:
            return msgs
        raise RuntimeError("evidence reload failed")

    monkeypatch.setattr(chat_module, "reply", fail_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", fail_retry_preparation)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages[:2],
    )

    with pytest.raises(RuntimeError, match="evidence reload failed"):
        list(
            chat_module.step(
                manager.log,
                stream=False,
                model="openai/gpt-4",
                logdir=manager.logdir,
            )
        )

    assert calls == 1
    assert manager.current_view is None
    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["retry_success"] is False


def test_step_context_overflow_without_manager_is_not_recovered(tmp_path, monkeypatch):
    """Library callers without a LogManager keep the original failure."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import _current_log_var
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow)
    calls = 0

    def fail_reply(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise overflow

    monkeypatch.setattr(chat_module, "reply", fail_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)
    token = _current_log_var.set(None)
    try:
        with pytest.raises(httpx.HTTPStatusError, match="maximum context length"):
            list(
                chat_module.step(
                    [Message("user", "task")],
                    stream=False,
                    model="openai/gpt-4",
                    logdir=tmp_path,
                )
            )
    finally:
        _current_log_var.reset(token)

    assert calls == 1
    assert not (tmp_path / "compaction.jsonl").exists()


def test_step_skips_retry_when_overflow_compaction_does_not_shrink(
    tmp_path, monkeypatch
):
    """Do not pay for a guaranteed-identical retry when compaction is a no-op."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.autocompact.events import read_compaction_events

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [Message("system", "system prompt"), Message("user", "task")],
        logdir=tmp_path / "conversation",
    )
    overflow = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(overflow)
    calls = 0

    def fail_reply(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise overflow

    monkeypatch.setattr(chat_module, "reply", fail_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages,
    )

    with pytest.raises(httpx.HTTPStatusError, match="maximum context length"):
        list(
            chat_module.step(
                manager.log,
                stream=False,
                model="openai/gpt-4",
                logdir=manager.logdir,
            )
        )

    assert calls == 1
    assert manager.current_view is None
    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["retry_success"] is False


def test_step_does_not_retry_context_overflow_twice(tmp_path, monkeypatch):
    """The recovery retry is bounded to one extra provider request."""
    import importlib

    import httpx

    from gptme.llm import mark_llm_reply_origin
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.autocompact.events import read_compaction_events

    init_tools(allowlist=["shell"])
    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [Message("system", "system prompt"), Message("user", "task")],
        logdir=tmp_path / "conversation",
    )
    errors = []
    for _ in range(2):
        error = httpx.HTTPStatusError(
            "maximum context length exceeded",
            request=httpx.Request("POST", "https://example.test"),
            response=httpx.Response(400),
        )
        mark_llm_reply_origin(error)
        errors.append(error)

    calls = 0

    def fail_reply(*_args, **_kwargs):
        nonlocal calls
        error = errors[calls]
        calls += 1
        raise error

    monkeypatch.setattr(chat_module, "reply", fail_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *_a, **_k: msgs)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active_manager: active_manager.log.messages[:1],
    )

    with pytest.raises(httpx.HTTPStatusError, match="maximum context length"):
        list(
            chat_module.step(
                manager.log,
                stream=False,
                model="openai/gpt-4",
                logdir=manager.logdir,
            )
        )

    assert calls == 2
    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["retry_success"] is False


def test_show_worked_after_the_first_message_of_a_web_chat(monkeypatch, capsys):
    """That message has a UTC offset, the reply has none."""
    import sys
    from datetime import datetime, timedelta

    from gptme.chat import _get_user_input
    from gptme.logmanager import Log
    from gptme.message import Message

    monkeypatch.setenv("GPTME_SHOW_WORKED", "1")
    monkeypatch.setattr(sys.modules["gptme.chat"], "prompt_user", lambda: "")
    now = datetime(2026, 7, 1, 12)  # noqa: DTZ001
    log = Log(
        [
            Message("user", "q", timestamp=now.astimezone()),
            Message("assistant", "a", timestamp=now + timedelta(seconds=5)),
        ]
    )
    _get_user_input(log, None, force_prompt=True)
    out = capsys.readouterr()
    assert "Worked for 5.00 seconds" in out.out + out.err


def test_get_user_input_interruptible_during_include_paths(monkeypatch):
    """Path inclusion after prompt_user must run in an interruptible state."""
    import sys

    from gptme.chat import _get_user_input
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.util.interrupt import _interruptible_var, clear_interruptible

    _chat_mod = sys.modules["gptme.chat"]
    seen: dict[str, bool] = {}

    def fake_include_paths(msg, workspace=None, **kwargs):
        seen["interruptible"] = _interruptible_var.get()
        return msg

    monkeypatch.setattr(_chat_mod, "include_paths", fake_include_paths)
    monkeypatch.setattr(_chat_mod, "prompt_user", lambda value=None: "hello /")
    clear_interruptible()

    result = _get_user_input(Log(messages=[Message("assistant", "ok")]), None)
    assert isinstance(result, Message)
    assert result.content == "hello /"
    assert seen["interruptible"] is True
    assert _interruptible_var.get() is False


def test_get_user_input_cancels_on_include_paths_interrupt(monkeypatch):
    """Ctrl-C during path inclusion cancels that message and re-prompts.

    Returning None here made the chat loop exit the session (gptme/gptme#5910).
    EOF at the next prompt still exits.
    """
    import sys

    from gptme.chat import _get_user_input
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.util.interrupt import _interruptible_var, clear_interruptible

    _chat_mod = sys.modules["gptme.chat"]
    prompts: list[str] = []

    def fake_include_paths(msg, workspace=None, **kwargs):
        assert _interruptible_var.get() is True
        raise KeyboardInterrupt

    def fake_prompt_user(value=None):
        assert _interruptible_var.get() is False
        prompts.append("hello /")
        if len(prompts) > 1:
            raise EOFError
        return "hello /"

    monkeypatch.setattr(_chat_mod, "include_paths", fake_include_paths)
    monkeypatch.setattr(_chat_mod, "prompt_user", fake_prompt_user)
    clear_interruptible()

    token = _chat_mod._idle_autowake_blocked.set(False)  # the cancel sets it
    try:
        result = _get_user_input(Log(messages=[Message("assistant", "ok")]), None)
    finally:
        _chat_mod._idle_autowake_blocked.reset(token)
    assert result is None
    assert len(prompts) == 2
    assert _interruptible_var.get() is False


@pytest.mark.parametrize("force_prompt", [False, True])
def test_get_user_input_reprompts_after_include_paths_interrupt(
    monkeypatch, tmp_path, force_prompt
):
    """With a manager (the chat loop's path), the next prompt's message is returned.

    The re-prompt keeps the caller's ``force_prompt``: a held prompt (queued work
    parked after a provider failure) must stay held, not wake on a child event.
    """
    import sys

    from gptme.chat import _get_user_input
    from gptme.logmanager import LogManager
    from gptme.message import Message

    _chat_mod = sys.modules["gptme.chat"]
    answers = iter(["first /slow", "second"])

    def fake_include_paths(msg, workspace=None, **kwargs):
        if msg.content == "first /slow":
            raise KeyboardInterrupt
        return msg

    monkeypatch.setattr(_chat_mod, "include_paths", fake_include_paths)
    monkeypatch.setattr(_chat_mod, "prompt_user", lambda value=None: next(answers))
    wakes: list[bool] = []
    blocked: list[bool] = []

    def fake_deliver(manager, *, autowake: bool):
        wakes.append(autowake)
        blocked.append(_chat_mod._idle_autowake_blocked.get())
        return False

    monkeypatch.setattr(_chat_mod, "_deliver_idle_notifications", fake_deliver)
    manager = LogManager([Message("assistant", "ok")], logdir=tmp_path)

    token = _chat_mod._idle_autowake_blocked.set(False)
    try:
        result = _get_user_input(
            manager.log, None, force_prompt=force_prompt, manager=manager
        )
    finally:
        _chat_mod._idle_autowake_blocked.reset(token)
    assert isinstance(result, Message)
    assert result.content == "second"
    # Both prompts keep the caller's idle autowake mode, as an uncancelled prompt does.
    assert wakes == [not force_prompt] * 2
    # Ctrl-C blocks autowake for the re-prompt, as Ctrl-C at the prompt does: a child
    # event that arrived during the slow walk must not start a turn the user cancelled.
    assert blocked == [False, True]


def test_auto_naming_thread_registry_cleans_up_and_deduplicates(tmp_path, monkeypatch):
    """The registry owns one live worker and drops it after completion."""
    import sys
    import threading

    import gptme.chat  # noqa: F401
    from gptme.config import ChatConfig
    from gptme.message import Message

    chat_module = sys.modules["gptme.chat"]

    started = threading.Event()
    release = threading.Event()

    def _try_auto_name(*_args):
        started.set()
        assert release.wait(timeout=2)

    monkeypatch.setattr(chat_module, "try_auto_name", _try_auto_name)
    chat_module._naming_threads.clear()
    config = ChatConfig(_logdir=tmp_path)
    messages = [Message("assistant", "hello")]

    chat_module._start_auto_naming_thread(tmp_path, config, messages, "test/model")
    assert started.wait(timeout=2)
    first = chat_module._naming_threads[tmp_path]

    chat_module._start_auto_naming_thread(tmp_path, config, messages, "test/model")
    assert chat_module._naming_threads[tmp_path] is first

    release.set()
    first.join(timeout=2)
    assert not first.is_alive()
    assert tmp_path not in chat_module._naming_threads


# ── resume-only message injection ───────────────────────────────────────


def _profile_resume_msg(content: str = "# Agent Profile: explorer\n\nRead-only."):
    from gptme.message import Message

    return Message(
        "system",
        content,
        hide=True,
        pinned=True,
        metadata={"resume_key": "agent_profile"},
    )


def test_apply_resume_msgs_appends_when_absent(tmp_path):
    """A resume message is appended to the log (chronology preserved)."""
    import importlib

    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [Message("system", "startup prompt"), Message("user", "hello")],
        logdir=tmp_path / "conversation",
    )

    chat_module._apply_resume_msgs(manager, [_profile_resume_msg()])

    msgs = manager.log.messages
    assert msgs[-1].content.startswith("# Agent Profile: explorer")
    assert msgs[-1].pinned
    assert (msgs[-1].metadata or {}).get("resume_key") == "agent_profile"


def test_apply_resume_msgs_skips_when_exact_startup_match(tmp_path):
    """A startup prompt that IS the profile exactly must not be re-applied.

    The resume skip uses exact content match: a profile embedded in a larger
    startup prompt is appended (the newest standalone copy wins in
    prepare_messages, and the embedded copy is stripped there), but an
    unchanged profile captured verbatim at conversation creation is a true
    duplicate and is skipped.
    """
    import importlib

    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat_module = importlib.import_module("gptme.chat")
    profile = "# Agent Profile: explorer\n\nRead-only."
    manager = LogManager(
        [
            Message("system", profile, hide=True, pinned=True),
            Message("user", "hello"),
        ],
        logdir=tmp_path / "conversation",
    )
    before = len(manager.log.messages)

    chat_module._apply_resume_msgs(manager, [_profile_resume_msg(profile)])

    assert len(manager.log.messages) == before


def test_apply_resume_msgs_appends_embedded_in_startup_prompt(tmp_path):
    """A profile embedded in a larger startup prompt is appended, not skipped.

    Exact-match deliberately does not suppress the embedded case: a later
    edit that shortens the profile to text contained in the old startup block
    must still be re-applied. prepare_messages/_hoist_resume_msgs strips the
    embedded copy so the provider sees only the newest standalone profile.
    """
    import importlib

    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message(
                "system",
                "startup prompt\n\n# Agent Profile: explorer\n\nRead-only.",
                hide=True,
                pinned=True,
            ),
            Message("user", "hello"),
        ],
        logdir=tmp_path / "conversation",
    )
    before = len(manager.log.messages)

    chat_module._apply_resume_msgs(manager, [_profile_resume_msg()])

    assert len(manager.log.messages) == before + 1
    assert manager.log.messages[-1].content.startswith("# Agent Profile: explorer")
    assert (manager.log.messages[-1].metadata or {}).get(
        "resume_key"
    ) == "agent_profile"


def test_apply_resume_msgs_user_text_does_not_suppress(tmp_path):
    """A user message quoting the profile header must not suppress the profile."""
    import importlib

    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message("system", "startup prompt"),
            Message("user", "earlier I saw '# Agent Profile: explorer'"),
            Message("assistant", "noted"),
        ],
        logdir=tmp_path / "conversation",
    )

    chat_module._apply_resume_msgs(manager, [_profile_resume_msg()])

    assert manager.log.messages[-1].content.startswith("# Agent Profile: explorer")


def test_apply_resume_msgs_appends_changed_content(tmp_path):
    """An edited profile appends a fresh copy; the newest is provider-visible."""
    import importlib

    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message("system", "startup prompt"),
            _profile_resume_msg("# Agent Profile: explorer\n\nOld instructions."),
            Message("user", "hello"),
        ],
        logdir=tmp_path / "conversation",
    )

    chat_module._apply_resume_msgs(
        manager, [_profile_resume_msg("# Agent Profile: explorer\n\nNew instructions.")]
    )

    assert "New instructions." in manager.log.messages[-1].content

    # Provider context keeps only the newest copy per resume_key.
    from gptme.logmanager.manager import _hoist_resume_msgs

    prepared = _hoist_resume_msgs(list(manager.log))
    profiles = [
        m
        for m in prepared
        if m.metadata and m.metadata.get("resume_key") == "agent_profile"
    ]
    assert len(profiles) == 1
    assert "New instructions." in profiles[0].content


def test_hoist_resume_msgs_moves_into_leading_system_block():
    """A resume message is provider-visible before history, keeping system authority."""
    from gptme.logmanager.manager import _hoist_resume_msgs
    from gptme.message import Message

    prepared = _hoist_resume_msgs(
        [
            Message("system", "startup prompt"),
            Message("user", "hello"),
            Message("assistant", "hi"),
            _profile_resume_msg(),
        ]
    )

    assert prepared[1].content.startswith("# Agent Profile: explorer")
    assert prepared[2].content == "hello"


def test_hoist_resume_msgs_drops_copy_embedded_in_replacement_generation():
    """A /model switch carrying the profile into the replacement prompt means the
    separately appended resume copy must not also reach the model (no duplicates)."""
    from gptme.logmanager.manager import _hoist_resume_msgs
    from gptme.message import Message

    profile = _profile_resume_msg()
    msgs = [
        Message(
            "system",
            "replacement prompt\n\n" + profile.content,
            pinned=True,
            hide=True,
            metadata={"prompt_generation": "one"},
        ),
        Message("user", "hello"),
        profile,
    ]

    prepared = _hoist_resume_msgs(msgs)
    assert prepared == msgs[:2]


def test_should_prompt_for_input_ignores_resume_prompt_after_unanswered_user():
    """A re-applied profile appended after an unanswered user turn must not
    make the chat loop ask for input instead of answering (crash recovery)."""
    from gptme.chat import _should_prompt_for_input
    from gptme.logmanager import Log
    from gptme.message import Message

    log = Log(
        [
            Message("system", "startup prompt"),
            Message("user", "fix the bug"),
            _profile_resume_msg(),
        ]
    )
    assert _should_prompt_for_input(log) is False


def test_should_prompt_for_input_prompts_after_completed_assistant_turn():
    """A resume prompt appended after a completed assistant turn must not make
    the chat loop auto-generate an unsolicited response; it asks for input."""
    from gptme.chat import _should_prompt_for_input
    from gptme.logmanager import Log
    from gptme.message import Message

    log = Log(
        [
            Message("system", "startup prompt"),
            Message("user", "hello"),
            Message("assistant", "done"),
            _profile_resume_msg(),
        ]
    )
    assert _should_prompt_for_input(log) is True
    # Two stacked resume prompts (profile changed twice since the turn) behave
    # the same way.
    stacked = Log(list(log)[:-1] + [_profile_resume_msg()])
    assert _should_prompt_for_input(stacked) is True
    # ...but an unanswered user turn under stacked resume prompts still
    # auto-generates (crash recovery).
    stacked_unanswered = Log(
        [
            Message("system", "startup prompt"),
            Message("user", "fix the bug"),
            _profile_resume_msg(),
            _profile_resume_msg(),
        ]
    )
    assert _should_prompt_for_input(stacked_unanswered) is False


def test_should_prompt_for_input_autocontinues_tool_result_under_resume_prompt():
    """A resume prompt appended after an interrupted tool turn (assistant tool
    call, then its system tool result) must auto-continue the turn, matching
    the no-resume-prompt decision path for the same saved log."""
    from gptme.chat import _should_prompt_for_input
    from gptme.logmanager import Log
    from gptme.message import Message

    saved = Log(
        [
            Message("system", "startup prompt"),
            Message("user", "run the tests"),
            Message("assistant", "calling tool", call_id="call_1"),
            Message("system", "tool output", call_id="call_1"),
        ]
    )
    # Without the resume prompt the existing path auto-continues...
    assert _should_prompt_for_input(saved) is False
    # ...and appending the re-applied profile must not change that.
    assert _should_prompt_for_input(Log(list(saved) + [_profile_resume_msg()])) is False


def _run_scoped_profile_msg(scope: str, content: str = "# Agent Profile: explorer"):
    from gptme.message import Message

    return Message(
        "system",
        content,
        hide=True,
        pinned=True,
        metadata={"resume_key": "agent_profile", "run_scope": scope},
    )


def test_hoist_resume_msgs_drops_a_message_for_another_run():
    """A profile saved for one run's GPTME_AGENT_PROFILE is not sent by a later
    process, and does not hide the profile the conversation itself has."""
    from gptme.logmanager.manager import _hoist_resume_msgs
    from gptme.message import RUN_SCOPE, Message

    own = _profile_resume_msg("# Agent Profile: researcher\n\nOwn.")
    msgs = [
        Message("system", "startup prompt"),
        Message("user", "hello"),
        own,
        _run_scoped_profile_msg("another-process"),
    ]
    prepared = _hoist_resume_msgs(msgs)
    assert all("explorer" not in m.content for m in prepared)
    assert any("Own." in m.content for m in prepared)

    # The same message from this process is still sent.
    msgs[-1] = _run_scoped_profile_msg(RUN_SCOPE)
    assert any("explorer" in m.content for m in _hoist_resume_msgs(msgs))


def test_apply_resume_msgs_reapplies_over_a_message_for_another_run(tmp_path):
    """A saved copy for another run, even with the same content, must not make
    this run skip the profile it should apply."""
    import importlib

    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager(
        [
            Message("system", "startup prompt"),
            _run_scoped_profile_msg("another-process"),
        ],
        logdir=tmp_path / "conversation",
    )
    chat_module._apply_resume_msgs(manager, [_profile_resume_msg()])
    assert manager.log.messages[-1].metadata == {"resume_key": "agent_profile"}


def test_hoist_resume_msgs_drops_old_copies_when_newest_is_embedded():
    """When the newest resume copy is embedded in a replacement prompt, older
    saved copies of the same key must not stay provider-visible either."""
    from gptme.logmanager.manager import _hoist_resume_msgs
    from gptme.message import Message

    old = Message(
        "system",
        "# Agent Profile: explorer\nOld instructions.",
        pinned=True,
        hide=True,
        metadata={"resume_key": "agent_profile"},
    )
    new = Message(
        "system",
        "# Agent Profile: explorer\nNew instructions.",
        pinned=True,
        hide=True,
        metadata={"resume_key": "agent_profile"},
    )
    msgs = [
        Message("system", "startup prompt"),
        Message("user", "hello"),
        old,
        new,
        Message(
            "system",
            "replacement prompt\n\n" + new.content,
            pinned=True,
            hide=True,
            metadata={"prompt_generation": "one"},
        ),
    ]

    prepared = _hoist_resume_msgs(msgs)
    assert all("Old instructions." not in m.content for m in prepared)
    assert all(not (m.metadata and m.metadata.get("resume_key")) for m in prepared)
    assert any("New instructions." in m.content for m in prepared)


def test_hoist_resume_msgs_strips_old_copy_embedded_in_startup_prompt():
    """A legacy startup prompt that captured an older profile copy must not
    keep showing it next to the hoisted newest copy after a profile edit."""
    from gptme.logmanager.manager import _hoist_resume_msgs
    from gptme.message import Message

    startup = Message("system", "startup prompt", pinned=True)
    legacy_profile = Message(
        "system",
        "# Agent Profile: explorer\nOld instructions.",
        pinned=True,
    )
    new = Message(
        "system",
        "# Agent Profile: explorer\nNew instructions.",
        pinned=True,
        hide=True,
        metadata={"resume_key": "agent_profile"},
    )
    msgs = [
        startup,
        legacy_profile,
        Message("user", "hello"),
        Message("assistant", "done"),
        new,
    ]

    prepared = _hoist_resume_msgs(msgs)
    assert all("Old instructions." not in m.content for m in prepared)
    assert any("New instructions." in m.content for m in prepared)
    # The hoisted newest copy sits right after the (stripped) startup block.
    assert prepared[1].content == new.content


@pytest.mark.parametrize("error_first", [False, True])
def test_hoist_resume_msgs_keeps_a_core_prompt_that_looks_like_a_profile(error_first):
    """The core prompt holds the user's --system text, whatever its first line."""
    from gptme.logmanager.manager import _hoist_resume_msgs
    from gptme.message import Message

    msgs = [
        Message("system", "# Agent Profile: explorer\n\nMY RULES", pinned=True),
        Message("system", "# Agent Profile: explorer\n\nOld instructions."),
        Message("user", "hello"),
        _profile_resume_msg("# Agent Profile: explorer\n\nNew instructions."),
    ]
    if error_first:
        msgs.insert(0, Message("system", "Error: no API key"))

    context = "\n".join(m.content for m in _hoist_resume_msgs(msgs))
    assert "MY RULES" in context
    assert "New instructions." in context
    assert "Old instructions." not in context


def test_prepare_messages_survives_replacement_prompt_generation():
    """A resume message hoisted after prompt-generation filtering stays provider-visible.

    prepare_messages runs _active_prompt_generation BEFORE _hoist_resume_msgs, so a
    /model or /tools replacement prompt must not cause the re-applied profile to be
    dropped (the legacy block it would have been inserted into is retired).
    """
    from gptme.logmanager.manager import (
        _active_prompt_generation,
        _hoist_resume_msgs,
    )
    from gptme.message import Message

    log = [
        Message("system", "startup prompt", pinned=True, hide=True),
        Message("user", "hello"),
        Message("assistant", "hi"),
        Message(
            "system",
            "replacement prompt",
            pinned=True,
            hide=True,
            metadata={"prompt_generation": "one"},
        ),
        _profile_resume_msg(),
    ]

    # Same order as prepare_messages: generation filter first, then hoist.
    prepared = _hoist_resume_msgs(_active_prompt_generation(log))

    assert [m.content for m in prepared[:2]] == [
        "replacement prompt",
        "# Agent Profile: explorer\n\nRead-only.",
    ]
    assert prepared[0].role == "system" and prepared[1].role == "system"


def test_hoist_resume_msgs_noop_without_context():
    """A log without resume messages is returned unchanged."""
    from gptme.logmanager.manager import _hoist_resume_msgs
    from gptme.message import Message

    msgs = [Message("system", "startup prompt"), Message("user", "hello")]
    assert _hoist_resume_msgs(msgs) == msgs


def test_step_uses_tool_format_switched_mid_session(tmp_path, monkeypatch):
    """A `/model` switch calls set_tool_format(); later steps must see it,
    not the format the loop started with (#5192 item 10)."""
    import importlib

    from gptme.chat import _process_message_conversation
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools.base import get_tool_format, set_tool_format

    chat_module = importlib.import_module("gptme.chat")
    manager = LogManager([Message("user", "hi")], logdir=tmp_path / "chat")
    seen: list[str] = []

    def fake_step(*_a, **kwargs):
        seen.append(kwargs["tool_format"])
        return iter([Message("assistant", "done")])

    monkeypatch.setattr(chat_module, "step", fake_step)
    monkeypatch.setattr(chat_module, "trigger_hook", lambda *_a, **_k: [])
    monkeypatch.setattr(chat_module, "_run_post_tool_compaction", lambda *_a: False)
    monkeypatch.setattr(chat_module, "get_default_model", lambda: None)
    previous = get_tool_format()
    try:
        set_tool_format("tool")
        # The loop was started with "markdown"; the live format is "tool".
        _process_message_conversation(manager, False, "markdown", None)
    finally:
        set_tool_format(previous)

    assert seen == ["tool"]
