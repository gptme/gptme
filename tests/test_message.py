import io
import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from gptme.message import Message, msgs_to_toml, toml_to_msgs

if TYPE_CHECKING:
    from gptme.util.uri import FilePath


def test_toml():
    # single message, check escaping
    msg = Message(
        "system",
        '''Hello world!
"""Difficult to handle string"""''',
    )
    t = msg.to_toml()
    print(t)
    m = Message.from_toml(t)
    print(m)
    assert msg.content == m.content
    assert msg.role == m.role
    assert msg.timestamp.date() == m.timestamp.date()
    assert msg.timestamp.timetuple() == m.timestamp.timetuple()

    # multiple messages
    msg2 = Message("user", "Hello computer!", pinned=True, hide=True)
    ts = msgs_to_toml([msg, msg2])
    print(ts)
    ms = toml_to_msgs(ts)
    print(ms)
    assert len(ms) == 2
    assert ms[0].role == msg.role
    assert ms[0].timestamp.timetuple() == msg.timestamp.timetuple()
    assert ms[0].content == msg.content
    assert ms[1].content == msg2.content

    # check flags
    assert ms[1].pinned == msg2.pinned
    assert ms[1].hide == msg2.hide


def test_str_is_the_full_content_and_repr_stays_short():
    content = "first line\n" + "x" * 100
    msg = Message("system", content)

    assert str(msg) == f"{msg}" == content
    assert repr(msg) == "<Message role=system content=first line...>"


def test_get_codeblocks():
    # single codeblock only
    msg = Message(
        "system",
        """```ipython
def test():
    print("Hello world!")
```""",
    )
    codeblocks = msg.get_codeblocks()
    assert len(codeblocks) == 1

    # multiple codeblocks and leading/trailing text
    msg = Message(
        "system",
        """Hello world!

```bash
echo "Hello world!"
```

```ipython
print("Hello world!")
```

That's all folks!
""",
    )
    codeblocks = msg.get_codeblocks()
    assert len(codeblocks) == 2


def test_format_msgs_escapes_rich_markup():
    """Test that Rich markup is properly escaped in format_msgs."""
    from gptme.message import Message, format_msgs

    # Test with content containing Rich-like markup that should be escaped
    msg = Message("user", "Testing [project] with [bold]content[/bold]")

    # Without highlight, preserve the literal content for plaintext consumers
    outputs_no_highlight = format_msgs([msg], highlight=False)
    assert outputs_no_highlight[0].endswith(
        "Testing [project] with [bold]content[/bold]"
    )

    # With highlight, escape message content while preserving generated role markup.
    outputs_highlight = format_msgs([msg], highlight=True)
    assert outputs_highlight[0].endswith(
        r"Testing \[project] with \[bold]content\[/bold]"
    )


def test_format_msgs_no_highlight_preserves_path_like_bracket():
    """Plaintext formatting must preserve path-like bracket content verbatim."""
    from gptme.message import Message, format_msgs

    # Content that matches a Rich closing-tag pattern (slash prefix)
    msg = Message(
        "user", "Run the script at [/home/runner/run.sh] to reproduce the issue."
    )

    outputs = format_msgs([msg], highlight=False)
    assert outputs[0].endswith(
        "Run the script at [/home/runner/run.sh] to reproduce the issue."
    )


def test_format_msgs_oneline_escapes_rich_markup():
    """Test that Rich markup is escaped in oneline mode."""
    from gptme.message import Message, format_msgs

    msg = Message("user", "Testing [project]\nwith newlines")

    # Without highlight, preserve literal brackets for plaintext consumers
    outputs_no_highlight = format_msgs([msg], oneline=True, highlight=False)
    assert outputs_no_highlight[0].endswith("Testing [project]\\nwith newlines")

    # With highlight and oneline
    outputs_highlight = format_msgs([msg], oneline=True, highlight=True)
    assert len(outputs_highlight) == 1
    # Verify no Rich markup interpretation error


def test_format_oneline_short_message_has_no_ellipsis(monkeypatch):
    """A short message that fits is shown verbatim, not marked as truncated."""
    from os import terminal_size

    from gptme.message import Message

    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda *args, **kwargs: terminal_size((200, 24))
    )
    assert Message("user", "second turn").format(max_length=100) == "User: second turn"
    assert Message("assistant", "done").format(max_length=100) == "Assistant: done"


def test_format_oneline_truncation_ellipsis_not_doubled(monkeypatch):
    """Truncating at the first newline adds exactly one ellipsis."""
    from os import terminal_size

    from gptme.message import Message

    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda *args, **kwargs: terminal_size((200, 24))
    )
    out = Message("assistant", "Hi there\n```python\nprint(1)\n```").format(
        max_length=100
    )
    assert out == "Assistant: Hi there..."


def test_format_oneline_unbreakable_long_word_still_truncated(monkeypatch):
    """A single word longer than the terminal width falls back to a hard cut."""
    from os import terminal_size

    from gptme.message import Message, format_msgs

    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda *args, **kwargs: terminal_size((40, 24))
    )
    out = format_msgs([Message("user", "x" * 500)], oneline=True)[0]
    assert out == f"User: {'x' * 36}..."


def test_format_msgs_oneline_no_highlight_preserves_path_like_bracket():
    """Oneline plaintext formatting must preserve path-like brackets verbatim."""
    from gptme.message import Message, format_msgs

    msg = Message(
        "user", "Run the script at [/home/runner/run.sh] to reproduce the issue."
    )

    outputs = format_msgs([msg], oneline=True, highlight=False)
    assert outputs[0].endswith(
        "Run the script at [/home/runner/run.sh] to reproduce the issue."
    )


def test_print_msg_no_highlight_preserves_rich_syntax(monkeypatch):
    """Non-TTY output must disable Rich parsing at the console boundary."""
    from unittest.mock import patch

    from gptme.message import Message, print_msg

    msg = Message("user", "Run [/home/runner/run.sh] :warning:")
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)

    with patch("gptme.message.console") as mock_console:
        assert print_msg(msg) == 1

    (rendered,) = mock_console.print.call_args.args
    assert rendered.endswith("Run [/home/runner/run.sh] :warning:")
    assert mock_console.print.call_args.kwargs == {"markup": False, "emoji": False}


def test_print_msg_highlight_path_like_bracket_is_escaped(monkeypatch):
    """TTY output must escape message content before enabling Rich markup."""
    from unittest.mock import patch

    from gptme.message import Message, print_msg

    msg = Message("user", "Run [/home/runner/run.sh]")
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    with patch("gptme.message.console") as mock_console:
        assert print_msg(msg, highlight=True) == 1

    (rendered,) = mock_console.print.call_args.args
    assert rendered.endswith(r"Run \[/home/runner/run.sh]")
    assert mock_console.print.call_args.kwargs == {"markup": True, "emoji": False}


@pytest.mark.parametrize(
    ("lang", "code"),
    [
        ("python", "[1, 2, 3]"),
        ("python", r're.compile(r"\[a-z]+\[/0-9]")'),
        ("stdout", r"regex: \[a-z]+ and \[red]RED\[/red]"),
        ("stdout", r"\[0-9] \[A-Z] \\[red] \["),
        ("stdout", r"\[link=https://example.org/]visit\[/link]"),
        ("stdout", "[bold]literal[/bold]\\"),
        (r"save C:\new\[0]", "x = 1"),
        (r"txt \[0-9]", "plain"),
    ],
)
def test_print_msg_highlight_preserves_codeblocks(
    monkeypatch: pytest.MonkeyPatch, lang: str, code: str
) -> None:
    """Print literal code through Rich while still styling the fence label."""
    from rich.console import Console
    from rich.text import Text

    from gptme.message import print_msg

    # The link fits before escaping, but not if escapes are added before Syntax.
    monkeypatch.setenv("COLUMNS", "42")

    captured = StringIO()
    console = Console(file=captured, force_terminal=True, no_color=False, width=120)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("gptme.message.console", console)

    block = f"```{lang}\n{code}\n```"
    assert print_msg(Message("system", block), highlight=True) == 1
    rendered = Text.from_ansi(captured.getvalue())
    assert block in rendered.plain
    assert rendered.get_style_at_offset(console, rendered.plain.index(lang)).underline


@pytest.mark.parametrize("label", ["python", "save a.py", "append a.py"])
def test_print_msg_colours_code_blocks(
    monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    """Keywords have a colour of their own, and lines are not padded with spaces."""
    from rich.console import Console
    from rich.text import Text

    from gptme.message import print_msg

    captured = StringIO()
    console = Console(
        file=captured,
        force_terminal=True,
        no_color=False,
        color_system="standard",
        width=120,
    )
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("gptme.message.console", console)
    code = "def f(x):\n    return x  # [red]\\[0-9]"

    print_msg(Message("assistant", f"```{label}\n{code}\n```"), highlight=True)

    shown = Text.from_ansi(captured.getvalue())
    assert f"```{label}\n{code}\n```" in shown.plain
    keyword, name = (
        shown.get_style_at_offset(console, shown.plain.index(word)).color
        for word in ("return", "x):")
    )
    assert keyword is not None and keyword != name


def test_code_block_colours_stay_on_their_word_after_a_tab() -> None:
    from rich.console import Console
    from rich.text import Text

    from gptme.message import _code_markup

    code = "func f() {\n\tif a {\n\t\treturn 1\n\t}\n}"
    text = Text.from_markup(_code_markup(code, "go"))
    assert text.plain == code
    at, console = code.index("return"), Console()
    colours = [
        text.get_style_at_offset(console, i).color for i in range(at - 1, at + 7)
    ]
    assert len(set(colours[1:7])) == 1  # the whole word
    assert colours[1] not in (colours[0], colours[7])  # and nothing around it

    # Line endings that the highlighter changes: no colours rather than wrong ones.
    crlf = "def f():\r\n    return [1]"
    assert _code_markup(crlf, "python") == crlf


@pytest.mark.parametrize("oneline", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        r"C:\new\[0]",
        r"\[0-9] \[A-Z] \\[red] \[",
        r"keep \[red]tags\[/red] literal",
        "[bold]literal[/bold]",
        "save to C:\\",
    ],
)
def test_print_msg_highlight_preserves_prose(
    monkeypatch: pytest.MonkeyPatch, text: str, oneline: bool
) -> None:
    """Replayed prose must equal the stored text, backslashes included."""
    from rich.console import Console
    from rich.text import Text

    from gptme.message import print_msg

    # One-line mode shortens to the terminal width, which is not the console's.
    monkeypatch.setenv("COLUMNS", "200")
    captured = StringIO()
    console = Console(file=captured, force_terminal=True, no_color=False, width=200)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("gptme.message.console", console)

    print_msg(Message("assistant", f"see {text} here"), oneline=oneline, highlight=True)
    assert f"see {text} here" in Text.from_ansi(captured.getvalue()).plain

    # Also when the text ends the message.
    captured.truncate(0)
    captured.seek(0)
    print_msg(Message("assistant", f"see {text}"), oneline=oneline, highlight=True)
    assert Text.from_ansi(captured.getvalue()).plain.rstrip().endswith(f"see {text}")


def test_format_msgs_strips_think_sig():
    """Test that think-sig comments are stripped but think blocks remain."""
    from gptme.message import Message, format_msgs

    msg = Message(
        "assistant",
        "<think>\nreasoning\n<!-- think-sig: sig123\nwrapped -->\n</think>\n\nActual response",
    )
    outputs = format_msgs([msg])
    content = outputs[0]

    assert "reasoning" in content
    assert "think-sig" not in content
    assert "Actual response" in content
    assert "<think>" in content


def test_format_msgs_preserves_think_blocks():
    """Test that multiline think blocks are still shown."""
    from gptme.message import Message, format_msgs

    msg = Message(
        "assistant",
        "<think>\nGood, another solid turn.\n</think>\n\nClean. Everything works.",
    )
    outputs = format_msgs([msg])
    content = outputs[0]
    assert "Good, another solid turn" in content
    assert "<think>" in content
    assert "</think>" in content
    assert "Clean. Everything works" in content


def test_format_msgs_strips_standalone_think_sig():
    """Test that bare multiline think-sig comments are stripped."""
    from gptme.message import Message, format_msgs

    msg = Message(
        "assistant",
        "Before\n<!-- think-sig: abc123\nwrapped-signature -->\nAfter",
    )
    outputs = format_msgs([msg])
    content = outputs[0]

    assert "Before" in content
    assert "After" in content
    assert "think-sig" not in content
    assert "wrapped-signature" not in content


def test_format_msgs_terminal_projection_default_uses_display_content():
    """By default (terminal rendering), the reduced terminal_display_content
    is shown in place of the complete content, when set."""
    from gptme.message import Message, format_msgs

    msg = Message(
        "system",
        "Executed code block.\n\nResult:\n```\nfull stdout that was streamed live\n```",
        terminal_display_content="Executed code block.",
    )
    (content,) = format_msgs([msg])
    assert "full stdout that was streamed live" not in content
    assert "Executed code block." in content


def test_format_msgs_terminal_projection_false_uses_complete_content():
    """Callers that feed the formatted text back into an LLM (e.g.
    summarization) must see the complete content, not the reduced
    terminal-only projection — see gptme#3708."""
    from gptme.message import Message, format_msgs

    msg = Message(
        "system",
        "Executed code block.\n\nResult:\n```\nfull stdout that was streamed live\n```",
        terminal_display_content="Executed code block.",
    )
    (content,) = format_msgs([msg], terminal_projection=False)
    assert "full stdout that was streamed live" in content


def test_native_ipython_display_preserves_raw_message_and_arguments():
    from gptme.message import format_msgs

    code = "values = [1, 2]\nprint(values)"
    raw_call = "@ipython(call_1): " + json.dumps(
        {"code": code, "kernel": "python3", "options": {"timeout": 3, "quiet": False}}
    )
    msg = Message("assistant", "Before\n" + raw_call + "\nAfter")
    original = msg.to_dict()

    (display,) = format_msgs([msg])
    assert "@ipython(call_1):" in display
    assert code in display
    assert '"kernel": "python3"' in display
    assert '"options": {"timeout": 3, "quiet": false}' in display
    assert display.index("Before") < display.index(code) < display.index("After")
    assert '"code":' not in display
    assert msg.to_dict() == original
    assert raw_call in format_msgs([msg], terminal_projection=False)[0]


def test_native_ipython_highlight_preserves_literal_source(monkeypatch):
    from rich.console import Console
    from rich.text import Text

    from gptme.message import print_msg

    code = 'values = [1, 2]\nprint("```python [bold]literal[/bold]")\nprint(values)'
    msg = Message("assistant", "@ipython(call_2): " + json.dumps({"code": code}))
    captured = StringIO()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr(
        "gptme.message.console",
        Console(file=captured, force_terminal=True, no_color=False, width=120),
    )

    assert print_msg(msg, highlight=True) == 1
    rendered = Text.from_ansi(captured.getvalue())
    assert code in rendered.plain
    # Python identifiers get syntax styles; the role label alone is insufficient.
    source_start = rendered.plain.index("values =")
    assert any(span.start <= source_start < span.end for span in rendered.spans)
    assert msg.content == "@ipython(call_2): " + json.dumps({"code": code})


@pytest.mark.parametrize(
    "arguments",
    [
        '{"code": "unterminated',
        '{"code": "print(1)", broken}',
    ],
)
def test_native_ipython_unrenderable_arguments_remain_raw(arguments):
    from gptme.message import format_msgs

    raw = "@ipython(call_3): " + arguments
    msg = Message("assistant", raw)
    assert format_msgs([msg])[0] == "Assistant: " + raw
    assert msg.content == raw


@pytest.mark.parametrize(
    "arguments",
    [
        '{"kernel": "[bold]literal[/bold]"}',
        '{"code": ["not source"]}',
    ],
)
def test_native_tool_without_string_body_uses_json_fallback(arguments):
    from gptme.message import format_msgs

    raw = "@ipython(call_3): " + arguments
    msg = Message("assistant", raw)
    display = format_msgs([msg])[0]
    assert "@ipython(call_3):" in display
    assert "[bold]literal[/bold]" in display or "not source" in display
    assert msg.content == raw


def test_native_shell_display_highlights_command():
    from gptme.message import format_msgs

    command = 'pwd && echo "done"'
    raw = "@shell(call_2): " + json.dumps({"command": command})
    msg = Message("assistant", "Before\n" + raw + "\nAfter")
    original = msg.to_dict()
    (display,) = format_msgs([msg])
    assert "@shell(call_2):" in display
    assert command in display
    assert '"command":' not in display
    assert display.index("Before") < display.index("pwd") < display.index("After")
    assert msg.to_dict() == original
    assert raw in format_msgs([msg], terminal_projection=False)[0]


def test_native_save_keeps_path_argument_and_projects_content():
    from gptme.message import format_msgs

    source = "def x():\n    return 1\n"
    raw = "@save(s1): " + json.dumps({"path": "foo.py", "content": source})
    msg = Message("assistant", raw)
    (display,) = format_msgs([msg])
    assert "@save(s1):" in display
    assert "foo.py" in display
    assert "def x():" in display
    assert '"content":' not in display
    assert msg.content == raw


@pytest.mark.parametrize(("tool", "key"), [("patch", "patch"), ("morph", "edit")])
def test_native_edit_is_shown_as_lines_of_code(tool, key):
    """An edit reads as code, not as one JSON string with escaped newlines."""
    from gptme.message import format_msgs

    edit = "\n".join(f'step_{i} = "{i}"' for i in range(400))
    raw = f"@{tool}(call_edit): " + json.dumps({"path": "steps.py", key: edit})
    rendered = format_msgs([Message("assistant", raw)], echo_limits=True)[0]

    assert 'arguments: {"path": "steps.py"}' in rendered
    assert edit in rendered


def test_native_read_without_body_uses_json_fallback():
    from gptme.message import format_msgs

    raw = "@read(r1): " + json.dumps({"path": "README.md", "start_line": 1})
    msg = Message("assistant", raw)
    (display,) = format_msgs([msg])
    assert "@read(r1):" in display
    assert "README.md" in display
    assert "start_line" in display
    assert msg.content == raw


@pytest.mark.parametrize("fence", ["```", "````", "~~~", "   ```"])
def test_native_ipython_fenced_examples_keep_existing_rendering(fence):
    from gptme.message import format_msgs

    raw = '@ipython(example): {"code": "print(1)\\nprint(2)"}'
    msg = Message("assistant", fence + "text\n" + raw + "\n" + fence)
    assert format_msgs([msg]) == format_msgs([msg], terminal_projection=False)


@pytest.mark.parametrize("role", ["user", "system"])
def test_native_ipython_examples_in_other_roles_remain_raw(role):
    from gptme.message import format_msgs

    raw = '@ipython(example): {"code": "print(1)\\nprint(2)"}'
    msg = Message(role, raw)
    assert format_msgs([msg])[0].endswith(raw)


def test_message_files_resolve_to_absolute(tmp_path, monkeypatch):
    """Test that file paths are resolved to absolute paths when serializing.

    This prevents issues when the working directory changes after attaching
    files to a message. See issue #262.
    """
    import os

    from gptme.message import Message

    # Create a test file in tmp_path
    test_file = tmp_path / "test_image.png"
    test_file.write_bytes(b"fake image data")

    # Change to tmp_path and create a message with a relative path
    original_cwd = os.getcwd()
    try:
        monkeypatch.chdir(tmp_path)
        msg = Message("user", "Check this image", files=[Path("test_image.png")])

        # Serialize the message
        d = msg.to_dict()

        # The file path should be absolute in the serialized dict
        assert d["files"][0] == str(test_file.resolve())
        assert Path(d["files"][0]).is_absolute()

        # Change to a different directory
        other_dir = tmp_path / "other"
        other_dir.mkdir()
        monkeypatch.chdir(other_dir)

        # Deserialize and verify the path still works
        # (simulating what logmanager._gen_read_jsonl does)
        loaded_files: list[FilePath] = [Path(f) for f in d.get("files", [])]
        loaded_msg = Message(
            d["role"],
            d["content"],
            files=loaded_files,
        )
        assert len(loaded_msg.files) == 1
        file_ref = loaded_msg.files[0]
        assert isinstance(file_ref, Path) and file_ref.exists()
    finally:
        os.chdir(original_cwd)


def test_toml_file_hashes():
    """Test that file_hashes survive TOML round-trip."""

    # Use full path as key (not just basename) to avoid collisions
    msg = Message(
        "user",
        "Check this file",
        files=[Path("/tmp/test.py")],
        file_hashes={"/tmp/test.py": "abc123def456"},
    )

    # Round-trip through TOML
    toml_str = msg.to_toml()
    loaded = Message.from_toml(toml_str)

    # Verify file_hashes survived
    assert loaded.file_hashes == msg.file_hashes
    assert loaded.file_hashes.get("/tmp/test.py") == "abc123def456"


def test_file_hashes_no_collision_same_basename():
    """Test that files with same basename but different paths don't collide."""

    # Two files with the same basename but different paths
    msg = Message(
        "user",
        "Check these files",
        files=[Path("/src/utils/test.py"), Path("/tests/test.py")],
        file_hashes={
            "/src/utils/test.py": "hash_for_src_utils",
            "/tests/test.py": "hash_for_tests",
        },
    )

    # Both files should have distinct hashes
    assert len(msg.file_hashes) == 2
    assert msg.file_hashes.get("/src/utils/test.py") == "hash_for_src_utils"
    assert msg.file_hashes.get("/tests/test.py") == "hash_for_tests"

    # Round-trip through TOML should preserve both
    toml_str = msg.to_toml()
    loaded = Message.from_toml(toml_str)
    assert loaded.file_hashes == msg.file_hashes


def test_message_metadata():
    """Test that metadata survives JSONL and TOML round-trips."""
    import json

    from gptme.message import Message, MessageMetadata

    # Create message with metadata using nested usage format
    meta: MessageMetadata = {
        "model": "claude-sonnet",
        "cost": 0.005,
        "tool": "shell",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_tokens": 80,
            "cache_creation_tokens": 10,
        },
    }
    msg = Message(role="assistant", content="Hello world", metadata=meta)

    # Verify metadata stored correctly
    assert msg.metadata is not None
    assert msg.metadata["model"] == "claude-sonnet"
    assert msg.metadata["cost"] == 0.005
    assert msg.metadata["tool"] == "shell"
    usage = msg.metadata["usage"]
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50
    assert usage["cache_read_tokens"] == 80
    assert usage["cache_creation_tokens"] == 10

    # Test JSON/JSONL roundtrip
    d = msg.to_dict()
    assert "metadata" in d
    assert "usage" in d["metadata"]
    json_str = json.dumps(d)
    json_data = json.loads(json_str)
    from dateutil.parser import isoparse

    json_data["timestamp"] = isoparse(json_data["timestamp"])
    msg2 = Message(**json_data)
    assert msg2.metadata == meta

    # Test TOML roundtrip
    toml_str = msg.to_toml()
    msg3 = Message.from_toml(toml_str)
    assert msg3.metadata == meta


def test_message_metadata_artifacts_roundtrip():
    """Tool-emitted artifact descriptors (list of dicts) survive round-trips.

    Phase 2 of ErikBjare/bob#830 stores ``artifacts`` as a list of inline
    tables in metadata; this guards both the JSON and TOML serializers.
    """
    import json

    from dateutil.parser import isoparse

    from gptme.message import Message, MessageMetadata

    meta: MessageMetadata = {
        "model": "claude-sonnet",
        "artifacts": [
            {
                "source_type": "attachment",
                "path": "attachments/plot.png",
                "kind": "image",
                "title": "plot.png",
                "tool": "python",
            },
            {
                "source_type": "external",
                "url": "https://example.com/report.pdf",
                "tool": "browser",
            },
        ],
    }
    msg = Message(role="assistant", content="Generated a plot", metadata=meta)

    # JSON/JSONL roundtrip
    d = msg.to_dict()
    json_data = json.loads(json.dumps(d))
    json_data["timestamp"] = isoparse(json_data["timestamp"])
    msg2 = Message(**json_data)
    assert msg2.metadata == meta

    # TOML roundtrip (list of inline tables)
    toml_str = msg.to_toml()
    msg3 = Message.from_toml(toml_str)
    assert msg3.metadata is not None
    artifacts3 = msg3.metadata["artifacts"]
    assert [a["source_type"] for a in artifacts3] == ["attachment", "external"]
    assert artifacts3[0]["tool"] == "python"
    assert artifacts3[1]["url"] == "https://example.com/report.pdf"


def test_message_metadata_migration():
    """Test backward-compatible migration from flat to nested usage format."""
    import json

    from gptme.message import Message, _migrate_metadata

    # Old flat format (as stored in existing logs)
    flat_meta = {
        "model": "claude-sonnet",
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_tokens": 80,
        "cache_creation_tokens": 10,
        "cost": 0.005,
    }

    # Migration should nest token fields under "usage"
    migrated = _migrate_metadata(flat_meta)
    assert migrated["model"] == "claude-sonnet"
    assert migrated["cost"] == 0.005
    assert "usage" in migrated
    assert migrated["usage"]["input_tokens"] == 100
    assert migrated["usage"]["output_tokens"] == 50
    assert migrated["usage"]["cache_read_tokens"] == 80
    assert migrated["usage"]["cache_creation_tokens"] == 10
    # Flat token keys should NOT be at top level
    assert "input_tokens" not in migrated
    assert "output_tokens" not in migrated

    # Already-migrated format should pass through unchanged
    nested_meta = {
        "model": "claude-sonnet",
        "cost": 0.005,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }
    migrated2 = _migrate_metadata(nested_meta)
    assert migrated2 == nested_meta

    # JSONL round-trip with old flat format should auto-migrate
    old_json = json.dumps(
        {
            "role": "assistant",
            "content": "Hello",
            "timestamp": "2025-01-01T00:00:00",
            "metadata": flat_meta,
        }
    )
    from dateutil.parser import isoparse

    json_data = json.loads(old_json)
    json_data["timestamp"] = isoparse(json_data["timestamp"])
    json_data["metadata"] = _migrate_metadata(json_data["metadata"])
    msg = Message(**json_data)
    assert msg.metadata is not None
    assert "usage" in msg.metadata
    assert msg.metadata["usage"]["input_tokens"] == 100


def test_message_metadata_none():
    """Test that messages without metadata work correctly."""
    import json

    from gptme.message import Message

    # Create message without metadata
    msg = Message(role="user", content="Hello")

    # Verify no metadata
    assert msg.metadata is None

    # to_dict should NOT include metadata key for compact storage
    d = msg.to_dict()
    assert "metadata" not in d

    # JSONL roundtrip
    json_str = json.dumps(d)
    json_data = json.loads(json_str)
    from dateutil.parser import isoparse

    json_data["timestamp"] = isoparse(json_data["timestamp"])
    msg2 = Message(**json_data)
    assert msg2.metadata is None

    # TOML roundtrip
    toml_str = msg.to_toml()
    msg3 = Message.from_toml(toml_str)
    assert msg3.metadata is None


def test_to_xml_escapes_special_characters():
    """Test that to_xml properly escapes XML special characters."""
    from gptme.message import Message

    # Test content with XML special characters
    msg = Message(role="user", content="Use <tag> and & symbol")
    xml_str = msg.to_xml()

    # Content should be escaped
    assert "&lt;tag&gt;" in xml_str
    assert "&amp;" in xml_str

    # Role should be properly quoted
    assert 'role="user"' in xml_str


def test_to_xml_handles_quotes_in_role():
    """Test that to_xml handles quotes in role attribute."""
    from gptme.message import Message

    # Create a message - role with special chars is unusual but should be safe
    msg = Message(role="user", content='Test content with "quotes"')
    xml_str = msg.to_xml()

    # Quotes in content should be safe (no escaping needed for XML content)
    assert 'Test content with "quotes"' in xml_str


def test_message_equality_ignores_timestamp():
    """Test that Message equality is based on role and content, not timestamp."""
    msg1 = Message("user", "Hello", timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc))
    msg2 = Message("user", "Hello", timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc))
    msg3 = Message("user", "World", timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc))
    msg4 = Message(
        "assistant", "Hello", timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc)
    )

    # Same role + content = equal, regardless of timestamp
    assert msg1 == msg2

    # Different content = not equal
    assert msg1 != msg3

    # Different role = not equal
    assert msg1 != msg4

    # Not equal to non-Message
    assert msg1 != "not a message"


def test_message_hash_consistent_with_equality():
    """Test that Message hash is consistent with equality (equal objects hash the same)."""
    msg1 = Message("user", "Hello", timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc))
    msg2 = Message("user", "Hello", timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc))
    msg3 = Message("user", "World")

    # Equal messages must have equal hashes
    assert hash(msg1) == hash(msg2)

    # Different messages should (likely) have different hashes
    assert hash(msg1) != hash(msg3)

    # Messages work correctly in sets
    s = {msg1, msg2, msg3}
    assert len(s) == 2  # msg1 and msg2 are equal, so only 2 unique


def test_toml_preserves_whitespace():
    """Test that from_toml preserves leading/trailing whitespace in content.

    Note: TOML multiline strings add a trailing newline due to format:
        content = '''
        {content}
        '''
    So we test that leading whitespace and internal structure is preserved.
    """
    # Content with intentional leading whitespace
    content_with_whitespace = "  \n  code with indentation  \n"
    msg = Message(
        "user",
        content_with_whitespace,
        timestamp=datetime.now(tz=timezone.utc),
    )

    # Roundtrip through TOML
    toml_str = msg.to_toml()
    restored = Message.from_toml(toml_str)

    # Leading whitespace should be preserved
    assert restored.content.startswith("  \n")
    # Internal structure preserved
    assert "  code with indentation" in restored.content
    # Should not be fully stripped to just the words
    assert restored.content != "code with indentation"


def test_call_id_serialization():
    """Test that call_id=None doesn't serialize as literal string 'None'.

    Issue #1035: call_id=None was being serialized as 'call_id = "None"'
    which then gets parsed back as the string "None" instead of None.
    """
    # Message without call_id (default None)
    msg_no_callid = Message(
        "assistant",
        "Hello",
        timestamp=datetime.now(tz=timezone.utc),
    )

    # Verify call_id = "None" is NOT in the TOML output
    toml_str = msg_no_callid.to_toml()
    assert 'call_id = "None"' not in toml_str
    assert "call_id" not in toml_str  # Should not appear at all

    # Roundtrip should preserve None
    restored = Message.from_toml(toml_str)
    assert restored.call_id is None

    # Message with call_id should serialize and roundtrip correctly
    msg_with_callid = Message(
        "assistant",
        "Tool response",
        timestamp=datetime.now(tz=timezone.utc),
        call_id="call_abc123",
    )

    toml_str_with = msg_with_callid.to_toml()
    assert 'call_id = "call_abc123"' in toml_str_with

    restored_with = Message.from_toml(toml_str_with)
    assert restored_with.call_id == "call_abc123"


def test_message_concat():
    """Test Message.concat properly merges all relevant fields."""
    from pathlib import Path

    msg1 = Message(
        "user",
        "First message",
        files=[Path("/tmp/file1.png")],
        file_hashes={"/tmp/file1.png": "hash1"},
    )
    msg2 = Message(
        "user",
        "Second message",
        files=[Path("/tmp/file2.png")],
        file_hashes={"/tmp/file2.png": "hash2"},
        pinned=True,
    )

    # Test basic concatenation
    merged = msg1.concat(msg2)
    assert merged.role == "user"
    assert merged.content == "First message\n\nSecond message"
    assert len(merged.files) == 2
    assert Path("/tmp/file1.png") in merged.files
    assert Path("/tmp/file2.png") in merged.files

    # Test file_hashes are merged
    assert merged.file_hashes == {
        "/tmp/file1.png": "hash1",
        "/tmp/file2.png": "hash2",
    }

    # Test pinned is preserved if either message is pinned
    assert merged.pinned is True

    # Test quiet is preserved if either message is quiet
    msg_quiet = Message("user", "Quiet message", quiet=True)
    msg_normal = Message("user", "Normal message")
    assert msg_quiet.concat(msg_normal).quiet is True
    assert msg_normal.concat(msg_quiet).quiet is True
    assert msg_normal.concat(msg_normal).quiet is False

    # Test custom separator
    merged_custom = msg1.concat(msg2, separator=" | ")
    assert merged_custom.content == "First message | Second message"


def test_message_concat_different_roles_raises():
    """Test that concat raises ValueError for different roles."""
    import pytest

    msg1 = Message("user", "User message")
    msg2 = Message("assistant", "Assistant message")

    with pytest.raises(ValueError, match="different roles"):
        msg1.concat(msg2)


def test_message_concat_preserves_images():
    """Test that concat preserves image files for vision models."""
    from pathlib import Path

    # Simulates system message converted to user + original user with image
    system_as_user = Message(
        "user",
        "<system>You are a helpful assistant</system>",
    )
    user_with_image = Message(
        "user",
        "/path/to/image.png",
        files=[Path("/path/to/image.png")],
        file_hashes={"/path/to/image.png": "abc123"},
    )

    # This is what _merge_consecutive does
    merged = system_as_user.concat(user_with_image)

    # The image should be preserved
    assert len(merged.files) == 1
    assert Path("/path/to/image.png") in merged.files
    assert merged.file_hashes.get("/path/to/image.png") == "abc123"


def test_message_metadata_reasoning_fields_roundtrip():
    """reasoning_effort / usage.reasoning_tokens survive dict + JSON round trips."""
    import json

    from gptme.message import Message, MessageMetadata

    meta: MessageMetadata = {
        "model": "openai/gpt-5",
        "reasoning_effort": "high",
        "usage": {"input_tokens": 10, "output_tokens": 40, "reasoning_tokens": 25},
    }
    from dateutil.parser import isoparse

    msg = Message("assistant", "ok", metadata=meta)
    d = json.loads(json.dumps(msg.to_dict()))
    d["timestamp"] = isoparse(d["timestamp"])
    assert Message(**d).metadata == meta
    restored = Message.from_toml(msg.to_toml())
    assert restored.metadata == meta
    assert restored.metadata["reasoning_effort"] == "high"
    assert restored.metadata["usage"]["reasoning_tokens"] == 25


@pytest.mark.parametrize("wire_format", ["jsonl", "toml"])
def test_message_opaque_metadata_roundtrip(tmp_path: Path, wire_format: str) -> None:
    """Opaque metadata retains nested and unknown fields across persistence."""
    from gptme.logmanager import Log
    from gptme.message import MessageMetadata

    metadata: MessageMetadata = {
        "voice_call": {
            "call_sid": "CA_test",
            "duration_seconds": 1.5,
            "future_field": {"enabled": True, "channels": [1, 2]},
        },
        "panel_hints": [
            {
                "id": "panel_test",
                "kind": "iframe",
                "bootstrap": {"options": {"enabled": True, "labels": ["one"]}},
            }
        ],
        "anthropic_compaction_block": {
            "type": "compaction",
            "signature": "opaque-signature",
            "future_provider_field": {"items": [{"id": 1}]},
        },
    }
    message = Message("assistant", "Saved metadata", metadata=metadata)

    if wire_format == "jsonl":
        logfile = tmp_path / "metadata.jsonl"
        Log([message]).write_jsonl(logfile)
        restored = Log.read_jsonl(logfile).messages[0]
    else:
        restored = Message.from_toml(message.to_toml())

    assert restored.metadata == metadata


def test_message_metadata_migration_nests_reasoning_tokens():
    from gptme.message import _migrate_metadata

    migrated = _migrate_metadata(
        {"model": "openai/gpt-5", "output_tokens": 40, "reasoning_tokens": 25}
    )
    assert migrated["usage"] == {"output_tokens": 40, "reasoning_tokens": 25}
    assert "reasoning_tokens" not in migrated


@pytest.mark.parametrize(
    "content",
    [
        'Text\n@shell(call_1): {"command": "printf \\\n"}',
        "Text\n@shell(call_1): "
        + json.dumps(
            {
                "command": "printf '<think>keep</think>'\n<!-- think-sig: literal\nvalue -->"
            }
        ),
        r"literal \n and \\n plus \t and C:\new\notes",
    ],
)
def test_toml_preserves_literal_backslashes_and_real_newlines(content: str) -> None:
    """Escaped JSON newlines are data, not TOML line-continuation markers."""
    msg = Message("assistant", content)
    assert Message.from_toml(msg.to_toml()).content == content
    assert toml_to_msgs(msgs_to_toml([msg]))[0].content == content


def test_toml_roundtrip_metadata_non_string_scalars():
    """Boolean and ``None`` metadata must serialize to valid TOML.

    Metadata reaches the TOML editor with booleans (``chat.py`` writes
    ``max_steps_stop: True`` when ``GPTME_MAX_STEPS`` ends a turn, the checkpoint
    hook writes ``compaction_checkpoint_needs_continuation``) and with ``None``
    (``PanelHint`` fields are typed ``str | None``). ``str()`` renders those as
    the Python literals ``True``/``False``/``None``, which TOML cannot parse, so
    ``/edit`` rejected the file it had just generated and re-opened the editor on
    "Failed to parse TOML" forever.

    Only declared ``MessageMetadata`` keys are used (both producers above write
    them), so the test doubles as a check against the declared schema.
    """
    msg = Message(
        "system",
        "max steps reached",
        metadata={
            "max_steps_stop": True,
            "compaction_checkpoint_needs_continuation": False,
            "panel_hints": [{"id": "p1", "src": "/panel", "status_message": None}],
        },
    )

    toml_str = msgs_to_toml([msg])
    # Baseline: tomlkit raises UnexpectedCharError on "True"/"False"/"None".
    restored = toml_to_msgs(toml_str)[0]

    assert '"max_steps_stop" = true' in toml_str
    assert '"compaction_checkpoint_needs_continuation" = false' in toml_str
    assert "None" not in toml_str
    assert restored.metadata is not None
    assert restored.metadata["max_steps_stop"] is True
    assert restored.metadata["compaction_checkpoint_needs_continuation"] is False
    # TOML has no null literal: the key is dropped, which reads back as None.
    assert restored.metadata["panel_hints"] == [{"id": "p1", "src": "/panel"}]


def test_toml_roundtrip_bool_inside_metadata_array():
    """A boolean inside a metadata array must stay a JSON/TOML-safe bool.

    tomlkit cannot subclass ``bool``, so array members remain ``tomlkit.Bool``
    after a shallow ``dict(table)``. That breaks ``/edit``: ``json.dumps``
    raises, and ``str(Bool)`` writes invalid TOML ``True``.
    """
    msg = Message(
        "assistant",
        "ok",
        metadata={
            "panel_hints": [
                {
                    "id": "p",
                    "kind": "live_app",
                    "bootstrap": {"features": [True, False]},
                }
            ]
        },
    )

    toml_str = msgs_to_toml([msg])
    restored = toml_to_msgs(toml_str)[0]
    expected_hints = [
        {
            "id": "p",
            "kind": "live_app",
            "bootstrap": {"features": [True, False]},
        }
    ]

    assert restored.metadata is not None
    assert restored.metadata["panel_hints"] == expected_hints
    assert "True" not in toml_str
    assert "False" not in toml_str
    payload = json.loads(json.dumps(restored.to_dict()))
    assert payload["metadata"]["panel_hints"][0]["bootstrap"]["features"] == [
        True,
        False,
    ]
    again = toml_to_msgs(msgs_to_toml([restored]))[0]
    assert again.metadata is not None
    assert again.metadata["panel_hints"] == expected_hints


def test_msgs_to_toml_roundtrip_preserves_ephemeral_ttl():
    """A whole-file round-trip keeps ephemeral_ttl, which /edit relies on.

    ``msgs_to_toml``/``toml_to_msgs`` are the pair behind ``/edit``: the editor
    gets every message, parses the result back and replaces the log. Dropping
    the ttl there would silently stop ephemeral messages (thinking blocks) from
    being pruned later.
    """
    ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    msgs = [
        Message("user", "hello", timestamp=ts),
        Message("assistant", "thinking out loud", timestamp=ts, ephemeral_ttl=2),
    ]

    toml_str = msgs_to_toml(msgs)
    assert "ephemeral_ttl = 2" in toml_str

    restored = toml_to_msgs(toml_str)

    assert [m.ephemeral_ttl for m in restored] == [None, 2]


def test_msgs_to_toml_keeps_literal_message_header_in_content():
    """A message that mentions ``[message]`` must come back unchanged.

    ``msgs_to_toml`` renames the per-message table header from ``[message]`` to
    ``[[messages]]``.  Replacing every occurrence also rewrote the same text
    inside the content, so a conversation about this format lost the thing it
    was describing.
    """
    content = "The single form is [message] and the list form is [[messages]]."
    msgs = [Message("user", content)]

    toml_str = msgs_to_toml(msgs)

    assert toml_str.startswith("[[messages]]")
    assert toml_to_msgs(toml_str)[0].content == content


@pytest.mark.parametrize("cost", [1.23456e-05, 3e-07, 0.1 + 0.2, 1e20])
def test_toml_roundtrip_preserves_float_metadata_precision(cost: float) -> None:
    """Metadata floats such as per-message cost survive a TOML round trip exactly.

    Fixed-point formatting truncated cheap-model costs to 1.2e-05 or 0.0 on every
    `/edit` save.
    """
    msg = Message("assistant", "x", metadata={"cost": cost})
    restored = toml_to_msgs(msgs_to_toml([msg]))[0]
    assert restored.metadata is not None
    assert restored.metadata["cost"] == cost


def test_toml_roundtrip_escapes_call_id_and_metadata_keys() -> None:
    """call_id and inline-table keys are escaped like every other TOML string."""
    msg = Message(
        "assistant",
        "x",
        call_id='call"1\\x',
        metadata={
            "voice_call": {'he said "hi"': 1},
            "thought_signatures": {"C:\\x": "s"},
        },
    )
    restored = Message.from_toml(msg.to_toml())
    assert restored.call_id == msg.call_id
    assert restored.metadata == msg.metadata


@pytest.mark.parametrize(
    "langtag", ["save app/[id]/page.tsx", "txt [bold]", "python [/x]", "save C:\\x\\"]
)
def test_format_highlight_shows_codeblock_langtag_verbatim(langtag: str) -> None:
    """A code block's info string is not interpreted as Rich markup."""
    from gptme.message import format_msgs
    from gptme.util.rich_text import rich_to_str

    msg = Message("user", f"see:\n```{langtag}\nprint(1)\n```\n")
    rendered = format_msgs([msg], highlight=True)[0]
    # Match the whole label line: a trailing backslash must not be doubled.
    assert f"```{langtag}\n" in rich_to_str(rendered, width=120)


@pytest.mark.parametrize("prefix", ["\n", "\n\n", "\r\n", " \n\t\n", "  \r\n\n"])
def test_format_max_length_skips_leading_blank_lines(monkeypatch, prefix: str) -> None:
    """A message starting with blank lines still shows its first line of text."""
    from os import terminal_size

    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda *args, **kwargs: terminal_size((200, 24))
    )
    msg = Message("user", f"{prefix}Please fix the login bug in auth.py")
    assert "Please fix the login bug" in msg.format(max_length=100)


@pytest.mark.parametrize(
    "content", ["\n", "\n\n", " \n\t\n", "\r\n", " \n  ", "\n\n ", "\r\n\t"]
)
def test_format_max_length_all_blank_keeps_sender(monkeypatch, content: str) -> None:
    """An all-blank message still previews as its sender plus a placeholder."""
    from os import terminal_size

    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda *args, **kwargs: terminal_size((200, 24))
    )
    preview = Message("assistant", content).format(max_length=100)
    assert preview.startswith("Assistant:")
    assert preview.endswith("...")


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("a<!-- think-sig: S1 -->\n  b", "ab"),
        ("<!--think-sig: x\ny-->z<!-- think-sig: w -->", "z"),
        ("keep <!-- other --> comment", "keep <!-- other --> comment"),
        # an opener with no closer is left untouched
        ("a<!-- think-sig: S1 --> b <!-- think-sig: tail", "ab <!-- think-sig: tail"),
    ],
)
def test_strip_think_sig_cases(content: str, expected: str) -> None:
    from gptme.message import _strip_think_sig

    assert _strip_think_sig(content) == expected


def test_strip_think_sig_unterminated_openers_are_linear() -> None:
    """Pasted text with many ``<!-- think-sig:`` openers and no closer
    (240 KB took ~10 s with the lazy regex)."""
    import time

    from gptme.message import _strip_think_sig

    content = "<!-- think-sig:" * 20000
    start = time.perf_counter()
    assert _strip_think_sig(content) == content
    assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize("projection", [False, True])
@pytest.mark.timeout(3)
def test_print_msg_bounds_large_console_echo(monkeypatch, projection: bool) -> None:
    """Clip before formatting/highlighting, without changing stored content."""
    from rich.console import Console

    from gptme.message import print_msg

    content = "x" * 300_000
    msg = Message(
        "user",
        "stored content" if projection else content,
        terminal_display_content=content if projection else None,
    )
    original = msg.to_dict()
    captured = StringIO()
    monkeypatch.setattr("gptme.message.console", Console(file=captured, width=120))
    assert print_msg(msg) == 1
    output = captured.getvalue()
    assert len(output) < 10_000
    assert "more chars]" in output
    assert msg.to_dict() == original
    assert msg.terminal_display_content == (content if projection else None)


@pytest.mark.parametrize(
    "content",
    ["hello world\n" * 100, "x" * 4096, "", "```python\nprint('hello')\n```"],
)
def test_echo_clipping_preserves_normal_content(content: str) -> None:
    from gptme.message import _clip_for_echo

    assert _clip_for_echo(content) == content


@pytest.mark.parametrize("content", ["x" * 200_001, "x\n" * 150_000, "x" * 4097 + "\n"])
def test_echo_clipping_respects_total_budget(content: str) -> None:
    from gptme.message import _clip_for_echo

    clipped = _clip_for_echo(content)
    assert len(clipped) <= 200_000
    assert "... [" in clipped


@pytest.mark.parametrize("repeats", [100_000, 150_000])
def test_echo_clipping_ignores_empty_assistant_tail(repeats: int) -> None:
    from gptme.message import _ECHO_MAX_CHARS, _ECHO_TRUNCATED, format_msgs

    content = "x\n" * repeats
    output = format_msgs([Message("assistant", content)], echo_limits=True)[0]
    body = output.removeprefix("Assistant: \n")
    assert len(body) <= _ECHO_MAX_CHARS
    assert body.count(_ECHO_TRUNCATED) == (repeats > 100_000)


@pytest.mark.parametrize("budget", range(35))
def test_echo_clipping_skips_notice_that_cannot_fit(budget: int) -> None:
    from gptme.message import _clip_for_echo

    assert _clip_for_echo("x" * 50, max_chars=budget) == ""
    assert _clip_for_echo("x" * budget, max_chars=budget) == "x" * budget


def test_print_msg_large_json_is_not_clipped(capsys, monkeypatch) -> None:
    from gptme.message import print_msg

    monkeypatch.setattr("gptme.message.is_output_json", lambda: True)
    content = "x" * 300_000
    assert print_msg(Message("user", content, terminal_display_content="preview")) == 1
    assert json.loads(capsys.readouterr().out)["content"] == content


def test_echo_clipping_does_not_claim_exact_count_for_partial_line() -> None:
    from gptme.message import _clip_for_echo

    assert "[904 more chars]" in _clip_for_echo("x" * 5000)
    clipped = _clip_for_echo("x" * 300_000)
    assert "[at least 195904 more chars]" in clipped
    assert "output truncated for display" in clipped


@pytest.mark.parametrize("projection", [False, True])
def test_print_msg_projects_long_native_call_before_clipping(monkeypatch, projection):
    from rich.console import Console

    from gptme.message import print_msg

    code = "value = 123\n" * 500
    raw = "@ipython(call_long): " + json.dumps({"code": code})
    msg = Message(
        "assistant",
        "stored" if projection else raw,
        terminal_display_content=raw if projection else None,
    )
    original = msg.to_dict()
    captured = StringIO()
    monkeypatch.setattr("gptme.message.console", Console(file=captured, width=120))
    print_msg(msg, highlight=False)
    output = captured.getvalue()
    assert code.rstrip() in output
    assert '"code":' not in output
    assert msg.to_dict() == original


@pytest.mark.parametrize("signature", ["s" * 5000, "s" * 210_000])
def test_print_msg_strips_signature_before_clipping(monkeypatch, signature):
    from rich.console import Console

    from gptme.message import print_msg

    captured = StringIO()
    monkeypatch.setattr("gptme.message.console", Console(file=captured, width=120))
    print_msg(Message("assistant", f"Before<!-- think-sig:{signature}-->After"))
    output = captured.getvalue()
    assert "BeforeAfter" in output
    assert "think-sig" not in output
    assert "sss" not in output


@pytest.mark.timeout(3)
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("ipython", {"code": "x" * 300_000}),
        ("unknown", {"value": "x" * 300_000}),
        ("save", {"path": "x" * 300_000, "content": "small"}),
    ],
)
def test_print_msg_bounds_projected_native_content(monkeypatch, tool, arguments):
    from rich.console import Console

    from gptme.message import print_msg

    captured = StringIO()
    monkeypatch.setattr("gptme.message.console", Console(file=captured, width=120))
    raw = f"@{tool}(call_big): " + json.dumps(arguments)
    msg = Message("assistant", raw)
    print_msg(msg)
    assert len(captured.getvalue()) < 15_000
    assert "more chars]" in captured.getvalue()
    assert msg.content == raw


def test_echo_clipping_notes_part_dropped_after_budget_nearly_spent() -> None:
    from gptme.message import _ECHO_MAX_CHARS, _ECHO_TRUNCATED, format_msgs

    prose = "x\n" * 99_990  # 199,980 chars: leaves under a notice's worth of budget
    call = '@shell(call_1): {"command": "echo hi"}'
    output = format_msgs([Message("assistant", prose + call)], echo_limits=True)[0]
    body = output.removeprefix("Assistant: \n")
    assert len(body) <= _ECHO_MAX_CHARS
    assert _ECHO_TRUNCATED.strip() in body


def test_echo_clipping_never_shows_tool_call_with_empty_command() -> None:
    """A tool part squeezed below a notice's width must say it was truncated."""
    from gptme.message import _ECHO_MAX_CHARS, _ECHO_TRUNCATED, format_msgs

    prose = "x\n" * 99_960  # 199,920 chars: ~80 chars of budget left
    call = '@shell(call_1): {"command": "' + "y" * 200 + '"}'
    content = prose + call + "\nshort trailing line"
    output = format_msgs([Message("assistant", content)], echo_limits=True)[0]
    body = output.removeprefix("Assistant: \n")
    assert len(body) <= _ECHO_MAX_CHARS
    assert _ECHO_TRUNCATED.strip() in body


def _pipe_stdout(
    monkeypatch: pytest.MonkeyPatch, errors: str = "strict", encoding: str = "cp1252"
) -> io.BytesIO:
    """Replace stdout and the shared console with a pipe, cp1252 as on Windows."""
    from rich.console import Console

    raw = io.BytesIO()
    monkeypatch.setattr(
        "sys.stdout",
        io.TextIOWrapper(raw, encoding=encoding, errors=errors, write_through=True),
    )
    monkeypatch.setattr("gptme.message.console", Console(width=120))
    return raw


def test_print_msg_survives_unencodable_character(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.message import print_msg

    raw = _pipe_stdout(monkeypatch)

    assert print_msg(Message("system", "\u2705 Saved caf\u00e9.txt")) == 1
    # Rich must not retry the failed text, or every later message fails as well.
    assert print_msg(Message("system", "next message")) == 1

    output = raw.getvalue().decode("cp1252")
    assert output.count("\\u2705 Saved caf\u00e9.txt") == 1
    assert output.count("next message") == 1


def test_print_msg_survives_closed_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    from gptme.message import print_msg

    class BrokenStdout(StringIO):
        def write(self, s: str) -> int:
            raise OSError(9, "Bad file descriptor")

    _pipe_stdout(monkeypatch)
    monkeypatch.setattr("sys.stdout", BrokenStdout())
    assert print_msg(Message("system", "hello")) == 1


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ("strict", b"\\u2705"),
        ("surrogateescape", b"\\u2705"),  # the default on Windows
        ("replace", b"?"),
    ],
)
def test_init_logging_lets_stdout_escape_unencodable_characters(
    monkeypatch: pytest.MonkeyPatch, errors: str, expected: bytes
) -> None:
    """The CLI and server escape on stdout, but keep an explicit error handler."""
    from gptme.init import init_logging

    raw = _pipe_stdout(monkeypatch, errors)
    init_logging(verbose=False)
    print("\u2705", end="")
    assert raw.getvalue() == expected


def test_init_logging_keeps_surrogateescape_on_utf8_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In the C.UTF-8 locale an undecodable file name prints as its own bytes."""
    from gptme.init import init_logging

    raw = _pipe_stdout(monkeypatch, "surrogateescape", encoding="UTF-8")
    init_logging(verbose=False)
    print("\u2705 \udcff", end="")
    assert raw.getvalue() == "\u2705 ".encode() + b"\xff"


def test_echo_clipping_preserves_highlighting_for_multiline_tool_args(
    monkeypatch,
) -> None:
    """Multi-line tool arguments >4 KB but within budget keep Syntax highlighting."""
    from gptme.message import _ECHO_MAX_LINE, format_msgs
    from gptme.util.tool_display import ToolCodeDisplay

    arguments = {f"key_{i:03d}": f"value_{i:03d}" for i in range(400)}
    assert len(json.dumps(arguments, indent=2)) > 10_000
    assert len(json.dumps(arguments)) > _ECHO_MAX_LINE

    raw = "@mcp_tool(call_multi): " + json.dumps(arguments)
    msg = Message("assistant", raw)

    orig_render = ToolCodeDisplay.render
    render_calls: list[bool] = []

    def spy_render(self, highlight: bool = True):
        render_calls.append(highlight)
        return orig_render(self, highlight=highlight)

    monkeypatch.setattr(ToolCodeDisplay, "render", spy_render)

    highlighted_limited = format_msgs([msg], highlight=True, echo_limits=True)[0]
    assert render_calls == [True]

    highlighted_unlimited = format_msgs([msg], highlight=True, echo_limits=False)[0]
    assert highlighted_limited == highlighted_unlimited
    assert "more chars]" not in highlighted_limited
    assert "output truncated for display" not in highlighted_limited


def test_echo_clipping_falls_back_for_single_long_line_tool_args() -> None:
    """Tool arguments with a single line > _ECHO_MAX_LINE still fall back and clip."""
    from gptme.message import _ECHO_MAX_LINE, format_msgs

    raw = "@mcp_tool(call_long_line): " + json.dumps(
        {"value": "x" * (_ECHO_MAX_LINE + 500)}
    )
    msg = Message("assistant", raw)
    output = format_msgs([msg], highlight=True, echo_limits=True)[0]

    assert "more chars]" in output
    assert "x" * (_ECHO_MAX_LINE + 100) not in output


def test_echo_clipping_falls_back_for_multiline_tool_args_over_budget() -> None:
    """Multi-line tool arguments exceeding total budget still fall back and truncate."""
    from gptme.message import _ECHO_MAX_CHARS, _ECHO_TRUNCATED, format_msgs

    arguments = {f"key_{i:05d}": "value_" * 5 for i in range(5_000)}
    assert len(json.dumps(arguments, indent=2)) > _ECHO_MAX_CHARS

    raw = "@mcp_tool(call_over_budget): " + json.dumps(arguments)
    msg = Message("assistant", raw)
    output = format_msgs([msg], echo_limits=True)[0]
    body = output.removeprefix("Assistant: ")

    assert len(body) <= _ECHO_MAX_CHARS
    assert _ECHO_TRUNCATED.strip() in body


@pytest.mark.parametrize("highlight", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "Run ```ls -la``` to list files.",
        "Wrap code in ``` fences, then press enter.",
        "```ls -la``` to list files.",
        "Use ```inline``` then:\n```python\nprint('```nested```')\n```",
        "````markdown\n```python\nprint(1)\n```\n````",
    ],
)
def test_inline_triple_backticks_are_shown_as_written(
    highlight: bool, text: str
) -> None:
    """Inline triple backticks are rendered verbatim without duplication or extra fences."""
    from rich.text import Text

    from gptme.message import format_msgs

    shown = format_msgs([Message("assistant", text)], highlight=highlight)[0]
    shown = Text.from_markup(shown).plain if highlight else shown
    assert shown.endswith(text)


def test_real_code_block_after_inline_triple_backticks_keeps_highlighting() -> None:
    """Inline triple backticks do not disable highlighting on a later fenced block."""
    from gptme.message import format_msgs

    text = "Run ```ls -la``` first.\n```python\nreturn 1\n```"
    highlighted = format_msgs([Message("assistant", text)], highlight=True)[0]
    assert "[underline blue]python\n[/underline blue]" in highlighted
