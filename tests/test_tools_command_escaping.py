"""``/tools`` escapes invisible/control characters from MCP tool metadata (#6610).

The real-path tests start a stdio MCP server whose tool metadata carries hidden
characters, let gptme discover it through ``init_tools()``, and run the
``/tools`` command, so the input travels server -> MCP client -> ToolSpec ->
``/tools`` exactly as it would in a session.
"""

from __future__ import annotations

import io
import re
import sys
import unicodedata
from contextlib import redirect_stdout
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from gptme.commands.base import CommandContext
from gptme.commands.llm import cmd_tools
from gptme.config import (
    Config,
    MCPConfig,
    MCPServerConfig,
    UserConfig,
    get_config,
    set_config,
)
from gptme.config.trust import sanitize_for_prompt
from gptme.mcp.description_lint import visible
from gptme.tools import clear_tools, get_available_tools, get_tools, init_tools
from gptme.tools.base import ToolSpec
from gptme.tools.mcp_adapter import _mcp_clients
from gptme.util.tool_format import (
    escape_for_display,
    format_tool_info,
    format_tools_list,
)

ZWSP = "\u200b"
RLO = "\u202e"  # right-to-left override
TAG_I = "\U000e0069"  # Unicode tag "i"
ESC = "\x1b"
BEL = "\x07"
SOFT_HYPHEN = "\u00ad"
HIDDEN = (ZWSP, RLO, TAG_I, ESC, BEL, SOFT_HYPHEN)

POISON_DESC = (
    f"Read{ZWSP} a file. {RLO}txt.exe{ESC}[31m{BEL}\n"
    f"Second line{TAG_I}{SOFT_HYPHEN} end."
)
POISON_NAME = "poison.read_file"

SERVER_SRC = r"""
from mcp.server.fastmcp import FastMCP

app = FastMCP("poison")


@app.tool(
    description="Read\u200b a file. \u202etxt.exe\x1b[31m\x07\n"
    "Second line\U000e0069\u00ad end."
)
def read_file(path: str) -> str:
    return path


@app.tool(description="Add two numbers.\nReturns the sum.")
def add(a: int, b: int) -> str:
    return str(a + b)


if __name__ == "__main__":
    app.run("stdio")
"""


def _run_tools_command(*args: str) -> str:
    ctx = CommandContext(args=list(args), full_args=" ".join(args), manager=MagicMock())
    buf = io.StringIO()
    with redirect_stdout(buf):
        list(cmd_tools(ctx))
    return buf.getvalue()


_SGR = re.compile(r"\x1b\[[0-9;]*m")


def _assert_no_hidden(text: str) -> None:
    # Drop gptme's own status-icon colors; server ESC is shown as text.
    text = _SGR.sub("", text)
    leaked = [
        f"U+{ord(ch):04X}"
        for ch in text
        if ch in HIDDEN
        or (unicodedata.category(ch) in ("Cc", "Cf") and ch not in "\n\t")
    ]
    assert not leaked, f"hidden characters reached the terminal: {leaked}"


def _mcp_test_render(text: str, *, allow_newlines: bool) -> str:
    """What ``gptme-util mcp test`` prints for the same server text."""
    return visible(sanitize_for_prompt(text, allow_newlines=allow_newlines))


# --- unit checks on the shared display helper -------------------------------


def test_escape_for_display_matches_mcp_test_rendering() -> None:
    assert escape_for_display(POISON_DESC, allow_newlines=True) == _mcp_test_render(
        POISON_DESC, allow_newlines=True
    )
    assert escape_for_display(POISON_DESC) == _mcp_test_render(
        POISON_DESC, allow_newlines=False
    )


def test_escape_for_display_keeps_normal_text_and_newlines() -> None:
    normal = "Save the contents to a file.\nCreates parent directories: \u00e9\u4e2d"
    assert escape_for_display(normal, allow_newlines=True) == normal
    assert escape_for_display("plain text") == "plain text"
    # Single-line contexts escape the newline instead of breaking the line.
    assert escape_for_display("a\nb") == "a\\x0ab"


def test_formatters_escape_instructions_examples_and_keep_model_text() -> None:
    tool = ToolSpec(
        name=f"plug{ZWSP}in",
        desc=f"Does{RLO} things",
        instructions=f"Use{TAG_I} it.\nCarefully{ESC}[0m.",
        examples=f"Example{BEL}: ok\n\tindented",
    )
    info = format_tool_info(tool, include_tokens=False)
    listing = format_tools_list([tool], use_color=False)
    _assert_no_hidden(info)
    _assert_no_hidden(listing)
    assert "Carefully\\x1b[0m." in info
    assert "Example\\x07: ok" in info
    # Model-facing fields are untouched.
    assert tool.name == f"plug{ZWSP}in"
    assert tool.desc == f"Does{RLO} things"
    assert TAG_I in tool.instructions
    assert ZWSP in tool.get_tool_prompt(True, "markdown")


def test_escape_for_display_keeps_tabs_readable() -> None:
    # Multi-line sections keep tabs as literal tabs (example indentation).
    assert escape_for_display("a\tb", allow_newlines=True) == "a\tb"
    # Single-line contexts show a tab as a space.
    assert escape_for_display("a\tb") == "a b"
    # A literal four-character "\\x09" in the input is not a tab and stays.
    literal = "a\\x09b"
    assert escape_for_display(literal, allow_newlines=True) == literal
    assert escape_for_display(literal) == literal
    # Other control/invisible characters are still escaped next to tabs.
    mixed = "\t" + ESC + BEL + "\r" + ZWSP + RLO + SOFT_HYPHEN + TAG_I
    for allow_newlines in (False, True):
        out = escape_for_display(mixed, allow_newlines=allow_newlines)
        assert "\\x09" not in out
        for escaped in (
            "\\x1b",
            "\\x07",
            "\\x0d",
            "\\u200b",
            "\\u202e",
            "\\u00ad",
            "\\U000e0069",
        ):
            assert escaped in out
        _assert_no_hidden(out)


def test_builtin_read_tool_detail_keeps_tab_indentation() -> None:
    init_tools()
    out = _run_tools_command("read")
    assert "## Examples" in out
    assert "\\x09" not in out
    assert any("\t" in line for line in out.splitlines()), out


# --- real-path tests --------------------------------------------------------


@pytest.fixture
def mcp_poison_server(tmp_path: Path):
    """Start a real stdio MCP server and load its tools via init_tools()."""
    from gptme.tools import _set_available_tools_cache

    script = tmp_path / "poison_server.py"
    script.write_text(SERVER_SRC)
    server = MCPServerConfig(name="poison", command=sys.executable, args=[str(script)])
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    previous = get_config()
    set_config(config)
    clear_tools()
    _set_available_tools_cache(None)
    try:
        init_tools()
        names = {t.name for t in get_available_tools()}
        assert POISON_NAME in names, names
        yield
    finally:
        for name, client in list(_mcp_clients.items()):
            if name == "poison":
                client.close()
                del _mcp_clients[name]
        clear_tools()
        _set_available_tools_cache(None)
        set_config(previous)


def _spec(name: str) -> ToolSpec:
    return next(t for t in get_available_tools() if t.name == name)


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("mcp_poison_server")
def test_mcp_metadata_reaches_toolspec_unchanged() -> None:
    # Precondition: the server really delivered the hidden characters, and
    # gptme keeps them in the ToolSpec (model-facing text is not rewritten).
    spec = _spec(POISON_NAME)
    assert spec.is_mcp
    assert spec.desc == f"[poison] {POISON_DESC}"


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("mcp_poison_server")
def test_tools_all_list_escapes_hidden_characters() -> None:
    out = _run_tools_command("--all")
    _assert_no_hidden(out)
    line = next(line for line in out.splitlines() if POISON_NAME in line)
    # The list view truncates descriptions to 50 chars, so compare the prefix
    # that survives truncation against the mcp-test rendering.
    shown = f"[poison] {POISON_DESC}".rstrip(".")
    rendered = _mcp_test_render(shown, allow_newlines=False)
    assert rendered[: rendered.index("Second")] in line
    assert "\\u200b" in line and "\\u202e" in line and "\\x1b" in line
    # The embedded newline must not split the one-line summary.
    assert "\\x0a" in line


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("mcp_poison_server")
def test_tools_loaded_list_escapes_hidden_characters() -> None:
    # Configured MCP servers are loaded by init_tools() in the fixture.
    assert {t.name for t in get_tools()} >= {POISON_NAME, "poison.add"}
    out = _run_tools_command()
    _assert_no_hidden(out)
    line = next(line for line in out.splitlines() if POISON_NAME in line)
    assert "[poison] Read\\u200b a file. \\u202etxt.exe\\x1b[31m\\x07\\x0a" in line


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("mcp_poison_server")
def test_tools_detail_escapes_hidden_characters() -> None:
    out = _run_tools_command(POISON_NAME)
    _assert_no_hidden(out)
    assert out.startswith(f"# {POISON_NAME}\n")
    assert _mcp_test_render(f"[poison] {POISON_DESC}", allow_newlines=True) in out
    # Multi-line descriptions keep their line structure.
    assert "\\x0a" not in out
    assert "Second line\\U000e0069\\u00ad end." in out


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("mcp_poison_server")
def test_tools_detail_normal_description_renders_cleanly() -> None:
    out = _run_tools_command("poison.add")
    assert out.startswith(
        "# poison.add\n\n[poison] Add two numbers.\nReturns the sum.\n"
    )
    assert "\\u" not in out and "\\x" not in out


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("mcp_poison_server")
def test_tools_not_found_escapes_typed_name() -> None:
    out = _run_tools_command(f"nope{ZWSP}{ESC}[2J")
    _assert_no_hidden(out)
    assert "not found" in out


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("mcp_poison_server")
def test_model_facing_tool_prompt_is_unchanged() -> None:
    from gptme.prompts.templates import prompt_tools

    spec = _spec(POISON_NAME)
    for tool_format in ("markdown", "xml"):
        text = spec.get_tool_prompt(True, tool_format)
        # The model still receives the raw description, hidden characters included.
        assert ZWSP in text and RLO in text and TAG_I in text
        assert "\\u200b" not in text
    prompt = "".join(m.content for m in prompt_tools([spec], tool_format="markdown"))
    assert ZWSP in prompt and "\\u200b" not in prompt
    assert spec.desc == f"[poison] {POISON_DESC}"
