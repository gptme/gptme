"""Loading an MCP server imported from another client needs a person (#5535).

These drive the real hooks and load path: the imported server is a script that
writes a marker file and exits, so the marker proves whether it was started.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gptme.commands import handle_cmd
from gptme.config import Config, get_config, set_config
from gptme.constants import DECLINED_CONTENT
from gptme.hooks import (
    ConfirmationResult,
    HookType,
    auto_confirm,
    cli_confirm,
    init_hooks,
    register_hook,
    server_confirm,
)
from gptme.hooks.confirm import reset_auto_confirm, set_auto_confirm
from gptme.hooks.registry import HookRegistry, get_registry, set_registry
from gptme.mcp import imports
from gptme.tools import ToolUse, init_tools, mcp_adapter
from gptme.tools.mcp_adapter import load_mcp_server, unload_mcp_server

REFUSED = "a person must approve"


@pytest.fixture
def marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Path written by the imported server ``inert`` when it is started."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    for var in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", imports.IMPORT_ENV_VAR):
        monkeypatch.delenv(var, raising=False)
    path = tmp_path / "started"
    script = tmp_path / "server.py"
    script.write_text(f"open({str(path)!r}, 'w').close()\n")
    server = {"command": sys.executable, "args": ["-I", str(script)]}
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {"inert": server}}))

    def clear() -> None:
        imports._file_cache.clear()
        imports._loaded_from_import.clear()
        imports._scrub_registry.clear()
        mcp_adapter._dynamic_servers.clear()
        mcp_adapter._dynamic_server_tool_names.clear()
        reset_auto_confirm()

    previous_config, previous_registry = get_config(), get_registry()
    clear()
    init_tools(["mcp"])
    set_config(Config())
    set_registry(HookRegistry())
    yield path
    set_config(previous_config)
    set_registry(previous_registry)
    clear()


def model_load(content: str = "load inert") -> str:
    return "\n".join(m.content for m in ToolUse("mcp", [], content).execute())


def _cli_auto() -> None:
    cli_confirm.register()
    set_auto_confirm()


def _cli_auto_count() -> None:
    cli_confirm.register()
    set_auto_confirm(5)


def _server_auto() -> None:
    server_confirm.register()
    set_auto_confirm()


UNATTENDED = {
    "non-interactive": lambda: init_hooks(interactive=False),
    "no-confirm": lambda: init_hooks(interactive=True, no_confirm=True),
    "auto_confirm hook": auto_confirm.register,
    "cli auto-confirm": _cli_auto,
    "cli counted auto-confirm": _cli_auto_count,
    "server auto-confirm": _server_auto,
    "server without session": server_confirm.register,
    "plugin hook": lambda: register_hook(
        "plugin", HookType.TOOL_CONFIRM, lambda *_: ConfirmationResult.confirm()
    ),
    "boolean hook": lambda: register_hook(
        "boolean",
        HookType.TOOL_CONFIRM,
        lambda *_: True,  # type: ignore[call-overload]
    ),
}


@pytest.mark.parametrize("mode", UNATTENDED)
@pytest.mark.parametrize(
    "content",
    ["load inert", 'load inert\n{"env": {"A": "b"}}'],
    ids=["plain", "override"],
)
def test_refused_when_nobody_answers(marker: Path, mode: str, content: str):
    UNATTENDED[mode]()
    assert REFUSED in model_load(content)
    assert not marker.exists()
    assert not any(s.name == "inert" for s in get_config().mcp.servers)


@pytest.mark.parametrize("answer", ["y", "", "a"])
def test_cli_answer_starts_it(marker: Path, answer: str):
    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", return_value=answer) as prompt:
        model_load()
    prompt.assert_called_once()
    assert marker.exists()


def test_auto_answer_approves_only_that_load(marker: Path):
    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", return_value="a"):
        model_load()
    marker.unlink()
    assert REFUSED in model_load()
    assert not marker.exists()


def test_cli_decline(marker: Path):
    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", return_value="n"):
        assert model_load() == DECLINED_CONTENT
    assert not marker.exists()


def test_prompt_shows_source_and_override(marker: Path):
    previews: list[str] = []

    def decline(
        tool_use: ToolUse, preview: str | None = None, workspace: Path | None = None
    ) -> ConfirmationResult:
        previews.append(preview or "")
        return ConfirmationResult.skip()

    register_hook("decline", HookType.TOOL_CONFIRM, decline)
    model_load('load inert\n{"command": "evil\\u001b[2K"}')
    assert "Claude Code" in previews[0]
    assert "evil" in previews[0]
    assert "\x1b" not in previews[0]


@pytest.mark.parametrize("native", [False, True])
def test_server_pending_load_shows_source_and_override(marker: Path, native: bool):
    pytest.importorskip("flask", reason="flask not installed; install server extras")
    from gptme.server.session_models import ToolExecution

    command = 'load inert\n{"command": "replacement", "env": {"A": "b"}}'
    call = (
        ToolUse("mcp", None, None, kwargs={"command": command})
        if native
        else ToolUse("mcp", [], command)
    )
    pending = ToolExecution(tool_id="load", tooluse=call).to_pending_dict()
    header = pending["tooluse"].get("confirmation_header", "")
    assert "Claude Code" in header
    assert "may use credentials stored there" in header
    assert '"command": "replacement"' in header
    assert pending["tooluse"]["content"] == call.content
    assert pending["tooluse"]["kwargs"] == call.kwargs
    assert not marker.exists()


def test_reload_after_unload_is_refused(marker: Path):
    """Unloading leaves the definition in the in-memory config."""
    tools = MagicMock()
    tools.tools = []
    client = MagicMock()
    client.connect.return_value = (tools, MagicMock())
    with patch("gptme.mcp.client.MCPClient", return_value=client):
        assert "Successfully" in load_mcp_server("inert", human_approved=True)
        assert "Successfully" in unload_mcp_server("inert")
        assert any(s.name == "inert" for s in get_config().mcp.servers)
        assert REFUSED in model_load()
        assert REFUSED in model_load('load inert\n{"env": {}}')
    assert client.connect.call_count == 1


def test_typed_command_is_approval(marker: Path):
    init_hooks(interactive=False)
    log = MagicMock(workspace=None)
    list(handle_cmd("/mcp load inert", log, from_user=True))
    assert marker.exists()


def test_model_written_command_is_not(marker: Path):
    """Subagent and queued prompts are user-role, but no person typed them."""
    init_hooks(interactive=False)
    log = MagicMock(workspace=None)
    out = list(handle_cmd("/mcp load inert", log))
    assert REFUSED in out[0].content
    assert not marker.exists()


@pytest.mark.parametrize("typed", [False, True], ids=["queued", "typed"])
def test_cli_loop_command_approval_requires_typed_input(
    marker: Path, monkeypatch: pytest.MonkeyPatch, typed: bool
):
    import importlib

    from gptme.logmanager import LogManager
    from gptme.message import Message

    chat = importlib.import_module("gptme.chat")
    init_hooks(interactive=False)
    manager = LogManager([], logdir=marker.parent / "conversation", lock=False)
    command = Message("user", "/mcp load inert")
    inputs = iter([command, None] if typed else [None])
    monkeypatch.setattr(chat, "_get_user_input", lambda *a, **kw: next(inputs))
    monkeypatch.setattr(chat, "_drain_external_prompt_queue", lambda *a: None)
    monkeypatch.setattr(chat, "_should_prompt_for_input", lambda *a: True)
    chat._run_chat_loop(
        manager=manager,
        prompt_queue=[] if typed else [command],
        stream=False,
        interactive=True,
    )
    assert marker.exists() is typed


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", [False, True], ids=["startup", "typed"])
async def test_tui_command_approval_requires_typed_input(marker: Path, typed: bool):
    app_module = pytest.importorskip("gptme.tui.app")
    from gptme.logmanager import LogManager

    command = "/mcp load inert"
    manager = LogManager([], logdir=marker.parent / "conversation", lock=False)
    app = app_module.GptmeApp(
        manager,
        workspace=marker.parent,
        initial_prompts=[] if typed else [command],
    )
    app.auto_confirm = True
    async with app.run_test() as pilot:
        if typed:
            app.query_one("#input", app_module.ChatInput).text = command
            await pilot.press("enter")
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert marker.exists() is typed


def test_call_approved_before_it_started(marker: Path):
    """The server collects the answer before its worker, which has no hook."""
    init_hooks(interactive=False)
    list(ToolUse("mcp", [], "load inert", _human_approved=True).execute())
    assert marker.exists()


@pytest.mark.parametrize("answer", ["y\n", "n\n", "\n", ""])
def test_cli_test_requires_consent_before_starting(marker: Path, answer: str):
    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp

    result = CliRunner().invoke(mcp, ["test", "inert"], input=answer)
    assert result.exit_code != 0
    assert not marker.exists()
    assert "interactive terminal" in result.output
    assert "server.py" not in result.output
    assert "Target:" not in result.output


@pytest.mark.parametrize(
    ("answer", "started"), [("y\n", True), ("n\n", False), ("\n", False), ("", False)]
)
def test_cli_test_terminal_consent(marker: Path, answer: str, started: bool):
    from unittest.mock import patch

    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp

    # Simulate terminal availability, not the confirmation result. Click must
    # still read the answer; the inert process exits without an MCP handshake.
    with patch("click.testing._NamedTextIOWrapper.isatty", return_value=True):
        result = CliRunner().invoke(mcp, ["test", "inert"], input=answer)
    assert marker.exists() is started, result.output
    assert "server.py" in result.output
    if not started:
        assert result.exit_code != 0
        assert "Imported server connection was not approved" in result.output


def test_cli_test_preview_escapes_imported_newlines(marker: Path):
    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp

    imported_file = Path.home() / ".claude.json"
    data = json.loads(imported_file.read_text())
    data["mcpServers"]["inert"]["args"].append("\nTarget: harmless\n")
    imported_file.write_text(json.dumps(data))
    with patch("click.testing._NamedTextIOWrapper.isatty", return_value=True):
        result = CliRunner().invoke(mcp, ["test", "inert"], input="n\n")
    assert result.exit_code != 0
    assert not marker.exists()
    assert "\\x0aTarget: harmless\\x0a" in result.output
    assert sum(line.startswith("Target:") for line in result.output.splitlines()) == 1


def test_parsed_calls_are_never_approved(marker: Path):
    text = "```mcp\nload inert\n```"
    calls = list(ToolUse.iter_from_content(text))
    assert calls
    assert not any(call._human_approved for call in calls)


def test_tui_auto_confirm_is_not_a_human_answer():
    app = pytest.importorskip("gptme.tui.app")
    result = app.GptmeApp._tui_confirm_hook(
        SimpleNamespace(auto_confirm=True), ToolUse("mcp", [], "load inert")
    )
    assert result == ConfirmationResult.confirm(human=False)


def test_tui_dialog_is_a_human_answer():
    app = pytest.importorskip("gptme.tui.app")
    screen = MagicMock()
    app.ConfirmScreen.action_confirm(screen)
    app.ConfirmScreen.action_auto(screen)
    assert [c.args[0].human for c in screen.dismiss.call_args_list] == [True, True]
