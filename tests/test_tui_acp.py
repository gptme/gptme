"""Exercise the Textual ACP client with scripted updates and a real agent offline."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("textual")
pytest.importorskip("acp")

from acp import RequestError
from acp.schema import (
    ContentToolCallContent,
    PermissionOption,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)
from click.testing import CliRunner
from textual.widgets import Static

from gptme.acp.adapter import text_block, update_agent_message
from gptme.tui.acp import AcpApp, PermissionScreen
from gptme.tui.app import ChatInput, complete_input
from gptme.tui.main import main


@pytest.mark.parametrize(
    ("args", "command", "prompts"),
    [
        (["--acp"], ["gptme-acp"], []),
        (["--acp", "--", "first", "-", "second"], ["gptme-acp"], ["first", "second"]),
        (["--acp", "opencode acp", "hello"], ["opencode", "acp"], ["hello"]),
        (["--acp", "./my-agent acp"], [str(Path.cwd() / "my-agent"), "acp"], []),
    ],
)
def test_acp_cli(
    tmp_path: Path, args: list[str], command: list[str], prompts: list[str]
) -> None:
    (tmp_path / "acp-unique-file.txt").touch()
    with patch("gptme.tui.acp.AcpApp") as app:

        def check_completion() -> None:
            assert complete_input("acp-unique-") == ["acp-unique-file.txt"]

        app.return_value.run.side_effect = check_completion
        app.return_value.error = None
        app.return_value.session_id = "abc"
        result = CliRunner().invoke(main, ["-w", str(tmp_path), *args])
        assert result.exit_code == 0, result.output
        app.assert_called_once_with(command, tmp_path.resolve(), None, prompts)
        app.return_value.run.assert_called_once()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Cannot remove the working directory"
)
@pytest.mark.parametrize("when", ["before", "during"])
def test_acp_removed_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    old = tmp_path / "old"
    old.mkdir()
    monkeypatch.chdir(old)
    if when == "before":
        old.rmdir()
    with patch("gptme.tui.acp.AcpApp") as app:

        def run() -> None:
            assert Path.cwd() == tmp_path.resolve()
            if when == "during":
                old.rmdir()

        app.return_value.run.side_effect = run
        app.return_value.error = None
        app.return_value.session_id = "saved"
        result = CliRunner().invoke(main, ["--acp", "-w", str(tmp_path)])
        assert result.exit_code == 0, result.exception
        assert "ACP session: saved" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["--no-confirm"],
        ["--tools", "read"],
        ["--resume"],
        ["--resume", "../bad"],
        [" "],
        ["'"],
        ["-w", __file__],
    ],
)
def test_acp_cli_rejects_invalid_options(args: list[str]) -> None:
    result = CliRunner().invoke(main, ["--acp", *args])
    assert result.exit_code == 2
    assert "Error:" in result.output


def _app(
    workspace: Path,
    prompt: str = "",
    resume: str | None = None,
    *,
    command: list[str] | None = None,
) -> AcpApp:
    app = AcpApp(
        command or ["gptme-acp"], workspace, resume, [prompt] if prompt else []
    )
    app.client.env = {
        "HOME": str(workspace),
        "USERPROFILE": str(workspace),
        "APPDATA": str(workspace),
        "LOCALAPPDATA": str(workspace),
        "GPTME_LOGS_HOME": str(workspace / "logs"),
        "MODEL": "mock/echo",
        "TOOL_ALLOWLIST": "save",
        "GPTME_MAX_STEPS": "1" if "save" in prompt else "2",
    }
    return app


def transcript(app: AcpApp) -> str:
    return "\n".join(str(row.content) for row in app._chat.query(Static))


async def wait_for_status(app: AcpApp, status: str) -> None:
    async with asyncio.timeout(15):
        while f"• {status} •" not in str(app._status.content):
            assert not app.error, app.error
            await asyncio.sleep(0.02)


async def wait_for_permission(app: AcpApp) -> PermissionScreen:
    async with asyncio.timeout(15):
        while not isinstance(app.screen, PermissionScreen):
            assert not app.error, app.error
            await asyncio.sleep(0.02)
        return app.screen


@pytest.mark.slow
@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["enter", "ctrl+y", "ctrl+c", "ctrl+q"])
async def test_acp_save(
    tmp_path: Path, key: str, caplog: pytest.LogCaptureFixture
) -> None:
    target = tmp_path / "example.txt"
    app = _app(tmp_path, "Write this:\n```save example.txt\nhello\n```")
    async with app.run_test() as pilot:
        dialog = await wait_for_permission(app)
        assert "example.txt" in dialog.preview and "hello" in dialog.preview
        assert not target.exists()
        if key == "ctrl+c":
            app._prompts.put_nowait("queued")
        await pilot.press(key)
        if key == "ctrl+c":
            await wait_for_status(app, "cancelled")
            assert not target.exists()
            await pilot.press("h", "i", "enter")
            await wait_for_status(app, "max_turn_requests")
            assert "Echo: hi" in transcript(app)
            assert "queued" not in transcript(app)
            assert "Executing save • turn cancelled" in transcript(app)
            assert "Resumed session" not in transcript(app)
            assert not app._hide_resume_banner
        elif key != "ctrl+q":
            await wait_for_status(app, "max_turn_requests")
            assert transcript(app).count("Executing save") == 1
            if key == "ctrl+y":
                assert target.read_text().strip() == "hello"
                assert "completed" in transcript(app)
                assert "Saved to example.txt" in transcript(app)
            else:
                assert "failed" in transcript(app)
    # On quit the SDK can cancel a pending request after Textual removes its screens.
    assert "ScreenStackError" not in caplog.text
    if key != "ctrl+y":
        assert not target.exists()
    assert app.client._process is None


@pytest.mark.slow
@pytest.mark.asyncio
async def test_acp_resume(tmp_path: Path) -> None:
    first = _app(tmp_path, "hello")
    async with first.run_test():
        await wait_for_status(first, "end_turn")
        assert first.session_id and "Echo: hello" in transcript(first)
    second = _app(tmp_path, resume=first.session_id)
    async with second.run_test() as pilot:
        await wait_for_status(second, "Ready")
        assert "You\nhello" in transcript(second)
        assert "Echo: hello" in transcript(second)
        second.query_one(ChatInput).text = "second"
        await pilot.press("enter")
        await wait_for_status(second, "end_turn")
        assert "Echo: second" in transcript(second)


@pytest.mark.slow
@pytest.mark.asyncio
async def test_acp_missing_session(tmp_path: Path) -> None:
    app = _app(tmp_path, resume="missing")
    async with app.run_test():
        await asyncio.wait_for(app._session, 15)
    assert app.error and "Unable to load session" in app.error
    assert app.client._process is None


@pytest.mark.slow
@pytest.mark.asyncio
async def test_acp_startup_diagnostics(tmp_path: Path) -> None:
    # More than a pipe buffer before the initialize reply.
    code = "import sys; sys.stderr.write('x' * 300000 + 'missing config'); sys.exit(1)"
    app = AcpApp([sys.executable, "-I", "-c", code], tmp_path, None, [])
    async with app.run_test():
        await asyncio.wait_for(app._session, 15)
    assert app.error and app.error.endswith("missing config")
    assert len(app.error) < 5000
    assert app.client._process is None


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX shell commands")
@pytest.mark.asyncio
async def test_acp_cancel_running_tool(tmp_path: Path) -> None:
    # Let the shell run longer than the agent's cancellation grace period.
    app = _app(
        tmp_path,
        "Run this:\n```shell\ntouch started && sleep 3\n```",
        command=[sys.executable, "-P", "-m", "gptme.acp"],
    )
    assert app.client.env
    app.client.env.update(TOOL_ALLOWLIST="shell", GPTME_MAX_STEPS="1")
    async with app.run_test() as pilot:
        await wait_for_permission(app)
        await pilot.press("ctrl+y")
        async with asyncio.timeout(15):
            while not (tmp_path / "started").exists():
                assert not app.error, app.error
                await asyncio.sleep(0.02)
        await pilot.press("ctrl+c")
        await wait_for_status(app, "Waiting for cancelled tool")
        assert "Executing shell • turn cancelled" in transcript(app)
        await pilot.press("h", "i", "enter")
        assert "1 queued" in str(app._status.content)
        assert "Ctrl+C cancel" not in str(app._status.content)
        await pilot.press("ctrl+c")
        assert not app._session.done()
        await wait_for_status(app, "max_turn_requests")
        assert "Echo: hi" in transcript(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl+y", "escape", "ctrl+c"])
async def test_scripted_agent(tmp_path: Path, key: str) -> None:
    """Drive the real client callbacks with opaque option IDs and an ID-only request."""
    app = _app(tmp_path, "edit")
    conn = AsyncMock()
    conn.initialize.return_value.agent_info.name = "gptme"
    conn.initialize.return_value.agent_capabilities.load_session = True
    conn.new_session.return_value.session_id = "s"
    conn.load_session.side_effect = [
        SimpleNamespace(modes=None, field_meta={"gptme_session_busy": True}),
        SimpleNamespace(modes="default"),
    ]
    options = [
        PermissionOption(kind="reject_once", option_id="a", name="No"),
        PermissionOption(kind="allow_once", option_id="b", name="Yes"),
    ]
    decisions = []

    async def prompt(session_id: str, prompt: list[TextContentBlock]) -> Any:
        if prompt[0].text == "edit":
            await app.session_update(
                session_id,
                update_agent_message(text_block("workspace info")),
                gptme_session_open="new",
            )
            for text in ["[bold]", "literal"]:
                await app.session_update(
                    session_id, update_agent_message(text_block(text))
                )
            start = ToolCallStart(
                tool_call_id="1", title="Edit", raw_input={"path": "foo"}
            )
            await app.session_update(session_id, start)
            call = ToolCallUpdate(tool_call_id="1")
            # A request without an allow-once option must never gain approval.
            refused = await app.request_permission(session_id, call, options[:1])
            assert refused.outcome.outcome == "cancelled"
            # A single keyboard shortcut cannot distinguish multiple options.
            for extra in (
                PermissionOption(
                    kind="allow_once", option_id="c", name="Without sandbox"
                ),
                PermissionOption(kind="reject_once", option_id="d", name="No and stop"),
                PermissionOption(kind="allow_always", option_id="b", name="Always"),
            ):
                ambiguous = await app.request_permission(
                    session_id, call, [*options, extra]
                )
                assert ambiguous.outcome.outcome == "cancelled"
            result = await app.request_permission(session_id, call, options)
            decisions.append(result.outcome)
            await app.session_update(
                session_id,
                ToolCallProgress(
                    tool_call_id="1",
                    status="completed" if key == "ctrl+y" else "failed",
                ),
            )
            # ACP updates can include output without repeating the final status.
            await app.session_update(
                session_id,
                ToolCallProgress(
                    tool_call_id="1",
                    content=[ContentToolCallContent(content=text_block("tool output"))],
                ),
            )
        reason = "cancelled" if app.cancelling else "end_turn"
        return SimpleNamespace(stop_reason=reason)

    conn.prompt.side_effect = prompt
    with patch("acp.stdio.spawn_agent_process") as spawn:
        spawn.return_value.__aenter__.return_value = conn, SimpleNamespace(stderr=None)
        async with app.run_test() as pilot:
            dialog = await wait_for_permission(app)
            assert "foo" in dialog.preview
            assert (
                "Ctrl+Y: Yes" in dialog.preview and "Enter / Esc: No" in dialog.preview
            )
            assert "ambiguous" in transcript(app)
            assert "no one-time approval" in transcript(app)
            assert "workspace info\nAgent\n[bold]literal" in transcript(app)
            await pilot.press(key)
            if key == "ctrl+c":
                await wait_for_status(app, "cancelled")
                assert decisions[0].outcome == "cancelled"
                conn.cancel.assert_awaited_once_with(session_id="s")
                assert conn.load_session.await_count == 2
                banner = update_agent_message(text_block("late"))
                await app.session_update("s", banner, gptme_session_open="resumed")
                await app.session_update("other", banner)
                assert "late" not in transcript(app)
            else:
                await wait_for_status(app, "end_turn")
                assert decisions[0].option_id == ("b" if key == "ctrl+y" else "a")
                assert transcript(app).count("Edit •") == 1
                status = "completed" if key == "ctrl+y" else "failed"
                assert f"Edit • {status}" in transcript(app)
                assert "tool output" in transcript(app)
            await pilot.press("h", "i", "enter")
            await wait_for_status(app, "end_turn")
            assert conn.prompt.await_count == 2


@pytest.mark.asyncio
async def test_permission_expires_while_queued(tmp_path: Path) -> None:
    app = _app(tmp_path)
    app.session_id = "s"
    app.busy = True
    call = ToolCallUpdate(tool_call_id="b", title="Edit")
    options = [PermissionOption(kind="allow_once", option_id="yes", name="Yes")]
    with patch.object(app, "_run_session"):
        async with app.run_test() as pilot:
            first = ToolCallUpdate(tool_call_id="a", title="Read")
            active = asyncio.create_task(app.request_permission("s", first, options))
            await wait_for_permission(app)
            pending = asyncio.create_task(app.request_permission("s", call, options))
            await asyncio.sleep(0)
            await app.session_update(
                "s", ToolCallProgress(tool_call_id="b", status="failed")
            )
            await pilot.press("ctrl+y")
            assert (await active).outcome.outcome == "selected"
            result = await asyncio.wait_for(pending, 1)
            assert result.outcome.outcome == "cancelled"
            assert app._dialog is None


@pytest.mark.asyncio
async def test_prompt_error_keeps_session(tmp_path: Path) -> None:
    app = _app(tmp_path, "first")
    app._prompts.put_nowait("second")
    conn = AsyncMock()
    conn.new_session.return_value.session_id = "s"
    conn.prompt.side_effect = [
        RequestError(-32000, "Authentication required"),
        SimpleNamespace(stop_reason="end_turn"),
        ConnectionError("disconnected"),
    ]
    with patch("acp.stdio.spawn_agent_process") as spawn:
        spawn.return_value.__aenter__.return_value = conn, SimpleNamespace(stderr=None)
        async with app.run_test() as pilot:
            await wait_for_status(app, "end_turn")
            assert "Prompt failed: Authentication required" in transcript(app)
            assert "You\nsecond" in transcript(app)
            assert conn.prompt.await_count == 2
            conn.new_session.assert_awaited_once()
            await pilot.press("h", "i", "enter")
            await asyncio.wait_for(app._session, 2)
        assert app.error and "disconnected" in app.error


@pytest.mark.asyncio
async def test_cancelled_session_gone(tmp_path: Path) -> None:
    app = _app(tmp_path)
    app.client.agent_name = "gptme"
    app.client.can_load_session = True
    app._reloading = True
    missing = SimpleNamespace(modes=None, field_meta=None)
    with patch.object(app.client, "load_session", return_value=missing) as load:
        with pytest.raises(RuntimeError, match="Unable to load session"):
            await asyncio.wait_for(app._load("deleted"), 1)
        load.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_handshake(tmp_path: Path) -> None:
    app = _app(tmp_path)
    stream = asyncio.StreamReader()
    stream.feed_data(b"first line" + b"." * 5000 + b"last line")
    stream.feed_eof()
    conn = AsyncMock()
    conn.initialize.side_effect = ConnectionError("\x1b[2Jhandshake failed")
    with patch("acp.stdio.spawn_agent_process") as spawn:
        process = SimpleNamespace(stderr=stream)
        spawn.return_value.__aenter__.return_value = conn, process
        async with app.run_test():
            await app._session
        spawn.return_value.__aexit__.assert_awaited_once()
        assert app.error and "handshake failed" in app.error
        assert "\x1b" not in app.error
        assert app.error.endswith("last line") and "first line" not in app.error


def test_acp_reports_session_on_error() -> None:
    with patch("gptme.tui.acp.AcpApp") as app:
        app.return_value.session_id = "s1\x1b[2J"
        app.return_value.error = "connection lost"
        result = CliRunner().invoke(main, ["--acp"])
    assert result.exit_code == 1
    assert "ACP session: s1" in result.output and "\x1b" not in result.output
    assert "connection lost" in result.output
