"""Drive the Textual ACP client through a real agent, offline."""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

pytest.importorskip("textual")
pytest.importorskip("acp")

from click.testing import CliRunner
from textual.widgets import Static

from gptme.tui.acp import AcpApp, PermissionScreen
from gptme.tui.app import ChatInput, complete_input
from gptme.tui.main import main

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("args", "command", "prompts"),
    [
        (["--acp"], ["gptme-acp"], []),
        (["--acp", "--", "first", "-", "second"], ["gptme-acp"], ["first", "second"]),
        (["--acp", "opencode acp", "hello"], ["opencode", "acp"], ["hello"]),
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
        result = CliRunner().invoke(main, ["-w", str(tmp_path), *args])
        assert result.exit_code == 0, result.output
        app.assert_called_once_with(command, tmp_path.resolve(), None, prompts)
        app.return_value.run.assert_called_once()


@pytest.mark.parametrize("args", [["--no-confirm"], ["--tools", "read"], ["--resume"]])
def test_acp_cli_rejects_native_options(args: list[str]) -> None:
    result = CliRunner().invoke(main, ["--acp", *args])
    assert result.exit_code == 2
    assert "--acp" in result.output


def _app(workspace: Path, prompt: str = "", resume: str | None = None) -> AcpApp:
    app = AcpApp(["gptme-acp"], workspace, resume, [prompt] if prompt else [])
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
        while status not in str(app._status.content):
            assert not app.error, app.error
            await asyncio.sleep(0.02)


@pytest.mark.slow
@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["enter", "ctrl+y", "ctrl+c", "ctrl+q"])
async def test_acp_save(
    tmp_path: Path, key: str, caplog: pytest.LogCaptureFixture
) -> None:
    target = tmp_path / "example.txt"
    app = _app(tmp_path, "Write this:\n```save example.txt\nhello\n```")
    async with app.run_test() as pilot:
        async with asyncio.timeout(15):
            while not isinstance(app.screen, PermissionScreen):
                assert not app.error, app.error
                await asyncio.sleep(0.02)
        assert "example.txt" in app.screen.preview and "hello" in app.screen.preview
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
    app = _app(tmp_path, "Run this:\n```shell\ntouch started && sleep 3\n```")
    assert app.client.env
    app.client.env.update(TOOL_ALLOWLIST="shell", GPTME_MAX_STEPS="1")
    async with app.run_test() as pilot:
        async with asyncio.timeout(15):
            while not isinstance(app.screen, PermissionScreen):
                assert not app.error, app.error
                await asyncio.sleep(0.02)
            await pilot.press("ctrl+y")
            while not (tmp_path / "started").exists():
                assert not app.error, app.error
                await asyncio.sleep(0.02)
        await pilot.press("ctrl+c")
        await wait_for_status(app, "Waiting for cancelled tool")
        await pilot.press("h", "i", "enter")
        await wait_for_status(app, "max_turn_requests")
        assert "Echo: hi" in transcript(app)
