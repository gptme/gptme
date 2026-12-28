"""A slash command that asks a question must not wait for the server's terminal."""

from __future__ import annotations

import io
import sys
import uuid

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from click.testing import CliRunner

from gptme.commands.base import command, unregister_command
from gptme.server import cli as server_cli


@pytest.fixture
def conversation(client) -> str:
    url = f"/api/v2/conversations/questions-{uuid.uuid4().hex[:8]}"
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    assert client.put(url, json={"messages": messages}).status_code == 200
    return url


def _log(client, url: str) -> list[str]:
    return [m["content"] for m in client.get(url).get_json()["log"]]


@pytest.mark.parametrize("line", ["/rename", "/impersonate"])
def test_a_command_that_asks_says_what_to_do(client, conversation, monkeypatch, line):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))  # as `serve` leaves it
    response = client.post(conversation, json={"role": "user", "content": line})
    assert response.status_code == 200
    # Else the client starts a step, and the model answers the failure.
    assert response.get_json()["awaiting_reply"] is False
    *_, before, note = _log(client, conversation)
    assert before == "hi"  # the command's own line is gone
    assert f"{line} <answer>" in note
    assert "EOF" not in note


def test_another_failure_keeps_its_reason(client, conversation):
    @command("testfail", auto_undo=False)
    def cmd_fail(ctx) -> None:
        raise EOFError("Compressed file ended early")

    try:
        response = client.post(
            conversation, json={"role": "user", "content": "/testfail"}
        )
    finally:
        unregister_command("testfail")
    assert response.get_json()["awaiting_reply"] is False
    assert _log(client, conversation)[-2:] == [
        "hi",
        "Command error: Compressed file ended early",
    ]


@pytest.mark.parametrize("debug", [False, True])
def test_serve_leaves_nothing_to_read_unless_debugging(monkeypatch, debug):
    seen: list[str] = []

    class _App:
        def run(self, **kwargs: object) -> None:
            seen.append(sys.stdin.read())

    nothing = lambda *a, **k: None  # noqa: E731
    for name in (
        "init",
        "init_telemetry",
        "shutdown_telemetry",
        "load_user_dotenv",
        "init_logging",
        "_install_sigterm_handler",
        "set_config_from_workspace",
        "write_token_file",
        "remove_token_file",
    ):
        monkeypatch.setattr(server_cli, name, nothing)
    monkeypatch.setattr("gptme.server.app.create_app", lambda **k: _App())
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "scratch")
    args = ["--port", "0", "--tools", "none", *(["--debug"] if debug else [])]
    result = CliRunner().invoke(server_cli.serve, args, input="typed in the terminal\n")
    assert result.exit_code == 0, result.output
    assert seen == ["typed in the terminal\n" if debug else ""]
