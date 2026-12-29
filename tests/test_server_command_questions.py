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
from gptme.server import auth
from gptme.server import cli as server_cli
from gptme.server.api_v2 import SessionManager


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


def test_a_command_with_several_questions_gets_no_answer_hint(
    client, conversation, monkeypatch
):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    line = "/account setup"
    client.post(conversation, json={"role": "user", "content": line})
    note = _log(client, conversation)[-1]
    assert note.startswith("`/account` asks a question")
    assert note.endswith("Use it in the terminal.")


def test_the_note_does_not_repeat_the_arguments(client, conversation):
    """The command's own line is removed; what it held must not come back."""

    @command("testask")
    def cmd_ask(ctx):
        raise EOFError
        yield

    try:
        line = "/testask my-secret"
        client.post(conversation, json={"role": "user", "content": line})
    finally:
        unregister_command("testask")
    log = _log(client, conversation)
    assert log[-1].startswith("`/testask` asks a question")
    assert not any("my-secret" in content for content in log)


@pytest.mark.parametrize(
    "line", ["/rename", "/impersonate", "/tools", "/rename newname", "/undo", "/nosuch"]
)
def test_an_open_page_learns_that_the_line_is_gone(
    client, conversation, monkeypatch, line
):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    before = _log(client, conversation)
    events: list[dict] = []
    monkeypatch.setattr(
        SessionManager, "add_event", lambda _id, event, *a, **k: events.append(event)
    )
    client.post(conversation, json={"role": "user", "content": line})
    # What a page shows after these events, as the web UI applies them.
    shown = before
    for event in events:
        if event["type"] == "message_added":
            shown.append(event["message"]["content"])
        elif event["type"] == "conversation_edited":
            shown = [m["content"] for m in event["branches"]["main"]]
    assert shown == _log(client, conversation)
    assert line not in shown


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
        "get_logs_dir",
        "use_certifi_without_system_store",
        "resolve_model_source",
    ):
        monkeypatch.setattr(server_cli, name, nothing)
    monkeypatch.setattr("gptme.server.app.create_app", lambda **k: _App())
    monkeypatch.setattr(auth, "_auth_enabled", False)
    monkeypatch.setattr(auth, "_server_token", None)
    monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)
    monkeypatch.delenv("GPTME_SERVER_VOICE", raising=False)
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "scratch")
    args = ["--port", "0", "--tools", "none", *(["--debug"] if debug else [])]
    result = CliRunner().invoke(server_cli.serve, args, input="typed in the terminal\n")
    assert result.exit_code == 0, result.output
    assert seen == ["typed in the terminal\n" if debug else ""]
