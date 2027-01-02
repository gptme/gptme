"""New frontend sessions use the workspace's system prompt selection."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import uuid4

import pytest
from click.testing import CliRunner

if TYPE_CHECKING:
    from pathlib import Path

    from flask.testing import FlaskClient


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "gptme.toml").write_text(
        '[prompt]\nsystem = "short"\n', encoding="utf-8"
    )
    return tmp_path


def _create(client: FlaskClient, project: Path, **options) -> list[dict]:
    cid = f"project-prompt-{uuid4().hex}"
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "config": {"chat": {"workspace": str(project), "tools": []}},
            **options,
        },
    )
    assert response.status_code == 200, response.get_json()
    return client.get(f"/api/v2/conversations/{cid}").get_json()["log"]


def test_server_defaults_to_project_prompt(client: FlaskClient, project: Path) -> None:
    default = _create(client, project)
    explicit = _create(client, project, prompt="short")
    assert default[0]["content"] == explicit[0]["content"]


@pytest.mark.parametrize("prompt", ["full", "Custom system instructions", "none"])
def test_server_explicit_prompt_wins(
    client: FlaskClient, project: Path, prompt: str
) -> None:
    from gptme.prompts import get_prompt

    with patch("gptme.server.api_v2.get_prompt", wraps=get_prompt) as build_prompt:
        _create(client, project, prompt=prompt)
    assert build_prompt.call_args.kwargs["prompt"] == prompt


def test_server_prompt_default_is_scoped_to_workspace(
    client: FlaskClient, project: Path
) -> None:
    from gptme.prompts import get_prompt

    other = project / "other"
    other.mkdir()
    with patch("gptme.server.api_v2.get_prompt", wraps=get_prompt) as build_prompt:
        _create(client, project)
        _create(client, other)
    assert [call.kwargs["prompt"] for call in build_prompt.call_args_list] == [
        "short",
        "full",
    ]


@pytest.mark.parametrize("system", ["short", "full", None])
@pytest.mark.parametrize(
    "settings",
    [
        {"name": "Renamed conversation"},
        {"model": "openai/gpt-4o"},
        {"tools": ["shell"]},
        {"name": "Saved settings", "model": "openai/gpt-4o", "tools": []},
    ],
    ids=["rename", "model", "tools", "settings-save"],
)
def test_server_settings_preserve_project_prompt(
    client: FlaskClient, project: Path, system: str | None, settings: dict
) -> None:
    (project / "gptme.toml").write_text(
        f'[prompt]\nsystem = "{system}"\n' if system else "[prompt]\n",
        encoding="utf-8",
    )
    cid = f"project-prompt-patch-{uuid4().hex}"
    created = client.put(
        f"/api/v2/conversations/{cid}",
        json={"config": {"chat": {"workspace": str(project), "tools": []}}},
    )
    assert created.status_code == 200, created.get_json()
    expected = (
        "You help users with programming tasks"
        if system == "short"
        else "You are designed to help users with programming tasks"
    )
    before = client.get(f"/api/v2/conversations/{cid}").get_json()["log"][0]["content"]
    assert expected in before
    patched = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": settings}
    )
    assert patched.status_code == 200, patched.get_json()
    after = client.get(f"/api/v2/conversations/{cid}").get_json()["log"][0]["content"]
    assert expected in after


@pytest.mark.parametrize(
    "prompt", ["full", "short", "Custom system instructions", "none", ""]
)
def test_server_settings_preserve_explicit_prompt(
    client: FlaskClient, project: Path, prompt: str
) -> None:
    from gptme.prompts import get_prompt

    cid = f"explicit-prompt-patch-{uuid4().hex}"
    with patch("gptme.server.api_v2.get_prompt", wraps=get_prompt) as build_prompt:
        created = client.put(
            f"/api/v2/conversations/{cid}",
            json={
                "prompt": prompt,
                "config": {"chat": {"workspace": str(project), "tools": []}},
            },
        )
        assert created.status_code == 200, created.get_json()
        for settings in ({"name": "Renamed"}, {"tools": ["shell"]}):
            response = client.patch(
                f"/api/v2/conversations/{cid}/config", json={"chat": settings}
            )
            assert response.status_code == 200, response.get_json()
            assert build_prompt.call_args.kwargs["prompt"] == prompt
        # Renaming is prompt-neutral; only creation and the tool change rebuild.
        assert [call.kwargs["prompt"] for call in build_prompt.call_args_list] == [
            prompt,
            prompt,
        ]
        # Clearing an explicit choice restores workspace inheritance.
        reset = client.patch(
            f"/api/v2/conversations/{cid}/config", json={"chat": {"prompt": None}}
        )
        assert reset.status_code == 200, reset.get_json()
        assert build_prompt.call_args.kwargs["prompt"] == "short"


def test_server_settings_refresh_workspace_prompt(
    client: FlaskClient, project: Path
) -> None:
    cid = f"inherit-prompt-{uuid4().hex}"
    created = client.put(
        f"/api/v2/conversations/{cid}",
        json={"config": {"chat": {"workspace": str(project), "tools": []}}},
    )
    assert created.status_code == 200, created.get_json()
    (project / "gptme.toml").write_text('[prompt]\nsystem = "full"\n', encoding="utf-8")
    response = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"tools": ["shell"]}}
    )
    assert response.status_code == 200, response.get_json()
    log = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert "You are designed to help users with programming tasks" in log[0]["content"]


@pytest.mark.parametrize("context_tree", [False, True])
@pytest.mark.parametrize("workspace", ["project", "@log"])
@pytest.mark.parametrize("initial_message", [False, True])
def test_server_settings_can_enable_prompt_from_none(
    client: FlaskClient,
    project: Path,
    initial_message: bool,
    workspace: str,
    context_tree: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTME_CONTEXT_TREE", str(context_tree).lower())
    cid = f"enable-prompt-{uuid4().hex}"
    messages = (
        [{"role": "user", "content": "Keep this question"}] if initial_message else []
    )
    created = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "none",
            "messages": messages,
            "config": {
                "chat": {
                    "workspace": str(project) if workspace == "project" else workspace,
                    "tools": [],
                }
            },
        },
    )
    assert created.status_code == 200, created.get_json()
    before = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    # get_prompt treats "none" as custom text, so even an empty workspace has
    # a leading system message and enters the settings PATCH rebuild path.
    assert before[0]["role"] == "system"
    assert before[0]["content"].startswith("none")
    response = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"prompt": "short"}}
    )
    assert response.status_code == 200, response.get_json()
    log = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert log[0]["role"] == "system"
    assert "You help users with programming tasks" in log[0]["content"]
    assert [m["content"] for m in log if m["role"] == "user"] == (
        ["Keep this question"] if initial_message else []
    )


@pytest.mark.parametrize("initial_message", [False, True])
@pytest.mark.parametrize("prompt", ["short", None])
def test_server_settings_can_set_prompt_without_system_messages(
    client: FlaskClient, project: Path, initial_message: bool, prompt: str | None
) -> None:
    from gptme.logmanager import Log, LogManager
    from gptme.message import Message

    cid = f"missing-system-prompt-{uuid4().hex}"
    created = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "full",
            "config": {"chat": {"workspace": str(project), "tools": []}},
        },
    )
    assert created.status_code == 200, created.get_json()
    # Existing/imported transcripts need not contain a startup system prompt.
    messages = [Message("user", "Keep this question")] if initial_message else []
    with LogManager.load(cid, lock=True) as manager:
        manager.log = Log(messages)
        manager.write()

    renamed = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"name": "Renamed"}}
    )
    assert renamed.status_code == 200, renamed.get_json()
    before = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert [m["role"] for m in before] == (["user"] if initial_message else [])

    patched = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"prompt": prompt}}
    )
    assert patched.status_code == 200, patched.get_json()
    after = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert after[0]["role"] == "system"
    assert "You help users with programming tasks" in after[0]["content"]
    assert [m["content"] for m in after if m["role"] == "user"] == (
        ["Keep this question"] if initial_message else []
    )


@pytest.mark.parametrize("initial_message", [False, True])
@pytest.mark.parametrize("prompt", [None, "short"])
def test_unchanged_prompt_echo_leaves_transcript_alone(
    client: FlaskClient, project: Path, initial_message: bool, prompt: str | None
) -> None:
    from gptme.logmanager import Log, LogManager
    from gptme.message import Message

    cid = f"unchanged-prompt-{uuid4().hex}"
    options = {"prompt": prompt} if prompt is not None else {}
    created = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "config": {"chat": {"workspace": str(project), "tools": []}},
            **options,
        },
    )
    assert created.status_code == 200, created.get_json()
    messages = [Message("user", "Keep this question")] if initial_message else []
    with LogManager.load(cid, lock=True) as manager:
        manager.log = Log(messages)
        manager.write()

    config = client.get(f"/api/v2/conversations/{cid}/config").get_json()
    config["chat"].update(prompt=prompt, name="Renamed")
    patched = client.patch(f"/api/v2/conversations/{cid}/config", json=config)
    assert patched.status_code == 200, patched.get_json()
    assert patched.get_json()["config"]["chat"].get("prompt") == prompt
    with LogManager.load(cid, lock=True) as manager:
        assert manager.log.messages == messages


@pytest.mark.parametrize("origin", ["terminal", "server-hint-disabled"])
@pytest.mark.parametrize("prompt", ["full", "short", "none", None])
def test_server_prompt_patch_does_not_add_webui_hint(
    client: FlaskClient,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin: str,
    prompt: str | None,
) -> None:
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.prompts import get_prompt

    cid = f"no-webui-hint-{uuid4().hex}"
    if origin == "terminal":
        # The terminal startup path writes get_prompt() without a web UI hint.
        from gptme.dirs import get_logs_dir

        logdir = get_logs_dir() / cid
        config = ChatConfig(workspace=project, tools=[], prompt="full")
        config._logdir = logdir
        with LogManager.load(
            logdir=logdir,
            initial_msgs=list(get_prompt(prompt="full", tools=[], workspace=project))
            + [Message("user", "Keep this question")],
            create=True,
        ) as manager:
            manager.write()
        config.save()
    else:
        monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "false")
        created = client.put(
            f"/api/v2/conversations/{cid}",
            json={
                "prompt": "full",
                "messages": [{"role": "user", "content": "Keep this question"}],
                "config": {"chat": {"workspace": str(project), "tools": []}},
            },
        )
        assert created.status_code == 200, created.get_json()

    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "true")
    for selection in (prompt, "none", "full"):
        patched = client.patch(
            f"/api/v2/conversations/{cid}/config",
            json={"chat": {"prompt": selection}},
        )
        assert patched.status_code == 200, patched.get_json()
        log = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
        assert not any("Output format:" in m["content"] for m in log)
        assert [m["content"] for m in log if m["role"] == "user"] == [
            "Keep this question"
        ]


@pytest.mark.parametrize("restore_hint", [False, True])
@pytest.mark.parametrize(
    ("initial_prompt", "legacy"), [("full", False), ("full", True), ("none", False)]
)
def test_server_settings_none_removes_webui_hint(
    client: FlaskClient,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_hint: bool,
    initial_prompt: str,
    legacy: bool,
) -> None:
    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "true")
    cid = f"disable-prompt-{uuid4().hex}"
    created = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": initial_prompt,
            "config": {"chat": {"workspace": str(project), "tools": []}},
        },
    )
    assert created.status_code == 200, created.get_json()
    if legacy:
        from dataclasses import replace

        from gptme.logmanager import Log, LogManager

        # Earlier versions persisted the hint text without a provenance marker.
        with LogManager.load(cid, lock=True) as manager:
            messages = []
            for m in manager.log.messages:
                metadata = (m.metadata or {}).copy()
                metadata.pop("webui_html_hint", None)
                messages.append(replace(m, metadata=metadata))
            manager.log = Log(messages)
            manager.write()
    before = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert any("Output format:" in m["content"] for m in before) == (
        initial_prompt == "full"
    )
    response = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"prompt": "none"}}
    )
    assert response.status_code == 200, response.get_json()
    after = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert not any("Output format:" in m["content"] for m in after)
    assert not any(
        "You are designed to help users with programming tasks" in m["content"]
        for m in after
    )

    renamed = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"name": "Renamed"}}
    )
    assert renamed.status_code == 200, renamed.get_json()
    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", str(restore_hint).lower())
    restored = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"prompt": "full"}}
    )
    assert restored.status_code == 200, restored.get_json()
    final = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert any("Output format:" in m["content"] for m in final) == restore_hint
    assert (
        "You are designed to help users with programming tasks" in final[0]["content"]
    )
    # Temporarily disabling the hint does not lose its conversation provenance.
    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "true")
    reenabled = client.patch(f"/api/v2/conversations/{cid}/config", json={"chat": {}})
    assert reenabled.status_code == 200, reenabled.get_json()
    final = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    assert sum("Output format:" in m["content"] for m in final) == 1


@pytest.mark.parametrize("prompt", [None, "full", "short", "Custom prompt", "none", ""])
def test_server_create_request_model_preserves_prompt_omission(
    client: FlaskClient, project: Path, prompt: str | None
) -> None:
    from gptme.prompts import get_prompt
    from gptme.server.openapi_docs import ConversationCreateRequest

    config = {"chat": {"workspace": str(project), "tools": []}}
    request = (
        ConversationCreateRequest(config=config)
        if prompt is None
        else ConversationCreateRequest(config=config, prompt=prompt)
    )
    payload = request.model_dump(mode="json")
    if prompt is None:
        assert "prompt" not in payload
    else:
        assert payload["prompt"] == prompt
    with patch("gptme.server.api_v2.get_prompt", wraps=get_prompt) as build_prompt:
        cid = f"request-model-{uuid4().hex}"
        created = client.put(f"/api/v2/conversations/{cid}", json=payload)
    assert created.status_code == 200, created.get_json()
    assert build_prompt.call_args.kwargs["prompt"] == (
        "short" if prompt is None else prompt
    )


def test_server_create_request_schema_has_no_fixed_prompt_default() -> None:
    pytest.importorskip("flask", reason="install server extras (-E server)")
    from gptme.server.openapi_docs import ConversationCreateRequest

    schema = ConversationCreateRequest.model_json_schema()
    assert schema["properties"]["prompt"]["type"] == "string"
    assert "default" not in schema["properties"]["prompt"]
    assert "prompt" not in schema.get("required", [])


@pytest.mark.parametrize("prompt", [None, 42, True, {}])
def test_server_rejects_explicit_non_string_prompt(
    client: FlaskClient, prompt: object
) -> None:
    response = client.put(
        f"/api/v2/conversations/bad-prompt-{uuid4().hex}", json={"prompt": prompt}
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "'prompt' must be a string"


def test_tui_new_conversation_uses_project_prompt(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")
    from gptme.tui import main as tui_main
    from gptme.tui.app import GptmeApp

    monkeypatch.setattr(tui_main, "init", lambda *args, **kwargs: None)
    monkeypatch.setattr(GptmeApp, "run", lambda self: None)
    with patch.object(tui_main, "get_prompt", return_value=[]) as build_prompt:
        result = CliRunner().invoke(
            tui_main.main,
            ["--name", f"project-prompt-{uuid4().hex}", "--workspace", str(project)],
        )
    assert result.exit_code == 0, (result.output, result.exception)
    assert build_prompt.call_args.kwargs["prompt"] == "short"


def test_acp_new_session_uses_project_prompt(project: Path) -> None:
    pytest.importorskip("acp")
    from gptme.acp.agent import GptmeAgent

    agent = GptmeAgent()
    agent._tools = []
    with patch("gptme.acp.agent.get_prompt", return_value=[]) as build_prompt:
        result = asyncio.run(agent.new_session(cwd=str(project), mcp_servers=[]))
    try:
        assert build_prompt.call_args.kwargs["prompt"] == "short"
    finally:
        agent._cleanup_session(result.session_id)
