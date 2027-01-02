"""Conversation effort is persistent, context-local, and provider aware."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from gptme.config import ChatConfig, Config, get_config, set_config
from gptme.llm.llm_openai import extra_body
from gptme.llm.models import get_model


def test_conversation_effort_overrides_environment_without_leaking(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("GPTME_THINKING_EFFORT", "medium")
    both_ready = Barrier(2)

    def request(level):
        config = ChatConfig.from_dict({"chat": {"reasoning_effort": level}})
        config._logdir = tmp_path / level
        config.save()
        assert config._logdir is not None
        set_config(Config(chat=ChatConfig.from_logdir(config._logdir)))
        both_ready.wait(timeout=5)
        return extra_body("openai", get_model("openai/o3"))

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(request, ["low", "high"]))
    assert results == [{"reasoning_effort": "low"}, {"reasoning_effort": "high"}]
    assert get_config().get_env("THINKING_EFFORT") == "medium"


def test_default_effort_inherits(monkeypatch):
    monkeypatch.setenv("GPTME_THINKING_EFFORT", "high")
    set_config(Config(chat=ChatConfig()))
    assert extra_body("openai", get_model("openai/o3"))["reasoning_effort"] == "high"


@pytest.mark.parametrize("value", [True, 3, "bogus"])
def test_invalid_effort_rejected(value):
    with pytest.raises(ValueError, match="reasoning_effort"):
        ChatConfig.from_dict({"chat": {"reasoning_effort": value}})


@pytest.mark.parametrize(
    ("model", "levels"),
    [
        ("openai/o3", ["low", "medium", "high"]),
        ("openai/gpt-4o", []),
        ("moonshot/kimi-k3", ["low", "high", "max"]),
        ("moonshot/kimi-k3.1-pro", ["low", "high", "max"]),
        ("moonshot/kimi-k3.2-flash", ["low", "medium", "high", "xhigh", "max"]),
        ("openai-subscription/gpt-6.1-sol", ["low", "medium", "high", "xhigh"]),
        ("anthropic/claude-opus-4-5", ["low", "medium", "high"]),
        ("anthropic/claude-opus-4-6", ["low", "medium", "high", "max"]),
        ("anthropic/claude-sonnet-4-6", ["low", "medium", "high", "max"]),
        ("anthropic/claude-opus-5", ["low", "medium", "high", "xhigh", "max"]),
        ("anthropic/claude-sonnet-5", ["low", "medium", "high", "xhigh", "max"]),
        ("anthropic/claude-opus-5-5", ["low", "medium", "high", "xhigh", "max"]),
        ("anthropic/claude-sonnet-5-5", ["low", "medium", "high", "xhigh", "max"]),
        ("anthropic/claude-opus-5-6", ["low", "medium", "high", "xhigh", "max"]),
        ("anthropic/claude-sonnet-5-6", ["low", "medium", "high", "xhigh", "max"]),
        ("anthropic/claude-haiku-5-5", ["low", "medium", "high", "xhigh", "max"]),
    ],
)
def test_model_effort_capabilities(model, levels):
    from gptme.llm.models.effort import reasoning_effort_levels

    assert reasoning_effort_levels(get_model(model)) == levels


def test_subscription_effort_and_metadata_use_conversation_choice():
    from gptme.llm.llm_openai_subscription import _codex_model_and_effort

    set_config(Config(chat=ChatConfig(reasoning_effort="high")))
    assert _codex_model_and_effort("gpt-6.1-sol:low") == ("gpt-6.1-sol", "high")
    set_config(Config(chat=ChatConfig(reasoning_effort="")))
    assert _codex_model_and_effort("gpt-6.1-sol:low") == ("gpt-6.1-sol", "low")


@pytest.mark.usefixtures("no_step_startup_wait")
def test_step_persists_effort_and_default_and_rejects_model_switch(client):
    from unittest.mock import patch

    from gptme.server.session_models import SessionManager

    cid = "effort-api"
    response = client.put(f"/api/v2/conversations/{cid}", json={"prompt": "test"})
    assert response.status_code == 200
    sid = response.get_json()["session_id"]
    session = SessionManager.get_session(sid)
    assert session is not None
    captured = []

    def dispatch(**kwargs):
        from gptme.dirs import get_logs_dir

        cfg = Config.from_logdir(get_logs_dir() / cid)
        set_config(cfg)
        captured.append(extra_body("openai", get_model(kwargs["model"])))
        session.generating = False

    with patch("gptme.server.api_v2_sessions._start_step_thread", side_effect=dispatch):
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={
                "session_id": sid,
                "model": "openai/o3",
                "reasoning_effort": "low",
            },
        )
        assert response.status_code == 200, response.get_json()
        assert captured[-1] == {"reasoning_effort": "low"}
        assert (
            client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"][
                "reasoning_effort"
            ]
            == "low"
        )
        # Tool continuation/no new selection retains the saved conversation setting.
        response = client.post(
            f"/api/v2/conversations/{cid}/step", json={"session_id": sid}
        )
        assert response.status_code == 200
        assert captured[-1] == {"reasoning_effort": "low"}
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={
                "session_id": sid,
                "model": "openai/gpt-4o",
            },
        )
        # A model-only switch resets an inherited effort the new model cannot
        # represent instead of rejecting the step: third-party v2 clients do not
        # send the WebUI's explicit reset.
        assert response.status_code == 200, response.get_json()
        assert captured[-1] == {}
        assert (
            client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"][
                "reasoning_effort"
            ]
            == ""
        )
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={
                "session_id": sid,
                "model": "openai/gpt-4o",
                "reasoning_effort": "",
            },
        )
        assert response.status_code == 200
        assert captured[-1] == {}
        assert (
            client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"][
                "reasoning_effort"
            ]
            == ""
        )


@pytest.mark.usefixtures("no_step_startup_wait")
def test_null_step_effort_keeps_saved_choice(client):
    from unittest.mock import patch

    from gptme.server.session_models import SessionManager

    cid = "effort-null-step"
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "test",
            "config": {"chat": {"model": "openai/o3", "reasoning_effort": "high"}},
        },
    )
    assert response.status_code == 200
    sid = response.get_json()["session_id"]
    session = SessionManager.get_session(sid)
    assert session is not None
    with patch("gptme.server.api_v2_sessions._start_step_thread") as dispatch:
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "reasoning_effort": None},
        )
    assert response.status_code == 200, response.get_json()
    dispatch.assert_called_once()
    assert (
        client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"][
            "reasoning_effort"
        ]
        == "high"
    )
    session.generating = False


def test_patch_can_reset_effort_to_inherit(client):
    cid = "effort-patch"
    assert (
        client.put(
            f"/api/v2/conversations/{cid}",
            json={
                "prompt": "test",
                "config": {
                    "chat": {"model": "openai/o3", "reasoning_effort": "high"},
                },
            },
        ).status_code
        == 200
    )
    response = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"reasoning_effort": ""}}
    )
    assert response.status_code == 200, response.get_json()
    assert (
        client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"][
            "reasoning_effort"
        ]
        == ""
    )


@pytest.mark.parametrize("with_tool", [False, True])
def test_real_step_applies_effort_and_records_metadata(client, monkeypatch, with_tool):
    """Exercise the HTTP -> real worker -> provider request -> stored reply path."""
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock

    from gptme.llm import llm_openai
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager

    cid = "effort-real-step"
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "test",
            "config": {
                "chat": {
                    "model": "openai/o3",
                    "tools": ["shell"] if with_tool else [],
                    "stream": False,
                    "tool_format": "markdown",
                },
            },
        },
    )
    assert response.status_code == 200
    sid = response.get_json()["session_id"]
    assert (
        client.post(
            f"/api/v2/conversations/{cid}", json={"role": "user", "content": "hi"}
        ).status_code
        == 200
    )
    completion = SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content="```shell\ntouch effort-continuation\n```"
                    if with_tool
                    else "ok",
                    tool_calls=None,
                ),
            )
        ],
    )
    create = Mock(return_value=SimpleNamespace(parse=lambda: completion, headers={}))
    # Recovery bounds the client's time and turns its redirects and retries off.
    provider_client = Mock(timeout=60.0)
    provider_client.with_options.return_value = provider_client
    provider_client._client.follow_redirects = False
    provider_client.chat.completions.with_raw_response.create = create
    monkeypatch.setattr(
        llm_openai,
        "get_client",
        lambda provider: provider_client,
    )
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)
    monkeypatch.setattr("gptme.server.session_step._chat_complete", llm_openai.chat)
    monkeypatch.setattr(
        "gptme.server.session_step._try_auto_name_and_notify", lambda *a, **kw: None
    )
    response = client.post(
        f"/api/v2/conversations/{cid}/step",
        json={
            "session_id": sid,
            "reasoning_effort": "high",
            "stream": False,
        },
    )
    assert response.status_code == 200, response.get_json()
    deadline = time.monotonic() + 5
    session = SessionManager.get_session(sid)
    assert session is not None
    while session.generating and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not session.generating
    assert create.call_args.kwargs["extra_body"] == {"reasoning_effort": "high"}
    reply = next(
        m
        for m in LogManager.load(cid, lock=False).log.messages
        if m.role == "assistant"
    )
    assert reply.metadata is not None
    assert reply.metadata["reasoning_effort"] == "high"
    if with_tool:
        assert session.pending_tools
        tool_id = next(iter(session.pending_tools))
        completion.choices[0].message.content = "Tool finished."

        class ReplyStream:
            def __init__(self, messages, model, tools=None, **kwargs):
                self.text, self.metadata = llm_openai.chat(
                    messages, model, tools, **kwargs
                )

            def __iter__(self):
                yield self.text

        from gptme.message import Message

        monkeypatch.setattr("gptme.server.session_step._stream", ReplyStream)
        monkeypatch.setattr(
            "gptme.tools.ToolUse.execute",
            lambda *a, **kw: iter([Message("system", "Tool executed.")]),
        )
        response = client.post(
            f"/api/v2/conversations/{cid}/tool/confirm",
            json={
                "session_id": sid,
                "tool_id": tool_id,
                "action": "confirm",
            },
        )
        assert response.status_code == 200, response.get_json()
        deadline = time.monotonic() + 5
        while (
            create.call_count < 2 or session.generating or session._executing_tools
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not session.generating
        assert not session._executing_tools
        assert create.call_count == 2
        assert create.call_args.kwargs["extra_body"] == {"reasoning_effort": "high"}
        replies = [
            m
            for m in LogManager.load(cid, lock=False).log.messages
            if m.role == "assistant"
        ]
        assert len(replies) == 2
        assert all(
            m.metadata and m.metadata["reasoning_effort"] == "high" for m in replies
        )


def test_concurrent_api_workers_keep_effort_isolated(client, monkeypatch):
    """Two real server workers overlap at the provider boundary."""
    import time

    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager

    both_ready = Barrier(2)
    calls = {}

    def provider_request(messages, model, tools=None, **kwargs):
        both_ready.wait(timeout=5)
        level = extra_body("openai", get_model(model))["reasoning_effort"]
        calls[next(m.content for m in messages if m.role == "user")] = level
        return "ok", {"reasoning_effort": level}

    monkeypatch.setattr("gptme.server.session_step._chat_complete", provider_request)
    monkeypatch.setattr(
        "gptme.server.session_step._try_auto_name_and_notify", lambda *a, **kw: None
    )
    sessions = []
    for level in ("low", "high"):
        cid = f"effort-concurrent-{level}"
        response = client.put(
            f"/api/v2/conversations/{cid}",
            json={
                "prompt": "test",
                "config": {
                    "chat": {"model": "openai/o3", "tools": [], "stream": False},
                },
            },
        )
        assert response.status_code == 200
        sid = response.get_json()["session_id"]
        sessions.append((cid, sid, level))
        assert (
            client.post(
                f"/api/v2/conversations/{cid}", json={"role": "user", "content": level}
            ).status_code
            == 200
        )
    app = client.application

    def send_step(item):
        cid, sid, level = item
        with app.test_client() as worker_client:
            response = worker_client.post(
                f"/api/v2/conversations/{cid}/step",
                json={"session_id": sid, "reasoning_effort": level, "stream": False},
            )
            assert response.status_code == 200, response.get_json()

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(send_step, sessions))
    for cid, sid, level in sessions:
        session = SessionManager.get_session(sid)
        assert session is not None
        deadline = time.monotonic() + 6
        while session.generating and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not session.generating
        reply = next(
            m
            for m in LogManager.load(cid, lock=False).log.messages
            if m.role == "assistant"
        )
        assert reply.metadata and reply.metadata["reasoning_effort"] == level
    assert calls == {"low": "low", "high": "high"}


def test_invalid_branch_does_not_save_effort(client):
    cid = "effort-invalid-branch"
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "test",
            "config": {
                "chat": {"model": "openai/o3", "reasoning_effort": "low"},
            },
        },
    )
    assert response.status_code == 200
    sid = response.get_json()["session_id"]
    response = client.post(
        f"/api/v2/conversations/{cid}/step",
        json={
            "session_id": sid,
            "branch": "../bad",
            "reasoning_effort": "high",
        },
    )
    assert response.status_code == 400
    assert (
        client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"][
            "reasoning_effort"
        ]
        == "low"
    )


@pytest.mark.parametrize("inherited", ["high", "HIGH", " high "])
def test_subscription_default_inherits_environment(monkeypatch, inherited):
    from gptme.llm.llm_openai_subscription import _codex_model_and_effort

    monkeypatch.setenv("GPTME_THINKING_EFFORT", inherited)
    set_config(Config(chat=ChatConfig(reasoning_effort="")))
    assert _codex_model_and_effort("gpt-6.1-sol") == ("gpt-6.1-sol", "high")
    monkeypatch.delenv("GPTME_THINKING_EFFORT")
    set_config(Config(chat=ChatConfig(env={"THINKING_EFFORT": inherited})))
    assert _codex_model_and_effort("gpt-6.1-sol") == ("gpt-6.1-sol", "high")


def test_effort_is_documented_in_config_schema():
    pytest.importorskip("flask", reason="flask not installed; install -E server")
    from gptme.server.openapi_docs import ChatConfig as SchemaChatConfig

    assert "reasoning_effort" in SchemaChatConfig.model_json_schema()["properties"]


def test_unknown_provider_returns_structured_effort_validation_error(client):
    cid = "effort-unknown-provider"
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "test",
            "config": {
                "chat": {
                    "model": "unknown/foo",
                    "reasoning_effort": "high",
                }
            },
        },
    )
    assert response.status_code == 400
    assert response.get_json()["error"]

    response = client.put(f"/api/v2/conversations/{cid}", json={"prompt": "test"})
    assert response.status_code == 200
    sid = response.get_json()["session_id"]
    response = client.post(
        f"/api/v2/conversations/{cid}/step",
        json={
            "session_id": sid,
            "model": "unknown/foo",
            "reasoning_effort": "high",
        },
    )
    assert response.status_code == 400
    assert response.get_json()["error"]
    response = client.patch(
        f"/api/v2/conversations/{cid}/config",
        json={
            "chat": {"model": "unknown/foo", "reasoning_effort": "high"},
        },
    )
    assert response.status_code == 400
    assert response.get_json()["error"]


def test_step_without_any_model_does_not_persist_effort(client, monkeypatch):
    from unittest.mock import patch

    monkeypatch.delenv("GPTME_MODEL", raising=False)
    monkeypatch.delenv("MODEL", raising=False)
    cid = "effort-no-model"
    response = client.put(f"/api/v2/conversations/{cid}", json={"prompt": "test"})
    assert response.status_code == 200
    sid = response.get_json()["session_id"]
    with (
        patch("gptme.server.api_v2_sessions.get_default_model", return_value=None),
        patch(
            "gptme.server.api_v2_sessions.Config.from_workspace", return_value=Config()
        ),
    ):
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={
                "session_id": sid,
                "reasoning_effort": "high",
            },
        )
    assert response.status_code == 400
    assert (
        not client.get(f"/api/v2/conversations/{cid}/config")
        .get_json()["chat"]
        .get("reasoning_effort")
    )


@pytest.mark.parametrize("source", ["default", "workspace"])
def test_creation_validates_effort_against_inherited_model(
    client, monkeypatch, source, tmp_path
):
    from gptme.dirs import get_logs_dir

    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    monkeypatch.setattr(
        "gptme.server.api_v2.get_default_model",
        lambda: get_model("openai/o3") if source == "default" else None,
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.Config.from_workspace",
        lambda workspace: Config(chat=ChatConfig(env={"MODEL": "openai/o3"})),
    )
    cid = f"effort-create-inherited-{source}"
    chat: dict = {"reasoning_effort": "xhigh"}
    if source == "workspace":
        # A default "@log" workspace is fresh and has no project config, so
        # the workspace MODEL only applies to an explicit workspace.
        chat["workspace"] = str(tmp_path)
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "test",
            "config": {"chat": chat},
            "messages": [{"role": "user", "content": "Do not save this"}],
        },
    )
    assert response.status_code == 400, response.get_json()
    assert "not supported" in response.get_json()["error"]
    assert not (get_logs_dir() / cid).exists()


@pytest.mark.parametrize("source", ["default", "workspace"])
def test_patch_validates_effort_against_inherited_model(client, monkeypatch, source):
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    monkeypatch.setattr(
        "gptme.server.api_v2.get_default_model",
        lambda: get_model("openai/o3") if source == "default" else None,
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.Config.from_workspace",
        lambda workspace: Config(chat=ChatConfig(env={"MODEL": "openai/o3"})),
    )
    cid = f"effort-patch-inherited-{source}"
    assert (
        client.put(f"/api/v2/conversations/{cid}", json={"prompt": "test"}).status_code
        == 200
    )
    response = client.patch(
        f"/api/v2/conversations/{cid}/config",
        json={"chat": {"reasoning_effort": "xhigh"}},
    )
    assert response.status_code == 400, response.get_json()
    assert "not supported" in response.get_json()["error"]
    assert (
        not client.get(f"/api/v2/conversations/{cid}/config")
        .get_json()["chat"]
        .get("reasoning_effort")
    )


@pytest.mark.parametrize("operation", ["create", "patch"])
def test_no_effort_does_not_require_model_resolution(client, operation):
    from gptme.config.models import ProviderConfig

    cid = f"effort-custom-alias-{operation}"
    if operation == "patch":
        assert (
            client.put(
                f"/api/v2/conversations/{cid}", json={"prompt": "test"}
            ).status_code
            == 200
        )
    get_config().user.providers.append(
        ProviderConfig(name="effort-custom", base_url="http://localhost:1/v1")
    )
    if operation == "create":
        response = client.put(
            f"/api/v2/conversations/{cid}",
            json={"prompt": "test", "config": {"chat": {"model": "effort-custom"}}},
        )
    else:
        response = client.patch(
            f"/api/v2/conversations/{cid}/config",
            json={"chat": {"model": "effort-custom"}},
        )
    assert response.status_code == 200, response.get_json()
    assert (
        client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"]["model"]
        == "effort-custom"
    )


def _create_effort_conversation(client, cid: str, model: str, effort: str):
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "prompt": "test",
            "config": {"chat": {"model": model, "reasoning_effort": effort}},
        },
    )
    assert response.status_code == 200, response.get_json()
    return response.get_json()["session_id"]


def _saved_effort(client, cid: str) -> str:
    return client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"][
        "reasoning_effort"
    ]


@pytest.mark.usefixtures("no_step_startup_wait")
def test_model_only_switch_keeps_compatible_effort(client):
    from unittest.mock import patch

    from gptme.server.session_models import SessionManager

    cid = "effort-compatible-switch"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None
    captured = []

    def dispatch(**kwargs):
        from gptme.dirs import get_logs_dir

        cfg = Config.from_logdir(get_logs_dir() / cid)
        set_config(cfg)
        captured.append(extra_body("openai", get_model(kwargs["model"])))
        session.generating = False

    with patch("gptme.server.api_v2_sessions._start_step_thread", side_effect=dispatch):
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "model": "openai/o4-mini"},
        )
    assert response.status_code == 200, response.get_json()
    assert captured[-1] == {"reasoning_effort": "low"}
    assert _saved_effort(client, cid) == "low"


def test_model_switch_with_explicit_unsupported_effort_still_rejected(client):
    from gptme.server.session_models import SessionManager

    cid = "effort-explicit-reject"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None
    response = client.post(
        f"/api/v2/conversations/{cid}/step",
        json={"session_id": sid, "model": "openai/gpt-4o", "reasoning_effort": "high"},
    )
    assert response.status_code == 400
    assert "not supported" in response.get_json()["error"]
    assert not session.generating
    # A rejected step must not touch the saved config.
    assert _saved_effort(client, cid) == "low"


@pytest.mark.usefixtures("no_step_startup_wait")
def test_model_only_switch_event_reports_model_and_effort_reset(client):
    from unittest.mock import patch

    from gptme.server.api_v2_sessions import SessionManager

    cid = "effort-reset-event"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None
    events = []
    real_add_event = SessionManager.add_event

    def capture(conversation_id, event):
        events.append(event)
        return real_add_event(conversation_id, event)

    def dispatch(**kwargs):
        session.generating = False

    with (
        patch.object(SessionManager, "add_event", side_effect=capture),
        patch("gptme.server.api_v2_sessions._start_step_thread", side_effect=dispatch),
    ):
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "model": "openai/gpt-4o"},
        )
    assert response.status_code == 200, response.get_json()
    [event] = [e for e in events if e["type"] == "config_changed"]
    assert event["changed_fields"] == ["model", "reasoning_effort"]
    assert event["config"]["chat"]["model"] == "openai/gpt-4o"
    assert event["config"]["chat"]["reasoning_effort"] == ""


def test_model_only_switch_to_unresolvable_model_still_rejected(client):
    from unittest.mock import patch

    from gptme.server.session_models import SessionManager

    cid = "effort-unresolvable-model"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None

    def unresolvable(model):
        raise ValueError("Custom provider 'broken' has no default_model configured")

    with patch("gptme.server.api_v2_sessions.get_model", side_effect=unresolvable):
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "model": "broken"},
        )
    assert response.status_code == 400
    assert "no default_model" in response.get_json()["error"]
    assert not session.generating
    # A model that cannot be resolved must not be saved, and its failure must not
    # be mistaken for an unrepresentable effort.
    saved = client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"]
    assert saved["model"] == "openai/o3"
    assert saved["reasoning_effort"] == "low"


@pytest.mark.usefixtures("no_step_startup_wait")
def test_acp_model_only_switch_keeps_saved_effort(client):
    from unittest.mock import MagicMock, patch

    from gptme.server.session_models import SessionManager

    cid = "effort-acp-switch"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None
    session.use_acp = True
    # Routing to ACP depends on acp_runtime, not on use_acp alone.
    session.acp_runtime = MagicMock()

    def dispatch(**kwargs):
        session.generating = False

    with patch(
        "gptme.server.api_v2_sessions._start_acp_step_thread", side_effect=dispatch
    ) as acp_dispatch:
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "model": "openai/o4-mini"},
        )
    assert response.status_code == 200, response.get_json()
    acp_dispatch.assert_called_once()
    # ACP cannot carry an effort, but that is a transport limit: the
    # conversation-wide setting stays saved for non-ACP clients.
    assert _saved_effort(client, cid) == "low"
    saved = client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"]
    assert saved["model"] == "openai/o4-mini"


@pytest.mark.usefixtures("no_step_startup_wait")
def test_acp_step_with_inherited_effort_succeeds(client):
    """A later ACP step must not 400 on the effort a previous step left saved."""
    from unittest.mock import MagicMock, patch

    from gptme.server.session_models import SessionManager

    cid = "effort-acp-inherited"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None
    session.use_acp = True
    session.acp_runtime = MagicMock()

    def dispatch(**kwargs):
        session.generating = False

    with patch(
        "gptme.server.api_v2_sessions._start_acp_step_thread", side_effect=dispatch
    ) as acp_dispatch:
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid},
        )
    assert response.status_code == 200, response.get_json()
    acp_dispatch.assert_called_once()
    assert _saved_effort(client, cid) == "low"


@pytest.mark.usefixtures("no_step_startup_wait")
def test_acp_model_only_switch_clears_unrepresentable_effort(client):
    """A switch to a model that cannot carry the effort must not save the pair."""
    from unittest.mock import MagicMock, patch

    from gptme.server.session_models import SessionManager

    cid = "effort-acp-unrepresentable"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None
    session.use_acp = True
    session.acp_runtime = MagicMock()

    def dispatch(**kwargs):
        session.generating = False

    with patch(
        "gptme.server.api_v2_sessions._start_acp_step_thread", side_effect=dispatch
    ):
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "model": "openai/gpt-4o"},
        )
    assert response.status_code == 200, response.get_json()
    # gpt-4o has no reasoning effort, so the inherited one is cleared rather
    # than saved next to a model that cannot represent it.
    assert _saved_effort(client, cid) == ""
    saved = client.get(f"/api/v2/conversations/{cid}/config").get_json()["chat"]
    assert saved["model"] == "openai/gpt-4o"


@pytest.mark.usefixtures("no_step_startup_wait")
def test_acp_step_without_model_keeps_effort_on_server_default(client, monkeypatch):
    """An ACP step must not clear the saved effort based on the server default.

    ACP does not receive the conversation's reasoning effort, so an inherited
    effort the server-default model cannot represent is not a reason to clear
    the conversation-wide setting. The saved effort stays available for
    non-ACP steps on the same conversation.
    """
    from unittest.mock import MagicMock, patch

    from gptme.server.session_models import SessionManager

    cid = "effort-acp-no-model"
    # No model and no default: the effort is saved without a capability check.
    # Drop any ambient MODEL first: the no-API-key CI run exports
    # MODEL=local/test, which would resolve as the effective model and reject
    # the effort in the PUT before this test reaches the ACP step.
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    with patch("gptme.server.api_v2.get_default_model", return_value=None):
        response = client.put(
            f"/api/v2/conversations/{cid}",
            json={
                "prompt": "test",
                "config": {"chat": {"reasoning_effort": "high"}},
            },
        )
    assert response.status_code == 200, response.get_json()
    sid = response.get_json()["session_id"]
    session = SessionManager.get_session(sid)
    assert session is not None
    session.use_acp = True
    session.acp_runtime = MagicMock()

    def dispatch(**kwargs):
        session.generating = False

    with (
        patch("gptme.server.api_v2_sessions.get_default_model") as default,
        patch(
            "gptme.server.api_v2_sessions._start_acp_step_thread",
            side_effect=dispatch,
        ),
    ):
        default.return_value.full = "openai/gpt-4o"
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid},
        )
    assert response.status_code == 200, response.get_json()
    # gpt-4o cannot carry "high", but ACP does not consume the effort, so the
    # conversation-wide setting is left untouched.
    assert _saved_effort(client, cid) == "high"


def test_acp_explicit_effort_still_rejected(client):
    from gptme.server.session_models import SessionManager

    cid = "effort-acp-explicit"
    sid = _create_effort_conversation(client, cid, "openai/o3", "low")
    session = SessionManager.get_session(sid)
    assert session is not None
    session.use_acp = True
    response = client.post(
        f"/api/v2/conversations/{cid}/step",
        json={"session_id": sid, "model": "openai/o4-mini", "reasoning_effort": "high"},
    )
    assert response.status_code == 400
    assert "ACP" in response.get_json()["error"]
    assert not session.generating
