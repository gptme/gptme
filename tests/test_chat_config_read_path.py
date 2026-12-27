"""Read-path tolerance: legacy/bad *saved* state must degrade (warn + default), not 500/crash.

from_dict is strict on purpose (API boundary, gptme#6222 family). Loading a saved
conversation goes through ChatConfig.from_logdir and must not inherit that strictness.
"""

import json

import pytest

from gptme.config import ChatConfig

ROW = {"role": "user", "content": "hello", "timestamp": "2026-01-01T00:00:00"}


def _mkconv(logs, cid, config_bytes):
    d = logs / cid
    d.mkdir(parents=True)
    (d / "conversation.jsonl").write_text(json.dumps(ROW) + "\n")
    (d / "config.toml").write_bytes(config_bytes)
    return d


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    (tmp_path / "logs").mkdir()
    return tmp_path / "logs"


BAD_SAVED_VALUES = [
    'temperature = "0.7"',
    'top_p = "x"',
    "temperature = true",
    'max_tokens = "1000"',
    "max_tokens = 1.5",
    "max_tokens = -1",
    "max_tokens = 0",
    'reasoning_effort = "ultra"',
    'context_budget = "lots"',
    "system_prompt = 5",
    "agent_profile = 5",
    "workspace = 5",
    "agent = 5",
    'workspace = "~nouser/x"',
    'workspace = "a\\u0000b"',
]


@pytest.mark.parametrize("bad", BAD_SAVED_VALUES)
def test_from_logdir_drops_only_the_bad_value(logs, bad):
    d = _mkconv(logs, "c", f'[chat]\nmodel = "openai/gpt-4o"\n{bad}\n'.encode())
    cfg = ChatConfig.from_logdir(d, create_workspace=False)  # must not raise
    assert cfg.model == "openai/gpt-4o"  # valid sibling value survives
    assert cfg._logdir == d  # still saveable: not treated as unreadable
    assert cfg._degraded  # the bad value was dropped, not silently loaded


@pytest.mark.parametrize(
    "bad",
    [
        "temperature = 3.0",
        "temperature = -1",
        "temperature = nan",
        "temperature = 1" + "0" * 400,
        "top_p = 1.5",
        "top_p = -inf",
    ],
)
def test_out_of_range_sampling_value_can_be_repaired(client, logs, bad):
    """Older versions saved these; the settings must be able to replace them."""
    key = bad.split()[0]
    d = _mkconv(logs, "c", f'[chat]\nmodel = "openai/gpt-4o"\n{bad}\n'.encode())
    url = "/api/v2/conversations/c/config"
    config = client.get(url).json
    assert config.get("degraded", False) is False
    assert config["chat"].get(key) is None

    # Changing something else keeps the saved line.
    assert client.patch(url, json={"chat": {"name": "x"}}).status_code == 200
    assert bad in (d / "config.toml").read_text()

    assert client.patch(url, json={"chat": {key: 0.5}}).status_code == 200
    assert bad not in (d / "config.toml").read_text()
    assert getattr(ChatConfig.from_logdir(d), key) == 0.5


@pytest.mark.parametrize(
    "toml",
    [
        b'env = "x"\n',
        b"env = [1]\n",
        b"mcp = 5\n",
        b"[mcp]\nservers = 5\n",
        b"[mcp]\nservers = [5]\n",
        b"chat = 5\n",
        b'chat = "x"\n',
        b"a = " + b"[" * 500 + b"]" * 500 + b"\n",  # tomllib RecursionError
        b"[chat]\nmax_tokens = " + b"9" * 5000 + b"\n",  # int-digits ValueError
    ],
    ids=lambda b: b[:20].decode(),
)
def test_from_logdir_never_raises(logs, toml):
    d = _mkconv(logs, "c", toml)
    ChatConfig.from_logdir(d, create_workspace=False)


def test_from_dict_stays_strict():
    with pytest.raises(ValueError, match="temperature"):
        ChatConfig.from_dict({"chat": {"temperature": "hot"}})


@pytest.mark.parametrize(
    ("chat", "field"),
    [
        ({"temperature": True}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"top_p": float("inf")}, "top_p"),
        ({"top_p": False}, "top_p"),
        ({"temperature": 10**400}, "temperature"),
        ({"max_tokens": -1}, "max_tokens"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"allow_hosts": 5}, "allow_hosts"),
        ({"allow_hosts": "example.com"}, "allow_hosts"),
        ({"allow_hosts": ["ok.example", 1]}, "allow_hosts"),
    ],
)
def test_from_dict_rejects_bad_numeric_and_list_values(chat, field):
    with pytest.raises(ValueError, match=f"chat.{field}"):
        ChatConfig.from_dict({"chat": chat})


def test_from_dict_accepts_valid_max_tokens_and_allow_hosts():
    cfg = ChatConfig.from_dict(
        {"chat": {"max_tokens": 1, "allow_hosts": ["*.example.com"]}}
    )
    assert cfg.max_tokens == 1
    assert cfg.allow_hosts == ["*.example.com"]
    # An empty allowlist is a deliberate block-all, not "unset".
    assert ChatConfig.from_dict({"chat": {"allow_hosts": []}}).allow_hosts == []


@pytest.mark.parametrize(
    "bad",
    ['allow_hosts = "example.com"', "allow_hosts = 5", "allow_hosts = [1]"],
)
def test_from_logdir_invalid_allow_hosts_blocks_all_hosts(logs, bad):
    # Dropping the value would leave None, which means "unrestricted".
    from gptme.tools import _url_safety

    d = _mkconv(logs, "c", f'[chat]\nmodel = "openai/gpt-4o"\n{bad}\n'.encode())
    cfg = ChatConfig.from_logdir(d, create_workspace=False)
    assert cfg.allow_hosts == []
    assert not cfg._degraded
    _url_safety.set_session_allow_hosts(cfg.allow_hosts)
    try:
        with pytest.raises(ValueError, match="allowed-hosts"):
            _url_safety._validate_url_scheme("https://example.com/")
    finally:
        _url_safety.set_session_allow_hosts(None)


def test_invalid_allow_hosts_survives_resave(logs):
    d = _mkconv(
        logs, "c", b'[chat]\nmodel = "openai/gpt-4o"\nallow_hosts = "example.com"\n'
    )
    cfg = ChatConfig.from_logdir(d, create_workspace=False)
    cfg.name = "renamed"
    cfg.save()
    text = (d / "config.toml").read_text()
    assert 'allow_hosts = "example.com"' in text
    assert 'name = "renamed"' in text


flask = pytest.importorskip("flask")


@pytest.fixture
def client(logs, monkeypatch):
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    from gptme.server.app import create_app

    app = create_app()
    app.testing = False
    return app.test_client()


@pytest.mark.parametrize(
    "toml",
    [
        b'[chat]\ntemperature = "0.7"\n',  # legacy/bad type -> was 500
        b'[chat]\nreasoning_effort = "ultra"\n',
        b'env = "x"\n',
        b"[chat\nname=1\n",  # TOML syntax error -> was 500 (save() with no logdir)
        b'[chat]\nname = "abc',  # truncated
        b'[chat]\nworkspace = "' + b"a" * 5000 + b'"\n',  # ENAMETOOLONG on load
    ],
    ids=lambda b: b[:24].decode(),
)
def test_get_conversation_survives_bad_saved_config(client, logs, toml):
    _mkconv(logs, "c", toml)
    for url in (
        "/api/v2/conversations/c",
        "/api/v2/conversations/c/config",
        "/api/v2/conversations",
    ):
        r = client.get(url)
        assert r.status_code == 200, (url, r.status_code)


def test_unreadable_config_is_not_overwritten_by_get(client, logs):
    raw = b"[chat\nname=1\n"
    d = _mkconv(logs, "c", raw)
    client.get("/api/v2/conversations/c")
    assert (d / "config.toml").read_bytes() == raw


@pytest.mark.parametrize(
    "toml",
    [
        b'[chat]\nmodel = "openai/gpt-4o"\ntemperature = "0.7"\n',
        # host-dependent failure: the path may resolve on the machine that wrote it
        b'[chat]\nmodel = "openai/gpt-4o"\nworkspace = "~nouser/x"\n',
        # a value only a newer gptme accepts
        b'[chat]\nmodel = "openai/gpt-4o"\nreasoning_effort = "ultra"\n',
    ],
    ids=["legacy-type", "unresolvable-workspace", "newer-enum"],
)
def test_get_does_not_persist_dropped_values(client, logs, toml):
    d = _mkconv(logs, "c", toml)
    assert client.get("/api/v2/conversations/c").status_code == 200
    assert (d / "config.toml").read_bytes() == toml
    assert not (d / "workspace").is_symlink()


def test_get_still_materializes_a_missing_config(client, logs):
    d = logs / "c"
    d.mkdir()
    (d / "conversation.jsonl").write_text(json.dumps(ROW) + "\n")
    assert client.get("/api/v2/conversations/c").status_code == 200
    assert (d / "config.toml").exists()


def test_get_migrates_inherited_mcp_secrets(client, logs, tmp_path, monkeypatch):
    user_config = tmp_path / "user.toml"
    user_config.write_text(
        '[[mcp.servers]]\nname = "demo"\ncommand = "demo"\n'
        '[mcp.servers.env]\nAPI_KEY = "current-secret"\n'
    )
    monkeypatch.setattr("gptme.config.user.config_path", str(user_config))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    d = _mkconv(
        logs,
        "c",
        b'[[mcp.servers]]\nname = "demo"\ncommand = "demo"\n'
        b'[mcp.servers.env]\nAPI_KEY = "old-snapshot"\n',
    )
    assert client.get("/api/v2/conversations/c").status_code == 200
    assert "old-snapshot" not in (d / "config.toml").read_text()


@pytest.mark.parametrize("writer", ["patch", "resume"])
def test_degraded_config_cannot_persist_fallback_workspace(client, logs, writer):
    raw = b'[chat]\nworkspace = "~nouser/x"\n'
    d = _mkconv(logs, "c", raw)
    if writer == "patch":
        response = client.patch(
            "/api/v2/conversations/c/config", json={"chat": {"name": "renamed"}}
        )
        assert response.status_code == 400
        assert "degraded" in response.json["error"]
    else:
        config = ChatConfig.load_or_create(d, ChatConfig())
        with pytest.raises(ValueError, match="degraded"):
            config.save()
    assert (d / "config.toml").read_bytes() == raw
    assert not (d / "workspace").exists()


@pytest.mark.parametrize(
    "raw",
    [
        b'[chat]\nmodel = "openai/gpt-4o"\nworkspace = "~nouser/x"\n',
        b'[chat]\nmodel = "openai/gpt-4o"\ntemperature = "0.7"\n',
        b'[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n',
        b"[chat\nname=1\n",
    ],
    ids=[
        "invalid-workspace",
        "invalid-temperature",
        "nonpositive-max-tokens",
        "unreadable-toml",
    ],
)
@pytest.mark.parametrize(
    "settings",
    [{}, {"model": "openai/gpt-4o-mini"}, {"reasoning_effort": ""}, {"use_acp": True}],
    ids=["plain-step", "model-change", "effort-change", "acp-step"],
)
def test_recovery_config_step_refused_before_generation(client, logs, raw, settings):
    """All step variants must refuse recovery defaults, not just config writes."""
    from unittest.mock import patch

    r = client.put("/api/v2/conversations/c", json={"prompt": "test"})
    assert r.status_code == 200, r.get_json()
    session_id = r.get_json()["session_id"]
    d = logs / "c"
    (d / "config.toml").write_bytes(raw)
    before = set(d.iterdir())
    with (
        patch("gptme.server.api_v2_sessions._start_step_thread") as start,
        patch("gptme.server.api_v2_sessions._start_acp_step_thread") as start_acp,
    ):
        response = client.post(
            "/api/v2/conversations/c/step",
            json={"session_id": session_id, **settings},
        )
    assert response.status_code == 400, response.get_json()
    assert "repair config.toml" in response.get_json()["error"]
    start.assert_not_called()
    start_acp.assert_not_called()
    assert (d / "config.toml").read_bytes() == raw
    assert set(d.iterdir()) == before


def test_get_tolerates_save_oserror(client, logs, monkeypatch):
    d = logs / "c"
    d.mkdir()
    (d / "conversation.jsonl").write_text(json.dumps(ROW) + "\n")
    calls = []

    def fail_save(self):
        calls.append(self._logdir)
        raise OSError("synthetic disk full")

    monkeypatch.setattr(ChatConfig, "save", fail_save)
    assert client.get("/api/v2/conversations/c").status_code == 200
    assert calls == [d]
    assert not (d / "config.toml").exists()


def test_get_serves_read_when_workspace_change_is_rejected(client, logs, tmp_path):
    """A hand-edited workspace that would displace a used ``@log`` dir.

    The value passes from_dict, so the config is not degraded and GET re-saves
    it; save() then rejects the transition with ValueError.
    """
    other = tmp_path / "project"
    other.mkdir()
    raw = f'[chat]\nworkspace = "{other.as_posix()}"\n'.encode()
    d = _mkconv(logs, "c", raw)
    (d / "workspace").mkdir()
    (d / "workspace" / "notes.txt").write_text("keep me")

    r = client.get("/api/v2/conversations/c")

    assert r.status_code == 200, r.get_json()
    assert (d / "config.toml").read_bytes() == raw
    assert not (d / "workspace").is_symlink()
    assert (d / "workspace" / "notes.txt").read_text() == "keep me"


def test_workspace_creation_oserror_does_not_degrade_valid_config(logs, monkeypatch):
    """A workspace dir we cannot create is environmental, not a bad saved value.

    `workspace = "@log"` makes from_dict create `logdir/workspace`. When that
    mkdir raises (permissions, ENOSPC), the config is still perfectly valid, so
    it must not come back degraded: a degraded config makes PATCH /config return
    400 and resume fail with "repair config.toml".
    """
    raw = b'[chat]\nmodel = "openai/gpt-4o"\nworkspace = "@log"\n'
    d = _mkconv(logs, "c", raw)

    def fail_workspace(workspace):
        raise PermissionError("synthetic: log dir owned by another user")

    monkeypatch.setattr("gptme.config.chat.ensure_workspace_dir", fail_workspace)
    cfg = ChatConfig.from_logdir(d, create_workspace=True)
    assert cfg._degraded is False
    assert cfg.model == "openai/gpt-4o"
    assert cfg._logdir == d


def test_environmental_error_does_not_degrade_when_nothing_dropped(logs, monkeypatch):
    """Only a dropped saved value marks the config degraded.

    A transient OSError from the strict path (create_workspace=True) with no
    invalid values in config.toml must leave the config saveable.
    """
    raw = b'[chat]\nmodel = "openai/gpt-4o"\n'
    d = _mkconv(logs, "c", raw)
    real = ChatConfig.from_dict

    def flaky(cls, config_data, *, create_workspace=True, **kwargs):
        if create_workspace:
            raise OSError(28, "synthetic: no space left on device")
        return real(config_data, create_workspace=create_workspace, **kwargs)

    monkeypatch.setattr(ChatConfig, "from_dict", classmethod(flaky))
    cfg = ChatConfig.from_logdir(d, create_workspace=True)
    assert cfg._degraded is False
    assert cfg.model == "openai/gpt-4o"


@pytest.mark.parametrize("raw", [b'[chat]\ntemperature = "0.7"\n', b"[chat\n"])
def test_recovery_config_response_exposes_read_only_state(client, logs, raw):
    d = _mkconv(logs, "c", raw)
    response = client.get("/api/v2/conversations/c/config")
    assert response.status_code == 200
    assert response.json["degraded"] is True
    assert "repair config.toml" in response.json["degraded_reason"]
    # A 200 body must not carry the ErrorResponse ``error`` key.
    assert "error" not in response.json
    # Even explicitly replacing a dropped field must not silently save other defaults.
    response = client.patch(
        "/api/v2/conversations/c/config", json={"chat": {"temperature": 0.5}}
    )
    assert response.status_code == 400
    assert "repair config.toml" in response.json["error"]
    assert (d / "config.toml").read_bytes() == raw
    assert not (d / "workspace").exists()


@pytest.mark.parametrize("raw", [b'[chat]\ntemperature = "0.7"\n', b"[chat\n"])
def test_fork_recovery_config_rejected_before_destination_writes(client, logs, raw):
    d = _mkconv(logs, "c", raw)
    before = set(logs.iterdir())
    response = client.post("/api/v2/conversations/c/fork?after_message=0")
    assert response.status_code == 409
    assert "repair config.toml" in response.json["error"]
    assert set(logs.iterdir()) == before
    assert (d / "config.toml").read_bytes() == raw
    assert not (d / "workspace").exists()


def test_readable_config_response_not_degraded(client, logs):
    _mkconv(logs, "c", b"[chat]\ntemperature = 0.7\n")
    response = client.get("/api/v2/conversations/c/config")
    assert response.status_code == 200
    assert response.json.get("degraded", False) is False
    assert "error" not in response.json


def test_fork_initializes_missing_log_workspace(client, logs):
    """The real fork caller resolves @log before saving its workspace link."""
    d = _mkconv(logs, "c", b'[chat]\nworkspace = "@log"\n')
    assert not (d / "workspace").exists()
    response = client.post("/api/v2/conversations/c/fork?after_message=0")
    assert response.status_code == 200, response.get_json()
    fork = logs / response.get_json()["conversation_id"]
    assert (d / "workspace").is_dir()
    assert (fork / "workspace").is_dir()
    assert (fork / "workspace").resolve() == (d / "workspace").resolve()


@pytest.mark.parametrize(
    "raw", [b'[chat]\nworkspace = "~nouser/x"\n', b"[chat\nname=1\n"]
)
@pytest.mark.parametrize("action", ["rerun", "confirm", "edit", "auto", "skip"])
def test_recovery_config_tool_paths_refuse_before_side_effects(
    client, logs, raw, action
):
    from unittest.mock import patch

    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    response = client.put("/api/v2/conversations/c", json={"prompt": "test"})
    assert response.status_code == 200
    session_id = response.json["session_id"]
    response = client.post(
        "/api/v2/conversations/c",
        json={"role": "assistant", "content": "```shell\necho recovery-probe\n```"},
    )
    assert response.status_code == 200
    session = SessionManager.get_session(session_id)
    assert session is not None
    tool = ToolExecution(tool_id="pending", tooluse=ToolUse("shell", [], "echo probe"))
    session.pending_tools[tool.tool_id] = tool
    raw_path = logs / "c" / "config.toml"
    raw_path.write_bytes(raw)
    log_path = logs / "c" / "conversation.jsonl"
    log_before = log_path.read_bytes()
    seq = session.step_seq
    with (
        patch("gptme.server.api_v2_sessions.start_tool_execution") as execute,
        patch("gptme.server.api_v2_sessions._start_step_thread") as generate,
        patch("gptme.server.api_v2_sessions.resolve_hook_confirmation") as resolve,
        patch("gptme.tools.init_tools") as init,
    ):
        response = client.post(
            "/api/v2/conversations/c/"
            + ("rerun" if action == "rerun" else "tool/confirm"),
            json={
                "session_id": session_id,
                "tool_id": tool.tool_id,
                "action": action,
                "content": "echo edited",
            },
        )
    assert response.status_code == 400, response.json
    assert "repair config.toml" in response.json["error"]
    execute.assert_not_called()
    generate.assert_not_called()
    resolve.assert_not_called()
    init.assert_not_called()
    assert session.pending_tools == {tool.tool_id: tool}
    assert not session.handled_tools
    assert session.step_seq == seq
    assert raw_path.read_bytes() == raw
    assert log_path.read_bytes() == log_before


# A chat that saved `[mcp] enabled=false` next to a malformed server drops [mcp];
# a non-table [chat] drops tools and allow_hosts. Those defaults are wider than
# what the user saved, so no path may start a step on them.
_DEGRADED_STEP_CONFIGS = [
    b"[mcp]\nenabled = false\nservers = [5]\n",
    b'chat = "not-a-table"\n',
]


@pytest.mark.parametrize("raw", _DEGRADED_STEP_CONFIGS)
def test_step_refuses_degraded_config_on_wake_and_a2a_paths(logs, monkeypatch, raw):
    """Wake and A2A reach step() through _start_step_thread, not the HTTP handlers."""
    from unittest.mock import patch

    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    d = _mkconv(logs, "c", raw)
    assert ChatConfig.load_or_create(d, ChatConfig())._degraded
    session = SessionManager.create_session("c")
    session.generating = True
    seq = session.step_seq

    with patch.object(session_step, "prepare_execution_environment") as prepare:
        session_step.step("c", session, "openai/gpt-4o", logs, step_seq=seq)

    prepare.assert_not_called()  # no tools/MCP were brought up from defaults
    assert session.generating is False
    assert "degraded" in (session.last_error or "")
    events = session.get_events_since(0)
    assert all(e.get("type") != "generation_started" for e in events)
    assert any(e.get("type") == "error" for e in events)
    assert (d / "config.toml").read_bytes() == raw


@pytest.mark.parametrize("raw", _DEGRADED_STEP_CONFIGS)
def test_superseded_step_publishes_no_degraded_refusal(logs, raw):
    """An interrupt bumps step_seq; the old worker must not fail the new turn."""
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    d = _mkconv(logs, "c", raw)
    session = SessionManager.create_session("c")
    stale_seq = session.step_seq
    session.step_seq += 1  # interrupt + replacement /step took ownership
    session.generating = True  # the replacement turn
    before = len(session.get_events_since(0))
    log_before = (
        (d / "conversation.jsonl").read_bytes()
        if (d / "conversation.jsonl").exists()
        else b""
    )

    session_step.step("c", session, "openai/gpt-4o", logs, step_seq=stale_seq)

    assert session.last_error is None
    assert session.generating is True
    assert len(session.get_events_since(0)) == before
    log_path = d / "conversation.jsonl"
    assert (log_path.read_bytes() if log_path.exists() else b"") == log_before


@pytest.mark.parametrize("raw", _DEGRADED_STEP_CONFIGS)
def test_cli_fork_refuses_degraded_source_config(logs, raw):
    """A degraded read would copy wider recovery tools/hosts into the fork."""
    from click.testing import CliRunner

    from gptme.cli.cmd_chats import chats

    _mkconv(logs, "c", raw)
    result = CliRunner().invoke(
        chats, ["fork", "c", "--at-turn", "1", "--name", "c-fork"]
    )

    assert result.exit_code != 0
    assert "unreadable source config.toml" in result.output
    assert not (logs / "c-fork" / "config.toml").exists()


def test_degraded_step_helper_does_not_steal_the_step_trace_decorator():
    """The guard helper once sat between @trace_function and step(), untracing step."""
    from gptme.server import session_step

    assert hasattr(session_step.step, "__wrapped__")
    assert not hasattr(session_step._refuse_degraded_step, "__wrapped__")


@pytest.mark.parametrize(
    "bad",
    [
        'watch_autowake = "false"',
        'watch_autowake = "yes"',
        "watch_autowake = 0",
        "watch_autowake = []",
    ],
)
def test_from_logdir_invalid_watch_autowake_disables_autowake(logs, bad):
    """Dropping an invalid watch_autowake would leave None, which is default-on."""
    d = _mkconv(logs, "c", f'[chat]\nmodel = "openai/gpt-4o"\n{bad}\n'.encode())
    cfg = ChatConfig.from_logdir(d, create_workspace=False)
    assert cfg.watch_autowake is False
    assert not cfg._degraded


def test_invalid_watch_autowake_survives_resave_until_replaced(logs):
    d = _mkconv(
        logs,
        "c",
        b'[chat]\nmodel = "openai/gpt-4o"\nwatch_autowake = "false"\n',
    )
    cfg = ChatConfig.from_logdir(d, create_workspace=False)
    cfg.name = "renamed"
    cfg.save()
    text = (d / "config.toml").read_text(encoding="utf-8")
    assert 'watch_autowake = "false"' in text
    assert 'name = "renamed"' in text

    cfg.watch_autowake = True
    cfg.save()
    text2 = (d / "config.toml").read_text(encoding="utf-8")
    assert "watch_autowake = true" in text2
    assert 'watch_autowake = "false"' not in text2


@pytest.mark.parametrize("raw", _DEGRADED_STEP_CONFIGS)
def test_acp_step_refuses_degraded_config(logs, raw):
    """_acp_step must refuse degraded configs just like in-process step()."""
    import asyncio
    from unittest.mock import MagicMock, patch

    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    d = _mkconv(logs, "c", raw)
    assert ChatConfig.load_or_create(d, ChatConfig())._degraded
    session = SessionManager.create_session("c")
    session.acp_runtime = MagicMock()
    session.generating = True
    seq = session.step_seq

    with patch.object(session_step, "prepare_execution_environment") as prepare:
        asyncio.run(session_step._acp_step("c", session, logs, step_seq=seq))

    prepare.assert_not_called()
    assert session.generating is False
    assert "degraded" in (session.last_error or "")
    events = session.get_events_since(0)
    assert all(e.get("type") != "generation_started" for e in events)
    assert any(e.get("type") == "error" for e in events)
    assert (d / "config.toml").read_bytes() == raw
