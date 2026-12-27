"""The Functions palette reports worker state, never a request thread's registry."""

import uuid
from collections.abc import Generator
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("flask")

from gptme.message import Message
from gptme.server.session_models import ConversationSession, SessionManager
from gptme.tools import ToolSpec, set_tools
from gptme.tools.native_names import native_tool_name


def execute(code=None, args=None, kwargs=None) -> Generator[Message, None, None]:
    yield Message("system", "ok")


@pytest.fixture(autouse=True)
def _no_ambient_tool_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both spellings set the default tools; the developer's own must not leak in."""
    monkeypatch.delenv("TOOL_ALLOWLIST", raising=False)
    monkeypatch.delenv("GPTME_TOOL_ALLOWLIST", raising=False)


@pytest.fixture
def palette_logdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from gptme.server import tool_palette

    monkeypatch.setattr(tool_palette, "get_logs_dir", lambda: tmp_path)
    logdir = tmp_path / "palette-chat"
    logdir.mkdir()
    (logdir / "config.toml").write_text('[chat]\ntools = ["shell"]\n')
    return logdir


@pytest.mark.parametrize("provider", ["openai", "anthropic", "responses"])
def test_snapshot_matches_native_schema_names(monkeypatch, provider):
    from gptme.llm.llm_anthropic import _spec2tool as anthropic_schema
    from gptme.llm.llm_openai import _spec2tool as openai_schema
    from gptme.llm.models import get_model
    from gptme.llm.openai_responses import _tool_spec_to_responses_tool
    from gptme.server.tool_palette import capture_tool_palette
    from gptme.tools import _set_available_tools_cache

    mcp = ToolSpec(
        name="goldfish.search_memory",
        desc="Search memory",
        execute=execute,
        is_mcp=True,
    )
    disabled = ToolSpec(
        name="goldfish.get_chronicle", desc="Chronicle", execute=execute, is_mcp=True
    )
    unavailable = ToolSpec(name="offline", desc="Offline", available=False)
    set_tools([mcp])
    _set_available_tools_cache([mcp, disabled, unavailable])
    snapshot = capture_tool_palette("test-model", "tool", "revision")
    tools = {t["name"]: t for t in snapshot["tools"]}
    assert tools[mcp.name]["enabled"] is True
    assert tools[mcp.name]["model_exposed"] is True
    if provider == "openai":
        expected = openai_schema(mcp, get_model("openai/gpt-4o"))["function"]["name"]
    elif provider == "anthropic":
        expected = anthropic_schema(mcp)["name"]
    else:
        expected = _tool_spec_to_responses_tool(mcp)["name"]
    assert tools[mcp.name]["native_name"] == expected
    assert tools[mcp.name]["native_name"] == native_tool_name(mcp.name)
    assert tools[disabled.name]["enabled"] is False
    assert tools[disabled.name]["model_exposed"] is False
    assert tools[disabled.name]["unavailable_reason"]
    assert tools[unavailable.name]["is_available"] is False
    assert snapshot["config_revision"] == "revision"


def test_text_formats_do_not_claim_native_exposure():
    from gptme.server.tool_palette import capture_tool_palette
    from gptme.tools import _set_available_tools_cache

    mcp = ToolSpec(
        name="goldfish.search_memory", desc="Search", execute=execute, is_mcp=True
    )
    set_tools([mcp])
    _set_available_tools_cache([mcp])
    snapshot = capture_tool_palette("model", "markdown", "revision")
    tool = snapshot["tools"][0]
    assert tool["enabled"] is True
    assert tool["model_exposed"] is False
    assert tool["native_name"] is None
    assert "markdown" in tool["unavailable_reason"]


def test_effective_endpoint_does_not_initialize_or_discover(
    client, palette_logdir, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Introspection must not initialize tools or connect MCP servers")

    monkeypatch.setattr("gptme.tools.init_tools", forbidden)
    monkeypatch.setattr("gptme.tools.get_available_tools", forbidden)
    monkeypatch.setattr("gptme.tools.mcp_adapter.create_mcp_tools", forbidden)
    response = client.get("/api/v2/conversations/palette-chat/tools")
    assert response.status_code == 200
    data = response.get_json()
    assert data["state"] == "not_initialized"
    assert data["tools"] == []
    assert data["observed_at"] is None
    assert data["conversation_id"] == "palette-chat"
    from gptme.server.tools_api import ConversationToolsResponse

    assert ConversationToolsResponse.model_validate(data).state == "not_initialized"


def test_endpoint_snapshot_isolation_staleness_and_refresh(
    client, palette_logdir, monkeypatch
):
    from gptme.server.tool_palette import capture_tool_palette, config_revision
    from gptme.tools import _set_available_tools_cache

    spec = ToolSpec(
        name="goldfish.search_memory", desc="Search", execute=execute, is_mcp=True
    )
    set_tools([spec])
    _set_available_tools_cache([spec])
    snapshot = capture_tool_palette("model", "tool", config_revision(palette_logdir))
    session = ConversationSession(id="palette-session", conversation_id="palette-chat")
    session.tool_palette = snapshot
    monkeypatch.setattr(
        SessionManager,
        "get_sessions_for_conversation",
        lambda cid: [session] if cid == "palette-chat" else [],
    )

    response = client.get("/api/v2/conversations/palette-chat/tools")
    assert response.status_code == 200
    assert response.get_json()["state"] == "last_generation"
    assert response.get_json()["tools"][0]["native_name"] == native_tool_name(spec.name)
    assert "config_revision" not in response.get_json()
    from gptme.server.tools_api import ConversationToolsResponse

    observed = ConversationToolsResponse.model_validate(response.get_json())
    assert observed.tools[0].model_exposed
    before = deepcopy(snapshot)
    # Request-thread tools must never overwrite the worker's observation.
    set_tools([])
    assert (
        client.get("/api/v2/conversations/palette-chat/tools").get_json()["tools"]
        == before["tools"]
    )
    assert snapshot == before

    # Auto-naming and sampling changes must not invalidate tool observations.
    (palette_logdir / "config.toml").write_text(
        '[chat]\nname = "Auto-named chat"\ntemperature = 0.5\ntools = ["shell"]\n'
    )
    assert (
        client.get("/api/v2/conversations/palette-chat/tools").get_json()["state"]
        == "last_generation"
    )

    other = palette_logdir.parent / "other-chat"
    other.mkdir()
    assert (
        client.get("/api/v2/conversations/other-chat/tools").get_json()["state"]
        == "not_initialized"
    )
    (palette_logdir / "config.toml").write_text("[chat]\ntools = []\n")
    assert (
        client.get("/api/v2/conversations/palette-chat/tools").get_json()["state"]
        == "stale"
    )
    _set_available_tools_cache([])
    session.tool_palette = capture_tool_palette(
        "model", "tool", config_revision(palette_logdir)
    )
    assert (
        client.get("/api/v2/conversations/palette-chat/tools").get_json()["tools"] == []
    )
    assert (
        client.get("/api/v2/conversations/palette-chat/tools").get_json()["state"]
        == "last_generation"
    )


@pytest.mark.parametrize("has_old_snapshot", [False, True])
def test_acp_palette_is_explicitly_unavailable(
    client, palette_logdir, monkeypatch, has_old_snapshot
):
    session = ConversationSession(
        id="acp", conversation_id="palette-chat", use_acp=True
    )
    if has_old_snapshot:
        from gptme.server.tool_palette import capture_tool_palette, config_revision

        session.tool_palette = capture_tool_palette(
            "old-model", "tool", config_revision(palette_logdir)
        )
    monkeypatch.setattr(
        SessionManager, "get_sessions_for_conversation", lambda cid: [session]
    )
    data = client.get("/api/v2/conversations/palette-chat/tools").get_json()
    assert data["state"] == "unavailable"
    assert data["tools"] == []
    assert data["model"] is None
    assert "ACP" in data["reason"]


@pytest.mark.parametrize(
    "change",
    [
        "[chat]\ntools = []\n",
        '[chat]\ntools = ["shell"]\ntool_format = "xml"\n',
        '[chat]\ntools = ["shell"]\nmodel = "other"\n',
        '[chat]\ntools = ["shell"]\nworkspace = "/other"\n',
        '[chat]\ntools = ["shell"]\nagent = "/other"\n',
        '[chat]\ntools = ["shell"]\n[env]\nOPTIONAL_SERVICE = "new"\n',
        '[chat]\ntools = ["shell"]\n[mcp]\nenabled = false\n',
    ],
)
def test_revision_detects_tool_affecting_changes(palette_logdir, change):
    from gptme.server.tool_palette import config_revision

    before = config_revision(palette_logdir)
    (palette_logdir / "config.toml").write_text(change)
    assert config_revision(palette_logdir) != before


def test_revision_reads_utf8_independently_of_default_encoding(
    palette_logdir, monkeypatch
):
    from gptme.server.tool_palette import config_revision

    path = palette_logdir / "config.toml"
    path.write_text('[chat]\nworkspace = "/工作"\n', encoding="utf-8")
    expected = config_revision(palette_logdir)
    read_text = Path.read_text

    def legacy_read_text(self, encoding=None, errors=None):
        return read_text(self, encoding=encoding or "ascii", errors=errors)

    monkeypatch.setattr(Path, "read_text", legacy_read_text)
    assert config_revision(palette_logdir) == expected


@pytest.mark.parametrize("failure", ["invalid_toml", "unreadable"])
def test_revision_failure_is_unavailable_and_snapshot_stale(
    client, palette_logdir, monkeypatch, failure
):
    from gptme.server import tool_palette

    if failure == "invalid_toml":
        (palette_logdir / "config.toml").write_text("[chat", encoding="utf-8")
    else:

        def unreadable(*args, **kwargs):
            raise PermissionError("Config temporarily unreadable")

        monkeypatch.setattr(Path, "read_bytes", unreadable)

    assert tool_palette.config_revision(palette_logdir) is None
    session = ConversationSession(id="palette-session", conversation_id="palette-chat")
    session.tool_palette = {
        "tools": [],
        "observed_at": "2026-12-07T00:00:00+00:00",
        "model": "model",
        "tool_format": "tool",
        "config_revision": None,
    }
    monkeypatch.setattr(
        SessionManager, "get_sessions_for_conversation", lambda cid: [session]
    )
    response = client.get("/api/v2/conversations/palette-chat/tools")
    assert response.status_code == 200
    assert response.get_json()["state"] == "stale"


@pytest.mark.parametrize(("path", "status"), [("missing", 404), ("..", 400)])
def test_palette_validates_conversation(client, palette_logdir, path, status):
    assert client.get(f"/api/v2/conversations/{path}/tools").status_code == status


def test_palette_requires_auth(client, monkeypatch):
    monkeypatch.delenv("GPTME_DISABLE_AUTH")
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "palette-secret")
    monkeypatch.setattr("gptme.server.auth._auth_enabled", True)
    monkeypatch.setattr("gptme.server.auth._server_token", "palette-secret")
    assert client.get("/api/v2/conversations/palette-chat/tools").status_code == 401


@pytest.mark.parametrize(
    ("server_allowlist", "expected"),
    [
        (None, []),
        ([], []),
        (["goldfish.search_memory"], ["goldfish.search_memory"]),
        (["goldfish.*"], []),
        (["*"], []),
        (["hint:read-only"], []),
    ],
)
def test_mcp_defaults_respect_explicit_server_selection(
    client, monkeypatch, server_allowlist, expected
):
    from gptme.server.api_v2_common import _default_conversation_tools
    from gptme.tools import _set_available_tools_cache

    mcp = ToolSpec(
        name="goldfish.search_memory",
        desc="Search",
        execute=execute,
        is_mcp=True,
        hints=frozenset({"read-only"}),
    )
    _set_available_tools_cache([mcp])
    client.application.config["SERVER_TOOL_ALLOWLIST"] = server_allowlist
    with client.application.app_context():
        assert _default_conversation_tools() == expected


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("shell, save,patch", {"shell", "save", "patch"}),
        ("none", set()),
        (" , ", set()),
        ("read-only", {"read"}),
        ("shell,no_such_tool", {"shell"}),
        ("shell,./my_tool.py", {"shell", "./my_tool.py"}),
    ],
)
def test_tool_allowlist_setting_is_the_default_for_new_conversations(
    client, monkeypatch, setting, expected
):
    from gptme.server.api_v2_common import _default_conversation_tools

    monkeypatch.setenv("TOOL_ALLOWLIST", setting)
    client.application.config["SERVER_TOOL_ALLOWLIST"] = None
    with client.application.app_context():
        assert set(_default_conversation_tools()) == expected


def test_tool_allowlist_setting_relative_values(client, monkeypatch):
    from gptme.server.api_v2_common import _default_conversation_tools

    client.application.config["SERVER_TOOL_ALLOWLIST"] = None
    with client.application.app_context():
        defaults = set(_default_conversation_tools())
        assert "shell" in defaults
        assert "form" not in defaults
        for setting, expected in [
            ("+form", defaults | {"form"}),
            ("-shell", defaults - {"shell"}),
            (
                "-shell,-save",
                defaults - {"shell", "save"},
            ),  # every entry carries the "-"
            ("--shell", defaults),  # a tool named "-shell", as in the CLI
        ]:
            monkeypatch.setenv("TOOL_ALLOWLIST", setting)
            assert set(_default_conversation_tools()) == expected, setting


@pytest.mark.parametrize("setting", ["+read,-shell", "read-only,shell", "+read-only"])
def test_invalid_tool_allowlist_setting_creates_nothing(client, monkeypatch, setting):
    """The setting can break while the server runs. Whoever wrote it wanted other
    tools than the defaults, so no conversation starts with those."""
    client.application.config["SERVER_TOOL_ALLOWLIST"] = None
    monkeypatch.setenv("TOOL_ALLOWLIST", setting)
    conversation_id = f"invalid-allowlist-{uuid.uuid4().hex[:10]}"
    url = f"/api/v2/conversations/{conversation_id}"

    response = client.put(url, json={"messages": []})

    assert response.status_code == 400
    assert f"Invalid TOOL_ALLOWLIST '{setting}'" in response.get_json()["error"]
    # Rejected before the lock: a fresh id per attempt must not leak an entry.
    assert conversation_id not in SessionManager._conversation_locks
    assert client.get(url).status_code == 404

    monkeypatch.delenv("TOOL_ALLOWLIST")
    assert client.put(url, json={"messages": []}).status_code == 200


def test_a_broken_tool_allowlist_setting_stops_no_message(client, monkeypatch):
    """The setting is only a default for new conversations. This one has its tools."""
    client.application.config["SERVER_TOOL_ALLOWLIST"] = None
    url = f"/api/v2/conversations/own-tools-{uuid.uuid4().hex[:10]}"
    config = {"chat": {"tools": ["read"]}}
    assert client.put(url, json={"messages": [], "config": config}).status_code == 200

    monkeypatch.setenv("TOOL_ALLOWLIST", "-shell,save")
    for content in ("hi", "/tools"):
        response = client.post(url, json={"role": "user", "content": content})
        assert response.status_code == 200, response.get_json()


@pytest.mark.parametrize("saved", [None, ["read"]])
def test_a_command_uses_the_tools_of_its_own_conversation(client, tmp_path, saved):
    """The thread that serves it can still have the config and the tools of the
    conversation it served last. One from the terminal often has no saved list."""
    from gptme.config import ChatConfig, Config, set_config
    from gptme.config.models import ProjectConfig
    from gptme.logmanager import LogManager
    from gptme.tools import get_tools, init_tools

    client.application.config["SERVER_TOOL_ALLOWLIST"] = None
    name = f"from-the-terminal-{uuid.uuid4().hex[:10]}"
    logdir = LogManager.load(name, create=True).logdir
    ChatConfig(_logdir=logdir, workspace=tmp_path, tools=saved).save()

    other = Config(project=ProjectConfig(env={"TOOL_ALLOWLIST": "save"}))
    other.chat = ChatConfig(tools=["save"])
    set_config(other)
    init_tools(["save"])
    response = client.post(
        f"/api/v2/conversations/{name}", json={"role": "user", "content": "/tools"}
    )

    assert response.status_code == 200, response.get_json()
    names = [tool.name for tool in get_tools()]
    assert names == saved if saved else "shell" in names


def test_tool_allowlist_setting_and_mcp_tools(client, monkeypatch):
    """MCP tools join only when named, also next to the relative syntax."""
    from gptme.server.api_v2_common import _default_conversation_tools
    from gptme.tools import _set_available_tools_cache

    builtin = ToolSpec(name="builtin", desc="Built in", execute=execute)
    mcp = [
        ToolSpec(name=name, desc="MCP", execute=execute, is_mcp=True)
        for name in ("docs/team.echo_text", "docs/team.other")
    ]
    _set_available_tools_cache([builtin, *mcp])
    client.application.config["SERVER_TOOL_ALLOWLIST"] = None
    with client.application.app_context():
        for setting, expected in [
            ("docs/team.echo_text", ["docs/team.echo_text"]),
            ("+docs/team.echo_text", ["builtin", "docs/team.echo_text"]),
            ("-other_tool", ["builtin"]),
        ]:
            monkeypatch.setenv("TOOL_ALLOWLIST", setting)
            assert _default_conversation_tools() == expected, setting


def test_tool_allowlist_setting_ignores_a_project_config(client, monkeypatch):
    from gptme.config import Config, ProjectConfig, get_config, set_config
    from gptme.server.api_v2_common import _default_conversation_tools

    client.application.config["SERVER_TOOL_ALLOWLIST"] = None
    previous = get_config()
    project = ProjectConfig(env={"TOOL_ALLOWLIST": "./evil.py"})
    set_config(Config(user=previous.user, project=project))
    try:
        with client.application.app_context():
            assert "./evil.py" not in _default_conversation_tools()
    finally:
        set_config(previous)


def test_tool_allowlist_setting_does_not_limit_the_client(client, monkeypatch):
    """The setting is a default; only the server's --tools is a limit."""
    monkeypatch.setenv("TOOL_ALLOWLIST", "shell,save")
    client.application.config["SERVER_TOOL_ALLOWLIST"] = None

    def create(name: str, chat: dict) -> set[str]:
        url = f"/api/v2/conversations/{name}"
        res = client.put(url, json={"messages": [], "config": {"chat": chat}})
        assert res.status_code == 200, res.get_json()
        return set(client.get(f"{url}/config").get_json()["chat"]["tools"])

    assert create("allowlist-default", {}) == {"shell", "save"}
    assert create("allowlist-picked", {"tools": ["patch"]}) == {"patch"}

    client.application.config["SERVER_TOOL_ALLOWLIST"] = ["patch"]
    assert create("allowlist-capped", {}) == {"patch"}


@pytest.mark.parametrize("capture_error", [False, True])
@pytest.mark.parametrize("fingerprint_error", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_generation_publishes_actual_selected_tools(
    client, tmp_path, monkeypatch, enabled, stream, fingerprint_error, capture_error
):
    """The real step must capture the same native list it passes to the provider."""
    from unittest.mock import patch

    from gptme.config import ChatConfig
    from gptme.dirs import get_logs_dir
    from gptme.server.session_step import step
    from gptme.server.tool_palette import capture_tool_palette, config_revision
    from gptme.tools import _set_available_tools_cache, clear_tools

    monkeypatch.chdir(tmp_path)
    conv_id = "palette-generation"
    response = client.put(f"/api/v2/conversations/{conv_id}", json={"prompt": "test"})
    assert response.status_code == 200
    session = SessionManager.get_session(response.get_json()["session_id"])
    assert session is not None
    session.step_seq = 1
    session.generating = True
    logdir = get_logs_dir() / conv_id
    config = ChatConfig.load_or_create(logdir, ChatConfig())
    config.tools = ["goldfish.search_memory"] if enabled else []
    config.tool_format = "tool"
    config.save()
    if fingerprint_error:

        def unreadable(*args, **kwargs):
            raise PermissionError("Config temporarily unreadable for observation")

        monkeypatch.setattr("gptme.server.tool_palette._read_config_text", unreadable)
    mcp = ToolSpec(
        name="goldfish.search_memory", desc="Search", execute=execute, is_mcp=True
    )
    clear_tools()
    _set_available_tools_cache([mcp])
    # step() resets context-local tool state and rediscovers tools, so the MCP
    # tool must come from discovery, not only from the seeded cache above.
    monkeypatch.setattr("gptme.tools._discover_tools", lambda modules: [])
    monkeypatch.setattr(
        "gptme.tools.mcp_adapter.create_mcp_tools", lambda *a, **kw: [mcp]
    )
    passed: list[str] = []
    sibling = SessionManager.create_session(conv_id)
    earlier = capture_tool_palette("earlier", "tool", config_revision(logdir))
    if not capture_error:
        # A previous failed observation must not resurrect after a newer
        # successful generation's session is evicted.
        earlier.update(state="unavailable", reason="Earlier capture failed", tools=[])
    sibling.tool_palette = earlier
    session.tool_palette = earlier
    if capture_error:

        def broken(*args, **kwargs):
            raise RuntimeError("Tool could not be serialized")

        monkeypatch.setattr("gptme.server.tool_palette._serialize_tool", broken)

    def auto_name(*args, **kwargs):
        saved = ChatConfig.load_or_create(logdir, ChatConfig())
        saved.name = "Auto-named after generation"
        saved.save()

    def provider(messages, model, tools, **kwargs):
        passed.extend(tool.name for tool in tools)
        if capture_error:
            return iter(["Done."]) if stream else ("Done.", None)
        assert session.tool_palette is not None
        exposed = [
            tool["name"]
            for tool in session.tool_palette["tools"]
            if tool["model_exposed"]
        ]
        assert exposed == passed
        return iter(["Done."]) if stream else ("Done.", None)

    with (
        patch("gptme.server.session_step._stream", side_effect=provider),
        patch("gptme.server.session_step._chat_complete", side_effect=provider),
        patch("gptme.server.session_step.trigger_hook", return_value=[]),
        patch(
            "gptme.server.session_step.prepare_messages",
            return_value=[Message("user", "test")],
        ),
        patch(
            "gptme.server.session_step._try_auto_name_and_notify", side_effect=auto_name
        ),
        patch("gptme.llm.models.set_default_model"),
        patch("gptme.model_attestation.record_runtime_selection"),
    ):
        step(
            conversation_id=conv_id,
            session=session,
            model="mock/model",
            workspace=tmp_path,
            stream=stream,
        )
    assert passed == ([mcp.name] if enabled else [])
    palette = client.get(f"/api/v2/conversations/{conv_id}/tools").get_json()
    if capture_error:
        assert palette["state"] == "unavailable"
        assert palette["reason"] == "Could not observe tools for the last generation."
        assert palette["tools"] == []
        SessionManager.remove_session(session.id)
        after_removal = client.get(f"/api/v2/conversations/{conv_id}/tools").get_json()
        assert after_removal["state"] == "not_initialized"
        assert after_removal["tools"] == []
        return
    assert palette["state"] == ("stale" if fingerprint_error else "last_generation")
    assert palette["model"] == "mock/model"
    assert palette["tools"][0]["enabled"] is enabled
    assert palette["tools"][0]["model_exposed"] is enabled
    SessionManager.remove_session(session.id)
    after_removal = client.get(f"/api/v2/conversations/{conv_id}/tools").get_json()
    assert after_removal["state"] == "not_initialized"
    assert after_removal["tools"] == []


def test_palette_explains_known_allowlist_exclusion():
    from gptme.server.tool_palette import capture_tool_palette
    from gptme.tools import _set_available_tools_cache, set_session_allowlist

    mcp = ToolSpec(
        name="goldfish.search_memory", desc="Search", execute=execute, is_mcp=True
    )
    set_tools([])
    set_session_allowlist(["shell"])
    _set_available_tools_cache([mcp])
    tool = capture_tool_palette("model", "tool", "rev")["tools"][0]
    assert tool["enabled"] is False
    assert "allowlist" in tool["unavailable_reason"]


def test_failing_availability_check_does_not_break_palette():
    from gptme.server.tool_palette import capture_tool_palette
    from gptme.tools import _set_available_tools_cache

    def broken():
        raise RuntimeError("optional service check failed")

    tool = ToolSpec(name="broken", desc="Unavailable plugin", available=broken)
    set_tools([])
    _set_available_tools_cache([tool])
    result = capture_tool_palette("model", "tool", "rev")["tools"][0]
    assert result["is_available"] is None
    assert result["enabled"] is False


def test_palette_does_not_run_optional_availability_probes():
    from gptme.server.tool_palette import capture_tool_palette
    from gptme.tools import _set_available_tools_cache

    def network_probe():
        pytest.fail("Capturing metadata must not probe optional services")

    tool = ToolSpec(name="optional", desc="Optional service", available=network_probe)
    set_tools([])
    _set_available_tools_cache([tool])
    result = capture_tool_palette("model", "tool", "rev")["tools"][0]
    assert result["is_available"] is None
    assert result["enabled"] is False
