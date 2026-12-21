"""PUT /api/v2/conversations/<id> must answer 400, not 500, for wrongly typed config.chat fields."""

import uuid

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip


@pytest.mark.parametrize(
    "chat",
    [
        {"model": 5},
        {"model": ["a"]},
        {"model": {"x": 1}},
        {"tools": 5},
        {"tools": True},
        {"tools": [[1]]},
        {"tools": [1, 2]},
        {"workspace": 5},
        {"workspace": "x" * 5000},
        {"workspace": "a\u0000b"},
        {"workspace": "/tmp/" + "w" * 256},
        {"workspace": "/tmp/" + "\u00e9" * 256 + "/sub"},
    ],
    ids=lambda c: next(iter(c)) + "=" + type(next(iter(c.values()))).__name__,
)
def test_create_conversation_rejects_wrong_chat_types(client: FlaskClient, chat):
    conv = f"test-{uuid.uuid4().hex[:8]}"
    resp = client.put(f"/api/v2/conversations/{conv}", json={"config": {"chat": chat}})
    assert resp.status_code == 400, resp.get_data(as_text=True)
    assert "config.chat" in resp.get_json()["error"]


def test_workspace_component_length_uses_host_name_unit(monkeypatch):
    """NTFS counts UTF-16 units: 128 'é' is 256 UTF-8 bytes but a valid Windows name."""
    import os
    import types

    from gptme.server import chat_config_validation

    name = "\u00e9" * 128
    # Swap in a stand-in rather than mutating the process-wide os.name: setting
    # that to "nt" makes pathlib.Path raise for every concurrent thread.
    monkeypatch.setattr(
        chat_config_validation,
        "os",
        types.SimpleNamespace(name="posix", fsencode=os.fsencode),
    )
    assert chat_config_validation._path_component_len(name) == 256
    assert chat_config_validation._path_component_len("\ud800") == 3
    monkeypatch.setattr(chat_config_validation, "os", types.SimpleNamespace(name="nt"))
    assert chat_config_validation._path_component_len(name) == 128
    assert chat_config_validation._path_component_len("\U0001f600" * 128) == 256


def test_create_conversation_rejects_unknown_tool(client: FlaskClient):
    """An unknown tool would make every later /step and /rerun fail; refuse it at create."""
    from gptme.dirs import get_logs_dir

    conv = f"test-{uuid.uuid4().hex[:8]}"
    resp = client.put(
        f"/api/v2/conversations/{conv}",
        json={"config": {"chat": {"tools": ["shell", "nosuch"]}}},
    )
    assert resp.status_code == 400, resp.get_data(as_text=True)
    assert "'nosuch' not found" in resp.get_json()["error"]
    assert not (get_logs_dir() / conv).exists()
    # The id is free again, and a valid tool list still creates the conversation.
    resp = client.put(
        f"/api/v2/conversations/{conv}",
        json={"config": {"chat": {"tools": ["shell"]}}},
    )
    assert resp.status_code == 200, resp.get_data(as_text=True)


def test_unknown_tool_check_uses_workspace_config(tmp_path, monkeypatch):
    """Project [plugins] tools must count, and the request's config is restored."""
    from gptme import tools as tools_mod
    from gptme.config import ChatConfig, get_config
    from gptme.server.api_v2_common import _unknown_tool_error

    seen: dict[str, object] = {}

    def fake_toolchain(names, include_mcp=True):
        chat = get_config().chat
        assert chat is not None
        seen.update(names=names, include_mcp=include_mcp, workspace=chat.workspace)
        return []

    monkeypatch.setattr(tools_mod, "get_toolchain", fake_toolchain)
    before = get_config()
    chat_config = ChatConfig(
        workspace=tmp_path, tools=["plugin_tool", "x/tool.py", "discord*", "hint:read"]
    )
    assert _unknown_tool_error(chat_config) is None
    assert seen == {
        "names": ["plugin_tool", "hint:read"],
        "include_mcp": False,
        "workspace": tmp_path,
    }
    assert get_config() is before


def test_unknown_tool_check_keeps_glob_for_dependencies(tmp_path):
    """hashline_edit requires read: a read* glob must stay in the checked list."""
    from gptme.config import ChatConfig
    from gptme.server.api_v2_common import _unknown_tool_error

    chat_config = ChatConfig(workspace=tmp_path, tools=["hashline_edit", "read*"])
    assert _unknown_tool_error(chat_config) is None
    # A glob matching no built-in (possibly MCP-only) is deferred, not rejected.
    chat_config = ChatConfig(workspace=tmp_path, tools=["shell", "nosuchmcp*"])
    assert _unknown_tool_error(chat_config) is None


def test_init_request_tools_maps_any_load_failure_to_400(tmp_path, monkeypatch):
    """A saved tool failing with a non-ValueError is a 400 on rerun, like PATCH."""
    from flask import Flask

    from gptme import tools as tools_mod
    from gptme.config import ChatConfig
    from gptme.server.api_v2_common import _init_request_tools

    def boom(allowlist=None, **kwargs):
        raise ImportError("broken plugin")

    monkeypatch.setattr(tools_mod, "init_tools", boom)
    chat_config = ChatConfig(workspace=tmp_path, tools=["x/tool.py"])
    with Flask(__name__).app_context():
        error = _init_request_tools(chat_config)
    assert error is not None
    assert error[1] == 400
    assert error[0].get_json()["error"] == "Failed to load tool: broken plugin"
