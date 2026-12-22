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

    from gptme.server import api_v2

    name = "\u00e9" * 128
    # Swap in a stand-in rather than mutating the process-wide os.name: setting
    # that to "nt" makes pathlib.Path raise for every concurrent thread.
    monkeypatch.setattr(
        api_v2, "os", types.SimpleNamespace(name="posix", fsencode=os.fsencode)
    )
    assert api_v2._path_component_len(name) == 256
    assert api_v2._path_component_len("\ud800") == 3
    monkeypatch.setattr(api_v2, "os", types.SimpleNamespace(name="nt"))
    assert api_v2._path_component_len(name) == 128
    assert api_v2._path_component_len("\U0001f600" * 128) == 256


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
