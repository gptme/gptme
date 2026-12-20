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
        {"workspace": "/tmp/" + "\u00e9" * 128 + "/sub"},
    ],
    ids=lambda c: next(iter(c)) + "=" + type(next(iter(c.values()))).__name__,
)
def test_create_conversation_rejects_wrong_chat_types(client: FlaskClient, chat):
    conv = f"test-{uuid.uuid4().hex[:8]}"
    resp = client.put(f"/api/v2/conversations/{conv}", json={"config": {"chat": chat}})
    assert resp.status_code == 400, resp.get_data(as_text=True)
    assert "config.chat" in resp.get_json()["error"]
