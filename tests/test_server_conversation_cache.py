"""Endpoint regressions for the conversation list cache."""

import os
import time

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip


def test_update_conversation_in_cache_resorts_by_modified(client: FlaskClient):
    """A partial update must move the conversation to its sorted list position.

    Otherwise the legacy (non-paginated) list cache stays in its old order and
    a small ``?limit=N`` can omit the conversation that just became active.
    """
    import gptme.server.api_v2 as api_v2_module
    from gptme.dirs import get_logs_dir

    api_v2_module._invalidate_conversations_cache()
    conv_ids = ["conv-c-newest", "conv-b-middle", "conv-a-oldest"]
    for conv_id in conv_ids:
        response = client.put(f"/api/v2/conversations/{conv_id}", json={})
        assert response.status_code == 200

    # Give the conversations distinct mtimes: c newest, b middle, a oldest.
    base = time.time() - 1000
    for conv_id, offset in zip(conv_ids, (300, 200, 100)):
        conv_file = get_logs_dir() / conv_id / "conversation.jsonl"
        os.utime(conv_file, (base + offset, base + offset))

    primed = client.get("/api/v2/conversations?limit=10").get_json()
    assert [item["id"] for item in primed] == conv_ids

    # Appending a message makes the oldest conversation the most recently
    # modified one; the in-place cache update must re-sort the cached list.
    response = client.post(
        f"/api/v2/conversations/{conv_ids[2]}",
        json={"role": "user", "content": "activate the oldest"},
    )
    assert response.status_code == 200

    legacy = client.get("/api/v2/conversations?limit=1").get_json()
    assert [item["id"] for item in legacy] == ["conv-a-oldest"]

    full = client.get("/api/v2/conversations?limit=10").get_json()
    assert [item["id"] for item in full] == [
        "conv-a-oldest",
        "conv-c-newest",
        "conv-b-middle",
    ]

    paginated = client.get("/api/v2/conversations?paginated=1&limit=1").get_json()
    assert [item["id"] for item in paginated["conversations"]] == ["conv-a-oldest"]
