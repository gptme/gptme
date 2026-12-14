import random
from typing import Literal, cast

import pytest

flask = pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

from gptme.dirs import get_logs_dir
from gptme.logmanager import Log
from gptme.message import Message
from gptme.server.session_models import SessionManager


def _write_branch_log(
    convname: str, branch: str, messages: list[dict[str, str]]
) -> None:
    path = get_logs_dir() / convname / "branches" / f"{branch}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    branch_messages = []
    for item in messages:
        role = item["role"]
        assert role == "system" or role == "user" or role == "assistant"
        branch_messages.append(
            Message(cast(Literal["system", "user", "assistant"], role), item["content"])
        )
    Log(branch_messages).write_jsonl(path)


def test_api_v2_delete_message_on_named_branch(client: FlaskClient) -> None:
    """DELETE with ?branch= deletes that branch's message, not main's."""
    convname = f"test-delete-branch-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "messages": [
                {"role": "system", "content": "main system"},
                {"role": "user", "content": "main prompt"},
                {"role": "assistant", "content": "main reply"},
            ]
        },
    )
    assert response.status_code == 200

    main_log = client.get(f"/api/v2/conversations/{convname}").get_json()["log"]
    assistant_idx = next(
        i for i, m in enumerate(main_log) if m["content"] == "main reply"
    )
    branch_log = [
        {"role": m["role"], "content": f"branch {m['role']}"} for m in main_log
    ]
    branch_log[assistant_idx] = {"role": "assistant", "content": "backup reply"}
    _write_branch_log(convname, "backup", branch_log)

    response = client.delete(
        f"/api/v2/conversations/{convname}/messages/{assistant_idx}?branch=backup"
    )
    assert response.status_code == 200, response.get_json()

    main_after = client.get(f"/api/v2/conversations/{convname}").get_json()["log"]
    assert any(m["content"] == "main reply" for m in main_after)

    branch_after = Log.read_jsonl(
        get_logs_dir() / convname / "branches" / "backup.jsonl"
    )
    assert not any(m.content == "backup reply" for m in branch_after)


def test_api_v2_edit_message_on_named_branch(client: FlaskClient) -> None:
    """PATCH with ?branch= edits that branch's message, not main's."""
    convname = f"test-edit-branch-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "messages": [
                {"role": "system", "content": "main system"},
                {"role": "user", "content": "main prompt"},
                {"role": "assistant", "content": "main reply"},
            ]
        },
    )
    assert response.status_code == 200

    main_log = client.get(f"/api/v2/conversations/{convname}").get_json()["log"]
    user_idx = next(i for i, m in enumerate(main_log) if m["content"] == "main prompt")
    branch_log = [
        {"role": m["role"], "content": f"branch {m['role']}"} for m in main_log
    ]
    branch_log[user_idx] = {"role": "user", "content": "branch prompt"}
    _write_branch_log(convname, "backup", branch_log)

    response = client.patch(
        f"/api/v2/conversations/{convname}/messages/{user_idx}?branch=backup",
        json={"content": "branch edited"},
    )
    assert response.status_code == 200, response.get_json()

    main_after = client.get(f"/api/v2/conversations/{convname}").get_json()["log"]
    assert any(m["content"] == "main prompt" for m in main_after)

    branch_after = Log.read_jsonl(
        get_logs_dir() / convname / "branches" / "backup.jsonl"
    )
    assert any(m.content == "branch edited" for m in branch_after)


def test_api_v2_rerun_tools_on_named_branch(client: FlaskClient) -> None:
    """Rerun with a branch in the body tags tools with that branch."""
    convname = f"test-rerun-branch-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "messages": [
                {"role": "system", "content": "main system"},
                {"role": "user", "content": "main prompt"},
                {"role": "assistant", "content": "main reply"},
            ]
        },
    )
    assert response.status_code == 200
    session_id = response.get_json()["session_id"]

    main_log = client.get(f"/api/v2/conversations/{convname}").get_json()["log"]
    branch_log = [
        {"role": m["role"], "content": f"branch {m['role']}"} for m in main_log
    ]
    branch_log[-1] = {
        "role": "assistant",
        "content": "Run this:\n```shell\necho branch\n```",
    }
    _write_branch_log(convname, "backup", branch_log)

    try:
        response = client.post(
            f"/api/v2/conversations/{convname}/rerun",
            json={"session_id": session_id, "branch": "backup"},
        )
        assert response.status_code == 200, response.get_json()

        session = SessionManager.get_session(session_id)
        assert session is not None
        assert session.pending_tools
        assert all(tool.branch == "backup" for tool in session.pending_tools.values())
    finally:
        if session := SessionManager.get_session(session_id):
            session.pending_tools.clear()
