"""The web approval card of a save shows what it changes, as the terminal does."""

import os
import sys
import time
import uuid

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.tools.base import ToolUse
from gptme.tools.save import _PENDING_DIFF_MAX_BYTES, pending_save_diff
from gptme.util.workspace import workspace_scope


def save(path, content: str) -> ToolUse:
    return ToolUse("save", [str(path)], content)


def native(path, content: str) -> ToolUse:
    return ToolUse("save", None, None, {"path": str(path), "content": content})


@pytest.mark.parametrize("call", [save, native])
def test_diff_of_an_existing_file(tmp_path, call):
    (tmp_path / "prices.py").write_text("a = 1\nb = 2\nc = 3\n")
    with workspace_scope(tmp_path):
        diff = pending_save_diff(call("prices.py", "a = 1\nb = 20\nc = 3\n"))
    assert diff is not None
    lines = diff.splitlines()
    assert "-b = 2" in lines
    assert "+b = 20" in lines


def test_no_diff_when_there_is_nothing_to_compare(tmp_path):
    text = tmp_path / "text"
    text.write_text("a\n")
    binary = tmp_path / "binary"
    binary.write_bytes(b"\xff\xfe\x00")
    large = tmp_path / "large"
    large.write_text("a" * (_PENDING_DIFF_MAX_BYTES + 1))
    assert pending_save_diff(save(tmp_path / "new", "a\n")) is None
    assert pending_save_diff(save(tmp_path, "a\n")) is None
    assert pending_save_diff(save(binary, "a\n")) is None
    assert pending_save_diff(save(large, "a\n")) is None
    assert pending_save_diff(save(text, "b" * (_PENDING_DIFF_MAX_BYTES + 1))) is None
    assert pending_save_diff(save(text, "a\n")) is None
    assert pending_save_diff(ToolUse("append", [str(text)], "b\n")) is None
    assert pending_save_diff(ToolUse("save", None, None, {"path": str(text)})) is None


@pytest.mark.parametrize("path", [None, 1, ["a"], "", "\0"])
def test_a_malformed_path_does_not_break_the_reply(path):
    call = ToolUse("save", None, None, {"path": path, "content": "a\n"})
    assert pending_save_diff(call) is None
    assert pending_save_diff(ToolUse("save", None, None, {"content": "a\n"})) is None
    assert pending_save_diff(ToolUse("save", [], "a\n")) is None


@pytest.mark.skipif(sys.platform == "win32", reason="no named pipes")
@pytest.mark.timeout(10)
def test_a_named_pipe_is_not_opened(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    assert pending_save_diff(save(tmp_path / "pipe", "a\n")) is None


@pytest.mark.timeout(30)
def test_each_card_compares_with_the_file_as_it_is_then(client, monkeypatch, tmp_path):
    from gptme.server.session_models import SessionManager

    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "off")
    target = tmp_path / "prices.py"
    target.write_text("price = 1\n")
    url = f"/api/v2/conversations/save-diff-{uuid.uuid4().hex}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    session_id = created.get_json()["session_id"]
    reply = "\n\n".join(
        save(target, f"price = {n}\n").to_output("markdown") for n in (2, 3)
    )
    # A save over a file that never came up in the conversation is refused.
    client.post(url, json={"role": "user", "content": f"Edit {target}"})
    client.post(url, json={"role": "assistant", "content": reply})
    response = client.post(f"{url}/rerun", json={"session_id": session_id})
    assert response.status_code == 200, response.get_json()
    session = SessionManager.get_session(session_id)
    assert session is not None

    def diffs() -> list[str | None]:
        waiting = list(session.pending_tools.values())
        return [t.to_pending_dict()["tooluse"].get("diff") for t in waiting]

    first, second = diffs()
    assert first is not None
    assert first.splitlines() == ["-price = 1", "+price = 2"]
    assert second is None  # the first save would make it wrong

    first_id = next(iter(session.pending_tools))
    response = client.post(
        f"{url}/tool/confirm",
        json={"session_id": session_id, "tool_id": first_id, "action": "confirm"},
    )
    assert response.status_code == 200, response.get_json()
    deadline = time.monotonic() + 20
    while (now := diffs()) in ([None], [first, None]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert target.read_text() == "price = 2\n"
    assert now[0] is not None
    assert now[0].splitlines() == ["-price = 2", "+price = 3"]
