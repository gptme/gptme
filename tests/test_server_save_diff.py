"""The web approval card of a save shows what it changes, as the terminal does."""

import os
import sys
import time
import uuid

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.risk_approval import pending_save_diff
from gptme.tools.base import ToolUse
from gptme.tools.save import _PENDING_DIFF_MAX_BYTES


def save(path, content: str) -> ToolUse:
    return ToolUse("save", [str(path)], content)


def native(path, content: str) -> ToolUse:
    return ToolUse("save", None, None, {"path": str(path), "content": content})


def diff_in(workspace, call: ToolUse) -> str | None:
    return pending_save_diff(call, workspace, workspace)


@pytest.mark.parametrize("call", [save, native])
def test_diff_of_an_existing_file(tmp_path, call):
    (tmp_path / "prices.py").write_text("a = 1\nb = 2\nc = 3\n")
    new = call("prices.py", "a = 1\nb = 20\nc = 3\n")
    diff = pending_save_diff(new, tmp_path, tmp_path)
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
    assert diff_in(tmp_path, save(tmp_path / "new", "a\n")) is None
    assert diff_in(tmp_path, save(tmp_path, "a\n")) is None
    assert diff_in(tmp_path, save(binary, "a\n")) is None
    assert diff_in(tmp_path, save(large, "a\n")) is None
    assert diff_in(tmp_path, save(text, "b" * (_PENDING_DIFF_MAX_BYTES + 1))) is None
    assert diff_in(tmp_path, save(text, "a\n")) is None
    assert diff_in(tmp_path, ToolUse("append", [str(text)], "b\n")) is None
    assert diff_in(tmp_path, ToolUse("save", None, None, {"path": str(text)})) is None


@pytest.mark.parametrize("path", [None, 1, ["a"], "", "\0"])
def test_a_malformed_path_does_not_break_the_reply(tmp_path, path):
    call = ToolUse("save", None, None, {"path": path, "content": "a\n"})
    assert diff_in(tmp_path, call) is None
    assert diff_in(tmp_path, ToolUse("save", None, None, {"content": "a\n"})) is None
    assert diff_in(tmp_path, ToolUse("save", [], "a\n")) is None


@pytest.mark.skipif(sys.platform == "win32", reason="no named pipes")
@pytest.mark.timeout(10)
def test_a_named_pipe_is_not_opened(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    assert diff_in(tmp_path, save(tmp_path / "pipe", "a\n")) is None


def test_no_diff_where_a_read_would_need_approval(tmp_path, monkeypatch):
    """The old lines go to the browser before anyone approved anything."""
    workspace = tmp_path / "workspace"
    (workspace / ".ssh").mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    link = workspace / "link.txt"
    link.symlink_to(outside)
    for path in (
        outside,
        workspace / ".env",
        workspace / ".ssh" / "id_rsa",
        workspace / "plain.txt",
    ):
        path.write_text("old\n")
    assert diff_in(workspace, save("plain.txt", "new\n")) is not None
    for name in (outside, "../outside.txt", link, ".env", ".ssh/id_rsa"):
        assert diff_in(workspace, save(name, "new\n")) is None, name
    assert pending_save_diff(save("plain.txt", "new\n"), None, workspace) is None

    # A workspace that holds the logs: the conversation's own settings.
    logs = workspace / "logs"
    (logs / "chat").mkdir(parents=True)
    config = logs / "chat" / "config.toml"
    config.write_text("old\n")
    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda create=True: logs)
    assert diff_in(workspace, save(config, "new\n")) is None


def test_no_diff_when_the_workspace_holds_the_home_directory(tmp_path, monkeypatch):
    """With workspace = ~ nothing is outside it, so no file is shown unapproved."""
    home = tmp_path / "home"
    home.mkdir()
    history = home / ".bash_history"
    history.write_text("old\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for workspace in (home, tmp_path):
        assert diff_in(workspace, save(history, "new\n")) is None, workspace
    # The same file is shown from a workspace inside the home directory.
    project = home / "project"
    project.mkdir()
    (project / "plain.txt").write_text("old\n")
    assert diff_in(project, save("plain.txt", "new\n")) is not None


@pytest.mark.timeout(30)
def test_each_card_compares_with_the_file_as_it_is_then(client, monkeypatch, tmp_path):
    from gptme.server.session_models import SessionManager

    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "off")
    target = tmp_path / "prices.py"
    target.write_text("price = 1\n")
    conversation_id = f"save-diff-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(
        url,
        json={
            "prompt": "You are a helpful assistant.",
            "config": {"chat": {"workspace": str(tmp_path)}},
        },
    )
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
        with SessionManager.conversation_lock(conversation_id):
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
