"""Risk-classified auto-approval of server tool calls."""

import os
import time
import unittest.mock
import uuid
from pathlib import Path

import pytest

pytest.importorskip("flask")

import requests

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.executor import prepare_execution_environment
from gptme.server.risk_approval import assess_tool_risk
from gptme.tools import init_tools
from gptme.tools.base import ToolUse

PATCH = "<<<<<<< ORIGINAL\nx\n=======\ny\n>>>>>>> UPDATED\n"


@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    init_tools(["shell", "read", "save", "append", "patch"])
    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    monkeypatch.delenv("TOOL_AUTO_APPROVE", raising=False)
    # Keep "the workspace holds the home directory" out of the other cases.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("x\n")
    (tmp_path / "outside.txt").write_text("private\n")
    (root / "link").symlink_to(tmp_path)
    return root


def shell(command: str) -> ToolUse:
    return ToolUse("shell", [], command)


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "cat a.py",
        "grep -rn x .",
        "find . -name '*.py'",
        "cat a.py | head -3",
    ],
)
def test_read_only_shell_in_workspace(workspace, command):
    risk = assess_tool_risk(shell(command), workspace)
    assert risk is not None
    assert risk.risk_class == "read-only"


@pytest.mark.parametrize(
    "command",
    [
        # runs code, writes or destroys
        "pytest",
        "npm run build",
        "rm a.py",
        "cat a.py > b.py",
        "ls $(touch x)",
        # leaves the workspace
        "cat ../outside.txt",
        "cat link/outside.txt",
        "cat li*/outside.txt",
        "cat {../outside.txt,a.py}",
        "ls;cat ../outside.txt",
        "cd .. && cat outside.txt",
        "grep -f../outside.txt a.py",
        "grep -R private .",
        "cat $HOME/notes",
        "cat ~/notes",
        "ls /",
        # credentials
        "cat .env",
        "cat .git/config",
    ],
)
def test_shell_that_prompts(workspace, command):
    assert assess_tool_risk(shell(command), workspace) is None


def test_shell_cwd_outside_workspace_prompts(workspace):
    assert assess_tool_risk(shell("ls"), workspace, cwd=workspace.parent) is None


@pytest.mark.parametrize(
    ("path", "approved"),
    [("a.py", True), ("../outside.txt", False), ("link/outside.txt", False)],
)
def test_read_is_confined_to_workspace(workspace, path, approved):
    risk = assess_tool_risk(ToolUse("read", [], path), workspace)
    assert (risk is not None) is approved


def test_read_root_decides_what_a_relative_read_opens(workspace, monkeypatch):
    monkeypatch.setenv("GPTME_READ_ROOT", str(workspace.parent))
    assert assess_tool_risk(ToolUse("read", [], "outside.txt"), workspace) is None


def test_writes_prompt_by_default(workspace):
    assert assess_tool_risk(ToolUse("save", ["new.py"], "x"), workspace) is None


@pytest.mark.parametrize(
    "tool_use",
    [
        ToolUse("save", ["new.py"], "x"),
        ToolUse("append", ["a.py"], "x"),
        ToolUse("patch", ["a.py"], PATCH),
        ToolUse("save", None, None, kwargs={"path": "k.py", "content": "x"}),
        ToolUse("patch", None, None, kwargs={"path": "a.py", "patch": PATCH}),
    ],
)
def test_workspace_write_opt_in(workspace, monkeypatch, tool_use):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    risk = assess_tool_risk(tool_use, workspace)
    assert risk is not None
    assert risk.risk_class == "workspace-write"


@pytest.mark.parametrize(
    "path",
    [
        "../x.py",
        "link/x.py",
        "gptme.toml",
        "AGENTS.md",
        ".git/hooks/pre-commit",
        ".pre-commit-config.yaml",
        ".env",
    ],
)
def test_protected_writes_prompt(workspace, monkeypatch, path):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    assert assess_tool_risk(ToolUse("save", [path], "x"), workspace) is None


def test_hard_linked_target_prompts(workspace, monkeypatch):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    (workspace / "hard").hardlink_to(workspace.parent / "outside.txt")
    assert assess_tool_risk(ToolUse("save", ["hard"], "x"), workspace) is None


@pytest.mark.parametrize("value", ["off", "everything"])
def test_off_and_unknown_modes_prompt(workspace, monkeypatch, value):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", value)
    assert assess_tool_risk(shell("ls"), workspace) is None


def test_workspace_containing_home_prompts(workspace, monkeypatch):
    monkeypatch.setenv("HOME", str(workspace / "home"))
    assert assess_tool_risk(shell("ls"), workspace) is None


def test_project_config_cannot_loosen_policy(workspace):
    setting = "GPTME_TOOL_AUTO_APPROVE"
    (workspace / "gptme.toml").write_text(
        f'[env]\nTOOL_AUTO_APPROVE = "workspace-write"\n{setting} = "workspace-write"\n'
    )
    (workspace / ".env").write_text(f"{setting}=workspace-write\n")
    chat = ChatConfig(workspace=workspace, env={"TOOL_AUTO_APPROVE": "workspace-write"})
    # What a server tool worker runs before executing.
    prepare_execution_environment(
        workspace=workspace, chat_config=chat, tools=["save"], server=True
    )
    assert setting not in os.environ
    assert assess_tool_risk(ToolUse("save", ["new.py"], "x"), workspace) is None


# --- server step flow ---


def _step(client, monkeypatch, reply: str) -> tuple[str, list[dict], list[str]]:
    """Run one step with a canned reply; return pending events and started calls."""
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    conversation_id = f"risk-{uuid.uuid4().hex}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"prompt": "You are a helpful assistant."},
    )
    assert response.status_code == 200, response.get_json()
    session_id = response.get_json()["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    events: list[dict] = []
    started: list[str] = []
    monkeypatch.setattr(
        SessionManager,
        "add_event",
        classmethod(lambda cls, cid, event: events.append(dict(event))),
    )
    monkeypatch.setattr(session_step, "_stream", lambda *args, **kwargs: iter([reply]))
    monkeypatch.setattr(session_step, "_try_auto_name_and_notify", lambda *a: None)
    monkeypatch.setattr(
        session_step,
        "start_tool_execution",
        lambda cid, sess, tool_id, *a, **kw: started.append(
            sess.pending_tools[tool_id].tooluse.content
        ),
    )
    session.generating = True
    session_step.step(
        conversation_id,
        session,
        model="openai/gpt-4o-mini",
        workspace=ChatConfig.from_logdir(get_logs_dir() / conversation_id).workspace,
    )
    pending = [e for e in events if e["type"] == "tool_pending"]
    return conversation_id, pending, started


def test_step_auto_approves_safe_call_and_says_why(client, monkeypatch):
    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    _, pending, started = _step(client, monkeypatch, "```shell\nls\n```\n")
    assert [e["auto_confirm"] for e in pending] == [True]
    assert pending[0]["approval_source"] == "risk_class"
    assert pending[0]["risk_class"] == "read-only"
    assert pending[0]["approval_reason"]
    assert [c.strip() for c in started] == ["ls"]


def test_step_assesses_against_the_inherited_shell_directory(
    client, monkeypatch, tmp_path
):
    from gptme.tools.shell import ShellSession, set_shell

    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    # A continuation step inherits the shell an earlier approved ``cd`` moved.
    moved = ShellSession(cwd=str(tmp_path))
    set_shell(moved)
    try:
        _, pending, started = _step(client, monkeypatch, "```shell\nls\n```\n")
    finally:
        moved.close()
    assert [e["auto_confirm"] for e in pending] == [False]
    assert started == []


def test_step_does_not_run_a_safe_call_ahead_of_a_prompt(client, monkeypatch):
    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    from gptme.server import session_step

    calls = [shell("rm x"), shell("ls")]
    monkeypatch.setattr(
        session_step.ToolUse,
        "iter_from_content",
        classmethod(lambda cls, *a, **kw: iter(calls)),
    )
    _, pending, started = _step(client, monkeypatch, "two calls\n")
    assert [e["auto_confirm"] for e in pending] == [False, False]
    assert started == []


@pytest.mark.slow
@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("first", "second_runs"),
    [
        ("touch marker", True),
        # The approved call leaves the workspace, so "ls" means something else.
        ("cd /", False),
    ],
)
def test_queued_call_is_assessed_after_manual_approval(
    init_,
    setup_conversation,
    mock_generation,
    monkeypatch,
    first,
    second_runs,
):
    from gptme.server.session_models import SessionManager

    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    headers = {"Authorization": "Bearer test-token-for-server-thread"}
    reply = "\n\n".join(shell(c).to_output("markdown") for c in (first, "ls"))
    mock_stream = mock_generation(["Two tools.\n\n" + reply, "done"])

    def pending():
        return [
            tool
            for s in SessionManager.get_sessions_for_conversation(conversation_id)
            for tool in list(s.pending_tools.values())
        ]

    def wait_until(predicate):
        deadline = time.monotonic() + 15
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        requests.post(
            url, json={"role": "user", "content": "go"}, headers=headers
        ).raise_for_status()
        requests.post(
            f"{url}/step", json={"session_id": session_id}, headers=headers
        ).raise_for_status()
        wait_until(lambda: len(pending()) == 2)
        assert not any(t.auto_confirm for t in pending())
        requests.post(
            f"{url}/tool/confirm",
            json={
                "session_id": session_id,
                "tool_id": pending()[0].tool_id,
                "action": "confirm",
            },
            headers=headers,
        ).raise_for_status()
        wait_until(
            lambda: (
                len(pending()) == (0 if second_runs else 1)
                and not SessionManager.conversation_executing_tools(conversation_id)
            )
        )
        if not second_runs:
            time.sleep(0.5)
            assert [(t.auto_confirm, t.approval_source) for t in pending()] == [
                (False, None)
            ]


@pytest.mark.timeout(20)
def test_rerun_of_auto_approved_call_does_not_deadlock(client, monkeypatch):
    """Dispatch takes step_lock, so rerun must not hold it while dispatching."""
    from gptme.server import session_step

    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: None)
    conversation_id = f"risk-rerun-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    client.post(url, json={"role": "assistant", "content": "```shell\nls\n```"})

    response = client.post(
        f"{url}/rerun", json={"session_id": created.get_json()["session_id"]}
    )

    assert response.status_code == 200, response.get_json()
