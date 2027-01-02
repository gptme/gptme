"""Risk-classified auto-approval of server tool calls."""

import contextvars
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
from gptme.server.risk_approval import _may_hold_credentials, assess_tool_risk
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
        "cat .netrc",
        "cat .pypirc",
        "cat .npmrc",
        "cat .git-credentials",
        "cat .ssh/config",
        "cat server.pem",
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


def test_read_without_a_path_needs_no_approval_in_the_workspace(workspace):
    call = ToolUse("read", None, None, kwargs={})
    assert assess_tool_risk(call, workspace) is not None
    assert assess_tool_risk(call, workspace, cwd=workspace.parent) is None


def test_read_root_decides_what_a_relative_read_opens(workspace, monkeypatch):
    monkeypatch.setenv("GPTME_READ_ROOT", str(workspace.parent))
    assert assess_tool_risk(ToolUse("read", [], "outside.txt"), workspace) is None


@pytest.mark.parametrize(
    "path",
    [
        ".netrc",
        ".pypirc",
        ".npmrc",
        ".git-credentials",
        ".ssh/config",
        "server.pem",
    ],
)
def test_read_of_credential_files_prompts(workspace, path):
    # The guardrails secret census (gptme/hooks/guardrails.py) applies inside
    # the workspace as well: files it lists (netrc, pypirc, ssh configs, key
    # material) never auto-approve as read-only, wherever in the tree they are.
    assert assess_tool_risk(ToolUse("read", [], path), workspace) is None


# --- _may_hold_credentials ---


@pytest.mark.parametrize(
    "name",
    [
        # Names from the guardrails home-anchored census: a copy inside the
        # workspace is just as much a credential file as the one in "~".
        ".netrc",
        ".pypirc",
        ".npmrc",
        ".git-credentials",
        "deploy/.netrc",
        ".ssh/config",
        # Key material by extension or literal name.
        "server.pem",
        "keys/server.key",
        "id_rsa",
        # The pre-existing refusals must not regress.
        ".env",
        ".env.local",
        ".env.example",
        ".git/config",
    ],
)
def test_credential_names_in_the_workspace_prompt(tmp_path, name):
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    assert _may_hold_credentials((root / name).resolve(), root)


@pytest.mark.parametrize(
    "name",
    [
        "a.py",
        "README.md",
        "src/main.py",
        "docs/config.toml",
        ".github/workflows/ci.yml",
        "package.json",
    ],
)
def test_ordinary_names_in_the_workspace_auto_approve(tmp_path, name):
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    assert not _may_hold_credentials((root / name).resolve(), root)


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
        "COPILOT.md",
        "memory/MEMORY.md",
        "skills/style/SKILL.md",
        "lessons/style.md",
        "lessons/style.mdc",
        "Lessons/tools/style.MD",
        "sub/lessons/style.md",
        ".git/hooks/pre-commit",
        ".pre-commit-config.yaml",
        ".env",
    ],
)
def test_protected_writes_prompt(workspace, monkeypatch, path):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    assert assess_tool_risk(ToolUse("save", [path], "x"), workspace) is None


def test_every_agent_file_prompts(workspace, monkeypatch):
    from gptme.prompts import AGENT_FILES

    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    for name in AGENT_FILES:
        assert assess_tool_risk(ToolUse("save", [name], "x"), workspace) is None, name


@pytest.mark.parametrize("path", ["docs/guide.md", "lessons.md", "skills/run.py"])
def test_ordinary_files_near_instruction_dirs_do_not_prompt(
    workspace, monkeypatch, path
):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    assert assess_tool_risk(ToolUse("save", [path], "x"), workspace) is not None


def test_configured_lesson_dirs_prompt(workspace, monkeypatch):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    (workspace / "gptme.toml").write_text(
        '[lessons]\ndirs = ["docs/rules", "linked"]\n'
    )
    (workspace / "notes").mkdir()
    (workspace / "linked").symlink_to(workspace / "notes")
    for path in ("docs/rules/style.md", "linked/style.md", "notes/style.md"):
        assert assess_tool_risk(ToolUse("save", [path], "x"), workspace) is None, path
    assert assess_tool_risk(ToolUse("save", ["docs/a.md"], "x"), workspace) is not None


@pytest.mark.parametrize("source", ["project", "user"])
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("docs/rules/style.md", True),
        ("Docs/Rules/style.md", True),
        ("DOCS/RULES/nested/style.mdc", True),
        ("LINKED/style.md", True),
        ("Notes/style.md", True),
        ("docs/rules-extra/style.md", False),
        ("docs/rules.md", False),
        ("docs/rules/style.py", False),
        ("docs/guide.md", False),
    ],
)
def test_configured_lesson_path_spelling(
    workspace: Path, source: str, absolute: bool, name: str, expected: bool
) -> None:
    from dataclasses import replace

    from gptme.config import get_config, set_config
    from gptme.config.models import LessonsConfig
    from gptme.server.risk_approval import _instructs_later_sessions

    (workspace / "docs/other").mkdir(parents=True)
    (workspace / "docs/rules").mkdir()
    (workspace / "notes").mkdir()
    (workspace / "linked").symlink_to(workspace / "notes")
    dirs = ["docs/other/../rules", "linked"]
    if absolute:
        dirs = [str(workspace / directory) for directory in dirs]
    if source == "project":
        import json

        (workspace / "gptme.toml").write_text(f"[lessons]\ndirs = {json.dumps(dirs)}\n")
    else:
        config = get_config()
        set_config(
            replace(config, user=replace(config.user, lessons=LessonsConfig(dirs)))
        )

    assert _instructs_later_sessions(Path(name).parts, workspace) is expected


def test_invalid_project_config_prompts_for_markdown(workspace, monkeypatch):
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    (workspace / "gptme.toml").write_text("[lessons\n")
    assert assess_tool_risk(ToolUse("save", ["docs/a.md"], "x"), workspace) is None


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


def _publish_directory(conversation_id: str, cwd: Path, branch: str = "main") -> None:
    """Record ``cwd`` as the directory an earlier completed ``cd`` left behind."""
    from gptme.server.session_cwd import start_cwd

    workspace = ChatConfig.from_logdir(get_logs_dir() / conversation_id).workspace
    state, _, _ = start_cwd(conversation_id, branch, workspace, bind=False)
    state.cwd = cwd


def _step(
    client, monkeypatch, reply: str, cwd: Path | None = None
) -> tuple[str, list[dict], list[str]]:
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
    if cwd is not None:
        _publish_directory(conversation_id, cwd)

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


@pytest.mark.parametrize("mode", [None, "enforce", "off"])
def test_step_sends_the_guardrail_warning_before_approval(client, monkeypatch, mode):
    """The web UI shows it on the approval card; the hooks warn only afterwards."""
    if mode is None:
        monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    else:
        monkeypatch.setenv("GPTME_GUARDRAILS", mode)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    _, pending, started = _step(
        client,
        monkeypatch,
        "```shell\ncat ~/.ssh/id_rsa\n```\n\n```save notes.txt\nhi\n```\n",
    )
    assert started == []
    warnings = [e["tooluse"].get("guardrail_warning") for e in pending]
    assert len(warnings) == 2
    assert warnings[1] is None
    if mode is None:
        assert warnings[0].startswith("Secret path access: shell command references")
        assert "blocked" not in warnings[0].lower()
        assert "[rule:" not in warnings[0]
    else:
        assert warnings[0] is None


def test_step_assesses_against_the_published_directory(client, monkeypatch, tmp_path):
    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    # A continuation step starts where an earlier approved ``cd`` ended.
    _, pending, started = _step(client, monkeypatch, "```shell\nls\n```\n", tmp_path)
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
        unittest.mock.patch.object(
            SessionManager, "add_event", wraps=SessionManager.add_event
        ) as add_event,
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch("gptme.server.session_step._start_step_thread"),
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
        if second_runs:
            approval_events = [
                call.args[1]
                for call in add_event.call_args_list
                if call.args[1].get("type") == "tool_pending"
                and call.args[1].get("approval_source") == "risk_class"
            ]
            assert len(approval_events) == 1
            assert approval_events[0]["auto_confirm"] is True
            assert approval_events[0]["risk_class"] == "read-only"
            assert approval_events[0]["approval_reason"]
        else:
            time.sleep(0.5)
            assert [(t.auto_confirm, t.approval_source) for t in pending()] == [
                (False, None)
            ]


@pytest.mark.timeout(30)
def test_waiting_call_gets_its_warning_after_a_cd(
    init_, setup_conversation, mock_generation, monkeypatch, tmp_path
):
    """The call before it moved the shell, so the card has to warn now."""
    from gptme.server.session_models import SessionManager

    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "off")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ssh").mkdir()
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    headers = {"Authorization": "Bearer test-token-for-server-thread"}
    calls = ("cd ~/.ssh", "cat ./my-key")
    reply = "\n\n".join(shell(c).to_output("markdown") for c in calls)

    def pending():
        session = SessionManager.get_session(session_id)
        assert session is not None
        return list(session.pending_tools.values())

    def wait_until(predicate):
        deadline = time.monotonic() + 15
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    def snapshots():
        return [
            call.args[1]["pending_tools"]
            for call in add_event.call_args_list
            if call.args[1].get("type") == "tool_state"
        ]

    with (
        unittest.mock.patch.object(
            SessionManager, "add_event", wraps=SessionManager.add_event
        ) as add_event,
        unittest.mock.patch(
            "gptme.server.session_step._stream", mock_generation([reply, "done"])
        ),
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
        cd, cat = pending()
        assert cat.guardrail_warning is None
        requests.post(
            f"{url}/tool/confirm",
            json={
                "session_id": session_id,
                "tool_id": cd.tool_id,
                "action": "confirm",
            },
            headers=headers,
        ).raise_for_status()
        wait_until(
            lambda: any(
                sent["tool_id"] == cat.tool_id
                and "'./my-key'" in sent["tooluse"].get("guardrail_warning", "")
                for snapshot in snapshots()
                for sent in snapshot
            )
        )


@pytest.mark.timeout(20)
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["read-only", "off"])
@pytest.mark.parametrize("outcome", ["success", "exception", "denied", "multiple"])
def test_rerun_of_auto_approved_call_does_not_deadlock(
    client, monkeypatch, mode, outcome
):
    """Dispatch takes step_lock, so rerun must not hold it while dispatching."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server import api_v2_sessions, session_step
    from gptme.server.session_models import SessionManager

    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", mode)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: None)
    if outcome == "exception":

        def fail_execute(*args, **kwargs):
            raise RuntimeError("test execution failed")

        monkeypatch.setattr(ToolUse, "execute", fail_execute)
    elif outcome == "denied":

        def deny_execute(self, **kwargs):
            message = Message(
                "system",
                "Blocked test call",
                metadata={
                    "tool": self.tool,
                    "tool_status": "denied",
                    "tool_call": kwargs["call_index"],
                },
            )
            kwargs["on_result_message"](message)
            yield message

        monkeypatch.setattr(ToolUse, "execute", deny_execute)
    elif outcome == "multiple":

        def multiple_results(self, **kwargs):
            for n in range(2):
                message = Message(
                    "system",
                    f"Multiple result {n}",
                    call_id=self.call_id,
                    metadata={"tool": self.tool, "tool_call": kwargs["call_index"]},
                )
                kwargs["on_result_message"](message)
                yield message

        monkeypatch.setattr(ToolUse, "execute", multiple_results)
    workers = []

    def dispatch(*args, **kwargs):
        worker = session_step.start_tool_execution(*args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(api_v2_sessions, "start_tool_execution", dispatch)
    conversation_id = f"risk-rerun-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    client.post(url, json={"role": "assistant", "content": "```shell\nls\n```"})

    response = client.post(
        f"{url}/rerun", json={"session_id": created.get_json()["session_id"]}
    )

    assert response.status_code == 200, response.get_json()
    if mode == "off":
        session_id = created.get_json()["session_id"]
        session = SessionManager.get_session(session_id)
        assert session is not None
        assert not workers
        tool_id = next(iter(session.pending_tools))
        confirmed = client.post(
            f"{url}/tool/confirm",
            json={"session_id": session_id, "tool_id": tool_id, "action": "confirm"},
        )
        assert confirmed.status_code == 200, confirmed.get_json()
    assert len(workers) == 1
    workers[0].join(10)
    assert not workers[0].is_alive()
    # A new manager and the HTTP log both read the persisted result, not pending state.
    persisted = LogManager.load(conversation_id)
    prefix = {
        "exception": "Error: test execution failed",
        "denied": "Blocked test call",
        "success": "Ran allowlisted command",
        "multiple": "Multiple result",
    }[outcome]
    results = [
        m
        for m in persisted.log.messages
        if m.role == "system" and m.content.startswith(prefix)
    ]
    assert results, [
        (m.role, m.metadata, m.content[:100]) for m in persisted.log.messages
    ]
    result = results[-1]
    metadata = result.metadata or {}
    if outcome == "multiple":
        assert len(results) == 2
        for item in results:
            if mode == "read-only":
                assert (item.metadata or {}).get("approval_source") == "risk_class"
                assert (item.metadata or {}).get("approval_reason")
            else:
                assert "approval_source" not in (item.metadata or {})
    if mode == "read-only" and outcome != "denied":
        assert metadata["approval_source"] == "risk_class"
        assert metadata["risk_class"] == "read-only"
        assert metadata["approval_reason"]
    else:
        assert "approval_source" not in metadata
        assert "risk_class" not in metadata
        assert "approval_reason" not in metadata
    reloaded = client.get(url).get_json()
    saved = next(m for m in reloaded["log"] if m["content"] == result.content)
    assert saved["metadata"] == metadata


@pytest.mark.parametrize("outside", [False, True])
def test_rerun_assesses_against_its_execution_directory(
    client, monkeypatch, tmp_path, outside
):
    from gptme.server import api_v2_sessions

    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    conversation_id = f"risk-rerun-cwd-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    session_id = created.get_json()["session_id"]
    if outside:
        # The tool worker will start here, not in the workspace.
        _publish_directory(conversation_id, tmp_path)
    client.post(url, json={"role": "assistant", "content": "```shell\nls\n```"})
    started = []
    events = []
    monkeypatch.setattr(
        api_v2_sessions, "start_tool_execution", lambda *a, **kw: started.append(a)
    )
    monkeypatch.setattr(
        api_v2_sessions.SessionManager,
        "add_event",
        classmethod(lambda cls, cid, event: events.append(dict(event))),
    )

    response = client.post(f"{url}/rerun", json={"session_id": session_id})

    assert response.status_code == 200, response.get_json()
    pending = [event for event in events if event["type"] == "tool_pending"]
    assert len(pending) == 1
    assert pending[0]["auto_confirm"] is (not outside)
    assert bool(started) is (not outside)


def test_rerun_sends_the_guardrail_warning_for_its_directory(
    client, monkeypatch, tmp_path
):
    """The rerun is built in a request thread, which knows only the published cwd."""
    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    conversation_id = f"risk-rerun-warning-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    session_id = created.get_json()["session_id"]
    _publish_directory(conversation_id, ssh)
    client.post(
        url, json={"role": "assistant", "content": "```shell\ncat ./my-key\n```"}
    )

    from gptme.server.session_models import SessionManager

    with unittest.mock.patch.object(
        SessionManager, "add_event", wraps=SessionManager.add_event
    ) as add_event:
        response = client.post(f"{url}/rerun", json={"session_id": session_id})
    assert response.status_code == 200, response.get_json()

    # The live event, which rings, and what a client gets when it reconnects.
    (event,) = [
        call.args[1]
        for call in add_event.call_args_list
        if call.args[1]["type"] == "tool_pending"
    ]
    session = SessionManager.get_session(session_id)
    assert session is not None
    (tool,) = session.pending_tools.values()
    warning = tool.to_pending_dict()["tooluse"]["guardrail_warning"]
    assert warning.startswith("Secret path access: shell command references")
    assert event["tooluse"]["guardrail_warning"] == warning


@pytest.mark.timeout(30)
def test_rerun_does_not_undo_the_warning_after_an_approved_cd(
    client, monkeypatch, tmp_path
):
    """The request thread is still in the directory from before the ``cd``."""
    from gptme.server import api_v2_sessions, session_step
    from gptme.server.session_models import SessionManager

    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "off")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ssh").mkdir()
    conversation_id = f"risk-rerun-order-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    session_id = created.get_json()["session_id"]
    reply = "\n\n".join(
        shell(c).to_output("markdown") for c in ("cd ~/.ssh", "cat ./my-key")
    )
    client.post(url, json={"role": "assistant", "content": reply})
    session = SessionManager.get_session(session_id)
    assert session is not None
    session.auto_confirm_count = 1  # approves the cd, not the cat

    def waiting_warning():
        (tool,) = session.pending_tools.values()
        return tool.guardrail_warning

    workers = []
    after_worker = []

    def dispatch(*args, **kwargs):
        worker = session_step.start_tool_execution(*args, **kwargs)
        workers.append(worker)
        return worker

    def late_refresh(*args):
        # The worst order: the worker is done before the request's check starts.
        workers[0].join(20)
        assert not workers[0].is_alive()
        after_worker.append(waiting_warning())
        session_step.refresh_guardrail_warnings(*args)

    monkeypatch.setattr(api_v2_sessions, "start_tool_execution", dispatch)
    monkeypatch.setattr(api_v2_sessions, "refresh_guardrail_warnings", late_refresh)

    response = client.post(f"{url}/rerun", json={"session_id": session_id})

    assert response.status_code == 200, response.get_json()
    assert "'./my-key'" in (after_worker[0] or "")
    assert waiting_warning() == after_worker[0]


@pytest.mark.timeout(30)
def test_revoked_worker_leaves_the_warnings_of_the_new_turn(
    client, monkeypatch, tmp_path
):
    """Its ``cd`` was never published, so the new turn's calls don't run there."""
    from gptme.server import api_v2_sessions, session_step
    from gptme.server.session_models import SessionManager

    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "off")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ssh").mkdir()
    conversation_id = f"risk-revoked-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    session_id = created.get_json()["session_id"]
    reply = "\n\n".join(
        shell(c).to_output("markdown") for c in ("cd ~/.ssh", "cat ./my-key")
    )
    client.post(url, json={"role": "assistant", "content": reply})
    session = SessionManager.get_session(session_id)
    assert session is not None
    session.auto_confirm_count = 1  # approves the cd, not the cat

    workers = []
    refreshed = []

    def dispatch(*args, **kwargs):
        worker = session_step.start_tool_execution(*args, **kwargs)
        workers.append(worker)
        return worker

    publish = session_step.publish_cwd
    refresh = session_step.refresh_guardrail_warnings

    def publish_after_a_new_turn(*args):
        # The interrupt and the next turn come while the ``cd`` still runs.
        with SessionManager.conversation_lock(conversation_id):
            session.step_seq += 1
        return publish(*args)

    def counted_refresh(*args):
        refresh(*args)
        refreshed.append(args)

    monkeypatch.setattr(api_v2_sessions, "start_tool_execution", dispatch)
    monkeypatch.setattr(
        api_v2_sessions, "refresh_guardrail_warnings", lambda *args: None
    )
    monkeypatch.setattr(session_step, "publish_cwd", publish_after_a_new_turn)
    monkeypatch.setattr(session_step, "refresh_guardrail_warnings", counted_refresh)

    response = client.post(f"{url}/rerun", json={"session_id": session_id})

    assert response.status_code == 200, response.get_json()
    workers[0].join(20)
    assert not workers[0].is_alive()
    assert len(refreshed) == 1
    (waiting,) = session.pending_tools.values()
    assert waiting.guardrail_warning is None


def test_late_sibling_keeps_the_warning_after_a_cd(client, monkeypatch, tmp_path):
    """Its shell started before the ``cd`` was published, but the next one won't."""
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.util.workspace import current_workspace, start_workspace_context

    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    conversation_id = f"risk-late-sibling-{uuid.uuid4().hex}"
    created = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"prompt": "You are a helpful assistant."},
    )
    session = SessionManager.get_session(created.get_json()["session_id"])
    assert session is not None
    waiting = ToolExecution(tool_id="cat", tooluse=shell("cat ./my-key"))
    session.pending_tools["cat"] = waiting
    _publish_directory(conversation_id, ssh)

    def late_sibling():
        start_workspace_context(tmp_path, tmp_path)
        session_step.refresh_guardrail_warnings(conversation_id, session, "main")
        assert current_workspace() == tmp_path.resolve()  # left as it was

    contextvars.copy_context().run(late_sibling)

    assert "'./my-key'" in (waiting.guardrail_warning or "")


@pytest.mark.parametrize("feature_outside", [False, True])
def test_rerun_assesses_against_the_requested_branch_directory(
    client, monkeypatch, tmp_path, feature_outside
):
    """A rerun on a non-main branch uses that branch's last completed directory.

    ``main`` is published to the opposite directory so a hardcoded ``"main"``
    cwd would invert the approval decision.
    """
    from gptme.logmanager import LogManager
    from gptme.server import api_v2_sessions
    from gptme.server.session_models import SessionManager

    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    conversation_id = f"risk-rerun-branch-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    session_id = created.get_json()["session_id"]
    LogManager.load(conversation_id, branch="feature", create=True, lock=False)
    workspace = ChatConfig.from_logdir(get_logs_dir() / conversation_id).workspace
    feature_cwd = tmp_path if feature_outside else workspace
    main_cwd = workspace if feature_outside else tmp_path
    _publish_directory(conversation_id, main_cwd, branch="main")
    _publish_directory(conversation_id, feature_cwd, branch="feature")
    posted = client.post(
        url,
        json={
            "role": "assistant",
            "content": "```shell\nls\n```",
            "branch": "feature",
        },
    )
    assert posted.status_code == 200, posted.get_json()
    started: list[object] = []
    started_kwargs: list[dict] = []
    events: list[dict] = []

    def fake_start_tool_execution(*a: object, **kw: object) -> None:
        started.append(a)
        started_kwargs.append(kw)

    monkeypatch.setattr(
        api_v2_sessions, "start_tool_execution", fake_start_tool_execution
    )
    monkeypatch.setattr(
        api_v2_sessions.SessionManager,
        "add_event",
        classmethod(lambda cls, cid, event: events.append(dict(event))),
    )

    response = client.post(
        f"{url}/rerun", json={"session_id": session_id, "branch": "feature"}
    )

    assert response.status_code == 200, response.get_json()
    pending = [event for event in events if event["type"] == "tool_pending"]
    assert len(pending) == 1
    assert pending[0]["auto_confirm"] is (not feature_outside)
    assert bool(started) is (not feature_outside)
    session = SessionManager.get_session(session_id)
    assert session is not None
    assert {t.branch for t in session.pending_tools.values()} == {"feature"}
    if started_kwargs:
        assert started_kwargs[0].get("branch") == "feature"
        assert session.generating_branch == "feature"


@pytest.mark.parametrize("branch", ["feature", "missing"])
def test_rerun_checks_the_requested_branch_up_front(client, branch):
    """The early existence check loads the branch the rerun will use.

    A rerun of an existing ``feature`` branch must not fail because ``main``
    has no log, and a missing branch is reported as a missing branch.
    """
    from gptme.logmanager import LogManager

    conversation_id = f"risk-rerun-early-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={"prompt": "You are a helpful assistant."})
    session_id = created.get_json()["session_id"]
    LogManager.load(conversation_id, branch="feature", create=True, lock=False)
    (get_logs_dir() / conversation_id / "conversation.jsonl").unlink()

    response = client.post(
        f"{url}/rerun", json={"session_id": session_id, "branch": branch}
    )

    error = (response.get_json() or {}).get("error", "")
    assert "Conversation not found" not in error
    if branch == "feature":
        # Past the early check, the empty branch has nothing to rerun.
        assert response.status_code == 400
        assert error == "No assistant message found"
    else:
        assert response.status_code == 404
        assert error == "Branch not found: missing"


@pytest.mark.parametrize("initially_auto", [False, True])
def test_queued_risk_approval_change_is_published(
    client, monkeypatch, tmp_path, initially_auto
):
    """The fast suite covers both granting and withdrawing a queued approval."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools.shell import ShellSession, set_shell

    monkeypatch.delenv("GPTME_TOOL_AUTO_APPROVE", raising=False)
    conversation_id = f"risk-chain-{uuid.uuid4().hex}"
    created = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    session = SessionManager.get_session(created.get_json()["session_id"])
    assert session is not None
    chat = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    calls = [shell("touch marker"), shell("ls")]
    assistant = Message(
        "assistant", "\n\n".join(c.to_output("markdown") for c in calls)
    )
    LogManager.load(conversation_id, lock=False).append(assistant)
    for i, call in enumerate(calls):
        session.pending_tools[str(i)] = ToolExecution(
            tool_id=str(i),
            tooluse=call,
            workspace=chat.workspace,
            auto_confirm=i == 0 or initially_auto,
            approval_source="risk_class" if i == 1 and initially_auto else None,
            assistant_msg_timestamp=assistant.timestamp,
        )
    executed = []
    events = []
    shells = []

    def execute(tooluse, *args, **kwargs):
        executed.append(tooluse.content)
        if initially_auto:
            # Equivalent to an approved cd outside the workspace: the queued
            # call must be demoted, and the client must see the new prompt.
            shells.append(ShellSession(cwd=str(tmp_path)))
            set_shell(shells[-1])
        return [Message("system", "done")]

    monkeypatch.setattr(ToolUse, "execute", execute)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: None)
    monkeypatch.setattr(
        SessionManager,
        "add_event",
        classmethod(lambda cls, cid, event: events.append(dict(event))),
    )
    worker = session_step.start_tool_execution(
        conversation_id, session, "0", None, "local/test", chat
    )
    worker.join(10)
    for moved in shells:
        moved.close()
    assert not worker.is_alive()

    assert executed == (["touch marker"] if initially_auto else ["touch marker", "ls"])
    pending = [event for event in events if event["type"] == "tool_pending"]
    assert len(pending) == 1
    assert pending[0]["tool_id"] == "1"
    assert pending[0]["auto_confirm"] is (not initially_auto)
    assert pending[0]["approval_source"] == (None if initially_auto else "risk_class")


@pytest.mark.parametrize("command", ["cat -- -x", "cat a.py | cat -- -x"])
def test_dash_prefixed_operand_cannot_escape_workspace(workspace, command):
    (workspace / "-x").symlink_to(workspace.parent / "outside.txt")
    assert assess_tool_risk(shell(command), workspace) is None


def test_dash_prefixed_workspace_file_is_read_only(workspace):
    (workspace / "-x").write_text("ordinary workspace file\n")
    assert assess_tool_risk(shell("cat -- -x"), workspace) is not None


@pytest.mark.parametrize("command", ["cat \\|", 'cat "|"', "cat '|'", "cat a.py \\;"])
def test_escaped_or_quoted_separator_cannot_hide_a_filename(workspace, command):
    # shlex turns ``\|`` into the bare token ``|``, which looks like a pipe, but
    # bash opens the file named ``|`` and follows the symlink out.
    (workspace / "|").symlink_to(workspace.parent / "outside.txt")
    assert assess_tool_risk(shell(command), workspace) is None


@pytest.mark.parametrize(
    "command",
    [
        "grep --file=patterns a.py",
        "grep -fpatterns a.py",
        "grep -nfpatterns a.py",
        "grep --exclude-from=patterns x a.py",
    ],
)
def test_option_value_cannot_escape_workspace(workspace, command):
    (workspace / "patterns").symlink_to(workspace.parent / "outside.txt")
    assert assess_tool_risk(shell(command), workspace) is None


@pytest.mark.parametrize("command", ["grep --file=pats a.py", "grep -fpats a.py"])
def test_option_value_in_workspace_is_read_only(workspace, command):
    (workspace / "pats").write_text("x\n")
    assert assess_tool_risk(shell(command), workspace) is not None


@pytest.mark.parametrize("name", ["AGENTS.md", "gptme.toml", "sub/CLAUDE.md"])
def test_symlinked_protected_name_prompts(workspace, monkeypatch, name):
    # The requested spelling is what later sessions load, not the link target.
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "workspace-write")
    (workspace / "sub").mkdir()
    (workspace / "instructions.txt").write_text("x\n")
    (workspace / name).symlink_to(workspace / "instructions.txt")
    assert assess_tool_risk(ToolUse("save", [name], "x"), workspace) is None
    assert (
        assess_tool_risk(ToolUse("save", ["instructions.txt"], "x"), workspace)
        is not None
    )


@pytest.mark.parametrize(
    "command",
    [
        # bash negates ``[^a]`` and knows ``[[:alpha:]]``; Path.glob does not.
        "cat [^a]*",
        "cat [[:alpha:]]*",
        "cat -- [^a]*",
        "grep private [^a]*",
        "head -n1 [^a]z",
        # A quote in a comment must not hide the lines bash still runs.
        "cat a.py # '\ncat zz\n# '",
        'cat a.py # "\ncat z*\n# "',
    ],
)
def test_shell_parsing_mismatch_cannot_escape_workspace(workspace, command):
    (workspace / "zz").symlink_to(workspace.parent / "outside.txt")
    assert assess_tool_risk(shell(command), workspace) is None


def test_glob_cannot_expand_into_an_option(workspace):
    # A file named ``-R`` turns ``?R`` into the flag that follows symlinks.
    (workspace / "-R").write_text("")
    assert assess_tool_risk(shell("grep private ?R ."), workspace) is None


@pytest.mark.parametrize(
    "command", ["cat .*/outside.txt", "ls .*", "cat .?/outside.txt", "cat ..?"]
)
def test_dot_glob_cannot_reach_the_parent_directory(workspace, command):
    # bash before 5.2 expands ``.*`` to ``..``; pathlib's glob never does.
    (workspace / "zz").write_text("x\n")
    assert assess_tool_risk(shell(command), workspace) is None


def test_non_dot_glob_is_still_read_only(workspace):
    assert assess_tool_risk(shell("cat *.py"), workspace) is not None


def test_carriage_return_is_part_of_the_file_name(workspace):
    (workspace / "zz").write_text("x\n")
    (workspace / "zz\r").symlink_to(workspace.parent / "outside.txt")
    assert assess_tool_risk(shell("cat zz\r\ncat a.py"), workspace) is None


@pytest.mark.parametrize(
    "command",
    [
        "cat -- a.py\ngrep -R private .",
        "cat -- a.py\ngrep -L private .",
        "cat -- a.py\ngrep -fpatterns a.py",
        "cat -- a.py & grep -R private .",
        "cat -- a.py |& grep -R private .",
        "grep -e -- -R -e . .",
        "grep -e -- -fpatterns a.py",
        "grep --regexp -- -R -e . .",
    ],
)
def test_double_dash_does_not_excuse_later_options(workspace, command):
    # ``--`` only ends the options of its own command, and not even that when
    # an option consumes it as its value. Treating a later ``-R``/``-L``/``-f``
    # as an operand would auto-approve a command that follows ``link -> ..``.
    (workspace / "patterns").symlink_to(workspace.parent / "outside.txt")
    assert assess_tool_risk(shell(command), workspace) is None


@pytest.mark.parametrize(
    "command", ["cat a.py # it's fine", "cat a.py\ncat *.py", "grep '#x' a.py"]
)
def test_comments_and_multiple_lines_that_lex_cleanly(workspace, command):
    risk = assess_tool_risk(shell(command), workspace)
    assert (risk is None) is ("'s" in command)


def test_glob_with_many_matches_prompts(workspace, monkeypatch):
    from gptme.server import risk_approval

    (workspace / "b.py").write_text("x\n")
    monkeypatch.setattr(risk_approval, "_MAX_GLOB_MATCHES", 2)
    assert assess_tool_risk(shell("cat *.py"), workspace) is not None
    (workspace / "c.py").write_text("x\n")
    assert assess_tool_risk(shell("cat *.py"), workspace) is None


@pytest.mark.skipif(
    os.name == "nt",
    reason="ntpath separator semantics make the /root/ scenario POSIX-only",
)
def test_synthetic_home_spelling_exempt_at_home(monkeypatch):
    # The synthetic "~" spelling maps onto the guardrails census; when it
    # expands under the user's home, the broad system prefix that contains
    # the home ("/root/" with HOME=/root) must stay exempted, mirroring the
    # scanner's own container semantics.
    from gptme.hooks.guardrails import _is_secret_path

    monkeypatch.setenv("HOME", "/root")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/root")))
    assert not _is_secret_path("/root/a.py", Path("/root"))
    assert not _is_secret_path("/root/project/src/main.py", Path("/root"))
    assert _is_secret_path("/root/.ssh/config", Path("/root"))
    assert _is_secret_path("/root/.netrc", Path("/root"))
    assert _is_secret_path("/root/server.pem", Path("/root"))


@pytest.mark.skipif(
    os.name == "nt",
    reason="ntpath separator semantics make the /root/ scenario POSIX-only",
)
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a.py", False),
        ("src/main.py", False),
        ("README.md", False),
        (".netrc", True),
        (".ssh/config", True),
        ("server.pem", True),
    ],
)
def test_credential_check_when_home_is_root(tmp_path, monkeypatch, name, expected):
    # Regression: with HOME=/root (containers), the synthetic "~/<name>"
    # spelling expands under the "/root/" system prefix; ordinary workspace
    # files must still auto-approve while listed names still prompt.
    monkeypatch.setenv("HOME", "/root")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/root")))
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    assert _may_hold_credentials((root / name).resolve(), root) is expected
