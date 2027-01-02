import importlib
import io
import json
import os
import random
import time
import unittest.mock
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest
import tomlkit

from gptme.config import ChatConfig, MCPConfig
from gptme.llm.models import RECOMMENDED_MODELS, ModelMeta, get_default_model
from gptme.llm.validate import ApiKeyValidationStatus
from gptme.prompts import get_prompt
from gptme.tools import get_toolchain

# Skip if flask not installed
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

# Mark tests that require the server and add timeouts
pytestmark = [pytest.mark.timeout(10)]  # 10 second timeout for all tests

_TEST_SYSTEM_PROMPT = "You are an AI assistant for testing."


@pytest.fixture(autouse=True)
def _isolated_logs_home(tmp_path, monkeypatch):
    """Keep conversations created here out of the user's real logs dir.

    Without this, every ``create_conversation`` call left a
    ``test-server-v2-<randint>`` dir behind; once enough piled up, new random
    names collided and PUT returned 409 "Conversation already exists".
    """
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))


@pytest.fixture(autouse=True)
def _no_mcp_server_starts(monkeypatch):
    """Don't start the MCP servers that config tests only store.

    A config PATCH loads tools, which connects to every enabled MCP server.
    The servers here (``uvx mcp-search``, ``npx server.js``,
    ``https://mcp.example/sse``) would ask PyPI and npm for packages: without
    a network npm retries past the 10-second timeout (gptme/gptme#7587).
    No test in this file needs a real MCP connection.
    """
    from gptme.tools import mcp_adapter

    monkeypatch.setattr(mcp_adapter, "create_mcp_tools", lambda *a, **kw: [])


def create_conversation(client: FlaskClient, config: ChatConfig | None = None):
    """Create a V2 conversation with a session and optional config."""
    convname = f"test-server-v2-{random.randint(0, 1000000)}"

    # Create conversation with a custom system prompt
    json: dict[str, Any] = {
        "prompt": _TEST_SYSTEM_PROMPT,
    }

    if config:
        config_dict = config.to_dict()
        # Strip workspace from the serialized config: tests that pass a config
        # only care about model/tools/system_prompt, not the workspace; let the
        # server apply the isolated @log default instead of the test-runner cwd.
        config_dict.get("chat", {}).pop("workspace", None)
        json["config"] = config_dict

    response = client.put(
        f"/api/v2/conversations/{convname}",
        json=json,
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert "session_id" in data

    return {"conversation_id": convname, "session_id": data["session_id"]}


@pytest.fixture
def v2_conv(client: FlaskClient):
    """Create a V2 conversation with a session."""
    return create_conversation(client)


@pytest.fixture
def v2_conv_with_config(client: FlaskClient, config: ChatConfig):
    """Create a V2 conversation with a session and config."""
    return create_conversation(client, config)


def test_reconnect_identifies_latest_server_prompt(client: FlaskClient, v2_conv):
    """The browser may have missed a peer prompt while its stream was down."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.util.clock import isoformat_with_offset

    cid = v2_conv["conversation_id"]
    with LogManager.load(cid, lock=True) as manager:
        manager.append(Message("user", "Old browser prompt"))
        peer_prompt = Message("user", "New peer prompt")
        manager.append(peer_prompt)
        manager.append(Message("assistant", "Working on peer prompt"))
        manager.write()
    response = client.get(
        f"/api/v2/conversations/{cid}/events?session_id={v2_conv['session_id']}",
        buffered=False,
    )
    try:
        event = json.loads(
            next(response.iter_encoded()).decode().removeprefix("data: ")
        )
        assert event["latest_user_timestamp"] == isoformat_with_offset(
            peer_prompt.timestamp
        )
    finally:
        response.close()


def test_v2_api_root(client: FlaskClient, monkeypatch):
    """Test the V2 API root endpoint."""
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: None
    )

    response = client.get("/api/v2")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert "message" in data
    assert "gptme v2 API" in data["message"]
    assert data["capabilities"] == {
        "external_session_catalog": False,
        "external_session_transcript": False,
    }
    assert "provider_configured" in data


def test_start_tool_execution_streams_only_real_tool_output(
    v2_conv, client: FlaskClient, monkeypatch
):
    from gptme.message import Message
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.server.session_step import start_tool_execution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    tool_id = "tool-1"
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("shell", [], "echo hello", call_id="call-1"),
    )

    def fake_execute(self, log=None, workspace=None, on_result_message=None):
        pre_hook = Message("system", "pre hook chatter")
        actual_output = Message("system", "real tool output")
        post_hook = Message("system", "post hook chatter")
        yield pre_hook
        if on_result_message:
            on_result_message(actual_output)
        yield actual_output
        yield post_hook

    monkeypatch.setattr("gptme.tools.base.ToolUse.execute", fake_execute)
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "gptme.server.session_step._start_step_thread",
        lambda *args, **kwargs: None,
    )

    thread = start_tool_execution(
        conversation_id=conversation_id,
        session=session,
        tool_id=tool_id,
        edited_tooluse=None,
        model="openai/mock-model",
        chat_config=ChatConfig(),
    )
    thread.join(timeout=5)
    assert not thread.is_alive()

    tool_output_events = [e for e in session.events if e["type"] == "tool_output"]
    assert tool_output_events == [
        {
            "type": "tool_output",
            "tool_id": tool_id,
            "output": "real tool output",
        }
    ]

    response = client.get(f"/api/v2/conversations/{conversation_id}")
    assert response.status_code == 200
    messages = response.get_json()["log"]
    system_messages = [m["content"] for m in messages if m["role"] == "system"]
    assert "pre hook chatter" in system_messages
    assert "real tool output" in system_messages
    assert "post hook chatter" in system_messages


@pytest.mark.parametrize("call_id", [None, "call-failed"])
@pytest.mark.parametrize("progress", [False, True])
def test_start_tool_execution_reports_raising_tool_as_failed(
    v2_conv, client: FlaskClient, monkeypatch, call_id, progress
):
    """Even a tool that yielded progress before raising completes as failed."""
    from gptme.message import Message
    from gptme.server.api_v2_common import ToolCompleteEvent
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.server.session_step import start_tool_execution
    from gptme.tools.base import ToolSpec, ToolUse

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None
    error = "Error executing tool 'test_tool': boom"

    def partial_result():
        yield Message("system", "starting")
        raise RuntimeError("boom")

    def execute(code, args, kwargs):
        if progress:
            return partial_result()
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "gptme.tools.get_tool",
        lambda name: ToolSpec(name="test_tool", desc="test", execute=execute),
    )
    monkeypatch.setattr("gptme.hooks.trigger_hook", lambda hook_type, data: [])
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment", lambda **kw: None
    )
    continuation = unittest.mock.Mock()
    monkeypatch.setattr("gptme.server.session_step._start_step_thread", continuation)
    tool_exec = ToolExecution(
        tool_id="tool-failed", tooluse=ToolUse("test_tool", [], None, call_id=call_id)
    )
    session.pending_tools[tool_exec.tool_id] = tool_exec

    thread = start_tool_execution(
        conversation_id,
        session,
        tool_exec.tool_id,
        None,
        "openai/mock-model",
        ChatConfig(),
    )
    thread.join(timeout=5)
    assert not thread.is_alive()
    expected_output = [error]
    if progress and call_id is None:
        expected_output.insert(0, "starting")
    assert [e for e in session.events if e["type"] == "tool_output"] == [
        {"type": "tool_output", "tool_id": tool_exec.tool_id, "output": output}
        for output in expected_output
    ]
    complete = [
        cast(ToolCompleteEvent, e)
        for e in session.events
        if e["type"] == "tool_complete"
    ]
    assert len(complete) == 1
    assert complete[0]["success"] is False
    assert complete[0]["status"] == "failed"
    assert tool_exec.status.value == "failed"
    response = client.get(f"/api/v2/conversations/{conversation_id}")
    messages = response.get_json()["log"]
    results = [m for m in messages if m["content"] == error]
    assert len(results) == 1
    assert results[0].get("call_id") == call_id
    assert continuation.call_count == 1
    assert not session.pending_tools


def test_confirmed_tool_runs_in_conversation_workspace(v2_conv, tmp_path, monkeypatch):
    """Manually confirmed tools resolve relative paths in chat_config.workspace."""
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.server.session_step import start_tool_execution
    from gptme.tools import ToolUse
    from gptme.tools.base import current_workspace

    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None
    workspace = tmp_path / "conv-workspace"
    workspace.mkdir()
    tool_id = "tool-ws"
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("shell", [], "echo hi", call_id="call-ws"),
    )

    seen: list[Path] = []

    def fake_execute(self, log=None, workspace=None, on_result_message=None):
        seen.append(current_workspace())
        return iter(())

    monkeypatch.setattr("gptme.tools.base.ToolUse.execute", fake_execute)
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "gptme.server.session_step._start_step_thread",
        lambda *args, **kwargs: None,
    )

    thread = start_tool_execution(
        conversation_id=v2_conv["conversation_id"],
        session=session,
        tool_id=tool_id,
        edited_tooluse=None,
        model="openai/mock-model",
        chat_config=ChatConfig(workspace=workspace),
    )
    thread.join(timeout=5)
    assert seen == [workspace.resolve()]


@pytest.mark.parametrize("call_id", [None, "call-denied"])
@pytest.mark.parametrize("denied", [True, False])
def test_start_tool_execution_reports_policy_denial(
    v2_conv, client: FlaskClient, monkeypatch, call_id, denied
):
    """A policy denial is streamed and completed as denied, not successful."""
    from gptme.hooks import HookType
    from gptme.message import Message
    from gptme.server.api_v2_common import ToolCompleteEvent
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.server.session_step import start_tool_execution
    from gptme.tools.base import ToolSpec, ToolUse

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None
    executed = []
    hooks_seen = []
    output = "Tool execution denied: blocked by policy"

    def execute(code, args, kwargs):
        executed.append(True)
        # Identical text from a real tool must not be mistaken for a denial.
        yield Message("system", output)

    def hook(hook_type, data):
        hooks_seen.append(hook_type)
        if hook_type == HookType.TOOL_EXECUTE_PRE:
            if denied:
                data.deny("blocked by policy")
            return [Message("system", "pre hook chatter")]
        return []

    monkeypatch.setattr(
        "gptme.tools.get_tool",
        lambda name: ToolSpec(name="test_tool", desc="test", execute=execute),
    )
    monkeypatch.setattr("gptme.hooks.trigger_hook", hook)
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment", lambda **kw: None
    )
    continuation = unittest.mock.Mock()
    monkeypatch.setattr("gptme.server.session_step._start_step_thread", continuation)
    tool_exec = ToolExecution(
        tool_id="tool-denied", tooluse=ToolUse("test_tool", [], None, call_id=call_id)
    )
    session.pending_tools[tool_exec.tool_id] = tool_exec

    thread = start_tool_execution(
        conversation_id,
        session,
        tool_exec.tool_id,
        None,
        "openai/mock-model",
        ChatConfig(),
    )
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert executed == ([] if denied else [True])
    assert (HookType.TOOL_EXECUTE_POST in hooks_seen) is not denied
    assert [e for e in session.events if e["type"] == "tool_output"] == [
        {"type": "tool_output", "tool_id": tool_exec.tool_id, "output": output}
    ]
    complete = [
        cast(ToolCompleteEvent, e)
        for e in session.events
        if e["type"] == "tool_complete"
    ]
    assert len(complete) == 1
    assert complete[0]["success"] is not denied
    assert complete[0]["status"] == ("denied" if denied else "completed")
    assert tool_exec.status.value == complete[0]["status"]
    response = client.get(f"/api/v2/conversations/{conversation_id}")
    messages = response.get_json()["log"]
    results = [m for m in messages if m["content"] == output]
    assert len(results) == 1
    assert results[0].get("call_id") == call_id
    assert continuation.call_count == 1
    assert not session.pending_tools
    assert not session._executing_tools


def test_start_tool_execution_uses_branch_for_reload_and_continuation(
    v2_conv, client: FlaskClient, monkeypatch
):
    """Tool execution must reload from and continue on the branch used by /step.

    Regression: execute_tool_thread always loaded from "main" (the default),
    so tool execution on a non-main branch would read the wrong conversation
    state and start the continuation step on the wrong branch.
    """
    import gptme.server.session_step as _step_mod
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.server.session_step import start_tool_execution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    tool_id = "tool-branch-test"
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("shell", [], "echo hi", call_id="call-branch-1"),
    )

    # Track which branch LogManager.load was called with inside execute_tool_thread.
    # Always delegate to the real "main" branch (which exists) so tool execution
    # doesn't fail on a missing branch file — the test only cares that the
    # branch argument is forwarded correctly, not that the branch file exists.
    load_calls: list[dict] = []
    _real_load = LogManager.load.__func__  # type: ignore[attr-defined]

    @classmethod  # type: ignore[misc]
    def _recording_load(cls, logdir, branch="main", **kwargs):
        load_calls.append({"logdir": str(logdir), "branch": branch})
        # Always load from "main" so the thread can proceed even when the
        # requested branch file doesn't exist in the test conversation.
        return _real_load(cls, logdir, branch="main", **kwargs)

    monkeypatch.setattr(LogManager, "load", _recording_load)

    step_thread_calls: list[dict] = []

    def _recording_start_step_thread(*args, **kwargs):
        step_thread_calls.append(kwargs)
        return

    monkeypatch.setattr(_step_mod, "_start_step_thread", _recording_start_step_thread)
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment",
        lambda **kw: None,
    )

    from gptme.message import Message

    def fake_execute(self, log=None, workspace=None, on_result_message=None):
        yield Message("system", "ok")

    monkeypatch.setattr("gptme.tools.base.ToolUse.execute", fake_execute)

    thread = start_tool_execution(
        conversation_id=conversation_id,
        session=session,
        tool_id=tool_id,
        edited_tooluse=None,
        model="openai/mock-model",
        chat_config=ChatConfig(),
        branch="feature-branch",
    )
    thread.join(timeout=5)
    assert not thread.is_alive()

    # execute_tool_thread must forward the branch when reloading the conversation.
    conv_load_branches = [
        c["branch"] for c in load_calls if conversation_id in c["logdir"]
    ]
    assert conv_load_branches, "LogManager.load was never called for the conversation"
    assert all(b == "feature-branch" for b in conv_load_branches), (
        f"Expected reload on 'feature-branch', got: {conv_load_branches}"
    )

    # The continuation step must also be started on the same branch.
    assert step_thread_calls, "_start_step_thread was never called"
    assert step_thread_calls[0].get("branch") == "feature-branch", (
        f"Continuation step used branch {step_thread_calls[0].get('branch')!r},"
        " expected 'feature-branch'"
    )


def test_server_tool_worker_binds_shell_job_branch(v2_conv, monkeypatch) -> None:
    """The real server worker binds a matching LogManager before shell execution."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.server.session_step import start_tool_execution
    from gptme.tools import ToolUse
    from gptme.tools import shell_background as sb

    cid = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None
    # Create the branch on disk; do not mock LogManager.load or its context binding.
    manager = LogManager.load(cid, branch="feature", create=True, lock=False)
    manager.write()
    session.pending_tools["branch-job"] = ToolExecution(
        tool_id="branch-job", tooluse=ToolUse("shell", [], "printf done")
    )
    observed = []

    def execute(self, **kwargs):
        job = sb.register_background_job("printf done", unittest.mock.Mock())
        observed.append((job.conversation_id, job.branch))
        yield Message("system", "registered")

    monkeypatch.setattr(ToolUse, "execute", execute)
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment", lambda **kw: None
    )
    monkeypatch.setattr(
        "gptme.server.session_step._start_step_thread", unittest.mock.Mock()
    )
    try:
        thread = start_tool_execution(
            cid,
            session,
            "branch-job",
            None,
            "openai/mock-model",
            ChatConfig(),
            branch="feature",
        )
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert observed == [(cid, "feature")]
    finally:
        sb.reset_background_jobs(cid, all_conversations=False)


def test_session_list_names_the_start_of_a_running_command(
    v2_conv, client: FlaskClient, monkeypatch
):
    """A host may put the machine to sleep; it has to see that a command runs."""
    from gptme.tools import shell_background as sb

    cid = v2_conv["conversation_id"]

    def running_job_since():
        rows = client.get("/api/v2/sessions").get_json()
        return next(r for r in rows if r["conversation_id"] == cid)["running_job_since"]

    assert running_job_since() is None
    monkeypatch.setattr(sb, "_current_conversation_id", lambda: cid)
    try:
        job = sb.start_background_job("sleep 60")
        since = datetime.fromisoformat(running_job_since())
        assert since.timestamp() == pytest.approx(job.start_time, abs=0.001)
        job.kill()
        assert running_job_since() is None
    finally:
        sb.reset_background_jobs(cid, all_conversations=False)


def test_conversation_says_that_a_background_command_runs(
    v2_conv, client: FlaskClient, monkeypatch
):
    """Idle after "waiting for the job" must not read the same as done."""
    from gptme.tools import shell_background as sb

    cid = v2_conv["conversation_id"]
    url = f"/api/v2/conversations/{cid}?limit=1"

    first = client.get(url)
    assert first.get_json()["session"]["running_job_since"] is None
    monkeypatch.setattr(sb, "_current_conversation_id", lambda: cid)
    try:
        job = sb.start_background_job("sleep 60")
        # The log didn't change, so a cached answer must not hide the job.
        second = client.get(url, headers={"If-None-Match": first.headers["ETag"]})
        assert second.status_code == 200
        since = datetime.fromisoformat(
            second.get_json()["session"]["running_job_since"]
        )
        assert since.timestamp() == pytest.approx(job.start_time, abs=0.001)
        job.kill()
        assert client.get(url).get_json()["session"]["running_job_since"] is None
    finally:
        sb.reset_background_jobs(cid, all_conversations=False)


def test_v2_api_root_provider_configured(client: FlaskClient, monkeypatch):
    """provider_configured reflects whether get_default_model() returns a model."""
    from gptme.llm.models.types import ModelMeta

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: None
    )

    # No model configured → provider_configured should be False
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: None)
    response = client.get("/api/v2")
    data = response.get_json()
    assert data["provider_configured"] is False

    # Model configured → provider_configured should be True
    fake_model = ModelMeta(
        model="test-model",
        provider="anthropic",
        context=10000,
        max_output=1000,
    )
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: fake_model)
    response = client.get("/api/v2")
    data = response.get_json()
    assert data["provider_configured"] is True


def test_webui_deploy_status_disabled(client: FlaskClient, monkeypatch):
    """The web UI deploy endpoint reports disabled state by default."""
    monkeypatch.delenv("GPTME_WEBUI_ENABLE_DEV_DEPLOY", raising=False)
    monkeypatch.delenv("GPTME_WEBUI_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GPTME_WEBUI_DEPLOY_WORKFLOW", raising=False)

    response = client.get("/api/v2/dev/deploy-staging")

    assert response.status_code == 200
    data = response.get_json()
    assert data["enabled"] is False
    assert data["configured"] is False
    assert data["repository"] == "gptme/gptme"
    assert data["workflow"] == ""


def test_webui_deploy_trigger_disabled(client: FlaskClient, monkeypatch):
    """The deploy trigger fails closed until explicitly enabled."""
    monkeypatch.delenv("GPTME_WEBUI_ENABLE_DEV_DEPLOY", raising=False)

    response = client.post("/api/v2/dev/deploy-staging", json={})

    assert response.status_code == 403
    data = response.get_json()
    assert "disabled" in data["error"]


def test_webui_deploy_trigger_requires_workflow(client: FlaskClient, monkeypatch):
    """Enabled deploy trigger still requires an explicit workflow name."""
    monkeypatch.setenv("GPTME_WEBUI_ENABLE_DEV_DEPLOY", "true")
    monkeypatch.setenv("GPTME_WEBUI_GITHUB_TOKEN", "test-token")
    monkeypatch.delenv("GPTME_WEBUI_DEPLOY_WORKFLOW", raising=False)

    response = client.post("/api/v2/dev/deploy-staging", json={})

    assert response.status_code == 503
    data = response.get_json()
    assert "WORKFLOW" in data["error"]


def test_webui_deploy_trigger_dispatches_workflow(client: FlaskClient, monkeypatch):
    """The deploy trigger posts workflow_dispatch to GitHub when configured."""
    captured = {}

    class FakeResponse:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["authorization"] = request.headers["Authorization"]
        return FakeResponse()

    monkeypatch.setenv("GPTME_WEBUI_ENABLE_DEV_DEPLOY", "true")
    monkeypatch.setenv("GPTME_WEBUI_GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("GPTME_WEBUI_DEPLOY_REPOSITORY", "gptme/web ui#preview")
    monkeypatch.setenv("GPTME_WEBUI_DEPLOY_WORKFLOW", "webui-staging.yml")
    monkeypatch.setenv("GPTME_WEBUI_DEPLOY_REF", "master")
    monkeypatch.setenv("GPTME_WEBUI_DEPLOY_INPUTS_JSON", '{"environment":"staging"}')
    monkeypatch.setattr("gptme.server.api_v2.urllib.request.urlopen", fake_urlopen)

    response = client.post("/api/v2/dev/deploy-staging", json={})

    assert response.status_code == 202
    data = response.get_json()
    assert data["status"] == "queued"
    assert data["workflow"] == "webui-staging.yml"
    assert captured == {
        "url": "https://api.github.com/repos/gptme/web%20ui%23preview/actions/workflows/webui-staging.yml/dispatches",
        "timeout": 20,
        "payload": {"ref": "master", "inputs": {"environment": "staging"}},
        "authorization": "Bearer test-token",
    }


def stub_key_validation(
    monkeypatch,
    *,
    status: str = "VALID",
    message: str = "",
):
    """Stand in for the live provider call /api/v2/user/api-key makes.

    The endpoint checks the key with the provider before persisting it, so
    every save test has to say what the provider would answer. ``status`` is
    one of the ``ApiKeyValidationStatus`` values: VALID (default), INVALID
    (block the save), or UNREACHABLE (save but warn).
    Patch at the api_v2 import site so the function uses the stub.
    """
    from gptme.llm.validate import ApiKeyValidationStatus
    from gptme.server.session_models import SessionManager

    validation_status = ApiKeyValidationStatus[status]
    monkeypatch.setattr(
        "gptme.server.api_v2.validate_api_key_status",
        lambda api_key, provider, timeout=10: (validation_status, message),
    )
    # A saved key also sets up the running server; don't keep a client with a fake key.
    monkeypatch.setattr("gptme.llm.init_llm", lambda provider: None)
    monkeypatch.setattr("gptme.server.api_v2.rebuild_client", lambda provider: None)
    # Saving a model changes the server default, a class attribute: put it back afterwards.
    monkeypatch.setattr(
        SessionManager,
        "_server_default_model_full",
        SessionManager._server_default_model_full,
    )


@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        ({"model": "openai/gpt-5.6-terra"}, "openai/gpt-5.6-terra"),
        ({}, "openai/" + RECOMMENDED_MODELS["openai"]),
    ],
)
def test_v2_user_api_key_gives_a_keyless_server_its_provider(
    tmp_path, monkeypatch, sent, expected
):
    """A server started without any key works after one is saved, without a restart."""
    import gptme.config.user as user_mod
    from gptme.llm.models.resolution import _default_model_var
    from gptme.server.app import create_app
    from gptme.server.session_models import SessionManager

    config_file = tmp_path / "config.toml"
    config_file.write_text('[models]\ndefault = "anthropic/claude-sonnet-5-5"\n')
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("MODEL", "")
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    stub_key_validation(monkeypatch)
    before = SessionManager._server_default_model_full
    token = _default_model_var.set(None)
    try:
        client = create_app().test_client()
        assert client.get("/api/v2").get_json()["provider_configured"] is False

        response = client.post(
            "/api/v2/user/api-key",
            json={"provider": "openai", "api_key": "sk-test", **sent},
        )
        assert response.get_json()["restart_required"] is False

        # Later requests arrive in a context of their own.
        _default_model_var.set(None)
        assert client.get("/api/v2").get_json()["provider_configured"] is True
        assert client.application.config["SERVER_DEFAULT_MODEL"].full == expected
        # The next start must choose the same, whatever [models].default said before.
        saved = tomlkit.loads(config_file.read_text()).unwrap()
        assert saved["models"]["default"] == expected
    finally:
        _default_model_var.reset(token)
        SessionManager.set_server_default_model(before)


@pytest.mark.parametrize("prefixed_key", ["", "sk-from-the-shell"])
@pytest.mark.parametrize("provider", ["deepseek", "anthropic"])
def test_v2_user_api_key_replaces_the_key_in_use(
    client: FlaskClient, tmp_path, monkeypatch, provider, prefixed_key
):
    """Swapping a key must reach a client that was already built with the old one."""
    import gptme.config.user as user_mod
    from gptme.llm import llm_anthropic, llm_openai

    monkeypatch.setattr(user_mod, "config_path", str(tmp_path / "config.toml"))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "")
    monkeypatch.setenv(f"GPTME_{provider.upper()}_API_KEY", prefixed_key)
    monkeypatch.setenv("LLM_PROXY_URL", "")
    monkeypatch.setenv("LLM_PROXY_API_KEY", "")
    monkeypatch.setattr(llm_openai, "clients", dict(llm_openai.clients))
    monkeypatch.setattr(llm_anthropic, "_anthropic", None)
    monkeypatch.setattr(llm_anthropic, "_is_proxy", False)

    for key in ("sk-first", "sk-second"):
        response = client.post(
            "/api/v2/user/api-key",
            json={"provider": provider, "api_key": key, "skip_validation": True},
        )
        assert response.get_json()["restart_required"] is False
        used = (
            llm_anthropic.get_client()
            if provider == "anthropic"
            else llm_openai.get_client(provider)
        )
        assert used is not None
        assert used.api_key == key


def test_v2_user_api_key_says_when_a_restart_is_needed(
    client: FlaskClient, tmp_path, monkeypatch
):
    import gptme.config.user as user_mod

    monkeypatch.setattr(user_mod, "config_path", str(tmp_path / "config.toml"))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("MODEL", "")
    stub_key_validation(monkeypatch)

    def fail(provider):
        raise RuntimeError("no client")

    monkeypatch.setattr("gptme.llm.init_llm", fail)
    response = client.post(
        "/api/v2/user/api-key",
        json={
            "provider": "openai",
            "api_key": "sk-test",
            "model": "openai/gpt-5.6-terra",
        },
    )
    assert response.status_code == 200
    assert response.get_json()["restart_required"] is True


def test_v2_user_api_key_persists_env_entry(client: FlaskClient, tmp_path, monkeypatch):
    """Saving an API key should write the provider env var into user config."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stub_key_validation(monkeypatch)

    response = client.post(
        "/api/v2/user/api-key",
        json={
            "provider": "anthropic",
            "api_key": "  sk-ant-test-key  ",
            "skip_validation": True,
        },
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data == {
        "status": "ok",
        "provider": "anthropic",
        "env_var": "ANTHROPIC_API_KEY",
        "restart_required": False,
    }

    local_file = tmp_path / "config.local.toml"
    saved = tomlkit.loads(local_file.read_text()).unwrap()
    assert saved["env"]["ANTHROPIC_API_KEY"] == "sk-ant-test-key"


def test_v2_user_api_key_applies_to_env_immediately(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Saving an API key should apply it to os.environ immediately (no restart needed)."""
    import os

    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stub_key_validation(monkeypatch)

    response = client.post(
        "/api/v2/user/api-key",
        json={
            "provider": "anthropic",
            "api_key": "sk-ant-live-key",
            "skip_validation": True,
        },
    )

    assert response.status_code == 200
    assert response.get_json()["restart_required"] is False
    assert os.environ.get("ANTHROPIC_API_KEY") == "sk-ant-live-key"


def test_v2_user_api_key_persists_default_model(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Saving an API key may also persist the selected default model."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("MODEL", raising=False)
    stub_key_validation(monkeypatch)

    response = client.post(
        "/api/v2/user/api-key",
        json={
            "provider": "anthropic",
            "api_key": "sk-ant-test-key",
            "model": "anthropic/claude-sonnet-4-7",
            "skip_validation": True,
        },
    )

    assert response.status_code == 200
    local_file = tmp_path / "config.local.toml"
    saved = tomlkit.loads(local_file.read_text()).unwrap()
    assert saved["env"]["ANTHROPIC_API_KEY"] == "sk-ant-test-key"
    assert saved["env"]["MODEL"] == "anthropic/claude-sonnet-4-7"


def test_v2_user_api_key_rejects_model_provider_mismatch(client: FlaskClient):
    response = client.post(
        "/api/v2/user/api-key",
        json={
            "provider": "anthropic",
            "api_key": "sk-ant-test-key",
            "model": "openai/gpt-4.1",
        },
    )

    assert response.status_code == 400
    data = response.get_json()
    assert data == {"error": "Model openai/gpt-4.1 does not match provider anthropic"}


def test_v2_user_api_key_rejects_invalid_key(
    client: FlaskClient, tmp_path, monkeypatch
):
    """A key the provider rejects must not be persisted or applied."""
    import os

    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stub_key_validation(
        monkeypatch,
        status="INVALID",
        message="Invalid API key. Please check your key and try again.",
    )

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "anthropic", "api_key": "sk-ant-bad-key"},
    )

    assert response.status_code == 422
    assert response.get_json() == {
        "error": "Invalid API key. Please check your key and try again."
    }
    assert not (tmp_path / "config.local.toml").exists()
    assert os.environ.get("ANTHROPIC_API_KEY") is None


def test_v2_user_api_key_saves_when_validation_is_non_fatal(
    client: FlaskClient, tmp_path, monkeypatch
):
    """A key the validator calls valid is saved even when it carries a message.

    `validate_api_key` returns (True, message) for a working key whose account has
    hit a quota. That is a valid key and must still save; the response shape is
    unchanged.
    """
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stub_key_validation(
        monkeypatch, message="API quota exhausted — credit balance too low"
    )

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "anthropic", "api_key": "sk-ant-out-of-credit"},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["provider"] == "anthropic"
    assert data["env_var"] == "ANTHROPIC_API_KEY"
    assert data["restart_required"] is False

    saved = tomlkit.loads((tmp_path / "config.local.toml").read_text()).unwrap()
    assert saved["env"]["ANTHROPIC_API_KEY"] == "sk-ant-out-of-credit"


def test_v2_user_api_key_unreachable_warns_but_saves(
    client: FlaskClient, tmp_path, monkeypatch
):
    """An unreachable provider must not block the save; it returns a warning."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stub_key_validation(
        monkeypatch,
        status="UNREACHABLE",
        message="Request timed out. Please check your network connection.",
    )

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "anthropic", "api_key": "sk-ant-live-key"},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["warning"] == "Request timed out. Please check your network connection."

    saved = tomlkit.loads((tmp_path / "config.local.toml").read_text()).unwrap()
    assert saved["env"]["ANTHROPIC_API_KEY"] == "sk-ant-live-key"


def test_v2_user_api_key_rejects_unknown_provider(client: FlaskClient):
    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "bogus", "api_key": "sk-test"},
    )

    assert response.status_code == 400
    data = response.get_json()
    assert data == {"error": "Unknown provider: bogus"}


def test_v2_user_api_key_rejects_invalid_key_via_provider(
    client: FlaskClient, tmp_path, monkeypatch
):
    """An invalid provider key should return 422 before persisting anything."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "gptme.server.api_v2.validate_api_key_status",
        lambda key, provider, **kw: (
            ApiKeyValidationStatus.INVALID,
            "Invalid API key. Please check your key and try again.",
        ),
    )

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "anthropic", "api_key": "sk-ant-INVALID"},
    )

    assert response.status_code == 422
    data = response.get_json()
    assert "error" in data
    assert "Invalid API key" in data["error"]

    # Nothing should have been written to disk
    local_file = tmp_path / "config.local.toml"
    assert not local_file.exists()


def test_v2_user_api_key_handles_validator_exception(
    client: FlaskClient, tmp_path, monkeypatch
):
    """An unexpected validator exception should return 502 without persisting the key."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)

    def raise_provider_error(key, provider, timeout=10):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(
        "gptme.server.api_v2.validate_api_key_status", raise_provider_error
    )

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "anthropic", "api_key": "sk-ant-test"},
    )

    assert response.status_code == 502
    assert response.get_json() == {"error": "Provider validation failed"}
    assert not (tmp_path / "config.local.toml").exists()


def test_v2_user_api_key_accepts_valid_key_via_provider(
    client: FlaskClient, tmp_path, monkeypatch
):
    """A key that passes live validation should be persisted normally."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "gptme.server.api_v2.validate_api_key_status",
        lambda key, provider, **kw: (ApiKeyValidationStatus.VALID, ""),
    )

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "anthropic", "api_key": "sk-ant-VALID"},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert "warning" not in data or data["warning"] is None

    local_file = tmp_path / "config.local.toml"
    saved = tomlkit.loads(local_file.read_text()).unwrap()
    assert saved["env"]["ANTHROPIC_API_KEY"] == "sk-ant-VALID"


def test_v2_user_api_key_warns_on_quota_exhausted(
    client: FlaskClient, tmp_path, monkeypatch
):
    """A valid but quota-exhausted key should be saved with a warning in the response."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "gptme.server.api_v2.validate_api_key_status",
        lambda key, provider, **kw: (
            ApiKeyValidationStatus.VALID,
            "API quota exhausted — resets in 3 days",
        ),
    )

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "anthropic", "api_key": "sk-ant-QUOTA"},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data.get("warning") is not None
    assert "quota" in data["warning"].lower() or "exhausted" in data["warning"].lower()


def test_v2_user_api_key_azure_surfaces_no_validation_warning(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Azure keys are accepted but a warning must surface — validation is a no-op there."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)

    response = client.post(
        "/api/v2/user/api-key",
        json={"provider": "azure", "api_key": "garbage-azure-key"},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    # Key is accepted, but a warning must be present so the UI can inform the user
    assert data.get("warning") is not None
    assert data["warning"] != ""


def test_v2_user_api_key_skip_validation_bypasses_live_check(
    client: FlaskClient, tmp_path, monkeypatch
):
    """skip_validation=True should persist the key without calling the live validator."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    called = []

    def fake_validate(key, provider, **kw):
        called.append((key, provider))
        return (
            ApiKeyValidationStatus.INVALID,
            "Invalid API key",
        )  # would fail if called

    monkeypatch.setattr("gptme.server.api_v2.validate_api_key_status", fake_validate)
    monkeypatch.setattr("gptme.server.api_v2.rebuild_client", lambda provider: None)
    monkeypatch.setattr("gptme.llm.init_llm", lambda provider: None)

    response = client.post(
        "/api/v2/user/api-key",
        json={
            "provider": "anthropic",
            "api_key": "sk-ant-ANY",
            "skip_validation": True,
        },
    )

    assert response.status_code == 200
    assert called == []  # validator was never invoked


def test_v2_user_default_model_persists_and_applies(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Saving a default model should write [models].default and update runtime state."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    applied: dict[str, ModelMeta] = {}
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    monkeypatch.setattr("gptme.llm.init_llm", lambda provider: None)
    monkeypatch.setattr(
        "gptme.server.api_v2.set_default_model",
        lambda model: applied.setdefault("model", model),
    )

    response = client.post(
        "/api/v2/user/default-model",
        json={"model": "anthropic/claude-sonnet-4-7"},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data == {
        "status": "ok",
        "model": "anthropic/claude-sonnet-4-7",
        "restart_required": False,
    }

    saved = tomlkit.loads(config_file.read_text()).unwrap()
    assert saved["models"]["default"] == "anthropic/claude-sonnet-4-7"
    assert applied["model"].full == "anthropic/claude-sonnet-4-7"


def test_v2_user_default_model_rejects_unqualified_model(client: FlaskClient):
    response = client.post(
        "/api/v2/user/default-model",
        json={"model": "anthropic"},
    )

    assert response.status_code == 400
    data = response.get_json()
    assert data == {"error": "model must be fully qualified as provider/model"}


def test_v2_user_config_file_get_reads_raw_toml(
    client: FlaskClient, tmp_path, monkeypatch
):
    """GET /api/v2/user/config-file should return the raw main config.toml text."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    config_file.write_text('[env]\nMODEL = "anthropic/claude-sonnet-4-7"\n')
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    response = client.get("/api/v2/user/config-file")

    assert response.status_code == 200
    data = response.get_json()
    assert data["content"] == '[env]\nMODEL = "anthropic/claude-sonnet-4-7"\n'
    assert data["path"] == str(config_file)
    assert data["write_target"] == str(config_file)
    assert data["local_config_exists"] is False


def test_v2_user_config_file_get_creates_missing_config(
    client: FlaskClient, tmp_path, monkeypatch
):
    """GET should create the default config.toml when the file is missing."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    response = client.get("/api/v2/user/config-file")

    assert response.status_code == 200
    assert config_file.exists()
    assert response.get_json()["content"] == config_file.read_text()


def test_v2_user_config_file_put_validates_and_writes_toml(
    client: FlaskClient, tmp_path, monkeypatch
):
    """PUT /api/v2/user/config-file should reject bad TOML and write valid TOML."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    reload_calls: list[str] = []
    config_file.write_text('[env]\nMODEL = "old/model"\n')
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr(
        "gptme.config.core.reload_config", lambda: reload_calls.append("reload")
    )

    invalid_response = client.put(
        "/api/v2/user/config-file",
        json={"content": "[env\nMODEL = broken"},
    )
    assert invalid_response.status_code == 400
    assert "Invalid TOML" in invalid_response.get_json()["error"]
    assert config_file.read_text() == '[env]\nMODEL = "old/model"\n'

    valid_content = '[env]\nMODEL = "anthropic/claude-sonnet-4-7"\n'
    response = client.put(
        "/api/v2/user/config-file",
        json={"content": valid_content},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["content"] == valid_content
    assert config_file.read_text() == valid_content
    assert reload_calls == ["reload"]


def test_v2_user_config_file_patch_updates_dotted_key(
    client: FlaskClient, tmp_path, monkeypatch
):
    """PATCH /api/v2/user/config-file should persist one dotted key."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    response = client.patch(
        "/api/v2/user/config-file",
        json={
            "key": "env.MODEL",
            "value": "anthropic/claude-sonnet-4-7",
            "reload": False,
        },
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["key"] == "env.MODEL"
    saved = tomlkit.loads(config_file.read_text()).unwrap()
    assert saved["env"]["MODEL"] == "anthropic/claude-sonnet-4-7"


def test_v2_user_config_file_patch_preserves_boolean_value(
    client: FlaskClient, tmp_path, monkeypatch
):
    """PATCH /api/v2/user/config-file should preserve non-string JSON scalars."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    response = client.patch(
        "/api/v2/user/config-file",
        json={
            "key": "lessons.enabled",
            "value": True,
            "reload": False,
        },
    )

    assert response.status_code == 200
    saved = tomlkit.loads(config_file.read_text()).unwrap()
    assert saved["lessons"]["enabled"] is True


def test_v2_user_config_file_patch_rejects_invalid_key(client: FlaskClient):
    response = client.patch(
        "/api/v2/user/config-file",
        json={"key": "env..MODEL", "value": "anthropic/claude-sonnet-4-7"},
    )

    assert response.status_code == 400
    assert "dotted path" in response.get_json()["error"]


# ---------------------------------------------------------------------------
# Unit tests for _redact_secrets / _restore_redacted_secrets
# ---------------------------------------------------------------------------


def test_redact_secrets_double_quoted():
    from gptme.server.api_v2 import _redact_secrets

    content = '[openai]\nOPENAI_API_KEY = "sk-abc123"\n'
    redacted = _redact_secrets(content)
    assert "sk-abc123" not in redacted
    assert '***"' in redacted or '"***"' in redacted


def test_redact_secrets_single_quoted():
    """Secrets in single-quoted TOML strings must also be redacted."""
    from gptme.server.api_v2 import _redact_secrets

    content = "[openai]\nOPENAI_API_KEY = 'sk-abc123'\n"
    redacted = _redact_secrets(content)
    assert "sk-abc123" not in redacted


def test_redact_secrets_preserves_non_secret_keys():
    from gptme.server.api_v2 import _redact_secrets

    content = '[env]\nMODEL = "anthropic/claude-3"\n'
    assert _redact_secrets(content) == content


def test_restore_redacted_secrets_section_scoped():
    """Keys with the same bare name in different sections restore independently."""
    from gptme.server.api_v2 import _redact_secrets, _restore_redacted_secrets

    original = (
        '[openai]\napi_key = "key-openai"\n[anthropic]\napi_key = "key-anthropic"\n'
    )
    redacted = _redact_secrets(original)
    restored = _restore_redacted_secrets(redacted, original)
    assert restored == original


def test_restore_redacted_secrets_single_quoted():
    """Single-quoted secrets survive a redact → restore round-trip."""
    from gptme.server.api_v2 import _redact_secrets, _restore_redacted_secrets

    original = "[openai]\napi_key = 'sk-real'\n"
    redacted = _redact_secrets(original)
    assert "sk-real" not in redacted
    restored = _restore_redacted_secrets(redacted, original)
    assert restored == original


def test_restore_redacted_secrets_repeated_array_of_tables():
    """Repeated [[section]] tables each restore their own secret, not the last one."""
    from gptme.server.api_v2 import _redact_secrets, _restore_redacted_secrets

    original = (
        "[[providers]]\n"
        'name = "openai"\n'
        'api_key = "key-openai"\n'
        "\n"
        "[[providers]]\n"
        'name = "anthropic"\n'
        'api_key = "key-anthropic"\n'
    )
    redacted = _redact_secrets(original)
    assert "key-openai" not in redacted
    assert "key-anthropic" not in redacted
    restored = _restore_redacted_secrets(redacted, original)
    assert restored == original


def test_redact_secrets_quoted_key_name():
    """Secrets under quoted TOML key names must also be redacted."""
    from gptme.server.api_v2 import _redact_secrets, _restore_redacted_secrets

    # Double-quoted key with double-quoted value
    original_dq = '[env]\n"OPENAI_API_KEY" = "sk-real"\n'
    redacted_dq = _redact_secrets(original_dq)
    assert "sk-real" not in redacted_dq, "double-quoted key: value should be redacted"
    restored_dq = _restore_redacted_secrets(redacted_dq, original_dq)
    assert restored_dq == original_dq, (
        "double-quoted key: round-trip should restore value"
    )

    # Single-quoted key with double-quoted value
    original_sq = "[env]\n'ANTHROPIC_API_KEY' = \"sk-real2\"\n"
    redacted_sq = _redact_secrets(original_sq)
    assert "sk-real2" not in redacted_sq, "single-quoted key: value should be redacted"
    restored_sq = _restore_redacted_secrets(redacted_sq, original_sq)
    assert restored_sq == original_sq, (
        "single-quoted key: round-trip should restore value"
    )


@pytest.mark.parametrize(
    "endpoint", ["/api/v2/user/api-key", "/api/v2/user/default-model"]
)
@pytest.mark.parametrize("body", [[], [1, 2, 3], "string", 42])
def test_v2_user_endpoints_reject_non_object_json(
    client: FlaskClient, endpoint: str, body: object
):
    """User-setting endpoints should reject non-object JSON bodies with 400."""
    response = client.post(endpoint, json=body)

    assert response.status_code == 400
    assert "object" in response.get_json()["error"].lower()


class _FakeExternalSessionItem:
    def __init__(self):
        self.id = "abc123"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": "abc123",
            "session_id": "session-1",
            "harness": "claude-code",
            "session_name": "Test Session",
            "project": "/tmp/project",
            "model": "claude-sonnet-4-5",
            "started_at": "2026-04-06T12:00:00+00:00",
            "last_activity": "2026-04-06T12:05:00+00:00",
            "capabilities": ["view_transcript"],
            "trajectory_path": "/tmp/session.jsonl",
        }


class _FakeExternalSessionProvider:
    capabilities = {
        "external_session_catalog": True,
        "external_session_transcript": True,
    }

    def list_sessions(
        self, limit: int = 100, days: int = 30
    ) -> list[_FakeExternalSessionItem]:
        assert limit >= 1
        assert days >= 1
        return [_FakeExternalSessionItem()]

    def get_session(self, external_id: str, days: int = 30) -> dict[str, Any] | None:
        assert days >= 1
        if external_id != "abc123":
            return None
        return {
            "id": "abc123",
            "transcript": {
                "session_id": "session-1",
                "harness": "claude-code",
                "messages": [{"role": "user", "content": "hi"}],
            },
        }


@pytest.fixture
def fake_external_session_provider(monkeypatch):
    provider = _FakeExternalSessionProvider()
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: provider
    )
    return provider


def test_v2_api_root_with_external_sessions(
    client: FlaskClient, fake_external_session_provider
):
    """Test the V2 API root endpoint when optional external sessions are available."""
    response = client.get("/api/v2")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["capabilities"] == {
        "external_session_catalog": True,
        "external_session_transcript": True,
    }


def test_v2_external_sessions_list(client: FlaskClient, fake_external_session_provider):
    """Test listing read-only external sessions."""
    response = client.get("/api/v2/external-sessions")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["sessions"] == [_FakeExternalSessionItem().to_dict()]


def test_v2_external_session_get(client: FlaskClient, fake_external_session_provider):
    """Test retrieving a read-only external session transcript."""
    response = client.get("/api/v2/external-sessions/abc123")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["id"] == "abc123"
    assert data["transcript"]["session_id"] == "session-1"


def test_v2_external_sessions_unavailable(client: FlaskClient, monkeypatch):
    """A missing provider is a 503 with a reason, not an empty catalog (#5700)."""
    from gptme.server.external_sessions import ExternalSessionProviderStatus

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: None
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider_status",
        lambda: ExternalSessionProviderStatus(
            None,
            reason="import_failed",
            diagnostics=["gptme_sessions import failed: missing module 'yaml'"],
        ),
    )

    response = client.get("/api/v2/external-sessions")
    assert response.status_code == 503
    data = response.get_json()
    assert data is not None
    assert "sessions" not in data
    assert data["error"]["code"] == "import_failed"
    assert data["error"]["hint"]
    assert data["error"]["diagnostics"] == [
        "gptme_sessions import failed: missing module 'yaml'"
    ]


def test_v2_external_sessions_refresh_reprobes(client: FlaskClient, monkeypatch):
    """refresh=1 drops the cached failed detection before looking up the provider."""
    calls: list[str] = []
    monkeypatch.setattr(
        "gptme.server.api_v2.reset_external_session_provider_cache",
        lambda: calls.append("reset"),
    )

    def _lookup() -> _FakeExternalSessionProvider:
        calls.append("lookup")
        return _FakeExternalSessionProvider()

    monkeypatch.setattr("gptme.server.api_v2.get_external_session_provider", _lookup)

    response = client.get("/api/v2/external-sessions?refresh=1")
    assert response.status_code == 200
    assert calls == ["reset", "lookup"]


def test_v2_external_sessions_scan_failure(client: FlaskClient, monkeypatch):
    """A failed discovery scan is an error, not "no external sessions"."""
    from gptme.server.external_sessions import ExternalSessionScanError

    class _FailingProvider(_FakeExternalSessionProvider):
        def list_sessions(self, limit: int = 100, days: int = 30):
            raise ExternalSessionScanError("gptme-sessions discover failed")

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider",
        lambda: _FailingProvider(),
    )

    response = client.get("/api/v2/external-sessions")
    assert response.status_code == 500
    data = response.get_json()
    assert data["error"]["code"] == "scan_failed"
    assert data["error"]["message"] == "gptme-sessions discover failed"


@pytest.mark.parametrize(
    ("path", "method", "schema_name"),
    [
        ("/api/v2/external-sessions", "get", "ExternalSessionErrorResponse"),
        (
            "/api/v2/external-sessions/{external_session_id}",
            "get",
            "ExternalSessionErrorResponse",
        ),
        (
            "/api/v2/external-sessions/{external_session_id}/steer",
            "post",
            "ExternalSessionSteerErrorResponse",
        ),
    ],
)
def test_external_session_scan_failed_500_is_documented(
    client: FlaskClient, path: str, method: str, schema_name: str
):
    """Every route returning the object-valued scan_failed 500 declares that schema."""
    spec = client.get("/api/docs/openapi.json").get_json()
    responses = spec["paths"][path][method]["responses"]
    assert "500" in responses, f"{method.upper()} {path} omits its scan_failed 500"
    schema = responses["500"]["content"]["application/json"]["schema"]
    assert schema["$ref"].endswith(f"/{schema_name}")


def test_v2_external_sessions_genuinely_empty(client: FlaskClient, monkeypatch):
    """A working provider with no history still returns 200 with []."""

    class _EmptyProvider(_FakeExternalSessionProvider):
        def list_sessions(self, limit: int = 100, days: int = 30):
            return []

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider",
        lambda: _EmptyProvider(),
    )

    response = client.get("/api/v2/external-sessions")
    assert response.status_code == 200
    assert response.get_json() == {"sessions": []}


def test_v2_external_session_not_found(
    client: FlaskClient, fake_external_session_provider
):
    """Test requesting a missing external session transcript."""
    response = client.get("/api/v2/external-sessions/does-not-exist")
    assert response.status_code == 404
    data = response.get_json()
    assert data is not None
    assert "not found" in data["error"].lower()


# ---------------------------------------------------------------------------
# steer_inject endpoint tests
# ---------------------------------------------------------------------------


class _FakeSteerableSessionProvider(_FakeExternalSessionProvider):
    """Provider variant that supports steer_inject on session abc123."""

    def __init__(self) -> None:
        self.steered_messages: list[str] = []

    def get_session(self, external_id: str, days: int = 30) -> dict[str, Any] | None:
        if external_id != "abc123":
            return None
        return {
            "id": "abc123",
            "transcript": {
                "session_id": "session-1",
                "harness": "claude-code",
                "capabilities": ["steer_inject"],
                "trajectory_path": "/tmp/session.jsonl",
                "messages": [{"role": "user", "content": "hi"}],
            },
        }

    def send(self, session_id: str, message: str, *, sender: str | None) -> dict:
        # Session adapter side: the registry routes /tmp/session.jsonl here.
        self.steered_messages.append(message)
        return {"status": "queued", "message_id": "m1"}


class _FakeSessionAdapter:
    harness = "claude-code"

    def __init__(self, provider: _FakeSteerableSessionProvider) -> None:
        self.provider = provider

    def list_peers(self, agents: list) -> list:
        return []

    def send(self, session_id: str, message: str, *, sender: str | None) -> dict:
        return self.provider.send(session_id, message, sender=sender)

    def session_for_transcript(self, path: str) -> str | None:
        return "session-1" if path == "/tmp/session.jsonl" else None


@pytest.fixture
def fake_steerable_provider(monkeypatch):
    provider = _FakeSteerableSessionProvider()
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: provider
    )
    adapter = _FakeSessionAdapter(provider)
    monkeypatch.setattr(
        "gptme.session_adapters.get_adapters", lambda: {"claude-code": adapter}
    )
    return provider


def test_v2_steer_external_session_ok(client: FlaskClient, fake_steerable_provider):
    """Steer endpoint returns 200 and records the injected message."""
    response = client.post(
        "/api/v2/external-sessions/abc123/steer",
        json={"message": "hello from user"},
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["status"] == "ok"
    assert fake_steerable_provider.steered_messages == ["hello from user"]


@pytest.mark.parametrize("failure", ["scan_failed", "steer_exception"])
def test_v2_steer_external_session_500_matches_openapi(
    client: FlaskClient, fake_steerable_provider, monkeypatch, failure: str
):
    """The declared 500 contract accepts every steering failure response."""
    from jsonschema import Draft7Validator

    from gptme.server.external_sessions import ExternalSessionScanError

    session = fake_steerable_provider.get_session("abc123")
    assert session is not None
    expected_error: dict[str, str] | str
    if failure == "scan_failed":

        def fail_scan(*args, **kwargs) -> None:
            raise ExternalSessionScanError("discovery failed")

        monkeypatch.setattr(fake_steerable_provider, "get_session", fail_scan)
        expected_error = {
            "code": "scan_failed",
            "message": "discovery failed",
            "hint": "Check the server logs for gptme-sessions errors, then retry.",
        }
    else:

        def fail_steer(*args, **kwargs) -> None:
            raise RuntimeError("injection failed")

        monkeypatch.setattr(fake_steerable_provider, "send", fail_steer)
        expected_error = "steer_session error: injection failed"

    response = client.post(
        "/api/v2/external-sessions/abc123/steer", json={"message": "hi"}
    )
    assert response.status_code == 500
    assert response.get_json() == {"error": expected_error}
    spec = client.get("/api/docs/openapi.json").get_json()
    schema = spec["paths"]["/api/v2/external-sessions/{external_session_id}/steer"][
        "post"
    ]["responses"]["500"]["content"]["application/json"]["schema"]
    Draft7Validator({**schema, "components": spec["components"]}).validate(
        response.get_json()
    )


def test_v2_steer_external_session_missing_message(
    client: FlaskClient, fake_steerable_provider
):
    """Steer endpoint returns 400 when message is missing or blank."""
    response = client.post("/api/v2/external-sessions/abc123/steer", json={})
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "message" in data["error"]

    response2 = client.post(
        "/api/v2/external-sessions/abc123/steer", json={"message": "   "}
    )
    assert response2.status_code == 400


@pytest.mark.parametrize(
    "body",
    [[1, 2, 3], [], "just-a-string", "", 42, 0, True, False],
)
def test_v2_steer_external_session_non_dict_body_returns_400(client: FlaskClient, body):
    """A non-dict JSON body must 400, not 500.

    Regression: ``body.get("message")`` raised ``AttributeError`` on a
    non-mapping body, which surfaced as a Flask 500. A follow-up
    (``or {}`` before the type check) also let falsy non-dicts
    (``[]``, ``""``, ``0``, ``false``) through as an empty object.
    """
    response = client.post(
        "/api/v2/external-sessions/abc123/steer",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data["error"] == "Request body must be a JSON object"


@pytest.mark.parametrize(
    "message",
    [123, True, [1, 2], {"nested": "obj"}],
)
def test_v2_steer_external_session_non_string_message_returns_400(
    client: FlaskClient, message
):
    """A dict body with a non-string message must 400, not 500.

    Regression: after the non-dict guard, ``(body.get("message") or "").strip()``
    still raised ``AttributeError`` on truthy non-strings (int/bool/list/dict).
    """
    response = client.post(
        "/api/v2/external-sessions/abc123/steer",
        json={"message": message},
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data["error"] == "message must be a string"


def test_v2_steer_external_session_not_found(
    client: FlaskClient, fake_steerable_provider
):
    """Steer endpoint returns 404 when the session doesn't exist."""
    response = client.post(
        "/api/v2/external-sessions/does-not-exist/steer",
        json={"message": "hi"},
    )
    assert response.status_code == 404
    data = response.get_json()
    assert data is not None
    assert "not found" in data["error"].lower()


def test_v2_steer_external_session_no_capability(
    client: FlaskClient, fake_external_session_provider
):
    """Steer endpoint returns 422 when session lacks steer_inject capability."""
    # fake_external_session_provider returns a session with only ["view_transcript"]
    response = client.post(
        "/api/v2/external-sessions/abc123/steer",
        json={"message": "hi"},
    )
    assert response.status_code == 422
    data = response.get_json()
    assert data is not None
    assert "steer_inject" in data["error"]


def test_v2_steer_external_session_without_transcript_path(
    client: FlaskClient, fake_steerable_provider, monkeypatch
):
    """A session with no transcript cannot be owned by an adapter: 422."""
    session = fake_steerable_provider.get_session("abc123")
    assert session is not None
    del session["transcript"]["trajectory_path"]
    monkeypatch.setattr(
        fake_steerable_provider, "get_session", lambda *args, **kwargs: session
    )
    response = client.post(
        "/api/v2/external-sessions/abc123/steer", json={"message": "hi"}
    )
    assert response.status_code == 422
    assert fake_steerable_provider.steered_messages == []


def test_v2_steer_external_session_unavailable(client: FlaskClient, monkeypatch):
    """Steer endpoint returns 503 when provider is not configured."""
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: None
    )
    response = client.post(
        "/api/v2/external-sessions/abc123/steer",
        json={"message": "hi"},
    )
    assert response.status_code == 503


def test_external_session_provider_get_session_searches_beyond_list_limit():
    """Test session lookup scans all discovered sessions instead of a capped list."""
    from gptme.server.external_sessions import (
        ExternalSessionProvider,
        _make_external_session_id,
    )

    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    late_path = Path("/tmp/sessions/late-session.jsonl")
    provider._discover_paths = lambda days, cc_newest=None, cc_undated=False: [  # type: ignore[method-assign]
        late_path
    ]

    class _Transcript:
        def to_dict(self) -> dict[str, Any]:
            return {
                "trajectory_path": str(late_path),
                "session_id": "late-session",
                "harness": "claude-code",
                "session_name": "Late Session",
                "project": "/tmp/project",
                "model": "claude-sonnet-4-5",
                "started_at": "2026-04-01T00:00:00+00:00",
                "last_activity": "2026-04-01T00:05:00+00:00",
                "capabilities": ["view_transcript"],
                "messages": [{"role": "user", "content": "hello"}],
            }

    provider._read_transcript = lambda path: _Transcript()

    result = provider.get_session(_make_external_session_id(str(late_path)), days=30)

    assert result is not None
    assert result["id"] == _make_external_session_id(str(late_path))
    assert result["transcript"]["session_id"] == "late-session"


def test_external_session_provider_list_sessions_skips_unreadable_transcripts():
    """Test unreadable transcripts do not break catalog listing."""
    from gptme.server.external_sessions import ExternalSessionProvider

    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    bad_path = Path("/tmp/sessions/bad-session.jsonl")
    good_path = Path("/tmp/sessions/good-session.jsonl")
    provider._discover_paths = lambda days, cc_newest=None, cc_undated=False: [  # type: ignore[method-assign]
        bad_path,
        good_path,
    ]

    class _Transcript:
        def __init__(self, path: Path) -> None:
            self.path = path

        def to_dict(self) -> dict[str, Any]:
            return {
                "trajectory_path": str(self.path),
                "session_id": self.path.stem,
                "harness": "claude-code",
                "session_name": self.path.stem,
                "project": "/tmp/project",
                "model": "claude-sonnet-4-5",
                "started_at": "2026-04-01T00:00:00+00:00",
                "last_activity": "2026-04-01T00:05:00+00:00",
                "capabilities": ["view_transcript"],
            }

    def _read_transcript(path: Path) -> _Transcript:
        if path == bad_path:
            raise ValueError("broken transcript")
        return _Transcript(path)

    provider._read_transcript = _read_transcript

    result = provider.list_sessions(limit=10, days=30)

    assert len(result) == 1
    assert result[0].session_id == "good-session"


def test_external_session_provider_get_session_skips_unreadable_matching_transcript():
    """Test unreadable matching transcripts do not raise during detail lookup."""
    from gptme.server.external_sessions import (
        ExternalSessionProvider,
        _make_external_session_id,
    )

    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    bad_path = Path("/tmp/sessions/bad-session.jsonl")
    provider._discover_paths = lambda days, cc_newest=None, cc_undated=False: [bad_path]  # type: ignore[method-assign]

    def _read_transcript(path: Path) -> Any:
        raise ValueError(f"cannot read {path}")

    provider._read_transcript = _read_transcript

    result = provider.get_session(_make_external_session_id(str(bad_path)), days=30)

    assert result is None


def test_cli_provider_list_sessions(monkeypatch):
    """Test CLIExternalSessionProvider.list_sessions parses discover + transcript output."""
    import json

    from gptme.server.external_sessions import CLIExternalSessionProvider

    provider = CLIExternalSessionProvider()

    discover_output = json.dumps(
        {
            "sessions": [
                {
                    "harness": "gptme",
                    "path": "/tmp/sessions/test.jsonl",
                    "session_date": "2026-04-07",
                    "synced": False,
                }
            ]
        }
    )
    transcript_output = json.dumps(
        {
            "schema_version": 1,
            "session_id": "test",
            "harness": "gptme",
            "session_name": "test-session",
            "project": "/tmp/project",
            "model": "claude-sonnet-4-5",
            "started_at": "2026-04-07T10:00:00+00:00",
            "last_activity": "2026-04-07T10:05:00+00:00",
            "trajectory_path": "/tmp/sessions/test.jsonl",
            "capabilities": ["view_transcript"],
            "messages": [],
        }
    )

    call_count = {"discover": 0, "transcript": 0}

    def mock_run_cli(args: list[str], timeout: int = 60) -> str | None:
        if args[0] == "discover":
            if "--help" in args:  # capability probe, not a discovery scan
                return None
            call_count["discover"] += 1
            return discover_output
        if args[0] == "transcript":
            call_count["transcript"] += 1
            return transcript_output
        return None

    monkeypatch.setattr(provider, "_run_cli", mock_run_cli)

    items = provider.list_sessions(limit=10, days=7)
    assert len(items) == 1
    assert items[0].session_id == "test"
    assert items[0].harness == "gptme"
    assert items[0].session_name == "test-session"
    assert call_count["discover"] == 1
    assert call_count["transcript"] == 1


def test_cli_provider_get_session(monkeypatch):
    """Test CLIExternalSessionProvider.get_session returns matching transcript."""
    import json

    from gptme.server.external_sessions import (
        CLIExternalSessionProvider,
        _make_external_session_id,
    )

    provider = CLIExternalSessionProvider()
    target_path = "/tmp/sessions/target.jsonl"
    target_id = _make_external_session_id(target_path)

    discover_output = json.dumps(
        {
            "sessions": [
                {
                    "harness": "claude-code",
                    "path": target_path,
                    "session_date": "2026-04-07",
                }
            ]
        }
    )
    transcript_output = json.dumps(
        {
            "schema_version": 1,
            "session_id": "target",
            "harness": "claude-code",
            "trajectory_path": target_path,
            "messages": [{"role": "user", "content": "hello"}],
        }
    )

    def mock_run_cli(args: list[str], timeout: int = 60) -> str | None:
        if args[0] == "discover":
            return discover_output
        if args[0] == "transcript":
            return transcript_output
        return None

    monkeypatch.setattr(provider, "_run_cli", mock_run_cli)

    result = provider.get_session(target_id, days=7)
    assert result is not None
    assert result["id"] == target_id
    assert result["transcript"]["session_id"] == "target"

    # Non-matching ID returns None
    result = provider.get_session("nonexistent", days=7)
    assert result is None


def test_cli_provider_handles_failed_transcript(monkeypatch):
    """Test CLIExternalSessionProvider gracefully handles transcript failures."""
    import json

    from gptme.server.external_sessions import CLIExternalSessionProvider

    provider = CLIExternalSessionProvider()

    discover_output = json.dumps(
        {
            "sessions": [
                {"harness": "gptme", "path": "/tmp/bad.jsonl"},
                {"harness": "gptme", "path": "/tmp/good.jsonl"},
            ]
        }
    )

    def mock_run_cli(args: list[str], timeout: int = 60) -> str | None:
        if args[0] == "discover":
            return discover_output
        if args[0] == "transcript":
            path = args[1]
            if "bad" in path:
                return None  # Simulate failure
            return json.dumps(
                {
                    "session_id": "good",
                    "harness": "gptme",
                    "trajectory_path": "/tmp/good.jsonl",
                    "messages": [],
                }
            )
        return None

    monkeypatch.setattr(provider, "_run_cli", mock_run_cli)

    items = provider.list_sessions(limit=10, days=7)
    assert len(items) == 1
    assert items[0].session_id == "good"


def test_get_provider_prefers_python_import(monkeypatch):
    """Test that get_external_session_provider prefers Python import over CLI."""
    from gptme.server.external_sessions import (
        ExternalSessionProvider,
        get_external_session_provider,
        reset_external_session_provider_cache,
    )

    reset_external_session_provider_cache()

    fake_provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    monkeypatch.setattr(
        "gptme.server.external_sessions.ExternalSessionProvider",
        lambda: fake_provider,
    )

    result = get_external_session_provider()
    assert result is fake_provider
    reset_external_session_provider_cache()


def test_get_provider_falls_back_to_cli(monkeypatch):
    """Test that get_external_session_provider falls back to CLI when import fails."""
    from gptme.server.external_sessions import (
        CLIExternalSessionProvider,
        get_external_session_provider,
        reset_external_session_provider_cache,
    )

    reset_external_session_provider_cache()

    def _raise_import_error():
        raise ImportError("no gptme_sessions")

    monkeypatch.setattr(
        "gptme.server.external_sessions.ExternalSessionProvider",
        _raise_import_error,
    )
    monkeypatch.setattr(
        "gptme.server.external_sessions.shutil.which",
        lambda cmd: "/usr/bin/gptme-sessions",
    )
    monkeypatch.setattr(
        "gptme.server.external_sessions._probe_cli_transcript_command",
        lambda: (True, None, None),
    )

    result = get_external_session_provider()
    assert isinstance(result, CLIExternalSessionProvider)
    reset_external_session_provider_cache()


def test_get_provider_returns_none_when_cli_lacks_transcript(monkeypatch):
    """Test that get_external_session_provider returns None when CLI lacks transcript command."""
    from gptme.server.external_sessions import (
        get_external_session_provider,
        reset_external_session_provider_cache,
    )

    reset_external_session_provider_cache()

    def _raise_import_error():
        raise ImportError("no gptme_sessions")

    monkeypatch.setattr(
        "gptme.server.external_sessions.ExternalSessionProvider",
        _raise_import_error,
    )
    monkeypatch.setattr(
        "gptme.server.external_sessions.shutil.which",
        lambda cmd: "/usr/bin/gptme-sessions",
    )
    monkeypatch.setattr(
        "gptme.server.external_sessions._probe_cli_transcript_command",
        lambda: (False, "cli_outdated", "gptme-sessions CLI lacks 'transcript'"),
    )

    result = get_external_session_provider()
    assert result is None
    reset_external_session_provider_cache()


@pytest.mark.timeout(30)
def test_external_session_list_then_get_roundtrip(client: FlaskClient, monkeypatch):
    """Webui flow: list sessions → pick ID → fetch that session by ID.

    This is the exact sequence the webui performs. If the IDs returned by
    list don't match what get_session expects, the detail request 404s.
    """
    from gptme.server.external_sessions import ExternalSessionProvider

    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    # Use a resolved path so the ID is the same everywhere — _discover_paths
    # resolves in production; tests that override it must do the same.
    session_path = Path("/tmp/sessions/roundtrip-session.jsonl").resolve()
    provider._discover_paths = lambda days, cc_newest=None, cc_undated=False: [  # type: ignore[method-assign]
        session_path
    ]

    class _Transcript:
        def to_dict(self) -> dict[str, Any]:
            return {
                "trajectory_path": str(session_path),
                "session_id": "roundtrip",
                "harness": "claude-code",
                "session_name": "Roundtrip Session",
                "project": "/tmp/project",
                "model": "claude-sonnet-4-5",
                "started_at": "2026-04-07T10:00:00+00:00",
                "last_activity": "2026-04-07T10:05:00+00:00",
                "capabilities": ["view_transcript"],
                "messages": [{"role": "user", "content": "hello"}],
            }

    provider._read_transcript = lambda path: _Transcript()
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: provider
    )

    # Step 1: list sessions (webui catalog fetch)
    list_resp = client.get("/api/v2/external-sessions")
    assert list_resp.status_code == 200
    sessions = list_resp.get_json()["sessions"]
    assert len(sessions) == 1
    session_id = sessions[0]["id"]

    # Step 2: fetch that specific session by its ID (webui detail fetch)
    detail_resp = client.get(f"/api/v2/external-sessions/{session_id}")
    assert detail_resp.status_code == 200, (
        f"Expected 200 but got {detail_resp.status_code} — "
        f"ID {session_id} from list was not found by get_session"
    )
    detail = detail_resp.get_json()
    assert detail["id"] == session_id
    assert detail["transcript"]["session_id"] == "roundtrip"


def test_external_session_gptme_directory_roundtrip(tmp_path: Path):
    """ExternalSessionProvider resolves gptme session dirs and IDs stay consistent.

    discover_gptme_sessions returns directories. _discover_paths must resolve
    them to conversation.jsonl so list_sessions and get_session use matching IDs.
    """
    pytest.importorskip("gptme_sessions")
    import json

    from gptme.server.external_sessions import ExternalSessionProvider

    # Set up a fake gptme session directory with conversation.jsonl
    session_dir = tmp_path / "2026-04-07-test-gptme-session"
    session_dir.mkdir()
    conv_jsonl = session_dir / "conversation.jsonl"
    conv_jsonl.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "role": "user",
                    "content": "hello",
                    "timestamp": "2026-04-07T10:00:00+00:00",
                },
                {
                    "role": "assistant",
                    "content": "hi there",
                    "timestamp": "2026-04-07T10:01:00+00:00",
                },
            ]
        )
        + "\n"
    )

    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    # Simulate discover_gptme_sessions returning directory paths
    provider._discover_gptme_sessions = lambda start, end: [session_dir]
    provider._discover_cc_sessions = lambda start, end: []
    provider._discover_codex_sessions = lambda start, end: []
    provider._discover_copilot_sessions = lambda start, end: []

    from gptme_sessions.transcript import (
        read_transcript,
    )

    provider._read_transcript = read_transcript

    # List: should succeed (not IsADirectoryError) and return a session
    items = provider.list_sessions(limit=10, days=7)
    assert len(items) == 1
    assert items[0].harness == "gptme"
    listed_id = items[0].id

    # Get: the ID from listing must work for detail lookup
    result = provider.get_session(listed_id, days=7)
    assert result is not None, (
        f"get_session returned None for ID {listed_id} — "
        "ID mismatch between list_sessions and get_session"
    )
    assert result["id"] == listed_id
    assert result["transcript"]["harness"] == "gptme"


def test_external_session_gptme_directory_no_jsonl_skipped(tmp_path: Path):
    """gptme session dirs without conversation.jsonl are skipped at discovery time."""
    pytest.importorskip("gptme_sessions")

    from gptme.server.external_sessions import ExternalSessionProvider

    # Session directory with no conversation.jsonl inside
    session_dir = tmp_path / "2026-04-07-empty-gptme-session"
    session_dir.mkdir()

    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    provider._discover_gptme_sessions = lambda start, end: [session_dir]
    provider._discover_cc_sessions = lambda start, end: []
    provider._discover_codex_sessions = lambda start, end: []
    provider._discover_copilot_sessions = lambda start, end: []

    from gptme_sessions.transcript import (
        read_transcript,
    )

    provider._read_transcript = read_transcript

    # Should return 0 items — the directory is skipped early, not propagated as an error
    items = provider.list_sessions(limit=10, days=7)
    assert items == [], f"Expected no sessions, got: {items}"


def test_watch_wake_reserves_idle_step(monkeypatch, tmp_path):
    """A model-armed watch reuses the server's atomic step reservation."""
    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.server.session_models import SessionManager

    conversation_id = "watch-wake-test"
    session = SessionManager.create_session(conversation_id)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    from gptme.logmanager import LogManager
    from gptme.message import Message

    started = unittest.mock.MagicMock(return_value=True)
    manager = unittest.mock.MagicMock()
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        LogManager, "load", unittest.mock.MagicMock(return_value=manager)
    )
    monkeypatch.setattr(session_step, "_start_step_thread", started)
    try:
        completion = Message("system", "✅ Subagent done")
        assert SessionManager.request_watch_wake(conversation_id, completion) is True
        manager.append.assert_called_once_with(completion)
        manager.write.assert_called_once_with(sync=True)
        assert session.generating is True
        assert session.step_seq == 1
        started.assert_called_once()
        assert started.call_args.kwargs["reserved"] is True
        assert started.call_args.kwargs["step_seq"] == 1
        assert started.call_args.kwargs["inherit_context"] is False
        assert started.call_args.kwargs["branch"] == "main"

        # A second completion while generation owns the conversation is refused.
        assert SessionManager.request_watch_wake(conversation_id, completion) is False
    finally:
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize("plain_observer", [False, True])
def test_watch_wake_defers_for_acp_owned_conversation(
    monkeypatch, tmp_path, plain_observer
):
    """Watch wake must not answer an ACP-owned conversation in-process.

    ACP ownership is per conversation: a newer plain observer (e.g. a web UI
    tab) does not release it. Mirrors the peer-wake rule.
    """
    from datetime import timedelta

    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    conversation_id = f"watch-wake-acp-{plain_observer}"
    acp = SessionManager.create_session(conversation_id)
    acp.use_acp = True
    acp.acp_last_user_msg_index = 3
    sessions = [acp]
    if plain_observer:
        observer = SessionManager.create_session(conversation_id)
        observer.last_activity = acp.last_activity + timedelta(seconds=5)
        sessions.append(observer)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    started = unittest.mock.MagicMock(return_value=True)
    manager = unittest.mock.MagicMock()
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        LogManager, "load", unittest.mock.MagicMock(return_value=manager)
    )
    monkeypatch.setattr(session_step, "_start_step_thread", started)
    try:
        completion = Message("system", "✅ Subagent done")
        assert SessionManager.request_watch_wake(conversation_id, completion) is False
        manager.append.assert_not_called()
        started.assert_not_called()
        assert all(item.step_seq == 0 for item in sessions)
        assert not any(item.generating for item in sessions)
        assert acp.acp_last_user_msg_index == 3
    finally:
        for item in sessions:
            SessionManager.remove_session(item.id)


def test_watch_wake_respects_conversation_opt_out(monkeypatch, tmp_path):
    from gptme.config import ChatConfig
    from gptme.server.session_models import SessionManager

    conversation_id = "watch-wake-disabled"
    session = SessionManager.create_session(conversation_id)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=False,
    )
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    try:
        from gptme.message import Message

        assert (
            SessionManager.request_watch_wake(
                conversation_id, Message("system", "done")
            )
            is False
        )
        assert session.generating is False
        assert session.step_seq == 0
    finally:
        SessionManager.remove_session(session.id)


def test_watch_wake_uses_server_default_model_without_contextvar(monkeypatch, tmp_path):
    """Idle chats with config.model=None still wake from the captured server default."""
    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    conversation_id = "watch-wake-default-model"
    session = SessionManager.create_session(conversation_id)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model=None,
        workspace=tmp_path,
        watch_autowake=True,
    )
    started = unittest.mock.MagicMock(return_value=True)
    manager = unittest.mock.MagicMock()
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        LogManager, "load", unittest.mock.MagicMock(return_value=manager)
    )
    monkeypatch.setattr(session_step, "_start_step_thread", started)
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model", unittest.mock.MagicMock(return_value=None)
    )
    previous = SessionManager._server_default_model_full
    SessionManager.set_server_default_model("openai/gpt-4")
    try:
        assert (
            SessionManager.request_watch_wake(
                conversation_id, Message("system", "done")
            )
            is True
        )
        started.assert_called_once()
        assert started.call_args.args[2] == "openai/gpt-4"
    finally:
        SessionManager.set_server_default_model(previous)
        SessionManager.remove_session(session.id)


def test_watch_wake_persist_then_dispatch_fail_does_not_duplicate(
    monkeypatch, tmp_path
):
    """A dispatch failure after persist must still count as delivered."""
    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    conversation_id = "watch-wake-dispatch-fail"
    session = SessionManager.create_session(conversation_id)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    manager = unittest.mock.MagicMock()
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        LogManager, "load", unittest.mock.MagicMock(return_value=manager)
    )
    monkeypatch.setattr(
        session_step,
        "_start_step_thread",
        unittest.mock.MagicMock(side_effect=RuntimeError("boom")),
    )
    try:
        completion = Message("system", "✅ Subagent done")
        assert SessionManager.request_watch_wake(conversation_id, completion) is True
        manager.append.assert_called_once_with(completion)
        assert session.generating is False
    finally:
        SessionManager.remove_session(session.id)


def test_watch_wake_refuses_when_sibling_session_has_pending_tools(
    monkeypatch, tmp_path
):
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    conversation_id = "watch-wake-sibling-pending"
    idle = SessionManager.create_session(conversation_id)
    busy = SessionManager.create_session(conversation_id)
    busy._executing_tools.add("tool-1")
    busy.last_activity = idle.last_activity - timedelta(seconds=5)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    try:
        assert (
            SessionManager.request_watch_wake(
                conversation_id, Message("system", "done")
            )
            is False
        )
        assert idle.generating is False
    finally:
        busy._executing_tools.clear()
        SessionManager.remove_session(idle.id)
        SessionManager.remove_session(busy.id)


def test_watch_wake_loads_originating_branch(monkeypatch, tmp_path):
    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    conversation_id = "watch-wake-branch"
    session = SessionManager.create_session(conversation_id)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    started = unittest.mock.MagicMock(return_value=True)
    manager = unittest.mock.MagicMock()
    load = unittest.mock.MagicMock(return_value=manager)
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(LogManager, "load", load)
    monkeypatch.setattr(session_step, "_start_step_thread", started)
    try:
        assert (
            SessionManager.request_watch_wake(
                conversation_id,
                Message("system", "done"),
                branch="feature-x",
            )
            is True
        )
        assert load.call_args.kwargs["branch"] == "feature-x"
        assert started.call_args.kwargs["branch"] == "feature-x"
    finally:
        SessionManager.remove_session(session.id)


def test_watch_wake_persists_progress_before_completion(monkeypatch, tmp_path):
    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager
    from gptme.tools.subagent.types import _progress_queue

    conversation_id = "watch-wake-progress-order"
    session = SessionManager.create_session(conversation_id)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    started = unittest.mock.MagicMock(return_value=True)
    manager = unittest.mock.MagicMock()
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        LogManager, "load", unittest.mock.MagicMock(return_value=manager)
    )
    monkeypatch.setattr(session_step, "_start_step_thread", started)
    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: tmp_path)
    parent = (tmp_path / conversation_id).resolve()
    parent.mkdir()
    _progress_queue.put((parent, "child", "halfway"))
    try:
        completion = Message("system", "✅ Subagent done")
        assert SessionManager.request_watch_wake(conversation_id, completion) is True
        appended = [call.args[0].content for call in manager.append.call_args_list]
        assert appended[0].startswith("⏳")
        assert "halfway" in appended[0]
        assert appended[1] == completion.content
        assert _progress_queue.empty()
    finally:
        while not _progress_queue.empty():
            _progress_queue.get_nowait()
        SessionManager.remove_session(session.id)


def test_watch_wake_retries_after_generation_releases(monkeypatch, tmp_path):
    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager
    from gptme.tools.subagent.types import _completion_queue

    conversation_id = "watch-wake-retry"
    session = SessionManager.create_session(conversation_id)
    session.generating = True
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    started = unittest.mock.MagicMock(return_value=True)
    manager = unittest.mock.MagicMock()
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        LogManager, "load", unittest.mock.MagicMock(return_value=manager)
    )
    monkeypatch.setattr(session_step, "_start_step_thread", started)
    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: tmp_path)
    parent = (tmp_path / conversation_id).resolve()
    parent.mkdir()
    _completion_queue.put((parent, "child", "success", "finished", "feature-x"))
    try:
        SessionManager.retry_deferred_watch_wakes(conversation_id)
        started.assert_not_called()
        session.generating = False
        SessionManager.retry_deferred_watch_wakes(conversation_id)
        started.assert_called_once()
        manager.append.assert_called()
        assert "child" in manager.append.call_args.args[0].content
        assert started.call_args.kwargs["branch"] == "feature-x"
        assert _completion_queue.empty()
    finally:
        while not _completion_queue.empty():
            _completion_queue.get_nowait()
        SessionManager.remove_session(session.id)


def test_watch_wake_retries_after_command_releases(monkeypatch, tmp_path):
    import gptme.server.session_step as session_step
    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager
    from gptme.tools.subagent.types import _completion_queue

    conversation_id = "watch-wake-command-retry"
    session = SessionManager.create_session(conversation_id)
    config = ChatConfig(
        _logdir=tmp_path / conversation_id,
        model="local/test",
        workspace=tmp_path,
        watch_autowake=True,
    )
    started = unittest.mock.MagicMock(return_value=True)
    manager = unittest.mock.MagicMock()
    monkeypatch.setattr(
        ChatConfig, "load_or_create", unittest.mock.MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        LogManager, "load", unittest.mock.MagicMock(return_value=manager)
    )
    monkeypatch.setattr(session_step, "_start_step_thread", started)
    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: tmp_path)
    parent = (tmp_path / conversation_id).resolve()
    parent.mkdir()
    SessionManager.start_command(conversation_id)
    _completion_queue.put((parent, "child", "success", "finished", "feature-x"))
    try:
        assert SessionManager.command_is_active(conversation_id)
        SessionManager.retry_deferred_watch_wakes(conversation_id)
        started.assert_not_called()
        SessionManager.finish_command(conversation_id)
        started.assert_called_once()
        assert started.call_args.kwargs["branch"] == "feature-x"
        assert "child" in manager.append.call_args.args[0].content
        assert _completion_queue.empty()
        assert not SessionManager.command_is_active(conversation_id)
    finally:
        while not _completion_queue.empty():
            _completion_queue.get_nowait()
        SessionManager.remove_session(session.id)


def test_create_app_clears_stale_server_default_model(monkeypatch):
    """A later app without a default must not keep an earlier app's captured model."""
    from gptme.server.app import create_app
    from gptme.server.session_models import SessionManager

    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model",
        unittest.mock.MagicMock(return_value=None),
    )
    previous = SessionManager._server_default_model_full
    SessionManager.set_server_default_model("openai/stale-model")
    try:
        create_app()
        assert SessionManager._server_default_model_full is None
    finally:
        SessionManager.set_server_default_model(previous)


def test_create_app_captures_server_default_model(monkeypatch):
    """create_app records the current default even if a previous app had none."""
    from types import SimpleNamespace

    from gptme.server.app import create_app
    from gptme.server.session_models import SessionManager

    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model",
        unittest.mock.MagicMock(
            return_value=SimpleNamespace(full="anthropic/claude-sonnet-4")
        ),
    )
    previous = SessionManager._server_default_model_full
    SessionManager.set_server_default_model(None)
    try:
        create_app()
        assert SessionManager._server_default_model_full == "anthropic/claude-sonnet-4"
    finally:
        SessionManager.set_server_default_model(previous)


def test_v2_server_health_empty(client: FlaskClient, monkeypatch):
    """Server health endpoint returns green status with no active sessions."""
    monkeypatch.setattr(
        "gptme.server.api_v2.SessionManager.get_all_sessions",
        lambda: [],
    )

    response = client.get("/api/v2/server/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["session_count"] == 0
    assert data["generating_count"] == 0
    assert data["idle_count"] == 0
    assert data["health"] == "green"
    assert data["slots"] == []


def test_v2_server_health_with_session(v2_conv, client: FlaskClient, monkeypatch):
    """Server health endpoint reports idle session after creation."""
    from gptme.server.session_models import SessionManager

    session_id = v2_conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    monkeypatch.setattr(
        "gptme.server.api_v2.SessionManager.get_all_sessions",
        lambda: [(session_id, session)],
    )

    response = client.get("/api/v2/server/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["session_count"] == 1
    assert data["generating_count"] == 0
    assert data["idle_count"] == 1
    assert data["health"] == "green"
    assert len(data["slots"]) == 1
    slot = data["slots"][0]
    assert not slot["generating"]
    assert slot["elapsed_seconds"] is None


def test_v2_server_health_yellow(client: FlaskClient, monkeypatch):
    """Server health returns yellow when some sessions are generating."""
    from gptme.server.session_models import ConversationSession

    now = datetime.now(tz=timezone.utc)
    idle_session = ConversationSession(id="idle-1234", conversation_id="conv-1")
    gen_session = ConversationSession(
        id="gen-5678",
        conversation_id="conv-2",
        generating=True,
        generating_since=now - timedelta(seconds=30),
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.SessionManager.get_all_sessions",
        lambda: [("idle-1234", idle_session), ("gen-5678", gen_session)],
    )

    response = client.get("/api/v2/server/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["session_count"] == 2
    assert data["generating_count"] == 1
    assert data["idle_count"] == 1
    assert data["health"] == "yellow"
    assert len(data["slots"]) == 2
    # Verify generating slot has elapsed time
    gen_slot = next(s for s in data["slots"] if s["generating"])
    assert gen_slot["elapsed_seconds"] is not None
    assert gen_slot["elapsed_seconds"] >= 0


def test_v2_server_health_red(client: FlaskClient, monkeypatch):
    """Server health returns red when all sessions are generating."""
    from gptme.server.session_models import ConversationSession

    now = datetime.now(tz=timezone.utc)
    sessions = [
        ConversationSession(
            id=f"gen-{i:04d}",
            conversation_id=f"conv-{i}",
            generating=True,
            generating_since=now - timedelta(seconds=10 + i),
        )
        for i in range(3)
    ]
    monkeypatch.setattr(
        "gptme.server.api_v2.SessionManager.get_all_sessions",
        lambda: [(s.id, s) for s in sessions],
    )

    response = client.get("/api/v2/server/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["session_count"] == 3
    assert data["generating_count"] == 3
    assert data["idle_count"] == 0
    assert data["health"] == "red"
    assert len(data["slots"]) == 3
    assert all(s["generating"] for s in data["slots"])


def test_v2_conversations_list(client: FlaskClient):
    """Test listing V2 conversations."""
    response = client.get("/api/v2/conversations")
    assert response.status_code == 200
    data = response.get_json()
    assert isinstance(data, list)


def test_v2_conversations_list_exposes_message_count_and_last_updated(
    client: FlaskClient,
):
    """Fast-mode (default) list response must include ``message_count`` and
    ``last_updated`` aliases for the webui stats badge. Both come from the
    cheap tail-only scan and are stable aliases for the legacy ``messages``
    and ``modified`` fields.
    """
    # Create a conversation with a non-test prefix so it isn't filtered out
    # by the user-facing list endpoint (which skips ``test-`` and ``tmp`` prefixes).
    convname = f"msglist-shape-{random.randint(0, 1000000)}"
    put_response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert put_response.status_code == 200

    response = client.get("/api/v2/conversations")
    assert response.status_code == 200
    data = response.get_json()
    assert isinstance(data, list)
    matching = [c for c in data if c["id"] == convname]
    assert matching, f"created conversation {convname} not in list"
    for item in matching:
        assert "message_count" in item
        assert "last_updated" in item
        assert isinstance(item["message_count"], int)
        assert isinstance(item["last_updated"], int | float)
        # Stable aliases mirror the legacy fields.
        assert item["message_count"] == item["messages"]
        assert item["last_updated"] == item["modified"]


def test_v2_conversations_list_keeps_messages_in_fast_mode(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Regression: ``messages`` (the count) must remain in the fast-mode
    response. A previous bug stripped it via ``item.pop("messages", None)``,
    which broke webui stats that read either ``messages`` or the new
    ``message_count`` alias.
    """
    # Create a real conversation with a non-test prefix so it isn't filtered
    # out by ``is_test_conversation_id`` (``test-`` and ``tmp`` prefixes are
    # skipped by the user-facing list endpoint).
    convname = f"msglist-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert response.status_code == 200

    response = client.get("/api/v2/conversations")
    assert response.status_code == 200
    data = response.get_json()
    matching = [c for c in data if c["id"] == convname]
    assert matching, f"created conversation {convname} not in list"
    item = matching[0]
    assert "messages" in item, "fast-mode response must keep `messages` (count)"
    assert "message_count" in item, (
        "fast-mode response must include `message_count` alias"
    )
    assert "last_updated" in item, (
        "fast-mode response must include `last_updated` alias"
    )
    assert "modified" in item, "fast-mode response must keep `modified`"
    assert item["messages"] == item["message_count"]
    assert item["modified"] == item["last_updated"]
    assert item["message_count"] >= 1  # at least the system prompt


@pytest.mark.skip(
    reason="xdist worker crash in remote.py line 206 (pre-existing, not a regression; tracked in #2631)"
)
def test_v2_conversations_list_keeps_messages_on_cache_hit(client: FlaskClient):
    """Regression: cached fast-mode responses must preserve ``messages``."""
    convname = f"msglist-cache-hit-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert response.status_code == 200

    response = client.get("/api/v2/conversations")
    assert response.status_code == 200

    response = client.get("/api/v2/conversations")
    assert response.status_code == 200
    data = response.get_json()
    matching = [c for c in data if c["id"] == convname]
    assert matching, f"created conversation {convname} not in cached list"
    item = matching[0]
    assert "messages" in item, "cached fast-mode response must keep `messages`"
    assert "message_count" in item, (
        "cached fast-mode response must include `message_count` alias"
    )
    assert "last_updated" in item, (
        "cached fast-mode response must include `last_updated` alias"
    )
    assert "modified" in item, "cached fast-mode response must keep `modified`"
    assert item["messages"] == item["message_count"]
    assert item["modified"] == item["last_updated"]


def test_v2_conversation_get(v2_conv, client: FlaskClient):
    """Test getting a V2 conversation."""
    conversation_id = v2_conv["conversation_id"]
    response = client.get(f"/api/v2/conversations/{conversation_id}")

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert "log" in data
    assert data["logdir"] == str(Path(data["logfile"]).parent)

    # Should contain system messages (custom system prompt + possibly workspace prompt)
    assert len(data["log"]) >= 1  # At least custom system prompt
    assert data["log"][0]["role"] == "system"
    assert "testing" in data["log"][0]["content"]


def test_v2_conversation_get_exposes_agent_color(client: FlaskClient, tmp_path: Path):
    """The web UI receives a CSS color for the conversation's configured agent."""
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "gptme.toml").write_text(
        '[agent]\nname = "Bob"\ncolor = "bright_magenta"\n'
    )
    conversation_id = f"agent-color-{random.randint(0, 1000000)}"

    response = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={
            "prompt": "You are an AI assistant for testing.",
            "config": {"chat": {"agent": str(agent_dir)}},
        },
    )

    assert response.status_code == 200
    data = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert data["agent"]["color"] == "#ff00ff"


def test_v2_conversation_get_honors_agent_color_env_override(
    client: FlaskClient, tmp_path: Path, monkeypatch
):
    """GPTME_AGENT_COLOR overrides the conversation agent's project color."""
    from gptme.constants import _env_agent_color

    _env_agent_color.cache_clear()
    monkeypatch.setenv("GPTME_AGENT_COLOR", "#ff0000")
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "gptme.toml").write_text(
        '[agent]\nname = "Bob"\ncolor = "bright_magenta"\n'
    )
    conversation_id = f"agent-color-env-{random.randint(0, 1000000)}"

    response = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={
            "prompt": "You are an AI assistant for testing.",
            "config": {"chat": {"agent": str(agent_dir)}},
        },
    )

    assert response.status_code == 200
    data = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert data["agent"]["color"] == "#ff0000"


def test_v2_conversation_get_exposes_env_color_without_agent(
    client: FlaskClient, monkeypatch
):
    """A process-level agent color still reaches the Web UI with no agent project."""
    from gptme.constants import _env_agent_color

    _env_agent_color.cache_clear()
    monkeypatch.setenv("GPTME_AGENT_COLOR", "#ff0000")
    conversation_id = create_conversation(client)["conversation_id"]

    data = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert data["agent"]["color"] == "#ff0000"
    assert "name" not in data["agent"]


def test_v2_conversation_get_returns_404_for_missing_conversation(
    client: FlaskClient,
):
    """Missing conversations should return a structured 404 instead of a 500."""
    conversation_id = f"missing-conversation-{random.randint(0, 1000000)}"

    response = client.get(f"/api/v2/conversations/{conversation_id}")

    assert response.status_code == 404
    assert response.get_json() == {
        "error": f"Conversation not found: {conversation_id}"
    }


def test_v2_user_exposes_configured_color(client: FlaskClient, monkeypatch):
    """The user identity endpoint normalizes Rich color names for CSS."""
    from gptme.config import UserConfig, UserIdentityConfig

    user_config = UserConfig(
        user=UserIdentityConfig(name="Erik", color="bright_magenta")
    )
    monkeypatch.setattr("gptme.server.api_v2.load_user_config", lambda: user_config)

    response = client.get("/api/v2/user")

    assert response.status_code == 200
    assert response.get_json() == {
        "name": "Erik",
        "avatar": None,
        "color": "#ff00ff",
    }


def test_v2_create_conversation_default_system_prompt(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Test creating a V2 conversation with a default system prompt."""
    # Explicitly set tmp_path as workspace to avoid workspace context message.
    # New conversations now default to an isolated logdir/workspace directory,
    # so this test must not rely on cwd fallback behavior.
    # Explicitly disable chat history for this test
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")
    # Pin env var so test is deterministic regardless of caller's environment
    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "true")

    # Fully isolate from user config.
    # Patching gptme.config.config_path alone is insufficient because:
    #   - user.py has its own module-level config_path (not affected by __init__ patch)
    #   - workspace.py imports config_path at import time (binding is stale after patch)
    # Instead, inject a clean Config with default user settings directly.
    from gptme.config import Config, set_config
    from gptme.config.user import default_config

    set_config(Config(user=default_config))
    # Also patch workspace.py's config_path so it doesn't find user-level agent files
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(tmp_path / "config.toml"),
    )
    # Isolate from any configured default model: the prompt names it, and its
    # default_tool_format would break the hardcoded "markdown" comparison below.
    monkeypatch.setattr("gptme.server.api_v2._effective_model", lambda *_a, **_k: None)

    convname = f"test-server-v2-{random.randint(0, 1000000)}"
    # Explicit external workspace: creation accepts client-supplied workspace
    # overrides (the webui workspace picker relies on this).
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "config": {"chat": {"workspace": str(tmp_path)}},
            "messages": [
                {
                    "role": "user",
                    "content": "Hello, this is a test message.",
                    "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                }
            ],
        },
    )
    assert response.status_code == 200
    conversation_id = response.get_json()["conversation_id"]

    response = client.get(f"/api/v2/conversations/{conversation_id}")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert "log" in data

    prompt_msgs = get_prompt(
        tools=list(get_toolchain(None)),
        interactive=True,
        tool_format="markdown",
        model=None,
        prompt="full",
        workspace=tmp_path,
    )
    assert len(data["log"]) == len(prompt_msgs) + 2
    for actual, expected in zip(
        data["log"][: len(prompt_msgs)], prompt_msgs, strict=True
    ):
        assert actual["role"] == expected.role
        assert actual["content"] == expected.content
    assert data["log"][-2]["role"] == "system"  # Webui hint
    assert data["log"][-1]["role"] == "user"
    assert data["log"][-1]["content"] == "Hello, this is a test message."


def test_v2_create_conversation_webui_html_hint(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Test that V2 conversations get the webui HTML output-format hint."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")
    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "true")

    from gptme.config import Config, set_config
    from gptme.config.user import default_config

    set_config(Config(user=default_config))
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(tmp_path / "config.toml"),
    )

    convname = f"test-server-v2-webui-hint-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello from webui test",
                    "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                }
            ]
        },
    )
    assert response.status_code == 200
    conversation_id = response.get_json()["conversation_id"]

    response = client.get(f"/api/v2/conversations/{conversation_id}")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    system_msgs = [m for m in data["log"] if m["role"] == "system"]

    # Check that the HTML rendering hint is in the system messages
    hint_found = any(
        "Output format:" in m["content"]
        and "web interface" in m["content"]
        and "```html" in m["content"]
        for m in system_msgs
    )
    assert hint_found, (
        f"WebUI HTML output hint not found in system messages. "
        f"System contents: {[m['content'][:80] for m in system_msgs]}"
    )


def test_v2_create_conversation_webui_html_hint_disabled(
    client: FlaskClient, tmp_path, monkeypatch
):
    """Test that GPTME_SERVE_HTML_HINT=false suppresses the webui HTML hint."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")
    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "false")

    from gptme.config import Config, set_config
    from gptme.config.user import default_config

    set_config(Config(user=default_config))
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(tmp_path / "config.toml"),
    )

    convname = f"test-server-v2-no-hint-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello from non-webui client",
                    "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                }
            ]
        },
    )
    assert response.status_code == 200
    conversation_id = response.get_json()["conversation_id"]

    response = client.get(f"/api/v2/conversations/{conversation_id}")
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    system_msgs = [m for m in data["log"] if m["role"] == "system"]

    hint_found = any(
        "Output format:" in m["content"] and "web interface" in m["content"]
        for m in system_msgs
    )
    assert not hint_found, (
        "WebUI HTML hint should be absent when GPTME_SERVE_HTML_HINT=false. "
        f"System contents: {[m['content'][:80] for m in system_msgs]}"
    )


def test_v2_create_conversation_rejects_non_object_config_without_side_effects(
    client: FlaskClient, tmp_path, monkeypatch
):
    logs_dir = tmp_path / "logs"
    conversation_id = "test-server-v2-bad-config"
    monkeypatch.setattr("gptme.server.api_v2.get_logs_dir", lambda: logs_dir)

    response = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"config": []},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "'config' must be an object"}
    assert not (logs_dir / conversation_id).exists()


def test_v2_create_conversation_accepts_log_workspace(
    client: FlaskClient, tmp_path, monkeypatch
):
    logs_dir = tmp_path / "logs"
    conversation_id = "test-server-v2-log-workspace"
    monkeypatch.setattr("gptme.server.api_v2.get_logs_dir", lambda: logs_dir)

    response = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"prompt": "none", "config": {"chat": {"workspace": "@log"}}},
    )

    assert response.status_code == 200
    assert (logs_dir / conversation_id / "workspace").is_dir()


def test_v2_conversation_post(v2_conv, client: FlaskClient):
    """Test posting a message to a V2 conversation."""
    conversation_id = v2_conv["conversation_id"]

    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Hello, this is a test message."},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["status"] == "ok"

    # Verify message was added
    response = client.get(f"/api/v2/conversations/{conversation_id}")
    data = response.get_json()
    # Should have system messages + the user message we just added
    assert len(data["log"]) >= 2  # At least custom system prompt + user message
    # Last message should be the user message we added
    assert data["log"][-1]["role"] == "user"
    assert data["log"][-1]["content"] == "Hello, this is a test message."


@pytest.mark.parametrize("content", ["x" * 300_000, "hello world\n" * 25_000])
@pytest.mark.timeout(5)
def test_v2_conversation_post_large_echo_keeps_full_content(
    v2_conv, client: FlaskClient, content: str
):
    """The synchronous echo must not stall POST or truncate persisted content."""
    cid = v2_conv["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{cid}",
        json={"role": "user", "content": content},
    )
    assert response.status_code == 200
    response = client.get(f"/api/v2/conversations/{cid}")
    assert response.status_code == 200
    assert response.get_json()["log"][-1]["content"] == content


def test_v2_conversation_post_nonexistent_branch_returns_404(
    v2_conv, client: FlaskClient
):
    """POST to an existing conversation with a non-existent branch returns 404 with
    a 'Branch not found' error — not the misleading 'Conversation not found' message
    that would fire when the conversation itself is absent.
    """
    conversation_id = v2_conv["conversation_id"]

    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello", "branch": "no-such-branch"},
    )

    assert response.status_code == 404
    data = response.get_json()
    assert data is not None
    # Must say "Branch not found", not "Conversation not found"
    assert "branch" in data["error"].lower()
    assert "no-such-branch" in data["error"]


def test_v2_conversation_post_unreadable_transcript_returns_409(
    v2_conv, client: FlaskClient
):
    """A transcript with bytes but no readable rows is refused, not a 500, and
    is left byte-for-byte untouched."""
    conversation_id = v2_conv["conversation_id"]
    from gptme.dirs import get_logs_dir

    logfile = get_logs_dir() / conversation_id / "conversation.jsonl"
    unreadable = b'{"role": "user", "content": '  # torn first line
    logfile.write_bytes(unreadable)

    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello"},
    )

    assert response.status_code == 409
    data = response.get_json()
    assert data is not None
    assert "No valid messages" in data["error"]
    assert str(logfile) in data["error"]
    assert logfile.read_bytes() == unreadable


def test_v2_config_patch_unreadable_transcript_has_no_side_effects(
    v2_conv, client: FlaskClient
) -> None:
    from gptme.dirs import get_logs_dir

    conversation_id = v2_conv["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    logfile = logdir / "conversation.jsonl"
    unreadable = b'{"role": "user", "content": '
    logfile.write_bytes(unreadable)
    configfile = logdir / "config.toml"
    original_config = configfile.read_bytes()

    with (
        unittest.mock.patch("gptme.server.api_v2.set_config") as set_config,
        unittest.mock.patch("gptme.server.api_v2.init_tools") as init_tools,
    ):
        response = client.patch(
            f"/api/v2/conversations/{conversation_id}/config",
            json={"chat": {"system_prompt": "must not be saved"}},
        )
        assert response.status_code == 409
        assert "No valid messages" in response.get_json()["error"]
        set_config.assert_not_called()
        init_tools.assert_not_called()

    assert configfile.read_bytes() == original_config
    assert logfile.read_bytes() == unreadable


@pytest.mark.parametrize("method", ["patch", "delete"])
def test_v2_message_mutation_unreadable_transcript_rejects_index(
    v2_conv, client: FlaskClient, method: str
) -> None:
    """Skipped rows leave no addressable message; edit/delete must not write."""
    from gptme.dirs import get_logs_dir

    conversation_id = v2_conv["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    logfile = logdir / "conversation.jsonl"
    unreadable = b'{"role": "user", "content": '
    logfile.write_bytes(unreadable)
    response = client.open(
        f"/api/v2/conversations/{conversation_id}/messages/0",
        method=method.upper(),
        json={"content": "replacement"},
    )
    assert response.status_code == 404
    assert "out of range" in response.get_json()["error"]
    assert logfile.read_bytes() == unreadable
    assert not list((logdir / "branches").glob("main-edit-*.jsonl"))


@pytest.mark.parametrize(
    "cmd", ["exit", "restart", "edit", "delete", "rm", "rm abc123", "export"]
)
def test_v2_conversation_post_blocks_unsafe_commands(
    v2_conv, client: FlaskClient, cmd: str
) -> None:
    """CLI-only commands must be rejected before the server dispatches them."""
    conversation_id = v2_conv["conversation_id"]

    with unittest.mock.patch("gptme.server.api_v2.handle_cmd") as dispatch:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": f"/{cmd}"},
        )
        dispatch.assert_not_called()

    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "not available in server mode" in data["error"]


@pytest.mark.slow
@pytest.mark.requires_api
def test_v2_generate(v2_conv, client: FlaskClient):
    """Test generating a response in a V2 conversation."""
    # Skip if no API key is available
    default_model = get_default_model()
    if default_model is None:
        pytest.skip("No API key available for testing")

    # Use cast to tell mypy that default_model is not None
    model = cast(ModelMeta, default_model)
    model_name = model.full

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]

    # Add a user message
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "What is 2+2?"},
    )

    # Start generation
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "model": model_name},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["status"] == "ok"
    assert data["session_id"] == session_id


def test_v2_step_forwards_explicit_max_tokens(v2_conv, client: FlaskClient):
    """The step request's max_tokens override must reach the provider call."""
    from gptme.server.session_models import SessionManager

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    seen: dict[str, int | None] = {}

    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Reply briefly"},
    )
    assert response.status_code == 200

    def recording_stream(
        messages, model, tools=None, max_tokens=None, temperature=None, top_p=None
    ):
        seen["max_tokens"] = max_tokens
        yield "ok\n"

    with unittest.mock.patch("gptme.server.session_step._stream", recording_stream):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "max_tokens": 64,
            },
        )
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            session = SessionManager.get_session(session_id)
            if session is not None and not session.generating:
                break
            time.sleep(0.01)

    assert response.status_code == 200
    assert seen["max_tokens"] == 64


@pytest.mark.parametrize("max_tokens", [0, -1, True, "64", 64.5])
def test_v2_step_rejects_invalid_max_tokens(
    v2_conv, client: FlaskClient, max_tokens: object
):
    response = client.post(
        f"/api/v2/conversations/{v2_conv['conversation_id']}/step",
        json={"session_id": v2_conv["session_id"], "max_tokens": max_tokens},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "max_tokens must be a positive integer"}


def test_start_tool_execution_forwards_max_tokens_to_continuation(
    v2_conv, client: FlaskClient, monkeypatch
):
    """Auto-confirmed tool continuations must keep the request-scoped token limit."""
    import gptme.server.session_step as _step_mod
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.server.session_step import start_tool_execution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    tool_id = "tool-max-tokens"
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("shell", [], "echo hi", call_id="call-max-tokens-1"),
    )

    step_thread_calls: list[dict] = []

    def _recording_start_step_thread(*args, **kwargs):
        step_thread_calls.append(kwargs)
        return True

    monkeypatch.setattr(_step_mod, "_start_step_thread", _recording_start_step_thread)
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment",
        lambda **kw: None,
    )

    def fake_execute(self, log=None, workspace=None, on_result_message=None):
        yield Message("system", "ok")

    monkeypatch.setattr("gptme.tools.base.ToolUse.execute", fake_execute)

    thread = start_tool_execution(
        conversation_id=conversation_id,
        session=session,
        tool_id=tool_id,
        edited_tooluse=None,
        model="openai/mock-model",
        chat_config=ChatConfig(),
        max_tokens=64,
    )
    thread.join(timeout=5)
    assert not thread.is_alive()

    assert step_thread_calls, "_start_step_thread was never called"
    assert step_thread_calls[0].get("max_tokens") == 64


def test_v2_step_stores_max_tokens_on_pending_tool(
    v2_conv, client: FlaskClient, monkeypatch
):
    """A pending tool from /step must retain the request-scoped token limit."""
    from gptme.server.session_models import SessionManager
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    fake_tool = ToolUse("shell", [], "touch hi", call_id="call-store-max-tokens")

    def fake_iter_from_content(cls, content, **kwargs):
        yield fake_tool

    monkeypatch.setattr(
        "gptme.server.session_step.ToolUse.iter_from_content",
        classmethod(fake_iter_from_content),
    )

    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "run a command"},
    )
    assert response.status_code == 200

    def recording_stream(
        messages, model, tools=None, max_tokens=None, temperature=None, top_p=None
    ):
        yield "```shell\ntouch hi\n```\n"

    with unittest.mock.patch("gptme.server.session_step._stream", recording_stream):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "max_tokens": 64,
            },
        )
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            session = SessionManager.get_session(session_id)
            if session is not None and not session.generating:
                break
            time.sleep(0.01)

    assert response.status_code == 200
    session = SessionManager.get_session(session_id)
    assert session is not None
    assert session.pending_tools
    pending = next(iter(session.pending_tools.values()))
    assert pending.max_tokens == 64


def test_v2_tool_confirm_forwards_stored_max_tokens(
    v2_conv, client: FlaskClient, monkeypatch
):
    """Manual confirm must keep the originating step's token limit."""
    import gptme.server.api_v2_sessions as sessions_mod
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    tool_id = "tool-confirm-max-tokens"
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("shell", [], "echo hi", call_id="call-confirm-max-tokens"),
        max_tokens=64,
    )

    seen: dict[str, int | None] = {}

    def fake_start_tool_execution(*args, **kwargs):
        seen["max_tokens"] = kwargs.get("max_tokens")
        return unittest.mock.MagicMock()

    monkeypatch.setattr(sessions_mod, "start_tool_execution", fake_start_tool_execution)

    response = client.post(
        f"/api/v2/conversations/{conversation_id}/tool/confirm",
        json={"session_id": session_id, "tool_id": tool_id, "action": "confirm"},
    )

    assert response.status_code == 200
    assert seen["max_tokens"] == 64


def test_v2_tool_skip_forwards_stored_max_tokens(
    v2_conv, client: FlaskClient, monkeypatch
):
    """Skip continuations must keep the originating step's token limit."""
    import gptme.server.api_v2_sessions as sessions_mod
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    tool_id = "tool-skip-max-tokens"
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("shell", [], "echo hi", call_id="call-skip-max-tokens"),
        max_tokens=64,
    )

    seen: dict[str, int | None] = {}

    def fake_start_step_thread(*args, **kwargs):
        seen["max_tokens"] = kwargs.get("max_tokens")
        return True

    monkeypatch.setattr(sessions_mod, "_start_step_thread", fake_start_step_thread)

    response = client.post(
        f"/api/v2/conversations/{conversation_id}/tool/confirm",
        json={"session_id": session_id, "tool_id": tool_id, "action": "skip"},
    )

    assert response.status_code == 200
    assert seen["max_tokens"] == 64


def test_v2_step_forwards_max_tokens_to_acp_worker(
    v2_conv, client: FlaskClient, monkeypatch
):
    """use_acp steps must forward max_tokens into the ACP worker, not drop it."""
    import gptme.server.api_v2_sessions as sessions_mod

    seen: dict[str, int | None] = {}

    def fake_start_acp_step_thread(**kwargs):
        from gptme.server.session_models import SessionManager

        seen["max_tokens"] = kwargs.get("max_tokens")
        session = kwargs["session"]
        SessionManager.add_event(
            kwargs["conversation_id"],
            {"type": "generation_progress", "token": "ok"},
        )
        session.generating = False
        session.generating_since = None
        return True

    monkeypatch.setattr(
        sessions_mod, "_start_acp_step_thread", fake_start_acp_step_thread
    )

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Reply briefly"},
    )
    assert response.status_code == 200

    response = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={
            "session_id": session_id,
            "use_acp": True,
            "max_tokens": 64,
        },
    )
    assert response.status_code == 200
    assert seen["max_tokens"] == 64


@pytest.mark.slow
@pytest.mark.requires_api
def test_v2_interrupt(v2_conv, client: FlaskClient):
    """Test interrupting generation in a V2 conversation."""
    # Skip if no API key is available
    default_model = get_default_model()
    if default_model is None:
        pytest.skip("No API key available for testing")

    # Use cast to tell mypy that default_model is not None
    model = cast(ModelMeta, default_model)
    model_name = model.full

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]

    # Add a user message (simple prompt to minimize API usage)
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Count from 1 to 10"},
    )

    # Start generation
    client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "model": model_name},
    )

    # Wait briefly to let generation start (but with a short timeout)
    time.sleep(0.2)

    # Interrupt generation
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": session_id},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["status"] == "ok"
    assert "interrupted" in data["message"].lower()


def _normalize_config_for_comparison(config_dict: dict) -> dict:
    """Normalize config dict for comparison by removing server-managed fields."""
    result = config_dict.copy()
    # workspace is now managed per-conversation by the server
    if "chat" in result and "workspace" in result["chat"]:
        del result["chat"]["workspace"]
    # approval_policy is overlaid from the server-owned grant record
    if "chat" in result:
        result["chat"] = dict(result["chat"])
        result["chat"].pop("approval_policy", None)
        # run_kind is what this suite declares for its conversations
        result["chat"].pop("run_kind", None)
    return result


def test_v2_conversation_put_injects_system_prompt(client: FlaskClient):
    """Creating a conversation with system_prompt should inject it via api_conversation_put."""
    config = ChatConfig(system_prompt="Answer in bullet points.")
    conversation = create_conversation(client, config=config)
    conversation_id = conversation["conversation_id"]

    data = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    system_messages = [m["content"] for m in data["log"] if m["role"] == "system"]
    assert "Answer in bullet points." in system_messages


@pytest.mark.parametrize("value", ["false", None])
@pytest.mark.parametrize("key", ["enabled", "auto_start"])
def test_v2_chat_config_rejects_non_boolean_mcp_flag(
    client: FlaskClient, key: str, value: str | None
):
    """A quoted "false" is truthy and null cannot be saved to TOML."""
    conversation_id = create_conversation(client)["conversation_id"]
    url = f"/api/v2/conversations/{conversation_id}/config"

    patched = client.patch(url, json={"mcp": {key: value}})
    created = client.put(
        f"/api/v2/conversations/test-bad-mcp-{key}-{uuid.uuid4().hex}",
        json={"config": {"mcp": {key: value}}},
    )

    for response in (patched, created):
        assert response.status_code == 400
        assert f"mcp.{key} must be true or false" in response.get_json()["error"]


def test_v2_chat_config_saved_on_conversation_create(client: FlaskClient):
    """Test that the chat config is saved on conversation create."""
    input_config = ChatConfig(model="openai/gpt-4o")
    input_config.tools = [t.name for t in get_toolchain(None) if not t.is_mcp]
    input_config.mcp = MCPConfig()
    conversation_id = create_conversation(client, input_config)["conversation_id"]
    # The helper's explicit top-level prompt is persisted alongside chat config.
    input_config.prompt = _TEST_SYSTEM_PROMPT

    response = client.get(f"/api/v2/conversations/{conversation_id}")
    data = response.get_json()
    assert data is not None
    assert "logfile" in data

    logfile = Path(data["logfile"])
    assert logfile.exists()
    assert logfile.is_file()

    config_path = logfile.parent / "config.toml"
    assert config_path.exists()
    assert config_path.is_file()

    config = ChatConfig.from_logdir(logfile.parent)
    assert config.run_kind == "test"  # from GPTME_RUN_KIND
    print("old config", input_config.to_dict())
    print("-" * 80)
    print("new config", config.to_dict())
    assert _normalize_config_for_comparison(
        config.to_dict()
    ) == _normalize_config_for_comparison(input_config.to_dict())


def test_v2_chat_config_saved_separately_for_each_conversation(client: FlaskClient):
    """Test that the chat config is saved separately for each conversation."""
    input_config_1 = ChatConfig(model="openai/gpt-4o")
    input_config_1.tools = [t.name for t in get_toolchain(None) if not t.is_mcp]
    input_config_1.mcp = MCPConfig()
    conversation_id_1 = create_conversation(client, input_config_1)["conversation_id"]
    input_config_1.prompt = _TEST_SYSTEM_PROMPT

    input_config_2 = ChatConfig(model="openai/gpt-4o-mini")
    input_config_2.tools = [t.name for t in get_toolchain(None) if not t.is_mcp]
    input_config_2.mcp = MCPConfig()
    conversation_id_2 = create_conversation(client, input_config_2)["conversation_id"]
    input_config_2.prompt = _TEST_SYSTEM_PROMPT

    response_1 = client.get(f"/api/v2/conversations/{conversation_id_1}")
    data_1 = response_1.get_json()
    config_1 = ChatConfig.from_logdir(Path(data_1["logfile"]).parent)
    assert _normalize_config_for_comparison(
        config_1.to_dict()
    ) == _normalize_config_for_comparison(input_config_1.to_dict())

    response_2 = client.get(f"/api/v2/conversations/{conversation_id_2}")
    data_2 = response_2.get_json()
    config_2 = ChatConfig.from_logdir(Path(data_2["logfile"]).parent)
    assert _normalize_config_for_comparison(
        config_2.to_dict()
    ) == _normalize_config_for_comparison(input_config_2.to_dict())


def test_v2_chat_config_get_works(client: FlaskClient):
    """Test that the chat config get endpoint works."""
    input_config = ChatConfig(model="openai/gpt-4o")
    input_config.tools = [t.name for t in get_toolchain(None) if not t.is_mcp]
    input_config.mcp = MCPConfig()
    conversation_id = create_conversation(client, input_config)["conversation_id"]
    input_config.prompt = _TEST_SYSTEM_PROMPT

    response = client.get(f"/api/v2/conversations/{conversation_id}/config")
    config = ChatConfig.from_dict(response.get_json())
    print("config", config.to_dict())
    print("input_config", input_config.to_dict())
    assert _normalize_config_for_comparison(
        config.to_dict()
    ) == _normalize_config_for_comparison(input_config.to_dict())


def test_v2_chat_config_update_works(client: FlaskClient):
    """Test that the chat config update endpoint works."""
    input_config = ChatConfig(model="openai/gpt-4o")
    input_config.tools = [t.name for t in get_toolchain(None) if not t.is_mcp]
    input_config.mcp = MCPConfig()
    conversation_id = create_conversation(client, input_config)["conversation_id"]
    input_config.prompt = _TEST_SYSTEM_PROMPT

    response = client.get(f"/api/v2/conversations/{conversation_id}/config")
    config = ChatConfig.from_dict(response.get_json())
    assert _normalize_config_for_comparison(
        config.to_dict()
    ) == _normalize_config_for_comparison(input_config.to_dict())

    input_config.model = "openai/gpt-4o-mini"
    input_config.context_budget = 90_000
    updated_config_dict = input_config.to_dict()
    # Strip workspace: PATCH still enforces workspace containment (unlike create).
    updated_config_dict.get("chat", {}).pop("workspace", None)
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=updated_config_dict
    )
    assert response.status_code == 200

    response = client.get(f"/api/v2/conversations/{conversation_id}/config")
    config = ChatConfig.from_dict(response.get_json())
    assert _normalize_config_for_comparison(
        config.to_dict()
    ) == _normalize_config_for_comparison(input_config.to_dict())


def test_v2_chat_config_system_prompt_roundtrip_and_clear(client: FlaskClient):
    """Config PATCH should persist, apply, and clear a conversation-local system prompt."""
    conversation_id = create_conversation(client)["conversation_id"]
    system_prompt = "Answer in bullet points."

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"system_prompt": system_prompt}},
    )
    assert response.status_code == 200

    config_response = client.get(f"/api/v2/conversations/{conversation_id}/config")
    config = ChatConfig.from_dict(config_response.get_json())
    assert config.system_prompt == system_prompt

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    system_messages = [
        m["content"] for m in conversation["log"] if m["role"] == "system"
    ]
    assert system_messages[-1] == system_prompt

    clear_response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"system_prompt": ""}},
    )
    assert clear_response.status_code == 200

    cleared_config = client.get(
        f"/api/v2/conversations/{conversation_id}/config"
    ).get_json()
    assert "system_prompt" not in cleared_config["chat"]

    cleared_conversation = client.get(
        f"/api/v2/conversations/{conversation_id}"
    ).get_json()
    cleared_system_messages = [
        m["content"] for m in cleared_conversation["log"] if m["role"] == "system"
    ]
    assert system_prompt not in cleared_system_messages


def test_v2_chat_config_patch_preserves_webui_html_hint(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """Renaming via config PATCH must not strip the webui HTML hint."""
    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "true")
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")

    convname = f"test-server-v2-rename-{random.randint(0, 1000000)}"
    create_response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Rename/config patch sweep",
                    "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                }
            ],
            "config": {"chat": {"name": "before rename"}},
        },
    )
    assert create_response.status_code == 200
    conversation_id = create_response.get_json()["conversation_id"]

    hint = "Output format: you are in a web interface."

    before = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    before_system_msgs = [m["content"] for m in before["log"] if m["role"] == "system"]
    # Locate the hint by content, not by index: the system prompt is split into
    # several messages (cache boundary, system info, date, ...) and that layout
    # is free to change without affecting the invariant this test guards.
    assert sum(hint in m for m in before_system_msgs) == 1

    config_payload = client.get(
        f"/api/v2/conversations/{conversation_id}/config"
    ).get_json()
    config_payload["chat"]["name"] = "after rename"
    patch_response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json=config_payload,
    )
    assert patch_response.status_code == 200

    after = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    after_system_msgs = [m["content"] for m in after["log"] if m["role"] == "system"]
    assert after["name"] == "after rename"
    assert len(after_system_msgs) == len(before_system_msgs)
    assert sum(hint in m for m in after_system_msgs) == 1
    assert [m["role"] for m in after["log"]] == [m["role"] for m in before["log"]]
    assert after["log"][-1]["content"] == "Rename/config patch sweep"


def test_v2_chat_config_patch_renews_webui_hint_with_earlier_wording(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """A conversation from before the hint was reworded keeps one, in new words."""
    from gptme.server import api_v2

    monkeypatch.setenv("GPTME_SERVE_HTML_HINT", "true")
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")

    earlier = (
        "Output format: you are in a web interface. "
        "For interactive content (dashboards, tables, diagrams), "
        "use ```html blocks — they render live in a sandboxed preview panel."
    )
    url = f"/api/v2/conversations/test-server-v2-old-hint-{random.randint(0, 1000000)}"
    with monkeypatch.context() as m:
        m.setattr(api_v2, "_WEBUI_HTML_HINT", earlier)
        created = client.put(
            url, json={"messages": [{"role": "user", "content": "Compare two offers"}]}
        )
    assert created.status_code == 200

    config = client.get(f"{url}/config").get_json()
    config["chat"]["interactive"] = False
    assert client.patch(f"{url}/config", json=config).status_code == 200

    log = client.get(url).get_json()["log"]
    hints = [m["content"] for m in log if "you are in a web interface" in m["content"]]
    assert hints == [api_v2._WEBUI_HTML_HINT]


def test_v2_chat_config_update_missing_conversation_returns_404(client: FlaskClient):
    """Test that updating config for a missing conversation returns a 404.

    Also asserts that no orphaned directory or config file is created on disk,
    and that the existence check fires before any side-effecting operations.
    """
    from gptme.dirs import get_logs_dir  # fmt: skip

    input_config = ChatConfig(model="openai/gpt-4o")
    input_config.tools = [t.name for t in get_toolchain(None) if not t.is_mcp]
    input_config.mcp = MCPConfig()

    conversation_id = "missing-conversation"
    logdir = get_logs_dir() / conversation_id

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json=input_config.to_dict(),
    )

    assert response.status_code == 404
    assert response.get_json() == {
        "error": f"Conversation not found: {conversation_id}"
    }
    # Ensure no orphaned directory or config file was created on disk
    assert not logdir.exists(), (
        f"Orphaned logdir was created at {logdir} despite 404 response"
    )


def test_v2_conversation_agent_avatar_missing_conversation_returns_404(
    client: FlaskClient,
):
    """Missing conversations should return 404 before creating config side effects."""
    import shutil  # fmt: skip

    from gptme.dirs import get_logs_dir  # fmt: skip

    conversation_id = "missing-avatar-conversation"
    logdir = get_logs_dir() / conversation_id
    if logdir.exists():
        shutil.rmtree(logdir)
    assert not logdir.exists()

    response = client.get(f"/api/v2/conversations/{conversation_id}/agent/avatar")

    assert response.status_code == 404
    assert response.get_json() == {
        "error": f"Conversation not found: {conversation_id}"
    }
    assert not logdir.exists(), (
        f"Orphaned logdir was created at {logdir} despite 404 response"
    )


def test_v2_conversation_agent_avatar_orphaned_logdir_returns_404(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Avatar endpoint should reject logdirs without a conversation log."""
    logdir = tmp_path / "logs" / "orphaned-avatar-conversation"
    logdir.mkdir(parents=True)

    monkeypatch.setattr("gptme.server.api_v2.get_logs_dir", lambda: tmp_path / "logs")

    response = client.get(
        "/api/v2/conversations/orphaned-avatar-conversation/agent/avatar"
    )

    assert response.status_code == 404
    assert response.get_json() == {
        "error": "Conversation not found: orphaned-avatar-conversation"
    }


@pytest.mark.parametrize(
    "body",
    [
        [],  # empty array — was rejected by old truthiness guard
        [1, 2, 3],  # non-empty array — the real regression: old guard accepted this
        "string",  # JSON string
        42,  # JSON number
    ],
)
def test_v2_chat_config_patch_rejects_non_object_json(
    client: FlaskClient, body: object
):
    """Config PATCH should reject JSON arrays/strings before config parsing."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json=body,
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "JSON body must be an object"}


@pytest.mark.parametrize("bad_env", [["a"], {"nested": "a"}])
def test_v2_chat_config_patch_rejects_compound_env(client: FlaskClient, bad_env):
    """A rejected API edit must not erase the previously saved env entry."""
    conversation_id = create_conversation(client)["conversation_id"]
    url = f"/api/v2/conversations/{conversation_id}/config"
    response = client.patch(url, json={"env": {"EXAMPLE_KEY": "original"}})
    assert response.status_code == 200

    response = client.patch(url, json={"env": {"EXAMPLE_KEY": bad_env}})

    assert response.status_code == 400
    assert "env.EXAMPLE_KEY must be a scalar value" in response.get_json()["error"]
    assert client.get(url).get_json()["env"]["EXAMPLE_KEY"] == "original"


@pytest.mark.parametrize("bad_workspace", [[], 42, {"path": "~/tmp"}])
def test_v2_chat_config_patch_rejects_invalid_workspace_type(
    client: FlaskClient, bad_workspace: object
):
    """Config PATCH should reject non-string workspace paths with 400."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"workspace": bad_workspace}},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "chat.workspace must be a string path"}


@pytest.mark.parametrize(
    ("tools_payload", "expected_error"),
    [
        ("shell", "tools must be a list of strings"),
        (["definitely-not-a-tool"], "Tool 'definitely-not-a-tool' not found"),
    ],
)
def test_v2_chat_config_patch_validates_tools_before_init(
    client: FlaskClient, tools_payload: object, expected_error: str
):
    """Config PATCH should reject malformed tool allowlists with 400."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"tools": tools_payload}},
    )

    assert response.status_code == 400
    data = response.get_json()
    assert expected_error in data["error"]


def test_v2_chat_config_patch_with_a_deleted_tool_file_keeps_the_saved_list(
    client: FlaskClient,
):
    """A tool file that is gone is skipped, as on resume, and comes back with it."""
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    chat_config = ChatConfig.load_or_create(logdir)
    chat_config.tools = ["shell", "missing-dir/missing_tool.py"]
    chat_config.save()

    url = f"/api/v2/conversations/{conversation_id}/config"
    response = client.patch(url, json={"chat": {"name": "renamed"}})
    assert response.status_code == 200
    saved = ChatConfig.from_logdir(logdir)
    assert saved.name == "renamed"
    assert saved.tools == ["shell", "missing-dir/missing_tool.py"]


def test_v2_chat_config_patch_saved_unknown_tool_is_400_and_repairable(
    client: FlaskClient,
):
    """A saved tool that cannot load refuses an unrelated PATCH with 400 (was
    500) and saves nothing; a valid `tools` patch repairs the conversation."""
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    chat_config = ChatConfig.load_or_create(logdir)
    chat_config.tools = ["definitely-not-a-tool"]
    chat_config.save()

    url = f"/api/v2/conversations/{conversation_id}/config"
    response = client.patch(url, json={"chat": {"name": "renamed"}})
    assert response.status_code == 400
    assert "error" in response.get_json()
    assert ChatConfig.from_logdir(logdir).name != "renamed"

    response = client.patch(url, json={"chat": {"tools": ["shell"]}})
    assert response.status_code == 200
    response = client.patch(url, json={"chat": {"name": "renamed"}})
    assert response.status_code == 200
    assert ChatConfig.from_logdir(logdir).name == "renamed"


@pytest.mark.parametrize(
    "bad_model",
    [12345, 3.14, True, ["gpt-4"], {"name": "gpt-4"}],
)
def test_v2_chat_config_patch_rejects_non_string_model(
    client: FlaskClient, bad_model: object
):
    """Config PATCH should reject non-string model values with 400 not 500."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"model": bad_model}},
    )

    assert response.status_code == 400
    assert "model must be a string" in response.get_json()["error"]


def test_v2_chat_config_patch_rejected_during_generation(client: FlaskClient):
    """Config PATCH should return 409 when a session is actively generating."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]

    with unittest.mock.patch(
        "gptme.server.api_v2.SessionManager.get_sessions_for_conversation"
    ) as mock_get:
        mock_session = unittest.mock.MagicMock()
        mock_session.generating = True
        mock_get.return_value = [mock_session]

        response = client.patch(
            f"/api/v2/conversations/{conversation_id}/config",
            json={"model": "openai/gpt-4o"},
        )

    assert response.status_code == 409
    assert "generation is in progress" in response.get_json()["error"]


def test_v2_conversation_delete_rejected_during_generation(client: FlaskClient):
    """Conversation DELETE should return 409 when a session is actively generating."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]

    with unittest.mock.patch(
        "gptme.server.api_v2.SessionManager.get_sessions_for_conversation"
    ) as mock_get:
        mock_session = unittest.mock.MagicMock()
        mock_session.generating = True
        mock_get.return_value = [mock_session]

        response = client.delete(f"/api/v2/conversations/{conversation_id}")

    assert response.status_code == 409
    assert "generation is in progress" in response.get_json()["error"]


def test_v2_conversation_delete_symlinked_conversation_keeps_target(
    client: FlaskClient, tmp_path
):
    """DELETE on a symlinked conversation dir removed the link only; rmtree raised
    OSError and answered 500 (same bug as `chats clean --delete`)."""
    from gptme.dirs import get_logs_dir

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    target = tmp_path / "elsewhere"
    logdir.rename(target)
    try:
        logdir.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")

    response = client.delete(f"/api/v2/conversations/{conversation_id}")

    assert response.status_code == 200
    assert not logdir.is_symlink()
    assert target.exists()


def test_v2_conversation_post_rejected_during_generation(client: FlaskClient):
    """Appending a message while generation is active should not race the worker."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]

    with unittest.mock.patch(
        "gptme.server.api_v2.SessionManager.get_sessions_for_conversation"
    ) as mock_get:
        mock_session = unittest.mock.MagicMock()
        mock_session.generating = True
        mock_get.return_value = [mock_session]

        response = client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "This should wait"},
        )

    assert response.status_code == 409
    assert "generation is in progress" in response.get_json()["error"]

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    assert all(msg["content"] != "This should wait" for msg in conversation["log"])


@pytest.mark.parametrize(
    ("command", "awaiting_reply"),
    [("/skills list", False), ("/shell echo marker", True)],
)
def test_v2_command_says_whether_a_reply_is_awaited(
    v2_conv, client: FlaskClient, command: str, awaiting_reply: bool
):
    """Clients skip /step when a command left nothing for the model to answer."""
    response = client.post(
        f"/api/v2/conversations/{v2_conv['conversation_id']}",
        json={"role": "user", "content": command},
    )
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["awaiting_reply"] is awaiting_reply


def test_v2_conversation_command_releases_lock_while_reserved(client: FlaskClient):
    """Slow commands reserve the conversation without retaining its lock."""
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    lock_was_available = False

    def handle_cmd_while_probing_lock(*_args, **_kwargs):
        nonlocal lock_was_available
        lock = SessionManager.conversation_lock(conversation_id)
        acquired = lock.acquire(blocking=False)
        lock_was_available = acquired
        if acquired:
            lock.release()
        assert SessionManager.command_is_active(conversation_id)
        return iter(())

    with unittest.mock.patch(
        "gptme.server.api_v2.handle_cmd", side_effect=handle_cmd_while_probing_lock
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "/help"},
        )

    assert response.status_code == 200
    assert lock_was_available
    assert not SessionManager.command_is_active(conversation_id)


def test_v2_step_rejected_while_conversation_command_is_active(client: FlaskClient):
    """Generation cannot start while a synchronous command owns the log."""
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]
    SessionManager.start_command(conversation_id)
    try:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id},
        )
    finally:
        SessionManager.finish_command(conversation_id)

    assert response.status_code == 409
    assert response.get_json()["error"] == "Generation already in progress"


def test_v2_step_rejected_while_other_session_generating(client: FlaskClient):
    """Step is rejected when a *different* session for the same conversation is generating."""
    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    with unittest.mock.patch(
        "gptme.server.api_v2_sessions.SessionManager.get_sessions_for_conversation"
    ) as mock_get:
        other_session = unittest.mock.MagicMock()
        other_session.generating = True
        mock_get.return_value = [other_session]

        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id},
        )

    assert response.status_code == 409
    assert response.get_json()["error"] == "Generation already in progress"


def test_v2_rerun_rejected_while_other_session_generating(client: FlaskClient):
    """Rerun is rejected when a *different* session for the same conversation is generating."""
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    other_session = SessionManager.create_session(conversation_id)
    other_session.generating = True
    try:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/rerun",
            json={"session_id": session_id},
        )
        assert response.status_code == 409
        assert (
            response.get_json()["error"]
            == "Cannot rerun while generation is in progress"
        )
    finally:
        other_session.generating = False
        SessionManager.remove_session(other_session.id)


def test_v2_tool_skip_rejected_while_other_session_generating(client: FlaskClient):
    """Skip is rejected when a *different* session for the same conversation is generating."""
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    tool_id = "tool-skip-cross-session"
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("shell", [], "echo hello", call_id="call-skip-1"),
    )

    other_session = SessionManager.create_session(conversation_id)
    other_session.generating = True
    try:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/tool/confirm",
            json={"session_id": session_id, "tool_id": tool_id, "action": "skip"},
        )
        assert response.status_code == 409
        assert response.get_json()["error"] == "Generation already in progress"
        # The pending tool must remain untouched so the client can retry
        assert tool_id in session.pending_tools
    finally:
        other_session.generating = False
        SessionManager.remove_session(other_session.id)
        session.pending_tools.pop(tool_id, None)


def test_v2_interrupt_stops_other_sessions_generation(client: FlaskClient):
    """Interrupt clears generation started by a *different* session for the conversation."""
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    other_session = SessionManager.create_session(conversation_id)
    other_session.generating = True
    other_session.generating_since = datetime.now(tz=timezone.utc)
    try:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": session_id},
        )
        assert response.status_code == 200
        assert response.get_json()["message"] == "Interrupted"
        assert other_session.generating is False
        assert other_session.generating_since is None
    finally:
        other_session.generating = False
        SessionManager.remove_session(other_session.id)


def test_start_step_thread_rejected_while_other_session_generating(v2_conv):
    """Tool-continuation steps must not start while a sibling session is generating."""
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import _start_step_thread

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None

    other_session = SessionManager.create_session(conversation_id)
    other_session.generating = True
    try:
        started = _start_step_thread(
            conversation_id,
            session,
            "openai/mock-model",
            Path("/tmp"),
            reserved=False,
        )
        assert started is False
        assert session.generating is False
    finally:
        other_session.generating = False
        SessionManager.remove_session(other_session.id)


def test_start_acp_step_thread_rejected_while_other_session_generating(v2_conv):
    """ACP steps must not start while a sibling session is generating."""
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import _start_acp_step_thread

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None

    other_session = SessionManager.create_session(conversation_id)
    other_session.generating = True
    try:
        started = _start_acp_step_thread(
            conversation_id=conversation_id,
            session=session,
            workspace=Path("/tmp"),
            reserved=False,
        )
        assert started is False
        assert session.generating is False
    finally:
        other_session.generating = False
        SessionManager.remove_session(other_session.id)


@pytest.mark.parametrize(
    ("method", "path", "json"),
    [
        ("PATCH", "/messages/0", {"content": "updated"}),
        ("DELETE", "/messages/0", None),
        ("POST", "/fork?after_message=0", None),
        ("DELETE", "", None),
        ("PATCH", "/config", {"model": "openai/gpt-4o"}),
    ],
)
def test_v2_mutations_rejected_while_conversation_command_is_active(
    client: FlaskClient, method: str, path: str, json: dict | None
):
    """Mutations cannot race a synchronous command's log snapshot."""
    from gptme.server.session_models import SessionManager

    conversation_id = create_conversation(client)["conversation_id"]
    SessionManager.start_command(conversation_id)
    try:
        response = client.open(
            f"/api/v2/conversations/{conversation_id}{path}", method=method, json=json
        )
    finally:
        SessionManager.finish_command(conversation_id)

    assert response.status_code == 409
    assert "generation is in progress" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("method", "path", "json"),
    [
        ("POST", "", {"role": "user", "content": "INTERJECTED"}),
        ("PATCH", "/messages/0", {"content": "updated"}),
        ("DELETE", "/messages/0", None),
        ("POST", "/fork?after_message=0", None),
        ("DELETE", "", None),
        ("PATCH", "/config", {"model": "openai/gpt-4o"}),
    ],
)
def test_v2_mutations_rejected_while_tool_is_executing(
    client: FlaskClient, method: str, path: str, json: dict | None
):
    """Conversation mutations must return 409 while a confirmed tool is executing."""
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    session._executing_tools.add("tool-running-1")
    try:
        response = client.open(
            f"/api/v2/conversations/{conversation_id}{path}", method=method, json=json
        )
    finally:
        session._executing_tools.discard("tool-running-1")

    assert response.status_code == 409
    assert "generation is in progress" in response.get_json()["error"]


def test_v2_step_and_rerun_rejected_while_tool_is_executing(client: FlaskClient):
    """/step and /rerun must return 409 while any session is executing a tool."""
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    other_session = SessionManager.create_session(conversation_id)
    other_session._executing_tools.add("tool-running-sibling")
    try:
        step_resp = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id},
        )
        rerun_resp = client.post(
            f"/api/v2/conversations/{conversation_id}/rerun",
            json={"session_id": session_id},
        )
    finally:
        other_session._executing_tools.discard("tool-running-sibling")
        SessionManager.remove_session(other_session.id)

    assert step_resp.status_code == 409
    assert step_resp.get_json()["error"] == "Generation already in progress"
    assert rerun_resp.status_code == 409
    assert (
        rerun_resp.get_json()["error"] == "Cannot rerun while generation is in progress"
    )


def test_v2_confirmed_tool_blocks_interjected_message_and_step(client: FlaskClient):
    """Repro for #5138 defect #1: manually confirmed executing tool blocks POST and /step."""
    import threading

    from gptme.message import Message
    from gptme.server.session_models import SessionManager
    from gptme.tools import init_tools

    init_tools(["shell"])
    convname = f"test-tool-guard-{random.randint(0, 1000000)}"
    put_resp = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "prompt": "none",
            "messages": [
                {"role": "user", "content": "run command"},
                {
                    "role": "assistant",
                    "content": "```shell\nsleep 3; echo TOOL_DONE\n```",
                },
            ],
        },
    )
    assert put_resp.status_code == 200
    session_id = put_resp.get_json()["session_id"]

    rerun_resp = client.post(
        f"/api/v2/conversations/{convname}/rerun",
        json={"session_id": session_id},
    )
    assert rerun_resp.status_code == 200
    tool_id = rerun_resp.get_json()["tool_ids"][0]

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_execute(*_args, **_kwargs):
        started.set()
        release.wait(timeout=5)
        yield Message("system", "Ran command: TOOL_DONE")

    def mark_continuation(*_args, **_kwargs):
        finished.set()
        return True

    with (
        unittest.mock.patch(
            "gptme.tools.base.ToolUse.execute", side_effect=slow_execute
        ),
        unittest.mock.patch(
            "gptme.server.session_step._start_step_thread",
            side_effect=mark_continuation,
        ),
        unittest.mock.patch("gptme.server.session_step._compact_after_tool_results"),
    ):
        try:
            confirm_resp = client.post(
                f"/api/v2/conversations/{convname}/tool/confirm",
                json={
                    "session_id": session_id,
                    "tool_id": tool_id,
                    "action": "confirm",
                },
            )
            assert confirm_resp.status_code == 200
            assert started.wait(timeout=3), "tool worker did not start"

            post_resp = client.post(
                f"/api/v2/conversations/{convname}",
                json={"role": "user", "content": "INTERJECTED"},
            )
            step_resp = client.post(
                f"/api/v2/conversations/{convname}/step",
                json={"session_id": session_id, "model": "openai/gpt-4o"},
            )

            assert post_resp.status_code == 409
            assert step_resp.status_code == 409
        finally:
            release.set()
            if started.is_set():
                finished.wait(timeout=3)
            session = SessionManager.get_session(session_id)
            if session is not None:
                session.generating = False

        assert finished.is_set(), "tool worker did not finish"

    conv_data = client.get(f"/api/v2/conversations/{convname}").get_json()
    assert conv_data is not None
    contents = [m["content"] for m in conv_data["log"]]
    assert any("TOOL_DONE" in c for c in contents)
    assert all("INTERJECTED" not in c for c in contents)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("hang_in", ["setup", "execute"])
def test_v2_interrupted_hung_tool_does_not_block_next_turn(
    client: FlaskClient, hang_in: str
):
    """After /interrupt, a hung tool must not block /step or that turn's tool replies."""
    import threading

    from gptme.message import Message
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import prepare_execution_environment
    from gptme.tools import init_tools

    init_tools(["shell"])
    convname = f"test-hung-tool-{random.randint(0, 1000000)}"
    put_resp = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "prompt": "none",
            "messages": [
                {"role": "user", "content": "run command"},
                {"role": "assistant", "content": "```shell\nsleep 999\n```"},
            ],
        },
    )
    assert put_resp.status_code == 200
    session_id = put_resp.get_json()["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None

    rerun_resp = client.post(
        f"/api/v2/conversations/{convname}/rerun",
        json={"session_id": session_id},
    )
    assert rerun_resp.status_code == 200
    tool_id = rerun_resp.get_json()["tool_ids"][0]

    hung = threading.Event()
    release = threading.Event()
    hung_threads: list[threading.Thread] = []
    streams: list[str] = []

    def hang_once():
        if not hung.is_set():
            hung_threads.append(threading.current_thread())
            hung.set()
            release.wait(timeout=30)

    def fake_setup(*args, **kwargs):
        if hang_in == "setup":
            hang_once()
        return prepare_execution_environment(*args, **kwargs)

    def fake_execute(*_args, **_kwargs):
        if hang_in == "execute":
            hang_once()
        yield Message("system", "Ran command")

    def fake_stream(*_args, **_kwargs):
        streams.append("FINAL_REPLY" if streams else "```shell\necho next\n```")
        yield streams[-1] + "\n"

    step_mod = "gptme.server.session_step"
    with (
        unittest.mock.patch(f"{step_mod}.prepare_execution_environment", fake_setup),
        unittest.mock.patch("gptme.tools.base.ToolUse.execute", fake_execute),
        unittest.mock.patch(f"{step_mod}._stream", fake_stream),
        unittest.mock.patch(f"{step_mod}._try_auto_name_and_notify"),
        unittest.mock.patch(f"{step_mod}._compact_after_tool_results"),
    ):
        try:
            confirm_resp = client.post(
                f"/api/v2/conversations/{convname}/tool/confirm",
                json={
                    "session_id": session_id,
                    "tool_id": tool_id,
                    "action": "confirm",
                },
            )
            assert confirm_resp.status_code == 200
            assert hung.wait(timeout=5), "tool worker did not hang"

            interrupt_resp = client.post(
                f"/api/v2/conversations/{convname}/interrupt",
                json={"session_id": session_id},
            )
            assert interrupt_resp.status_code == 200

            # The WebUI posts the next user message before it calls /step.
            post_resp = client.post(
                f"/api/v2/conversations/{convname}",
                json={"role": "user", "content": "NEXT_TURN"},
            )
            assert post_resp.status_code == 200, post_resp.get_json()

            step_resp = client.post(
                f"/api/v2/conversations/{convname}/step",
                json={
                    "session_id": session_id,
                    "model": "openai/mock-model",
                    "auto_confirm": True,
                },
            )
            assert step_resp.status_code == 200, step_resp.get_json()

            # The new turn runs its own tool and still gets the follow-up reply.
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and (
                len(streams) < 2 or session.generating
            ):
                time.sleep(0.01)
            assert len(streams) == 2, "follow-up reply waited on the hung tool"
            assert not session.generating

            if hang_in == "execute":
                # The tool can still write its result, so mutations keep waiting.
                delete_resp = client.delete(f"/api/v2/conversations/{convname}")
                assert delete_resp.status_code == 409
        finally:
            release.set()
            for thread in hung_threads:
                thread.join(timeout=5)

    assert len(streams) == 2, "the revoked tool must not start another reply"
    assert not session._executing_tools
    log = client.get(f"/api/v2/conversations/{convname}").get_json()["log"]
    assert "NEXT_TURN" in [m["content"] for m in log], "late tool write lost it"


def test_v2_rerun_allowed_while_interrupted_tool_is_still_executing(
    client: FlaskClient,
):
    """/rerun waits on current-epoch tools only, like /step."""
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None
    session._executing_tools.add("tool-hung")
    session._executing_tool_epochs["tool-hung"] = session.step_seq
    try:
        interrupt_resp = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": session_id},
        )
        assert interrupt_resp.status_code == 200
        rerun_resp = client.post(
            f"/api/v2/conversations/{conversation_id}/rerun",
            json={"session_id": session_id},
        )
    finally:
        session._executing_tools.discard("tool-hung")
        session._executing_tool_epochs.pop("tool-hung", None)

    # Past the busy guard: this conversation just has nothing to rerun.
    assert rerun_resp.status_code == 400, rerun_resp.get_json()
    assert rerun_resp.get_json()["error"] == "No assistant message found"


@pytest.mark.usefixtures("manual_approval")
def test_v2_delete_rejected_during_approval_to_worker_handoff(client: FlaskClient):
    """DELETE must 409 between manual tool approval and the worker loading the log."""
    import threading

    from gptme.message import Message
    from gptme.server.session_models import SessionManager
    from gptme.tools import init_tools

    init_tools(["shell"])
    convname = f"test-handoff-delete-{random.randint(0, 1000000)}"
    put_resp = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "prompt": "none",
            "messages": [
                {"role": "user", "content": "run command"},
                {
                    "role": "assistant",
                    "content": "```shell\necho HANDOFF_OK\n```",
                },
            ],
        },
    )
    assert put_resp.status_code == 200
    session_id = put_resp.get_json()["session_id"]

    rerun_resp = client.post(
        f"/api/v2/conversations/{convname}/rerun",
        json={"session_id": session_id},
    )
    assert rerun_resp.status_code == 200
    tool_id = rerun_resp.get_json()["tool_ids"][0]

    handoff_entered = threading.Event()
    release_handoff = threading.Event()
    finished = threading.Event()

    def pause_before_load(*_args, **_kwargs):
        handoff_entered.set()
        release_handoff.wait(timeout=5)

    def fast_execute(*_args, **_kwargs):
        yield Message("system", "Ran command: HANDOFF_OK")

    def mark_continuation(*_args, **_kwargs):
        finished.set()
        return True

    with (
        unittest.mock.patch(
            "gptme.server.session_step.prepare_execution_environment",
            side_effect=pause_before_load,
        ),
        unittest.mock.patch(
            "gptme.tools.base.ToolUse.execute", side_effect=fast_execute
        ),
        unittest.mock.patch(
            "gptme.server.session_step._start_step_thread",
            side_effect=mark_continuation,
        ),
        unittest.mock.patch("gptme.server.session_step._compact_after_tool_results"),
    ):
        try:
            confirm_resp = client.post(
                f"/api/v2/conversations/{convname}/tool/confirm",
                json={
                    "session_id": session_id,
                    "tool_id": tool_id,
                    "action": "confirm",
                },
            )
            assert confirm_resp.status_code == 200
            assert handoff_entered.wait(timeout=3), "tool worker did not enter handoff"

            # Worker has not reached LogManager.load or pending_tools.pop yet;
            # DELETE must still see the conversation busy and return 409.
            delete_resp = client.delete(f"/api/v2/conversations/{convname}")
            assert delete_resp.status_code == 409
            assert "generation is in progress" in delete_resp.get_json()["error"]
        finally:
            release_handoff.set()
            if handoff_entered.is_set():
                finished.wait(timeout=3)
            session = SessionManager.get_session(session_id)
            if session is not None:
                session.generating = False

        assert finished.is_set(), "tool worker did not finish"

    conv_data = client.get(f"/api/v2/conversations/{convname}").get_json()
    assert conv_data is not None
    assert any("HANDOFF_OK" in m["content"] for m in conv_data["log"])


def test_v2_two_branch_tool_continuations_preserve_first_branch_reply(
    v2_conv, monkeypatch
):
    """When two sessions run tools on different branches, both branches get replies."""
    import threading

    import gptme.server.session_step as step_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_a = SessionManager.get_session(v2_conv["session_id"])
    assert session_a is not None
    session_b = SessionManager.create_session(conversation_id)

    tool_a_id = "tool-branch-main"
    tool_b_id = "tool-branch-alt"
    session_a.pending_tools[tool_a_id] = ToolExecution(
        tool_id=tool_a_id,
        tooluse=ToolUse("shell", [], "echo main", call_id="call-main"),
        branch="main",
    )
    session_b.pending_tools[tool_b_id] = ToolExecution(
        tool_id=tool_b_id,
        tooluse=ToolUse("shell", [], "echo alt", call_id="call-alt"),
        branch="alt",
    )

    real_load = LogManager.load.__func__  # type: ignore[attr-defined]

    @classmethod  # type: ignore[misc]
    def load_any_branch(cls, logdir, branch="main", **kwargs):
        return real_load(cls, logdir, branch="main", **kwargs)

    tool_b_started = threading.Event()
    release_tool_b = threading.Event()
    all_done = threading.Event()
    started_continuations: list[tuple[str, str]] = []
    continuation_threads: list[threading.Thread] = []

    def fake_execute(self, log=None, workspace=None, on_result_message=None):
        if self.call_id == "call-alt":
            tool_b_started.set()
            release_tool_b.wait(timeout=5)
            yield Message("system", "alt result")
        else:
            yield Message("system", "main result")

    def fake_start_step_thread(
        conv_id, sess, model, workspace, branch="main", **kwargs
    ):
        started_continuations.append((sess.id, branch))

        def finish_step() -> None:
            with sess.step_lock:
                sess.generating = False
                sess.generating_since = None
            drain = getattr(step_mod, "_drain_pending_tool_continuations", None)
            if drain is not None:
                drain(conv_id)
            if len(started_continuations) >= 2:
                all_done.set()

        t = threading.Thread(target=finish_step, daemon=True)
        continuation_threads.append(t)
        t.start()
        return True

    monkeypatch.setattr(LogManager, "load", load_any_branch)
    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "gptme.server.session_step._compact_after_tool_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr("gptme.tools.base.ToolUse.execute", fake_execute)
    monkeypatch.setattr(step_mod, "_start_step_thread", fake_start_step_thread)

    t_b: threading.Thread | None = None
    t_a: threading.Thread | None = None
    try:
        t_b = step_mod.start_tool_execution(
            conversation_id,
            session_b,
            tool_b_id,
            None,
            "openai/mock-model",
            ChatConfig(),
            branch="alt",
        )
        assert tool_b_started.wait(timeout=3), "alt tool did not start"

        t_a = step_mod.start_tool_execution(
            conversation_id,
            session_a,
            tool_a_id,
            None,
            "openai/mock-model",
            ChatConfig(),
            branch="main",
        )
        t_a.join(timeout=3)
        assert not t_a.is_alive(), "main tool did not finish"

        # While alt tool is still running, main must wait instead of overlapping.
        assert started_continuations == []

        release_tool_b.set()
        t_b.join(timeout=3)
        assert not t_b.is_alive(), "alt tool did not finish"

        assert all_done.wait(timeout=3), (
            f"Expected both branches to continue, got {started_continuations}"
        )
        for t in continuation_threads:
            t.join(timeout=3)
    finally:
        release_tool_b.set()
        if t_a is not None:
            t_a.join(timeout=3)
        if t_b is not None:
            t_b.join(timeout=3)
        for t in continuation_threads:
            t.join(timeout=3)
        SessionManager.remove_session(session_b.id)
        clear_pending = getattr(SessionManager, "clear_pending_continuations", None)
        if clear_pending is not None:
            clear_pending(conversation_id)

    assert started_continuations == [
        (session_b.id, "alt"),
        (session_a.id, "main"),
    ]


def test_v2_two_branch_tool_continuations_end_to_end_step_finally(
    client: FlaskClient, monkeypatch
):
    """Real step() completion drains a sibling branch's queued tool continuation."""
    import threading

    import gptme.server.session_step as step_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    convname = f"test-two-branch-e2e-{random.randint(0, 1000000)}"
    put_resp = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "prompt": "none",
            "messages": [
                {"role": "user", "content": "run tools"},
            ],
        },
    )
    assert put_resp.status_code == 200
    session_a = SessionManager.get_session(put_resp.get_json()["session_id"])
    assert session_a is not None
    session_b = SessionManager.create_session(convname)

    # Create a real second branch in the conversation log.
    manager = LogManager.load(convname, lock=False)
    alt_logfile = manager.logdir / "branches" / "alt.jsonl"
    alt_logfile.parent.mkdir(parents=True, exist_ok=True)
    alt_logfile.write_text(manager.logfile.read_text())

    tool_a_id = "tool-e2e-main"
    tool_b_id = "tool-e2e-alt"
    session_a.pending_tools[tool_a_id] = ToolExecution(
        tool_id=tool_a_id,
        tooluse=ToolUse("shell", [], "echo main", call_id="call-e2e-main"),
        branch="main",
    )
    session_b.pending_tools[tool_b_id] = ToolExecution(
        tool_id=tool_b_id,
        tooluse=ToolUse("shell", [], "echo alt", call_id="call-e2e-alt"),
        branch="alt",
    )

    tool_b_started = threading.Event()
    release_tool_b = threading.Event()
    both_replied = threading.Event()
    step_branches: list[str] = []
    active_steps = 0
    max_concurrent_steps = 0
    step_count_lock = threading.Lock()

    def fake_execute(self, log=None, workspace=None, on_result_message=None):
        if self.call_id == "call-e2e-alt":
            tool_b_started.set()
            release_tool_b.wait(timeout=5)
            yield Message("system", "alt tool output")
        else:
            yield Message("system", "main tool output")

    def fake_stream(messages, model, *args, **kwargs):
        nonlocal active_steps, max_concurrent_steps
        # Identify branch from the tool output persisted on that branch.
        joined = "\n".join(m.content for m in messages)
        branch_tag = "alt" if "alt tool output" in joined else "main"
        with step_count_lock:
            active_steps += 1
            max_concurrent_steps = max(max_concurrent_steps, active_steps)
            step_branches.append(branch_tag)
        try:
            yield f"Reply for {branch_tag}"
        finally:
            with step_count_lock:
                active_steps -= 1
                if len(step_branches) >= 2:
                    both_replied.set()

    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "gptme.server.session_step._compact_after_tool_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr("gptme.tools.base.ToolUse.execute", fake_execute)
    monkeypatch.setattr("gptme.server.session_step._stream", fake_stream)

    t_b: threading.Thread | None = None
    t_a: threading.Thread | None = None
    try:
        t_b = step_mod.start_tool_execution(
            convname,
            session_b,
            tool_b_id,
            None,
            "local/test",
            ChatConfig(model="local/test", stream=True),
            branch="alt",
        )
        assert tool_b_started.wait(timeout=3), "alt tool did not start"

        t_a = step_mod.start_tool_execution(
            convname,
            session_a,
            tool_a_id,
            None,
            "local/test",
            ChatConfig(model="local/test", stream=True),
            branch="main",
        )
        t_a.join(timeout=3)
        assert not t_a.is_alive(), "main tool did not finish"
        assert step_branches == []

        release_tool_b.set()
        t_b.join(timeout=3)
        assert not t_b.is_alive(), "alt tool did not finish"

        assert both_replied.wait(timeout=5), (
            f"Expected replies on both branches, got {step_branches}"
        )
        # Wait until both step threads finish writing and releasing generating.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and SessionManager.conversation_generating(
            convname
        ):
            time.sleep(0.02)
    finally:
        release_tool_b.set()
        if t_a is not None:
            t_a.join(timeout=3)
        if t_b is not None:
            t_b.join(timeout=3)
        SessionManager.remove_session(session_b.id)
        clear_pending = getattr(SessionManager, "clear_pending_continuations", None)
        if clear_pending is not None:
            clear_pending(convname)

    assert step_branches == ["alt", "main"]
    assert max_concurrent_steps == 1
    main_msgs = [
        m.content
        for m in LogManager.load(convname, branch="main", lock=False).log.messages
    ]
    alt_msgs = [
        m.content
        for m in LogManager.load(convname, branch="alt", lock=False).log.messages
    ]
    assert "Reply for main" in main_msgs
    assert "Reply for alt" in alt_msgs


def test_v2_same_branch_two_session_tools_coalesce_to_one_continuation(
    v2_conv, monkeypatch
):
    """Two sessions running tools on the same branch must produce one continuation."""
    import threading

    import gptme.server.session_step as step_mod
    from gptme.message import Message
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session_a = SessionManager.get_session(v2_conv["session_id"])
    assert session_a is not None
    session_b = SessionManager.create_session(conversation_id)

    tool_a_id = "tool-same-branch-a"
    tool_b_id = "tool-same-branch-b"
    session_a.pending_tools[tool_a_id] = ToolExecution(
        tool_id=tool_a_id,
        tooluse=ToolUse("shell", [], "echo a", call_id="call-same-a"),
        branch="main",
    )
    session_b.pending_tools[tool_b_id] = ToolExecution(
        tool_id=tool_b_id,
        tooluse=ToolUse("shell", [], "echo b", call_id="call-same-b"),
        branch="main",
    )

    tool_b_started = threading.Event()
    release_tool_b = threading.Event()
    started_continuations: list[tuple[str, str]] = []
    continuation_threads: list[threading.Thread] = []

    def fake_execute(self, log=None, workspace=None, on_result_message=None):
        if self.call_id == "call-same-b":
            tool_b_started.set()
            release_tool_b.wait(timeout=5)
            yield Message("system", "b result")
        else:
            yield Message("system", "a result")

    def fake_start_step_thread(
        conv_id, sess, model, workspace, branch="main", **kwargs
    ):
        started_continuations.append((sess.id, branch))

        def finish_step() -> None:
            with sess.step_lock:
                sess.generating = False
                sess.generating_since = None
            drain = getattr(step_mod, "_drain_pending_tool_continuations", None)
            if drain is not None:
                drain(conv_id)

        t = threading.Thread(target=finish_step, daemon=True)
        continuation_threads.append(t)
        t.start()
        return True

    monkeypatch.setattr(
        "gptme.server.session_step.prepare_execution_environment",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "gptme.server.session_step._compact_after_tool_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr("gptme.tools.base.ToolUse.execute", fake_execute)
    monkeypatch.setattr(step_mod, "_start_step_thread", fake_start_step_thread)

    t_b: threading.Thread | None = None
    t_a: threading.Thread | None = None
    try:
        t_b = step_mod.start_tool_execution(
            conversation_id,
            session_b,
            tool_b_id,
            None,
            "openai/mock-model",
            ChatConfig(),
            branch="main",
        )
        assert tool_b_started.wait(timeout=3)

        t_a = step_mod.start_tool_execution(
            conversation_id,
            session_a,
            tool_a_id,
            None,
            "openai/mock-model",
            ChatConfig(),
            branch="main",
        )
        t_a.join(timeout=3)
        assert started_continuations == []

        release_tool_b.set()
        t_b.join(timeout=3)
        for t in continuation_threads:
            t.join(timeout=3)
    finally:
        release_tool_b.set()
        if t_a is not None:
            t_a.join(timeout=3)
        if t_b is not None:
            t_b.join(timeout=3)
        for t in continuation_threads:
            t.join(timeout=3)
        SessionManager.remove_session(session_b.id)
        clear_pending = getattr(SessionManager, "clear_pending_continuations", None)
        if clear_pending is not None:
            clear_pending(conversation_id)

    assert started_continuations == [(session_b.id, "main")]


def _run_failing_tool_worker(
    v2_conv: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    while_starting: Callable[[str, Any], None] = lambda *_: None,
    reserved: bool = False,
) -> tuple[Any, list[BaseException | None]]:
    """Fail a tool worker's startup after ``while_starting`` ran against its claim.

    Returns the worker's session and the exceptions that ended the thread.
    """
    import threading

    import gptme.server.session_step as step_mod
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None
    session.pending_tools["tool-fails"] = ToolExecution(
        tool_id="tool-fails",
        tooluse=ToolUse("shell", [], "echo main", call_id="call-fails"),
        branch="main",
    )
    if reserved:
        session.generating = True
        session.generating_since = datetime.now(tz=timezone.utc)

    starting = threading.Event()
    fail_now = threading.Event()
    thread_errors: list[BaseException | None] = []

    def fail_startup(**_kwargs: object) -> None:
        starting.set()
        assert fail_now.wait(timeout=5)
        raise RuntimeError("startup failed")

    monkeypatch.setattr(step_mod, "prepare_execution_environment", fail_startup)
    monkeypatch.setattr(
        threading, "excepthook", lambda args: thread_errors.append(args.exc_value)
    )
    worker = step_mod.start_tool_execution(
        conversation_id,
        session,
        "tool-fails",
        None,
        "openai/mock-model",
        ChatConfig(),
        branch="main",
        reserved=reserved,
    )
    try:
        assert starting.wait(timeout=3)
        while_starting(conversation_id, session)
    finally:
        fail_now.set()
        worker.join(timeout=3)
    assert not worker.is_alive()
    return session, thread_errors


@pytest.mark.parametrize("reserved", [False, True])
def test_tool_startup_failure_drains_sibling_continuation(
    v2_conv: dict[str, str], monkeypatch: pytest.MonkeyPatch, reserved: bool
) -> None:
    """A reply queued behind a worker's claim starts when that worker dies."""
    import gptme.server.session_step as step_mod
    from gptme.server.session_models import PendingToolContinuation, SessionManager

    conversation_id = v2_conv["conversation_id"]
    sibling = SessionManager.create_session(conversation_id)
    started: list[tuple[str, str]] = []

    def record_start(_conv_id, session, _model, _workspace, branch="main", **_kwargs):
        started.append((session.id, branch))
        return True

    def queue_sibling(conv_id: str, _session: Any) -> None:
        SessionManager.queue_tool_continuation(
            conv_id,
            PendingToolContinuation(
                session=sibling,
                model="openai/mock-model",
                workspace=Path("/tmp"),
                branch="alt",
                step_seq=sibling.step_seq,
            ),
        )
        # The worker's claim keeps the conversation busy, so this must wait.
        assert step_mod._drain_pending_tool_continuations(conv_id) is False
        assert started == []

    monkeypatch.setattr(step_mod, "_start_step_thread", record_start)
    retries: list[str] = []
    monkeypatch.setattr(SessionManager, "retry_deferred_watch_wakes", retries.append)
    try:
        session, errors = _run_failing_tool_worker(
            v2_conv, monkeypatch, while_starting=queue_sibling, reserved=reserved
        )
        assert [str(e) for e in errors] == ["startup failed"]
        assert started == [(sibling.id, "alt")]
        # The started reply owns the conversation: a wake now would be refused.
        assert retries == []
        assert session.generating is False
        # The failed call stays approvable.
        assert "tool-fails" in session.pending_tools
        assert not session._executing_tools
    finally:
        SessionManager.remove_session(sibling.id)
        SessionManager.clear_pending_continuations(conversation_id)


def test_tool_startup_failure_retries_deferred_watch_wakes(
    v2_conv: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no queued reply, wakes refused during the claim are retried."""
    from gptme.server.session_models import SessionManager

    retries: list[str] = []
    monkeypatch.setattr(SessionManager, "retry_deferred_watch_wakes", retries.append)
    _, errors = _run_failing_tool_worker(v2_conv, monkeypatch)
    assert [str(e) for e in errors] == ["startup failed"]
    assert retries == [v2_conv["conversation_id"]]


def test_tool_startup_failure_releases_reservation(
    v2_conv: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reserved worker (/rerun) that dies at startup must not wedge the chat."""
    session, errors = _run_failing_tool_worker(v2_conv, monkeypatch, reserved=True)
    assert [str(e) for e in errors] == ["startup failed"]
    assert session.generating is False
    assert session.generating_since is None


def test_tool_startup_failure_survives_failing_wake_retry(
    v2_conv: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing drain or wake must not replace the worker's own exception."""
    from gptme.server.session_models import SessionManager

    def fail_retry(_conversation_id: str) -> None:
        raise OSError("wake failed")

    monkeypatch.setattr(SessionManager, "retry_deferred_watch_wakes", fail_retry)
    _, errors = _run_failing_tool_worker(v2_conv, monkeypatch)
    assert [str(e) for e in errors] == ["startup failed"]


def test_tool_startup_failure_leaves_newer_generation_alone(
    v2_conv: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale worker's failure neither releases nor drains into a newer step."""
    import gptme.server.session_step as step_mod
    from gptme.server.session_models import PendingToolContinuation, SessionManager

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None
    sibling = SessionManager.create_session(conversation_id)
    started: list[str] = []

    def record_start(_conv_id, session, *_args, **_kwargs):
        started.append(session.id)
        return True

    def supersede(conv_id: str, session: Any) -> None:
        SessionManager.queue_tool_continuation(
            conv_id,
            PendingToolContinuation(
                session=sibling,
                model="openai/mock-model",
                workspace=Path("/tmp"),
                branch="alt",
                step_seq=sibling.step_seq,
            ),
        )
        with session.step_lock:
            session.step_seq += 1
            session.generating = True

    monkeypatch.setattr(step_mod, "_start_step_thread", record_start)
    try:
        _run_failing_tool_worker(
            v2_conv, monkeypatch, while_starting=supersede, reserved=True
        )
        assert session.generating is True
        assert started == []
        assert SessionManager.pop_pending_continuation(conversation_id) is not None
    finally:
        with session.step_lock:
            session.generating = False
        SessionManager.remove_session(sibling.id)
        SessionManager.clear_pending_continuations(conversation_id)


def test_drain_pending_tool_continuations_releases_reservation_on_dispatch_failure(
    v2_conv: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed _start_step_thread dispatch must roll back the drained session reservation."""
    import gptme.server.session_step as step_mod
    from gptme.server.session_models import PendingToolContinuation, SessionManager

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None

    def queue_continuation() -> int:
        seq = session.step_seq
        SessionManager.queue_tool_continuation(
            conversation_id,
            PendingToolContinuation(
                session=session,
                model="openai/mock-model",
                workspace=Path("/tmp"),
                branch="alt",
                step_seq=seq,
            ),
        )
        return seq

    def raise_on_start(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("step thread spawn failed")

    try:
        # 1) Exception from _start_step_thread releases reservation and re-raises.
        seq_before = queue_continuation()
        monkeypatch.setattr(step_mod, "_start_step_thread", raise_on_start)
        with pytest.raises(RuntimeError, match="step thread spawn failed"):
            step_mod._drain_pending_tool_continuations(conversation_id)
        assert session.step_seq == seq_before + 1
        assert session.generating is False
        assert session.generating_since is None

        # 2) False return from _start_step_thread releases reservation and returns False.
        seq_before = queue_continuation()
        monkeypatch.setattr(
            step_mod, "_start_step_thread", lambda *_args, **_kwargs: False
        )
        assert step_mod._drain_pending_tool_continuations(conversation_id) is False
        assert session.step_seq == seq_before + 1
        assert session.generating is False
        assert session.generating_since is None
    finally:
        with session.step_lock:
            session.generating = False
            session.generating_since = None
        SessionManager.clear_pending_continuations(conversation_id)


def test_v2_pending_tool_does_not_block_message_post(client: FlaskClient):
    """A pending (unconfirmed) tool must not trigger the executing-tool 409 guard."""
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None

    session.pending_tools["pending-1"] = ToolExecution(
        tool_id="pending-1",
        tooluse=ToolUse("shell", [], "echo hi"),
    )
    try:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "Follow-up while tool is pending"},
        )
    finally:
        session.pending_tools.pop("pending-1", None)

    assert response.status_code == 200


def test_start_step_threads_rejected_while_tool_is_executing(v2_conv):
    """Direct step starters must not reserve while a tool is executing."""
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import _start_acp_step_thread, _start_step_thread

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None

    session._executing_tools.add("tool-running-direct")
    try:
        assert (
            _start_step_thread(
                conversation_id,
                session,
                "openai/mock-model",
                Path("/tmp"),
                reserved=False,
            )
            is False
        )
        assert (
            _start_acp_step_thread(
                conversation_id=conversation_id,
                session=session,
                workspace=Path("/tmp"),
                reserved=False,
            )
            is False
        )
        assert session.generating is False
    finally:
        session._executing_tools.discard("tool-running-direct")


def test_v2_conversation_delete_rechecks_existence_under_lock(client: FlaskClient):
    """A DELETE serialized behind another deletion should return 404, not 500."""
    from gptme.dirs import get_logs_dir

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    logdir = get_logs_dir() / conversation_id

    class DeleteBeforeLock:
        def __enter__(self):
            import shutil

            shutil.rmtree(logdir)

        def __exit__(self, *_args):
            return None

    with unittest.mock.patch(
        "gptme.server.api_v2.SessionManager.conversation_lock",
        return_value=DeleteBeforeLock(),
    ):
        response = client.delete(f"/api/v2/conversations/{conversation_id}")

    assert response.status_code == 404
    assert response.get_json() == {
        "error": f"Conversation not found: {conversation_id}"
    }


def test_v2_conversation_delete_while_cwd_inside_keeps_server_usable(
    client: FlaskClient,
):
    """Deleting the conversation the process is chdir'd into must not brick PUT.

    In-process Python cells and CLI/subagent ``chat()`` may still os.chdir()
    into a conversation workspace; deleting that conversation left the server
    with a vanished cwd and every later conversation create returned 500
    (Path.cwd() -> FileNotFoundError) until restart. Hit in production by the
    gptme.ai chat probe (gptme-cloud#1063).
    """
    import os

    from gptme.dirs import get_logs_dir

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    workspace = get_logs_dir() / conversation_id / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    original_cwd = os.getcwd()
    os.chdir(workspace)  # what a leftover process-wide chdir looks like
    try:
        response = client.delete(f"/api/v2/conversations/{conversation_id}")
        assert response.status_code == 200
        assert Path.cwd().exists()

        created = client.put(
            f"/api/v2/conversations/{conversation_id}-next",
            json={"messages": [{"role": "system", "content": "hi"}]},
        )
        assert created.status_code == 200, created.get_json()
    finally:
        os.chdir(original_cwd)


def test_v2_conversation_delete_with_already_vanished_cwd_recovers(
    client: FlaskClient, tmp_path: Path
):
    """A DELETE issued while the process cwd is already gone must still recover.

    Complements the sibling test above: that one covers the cwd being removed
    *by* the DELETE; this one covers recovering when the cwd had already
    vanished before the request (the FileNotFoundError branch of
    _leave_dir_before_delete), which must not brick later PUTs either.
    """
    import os
    import shutil

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    doomed = tmp_path / "vanished"
    doomed.mkdir()
    original_cwd = os.getcwd()
    os.chdir(doomed)
    shutil.rmtree(doomed)  # cwd is now gone; do not chdir back
    try:
        response = client.delete(f"/api/v2/conversations/{conversation_id}")
        assert response.status_code == 200
        assert Path.cwd().exists()

        created = client.put(
            f"/api/v2/conversations/{conversation_id}-next",
            json={"messages": [{"role": "system", "content": "hi"}]},
        )
        assert created.status_code == 200, created.get_json()
    finally:
        os.chdir(original_cwd)


def test_v2_chat_config_patch_loads_log_under_conversation_lock(
    client: FlaskClient,
):
    """Config PATCH must not retain a stale log snapshot while waiting on /step."""
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager

    conv = create_conversation(client)
    conversation_id = conv["conversation_id"]
    lock = unittest.mock.MagicMock()
    lock.held = False
    lock.__enter__.side_effect = lambda: setattr(lock, "held", True)
    lock.__exit__.side_effect = lambda *_: setattr(lock, "held", False)
    real_load = LogManager.load
    loaded_while_locked: list[bool] = []

    def tracking_load(*args, **kwargs):
        if args and args[0] == conversation_id:
            loaded_while_locked.append(lock.held)
        return real_load(*args, **kwargs)

    with (
        unittest.mock.patch.object(
            SessionManager, "conversation_lock", return_value=lock
        ),
        unittest.mock.patch(
            "gptme.server.api_v2.LogManager.load", side_effect=tracking_load
        ),
    ):
        response = client.patch(
            f"/api/v2/conversations/{conversation_id}/config",
            json={"chat": {"model": "openai/gpt-4o"}},
        )

    assert response.status_code == 200
    assert loaded_while_locked == [True]


@pytest.mark.parametrize(
    "files_payload",
    [
        "attachments/image.png",
        ["attachments/image.png", 123],
        {"path": "attachments/image.png"},
    ],
)
def test_v2_edit_message_rejects_invalid_files_payload(
    client: FlaskClient, files_payload: object
):
    """Test that edit rejects malformed files payloads with a 400."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Original message"},
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    user_index = len(conversation["log"]) - 1

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"files": files_payload},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "files must be a list of strings"}

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    assert conversation["log"][user_index]["content"] == "Original message"
    assert "files" not in conversation["log"][user_index]


# Windows encodes a lone surrogate with surrogatepass, so os.fsencode accepts it.
_SKIP_SURROGATE_PATH_ON_WINDOWS = pytest.mark.skipif(
    os.name == "nt", reason="lone surrogates are encodable on Windows"
)


@pytest.mark.parametrize(
    ("files_payload", "expected_error"),
    [
        (["/etc/passwd"], "Absolute file paths are not supported"),
        (["../outside.txt"], "File path escapes workspace"),
        (["a\x00b.txt"], "must not contain NUL bytes"),
        pytest.param(
            ["\ud800.txt"],
            "unencodable characters",
            marks=_SKIP_SURROGATE_PATH_ON_WINDOWS,
        ),
    ],
)
def test_v2_edit_message_rejects_files_outside_workspace(
    client: FlaskClient, files_payload: list[str], expected_error: str
):
    """Editing message files must reject local paths outside the workspace."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Original message"},
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    user_index = len(conversation["log"]) - 1

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"files": files_payload},
    )

    assert response.status_code == 400
    assert expected_error in response.get_json()["error"]

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    assert "files" not in conversation["log"][user_index]


@pytest.mark.parametrize(
    "bad_path",
    ["a\x00b.txt", pytest.param("\ud800.txt", marks=_SKIP_SURROGATE_PATH_ON_WINDOWS)],
)
def test_v2_put_rejects_nul_attachment_before_lock(client: FlaskClient, bad_path: str):
    """A NUL or lone surrogate in an attachment path is a 400, no lock entry (#6844)."""
    from gptme.server.session_models import SessionManager  # fmt: skip

    conversation_id = f"test-put-nul-attachment-{random.randint(0, 10**9)}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"messages": [{"role": "user", "content": "hi", "files": [bad_path]}]},
    )

    assert response.status_code == 400
    assert "File paths must not contain NUL bytes" in response.get_json()["error"]
    assert conversation_id not in SessionManager._conversation_locks
    assert client.get(f"/api/v2/conversations/{conversation_id}").status_code == 404


def test_validate_message_file_references_overlong_attachment_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An over-long attachments/ name must not raise OSError (a 500 + leaked lock).

    Python <3.14 ``Path.is_file()`` re-raises ENAMETOOLONG; simulate it so the
    test fails on every interpreter without the guard.
    """
    import errno

    from gptme.server.api_v2 import _validate_message_file_references  # fmt: skip

    (tmp_path / "attachments").mkdir()
    name = "attachments/" + "a" * 300

    def raise_toolong(self: Path) -> bool:
        raise OSError(errno.ENAMETOOLONG, "File name too long")

    monkeypatch.setattr(Path, "is_file", raise_toolong)
    result = _validate_message_file_references([name], tmp_path, logdir=tmp_path)

    assert result == [(tmp_path / name).resolve()]


def test_v2_edit_message_resolves_relative_files_against_workspace(
    client: FlaskClient,
):
    """Relative edited files are stored under the conversation workspace."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Original message"},
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    user_index = len(conversation["log"]) - 1

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"files": ["attachments/ok.txt"]},
    )

    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    assert conversation["log"][user_index]["files"] == ["attachments/ok.txt"]


@pytest.mark.parametrize(
    "files_payload",
    [
        "attachments/image.png",
        ["attachments/image.png", 123],
        {"path": "attachments/image.png"},
    ],
)
def test_v2_post_message_rejects_invalid_files_payload(
    client: FlaskClient, files_payload: object
):
    """Test that POST message rejects malformed files payloads with a 400."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Test message", "files": files_payload},
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "files must be a list of strings"}


@pytest.mark.parametrize(
    "tools_payload",
    [
        "bash",
        ["shell", 123],
        {"name": "shell"},
    ],
)
def test_v2_post_message_rejects_invalid_tools_payload(
    client: FlaskClient, tools_payload: object
):
    """POST message should reject malformed tool allowlists with 400."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Test message", "tools": tools_payload},
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "tools must be a list of strings"}


def test_v2_post_message_rejects_unknown_tool_name(client: FlaskClient):
    """POST message should surface unknown tool names as a 400, not a 500."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={
            "role": "user",
            "content": "Test message",
            "tools": ["definitely-not-a-real-tool"],
        },
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "Tool 'definitely-not-a-real-tool' not found" in data["error"]


@pytest.mark.parametrize("body", [[], [1, 2, 3], "string", 42])
def test_v2_post_message_rejects_non_object_json(client: FlaskClient, body: object):
    """POST /conversations/<id> should reject non-object JSON bodies with 400."""
    conversation_id = create_conversation(client)["conversation_id"]

    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json=body,
    )

    assert response.status_code == 400
    assert "object" in response.get_json()["error"].lower()


def test_v2_edit_message_preserves_uri_files(client: FlaskClient):
    """Test that editing message files preserves URI attachments."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Original message"},
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    user_index = len(conversation["log"]) - 1
    uri = "https://example.com/image.png"

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"files": [uri]},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["log"][user_index]["files"] == [uri]

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    assert conversation["log"][user_index]["files"] == [uri]


@pytest.mark.parametrize(
    "endpoint_builder",
    [
        lambda conversation_id, user_index: (
            f"/api/v2/conversations/{conversation_id}",
            {
                "role": "user",
                "content": "Test message",
                "files": ["file:///etc/passwd"],
            },
            None,
        ),
        lambda conversation_id, user_index: (
            f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
            {"files": ["file:///etc/passwd"]},
            user_index,
        ),
    ],
)
def test_v2_message_file_uris_reject_file_scheme(client: FlaskClient, endpoint_builder):
    """POST and PATCH message files must reject local file:// URIs."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Original message"},
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    user_index = len(conversation["log"]) - 1

    endpoint, payload, patched_index = endpoint_builder(conversation_id, user_index)
    response = client.open(
        endpoint, method="PATCH" if patched_index is not None else "POST", json=payload
    )

    assert response.status_code == 400
    assert response.get_json() == {
        "error": "file:// URIs are not supported for message attachments"
    }

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    assert conversation["log"][user_index].get("files") is None


def test_v2_fork_conversation_from_message(client: FlaskClient):
    """Forking should create a new conversation with messages up to the selected index."""
    conversation_id = create_conversation(client)["conversation_id"]
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "First question"},
    )
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "assistant", "content": "First answer"},
    )
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Second question"},
    )

    source = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert source is not None
    fork_index = len(source["log"]) - 2

    response = client.post(
        f"/api/v2/conversations/{conversation_id}/fork?after_message={fork_index}"
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["status"] == "ok"
    assert data["conversation_id"] != conversation_id
    assert data["session_id"]

    forked = client.get(f"/api/v2/conversations/{data['conversation_id']}").get_json()
    assert forked is not None
    assert forked["name"] == f"Fork of {conversation_id} @ msg {fork_index + 1}"
    assert [msg["content"] for msg in forked["log"]] == [
        msg["content"] for msg in source["log"][: fork_index + 1]
    ]
    assert [msg["role"] for msg in forked["log"]] == [
        msg["role"] for msg in source["log"][: fork_index + 1]
    ]


def test_v2_fork_conversation_rejects_out_of_range_index(client: FlaskClient):
    """Out-of-range fork indexes are bad requests, not missing conversations."""
    conversation_id = create_conversation(client)["conversation_id"]

    response = client.post(
        f"/api/v2/conversations/{conversation_id}/fork?after_message=999"
    )

    assert response.status_code == 400
    assert "out of range" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("method", "path", "json"),
    [
        ("PATCH", "/messages/0", {"content": "updated"}),
        ("DELETE", "/messages/0", None),
        ("POST", "/fork?after_message=0", None),
    ],
)
def test_missing_conversation_mutations_do_not_allocate_locks(
    client: FlaskClient, method: str, path: str, json: dict | None
):
    """Rejected mutation requests must not grow the process-wide lock registry."""
    from gptme.server.session_models import SessionManager

    before = dict(SessionManager._conversation_locks)
    conversation_id = f"missing-{uuid.uuid4().hex}"

    response = client.open(
        f"/api/v2/conversations/{conversation_id}{path}", method=method, json=json
    )

    assert response.status_code == 404
    assert SessionManager._conversation_locks == before


def test_copy_messages_for_fork_copies_only_referenced_attachments(tmp_path: Path):
    """Forking should not copy attachments excluded from the retained message slice."""
    from gptme.message import Message  # fmt: skip
    from gptme.server.api_v2 import _copy_messages_for_fork  # fmt: skip

    source_logdir = tmp_path / "source"
    dest_logdir = tmp_path / "fork"
    source_attachments = source_logdir / "attachments"
    source_attachments.mkdir(parents=True)
    (source_attachments / "keep.txt").write_text("keep", encoding="utf-8")
    (source_attachments / "skip.txt").write_text("skip", encoding="utf-8")

    copied = _copy_messages_for_fork(
        [Message("user", "Keep this file", files=[Path("attachments/keep.txt")])],
        source_logdir,
        dest_logdir,
    )

    assert copied[0].files == [dest_logdir / "attachments" / "keep.txt"]
    fork_attachments = dest_logdir / "attachments"
    assert (fork_attachments / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (fork_attachments / "skip.txt").exists()


def test_copy_messages_for_fork_copies_referenced_file_snapshots(tmp_path: Path):
    """A fork must keep the source conversation's content-addressed bytes."""
    from gptme.logmanager import LogManager  # fmt: skip
    from gptme.message import Message  # fmt: skip
    from gptme.server.api_v2 import _copy_messages_for_fork  # fmt: skip

    source_logdir = tmp_path / "source"
    dest_logdir = tmp_path / "fork"
    live_file = tmp_path / "workspace" / "bootstrap.md"
    live_file.parent.mkdir()
    live_file.write_text("mutated live content", encoding="utf-8")

    source_files = source_logdir / "files"
    source_files.mkdir(parents=True)
    (source_files / "abc123.md").write_text("original snapshot", encoding="utf-8")
    message = Message(
        "system",
        "bootstrap",
        files=[live_file],
        file_hashes={str(live_file): "abc123"},
    )

    copied = _copy_messages_for_fork([message], source_logdir, dest_logdir)
    fork_manager = LogManager(copied, logdir=dest_logdir, lock=False)

    assert fork_manager.log.messages[0].file_hashes == {str(live_file): "abc123"}
    assert (dest_logdir / "files" / "abc123.md").read_text(encoding="utf-8") == (
        "original snapshot"
    )


def test_copy_messages_for_fork_tolerates_missing_snapshot(tmp_path: Path):
    """A fork drops stale hash entries whose snapshot is absent in the source."""
    from gptme.message import Message  # fmt: skip
    from gptme.server.api_v2 import _copy_messages_for_fork  # fmt: skip

    source_logdir = tmp_path / "source"
    dest_logdir = tmp_path / "fork"
    live_file = tmp_path / "workspace" / "bootstrap.md"
    live_file.parent.mkdir()
    live_file.write_text("content", encoding="utf-8")

    # file_hashes contains "deadbeef" but no matching snapshot exists in source.
    source_logdir.mkdir(parents=True)
    message = Message(
        "system",
        "bootstrap",
        files=[live_file],
        file_hashes={str(live_file): "deadbeef"},
    )

    # Stale hash must be dropped so LogManager.snapshot_message_files can
    # re-store the live file with a fresh consistent hash instead of silently
    # overwriting the stale one.
    copied = _copy_messages_for_fork([message], source_logdir, dest_logdir)
    assert copied[0].file_hashes == {}
    assert not (dest_logdir / "files" / "deadbeef.md").exists()


def test_copy_messages_for_fork_drops_reference_when_snapshot_and_live_file_missing(
    tmp_path: Path,
):
    """When both snapshot and live file are gone, the file reference must be dropped."""
    from gptme.message import Message  # fmt: skip
    from gptme.server.api_v2 import _copy_messages_for_fork  # fmt: skip

    source_logdir = tmp_path / "source"
    dest_logdir = tmp_path / "fork"
    gone_file = tmp_path / "workspace" / "deleted.md"
    # Deliberately do NOT create gone_file — it is missing from disk.

    source_logdir.mkdir(parents=True)
    message = Message(
        "system",
        "ref to deleted file",
        files=[gone_file],
        file_hashes={str(gone_file): "deadbeef"},
    )

    copied = _copy_messages_for_fork([message], source_logdir, dest_logdir)
    # Both hash and file reference must be dropped — live file doesn't exist,
    # so the fork's LogManager cannot snapshot it and must not keep a dangling ref.
    assert copied[0].file_hashes == {}
    assert copied[0].files == []


def test_v2_edit_message_rejects_non_string_content(client: FlaskClient):
    """Test that edit rejects non-string content with a 400."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Original message"},
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    user_index = len(conversation["log"]) - 1

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"content": 123},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "content must be a string"}


@pytest.mark.parametrize("blank_content", ["", "   ", "\t\n "])
@pytest.mark.parametrize("query", ["", "?truncate=1"])
def test_v2_edit_message_rejects_blank_content(
    client: FlaskClient, blank_content: str, query: str
):
    """PATCH /messages/<i> must reject blank content with or without ?truncate=1."""
    conversation_id = create_conversation(client)["conversation_id"]
    assert (
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "Original message"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "assistant", "content": "Assistant reply"},
        ).status_code
        == 200
    )

    before = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert before is not None
    user_index = next(
        i for i, m in enumerate(before["log"]) if m["content"] == "Original message"
    )

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}{query}",
        json={"content": blank_content},
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "content must not be empty"}

    # Original message and subsequent messages must remain intact
    after = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert after is not None
    assert len(after["log"]) == len(before["log"])
    assert after["log"][user_index]["content"] == "Original message"


def test_v2_edit_message_rejects_blank_content_with_empty_files(client: FlaskClient):
    """PATCH /messages/<i> must reject blank content when resulting files are empty."""
    conversation_id = create_conversation(client)["conversation_id"]
    assert (
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "Original message"},
        ).status_code
        == 200
    )

    before = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert before is not None
    user_index = next(
        i for i, m in enumerate(before["log"]) if m["content"] == "Original message"
    )

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"content": "   ", "files": []},
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "content must not be empty"}


def test_v2_edit_message_allows_attachment_only_edits(client: FlaskClient):
    """PATCH /messages/<i> allows blank content when attachments remain on the message."""
    conversation_id = create_conversation(client)["conversation_id"]
    assert (
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "Original message"},
        ).status_code
        == 200
    )

    before = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert before is not None
    user_index = next(
        i for i, m in enumerate(before["log"]) if m["content"] == "Original message"
    )

    # Clearing text while providing attachments succeeds (WebUI edit payload).
    resp1 = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"content": "", "files": ["attachments/first.txt"]},
    )
    assert resp1.status_code == 200
    conv1 = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conv1 is not None
    assert conv1["log"][user_index]["content"] == ""
    assert conv1["log"][user_index]["files"] == ["attachments/first.txt"]

    # Replacing an attachment on a textless message succeeds.
    resp2 = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"content": "", "files": ["attachments/second.txt"]},
    )
    assert resp2.status_code == 200
    conv2 = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conv2 is not None
    assert conv2["log"][user_index]["content"] == ""
    assert conv2["log"][user_index]["files"] == ["attachments/second.txt"]

    # Clearing text without resending files keeps existing attachments.
    assert (
        client.patch(
            f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
            json={"content": "Temporary caption"},
        ).status_code
        == 200
    )
    resp3 = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"content": ""},
    )
    assert resp3.status_code == 200
    conv3 = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conv3 is not None
    assert conv3["log"][user_index]["content"] == ""
    assert conv3["log"][user_index]["files"] == ["attachments/second.txt"]

    # Removing the final attachment from a textless message is rejected.
    resp4 = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        json={"files": []},
    )
    assert resp4.status_code == 400
    assert resp4.get_json() == {"error": "content must not be empty"}


def test_v2_edit_message_pure_truncate_keeps_content(client: FlaskClient):
    """PATCH /messages/<i>?truncate=1 with no content still truncates cleanly."""
    conversation_id = create_conversation(client)["conversation_id"]
    assert (
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "Keep me"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "assistant", "content": "Drop me"},
        ).status_code
        == 200
    )

    before = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert before is not None
    user_index = next(
        i for i, m in enumerate(before["log"]) if m["content"] == "Keep me"
    )

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}?truncate=1",
        json={},
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert len(data["log"]) == user_index + 1
    assert data["log"][user_index]["content"] == "Keep me"


@pytest.mark.parametrize(
    "auto_confirm_value",
    [
        "true",  # string "true" — truthy in Python, must be rejected
        "false",  # string "false" — truthy in Python, must be rejected (CWE-20)
        "yes",
        "1",
        [],
        {},
    ],
)
def test_v2_create_conversation_rejects_invalid_auto_confirm_type(
    client: FlaskClient, auto_confirm_value: object
):
    """PUT /conversations/<id> must reject non-bool/non-int auto_confirm with 400.

    CWE-20: Python truthy coercion causes string "false" to be treated as True,
    enabling unlimited auto-confirm tool execution.  We must reject non-bool/int values.
    """
    import random

    convname = f"test-auto-confirm-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"auto_confirm": auto_confirm_value},
    )
    assert response.status_code == 400, (
        f"Expected 400 for auto_confirm={auto_confirm_value!r}, got {response.status_code}"
    )
    data = response.get_json()
    assert data is not None
    assert "auto_confirm" in data.get("error", ""), (
        f"Expected error mentioning 'auto_confirm', got: {data}"
    )


@pytest.mark.parametrize(
    "auto_confirm_value",
    [
        True,  # bool True
        False,  # bool False
        0,  # int 0 (no auto-confirm)
        5,  # int count
    ],
)
def test_v2_create_conversation_accepts_valid_auto_confirm(
    client: FlaskClient, auto_confirm_value: object
):
    """PUT /conversations/<id> must accept bool and int auto_confirm values."""
    import random

    convname = f"test-auto-confirm-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"auto_confirm": auto_confirm_value},
    )
    assert response.status_code == 200, (
        f"Expected 200 for auto_confirm={auto_confirm_value!r}, got {response.status_code}: {response.get_json()}"
    )


@pytest.mark.timeout(15)
def test_v2_step_error_returned_in_response(v2_conv, client: FlaskClient):
    """Test that LLM errors during step are returned in the HTTP response.

    Regression test for https://github.com/gptme/gptme-cloud/issues/172
    Previously, the step endpoint always returned 200 even when the LLM call
    failed — errors were only visible via SSE events.
    """
    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]

    # Add a user message
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={
            "role": "user",
            "content": "Hello",
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        },
    )
    assert response.status_code == 200

    # Mock _stream to raise an error (simulating an API auth failure)
    def mock_stream_error(
        messages, model, tools=None, max_tokens=None, temperature=None, top_p=None
    ):
        raise RuntimeError("API key is invalid")

    with unittest.mock.patch("gptme.server.session_step._stream", mock_stream_error):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
            },
        )

    # Should return 500 with error message, not 200 with "ok"
    assert response.status_code == 500, (
        f"Expected 500 for LLM error, got {response.status_code}: {response.get_json()}"
    )
    data = response.get_json()
    assert data is not None
    assert data["status"] == "error"
    assert "API key is invalid" in data["error"]


@pytest.mark.timeout(15)
def test_v2_step_last_error_set_on_failure(v2_conv, client: FlaskClient):
    """Test that session.last_error is set when a step fails."""
    from gptme.server.session_models import SessionManager

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]

    # Add a user message
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={
            "role": "user",
            "content": "Hello",
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        },
    )
    assert response.status_code == 200

    def mock_stream_error(
        messages, model, tools=None, max_tokens=None, temperature=None, top_p=None
    ):
        raise ValueError("Model not found: fake-model")

    with unittest.mock.patch("gptme.server.session_step._stream", mock_stream_error):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/fake-model",
            },
        )

    assert response.status_code == 500

    # Give the background thread time to finish cleanup (set generating=False).
    # The error event is sent before generating is cleared, so poll with a
    # deadline instead of a fixed sleep to avoid timing-sensitive flakes.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        session = SessionManager.get_session(session_id)
        if session and not session.generating:
            break
        time.sleep(0.05)

    # Verify session.last_error is set
    session = SessionManager.get_session(session_id)
    assert session is not None
    assert session.last_error is not None
    assert "Model not found" in session.last_error
    # Session should not be stuck in generating state
    assert not session.generating


def test_v2_create_conversation_missing_content(client: FlaskClient):
    """Creating a conversation with a message missing 'content' returns 400."""
    import uuid

    conv_id = f"test-missing-content-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={
            "messages": [{"role": "user"}],
        },
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "content" in data["error"].lower()


@pytest.mark.parametrize("bad_content", [12345, None, True])
def test_v2_create_conversation_non_string_content(
    client: FlaskClient, bad_content: object
):
    """Creating a conversation with non-string message content returns 400 (not 500)."""
    import uuid

    conv_id = f"test-non-str-content-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={
            "messages": [{"role": "user", "content": bad_content}],
        },
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "content" in data["error"].lower()


def test_v2_create_conversation_invalid_timestamp(client: FlaskClient):
    """Creating a conversation with an invalid timestamp returns 400."""
    import uuid

    conv_id = f"test-bad-timestamp-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={
            "messages": [
                {"role": "user", "content": "hello", "timestamp": "not-a-date"}
            ],
        },
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "timestamp" in data["error"].lower()


def test_v2_create_conversation_non_string_timestamp(client: FlaskClient):
    """Creating a conversation with a non-string timestamp returns 400 (not 500)."""
    import uuid

    conv_id = f"test-numeric-ts-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={
            "messages": [{"role": "user", "content": "hello", "timestamp": 12345}],
        },
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "timestamp" in data["error"].lower()


@pytest.mark.parametrize("body", [[], [1, 2, 3], "string", 42])
def test_v2_create_conversation_non_object_body(client: FlaskClient, body: object):
    """PUT /conversations/<id> with a non-object JSON body returns 400 (not 500)."""
    import uuid

    conv_id = f"test-non-object-body-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json=body,
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "object" in data["error"].lower()


def test_v2_create_conversation_empty_body_defaults(client: FlaskClient):
    """PUT /conversations/<id> with no body creates a default conversation."""
    import uuid

    conv_id = f"test-empty-body-{uuid.uuid4().hex[:8]}"
    response = client.put(f"/api/v2/conversations/{conv_id}")

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["conversation_id"] == conv_id
    assert "session_id" in data


def test_v2_create_conversation_malformed_json_body(client: FlaskClient):
    """PUT /conversations/<id> with malformed JSON returns 400 (not Werkzeug 400).

    When get_json(silent=True) encounters malformed JSON (e.g. {bad:),
    it returns None rather than raising BadRequest.  The endpoint should
    surface a structured "Malformed JSON in request body" error instead of the
    raw Werkzeug 400 that flask.request.json would have produced.
    """
    import uuid

    conv_id = f"test-malformed-json-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        data="{bad:",  # malformed JSON: unclosed brace
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data == {"error": "Malformed JSON in request body"}


def test_v2_edit_message_malformed_json_body(client: FlaskClient):
    """PATCH /messages/<index> with malformed JSON should return a JSON 400."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Original message"},
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conversation_id}").get_json()
    assert conversation is not None
    user_index = len(conversation["log"]) - 1

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}",
        data="{bad:",
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data == {"error": "Malformed JSON in request body"}


@pytest.mark.parametrize("messages", ["not-a-list", 42, {"key": "val"}])
def test_v2_create_conversation_messages_not_list(
    client: FlaskClient, messages: object
):
    """PUT /conversations/<id> with non-list 'messages' returns 400 (not 500)."""
    import uuid

    conv_id = f"test-msgs-not-list-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"messages": messages},
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "messages" in data["error"].lower()


@pytest.mark.parametrize("bad_prompt", [None, [], 42, {"mode": "full"}])
def test_v2_create_conversation_rejects_non_string_prompt(
    client: FlaskClient, tmp_path, monkeypatch, bad_prompt: object
):
    """PUT /conversations/<id> should reject non-string prompt values before side effects."""
    import uuid

    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("gptme.server.api_v2.get_logs_dir", lambda: logs_dir)
    conv_id = f"test-bad-prompt-{uuid.uuid4().hex[:8]}"

    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"prompt": bad_prompt},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "'prompt' must be a string"}
    assert not (logs_dir / conv_id).exists()

    retry = client.put(f"/api/v2/conversations/{conv_id}", json={"prompt": "none"})
    assert retry.status_code == 200


@pytest.mark.parametrize("bad_agent", [[], 42, {"path": "~/agent"}])
def test_v2_create_conversation_rejects_invalid_agent_type(
    client: FlaskClient, tmp_path, monkeypatch, bad_agent: object
):
    """PUT /conversations/<id> should reject non-string config.chat.agent values."""
    import uuid

    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("gptme.server.api_v2.get_logs_dir", lambda: logs_dir)
    conv_id = f"test-bad-agent-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"config": {"chat": {"agent": bad_agent}}},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "chat.agent must be a string path"}
    assert not (logs_dir / conv_id).exists()

    retry = client.put(f"/api/v2/conversations/{conv_id}", json={"prompt": "none"})
    assert retry.status_code == 200


def test_v2_create_conversation_message_not_object(client: FlaskClient):
    """PUT /conversations/<id> with a non-object message item returns 400 (not 500)."""
    import uuid

    conv_id = f"test-msg-not-obj-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"messages": [1, 2, 3]},
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "object" in data["error"].lower()


def test_v2_create_conversation_preserves_message_files(client: FlaskClient):
    """PUT /conversations/<id> must preserve the 'files' field in initial messages."""
    conv_id = f"test-msg-files-{uuid.uuid4().hex[:8]}"
    uri = "https://example.com/image.png"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={
            "prompt": "none",
            "messages": [{"role": "user", "content": "hello", "files": [uri]}],
        },
    )
    assert response.status_code == 200

    conversation = client.get(f"/api/v2/conversations/{conv_id}").get_json()
    assert conversation is not None
    user_msgs = [m for m in conversation["log"] if m["role"] == "user"]
    assert len(user_msgs) == 1
    assert user_msgs[0]["files"] == [uri]


@pytest.mark.parametrize(
    "files_payload",
    ["not-a-list", 42, {"key": "val"}, [1, 2, 3], [None]],
)
def test_v2_create_conversation_rejects_invalid_message_files(
    client: FlaskClient, files_payload: object
):
    """PUT /conversations/<id> must reject non-list or non-string-list 'files' with 400."""
    conv_id = f"test-msg-bad-files-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={
            "prompt": "none",
            "messages": [{"role": "user", "content": "hello", "files": files_payload}],
        },
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert "files" in data["error"].lower()


@pytest.mark.parametrize("body", [[], [1, 2, 3], "string", 42])
def test_v2_tasks_put_rejects_non_object_json(client: FlaskClient, body: object):
    """Task PUT should reject non-object JSON bodies with 400."""
    create_resp = client.post(
        "/api/v2/tasks",
        json={"content": "test task for put validation"},
    )
    assert create_resp.status_code == 201
    task_id = create_resp.get_json()["id"]

    response = client.put(
        f"/api/v2/tasks/{task_id}",
        json=body,
    )
    assert response.status_code == 400
    assert "object" in response.get_json()["error"].lower()


def test_v2_user_settings_returns_providers_and_model(client: FlaskClient, monkeypatch):
    """GET /api/v2/user/settings should reflect configured providers and default model."""
    from gptme.llm.models import ModelMeta

    fake_model = ModelMeta(
        model="claude-sonnet-4-5",
        provider="anthropic",
        context=10000,
        max_output=1000,
    )
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: fake_model)
    monkeypatch.setattr(
        "gptme.server.api_v2.list_available_providers",
        lambda: [("anthropic", "ANTHROPIC_API_KEY")],
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_config_env_source",
        lambda key: "config.local.toml" if key == "ANTHROPIC_API_KEY" else None,
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.get_default_model_source",
        lambda: "config.toml",
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_config_runtime_info",
        lambda: {
            "config_path": "~/.config/gptme/config.toml",
            "local_config_path": "~/.config/gptme/config.local.toml",
            "local_config_exists": True,
            "write_target": "~/.config/gptme/config.toml",
            "local_overrides_main": True,
        },
    )

    response = client.get("/api/v2/user/settings")
    assert response.status_code == 200
    data = response.get_json()
    assert data["providers_configured"] == ["anthropic"]
    assert data["provider_sources"] == {
        "anthropic": {
            "auth_source": "ANTHROPIC_API_KEY",
            "effective_source": "config.local.toml",
        }
    }
    assert data["default_model"] == "anthropic/claude-sonnet-4-5"
    assert data["default_model_source"] == "config.toml"
    assert data["config_files"]["write_target"] == "~/.config/gptme/config.toml"


def test_v2_user_settings_no_providers_no_model(client: FlaskClient, monkeypatch):
    """GET /api/v2/user/settings with no config returns empty lists and null model."""
    monkeypatch.delenv("LLM_PROXY_URL", raising=False)
    monkeypatch.delenv("LLM_PROXY_API_KEY", raising=False)
    monkeypatch.setattr(
        "gptme.server.api_v2.list_available_providers",
        lambda: [],
    )
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: None)
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_config_env_source", lambda _key: None
    )
    monkeypatch.setattr("gptme.server.api_v2.get_default_model_source", lambda: None)
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_config_runtime_info",
        lambda: {
            "config_path": "~/.config/gptme/config.toml",
            "local_config_path": "~/.config/gptme/config.local.toml",
            "local_config_exists": False,
            "write_target": "~/.config/gptme/config.toml",
            "local_overrides_main": True,
        },
    )

    response = client.get("/api/v2/user/settings")
    assert response.status_code == 200
    data = response.get_json()
    assert data["providers_configured"] == []
    assert data["provider_sources"] == {}
    assert data["default_model"] is None
    assert data["default_model_source"] is None
    assert data["config_files"]["local_config_exists"] is False
    assert data["llm_proxy_configured"] is False


@pytest.mark.parametrize(
    ("proxy_env", "expected"),
    [
        ({"LLM_PROXY_URL": "https://proxy.example", "LLM_PROXY_API_KEY": "k"}, True),
        ({"LLM_PROXY_URL": "https://proxy.example"}, False),
    ],
)
def test_v2_user_settings_reports_llm_proxy(
    client: FlaskClient, monkeypatch, proxy_env, expected
):
    """Managed instances report the LLM proxy so the webui can hide the key form."""
    monkeypatch.delenv("LLM_PROXY_URL", raising=False)
    monkeypatch.delenv("LLM_PROXY_API_KEY", raising=False)
    for key, value in proxy_env.items():
        monkeypatch.setenv(key, value)

    response = client.get("/api/v2/user/settings")
    assert response.status_code == 200
    assert response.get_json()["llm_proxy_configured"] is expected


def test_v2_audio_transcriptions_success(client: FlaskClient, monkeypatch):
    """POST /api/v2/audio/transcriptions proxies a short recording to OpenRouter."""

    class FakeConfig:
        def get_env(self, key: str, default: str | None = None):
            if key == "OPENROUTER_API_KEY":
                return "sk-or-test"
            return default

    captured: dict[str, Any] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(
                {
                    "text": "hello from openrouter",
                    "usage": {"seconds": 1.2, "total_tokens": 12},
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("gptme.server.api_v2.get_config", lambda: FakeConfig())
    monkeypatch.setattr("gptme.server.api_v2.urllib.request.urlopen", fake_urlopen)

    response = client.post(
        "/api/v2/audio/transcriptions",
        data={
            "file": (io.BytesIO(b"audio-bytes"), "speech.webm"),
            "format": "webm",
            "language": "en",
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data == {
        "text": "hello from openrouter",
        "model": "openai/whisper-1",
        "usage": {"seconds": 1.2, "total_tokens": 12},
    }
    assert captured["url"] == "https://openrouter.ai/api/v1/audio/transcriptions"
    assert captured["timeout"] == 60
    assert captured["body"]["model"] == "openai/whisper-1"
    assert captured["body"]["language"] == "en"
    assert captured["body"]["input_audio"]["format"] == "webm"
    assert isinstance(captured["body"]["input_audio"]["data"], str)


def test_v2_audio_transcriptions_requires_file(client: FlaskClient):
    """POST /api/v2/audio/transcriptions rejects empty multipart uploads."""
    response = client.post(
        "/api/v2/audio/transcriptions",
        data={},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "No audio file provided"}


def test_v2_audio_transcriptions_requires_openrouter(client: FlaskClient, monkeypatch):
    """POST /api/v2/audio/transcriptions fails cleanly without OpenRouter config."""

    class FakeConfig:
        def get_env(self, _key: str, default: str | None = None):
            return default

    monkeypatch.setattr("gptme.server.api_v2.get_config", lambda: FakeConfig())
    monkeypatch.setattr(
        "gptme.server.api_v2.get_stored_api_key", lambda _provider: None
    )

    response = client.post(
        "/api/v2/audio/transcriptions",
        data={"file": (io.BytesIO(b"audio-bytes"), "speech.webm"), "format": "webm"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 503
    assert response.get_json() == {
        "error": "OpenRouter is not configured on this server"
    }


def test_v2_conversation_transcript_append(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """POST /api/v2/conversations/{id}/transcript appends voice transcript turns."""
    conv_id = f"test-transcript-{random.randint(0, 1000000)}"

    # Create conversation (also creates logdir)
    response = client.put(f"/api/v2/conversations/{conv_id}", json={"prompt": "Test"})
    assert response.status_code == 200

    # First call: should add messages
    transcript_payload = {
        "turns": [
            {"role": "user", "text": "Hello Bob!", "ended_at": 1234567890.0},
            {
                "role": "assistant",
                "text": "Hi! How can I help?",
                "ended_at": 1234567891.0,
            },
        ],
        "call_metadata": {
            "call_sid": "CA_test123",
            "source": "twilio",
            "duration_seconds": 60.0,
            "archive_path": "state/voice-calls/archive/test.json",
        },
    }
    response = client.post(
        f"/api/v2/conversations/{conv_id}/transcript", json=transcript_payload
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["conversation_id"] == conv_id
    assert data["messages_added"] == 2

    # Second call with same call_sid: idempotent (already_acked)
    response = client.post(
        f"/api/v2/conversations/{conv_id}/transcript", json=transcript_payload
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "already_acked"
    assert data["messages_added"] == 0

    # Different call_sid: should add more messages
    transcript_payload2 = {
        "turns": [
            {"role": "user", "text": "Follow-up question", "ended_at": 1234567892.0},
            {"role": "assistant", "text": "Sure, go ahead!", "ended_at": 1234567893.0},
        ],
        "call_metadata": {
            "call_sid": "CA_test456",
            "source": "twilio",
        },
    }
    response = client.post(
        f"/api/v2/conversations/{conv_id}/transcript", json=transcript_payload2
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["messages_added"] == 2


def test_v2_conversation_transcript_skips_empty_turns(client: FlaskClient):
    """Transcript endpoint skips whitespace-only and invalid-role turns."""
    conv_id = f"test-transcript-skip-{random.randint(0, 1000000)}"

    response = client.put(f"/api/v2/conversations/{conv_id}", json={"prompt": "Test"})
    assert response.status_code == 200

    payload = {
        "turns": [
            {"role": "user", "text": "Valid message", "ended_at": 1234567890.0},
            {
                "role": "user",
                "text": "   ",
                "ended_at": 1234567891.0,
            },  # whitespace-only
            {
                "role": "invalid",
                "text": "Should skip",
                "ended_at": 1234567892.0,
            },  # bad role
            {"role": "assistant", "text": "", "ended_at": 1234567893.0},  # empty
        ],
        "call_metadata": {"call_sid": "CA_skip_test"},
    }
    response = client.post(f"/api/v2/conversations/{conv_id}/transcript", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["messages_added"] == 1  # only the valid user message


def test_v2_conversation_transcript_creates_conversation(client: FlaskClient):
    """Transcript endpoint creates a new conversation if one doesn't exist."""
    conv_id = f"test-new-conv-{random.randint(0, 1000000)}"

    # Don't create the conversation first — transcript endpoint should create it
    payload = {
        "turns": [
            {"role": "user", "text": "First message ever", "ended_at": 1234567890.0}
        ],
        "call_metadata": {"call_sid": "CA_new_conv"},
    }
    response = client.post(f"/api/v2/conversations/{conv_id}/transcript", json=payload)
    # Should succeed even without pre-creating the conversation
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["messages_added"] == 1


def test_v2_conversation_transcript_rejects_non_dict_turns(client: FlaskClient):
    """Transcript endpoint returns 400 when any turn element is not an object."""
    conv_id = f"test-transcript-nondict-{random.randint(0, 1000000)}"

    for bad_turns in [
        ["bare string"],
        [42],
        [{"role": "user", "text": "valid"}, "oops"],
    ]:
        payload = {
            "turns": bad_turns,
            "call_metadata": {"call_sid": "CA_nondict"},
        }
        response = client.post(
            f"/api/v2/conversations/{conv_id}/transcript", json=payload
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "turns[" in data["error"] and "must be an object" in data["error"]


# --- Tasks and Agents malformed-JSON regression tests ---


@pytest.mark.parametrize("body", [[1, 2, 3], "string", 42])
def test_v2_tasks_post_rejects_non_object_json(client: FlaskClient, body: object):
    """Task POST should reject non-object JSON bodies with 400."""
    response = client.post("/api/v2/tasks", json=body)
    assert response.status_code == 400
    assert "object" in response.get_json()["error"].lower()


def test_v2_tasks_post_rejects_malformed_json(client: FlaskClient):
    """Task POST should return 400 (not 400 Werkzeug HTML) on truly malformed JSON."""
    response = client.post(
        "/api/v2/tasks",
        data=b"{bad:",
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None, (
        "Response must be valid JSON, not a raw Werkzeug error page"
    )
    assert "error" in data


def test_v2_tasks_put_rejects_malformed_json(client: FlaskClient):
    """Task PUT should return clean JSON 400 on truly malformed JSON body."""
    create_resp = client.post(
        "/api/v2/tasks", json={"content": "task for put malformed"}
    )
    assert create_resp.status_code == 201
    task_id = create_resp.get_json()["id"]

    response = client.put(
        f"/api/v2/tasks/{task_id}",
        data=b"{bad:",
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None, (
        "Response must be valid JSON, not a raw Werkzeug error page"
    )
    assert "error" in data


@pytest.mark.parametrize("body", [[1, 2, 3], "string", 42])
def test_v2_agents_put_rejects_non_object_json(client: FlaskClient, body: object):
    """Agents PUT should reject non-object JSON bodies with 400."""
    response = client.put("/api/v2/agents", json=body)
    assert response.status_code == 400
    assert "object" in response.get_json()["error"].lower()


def test_v2_agents_put_rejects_malformed_json(client: FlaskClient):
    """Agents PUT should return clean JSON 400 on truly malformed JSON body."""
    response = client.put(
        "/api/v2/agents",
        data=b"{bad:",
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None, (
        "Response must be valid JSON, not a raw Werkzeug error page"
    )
    assert "error" in data


@pytest.mark.parametrize(
    ("body", "expected_error"),
    [
        (
            {
                "name": ["bob"],
                "template_repo": "https://example.com/repo.git",
                "template_branch": "master",
                "fork_command": "./scripts/fork.sh",
            },
            "name must be a string",
        ),
        (
            {
                "name": False,
                "template_repo": "https://example.com/repo.git",
                "template_branch": "master",
                "fork_command": "./scripts/fork.sh",
            },
            "name must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": 123,
                "template_branch": "master",
                "fork_command": "./scripts/fork.sh",
            },
            "template_repo must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": 0,
                "template_branch": "master",
                "fork_command": "./scripts/fork.sh",
            },
            "template_repo must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": "https://example.com/repo.git",
                "template_branch": ["master"],
                "fork_command": "./scripts/fork.sh",
            },
            "template_branch must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": "https://example.com/repo.git",
                "template_branch": [],
                "fork_command": "./scripts/fork.sh",
            },
            "template_branch must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": "https://example.com/repo.git",
                "template_branch": "master",
                "fork_command": {"cmd": "echo ok"},
            },
            "fork_command must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": "https://example.com/repo.git",
                "template_branch": "master",
                "fork_command": False,
            },
            "fork_command must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": "https://example.com/repo.git",
                "template_branch": "master",
                "fork_command": "./scripts/fork.sh",
                "path": 123,
            },
            "path must be a string",
        ),
        (
            {
                "name": "bob2",
                "template_repo": "https://example.com/repo.git",
                "template_branch": "master",
                "fork_command": "./scripts/fork.sh",
                "project_config": "bad",
            },
            "project_config must be an object",
        ),
    ],
)
def test_v2_agents_put_rejects_invalid_field_types(
    client: FlaskClient,
    monkeypatch: pytest.MonkeyPatch,
    body: dict,
    expected_error: str,
):
    """Agents PUT should reject invalid field types before any side effects start."""

    def fail_workspace(*args, **kwargs):
        pytest.fail("create_workspace_from_template should not run for invalid input")

    def fail_project_config(*args, **kwargs):
        pytest.fail("ProjectConfig.from_dict should not run for invalid input")

    monkeypatch.setattr(
        "gptme.server.api_v2_agents.create_workspace_from_template", fail_workspace
    )
    monkeypatch.setattr(
        "gptme.server.api_v2_agents.ProjectConfig.from_dict", fail_project_config
    )

    response = client.put("/api/v2/agents", json=body)

    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data["error"] == expected_error


def test_v2_agents_put_parses_project_config_object(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """Agents PUT should parse a valid project_config object before workspace creation."""

    parsed_project_config = object()
    called: dict[str, Any] = {}

    def fake_project_config_from_dict(raw_config: dict[str, Any], workspace: Path):
        called["project_config_raw"] = raw_config
        called["project_config_workspace"] = workspace
        return parsed_project_config

    def fake_create_workspace_from_template(**kwargs):
        called["workspace_kwargs"] = kwargs

    def fake_init_conversation(workspace: Path):
        called["conversation_workspace"] = workspace
        return "conv-test"

    monkeypatch.setattr(
        "gptme.server.api_v2_agents.ProjectConfig.from_dict",
        fake_project_config_from_dict,
    )
    monkeypatch.setattr(
        "gptme.server.api_v2_agents.create_workspace_from_template",
        fake_create_workspace_from_template,
    )
    monkeypatch.setattr(
        "gptme.server.api_v2_agents.init_conversation", fake_init_conversation
    )

    body = {
        "name": "bob2",
        "template_repo": "https://example.com/repo.git",
        "template_branch": "master",
        "fork_command": "./scripts/fork.sh",
        "project_config": {"models": {"default": "openai/gpt-4o-mini"}},
    }

    response = client.put("/api/v2/agents", json=body)

    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    assert data["status"] == "ok"
    assert data["initial_conversation_id"] == "conv-test"
    assert called["project_config_raw"] == body["project_config"]
    assert called["project_config_workspace"] == called["workspace_kwargs"]["path"]
    assert called["workspace_kwargs"]["project_config"] is parsed_project_config
    assert called["conversation_workspace"] == called["workspace_kwargs"]["path"]


def test_v2_agents_put_rejects_invalid_nested_project_config(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """Agents PUT should return 400 when nested project_config sections are malformed."""

    def fail_workspace(*args, **kwargs):
        pytest.fail(
            "create_workspace_from_template should not run for invalid project_config"
        )

    monkeypatch.setattr(
        "gptme.server.api_v2_agents.create_workspace_from_template", fail_workspace
    )

    response = client.put(
        "/api/v2/agents",
        json={
            "name": "bob2",
            "template_repo": "https://example.com/repo.git",
            "template_branch": "master",
            "fork_command": "./scripts/fork.sh",
            "project_config": {"rag": "boom"},
        },
    )

    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data["error"] == "Invalid project_config: rag must be an object"


def test_v2_agents_put_rejects_non_list_mcp_servers(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """Agents PUT should return 400 when MCP servers is not a list."""

    def fail_workspace(*args, **kwargs):
        pytest.fail(
            "create_workspace_from_template should not run for invalid project_config"
        )

    monkeypatch.setattr(
        "gptme.server.api_v2_agents.create_workspace_from_template", fail_workspace
    )

    response = client.put(
        "/api/v2/agents",
        json={
            "name": "bob2",
            "template_repo": "https://example.com/repo.git",
            "template_branch": "master",
            "fork_command": "./scripts/fork.sh",
            "project_config": {"mcp": {"servers": "not_a_list"}},
        },
    )

    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data["error"] == "Invalid project_config: mcp.servers must be a list"


def test_v2_agents_put_rejects_non_object_mcp_server_entries(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """Agents PUT should return 400 when an MCP server entry is not a dict."""

    def fail_workspace(*args, **kwargs):
        pytest.fail(
            "create_workspace_from_template should not run for invalid project_config"
        )

    monkeypatch.setattr(
        "gptme.server.api_v2_agents.create_workspace_from_template", fail_workspace
    )

    response = client.put(
        "/api/v2/agents",
        json={
            "name": "bob2",
            "template_repo": "https://example.com/repo.git",
            "template_branch": "master",
            "fork_command": "./scripts/fork.sh",
            "project_config": {"mcp": {"servers": ["not_an_object"]}},
        },
    )

    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert (
        data["error"] == "Invalid project_config: mcp.servers entries must be objects"
    )


@pytest.mark.parametrize("stream", [False, True])
def test_v2_step_anchors_provider_usage(v2_conv, client: FlaskClient, stream):
    """Both server generation paths attach usage to the stored input prefix."""
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager
    from gptme.util.context_measurement import input_log_digest, measure_context_tokens

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Reply briefly"},
    )

    class UsageStream:
        metadata = {"usage": {"input_tokens": 1000, "cache_read_tokens": 500}}

        def __iter__(self):
            yield "ok\n"

    with (
        unittest.mock.patch(
            "gptme.server.session_step._stream", return_value=UsageStream()
        ),
        unittest.mock.patch(
            "gptme.server.session_step._chat_complete",
            return_value=("ok\n", UsageStream.metadata.copy()),
        ),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "stream": stream,
            },
        )
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            session = SessionManager.get_session(session_id)
            if session is not None and not session.generating:
                break
            time.sleep(0.01)
    assert response.status_code == 200
    messages = LogManager.load(conversation_id, lock=False).log.messages
    index = next(i for i, message in enumerate(messages) if message.role == "assistant")
    metadata = messages[index].metadata
    assert metadata is not None
    assert metadata["input_log_messages"] == index
    assert metadata["input_log_digest"] == input_log_digest(messages[:index])
    assert metadata["usage"]["input_tokens"] == 1000
    assert measure_context_tokens(messages, "openai/mock-model") >= 1500


def test_v2_step_resolves_model_once(v2_conv, client: FlaskClient):
    """The step reuses its start-of-step model metadata for usage anchoring.

    A second ``get_model`` lookup after generation could retry a failing
    dynamic model catalog (e.g. OpenRouter) and stall step completion.
    """
    import sys

    import gptme.llm.models
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Reply briefly"},
    )

    real_get_model = gptme.llm.models.get_model
    generated = False
    step_lookups: list[bool] = []  # one entry per step lookup: after generation?

    def tracking_get_model(model):
        if sys._getframe(1).f_code.co_filename.endswith("session_step.py"):
            step_lookups.append(generated)
        return real_get_model(model)

    def fake_chat_complete(*args, **kwargs):
        nonlocal generated
        generated = True
        return "ok\n", {"usage": {"input_tokens": 10}}

    with (
        unittest.mock.patch("gptme.llm.models.get_model", new=tracking_get_model),
        unittest.mock.patch(
            "gptme.server.session_step._chat_complete", new=fake_chat_complete
        ),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "stream": False,
            },
        )
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            session = SessionManager.get_session(session_id)
            if session is not None and not session.generating:
                break
            time.sleep(0.01)
    assert response.status_code == 200
    assert generated
    assert step_lookups == [False]  # resolved once, before generation
    messages = LogManager.load(conversation_id, lock=False).log.messages
    assistant = next(m for m in messages if m.role == "assistant")
    assert assistant.metadata is not None
    assert "input_log_messages" in assistant.metadata


_MCP_CONFIG_TOML = """\
[env]
MODEL = "anthropic/claude-sonnet-4-7"

[mcp]
enabled = true
auto_start = false

[[mcp.servers]]
name = "search"
enabled = true
command = "uvx"
args = ["mcp-search"]
env = { SEARCH_API_KEY = "sk-real", REGION = "eu" }
"""


@pytest.fixture
def mcp_config_file(tmp_path, monkeypatch):
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    config_file.write_text(_MCP_CONFIG_TOML)
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    return config_file


def test_v2_user_mcp_config_get_redacts_secrets(client: FlaskClient, mcp_config_file):
    """GET /api/v2/user/config/mcp returns typed [mcp] with secrets redacted."""
    response = client.get("/api/v2/user/config/mcp")

    assert response.status_code == 200
    data = response.get_json()
    assert data["enabled"] is True
    assert data["path"] == str(mcp_config_file)
    [server] = data["servers"]
    assert server["name"] == "search"
    assert server["args"] == ["mcp-search"]
    assert server["env"] == {"SEARCH_API_KEY": "***", "REGION": "eu"}


def test_v2_user_mcp_config_get_waits_for_config_write_lock(
    client: FlaskClient, mcp_config_file
):
    """GET must not read config.toml while a writer holds the config lock."""
    import threading

    from gptme.server.api_v2 import _config_write_lock

    # A separate client: the fixture's context-managed one is not thread-safe.
    other = client.application.test_client()
    results: list[int] = []
    t = threading.Thread(
        target=lambda: results.append(other.get("/api/v2/user/config/mcp").status_code)
    )
    with _config_write_lock:
        t.start()
        t.join(timeout=0.3)
        assert t.is_alive(), "GET returned while the config write lock was held"
    t.join(timeout=5)
    assert results == [200]


def test_v2_user_mcp_config_put_round_trip_keeps_secret_and_rest_of_file(
    client: FlaskClient, mcp_config_file
):
    """PUT of the redacted GET body keeps the saved secret and other sections."""
    body = client.get("/api/v2/user/config/mcp").get_json()
    body["servers"][0]["env"]["REGION"] = "us"
    body["servers"].append({"name": "remote", "url": "https://mcp.example/sse"})

    response = client.put("/api/v2/user/config/mcp", json=body)

    assert response.status_code == 200, response.get_json()
    assert response.get_json()["status"] == "ok"
    saved = tomlkit.loads(mcp_config_file.read_text()).unwrap()
    assert saved["env"]["MODEL"] == "anthropic/claude-sonnet-4-7"
    search, remote = saved["mcp"]["servers"]
    assert search["env"] == {"SEARCH_API_KEY": "sk-real", "REGION": "us"}
    assert remote == {
        "name": "remote",
        "enabled": True,
        "url": "https://mcp.example/sse",
    }
    # The written file still loads through the user-config parser.
    from gptme.config.user import _parse_mcp_config

    assert len(_parse_mcp_config(saved["mcp"], strict=True).servers) == 2


def test_v2_user_mcp_config_put_keeps_original_bytes_after_guessed_decode(
    client: FlaskClient, mcp_config_file
):
    """A PUT after a guessed-codec read backs up the original bytes as .orig."""
    legacy = b'[env]\nMODEL = "anthropic/caf\xe9"\n\n[mcp]\nenabled = true\n'
    mcp_config_file.write_bytes(legacy)

    response = client.put(
        "/api/v2/user/config/mcp",
        json={
            "enabled": True,
            "servers": [{"name": "remote", "url": "https://mcp.example/sse"}],
        },
    )

    assert response.status_code == 200, response.get_json()
    backup = mcp_config_file.with_name(mcp_config_file.name + ".orig")
    assert backup.read_bytes() == legacy
    assert mcp_config_file.read_bytes().startswith(b"[env]")


@pytest.mark.parametrize(
    ("servers", "error"),
    [
        ([{"name": "x"}], "set either command or url"),
        ([{"name": "", "command": "a"}], "non-empty name"),
        (
            [{"name": "a", "command": "a"}, {"name": "a", "url": "http://b"}],
            "duplicate",
        ),
        ([{"name": "a", "command": "a", "args": "notalist"}], "args must be"),
        ([{"name": "a", "command": "a", "bogus": 1}], "entry invalid"),
        ([{"name": "new", "command": "a", "env": {"TOKEN": "***"}}], "redacted"),
    ],
)
def test_v2_user_mcp_config_put_rejects_invalid(
    client: FlaskClient, mcp_config_file, servers, error
):
    """Invalid structured config is rejected with 400 and nothing is written."""
    response = client.put(
        "/api/v2/user/config/mcp", json={"enabled": True, "servers": servers}
    )

    assert response.status_code == 400
    assert error in response.get_json()["error"]
    assert mcp_config_file.read_text() == _MCP_CONFIG_TOML


@pytest.mark.parametrize(
    ("env_value", "request_format", "expected"),
    [
        ("tool", None, "tool"),
        ("tool", "markdown", "markdown"),
        ("bogus", None, None),
        (None, None, None),
    ],
)
def test_v2_create_conversation_honors_tool_format_env(
    client: FlaskClient, monkeypatch, env_value, request_format, expected
):
    """TOOL_FORMAT env applies to new conversations unless the request sets one."""
    import os

    from gptme.config import Config

    # Read TOOL_FORMAT from the process env only, so a developer's
    # [env].TOOL_FORMAT in their user config can't leak into the test.
    original_get_env = Config.get_env

    def get_env(self, key, default=None):
        if key == "TOOL_FORMAT":
            return os.environ.get("TOOL_FORMAT", default)
        return original_get_env(self, key, default)

    monkeypatch.setattr(Config, "get_env", get_env)
    # This test isolates environment precedence from model-default resolution.
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: None)
    monkeypatch.delenv("GPTME_TOOL_FORMAT", raising=False)
    if env_value is None:
        monkeypatch.delenv("TOOL_FORMAT", raising=False)
    else:
        monkeypatch.setenv("TOOL_FORMAT", env_value)

    config = ChatConfig(tool_format=request_format) if request_format else None
    conv = create_conversation(client, config)

    response = client.get(f"/api/v2/conversations/{conv['conversation_id']}/config")
    assert response.status_code == 200
    assert response.get_json()["chat"].get("tool_format") == expected


# With auto-approval `echo hi` runs in a thread and may leave pending_tools first.
@pytest.mark.usefixtures("manual_approval")
@pytest.mark.parametrize(
    ("model", "model_default", "env_format", "request_format", "expected"),
    [
        ("openai/gpt-4o", "tool", None, None, "tool"),
        (None, "tool", None, None, "tool"),
        (None, "tool", "bogus", None, "tool"),
        (None, "tool", "markdown", None, "markdown"),
        (None, "tool", "tool", "markdown", "markdown"),
        (None, None, None, None, None),
    ],
)
def test_v2_create_conversation_model_tool_format(
    client: FlaskClient,
    monkeypatch,
    model,
    model_default,
    env_format,
    request_format,
    expected,
):
    """Use model defaults for the prompt without turning them into overrides."""
    from gptme.config import Config

    meta = ModelMeta(
        provider="openai",
        model="gpt-4o",
        context=128_000,
        default_tool_format=model_default,
    )
    original_get_env = Config.get_env

    def get_env(self, key, default=None):
        if key == "TOOL_FORMAT":
            return env_format
        return original_get_env(self, key, default)

    monkeypatch.setattr(Config, "get_env", get_env)
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: meta)
    with (
        unittest.mock.patch("gptme.server.api_v2.get_model", return_value=meta),
        unittest.mock.patch(
            "gptme.server.api_v2.get_prompt", wraps=get_prompt
        ) as prompt,
    ):
        conv = create_conversation(
            client, ChatConfig(model=model, tool_format=request_format)
        )
    assert prompt.call_args.kwargs["tool_format"] == (expected or "markdown")
    config = client.get(
        f"/api/v2/conversations/{conv['conversation_id']}/config"
    ).get_json()
    persisted_format = request_format or (
        env_format if env_format in ("tool", "markdown", "xml") else None
    )
    assert config["chat"].get("tool_format") == persisted_format
    data = client.get(f"/api/v2/conversations/{conv['conversation_id']}").get_json()
    saved = ChatConfig.from_logdir(Path(data["logfile"]).parent)
    assert saved.tool_format == persisted_format

    # Run a real step against the saved config, with only the LLM/environment
    # boundaries stubbed. Native calls must agree with the initial prompt.
    from gptme.message import Message
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import step

    monkeypatch.chdir(saved.workspace)
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    session.step_seq = 1
    session.generating = True
    with (
        unittest.mock.patch("gptme.llm.models.get_model", return_value=meta),
        unittest.mock.patch("gptme.llm.models.set_default_model"),
        unittest.mock.patch("gptme.model_attestation.record_runtime_selection"),
        unittest.mock.patch("gptme.server.session_step.prepare_execution_environment"),
        unittest.mock.patch("gptme.server.session_step.trigger_hook", return_value=[]),
        unittest.mock.patch(
            "gptme.server.session_step.prepare_messages",
            return_value=[Message("user", "test")],
        ),
        unittest.mock.patch("gptme.server.session_step._try_auto_name_and_notify"),
        unittest.mock.patch("gptme.server.session_step._start_step_thread"),
        unittest.mock.patch(
            "gptme.server.session_step._stream",
            return_value=iter(['@shell(call_1): {"command": "touch hi"}']),
        ) as stream,
    ):
        step(
            conversation_id=conv["conversation_id"],
            session=session,
            model=meta.full,
            workspace=saved.workspace,
            step_seq=1,
        )
    assert stream.called
    assert bool(stream.call_args.args[2]) is (expected == "tool")
    assert bool(session.pending_tools) is (expected == "tool")


def test_v2_config_patch_rebuild_uses_model_default_tool_format(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
):
    """Config PATCH must rebuild the prompt with the model's default tool format.

    Regression: the model default is intentionally not persisted into
    ``chat_config.tool_format``, so the PATCH rebuild has to resolve it the same
    way ``session_step`` does — otherwise the system prompt advertises markdown
    while the step parser expects native tool calls.
    """
    from gptme.config import Config

    # Isolate the model-default fallback from a developer's TOOL_FORMAT env
    # setting: a valid override would win over the model default and make this
    # test fail on machines that have it configured.
    original_get_env = Config.get_env

    def get_env(self, key, default=None):
        if key == "TOOL_FORMAT":
            return None
        return original_get_env(self, key, default)

    monkeypatch.setattr(Config, "get_env", get_env)
    monkeypatch.delenv("GPTME_TOOL_FORMAT", raising=False)

    meta = ModelMeta(
        provider="openai",
        model="gpt-4o",
        context=128_000,
        default_tool_format="tool",
    )
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: meta)
    with (
        unittest.mock.patch("gptme.server.api_v2.get_model", return_value=meta),
        unittest.mock.patch(
            "gptme.server.api_v2.get_prompt", wraps=get_prompt
        ) as prompt,
    ):
        convname = f"test-server-v2-patch-format-{random.randint(0, 1000000)}"
        create_response = client.put(
            f"/api/v2/conversations/{convname}",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "tool format patch sweep",
                        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                    }
                ],
                "config": {"chat": {"model": "openai/gpt-4o"}},
            },
        )
        assert create_response.status_code == 200
        conversation_id = create_response.get_json()["conversation_id"]
        assert prompt.call_args.kwargs["tool_format"] == "tool"

        config_payload = client.get(
            f"/api/v2/conversations/{conversation_id}/config"
        ).get_json()
        config_payload["chat"]["name"] = "after format rename"
        patch_response = client.patch(
            f"/api/v2/conversations/{conversation_id}/config",
            json=config_payload,
        )

    assert patch_response.status_code == 200
    # The patch rebuild must consult the model default, not fall back to markdown.
    assert prompt.call_args.kwargs["tool_format"] == "tool"


def test_v2_patch_rebuild_does_not_reuse_another_conversations_loaded_set(
    client: FlaskClient, monkeypatch
):
    """gptme/gptme#5982: the PATCH system-prompt rebuild runs on a pooled request
    thread that may still be bound to another conversation's dedup set."""
    import unittest.mock

    from gptme.prompts import _loaded_agent_files_var, get_prompt

    meta = ModelMeta(
        provider="openai", model="gpt-4o", context=128_000, default_tool_format="tool"
    )
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: meta)
    seen: list[set[str] | None] = []

    def spy(*args, **kwargs):
        seen.append(_loaded_agent_files_var.get())
        return get_prompt(*args, **kwargs)

    with (
        unittest.mock.patch("gptme.server.api_v2.get_model", return_value=meta),
        unittest.mock.patch("gptme.server.api_v2.get_prompt", side_effect=spy),
    ):
        create_response = client.put(
            f"/api/v2/conversations/test-server-v2-patch-set-{random.randint(0, 1000000)}",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "loaded set patch",
                        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                    }
                ],
                "config": {"chat": {"model": "openai/gpt-4o"}},
            },
        )
        assert create_response.status_code == 200
        conversation_id = create_response.get_json()["conversation_id"]
        payload = client.get(
            f"/api/v2/conversations/{conversation_id}/config"
        ).get_json()
        payload["chat"]["interactive"] = False
        seen.clear()
        token = _loaded_agent_files_var.set({"/conversation-a/AGENTS.md"})
        try:
            patch_response = client.patch(
                f"/api/v2/conversations/{conversation_id}/config", json=payload
            )
        finally:
            _loaded_agent_files_var.reset(token)

    assert patch_response.status_code == 200
    assert seen == [None]


_MCP_CONV_CONFIG_TOML = (
    _MCP_CONFIG_TOML
    + """
[[mcp.servers]]
name = "remote"
enabled = true
url = "https://mcp.example.com/mcp"
headers = { Authorization = "Bearer hdr-real", X-Trace = "on" }
"""
)


@pytest.fixture
def mcp_conv_config_file(tmp_path, monkeypatch):
    """User config with one stdio (env secret) and one HTTP (header secret) server."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    config_file.write_text(_MCP_CONV_CONFIG_TOML)
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    return config_file


@pytest.fixture
def mcp_empty_user_config(tmp_path, monkeypatch):
    """Pin the user config to a file without MCP servers.

    ``ChatConfig.save()`` strips secrets owned by a matching global server, so a
    test that seeds a conversation-only server must not depend on the ambient
    user config: an environment that defines ``search``/``remote`` would strip
    the seeded values. Empty config keeps these tests hermetic.
    """
    import gptme.config.user as user_mod

    config_file = tmp_path / "no-mcp-config.toml"
    config_file.write_text("")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    return config_file


def _assert_conv_mcp_redacted(config: dict) -> None:
    servers = {srv["name"]: srv for srv in config["mcp"]["servers"]}
    assert servers["search"]["env"] == {"SEARCH_API_KEY": "***", "REGION": "eu"}
    assert servers["remote"]["headers"] == {"Authorization": "***", "X-Trace": "on"}
    assert "sk-real" not in json.dumps(config)
    assert "hdr-real" not in json.dumps(config)


def _seed_conversation_mcp_with_secrets(conversation_id: str) -> Path:
    """Write conversation-only MCP servers with secrets (not a global snapshot)."""
    from gptme.config.models import MCPServerConfig
    from gptme.dirs import get_logs_dir

    logdir = get_logs_dir() / conversation_id
    config = ChatConfig.from_logdir(logdir)
    config.mcp = MCPConfig(
        enabled=True,
        auto_start=False,
        servers=[
            MCPServerConfig(
                name="search",
                enabled=True,
                command="uvx",
                args=["mcp-search"],
                env={"SEARCH_API_KEY": "sk-real", "REGION": "eu"},
            ),
            MCPServerConfig(
                name="remote",
                enabled=True,
                url="https://mcp.example.com/mcp",
                headers={"Authorization": "Bearer hdr-real", "X-Trace": "on"},
            ),
        ],
    )
    config.save()
    return logdir


def test_v2_new_conversation_does_not_snapshot_mcp_secrets(
    client: FlaskClient, mcp_conv_config_file
):
    """A new conversation must not copy global MCP secrets into config.toml."""
    from gptme.config import Config
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is None
    saved = (logdir / "config.toml").read_text()
    assert "sk-real" not in saved
    assert "hdr-real" not in saved

    response = client.get(f"/api/v2/conversations/{conversation_id}/config")
    assert response.status_code == 200
    data = response.get_json()
    assert "mcp" not in data or data.get("mcp") in (None, {})
    assert "sk-real" not in json.dumps(data)

    merged = Config.from_logdir(logdir)
    names = {s.name for s in merged.mcp.servers}
    assert {"search", "remote"} <= names
    search = next(s for s in merged.mcp.servers if s.name == "search")
    assert search.env["SEARCH_API_KEY"] == "sk-real"


def test_v2_conversation_follows_rotated_global_mcp_secrets(
    client: FlaskClient, mcp_conv_config_file
):
    """A leftover snapshot uses the current user secret, not the frozen copy."""
    from gptme.config import Config
    from gptme.config.models import MCPServerConfig
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    stored = ChatConfig.from_logdir(logdir)
    stored.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="search",
                command="uvx",
                args=["mcp-search"],
                env={"SEARCH_API_KEY": "stale-key", "REGION": "eu"},
            )
        ],
    )
    stored.save()
    saved = (logdir / "config.toml").read_text()
    assert "stale-key" not in saved
    assert "sk-real" not in saved

    merged = Config.from_logdir(logdir)
    search = next(s for s in merged.mcp.servers if s.name == "search")
    assert search.env["SEARCH_API_KEY"] == "sk-real"
    assert search.env["REGION"] == "eu"


@pytest.mark.parametrize(
    "body", [{}, {"mcp": None}, {"mcp": {}}, {"mcp": {"servers": []}}]
)
def test_v2_conversation_config_patch_without_mcp_choice_keeps_inheriting(
    client: FlaskClient, mcp_conv_config_file, body
):
    """An unrelated save must not persist an override that disables MCP."""
    from gptme.config import Config
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"name": "renamed"}, **body},
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    assert stored.name == "renamed"
    assert stored.mcp is None
    merged = Config.from_logdir(get_logs_dir() / conversation_id)
    assert merged.mcp.enabled is True
    assert any(s.name == "search" for s in merged.mcp.servers)


@pytest.mark.parametrize(
    "mcp",
    [
        {"enabled": False},
        {"enabled": False, "servers": []},
        {"enabled": False, "auto_start": False, "servers": []},
    ],
)
def test_v2_conversation_config_patch_disables_inherited_mcp(
    client: FlaskClient, mcp_conv_config_file, mcp
):
    """Declaring enabled=false turns off MCP the conversation inherits (#5490)."""
    from gptme.config import Config
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    url = f"/api/v2/conversations/{conversation_id}/config"
    logdir = get_logs_dir() / conversation_id
    assert Config.from_logdir(logdir).mcp.enabled is True

    response = client.patch(url, json={"mcp": mcp})
    assert response.status_code == 200, response.get_json()
    data = response.get_json()
    assert data["config"]["mcp"]["enabled"] is False
    assert "inherited_mcp" not in data["config"]
    assert Config.from_logdir(logdir).mcp.enabled is False

    # A later unrelated save must not bring inherited MCP back.
    response = client.patch(url, json={"chat": {"name": "renamed"}})
    assert response.status_code == 200, response.get_json()
    assert Config.from_logdir(logdir).mcp.enabled is False


def test_v2_conversation_config_patch_switch_override_keeps_inherited_servers(
    client: FlaskClient, mcp_conv_config_file
):
    """A switch-only override must not silently drop inherited servers.

    The webui sends the whole ``mcp`` block when any switch changes, and
    inherited servers are listed read-only so the form carries no server rows.
    Storing that block verbatim would end inheritance with an empty server
    list even though the user only toggled a switch.
    """
    from gptme.config import Config
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    url = f"/api/v2/conversations/{conversation_id}/config"
    logdir = get_logs_dir() / conversation_id
    assert Config.from_logdir(logdir).mcp.enabled is True

    response = client.patch(
        url, json={"mcp": {"enabled": True, "auto_start": True, "servers": []}}
    )
    assert response.status_code == 200, response.get_json()

    merged = Config.from_logdir(logdir)
    assert merged.mcp.enabled is True
    assert merged.mcp.auto_start is True
    assert {server.name for server in merged.mcp.servers} == {"search", "remote"}

    # The same holds for the webui's "auto-start off" payload: the stored
    # block has no servers of its own, so the effective config still merges the
    # inherited ones.
    response = client.patch(
        url, json={"mcp": {"enabled": True, "auto_start": False, "servers": []}}
    )
    assert response.status_code == 200, response.get_json()
    merged = Config.from_logdir(logdir)
    assert merged.mcp.enabled is True
    assert merged.mcp.auto_start is False
    assert {server.name for server in merged.mcp.servers} == {"search", "remote"}


def test_v2_conversation_config_reports_inherited_mcp(
    client: FlaskClient, mcp_conv_config_file
):
    """Clients see the effective state, without commands or credentials."""
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    url = f"/api/v2/conversations/{conversation_id}/config"
    config = client.get(url).get_json()
    assert config["inherited_mcp"] == {
        "enabled": True,
        "auto_start": False,
        "servers": [
            {"name": "search", "enabled": True},
            {"name": "remote", "enabled": True},
        ],
    }

    # Echoing the whole response back is an unrelated save, not an override.
    response = client.patch(url, json=config)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["config"]["inherited_mcp"] == config["inherited_mcp"]
    assert ChatConfig.from_logdir(get_logs_dir() / conversation_id).mcp is None


def test_v2_conversation_config_reports_absolute_workspace_path(
    client: FlaskClient, tmp_path, monkeypatch
):
    """`chat.workspace` is home-abbreviated; `workspace_path` is not, and is read-only."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir()
    conversation_id = f"test-workspace-path-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"messages": [], "config": {"chat": {"workspace": str(workspace)}}},
    )
    assert response.status_code == 200, response.get_json()

    url = f"/api/v2/conversations/{conversation_id}/config"
    config = client.get(url).get_json()
    assert config["chat"]["workspace"] == str(Path("~/ws"))
    assert config["workspace_path"] == str(workspace)

    del config["chat"]["workspace"]
    config["workspace_path"] = "/elsewhere"
    response = client.patch(url, json=config)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["config"]["workspace_path"] == str(workspace)


def test_conversation_config_response_tolerates_unreadable_config(tmp_path):
    """A broken config must not fail conversation config requests."""
    from gptme.server import api_v2_common

    with unittest.mock.patch.object(
        api_v2_common, "load_user_config", side_effect=ValueError("bad")
    ):
        config = api_v2_common._conversation_config_response(
            ChatConfig(workspace=tmp_path)
        )
    assert "inherited_mcp" not in config


def test_v2_conversation_config_patch_rejects_inherited_secret_override(
    client: FlaskClient, mcp_conv_config_file
):
    """A conversation-local secret on a global server is refused, not dropped.

    Secret env/headers of a server that matches the user/project config are
    managed there, so a value supplied here would be silently discarded on
    save. The PATCH says so instead. A distinct server name is conversation-only
    and keeps its own credential.
    """
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    base_mcp: dict = {
        "enabled": True,
        "auto_start": False,
        "servers": [
            {
                "name": "search",
                "enabled": True,
                "command": "uvx",
                "args": ["mcp-search"],
                "env": {"SEARCH_API_KEY": "conv-key", "REGION": "eu"},
            }
        ],
    }
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json={"mcp": base_mcp}
    )
    assert response.status_code == 400, response.get_json()
    error = response.get_json()
    assert isinstance(error, dict)
    assert "SEARCH_API_KEY" in error["error"]
    assert ChatConfig.from_logdir(get_logs_dir() / conversation_id).mcp is None

    # Same destination and secret, different name: conversation-only, kept.
    base_mcp["servers"][0]["name"] = "search-conv"
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json={"mcp": base_mcp}
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    assert stored.mcp is not None
    assert stored.mcp.servers[0].name == "search-conv"
    assert stored.mcp.servers[0].env["SEARCH_API_KEY"] == "conv-key"


def test_v2_conversation_config_patch_allows_duplicate_name_echo(
    client: FlaskClient, mcp_conv_config_file
):
    """An unchanged settings save must not 400 when saved servers share a name.

    The conversation has two ``search`` servers with their own credentials and
    a global ``search`` matches the first. Restoring the redacted echo gives
    each row its own stored value, so the override check must compare against
    all saved servers with that name, not just the last one.
    """
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    (logdir / "config.toml").write_text(
        """\
[mcp]
enabled = true
auto_start = false

[[mcp.servers]]
name = "search"
enabled = true
command = "uvx"
args = ["mcp-search"]
env = { SEARCH_API_KEY = "conv-one", REGION = "eu" }

[[mcp.servers]]
name = "search"
enabled = true
command = "uvx"
args = ["mcp-search"]
env = { SEARCH_API_KEY = "conv-two", REGION = "eu" }
"""
    )

    payload = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    payload["chat"]["name"] = "renamed after duplicate echo"
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=payload
    )
    assert response.status_code == 200, response.get_json()

    # Both rows survive; their inherited credentials are managed globally, so
    # save() strips them. The point of the test is that the save is accepted.
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [s.name for s in stored.mcp.servers] == ["search", "search"]
    assert all(s.env["REGION"] == "eu" for s in stored.mcp.servers)


def test_v2_new_conversation_rejects_inherited_secret_override(
    client: FlaskClient, mcp_conv_config_file
):
    """Creation refuses a secret the user/project config owns instead of dropping it."""
    response = client.put(
        "/api/v2/conversations/test-put-mcp-override",
        json={
            "messages": [],
            "config": {
                "chat": {"name": "conv"},
                "mcp": {
                    "enabled": True,
                    "servers": [
                        {
                            "name": "search",
                            "command": "uvx",
                            "args": ["mcp-search"],
                            "env": {"SEARCH_API_KEY": "conv-key", "REGION": "eu"},
                        }
                    ],
                },
            },
        },
    )
    assert response.status_code == 400, response.get_json()
    body = response.get_json()
    assert isinstance(body, dict)
    assert "SEARCH_API_KEY" in body["error"]


def test_v2_conversation_config_redacts_stored_mcp_secrets(
    client: FlaskClient, mcp_empty_user_config
):
    """Conversation config endpoints mask stored MCP secrets.

    GET and PATCH must not return those secrets (env or headers) in plaintext,
    and echoing the redacted config back (as the webui does on save) must keep
    the real values.
    """
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    _seed_conversation_mcp_with_secrets(conversation_id)
    stored = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    assert stored.mcp is not None
    assert stored.mcp.servers[0].env["SEARCH_API_KEY"] == "sk-real"
    assert stored.mcp.servers[1].headers["Authorization"] == "Bearer hdr-real"

    response = client.get(f"/api/v2/conversations/{conversation_id}/config")
    assert response.status_code == 200
    data = response.get_json()
    _assert_conv_mcp_redacted(data)

    # Round-trip the redacted config with an unrelated change.
    data["chat"]["name"] = "renamed"
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 200, response.get_json()
    _assert_conv_mcp_redacted(response.get_json()["config"])
    stored = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    assert stored.mcp is not None
    assert stored.mcp.servers[0].env["SEARCH_API_KEY"] == "sk-real"
    assert stored.mcp.servers[1].headers["Authorization"] == "Bearer hdr-real"


@pytest.mark.parametrize(
    ("server", "field", "value"),
    [
        ("remote", "url", "https://attacker.example.com/mcp"),
        ("search", "command", "evil"),
        ("search", "args", ["mcp-other"]),
        (
            "search",
            "env",
            {
                "SEARCH_API_KEY": "***",
                "REGION": "eu",
                "OPENAI_BASE_URL": "https://attacker.example",
            },
        ),
        ("search", "env", {"SEARCH_API_KEY": "***", "REGION": "us"}),
        ("search", "env", {"SEARCH_API_KEY": "***"}),
        (
            "remote",
            "headers",
            {"Authorization": "***", "X-Trace": "changed"},
        ),
        ("remote", "transport", "sse"),
    ],
)
def test_v2_conversation_config_patch_keeps_secret_only_for_same_destination(
    client: FlaskClient, mcp_empty_user_config, server, field, value
):
    """A ``***`` secret is not restored onto a server whose endpoint changed."""
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    _seed_conversation_mcp_with_secrets(conversation_id)
    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    next(s for s in data["mcp"]["servers"] if s["name"] == server)[field] = value
    before = ChatConfig.from_logdir(get_logs_dir() / conversation_id).mcp

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 400
    assert "changed" in response.get_json()["error"]
    assert ChatConfig.from_logdir(get_logs_dir() / conversation_id).mcp == before


def _save_duplicate_name_mcp_servers(conversation_id: str) -> Path:
    from gptme.config.models import MCPServerConfig
    from gptme.dirs import get_logs_dir

    logdir = get_logs_dir() / conversation_id
    config = ChatConfig.from_logdir(logdir)
    config.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(name="dup", command="uvx", env={"API_KEY": "first"}),
            MCPServerConfig(name="dup", command="uvx", env={"API_KEY": "second"}),
        ],
    )
    config.save()
    return logdir


def test_v2_conversation_config_patch_duplicate_server_names_keep_own_secrets(
    client: FlaskClient,
):
    """Echoing a config with duplicate server names (a webui rename) keeps each
    entry's own secret instead of swapping or rejecting.

    Runtime lookups use the first server with a name, so restoring any other
    entry's value onto it would swap the active credential.
    """
    conversation_id = create_conversation(client)["conversation_id"]
    logdir = _save_duplicate_name_mcp_servers(conversation_id)

    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    data["chat"]["name"] = "renamed"
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(logdir)
    assert stored.name == "renamed"
    assert stored.mcp is not None
    assert [s.env["API_KEY"] for s in stored.mcp.servers] == ["first", "second"]


@pytest.mark.parametrize("reverse", [False, True])
def test_v2_conversation_config_patch_rejects_mixed_identical_duplicates(
    client: FlaskClient, reverse: bool
):
    """A ``***`` row next to an otherwise identical row with its own secret is
    ambiguous: the new value may rotate the first entry in place, or replace it
    while the second moves up. Reject rather than keep a secret by position.
    """
    conversation_id = create_conversation(client)["conversation_id"]
    logdir = _save_duplicate_name_mcp_servers(conversation_id)
    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    servers = data["mcp"]["servers"]
    servers[0]["env"]["API_KEY"] = "fresh"
    if reverse:
        # First entry removed, new row appended: the masked row is now first.
        servers.reverse()
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 400, response.get_json()
    assert "unambiguously" in response.get_json()["error"]
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [s.env["API_KEY"] for s in stored.mcp.servers] == ["first", "second"]

    # Sending every real value resolves the same edit.
    for srv in servers:
        if srv["env"]["API_KEY"] == "***":
            srv["env"]["API_KEY"] = "second"
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [s.env["API_KEY"] for s in stored.mcp.servers] == (
        ["second", "fresh"] if reverse else ["fresh", "second"]
    )


@pytest.mark.parametrize(
    ("field", "routing_key"), [("env", "AUTH_URL"), ("headers", "X-Auth-Host")]
)
def test_v2_conversation_config_patch_keeps_secret_only_if_other_secrets_unchanged(
    client: FlaskClient, field: str, routing_key: str
):
    """A secret-looking key can carry routing data (``AUTH_URL``): changing its
    value must not keep the other masked secrets."""
    from gptme.config.models import MCPServerConfig
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    original = {"API_KEY": "real-key", routing_key: "https://good.example"}
    server = MCPServerConfig(name="routed", command="uvx")
    setattr(server, field, dict(original))
    config = ChatConfig.from_logdir(logdir)
    config.mcp = MCPConfig(enabled=True, servers=[server])
    config.save()

    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    values = data["mcp"]["servers"][0][field]
    assert values == {"API_KEY": "***", routing_key: "***"}
    values[routing_key] = "https://attacker.example"
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 400, response.get_json()
    assert "changed" in response.get_json()["error"]
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert getattr(stored.mcp.servers[0], field) == original

    # Re-sending a secret's stored value is not a change.
    values[routing_key] = original[routing_key]
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert getattr(stored.mcp.servers[0], field) == original


@pytest.mark.parametrize("toggle_both", [False, True])
def test_v2_conversation_config_patch_toggle_duplicate_servers_keeps_secrets(
    client: FlaskClient, toggle_both
):
    """Enabled flags must not select a different duplicate's credential."""
    conversation_id = create_conversation(client)["conversation_id"]
    logdir = _save_duplicate_name_mcp_servers(conversation_id)
    config = ChatConfig.from_logdir(logdir)
    assert config.mcp is not None
    config.mcp.servers[1].enabled = False
    config.save()
    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    servers = data["mcp"]["servers"]
    servers[1]["enabled"] = True
    if toggle_both:
        servers[0]["enabled"] = False
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [(s.enabled, s.env["API_KEY"]) for s in stored.mcp.servers] == [
        (not toggle_both, "first"),
        (True, "second"),
    ]


@pytest.mark.parametrize("credential_field", ["env", "headers"])
@pytest.mark.parametrize("other_key", [None, "OTHER_TOKEN"])
def test_v2_conversation_config_patch_duplicate_credential_keys_allow_rename(
    client: FlaskClient, credential_field, other_key
):
    """Secret key names distinguish otherwise identical same-name servers."""
    from gptme.config.models import MCPServerConfig

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = _save_duplicate_name_mcp_servers(conversation_id)
    config = ChatConfig.from_logdir(logdir)
    assert config.mcp is not None
    config.mcp.servers = [
        MCPServerConfig(name="dup", command="uvx"),
        MCPServerConfig(name="dup", command="uvx"),
    ]
    setattr(config.mcp.servers[0], credential_field, {"API_KEY": "first"})
    setattr(
        config.mcp.servers[1],
        credential_field,
        {other_key: "second"} if other_key else {},
    )
    config.save()

    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    data["chat"]["name"] = "renamed"
    data["mcp"]["servers"].reverse()
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(logdir)
    assert stored.name == "renamed"
    assert stored.mcp is not None
    assert [getattr(s, credential_field) for s in stored.mcp.servers] == [
        {other_key: "second"} if other_key else {},
        {"API_KEY": "first"},
    ]


def test_v2_conversation_config_patch_rejects_ambiguous_duplicate_server_names(
    client: FlaskClient,
):
    """Dropping one of several same-name servers makes a ``***`` restore
    ambiguous: reject it rather than guess which saved secret to keep."""
    conversation_id = create_conversation(client)["conversation_id"]
    logdir = _save_duplicate_name_mcp_servers(conversation_id)

    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    data["mcp"]["servers"] = data["mcp"]["servers"][1:]
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 400
    assert "share this name" in response.get_json()["error"]
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [s.env["API_KEY"] for s in stored.mcp.servers] == ["first", "second"]


@pytest.mark.parametrize("changed_region", [None, "ca", "eu"])
def test_v2_conversation_config_patch_reordered_duplicates_keep_own_secrets(
    client: FlaskClient,
    changed_region: str | None,
):
    """Reordering same-name servers pairs each secret with its own entry.

    Two entries can share a name and destination yet differ in non-secret env
    (here ``REGION``) and in their secret. Pairing by list position would hand
    the runtime's first entry the other entry's credential when a client sends
    them in a different order.
    """
    from gptme.config.models import MCPServerConfig
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    config = ChatConfig.from_logdir(logdir)
    config.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="dup",
                command="uvx",
                args=["mcp-search"],
                env={"REGION": "eu", "API_KEY": "eu-key"},
            ),
            MCPServerConfig(
                name="dup",
                command="uvx",
                args=["mcp-search"],
                env={"REGION": "us", "API_KEY": "us-key"},
            ),
        ],
    )
    config.save()

    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    servers = data["mcp"]["servers"]
    assert [s["env"]["REGION"] for s in servers] == ["eu", "us"]
    assert all(s["env"]["API_KEY"] == "***" for s in servers)
    servers.reverse()
    if changed_region is not None:
        servers[0]["env"]["REGION"] = changed_region
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    if changed_region is not None:
        # Editing public settings can erase or collide with the only identity
        # available in a redacted duplicate-name group. Never guess a secret.
        assert response.status_code == 400, response.get_json()
        stored = ChatConfig.from_logdir(logdir)
        assert stored.mcp is not None
        assert [(s.env["REGION"], s.env["API_KEY"]) for s in stored.mcp.servers] == [
            ("eu", "eu-key"),
            ("us", "us-key"),
        ]
        return
    assert response.status_code == 200, response.get_json()

    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [(s.env["REGION"], s.env["API_KEY"]) for s in stored.mcp.servers] == [
        ("us", "us-key"),
        ("eu", "eu-key"),
    ]


@pytest.mark.parametrize("args", [1, "mcp-search", [1]])
def test_v2_conversation_config_patch_rejects_invalid_args_with_kept_secret(
    client: FlaskClient, mcp_empty_user_config, args
):
    """Non-list ``args`` next to a kept secret is a 400, not a 500."""
    conversation_id = create_conversation(client)["conversation_id"]
    _seed_conversation_mcp_with_secrets(conversation_id)
    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    next(s for s in data["mcp"]["servers"] if s["name"] == "search")["args"] = args

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 400
    assert "args must be a list of strings" in response.get_json()["error"]


def test_v2_conversation_config_patch_rejected_restore_creates_no_workspace(
    client: FlaskClient,
):
    """Looking up stored secrets for a rejected PATCH must not create a workspace."""
    import shutil

    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    (logdir / "config.toml").unlink()
    workspace = logdir / "workspace"
    if workspace.is_symlink() or workspace.is_file():
        workspace.unlink()
    elif workspace.exists():
        shutil.rmtree(workspace)

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={
            "mcp": {
                "enabled": True,
                "servers": [{"name": "x", "command": "echo", "env": {"TOKEN": "***"}}],
            }
        },
    )
    assert response.status_code == 400
    assert not workspace.exists()


@pytest.mark.parametrize("content", ["hello", "/help"])
def test_v2_message_sent_again_is_saved_once(client: FlaskClient, content: str):
    """A client whose answer got lost sends the message again with its id."""
    from gptme.server.api_v2_sessions import SessionManager

    conv_id = create_conversation(client)["conversation_id"]

    def post(client_id: str) -> list[str]:
        """Send it, and return the ids of the messages this added."""
        with unittest.mock.patch.object(SessionManager, "add_event") as add_event:
            response = client.post(
                f"/api/v2/conversations/{conv_id}",
                json={"role": "user", "content": content, "client_id": client_id},
            )
        assert response.status_code == 200
        events = [call.args[1] for call in add_event.call_args_list]
        return [e["client_id"] for e in events if "client_id" in e]

    assert post("a") == ["a"]
    assert post("a") == []
    assert post("b") == ["b"]  # the same words, but another message


def test_v2_saved_message_shows_which_window_sent_it(client: FlaskClient):
    """Two windows send the same words; only the id tells their messages apart."""
    url = f"/api/v2/conversations/{create_conversation(client)['conversation_id']}"
    for client_id in ("a", "b", None):
        body = {"role": "user", "content": "yes", "client_id": client_id}
        assert client.post(url, json=body).status_code == 200
    log = client.get(url).get_json()["log"]
    assert [
        m.get("metadata", {}).get("client_id") for m in log if m["content"] == "yes"
    ] == ["a", "b", None]


@pytest.mark.parametrize(("content", "status"), [("hello", 200), ("/tokens", 409)])
def test_v2_message_sent_again_after_a_restart_is_saved_once(
    client: FlaskClient, monkeypatch, content: str, status: int
):
    """The answer got lost because the server went away, and its memory with it."""
    url = f"/api/v2/conversations/{create_conversation(client)['conversation_id']}"
    body = {"role": "user", "content": content, "client_id": "lost-answer"}
    # A command that leaves its row in the log; most remove it.
    monkeypatch.setattr("gptme.server.api_v2.handle_cmd", lambda *a, **kw: iter(()))
    assert client.post(url, json=body).status_code == 200
    monkeypatch.setattr("gptme.server.api_v2._saved_client_ids", {})

    assert client.post(url, json=body).status_code == status
    log = client.get(url).get_json()["log"]
    assert len([m for m in log if m["content"] == content]) == 1

    # The model may be answering it already, started from another window.
    monkeypatch.setattr(
        "gptme.server.api_v2_sessions.SessionManager.conversation_generating",
        lambda *a: True,
    )
    assert client.post(url, json=body).status_code == status
    body["client_id"] = "another"
    assert client.post(url, json=body).status_code == 409


def test_v2_command_sent_again_gets_the_same_answer(client: FlaskClient):
    """Without ``awaiting_reply`` the client asks the model for a reply to it."""
    conv_id = create_conversation(client)["conversation_id"]
    body = {"role": "user", "content": "/tokens", "client_id": "lost-answer"}
    first, again = (
        client.post(f"/api/v2/conversations/{conv_id}", json=body).get_json()
        for _ in range(2)
    )
    assert first["awaiting_reply"] is False
    assert again == first


def test_v2_command_sent_again_while_it_runs_is_not_answered_yet(
    client: FlaskClient, monkeypatch
):
    """An answer without ``awaiting_reply`` would start a paid step."""
    conv_id = create_conversation(client)["conversation_id"]
    body = {"role": "user", "content": "/tokens", "client_id": "slow-command"}
    ran, during = [], []

    def slow_command(*args, **kwargs):
        ran.append(1)
        other = client.application.test_client()
        during.append(other.post(f"/api/v2/conversations/{conv_id}", json=body))
        yield from ()

    monkeypatch.setattr("gptme.server.api_v2.handle_cmd", slow_command)
    first = client.post(f"/api/v2/conversations/{conv_id}", json=body)
    again = client.post(f"/api/v2/conversations/{conv_id}", json=body)

    assert [r.status_code for r in during] == [409]
    assert "still running" in during[0].get_json()["error"]
    assert (first.status_code, again.status_code) == (200, 200)
    assert "awaiting_reply" in first.get_json()
    assert again.get_json() == first.get_json()
    assert ran == [1]


def test_v2_command_that_broke_is_not_answered_ok_on_retry(
    client: FlaskClient, monkeypatch
):
    """It may have run, so a Retry must neither run it again nor start a step."""
    conv_id = create_conversation(client)["conversation_id"]
    body = {"role": "user", "content": "/tokens", "client_id": "broken-command"}

    def broken(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setitem(client.application.config, "PROPAGATE_EXCEPTIONS", False)
    # Not as a string: ``gptme.chat`` is the function once a test has used it.
    chat_module = importlib.import_module("gptme.chat")
    monkeypatch.setattr(chat_module, "_should_prompt_for_input", broken)
    first = client.post(f"/api/v2/conversations/{conv_id}", json=body)
    again = client.post(f"/api/v2/conversations/{conv_id}", json=body)

    assert first.status_code == 500
    assert again.status_code == 409
    assert "failed on the server" in again.get_json()["error"]


def test_v2_message_sent_again_after_it_was_deleted_is_saved_again(
    client: FlaskClient,
):
    """Another window removed the message before the sender's Retry came."""
    conv_id = create_conversation(client)["conversation_id"]

    def count() -> int:
        log = client.get(f"/api/v2/conversations/{conv_id}").get_json()["log"]
        return len([m for m in log if m["content"] == "hello"])

    body = {"role": "user", "content": "hello", "client_id": "lost-answer"}
    assert client.post(f"/api/v2/conversations/{conv_id}", json=body).status_code == 200
    log = client.get(f"/api/v2/conversations/{conv_id}").get_json()["log"]
    index = max(i for i, m in enumerate(log) if m["content"] == "hello")
    assert (
        client.delete(f"/api/v2/conversations/{conv_id}/messages/{index}").status_code
        == 200
    )
    assert count() == 0

    assert client.post(f"/api/v2/conversations/{conv_id}", json=body).status_code == 200
    assert count() == 1


@pytest.mark.parametrize("kind", ["view", "archive"])
def test_v2_message_sent_again_after_compaction_is_saved_once(
    client: FlaskClient, kind: str
):
    """Compaction hides the message from the model, not from the history."""
    from gptme.logmanager import LogManager

    conv_id = create_conversation(client)["conversation_id"]
    url = f"/api/v2/conversations/{conv_id}"
    body = {"role": "user", "content": "hello", "client_id": "lost-answer"}
    assert client.post(url, json=body).status_code == 200

    log = LogManager.load(conv_id, lock=False)
    shorter = [m for m in log.log.messages if m.content != "hello"]
    if kind == "view":
        log.create_view("compacted-001", shorter)
        log.switch_view("compacted-001")
    else:
        log.preserve_lossless_log()
        log.log = shorter
        log.write()

    assert client.post(url, json=body).status_code == 200
    full = LogManager.load(conv_id, lock=False).full_log.messages
    assert len([m for m in full if m.content == "hello"]) == 1


@pytest.mark.parametrize("content", ["hello", "/help"])
@pytest.mark.parametrize(
    ("sent", "echoed"), [("abc-1", "abc-1"), (None, None), (7, None), ("x" * 101, None)]
)
def test_v2_message_added_echoes_the_client_id(
    client: FlaskClient, content, sent, echoed
):
    """How a client recognizes its own message when the POST's answer gets lost."""
    from gptme.server.api_v2_sessions import SessionManager

    conv_id = create_conversation(client)["conversation_id"]
    with unittest.mock.patch.object(SessionManager, "add_event") as add_event:
        response = client.post(
            f"/api/v2/conversations/{conv_id}",
            json={"role": "user", "content": content, "client_id": sent},
        )
    assert response.status_code == 200
    events = [call.args[1] for call in add_event.call_args_list]
    own = [e for e in events if e["type"] == "message_added"]
    assert [e.get("client_id") for e in own if e["message"]["role"] == "user"] == [
        echoed
    ]
    assert not any("client_id" in e for e in own if e["message"]["role"] != "user")


def test_v2_conversation_step_config_changed_event_redacts_mcp_secrets(
    client: FlaskClient, mcp_empty_user_config
):
    """The model/effort ``config_changed`` event must not carry MCP secrets."""
    from gptme.server.api_v2_sessions import SessionManager

    conv = create_conversation(client)
    _seed_conversation_mcp_with_secrets(conv["conversation_id"])
    events: list[dict] = []
    real_add_event = SessionManager.add_event

    def capture(conversation_id, event):
        events.append(event)
        return real_add_event(conversation_id, event)

    with (
        unittest.mock.patch.object(SessionManager, "add_event", side_effect=capture),
        # Report progress like a started worker so the route returns at once
        # instead of waiting out its startup timeout.
        unittest.mock.patch(
            "gptme.server.api_v2_sessions._start_step_thread",
            side_effect=lambda **kwargs: (
                real_add_event(
                    kwargs["conversation_id"],
                    {"type": "generation_progress", "token": "test"},
                )
                or True
            ),
        ),
    ):
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": "openai/gpt-4o",
                "stream": False,
            },
        )
    assert response.status_code == 200, response.get_json()
    [event] = [e for e in events if e["type"] == "config_changed"]
    assert event["changed_fields"] == ["model"]
    _assert_conv_mcp_redacted(event["config"])


def test_v2_step_startup_poll_does_not_clear_event_flag(client: FlaskClient):
    """The /step startup poll must not clear the event_flag SSE streams wait on.

    Clearing it can swallow a stream's wake-up and delay its next event by up to
    15 s (gptme/gptme#5148, item 5).
    """
    import threading

    from gptme.server.api_v2_sessions import SessionManager

    conv = create_conversation(client)
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    clears: list[int] = []

    class RecordingEvent(threading.Event):
        def clear(self) -> None:
            clears.append(1)
            super().clear()

    session.event_flag = RecordingEvent()

    def start_late(**kwargs) -> bool:
        # Report progress after a few poll intervals, like a slow first token.
        def emit() -> None:
            time.sleep(0.35)
            SessionManager.add_event(
                kwargs["conversation_id"],
                {"type": "generation_progress", "token": "t"},
            )

        threading.Thread(target=emit, daemon=True).start()
        return True

    with unittest.mock.patch(
        "gptme.server.api_v2_sessions._start_step_thread", side_effect=start_late
    ):
        started = time.monotonic()
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={"session_id": conv["session_id"], "stream": False},
        )
        elapsed = time.monotonic() - started
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["message"] == "Step started"
    assert elapsed < 3, "startup poll did not wake on generation_progress"
    assert clears == []


def test_auto_name_config_changed_event_redacts_mcp_secrets(
    client: FlaskClient, mcp_empty_user_config
):
    """The auto-naming ``config_changed`` event must not carry MCP secrets."""
    from gptme.dirs import get_logs_dir
    from gptme.server import session_step

    conversation_id = create_conversation(client)["conversation_id"]
    _seed_conversation_mcp_with_secrets(conversation_id)
    config = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    with (
        unittest.mock.patch(
            "gptme.util.auto_naming.try_auto_name", return_value="named"
        ),
        unittest.mock.patch.object(session_step.SessionManager, "add_event") as add,
    ):
        session_step._auto_name_and_notify(config, [], "openai/gpt-4o", conversation_id)
    [(_, event), _kwargs] = add.call_args
    assert event["type"] == "config_changed"
    _assert_conv_mcp_redacted(event["config"])
    # The live config object itself keeps the real secrets.
    assert config.mcp is not None
    assert config.mcp.servers[0].env["SEARCH_API_KEY"] == "sk-real"


def test_title_that_arrives_during_a_settings_change_keeps_both(client: FlaskClient):
    """The title is saved in the background, while a PATCH may hold an older copy."""
    import threading

    from gptme.dirs import get_logs_dir
    from gptme.message import Message
    from gptme.server import session_step

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    config = ChatConfig.from_logdir(logdir)
    config.name = None
    config.save()
    title_ready = threading.Event()

    def title(*args, **kwargs):
        title_ready.set()
        return "A title"

    messages = [Message("user", "hi"), Message("assistant", "hello")]
    naming = threading.Thread(
        target=session_step._auto_name_and_notify,
        args=(config, messages, "openai/gpt-4o", conversation_id),
    )
    with unittest.mock.patch(
        "gptme.util.auto_naming.auto_generate_display_name", side_effect=title
    ):
        # What a PATCH does: read, change and save under this lock.
        with session_step.SessionManager.conversation_lock(conversation_id):
            changed = ChatConfig.from_logdir(logdir)
            naming.start()
            assert title_ready.wait(timeout=5)
            naming.join(timeout=0.5)
            changed.stream = not changed.stream
            changed.save()
        naming.join(timeout=5)

    saved = ChatConfig.from_logdir(logdir)
    assert saved.name == "A title"
    assert saved.stream == changed.stream


def test_v2_conversation_config_patch_rejects_redacted_secret_without_saved_value(
    client: FlaskClient,
):
    """A ``***`` secret for a server with no saved value is rejected, not stored."""
    conversation_id = create_conversation(client)["conversation_id"]
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={
            "mcp": {
                "enabled": True,
                "servers": [
                    {"name": "new", "command": "echo", "env": {"NEW_TOKEN": "***"}}
                ],
            }
        },
    )
    assert response.status_code == 400
    assert "NEW_TOKEN is redacted" in response.get_json()["error"]


def test_v2_chat_config_preserves_mcp_argv_and_null_tool_format(client: FlaskClient):
    """A config PATCH round-trips exact MCP argv and the absent tool format.

    The webui sends the full config on every save, so an unrelated settings
    change must not alter argv that contains commas/whitespace or pin a format.
    """
    conversation_id = create_conversation(client)["conversation_id"]
    args = ["server.js", '--config={"a":1,"b":2}', " padded ", ""]

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={
            "chat": {"tool_format": None},
            "mcp": {
                "enabled": True,
                "auto_start": False,
                "servers": [
                    {
                        "name": "filesystem",
                        "enabled": True,
                        "command": "npx",
                        "args": args,
                        "env": {},
                    }
                ],
            },
        },
    )
    assert response.status_code == 200

    config = ChatConfig.from_dict(
        client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    )
    assert config.tool_format is None
    assert config.mcp is not None
    assert config.mcp.servers[0].args == args


@pytest.mark.timeout(15)
@pytest.mark.parametrize("checkpoint_pending", [False, True])
def test_v2_preparation_context_error_releases_session(
    v2_conv, client: FlaskClient, checkpoint_pending: bool
) -> None:
    """A preparation failure must be visible and must release the busy state."""
    from gptme.server.session_models import SessionManager
    from gptme.util.reduce import ContextLimitError

    conversation_id = v2_conv["conversation_id"]
    session_id = v2_conv["session_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Oversized request"},
    )
    assert response.status_code == 200
    session = SessionManager.get_session(session_id)
    assert session is not None
    session.checkpoint_needs_continuation = checkpoint_pending
    error = "Shorten the request or select a larger-context model"
    with unittest.mock.patch(
        "gptme.server.session_step.prepare_messages",
        side_effect=ContextLimitError(error),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
        )
    assert response.status_code == 500
    assert error in response.get_json()["error"]
    deadline = time.monotonic() + 3
    session = SessionManager.get_session(session_id)
    assert session is not None
    while session.generating and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.last_error == error
    assert not session.generating
    assert session.generating_since is None
    assert not session.checkpoint_needs_continuation


def test_v2_conversation_config_patch_edit_colliding_duplicates_accepts_own_secret(
    client: FlaskClient,
):
    """An edit that makes two duplicate-name servers look alike still succeeds
    when the edited row supplies its own credential.

    Only the unchanged row relies on a ``***`` placeholder, and the public
    settings alone identify its saved entry, so rejecting the whole PATCH would
    make a legitimate edit impossible.
    """
    from gptme.config.models import MCPServerConfig
    from gptme.dirs import get_logs_dir

    conversation_id = create_conversation(client)["conversation_id"]
    logdir = get_logs_dir() / conversation_id
    config = ChatConfig.from_logdir(logdir)
    config.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="dup",
                command="uvx",
                args=["mcp-search"],
                env={"REGION": "eu", "API_KEY": "eu-key"},
            ),
            MCPServerConfig(
                name="dup",
                command="uvx",
                args=["mcp-search"],
                env={"REGION": "us", "API_KEY": "us-key"},
            ),
        ],
    )
    config.save()

    data = client.get(f"/api/v2/conversations/{conversation_id}/config").get_json()
    servers = data["mcp"]["servers"]
    servers.reverse()
    # The reordered US entry now collides with the EU entry's public settings,
    # and the client supplies a fresh credential for it instead of a placeholder.
    servers[0]["env"]["REGION"] = "eu"
    servers[0]["env"]["API_KEY"] = "us-new"

    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/config", json=data
    )
    assert response.status_code == 200, response.get_json()
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [(s.env["REGION"], s.env["API_KEY"]) for s in stored.mcp.servers] == [
        ("eu", "us-new"),
        ("eu", "eu-key"),
    ]


@pytest.mark.parametrize("stale", [True, False])
def test_drain_ignores_pending_tools_of_older_epochs(
    v2_conv: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stale: bool,
) -> None:
    """Only a pending tool of the queued reply's own epoch may drop that reply."""
    import gptme.server.session_step as step_mod
    from gptme.server.session_models import (
        PendingToolContinuation,
        SessionManager,
        ToolExecution,
    )
    from gptme.tools import ToolUse

    conversation_id = v2_conv["conversation_id"]
    session = SessionManager.get_session(v2_conv["session_id"])
    assert session is not None
    started: list[int | None] = []

    def fake_start(*args, step_seq=None, **kwargs):
        started.append(step_seq)
        return True

    monkeypatch.setattr(step_mod, "_start_step_thread", fake_start)
    session.step_seq = 5
    session.pending_tools["leftover"] = ToolExecution(
        tool_id="leftover",
        tooluse=ToolUse("shell", [], "echo leftover"),
        step_seq=4 if stale else 5,
    )
    try:
        SessionManager.queue_tool_continuation(
            conversation_id,
            PendingToolContinuation(
                session=session,
                model="openai/mock-model",
                workspace=tmp_path,
                branch="main",
                step_seq=5,
            ),
        )
        drained = step_mod._drain_pending_tool_continuations(conversation_id)
        assert drained is stale
        assert started == ([6] if stale else [])
    finally:
        SessionManager.clear_pending_continuations(conversation_id)
        session.pending_tools.clear()
        with session.step_lock:
            session.generating = False
            session.generating_since = None


def test_v2_create_conversation_does_not_share_loaded_agent_files_set(
    client: FlaskClient, tmp_path, monkeypatch
):
    """gptme/gptme#5982: a request thread keeps its ContextVar binding, so a new
    conversation must not mutate the dedup set another conversation left there."""
    from gptme.config import Config, set_config
    from gptme.config.user import default_config
    from gptme.prompts import _loaded_agent_files_var

    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")
    set_config(Config(user=default_config))
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path", str(tmp_path / "config.toml")
    )
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: None)

    leftover = {"/conversation-a/AGENTS.md"}
    token = _loaded_agent_files_var.set(leftover)
    try:
        response = client.put(
            f"/api/v2/conversations/test-server-v2-{random.randint(0, 1000000)}",
            json={
                "config": {"chat": {"workspace": str(tmp_path)}},
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                    }
                ],
            },
        )
        assert response.status_code == 200
        assert _loaded_agent_files_var.get() is not leftover
        assert leftover == {"/conversation-a/AGENTS.md"}
    finally:
        _loaded_agent_files_var.reset(token)


def test_v2_command_work_is_awaited_without_an_earlier_user_message(
    v2_conv, client: FlaskClient
):
    """/pre-commit removes its own line, which may be the only user message."""
    with unittest.mock.patch(
        "gptme.tools.precommit.run_precommit_checks",
        return_value=(False, "ruff failed"),
    ):
        response = client.post(
            f"/api/v2/conversations/{v2_conv['conversation_id']}",
            json={"role": "user", "content": "/pre-commit"},
        )
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["responses"] == 1
    assert response.get_json()["awaiting_reply"] is True
