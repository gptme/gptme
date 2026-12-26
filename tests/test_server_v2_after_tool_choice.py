"""What an approved or skipped tool call leaves for the rest of the turn."""

import time
import traceback
import uuid
from unittest import mock

import pytest

pytest.importorskip("flask")


def _tool_turn(client, action, probe=None):
    """One native tool call in a claude-sonnet conversation; returns the log and requests."""
    from gptme.logmanager import LogManager
    from gptme.server import session_step
    from gptme.server.api_v2_sessions import SessionManager

    cid = "t-" + uuid.uuid4().hex[:8]
    model = "anthropic/claude-sonnet-4-6"
    r = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "config": {"chat": {"tool_format": "tool", "model": model, "name": "x"}},
        },
    )
    sid, seen = r.json["session_id"], []

    def fake(msgs, *a, **k):
        seen.append(msgs)
        return iter(
            ['@shell(call_1): {"command": "echo hi"}\n' if len(seen) == 1 else "ok"]
        )

    def wait(cond):
        end = time.time() + 20
        while not cond():
            assert time.time() < end, "timed out"
            time.sleep(0.02)

    with (
        mock.patch.object(session_step, "_stream", fake),
        mock.patch.object(session_step, "assess_tool_risk", lambda *a, **k: None),
        mock.patch.object(
            session_step, "_compact_after_tool_results", probe or (lambda *a, **k: None)
        ),
    ):
        client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "auto_confirm": action == "auto"},
        )
        s = SessionManager.get_session(sid)
        assert s is not None
        if action != "auto":
            wait(lambda: s.pending_tools and not s.generating)
            r = client.post(
                f"/api/v2/conversations/{cid}/tool/confirm",
                json={
                    "session_id": sid,
                    "tool_id": next(iter(s.pending_tools)),
                    "action": action,
                },
            )
            assert r.status_code == 200
        wait(lambda: len(seen) > 1 and not s.generating)
    return LogManager.load(cid, lock=False).log.messages, seen


@pytest.mark.parametrize("action", ["auto", "confirm"])
def test_compaction_uses_conversation_model(client, action):
    from gptme.llm.models import get_default_model, get_model

    client.application.config["SERVER_DEFAULT_MODEL"] = get_model("openai/gpt-4")
    used = []
    _tool_turn(
        client,
        action,
        lambda *a, **k: used.append(getattr(get_default_model(), "full", None)),
    )
    assert used and set(used) == {"anthropic/claude-sonnet-4-6"}


@pytest.mark.parametrize("action", ["confirm", "skip"])
def test_tool_result_after_choice(client, action):
    log, _ = _tool_turn(client, action)
    results = [m.content for m in log if m.call_id == "call_1"]
    assert len(results) == 1
    assert "interrupted" not in results[0]
    assert ("chose not to execute" in results[0]) == (action == "skip")


@pytest.mark.parametrize("action", ["auto", "confirm"])
def test_failed_model_lookup_does_not_stop_a_tool(client, action):
    from gptme.llm.models import get_default_model, get_model

    client.application.config["SERVER_DEFAULT_MODEL"] = get_model("openai/gpt-4")
    used = []

    def probe(*a, **k):
        default = get_default_model()
        assert default is not None
        used.append(default)

    def lookup(model):
        # Fail in the tool thread only: the step resolves the model as well.
        if any(f.name == "execute_tool_thread" for f in traceback.extract_stack()):
            raise ConnectionError("catalog unreachable")
        return get_model(model)

    with mock.patch("gptme.llm.models.get_model", lookup):
        log, _ = _tool_turn(client, action, probe)

    assert any(m.call_id == "call_1" and "hi" in m.content for m in log)
    assert [m.full for m in used] == ["anthropic/claude-sonnet-4-6"]
    # Without approval the step's own model data stays in use.
    assert (used[0].provider == "unknown") == (action == "confirm")
