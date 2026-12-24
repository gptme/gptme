"""/rerun must parse native tool calls when the tool format is the model default.

A conversation created without an explicit tool_format runs its steps in the
model's default format (session_step.py: ``chat_config.tool_format or
model_meta.default_tool_format``), which is "tool" for local/test and most
OpenAI-compatible models. The step persists the assistant reply as
``@shell(call_id): {...}`` with ``metadata.tool_format == "tool"``. /rerun
parses with ``chat_config.tool_format`` (None) and falls back to the process
default ("markdown"), so it finds no tool calls.
"""

from uuid import uuid4

import pytest

pytest.importorskip("flask", reason="install server extras (-E server)")

from flask.testing import FlaskClient  # fmt: skip

pytestmark = [pytest.mark.timeout(30)]


@pytest.mark.parametrize("record_format", [True, False])
def test_rerun_native_call_with_model_default_tool_format(
    client: FlaskClient, manual_approval: None, record_format: bool
) -> None:
    from gptme.config import ChatConfig
    from gptme.llm.models import get_model
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2 import _resolve_prompt_tool_format

    cid = f"hunt-rerun-native-{uuid4().hex[:8]}"
    # Pin the model (default format "tool") but leave tool_format unset.
    r = client.put(
        f"/api/v2/conversations/{cid}",
        json={"prompt": "Test", "config": {"chat": {"model": "local/test"}}},
    )
    assert r.status_code == 200, r.get_json()
    session_id = r.get_json()["session_id"]

    manager = LogManager.load(cid, lock=False)
    chat_config = ChatConfig.from_logdir(manager.logdir)
    # Precondition: no explicit format, and the step/prompt resolve to "tool".
    assert chat_config.tool_format is None
    assert get_model("local/test").default_tool_format == "tool"
    assert _resolve_prompt_tool_format(chat_config) == "tool"

    manager.append(Message("user", "run it"))
    # What session_step persists for a native reply in this conversation.
    manager.append(
        Message(
            "assistant",
            '@shell(call_abc): {"command": "echo hi"}',
            # Older or client-appended replies carry no recorded format.
            metadata={"tool_format": "tool"} if record_format else {},
        )
    )

    r = client.post(
        f"/api/v2/conversations/{cid}/rerun", json={"session_id": session_id}
    )
    assert r.status_code == 200, r.get_json()
    assert len(r.get_json()["tool_ids"]) == 1
