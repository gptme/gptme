"""Subagent startup modes record checkout trust for the child workspace (#5657)."""

from importlib import import_module
from unittest.mock import MagicMock

import pytest

from gptme.hooks.agents_md_inject import _session_checkout
from gptme.logmanager import Log
from gptme.message import CheckoutTrustMetadata, Message
from gptme.prompts.workspace import _trusted_checkout
from gptme.tools.subagent import execution


@pytest.mark.parametrize(
    ("context_mode", "context_window", "include"),
    [
        ("full", 0, None),
        ("selective", None, ["tools"]),
        ("selective", None, ["workspace"]),
        ("fork", None, None),
    ],
)
def test_startup_modes_record_checkout_trust(
    tmp_path, monkeypatch, context_mode, context_window, include
):
    chat_module = import_module("gptme.chat")
    import gptme.executor
    import gptme.prompts

    monkeypatch.setattr(
        gptme.executor, "prepare_execution_environment", lambda **kw: None
    )
    monkeypatch.setattr(execution, "_ensure_subagent_signal_tools_loaded", lambda: None)
    monkeypatch.setattr(execution, "get_tools", lambda: [])
    monkeypatch.setattr(execution, "_load_agent_memory", lambda profile: ("", None))
    monkeypatch.setattr(
        gptme.prompts, "prompt_gptme", lambda *a, **k: [Message("system", "id")]
    )
    monkeypatch.setattr(gptme.prompts, "prompt_tools", lambda *a, **k: [])
    chat = MagicMock()
    monkeypatch.setattr(chat_module, "chat", chat)

    parent_ws = tmp_path / "parent"
    child_ws = tmp_path / "child"
    for ws in (parent_ws, child_ws):
        (ws / ".git").mkdir(parents=True)
    parent_entry: CheckoutTrustMetadata = {"root": str(parent_ws), "owner": 0}
    fork_messages = [
        Message(
            "system",
            "parent",
            metadata={"checkout_trust": {str(parent_ws): parent_entry}},
        ),
        Message("user", "earlier turn"),
    ]

    execution._create_subagent_thread(
        "task",
        tmp_path / "log",
        "mock/child",
        context_mode,
        include,
        child_ws,
        context_window=context_window,
        fork_messages=fork_messages if context_mode == "fork" else None,
        parent_allow_hosts=None,
    )

    initial_msgs = chat.call_args.args[1]
    assert _session_checkout(Log(initial_msgs), child_ws) == _trusted_checkout(child_ws)
    if context_mode == "fork":
        # The parent's own entry is kept, and the parent log is not mutated.
        recorded = (initial_msgs[0].metadata or {})["checkout_trust"]
        assert recorded[str(parent_ws)] == parent_entry
        assert str(child_ws) not in (fork_messages[0].metadata or {})["checkout_trust"]


def test_existing_entry_is_not_replaced(tmp_path):
    entry: CheckoutTrustMetadata = {"root": str(tmp_path), "owner": 12345}
    msgs = [Message("system", "s", metadata={"checkout_trust": {str(tmp_path): entry}})]
    assert execution._record_checkout_trust(msgs, tmp_path) is msgs
