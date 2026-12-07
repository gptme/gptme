"""Saved per-conversation tool approval policy.

A conversation's ``chat.approval_policy`` is the durable answer to "may this
conversation's ordinary tool confirmations be skipped?". It survives later
turns, reconnects and server restarts until explicitly revoked, unlike the
ephemeral turn/count grant in ``ConversationSession.auto_confirm_count``.

The saved ``config.toml`` is the single source of truth: it is read at every
decision point instead of being cached on a session, so a session recreated
after a restart, or a sibling session, sees the same policy, and a revocation
is effective for the next tool that has not started yet.
"""

from __future__ import annotations

import logging

import tomllib

from ..dirs import get_logs_dir
from .session_models import SessionManager, ToolExecution, ToolStatus

logger = logging.getLogger(__name__)

POLICY_ASK = "ask"
POLICY_SESSION = "session"
APPROVAL_POLICIES = (POLICY_ASK, POLICY_SESSION)

# Provenance of an automatic approval on a pending tool.
SOURCE_TURN = "turn"
SOURCE_SESSION_POLICY = "session_policy"


def saved_approval_policy(conversation_id: str) -> str:
    """Return the conversation's saved policy, failing closed to ``"ask"``."""
    config_path = get_logs_dir() / conversation_id / "config.toml"
    try:
        with open(config_path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        return POLICY_ASK
    except (OSError, tomllib.TOMLDecodeError):
        logger.warning("Unreadable chat config for %s; asking", conversation_id)
        return POLICY_ASK
    chat = data.get("chat")
    policy = chat.get("approval_policy") if isinstance(chat, dict) else None
    return POLICY_SESSION if policy == POLICY_SESSION else POLICY_ASK


def session_policy_allows(conversation_id: str) -> bool:
    return saved_approval_policy(conversation_id) == POLICY_SESSION


def revoke_policy_approvals(conversation_id: str) -> list[ToolExecution]:
    """Return policy-approved tools that have not started to manual approval.

    Caller holds ``conversation_lock``. A tool already executing is not
    cancelled; turn grants are left alone because they were not given by the
    revoked policy.
    """
    revoked: list[ToolExecution] = []
    for session in SessionManager.get_sessions_for_conversation(conversation_id):
        for tool_id, tool in list(session.pending_tools.items()):
            if (
                tool.approval_source == SOURCE_SESSION_POLICY
                and tool.status == ToolStatus.PENDING
                and tool_id not in session._executing_tools
                and tool_id not in session.handled_tools
            ):
                tool.auto_confirm = False
                tool.approval_source = None
                revoked.append(tool)
    return revoked
