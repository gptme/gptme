"""Saved per-conversation tool approval policy.

A conversation's saved policy is the durable answer to "may this
conversation's ordinary tool confirmations be skipped?". It survives later
turns, reconnects and server restarts until explicitly revoked, unlike the
ephemeral turn/count grant in ``ConversationSession.auto_confirm_count``.

The grant is stored in a server-owned record outside the logs tree, written
only by the approval-policy endpoint. It is deliberately not kept in
``logs/<id>/config.toml``: with the default ``@log`` workspace that file is one
directory above the agent, so an accidental or injected config edit could grant
itself permanent approval. ``chat.approval_policy`` in a config is display-only;
the API overlays the server-owned value and decisions never read it.

This record is **not a security boundary** against a tool that deliberately
acts as the same user (the server user). Such a tool can compute the record
path, read the conversation nonce, and forge the JSON record; it can also
rewrite the installed gptme code that reads the record. Moving the record,
changing the nonce, or adding a key readable by the same tools does not isolate
it. Closing that residual requires running tools under a separate user or a
filesystem sandbox or container. gptme does not enable that by default, so
normal CLI and unsandboxed server tools keep the server user's access to the
conversation logs, config, this server state, and the installed server code.

``GPTME_SANDBOX`` does not close this residual. The ``bwrap``/``firejail``
backends wrap only the shell subprocess. With the default mounts, and while
the logdir and the state directory sit outside the workspace, that shell
cannot see the logdir nonce or this record (``GPTME_SANDBOX_RO_HOME=1``
exposes both read-only). File tools such as ``save``, ``append``, ``patch``,
and ``read`` run in the server process and accept absolute paths by default,
and so does the Python tool under those backends: the write tools and Python
can forge this record, and ``read`` can expose the nonce. The
``docker``/``wasmtime`` backends wrap only Python.

The record is read at every decision point instead of being cached on a
session, so a session recreated after a restart, or a sibling session, sees the
same policy, and a revocation is effective for the next tool that has not
started yet.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import tempfile
from pathlib import Path

from ..dirs import get_logs_dir, get_state_dir
from .session_models import SessionManager, ToolExecution, ToolStatus

logger = logging.getLogger(__name__)

POLICY_ASK = "ask"
POLICY_SESSION = "session"
APPROVAL_POLICIES = (POLICY_ASK, POLICY_SESSION)
NONCE_FILE = ".approval-nonce"

# Provenance of an automatic approval on a pending tool.
SOURCE_TURN = "turn"
SOURCE_SESSION_POLICY = "session_policy"
SOURCE_RISK_CLASS = "risk_class"


def _policy_path(conversation_id: str) -> Path:
    """Server-owned grant record for a conversation, outside the logs tree.

    Keyed by the logs root too, so servers with different ``GPTME_LOGS_HOME``
    never share a grant for the same conversation id.
    """
    logs_key = hashlib.sha256(
        str(get_logs_dir(create=False).resolve()).encode()
    ).hexdigest()[:16]
    return get_state_dir() / "server" / "approval-policies" / logs_key / conversation_id


def _conversation_identity(conversation_id: str, *, create: bool = False) -> dict:
    """Bind consent to this logdir, not a reusable conversation id.

    A random nonce in the logdir is removed with the conversation. The
    directory inode alone is not enough: filesystems such as ext4 hand a freed
    inode straight to the next directory. The inode still tells a copied or
    restored logdir, which carries the nonce, from the original. Both survive
    ordinary log and config writes.
    """
    logdir = get_logs_dir(create=False) / conversation_id
    stat = logdir.stat()
    if not (logdir / "conversation.jsonl").is_file():
        raise ValueError("Conversation has no log")
    nonce_path = logdir / NONCE_FILE
    if create:
        try:
            with open(nonce_path, "x", encoding="utf-8") as f:
                f.write(secrets.token_hex(16))
        except FileExistsError:
            pass
    # is_file() keeps a FIFO planted by a tool from blocking the read.
    if not nonce_path.is_file():
        raise FileNotFoundError(nonce_path)
    return {
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "nonce": nonce_path.read_text(encoding="utf-8"),
    }


def saved_approval_policy(conversation_id: str) -> str:
    """Return the conversation's saved policy, failing closed to ``"ask"``."""
    try:
        record = json.loads(_policy_path(conversation_id).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get(
            "conversation"
        ) != _conversation_identity(conversation_id):
            return POLICY_ASK
        policy = record.get("policy")
    except FileNotFoundError:
        return POLICY_ASK
    except (OSError, ValueError, RecursionError):
        logger.warning("Unreadable approval policy for %s; asking", conversation_id)
        return POLICY_ASK
    return POLICY_SESSION if policy == POLICY_SESSION else POLICY_ASK


def save_approval_policy(conversation_id: str, policy: str) -> None:
    """Persist a policy set through the endpoint. ``ask`` removes the grant.

    Caller holds ``conversation_lock``.
    """
    path = _policy_path(conversation_id)
    if policy != POLICY_SESSION:
        path.unlink(missing_ok=True)
        return
    identity = _conversation_identity(conversation_id, create=True)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"policy": POLICY_SESSION, "conversation": identity}, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def clear_approval_policy(conversation_id: str) -> None:
    """Drop any grant for an id that is deleted or (re)created."""
    try:
        _policy_path(conversation_id).unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not clear approval policy for %s", conversation_id)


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
