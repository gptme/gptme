"""Conservative admission for abandoned-conversation cleanup (not CRUD delete)."""

import json
import logging
from contextlib import nullcontext
from pathlib import Path

from ..prompt_queue import get_prompt_queue_path
from .conversations import ConversationMeta, remove_conversation_dir
from .locking import conversation_lifecycle_lock, unowned_conversation

logger = logging.getLogger(__name__)


def _eligible(logdir: Path, max_messages: int) -> bool:
    """Re-read authoritative history, not scan metadata, under deletion ownership."""
    queue = get_prompt_queue_path(logdir)
    if queue.exists() and queue.stat().st_size:
        return False
    if any(logdir.glob("branches/*.jsonl")):
        return False
    # A compacted view may be short while its lossless history is substantive.
    paths = [logdir / "conversation.jsonl", logdir / "lossless.jsonl"]
    paths.extend(logdir.glob("views/*.jsonl"))
    for path in paths:
        if not path.exists():
            continue
        count = 0
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                # Tolerant history readers may skip damage. Cleanup cannot:
                # a damaged record may be the only copy of user work.
                record = json.loads(line)
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("role"), str)
                    or not isinstance(record.get("content"), str)
                ):
                    return False
                count += 1
                if count > max_messages:
                    return False
    return (logdir / "conversation.jsonl").is_file()


def cleanup_conversation(
    conv: ConversationMeta, *, max_messages: int, delete: bool = False
) -> bool:
    """Return whether a candidate is still abandoned; optionally remove it.

    Busy, unreadable or changed candidates are protected. The stable lifecycle
    gate serializes startup/publication with final validation and removal. The
    lifetime lock is probed strictly, including same-process owners, and closed
    before rmtree so Windows can remove the lock file too. Discovery is advisory
    and does not create lifecycle gate files; deletion always revalidates under
    the gate, even when a previous scan reported the candidate as abandoned.
    """
    logdir = Path(conv.path).parent
    deleting = False
    try:
        gate = (
            conversation_lifecycle_lock(logdir, blocking=False)
            if delete
            else nullcontext()
        )
        with gate:
            if not logdir.is_dir():
                return False
            with unowned_conversation(logdir):
                if not _eligible(logdir, max_messages):
                    return False
            if delete:
                from ..util.cost_tracker import CostTracker, session_id_for_logdir

                # the id must be computed before removal: once a symlink is unlinked the path resolves differently
                cost_session_id = session_id_for_logdir(logdir)
                deleting = True
                remove_conversation_dir(logdir)
                CostTracker.end_session(cost_session_id)
            return True
    except (OSError, ValueError, RecursionError) as exc:
        if deleting:
            # Removal may already be partial. Do not disguise a failed deletion
            # as a candidate that was protected before any changes occurred.
            raise
        logger.debug("Cleanup protected %s: %s", conv.id, exc)
        return False


def delete_empty_conversation(conv_id: str, *, max_messages: int = 1) -> bool:
    """Delete only if the discovered conversation is still safe for cleanup."""
    from ..util.conversation_ids import conversation_id_lookup_error
    from .conversations import get_logs_dir

    # The chat exists already, so the stricter rule for naming a new one would
    # refuse a listed chat such as ``draft..notes``.
    if error := conversation_id_lookup_error(conv_id):
        raise ValueError(error)
    # Do not load metadata here: legacy ChatConfig loading creates a workspace
    # and can recreate a directory deleted since the discovery scan.
    conv = ConversationMeta(
        id=conv_id,
        name=conv_id,
        path=str(get_logs_dir() / conv_id / "conversation.jsonl"),
        created=0,
        modified=0,
        messages=0,
        branches=1,
        workspace="",
    )
    return cleanup_conversation(conv, max_messages=max_messages, delete=True)
