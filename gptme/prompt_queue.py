"""Durable queued prompts for active conversations."""

from __future__ import annotations

import importlib
import json
import logging
import os
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from .message import Message, MessageMetadata

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)

try:
    fcntl: Any = importlib.import_module("fcntl")
except ImportError:  # pragma: no cover
    fcntl = None


QUEUE_FILENAME = "prompt-queue.jsonl"
LOCK_FILENAME = ".prompt-queue.lock"


class PromptQueueError(ValueError):
    """A prompt cannot be queued as written (e.g. it is not valid UTF-8).

    ``parked`` counts the valid prompts of a rejected batch that were saved.
    """

    def __init__(self, message: str, *, parked: int = 0) -> None:
        super().__init__(message)
        self.parked = parked


def get_prompt_queue_path(logdir: Path) -> Path:
    return logdir / QUEUE_FILENAME


def _get_prompt_queue_lock_path(logdir: Path) -> Path:
    return logdir / LOCK_FILENAME


@contextmanager
def _prompt_queue_lock(logdir: Path) -> Iterator[None]:
    from .logmanager.locking import conversation_lifecycle_lock

    # All queue operations share cleanup's outer gate, including drains whose
    # initial exists() check may precede deletion. Never recreate a deleted chat.
    with conversation_lifecycle_lock(logdir):
        if not logdir.is_dir():
            raise FileNotFoundError(f"Conversation no longer exists: {logdir}")
        lock_path = _get_prompt_queue_lock_path(logdir)
        with lock_path.open("a+", encoding="utf-8") as fd:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)


_QUEUE_ROLES = {"user", "system", "assistant"}


def _record_from_message(message: Message) -> dict | None:
    """Serialize a queued message for durable storage."""
    content = str(message.content).strip()
    if not content:
        return None
    record: dict = {
        "content": content,
        "queued_at": datetime.now(timezone.utc).isoformat(),
    }
    if message.role in _QUEUE_ROLES and message.role != "user":
        record["role"] = message.role
    metadata = message.metadata or {}
    skill_invocation_id = metadata.get("skill_invocation_id")
    if isinstance(skill_invocation_id, str) and skill_invocation_id.strip():
        record["skill_invocation_id"] = skill_invocation_id
    if metadata.get("steer") is True:
        record["steer"] = True
    for key in (
        "branch",
        "client_id",
        "peer_sender",
        "peer_sender_pid",
        "peer_message_id",
        "peer_sender_logdir",
    ):
        value = metadata.get(key)
        if value is not None:
            record[key] = value
    return record


def _message_from_record(record: dict) -> Message | None:
    """Rebuild a queued message, defaulting unknown roles to user."""
    content = str(record.get("content", "")).strip()
    if not content:
        return None
    role = record.get("role", "user")
    if not isinstance(role, str) or role not in _QUEUE_ROLES:
        role = "user"
    metadata: dict[str, Any] = {}
    skill_invocation_id = record.get("skill_invocation_id")
    if isinstance(skill_invocation_id, str) and skill_invocation_id.strip():
        metadata = {"skill_invocation_id": skill_invocation_id}
    for key in (
        "branch",
        "client_id",
        "peer_sender",
        "peer_message_id",
        "peer_sender_logdir",
    ):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            metadata[key] = value
    pid = record.get("peer_sender_pid")
    if type(pid) is int and pid > 0:
        metadata["peer_sender_pid"] = pid
    if record.get("steer") is True:
        metadata["steer"] = True
    return Message(
        cast(Literal["system", "user", "assistant"], role),
        content,
        quiet=True,
        metadata=cast(MessageMetadata, metadata) if metadata else None,
    )


def requeue_prompts(
    logdir: Path, messages: list[Message], *, prepend: bool = True
) -> int:
    """Write in-memory queued prompts back to disk without executing them.

    Interactive exhaustion parks remaining intent here so the chat loop can
    return control without discarding work or immediately retrying under a
    fresh budget. Prepend keeps already-drained FIFO order ahead of prompts
    that were still on disk.
    """
    records = [
        record
        for message in messages
        if (record := _record_from_message(message)) is not None
    ]
    if not records:
        return 0

    queue_path = get_prompt_queue_path(logdir)
    # Park what is encodable and report the rest afterwards: a drained batch is
    # only on disk again once written, so one undeliverable record must not
    # drop its valid siblings. JSON's ASCII escapes would otherwise hide
    # surrogates, so check the UTF-8 encoding explicitly, as queue_prompt does.
    deliverable: list[dict[str, Any]] = []
    first_error: UnicodeEncodeError | None = None
    for record in records:
        try:
            json.dumps(record, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError as error:
            first_error = first_error or error
        else:
            deliverable.append(record)
    new_lines = [json.dumps(record) for record in deliverable]
    if new_lines:
        _write_parked_lines(logdir, queue_path, new_lines, prepend)
    if first_error is not None:
        rejected = len(records) - len(deliverable)
        # Same typed rejection as queue_prompt so HTTP callers get 400, not 500.
        raise PromptQueueError(
            f"Prompt content is not encodable as UTF-8 ({rejected} of "
            f"{len(records)} rejected, {len(deliverable)} parked): {first_error}",
            parked=len(deliverable),
        ) from first_error
    return len(records)


def park_prompts(logdir: Path, messages: list[Message], *, prepend: bool = True) -> int:
    """``requeue_prompts`` for the chat loop, which has no caller to reject to.

    Encodable prompts are parked as usual; unencodable ones are reported and
    dropped, since no later write could encode them either. Returns the number
    parked. The caller must clear its in-memory copies whenever this returns:
    keeping them would run the parked prompts again once the queue is drained.
    """
    try:
        return requeue_prompts(logdir, messages, prepend=prepend)
    except PromptQueueError as error:
        logger.error("Dropped queued prompt(s): %s", error)
        return error.parked


def _write_parked_lines(
    logdir: Path, queue_path: Path, new_lines: list[str], prepend: bool
) -> None:
    with _prompt_queue_lock(logdir):
        existing: list[str] = []
        if queue_path.exists():
            existing = [
                line
                for line in queue_path.read_text(
                    encoding="utf-8", errors="surrogateescape"
                ).split("\n")
                if line.strip()
            ]
        lines = new_lines + existing if prepend else existing + new_lines
        _replace_queue(logdir, queue_path, lines)


def _replace_queue(logdir: Path, queue_path: Path, lines: list[str]) -> None:
    """Publish only a complete replacement of the queue file.

    ENOSPC while rewriting must not truncate prompts that were already durable.
    The caller holds the queue lock across staging and rename so concurrent
    appenders stay ordered.
    """
    fd, name = tempfile.mkstemp(prefix=".prompt-queue-", dir=logdir)
    staged = Path(name)
    try:
        os.close(fd)
        staged.write_text(
            "\n".join(lines) + "\n", encoding="utf-8", errors="surrogateescape"
        )
        staged.replace(queue_path)
    finally:
        staged.unlink(missing_ok=True)


def queue_prompt(
    logdir: Path,
    content: str,
    *,
    steer: bool = False,
    skill_invocation_id: str | None = None,
    branch: str = "main",
    peer_sender: str | None = None,
    peer_sender_pid: int | None = None,
    peer_message_id: str | None = None,
    peer_sender_logdir: str | None = None,
    client_id: str | None = None,
) -> None:
    """Append a prompt to a conversation queue.

    Args:
        steer: Mark as a steering message for mid-turn injection via the STEP_PRE
            hook.  Regular (non-steer) prompts are drained between turns; steer
            prompts are drained at each STEP_PRE checkpoint so the next LLM call
            in the same turn sees them immediately.
        skill_invocation_id: Correlate a queued skill prompt with its invocation.
        branch: Target conversation branch. Legacy records target main.
        peer_sender: Sender conversation ID; local provenance, not authentication.
        peer_sender_pid: Sender process ID.
        peer_message_id: Correlation nonce for this peer message.
        peer_sender_logdir: Optional sender conversation directory.
        client_id: The sender's id for this prompt, so that one sent again can be
            recognised while it is still queued (see ``client_id_is_queued``).
    """
    queue_path = get_prompt_queue_path(logdir)
    record: dict = {
        "content": content,
        "queued_at": datetime.now(timezone.utc).isoformat(),
    }
    if steer:
        record["steer"] = True
    if skill_invocation_id is not None:
        record["skill_invocation_id"] = skill_invocation_id

    if branch != "main":
        record["branch"] = branch
    if client_id is not None:
        record["client_id"] = client_id
    if peer_sender is not None:
        record["peer_sender"] = peer_sender
    if peer_sender_pid is not None:
        record["peer_sender_pid"] = peer_sender_pid
    if peer_message_id is not None:
        record["peer_message_id"] = peer_message_id
    if peer_sender_logdir is not None:
        record["peer_sender_logdir"] = peer_sender_logdir

    try:
        json.dumps(record, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as error:
        # JSON escapes such as "\\udcff" decode to lone surrogates, which strict
        # UTF-8 encoding rejects. Reject the prompt here with a typed error so
        # HTTP callers can answer 400 instead of surfacing an unhandled 500.
        raise PromptQueueError(
            f"Prompt content is not encodable as UTF-8: {error}"
        ) from error
    with _prompt_queue_lock(logdir), queue_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _has_client_id(line: str, client_id: str, branch: str) -> bool:
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(record, dict)
        and record.get("client_id") == client_id
        and record.get("branch", "main") == branch
    )


def client_id_is_queued(logdir: Path, client_id: str, *, branch: str = "main") -> bool:
    """Whether a prompt queued with this ``client_id`` still waits in the queue.

    The queue is on disk, so this holds across a server restart, unlike a cache
    kept in the process.
    """
    queue_path = get_prompt_queue_path(logdir)
    with _prompt_queue_lock(logdir):
        try:
            text = queue_path.read_text(encoding="utf-8", errors="surrogateescape")
        except FileNotFoundError:
            return False
    return any(_has_client_id(line, client_id, branch) for line in text.split("\n"))


def withdraw_queued_client_id(
    logdir: Path, client_id: str, *, branch: str = "main"
) -> bool:
    """Take a prompt queued with this ``client_id`` back out of the queue.

    Returns False when it is not there, for example because a turn just took it.
    """
    queue_path = get_prompt_queue_path(logdir)
    with _prompt_queue_lock(logdir):
        try:
            text = queue_path.read_text(encoding="utf-8", errors="surrogateescape")
        except FileNotFoundError:
            return False
        lines = [line for line in text.split("\n") if line.strip()]
        remaining = [x for x in lines if not _has_client_id(x, client_id, branch)]
        if len(remaining) == len(lines):
            return False
        if remaining:
            _replace_queue(logdir, queue_path, remaining)
        else:
            queue_path.unlink(missing_ok=True)
        return True


def drain_prompt_queue(
    logdir: Path, max_items: int | None = None, *, branch: str = "main"
) -> list[Message]:
    """Drain regular prompts for branch, leaving steer and other branches queued.

    Legacy records without a branch target main. Excess prompts remain in FIFO
    order when ``max_items`` is set.
    """
    return _drain_prompts(logdir, max_items, branch=branch, kind="regular")


def drain_steer_prompts(
    logdir: Path, max_items: int | None = None, *, branch: str = "main"
) -> list[Message]:
    """Drain steer prompts for branch at a mid-turn checkpoint.

    Regular prompts, other branches, and excess prompts remain queued.
    """
    return _drain_prompts(logdir, max_items, branch=branch, kind="steer")


_stranded_steers: dict[tuple[str, str], list[Message]] = {}
_stranded_steers_lock = threading.Lock()


def _stranded_dir_key(logdir: Path) -> str:
    """One key per conversation dir, whether reached through a symlink or not."""
    return os.path.realpath(logdir)


def _take_stranded_steers(logdir: Path, branch: str) -> list[Message]:
    with _stranded_steers_lock:
        return _stranded_steers.pop((_stranded_dir_key(logdir), branch), [])


def has_stranded_steers(logdir: Path, branch: str) -> bool:
    """Whether steers held in memory (a failed requeue) await delivery."""
    with _stranded_steers_lock:
        return bool(_stranded_steers.get((_stranded_dir_key(logdir), branch)))


def discard_stranded_steers(logdir: Path) -> None:
    """Forget in-memory steers for a deleted conversation (every branch)."""
    with _stranded_steers_lock:
        dir_key = _stranded_dir_key(logdir)
        for key in [k for k in _stranded_steers if k[0] == dir_key]:
            del _stranded_steers[key]


def message_in_transcript(logdir: Path, branch: str, message: Message) -> bool:
    """Whether ``message`` is already persisted in the branch transcript.

    An append can raise after the transcript write succeeded (the event log or a
    notification failed afterwards). Requeuing such a message would deliver it
    twice. Any failure to read the transcript counts as "not persisted".
    """
    try:
        from .logmanager import LogManager

        manager = LogManager.load(logdir, branch=branch, lock=False)
        return any(
            m.role == message.role
            and m.content == message.content
            and m.timestamp == message.timestamp
            for m in manager.log.messages
        )
    except Exception:
        logger.exception("Could not check the transcript for a steer prompt")
        return False


def client_id_in_transcript(
    logdir: Path, client_id: str, *, branch: str = "main"
) -> bool:
    """Whether a prompt queued with this ``client_id`` was already delivered.

    Reads the full history: a turn compacted out of the active view was still
    delivered and must not be queued again.
    """
    try:
        from .logmanager import LogManager

        manager = LogManager.load(logdir, branch=branch, lock=False)
        return any(
            (m.metadata or {}).get("client_id") == client_id
            for m in manager.history_log.messages
        )
    except Exception:
        logger.exception("Could not look for a prompt sent again in the transcript")
        return False


def append_steer_prompts(
    logdir: Path, append: Callable[[Message], object], *, branch: str = "main"
) -> int:
    """Drain steer prompts for branch and pass each to ``append``.

    If ``append`` raises (e.g. the transcript write hits ENOSPC), the message it
    failed on and every later one go back to the front of the queue before the
    error propagates, so an accepted steer is never in neither place. A message
    that the failed ``append`` had already persisted is not requeued, so it is
    not delivered twice. If the requeue itself fails (the disk is still full),
    the undelivered steers are kept in process memory and delivered first by the
    next call for the same conversation branch.
    """
    # Drain first: if it raises, the in-memory steers stay held for the next call.
    from_disk = drain_steer_prompts(logdir, branch=branch)
    drained = _take_stranded_steers(logdir, branch) + from_disk
    for index, message in enumerate(drained):
        try:
            append(message)
        except BaseException:
            undelivered = drained[index:]
            if message_in_transcript(logdir, branch, message):
                undelivered = drained[index + 1 :]
            if undelivered:
                try:
                    requeue_prompts(logdir, undelivered, prepend=True)
                except Exception:
                    logger.exception(
                        "Failed to requeue undelivered steer prompts; holding in memory"
                    )
                    with _stranded_steers_lock:
                        _stranded_steers.setdefault(
                            (_stranded_dir_key(logdir), branch), []
                        )[0:0] = undelivered
            raise
    return len(drained)


def drain_peer_prompts(logdir: Path, *, branch: str = "main") -> list[Message]:
    """Drain only peer messages for branch, whether regular or steering.

    Automatic peer wakes must not execute unrelated queued user/skill commands.
    Peer provenance is same-user local metadata, not authenticated identity.
    """
    return _drain_prompts(logdir, None, branch=branch, kind="peer")


def _drain_prompts(
    logdir: Path,
    max_items: int | None,
    *,
    branch: str,
    kind: Literal["regular", "steer", "peer"],
) -> list[Message]:
    queue_path = get_prompt_queue_path(logdir)
    if not queue_path.exists():
        return []

    with _prompt_queue_lock(logdir):
        if not queue_path.exists():
            return []

        # JSONL: str.splitlines() would also split on U+2028/U+2029/U+0085,
        # which are valid unescaped inside JSON strings.
        lines = queue_path.read_text(encoding="utf-8", errors="surrogateescape").split(
            "\n"
        )
        drained: list[Message] = []
        remaining: list[str] = []
        for line in lines:
            if not line.strip():
                continue
            if max_items is not None and len(drained) >= max_items:
                remaining.append(line)
                continue
            try:
                record = json.loads(line)
                # Lone surrogates make a line corrupt, so keep it rather than
                # drain it. They come from undecodable bytes (surrogateescape
                # read) or from JSON escapes such as "\udcff" in an ASCII line;
                # encoding the decoded record catches both.
                json.dumps(record, ensure_ascii=False).encode("utf-8")
            except (ValueError, RecursionError):
                logger.warning("Skipping malformed queued prompt in %s", queue_path)
                remaining.append(line)
                continue
            if not isinstance(record, dict):
                remaining.append(line)
                continue
            # Never consume another branch's intent, including on a peer wake.
            if record.get("branch", "main") != branch:
                remaining.append(line)
                continue
            steer = record.get("steer") is True
            if kind == "peer":
                sender = record.get("peer_sender")
                matches = isinstance(sender, str) and bool(sender.strip())
            else:
                matches = (
                    steer
                    if kind == "steer"
                    else not steer and not record.get("peer_sender")
                )
            if not matches:
                remaining.append(line)
                continue
            message = _message_from_record(record)
            if message is None:
                logger.warning("Skipping empty queued prompt in %s", queue_path)
                continue
            drained.append(message)

        if remaining:
            _replace_queue(logdir, queue_path, remaining)
        else:
            queue_path.unlink(missing_ok=True)
        return drained
