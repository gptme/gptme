"""Save the text of a reply that was stopped or broke off."""

import logging
from contextvars import Context, copy_context
from dataclasses import dataclass, field

from ..constants import LLM_REQUEST_FAILED_PREFIX
from ..llm import is_llm_reply_error
from ..llm._degeneration import DegenerationDetected
from ..llm.partial_reply import partial_reply
from ..logmanager import LogManager
from ..message import Message
from ..tools import ToolFormat
from .api_v2_common import InterruptedEvent, MessageDict, msg2dict
from .session_models import ConversationSession, SessionManager

logger = logging.getLogger(__name__)


@dataclass
class StreamedReply:
    """The text that a running generation has sent to its clients."""

    branch: str
    model: str
    tool_format: ToolFormat
    chunks: list[str] = field(default_factory=list)
    # The attempt that sent ``chunks`` broke off. They stay until the next one has
    # text, so that a stop during the wait can still save them.
    superseded: bool = False
    # The worker's context: request threads do not have its tools loaded, and
    # without them a cut-off tool call looks like plain text.
    context: Context = field(default_factory=copy_context, repr=False)

    def add(self, text: str) -> None:
        if self.superseded:
            self.chunks.clear()
            self.superseded = False
        self.chunks.append(text)


def interrupted_event(conversation_id: str) -> InterruptedEvent:
    """Save the replies that a stop cut off and build the event for clients.

    Caller holds ``conversation_lock`` and has already revoked the steps, so no
    worker can still commit its complete reply.
    """
    event: InterruptedEvent = {"type": "interrupted"}
    for session in SessionManager.get_sessions_for_conversation(conversation_id):
        with session.step_lock:
            if not session.interrupted:
                continue
            streamed, session.streamed_reply = session.streamed_reply, None
        if streamed is None:
            continue
        try:
            message = streamed.context.run(
                partial_reply,
                "".join(streamed.chunks),
                streamed.tool_format,
                {"model": streamed.model},
            )
            if message is None:
                continue
            manager = LogManager.load(
                conversation_id, branch=streamed.branch, lock=False
            )
            message = manager.append(message)
            event["message"] = msg2dict(message, manager.workspace, manager.logdir)
        except Exception:
            logger.exception("Failed to keep the interrupted reply")
    return event


def save_broken_off_reply(
    manager: LogManager,
    session: ConversationSession,
    step_seq: int,
    text: str,
    error: Exception,
) -> MessageDict | None:
    """Save the text that arrived before ``error``, for the error event.

    Called by the worker, which holds ``conversation_lock``.
    """
    # Not for a fault in our own code, nor for text that only repeats itself.
    if not is_llm_reply_error(error) or isinstance(error, DegenerationDetected):
        return None
    with session.step_lock:
        # A stop that came first has saved the text already.
        if session.interrupted or session.step_seq != step_seq:
            return None
        streamed, session.streamed_reply = session.streamed_reply, None
    if streamed is None:
        return None
    message = partial_reply(text, streamed.tool_format, {"model": streamed.model})
    if message is None:
        return None
    message = manager.append(message)
    # Retry goes on from here, and some models refuse a history that ends with
    # their own reply. The error itself is for the user only.
    marker = manager.append(
        Message(
            "system",
            f"{LLM_REQUEST_FAILED_PREFIX} the reply above broke off.",
            hide=True,
        )
    )
    # Retry compares the rows after the prompt, so clients need this one too.
    SessionManager.add_event(
        manager.chat_id,
        {
            "type": "message_added",
            "message": msg2dict(marker, manager.workspace, manager.logdir),
        },
    )
    return msg2dict(message, manager.workspace, manager.logdir)
