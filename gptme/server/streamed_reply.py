"""Save what a server step had streamed when the user stopped it.

The step's worker notices a stop only at its next token, and by then the user
may have sent another message. So the interrupt request saves the text itself,
in its place after the prompt.
"""

import logging
from contextvars import Context, copy_context
from dataclasses import dataclass, field

from ..llm.partial_reply import partial_reply
from ..logmanager import LogManager
from ..tools import ToolFormat
from .api_v2_common import InterruptedEvent, msg2dict
from .session_models import SessionManager

logger = logging.getLogger(__name__)


@dataclass
class StreamedReply:
    """The text that a running generation has sent to its clients."""

    branch: str
    model: str
    tool_format: ToolFormat
    chunks: list[str] = field(default_factory=list)
    # The worker's context: request threads do not have its tools loaded, and
    # without them a cut-off tool call looks like plain text.
    context: Context = field(default_factory=copy_context, repr=False)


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
