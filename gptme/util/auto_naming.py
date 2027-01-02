"""Unified auto-naming system for conversations."""

from __future__ import annotations

import logging
import re
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..message import Message
from ..telemetry import trace_function
from .generate_name import generate_name

if TYPE_CHECKING:
    from ..config import ChatConfig

logger = logging.getLogger(__name__)

NamingStrategy = Literal["random", "llm", "auto"]

# While a conversation has no name, each of its first assistant messages is a
# chance to name it.
MAX_ASSISTANT_MSGS_FOR_NAMING = 3
# After that, the first reply to a new request is one more chance, up to this many
# requests. Tool steps use up the first window within a single turn.
MAX_REQUESTS_FOR_NAMING = 5
# Shorter messages ("yes", "go on") neither open a chance nor say what the topic is.
MIN_REQUEST_LENGTH = 20


def _user_requests(messages: list[Message]) -> list[int]:
    """Indices of the messages a person wrote, without harness nudges."""
    from ..tools.complete import _is_harness_user_message

    return [
        i
        for i, m in enumerate(messages)
        if m.role == "user" and not _is_harness_user_message(m)
    ]


def in_naming_window(messages: list[Message]) -> bool:
    """Whether an unnamed conversation should get a naming attempt now.

    Cheap, so callers can check before spawning threads or doing I/O.
    """
    replies = sum(1 for m in messages if m.role == "assistant")
    if replies <= MAX_ASSISTANT_MSGS_FOR_NAMING:
        return replies > 0
    requests = _user_requests(messages)
    if not requests or len(messages[requests[-1]].content.strip()) < MIN_REQUEST_LENGTH:
        return False
    substantive = [
        i for i in requests if len(messages[i].content.strip()) >= MIN_REQUEST_LENGTH
    ]
    replies_since = sum(1 for m in messages[requests[-1] :] if m.role == "assistant")
    return replies_since == 1 and len(substantive) <= MAX_REQUESTS_FOR_NAMING


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text[:limit] + "..." if len(text) > limit else text


_CONTEXT_LABEL = re.compile(
    r"^(?:User's original request|User later|Assistant(?: \(background only\))?): ",
    re.MULTILINE,
)


def _naming_context(messages: list[Message]) -> str:
    """What the title is made from: the user's own words first.

    Tool output is left out, and of the assistant only the first reply to the
    latest request (not to a "yes, go on") is used. Later steps describe a subtask, not the conversation.
    """
    turns = [m for m in messages if not (m.metadata or {}).get("context_only")]
    requests = _user_requests(turns)
    if not requests:
        replies = [m for m in turns if m.role == "assistant"]
        return f"Assistant: {_clip(replies[0].content, 200)}\n" if replies else ""

    context = f"User's original request: {_clip(turns[requests[0]].content, 600)}\n"
    later = [
        i for i in requests[1:] if len(turns[i].content.strip()) >= MIN_REQUEST_LENGTH
    ]
    for i in later[-3:]:
        context += f"User later: {_clip(turns[i].content, 300)}\n"
    reply = next(
        (m for m in turns[(later or requests[:1])[-1] :] if m.role == "assistant"), None
    )
    if reply:
        context += f"Assistant (background only): {_clip(reply.content, 200)}\n"
    return context


def generate_conversation_name(
    strategy: NamingStrategy = "auto",
    messages: list[Message] | None = None,
    model: str | None = None,
    dash_separated: bool = False,
    existing_names: set[str] | None = None,
    max_attempts: int = 3,
) -> str | None:
    """Generate a conversation name using the specified strategy.

    Returns None if strategy is "llm" and LLM fails to generate a name
    (insufficient context, etc.). This allows callers to retry on subsequent
    turns when more context is available.
    """
    # Determine strategy
    if strategy == "auto":
        strategy = "llm" if messages and model and len(messages) > 1 else "random"

    for attempt in range(max_attempts):
        if strategy == "random":
            name = generate_name()
        elif strategy == "llm":
            # Don't fall back to random - return None so caller can retry
            # on subsequent turns when more context is available
            name = _generate_llm_name(messages, model, dash_separated)
            if not name:
                logger.debug(
                    "LLM naming failed, returning None to allow retry on next turn"
                )
                return None
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        if existing_names is None or name not in existing_names:
            return name

        logger.debug(f"Name '{name}' exists, retrying (attempt {attempt + 1})")

    # Final fallback with timestamp
    timestamp = datetime.now(tz=timezone.utc).strftime("%H%M%S")
    return f"{name}-{timestamp}"


def generate_conversation_id(name: str | None, logs_dir: Path) -> str:
    """Generate a conversation ID for CLI usage with date prefix."""
    datestr = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")

    if name == "random":
        name = None
    if name and _starts_with_date(name):
        return name

    # Get existing names for uniqueness
    existing_names = {path.name for path in logs_dir.iterdir() if path.is_dir()}

    if not name:
        name = generate_conversation_name(
            strategy="random", existing_names=existing_names
        )

    # Ensure uniqueness
    full_id = f"{datestr}-{name}"
    attempt = 2
    while (logs_dir / full_id).exists():
        full_id = f"{datestr}-{name}-{attempt}"
        attempt += 1
        if attempt > 100:  # Safety valve
            timestamp = datetime.now(tz=timezone.utc).strftime("%H%M%S")
            full_id = f"{datestr}-{name}-{timestamp}"
            break

    return full_id


def _generate_llm_name(
    messages: list[Message] | None, model: str | None, dash_separated: bool = False
) -> str | None:
    """Generate an LLM-based contextual name."""
    if not messages or not model:
        return None

    try:
        from ..llm.models import ModelMeta
        from .summary import complete_summary

        # Handle case where model is already a ModelMeta object
        if isinstance(model, ModelMeta):
            model = model.full

        context = _naming_context(messages)

        if not context.strip():
            logger.debug("no context for auto-name")
            return None

        # Check if context has enough substance for meaningful naming
        # Strip role prefixes and check actual content length
        content_only = _CONTEXT_LABEL.sub("", context).strip()
        min_context_length = (
            50  # Minimum characters needed for LLM to generate meaningful title
        )
        if len(content_only) < min_context_length:
            logger.info(
                f"Context too short for LLM naming ({len(content_only)} chars < {min_context_length}), "
                "using random name fallback"
            )
            return None

        # Sentinel string for when LLM cannot generate a meaningful title
        no_name_sentinel = "NO_NAME"

        # Create prompt based on format
        if dash_separated:
            prompt = f"""Generate a descriptive name for this conversation.

The name should be 3-6 words describing the conversation, separated by dashes. Examples:
- install-llama
- implement-game-of-life
- debug-python-script

Name the user's overall goal, starting with the distinctive project or subject. A single step, tool or lookup on the way there is not the topic. Avoid using names that are too generic or too specific.

CRITICAL RULES:
- Output ONLY the name itself, nothing else
- If there is truly insufficient context to generate a meaningful name, return exactly "{no_name_sentinel}" (nothing else)
- NEVER explain, apologize, or return error messages

Conversation:
{context}"""
        else:
            prompt = f"""Your task: Create a 2-4 word title for this conversation.

Rules:
- Respond with ONLY the title, nothing else
- Maximum 4 words
- Name the user's overall goal, starting with the distinctive project or subject if there is one
- A single step, tool or lookup on the way there is not the topic
- Leave out passwords, keys, addresses, people's names and other private details
- If there is truly insufficient context to generate a meaningful title, return exactly "{no_name_sentinel}" (nothing else)
- NEVER explain, apologize, or return error messages

Examples of GOOD titles:
- "Python debugging help"
- "Birdwatch app login"
- "Quick greeting"

Conversation:
{context}"""

        response = complete_summary(
            [
                Message("system", "Generate concise conversation titles."),
                Message("user", prompt),
            ],
            model,
        )

        # Strip think tags (Claude models may use these)
        response = response.strip()
        think_end = response.find("</think>")
        if think_end != -1:
            # Remove everything before and including </think>
            response = response[think_end + len("</think>") :]
        elif "<think>" in response:
            # Incomplete think tag, skip this response
            logger.debug("Incomplete think tag in response, skipping")
            return None

        name = response.strip().strip('"').strip("'").split("\n")[0][:50]
        if name:
            # Check for explicit sentinel indicating LLM couldn't generate name
            if name.upper() == no_name_sentinel:
                logger.debug("LLM indicated insufficient context for naming (NO_NAME)")
                return None
            # Validate that the response is a proper title, not an error message
            # (fallback safety net for models that don't follow sentinel instruction)
            if _is_invalid_title(name):
                logger.debug(f"LLM returned invalid title: {name}")
                return None
            return name

    except Exception as e:
        # The chat works without a name, so this is not worth a warning
        logger.debug(f"LLM naming failed: {e}")

    return None


def _is_invalid_title(name: str) -> bool:
    """Check if the generated title looks like an error message or explanation.

    Returns True if the title should be rejected.
    """
    # Reject empty or whitespace-only titles
    if not name or not name.strip():
        return True

    name_lower = name.lower()

    # Reject error-like patterns
    error_patterns = [
        "conversation content missing",
        "missing conversation",
        "content missing",
        "no conversation",
        "unable to",
        "cannot generate",
        "i don't have",
        "i cannot",
        "i'm sorry",
        "sorry,",
        "unfortunately",
        "not enough",
        "insufficient",
        "no information",
        "no context",
        "empty conversation",
        "missing details",
        "details missing",
        "conversation details",
        "n/a",
        "not applicable",
        "not available",
        "title:",  # Model repeating the prompt
        "name:",  # Model repeating the prompt
    ]

    for pattern in error_patterns:
        if pattern in name_lower:
            return True

    # Reject if it starts with common explanation prefixes
    explanation_prefixes = [
        "i ",
        "the conversation ",
        "this conversation ",
        "based on ",
        "here is ",
        "here's ",
    ]

    for prefix in explanation_prefixes:
        if name_lower.startswith(prefix):
            return True

    # Reject if it's too long to be a proper title (likely an explanation)
    return len(name.split()) > 8


def _starts_with_date(name: str) -> bool:
    """Check if name starts with a date in YYYY-MM-DD format."""
    try:
        datetime.strptime(name[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return True
    except (ValueError, IndexError):
        return False


# Backwards compatibility functions
def auto_generate_display_name(messages: list[Message], model: str) -> str | None:
    """Generate a display name for the conversation based on the messages."""
    return generate_conversation_name(strategy="llm", messages=messages, model=model)


def _has_unsaved_title(config: ChatConfig) -> bool:
    """Whether the config holds a name or pin that was chosen but not saved yet."""
    saved = getattr(config, "_title", None)
    # A config.toml can hold an empty name, which the saved title reads as None.
    return config._title_change is not None or (config.name or None) != (
        saved.name if saved is not None else None
    )


def try_auto_name(
    config: ChatConfig,
    messages: list[Message],
    model: str,
    save_lock: AbstractContextManager | None = None,
) -> str | None:
    """Try to auto-generate a conversation name, updating config on success.

    Checks conditions (:func:`in_naming_window`, no existing name) before
    calling the LLM. Returns the generated name or None.

    Used by both CLI (chat.py) and server (session_step.py), each in a
    background thread, to avoid duplicating naming logic. The server passes the
    lock under which it changes and deletes conversations as ``save_lock``; it is
    held to save the name, not during the LLM call.
    """
    # Never overwrite an unsaved name or pin choice, including an explicit clear.
    if _has_unsaved_title(config):
        return None
    title = getattr(config, "_title", None)
    # A rename, pin or undo while the name is generated makes it stale, also when
    # the conversation is unnamed again by then.
    logdir = getattr(config, "_logdir", None)
    if logdir and Path(logdir).exists():
        # Refresh every saved snapshot before generation, including unnamed ones:
        # an outside rename followed by a clear may have advanced the revision.
        try:
            from ..config import ChatConfig as _ChatConfig

            title = _ChatConfig.from_logdir(Path(logdir), create_workspace=False).title
            config.name = title.name
            config._title = title
        except Exception:
            logger.debug("Could not read the title before naming", exc_info=True)
    if config.name or (title is not None and title.pinned):
        return None
    revision = title.revision if title is not None else None

    if not in_naming_window(messages):
        return None

    try:
        display_name = auto_generate_display_name(messages, model)
        if display_name:
            if logdir:
                from ..config import ChatConfig as _ChatConfig
                from ..config.chat import chat_config_lock

                with save_lock or nullcontext():
                    if not Path(logdir).exists():
                        logger.debug("Conversation was deleted while being named")
                        return None
                    with chat_config_lock(Path(logdir)):
                        # The caller may have renamed or pinned this same config
                        # while the name was generated or while this waited.
                        if _has_unsaved_title(config):
                            return None
                        current = _ChatConfig.from_logdir(Path(logdir))
                        if (
                            current.name
                            or current.title.pinned
                            or (
                                revision is not None
                                and current.title.revision != revision
                            )
                        ):
                            logger.debug(
                                "Conversation was named concurrently; keeping it"
                            )
                            # Discard this result, not future attempts made with
                            # the same config after an outside rename or pin.
                            config.name = current.name
                            config._title = current.title
                            return None
                        # Write only the name. The caller read its config before the
                        # LLM call, so saving that copy would revert any setting
                        # changed since (model, tools, ...).
                        current.set_title(display_name, origin="auto", pinned=False)
                        current.save()
                config.name = display_name
                config._title = current.title
            elif _has_unsaved_title(config):
                return None
            else:
                config.set_title(display_name, origin="auto", pinned=False)
                config.save()
            logger.info(f"Auto-generated conversation name: {display_name}")
            return display_name
        logger.debug("Auto-naming returned no result, will retry on next message")
        return None
    except Exception:
        logger.warning("Failed to auto-generate name", exc_info=True)
        return None


@trace_function(
    name="auto_naming.generate_llm_name", attributes={"component": "auto_naming"}
)
def generate_llm_name(messages: list[Message]) -> str:
    """Generate a dash-separated LLM name for conversation renaming.

    Unlike auto_generate_display_name, this function always returns a string
    because it's used for explicit renaming where a name is required.
    Falls back to random name if LLM naming fails.
    """
    try:
        from ..llm.models import get_default_model

        model = get_default_model()
        if model:
            name = generate_conversation_name(
                strategy="llm", messages=messages, model=model.full, dash_separated=True
            )
            if name:
                return name
    except Exception:
        pass

    # Fallback to random name - always returns a string
    return generate_name()
