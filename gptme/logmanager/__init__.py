"""Conversation log management for gptme.

Split into focused modules:

- manager: Log data structure, LogManager orchestrator, message processing
- conversations: ConversationMeta, conversation querying and management
"""

from typing import TYPE_CHECKING, Any

from .conversations import (
    ConversationMeta,
    delete_conversation,
    get_conversation_by_id,
    get_conversation_meta_direct,
    get_conversations,
    get_user_conversations,
    list_conversations,
    rename_conversation,
)

if TYPE_CHECKING:
    from .manager import (
        Log,
        LogManager,
        PathLike,
        RoleLiteral,
        _current_log_var,
        _gen_read_jsonl,
        check_for_modifications,
        conversation_name_error,
        ephemeral_cache_boundary,
        prepare_messages,
        prune_ephemeral_messages,
    )

# Names re-exported from .manager, resolved on first access (PEP 562).
# .manager imports gptme.message/tools/rich (~80 ms); callers that only need
# the conversation listing helpers above (gptme-util stats, server list) should
# not pay for it. "from gptme.logmanager import LogManager" still works.
_MANAGER_EXPORTS = frozenset(
    {
        "Log",
        "LogManager",
        "PathLike",
        "RoleLiteral",
        "_current_log_var",
        "_gen_read_jsonl",
        "check_for_modifications",
        "conversation_name_error",
        "ephemeral_cache_boundary",
        "prepare_messages",
        "prune_ephemeral_messages",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily resolve ``.manager`` re-exports and the ``manager`` submodule.

    importlib, not ``from . import manager``: that attribute lookup would
    re-enter this function (same trap as ``gptme.config.cli_setup``).
    """
    if name in _MANAGER_EXPORTS or name == "manager":
        import importlib

        module = importlib.import_module(".manager", __name__)
        globals()["manager"] = module
        if name == "manager":
            return module
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the lazy re-exports, so dir() and Sphinx autodoc still see them."""
    return sorted(set(globals()) | _MANAGER_EXPORTS | {"manager"})


__all__ = [
    # Core types
    "Log",
    "LogManager",
    "PathLike",
    "RoleLiteral",
    # Module-level state
    "_current_log_var",
    # Message processing
    "prepare_messages",
    "prune_ephemeral_messages",
    "ephemeral_cache_boundary",
    "check_for_modifications",
    "_gen_read_jsonl",
    "conversation_name_error",
    # Conversation management
    "ConversationMeta",
    "get_conversations",
    "get_user_conversations",
    "list_conversations",
    "get_conversation_by_id",
    "get_conversation_meta_direct",
    "rename_conversation",
    "delete_conversation",
]
