"""
Commands module for gptme.

This module provides the command system for gptme, including:

- Command registry and decorator
- Built-in commands (session, llm, export, meta)
- Plugin command registration
"""

import logging

logger = logging.getLogger(__name__)

# Import command modules to register their commands
from . import (  # noqa: F401
    account,
    backtrack,
    checkpoint,
    export,
    llm,
    meta,
    rag,
    session,
    snapshot,
)

# Re-export core types and functions from base
from .base import (
    CommandCompleter,
    CommandContext,
    CommandHandler,
    OriginalCommandHandler,
    _command_completers,
    _command_plugin_owners,
    _command_registry,
    command,
    execute_cmd,
    get_command_completer,
    get_commands_with_descriptions,
    get_registered_commands,
    get_user_commands,
    handle_cmd,
    register_command,
    unregister_command,
)

# Re-export _replay_tool and completers from export for backward compatibility
from .export import _complete_replay, _replay_tool

# Re-export completers from llm
from .llm import _complete_model, _complete_tools

# Re-export from meta for backward compatibility
from .meta import (
    COMMANDS,
    Actions,
    _complete_plugin,
    _gen_help,
    action_descriptions,
)
from .resume_prompt import append_cli_resume_prompt, is_resume_only_prompt

# Re-export completers from session
from .session import (
    _complete_delete,
    _complete_fork,
    _complete_log,
    _complete_rename,
)


def init_commands() -> None:
    """Initialize plugin commands via the unified registry."""
    from ..plugins.registry import get_active_plugins

    for plugin in get_active_plugins():
        if plugin.register_commands:
            before = dict(_command_registry)
            try:
                plugin.register_commands()
                logger.debug("Registered commands from plugin: %s", plugin.name)
            except Exception as e:
                logger.warning(
                    "Failed to register commands for plugin %r: %s", plugin.name, e
                )
            # Attribute what was registered even if the plugin raised part-way,
            # so a half-registered command cannot stay enabled in every session.
            for cmd_name, handler in _command_registry.items():
                if before.get(cmd_name) is not handler:
                    _command_plugin_owners[cmd_name] = (
                        plugin.name,
                        plugin._folder_path,
                    )


__all__ = [
    # Types
    "Actions",
    "CommandCompleter",
    "CommandContext",
    "CommandHandler",
    "OriginalCommandHandler",
    # Registry
    "_command_completers",
    "_command_registry",
    # Completers
    "_complete_delete",
    "_complete_fork",
    "_complete_log",
    "_complete_model",
    "_complete_tools",
    "_complete_plugin",
    "_complete_rename",
    "_complete_replay",
    # Functions
    "_gen_help",
    "_replay_tool",
    "action_descriptions",
    "append_cli_resume_prompt",
    "command",
    "COMMANDS",
    "execute_cmd",
    "get_command_completer",
    "get_commands_with_descriptions",
    "get_registered_commands",
    "get_user_commands",
    "handle_cmd",
    "init_commands",
    "is_resume_only_prompt",
    "register_command",
    "unregister_command",
]


# Lesson and skills commands live in gptme.lessons; register them with the other
# built-ins here rather than as a side effect of importing gptme.lessons.
from ..lessons.commands import register_lesson_commands

register_lesson_commands()
