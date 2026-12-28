"""Configuration system for gptme.

Split into sub-modules for maintainability:

- models: Configuration dataclasses (ProjectConfig, UserConfig, etc.)
- user: User config loading and merging
- project: Project config loading and caching
- chat: Chat session configuration (ChatConfig)
- core: Config aggregation class, context vars, get/set/reload
- cli_setup: CLI argument resolution and config initialization
"""

# Re-export everything for backward compatibility.
# All existing ``from gptme.config import X`` statements continue to work.

from typing import TYPE_CHECKING, Any

from .chat import ChatConfig, ensure_workspace_dir, require_workspace_exists
from .core import (
    Config,
    _config_var,
    get_config,
    reload_config,
    resolve_model_source,
    save_default_model,
    set_config,
    set_config_from_workspace,
)
from .models import (
    AgentConfig,
    ContextConfig,
    ContextSelectorConfig,
    HooksConfig,
    LessonsConfig,
    MCPConfig,
    MCPServerConfig,
    ModelConfig,
    ModelsConfig,
    PluginsConfig,
    ProjectConfig,
    ProviderConfig,
    RagConfig,
    ScriptHookConfig,
    SettingsConfig,
    ShellConfig,
    UserConfig,
    UserIdentityConfig,
    UserPromptConfig,
)
from .project import get_project_config
from .trust import (
    check_project_shell_trust,
    commands_from_project,
    compute_shell_hash,
    is_trusted,
)
from .user import (
    config_path,
    default_config,
    get_default_model_source,
    get_model_source_origin,
    load_user_config,
    save_provider_config,
    set_config_value,
)

if TYPE_CHECKING:
    from .cli_setup import setup_config_from_cli


def __getattr__(name: str) -> Any:
    """Lazily resolve ``setup_config_from_cli`` and the ``cli_setup`` submodule.

    ``cli_setup`` imports ``gptme.tools`` (and through it ``gptme.message``,
    rich, pygments, plugin discovery), which costs ~90 ms of a fresh process.
    Library users that only need ``get_config()``/``config.get_env()`` should
    not pay for that. ``from gptme.config import setup_config_from_cli`` and
    ``gptme.config.cli_setup`` still resolve on first access.
    """
    if name in {"setup_config_from_cli", "cli_setup"}:
        # importlib, not ``from . import cli_setup``: that attribute lookup
        # would re-enter this function.
        import importlib

        module = importlib.import_module(".cli_setup", __name__)
        func = module.setup_config_from_cli
        globals()["cli_setup"] = module
        globals()["setup_config_from_cli"] = func
        return module if name == "cli_setup" else func
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Models
    "AgentConfig",
    "ChatConfig",
    "Config",
    "ContextConfig",
    "ContextSelectorConfig",
    "HooksConfig",
    "LessonsConfig",
    "MCPConfig",
    "MCPServerConfig",
    "ModelConfig",
    "ModelsConfig",
    "PluginsConfig",
    "ProjectConfig",
    "ProviderConfig",
    "RagConfig",
    "ScriptHookConfig",
    "SettingsConfig",
    "ShellConfig",
    "UserConfig",
    "UserIdentityConfig",
    "UserPromptConfig",
    # Core functions
    "_config_var",
    "ensure_workspace_dir",
    "get_config",
    "require_workspace_exists",
    "resolve_model_source",
    "set_config",
    "set_config_from_workspace",
    "reload_config",
    # Loading functions
    "get_default_model_source",
    "get_model_source_origin",
    "load_user_config",
    "get_project_config",
    "setup_config_from_cli",
    "set_config_value",
    "save_default_model",
    "save_provider_config",
    # Trust / security
    "check_project_shell_trust",
    "commands_from_project",
    "compute_shell_hash",
    "is_trusted",
    # Constants
    "config_path",
    "default_config",
]


if __name__ == "__main__":
    config = get_config()
    print(config)
