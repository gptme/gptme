"""Core configuration: Config class, context variables, and accessors.

The Config class aggregates user, project, and chat configurations.
Context variables provide thread-safe configuration storage.
"""

import logging
import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from typing_extensions import Self

from .chat import ChatConfig
from .env_table import env_table_get
from .models import (
    MCPConfig,
    MCPServerConfig,
    ProjectConfig,
    ScriptHookConfig,
    UserConfig,
    mcp_server_destination,
    mcp_servers_by_name,
    overlay_mcp_secrets,
)
from .project import (
    _config_logged_workspaces,
    _get_project_config_cached,
    get_project_config,
)
from .user import (
    USER_CONFIG_SOURCE_LOCAL,
    get_default_model_source,
    load_user_config,
    set_config_value,
)

if TYPE_CHECKING:
    from ..commands.resume_prompt import ResumePromptArgs

logger = logging.getLogger(__name__)

# False on a server with a ``--tools`` allowlist, see ``allow_conversation_mcp_servers``.
_conversation_mcp_servers_allowed = True


def allow_conversation_mcp_servers(allowed: bool) -> None:
    """Set process-wide whether a conversation may bring its own MCP servers.

    Starting a server runs its command, whatever the tool allowlist says. When not
    allowed, a conversation can only switch servers of the user and project config
    on and off.
    """
    global _conversation_mcp_servers_allowed
    _conversation_mcp_servers_allowed = allowed


ModelSourceKind = Literal[
    "cli",
    "chat_config",
    "environment",
    "project",
    "models.default",
    "MODEL",
]


@dataclass()
class Config:
    """
    A complete configuration object, including user and project configurations.

    It is meant to be used to resolve configuration values, not to be passed around everywhere.
    Care must be taken to avoid this becoming a "god object" passed around loosely, or frequently used as a global.
    """

    user: UserConfig = field(default_factory=load_user_config)
    project: ProjectConfig | None = None
    chat: ChatConfig | None = None
    # Context-local overrides that beat every other source (including os.environ).
    # Used to scope a setting to one thread, e.g. a subagent's per-call reasoning_effort.
    env_overrides: dict[str, str] = field(default_factory=dict, repr=False)
    # Runtime-only provenance for a model already resolved into chat.model.
    # The value guard prevents a later explicit model from inheriting stale provenance.
    _model_source: tuple[ModelSourceKind, str] | None = field(default=None, repr=False)
    # Runtime-only, set by setup_config_from_cli() when an existing conversation
    # is resumed with -m: True if it names a different model than the saved one,
    # False if it names the same one, None when -m was not passed or the
    # conversation is new. See gptme.commands.resume_prompt.
    _cli_resume_model_changed: bool | None = field(default=None, repr=False)
    # Runtime-only, set with it: the tool format saved before this resume.
    _cli_resume_saved_format: str | None = field(default=None, repr=False)
    # Runtime-only, set with it: the profile saved before this resume.
    # None is a real value (the conversation had none), so a missing field and
    # a conversation without a profile look the same. Callers only read it on
    # a resume, after setup_config_from_cli() has set it.
    _cli_resume_saved_profile: str | None = field(default=None, repr=False)
    # Runtime-only, set with it: this resume saved a different tool list than
    # the conversation had. Repeating a profile can do that without --tools.
    _cli_resume_tools_changed: bool = field(default=False, repr=False)
    # Runtime-only, set by setup_config_from_cli() on a resume: True if the
    # workspace or agent differs from the saved one (-w, --agent-path).
    _cli_resume_place_changed: bool | None = field(default=None, repr=False)
    # Runtime-only, set by the CLI/TUI on a resume: the prompt choices of this run.
    _cli_resume_prompt: "ResumePromptArgs | None" = field(default=None, repr=False)
    # Runtime-only, set while a -m switch of an existing conversation is saved but
    # not in effect yet: the saved chat config from before it.
    # (saved config before this run, the [chat] table this run saved): a failed
    # start restores only what is still as this run left it.
    _cli_resume_undo: tuple[ChatConfig, dict] | None = field(default=None, repr=False)

    @classmethod
    def from_workspace(cls, workspace: Path) -> Self:
        """Load the configuration from a workspace directory. Clearing any cache."""
        _get_project_config_cached.cache_clear()
        _config_logged_workspaces.clear()
        return cls(
            user=load_user_config(),
            project=get_project_config(workspace),
        )

    @classmethod
    def from_logdir(cls, logdir: Path) -> Self:
        """Load the configuration from a log directory."""
        chat_config = ChatConfig.from_logdir(logdir)
        return cls(
            user=load_user_config(),
            project=get_project_config(chat_config.workspace),
            chat=chat_config,
        )

    def get_script_hooks(self) -> list[ScriptHookConfig]:
        """Return user and project script hooks in execution order."""
        hooks = list(self.user.hooks.scripts)
        if self.project:
            hooks.extend(self.project.hooks.scripts)
        return sorted(hooks, key=lambda hook: hook.priority, reverse=True)

    @property
    def mcp(self) -> MCPConfig:
        """Get the MCP configuration, merging user, project, and chat layers.

        Chat-layer servers still win on identity (name, command, url, enabled),
        but secret env/headers for a matching user/project server are taken
        from that global layer so key rotation applies to leftover snapshots.
        """
        # Override MCP config from project config and chat config if present, merging mcp servers
        servers: list[MCPServerConfig] = []

        enabled = False
        auto_start = False

        global_by_name = mcp_servers_by_name(
            self.project.mcp if self.project else None,
            self.user.mcp if self.user else None,
        )

        # merge mcp servers
        if self.chat and self.chat.mcp:
            for server in self.chat.mcp.servers:
                configured = global_by_name.get(server.name)
                if not _conversation_mcp_servers_allowed and (
                    configured is None
                    or mcp_server_destination(server)
                    != mcp_server_destination(configured)
                ):
                    continue
                if server.name not in [s.name for s in servers]:
                    servers.append(overlay_mcp_secrets(server, configured))

        if self.project and self.project.mcp:
            for server in self.project.mcp.servers:
                if server.name not in [s.name for s in servers]:
                    servers.append(server)

        if self.user and self.user.mcp:
            for server in self.user.mcp.servers:
                if server.name not in [s.name for s in servers]:
                    servers.append(server)

        # merge mcp config: the user layer is the base, stronger layers only
        # override the scalars they actually declare, so a project (or chat)
        # layer that just adds servers inherits `enabled`/`auto_start`.
        if self.user and self.user.mcp:
            enabled = self.user.mcp.enabled
            auto_start = self.user.mcp.auto_start

        if self.project and self.project.mcp:
            if self.project.mcp.enabled_declared:
                enabled = self.project.mcp.enabled
            if self.project.mcp.auto_start_declared:
                auto_start = self.project.mcp.auto_start

        if self.chat and self.chat.mcp:
            if self.chat.mcp.enabled_declared:
                enabled = self.chat.mcp.enabled
            if self.chat.mcp.auto_start_declared:
                auto_start = self.chat.mcp.auto_start

        mcp = MCPConfig(
            enabled=enabled,
            auto_start=auto_start,
            servers=servers,
        )

        return mcp

    def get_plugin_config(self) -> tuple[list[Path], list[str] | None]:
        """Resolve plugin search paths and the enabled allowlist.

        Layers user-level ``[plugins]`` (from ~/.config/gptme/config.toml) with
        project-level ``[plugins]`` (from gptme.toml). User paths are
        ``~``/absolute (or expanduser-resolved); project paths resolve against
        the workspace when relative. Returns ``(paths, enabled)``.

        The ``enabled`` allowlist is the **union** of the user and project lists. The
        union is intentionally restrictive: a global allowlist set by the user
        also constrains plugins discovered from project paths, so a project
        cannot silently load plugins the user hasn't opted into. To allow a
        project's plugins under a user allowlist, add them to either list.

        A layer that omits ``enabled`` adds no constraint; if both omit it the
        allowlist is ``None`` ("all plugins"). ``enabled = []`` is an allowlist
        with nothing in it, so ``[]`` is returned ("no plugins") unless the
        other layer names some.
        """
        paths: list[Path] = []
        allowlists = [self.user.plugins.enabled]

        def _resolve(path: Path) -> Path:
            try:
                return path.resolve()
            except (OSError, RuntimeError, ValueError):
                # Unresolvable configured path (symlink loop, over-long name,
                # NUL byte): dedup on the raw path; discover_plugins skips it.
                return path

        def _add_path(path: Path) -> None:
            if _resolve(path) not in {_resolve(p) for p in paths}:
                paths.append(path)

        # User-level plugins. Paths are expanduser-resolved; use absolute or
        # ``~``-prefixed paths (resolution is independent of the config file
        # location, which may differ from the default in tests/multi-profile).
        for path_str in self.user.plugins.paths:
            _add_path(Path(path_str).expanduser())

        # Project-level plugins (relative paths resolve against the workspace)
        if self.project and self.project.plugins:
            for path_str in self.project.plugins.paths:
                path = Path(path_str).expanduser()
                if not path.is_absolute() and self.project._workspace:
                    path = self.project._workspace / path
                _add_path(path)
            allowlists.append(self.project.plugins.enabled)

        declared = [names for names in allowlists if names is not None]
        if not declared:
            return paths, None
        # Union, deduped, preserving order.
        return paths, list(dict.fromkeys(name for names in declared for name in names))

    def plugins_disabled(self) -> bool:
        """True if the effective allowlist is empty (``[plugins] enabled = []``)."""
        return self.get_plugin_config()[1] == []

    def get_env(self, key: str, default: str | None = None) -> str | None:
        """Gets an environment variable, checks the config file if it's not set in the environment.

        Checks both ``GPTME_<KEY>`` and ``<KEY>`` forms for environment variables,
        with the prefixed form taking precedence. An ``[env]`` table in a config
        file can use either name too; there the bare one wins. An explicit
        chat.reasoning_effort beats the process default for THINKING_EFFORT, below
        runtime env_overrides only.
        """
        prefixed = f"GPTME_{key}" if not key.startswith("GPTME_") else key
        bare = key.removeprefix("GPTME_") if key.startswith("GPTME_") else key
        return (
            self.env_overrides.get(bare)
            or (
                self.chat and self.chat.reasoning_effort
                if bare == "THINKING_EFFORT"
                else None
            )
            or os.environ.get(prefixed)
            or os.environ.get(bare)
            or (self.chat and env_table_get(self.chat.env, bare))
            or (self.project and env_table_get(self.project.env, bare))
            or env_table_get(self.user.env, bare)
            or default
        )

    def get_env_bool(self, key: str, default: bool | None = None) -> bool | None:
        if env_value := self.get_env(key):
            return env_value.lower() in ("1", "true", "yes", "on")
        return default

    def get_env_required(self, key: str) -> str:
        """Gets an environment variable, checks the config file if it's not set in the environment.

        Uses the same ``GPTME_`` prefix lookup logic as ``get_env()``.
        """
        if val := self.get_env(key):
            return val
        from ..credentials import missing_key_error

        raise missing_key_error(
            key, f"Environment variable {key} not set in env or config"
        )


# Context-local storage for config
# Each context (thread/async task) gets its own independent copy of the configuration
_config_var: ContextVar[Config | None] = ContextVar("config", default=None)

# Note: Configuration must be initialized in each context that needs it.
# The first call to get_config() in a context will create a new Config instance.
# Subsequent calls in the same context will return the same instance.


def get_config() -> Config:
    """Get the current configuration."""
    config = _config_var.get()
    if config is None:
        config = Config()
        _config_var.set(config)
    return config


def set_config(config: Config):
    """Set the configuration."""
    _config_var.set(config)


def set_config_from_workspace(workspace: Path):
    """Set the configuration to use a specific workspace, possibly having a project config."""
    _config_var.set(Config.from_workspace(workspace=workspace))


def reload_config() -> Config:
    """Reload the configuration files."""
    config = _config_var.get()
    # Model provenance is runtime-only state: reloading the config files must not
    # erase which layer the session's already-resolved model came from.
    model_source = config._model_source if config is not None else None
    # The conversation's ChatConfig and runtime env overrides are not stored
    # in the files being reloaded, so carry them over as well.
    chat = config.chat if config is not None else None
    env_overrides = dict(config.env_overrides) if config is not None else {}
    # init() can reload after API key entry, before the replacement prompt is built.
    resume_model_changed = (
        config._cli_resume_model_changed if config is not None else None
    )
    saved_format = config._cli_resume_saved_format if config is not None else None
    saved_profile = config._cli_resume_saved_profile if config is not None else None
    tools_changed = config._cli_resume_tools_changed if config is not None else False
    resume_prompt = config._cli_resume_prompt if config is not None else None
    place_changed = config._cli_resume_place_changed if config is not None else None
    resume_undo = config._cli_resume_undo if config is not None else None
    if config is None:
        config = Config()
        _config_var.set(config)
    elif workspace := (config.project and config.project._workspace):
        config = Config.from_workspace(workspace=workspace)
        _config_var.set(config)
    else:
        config = Config()
        _config_var.set(config)
    config._model_source = model_source
    config.chat = chat
    config.env_overrides = env_overrides
    config._cli_resume_model_changed = resume_model_changed
    config._cli_resume_saved_format = saved_format
    config._cli_resume_saved_profile = saved_profile
    config._cli_resume_tools_changed = tools_changed
    config._cli_resume_prompt = resume_prompt
    config._cli_resume_place_changed = place_changed
    config._cli_resume_undo = resume_undo

    # Clear tools cache so MCP tools are recreated with new config
    from gptme.tools import clear_tools  # fmt: skip

    clear_tools()

    assert config
    return config


def resolve_model_source(
    config: Config,
    cli_model: str | None = None,
    chat_model: str | None = None,
) -> tuple[str, ModelSourceKind] | None:
    """Resolve the chat model, and which layer it came from.

    Layers are ordered by specificity, mirroring :meth:`Config.get_env`: a value
    set for this invocation beats one set for the conversation, which beats one
    set for the project, which beats global user config.

    1. ``--model``/``-m`` CLI flag
    2. the model saved with the conversation
    3. ``GPTME_MODEL``/``MODEL`` in the process environment
    4. ``[env].MODEL`` in the chat config
    5. ``[env].MODEL`` in the project's ``gptme.toml``
    6. ``[models].default`` in the user config
    7. ``[env].MODEL`` in the user config

    ``[models].default`` sits among the *global* layers, so it still beats
    ``[env].MODEL`` in the same user config (its documented role as the formal
    alternative to that variable) without overriding a shell variable or a
    per-project ``gptme.toml``.

    The ``MODEL`` layers are always read through :meth:`Config.get_env`, which
    owns that lookup order; this function only splits it around
    ``[models].default``. Layers 3-5 are the ones that outrank the default, so
    they are probed by masking out the layers below them, and everything left
    over (layer 7) comes from the plain ``get_env`` call.

    Returns ``None`` when no model is configured, leaving the caller to
    auto-detect from available credentials.
    """
    if cli_model:
        return cli_model, "cli"
    if chat_model:
        return chat_model, "chat_config"

    # Layers above [models].default. get_env owns the MODEL lookup order, so ask
    # it once; a value that came *only* from the user config ranks below the
    # default and is handled further down.
    env_model = config.get_env("MODEL")
    if env_model:
        user_env_model = env_table_get(config.user.env, "MODEL")
        if env_model in (
            os.environ.get("GPTME_MODEL"),
            os.environ.get("MODEL"),
        ):
            return env_model, "environment"
        if config.chat and env_table_get(config.chat.env, "MODEL") == env_model:
            return env_model, "chat_config"
        if config.project and env_table_get(config.project.env, "MODEL") == env_model:
            return env_model, "project"
        if env_model != user_env_model:
            # Defensive fallback for a future Config.get_env layer that has not
            # yet been represented structurally above.
            return env_model, "MODEL"

    if default := config.user.models.default:
        return default, "models.default"

    # Layer 7: [env].MODEL in the user config.
    if env_model:
        return env_model, "MODEL"
    return None


def save_default_model(model: str, reload: bool = True) -> None:
    """Make ``model`` the user's default, so that the next start uses it.

    Writes ``[models].default``, which outranks ``[env].MODEL``, and writes it to
    ``config.local.toml`` when that file sets the default: it overrides
    ``config.toml``, so a write there would change nothing.
    """
    local = get_default_model_source() == USER_CONFIG_SOURCE_LOCAL
    set_config_value("models.default", model, reload=reload, local=local)
