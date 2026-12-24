"""Configuration dataclass models.

All configuration dataclasses used across gptme,
including their serialization helpers (from_dict, to_dict, merge).
"""

import logging
import math
import re
from dataclasses import (
    MISSING,
    asdict,
    dataclass,
    field,
    fields,
    is_dataclass,
    replace,
)
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

from typing_extensions import Self

from ..constants import valid_color
from ..context.config import ContextConfig
from ..context.selector.config import ContextSelectorConfig
from ..util import path_with_tilde

if TYPE_CHECKING:
    from .core import Config

logger = logging.getLogger(__name__)

VALID_PROJECT_SYSTEM_PROMPTS = {"full", "short"}
MAX_SCRIPT_HOOK_TIMEOUT = 300

# env/header keys whose values are secrets in MCP server configs.
# Keep in sync with conversation-config API redaction.
MCP_SECRET_KEY_RE = re.compile(r"(?i)(api[_-]?key|secret|password|token|auth)")


def is_mcp_secret_key(key: object) -> bool:
    """Whether an MCP env/header key looks like a credential."""
    return bool(MCP_SECRET_KEY_RE.search(str(key)))


def _pop_object_section(config_data: dict, key: str) -> dict:
    """Pop a nested config section and require it to be an object."""
    value = config_data.pop(key, None)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return value


def _pop_table_or_default(config_data: dict, key: str) -> dict:
    """Pop a user config section, warning and using ``{}`` if it isn't a table."""
    value = config_data.pop(key, {})
    if not isinstance(value, dict):
        logger.warning(f"[{key}] should be a table, got {type(value).__name__}")
        return {}
    return value


def _drop_malformed_plugin_tables(plugin: dict) -> dict:
    """Drop non-table ``[plugin]`` entries from a project config with a warning.

    Plugins read their entry as a table. One stray value must not discard the
    rest of the project config.
    """
    for name, section in list(plugin.items()):
        if not isinstance(section, dict):
            logger.warning(
                "plugin.%s in the project config must be a table, got %s (skipped)",
                name,
                type(section).__name__,
            )
            del plugin[name]
    return plugin


def _drop_malformed_env_entries(env: dict, source: str | Path) -> dict:
    """Drop non-scalar ``[env]`` values from a config file before normalising.

    A hand-edited config file is not a runtime default: a stray compound value
    must not prevent startup, resuming a conversation, or listing conversations.
    Runtime defaults stay strict (``_stringify_env`` raises on them).
    """
    for key, value in list(env.items()):
        if isinstance(value, (dict, list)):
            logger.warning(
                "env.%s in %s must be a scalar value (skipped)",
                key,
                source,
            )
            del env[key]
    return env


def _stringify_env(env: dict) -> dict[str, str]:
    """Normalise ``[env]`` values to the strings a process env would hold.

    TOML lets users write ``KEY = true``/``false``/``0``. Left as bool/int,
    ``Config.get_env``'s ``or`` chain skips falsy values (so an explicit
    ``false`` is ignored) and ``get_env_bool`` crashes calling ``.lower()``.
    """
    result: dict[str, str] = {}
    for key, value in env.items():
        # JSON chat configs can contain null: keep treating that as unset.
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            raise ValueError(f"env.{key} must be a scalar value")
        result[key] = str(value).lower() if isinstance(value, bool) else str(value)
    return result


def _require_str_list(key: str, value):
    """Require a config value to be a list of strings (None passes through)."""
    if value is not None and (
        not isinstance(value, list) or not all(isinstance(v, str) for v in value)
    ):
        raise ValueError(f"{key} must be a list of strings")
    return value


def _require_str(key: str, value):
    """Require a config value to be a string (None passes through)."""
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{key} must be a string, got {type(value).__name__}")
    return value


def _require_bool(key: str, value):
    """Require a config value to be a TOML boolean (None passes through).

    A quoted ``"false"`` is a non-empty string, so it would read as true.
    """
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false, got {type(value).__name__}")
    return value


_MCP_NULLABLE_KEYS = ("enabled", "auto_start", "servers")


def _drop_null_keys(table: Any, keys: tuple[str, ...]) -> bool:
    """Remove ``keys`` whose value is null, so a null reads as omitted.

    A partial config that sets a key to null declares nothing; the key then
    inherits from the lower layer instead of overriding it or failing.
    Returns whether any key was dropped.
    """
    dropped = False
    if isinstance(table, dict):
        for key in keys:
            if key in table and table[key] is None:
                del table[key]
                dropped = True
    return dropped


def _disable_malformed_mcp_flags(mcp: Any, source: str | Path) -> None:
    """Set non-boolean ``[mcp]`` activation flags from a config file to ``false``.

    Dropping the key instead would inherit it from a lower layer, so a quoted
    ``"false"`` could leave MCP enabled.
    """
    if not isinstance(mcp, dict):
        return
    for key in ("enabled", "auto_start"):
        if key in mcp and not isinstance(mcp[key], bool):
            logger.warning(
                "mcp.%s in %s must be true or false, got %s (using false)",
                key,
                source,
                type(mcp[key]).__name__,
            )
            mcp[key] = False


def _build_section(section_name: str, section_cls, section_data: dict):
    """Construct a config dataclass and normalize constructor errors."""
    try:
        return section_cls(**section_data)
    except TypeError as exc:
        raise ValueError(f"invalid {section_name} config: {exc}") from exc


@dataclass
class PluginsConfig:
    """Configuration for the plugin system."""

    # Plugin search paths (relative to config directory or absolute)
    paths: list[str] = field(default_factory=list)

    # Optional: plugin allowlist. None (key omitted) = all discovered plugins,
    # [] = no plugins.
    enabled: list[str] | None = None


@dataclass
class ScriptHookConfig:
    """Shell command registered for an allowlisted lifecycle hook event."""

    event: str
    command: str
    timeout: int = 30
    priority: int = 0

    def __post_init__(self) -> None:
        for key in ("event", "command"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"hooks.scripts {key} must be a string")
        if self.event not in {"session.start", "session.end", "turn.blocked"}:
            raise ValueError(
                f"unsupported hooks.scripts event {self.event!r}; "
                "expected session.start, session.end or turn.blocked"
            )
        if not self.command.strip():
            raise ValueError("hooks.scripts command must not be empty")
        if not isinstance(self.timeout, int) or isinstance(self.timeout, bool):
            raise ValueError("hooks.scripts timeout must be an integer")
        if not 0 < self.timeout <= MAX_SCRIPT_HOOK_TIMEOUT:
            raise ValueError(
                "hooks.scripts timeout must be between 1 and "
                f"{MAX_SCRIPT_HOOK_TIMEOUT} seconds"
            )
        if not isinstance(self.priority, int) or isinstance(self.priority, bool):
            raise ValueError("hooks.scripts priority must be an integer")


@dataclass
class HooksConfig:
    """Project-configured hooks."""

    scripts: list[ScriptHookConfig] = field(default_factory=list)


@dataclass
class MCPServerConfig:
    """Configuration for a MCP server."""

    name: str
    enabled: bool = True
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict = field(default_factory=dict)
    url: str = ""
    headers: dict = field(default_factory=dict)
    transport: str = ""
    # A pre-registered OAuth client, for servers without dynamic client
    # registration. The redirect URI to register is
    # http://127.0.0.1:<oauth_redirect_port>/callback. The secret is read from
    # the named environment variable, so it never sits in the config file.
    oauth_client_id: str = ""
    oauth_client_secret_env: str = ""
    oauth_redirect_port: int = 0

    def __post_init__(self) -> None:
        # Dataclasses do not type-check fields. A quoted ``"false"`` is
        # truthy, so it would start a server the user meant to disable.
        _require_bool(f"mcp.servers[{self.name!r}].enabled", self.enabled)

    @property
    def is_http(self) -> bool:
        """Check if this is an HTTP MCP server."""
        return bool(self.url and self.url.startswith(("http://", "https://")))

    @property
    def is_sse(self) -> bool:
        """Check if this server uses the legacy SSE transport.

        True when ``transport = "sse"`` is set explicitly, or when the URL path
        ends with ``/sse`` (the conventional FastMCP SSE endpoint suffix).
        """
        if self.transport:
            return self.transport.strip().lower() == "sse"
        return self.is_http and urlparse(self.url).path.rstrip("/").endswith("/sse")


@dataclass
class ProviderConfig:
    """Configuration for a custom OpenAI-compatible provider."""

    name: str
    base_url: str
    api_key: str | None = None
    api_key_env: str | None = None
    default_model: str | None = None

    def __post_init__(self) -> None:
        # Callers already turn TypeError into "skip this provider" (or a
        # strict ValueError); an int name used to crash `providers list`.
        for key in ("name", "base_url"):
            if not isinstance(getattr(self, key), str):
                raise TypeError(f"provider {key} must be a string")
        for key in ("api_key", "api_key_env", "default_model"):
            val = getattr(self, key)
            if val is not None and not isinstance(val, str):
                raise TypeError(f"provider {key} must be a string")

    def get_api_key(self, config: "Config") -> str:
        """Get the API key from direct value or environment variable."""
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return config.get_env_required(self.api_key_env)
        # Default to provider name in uppercase
        return (
            config.get_env(f"{self.name.upper().replace('-', '_')}_API_KEY")
            or "default-key"
        )


@dataclass
class MCPConfig:
    """Configuration for :ref:`Model Context Protocol <MCP>` support, including which MCP servers to use."""

    enabled: bool = False
    auto_start: bool = False
    servers: list[MCPServerConfig] = field(default_factory=list)
    # from_dict() records which keys the layer declares, so merging and saving
    # distinguish inheritance from explicit ``false`` overrides. Programmatic
    # configs are explicit, including merged configs returned by Config.mcp.
    enabled_declared: bool = field(default=True, repr=False, compare=False)
    auto_start_declared: bool = field(default=True, repr=False, compare=False)
    servers_declared: bool = field(default=True, repr=False, compare=False)

    def to_dict(self) -> dict:
        """Serialize only the on-disk ``[mcp]`` schema.

        The ``*_declared`` fields are merge bookkeeping, not configuration, so
        they must not reach a written config file (where they would come back
        as unknown keys).
        """
        result: dict = {"servers": [asdict(server) for server in self.servers]}
        if self.enabled_declared:
            result["enabled"] = self.enabled
        if self.auto_start_declared:
            result["auto_start"] = self.auto_start
        return result

    @classmethod
    def from_dict(cls, doc: dict) -> Self:
        """Create a MCPConfig instance from a dictionary. Warns about unknown keys."""
        enabled_declared = "enabled" in doc
        auto_start_declared = "auto_start" in doc
        servers_declared = "servers" in doc
        enabled = doc.pop("enabled", False)
        auto_start = doc.pop("auto_start", False)
        # Not _require_bool: it passes None, and a JSON null here would override
        # a lower layer and then fail to serialize to TOML.
        for key, flag in (("enabled", enabled), ("auto_start", auto_start)):
            if not isinstance(flag, bool):
                raise ValueError(
                    f"mcp.{key} must be true or false, got {type(flag).__name__}"
                )
        raw_servers = doc.pop("servers", [])
        if not isinstance(raw_servers, list):
            raise ValueError("mcp.servers must be a list")
        servers: list[MCPServerConfig] = []
        for server in raw_servers:
            if not isinstance(server, dict):
                raise ValueError("mcp.servers entries must be objects")
            try:
                servers.append(MCPServerConfig(**server))
            except (TypeError, ValueError) as e:
                raise ValueError(f"mcp.servers entry invalid: {e}") from e
        if doc:
            logger.warning(f"Unknown keys in MCP config: {doc.keys()}")
        return cls(
            enabled=enabled,
            auto_start=auto_start,
            servers=servers,
            enabled_declared=enabled_declared,
            auto_start_declared=auto_start_declared,
            servers_declared=servers_declared,
        )


def _mcp_server_entry_constructs(server: dict[str, Any]) -> bool:
    """Return True if ``server`` can construct an ``MCPServerConfig``."""
    try:
        MCPServerConfig(**server)
    except (TypeError, ValueError):
        return False
    return True


def _parse_mcp_config(mcp_data: Any, *, strict: bool) -> MCPConfig:
    """Parse the ``[mcp]`` section.

    ``strict=True`` is for admin-managed ``config.runtime.toml``: schema
    errors must fail loudly so ``load_user_config`` can attribute them to the
    runtime path. ``strict=False`` skips malformed user/local entries with
    a warning. Activation flags are an exception: ``load_user_config``
    rejects non-booleans before calling this parser (per-server flags before
    merging), since ignoring a disable override can leave a server enabled.
    The stricter ``MCPConfig.from_dict``
    (used for per-chat/project config validated over the HTTP API) always
    raises, so that path can turn client input into a clean 4xx.
    """
    if not isinstance(mcp_data, dict):
        msg = f"[mcp] should be a table, got {type(mcp_data).__name__}"
        if strict:
            raise ValueError(msg)
        logger.warning(msg)
        return MCPConfig()
    mcp_data = dict(mcp_data)
    enabled = mcp_data.pop("enabled", False)
    auto_start = mcp_data.pop("auto_start", False)
    if strict:
        _require_bool("mcp.enabled", enabled)
        _require_bool("mcp.auto_start", auto_start)
    raw_servers = mcp_data.pop("servers", [])
    if not isinstance(raw_servers, list):
        msg = f"mcp.servers should be a list, got {type(raw_servers).__name__}"
        if strict:
            raise ValueError(msg)
        logger.warning(msg)
        raw_servers = []
    servers: list[MCPServerConfig] = []
    for server in raw_servers:
        if not isinstance(server, dict):
            msg = f"mcp.servers entries must be objects, got {type(server).__name__}"
            if strict:
                raise ValueError(msg)
            logger.warning(f"{msg} (skipped)")
            continue
        try:
            servers.append(MCPServerConfig(**server))
        except (TypeError, ValueError) as e:
            name = server.get("name", "<unnamed>")
            if strict:
                raise ValueError(f"mcp.servers entry invalid: {e}") from e
            logger.warning(f"Skipping invalid mcp.servers entry {name!r}: {e}")
    if mcp_data:
        logger.warning(f"Unknown keys in MCP config: {sorted(mcp_data.keys())}")
    return MCPConfig(enabled=enabled, auto_start=auto_start, servers=servers)


def mcp_servers_by_name(*layers: MCPConfig | None) -> dict[str, MCPServerConfig]:
    """First-wins map of server name → config across MCP layers.

    Callers pass layers strongest-first (project, user).
    """
    result: dict[str, MCPServerConfig] = {}
    for layer in layers:
        if layer is None:
            continue
        for server in layer.servers:
            if server.name not in result:
                result[server.name] = server
    return result


def _mcp_public_env(values: dict | None) -> tuple[tuple[str, str], ...]:
    """Non-secret env/header values, which can redirect a server's traffic.

    Mirrors ``_mcp_server_signature`` in ``gptme/server/api_v2.py``: a stdio
    server's env can point it at another endpoint just as an HTTP url can, so
    these values define the destination a credential would be sent to.
    Secret values are omitted; they are what the overlay binds.
    """
    if not isinstance(values, dict):
        return ()
    return tuple(
        sorted(
            (str(key), str(value))
            for key, value in values.items()
            if not is_mcp_secret_key(str(key))
        )
    )


def mcp_server_destination(server: MCPServerConfig | dict) -> tuple:
    """Public endpoint identity used before inheriting global MCP secrets.

    Command, args, url, transport, and non-secret env/header values decide
    where credentials are sent. Enabled is omitted so toggling a leftover
    snapshot does not detach it from the global server. Secret values are
    omitted; they are what we bind.
    """
    if isinstance(server, dict):
        command = server.get("command") or ""
        args = server.get("args") or []
        url = server.get("url") or ""
        transport = server.get("transport") or ""
        env = server.get("env")
        headers = server.get("headers")
        oauth = (
            server.get("oauth_client_id") or "",
            server.get("oauth_client_secret_env") or "",
            server.get("oauth_redirect_port") or 0,
        )
    else:
        command = server.command or ""
        args = server.args or []
        url = server.url or ""
        transport = server.transport or ""
        env = server.env
        headers = server.headers
        oauth = (
            server.oauth_client_id,
            server.oauth_client_secret_env,
            server.oauth_redirect_port,
        )
    return (
        command,
        tuple(args) if isinstance(args, list) else (),
        url,
        transport,
        _mcp_public_env(env),
        _mcp_public_env(headers),
        oauth,
    )


def _replace_inherited_secret_values(values: dict, source_values: dict) -> dict:
    """Keep non-secret keys; take secret keys exclusively from ``source_values``."""
    return {
        **{k: v for k, v in values.items() if not is_mcp_secret_key(k)},
        **{k: v for k, v in source_values.items() if is_mcp_secret_key(k)},
    }


def overlay_mcp_secrets(
    server: MCPServerConfig, source: MCPServerConfig | None
) -> MCPServerConfig:
    """Copy secret env/headers from ``source`` onto ``server``.

    Only when name *and* destination match: otherwise a leftover snapshot
    that later pointed at a different URL would inherit the global
    ``Authorization`` header. Matching destinations also drop secret keys
    the global server no longer has, so rotation/removal takes effect.
    Conversation-only servers (no matching global name or destination)
    keep the values they stored.
    """
    if source is None or mcp_server_destination(server) != mcp_server_destination(
        source
    ):
        return server
    env = _replace_inherited_secret_values(dict(server.env), source.env)
    headers = _replace_inherited_secret_values(dict(server.headers), source.headers)
    if env == dict(server.env) and headers == dict(server.headers):
        return server
    return replace(server, env=env, headers=headers)


def mcp_dict_has_secret_values(mcp_dict: dict) -> bool:
    """Whether a raw ``[mcp]`` dict stores any secret env/header value.

    ``ChatConfig.save()`` strips inherited secrets by loading the user and
    project config. Skip that work, and its failure modes, when there is
    nothing that could be stripped.
    """
    servers = mcp_dict.get("servers")
    if not isinstance(servers, list):
        return False
    for srv in servers:
        if not isinstance(srv, dict):
            continue
        for field_name in ("env", "headers"):
            values = srv.get(field_name)
            if isinstance(values, dict) and any(
                is_mcp_secret_key(str(key)) for key in values
            ):
                return True
    return False


def strip_inherited_mcp_secrets_dict(
    mcp_dict: dict, global_by_name: dict[str, MCPServerConfig]
) -> dict:
    """Drop secret env/headers that a matching global MCP server owns.

    Used when persisting a conversation ``config.toml`` so leftover snapshots
    stop retaining rotated or removed API keys. Servers with a different
    destination keep their own secrets.

    A row that only repeats the global server (same destination and
    ``enabled``) is removed instead of emptied. ``Config.mcp`` merges the
    global server in its place, and later edits to it apply. An emptied row
    would shadow the edited server by name while no longer matching its
    destination, leaving the conversation without a credential. This applies
    whether or not the row still holds a secret, so a snapshot stripped by an
    earlier save is cleaned up too. A row sharing its name with another one is
    kept: removing it would expose the next.

    Because a stored secret cannot be
    told apart from an inherited copy, a conversation that wants its own
    credential for a global server uses a different server name; a PATCH that
    tries to set one on the matching server is refused (see
    ``_mcp_secret_override_error`` in ``gptme/server/api_v2.py``).
    """
    servers = mcp_dict.get("servers")
    if not isinstance(servers, list):
        return mcp_dict
    new_servers: list = []
    changed = False
    names = [srv.get("name") for srv in servers if isinstance(srv, dict)]
    for srv in servers:
        if not isinstance(srv, dict):
            new_servers.append(srv)
            continue
        name = srv.get("name")
        source = global_by_name.get(name) if isinstance(name, str) else None
        if source is None or mcp_server_destination(srv) != mcp_server_destination(
            source
        ):
            new_servers.append(srv)
            continue
        stripped_srv = dict(srv)
        for field_name in ("env", "headers"):
            values = srv.get(field_name)
            if isinstance(values, dict):
                stripped_srv[field_name] = {
                    k: v for k, v in values.items() if not is_mcp_secret_key(k)
                }
        # The destination already matches, so a unique row that agrees on
        # ``enabled`` only repeats the global server. Drop it even when it
        # holds no secret any more: a snapshot stripped by an earlier save
        # would otherwise keep shadowing later edits to the global definition.
        if names.count(name) == 1 and srv.get("enabled", True) == source.enabled:
            changed = True
            continue
        if stripped_srv != srv:
            changed = True
            new_servers.append(stripped_srv)
        else:
            new_servers.append(srv)
    if not changed:
        return mcp_dict
    result = dict(mcp_dict)
    result["servers"] = new_servers
    return result


@dataclass
class UserPromptConfig:
    """User-level configuration for user-specific prompts and project descriptions."""

    about_user: str | None = None
    response_preference: str | None = None
    project: dict[str, str] = field(default_factory=dict)
    # Additional files to include in context. Supports:
    # - Absolute paths
    # - ~ expansion
    # - Relative paths (resolved against the config directory, e.g. ~/.config/gptme)
    files: list[str] = field(default_factory=list)
    # Named inline prompt text; an empty value disables a lower-layer fragment.
    fragments: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.fragments, dict):
            raise ValueError("prompt.fragments must be a mapping of names to strings")
        for name, text in self.fragments.items():
            if not isinstance(name, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]*", name
            ):
                raise ValueError(
                    "prompt.fragments names must be nonempty stable identifiers "
                    "matching [A-Za-z0-9][A-Za-z0-9_.-]*"
                )
            if not isinstance(text, str):
                raise ValueError(f"prompt.fragments.{name} must be a string")


@dataclass
class UserIdentityConfig:
    """Configuration for user identity."""

    name: str = "User"
    about: str | None = None
    response_preference: str | None = None
    avatar: str | None = None
    color: str | None = None
    """Display color for the user's name (hex, ``rgb(...)`` or a color name)."""

    def __post_init__(self) -> None:
        self.color = valid_color(self.color, "user")


@dataclass
class ModelsConfig:
    """Model-related user preferences, stored under a ``[models]`` section.

    Scope: these refer to the primary chat/LLM model (the same notion as the
    ``MODEL`` env var). Other modalities (TTS/STT/image) are configured
    separately; if they ever need formal model selection they should get their
    own scoped keys (e.g. ``[models.tts]``) rather than overloading these.
    """

    # Default chat model (fully-qualified id). Formal alternative to the MODEL
    # env var; takes precedence over MODEL but below an explicit per-chat model.
    default: str | None = None
    summary: str | None = None

    # User-curated favorite models (fully-qualified ids, e.g.
    # "anthropic/claude-opus-4-8"). Surfaced prominently in model pickers.
    favorites: list[str] = field(default_factory=list)

    # Per-model overrides from ``[models."provider/model"]`` tables.
    overrides: dict[str, "ModelConfig"] = field(default_factory=dict)

    def get_context_budget(self, model_id: str) -> float | int | None:
        override = self.overrides.get(model_id)
        return override.context_budget if override is not None else None


@dataclass
class ModelConfig:
    """Configuration overrides for one fully-qualified model ID."""

    context_budget: float | int | None = None


@dataclass
class SettingsConfig:
    """Project/user settings that affect CLI defaults."""


@dataclass
class TuiConfig:
    """Settings for the Textual TUI (``gptme-tui``)."""

    # Shell command rendering the status bar: gets a JSON payload on stdin
    # (Claude Code statusline-compatible fields plus a "gptme" block) and
    # prints one or more lines, ANSI colors allowed. Unset: built-in status.
    statusline: str | None = None


@dataclass
class UserConfig:
    """User-level configuration, such as user-specific prompts and environment variables."""

    prompt: UserPromptConfig = field(default_factory=UserPromptConfig)
    user: UserIdentityConfig = field(default_factory=UserIdentityConfig)

    env: dict[str, str] = field(default_factory=dict)
    mcp: MCPConfig | None = None
    providers: list[ProviderConfig] = field(default_factory=list)
    lessons: "LessonsConfig | None" = None

    # Context management defaults, layered below project configuration.
    context: ContextConfig = field(default_factory=ContextConfig)

    # Model-related preferences (favorites, ...), under a [models] section.
    models: "ModelsConfig" = field(default_factory=lambda: ModelsConfig())

    # Plugin system configuration (search paths + enabled allowlist).
    # Layered with project-level [plugins] (see Config.get_plugin_config).
    plugins: PluginsConfig = field(default_factory=PluginsConfig)

    # CLI/runtime defaults. Mirrors project-level [settings].
    settings: SettingsConfig = field(default_factory=SettingsConfig)

    # Lifecycle hooks that apply across projects.
    hooks: HooksConfig = field(default_factory=HooksConfig)

    # TUI settings, under a [tui] section.
    tui: TuiConfig = field(default_factory=TuiConfig)

    # Plugin-specific configuration namespace (user-level)
    # Allows plugins to have their own config sections like [plugin.retrieval]
    plugin: dict[str, dict] = field(default_factory=dict)


@dataclass
class RagConfig:
    """Configuration for :ref:`retrieval-augmented generation <RAG>` support."""

    enabled: bool = False
    max_tokens: int | None = None
    min_relevance: float | None = None
    post_process: bool = True
    post_process_model: str | None = None
    post_process_prompt: str | None = None
    workspace_only: bool = True
    paths: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # TOML does not type-check hand-edited values: a quoted "false" is
        # truthy (it would enable RAG), and paths = "src" would reach
        # gptme-rag one character per argument.
        for key in ("enabled", "post_process", "workspace_only"):
            _require_bool(f"rag.{key}", getattr(self, key))
        for key, types in (("max_tokens", int), ("min_relevance", (int, float))):
            value = getattr(self, key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, types)
            ):
                expected = "an integer" if types is int else "a number"
                raise ValueError(
                    f"rag.{key} must be {expected}, got {type(value).__name__}"
                )
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError(
                f"rag.max_tokens must be a positive integer, got {self.max_tokens}"
            )
        if self.min_relevance is not None:
            try:
                finite = math.isfinite(self.min_relevance)
            except OverflowError:  # int too large for a float
                finite = False
            if not finite:
                raise ValueError(
                    f"rag.min_relevance must be a finite number, got {self.min_relevance}"
                )
        for key in ("post_process_model", "post_process_prompt"):
            _require_str(f"rag.{key}", getattr(self, key))
        _require_str_list("rag.paths", self.paths)


@dataclass
class AgentConfig:
    """Configuration for agent-specific settings."""

    name: str
    avatar: str | None = None
    urls: dict[str, str] | None = None
    """Named URLs for the agent, e.g. ``{"dashboard": "https://...", "repo": "https://..."}``.

    Configured in ``gptme.toml`` as an ``[agent.urls]`` section::

        [agent.urls]
        dashboard = "https://myagent.github.io/dashboard/"
        repo      = "https://github.com/myorg/myagent"
    """
    color: str | None = None
    """Display color for the agent's name (hex, ``rgb(...)`` or a color name)."""

    def __post_init__(self) -> None:
        # Required: None would pass the shared helper, then to_dict() drops
        # it and the next load of the written [agent] table fails.
        if not isinstance(self.name, str):
            raise ValueError(
                f"agent.name must be a string, got {type(self.name).__name__}"
            )
        _require_str("agent.avatar", self.avatar)
        if self.urls is not None and not (
            isinstance(self.urls, dict)
            and all(
                isinstance(k, str) and isinstance(v, str) for k, v in self.urls.items()
            )
        ):
            raise ValueError("agent.urls must be a table of strings")
        self.color = valid_color(self.color, "agent")


@dataclass
class LessonsConfig:
    """Configuration for the lessons system."""

    dirs: list[str] = field(default_factory=list)


@dataclass
class ShellConfig:
    """Configuration for the shell tool."""

    spool_quota_mb: int = 32
    """Per-job output byte cap in MiB (default 32).

    Raise this in workspaces that run verbose commands such as ``cargo build``
    or large test suites.  The env var ``GPTME_SHELL_MAX_OUTPUT_BYTES`` and the
    ``[env] SHELL_MAX_OUTPUT_BYTES`` key still take precedence, so existing
    overrides continue to work unchanged.
    """


@dataclass
class SubagentConfig:
    """Configuration for subagent execution."""

    max_concurrent: int | None = None
    """Maximum number of concurrently running subagents.

    Controls how many subagents can run simultaneously. Excess subagents queue
    and start as slots free up. Resolution order: ``GPTME_SUBAGENT_MAX_CONCURRENT``
    env var > this field > ``min(8, cpu_count)`` default.

    Example ``gptme.toml``::

        [subagent]
        max_concurrent = 4
    """

    drain_timeout: float | None = None
    """Seconds a non-interactive parent waits for its running subagents.

    When the prompt queue is exhausted (ordinary final text) while owned
    subagents are still running, the session waits event-driven, without
    LLM polling, for at most this many seconds in total, continuing once per
    terminal result. ``0`` (default) ends immediately and cancels them with a
    warning. Explicit ``complete`` never waits. Resolution order:
    ``GPTME_SUBAGENT_DRAIN_TIMEOUT`` env var > this field > ``0``.
    """


# Raw project-config keys (top level, or inside a [prompt] table) and the
# ProjectConfig field each one sets.
_PROJECT_KEY_FIELDS = {
    "system": "system",
    "base_prompt": "base_prompt",
    "files": "files",
    "exclude": "exclude",
    "context_cmd": "context_cmd",
    "hooks": "hooks",
    "rag": "rag",
    "agent": "agent",
    "lessons": "lessons",
    "context": "context",
    "context_selector": "context",
    "plugins": "plugins",
    "plugin": "plugin",
    "env": "env",
    "mcp": "mcp",
    "subagent": "subagent",
    "shell": "shell",
    "settings": "settings",
}
# Fields that hold a table of keys of their own, as opposed to a plain value.
_SECTION_FIELDS = (
    "hooks",
    "rag",
    "agent",
    "lessons",
    "context",
    "plugins",
    "plugin",
    "env",
    "mcp",
    "subagent",
    "shell",
    "settings",
)
_PROMPT_SECTION_FIELDS = (
    "prompt",
    "system",
    "base_prompt",
    "files",
    "exclude",
    "context_cmd",
)


def _explicit_project_fields(config_data: dict) -> frozenset[str]:
    """ProjectConfig fields that ``config_data`` sets, mirroring ``from_dict``."""
    explicit: set[str] = set()
    prompt_data = config_data.get("prompt")
    if isinstance(prompt_data, dict):
        # A [prompt] table owns these keys; from_dict ignores top-level copies.
        explicit.update(
            k for k in _PROMPT_SECTION_FIELDS if prompt_data.get(k) is not None
        )
        flat_prompt_keys = set(_PROMPT_SECTION_FIELDS)
    else:
        if prompt_data is not None:
            explicit.add("prompt")
        flat_prompt_keys = set()
    explicit.update(
        name
        for key, name in _PROJECT_KEY_FIELDS.items()
        if config_data.get(key) is not None and key not in flat_prompt_keys
    )
    # An empty section table (``mcp = {}``, ``hooks = {}``) declares no key:
    # from_dict builds plain defaults for it, which must not clear the
    # inherited section.
    for section in _SECTION_FIELDS:
        if section == "hooks":
            # A bare ``[hooks]`` stays an explicit clear (gptme/gptme#6827); a null
            # ``scripts`` is dropped from the record by ``from_dict``.
            continue
        if not any(
            config_data.get(key)
            for key, name in _PROJECT_KEY_FIELDS.items()
            if name == section
        ):
            explicit.discard(section)
    return frozenset(explicit)


def _merge_mcp(base: MCPConfig | None, override: MCPConfig | None) -> MCPConfig | None:
    """Layer ``override`` over ``base`` per key, honouring the declared flags.

    A key the override did not declare (``enabled``, ``auto_start``) inherits
    from ``base``; replacing the whole object would leave it undeclared, so the
    written ``gptme.toml`` would omit it and read back as ``False``. Servers
    come from the override when it declares ``servers`` (even an empty list,
    which clears them), else from ``base``.
    """
    if base is None or override is None:
        return override
    return MCPConfig(
        enabled=override.enabled if override.enabled_declared else base.enabled,
        auto_start=(
            override.auto_start if override.auto_start_declared else base.auto_start
        ),
        servers=override.servers if override.servers_declared else base.servers,
        enabled_declared=base.enabled_declared or override.enabled_declared,
        auto_start_declared=base.auto_start_declared or override.auto_start_declared,
        servers_declared=base.servers_declared or override.servers_declared,
    )


# Project-config sections that layer per key when merged (see ``_layer``).
_SECTION_KEYS = (
    "hooks",
    "rag",
    "agent",
    "lessons",
    "plugins",
    "subagent",
    "shell",
    "settings",
)


def _declared_keys(table: dict) -> frozenset[str]:
    """Keys a raw config table sets; null values count as omitted."""
    return frozenset(k for k, v in table.items() if v is not None)


def _explicit_project_keys(config_data: dict) -> dict[str, frozenset[str]]:
    """Per-section keys that ``config_data`` sets, keyed by dotted section path.

    Mirrors ``from_dict``: only sections it builds from a table are recorded, and
    ``[context.selector]`` gets its own entry. A partial table therefore layers
    over the base per key instead of replacing the whole section.
    """
    explicit: dict[str, frozenset[str]] = {}
    for key in _SECTION_KEYS:
        table = config_data.get(key)
        if isinstance(table, dict):
            explicit[key] = _declared_keys(table)
            if key == "hooks" and not table:
                # ``scripts`` is hooks' only key: a bare ``[hooks]`` clears it.
                explicit[key] = frozenset({"scripts"})
    context = config_data.get("context")
    legacy_selector = config_data.get("context_selector")
    if isinstance(context, dict) and context:
        explicit["context"] = _declared_keys(context)
        selector = context.get("selector")
        if isinstance(selector, dict):
            explicit["context.selector"] = _declared_keys(selector)
    elif isinstance(legacy_selector, dict) and legacy_selector:
        # from_dict migrates the old [context_selector] table into [context].
        explicit["context"] = frozenset({"selector"})
        explicit["context.selector"] = _declared_keys(legacy_selector)
    return explicit


def _layer_dict(base: dict, override: dict) -> dict:
    """Layer ``override`` over ``base`` per key; nested tables layer recursively."""
    merged = dict(base)
    for key, value in override.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _layer_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _layer(
    base: Any,
    override: Any,
    path: str,
    declared: dict[str, frozenset[str]] | None,
    touched: dict[str, set[str]],
) -> Any:
    """Layer a config section over its base value.

    Tables (dataclass sections, ``env``, ``plugin`` namespaces) layer per key;
    scalars and arrays replace, so ``rag.paths = []`` still clears the base's
    paths. ``declared`` is the override's presence record: a key it does not
    list keeps the base value, which ``from_dict`` would otherwise fill with a
    default. Without a record (a config built in code) a key counts as set when
    it differs from its default. ``touched`` collects the keys that applied.
    """
    if override is None:
        return override
    if base is None:
        # Still walk an optional section to record its declared/non-default
        # keys; a later merge needs their presence even without a base object.
        base = override
    if isinstance(base, dict) and isinstance(override, dict):
        return _layer_dict(base, override)
    if not (
        is_dataclass(base)
        and is_dataclass(override)
        and not isinstance(override, type)
        and type(base) is type(override)
    ):
        return override
    keys = declared.get(path) if declared is not None else None
    overrides: dict[str, Any] = {}
    for f in fields(override):
        if not f.init or f.name.startswith("_"):
            continue
        value = getattr(override, f.name)
        if keys is not None:
            if f.name not in keys:
                continue
        else:
            default = (
                f.default_factory() if f.default_factory is not MISSING else f.default
            )
            if value == default:
                continue
        overrides[f.name] = _layer(
            getattr(base, f.name), value, f"{path}.{f.name}", declared, touched
        )
    touched.setdefault(path, set()).update(overrides)
    if path == "context" and "enabled" in overrides:
        overrides["_enabled_declared"] = True
    return replace(cast(Any, base), **overrides)


@dataclass
class ProjectConfig:
    """Project-level configuration, such as which files to include in the context by default.

    This is loaded from a gptme.toml :ref:`project-config` file in the project directory or .github directory.
    """

    _workspace: Path | None = None

    base_prompt: str | None = None
    prompt: str | None = None
    # System prompt type: "full" (default) or "short" (compact, ~60% fewer tokens).
    # Overridden by the --system CLI flag when explicitly passed.
    system: str | None = None
    files: list[str] | None = None
    exclude: list[str] = field(default_factory=list)
    context_cmd: str | None = None
    hooks: HooksConfig = field(default_factory=HooksConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    agent: AgentConfig | None = None
    lessons: LessonsConfig = field(default_factory=LessonsConfig)

    # Unified context configuration (replaces GPTME_FRESH + context_selector)
    context: ContextConfig = field(default_factory=ContextConfig)

    plugins: PluginsConfig = field(default_factory=PluginsConfig)

    subagent: SubagentConfig = field(default_factory=SubagentConfig)

    shell: ShellConfig = field(default_factory=ShellConfig)

    settings: SettingsConfig = field(default_factory=SettingsConfig)

    # Plugin-specific configuration namespace
    # Allows plugins to have their own config sections like [plugin.retrieval]
    # These are preserved as raw dicts for plugins to validate and use
    plugin: dict[str, dict] = field(default_factory=dict)

    env: dict[str, str] = field(default_factory=dict)
    mcp: MCPConfig | None = None
    # Set by trust.withhold_untrusted() on the copy whose sensitive surfaces were
    # removed; points at the full config so the trust prompt can show them.
    _untrusted_original: "ProjectConfig | None" = field(
        default=None, repr=False, compare=False
    )
    # Fields the source dict set explicitly (from_dict only). merge() uses it to
    # tell an explicit reset (``hooks.scripts = []``) from an omitted section.
    _explicit_fields: frozenset[str] | None = field(
        default=None, repr=False, compare=False
    )
    # Per-section keys the source dict set (from_dict only), by dotted section
    # path. merge() layers a partial table over the base per key with it.
    _explicit_keys: dict[str, frozenset[str]] | None = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def from_dict(cls, config_data: dict, workspace: Path | None = None) -> Self:
        """Create a ProjectConfig instance from a dictionary. Warns about unknown keys."""
        # Before the presence record: a null declares nothing (it is omitted).
        # Work on copies of the nested tables: the caller's dict keeps its nulls.
        for section in ("mcp", "hooks"):
            if isinstance(config_data.get(section), dict):
                config_data[section] = dict(config_data[section])
        _drop_null_keys(config_data.get("mcp"), _MCP_NULLABLE_KEYS)
        # ``scripts`` is the only recognised ``hooks`` key, so a null there
        # declares nothing and keeps the inherited hooks, whatever unknown keys
        # sit beside it. A bare ``[hooks]`` (empty from the start) stays
        # explicit and still clears them.
        hooks_scripts_null = _drop_null_keys(config_data.get("hooks"), ("scripts",))
        explicit_fields = _explicit_project_fields(config_data)
        explicit_keys = _explicit_project_keys(config_data)
        if hooks_scripts_null:
            explicit_fields = explicit_fields - {"hooks"}
            # The null was dropped above, so ``hooks`` looks like a bare
            # ``[hooks]`` clear to ``_explicit_project_keys``; it is not one.
            explicit_keys.pop("hooks", None)
        # Support new "prompt" section or old-style base_prompt + files + context_cmd
        prompt_data = config_data.pop("prompt", None)
        system: str | None = None
        if isinstance(prompt_data, dict):
            # New format: [prompt] section with nested values
            prompt_data = dict(prompt_data)
            prompt = _require_str("prompt.prompt", prompt_data.pop("prompt", None))
            system = prompt_data.pop("system", None)
            base_prompt = _require_str(
                "prompt.base_prompt", prompt_data.pop("base_prompt", None)
            )
            files = _require_str_list("prompt.files", prompt_data.pop("files", None))
            exclude = _require_str_list(
                "prompt.exclude", prompt_data.pop("exclude", [])
            )
            context_cmd = _require_str(
                "prompt.context_cmd", prompt_data.pop("context_cmd", None)
            )
            if prompt_data:
                logger.warning(
                    f"Unknown keys in prompt config: {list(prompt_data)} (ignored)"
                )
        else:
            # Old format: flat structure, prompt_data contains the prompt string
            prompt = _require_str("prompt", prompt_data)
            # to_dict() writes system and exclude at the top level, so read them back here
            system = config_data.pop("system", None)
            if system is not None and (
                not isinstance(system, str)
                or system not in VALID_PROJECT_SYSTEM_PROMPTS
            ):
                # A top-level ``system`` was an ignored unknown key before
                # to_dict() wrote it, so a bad value must not fail the load.
                logger.warning(
                    f"Invalid top-level system {system!r} in project config (ignored)"
                )
                system = None
                # An ignored value declares nothing, so it must not clear the
                # ``system`` inherited from a lower layer on merge.
                explicit_fields = explicit_fields - {"system"}
            base_prompt = _require_str(
                "base_prompt", config_data.pop("base_prompt", None)
            )
            files = _require_str_list("files", config_data.pop("files", None))
            exclude = _require_str_list("exclude", config_data.pop("exclude", []))
            context_cmd = _require_str(
                "context_cmd", config_data.pop("context_cmd", None)
            )

        if system is not None and (
            not isinstance(system, str) or system not in VALID_PROJECT_SYSTEM_PROMPTS
        ):
            valid = ", ".join(sorted(VALID_PROJECT_SYSTEM_PROMPTS))
            raise ValueError(f"prompt.system must be one of: {valid}")

        hooks_data = _pop_object_section(config_data, "hooks")
        script_hooks_data = hooks_data.pop("scripts", [])
        if not isinstance(script_hooks_data, list):
            raise ValueError("hooks.scripts must be a list")
        if hooks_data:
            logger.warning(
                f"Unknown keys in hooks config: {list(hooks_data)} (ignored)"
            )
        script_hooks = [
            _build_section("hooks.scripts", ScriptHookConfig, hook_data)
            for hook_data in script_hooks_data
            if isinstance(hook_data, dict)
        ]
        if len(script_hooks) != len(script_hooks_data):
            raise ValueError("each hooks.scripts entry must be an object")
        hooks = HooksConfig(scripts=script_hooks)

        rag = _build_section("rag", RagConfig, _pop_object_section(config_data, "rag"))

        agent_data = config_data.pop("agent", None)
        if agent_data is not None and not isinstance(agent_data, dict):
            raise ValueError("agent must be an object")
        agent = (
            _build_section("agent", AgentConfig, agent_data)
            if agent_data is not None
            else None
        )

        lessons_data = _pop_object_section(config_data, "lessons")
        lessons = LessonsConfig(
            dirs=_require_str_list("lessons.dirs", lessons_data.pop("dirs", []))
        )
        if lessons_data:
            logger.warning(
                f"Unknown keys in lessons config: {list(lessons_data)} (ignored)"
            )

        # Handle unified context config (replaces GPTME_FRESH + context_selector)
        # Support both old and new config formats for backward compatibility
        context_data = _pop_object_section(config_data, "context")
        context_selector_data = _pop_object_section(config_data, "context_selector")

        # If new [context] section exists, use it
        if context_data:
            context = ContextConfig.from_dict(context_data)
        # Otherwise, migrate old config format
        elif context_selector_data:
            # Create ContextConfig with selector from old config
            selector = ContextSelectorConfig.from_dict(context_selector_data)
            context = ContextConfig(enabled=False, selector=selector)
        else:
            # No config, use defaults
            context = ContextConfig()

        plugins_data = _pop_object_section(config_data, "plugins")
        plugins = PluginsConfig(
            paths=_require_str_list("plugins.paths", plugins_data.pop("paths", [])),
            enabled=(
                _require_str_list("plugins.enabled", plugins_data.pop("enabled"))
                if "enabled" in plugins_data
                else None
            ),
        )
        if plugins_data:
            logger.warning(
                f"Unknown keys in plugins config: {list(plugins_data)} (ignored)"
            )
        env_source = (
            path_with_tilde(workspace / "gptme.toml")
            if workspace is not None
            else "project config"
        )
        env = _stringify_env(
            _drop_malformed_env_entries(
                _pop_object_section(config_data, "env"), env_source
            )
        )
        mcp: MCPConfig | None = None
        mcp_data = config_data.pop("mcp", None)
        if mcp_data is not None and not isinstance(mcp_data, dict):
            raise ValueError("mcp must be an object")
        if mcp_data:
            # JSON null in an agent-creation payload means omitted, as for the other
            # project section keys: inherit it, don't treat it as a malformed flag.
            mcp_data = {k: v for k, v in mcp_data.items() if v is not None}
            _disable_malformed_mcp_flags(mcp_data, "the project config")
            mcp = MCPConfig.from_dict(mcp_data)

        # Extract plugin-prefixed keys (e.g., [plugin.retrieval] -> plugin["retrieval"])
        # This allows plugins to have their own config sections without triggering warnings
        plugin_config: dict[str, dict] = {}
        plugin_data = config_data.pop("plugin", None)
        if plugin_data is not None:
            # Handle [plugin] section with nested subsections
            if not isinstance(plugin_data, dict):
                raise ValueError("plugin must be an object")
            plugin_config = _drop_malformed_plugin_tables(plugin_data)

        subagent = _build_section(
            "subagent", SubagentConfig, _pop_object_section(config_data, "subagent")
        )

        shell = _build_section(
            "shell", ShellConfig, _pop_object_section(config_data, "shell")
        )

        settings_data = _pop_object_section(config_data, "settings")
        # `gear` was removed; discard it from older project configs.
        settings_data.pop("gear", None)
        settings = _build_section("settings", SettingsConfig, settings_data)
        # Warn about unknown keys and drop them instead of passing them through
        # as kwargs (which would crash with "unexpected keyword argument").
        if config_data:
            logger.warning(
                f"Unknown keys in project config: {list(config_data.keys())} (ignored)"
            )

        return cls(
            _workspace=workspace,
            prompt=prompt,
            system=system,
            base_prompt=base_prompt,
            files=files,
            exclude=exclude,
            context_cmd=context_cmd,
            hooks=hooks,
            rag=rag,
            agent=agent,
            lessons=lessons,
            context=context,
            plugins=plugins,
            plugin=plugin_config,
            env=env,
            mcp=mcp,
            subagent=subagent,
            shell=shell,
            settings=settings,
            _explicit_fields=explicit_fields,
            _explicit_keys=explicit_keys,
        )

    def merge(self, other: Self) -> Self:
        """Merge another ProjectConfig into this one.

        Fields ``other`` sets override this config's value; the rest are kept.
        For a config parsed by ``from_dict`` "sets" means the source dict named
        the field with a non-null value. An explicit empty or default value
        (``exclude = []``) clears the inherited one. For a config built in code,
        which carries no presence record, it means the value differs from the
        default.

        Section tables (``rag``, ``hooks``, ``agent``, ``lessons``, ``plugins``,
        ``context`` and ``context.selector``, ``subagent``, ``shell``,
        ``settings``, ``mcp``, ``env`` and the ``plugin`` namespaces) layer per
        key: a partial table keeps the base's other keys, and an empty table
        changes nothing. Scalars and arrays replace as a unit, so
        ``rag.paths = []`` or ``hooks.scripts = []`` still clears the inherited
        list. Values stay typed: merging through ``to_dict()`` turned nested
        configs such as ``agent`` into plain dicts and replaced every field of
        ``self`` with ``other``'s defaults.
        """
        explicit = other._explicit_fields
        declared = other._explicit_keys if explicit is not None else None
        touched: dict[str, set[str]] = {}
        overrides: dict[str, Any] = {}
        for f in fields(other):
            if not f.init or f.name.startswith("_"):
                continue
            value = getattr(other, f.name)
            if explicit is not None:
                if f.name not in explicit:
                    continue
            else:
                default = (
                    f.default_factory()
                    if f.default_factory is not MISSING
                    else f.default
                )
                if value == default:
                    continue
            base_value = getattr(self, f.name)
            overrides[f.name] = (
                _merge_mcp(base_value, value)
                if f.name == "mcp"
                else _layer(base_value, value, f.name, declared, touched)
            )
        merged = replace(self, **overrides)
        # Keep the base's presence record through a merge with a code-built
        # config, adding the fields that merge overrode, so a later merge still
        # sees an explicit clear (``exclude = []``) as an override.
        base_fields = self._explicit_fields
        base_keys = self._explicit_keys
        if base_fields is None and explicit is not None:
            # Materialize the code-built base's non-default presence before
            # combining it with a parsed override (including explicit clears).
            inferred: dict[str, set[str]] = {}
            present = set()
            for f in fields(self):
                if not f.init or f.name.startswith("_"):
                    continue
                default = (
                    f.default_factory()
                    if f.default_factory is not MISSING
                    else f.default
                )
                value = getattr(self, f.name)
                if value != default:
                    present.add(f.name)
                    _layer(default, value, f.name, None, inferred)
            base_fields = frozenset(present)
            base_keys = {path: frozenset(keys) for path, keys in inferred.items()}
        merged._explicit_fields = (
            base_fields | (explicit if explicit is not None else overrides.keys())
            if base_fields is not None
            else None
        )
        if base_keys is not None:
            keys = dict(base_keys)
            for path, applied in (
                declared if declared is not None else touched
            ).items():
                keys[path] = keys.get(path, frozenset()) | frozenset(applied)
            merged._explicit_keys = keys
        else:
            merged._explicit_keys = None
        # ``to_dict`` skips private fields, so the withheld source pointer would
        # be dropped and a withheld config would look like its own full config
        # (the trust prompt would then disclose only the shell surfaces).
        if (
            self._untrusted_original is not None
            or other._untrusted_original is not None
        ):
            merged._untrusted_original = (self._untrusted_original or self).merge(
                other._untrusted_original or other
            )
        return merged

    def to_dict(self) -> dict:
        """Convert to a sparse dictionary, retaining explicitly declared defaults."""

        # Custom function to handle Path objects and skip private fields during serialization
        def _dict_factory(items):
            result = {}
            for key, value in items:
                if key.startswith("_"):
                    continue
                if isinstance(value, Path):
                    result[key] = str(path_with_tilde(value))
                else:
                    result[key] = value
            return result

        # Remove None values (including in nested dicts)
        def remove_none_values(d):
            if not isinstance(d, dict):
                return d
            return {k: remove_none_values(v) for k, v in d.items() if v is not None}

        def sparse_section(value: Any, raw_value: Any, path: str) -> Any:
            """Keep declared keys and non-default values without emitting siblings."""
            if not is_dataclass(value) or isinstance(value, type):
                return remove_none_values(raw_value)
            result = {}
            declared = (self._explicit_keys or {}).get(path, frozenset())
            for f in fields(value):
                if f.name.startswith("_"):
                    continue
                item = getattr(value, f.name)
                default = (
                    f.default_factory()
                    if f.default_factory is not MISSING
                    else f.default
                )
                explicit = f.name in declared
                if isinstance(value, ContextConfig) and f.name == "enabled":
                    explicit = value._enabled_declared
                if item is None or (item == default and not explicit):
                    continue
                result[f.name] = sparse_section(
                    item, raw_value[f.name], f"{path}.{f.name}"
                )
            return result

        defaults = type(self)()
        raw = asdict(self, dict_factory=_dict_factory)
        config_dict: dict = {}
        for f in fields(self):
            name = f.name
            if name.startswith("_") or name == "mcp":
                continue
            val = getattr(self, name)
            default_val = getattr(defaults, name)
            if is_dataclass(val) and not isinstance(val, type):
                section = sparse_section(val, raw[name], name)
                if section:
                    config_dict[name] = section
                continue
            explicit = name in (self._explicit_fields or ())
            if val is None or (val == default_val and not explicit):
                continue
            config_dict[name] = remove_none_values(raw[name])

        if self.mcp is not None:
            config_dict["mcp"] = self.mcp.to_dict()
            if not self.mcp.servers_declared and not self.mcp.servers:
                config_dict["mcp"].pop("servers", None)

        return config_dict
