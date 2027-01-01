"""Project configuration loading.

Handles loading project-level configuration from gptme.toml files
in workspace directories, with caching and local config merging.
"""

import logging
import stat
from functools import lru_cache
from pathlib import Path

import tomlkit

from ..util import path_with_tilde
from ._plugins_migration import (
    find_generated_empty_enabled,
    remember_generated,
)
from .models import AgentConfig, ProjectConfig, _disable_malformed_mcp_flags
from .trust import withhold_untrusted
from .user import (
    InvalidConfigError,
    _merge_config_data,
    _read_config_text,
    _validate_mcp_server_flags,
)

logger = logging.getLogger(__name__)


# Track which workspaces we've logged config loading for (to avoid duplicate logs)
_config_logged_workspaces: set[Path] = set()


def get_project_config(
    workspace: Path | None, *, quiet: bool = False
) -> ProjectConfig | None:
    """
    Get a cached copy of or load the project configuration from a gptme.toml file in the workspace or .github directory.

    Args:
        workspace: Path to the workspace directory
        quiet: If True, suppress log messages (useful for metadata lookups)

    Run :func:`reload_config` or :func:`Config.from_workspace` to reset cache and reload the project config.
    """
    if workspace is None:
        return None

    for config_path in (workspace / "gptme.toml", workspace / ".github" / "gptme.toml"):
        config = load_project_config_file(config_path, workspace, quiet=quiet)
        if config is not None:
            return config
    return None


def load_project_config_file(
    config_path: Path, workspace: Path, *, quiet: bool = False
) -> ProjectConfig | None:
    """Load one project config file.

    A ``gptme.local.toml`` beside it is merged only into a ``gptme.toml``.

    Returns None if *config_path* is not a readable file, and raises
    :class:`InvalidConfigError` if its content is invalid.
    """
    config_text = _read_optional_config(config_path)
    if config_text is None:
        return None
    local_config_path = config_path.parent / "gptme.local.toml"
    local_text = None
    if config_path.name == "gptme.toml":
        local_text = _read_optional_config(local_config_path)

    # Use the same text snapshot for the cache key and parsing. A separate
    # digest read could cache a concurrent edit under the previous content's
    # key, then return the wrong config when that previous content is restored.
    # The files are small; reading them is cheap next to parsing and validation.
    try:
        config, generated = _get_project_config_cached(
            workspace, config_text, local_text, config_path
        )
    except (tomlkit.exceptions.TOMLKitError, ValueError) as exc:
        culprit = _blame_project_config(
            config_path, config_text, local_config_path, local_text
        )
        raise InvalidConfigError(f"Invalid project config {culprit}: {exc}") from exc

    # Here and not in the cached function, which does not run when a file is restored
    remember_generated(workspace, generated)

    # Log only on first non-quiet access per workspace
    if not quiet and workspace not in _config_logged_workspaces:
        _config_logged_workspaces.add(workspace)
        logger.info(f"Using project configuration at {path_with_tilde(config_path)}")
        if local_text is not None:
            logger.info(
                f"Using local configuration from {path_with_tilde(local_config_path)}"
            )

    # Untrusted projects must not reach MCP spawns, plugin code, [env] or rag.
    return withhold_untrusted(config)


def get_agent_config(workspace: Path | None) -> AgentConfig | None:
    """The ``[agent]`` section of a workspace, for showing who the agent is.

    A name or avatar is not worth failing for: lists of conversations and agents
    read the config of every agent, and one with a typo must not hide the rest.
    So an invalid config gives a warning and None here, where
    :func:`get_project_config` raises.
    """
    try:
        config = get_project_config(workspace, quiet=True)
    except InvalidConfigError as exc:
        _warn_unreadable_agent(str(exc))
        return None
    return config.agent if config else None


@lru_cache(maxsize=64)
def _warn_unreadable_agent(error: str) -> None:
    """Warn once per error; the lists are read again every few seconds."""
    logger.warning("Agent name and settings not available: %s", error)


def _blame_project_config(
    config_path: Path,
    config_text: str,
    local_path: Path,
    local_text: str | None,
) -> str:
    """Name the file behind a project config error.

    A syntax error belongs to the one file that fails to parse. A validation
    error of the merged result can come from either file, so name both.
    """
    for path, text in ((config_path, config_text), (local_path, local_text)):
        if text is None:
            continue
        try:
            tomlkit.loads(text)
        except tomlkit.exceptions.TOMLKitError:
            return str(path)
    if local_text is None:
        return str(config_path)
    return f"{config_path} (merged with {local_path})"


def _read_optional_config(path: Path) -> str | None:
    """Read one config snapshot, or None if the path is not a readable file.

    A directory, FIFO, or unreadable path named ``gptme.toml`` is not a config
    file. Catch ``OSError`` (not only ``FileNotFoundError``) so the caller can
    try the next candidate instead of aborting prompt assembly. Check for a
    regular file first: opening a FIFO with no writer blocks forever rather
    than raising.
    """
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            _warn_ignored_config(str(path), "not a regular file")
            return None
        return _read_config_text(path)
    except (FileNotFoundError, NotADirectoryError):
        # An absent candidate is normal, but a broken symlink is an existing
        # config entry whose settings cannot be loaded.
        if path.is_symlink():
            _warn_ignored_config(str(path), "symlink target is unavailable")
        return None
    except OSError as e:
        _warn_ignored_config(str(path), e.strerror or type(e).__name__)
        return None


@lru_cache(maxsize=64)
def _warn_ignored_config(path: str, reason: str) -> None:
    """Warn once per path and reason that an existing config was skipped.

    Prompt assembly reads project config on every call, so an unreadable
    ``gptme.toml`` would otherwise warn on every step — or, before this,
    be ignored with no hint why the user's settings had no effect.
    """
    logger.warning("Ignoring project config %s: %s", path, reason)


@lru_cache(maxsize=4)
def _get_project_config_cached(
    workspace: Path,
    config_text: str,
    local_text: str | None,
    config_path: Path,
) -> tuple[ProjectConfig, str | None]:
    """Parse and validate the exact text snapshots used as cache keys.

    Also returns the file in which gptme wrote an empty plugin allowlist, if any.

    Args:
        workspace: Path to the workspace directory
        config_text: Project config contents
        local_text: Local override contents, or None if absent
        config_path: Actual main config path, including the .github fallback
    """
    config_data = tomlkit.loads(config_text).unwrap()
    layers = [(str(path_with_tilde(config_path)), config_data)]

    # Merge local config into main config
    if local_text is not None:
        local_config_data = tomlkit.loads(local_text).unwrap()
        local_path = config_path.parent / "gptme.local.toml"
        layers.append((str(path_with_tilde(local_path)), local_config_data))
    # Per file and before the merge, so the warning names the file to fix.
    for source, data in layers:
        _disable_malformed_mcp_flags(data.get("mcp"), source)
        # A table-shaped [mcp.servers.NAME] override would be dropped by
        # the merge, leaving the server it meant to disable enabled.
        _validate_mcp_server_flags(data, source)
    if local_text is not None:
        config_data = _merge_config_data(config_data, local_config_data)

    generated = find_generated_empty_enabled(layers)  # before from_dict()
    return ProjectConfig.from_dict(config_data, workspace=workspace), generated
