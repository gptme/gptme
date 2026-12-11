"""Project configuration loading.

Handles loading project-level configuration from gptme.toml files
in workspace directories, with caching and local config merging.
"""

import hashlib
import logging
from functools import lru_cache
from pathlib import Path

import tomlkit

from ..util import path_with_tilde
from .models import ProjectConfig
from .trust import withhold_untrusted
from .user import _merge_config_data, _read_config_text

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

    # Key the cache on file contents, not mtimes. Two writes inside one
    # filesystem timestamp tick (coarse-mtime filesystems, fast rewrites) leave
    # mtime unchanged, and an equal-size edit also keeps st_size, so only the
    # bytes reliably bust the cache. The files are small; reading them is cheap
    # next to TOML parsing and config validation.
    config_candidates = (
        workspace / "gptme.toml",
        workspace / ".github" / "gptme.toml",
    )
    local_candidates = tuple(p.parent / "gptme.local.toml" for p in config_candidates)
    digests = tuple(_file_digest(p) for p in (*config_candidates, *local_candidates))

    # Get cached result (includes paths for logging)
    result = _get_project_config_cached(workspace, digests)
    if result is None:
        return None

    config, config_path, local_config_path = result

    # Log only on first non-quiet access per workspace
    if not quiet and workspace not in _config_logged_workspaces:
        _config_logged_workspaces.add(workspace)
        logger.info(f"Using project configuration at {path_with_tilde(config_path)}")
        if local_config_path:
            logger.info(
                f"Using local configuration from {path_with_tilde(local_config_path)}"
            )

    # Untrusted projects must not reach MCP spawns, plugin code, [env] or rag.
    return withhold_untrusted(config)


def _file_digest(path: Path) -> bytes | None:
    """Content digest of a config file, or None if it cannot be read."""
    try:
        return hashlib.blake2b(path.read_bytes(), digest_size=16).digest()
    except OSError:
        return None


@lru_cache(maxsize=4)
def _get_project_config_cached(
    workspace: Path,
    _digests: tuple[bytes | None, ...] = (),
) -> tuple[ProjectConfig, Path, Path | None] | None:
    """Internal cached implementation of get_project_config.

    Args:
        workspace: Path to the workspace directory
        _digests: Config file content digests used as cache key for invalidation

    Returns:
        Tuple of (config, config_path, local_config_path) or None if no config found.
        local_config_path is None if no local config exists.
    """
    project_config_paths = [
        p
        for p in (
            workspace / "gptme.toml",
            workspace / ".github" / "gptme.toml",
        )
        if p.exists()
    ]
    if project_config_paths:
        project_config_path = project_config_paths[0]
        # load project config
        config_data = tomlkit.loads(_read_config_text(project_config_path)).unwrap()

        # Look for local config file in the same directory
        local_config_path = project_config_path.parent / "gptme.local.toml"
        used_local_config_path: Path | None = None
        if local_config_path.exists():
            used_local_config_path = local_config_path
            local_config_data = tomlkit.loads(
                _read_config_text(local_config_path)
            ).unwrap()

            # Merge local config into main config
            config_data = _merge_config_data(config_data, local_config_data)

        config = ProjectConfig.from_dict(config_data, workspace=workspace)
        return (config, project_config_path, used_local_config_path)
    return None
