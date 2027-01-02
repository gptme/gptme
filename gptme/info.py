"""
System and environment information utilities.

Provides functions to inspect gptme's installation state, configuration,
and runtime environment. Used by both `--version` and `gptme-doctor`.
"""

import importlib
import importlib.metadata
import json
import platform
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.request import url2pathname

from packaging.requirements import InvalidRequirement, Requirement

from .__version__ import __version__
from .dirs import get_logs_dir


@dataclass
class ExtraInfo:
    """Information about an optional dependency/extra."""

    name: str
    installed: bool
    description: str
    packages: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)  # not for this Python

    @property
    def installable(self) -> bool:
        """Whether installing the extra adds anything that is missing."""
        return not self.missing or any(p not in self.unsupported for p in self.missing)

    @property
    def missing_note(self) -> str:
        """What is missing and why, or "" if that is simply the whole extra."""
        if len(self.missing) == len(self.packages) and not self.unsupported:
            return ""
        reason = f" (not for Python {platform.python_version()})"
        return ", ".join(p + reason * (p in self.unsupported) for p in self.missing)


@dataclass
class InstallInfo:
    """Information about how gptme was installed."""

    method: str  # pip, pipx, uv, poetry, unknown
    editable: bool
    path: str | None = None


# Human-friendly descriptions for extras (optional enhancement)
# If an extra isn't listed here, its name will be used as description
_EXTRA_DESCRIPTIONS = {
    "browser": "Web browsing with Playwright",
    "server": "REST API server",
    "datascience": "Data science tools (numpy, pandas, matplotlib)",
    "dspy": "DSPy & embeddings for RAG/lessons",
    "telemetry": "OpenTelemetry instrumentation",
    "acp": "Agent Client Protocol support",
    "sounds": "Tool sound notifications (sounddevice + scipy)",
    "docs": "PDF and better HTML reading",
    "kernel": "Python tool in a separate Jupyter kernel",
    "sandbox": "Sandboxed code execution with Wasmtime",
    "swebench": "SWE-bench evals",
    "tui": "Terminal UI",
}

# Internal/build extras that aren't useful to show in --version
_INTERNAL_EXTRAS = {"all", "eval", "pyinstaller"}

# Cache for parsed extras
_EXTRAS_CACHE: list[ExtraInfo] | None = None


def _file_url_to_path(url: str) -> str | None:
    """Convert an absolute ``file://`` URL from package metadata to a path."""
    if not url.startswith("file://"):
        return None
    return url2pathname(url[7:])


def _load_toml_data(pyproject_path: Path) -> dict:
    """Load TOML data using whichever parser is available."""
    toml_module = None
    for module_name in ("tomllib", "tomli", "tomlkit"):
        try:
            toml_module = importlib.import_module(module_name)
            break
        except ImportError:
            continue

    if toml_module is None:
        return {}

    try:
        with pyproject_path.open("rb") as f:
            data = toml_module.load(f)
    except Exception:
        return {}

    return dict(data) if isinstance(data, Mapping) else {}


def _requirement_package_name(requirement: str) -> str | None:
    """Extract the distribution name from a dependency specifier."""
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    if not match:
        return None
    return match.group(1)


def _excluding_marker(requirement: str, extra: str) -> str | None:
    """The marker that makes pip skip a requirement of an extra here, if it does."""
    try:
        marker = Requirement(requirement).marker
    except InvalidRequirement:
        return None
    if marker is None or marker.evaluate({"extra": extra}):
        return None
    return str(marker)


def _add_package(extra: ExtraInfo, requirement: str) -> None:
    """Add a requirement to an extra, unless only other platforms need it."""
    name = _requirement_package_name(requirement)
    if not name:
        return
    marker = _excluding_marker(requirement, extra.name)
    if marker is None:
        if name in extra.unsupported:  # listed once per Python version
            extra.unsupported.remove(name)
    elif name in extra.packages or not re.search(r"python_(full_)?version", marker):
        return
    else:
        extra.unsupported.append(name)
    if name not in extra.packages:
        extra.packages.append(name)


def _new_extra(name: str) -> ExtraInfo:
    """An extra without packages yet. get_installed_extras() sets `installed`."""
    description = _EXTRA_DESCRIPTIONS.get(name, name.replace("_", " ").title())
    return ExtraInfo(name=name, installed=False, description=description)


def _parse_extras_from_pyproject(pyproject_path: Path) -> list[ExtraInfo]:
    """Parse extras from pyproject.toml as a fallback for editable installs.

    Poetry editable installs don't populate Provides-Extra in package metadata.
    This fallback reads pyproject.toml directly when that happens.
    """
    data = _load_toml_data(pyproject_path)
    if not data:
        return []

    extras_dict: dict[str, list[str]] = data.get("tool", {}).get("poetry", {}).get(
        "extras", {}
    ) or data.get("project", {}).get("optional-dependencies", {})
    if not extras_dict:
        return []

    result = []
    for name, packages in sorted(extras_dict.items()):
        if name in _INTERNAL_EXTRAS:
            continue
        extra = _new_extra(name)
        for package in packages:
            if isinstance(package, str):
                _add_package(extra, package)
        result.append(extra)
    return result


def _parse_extras_from_metadata() -> list[ExtraInfo]:
    """Parse extras from package metadata.

    Dynamically reads extras and their dependencies from the installed
    gptme package metadata, ensuring the list stays in sync with pyproject.toml.
    Falls back to reading pyproject.toml directly when the editable install
    (e.g. Poetry or uv) does not populate Provides-Extra in the metadata.
    """
    try:
        dist = importlib.metadata.distribution("gptme")
    except importlib.metadata.PackageNotFoundError:
        return []

    # Get list of extras from package metadata
    all_extras = dist.metadata.get_all("Provides-Extra") or []
    extras = [e for e in all_extras if e not in _INTERNAL_EXTRAS]

    # Fallback: Poetry and uv editable installs often omit Provides-Extra.
    # Read pyproject.toml from the install source directory instead.
    if not extras:
        try:
            direct_url = dist.read_text("direct_url.json")
            if direct_url:
                url_data = json.loads(direct_url)
                dir_info = url_data.get("dir_info", {})
                if dir_info.get("editable"):
                    src_url = url_data.get("url", "")
                    if src_path := _file_url_to_path(src_url):
                        src_dir = Path(src_path)
                        pyproject = src_dir / "pyproject.toml"
                        if pyproject.exists():
                            return _parse_extras_from_pyproject(pyproject)
        except Exception:
            pass
        return []

    # Parse dependencies for each extra from Requires-Dist
    requires = dist.requires or []
    result = {name: _new_extra(name) for name in sorted(extras)}

    # Pattern to match extra markers like: extra == "name" or extra == 'name'
    extra_pattern = re.compile(r'extra\s*==\s*["\'](\w+)["\']')

    for req in requires:
        if "extra ==" not in req and "extra==" not in req:
            continue

        # Find all extras this requirement belongs to
        for match in extra_pattern.finditer(req):
            extra_name = match.group(1)
            if extra_name in result:
                _add_package(result[extra_name], req)

    return list(result.values())


def _get_extras() -> list[ExtraInfo]:
    """Get extras list, using cache if available."""
    global _EXTRAS_CACHE
    if _EXTRAS_CACHE is None:
        _EXTRAS_CACHE = _parse_extras_from_metadata()
    return _EXTRAS_CACHE


def _is_package_installed(name: str) -> bool:
    """Check if a package is installed, by its name on PyPI.

    Not by import name: that can be anything (agent-client-protocol is `acp`).
    """
    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def get_install_info() -> InstallInfo:
    """Detect how gptme was installed."""
    try:
        dist = importlib.metadata.distribution("gptme")

        # Check installer
        try:
            installer = (dist.read_text("INSTALLER") or "").strip().lower()
        except (FileNotFoundError, OSError):
            installer = "unknown"

        # Check if editable via direct_url.json
        editable = False
        path = None
        try:
            direct_url_text = dist.read_text("direct_url.json")
            if direct_url_text:
                data = json.loads(direct_url_text)
                editable = data.get("dir_info", {}).get("editable", False)
                url = data.get("url", "")
                path = _file_url_to_path(url)
        except (FileNotFoundError, OSError, json.JSONDecodeError, KeyError):
            pass

        # Determine method
        if installer == "uv":
            method = "uv"
        elif installer == "poetry":
            method = "poetry"
        elif installer == "pip":
            # Check if installed via pipx (lives in ~/.local/pipx/)
            if path and "pipx" in path:
                method = "pipx"
            else:
                method = "pip"
        else:
            method = installer or "unknown"

        return InstallInfo(method=method, editable=editable, path=path)

    except importlib.metadata.PackageNotFoundError:
        return InstallInfo(method="unknown", editable=False)


def get_installed_extras() -> list[ExtraInfo]:
    """Get list of extras with their installation status.

    An extra needs all its packages: one may be there for another reason, like
    pydantic, which is in `server` but which gptme always has.
    """
    result = []
    for extra in _get_extras():
        if not extra.packages:
            continue  # nothing to install, so always "not installed" (computer, minimal)
        missing = [p for p in extra.packages if not _is_package_installed(p)]
        result.append(replace(extra, installed=not missing, missing=missing))
    return result


def get_complete_extras() -> list[str]:
    """Names of the installed extras."""
    return [extra.name for extra in get_installed_extras() if extra.installed]


def get_available_providers() -> list[str]:
    """Get list of configured/available LLM providers."""
    try:
        from .llm import list_available_providers

        providers = list_available_providers()
        return [name for name, _ in providers]
    except (ImportError, OSError, ValueError, RuntimeError):
        return []


def get_default_model() -> str | None:
    """Get the default model from config."""
    try:
        from .config import get_config

        config = get_config()
        return config.get_env("MODEL") or None
    except (ImportError, OSError, ValueError, RuntimeError):
        return None


def get_tool_count() -> int:
    """Get count of available tools."""
    try:
        from .tools import get_available_tools

        tools = get_available_tools(include_mcp=False)
        return sum(1 for t in tools if t.is_available)
    except (ImportError, OSError, ValueError, RuntimeError):
        return 0


def get_quick_health() -> tuple[int, int, int]:
    """Get quick health check counts (ok, warnings, errors).

    This is a fast check that doesn't validate API keys.
    """
    ok = 0
    warnings = 0
    errors = 0

    # Check basic tools
    required_tools = ["python3", "git"]
    for tool in required_tools:
        if shutil.which(tool):
            ok += 1
        else:
            errors += 1

    # Check optional tools
    optional_tools = ["gh", "tmux"]
    for tool in optional_tools:
        if shutil.which(tool):
            ok += 1
        else:
            warnings += 1

    # Check providers configured
    providers = get_available_providers()
    if providers:
        ok += 1
    else:
        warnings += 1

    # Check config exists
    config_info = get_config_info()
    if config_info["config_exists"]:
        ok += 1
    else:
        warnings += 1

    return ok, warnings, errors


def get_system_info() -> dict:
    """Get system information."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "platform_version": platform.release(),
        "machine": platform.machine(),
    }


def get_config_info() -> dict:
    """Get configuration information."""
    from .config import config_path, get_project_config

    info = {
        "logs_dir": str(get_logs_dir()),
        "config_path": config_path,
        "config_exists": Path(config_path).exists(),
    }

    # Check for project config
    cwd = Path.cwd()
    project_cfg = get_project_config(cwd, quiet=True)
    if project_cfg:
        # Try common locations
        for cfg_path in [cwd / "gptme.toml", cwd / ".github" / "gptme.toml"]:
            if cfg_path.exists():
                info["project_config"] = str(cfg_path)
                break

    return info


def format_version_info(verbose: bool = False, output_json: bool = False) -> str:
    """Format version information for display.

    Args:
        verbose: Include additional details like provider list and config paths
        output_json: Return JSON format instead of human-readable
    """
    # Gather all info
    sys_info = get_system_info()
    config_info = get_config_info()
    install_info = get_install_info()
    extras = get_installed_extras()
    providers = get_available_providers()
    default_model = get_default_model()
    tool_count = get_tool_count()
    ok, warnings, errors = get_quick_health()

    def describe(extra: ExtraInfo) -> str:
        note = extra.missing_note
        return f"{extra.description}; missing: {note}" if note else extra.description

    installed_extras = [e.name for e in extras if e.installed]
    not_installed_extras = [e.name for e in extras if not e.installed]

    if output_json:
        data = {
            "version": __version__,
            "python": sys_info["python_version"],
            "platform": sys_info["platform"],
            "install": {
                "method": install_info.method,
                "editable": install_info.editable,
                "path": install_info.path,
            },
            "extras": {
                "installed": installed_extras,
                "not_installed": not_installed_extras,
            },
            "providers": providers,
            "default_model": default_model,
            "tools": tool_count,
            "health": {"ok": ok, "warnings": warnings, "errors": errors},
            "paths": {
                "logs": str(get_logs_dir()),
                "config": config_info["config_path"],
                "project_config": config_info.get("project_config"),
            },
        }
        return json.dumps(data, indent=2)

    # Human-readable format
    lines = [f"gptme v{__version__}"]

    # System info with install method
    install_str = install_info.method
    if install_info.editable:
        install_str += " (editable)"
    lines.append(
        f"Python {sys_info['python_version']} on {sys_info['platform']} [{install_str}]"
    )

    # Default model if set
    if default_model:
        lines.append(f"Model: {default_model}")

    # Logs directory
    lines.append(f"Logs: {get_logs_dir()}")

    # Installed extras
    if installed_extras or verbose:
        lines.append("")
        lines.append("Extras:")
        lines.extend(f"  ✓ {extra}" for extra in sorted(installed_extras))
        if verbose:
            lines.extend(
                f"  ✗ {e.name} ({describe(e)})"
                for e in sorted(
                    [e for e in extras if not e.installed], key=lambda e: e.name
                )
            )

    # Providers
    if providers:
        lines.append("")
        if verbose or len(providers) <= 3:
            lines.append(f"Providers: {', '.join(providers)}")
        else:
            lines.append(f"Providers: {len(providers)} configured")

    # Tools count
    if tool_count:
        lines.append(f"Tools: {tool_count} available")

    # Quick health summary
    lines.append("")
    if errors > 0:
        lines.append(f"Health: ❌ {errors} errors (run `gptme-doctor` for details)")
    elif warnings > 0:
        lines.append(f"Health: ⚠️  {warnings} warnings (run `gptme-doctor` for details)")
    else:
        lines.append("Health: ✅ All good")

    # Config paths in verbose mode
    if verbose:
        lines.append("")
        lines.append(f"Config: {config_info['config_path']}")
        if "project_config" in config_info:
            lines.append(f"Project: {config_info['project_config']}")
        if install_info.path:
            lines.append(f"Source: {install_info.path}")

    return "\n".join(lines)


if __name__ == "__main__":
    # Quick test
    print(format_version_info(verbose=True))
