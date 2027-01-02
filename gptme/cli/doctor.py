"""
Diagnostic command for gptme system health.

Usage:
    gptme-doctor              # Run all diagnostics
    gptme-doctor --verbose    # Include detailed output
    gptme-doctor --fix        # Interactively repair provider setup
"""

import importlib.util
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..__version__ import __version__
from ..config import (
    Config,
    MCPServerConfig,
    config_path,
    get_config,
    get_model_source_origin,
    resolve_model_source,
)
from ..credentials import (
    STORED_CREDENTIALS_SOURCE,
    get_credentials_dir,
    get_stored_api_key,
)
from ..info import get_config_info, get_installed_extras
from ..util.env_file import load_user_dotenv
from ..util.install import (
    detect_install_environment,
    get_browser_install_command,
    get_extras_install_command,
    get_upgrade_command,
)
from ..util.stdio import allow_unencodable_stdout

# NOTE: gptme.llm (providers/models/validate) is imported inside the checks that
# need it: it costs ~100+ ms and `gptme-doctor --help` does not use it.

if TYPE_CHECKING:
    from ..plugins import Plugin

logger = logging.getLogger(__name__)
console = Console()

# Placeholder API keys that are commonly left in config as scaffolding. A
# provider is marked "available" whenever its key env var is set, so the doctor
# would otherwise validate these against the live API and report a critical
# ERROR for a key the user never intended to use. Treat them as not-configured
# instead. Exact-match only, so a real key that merely contains a token like
# "test" is never misclassified.
_PLACEHOLDER_API_KEYS = frozenset(
    {
        "test",
        "testing",
        "dummy",
        "dummy-key",
        "placeholder",
        "changeme",
        "your-api-key",
        "your-key-here",
        "sk-xxx",
        "sk-placeholder",
        "sk-your-key",
        "sk-test",
        "sk-dummy",
        "sk-1234567890",
        "sk-ant-test",
        "sk-ant-dummy",
    }
)


def _is_placeholder_api_key(api_key: str) -> bool:
    """Return True if an API key is a known placeholder literal.

    Placeholder keys (e.g. "test", "dummy-key") are scaffolding left in config,
    not real credentials. The doctor must not fire a critical ERROR for them —
    the provider is only "available" because the env var is set, and validating
    a placeholder against the live API always fails. Report them as not-configured
    instead.
    """
    return api_key.strip().lower() in _PLACEHOLDER_API_KEYS


def _resolve_provider_api_key(
    provider: str, source: str | None, config: Config
) -> str | None:
    """Return the API key that made `provider` available, following runtime precedence.

    Matches runtime auth, not just the discovery label:

    - OAuth-authenticated providers use a token file, not an API key.
    - Stored credentials are a fallback. ``list_available_providers`` records
      stored keys before plugin env vars, so a plugin can be labeled stored
      even when runtime uses ``api_key_env``. Prefer a live env key.
    - Otherwise `source` is the env var that made the provider available
      (``PROVIDER_API_KEYS`` entry or a plugin's ``api_key_env``).
      ``config.get_env`` prefers ``GPTME_<KEY>`` over ``<KEY>``.
    """
    from ..llm import PROVIDER_API_KEYS, get_plugin_api_keys

    if source == "oauth":
        return None
    if source == STORED_CREDENTIALS_SOURCE:
        env_var = PROVIDER_API_KEYS.get(provider) or get_plugin_api_keys().get(provider)
        if env_var:
            api_key = config.get_env(env_var)
            if api_key:
                return api_key
        return get_stored_api_key(provider)
    env_var = source or (
        "AZURE_OPENAI_API_KEY" if provider == "azure" else f"{provider.upper()}_API_KEY"
    )
    return config.get_env(env_var)


def _provider_has_placeholder_key(provider: str, source: str, config: Config) -> bool:
    """Return True when the credential making `provider` available is a placeholder.

    OAuth providers are never API-key gated: a stale placeholder under the
    derived ``{PROVIDER}_API_KEY`` name must not hide a working login.
    """
    if source == "oauth":
        return False
    api_key = _resolve_provider_api_key(provider, source, config)
    return isinstance(api_key, str) and _is_placeholder_api_key(api_key)


def _usable_providers(config: Config | None = None) -> list[tuple[str, str]]:
    """Available providers, excluding any configured only with a placeholder key.

    `list_available_providers` marks a provider available whenever its key env var
    is set, even for scaffolding literals like "test". The default-model and repair
    checks must not treat such a provider as usable, or doctor can report
    "All systems operational" for a model that cannot authenticate.
    """
    from ..llm import list_available_providers

    cfg = config or _doctor_config()
    return [
        (str(provider), source)
        for provider, source in list_available_providers(cfg)
        if not _provider_has_placeholder_key(str(provider), source, cfg)
    ]


class CheckStatus(Enum):
    """Status of a diagnostic check."""

    OK = "ok"
    WARNING = "warning"
    ERROR = "error"
    SKIPPED = "skipped"


@dataclass
class CheckResult:
    """Result of a single diagnostic check."""

    name: str
    status: CheckStatus
    message: str
    details: str | list[str] | None = None
    fix_hint: str | None = None
    provider: str | None = None


def _status_emoji(status: CheckStatus) -> str:
    """Get emoji for status."""
    return {
        CheckStatus.OK: "✅",
        CheckStatus.WARNING: "⚠️",
        CheckStatus.ERROR: "❌",
        CheckStatus.SKIPPED: "⏭️",
    }[status]


def _parse_token_expiry(value: object) -> float | None:
    """Parse a stored expiry (unix timestamp or ISO 8601) to a unix timestamp."""
    from datetime import datetime

    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _oauth_token_expiry(provider: str) -> tuple[float | None, bool]:
    """Read an OAuth provider's token expiry and refreshability, without network I/O.

    ``list_available_providers`` only proves a token file exists. An access token
    that expired hours ago is normal and self-healing when a refresh token is
    present, so the interesting case is expired *and* unrefreshable: only then is
    the "Authenticated" claim wrong.
    """
    if provider == "grok-subscription":
        from ..llm.llm_grok_subscription import (
            _load_grok_cli_tokens,
            _load_stored_tokens,
        )

        # Reuse runtime's client-key filtering and source order, but never
        # refresh here. Skip expired, unrefreshable sources just as get_auth
        # does; a refreshable source is only a candidate, not proof of validity.
        sources = [_load_grok_cli_tokens(), _load_stored_tokens()]
        for auth in sources:
            if auth is not None and (
                time.time() < auth.expires_at - 300 or auth.refresh_token
            ):
                return auth.expires_at, bool(auth.refresh_token)
        for auth in sources:
            if auth is not None:
                return auth.expires_at, bool(auth.refresh_token)
        return None, False
    if provider != "openai-subscription":
        return None, False

    candidates = [get_credentials_dir() / "oauth" / "openai_subscription.json"]

    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        entries = [data]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if not (entry.get("access_token") or entry.get("key")):
                continue
            return (
                _parse_token_expiry(entry.get("expires_at")),
                bool(entry.get("refresh_token")),
            )
    return None, False


def _check_api_keys(verbose: bool = False) -> list[CheckResult]:
    """Check API key configuration and validity."""
    from ..llm import list_available_providers
    from ..llm.models import PROVIDERS
    from ..llm.validate import OAUTH_PROVIDERS, PROVIDER_DOCS, validate_api_key

    results = []

    # Get configured providers
    available_providers = list_available_providers()
    available_provider_map = dict(available_providers)
    config = get_config()

    # Special case env var names (only azure differs from the default pattern)
    special_env_vars = {
        "azure": "AZURE_OPENAI_API_KEY",
    }

    for provider in PROVIDERS:
        if provider == "mock":
            continue  # offline, there is nothing to configure
        # Handle OAuth-based providers separately
        if provider in OAUTH_PROVIDERS:
            if provider in available_provider_map:
                expiry, refreshable = _oauth_token_expiry(provider)
                # Grok refreshes/rejects tokens five minutes before expiry.
                refresh_margin = 300 if provider == "grok-subscription" else 0
                expired = expiry is not None and expiry <= time.time() + refresh_margin
                if expired and not refreshable:
                    results.append(
                        CheckResult(
                            name=f"Auth: {provider}",
                            status=CheckStatus.WARNING,
                            message="Token expired or near expiry and cannot be refreshed",
                            fix_hint=f"Run: gptme auth {provider}",
                        )
                    )
                else:
                    results.append(
                        CheckResult(
                            name=f"Auth: {provider}",
                            status=CheckStatus.OK,
                            message=(
                                "Authenticated (OAuth; access token expired or near expiry, "
                                "refreshable)"
                                if expired
                                else "Authenticated (OAuth)"
                            ),
                            details="Token file present" if verbose else None,
                        )
                    )
            else:
                results.append(
                    CheckResult(
                        name=f"Auth: {provider}",
                        status=CheckStatus.SKIPPED,
                        message="Not authenticated",
                        fix_hint=f"Run: gptme auth {provider}",
                    )
                )
            continue

        # Check if provider has API key configured
        if provider in available_provider_map:
            # Key is configured, validate it
            env_var = special_env_vars.get(provider, f"{provider.upper()}_API_KEY")

            # Same source and GPTME_ precedence as list_available_providers / runtime.
            source = available_provider_map[provider]
            api_key = _resolve_provider_api_key(provider, source, config)

            if api_key:
                # A placeholder key (e.g. "test", "dummy-key") is scaffolding, not
                # a real credential. The provider is only "available" because the
                # env var is set; validating a placeholder against the live API
                # always fails and would fire a critical ERROR for a key the user
                # never intended to use. Report it as not-configured instead.
                if _is_placeholder_api_key(api_key):
                    results.append(
                        CheckResult(
                            name=f"API Key: {provider}",
                            status=CheckStatus.SKIPPED,
                            message="Not configured (placeholder key)",
                            fix_hint=f"Set a real key at: {PROVIDER_DOCS.get(provider, 'provider docs')}",
                        )
                    )
                    continue

                # Validate the key
                is_valid, error_msg = validate_api_key(api_key, provider)
                if is_valid and not error_msg:
                    results.append(
                        CheckResult(
                            name=f"API Key: {provider}",
                            status=CheckStatus.OK,
                            message="Configured and valid",
                            details=f"Key prefix: {api_key[:8]}..."
                            if verbose
                            else None,
                        )
                    )
                elif is_valid and error_msg:
                    results.append(
                        CheckResult(
                            name=f"API Key: {provider}",
                            status=CheckStatus.WARNING,
                            message=error_msg,
                            details=f"Key prefix: {api_key[:8]}..."
                            if verbose
                            else None,
                        )
                    )
                else:
                    results.append(
                        CheckResult(
                            name=f"API Key: {provider}",
                            status=CheckStatus.ERROR,
                            message=f"Invalid: {error_msg}",
                            fix_hint=f"Get a valid key at: {PROVIDER_DOCS.get(provider, 'provider docs')}",
                        )
                    )
            else:
                # Provider is marked available but we can't retrieve the key
                # This is a warning - the key may be configured differently
                results.append(
                    CheckResult(
                        name=f"API Key: {provider}",
                        status=CheckStatus.WARNING,
                        message="Provider available but key not retrievable for validation",
                        details=f"Expected env var: {env_var}" if verbose else None,
                    )
                )
        else:
            # No key configured - this is just informational
            results.append(
                CheckResult(
                    name=f"API Key: {provider}",
                    status=CheckStatus.SKIPPED,
                    message="Not configured",
                    fix_hint=f"Get a key at: {PROVIDER_DOCS.get(provider, 'provider docs')}",
                )
            )

    return results


def _doctor_config() -> Config:
    """Load current-project config without discarding the active user config."""
    config = get_config()
    if config.project is None:
        return Config(
            user=config.user, project=Config.from_workspace(Path.cwd()).project
        )
    return config


def _model_source_label(source: str) -> str:
    """Render structural model provenance for diagnostics and repair errors."""
    return {
        "environment": "environment",
        "project": "project gptme.toml",
        "chat_config": "conversation config",
        "models.default": get_model_source_origin(source) or "models.default",
        "MODEL": get_model_source_origin(source) or "user config MODEL",
    }.get(source, source)


def _check_default_model(verbose: bool = False) -> list[CheckResult]:
    """Check that the selected model routes through an available provider."""
    from ..llm import PROVIDER_API_KEYS, is_plugin_provider
    from ..llm.models import PROVIDERS, get_model, is_custom_provider
    from ..llm.validate import OAUTH_PROVIDERS

    config = _doctor_config()
    # A provider configured with only a placeholder key is not usable: it must not
    # let the selected default model report OK (see _usable_providers).
    available = [str(provider) for provider, _ in _usable_providers(config)]
    resolution = resolve_model_source(config)

    if resolution is None:
        if available:
            return [
                CheckResult(
                    name="Model: Default",
                    status=CheckStatus.OK,
                    message=f"Auto-detected provider: {available[0]}",
                    details="No explicit default model configured" if verbose else None,
                    provider=available[0],
                )
            ]
        return [
            CheckResult(
                name="Model: Default",
                status=CheckStatus.ERROR,
                message="No model or provider configured",
                fix_hint="Run: gptme-doctor --fix",
            )
        ]

    model, source = resolution
    source_label = _model_source_label(source)
    try:
        resolved_model = get_model(model)
    except ValueError as exc:
        return [
            CheckResult(
                name="Model: Default",
                status=CheckStatus.ERROR,
                message=f"Invalid configured model '{model}'",
                details=f"Configured via {source_label}: {exc}" if verbose else None,
                fix_hint="Run: gptme-doctor --fix",
            )
        ]
    provider = str(resolved_model.provider)
    if provider == "unknown" and "/" in resolved_model.model:
        provider = resolved_model.model.split("/", 1)[0]
    if provider in available:
        return [
            CheckResult(
                name="Model: Default",
                status=CheckStatus.OK,
                message=f"{model} ({source_label})",
                provider=provider,
            )
        ]

    observable_providers = set(PROVIDER_API_KEYS) | OAUTH_PROVIDERS
    if provider in observable_providers:
        return [
            CheckResult(
                name="Model: Default",
                status=CheckStatus.ERROR,
                message=f"Provider '{provider}' is not configured",
                details=f"Configured via {source_label}: {model}" if verbose else None,
                fix_hint="Run: gptme-doctor --fix",
                provider=provider,
            )
        ]

    if (
        provider in PROVIDERS
        or is_custom_provider(provider)
        or is_plugin_provider(provider)
    ):
        return [
            CheckResult(
                name="Model: Default",
                status=CheckStatus.WARNING,
                message=f"Could not verify provider authentication for: {model}",
                details=f"Configured via {source_label}" if verbose else None,
                provider=provider,
            )
        ]

    return [
        CheckResult(
            name="Model: Default",
            status=CheckStatus.ERROR,
            message=f"Unknown provider '{provider}' in configured model",
            details=f"Configured via {source_label}: {model}" if verbose else None,
            fix_hint="Run: gptme-doctor --fix",
            provider=provider,
        )
    ]


def _provider_repair_needed(results: list[CheckResult]) -> bool:
    """Return whether provider setup blocks a usable default model."""
    auth_results = [
        result for result in results if result.name.startswith(("API Key: ", "Auth: "))
    ]
    has_working_auth = any(
        result.status in (CheckStatus.OK, CheckStatus.WARNING)
        for result in auth_results
    )
    rejected_providers = set()
    for result in auth_results:
        if result.status != CheckStatus.ERROR:
            continue
        for prefix in ("API Key: ", "Auth: "):
            if result.name.startswith(prefix):
                rejected_providers.add(result.name.removeprefix(prefix))
                break
    has_broken_default = any(
        result.name == "Model: Default" and result.status == CheckStatus.ERROR
        for result in results
    )
    model_result = next(
        (result for result in results if result.name == "Model: Default"), None
    )
    selected_provider = None
    if model_result and model_result.status == CheckStatus.OK:
        selected_provider = model_result.provider
        if selected_provider is None and model_result.message.startswith(
            "Auto-detected provider: "
        ):
            selected_provider = model_result.message.removeprefix(
                "Auto-detected provider: "
            )
        elif selected_provider is None and "/" in model_result.message:
            selected_provider = model_result.message.split("/", 1)[0]
    has_rejected_default = selected_provider in rejected_providers
    has_configured_model = any(
        result.name == "Model: Default"
        and result.status in (CheckStatus.OK, CheckStatus.WARNING)
        for result in results
    )
    return (
        has_broken_default
        or has_rejected_default
        or (not has_working_auth and not has_configured_model)
    )


def _subscription_default_candidate(
    results: list[CheckResult],
) -> Literal["openai-subscription", "grok-subscription"] | None:
    """Choose an existing subscription when only the selected model is broken."""
    if not any(
        result.name == "Model: Default" and result.status == CheckStatus.ERROR
        for result in results
    ):
        return None

    available = {provider for provider, _ in _usable_providers()}
    if "openai-subscription" in available:
        return "openai-subscription"
    if "grok-subscription" in available:
        return "grok-subscription"
    return None


def _is_interactive_terminal() -> bool:
    """Return whether provider repair can safely prompt and mutate config."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _validate_oauth_for_repair(results: list[CheckResult]) -> None:
    """Validate or refresh OAuth credentials before interactive repair routing."""
    for result in results:
        if not result.name.startswith("Auth: ") or result.status not in (
            CheckStatus.OK,
            CheckStatus.WARNING,
        ):
            continue

        provider = result.name.removeprefix("Auth: ")
        try:
            if provider == "openai-subscription":
                from ..llm.llm_openai_subscription import get_auth as get_openai_auth

                get_openai_auth(timeout=5)
            elif provider == "grok-subscription":
                from ..llm.llm_grok_subscription import get_auth as get_grok_auth

                get_grok_auth(timeout=5)
            else:
                continue
        except Exception as exc:
            result.status = CheckStatus.ERROR
            result.message = f"Authentication failed: {str(exc).splitlines()[0]}"
            result.fix_hint = f"Re-authenticate with: gptme-auth {provider}"
        else:
            result.status = CheckStatus.OK
            result.message = "Authenticated (OAuth token valid)"
            result.fix_hint = None


def _model_override_blocking_repair() -> str | None:
    """Return a model source that saving a user default cannot replace."""
    resolution = resolve_model_source(_doctor_config())
    if resolution is None:
        return None
    _model, source = resolution
    if source in ("models.default", "MODEL"):
        # save_default_model() replaces [models].default in the file that sets it,
        # and user [env].MODEL is below that.
        return None
    return _model_source_label(source)


def _gh_has_login(gh_path: str) -> bool:
    """Whether gh has a stored login or token.

    ``gh auth token`` only exists since gh 2.17 and asks for github.com, so a
    nonzero exit is checked again with ``gh auth status`` (an older gh, or a
    login for a GitHub Enterprise host only). That one also fails when it can't
    reach GitHub, so its words decide and not its exit code.
    """
    for args in (["auth", "token"], ["auth", "status"]):
        try:
            result = subprocess.run(
                [gh_path, *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return True  # can't tell; don't report a missing login
        if result.returncode == 0:
            return True
    return "not logged in" not in (result.stdout or "")


def _check_tools(verbose: bool = False) -> list[CheckResult]:
    """Check required and optional tool dependencies."""
    results = []

    # Required tools
    required_tools = [
        ("python3", "Python interpreter"),
        ("git", "Version control"),
    ]

    # Optional tools: (name, description, fix_hint or None for generic)
    optional_tools: list[tuple[str, str, str | None]] = [
        ("gh", "GitHub CLI - enables GitHub integration", None),
        ("tmux", "Terminal multiplexer - enables background tasks", None),
        (
            "node",
            "Node.js - required for npx-based MCP servers",
            "Install from https://nodejs.org or via your package manager",
        ),
        (
            "npx",
            "npm package runner - runs MCP servers without install",
            "Usually bundled with Node.js; on Debian/Ubuntu install `npm` separately",
        ),
        (
            "docker",
            "Docker - enables eval sandbox and containerized tasks",
            "Install from https://docs.docker.com/get-docker/",
        ),
        ("lynx", "Text browser - fallback for web browsing", None),
        ("pdftotext", "PDF extraction - enables PDF reading", None),
        (
            "pdftoppm",
            "PDF page rasterizer - enables PDF preview in browser tool",
            "Usually provided by the poppler-utils package",
        ),
        (
            "convert",
            "ImageMagick - image conversion for browser and computer tools",
            "Install ImageMagick from https://imagemagick.org",
        ),
        (
            "vips",
            "libvips - fast image processing, PDF rasterization fallback for browser tool",
            "Install from https://www.libvips.org/install.html (Debian/Ubuntu: libvips-tools, macOS: brew install vips)",
        ),
        ("rg", "ripgrep - fast file searching", None),
        ("ast-grep", "AST-based code search", None),
        (
            "shellcheck",
            "Shell script linter - enables shell command validation",
            "Install from https://www.shellcheck.net",
        ),
    ]

    # Check required tools
    for tool, desc in required_tools:
        path = shutil.which(tool)
        if path:
            results.append(
                CheckResult(
                    name=f"Tool: {tool}",
                    status=CheckStatus.OK,
                    message=desc,
                    details=path if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name=f"Tool: {tool}",
                    status=CheckStatus.ERROR,
                    message=f"Not found - {desc}",
                    fix_hint=f"Install {tool} using your package manager",
                )
            )

    # Check optional tools
    for tool, desc, fix_hint in optional_tools:
        path = shutil.which(tool)
        if path and tool == "gh" and not _gh_has_login(path):
            results.append(
                CheckResult(
                    name="Tool: gh",
                    status=CheckStatus.WARNING,
                    message="Installed but not logged in - GitHub integration fails",
                    fix_hint="Run: gh auth login",
                    details=path if verbose else None,
                )
            )
        elif path:
            results.append(
                CheckResult(
                    name=f"Tool: {tool}",
                    status=CheckStatus.OK,
                    message=desc,
                    details=path if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name=f"Tool: {tool}",
                    status=CheckStatus.WARNING,
                    message=f"Not found - {desc}",
                    fix_hint=fix_hint or f"Install {tool} for additional features",
                )
            )

    return results


def _check_python_deps(verbose: bool = False) -> list[CheckResult]:
    """Check Python optional dependencies (extras)."""
    results = []

    # Use shared info module to get extras status
    extras = get_installed_extras()

    # `uv tool install` replaces the list of extras, so a second hint would undo the first.
    several = sum(not e.installed and e.installable for e in extras) > 1
    together = several and detect_install_environment() == "uvx"
    note = "  (for several extras, name them all in one command)" if together else ""

    for extra in extras:
        if extra.installed:
            results.append(
                CheckResult(
                    name=f"Python: {extra.name}",
                    status=CheckStatus.OK,
                    message=extra.description,
                )
            )
        else:
            note_missing = extra.missing_note
            status = f"Missing {note_missing}" if note_missing else "Not installed"
            hint = get_extras_install_command(extra.name) + note
            results.append(
                CheckResult(
                    name=f"Python: {extra.name}",
                    status=CheckStatus.SKIPPED,
                    message=f"{status} - {extra.description}",
                    fix_hint=hint if extra.installable else None,
                )
            )

    return results


def _check_config_corruption(verbose: bool = False) -> list[CheckResult]:
    """Report known config/auth-cache corruption that breaks gptme startup.

    Without this, a ``config.toml`` that fails to parse still reports
    "Config: User  Found", because the file exists. The detector is imported
    lazily to keep it out of the startup import path.
    """
    from ..config.validate import detect_config_problems

    try:
        problems = detect_config_problems()
    except Exception as exc:
        return [
            CheckResult(
                name="Config: Integrity",
                status=CheckStatus.ERROR,
                message=f"Corruption check failed: {exc}",
                fix_hint="Report this at https://github.com/gptme/gptme/issues",
            )
        ]

    if not problems:
        return [
            CheckResult(
                name="Config: Integrity",
                status=CheckStatus.OK,
                message="No known corruption patterns",
            )
        ]

    return [
        CheckResult(
            name=f"Config: {problem.name}",
            status=CheckStatus.ERROR,
            message=problem.description,
            details=str(problem.path) if verbose else None,
            fix_hint=problem.repair_cmd,
        )
        for problem in problems
    ]


def _repair_config_corruption() -> tuple[list[str], list[str]]:
    """Repair recognized config corruption in place.

    Deterministic and non-interactive (a timestamped ``.bak`` is kept), so it
    runs regardless of whether stdout is a terminal — unlike the interactive
    provider repair below. Returns ``(repaired, failures)`` as message lines.
    """
    from ..config import validate

    repaired: list[str] = []
    failures: list[str] = []
    try:
        problems = validate.detect_config_problems()
    except Exception as exc:
        return repaired, [f"config corruption check failed: {exc}"]

    for problem in problems:
        if problem.name != "providers-not-array":
            # Every other pattern needs a human decision (bad TOML we do not
            # recognize, permissions, deleting a cached login).
            continue
        try:
            backup = validate.fix_providers_corruption(problem.path)
        except (OSError, ValueError) as exc:
            failures.append(f"could not repair {problem.path}: {exc}")
            continue
        repaired.append(f"Fixed {problem.path} (backup: {backup})")
    return repaired, failures


def _check_config(verbose: bool = False) -> list[CheckResult]:
    """Check configuration file status."""
    results = []

    # Use shared info module
    config_info = get_config_info()

    # Check user config
    if config_info["config_exists"]:
        results.append(
            CheckResult(
                name="Config: User",
                status=CheckStatus.OK,
                message="File found (not parsed)",
                details=config_info["config_path"] if verbose else None,
            )
        )
    else:
        results.append(
            CheckResult(
                name="Config: User",
                status=CheckStatus.WARNING,
                message="Not found (using defaults)",
                fix_hint=f"Create {config_info['config_path']} to customize settings",
            )
        )

    # Check project config
    if "project_config" in config_info:
        project_path = config_info["project_config"]
        name = Path(project_path).name
        if ".github" in project_path:
            name = ".github/gptme.toml"
        results.append(
            CheckResult(
                name="Config: Project",
                status=CheckStatus.OK,
                message=f"Found {name}",
                details=project_path if verbose else None,
            )
        )
    else:
        results.append(
            CheckResult(
                name="Config: Project",
                status=CheckStatus.SKIPPED,
                message="No project config in current directory",
                fix_hint="Create gptme.toml to configure this project",
            )
        )

    results.extend(_check_config_corruption(verbose))

    return results


PROXY_CONNECT_TIMEOUT = 2.0


def _probe_proxy_connect(
    hostname: str,
    port: int | None,
    scheme: str,
    timeout: float = PROXY_CONNECT_TIMEOUT,
) -> str | None:
    """Attempt a bounded TCP connect to the proxy.

    Returns the failure reason, or ``None`` when the TCP handshake succeeded.
    A bounded connect is acceptable on doctor's default path — doctor already
    performs network I/O for the PyPI version check and API-key validation —
    and it is what separates a parseable-but-dead proxy from a working one.
    TLS, auth and upstream routing are deliberately not verified: a TCP
    handshake failing is the case that is both cheap and actionable.
    """
    from queue import Empty, Queue
    from threading import Thread

    target_port = port if port is not None else (443 if scheme == "https" else 80)
    outcome: Queue[str | None] = Queue(maxsize=1)

    def connect() -> None:
        try:
            with socket.create_connection((hostname, target_port), timeout=timeout):
                outcome.put(None)
        except OSError as exc:
            outcome.put(str(exc) or exc.__class__.__name__)

    # create_connection's timeout excludes DNS and resets per address. Bound
    # the caller's total wait instead. A daemon avoids holding process exit on
    # an OS resolver that cannot be cancelled; any late socket is still closed.
    deadline = time.monotonic() + timeout
    Thread(target=connect, daemon=True).start()
    try:
        return outcome.get(timeout=max(0.0, deadline - time.monotonic()))
    except Empty:
        return f"TCP probe timed out after {timeout:g}s (including DNS lookup)"


def _check_proxy(verbose: bool = False) -> list[CheckResult]:
    """Check proxy URL configuration and reachability."""
    from urllib.parse import urlparse

    config = get_config()
    proxy_url = config.get_env("LLM_PROXY_URL", None)

    if not proxy_url:
        return [
            CheckResult(
                name="Proxy: LLM_PROXY_URL",
                status=CheckStatus.SKIPPED,
                message="Not configured",
                details="Set LLM_PROXY_URL to route LLM requests through a proxy"
                if verbose
                else None,
            )
        ]

    results = []
    try:
        parsed = urlparse(proxy_url)
        hostname = parsed.hostname
        # Accessing port validates malformed/non-numeric/out-of-range values.
        port = parsed.port
    except ValueError:
        results.append(
            CheckResult(
                name="Proxy: LLM_PROXY_URL",
                status=CheckStatus.ERROR,
                message="Malformed URL",
                details=None,
                fix_hint="Set LLM_PROXY_URL to a valid http or https URL",
            )
        )
        return results

    # Scheme must be http or https
    if parsed.scheme not in ("http", "https"):
        results.append(
            CheckResult(
                name="Proxy: LLM_PROXY_URL",
                status=CheckStatus.ERROR,
                message=f"Invalid scheme {parsed.scheme!r} — must be http or https",
                details=None,
                fix_hint="Set LLM_PROXY_URL to a URL starting with http:// or https://",
            )
        )
        return results

    # Host must be non-empty
    if not hostname:
        results.append(
            CheckResult(
                name="Proxy: LLM_PROXY_URL",
                status=CheckStatus.ERROR,
                message="Missing host",
                details=None,
                fix_hint="Set LLM_PROXY_URL to a full URL, e.g. https://my-proxy.example.com",
            )
        )
        return results

    display_host = hostname
    if ":" in display_host:
        display_host = f"[{display_host}]"
    if port is not None:
        display_host = f"{display_host}:{port}"

    # Path should be empty or just "/" — the Anthropic SDK appends its own paths.
    # Do not include it in diagnostics because proxy paths may contain credentials.
    if parsed.path and parsed.path != "/":
        results.append(
            CheckResult(
                name="Proxy: LLM_PROXY_URL",
                status=CheckStatus.WARNING,
                message="URL has a non-root path — may conflict with SDK routing",
                details=f"Proxy: {parsed.scheme}://{display_host}/[path redacted]"
                if verbose
                else None,
                fix_hint="Consider removing the path component; the Anthropic SDK appends its own paths",
            )
        )

    # Probe even when the path warned: a dead proxy must not hide behind it.
    failure = _probe_proxy_connect(hostname, port, parsed.scheme)
    if failure is not None:
        results.append(
            CheckResult(
                name="Proxy: LLM_PROXY_URL",
                status=CheckStatus.WARNING,
                message=f"Direct connection to proxy failed ({display_host})",
                details=failure if verbose else None,
                # The SDK may reach the proxy through HTTPS_PROXY, so a failed
                # direct connection does not by itself mean LLM calls fail.
                fix_hint="Check the proxy host/port and direct network access",
            )
        )
    elif not (parsed.path and parsed.path != "/"):
        results.append(
            CheckResult(
                name="Proxy: LLM_PROXY_URL",
                status=CheckStatus.OK,
                message=f"Configured and reachable ({display_host})",
                details=f"Proxy: {parsed.scheme}://{display_host}" if verbose else None,
            )
        )

    return results


def _check_permissions(verbose: bool = False) -> list[CheckResult]:
    """Check file and directory permissions."""
    results = []
    from ..dirs import get_logs_dir

    # Check logs directory (create=False: a diagnostic must not crash, or create
    # directories, while looking at a broken environment)
    logs_dir = get_logs_dir(create=False)
    if (logs_dir.exists() or logs_dir.is_symlink()) and not logs_dir.is_dir():
        results.append(
            CheckResult(
                name="Permissions: Logs",
                status=CheckStatus.ERROR,
                message="Logs path exists but is not a directory",
                fix_hint=f"Remove or move {logs_dir}",
            )
        )
    elif logs_dir.exists():
        if os.access(logs_dir, os.W_OK):
            results.append(
                CheckResult(
                    name="Permissions: Logs",
                    status=CheckStatus.OK,
                    message="Logs directory writable",
                    details=str(logs_dir) if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Permissions: Logs",
                    status=CheckStatus.ERROR,
                    message="Logs directory not writable",
                    fix_hint=f"Check permissions on {logs_dir}",
                )
            )
    else:
        # Will be created on first use, if the nearest existing parent allows it
        parent = next(
            (p for p in logs_dir.parents if p.exists() or p.is_symlink()), None
        )
        if (
            parent is None
            or not parent.is_dir()
            or not os.access(parent, os.W_OK | os.X_OK)
        ):
            results.append(
                CheckResult(
                    name="Permissions: Logs",
                    status=CheckStatus.ERROR,
                    message="Logs directory cannot be created",
                    fix_hint=f"{parent or logs_dir} is not a writable directory; "
                    "fix its permissions or set GPTME_LOGS_HOME / XDG_DATA_HOME",
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Permissions: Logs",
                    status=CheckStatus.OK,
                    message="Logs directory will be created on first use",
                )
            )

    # Check config directory
    config_dir = Path(config_path).parent
    if config_dir.exists():
        if os.access(config_dir, os.W_OK):
            results.append(
                CheckResult(
                    name="Permissions: Config",
                    status=CheckStatus.OK,
                    message="Config directory writable",
                    details=str(config_dir) if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Permissions: Config",
                    status=CheckStatus.ERROR,
                    message="Config directory not writable",
                    fix_hint=f"Check permissions on {config_dir}",
                )
            )

    return results


def _check_python_version(verbose: bool = False) -> list[CheckResult]:
    """Check that Python version meets gptme's minimum requirement (3.11.5+)."""
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    if version >= (3, 11, 5):
        return [
            CheckResult(
                name="Version: Python",
                status=CheckStatus.OK,
                message=f"Python {version_str}",
                details=sys.executable if verbose else None,
            )
        ]
    return [
        CheckResult(
            name="Version: Python",
            status=CheckStatus.ERROR,
            message=f"Python {version_str} is below minimum (3.11.5)",
            fix_hint="Upgrade to Python 3.11.5 or newer",
        )
    ]


def _check_version(verbose: bool = False) -> list[CheckResult]:
    """Check if gptme is up to date by comparing with PyPI."""
    results = []

    try:
        from importlib.metadata import version as get_version

        current = get_version("gptme")
    except Exception:
        current = __version__

    # Skip version check for dev/editable installs
    if ".dev" in current or "+g" in current:
        results.append(
            CheckResult(
                name="Version: gptme",
                status=CheckStatus.OK,
                message=f"Development install ({current})",
                details="Skipping PyPI check for dev installs" if verbose else None,
            )
        )
        return results

    try:
        import json
        import urllib.request

        url = "https://pypi.org/pypi/gptme/json"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            latest = data["info"]["version"]

        if current == latest:
            results.append(
                CheckResult(
                    name="Version: gptme",
                    status=CheckStatus.OK,
                    message=f"Up to date ({current})",
                )
            )
        else:
            # Compare versions to determine severity
            from packaging.version import Version

            try:
                current_v = Version(current)
                latest_v = Version(latest)
                if latest_v <= current_v:
                    # User is running a newer version than PyPI (pre-release, branch install)
                    results.append(
                        CheckResult(
                            name="Version: gptme",
                            status=CheckStatus.OK,
                            message=f"Installed {current} (ahead of PyPI: {latest})",
                        )
                    )
                else:
                    is_major = latest_v.major > current_v.major
                    is_minor = latest_v.minor > current_v.minor
                    if is_major or is_minor:
                        results.append(
                            CheckResult(
                                name="Version: gptme",
                                status=CheckStatus.WARNING,
                                message=f"Update available: {current} → {latest}",
                                fix_hint=get_upgrade_command(),
                            )
                        )
                    else:
                        results.append(
                            CheckResult(
                                name="Version: gptme",
                                status=CheckStatus.OK,
                                message=f"Installed {current} (latest: {latest})",
                                details="Patch update available" if verbose else None,
                            )
                        )
            except Exception:
                results.append(
                    CheckResult(
                        name="Version: gptme",
                        status=CheckStatus.WARNING,
                        message=f"Update available: {current} → {latest}",
                        fix_hint=get_upgrade_command(),
                    )
                )
    except Exception as e:
        results.append(
            CheckResult(
                name="Version: gptme",
                status=CheckStatus.OK,
                message=f"Installed ({current})",
                details=f"Could not check PyPI: {e}" if verbose else None,
            )
        )

    return results


def _check_computer(verbose: bool = False) -> list[CheckResult]:
    """Check computer tool prerequisites (xdotool on Linux, cliclick on macOS)."""
    results: list[CheckResult] = []

    if sys.platform == "darwin":
        # screencapture should always be present on macOS — verify for consistency
        screencapture_path = shutil.which("screencapture")
        if screencapture_path:
            results.append(
                CheckResult(
                    name="Computer: screencapture",
                    status=CheckStatus.OK,
                    message="macOS screenshot tool (built-in)",
                    details=screencapture_path if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Computer: screencapture",
                    status=CheckStatus.WARNING,
                    message="Not found — screencapture should be built-in on macOS",
                )
            )
        # cliclick is required for mouse/keyboard control on macOS
        cliclick_path = shutil.which("cliclick")
        if cliclick_path:
            results.append(
                CheckResult(
                    name="Computer: cliclick",
                    status=CheckStatus.OK,
                    message="macOS mouse/keyboard control",
                    details=cliclick_path if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Computer: cliclick",
                    status=CheckStatus.WARNING,
                    message="Not found — required for mouse/keyboard control on macOS",
                    fix_hint="brew install cliclick",
                )
            )
    elif sys.platform.startswith("linux"):
        # Linux: X11 tools
        xdotool_path = shutil.which("xdotool")
        if xdotool_path:
            results.append(
                CheckResult(
                    name="Computer: xdotool",
                    status=CheckStatus.OK,
                    message="X11 mouse/keyboard automation",
                    details=xdotool_path if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Computer: xdotool",
                    status=CheckStatus.WARNING,
                    message="Not found — required for computer tool on Linux/X11",
                    fix_hint="sudo apt install xdotool  or  sudo pacman -S xdotool",
                )
            )

        scrot_path = shutil.which("scrot")
        if scrot_path:
            results.append(
                CheckResult(
                    name="Computer: scrot",
                    status=CheckStatus.OK,
                    message="X11 screenshot tool",
                    details=scrot_path if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Computer: scrot",
                    status=CheckStatus.WARNING,
                    message="Not found — screenshot fallback (gnome-screenshot also works)",
                    fix_hint="sudo apt install scrot  or  sudo pacman -S scrot",
                )
            )

        # Check DISPLAY
        display = os.environ.get("DISPLAY")
        if display:
            # Verify the X server at DISPLAY is actually reachable
            xdpyinfo_path = shutil.which("xdpyinfo")
            if xdpyinfo_path:
                try:
                    env = os.environ.copy()
                    env["DISPLAY"] = display
                    subprocess.run(
                        [xdpyinfo_path],
                        env=env,
                        capture_output=True,
                        check=True,
                        timeout=3,
                    )
                    results.append(
                        CheckResult(
                            name="Computer: DISPLAY",
                            status=CheckStatus.OK,
                            message=f"X11 display reachable ({display})",
                        )
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    results.append(
                        CheckResult(
                            name="Computer: DISPLAY",
                            status=CheckStatus.WARNING,
                            message=f"DISPLAY={display} is set but X server is not responding",
                            fix_hint=(
                                "Start an X server first:\n"
                                "  Xvfb :1 -screen 0 1024x768x24 &\n"
                                "  export DISPLAY=:1\n"
                                "Or use: xvfb-run gptme ..."
                            ),
                        )
                    )
            else:
                results.append(
                    CheckResult(
                        name="Computer: DISPLAY",
                        status=CheckStatus.OK,
                        message=f"X11 display set ({display}) — install xdpyinfo to verify it's reachable",
                    )
                )
        else:
            results.append(
                CheckResult(
                    name="Computer: DISPLAY",
                    status=CheckStatus.WARNING,
                    message="DISPLAY not set — computer tool requires an X11 display",
                    fix_hint="export DISPLAY=:1  or run inside Xvfb: xvfb-run gptme ...",
                )
            )

        # Check for a running window manager (EWMH: _NET_SUPPORTING_WM_CHECK on root window)
        xprop_path = shutil.which("xprop")
        if display and xprop_path:
            try:
                env = os.environ.copy()
                env["DISPLAY"] = display
                result_proc = subprocess.run(
                    [xprop_path, "-root", "_NET_SUPPORTING_WM_CHECK"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if (
                    result_proc.returncode == 0
                    and "_NET_SUPPORTING_WM_CHECK" in result_proc.stdout
                ):
                    results.append(
                        CheckResult(
                            name="Computer: window manager",
                            status=CheckStatus.OK,
                            message="EWMH-compliant window manager detected",
                        )
                    )
                else:
                    results.append(
                        CheckResult(
                            name="Computer: window manager",
                            status=CheckStatus.WARNING,
                            message="No EWMH window manager detected — window_focus may not work",
                            fix_hint=(
                                "Start a window manager before using computer tool:\n"
                                "  mutter --replace --sm-disable &   # lightweight, used in Docker setup\n"
                                "  fluxbox &                          # minimal X11 WM\n"
                                "  i3 &                               # tiling WM"
                            ),
                        )
                    )
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass  # xprop unavailable or X server not responding — skip silently

        # Check for pyatspi (Linux accessibility tree support)
        if display:
            if importlib.util.find_spec("pyatspi"):
                results.append(
                    CheckResult(
                        name="Computer: pyatspi",
                        status=CheckStatus.OK,
                        message="AT-SPI2 accessibility tree available (accessibility_tree + click_accessible_element)",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name="Computer: pyatspi",
                        status=CheckStatus.WARNING,
                        message="pyatspi not installed — accessibility_tree and click_accessible_element unavailable",
                        fix_hint=(
                            "pip install pyatspi\n"
                            "(also requires AT-SPI2 system packages: apt install python3-pyatspi)"
                        ),
                    )
                )

    else:
        # Unsupported platform (Windows, FreeBSD, etc.) — no checks available
        results.append(
            CheckResult(
                name="Computer: platform",
                status=CheckStatus.WARNING,
                message=f"Computer tool is only supported on Linux and macOS (current: {sys.platform})",
            )
        )
        return results

    # ffmpeg is required for screen recording (start_recording / record_screen).
    # Only checked on supported platforms (Linux + macOS) since the install hint is platform-specific.
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        results.append(
            CheckResult(
                name="Computer: ffmpeg",
                status=CheckStatus.OK,
                message="screen recording (start_recording / record_screen)",
                details=ffmpeg_path if verbose else None,
            )
        )
    else:
        results.append(
            CheckResult(
                name="Computer: ffmpeg",
                status=CheckStatus.WARNING,
                message="Not found — required for start_recording() and record_screen()",
                fix_hint=(
                    "Linux:  sudo apt install ffmpeg  or  sudo pacman -S ffmpeg\n"
                    "macOS:  brew install ffmpeg"
                ),
            )
        )

    return results


def _expected_playwright_browsers() -> list[str]:
    """Return the browser directory names the installed Playwright library expects.

    Playwright ships a ``browsers.json`` next to its driver that pins one required
    revision per browser. Comparing those names against the installed cache
    directories catches the common "upgraded the pip package but not the browsers"
    state, where the directory exists but the library cannot launch it.
    """
    spec = importlib.util.find_spec("playwright")
    origin = getattr(spec, "origin", None)
    if not origin:
        return []
    browsers_json = Path(origin).parent / "driver" / "package" / "browsers.json"
    if not browsers_json.exists():
        return []
    try:
        data = json.loads(browsers_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    expected = []
    for entry in data.get("browsers", []):
        name, revision = entry.get("name"), entry.get("revision")
        if not name or not revision or entry.get("installByDefault") is False:
            continue
        # The folder of chromium-headless-shell is called chromium_headless_shell-<revision>
        expected.append(f"{name.replace('-', '_')}-{revision}")
    return expected


def _check_browser(verbose: bool = False) -> list[CheckResult]:
    """Check Playwright browser installation if browser extra is installed."""
    results: list[CheckResult] = []

    # Only check if playwright is installed
    if not importlib.util.find_spec("playwright"):
        return results

    # `pip install -U gptme` does not install what an extra has gained since.
    if not importlib.util.find_spec("markdownify"):
        results.append(
            CheckResult(
                name="Browser: markdownify",
                status=CheckStatus.WARNING,
                message="Not installed, so web pages can't be read",
                fix_hint=get_extras_install_command("browser"),
            )
        )

    # Check if browsers are installed by looking at the standard cache directory
    # Playwright stores browsers in PLAYWRIGHT_BROWSERS_PATH or a platform-specific default
    browsers_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if not browsers_path:
        if sys.platform == "darwin":
            browsers_path = str(Path.home() / "Library" / "Caches" / "ms-playwright")
        else:
            browsers_path = str(Path.home() / ".cache" / "ms-playwright")

    try:
        engine = (_doctor_config().get_env("BROWSER_ENGINE") or "").strip().lower()
    except Exception:  # a broken config has its own check; only the hint needs it here
        engine = ""
    install_command = get_browser_install_command(
        *(["firefox"] if engine == "firefox" else [])
    )
    browsers_dir = Path(browsers_path)
    if browsers_dir.exists():
        # Count installed browser directories (e.g., chromium-1148, firefox-1460)
        browser_dirs = [
            d.name
            for d in browsers_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ]
        expected = _expected_playwright_browsers()
        # Only a total mismatch is a warning: users commonly install chromium
        # alone, so a missing firefox/webkit revision is a choice, not breakage.
        if expected and browser_dirs and not set(expected) & set(browser_dirs):
            results.append(
                CheckResult(
                    name="Browser: Playwright",
                    status=CheckStatus.WARNING,
                    message="Installed browsers do not match the Playwright "
                    f"library's expected revision ({expected[0]})",
                    details=", ".join(sorted(browser_dirs)) if verbose else None,
                    fix_hint=install_command,
                )
            )
        elif browser_dirs:
            results.append(
                CheckResult(
                    name="Browser: Playwright",
                    status=CheckStatus.OK,
                    message=f"{len(browser_dirs)} browser(s) installed",
                    details=", ".join(sorted(browser_dirs)) if verbose else None,
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Browser: Playwright",
                    status=CheckStatus.WARNING,
                    message="Playwright installed but no browsers found",
                    fix_hint=install_command,
                )
            )
    else:
        results.append(
            CheckResult(
                name="Browser: Playwright",
                status=CheckStatus.WARNING,
                message="Playwright installed but no browsers found",
                fix_hint=install_command,
            )
        )

    return results


def _check_mcp(verbose: bool = False) -> list[CheckResult]:
    """Check MCP server configuration and connectivity."""
    from ..mcp.connectors import with_stored_secrets

    results: list[CheckResult] = []

    config = get_config()

    # Check if MCP is enabled
    if not config.mcp.enabled:
        results.append(
            CheckResult(
                name="MCP: Status",
                status=CheckStatus.SKIPPED,
                message="MCP not enabled",
                fix_hint="Add [mcp] enabled = true to gptme.toml",
            )
        )
        return results

    results.append(
        CheckResult(
            name="MCP: Status",
            status=CheckStatus.OK,
            message=f"Enabled ({len(config.mcp.servers)} server(s) configured)",
        )
    )

    if not config.mcp.servers:
        return results

    # Check each configured server
    for server_config in config.mcp.servers:
        if not server_config.enabled:
            results.append(
                CheckResult(
                    name=f"MCP: {server_config.name}",
                    status=CheckStatus.SKIPPED,
                    message="Disabled in config",
                )
            )
            continue

        if server_config.is_http:
            # HTTP server: check URL reachability
            results.extend(
                _check_mcp_http_server(
                    with_stored_secrets(config, server_config), verbose
                )
            )
        else:
            # stdio server: check command exists
            results.extend(_check_mcp_stdio_server(server_config, verbose))

    return results


def _check_mcp_http_server(
    server_config: MCPServerConfig, verbose: bool = False
) -> list[CheckResult]:
    """Check an HTTP-based MCP server."""
    import urllib.error
    import urllib.request

    name = f"MCP: {server_config.name}"
    try:
        req = urllib.request.Request(server_config.url, method="HEAD")
        # Headers hold credentials: urllib must not copy them to a redirect.
        for key, value in (server_config.headers or {}).items():
            req.add_unredirected_header(key, value)
        with urllib.request.urlopen(req, timeout=5):
            pass
    except urllib.error.HTTPError as e:
        # The server answered, so it is reachable. But 401/403 mean it rejected
        # the configured credential: reporting that as healthy would hide a
        # rotated token or a misplaced credential in the URL/headers.
        error_str = str(e)
        details = f"{server_config.url} ({error_str})" if verbose else None
        if e.code in (401, 403):
            return [
                CheckResult(
                    name=name,
                    status=CheckStatus.WARNING,
                    message=(
                        f"HTTP server reachable but rejected credentials ({error_str})"
                    ),
                    details=details,
                    fix_hint=(
                        "Check the server URL and headers in config: the "
                        "credential may be missing, stale, or misplaced"
                    ),
                )
            ]
        return [
            CheckResult(
                name=name,
                status=CheckStatus.OK,
                message="HTTP server reachable",
                details=details,
            )
        ]
    except Exception as e:
        return [
            CheckResult(
                name=name,
                status=CheckStatus.ERROR,
                message=f"Cannot reach server: {e}",
                details=server_config.url if verbose else None,
                fix_hint=f"Check that {server_config.url} is accessible",
            )
        ]
    return [
        CheckResult(
            name=name,
            status=CheckStatus.OK,
            message="HTTP server reachable",
            details=server_config.url if verbose else None,
        )
    ]


def _check_mcp_stdio_server(
    server_config: MCPServerConfig, verbose: bool = False
) -> list[CheckResult]:
    """Check a stdio-based MCP server."""
    command = server_config.command
    if not command:
        return [
            CheckResult(
                name=f"MCP: {server_config.name}",
                status=CheckStatus.ERROR,
                message="No command configured",
                fix_hint="Set 'command' in MCP server config",
            )
        ]

    # Check if the command binary exists
    cmd_path = shutil.which(command)
    if cmd_path:
        from ..mcp.pinning import unpinned_reason

        pin_reason = unpinned_reason(server_config)
        if pin_reason:
            # Source args can carry credentials; show only the resolved binary.
            return [
                CheckResult(
                    name=f"MCP: {server_config.name}",
                    status=CheckStatus.WARNING,
                    message=(
                        f"Launch source pins not verified ({pin_reason}); "
                        "installs, cache refreshes or pulls may resolve different code "
                        "(server not started)"
                    ),
                    fix_hint=(
                        "Pin an exact version (e.g. pkg==1.2.3 for uvx, pkg@1.2.3 "
                        "for npx, image@sha256:... for docker) and update it "
                        "deliberately. See docs: MCP > Pinning and updating servers"
                    ),
                    details=cmd_path if verbose else None,
                )
            ]
        # Args can carry credentials (tokens, -e SECRET=...); show only the binary.
        details = cmd_path if verbose else None
        return [
            CheckResult(
                name=f"MCP: {server_config.name}",
                status=CheckStatus.OK,
                message=f"Command '{command}' found (server not started)",
                details=details,
            )
        ]
    return [
        CheckResult(
            name=f"MCP: {server_config.name}",
            status=CheckStatus.ERROR,
            message=f"Command '{command}' not found",
            fix_hint=f"Install {command} or check PATH",
        )
    ]


def _discover_plugin_tools(mod_name: str) -> tuple[list, list[str]]:
    """Discover a plugin module's tools, retaining siblings when one fails.

    Unlike :func:`gptme.tools._discover_tools`, a submodule that raises during
    import or spec collection is reported as a per-module verdict instead of
    discarding every tool already found in healthy sibling submodules.
    """
    import importlib
    import pkgutil
    from types import ModuleType

    from ..tools import _iter_tool_specs

    errors: list[str] = []
    tools: list[object] = []

    try:
        root = importlib.import_module(mod_name)
    except Exception as exc:
        return [], [f"{mod_name}:error(import {type(exc).__name__}: {exc})"]

    def _collect(module_name: str, module: ModuleType) -> None:
        try:
            tools.extend(_iter_tool_specs(module))
        except Exception as exc:
            errors.append(f"{module_name}:error(discover {type(exc).__name__}: {exc})")
        path = getattr(module, "__path__", None)
        if path is None:
            return
        try:
            submodules = sorted(pkgutil.iter_modules(path))
        except Exception as exc:
            # Enumeration itself can raise for an unreadable package path; that
            # must be this module's verdict, not an aborted doctor run.
            errors.append(f"{module_name}:error(enumerate {type(exc).__name__}: {exc})")
            return
        for _, submodule_name, _ in submodules:
            if submodule_name.startswith("_"):
                continue
            full_name = f"{module_name}.{submodule_name}"
            try:
                submodule = importlib.import_module(full_name)
            except Exception as exc:
                errors.append(f"{full_name}:error(import {type(exc).__name__}: {exc})")
                continue
            _collect(full_name, submodule)

    _collect(mod_name, root)
    return tools, errors


def _iter_plugin_tools(plugin: object) -> tuple[list, list[str]]:
    """Collect direct tools and tools discovered from ``tool_modules``.

    Returns ``(tools, import_errors)``. Import errors are already formatted as
    per-item verdict strings (``module:error(import ...)``).
    """
    from ..plugins.plugin import GptmePlugin
    from ..tools.base import ToolSpec

    if not isinstance(plugin, GptmePlugin):
        raise TypeError(f"expected GptmePlugin, got {type(plugin).__name__}")

    tools: list[ToolSpec] = []
    seen_names: set[str] = set()
    import_errors: list[str] = []

    def _add(tool: object) -> None:
        if not isinstance(tool, ToolSpec):
            import_errors.append(f"{type(tool).__name__}:error(not a ToolSpec)")
            return
        if tool.name in seen_names:
            return
        seen_names.add(tool.name)
        tools.append(tool)

    for tool in plugin.tools:
        _add(tool)

    for mod_name in plugin.tool_modules:
        discovered, errors = _discover_plugin_tools(mod_name)
        import_errors.extend(errors)
        for tool in discovered:
            _add(tool)

    return tools, import_errors


def _check_plugin_registrar(
    kind: Literal["hooks", "commands"], registrar: Callable[[], object]
) -> tuple[str, bool]:
    """Run a plugin registrar in isolation and validate its return contract."""
    if kind == "hooks":
        from ..hooks.registry import HookRegistry, get_registry, set_registry

        original_registry = get_registry()
        isolated_registry = HookRegistry()
        set_registry(isolated_registry)
        try:
            returned = registrar()
            registered = len(isolated_registry.get_hooks())
        except Exception as exc:
            return f"hooks:error({type(exc).__name__}: {exc})", True
        finally:
            set_registry(original_registry)
    else:
        from ..commands.base import (
            _command_completers,
            _command_owners,
            _command_registry,
        )

        registry_before = dict(_command_registry)
        completers_before = dict(_command_completers)
        owners_before = dict(_command_owners)
        try:
            returned = registrar()
            # Count commands the registrar newly added. Overriding an existing
            # command with a different handler object is not a new registration,
            # so comparing handler identity would overstate the count.
            registered = sum(
                1 for name in _command_registry if name not in registry_before
            )
        except Exception as exc:
            return f"commands:error({type(exc).__name__}: {exc})", True
        finally:
            _command_registry.clear()
            _command_registry.update(registry_before)
            _command_completers.clear()
            _command_completers.update(completers_before)
            _command_owners.clear()
            _command_owners.update(owners_before)

    if returned is not None:
        return (
            (
                f"{kind}:error(register_{kind}() returned "
                f"{type(returned).__name__}, expected None)"
            ),
            True,
        )
    return f"{kind}:ok({registered} registered)", False


@contextmanager
def _isolated_registrations() -> Generator[None, None, None]:
    """Undo hook and command registrations made while validating a plugin.

    Importing a plugin module or calling a tool's ``init()`` can register hooks
    and commands. ``/doctor`` shares the process with a live session, so none of
    that may outlive the check.
    """
    from ..commands.base import _command_completers, _command_owners, _command_registry
    from ..hooks.registry import HookRegistry, get_registry, set_registry

    original_registry = get_registry()
    commands: list[dict] = [_command_registry, _command_completers, _command_owners]
    before = [dict(registry) for registry in commands]
    set_registry(HookRegistry())
    try:
        yield
    finally:
        set_registry(original_registry)
        for registry, saved in zip(commands, before):
            registry.clear()
            registry.update(saved)


def _import_and_check_registrar(
    kind: Literal["hooks", "commands"], module_name: str
) -> tuple[str, bool]:
    import importlib

    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return f"{kind}({module_name}):error(import {type(exc).__name__}: {exc})", True

    registrar = getattr(module, "register", None)
    if not callable(registrar):
        return f"{kind}({module_name}):error(missing register() function)", True

    verdict, failed = _check_plugin_registrar(kind, registrar)
    return verdict.replace(f"{kind}:", f"{kind}({module_name}):", 1), failed


def _is_imported_copy(plugin: "Plugin") -> bool:
    """Whether Python resolves a folder plugin's package(s) to its own directory.

    Asks the import system instead of assuming an order: discovery prepends to
    ``sys.path``, so a later configured path wins, unless a live session already
    imported another copy. Nothing is imported here.
    """
    from ..plugins import _is_plugin_dir, _src_layout_packages

    try:
        # An unreadable package is skipped (discovery already warned about it)
        # instead of failing the whole plugin report.
        packages = (
            [plugin.path]
            if _is_plugin_dir(plugin.path)
            else _src_layout_packages(plugin.path, [])
        )
    except OSError:
        return False
    for package in packages:
        try:
            spec = importlib.util.find_spec(package.name)
        except (ImportError, ValueError):
            return False
        if spec is None or spec.origin is None:
            return False
        if Path(spec.origin).resolve().parent != package.resolve():
            return False
    return True


def _check_folder_plugins(
    plugin_paths: list[Path],
    enabled: list[str] | None,
    verbose: bool = False,
) -> list[CheckResult]:
    """Validate folder-based plugins configured via [plugins].paths.

    Reports missing, non-directory, or empty configured paths as WARNINGs,
    skips plugins excluded by [plugins].enabled without importing them,
    and validates enabled plugins' tool, hook, and command modules in isolation.
    """
    from ..plugins import discover_plugins
    from ..plugins.entrypoints import _normalize
    from ..tools.base import ToolSpec

    results: list[CheckResult] = []
    enabled_normalized = (
        {_normalize(name) for name in enabled} if enabled is not None else None
    )

    folder_plugins: list[Plugin] = []
    seen_plugins: set[tuple[str, Path]] = set()
    plugins_by_name: dict[str, list[Plugin]] = {}

    for search_path in plugin_paths:
        if not search_path.exists():
            results.append(
                CheckResult(
                    name=f"Plugin path: {search_path}",
                    status=CheckStatus.WARNING,
                    message="Configured plugin path does not exist",
                    fix_hint=(
                        "Create the directory or remove it from [plugins].paths "
                        "in your config"
                    ),
                )
            )
            continue
        if not search_path.is_dir():
            results.append(
                CheckResult(
                    name=f"Plugin path: {search_path}",
                    status=CheckStatus.WARNING,
                    message="Configured plugin path is not a directory",
                    fix_hint=(
                        "Point [plugins].paths to a directory containing plugins "
                        "or a plugin package"
                    ),
                )
            )
            continue
        try:
            discovered = discover_plugins([search_path], config=_doctor_config())
        except Exception as exc:
            results.append(
                CheckResult(
                    name=f"Plugin path: {search_path}",
                    status=CheckStatus.ERROR,
                    message=f"Plugin discovery failed: {type(exc).__name__}",
                    details=str(exc),
                )
            )
            continue
        if not discovered:
            results.append(
                CheckResult(
                    name=f"Plugin path: {search_path}",
                    status=CheckStatus.WARNING,
                    message="No plugins found in configured path",
                    fix_hint=(
                        "Expected a Python package directory (__init__.py) or "
                        "src-layout package (pyproject.toml + src/<pkg>/__init__.py)"
                    ),
                )
            )
            continue
        for fp in discovered:
            key = (fp.name, fp.path.resolve())
            if key in seen_plugins:
                continue
            seen_plugins.add(key)
            plugins_by_name.setdefault(fp.name, []).append(fp)

    for copies in plugins_by_name.values():
        # Plugin modules import by dotted name, so only one package of a given
        # name can load. Validate that one; the others would just re-read it.
        active = next((fp for fp in copies if _is_imported_copy(fp)), copies[-1])
        folder_plugins.append(active)
        results.extend(
            CheckResult(
                name=f"Plugin: {fp.name} (folder)",
                status=CheckStatus.WARNING,
                message=(
                    f"Shadowed by same-named plugin at {active.path}; "
                    f"{fp.path} is not validated"
                ),
                fix_hint=(
                    "Rename one of the plugin packages or remove one "
                    "path from [plugins].paths"
                ),
            )
            for fp in copies
            if fp is not active
        )

    if not folder_plugins:
        return results

    results.append(
        CheckResult(
            name="Plugin: folder",
            status=CheckStatus.OK,
            message=f"{len(folder_plugins)} folder plugin(s) discovered",
            details=", ".join(fp.name for fp in folder_plugins) if verbose else None,
        )
    )

    for fp in folder_plugins:
        result_name = f"Plugin: {fp.name} (folder)"
        if (
            enabled_normalized is not None
            and _normalize(fp.name) not in enabled_normalized
        ):
            results.append(
                CheckResult(
                    name=result_name,
                    status=CheckStatus.SKIPPED,
                    message="disabled by plugins.enabled; not loaded",
                )
            )
            continue

        contract_verdicts: list[str] = []
        any_failed = False
        tools: list[ToolSpec] = []
        seen_names: set[str] = set()

        with _isolated_registrations():
            for mod_name in fp.tool_modules:
                discovered_tools, import_errors = _discover_plugin_tools(mod_name)
                contract_verdicts.extend(import_errors)
                any_failed = any_failed or bool(import_errors)
                for tool in discovered_tools:
                    if not isinstance(tool, ToolSpec):
                        contract_verdicts.append(
                            f"{type(tool).__name__}:error(not a ToolSpec)"
                        )
                        any_failed = True
                        continue
                    if tool.name in seen_names:
                        continue
                    seen_names.add(tool.name)
                    tools.append(tool)

            for tool in tools:
                if tool.init is None:
                    contract_verdicts.append(f"{tool.name}:ok(no-init)")
                    continue
                try:
                    initialized = tool.init()
                    if not isinstance(initialized, ToolSpec):
                        contract_verdicts.append(
                            f"{tool.name}:error(init() returned {type(initialized).__name__}, expected ToolSpec)"
                        )
                        any_failed = True
                    else:
                        contract_verdicts.append(f"{tool.name}:ok")
                except Exception as exc:
                    contract_verdicts.append(
                        f"{tool.name}:error({type(exc).__name__}: {exc})"
                    )
                    any_failed = True

            for mod_name in fp.hook_modules:
                verdict, failed = _import_and_check_registrar("hooks", mod_name)
                contract_verdicts.append(verdict)
                any_failed |= failed

            for mod_name in fp.command_modules:
                verdict, failed = _import_and_check_registrar("commands", mod_name)
                contract_verdicts.append(verdict)
                any_failed |= failed

        n_tools = len(tools)
        n_failed = sum(1 for verdict in contract_verdicts if ":error(" in verdict)
        if any_failed:
            status = CheckStatus.ERROR
            message = f"{n_failed}/{len(contract_verdicts)} plugin check(s) failed"
        elif n_tools == 0:
            parts = []
            if fp.hook_modules:
                parts.append(f"{len(fp.hook_modules)} hook module(s)")
            if fp.command_modules:
                parts.append(f"{len(fp.command_modules)} command module(s)")
            message = (
                f"{fp.name}: {', '.join(parts)} ok"
                if parts
                else f"{fp.name}: loaded (no tools)"
            )
            status = CheckStatus.OK
        else:
            status = CheckStatus.OK
            message = f"{fp.name}: {n_tools} tool(s) ok"

        results.append(
            CheckResult(
                name=result_name,
                status=status,
                message=message,
                details=contract_verdicts or None,
                fix_hint=(
                    "Check the plugin's tool init or registration implementation; "
                    "run with --verbose to see per-capability verdicts"
                )
                if any_failed
                else None,
            )
        )

    return results


def _check_plugins(verbose: bool = False) -> list[CheckResult]:
    """Check installed entry-point plugins and configured folder-based plugins.

    Discovers plugins registered under the ``gptme.plugins`` entry-point group,
    skips entry points disabled by ``plugins.enabled`` without importing them,
    scans third-party distribution source before import, then validates each
    plugin's init, tool, and registrar contracts. Tools come from both
    ``plugin.tools`` and ``plugin.tool_modules``.
    Returns one :class:`CheckResult` per plugin with a machine-readable
    per-item verdict list in the ``details`` field.
    """
    from importlib.metadata import entry_points as _entry_points

    from ..plugins.entrypoints import ENTRYPOINT_GROUP, _coerce_to_plugin, _normalize
    from ..plugins.security import scan_plugin_entry_point
    from ..tools.base import ToolSpec

    results: list[CheckResult] = []
    plugin_paths, enabled = _doctor_config().get_plugin_config()
    if enabled == []:
        results.append(
            CheckResult(
                name="Plugin: config",
                status=CheckStatus.OK,
                message=(
                    "All plugins disabled by plugins.enabled = [] "
                    "(remove the `enabled` line to load all)"
                ),
            )
        )
        return results
    enabled_normalized = (
        {_normalize(name) for name in enabled} if enabled is not None else None
    )

    try:
        eps = list(_entry_points(group=ENTRYPOINT_GROUP))
    except Exception as exc:
        results.append(
            CheckResult(
                name="Plugin: discovery",
                status=CheckStatus.ERROR,
                message=f"Entry-point discovery failed: {exc}",
            )
        )
        if plugin_paths:
            results.extend(
                _check_folder_plugins(plugin_paths, enabled, verbose=verbose)
            )
        return results

    if not eps:
        if not plugin_paths:
            results.append(
                CheckResult(
                    name="Plugin: installed",
                    status=CheckStatus.OK,
                    message="No plugins registered (gptme.plugins entry-point group is empty)",
                )
            )
            return results
        return _check_folder_plugins(plugin_paths, enabled, verbose=verbose)

    results.append(
        CheckResult(
            name="Plugin: installed",
            status=CheckStatus.OK,
            message=f"{len(eps)} plugin(s) registered",
            details=", ".join(ep.name for ep in eps) if verbose else None,
        )
    )

    for ep in eps:
        ep_name = ep.name

        # Match discover_entrypoint_plugins(): skip disabled entry points
        # without importing them. Import executes package code.
        module = (
            getattr(ep, "module", None)
            or str(getattr(ep, "value", "")).split(":")[0].strip()
        )
        ep_names = {_normalize(ep_name)}
        if module:
            ep_names.add(_normalize(module.split(".")[0]))
        if enabled_normalized is not None and not (ep_names & enabled_normalized):
            results.append(
                CheckResult(
                    name=f"Plugin: {ep_name}",
                    status=CheckStatus.SKIPPED,
                    message="disabled by plugins.enabled; not loaded",
                )
            )
            continue

        # 1 — scan third-party distribution source before importing it. Importing
        # first would execute exactly the payload this check is meant to catch.
        # A scan that itself raises must not abort the whole doctor run: report a
        # verdict for this plugin and move on.
        security_verdicts: list[str] = []
        try:
            security_scan = scan_plugin_entry_point(ep)
        except Exception as exc:
            results.append(
                CheckResult(
                    name=f"Plugin: {ep_name}",
                    status=CheckStatus.ERROR,
                    message=f"Security scan failed: {type(exc).__name__}",
                    details=str(exc),
                    fix_hint=(
                        f"Check the distribution metadata for {ep_name!r}; "
                        "a malformed install cannot be scanned before import"
                    ),
                )
            )
            continue
        if security_scan is not None:
            if security_scan.findings:
                results.append(
                    CheckResult(
                        name=f"Plugin: {ep_name}",
                        status=CheckStatus.ERROR,
                        message="Security scan blocked import",
                        details=[
                            finding.verdict() for finding in security_scan.findings
                        ],
                        fix_hint=(
                            (
                                f"The scan of {ep_name!r} exceeded its fixed work "
                                "budget, so its source was not fully inspected; "
                                "there is no setting to raise the budget. The "
                                "budget is shared across the package's files, so "
                                "reduce its overall size or repetitive code (run with "
                                "--verbose to see where the budget ran out), or "
                                "remove it"
                            )
                            if all(
                                finding.category == "scan-budget"
                                for finding in security_scan.findings
                            )
                            else (
                                f"Remove or audit the package providing {ep_name!r} "
                                "before loading it"
                            )
                        ),
                    )
                )
                continue
            # Fail closed: a clean result only means something when the module
            # that would be imported was actually scanned. Otherwise a plugin can
            # place its executable source in an unreadable or oversized file and
            # still be reported as verified.
            if not security_scan.entry_point_scanned:
                results.append(
                    CheckResult(
                        name=f"Plugin: {ep_name}",
                        status=CheckStatus.ERROR,
                        message="Security scan could not verify entry point",
                        details=[
                            (
                                "security:error(unverified: entry-point module not "
                                f"scanned; {security_scan.scanned_files} file(s) scanned)"
                            )
                        ],
                        fix_hint=(
                            f"Ensure {ep_name!r} ships its entry-point module as "
                            "readable source under 1 MB"
                        ),
                    )
                )
                continue
            security_verdicts.append(
                f"security:ok({security_scan.scanned_files} files scanned)"
            )

        # 2 — try to import the entry point
        try:
            obj = ep.load()
        except Exception as exc:
            results.append(
                CheckResult(
                    name=f"Plugin: {ep_name}",
                    status=CheckStatus.ERROR,
                    message=f"Import failed: {type(exc).__name__}",
                    details=str(exc),
                    fix_hint=f"Check that the package providing {ep_name!r} is installed correctly",
                )
            )
            continue

        # 3 — coerce to GptmePlugin
        plugin = _coerce_to_plugin(ep_name, obj)
        if plugin is None:
            results.append(
                CheckResult(
                    name=f"Plugin: {ep_name}",
                    status=CheckStatus.ERROR,
                    message="Entry point did not export a GptmePlugin or ToolSpec",
                    details=f"Got {type(obj).__name__!r}",
                    fix_hint=(
                        "Register a GptmePlugin instance or a ToolSpec at the entry point"
                    ),
                )
            )
            continue

        # 4 — plugin-level init() runs before subsystem init at runtime.
        contract_verdicts: list[str] = list(security_verdicts)
        any_failed = False
        if plugin.init is not None:
            try:
                plugin.init(get_config())
                contract_verdicts.append("init:ok")
            except Exception as exc:
                contract_verdicts.append(f"init:error({type(exc).__name__}: {exc})")
                any_failed = True

        # 5 — validate each tool's init() contract (direct + module-provided)
        try:
            tools, import_errors = _iter_plugin_tools(plugin)
        except Exception as exc:
            results.append(
                CheckResult(
                    name=f"Plugin: {ep_name}",
                    status=CheckStatus.ERROR,
                    message=f"Tool discovery failed: {type(exc).__name__}",
                    details=str(exc),
                    fix_hint=(
                        "Check the plugin's tools/tool_modules entries; "
                        "a malformed manifest must not abort doctor"
                    ),
                )
            )
            continue
        contract_verdicts.extend(import_errors)
        any_failed = any_failed or bool(import_errors)
        for tool in tools:
            if tool.init is None:
                contract_verdicts.append(f"{tool.name}:ok(no-init)")
                continue
            try:
                initialized = tool.init()
                if not isinstance(initialized, ToolSpec):
                    contract_verdicts.append(
                        f"{tool.name}:error(init() returned {type(initialized).__name__}, expected ToolSpec)"
                    )
                    any_failed = True
                else:
                    contract_verdicts.append(f"{tool.name}:ok")
            except Exception as exc:
                contract_verdicts.append(
                    f"{tool.name}:error({type(exc).__name__}: {exc})"
                )
                any_failed = True

        # 6 — validate hook and command registration contracts. Each callback
        # runs against a temporary registry so doctor never mutates runtime state.
        if plugin.register_hooks is not None:
            verdict, failed = _check_plugin_registrar("hooks", plugin.register_hooks)
            contract_verdicts.append(verdict)
            any_failed |= failed
        if plugin.register_commands is not None:
            verdict, failed = _check_plugin_registrar(
                "commands", plugin.register_commands
            )
            contract_verdicts.append(verdict)
            any_failed |= failed

        n_tools = len(tools)
        n_failed = sum(1 for verdict in contract_verdicts if ":error(" in verdict)
        if any_failed:
            status = CheckStatus.ERROR
            message = f"{n_failed}/{len(contract_verdicts)} plugin check(s) failed"
        elif n_tools == 0:
            status = CheckStatus.OK
            message = f"{plugin.name}: loaded (no tools)"
        else:
            status = CheckStatus.OK
            message = f"{plugin.name}: {n_tools} tool(s) ok"

        # details is a list so --json consumers can parse per-item verdicts
        # even when an error message contains the old " | " delimiter.
        details = contract_verdicts or None

        results.append(
            CheckResult(
                name=f"Plugin: {ep_name}",
                status=status,
                message=message,
                details=details,
                fix_hint=(
                    "Check the plugin's tool init or registration implementation; "
                    "run with --verbose to see per-capability verdicts"
                )
                if any_failed
                else None,
            )
        )

    if plugin_paths:
        results.extend(_check_folder_plugins(plugin_paths, enabled, verbose=verbose))

    return results


def _summarize_results(results: list[CheckResult]) -> dict[str, int]:
    """Count diagnostic results by status."""
    return {
        "total": len(results),
        "ok": sum(1 for result in results if result.status == CheckStatus.OK),
        "warning": sum(1 for result in results if result.status == CheckStatus.WARNING),
        "error": sum(1 for result in results if result.status == CheckStatus.ERROR),
        "skipped": sum(1 for result in results if result.status == CheckStatus.SKIPPED),
    }


def run_diagnostics(verbose: bool = False) -> tuple[list[CheckResult], dict[str, int]]:
    """Run all diagnostic checks.

    One failing check never aborts the report: a diagnostic tool is most needed
    when the environment is broken, and most checks load the user config, so a
    config that fails to parse would otherwise take down the whole run — hiding
    the Config row that names the corruption. A crash becomes an ERROR result.

    Returns:
        Tuple of (results list, summary dict)
    """
    # Checks in run order, each paired with the category it reports under.
    # Plugin discovery initializes the unified registry used by provider checks,
    # so it must run before API-key and default-model validation. Resolved here
    # rather than at module level so tests can patch individual checks.
    diagnostics: list[tuple[str, Callable[[bool], list[CheckResult]]]] = [
        ("Version", _check_python_version),
        ("Version", _check_version),
        ("Config", _check_config),
        ("Proxy", _check_proxy),
        ("Plugin", _check_plugins),
        ("API Key", _check_api_keys),
        ("Model", _check_default_model),
        ("Tool", _check_tools),
        ("Python", _check_python_deps),
        ("Computer", _check_computer),
        ("Browser", _check_browser),
        ("MCP", _check_mcp),
        ("Permissions", _check_permissions),
    ]

    all_results: list[CheckResult] = []

    for category, check in diagnostics:
        try:
            all_results.extend(check(verbose))
        except Exception as exc:
            logger.debug("%s check failed", category, exc_info=True)
            all_results.append(
                CheckResult(
                    name=f"{category}: Check",
                    status=CheckStatus.ERROR,
                    message=f"Check could not run: {type(exc).__name__}: {exc}",
                    fix_hint="Resolve the errors reported above, then rerun",
                )
            )

    return all_results, _summarize_results(all_results)


def print_results(
    results: list[CheckResult], summary: dict[str, int], verbose: bool = False
) -> int:
    """Print diagnostic results in a formatted table."""
    console.print(
        Panel.fit(
            Text("🩺 gptme doctor", style="bold blue"),
            style="blue",
            padding=(0, 2),
        )
    )
    console.print()

    # Group results by category
    categories: dict[str, list[CheckResult]] = {}
    for result in results:
        category = result.name.split(":")[0]
        if category not in categories:
            categories[category] = []
        categories[category].append(result)

    # Print each category
    for category, cat_results in categories.items():
        table = Table(title=category, show_header=False, box=None, padding=(0, 1))
        table.add_column("Status", width=3)
        table.add_column("Name", style="cyan")
        table.add_column("Message")

        for result in cat_results:
            emoji = _status_emoji(result.status)
            name = result.name.split(": ", 1)[1] if ": " in result.name else result.name

            # Build message with optional details
            msg = result.message
            if verbose and result.details:
                detail_text = (
                    result.details
                    if isinstance(result.details, str)
                    else "\n  ".join(result.details)
                )
                msg += f"\n  [dim]{detail_text}[/dim]"

            table.add_row(emoji, name, msg)

            # Show fix hints: always for errors/warnings; also for skipped
            # checks when --verbose (e.g. unconfigured API keys).
            if result.fix_hint and (
                result.status in (CheckStatus.ERROR, CheckStatus.WARNING)
                or (verbose and result.status == CheckStatus.SKIPPED)
            ):
                table.add_row("", "", f"  [dim]→ {escape(result.fix_hint)}[/dim]")

        console.print(table)
        console.print()

    # Print summary
    status_line = []
    if summary["ok"] > 0:
        status_line.append(f"[green]{summary['ok']} passed[/green]")
    if summary["warning"] > 0:
        status_line.append(f"[yellow]{summary['warning']} warnings[/yellow]")
    if summary["error"] > 0:
        status_line.append(f"[red]{summary['error']} errors[/red]")
    if summary["skipped"] > 0:
        status_line.append(f"[dim]{summary['skipped']} skipped[/dim]")

    console.print(f"Summary: {', '.join(status_line)}")

    # Overall status
    if summary["error"] > 0:
        console.print("\n[red]❌ Some issues need attention[/red]")
        return 1
    if summary["warning"] > 0:
        console.print("\n[yellow]⚠️ System operational with some warnings[/yellow]")
        return 0
    console.print("\n[green]✅ All systems operational[/green]")
    return 0


@click.command()
@click.option("-v", "--verbose", is_flag=True, help="Show detailed output")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@click.option(
    "--fix",
    is_flag=True,
    help=(
        "Repair detected config corruption, then interactively repair provider "
        "authentication and model selection"
    ),
)
def main(verbose: bool = False, output_json: bool = False, fix: bool = False):
    """Run system diagnostics for gptme.

    Checks API keys, tools, dependencies, configuration, and permissions
    to identify any issues that might affect gptme operation.

    \b
    Examples:
        gptme-doctor              # Quick health check
        gptme-doctor --verbose    # Detailed output with paths and hints
        gptme-doctor --json       # Machine-readable output
        gptme-doctor --fix        # Repair config corruption and provider setup
    """
    allow_unencodable_stdout()
    # gptme reads keys and settings from the user's .env files; diagnose the
    # same environment it runs in (gptme/gptme#7672). The /doctor chat command
    # skips this: init() has already loaded them.
    load_user_dotenv()
    sys.exit(doctor(verbose, output_json, fix))


def doctor(verbose: bool = False, output_json: bool = False, fix: bool = False) -> int:
    """Run diagnostics (and repair with ``fix``) and return the exit code.

    Shared by the ``gptme-doctor`` CLI, which exits with the code, and the
    ``/doctor`` chat command, which must not end the chat session.
    """
    if fix and output_json:
        raise click.UsageError("--fix cannot be used with --json")

    if fix:
        # Repair before diagnosing, so the report below reflects the result.
        repaired, repair_failures = _repair_config_corruption()
        for line in repaired:
            click.echo(line)
        for line in repair_failures:
            click.echo(f"Error: {line}", err=True)
        if repair_failures:
            return 2

    results, summary = run_diagnostics(verbose)
    interactive_repair = fix and _is_interactive_terminal()
    if interactive_repair:
        _validate_oauth_for_repair(results)
        summary = _summarize_results(results)

    if output_json:
        import json

        output = {
            "summary": summary,
            "results": [
                {
                    "name": r.name,
                    "status": r.status.value,
                    "message": r.message,
                    "details": r.details,
                    "fix_hint": r.fix_hint,
                }
                for r in results
            ],
        }
        click.echo(json.dumps(output, indent=2))
        return 1 if summary["error"] > 0 else 0
    exit_code = print_results(results, summary, verbose)
    if not fix or not _provider_repair_needed(results):
        return exit_code

    if not interactive_repair:
        click.echo("Interactive repair skipped: run gptme-doctor --fix in a terminal")
        return exit_code

    blocking_source = _model_override_blocking_repair()
    if blocking_source:
        click.echo(
            f"Provider repair cannot replace the active {blocking_source} model "
            "override. Update or unset that override, then rerun gptme-doctor --fix."
        )
        return exit_code

    subscription = _subscription_default_candidate(results)
    try:
        if subscription:
            from ..config import save_default_model
            from ..llm.models import get_recommended_model

            model = f"{subscription}/{get_recommended_model(subscription)}"
            if not click.confirm(
                f"Use the detected {subscription} login as the default ({model})?",
                default=True,
            ):
                return exit_code
            save_default_model(model)
        else:
            if not click.confirm(
                "No working provider is configured. Run provider setup now?",
                default=True,
            ):
                return exit_code
            from .setup import ask_for_api_key

            provider, _ = ask_for_api_key(require_default_model=True)
            from ..config import save_default_model
            from ..llm.models import get_model

            selected_model = get_model(provider).model
            if not selected_model.startswith(f"{provider}/"):
                selected_model = f"{provider}/{selected_model}"
            save_default_model(selected_model)
    except (KeyboardInterrupt, EOFError, click.Abort):
        click.echo("\nProvider repair cancelled.")
        return exit_code
    except Exception as exc:
        click.echo(f"Provider repair failed: {exc}", err=True)
        return 1

    repaired_results, repaired_summary = run_diagnostics(verbose)
    repaired_exit_code = print_results(repaired_results, repaired_summary, verbose)
    return repaired_exit_code


if __name__ == "__main__":
    main()
