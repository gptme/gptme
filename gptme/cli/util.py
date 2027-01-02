"""
CLI for gptme utility commands.

Command groups are split into separate modules for maintainability:
- cmd_agents.py: Live agent scanning (scan for gptme/claude/codex/… processes)
- cmd_chats.py: Chat/conversation management (list, search, export, clean, stats)
- cmd_computer.py: Computer-use tooling (audit-log extracts actions from trajectories)
- cmd_explain.py: Offline answers to concept questions from a bundled FAQ
- cmd_hooks.py: Claude Code hook installation and execution
- cmd_mcp.py: MCP server management (list, test, info, search)
- cmd_batch.py: Batch runner for stdin prompts as fresh non-interactive sessions
- cmd_skills.py: Skills and lessons (list, show, search, install, validate, etc.)
- cmd_snapshot.py: Workspace snapshot management (list snapshots outside a session)
- cmd_sound.py: Play notification sounds (e.g. the ding from Claude Code hooks)
- cmd_trust.py: Approvals of project gptme.toml files (list, revoke)

Inline command groups (smaller, live in this file):
- context: RAG index/retrieve plus workspace/git/journal context generation
"""

# Filter requests' overly-strict version-compatibility warning before any
# import path can pull in `requests`. Newer urllib3/chardet/charset_normalizer
# work fine with requests; the warning just pollutes every CLI invocation.
import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*urllib3.*chardet.*charset_normalizer.*",
)

import fnmatch
import glob
import importlib
import inspect
import io
import json
import locale
import logging
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePath
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast, get_type_hints

import click

from ..util.git_cmd import GIT_CMD
from ..util.stdio import allow_unencodable_stdout
from ..util.terminal import set_env_hint

if TYPE_CHECKING:
    from click.shell_completion import CompletionItem
    from rich.tree import Tree as RichTree

_T = TypeVar("_T")

_LAZY_COMMANDS: dict[str, tuple[str, str]] = {
    "agents": (".cmd_agents", "agents"),
    "capabilities": (".cmd_capabilities", "capabilities"),
    "attest": (".cmd_attest", "attest"),
    "batch": (".cmd_batch", "batch_cmd"),
    "chats": (".cmd_chats", "chats"),
    "computer": (".cmd_computer", "computer"),
    "explain": (".cmd_explain", "explain"),
    "guard": (".cmd_guard", "guard"),
    "hooks": (".cmd_hooks", "hooks"),
    "mcp": (".cmd_mcp", "mcp"),
    "memory": (".cmd_memory", "memory"),
    "resume": (".cmd_resume", "resume"),
    # Unified review group (gptme#3442): ``gptme-util review watch``
    "review": (".cmd_review", "review"),
    # Backward-compat alias kept so existing scripts are not broken.
    "review-watch": (".cmd_review_watch", "review_watch"),
    "skills": (".cmd_skills", "skills"),
    "slop": (".cmd_slop", "slop"),
    "snapshot": (".cmd_snapshot", "snapshot"),
    "sound": (".cmd_sound", "sound"),
    "stats": (".cmd_stats", "stats"),
    "status": (".cmd_status", "status"),
    "dataset": (".cmd_dataset", "dataset"),
    "trust": (".cmd_trust", "trust"),
}

# Short help for lazy commands, so --help and shell completion do not import every
# cmd_* module. Kept in sync with the real commands by tests/test_console_script_imports.py.
_LAZY_HELP: dict[str, str] = {
    "agents": "Inspect live agent processes on this host.",
    "attest": "Generate and verify output attestations.",
    "batch": "Run stdin prompts as fresh non-interactive gptme sessions.",
    "capabilities": "Export a session-resolved snapshot of tools, skills, plugins, and MCP servers.",
    "chats": "Commands for managing chat logs and queued follow-ups.",
    "computer": "Computer-use tooling: audit, diagnostics.",
    "dataset": "Build fine-tuning datasets from gptme session trajectories.",
    "explain": "Explain a gptme concept, offline.",
    "guard": "Pre-execution command guards.",
    "hooks": "Integrate gptme lessons with Claude Code and Codex via hooks.",
    "mcp": "Commands for managing MCP servers.",
    "memory": "Cross-harness memory store: CC-compatible entries, layered roots.",
    "resume": "Rehydrate a <<RESUMED SESSION>> prompt from a prior session trajectory.",
    "review": "Unified review pipeline: AI reviewer + AI author fix loop.",
    "review-watch": "Watch a PR for new review comments and iterate automatically.",
    "skills": "Browse and inspect skills and lessons.",
    "slop": "Detect LLM-generated slop in text (hedging, tics, em-dash abuse, …).",
    "snapshot": "Commands for managing workspace snapshots.",
    "sound": "Play gptme notification sounds from other harnesses' hooks.",
    "stats": "Show global LLM usage and cost statistics across all conversation logs.",
    "status": "Generate a portable operator handoff / session-status document.",
    "trust": "Show and take back approvals of project gptme.toml files.",
}

# Inline groups defined via @main.group() in this file
_INLINE_COMMANDS = frozenset(
    {
        "providers",
        "tokens",
        "context",
        "llm",
        "tools",
        "prompts",
        "models",
        "profile",
        "completions",
    }
)

# All top-level subcommand names for gptme-util — exported for the gptme main CLI
# to enable dynamic dispatch without importing the full util module at startup.
UTIL_SUBCOMMANDS: list[str] = sorted(set(_LAZY_COMMANDS) | _INLINE_COMMANDS)


def get_model_list(*args, **kwargs):
    """Lazy proxy so tests can still patch ``gptme.cli.util.get_model_list``."""
    from ..llm.models import get_model_list as _get_model_list  # fmt: skip

    return _get_model_list(*args, **kwargs)


def list_models(*args, **kwargs):
    """Lazy proxy so util commands don't import model code at module import time."""
    from ..llm.models import list_models as _list_models  # fmt: skip

    return _list_models(*args, **kwargs)


def model_to_dict(model):
    """Lazy proxy used by JSON model output."""
    from ..llm.models import model_to_dict as _model_to_dict  # fmt: skip

    return _model_to_dict(model)


def get_config(*args, **kwargs):
    """Lazy proxy so tests can still patch ``gptme.cli.util.get_config``."""
    from ..config import get_config as _get_config  # fmt: skip

    return _get_config(*args, **kwargs)


class LazyGroup(click.Group):
    """Click group that imports heavyweight subcommands on demand."""

    _describing = False

    def invoke(self, ctx: click.Context) -> object:
        """Report a broken config or logs directory as one line, not a traceback."""
        try:
            return super().invoke(ctx)
        except OSError as e:
            from ..dirs import LogsDirError

            if isinstance(e, LogsDirError):
                raise click.ClickException(str(e)) from e
            raise
        except ValueError as e:
            # Imported only on failure: this module stays free of tomlkit at
            # import time (see the per-script --help import budget).
            from ..config.user import InvalidConfigError

            if isinstance(e, InvalidConfigError):
                raise click.ClickException(str(e)) from e
            # A TOOL_ALLOWLIST (env or [env]) that is invalid or names an unknown
            # tool makes init_tools() raise; gptme reports it as a usage error, so
            # do the same here rather than printing a traceback.
            from ..tools import UnknownToolError

            if isinstance(e, UnknownToolError):
                raise click.ClickException(str(e)) from e
            raise

    def list_commands(self, ctx: click.Context) -> list[str]:
        commands = set(super().list_commands(ctx))
        commands.update(_LAZY_COMMANDS)
        return sorted(commands)

    def _describe(self, fn: Callable[..., _T], *args: object) -> _T:
        """Run fn with lazy commands replaced by help-only stubs.

        Listing subcommands (--help, shell completion) only needs names and a
        short help line, so it must not import every cmd_* module.
        """
        self._describing = True
        try:
            return fn(*args)
        finally:
            self._describing = False

    def format_commands(
        self, ctx: click.Context, formatter: click.HelpFormatter
    ) -> None:
        self._describe(super().format_commands, ctx, formatter)

    def shell_complete(
        self, ctx: click.Context, incomplete: str
    ) -> "list[CompletionItem]":
        return self._describe(super().shell_complete, ctx, incomplete)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command

        target = _LAZY_COMMANDS.get(cmd_name)
        if target is None:
            return None

        if self._describing and cmd_name in _LAZY_HELP:
            return click.Command(cmd_name, help=_LAZY_HELP[cmd_name])

        module_name, attr_name = target
        module = importlib.import_module(module_name, package=__package__)
        command = getattr(module, attr_name)
        self.add_command(command, cmd_name)
        return command


if _parent_prog := os.environ.get("GPTME_PARENT_PROG"):
    sys.argv[0] = _parent_prog


@click.group(cls=LazyGroup)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose output.")
def main(verbose: bool = False):
    """Utility commands for gptme."""
    allow_unencodable_stdout()

    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)


@main.command("completions")
@click.option("--shell", type=click.Choice(["bash", "zsh", "fish"]))
def completions(shell: str | None) -> None:
    """Install or update shell completions for gptme's Click CLIs."""
    from .setup import _detect_shell, _install_click_completions

    shell = shell or _detect_shell()
    if shell is None:
        raise click.ClickException(
            "Could not detect shell; pass --shell bash, zsh, or fish."
        )
    _install_click_completions(shell)


@main.group()
def providers():
    """Commands for managing custom providers."""


@providers.command("list")
@click.option(
    "--discover/--no-discover",
    default=True,
    help="Probe well-known local OpenAI-compatible endpoints (Ollama :11434, LM Studio :1234).",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def providers_list(discover: bool = True, as_json: bool = False):
    """List configured and auto-discovered local OpenAI-compatible providers.

    Configured ``[[providers]]`` entries are listed first. Then gptme probes
    Ollama (``http://127.0.0.1:11434/v1/models``) and LM Studio
    (``http://127.0.0.1:1234/v1/models``) and reports each candidate — live
    servers and the reason a probe did not count as available. Discovery never
    writes config; use ``gptme providers add`` to persist a provider.
    """
    config = get_config()
    discovered = []
    if discover:
        from ..llm.local_discovery import (  # fmt: skip
            discover_local_providers,
            local_discovery_disabled,
        )

        discovered = discover_local_providers(configured=config.user.providers)

    if as_json:
        _env_disabled = discover and local_discovery_disabled()
        payload = {
            "configured": [_configured_provider_dict(p) for p in config.user.providers],
            "discovered": [r.to_dict() for r in discovered],
            "discovery_disabled": not discover or _env_disabled,
        }
        click.echo(json.dumps(payload, indent=2))
        return

    if not config.user.providers:
        from ..config.user import get_user_config_paths  # fmt: skip
        from ..util import path_with_tilde  # fmt: skip

        click.echo("📭 No custom providers configured")
        click.echo()
        click.echo("Run `gptme providers add` to configure one interactively, or")
        # Not gptme.toml: a project cannot define providers.
        click.echo(f"add manually to {path_with_tilde(get_user_config_paths()[0])}:")
        click.echo()
        click.echo("[[providers]]")
        click.echo('name = "my-provider"')
        click.echo('base_url = "http://localhost:8000/v1"')
        click.echo('api_key_env = "MY_PROVIDER_API_KEY"')
        click.echo('default_model = "my-model"')
        click.echo()
    else:
        click.echo(f"🔌 Found {len(config.user.providers)} custom provider(s):")
        click.echo()

        for provider in config.user.providers:
            click.echo(f"📡 {provider.name}")
            click.echo(f"   Base URL: {provider.base_url}")

            # Show API key source (but not the actual key)
            if provider.api_key:
                click.echo("   API Key: (configured directly)")
            elif provider.api_key_env:
                click.echo(f"   API Key: ${provider.api_key_env}")
            else:
                click.echo(
                    f"   API Key: ${provider.name.upper().replace('-', '_')}_API_KEY (default)"
                )

            if provider.default_model:
                click.echo(f"   Default Model: {provider.default_model}")

            click.echo()

    if not discover:
        return

    click.echo("🔍 Local auto-discovery")
    if not discovered:
        if local_discovery_disabled():
            click.echo("   (disabled via GPTME_NO_LOCAL_DISCOVERY)")
        else:
            click.echo("   (no local providers found)")
        return

    for result in discovered:
        _print_discovery_result(result)


def _configured_provider_dict(provider) -> dict:
    return {
        "name": provider.name,
        "base_url": provider.base_url,
        "api_key_env": provider.api_key_env,
        "default_model": provider.default_model,
        "api_key_configured": bool(provider.api_key),
    }


def _strip_controls(s: str) -> str:
    """Strip C0/C1 terminal control characters from untrusted probe output."""
    import re

    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", s)


def _print_discovery_result(result) -> None:
    from ..llm.local_discovery import DiscoveryResult  # fmt: skip

    if not isinstance(result, DiscoveryResult):
        raise TypeError(f"expected DiscoveryResult, got {type(result).__name__}")
    cand = result.candidate
    status_icon = {
        "up": "✅",
        "down": "⚪",
        "incompatible": "❌",
        "auth_required": "🔒",
        "error": "❌",
    }.get(result.status, "⚪")
    click.echo(f"   {status_icon} {cand.display_name}  {cand.base_url}")
    click.echo(f"      probe: {cand.models_url}")
    if result.status == "up":
        if result.models:
            safe_models = [_strip_controls(m) for m in result.models]
            shown = ", ".join(safe_models[:8])
            extra = (
                f" (+{len(result.models) - 8} more)" if len(result.models) > 8 else ""
            )
            click.echo(f"      models ({len(result.models)}): {shown}{extra}")
        else:
            click.echo("      models: (none listed — server is up)")
        if result.configured_as:
            click.echo(f"      already configured as '{result.configured_as}'")
        else:
            example = next(
                (s for m in result.models if (s := _strip_controls(m))), "<model>"
            )
            click.echo("      not in config — persist with `gptme providers add`, or:")
            click.echo(
                f"      OPENAI_BASE_URL={cand.base_url} gptme -m local/{example}"
            )
    else:
        click.echo(f"      {_strip_controls(result.reason)}")
        if result.status == "down":
            click.echo(f"      hint: {cand.hint}")
        if result.configured_as:
            if result.status == "down":
                click.echo(
                    f"      configured as '{result.configured_as}' but the endpoint is not reachable"
                )
            else:
                click.echo(
                    f"      configured as '{result.configured_as}' but did not respond as expected"
                )


@providers.command("test")
@click.argument("provider_name")
def providers_test(provider_name: str):
    """Test connectivity to a custom provider.

    Connects to the provider's API and lists available models.
    """
    config = get_config()

    # Find the provider config
    provider_cfg = next(
        (p for p in config.user.providers if p.name == provider_name), None
    )
    if not provider_cfg:
        click.echo(f"❌ Provider '{provider_name}' not found in config")
        click.echo()
        if config.user.providers:
            names = [p.name for p in config.user.providers]
            click.echo(f"Available providers: {', '.join(names)}")
        else:
            click.echo(
                "No custom providers configured. Run `gptme providers add` "
                "to configure one interactively."
            )
        sys.exit(1)

    click.echo(f"🔌 Testing provider: {provider_name}")
    click.echo(f"   Base URL: {provider_cfg.base_url}")

    # Resolve API key the way a conversation does, [env] in config.toml included
    api_key = None
    key_source = ""
    if provider_cfg.api_key:
        api_key = provider_cfg.api_key
        key_source = "(configured directly)"
    elif provider_cfg.api_key_env:
        api_key = config.get_env(provider_cfg.api_key_env)
        key_source = f"${provider_cfg.api_key_env}"
        if not api_key:
            click.echo(f"   ❌ API key env var {key_source} is not set")
            sys.exit(1)
    else:
        env_var = provider_cfg.default_api_key_env
        api_key = config.get_env(env_var)
        key_source = f"${env_var}"
        if not api_key:
            # What a conversation sends then, as the SDK needs some key
            api_key = "default-key"
            key_source = f"none (${env_var} is not set), sending a placeholder"

    click.echo(f"   API Key: {key_source}")
    click.echo()

    # Try to connect and list models
    from ..llm.credential_errors import _unsendable_request, redact_keys  # fmt: skip

    try:
        from openai import NotFoundError, OpenAI  # fmt: skip

        client = OpenAI(api_key=api_key, base_url=provider_cfg.base_url, timeout=10)

        click.echo("   Connecting...")
        start = time.monotonic()
        try:
            models_response = client.models.list()
        except (NotFoundError, AttributeError) as e:
            # Not found, or a web page, which the SDK trips over (AttributeError).
            click.echo("   ❌ The server answers, but not with a list of models.")
            if isinstance(e, NotFoundError):
                click.echo(f"      It says: {redact_keys(str(e), [api_key])}")
            if not provider_cfg.base_url.rstrip("/").endswith("/v1"):
                click.echo("      Check the base URL: it usually ends in /v1.")
            sys.exit(1)
        elapsed = time.monotonic() - start
        model_list = list(models_response)

        click.echo(f"   ✅ Connected! ({elapsed:.1f}s)")
        click.echo(f"   📋 Available models ({len(model_list)}):")

        for model in model_list[:10]:
            marker = " ⭐" if model.id == provider_cfg.default_model else ""
            click.echo(f"      • {model.id}{marker}")

        if len(model_list) > 10:
            click.echo(f"      ... and {len(model_list) - 10} more")

        if provider_cfg.default_model:
            found = any(m.id == provider_cfg.default_model for m in model_list)
            if found:
                click.echo(
                    f"\n   ✅ Default model '{provider_cfg.default_model}' is available"
                )
            else:
                click.echo(
                    f"\n   ⚠️  Default model '{provider_cfg.default_model}' "
                    "not found in model list"
                )

    except Exception as e:
        # Some servers repeat the key they refused
        unsendable = _unsendable_request(e)
        reason = unsendable[0] if unsendable else redact_keys(str(e), [api_key])
        click.echo(f"   ❌ Connection failed: {reason}")
        sys.exit(1)


@providers.command("add")
def providers_add():
    """Interactively add a custom OpenAI-compatible provider.

    Prompts for provider name, base URL, API key, and default model, then
    writes them to config.toml in your user config folder (~/.config/gptme), or
    to config.local.toml there if you enter an API key.

    Example providers: Ollama (http://localhost:11434/v1), LM Studio
    (http://localhost:1234/v1), vLLM, or any OpenAI-compatible relay.
    """
    from .setup import _setup_custom_provider  # local import to avoid circular dep

    _setup_custom_provider()


@main.group()
def tokens():
    """Commands for token counting."""


@tokens.command("count")
@click.argument("text", required=False)
@click.option("-m", "--model", default="gpt-4", help="Model to use for token counting.")
@click.option(
    "-f",
    "--file",
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
    help="File to count tokens in. Use '-' to read from stdin.",
)
def tokens_count(text: str | None, model: str, file: str | None):
    """Count tokens in text or file."""
    from ..util.tokens import has_known_tokenizer, len_tokens  # fmt: skip

    # Warn if both --file and a text argument are provided; --file takes precedence.
    if file and text:
        print(
            "Warning: Both --file and text argument provided; text argument ignored.",
            file=sys.stderr,
        )

    # Get text from file if specified (or stdin via "-"). Read raw bytes and
    # decode explicitly: UTF-8 first, then the locale encoding as a fallback
    # so valid non-UTF-8 text files (e.g. cp1252) keep working as before.
    data: bytes | None = None
    try:
        if file:
            if file == "-":
                data = sys.stdin.buffer.read()
            else:
                with open(file, "rb") as f:
                    data = f.read()
        elif text == "-":
            data = sys.stdin.buffer.read()

        if data is not None:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as e:
                source = "stdin" if file in (None, "-") else file
                fallback = locale.getpreferredencoding(False) or "utf-8"
                try:
                    text = data.decode(fallback)
                except (UnicodeDecodeError, LookupError):
                    raise click.ClickException(
                        f"{source} is not valid UTF-8 text"
                        f" (and not decodable as {fallback}): {e.reason}"
                    ) from None
                click.echo(
                    f"Warning: {source} is not UTF-8; decoded using {fallback}",
                    err=True,
                )
    except OSError as e:
        raise click.ClickException(f"failed to read {file}: {e}") from None

    if not text:
        print(
            "Error: No text provided. Use --file, a text argument, "
            "or '-' to read from stdin."
        )
        sys.exit(1)

    # Warn when tiktoken has no native encoding for this model. The helper may
    # use cl100k_base or a character approximation, so don't claim which one.
    if not has_known_tokenizer(model):
        print(
            f"Warning: No native tokenizer for '{model}'; count is an estimate.",
            file=sys.stderr,
        )

    # Count tokens via gptme's shared tokenizer helper. It handles gptme's
    # canonical "provider/model" names (e.g. "openai/gpt-4o" -> o200k_base),
    # and falls back to a cl100k_base / character estimate for models tiktoken
    # doesn't natively recognize, instead of erroring out. Counts are estimates.
    print(f"Token count ({model}): {len_tokens(text, model)}")


@main.group()
def context():
    """Commands for context generation."""


@context.command("index")
@click.argument("path", type=click.Path(exists=True))
def context_index(path: str):
    """Index a file or directory for context retrieval."""
    from ..tools.rag import _has_gptme_rag, init, rag_index  # fmt: skip

    if not _has_gptme_rag():
        print(
            "Error: gptme-rag is not installed. Please install it to use this feature."
        )
        sys.exit(1)

    # Initialize RAG
    init()

    # Index the file/directory
    click.echo("Indexing. This can take minutes for hundreds of files.", err=True)
    try:
        output = rag_index(path)
    except RuntimeError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    print(output)


@context.command("retrieve")
@click.argument("query")
@click.option("--full", is_flag=True, help="Show full context of search results")
def context_retrieve(query: str, full: bool):
    """Search indexed documents for relevant context."""
    from ..tools.rag import _has_gptme_rag, init, rag_search  # fmt: skip

    if not query.strip():
        click.echo("Error: query cannot be empty.", err=True)
        sys.exit(1)

    if not _has_gptme_rag():
        print(
            "Error: gptme-rag is not installed. Please install it to use this feature."
        )
        sys.exit(1)

    # Initialize RAG
    init()

    # Search for the query
    try:
        results = rag_search(query, return_full=full)
    except RuntimeError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    print(results)


@context.command("search-conversations")
@click.argument("query")
@click.option(
    "--top-k",
    default=3,
    show_default=True,
    type=int,
    help="Number of results to return",
)
def context_search_conversations(query: str, top_k: int):
    """Search indexed conversations for relevant context.

    Returns the most relevant past conversation snippets for the given query.
    Requires conversations to be indexed first with `rag_index_conversations`
    (use `rag_index_conversations()` via the ipython tool, or `gptme context index` on a directory).
    """
    from ..tools.rag import _has_gptme_rag, init, rag_search  # fmt: skip

    if not query.strip():
        click.echo("Error: query cannot be empty.", err=True)
        sys.exit(1)

    if not _has_gptme_rag():
        print(
            "Error: gptme-rag is not installed. Please install it to use this feature."
        )
        sys.exit(1)

    # Initialize RAG
    init()

    # Search for the query
    try:
        results = rag_search(query, return_full=True, top_k=top_k)
    except RuntimeError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    if not results.strip():
        print(
            "No relevant conversations found. "
            "Try indexing conversations first with `rag_index_conversations()` "
            "via the ipython tool."
        )
        return

    print(f"Top {top_k} relevant conversations:\n")
    print(results)


def _git_run(cmd: list[str], check: bool = True, timeout: int = 10) -> tuple[str, bool]:
    """Run a git command and return (stdout, success)."""
    try:
        env = os.environ.copy()
        env.update({"PAGER": "cat", "GIT_PAGER": "cat", "GIT_TERMINAL_PROMPT": "0"})
        result = subprocess.run(
            [GIT_CMD] + cmd,
            capture_output=True,
            text=True,
            check=check,
            env=env,
            timeout=timeout,
        )
        if result.returncode != 0:
            return (result.stderr or result.stdout).strip(), False
        return result.stdout.strip(), True
    except subprocess.TimeoutExpired:
        return "", False
    except subprocess.CalledProcessError as e:
        return e.stderr.strip(), False
    except FileNotFoundError:
        # Git is optional for ``context tree`` (ignoreCase lookup). Missing
        # binary must not abort the command.
        return "", False


def _codeblock(langtag: str, content: str) -> str:
    return f"```{langtag}\n{content}\n```"


class _IgnoreRule(NamedTuple):
    """One gitignore-style rule, matched relative to the workspace root."""

    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


def _trim_unescaped_trailing_spaces(line: str) -> str:
    """Git drops unescaped trailing spaces; an escaped trailing space is kept."""
    i = len(line)
    while i > 0 and line[i - 1] == " ":
        bs = 0
        j = i - 2
        while j >= 0 and line[j] == "\\":
            bs += 1
            j -= 1
        if bs % 2 == 1:
            # ``foo\\ `` → pattern ``foo `` (backslash consumed, space kept)
            return line[: i - 2] + " "
        i -= 1
    return line[:i]


def _unescape_gitignore_pattern(pattern: str) -> str | None:
    """Decode gitignore backslash escapes into an fnmatch pattern.

    Git: ``\\X`` is a literal ``X``. After trailing-space handling, leftover
    ``\\\\`` pairs are a literal backslash. Python ``fnmatch`` does not treat
    ``\\\\`` as an escaped backslash, so they must be decoded here. Escaped
    glob metacharacters become character classes so they stay literal.

    A trailing unmatched ``\\`` is an invalid gitignore pattern and never
    matches (git check-ignore ignores the rule).
    """
    special = {"*": "[*]", "?": "[?]", "[": "[[]", "]": "[]]"}
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        if pattern[i] == "\\":
            if i + 1 >= n:
                return None
            nxt = pattern[i + 1]
            out.append(special.get(nxt, nxt))
            i += 2
        else:
            out.append(pattern[i])
            i += 1
    return "".join(out)


def _parse_gitignore_pattern(raw: str) -> _IgnoreRule | None:
    """Parse a single gitignore line into a match rule.

    Implements the subset that ``context tree`` advertised but did not honor
    when it used ``Path.match`` on absolute paths: ``#`` comments, ``!``
    negation (last match wins), trailing ``/`` (directories only), and a
    leading ``/`` or any interior ``/`` (anchored to the gitignore directory).

    Git does not strip leading whitespace: `` !secret`` is a pattern, not a
    negation, and ``#`` comments only when ``#`` is the first character.
    """
    line = _trim_unescaped_trailing_spaces(raw.rstrip("\r\n"))
    if not line or line.startswith("#"):
        return None

    negated = line.startswith("!")
    if negated:
        line = line[1:]
        if not line:
            return None

    dir_only = line.endswith("/")
    if dir_only:
        line = line[:-1]
        if not line:
            return None

    # gitignore: a slash other than a trailing one anchors the pattern to the
    # .gitignore directory. A leading slash is the explicit form of that.
    anchored = line.startswith("/") or ("/" in line)
    if line.startswith("/"):
        line = line[1:]
        if not line:
            return None

    pattern = _unescape_gitignore_pattern(line)
    if pattern is None:
        return None
    return _IgnoreRule(
        pattern=pattern,
        negated=negated,
        dir_only=dir_only,
        anchored=anchored,
    )


def _global_gitignore_path() -> str:
    return os.path.expanduser("~/.config/git/ignore")


def _read_gitignore(path: str) -> list[_IgnoreRule]:
    # Git applies core.excludesFile / ~/.config/git/ignore first, then the
    # repository .gitignore. Last-match-wins, so repo rules must come last.
    rules: list[_IgnoreRule] = []
    for fp in [_global_gitignore_path(), os.path.join(path, ".gitignore")]:
        if os.path.exists(fp):
            # Git treats .gitignore as bytes. surrogateescape round-trips
            # invalid bytes the same way os.walk decodes filenames, so
            # patterns containing them still match.
            with open(fp, encoding="utf-8", errors="surrogateescape") as f:
                for raw in f:
                    rule = _parse_gitignore_pattern(raw)
                    if rule is not None:
                        rules.append(rule)
    return rules


def _default_ignore_case() -> bool:
    """Git's default core.ignoreCase: true on Windows, false elsewhere."""
    return os.name == "nt"


def _git_ignore_case(workspace: str) -> bool:
    """Honor ``core.ignoreCase`` when set; otherwise Git's platform default."""
    out, ok = _git_run(
        ["-C", workspace, "config", "--get", "--bool", "core.ignoreCase"],
        check=False,
    )
    val = out.lower()
    if ok and val in ("true", "false"):
        return val == "true"
    return _default_ignore_case()


def _fnmatch_part(name: str, pat: str, *, ignore_case: bool) -> bool:
    """Match one path component.

    Python's ``fnmatch.fnmatch`` is only case-insensitive on Windows, so
    ``core.ignoreCase=true`` on POSIX has to fold both sides explicitly.
    """
    if ignore_case:
        name = name.lower()
        pat = pat.lower()
    return fnmatch.fnmatchcase(name, pat)


def _glob_match_parts(
    text_parts: list[str],
    pattern_parts: list[str],
    *,
    ignore_case: bool | None = None,
) -> bool:
    """Match path components against a gitignore glob, including ``**``.

    ``*`` / ``?`` do not cross ``/``. ``**`` as a whole component matches zero
    or more directories; a trailing ``/**`` matches one or more descendants
    (contents of the prefix, not the prefix itself).

    Iterative DP so a rule with many ``**/`` components cannot RecursionError
    or hang on a long walked path (untrusted gitignore complexity bound, not a
    hot-path optimization).
    """
    if ignore_case is None:
        ignore_case = _default_ignore_case()
    n = len(text_parts)
    m = len(pattern_parts)
    reachable = [False] * (n + 1)
    reachable[0] = True

    for pi, pat in enumerate(pattern_parts):
        nxt = [False] * (n + 1)
        if pat == "**":
            if pi == m - 1:
                return any(reachable[ti] for ti in range(n))
            filled = False
            for ti in range(n + 1):
                if reachable[ti]:
                    filled = True
                if filled:
                    nxt[ti] = True
        else:
            for ti in range(n):
                if reachable[ti] and _fnmatch_part(
                    text_parts[ti], pat, ignore_case=ignore_case
                ):
                    nxt[ti + 1] = True
        reachable = nxt
        if not any(reachable):
            return False

    return reachable[n]


def _glob_match(text: str, pattern: str, *, ignore_case: bool | None = None) -> bool:
    return _glob_match_parts(
        text.split("/"), pattern.split("/"), ignore_case=ignore_case
    )


def _rule_matches(
    rule: _IgnoreRule,
    rel: str,
    is_dir: bool,
    *,
    ignore_case: bool | None = None,
) -> bool:
    """True if *rule* matches this path itself (not an ancestor)."""
    if rule.dir_only and not is_dir:
        return False
    if rule.anchored:
        return _glob_match(rel, rule.pattern, ignore_case=ignore_case)
    # Unanchored patterns match the basename in any directory (git).
    return _glob_match(rel.rsplit("/", 1)[-1], rule.pattern, ignore_case=ignore_case)


def _self_is_ignored(
    rel: str,
    is_dir: bool,
    rules: list[_IgnoreRule],
    *,
    ignore_case: bool | None = None,
) -> bool:
    ignored = False
    for rule in rules:
        if _rule_matches(rule, rel, is_dir, ignore_case=ignore_case):
            ignored = not rule.negated
    return ignored


def _path_is_ignored(
    rel: str,
    is_dir: bool,
    rules: list[_IgnoreRule],
    *,
    ignore_case: bool | None = None,
) -> bool:
    """Return whether *rel* is ignored. Last matching rule wins (gitignore).

    An ignored parent directory keeps its descendants ignored: git does not
    re-include a file whose parent is excluded. Negations therefore apply only
    to the path they match, not to descendants of that path.
    """
    if not rel:
        return False
    parts = rel.split("/")
    for i in range(1, len(parts)):
        if _self_is_ignored("/".join(parts[:i]), True, rules, ignore_case=ignore_case):
            return True
    return _self_is_ignored(rel, is_dir, rules, ignore_case=ignore_case)


def _walk_directory(
    directory: Path,
    tree: "RichTree",
    rules: list[_IgnoreRule],
    max_depth: int | None,
    depth: int = 1,
    *,
    root: Path,
    ignore_case: bool | None = None,
) -> None:
    from rich.filesize import decimal
    from rich.markup import escape
    from rich.text import Text

    if max_depth is not None and depth > max_depth:
        return
    try:
        for path in sorted(
            Path(directory).iterdir(), key=lambda p: (p.is_file(), p.name.lower())
        ):
            rel = path.relative_to(root).as_posix()
            try:
                is_dir = path.is_dir()
            except OSError:
                is_dir = False
            if _path_is_ignored(rel, is_dir, rules, ignore_case=ignore_case):
                continue
            try:
                if is_dir:
                    style = "dim" if path.name.startswith("__") else ""
                    branch = tree.add(
                        f"[bold magenta][link file://{path}]{escape(path.name)}/",
                        style=style,
                        guide_style=style,
                    )
                    _walk_directory(
                        path,
                        branch,
                        rules,
                        max_depth,
                        depth + 1,
                        root=root,
                        ignore_case=ignore_case,
                    )
                else:
                    text = Text(path.name, "green")
                    text.highlight_regex(r"\..*$", "bold red")
                    text.stylize(f"link file://{path}")
                    text.append(f" ({decimal(path.stat().st_size)})", "blue")
                    tree.add(text)
            except OSError as e:
                tree.add(f"[red]{path.name} [Error: {e}]")
    except (PermissionError, OSError) as e:
        tree.add(f"[red][Error: {e}]")


@context.command("git")
def context_git():
    """Summarise the current git repo: branch, recent commits, staged/unstaged changes."""
    output, success = _git_run(["rev-parse", "--git-dir"])
    if not success:
        click.echo("Not a git repository", err=True)
        raise SystemExit(1)

    print("## Git\n")

    log_out, ok = _git_run(
        [
            "log",
            "--pretty=format:%h (%ad) %s",
            "--date=format:%Y-%m-%d %H:%M",
            "-n",
            "5",
        ]
    )
    if ok and log_out:
        print("### Recent commits")
        for line in log_out.split("\n"):
            print(f"- {line}")
        print()

    status_out, ok = _git_run(["status", "-vv"])
    if ok and status_out:
        print(_codeblock("", status_out))


@context.command("tree")
@click.option(
    "--path",
    type=click.Path(exists=True, file_okay=False, dir_okay=True),
    default=".",
    help="Workspace root",
)
@click.option("--max-depth", type=click.IntRange(min=0), default=1, help="Tree depth")
def context_tree(path: str, max_depth: int):
    """Print workspace directory tree (respects .gitignore)."""
    from rich.console import Console
    from rich.tree import Tree

    root = Path(path)
    rules = _read_gitignore(path)
    ignore_case = _git_ignore_case(path)
    # Always hide git metadata, even when .gitignore doesn't mention it.
    # Linked worktrees and submodules use a ``.git`` *file*, so this is not
    # directory-only — basename ``.git`` is hidden regardless of type.
    rules.append(
        _IgnoreRule(pattern=".git", negated=False, dir_only=False, anchored=False)
    )
    abs_path = os.path.abspath(path)
    tree = Tree(abs_path, guide_style="bold bright_blue")
    _walk_directory(root, tree, rules, max_depth, root=root, ignore_case=ignore_case)
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, color_system=None)
    console.print(tree)
    print("## Workspace structure")
    print(_codeblock("tree", buffer.getvalue().rstrip()))


def _relpath_matches_exclude(relpath: PurePath | None, pat: str) -> bool:
    """Match a workspace-relative path against a gptme.toml exclude pattern.

    ``fnmatch`` treats ``/`` as a literal, so Windows ``str(Path)`` backslashes
    miss directory globs such as ``private/*``. Use POSIX separators.
    """
    if relpath is None:
        return False
    return fnmatch.fnmatch(relpath.as_posix(), pat)


def _workspace_glob_pattern(pattern: PurePath) -> str:
    """Return a gptme.toml include glob using POSIX separators.

    ``Path.glob`` and ``glob.has_magic`` treat ``/`` as the directory
    separator in patterns. Windows ``str(Path)`` uses backslashes, so a
    config glob such as ``src/types/*.ts`` would fail to expand.
    """
    return pattern.as_posix()


@context.command("files")
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Path to gptme.toml (default: auto-discover from git root or cwd)",
)
def context_files(config: str | None):
    """Print the contents of all files listed in gptme.toml [prompt] files.

    Replaces ad-hoc context scripts in non-gptme harnesses (autonomous runs,
    project-monitoring) that manually concatenate gptme.toml prompt files.
    """
    from glob import has_magic

    from ..config.project import get_project_config, load_project_config_file
    from ..prompts.workspace import _sorted_workspace_matches

    # Read it the way gptme does, so both use the same files
    if config:
        toml_path = Path(config).absolute()
        workspace = toml_path.parent.resolve()
        # .github/gptme.toml configures the repository around it, unless .github
        # is a repository of its own
        if workspace.name == ".github" and not (workspace / ".git").exists():
            workspace = workspace.parent
        project = load_project_config_file(toml_path, workspace, quiet=True)
        if project is None:
            raise click.ClickException(f"Can't read {config} as a config file.")
    else:
        workspace = Path.cwd().resolve()
        project = get_project_config(workspace, quiet=True)
        if project is None:
            root, ok = _git_run(["rev-parse", "--show-toplevel"])
            if ok and root:
                workspace = Path(root).resolve()
                project = get_project_config(workspace, quiet=True)

    if project is None:
        click.echo("No gptme.toml found. Use --config to specify path.", err=True)
        raise SystemExit(1)

    files = project.files or []
    if not files:
        click.echo("No prompt files configured in gptme.toml.", err=True)
        raise SystemExit(1)

    seen: set[Path] = set()
    for pattern in files:
        expanded = Path(pattern).expanduser()
        glob_pattern = _workspace_glob_pattern(expanded)
        # Absolute entries were supported before glob expansion was added.
        candidates = (
            [expanded]
            if expanded.is_absolute()
            else _sorted_workspace_matches(workspace, glob_pattern)
        )
        matches = [path for path in candidates if path.is_file()]
        if not matches:
            click.echo(f"# FILE: {pattern} (not found)\n", err=True)
            continue
        for fpath in matches:
            resolved = fpath.resolve()
            if resolved in seen:
                continue
            try:
                relative = fpath.relative_to(workspace)
            except ValueError:
                relative = None
            try:
                normalized_relative = Path(os.path.abspath(fpath)).relative_to(
                    workspace
                )
            except ValueError:
                normalized_relative = None
            try:
                resolved_relative = resolved.relative_to(workspace)
            except ValueError:
                resolved_relative = None
            # Relative globs and in-workspace aliases must not pull in external
            # symlink targets. Explicit external files (absolute, home-expanded,
            # or literal parent-relative entries) remain supported.
            explicit_parent_file = (
                not expanded.is_absolute()
                and not has_magic(glob_pattern)
                and normalized_relative is None
            )
            if (
                resolved_relative is None
                and not expanded.is_absolute()
                and not explicit_parent_file
            ):
                continue
            # Check the raw alias, its lexical normalization (without following
            # symlinks), and the resolved target for workspace-relative exclusions.
            if any(
                fnmatch.fnmatch(fpath.name, pat)
                or fnmatch.fnmatch(resolved.name, pat)
                or any(
                    _relpath_matches_exclude(relpath, pat)
                    for relpath in (relative, normalized_relative, resolved_relative)
                )
                for pat in project.exclude
            ):
                continue
            seen.add(resolved)
            rel = relative.as_posix() if relative is not None else str(fpath)
            try:
                raw = fpath.read_bytes()
            except OSError as e:
                click.echo(f"# FILE: {rel} (not readable: {e.strerror})\n", err=True)
                continue
            print(f"## FILE: {rel}\n")
            try:
                print(raw.decode("utf-8"))
            except UnicodeDecodeError:
                # A prompt file saved in the machine's codec before gptme wrote UTF-8
                print(
                    raw.decode(
                        locale.getpreferredencoding(False) or "utf-8", errors="replace"
                    )
                )
            print("---\n")


@context.command("journal")
@click.option(
    "--days", type=click.IntRange(min=1, max=36500), default=7, help="Days to look back"
)
@click.option(
    "--path",
    type=click.Path(exists=True, file_okay=False),
    help="Journal directory (default: journal/ in the git repository or current directory, then ~/journal, ~/Documents/journal or ~/notes)",
)
def context_journal(days: int, path: str | None):
    """Print journal entries from the last N days."""
    # Discover journal dir: prefer workspace-relative path first
    candidates: list[str | None] = [path]
    repo_root, ok = _git_run(["rev-parse", "--show-toplevel"])
    if ok and repo_root:
        candidates.append(os.path.join(repo_root, "journal"))
    else:
        candidates.append(os.path.abspath("journal"))
    candidates += [
        os.path.expanduser("~/journal"),
        os.path.expanduser("~/Documents/journal"),
        os.path.expanduser("~/notes"),
    ]

    journal_dir: str | None = None
    for loc in candidates:
        if loc and os.path.isdir(loc):
            journal_dir = loc
            break

    if not journal_dir:
        click.echo("No journal directory found. Use --path to specify one.", err=True)
        raise SystemExit(1)

    today = datetime.now(tz=timezone.utc).astimezone().date()
    dates = [(today - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days)]
    entries: list[str] = []
    for date in dates:
        # Support both flat (YYYY-MM-DD-topic.md) and subdirectory (YYYY-MM-DD/topic.md) layouts
        flat_files = glob.glob(os.path.join(journal_dir, f"*{date}*.md"))
        subdir_files = glob.glob(os.path.join(journal_dir, date, "*.md"))
        for file in flat_files + subdir_files:
            with open(file, encoding="utf-8", errors="replace") as f:
                entries.append(f"\n# {date} — {os.path.basename(file)}\n{f.read()}")

    if entries:
        print(f"Journal entries from the last {days} days:\n")
        print("\n".join(entries))
    else:
        print(f"No journal entries found for the last {days} days")


@main.group()
def llm():
    """LLM-related utilities."""


@llm.command("generate")
@click.argument("prompt", required=False)
@click.option(
    "-m",
    "--model",
    help="Model to use (e.g. openai/gpt-4o, anthropic/claude-sonnet-4-6)",
)
@click.option("--stream/--no-stream", default=False, help="Stream the response")
@click.option(
    "--system",
    "system_prompt",
    default="You are a helpful assistant.",
    show_default=True,
    help="System message to prepend.",
)
@click.option(
    "--max-tokens",
    type=int,
    default=None,
    help="Maximum number of tokens to generate.",
)
@click.option(
    "--temperature",
    type=float,
    default=None,
    help="Sampling temperature (0.0=deterministic, higher=more creative). Range: 0.0–2.0.",
)
@click.option(
    "--output-format",
    type=click.Choice(["text", "json"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format: 'text' (default) or 'json' (includes model and usage metadata). Incompatible with --stream.",
)
def llm_generate(
    prompt: str | None,
    model: str | None,
    stream: bool,
    system_prompt: str,
    max_tokens: int | None,
    temperature: float | None,
    output_format: str,
):
    """Generate a response from an LLM without any formatting."""

    # Suppress all logging output to get clean response
    logging.getLogger().setLevel(logging.CRITICAL)

    # Get prompt from stdin if not provided as argument
    if not prompt:
        if sys.stdin.isatty():
            print(
                "Error: No prompt provided. Pipe text to stdin or provide as argument.",
                file=sys.stderr,
            )
            sys.exit(1)
        prompt = sys.stdin.read().strip()

    if not prompt:
        print("Error: Empty prompt provided.", file=sys.stderr)
        sys.exit(1)

    # Validate parameters before initialization (before redirect_stderr
    # so Click can print errors to real stderr, not the captured sink)
    if model is not None and not model.strip():
        raise click.UsageError("Model name cannot be empty.")
    if max_tokens is not None and max_tokens <= 0:
        raise click.UsageError("--max-tokens must be a positive integer.")
    if temperature is not None and not (0.0 <= temperature <= 2.0):
        raise click.UsageError("--temperature must be between 0.0 and 2.0.")
    if output_format == "json" and stream:
        raise click.UsageError("--output-format json is incompatible with --stream.")

    # Capture stderr to suppress console output during initialization
    stderr_capture = io.StringIO()

    from ..util import console  # fmt: skip

    # Disable console output during init, and always restore it: the console
    # is a shared module-level object, so leaving quiet=True would silence all
    # later console output in this process (notably in-process CLI tests).
    prev_quiet = console.quiet
    try:
        with redirect_stderr(stderr_capture):
            from ..credentials import MissingKeyError  # fmt: skip
            from ..init import init  # fmt: skip
            from ..llm import (  # fmt: skip
                _chat_complete,
                _stream,
                get_provider_from_model,
                init_llm,
            )
            from ..llm.llm_gptme import GptmeAuthError  # fmt: skip
            from ..llm.models import get_default_model  # fmt: skip
            from ..message import Message  # fmt: skip

            console.quiet = True

            # Initialize with minimal setup - no tools needed for simple generation
            try:
                init(
                    model, interactive=False, tool_allowlist=[], tool_format="markdown"
                )
            except (ValueError, MissingKeyError, GptmeAuthError) as e:
                raise click.UsageError(str(e)) from e

            # Get model or use default
            if not model:
                default_model = get_default_model()
                if not default_model:
                    raise click.UsageError(
                        "No model specified and no default model available."
                    )
                model = default_model.full

            # Ensure provider is initialized
            try:
                provider = get_provider_from_model(model)
                init_llm(provider)
            except (ValueError, MissingKeyError, GptmeAuthError) as e:
                raise click.UsageError(str(e)) from e
    finally:
        console.quiet = prev_quiet

    # Anthropic requires the first message to be a system message
    messages = [Message("system", system_prompt), Message("user", prompt)]

    try:
        if stream:
            # Stream response directly to stdout
            for chunk in _stream(
                messages, model, None, max_tokens=max_tokens, temperature=temperature
            ):
                print(chunk, end="", flush=True)
            print()  # Final newline
        elif output_format == "json":
            # Return structured JSON with content and metadata
            response, metadata = _chat_complete(
                messages, model, None, max_tokens=max_tokens, temperature=temperature
            )
            result: dict = {
                "content": response,
                "model": (metadata.get("model") if metadata else None) or model,
                "usage": dict(metadata["usage"])
                if metadata and "usage" in metadata
                else None,
            }
            print(json.dumps(result))
        else:
            # Get complete response and print it (plain text)
            response, _ = _chat_complete(
                messages, model, None, max_tokens=max_tokens, temperature=temperature
            )
            print(response)
    except Exception as e:
        from ..llm import mark_llm_reply_origin  # fmt: skip
        from ..llm.credential_errors import (  # fmt: skip
            describe_provider_failure,
            tag_provider,
        )

        mark_llm_reply_origin(e)
        tag_provider(e, model)
        print(
            f"Error generating response: {describe_provider_failure(e)}",
            file=sys.stderr,
        )
        sys.exit(1)


@main.group()
def tools():
    """Tool-related utilities."""


def _load_tool_plugins() -> None:
    """Register plugins the way a chat does, so their tools are found."""
    from ..init import _init_plugins  # fmt: skip

    # A broken plugin must not take the built-in tools down with it, and what a
    # plugin prints while loading must not mix with output that scripts parse.
    try:
        with redirect_stdout(sys.stderr):
            _init_plugins()
    except Exception as exc:
        click.echo(f"Warning: could not load plugins: {exc}", err=True)


def _init_tools_with_plugins(quiet: bool = False) -> None:
    """Initialize tools, including those from plugins.

    *quiet* keeps everything printed or logged meanwhile out of JSON on stdout. Log
    handlers can hold the real stdout, so redirecting alone does not catch them.
    """
    from ..tools import init_tools  # fmt: skip

    if not quiet:
        _load_tool_plugins()
        init_tools()
        return
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        _load_tool_plugins()  # its failure warning goes to stderr
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            init_tools()
    finally:
        logging.disable(previous)


@tools.command("list")
@click.option(
    "--available/--all", default=True, help="Show only available tools or all tools"
)
@click.option("--langtags", is_flag=True, help="Show language tags for code execution")
@click.option("--compact", is_flag=True, help="Compact single-line format")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def tools_list(available: bool, langtags: bool, compact: bool, as_json: bool):
    """List available tools.

    By default shows only available tools (dependencies installed).
    Use --all to include unavailable tools as well.
    """
    from ..tools import get_available_tools  # fmt: skip
    from ..util.tool_format import (  # fmt: skip
        format_langtags,
        format_tools_list,
        tool_to_dict,
    )

    _init_tools_with_plugins(quiet=as_json)

    # get_available_tools() returns all discovered tools (loaded or not)
    tools = get_available_tools()

    if as_json:
        tool_list = sorted(tools, key=lambda t: t.name)
        if available:
            tool_list = [t for t in tool_list if t.is_available]
        print(json.dumps([tool_to_dict(t) for t in tool_list], indent=2))
        return

    if langtags:
        print(format_langtags(tools))
        return

    print(
        format_tools_list(
            tools,
            show_all=not available,
            compact=compact,
            use_color=sys.stdout.isatty(),
        )
    )


@tools.command("setup")
@click.argument("tool", type=click.Choice(["browser"]))
@click.option("--dry-run", is_flag=True, help="Print the commands without running them")
def tools_setup(tool: str, dry_run: bool):
    """Install what a tool needs, then check that it works.

    For the browser: the browser extra, the browser itself, and on Linux the
    system libraries it needs (asks for sudo if they are missing).
    """
    from ..util.install import setup_browser

    if not setup_browser(dry_run=dry_run):
        sys.exit(1)


@tools.command("info")
@click.argument("tool_name")
@click.option("-v", "--verbose", is_flag=True, help="Show full output (not truncated)")
@click.option("--no-examples", is_flag=True, help="Hide examples section")
@click.option("--no-tokens", is_flag=True, help="Hide token estimates")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def tools_info(
    tool_name: str, verbose: bool, no_examples: bool, no_tokens: bool, as_json: bool
):
    """Show detailed information about a tool.

    Displays tool instructions, examples, and token usage estimates.
    Use this to understand how a tool works and how to use it.

    Output is truncated by default. Use -v for full output.
    """
    from ..tools import get_available_tools, get_tool  # fmt: skip
    from ..tools.base import _loaded_tool_names, render_tool_conditionals  # fmt: skip
    from ..util.tool_format import format_tool_info, tool_to_dict  # fmt: skip

    _init_tools_with_plugins(quiet=as_json)

    # Look in both loaded and all available tools
    tool = get_tool(tool_name)
    if not tool:
        available_dict = {t.name: t for t in get_available_tools()}
        if tool_name in available_dict:
            tool = available_dict[tool_name]
        else:
            # Only list tools that are actually available (deps installed)
            available_names = sorted(
                name for name, t in available_dict.items() if t.is_available
            )
            if as_json:
                click.echo(
                    json.dumps(
                        {
                            "tool": tool_name,
                            "error": f"Tool '{tool_name}' not found",
                            "available_tools": available_names,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Tool '{tool_name}' not found. Available tools:")
                for name in available_names:
                    print(f"  - {name}")
            sys.exit(1)

    if as_json:
        d = tool_to_dict(tool)
        # Include full instructions and examples for info output
        d["instructions"] = render_tool_conditionals(
            tool.instructions or "", _loaded_tool_names()
        ).strip()
        examples = tool.get_examples()
        d["examples"] = examples.strip() if examples else ""
        print(json.dumps(d, indent=2))
        return

    print(
        format_tool_info(
            tool,
            include_examples=not no_examples,
            include_tokens=not no_tokens,
            truncate=not verbose,
        )
    )


def _annotations(fn: Callable[..., Any]) -> dict[str, Any]:
    """The annotations of ``fn``, where a name that is not defined does no harm.

    Python 3.14 evaluates annotations on first access, all of them at once: one
    type that is only imported for type checking makes the plain attribute raise.
    """
    if sys.version_info >= (3, 14):
        import annotationlib  # fmt: skip

        return annotationlib.get_annotations(fn, format=annotationlib.Format.FORWARDREF)
    return getattr(fn, "__annotations__", {})


def _parse_call_arg(fn: Callable[..., Any], key: str, value: str) -> Any:
    """Convert a ``key=value`` string to the type ``fn`` declares for ``key``.

    Lists, tuples and dicts are given as JSON. A value stays a string when the
    parameter accepts one, or when its type is unknown.

    Raises:
        ValueError: the value does not fit the declared type.
    """
    from pydantic import TypeAdapter, ValidationError  # fmt: skip
    from pydantic.errors import PydanticUserError  # fmt: skip

    fn = inspect.unwrap(fn)
    try:
        annotation = _annotations(fn).get(key)
        if annotation is None:
            return value
        # One parameter at a time: another annotation may name a type that is
        # only imported for type checking.
        hint = get_type_hints(
            SimpleNamespace(__annotations__={key: annotation}),
            globalns=getattr(fn, "__globals__", {}),
        )[key]
        adapter = TypeAdapter(hint)
    except (AttributeError, NameError, TypeError, PydanticUserError):
        return value

    try:
        return adapter.validate_python(value)
    except ValidationError as e:
        error = e.errors()[0]
    try:
        return adapter.validate_json(value)
    except ValidationError as e:
        # The JSON was read, so its error names what is wrong inside it.
        if e.errors()[0]["type"] != "json_invalid":
            error = e.errors()[0]
    where = "".join(f"[{part!r}]" for part in error["loc"])
    prefix = f"{where}: " if where else ""
    raise ValueError(f"{prefix}{error['msg']}, got: {value}")


@tools.command("call")
@click.argument("tool_name")
@click.argument("function_name")
@click.option(
    "--arg",
    "-a",
    multiple=True,
    help="Arguments to pass to the function. Format: key=value "
    "(lists and dicts as JSON)",
)
def tools_call(tool_name: str, function_name: str, arg: list[str]):
    """Call a tool with the given arguments."""
    from ..tools import get_available_tools, get_tool, init_tools  # fmt: skip

    # Load the requested tool even if it is not part of the default toolchain.
    # Some tools (e.g. computer, rag, subagent) expose callable functions but
    # are not loaded by default, so a bare init_tools() would leave them
    # uncallable. init_tools raises ValueError for two distinct reasons:
    #   (1) tool name is genuinely unknown — safe to fall back to default init
    #       so the not-found branch can enumerate the full tool list.
    #   (2) tool matched get_available_tools() but was inexplicably absent from
    #       loaded_tools after init — internal consistency failure, must not be
    #       swallowed.
    # Pre-flighting against get_available_tools() separates the two cases
    # without needing to parse error message text. Only route to targeted init
    # when the tool is available (has its runtime deps installed); tools that
    # are discovered but unavailable (is_available=False) fall through to the
    # default init so get_toolchain's strict-mode dep check is never hit.
    _load_tool_plugins()
    available_names = {t.name for t in get_available_tools() if t.is_available}
    if tool_name in available_names:
        init_tools(allowlist=[tool_name])
    else:
        init_tools()

    tool = get_tool(tool_name)
    if not tool:
        print(f"Tool '{tool_name}' not found. Available tools:")
        for t in sorted(
            (t for t in get_available_tools() if t.is_available), key=lambda t: t.name
        ):
            print(f"- {t.name}")
        sys.exit(1)

    function = (
        [f for f in tool.functions if f.name == function_name] or None
        if tool.functions
        else None
    )
    if not function:
        if not tool.functions:
            # Most core tools (shell, patch, save, read, …) expose their
            # behaviour through a single ``execute`` entrypoint rather than
            # discrete named functions, so they cannot be reached via
            # ``tools call``. Say so explicitly instead of the misleading
            # "No functions available for this tool."
            if tool.execute is not None:
                print(
                    f"Tool '{tool_name}' has no individually-callable functions; "
                    "it runs through a single execute entrypoint and is not "
                    "callable via 'tools call'."
                )
            else:
                print(f"Tool '{tool_name}' exposes no callable functions.")
            sys.exit(1)
        print(f"Function '{function_name}' not found in tool '{tool_name}'.")
        print("Available functions:")
        for f in tool.functions:
            print(f"- {f.name}")
        sys.exit(1)
    else:
        # Parse arguments into a dictionary, ensuring proper typing
        kwargs = {}
        for arg_str in arg:
            if "=" not in arg_str:
                click.echo(
                    f"Error: Argument must be in key=value format, got: {arg_str}",
                    err=True,
                )
                sys.exit(1)
            key, value = arg_str.split("=", 1)
            try:
                kwargs[key] = _parse_call_arg(function[0].fn, key, value)
            except ValueError as e:
                click.echo(f"Error: Argument '{key}': {e}", err=True)
                sys.exit(1)
        try:
            return_val = function[0].fn(**kwargs)
            # Functions that print their result themselves return nothing.
            if return_val is not None:
                print(return_val)
        except Exception as e:
            # A refused URL or a missing file is the caller's to fix.
            if click.get_current_context().find_root().params.get("verbose"):
                traceback.print_exc()
            click.echo(
                f"Error calling function: {str(e) or type(e).__name__}", err=True
            )
            sys.exit(1)


@main.group()
def prompts():
    """Commands for prompt utilities."""


@prompts.command("expand")
@click.argument("prompt", nargs=-1, required=True)
def prompts_expand(prompt: tuple[str, ...]):
    """Expand a prompt to show what will be sent to the LLM.

    Shows exactly how file paths in prompts are expanded into message content,
    using the same logic as the main gptme tool.
    """

    # Join all prompt arguments
    full_prompt = "\n\n".join(prompt)

    # Use the existing include_paths function to expand the prompt
    from ..message import Message  # fmt: skip
    from ..util.context import include_paths  # fmt: skip

    original_msg = Message("user", full_prompt)
    # This utility is for inspecting path expansion itself, so it must ignore
    # the ambient GPTME_DISABLE_PATH_INCLUDE setting used by automation.
    disabled_path_include = os.environ.pop("GPTME_DISABLE_PATH_INCLUDE", None)
    try:
        expanded_msg = include_paths(original_msg, workspace=Path.cwd())
    finally:
        if disabled_path_include is not None:
            os.environ["GPTME_DISABLE_PATH_INCLUDE"] = disabled_path_include

    # Mixed-text tokens are heuristic (prose, or relative to another expanded
    # path) and must stay silent. Warn only when the entire prompt is a single
    # Click argument that is an explicit path and wasn't found.
    _warn_if_whole_prompt_path_missing(prompt)

    # Print the expanded content exactly as it would be sent to the LLM
    print(expanded_msg.content)


def _warn_if_whole_prompt_path_missing(prompt: tuple[str, ...]) -> None:
    """Warn on stderr when the whole prompt is one missing explicit path.

    Use Click's argument boundary, not whitespace: a quoted path with spaces
    (``"/tmp/missing file.txt"``) is still one path. Multiple arguments stay
    silent — that is mixed text. A single argument that starts with a complete
    path then continues as prose (``"./missing.txt is discussed here"``) is
    also silent.

    Existence follows ``_find_potential_paths`` punctuation stripping so
    ``/tmp/existing.txt.`` does not false-warn after a successful expand.
    """
    if len(prompt) != 1:
        return
    stripped = prompt[0].strip()
    if not stripped:
        return
    if not _looks_like_explicit_file_path(stripped):
        return
    if _is_quoted_mixed_prose(stripped):
        return
    if _is_slash_command_token(stripped):
        return
    # Same trailing-punct strip as gptme.util.context._find_potential_paths.
    normalized = stripped.rstrip("?").rstrip(".").rstrip(",").rstrip("!")
    if Path(stripped).expanduser().exists() or Path(normalized).expanduser().exists():
        return
    click.echo(f"warning: path not found, not expanded: {stripped}", err=True)


def _is_quoted_mixed_prose(prompt: str) -> bool:
    """True when one Click argument starts with a complete path then continues as text.

    Distinguishes ``./missing.txt is discussed here`` (mixed prose, silent)
    from ``/tmp/missing file.txt`` (one spaced filename, warn). A single
    argument is prose when the first token is already a complete file name —
    its *basename* carries an extension — or when there are three or more
    words (a sentence). Testing the basename rather than the whole token keeps
    ``./missing file.txt`` and ``/tmp/v1.2/missing file.txt`` warning, while
    ``/tmp/v1.2/readme is discussed here`` stays silent on its word count.
    """
    parts = prompt.split(None, 2)
    if len(parts) < 2:
        return False
    first = parts[0]
    if not _looks_like_explicit_file_path(first):
        return False
    if "." in Path(first).name:
        return True
    return len(parts) >= 3


def _looks_like_explicit_file_path(path: str) -> bool:
    """True for a whole-prompt token intended as a filesystem path, not prose.

    Absolute (`/`), home (`~/`), cwd-relative (`./`), parent-relative (`../`),
    and Windows drive-absolute (`C:/`, `C:\\`) forms. Bare names like
    `README.md` stay silent — those are heuristic, not explicit paths.
    """
    if path.startswith(("/", "~/", "./", "../")):
        return True
    return len(path) >= 3 and path[0].isalpha() and path[1] == ":" and path[2] in "/\\"


def _is_slash_command_token(word: str) -> bool:
    """True for actual /commands, not single-component filesystem paths.

    ``is_message_command`` treats any first token with exactly one slash as a
    command, so ``/nonexistent`` would skip the missing-path warning.
    Restrict the exemption to registered commands and discovered tool names.
    """
    if not word.startswith("/") or "/" in word[1:] or not word[1:]:
        return False
    name = word[1:]
    try:
        from ..commands.base import get_registered_commands  # fmt: skip
        from ..commands.meta import COMMANDS  # fmt: skip

        if name in COMMANDS or name in get_registered_commands():
            return True
        from ..tools import get_available_tools  # fmt: skip

        return any(t.name == name for t in get_available_tools(include_mcp=False))
    except Exception:
        return False


@main.group()
def models():
    """Model-related utilities."""


def _init_model_plugins() -> None:
    # Click runs group callbacks before leaf --help; initialize only in command
    # bodies so help does not load gptme.init, the LLM stack, or the tools package.
    # Provider plugins registered via the ``gptme.plugins`` entry-point group are
    # only visible once the plugin registry is initialised (``gptme`` does this
    # in ``init()``); without it, listing sees just the legacy ``gptme.providers``
    # group and reports plugin models as unknown.
    previous_logging_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        # Imports and init callbacks can print before the subcommand's JSON
        # guard runs. Keep startup diagnostics off stdout for all formats,
        # including --simple and recommended --format json.
        with redirect_stdout(sys.stderr):
            from ..init import _init_plugins  # fmt: skip

            _init_plugins()
    except Exception as exc:
        # Restore logging first so the failure is visible with --verbose.
        logging.disable(previous_logging_disable)
        logging.getLogger(__name__).debug(
            "Plugin discovery failed for models command: %s", exc
        )
    finally:
        logging.disable(previous_logging_disable)


@models.command("list")
@click.option("--provider", help="Filter by provider (e.g., openai, anthropic, gemini)")
@click.option("--pricing", is_flag=True, help="Show pricing information")
@click.option("--vision", is_flag=True, help="Show only models with vision support")
@click.option(
    "--reasoning", is_flag=True, help="Show only models with reasoning support"
)
@click.option(
    "--simple", is_flag=True, help="Output one model per line as provider/model"
)
@click.option(
    "--include-deprecated",
    is_flag=True,
    help="Include deprecated/sunset models in the listing",
)
@click.option(
    "--available",
    is_flag=True,
    help="Only show models from providers that are set up",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def models_list(
    provider: str | None,
    pricing: bool,
    vision: bool,
    reasoning: bool,
    simple: bool,
    include_deprecated: bool,
    available: bool,
    as_json: bool,
):
    """List available models."""
    _init_model_plugins()

    def validate_provider() -> None:
        if not provider:
            return
        from ..llm.models.listing import get_known_providers  # fmt: skip

        known = sorted(str(p) for p in get_known_providers())
        if provider not in known:
            raise click.BadParameter(
                f"unknown provider '{provider}'. Known providers: {', '.join(known)}",
                param_hint="--provider",
            )

    if as_json:
        # Keep JSON output machine-readable even if provider discovery logs warnings.
        # redirect_stdout/redirect_stderr suppresses print() noise; logging.disable
        # suppresses Rich-formatted log output (httpx retry messages etc.) that escapes
        # through Rich's pre-captured file handle and is not affected by sys.stderr redirect.
        # Disable *all* levels: provider discovery logs at WARNING (e.g. "gptme provider
        # requires authentication"), which logging.disable(INFO) let through and which
        # then prefixed the JSON document, making it unparseable.
        logging.disable(logging.CRITICAL)
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                from ..llm.models.listing import _get_configured_providers  # fmt: skip

                # Config loading in provider discovery can warn; keep it inside the
                # JSON protection so the payload stays parseable.
                validate_provider()
                configured = _get_configured_providers() if available else None
                models = get_model_list(
                    provider_filter=provider,
                    vision_only=vision,
                    reasoning_only=reasoning,
                    include_deprecated=include_deprecated,
                    dynamic_fetch=True,
                )
        finally:
            logging.disable(logging.NOTSET)
        if configured is not None:
            models = [model for model in models if model.provider_key in configured]
        click.echo(json.dumps([model_to_dict(model) for model in models], indent=2))
        return

    validate_provider()
    list_models(
        provider_filter=provider,
        show_pricing=pricing,
        vision_only=vision,
        reasoning_only=reasoning,
        include_deprecated=include_deprecated,
        simple_format=simple,
        dynamic_fetch=True,
        available_only=available,
        json_output=as_json,
    )


@models.command("recommended")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "rst", "markdown", "json"]),
    default="table",
    show_default=True,
    help="Output format (rst renders a grid table for the docs build).",
)
def models_recommended(fmt: str):
    """Show the recommended default model per provider.

    This is what ``gptme -m <provider>`` resolves to when no model is given,
    and what the docs advertise (docs/evals.rst renders this at build time).
    """
    _init_model_plugins()
    from ..llm.models import format_recommended_models  # fmt: skip
    from ..llm.models.recommended import RecommendedFormat  # fmt: skip

    click.echo(format_recommended_models(cast(RecommendedFormat, fmt)))


@models.command("info")
@click.argument("model_name")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def models_info(model_name: str, as_json: bool):
    """Show detailed information about a specific model."""
    _init_model_plugins()
    from ..llm.models import get_model  # fmt: skip

    # Model resolution can log fallback warnings. Keep JSON stdout machine-readable
    # even when an earlier command configured Rich logging to use the shared stdout
    # console; the explicit unknown-provider warning below still goes to stderr.
    previous_logging_disable = logging.root.manager.disable
    if as_json:
        logging.disable(logging.CRITICAL)
    try:
        model = get_model(model_name)
    except Exception as e:
        print(f"Error getting model info: {e}")
        sys.exit(1)
    finally:
        if as_json:
            logging.disable(previous_logging_disable)

    # Warn (on stderr, so it never corrupts stdout/JSON) when the provider
    # prefix isn't recognized — get_model() returns generic fallback metadata
    # for unknown providers, so a typo like 'anthropc/...' silently shows fake
    # values. Mirror the provider check that `models test` performs. Only
    # applies to fully-qualified 'provider/model' names; bare names and known
    # custom providers (e.g. lmstudio/...) don't trigger the warning.
    # Also tracks whether the provider is truly unrecognized (vs. a valid custom/
    # plugin provider that internally uses provider="unknown" for routing).
    unrecognized_provider = False
    if "/" in model_name:
        from ..llm import get_provider_from_model  # fmt: skip

        try:
            get_provider_from_model(model_name)
        except ValueError:
            unrecognized_provider = True
            click.echo(
                f"⚠️  Unrecognized provider in '{model_name}' — the model "
                "information cannot be shown. Run 'gptme-util models list "
                "--available' to see known models.",
                err=True,
            )

    # Exit 1 when the model resolved to pure fallback with no known provider.
    # Prevents callers from silently scripting on fabricated context/capability values.
    # Note: anthropic/unknown-model has provider="anthropic" (closest-match), so new
    # models not yet in the registry still return 0; only fully-unknown models exit 1.
    # Note: custom/plugin providers resolve to provider="unknown" internally for
    # routing, but ARE valid — only exit 1 when the prefix itself is unrecognized.
    # Bare names can also be valid custom providers (with a default_model), so
    # check is_custom_provider before rejecting a bare-name fallback resolution.
    from ..llm import is_custom_provider  # fmt: skip

    bare_name = "/" not in model_name
    if (
        model.provider == "unknown"
        and (unrecognized_provider or bare_name)
        and not (bare_name and is_custom_provider(model_name))
    ):
        if bare_name:
            click.echo(
                f"Unknown model: {model_name!r}. "
                "Run 'gptme-util models list' to see known models.",
                err=True,
            )
        sys.exit(1)

    if as_json:
        print(json.dumps(model_to_dict(model), indent=2))
        return

    print(f"Model: {model.full}")
    print(f"Provider: {model.provider}")
    print(f"Context window: {model.context:,} tokens")
    if model.max_output:
        print(f"Max output: {model.max_output:,} tokens")

    print(f"Streaming: {'Yes' if model.supports_streaming else 'No'}")
    print(f"Vision: {'Yes' if model.supports_vision else 'No'}")
    print(f"Reasoning: {'Yes' if model.supports_reasoning else 'No'}")

    if model.price_input or model.price_output:
        print(
            f"Pricing: ${model.price_input:.2f} input / ${model.price_output:.2f} output per 1M tokens"
        )

    if model.knowledge_cutoff:
        print(f"Knowledge cutoff: {model.knowledge_cutoff.strftime('%Y-%m-%d')}")

    if model.deprecated:
        print("Status: DEPRECATED")


@models.command("test")
@click.argument("model_name", required=False)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def models_test(model_name: str | None, as_json: bool):
    """Test connectivity to a model by making a minimal API call.

    Verifies that the API key is configured, the model is reachable, and
    returns a response. Useful for troubleshooting provider setup and verifying
    model availability.

    Examples:
        gptme-util models test                    # test default model from config
        gptme-util models test anthropic          # test provider default
        gptme-util models test anthropic/claude-opus-4-7  # specific model
        gptme-util models test --json anthropic   # machine-readable output
    """
    _init_model_plugins()
    from ..config import resolve_model_source
    from ..credentials import STORED_CREDENTIALS_SOURCE, get_stored_api_key
    from ..llm import (
        PROVIDER_API_KEYS,
        get_provider_from_model,
        init_llm,
        list_available_providers,
    )
    from ..llm import (
        PROVIDER_DEFAULT_MODELS as _PROVIDER_DEFAULT_MODELS,
    )
    from ..llm.models.recommended import RECOMMENDED_MODELS
    from ..llm.provider_plugins import get_provider_plugin
    from ..message import Message

    # Resolve model name
    if model_name is None:
        # The model a chat would use, or else one of the provider that has a key.
        config = get_config()
        if configured := resolve_model_source(config):
            model_name = configured[0]
        else:
            available = list_available_providers(config)
            found = str(available[0][0]) if available else "anthropic"
            model_name = _PROVIDER_DEFAULT_MODELS.get(found, found)
            # The sign-in providers have only a recommended model.
            if model_name == found and found in RECOMMENDED_MODELS:
                model_name = f"{found}/{RECOMMENDED_MODELS[found]}"
        if not as_json:
            click.echo(f"No model specified, using: {model_name}")

    # Resolve bare provider name to a default model
    if "/" not in model_name and model_name in PROVIDER_API_KEYS:
        provider = model_name
        if provider not in _PROVIDER_DEFAULT_MODELS:
            err = f"No default model for '{provider}': specify a full model name (e.g. azure/my-deployment)"
            if as_json:
                click.echo(
                    json.dumps(
                        {"model": model_name, "success": False, "error": err}, indent=2
                    )
                )
            else:
                click.echo(f"❌ {err}")
            sys.exit(1)
        model_name = _PROVIDER_DEFAULT_MODELS[provider]
        if not as_json:
            click.echo(f"Using default model for {provider}: {model_name}")
    elif "/" not in model_name:
        custom = {p.name: p for p in get_config().user.providers}.get(model_name)
        if custom and custom.default_model:
            model_name = f"{custom.name}/{custom.default_model}"
            if not as_json:
                click.echo(f"Using default model for {custom.name}: {model_name}")
        elif (plugin := get_provider_plugin(model_name)) and plugin.models:
            # A plugin names no default, so its first model stands for it.
            model_name = plugin.models[0].model
            if not as_json:
                click.echo(f"Using the first model of {plugin.name}: {model_name}")

    result: dict = {"model": model_name, "success": False}

    # Check if API key is configured
    try:
        provider = get_provider_from_model(model_name)
    except Exception as e:
        result["error"] = f"Unknown model or provider: {e}"
        if as_json:
            click.echo(json.dumps(result, indent=2))
        else:
            click.echo(f"❌ {result['error']}")
            click.echo()
            click.echo("Try: gptme-util models list --available")
        sys.exit(1)

    result["provider"] = str(provider)

    # Check API key availability
    env_var = PROVIDER_API_KEYS.get(str(provider))
    if env_var:
        # As init_llm() finds it: in the environment or config, or saved.
        if get_config().get_env(env_var):
            result["api_key_env"] = env_var
            key_source = f"${env_var}"
        elif get_stored_api_key(str(provider)):
            key_source = STORED_CREDENTIALS_SOURCE
        else:
            result["error"] = f"API key not configured: ${env_var} is not set"
            if as_json:
                click.echo(json.dumps(result, indent=2))
            else:
                click.echo(f"❌ {result['error']}")
                click.echo()
                click.echo(f"Set it with: {set_env_hint(env_var, 'your-api-key')}")
                click.echo("Or add to ~/.config/gptme/config.toml under [env]")
            sys.exit(1)

    if not as_json:
        click.echo(f"🔌 Testing model: {model_name}")
        if env_var:
            click.echo(f"   API key: {key_source} ✓")
        click.echo("   Sending test message...")

    # Make a minimal API call
    # Imported out here: init_llm raises too, and the handler needs it.
    from ..llm.credential_errors import without_sent_key  # fmt: skip

    try:
        init_llm(provider)
        from ..llm import _chat_complete  # fmt: skip
        from ..llm.retry_policy import limit_attempts  # fmt: skip
        from ..llm.sent_keys import capture_sent_keys  # fmt: skip

        start = time.monotonic()
        # A chat waits out an outage for minutes. A test has to say what's wrong.
        with limit_attempts(2), capture_sent_keys():
            response, metadata = _chat_complete(
                [
                    Message("system", "You are a test assistant."),
                    Message("user", "Reply with exactly: OK"),
                ],
                model_name,
                tools=None,
                # Thinking counts as output: a tight limit can use it all up
                # before the answer, and a working model looks broken.
                max_tokens=2048,
            )
        elapsed = time.monotonic() - start

        result["success"] = True
        result["response"] = response.strip()
        result["latency_ms"] = round(elapsed * 1000)
        if metadata:
            result["metadata"] = {k: v for k, v in metadata.items() if v is not None}

        if as_json:
            click.echo(json.dumps(result, indent=2))
        else:
            click.echo(f"   ✅ Response: {response.strip()!r} ({elapsed:.1f}s)")
            click.echo()
            click.echo(f"✅ Model {model_name!r} is working correctly")

    except Exception as e:
        # Some servers repeat the key they refused
        result["error"] = without_sent_key(str(e), str(provider), e)
        if as_json:
            click.echo(json.dumps(result, indent=2))
        else:
            click.echo(f"   ❌ Request failed: {result['error']}")
            from ..llm.llm_openai import NotAChatReplyError  # fmt: skip

            if isinstance(e, NotAChatReplyError):
                # It says what is wrong: the generic list would point elsewhere.
                sys.exit(1)
            click.echo()
            click.echo("Common causes:")
            click.echo("  • Invalid or expired API key")
            click.echo("  • Model name not recognized by provider")
            click.echo("  • Rate limit exceeded")
            click.echo("  • Network connectivity issue")
        sys.exit(1)


@main.group("profile")
def profile_group():
    """Commands for managing agent profiles.

    Profiles define system prompts, tool access, and behavior rules.
    Tool restrictions are hard-enforced in subagent and CLI mode.

    Example:
        gptme-util profile list          # List all profiles
        gptme-util profile show explorer  # Show profile details
    """


@profile_group.command("list")
def profile_list():
    """List available agent profiles."""
    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    from ..profiles import list_profiles as list_available_profiles

    console = Console()
    profiles = list_available_profiles()

    table = Table(title="Available Agent Profiles")
    table.add_column("Name", style="cyan")
    table.add_column("Description", style="green")
    table.add_column("Tools", style="yellow")
    table.add_column("Behavior", style="magenta")

    for name, prof in sorted(profiles.items()):
        tools_str = ", ".join(prof.tools) if prof.tools is not None else "all"
        behavior_flags = []
        if prof.behavior.read_only:
            behavior_flags.append("read-only")
        if prof.behavior.no_network:
            behavior_flags.append("no-network")
        if prof.behavior.confirm_writes:
            behavior_flags.append("confirm-writes")
        behavior_str = ", ".join(behavior_flags) if behavior_flags else "default"

        table.add_row(
            escape(name), escape(prof.description), escape(tools_str), behavior_str
        )

    console.print(table)


@profile_group.command("show")
@click.argument("name")
def profile_show(name: str):
    """Show details for a specific profile."""
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel

    from ..profiles import get_profile

    console = Console()
    prof = get_profile(name)

    if not prof:
        console.print(f"[red]Unknown profile: {escape(name)}[/red]")
        console.print("Use 'gptme-util profile list' to see available profiles.")
        sys.exit(1)

    tools_str = ", ".join(prof.tools) if prof.tools is not None else "all tools"

    behavior_flags = []
    if prof.behavior.read_only:
        behavior_flags.append("read-only")
    if prof.behavior.no_network:
        behavior_flags.append("no-network")
    if prof.behavior.confirm_writes:
        behavior_flags.append("confirm-writes")
    behavior_str = ", ".join(behavior_flags) if behavior_flags else "none (default)"

    content = f"""[cyan]Name:[/cyan] {escape(prof.name)}
[cyan]Description:[/cyan] {escape(prof.description)}
[cyan]Tools:[/cyan] {escape(tools_str)}
[cyan]Behavior:[/cyan] {behavior_str}
"""

    if prof.system_prompt:
        content += f"\n[cyan]System Prompt:[/cyan]\n{escape(prof.system_prompt)}"

    console.print(Panel(content, title=f"Profile: {escape(name)}"))

    console.print(
        "\n[dim]Note: Tool restrictions are hard-enforced in subagent and CLI mode. "
        "read_only also drops write-capable tools (save, patch, append, shell, "
        "ipython, computer); no_network remains soft/prompting-based.[/dim]"
    )


@profile_group.command("validate")
def profile_validate():
    """Validate all profiles against available tools.

    Checks that tool names specified in profiles match actual loaded tools.
    """
    from rich.console import Console
    from rich.markup import escape

    from ..profiles import list_profiles as list_available_profiles
    from ..tools import get_available_tools

    console = Console()
    profiles = list_available_profiles()
    available = {t.name for t in get_available_tools()}

    has_errors = False
    for name, prof in sorted(profiles.items()):
        unknown = prof.validate_tools(available)
        if unknown:
            has_errors = True
            console.print(
                f"[red]Profile '{escape(name)}': unknown tools: {escape(', '.join(unknown))}[/red]"
            )
        else:
            tools_desc = (
                f"{len(prof.tools)} tools" if prof.tools is not None else "all tools"
            )
            console.print(f"[green]Profile '{escape(name)}': OK ({tools_desc})[/green]")

    if has_errors:
        console.print(
            f"\n[dim]Available tools: {escape(', '.join(sorted(available)))}[/dim]"
        )
        sys.exit(1)
    else:
        console.print("\n[green]All profiles valid.[/green]")


if __name__ == "__main__":
    main()
