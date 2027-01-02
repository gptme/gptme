import atexit
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from datetime import datetime

from rich.console import Console
from rich.logging import RichHandler

from .cli.setup import ask_for_api_key
from .commands import init_commands
from .config import ChatConfig, Config, get_config, resolve_model_source
from .hooks import init_hooks
from .lessons.skill_commands import register_skill_commands
from .llm import (
    guess_provider_from_config,
    init_llm,
    is_custom_provider,
    is_plugin_provider,
)
from .llm.llm_gptme import GptmeAuthError
from .llm.models import (
    MODEL_ALIASES,
    PROVIDERS,
    CustomProvider,
    ModelMeta,
    Provider,
    get_model,
    get_recommended_model,
    log_warn_once,
    set_default_model,
)
from .message import is_output_json
from .tools import ToolFormat, init_tools, set_tool_format
from .util import console
from .util.env_file import load_user_dotenv
from .util.stdio import allow_unencodable_stdout
from .util.terminal import set_env_hint

logger = logging.getLogger(__name__)
_init_done = False


def init(
    model: str | None,
    interactive: bool,
    tool_allowlist: list[str] | None,
    tool_format: ToolFormat,
    no_confirm: bool = False,
    server: bool = False,
    require_llm: bool = True,
):
    """Initialize gptme.

    Args:
        model: Model to use, or None for auto-detection
        interactive: Whether running in interactive mode
        tool_allowlist: List of tools to enable, or None for all
        tool_format: Format for tool output
        no_confirm: Whether to skip tool confirmations
        server: Whether running in server mode (API/WebUI)
        require_llm: If True (default), raise when LLM initialization fails.
            If False, log a warning and continue without a default model —
            callers (e.g. the server) can still accept per-request models.
    """
    global _init_done
    # Remember whether this session asks the user before running tools, so
    # subagents it spawns can fail closed instead of auto-confirming (#6729).
    # init() is the shared entry for the CLI chat() and the TUI, which calls
    # init() and step() directly. Recorded on re-entry too, before the
    # _init_done guard returns.
    from .hooks.confirm import record_chat_confirmation_mode

    record_chat_confirmation_mode(
        interactive=interactive, no_confirm=no_confirm, server=server
    )
    if _init_done:
        # Expected: every in-process subagent chat re-enters here.
        logger.debug("init() called twice, only updating the tool format")
        # Always update tool_format even on re-entry, as it may differ
        # between conversations in the same process (e.g. test suite, nested
        # subagent chats). Context-local: a subagent thread's format must not
        # change the parent session's tool-call parsing.
        set_tool_format(tool_format)
        return

    load_user_dotenv()
    # Before plugins, model and tools: each reads trust-gated project settings.
    project_trusted = _check_project_trust(interactive, server)
    _init_plugins()
    try:
        init_model(model, interactive)
    except (ValueError, KeyError) as e:
        if require_llm:
            raise
        # Server/degraded mode: keep starting up so the app is reachable
        # and the user can configure a provider via env/config/UI.
        first_line = str(e).split("\n", 1)[0]
        logger.warning(
            "Continuing without a default model (%s). "
            "Clients must supply a model per-request, or set an API key and restart.",
            first_line,
        )
    init_tools(tool_allowlist, interactive=interactive)
    _register_core_compaction_hook()
    init_hooks(interactive=interactive, no_confirm=no_confirm, server=server)

    config = get_config()
    workspace = config.chat.workspace if config.chat is not None else None
    if workspace is None and config.project is not None:
        workspace = config.project._workspace

    # User-global hooks are always trusted; project hooks need a TOFU check.
    user_hooks = list(config.user.hooks.scripts)
    project_hooks = list(config.project.hooks.scripts) if config.project else []

    if not project_trusted:
        project_hooks = []  # denied — skip project-level shell hooks

    if user_hooks or project_hooks:
        from .hooks.script import register_script_hooks

        register_script_hooks(user_hooks, workspace or Path.cwd(), project_hooks)

    init_commands()
    # Expose skills as /skill:<name> commands (after both tools and built-in
    # commands so bare aliases see the full registry). Never raises.
    register_skill_commands()

    set_tool_format(tool_format, process_default=True)
    # Mark initialization done at the end so callers can retry init()
    # after a failure earlier in this function.
    _init_done = True


def _check_project_trust(interactive: bool, server: bool = False) -> bool:
    """Approve (or deny) the project config before anything consumes it.

    One approval covers shell commands, MCP servers, plugin paths, ``[env]``,
    RAG enablement and the repository's pre-commit config. On approval the
    withheld surfaces are restored to the active config; on denial they stay
    withheld (see ``withhold_untrusted``).
    """
    from .config.trust import approve_project_config

    return approve_project_config(interactive, server=server)


def _register_core_compaction_hook() -> None:
    """Register the autocompact TURN_POST hook unconditionally.

    Compaction is core behavior (not opt-in) as of Phase 1 of #3812.
    The hook is registered here rather than relying on the autocompact *tool*
    being explicitly loaded, so it fires regardless of the tool allowlist.
    It uses the tool-qualified registry name so either registration replaces the
    other instead of running the expensive decision twice.
    """
    from .hooks import HookType, register_hook  # fmt: skip
    from .tools.autocompact.hook import autocompact_hook  # fmt: skip

    register_hook(
        "autocompact.autocompact",
        HookType.TURN_POST,
        autocompact_hook,
        priority=100,
    )


def _init_plugins():
    """Discover and initialize all plugins (folder-based + entry-point)."""
    from .config._plugins_migration import warn_plugins_kept_out
    from .plugins import discover_all_plugins
    from .tools import (
        _get_available_tools_cache,
        _set_available_tools_cache,
        get_available_tools,
    )

    config = get_config()
    warn_plugins_kept_out(config)
    folder_paths, enabled = config.get_plugin_config()
    discover_all_plugins(folder_paths=folder_paths or None, enabled_plugins=enabled)
    # Refresh a pre-discovery snapshot without reconnecting MCP servers. Their
    # specs retain the existing clients and dynamically loaded server tools.
    cached = _get_available_tools_cache()
    if cached is not None:
        _set_available_tools_cache(
            [*get_available_tools(include_mcp=False), *(t for t in cached if t.is_mcp)]
        )


class NoProviderError(ValueError):
    """No model was requested and no provider is set up to pick one from."""


def _can_read_answers() -> bool:
    """Whether a question asked here can read what the user types.

    After reading a piped prompt, the CLI replaces ``sys.stdin`` with
    ``sys.stdout``: a terminal, but one that can only be written to.
    """
    stdin = sys.stdin
    return stdin is not None and stdin.isatty() and stdin.readable()


def init_model(
    model: str | None = None,
    interactive: bool = False,
):
    config = get_config()
    # Without a readable terminal nobody can answer the setup or sign-in question.
    interactive = interactive and _can_read_answers()

    # Save original input for provenance tracking before precedence resolution.
    _requested_model = model

    # get from config, via the same layered resolver setup_config_from_cli uses
    # so the two precedence chains cannot drift apart (see #3814).
    if not model:
        resolution = resolve_model_source(
            config, chat_model=config.chat.model if config.chat else None
        )
        if resolution is not None:
            model = resolution[0]
            # Record where it came from; _record_selection_trace prefers this
            # over re-deriving the source from the config layers.
            config._model_source = (resolution[1], resolution[0])

    detected = not model
    if not model:  # pragma: no cover
        # auto-detect depending on if OPENAI_API_KEY or ANTHROPIC_API_KEY is set
        model = guess_provider_from_config()
        # Non-interactive runs raise NoProviderError below, which says more.
        if not model and interactive and not is_output_json():
            console.print(
                "[yellow]No provider configured, no provider available.[/yellow]"
            )

    # ask user for API key
    if not model and interactive:
        try:
            model, _ = ask_for_api_key()
        except EOFError:
            # Ctrl-D leaves setup: report it like any start without a provider.
            console.print()

    # fail with actionable guidance
    if not model:
        raise NoProviderError(
            "No provider configured, couldn't auto-detect model.\n\n"
            "Sign in with a subscription you already pay for:\n"
            "  gptme-auth openai-subscription    # ChatGPT Plus/Pro\n"
            "  gptme-auth grok-subscription      # SuperGrok (reuses grok CLI login)\n\n"
            "Or set an API key:\n"
            f"  {set_env_hint('ANTHROPIC_API_KEY', 'sk-ant-...')}\n"
            f"  {set_env_hint('OPENAI_API_KEY', 'sk-...')}\n"
            f"  {set_env_hint('OPENROUTER_API_KEY', 'sk-or-...')}\n\n"
            "Or run interactively: gptme\n"
            "Or run the setup wizard: gptme-onboard\n\n"
            "Full guide: https://gptme.org/docs/getting-started.html"
        )

    # Holds a pre-resolved ModelMeta when the resolution step already fetched it,
    # so the final get_model(model_full) call below can be skipped.
    _resolved_meta: ModelMeta | None = None

    # Check if model has provider/model format
    if "/" in model:
        provider_part = model.split("/")[0]
        # Check if it's a built-in provider or custom provider
        if provider_part in PROVIDERS:
            provider, model_name = cast(tuple[Provider, str], model.split("/", 1))
        elif is_custom_provider(provider_part) or is_plugin_provider(provider_part):
            # Custom or plugin provider - use full model string, provider is extracted
            provider = CustomProvider(provider_part)
            model_name = "/".join(model.split("/")[1:])  # Rest after provider
        else:
            # Unrecognized provider prefix. Delegate to get_model(), which can
            # still resolve provider-less model names (e.g. OpenRouter's
            # "meta-llama/llama-3.1-405b-instruct") via dynamic lookup.
            # Previously this mistook the whole "a/b" string for a provider name
            # and crashed in get_recommended_model() with a misleading message.
            resolved = get_model(model)
            if resolved.provider == "unknown":
                raise ValueError(
                    f"Unknown model {model!r}. Use 'provider/model' with a known "
                    f"provider (e.g. 'openrouter/{model}'), or configure a custom "
                    f"provider. Run 'gptme-util models list' to see available models."
                )
            provider = resolved.provider
            model_name = resolved.model
            _resolved_meta = resolved  # reuse below; avoids a redundant second lookup
    else:
        # No slash - check if it's a custom provider with default model
        if is_custom_provider(model):
            # Get the ModelMeta which will resolve the default model
            model_meta = get_model(model)
            provider = CustomProvider(model)
            model_name = "/".join(
                model_meta.model.split("/")[1:]
            )  # Strip provider prefix
        elif model in PROVIDERS:
            # Bare builtin provider name (e.g. "anthropic"): use its
            # recommended model below via get_recommended_model().
            provider, model_name = cast(tuple[Provider, str], (model, None))
        else:
            # Not a provider at all - treat as a bare model name and resolve it
            # via get_model() (e.g. "gpt-4o" -> openai/gpt-4o). Previously this
            # blindly cast the model name to a provider, then crashed in
            # get_recommended_model() with the misleading "Provider 'X' requires
            # specifying a model" message. Mirrors the slash-path handling above.
            resolved = get_model(model)
            if resolved.provider == "unknown":
                raise ValueError(
                    f"Unknown model {model!r}. Use 'provider/model' with a known "
                    f"provider (e.g. 'openai/{model}'), or configure a custom "
                    f"provider. Run 'gptme-util models list' to see available models."
                )
            provider = resolved.provider
            model_name = resolved.model
            _resolved_meta = resolved  # reuse below; avoids a redundant second lookup

    # set up API_KEY and API_BASE, needs to be done before loading history to avoid saving API_KEY
    if model_name is None:
        model_name = get_recommended_model(provider)
    model_full = f"{provider}/{model_name}"
    if not is_output_json():
        # Show the resolved alias if the model name is a known short alias
        # (e.g. claude-haiku-4-5 → claude-haiku-4-5-20251001).
        resolved_alias = MODEL_ALIASES.get(str(provider), {}).get(model_name)
        if resolved_alias:
            console.log(
                f"Using model: [green]{model_full}[/green] (→ [dim]{resolved_alias}[/dim])"
            )
        else:
            console.log(f"Using model: [green]{model_full}[/green]")
    try:
        init_llm(provider)
    except GptmeAuthError:
        if not _maybe_authenticate_gptme_interactively(provider, interactive, config):
            raise
        init_llm(provider)

    model_meta = _resolved_meta or get_model(model_full)

    # Preserve the transport-qualified resolved model before any metadata-only
    # alias expansion. Routed providers can encode the real backend in ModelMeta.
    if str(provider) == "gptme" and "/" in model_meta.model:
        resolved_model = f"gptme/{model_meta.model}"
    else:
        resolved_model = model_full

    # Apply GPTME_CONTEXT_LENGTH override (useful for local models with non-standard context)
    context_length_str = os.environ.get("GPTME_CONTEXT_LENGTH")
    if context_length_str:
        try:
            context_length = int(context_length_str)
        except ValueError:
            context_length = 0
        if context_length <= 0:
            logger.warning(
                f"Invalid GPTME_CONTEXT_LENGTH value: {context_length_str!r}, ignoring"
            )
        else:
            model_meta = replace(model_meta, context=context_length)
            logger.info(f"Context length overridden to {context_length} tokens")

    # Record model selection provenance trace (Phase 0).
    _record_selection_trace(
        config, _requested_model, model_full, resolved_model, provider, model_meta
    )

    set_default_model(model_meta)
    if detected:
        _save_detected_model(config, model_full)


def _save_detected_model(config: Config, model: str) -> None:
    """Keep a conversation on the model that was auto-detected for it.

    Without this, a resume detects again: adding an API key for another provider
    would send the existing conversation there (gptme/gptme#5182).
    """
    chat = config.chat
    if chat is None or chat._logdir is None:
        return
    chat.model = model
    try:
        # Not chat.save(): the live config holds this run's modes, which
        # setup_config_from_cli keeps out of a resumed conversation's file.
        saved = ChatConfig.from_logdir(chat._logdir)
        saved.model = model
        saved.save()
    except (OSError, ValueError) as e:
        logger.warning("Could not save the model with the conversation: %s", e)


def _record_selection_trace(
    config: Config,
    requested_model: str | None,
    model_full: str,
    resolved_model: str,
    provider: Provider,
    model_meta: ModelMeta,
) -> None:
    """Create and store a ModelSelectionTrace for this session."""
    from .model_attestation import create_selection_trace, set_selection_trace

    # The model is resolved before it reaches here (by setup_config_from_cli, or
    # by init_model itself), so prefer that runtime-only source whenever it still
    # describes the value in play — including when no model was requested
    # explicitly, in which case it describes what init_model resolved.
    tracked_source = config._model_source
    tracked_value = tracked_source[1] if tracked_source is not None else None
    if tracked_source is not None and tracked_value in (
        requested_model,
        model_full,
    ):
        source_kind, source_value = tracked_source
    elif requested_model is not None:
        source_kind = "cli"
        source_value = requested_model
    else:
        # Nothing tracked (a caller that set the model without resolving it):
        # fall back to the same layered order rather than a third copy of it.
        resolution = resolve_model_source(
            config, chat_model=config.chat.model if config.chat else None
        )
        if resolution is not None:
            source_value, source_kind = resolution
        else:
            source_kind = "cli"
            source_value = model_full

    transport_provider = str(provider)
    backend_provider = _backend_provider(transport_provider, resolved_model)
    alias_name = model_full.split("/", 1)[1]
    # Mirror get_model()'s metadata lookup normalization. The reasoning suffix
    # remains part of the selected wire model, but it is not part of the alias key.
    if transport_provider == "openai-subscription" and ":" in alias_name:
        alias_name = alias_name.rsplit(":", 1)[0]
    alias_model = MODEL_ALIASES.get(transport_provider, {}).get(alias_name)
    alias_target = (
        f"{transport_provider}/{alias_model}" if alias_model is not None else None
    )
    resolved_model = alias_target or resolved_model
    resolution_notes = []
    if alias_target is not None:
        resolution_notes.append("resolved model alias for metadata lookup")
    if resolved_model != model_full and alias_target is None:
        resolution_notes.append("resolved backend model from provider catalog")

    # Phase 1: Look up registry record for the resolved model
    registry_record: str | None = None
    attestation_level: str = "selection_only"
    catalog_observed_at: datetime | None = None
    try:
        from model_capability_registry import (
            lookup_model,
        )
    except ModuleNotFoundError as e:
        # ModuleNotFoundError covers two very different cases and only one is
        # benign. `e.name` separates them: our own module missing means the
        # optional package simply is not installed (the normal case, since it is
        # not a dependency) and attestation degrades to "selection_only" by
        # design. Any other name means the package is installed but imports
        # something that is not — a broken install, which must stay visible.
        # An absent `name` is treated as broken too: fail loud, not silent.
        if e.name == "model_capability_registry":
            logger.debug("model_capability_registry not installed, skipping lookup")
        else:
            log_warn_once(f"model_capability_registry import failed: {e}")
    except ImportError as e:
        # Installed, but does not export lookup_model — a version mismatch.
        # A missing *name* raises plain ImportError, not ModuleNotFoundError.
        log_warn_once(f"model_capability_registry import failed: {e}")
    except Exception as e:
        # Installed, but its import raises: the registry is optional, so warn
        # and degrade instead of failing startup.
        log_warn_once(f"model_capability_registry import failed: {e}")
    else:
        try:
            ref = lookup_model(model_meta.model)
            if ref is not None:
                registry_record = ref.record_id
                catalog_observed_at = ref.observed_at
                if ref.verification_status == "verified":
                    attestation_level = "provider_claim"
        except Exception as e:
            # The registry is installed but the lookup failed. Dedupe on the
            # error alone, not the model: the same fault across many models is
            # one problem and should be said once, while a genuinely different
            # fault later still gets reported. The model goes on the debug line
            # so the detail is not lost.
            log_warn_once(f"registry lookup failed: {e}")
            logger.debug("registry lookup failed for %s: %s", model_meta.model, e)

    trace = create_selection_trace(
        requested_model=source_value,
        resolved_model=resolved_model,
        source_kind=source_kind,
        source_value=source_value,
        transport_provider=transport_provider,
        backend_provider=backend_provider,
        alias_target=alias_target,
        resolution_notes=resolution_notes,
        registry_record=registry_record,
    )
    # Patch attestation level and catalog_observed_at on the identity claim if available
    if trace.identity is not None:
        trace.identity.attestation_level = attestation_level  # type: ignore[assignment]
        if catalog_observed_at is not None:
            trace.identity.catalog_observed_at = catalog_observed_at

    set_selection_trace(trace)


def _backend_provider(transport_provider: str, resolved_model: str) -> str:
    """Return the provider serving the model weights when it is knowable."""
    parts = resolved_model.split("/")
    if transport_provider == "gptme" and len(parts) >= 3:
        if parts[1] == "openrouter" and len(parts) >= 4:
            return parts[2]
        return parts[1]
    if transport_provider == "openrouter" and len(parts) >= 3:
        return parts[1]
    return transport_provider


def _maybe_authenticate_gptme_interactively(
    provider: Provider,
    interactive: bool,
    config: Config,
) -> bool:
    """Offer inline gptme.ai device-flow auth and return True if it completed."""
    if provider != "gptme":
        return False

    from .llm.llm_gptme import (
        DEFAULT_SERVICE_URL,
        device_flow_authenticate,
        is_supabase_service_url,
        sign_in_expired,
    )

    # Managed login cannot supply credentials for a custom chat or model endpoint.
    for key in ("GPTME_CLOUD_BASE_URL", "GPTME_CLOUD_MODELS_URL"):
        url = config.get_env(key)
        if url and not is_supabase_service_url(url):
            raise GptmeAuthError(
                f"{key} selects a custom endpoint. Set GPTME_CLOUD_API_KEY "
                "with a key for that endpoint instead of signing in to gptme.ai."
            ) from None

    if not interactive or is_output_json():
        return False

    problem = (
        "Your gptme.ai sign-in has expired."
        if sign_in_expired()
        else "No gptme.ai login found."
    )
    response = console.input(
        f"[yellow]{problem}[/yellow] Start device-flow login now? [Y/n] "
    ).strip()
    if response and response.lower() not in {"y", "yes"}:
        return False

    # The device flow always authenticates against the default gptme.ai
    # service, and get_api_key() reads the default token path. Keying the
    # token by GPTME_CLOUD_BASE_URL saved it where the retried init never
    # looks. Matches `gptme setup`.
    device_flow_authenticate(server_url=DEFAULT_SERVICE_URL)
    return True


class ReplyAwareRichHandler(RichHandler):
    """RichHandler that never starts a record in the middle of a streamed reply line."""

    def emit(self, record: logging.LogRecord) -> None:
        from .util.terminal import end_reply_line

        end_reply_line(self.console.file)
        super().emit(record)


class CompactRichHandler(ReplyAwareRichHandler):
    """RichHandler variant for user-facing CLIs.

    Hides the level label for INFO and below (WARNING/ERROR still shown)
    and dims informational messages, keeping only warnings+ prominent.
    """

    def render(self, *, record, traceback, message_renderable):
        from rich.text import Text

        # Per-record toggle is safe: logging serializes emit() per handler.
        self._log_render.show_level = record.levelno >= logging.WARNING
        if record.levelno < logging.WARNING and isinstance(message_renderable, Text):
            message_renderable.style = "dim"
        return super().render(
            record=record, traceback=traceback, message_renderable=message_renderable
        )


# Whether the shared status console is currently in compact mode (dim "·"
# marker + dimmed messages), so repeated init_logging() calls can toggle it.
_console_compact = False


def _set_console_compact(enabled: bool) -> None:
    global _console_compact
    if enabled == _console_compact:
        return
    _console_compact = enabled
    if enabled:
        from rich.theme import Theme

        console._log_render.time_format = "·"
        console._log_render.omit_repeated_times = False
        console.push_theme(Theme({"log.message": "dim"}))
    else:
        console._log_render.time_format = "[%X]"
        console._log_render.omit_repeated_times = True
        console.pop_theme()


def init_logging(verbose, *, stderr: bool = True, compact: bool = True):
    """Set up Rich logging.

    compact tunes output for user-facing CLIs: it hides the INFO level label
    and the file:line trailer, dims informational messages, and replaces
    timestamps with a dim "·" marker that distinguishes log/status lines from
    conversation output (verbose mode disables it to keep full detail).
    The server passes compact=False to keep conventional log output.
    """
    allow_unencodable_stdout()
    compact = compact and not verbose
    handler_cls = CompactRichHandler if compact else ReplyAwareRichHandler
    if not stderr:
        # Use the shared Rich Console (same instance rprint uses) so log
        # output is serialized with streaming assistant output through a
        # single Console, preventing stderr/stdout interleave mid-stream.
        from rich import get_console as _get_console

        log_console = _get_console()
    else:
        log_console = Console(stderr=True, log_path=False)
    handler = handler_cls(
        console=log_console,
        show_path=not compact,
        # in compact mode the "time" column is a constant marker, so repeat it
        omit_repeated_times=not compact,
    )
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        # strftime format; "·" has no format codes so renders as a literal marker
        datefmt="·" if compact else "[%X]",
        handlers=[handler],
        force=True,  # Override any previous logging configuration
    )
    # Give console.log() status lines (Using model/logdir/...) the same
    # treatment as INFO log lines in compact mode: a dim "·" marker instead
    # of a timestamp, and dimmed message text. Restored on non-compact calls.
    _set_console_compact(compact)

    # anthropic spams debug logs for every request
    logging.getLogger("anthropic").setLevel(logging.INFO)
    logging.getLogger("openai").setLevel(logging.INFO)
    # set httpx logging to WARNING
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    # Apply deduplication filter for OpenTelemetry connection errors
    # This shows the first error per session, then suppresses all subsequent ones
    # Prevents spam while still alerting users to telemetry issues
    # Uses singleton filter to share state with setup_telemetry() filters
    try:
        from .util._telemetry import get_connection_error_filter

        otel_filter = get_connection_error_filter(cooldown_seconds=300.0)
        logging.getLogger("opentelemetry").addFilter(otel_filter)
    except ImportError:
        # OpenTelemetry not installed, no need for filter
        pass

    # Register cleanup handler

    def cleanup_logging():
        logging.getLogger().removeHandler(handler)
        logging.shutdown()

    atexit.register(cleanup_logging)
