"""Hook system for extending gptme functionality at various lifecycle points.

This package provides a hook registry for registering and triggering hooks at
various points in the gptme lifecycle. The system is split into:

- ``types``: Type definitions (Protocol classes, HookType enum, Hook dataclass)
- ``registry``: Hook registry, registration, and execution infrastructure
- ``confirm``: Tool confirmation hooks
- ``elicitation``: Structured user input hooks

Individual hook implementations live in their own modules (e.g., ``cwd_changed``,
``time_awareness``, ``workspace_agents``).
"""

import logging
import os

# Re-export confirm and elicitation types
from .confirm import SUBAGENT_FAIL_CLOSED_HOOK as SUBAGENT_FAIL_CLOSED_HOOK
from .confirm import (
    SUBAGENT_REQUIRE_CONFIRMATION_ENV as SUBAGENT_REQUIRE_CONFIRMATION_ENV,
)
from .confirm import ConfirmAction as ConfirmAction
from .confirm import ConfirmationResult as ConfirmationResult
from .confirm import ToolConfirmHook as ToolConfirmHook
from .confirm import confirm as confirm
from .confirm import get_confirmation as get_confirmation
from .confirm import (
    register_subagent_fail_closed_confirm as register_subagent_fail_closed_confirm,
)
from .elicitation import ElicitationHook as ElicitationHook
from .elicitation import ElicitationRequest as ElicitationRequest
from .elicitation import ElicitationResponse as ElicitationResponse
from .elicitation import FormField as FormField
from .elicitation import elicit as elicit

# Re-export registry functions
from .registry import (
    HookRegistry as HookRegistry,
)
from .registry import _thread_safe_init
from .registry import (
    clear_hooks as clear_hooks,
)
from .registry import (
    disable_hook as disable_hook,
)
from .registry import (
    enable_hook as enable_hook,
)
from .registry import (
    get_hooks as get_hooks,
)
from .registry import (
    get_registry as get_registry,
)
from .registry import (
    register_hook as register_hook,
)
from .registry import (
    set_registry as set_registry,
)
from .registry import (
    trigger_hook as trigger_hook,
)
from .registry import (
    unregister_hook as unregister_hook,
)
from .server_confirm import current_conversation_id as current_conversation_id
from .server_confirm import current_server_branch as current_server_branch
from .server_confirm import current_session_id as current_session_id
from .types import (
    UNFIRED_HOOK_TYPES as UNFIRED_HOOK_TYPES,
)

# Re-export types (Protocol classes, enums, dataclasses)
from .types import (
    CacheInvalidatedHook as CacheInvalidatedHook,
)
from .types import (
    CwdChangedHook as CwdChangedHook,
)
from .types import (
    FilePostSaveHook as FilePostSaveHook,
)
from .types import (
    FilePreSaveHook as FilePreSaveHook,
)
from .types import (
    GenerationPostHook as GenerationPostHook,
)
from .types import (
    GenerationPreHook as GenerationPreHook,
)
from .types import (
    Hook as Hook,
)
from .types import (
    HookFunc as HookFunc,
)
from .types import (
    HookType as HookType,
)
from .types import (
    LoopContinueHook as LoopContinueHook,
)
from .types import (
    MessageProcessHook as MessageProcessHook,
)
from .types import (
    SessionEndHook as SessionEndHook,
)
from .types import (
    SessionStartHook as SessionStartHook,
)
from .types import (
    StopPropagation as StopPropagation,
)
from .types import (
    ToolExecuteHook as ToolExecuteHook,
)

logger = logging.getLogger(__name__)


@_thread_safe_init
def init_hooks(
    allowlist: list[str] | None = None,
    interactive: bool = False,
    no_confirm: bool = False,
    server: bool = False,
) -> None:
    """Initialize and register hooks in a thread-safe manner.

    Mode detection for confirmation hooks:

    - Interactive CLI mode with confirmation: Registers cli_confirm hook
    - Server mode with confirmation: Registers server_confirm hook
    - Non-interactive mode: No confirmation hook (autonomous/auto-confirm)

    Args:
        allowlist: Explicit list of hooks to register (replaces defaults).
                   If not provided, defaults will be loaded from env/config.
        interactive: Whether running in interactive mode (CLI).
        no_confirm: Whether to skip tool confirmations.
        server: Whether running in server mode (API/WebUI).
    """
    from ..config import get_config  # fmt: skip

    config = get_config()
    managed_subprocess = bool(config.get_env("GPTME_SUBAGENT_AGENT_ID"))

    # Get allowlist from parameter, environment, or config. Managed subprocesses
    # extend inherited configuration with their required control protocol, while
    # a caller-provided allowlist remains an exact API-level restriction.
    if allowlist is None:
        env_allowlist = config.get_env("HOOK_ALLOWLIST")
        if env_allowlist:
            allowlist = env_allowlist.split(",")
            if managed_subprocess and "subagent_control" not in allowlist:
                allowlist.append("subagent_control")
        # Note: hooks are not yet in chat config, but could be added later
        # elif config.chat and config.chat.hooks:
        #     allowlist = config.chat.hooks

    # Available hooks with their register functions
    available_hooks = {
        "session_end_metadata": lambda: register_hook(
            "session_end_metadata",
            HookType.SESSION_END,
            __import__(
                "gptme.tools.complete", fromlist=["session_end_metadata_hook"]
            ).session_end_metadata_hook,
        ),
        # Repeated-tool-call detection: a core hook, not one of the optional
        # `complete` tool, so interactive sessions are covered. STEP_PRE runs
        # before every step of a turn; force-exit stays non-interactive only.
        "stuck_detect": lambda: register_hook(
            "stuck_detect",
            HookType.STEP_PRE,
            __import__(
                "gptme.tools._stuck_detect", fromlist=["stuck_detect_hook"]
            ).stuck_detect_hook,
            # Below the subagent-control steer (0) and peer_messages (10)
            # drains: a steer arriving on the escalation step must reach the
            # model before the headless force-exit can end the session.
            -10,
        ),
        "cwd_changed": lambda: __import__(
            "gptme.hooks.cwd_changed", fromlist=["register"]
        ).register(),
        "cwd_awareness": lambda: __import__(
            "gptme.hooks.cwd_awareness", fromlist=["register"]
        ).register(),
        # Interactive cut-off replies (#6382): `complete`, which handles them
        # in non-interactive runs, is not loaded in interactive sessions.
        "cut_off_reply": lambda: __import__(
            "gptme.hooks.cut_off_reply", fromlist=["register"]
        ).register(),
        "markdown_validation": lambda: __import__(
            "gptme.hooks.markdown_validation", fromlist=["register"]
        ).register(),
        "time_awareness": lambda: __import__(
            "gptme.hooks.time_awareness", fromlist=["register"]
        ).register(),
        "token_awareness": lambda: __import__(
            "gptme.hooks.token_awareness", fromlist=["register"]
        ).register(),
        "active_context": lambda: __import__(
            "gptme.hooks.active_context", fromlist=["register"]
        ).register(),
        "form_autodetect": lambda: __import__(
            "gptme.hooks.form_autodetect", fromlist=["register"]
        ).register(),
        "cost_awareness": lambda: __import__(
            "gptme.hooks.cost_awareness", fromlist=["register"]
        ).register(),
        "cache_awareness": lambda: __import__(
            "gptme.hooks.cache_awareness", fromlist=["register"]
        ).register(),
        "injection_screening": lambda: __import__(
            "gptme.hooks.injection_screening", fromlist=["register"]
        ).register(),
        "peer_messages": lambda: __import__(
            "gptme.hooks.peer_messages", fromlist=["register"]
        ).register(),
        "workspace_agents": lambda: __import__(
            "gptme.hooks.workspace_agents", fromlist=["register"]
        ).register(),
        "agents_md_inject": lambda: __import__(
            "gptme.hooks.agents_md_inject", fromlist=["register"]
        ).register(),
        "tool_target_instructions": lambda: __import__(
            "gptme.hooks.tool_target_instructions", fromlist=["register"]
        ).register(),
        "mcp_namespace_hint": lambda: __import__(
            "gptme.hooks.mcp_namespace_hint", fromlist=["register"]
        ).register(),
        "knowledge_inject": lambda: __import__(
            "gptme.hooks.knowledge_inject", fromlist=["register"]
        ).register(),
        "dirty_diff": lambda: __import__(
            "gptme.hooks.dirty_diff", fromlist=["register"]
        ).register(),
        "context_scout": lambda: __import__(
            "gptme.context.scout", fromlist=["register"]
        ).register(),
        "guardrails": lambda: __import__(
            "gptme.hooks.guardrails", fromlist=["register"]
        ).register(),
        "anomaly_watchdog": lambda: __import__(
            "gptme.hooks.anomaly_watchdog", fromlist=["register"]
        ).register(),
        "unseen_overwrite": lambda: __import__(
            "gptme.hooks.unseen_overwrite", fromlist=["register"]
        ).register(),
        # Tool confirmation hooks (mode-specific, not registered by default)
        "cli_confirm": lambda: __import__(
            "gptme.hooks.cli_confirm", fromlist=["register"]
        ).register(),
        "auto_confirm": lambda: __import__(
            "gptme.hooks.auto_confirm", fromlist=["register"]
        ).register(),
        "server_confirm": lambda: __import__(
            "gptme.hooks.server_confirm", fromlist=["register"]
        ).register(),
        "server_elicit": lambda: __import__(
            "gptme.hooks.server_elicit", fromlist=["register"]
        ).register(),
        # The parent loads subagent hooks through its ToolSpec. Subprocess children
        # do not load that tool, but still need the control hook to receive steer
        # and cancel operations written to their log directory.
        "subagent_control": lambda: register_hook(
            "subagent.control",
            HookType.STEP_PRE,
            __import__(
                "gptme.tools.subagent.hooks", fromlist=["_subagent_control_hook"]
            )._subagent_control_hook,
            0,
        ),
        # NOTE: subagent_completion is now registered via ToolSpec in gptme/tools/subagent/__init__.py
        "test": lambda: __import__(
            "gptme.hooks.test", fromlist=["register_test_hooks"]
        ).register_test_hooks(),
    }

    # Determine which hooks to register
    if allowlist is not None:
        hooks_to_register = allowlist
    else:
        # Register all default hooks except explicit opt-ins and mode-specific hooks.
        # Confirmation hooks (cli_confirm, auto_confirm, server_confirm) and the
        # subprocess-only control hook are registered from runtime mode below.
        non_default_hooks = {
            # Deprecated JSONL knowledge delivery requires an explicit allowlist.
            "knowledge_inject",
            "test",
            "cli_confirm",
            "auto_confirm",
            "server_confirm",
            "server_elicit",
            "subagent_control",
        }
        hooks_to_register = [h for h in available_hooks if h not in non_default_hooks]

        # Mode-based hook selection:
        # - Server mode with confirmation: server_confirm + server_elicit
        # - CLI interactive with confirmation enabled: cli_confirm
        # - Non-interactive (autonomous): no confirmation hook (auto-confirm behavior)
        if server and not no_confirm:
            hooks_to_register.append("server_confirm")
            hooks_to_register.append("server_elicit")
        elif interactive and not no_confirm:
            hooks_to_register.append("cli_confirm")

    # Without configured restrictions, managed subprocess children add their
    # control protocol to the normal defaults. Configured allowlists were extended
    # above; a direct API allowlist remains exact.
    if (
        allowlist is None
        and managed_subprocess
        and "subagent_control" not in hooks_to_register
    ):
        hooks_to_register.append("subagent_control")

    # Register the hooks
    for hook_name in hooks_to_register:
        if hook_name in available_hooks:
            try:
                available_hooks[hook_name]()
                logger.debug(f"Registered hook: {hook_name}")
            except Exception as e:
                logger.warning(f"Failed to register hook '{hook_name}': {e}")
        else:
            logger.warning(f"Hook '{hook_name}' not found")

    # A managed subprocess subagent whose parent asks the user before running
    # tools cannot prompt (it runs with -n and its stdin is the prompt pipe).
    # Fail closed instead of auto-confirming (#6729).
    subagent_confirm_env = os.environ.get(SUBAGENT_REQUIRE_CONFIRMATION_ENV)
    if (
        managed_subprocess
        and subagent_confirm_env in ("1", "server")
        and not any(
            h.name == SUBAGENT_FAIL_CLOSED_HOOK
            for h in get_hooks(HookType.TOOL_CONFIRM)
        )
    ):
        register_subagent_fail_closed_confirm(
            server_read_checks=subagent_confirm_env == "server"
        )

    # Register plugin hooks (scoped to current config)
    from ..plugins.registry import get_active_plugins

    for plugin in get_active_plugins(config):
        if plugin.register_hooks:
            try:
                plugin.register_hooks()
                logger.debug("Registered hooks from plugin: %s", plugin.name)
            except Exception as e:
                logger.warning(
                    "Failed to register hooks for plugin %r: %s", plugin.name, e
                )
