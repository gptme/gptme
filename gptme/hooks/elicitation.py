"""Elicitation hook system for requesting structured user input.

Elicitation is the process by which gptme (as agent) requests input from the
user in structured ways beyond simple text prompts. This module provides:

1. ``ElicitationRequest`` - Describes what the agent needs from the user
2. ``ElicitationResponse`` - Contains the user's response
3. ``ElicitationHook`` - Protocol for elicitation backends
4. ``elicit()`` - The main function for requesting user input

Elicitation types:
- ``text``: Free-form text input (default chat loop behavior)
- ``choice``: Single selection from a list of options
- ``multi_choice``: Multiple selections from a list of options
- ``secret``: Hidden input that is NOT added to LLM conversation context
- ``confirmation``: Simple yes/no question
- ``form``: Multiple fields collected in one interaction

Usage::

    from gptme.hooks.elicitation import elicit, ElicitationRequest

    # Ask for a secret (e.g. API key) without leaking it into LLM context
    response = elicit(ElicitationRequest(
        type="secret",
        prompt="Enter your OpenAI API key:",
    ))
    if not response.cancelled:
        store_api_key(response.value)

    # Ask user to choose from options
    response = elicit(ElicitationRequest(
        type="choice",
        prompt="Which framework should we use?",
        options=["FastAPI", "Django", "Flask"],
    ))
    if not response.cancelled:
        print(f"User chose: {response.value}")

Relationship to confirmations:
    Confirmations (``tool.confirm`` hooks) are a specialized form of elicitation
    used specifically for tool execution decisions. They share hook machinery but
    have different semantics and the ``ConfirmationResult`` type.

    This elicitation system is for *agent-initiated* requests where the agent
    needs information to proceed (API keys, user preferences, form data, etc.).

MCP Elicitation:
    MCP elicitation (``elicitation/requestInput``) is *server-initiated* - an
    MCP server requests input from gptme as the MCP client. That is a separate
    flow handled in the MCP client module. This module handles *gptme-native*
    agent-initiated elicitation.
"""

import asyncio
import getpass
import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from ..util.program_status import program_status

if TYPE_CHECKING:
    from questionary import Question

logger = logging.getLogger(__name__)

ElicitationType = Literal[
    "text", "choice", "multi_choice", "secret", "confirmation", "form"
]


@dataclass
class FormField:
    """A single field in a form elicitation."""

    name: str
    prompt: str
    type: Literal["text", "secret", "choice", "boolean", "number"] = "text"
    options: list[str] | None = None  # For "choice" type
    required: bool = True
    default: str | bool | int | float | None = None


@dataclass
class ElicitationRequest:
    """A request for structured user input.

    Attributes:
        type: The type of elicitation (text, choice, multi_choice, secret,
              confirmation, form).
        prompt: The question or instruction to show the user.
        options: For ``choice`` and ``multi_choice``, the list of options.
        fields: For ``form``, the list of fields to collect.
        default: Default value (shown to user, used if they press Enter).
        sensitive: If True, the response is NOT added to LLM conversation
                   context. Always True for ``secret`` type.
        description: Additional context/help text for the user.
    """

    type: ElicitationType
    prompt: str
    options: list[str] | None = None
    fields: list[FormField] | None = None
    default: str | bool | int | float | None = None
    sensitive: bool = False
    description: str | None = None

    def __post_init__(self):
        # Secrets are always sensitive
        if self.type == "secret":
            self.sensitive = True


@dataclass
class ElicitationResponse:
    """The user's response to an elicitation request.

    Attributes:
        value: The user's input (string for text/choice/secret, JSON for form).
               None if cancelled.
        values: For ``multi_choice``, list of selected options. None otherwise.
        cancelled: True if the user cancelled (e.g. Ctrl+C).
        sensitive: Whether the value should be kept out of LLM context.
        unavailable: No backend handled the request and no terminal was available.
                     Distinguishes lack of a channel from a person's cancellation.
    """

    value: str | None = None
    values: list[str] | None = None
    cancelled: bool = False
    sensitive: bool = False
    unavailable: bool = False

    @classmethod
    def cancel(cls) -> "ElicitationResponse":
        """Create a cancelled response."""
        return cls(cancelled=True)

    @classmethod
    def text(cls, value: str, sensitive: bool = False) -> "ElicitationResponse":
        """Create a text/secret/confirmation response."""
        return cls(value=value, sensitive=sensitive)

    @classmethod
    def multi(cls, values: list[str]) -> "ElicitationResponse":
        """Create a multi-choice response."""
        return cls(values=values)


class ElicitationHook(Protocol):
    """Protocol for elicitation backends.

    Elicitation hooks handle user input requests from the agent. Different
    backends can be registered for different environments:
    - CLI: Terminal-based prompts (text, questionary for choice/form)
    - Server: WebSocket/SSE for web UI
    - Test: Mock responses for automated testing

    The hook should return ``None`` to fall through to the next registered hook.
    This allows tool-specific hooks to override the default behavior.

    Args:
        request: The elicitation request from the agent.

    Returns:
        ``ElicitationResponse`` if handled, ``None`` to fall through.
    """

    def __call__(self, request: ElicitationRequest) -> ElicitationResponse | None: ...


# ============================================================================
# CLI Elicitation Handler
# ============================================================================


@program_status("blocked", "question")
def cli_elicit(request: ElicitationRequest) -> ElicitationResponse:
    """Handle elicitation via CLI terminal input.

    This is the default handler for interactive CLI sessions. It uses
    ``getpass`` for secrets and ``questionary`` for rich selection UIs.

    Args:
        request: The elicitation request.

    Returns:
        ElicitationResponse with the user's input, or cancelled on interrupt.
    """
    try:
        if request.description:
            # The prompt alone is a one-line question; the description holds
            # what is being asked about (e.g. the exact payload to approve).
            print(f"\n{request.description}\n")
        if request.type == "secret":
            return _cli_secret(request)
        if request.type == "choice":
            return _cli_choice(request)
        if request.type == "multi_choice":
            return _cli_multi_choice(request)
        if request.type == "confirmation":
            return _cli_confirmation(request)
        if request.type == "form":
            # Already displayed above, including when an empty form falls back.
            return _cli_form(replace(request, description=None))
        # Default: free-form text
        return _cli_text(request)
    except (KeyboardInterrupt, EOFError):
        return ElicitationResponse.cancel()


def _emit_blocked(request: ElicitationRequest) -> None:
    """Notify out-of-band sinks that terminal input is about to block.

    Called at the actual input boundary, after any validation that may cancel
    without asking, so a notification is never sent for a prompt that is never
    shown. Form requests do not emit here: each field emits via its own ask.
    """
    from .types import emit_turn_blocked

    emit_turn_blocked("elicitation", request.prompt)


def _cli_text(request: ElicitationRequest) -> ElicitationResponse:
    """CLI handler for text elicitation."""
    prompt = request.prompt
    default = str(request.default) if request.default is not None else ""
    if default:
        prompt = f"{prompt} [{default}]"
    prompt = f"{prompt}: "
    _emit_blocked(request)
    value = input(prompt).strip() or default
    return ElicitationResponse.text(value)


def _cli_secret(request: ElicitationRequest) -> ElicitationResponse:
    """CLI handler for secret elicitation using getpass."""
    prompt = f"{request.prompt}: "
    _emit_blocked(request)
    value = getpass.getpass(prompt)
    if not value and request.default is not None:
        value = str(request.default)
    return ElicitationResponse.text(value, sensitive=True)


def _ask_questionary(question: "Question") -> Any:
    """Ask a questionary question; ``None`` when the user cancels.

    MCP servers ask from inside the client's running event loop, where
    ``question.ask()`` fails because it starts a loop of its own. The prompt
    then gets a loop in another thread, while this one waits for the answer.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return question.ask()
    try:
        return question.application.run(in_thread=True)
    except KeyboardInterrupt:
        return None


def _cli_choice(request: ElicitationRequest) -> ElicitationResponse:
    """CLI handler for single-choice elicitation."""
    if not request.options:
        logger.warning("choice elicitation without options, falling back to text")
        return _cli_text(request)

    default = request.default
    if default is not None and default not in request.options:
        logger.warning("choice elicitation has a default outside its options")
        return ElicitationResponse.cancel()

    _emit_blocked(request)
    try:
        import questionary

        value = _ask_questionary(
            questionary.select(
                request.prompt,
                choices=request.options,
                default=default,
                use_shortcuts=True,
            )
        )

        if value is None:
            return ElicitationResponse.cancel()
        return ElicitationResponse.text(value)

    except ImportError:
        # Fallback: numbered list
        print(f"\n{request.prompt}")
        for i, opt in enumerate(request.options, 1):
            print(f"  {i}. {opt}")
        while True:
            suffix = f" [{default}]" if default is not None else ""
            raw = input(f"Enter number{suffix}: ").strip()
            if not raw and isinstance(default, str):
                return ElicitationResponse.text(default)
            try:
                idx = int(raw) - 1
                if 0 <= idx < len(request.options):
                    return ElicitationResponse.text(request.options[idx])
            except ValueError:
                pass
            print(f"Please enter a number between 1 and {len(request.options)}")


def _cli_multi_choice(request: ElicitationRequest) -> ElicitationResponse:
    """CLI handler for multi-choice elicitation."""
    if not request.options:
        logger.warning("multi_choice elicitation without options, falling back to text")
        return _cli_text(request)

    _emit_blocked(request)
    try:
        import questionary

        values = _ask_questionary(
            questionary.checkbox(
                request.prompt,
                choices=request.options,
            )
        )

        if values is None:
            return ElicitationResponse.cancel()
        return ElicitationResponse.multi(values)

    except ImportError:
        # Fallback: comma-separated
        print(f"\n{request.prompt}")
        for i, opt in enumerate(request.options, 1):
            print(f"  {i}. {opt}")
        raw = input("Enter numbers (comma-separated): ").strip()
        selected = []
        for part in raw.split(","):
            try:
                idx = int(part.strip()) - 1
                if 0 <= idx < len(request.options):
                    selected.append(request.options[idx])
            except ValueError:
                pass
        return ElicitationResponse.multi(selected)


def _confirmation_default(request: ElicitationRequest) -> bool:
    """Normalize a confirmation default, rejecting unsupported explicit values."""
    default = request.default
    if default is None:
        return True
    if isinstance(default, bool):
        return default
    if isinstance(default, str):
        normalized = default.strip().lower()
        if normalized in ("yes", "true", "1", "y", "no", "false", "0", "n"):
            return normalized in ("yes", "true", "1", "y")
    raise ValueError("confirmation elicitation has an unsupported default")


def _cli_confirmation(request: ElicitationRequest) -> ElicitationResponse:
    """Confirm with bool or yes/no, true/false, y/n, 1/0 string defaults.

    Missing defaults retain the historical affirmative choice. Unsupported
    explicit defaults cancel rather than silently selecting yes.
    """
    try:
        default = _confirmation_default(request)
    except ValueError:
        logger.warning("confirmation elicitation has an unsupported default")
        return ElicitationResponse.cancel()

    _emit_blocked(request)
    try:
        import questionary

        result = _ask_questionary(questionary.confirm(request.prompt, default=default))
        if result is None:
            return ElicitationResponse.cancel()
        return ElicitationResponse.text("yes" if result else "no")

    except ImportError:
        prompt = f"{request.prompt} {'[Y/n]' if default else '[y/N]'}: "
        while True:
            raw = input(prompt).strip().lower()
            if not raw:
                return ElicitationResponse.text("yes" if default else "no")
            if raw in ("n", "no"):
                return ElicitationResponse.text("no")
            if raw in ("y", "yes"):
                return ElicitationResponse.text("yes")
            print("Please enter yes or no")


def _cli_form(
    request: ElicitationRequest,
    ask: Callable[[ElicitationRequest], ElicitationResponse] | None = None,
    say: Callable[[str], None] = print,
) -> ElicitationResponse:
    """Multi-field form elicitation, one field at a time.

    ``ask`` answers each field's sub-request (default: the terminal) and
    ``say`` shows validation messages, so a UI other than the terminal
    (the TUI) can reuse the field handling, validation and output format.
    """
    import json
    import math

    ask = ask or cli_elicit

    fields = request.fields or []
    if not fields:
        logger.warning("form elicitation without fields, falling back to text")
        return ask(replace(request, type="text"))

    if request.prompt:
        say(f"\n{request.prompt}")

    results: dict[str, object] = {}
    secret_fields: set[str] = set()
    for f in fields:
        # Map FormField types to ElicitationType
        # "boolean" and "number" use "confirmation" and "text" respectively
        if f.type == "secret":
            elicit_type: ElicitationType = "secret"
        elif f.type == "choice":
            elicit_type = "choice"
        elif f.type == "boolean":
            elicit_type = "confirmation"
        else:
            elicit_type = "text"

        sub_request = ElicitationRequest(
            type=elicit_type,
            prompt=f.prompt,
            options=f.options,
            default=f.default,
        )

        while True:
            response = ask(sub_request)
            if response.cancelled:
                return ElicitationResponse.cancel()

            raw = response.value or ""
            if f.required and not raw.strip():
                say("This field is required")
                continue

            val: object = raw
            if f.type == "boolean":
                val = raw == "yes"
            elif f.type == "number":
                # An omitted optional number is null, never zero or invalid text.
                if not raw.strip():
                    val = None
                else:
                    try:
                        val = int(raw)
                    except ValueError:
                        try:
                            val = float(raw)
                            if not math.isfinite(val):
                                raise ValueError
                        except ValueError:
                            say("Please enter a finite number")
                            continue
            break

        if f.type == "secret":
            # Track secret fields so we can redact them from visible form output.
            # Secret values are not safe to include in the form JSON in plaintext.
            secret_fields.add(f.name)

        results[f.name] = val

    if secret_fields:
        # Replace secret field values with a placeholder in the visible JSON.
        # Secret values from form fields are lost here; if the agent needs
        # secrets from a form, it should use separate secret-type elicitations
        # after collecting the non-sensitive fields, or handle secrets via
        # the individual secret elicitation type.
        for field_name in secret_fields:
            results[field_name] = "<secret provided>"

    return ElicitationResponse.text(json.dumps(results))


# ============================================================================
# Main elicit() function
# ============================================================================


def elicit(request: ElicitationRequest) -> ElicitationResponse:
    """Request structured input from the user via the elicitation hook system.

    This is the main entry point for agent-initiated elicitation. It tries
    registered elicitation hooks in priority order (highest first), falling
    through hooks that return ``None``.

    If no hook handles the request, falls back to CLI-based input when
    stdin is a TTY, otherwise returns a cancelled response.

    Args:
        request: The elicitation request describing what input is needed.

    Returns:
        ElicitationResponse with the user's input, or cancelled.

    Note:
        For ``secret`` type requests, the response's ``sensitive`` attribute
        is True and the value should NOT be added to LLM conversation context.
        The ``elicit`` tool in ``gptme.tools.elicit`` handles this automatically.
    """
    from . import HookType, get_hooks

    # Try registered elicitation hooks in priority order
    hooks = [h for h in get_hooks(HookType.ELICIT) if h.enabled]
    for hook in hooks:
        try:
            hook_func = cast(ElicitationHook, hook.func)
            result = hook_func(request)
            if result is not None:
                logger.debug(f"Elicitation hook '{hook.name}' handled request")
                return result
            logger.debug(f"Elicitation hook '{hook.name}' returned None, trying next")
        except Exception:
            logger.exception(f"Error in elicitation hook '{hook.name}'")

    # No hook handled it - fallback to CLI if interactive
    import sys

    if sys.stdin.isatty():
        logger.debug("No elicitation hook, falling back to CLI")
        return cli_elicit(request)

    # Non-interactive environment with no hook
    logger.warning("No elicitation hook and non-interactive stdin - cancelling")
    return ElicitationResponse(cancelled=True, unavailable=True)


def register_cli_elicitation_hook() -> None:
    """Register the CLI elicitation hook for interactive terminal use."""
    from . import HookType, register_hook

    def cli_hook(request: ElicitationRequest) -> ElicitationResponse | None:
        return cli_elicit(request)

    register_hook(
        name="cli_elicit",
        hook_type=HookType.ELICIT,
        func=cli_hook,
        priority=0,
        enabled=True,
    )
    logger.debug("Registered CLI elicitation hook")
