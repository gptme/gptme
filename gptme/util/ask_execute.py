"""
Utilities for tool execution and preview display.

Confirmation is now handled by cli_confirm_hook and server_confirm_hook
via the hook system. Tools use `from ..hooks import confirm` for secondary
confirmation questions.
"""

import os
from collections.abc import Callable, Generator
from pathlib import Path
from typing import TYPE_CHECKING

from rich import print
from rich.console import Console
from rich.syntax import Syntax
from rich.text import Text

from ..message import Message
from .clipboard import set_copytext
from .terminal import show_terminal_controls

if TYPE_CHECKING:
    from ..hooks.confirm import ConfirmationResult

console = Console(log_path=False)


def print_confirmation_help(copiable: bool, editable: bool, default: bool = True):
    """Print help text for confirmation options.

    This is shared with cli_confirm_hook.

    ``default`` mirrors ``ToolUse.confirmation_default``. A default-No
    confirmation (e.g. repository-definition trust) needs an explicit decision:
    the hook ignores Enter-as-yes and refuses ``a``/``a N`` for it, so the
    auto-confirm choices are not advertised.
    """
    lines = [
        "Options:",
        " y - execute the code",
        " n - do not execute the code",
    ]
    if copiable:
        lines.append(" c - copy the code to the clipboard")
    if editable:
        lines.append(" e - edit the code before executing")
    if default:
        lines.extend(
            [
                " a - stop asking for the rest of the session",
                " a N - auto-confirm next N operations",
                "Default is 'y' if answer is empty.",
            ]
        )
    else:
        lines.extend(
            [
                "This needs an explicit decision: 'y' approves, 'n' declines.",
                "Auto-confirm is not available here.",
                "Default is 'n' if answer is empty.",
            ]
        )
    print("\n".join(lines))


def print_preview(
    code: str, lang: str, copy: bool = False, header: str | None = None
):  # pragma: no cover
    """Print a preview of code with syntax highlighting.

    Args:
        code: The code to preview
        lang: Language for syntax highlighting
        copy: Whether to set up code for clipboard copying
        header: Optional header to display above the preview
    """
    print()
    print(Text(header or "Preview", style="bold white"))

    if copy:
        set_copytext(code)

    # NOTE: we can set background_color="default" to remove background
    # always wrapped: cropping would hide the end of what is being approved
    # controls visible: they could move the cursor and rewrite what is shown
    print(Syntax(show_terminal_controls(code.strip("\n")), lang, word_wrap=True))
    print()


def _denied_skip_message(result: "ConfirmationResult") -> Message:
    """Return a denied system message for a skipped confirmation."""
    from ..constants import DECLINED_CONTENT
    from ..hooks.confirm import skip_reason

    return Message(
        "system",
        skip_reason(result) or DECLINED_CONTENT,
        metadata={"tool_status": "denied"},
    )


def _execution_error(e: Exception) -> Message:
    """Result message for an exception caught inside execute_with_confirmation.

    Carries the structured ``tool_status: "failed"`` signal so the server and
    ACP report the tool call as failed rather than completed.
    """
    return Message(
        "system", f"Error during execution: {e}", metadata={"tool_status": "failed"}
    )


def execute_with_confirmation(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
    *,
    # Required parameters
    execute_fn: Callable[[str, Path | None], Generator[Message, None, None]],
    get_path_fn: Callable[
        [str | None, list[str] | None, dict[str, str] | None], Path | None
    ],
    # Optional parameters
    preview_fn: Callable[[str, Path | None], str | None] | None = None,
    preview_header: str | None = None,
    preview_lang: str | None = None,
    confirm_msg: str | None = None,
    allow_edit: bool = True,
    confirmation_workspace: Path | None = None,
) -> Generator[Message, None, None]:
    """Helper function to handle common patterns in tool execution.

    Uses the hook system for confirmation. Tools that need secondary
    confirmations should use `from ..hooks import confirm`.

    Args:
        code: The code/content to execute
        args: List of arguments
        kwargs: Dictionary of keyword arguments
        execute_fn: Function that performs the actual execution
        get_path_fn: Function to get the path from args/kwargs
        preview_fn: Optional function to prepare preview content
        preview_header: Non-editable metadata displayed separately from content
        preview_lang: Language for syntax highlighting
        confirm_msg: Custom confirmation message
        allow_edit: Whether to allow editing the content
        confirmation_workspace: Effective cwd passed to confirmation hooks
    """
    from ..hooks import ConfirmAction, get_confirmation

    try:
        # Get the path and content
        path = get_path_fn(code, args, kwargs)
        content = (
            code if code is not None else (kwargs.get("content", "") if kwargs else "")
        )

        # Prepare preview content
        preview_content = None
        if preview_fn:
            preview_content = preview_fn(content, path)

        # Get confirmation via hook system.
        result = get_confirmation(
            preview=preview_content or content,
            preview_header=preview_header,
            workspace=confirmation_workspace,
            default_confirm=True,
        )

        if result.action == ConfirmAction.SKIP:
            # Declined or blocked by a confirmation hook (e.g. a guardrail): the
            # call did not run, which clients read from the structured status.
            yield _denied_skip_message(result)
            return

        # Handle edited content from confirmation result.  An edit is a new
        # execution request: route it through the hook chain again so guardrails
        # inspect the exact content that will execute, not only the original.
        was_edited = False
        if result.action == ConfirmAction.EDIT:
            if not allow_edit:
                # Editing is not supported for this command type (e.g. bg with surrounding
                # commands). Abort rather than execute unedited content the user tried to modify.
                yield Message(
                    "system",
                    "Editing is not supported for this command; execution aborted.",
                    metadata={"tool_status": "denied"},
                )
                return
            if not result.edited_content:
                yield Message(
                    "system",
                    "Editing returned no content; execution aborted.",
                    metadata={"tool_status": "denied"},
                )
                return

            was_edited = content != result.edited_content
            content = result.edited_content
            if was_edited:
                edited_preview = preview_fn(content, path) if preview_fn else None
                edited_result = get_confirmation(
                    preview=edited_preview or content,
                    preview_header=preview_header,
                    workspace=confirmation_workspace,
                    default_confirm=True,
                )
                if edited_result.action == ConfirmAction.SKIP:
                    yield _denied_skip_message(edited_result)
                    return
                if edited_result.action != ConfirmAction.CONFIRM:
                    msg = (
                        edited_result.message
                        or "Edited content was not confirmed; execution aborted."
                    )
                    yield Message("system", msg, metadata={"tool_status": "denied"})
                    return

        # Execute
        try:
            ex_result = execute_fn(content, path)
            if isinstance(ex_result, Generator):
                yield from ex_result
            else:
                yield ex_result
        except Exception as e:
            if os.getenv("PYTEST_CURRENT_TEST") and not isinstance(e, ValueError):
                raise
            # Mark the result as failed: the exception is swallowed here, so
            # ToolUse.execute never sees it and would otherwise report the call
            # as completed (#5152).
            yield _execution_error(e)
            return

        # Add edit notification if content was edited
        if was_edited:
            yield Message("system", "(content was edited by user)")

    except Exception as e:
        if os.getenv("PYTEST_CURRENT_TEST") and not isinstance(e, ValueError):
            raise
        yield _execution_error(e)
