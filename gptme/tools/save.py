"""
Gives the assistant the ability to save whole files, or append to them.
"""

import re
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..hooks import confirm
from ..message import Message
from ..util import file_history, path_with_tilde
from ..util.ask_execute import execute_with_confirmation
from ..util.file_write import write_text_preserving_original
from ..util.workspace import current_workspace, resolve_in_workspace
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
    detect_newline,
    file_newline,
    get_path,
)
from .patch import Patch

instructions = """
Create or overwrite a file with the given content.

The path can be relative to the current directory, or absolute.
If the current directory changes, the path will be relative to the new directory.

### When to use save vs patch

Use `save` for new files, full rewrites, or edits that touch most of a file.
Use `patch` for targeted edits to existing files; it keeps surrounding content intact.
""".strip()

instructions_format = {
    "markdown": "To write to a file, use a code block with the language tag: `save <path>`",
}

instructions_append = """
Append the given content to a file.
""".strip()

instructions_format_append = {
    "markdown": """
Use a code block with the language tag: `append <path>`
to append the code block content to the file at the given path.""".strip(),
}


def examples(tool_format):
    return f"""
> User: write a hello world script to hello.py
> Assistant:
{ToolUse("save", ["hello.py"], 'print("Hello world")').to_output(tool_format)}
> System: Saved to `hello.py`
> User: make it all-caps
> Assistant:
{ToolUse("save", ["hello.py"], 'print("HELLO WORLD")').to_output(tool_format)}
> System: Saved to `hello.py`
""".strip()


def examples_append(tool_format):
    return f"""
> User: append a print "Hello world" to hello.py
> Assistant:
{ToolUse("append", ["hello.py"], 'print("Hello world")').to_output(tool_format)}
> System: Appended to `hello.py`
""".strip()


def _read_text_safe(path: Path) -> str | None:
    """Read file text, returning None when the file is missing, unreadable, or not UTF-8 text."""
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, PermissionError, OSError):
        return None


def _is_non_regular(path: Path) -> bool:
    """True if path exists but is not a regular file (FIFO, device, directory).

    Checked in the session workspace, the same place the preview and write use.
    """
    path = resolve_in_workspace(path)
    return path.exists() and not path.is_file()


def _get_preview_lang(path: Path) -> str | None:
    """Use diff highlighting only when the existing file can be previewed as text."""
    path = resolve_in_workspace(path)
    if not path.exists():
        return None
    return "diff" if _read_text_safe(path) is not None else None


@dataclass(frozen=True)
class _SaveBaseline:
    resolved: Path
    identity: tuple[int, int] | None
    content: bytes | None

    @classmethod
    def capture(cls, path: Path) -> "_SaveBaseline":
        resolved = resolve_in_workspace(path)
        try:
            stat = resolved.stat()
        except FileNotFoundError:
            return cls(resolved, None, None)
        if not resolved.is_file():
            raise ValueError(f"Cannot save to {path}: not a regular file")
        return cls(resolved, (stat.st_dev, stat.st_ino), resolved.read_bytes())

    def validate(self, path: Path) -> None:
        try:
            current = self.capture(path)
        except OSError as err:
            raise ValueError(
                f"Save aborted: {path} changed or cannot be verified; preview and retry."
            ) from err
        if current != self:
            raise ValueError(
                f"Save aborted: {path} changed since preview; preview and retry."
            )

    def preview(self, content: str, path: Path | None) -> str | None:
        assert path
        # An edited replacement must not silently rebase the original approval.
        self.validate(path)
        if self.content is None:
            return content
        try:
            current = self.content.decode("utf-8")
        except UnicodeDecodeError:
            return content
        current = current.replace("\r\n", "\n").replace("\r", "\n")
        diff = Patch(current, content).diff_minimal()
        return diff if diff.strip() else None


def preview_save(content: str, path: Path | None) -> str | None:
    """Prepare preview content for save operation."""
    assert path
    path = resolve_in_workspace(path)
    if path.exists():
        current = _read_text_safe(path)
        if current is None:
            return content  # can't diff binary files, show full content
        p = Patch(current, content)
        diff_str = p.diff_minimal()
        return diff_str if diff_str.strip() else None
    return content


def preview_append(content: str, path: Path | None) -> str | None:
    """Prepare preview content for append operation."""
    assert path
    path = resolve_in_workspace(path)
    if path.exists():
        current = _read_text_safe(path)
        if current is None:
            return content  # can't diff binary files, show new content only
        if not current.endswith("\n"):
            current += "\n"
    else:
        current = ""
    new = current + content
    return preview_save(new, path)


# Regex for detecting placeholder lines like "# ... rest of content" or "// ... content here"
re_placeholder = re.compile(r"^\s*(#|//|\"{3})\s*\.{3}.*$", re.MULTILINE)


def check_for_placeholders(content: str) -> bool:
    """Check if content contains placeholder lines."""
    return bool(re_placeholder.search(content))


def execute_save_impl(
    content: str, path: Path | None, *, baseline: _SaveBaseline | None = None
) -> Generator[Message, None, None]:
    """Actual save implementation."""
    from ..hooks import HookType, trigger_hook

    assert path
    path_display = path
    if baseline is not None:
        baseline.validate(path_display)

    # Print full path to give agent feedback about where exactly the file is saved
    path = resolve_in_workspace(path)

    # Path traversal protection: validate relative paths stay within cwd
    # Absolute paths are intentional and allowed, relative paths should not escape cwd
    if not path_display.is_absolute():
        cwd = current_workspace()
        try:
            path.relative_to(cwd)
        except ValueError as err:
            raise ValueError(
                f"Path traversal detected: {path_display} resolves to {path} "
                f"which is outside current directory {cwd}"
            ) from err

    # Re-check at use time: the target may have been swapped for a FIFO while
    # the confirmation prompt was pending.
    if _is_non_regular(path):
        yield Message("system", f"Cannot save to {path_display}: not a regular file")
        return

    # Trigger pre-save hooks (file.save.pre)
    if pre_save_msgs := trigger_hook(
        HookType.FILE_SAVE_PRE,
        log=None,
        workspace=None,
        path=path,
        content=content,
    ):
        yield from pre_save_msgs

    if baseline is not None:
        baseline.validate(path_display)

    # Preserve an explicitly empty file; nonempty text keeps its final newline.
    if content and not content.endswith("\n"):
        content += "\n"

    # Check if file exists and store original content for comparison
    # Note: User already confirmed via execute_with_confirmation() with diff preview
    overwrite = path.exists()
    original_content = _read_text_safe(path) if overwrite else None

    # Check if folder exists
    missing_parent_created = False
    if not path.parent.exists():
        if not confirm(f"Folder {path_display.parent} doesn't exist, create it?"):
            yield Message(
                "system", "Save aborted: user refused to create a missing folder."
            )
            return
        if baseline is not None:
            baseline.validate(path_display)
        path.parent.mkdir(parents=True)
        missing_parent_created = True

    # Final guard: re-check immediately before open to close the TOCTOU window.
    # The earlier check at the top of this block runs before hooks and confirms,
    # leaving a gap where a FIFO could be swapped in.
    if _is_non_regular(path):
        yield Message("system", f"Cannot save to {path_display}: not a regular file")
        return

    if baseline is not None:
        baseline.validate(path_display)

    # Preserve an existing text file's line endings before truncating it.
    newline = file_newline(path) if original_content else ""
    if original_content:
        content = content.replace("\r\n", "\n")
    # Validate UTF-8 before staging the replacement.
    try:
        content.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(
            f"Cannot save to {path_display}: content is not encodable as UTF-8 "
            f"at character {e.start}."
        ) from None
    write_text_preserving_original(path, content, newline=newline)

    # Trigger post-save hooks (file.save.post)
    if post_save_msgs := trigger_hook(
        HookType.FILE_SAVE_POST,
        log=None,
        workspace=None,
        path=path,
        content=content,
        created=not overwrite,
    ):
        yield from post_save_msgs

    # Check if this was an inefficient overwrite (minimal changes)
    hint = ""
    if overwrite and original_content:
        try:
            # Calculate how much actually changed
            p = Patch(original_content, content)
            diff = p.diff_minimal(strip_context=True)

            # Count changed lines vs total lines
            changed_lines = len(
                [line for line in diff.split("\n") if line.startswith(("+", "-"))]
            )
            total_lines = len(content.split("\n"))

            # Emit hint if changes are minimal relative to file size
            # Show hint if: (< 30% changed AND > 10 lines) OR (< 5 lines changed AND > 10 lines)
            if total_lines > 10 and (
                changed_lines < total_lines * 0.3 or changed_lines < 5
            ):
                hint = "\n💡 Hint: This save barely changed the file. Consider using the patch tool for small modifications to be more efficient."
        except Exception:
            # If diff calculation fails, don't emit hint
            pass

    yield Message(
        "system",
        f"Saved to {path_with_tilde(path_display)}"
        + (" (overwritten)" if overwrite else "")
        + (" (created missing folder)" if missing_parent_created else "")
        + hint,
    )


def execute_append_impl(
    content: str, path: Path | None
) -> Generator[Message, None, None]:
    """Append with save hooks: PRE receives the request, POST the written chunk."""
    from ..hooks import HookType, trigger_hook

    assert path
    path_display = path
    path = resolve_in_workspace(path)

    # Path traversal protection: validate relative paths stay within cwd
    # (matches the same check in execute_save_impl)
    if not path_display.is_absolute():
        cwd = current_workspace()
        try:
            path.relative_to(cwd)
        except ValueError as err:
            raise ValueError(
                f"Path traversal detected: {path_display} resolves to {path} "
                f"which is outside current directory {cwd}"
            ) from err

    # Re-check at use time: the target may have been swapped for a FIFO while
    # the confirmation prompt was pending.
    if _is_non_regular(path):
        yield Message("system", f"Cannot append to {path_display}: not a regular file")
        return

    # Remember initial existence before confirmations or hooks can create the file.
    created = not path.exists()

    # Check if folder exists first
    if not path.parent.exists():
        if not confirm(f"Folder {path_display.parent} doesn't exist, create it?"):
            yield Message(
                "system", "Append aborted: user refused to create a missing folder."
            )
            return
        path.parent.mkdir(parents=True)

    if created:
        if not confirm(f"File {path_display} doesn't exist, create it?"):
            yield Message(
                "system",
                "Append aborted: user refused to create the missing destination file.",
            )
            return
        # The target can appear while this second confirmation is pending.
        if _is_non_regular(path):
            yield Message(
                "system", f"Cannot append to {path_display}: not a regular file"
            )
            return

    # Like save, PRE receives the requested content before newline normalization.
    yield from trigger_hook(
        HookType.FILE_SAVE_PRE,
        log=None,
        workspace=None,
        path=path,
        content=content,
    )

    # Hooks may have replaced the destination; reject it before reading as well
    # as before opening for append.
    if _is_non_regular(path):
        yield Message("system", f"Cannot append to {path_display}: not a regular file")
        return

    # Ensure content ends with newline
    if not content.endswith("\n"):
        content += "\n"

    # Decide the separator and line ending from raw bytes: a non-UTF-8 file is
    # not empty, and a CRLF file must not get LF lines appended.
    try:
        before_bytes = path.read_bytes() if path.exists() else b""
    except OSError as err:
        yield Message(
            "system",
            f"Append aborted: cannot inspect {path_display}: {err}",
            metadata={"tool_status": "failed"},
        )
        return
    newline = detect_newline(before_bytes) if before_bytes else ""
    if before_bytes:
        content = content.replace("\r\n", "\n")
    if before_bytes and not before_bytes.endswith(b"\n"):
        content = "\n" + content

    # Hooks may have replaced the destination; do not open a FIFO or device.
    if _is_non_regular(path):
        yield Message("system", f"Cannot append to {path_display}: not a regular file")
        return

    file_history.before_write(path)
    try:
        with open(path, "a", encoding="utf-8", newline=newline) as f:
            f.write(content)
    except BaseException:
        file_history.forget(path)
        raise
    file_history.after_write(path)

    # POST receives only the appended chunk, including any inserted separator,
    # before the text stream translates newlines (not the whole resulting file).
    yield from trigger_hook(
        HookType.FILE_SAVE_POST,
        log=None,
        workspace=None,
        path=path,
        content=content,
        created=created,
    )
    yield Message("system", f"Appended to {path_with_tilde(path_display)}")


def _validate_and_execute(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
    operation: Literal["save", "append"],
) -> Generator[Message, None, None]:
    """Common validation and execution logic for save and append operations."""
    # Get content from kwargs if available (tool format), otherwise use code (markdown format)
    content = kwargs.get("content") if kwargs else None
    if content is None:
        content = code

    # Empty saves deliberately create/truncate zero-byte files. Empty appends
    # remain rejected rather than unexpectedly adding a newline.
    if not isinstance(content, str) or (operation == "append" and not content):
        yield Message("system", "No content provided")
        return

    # Use content instead of code for the rest of the function
    code = content

    if check_for_placeholders(code):
        action = "Save" if operation == "save" else "Append"
        yield Message(
            "system",
            f"{action} aborted: Content contains placeholder lines (e.g. '# ...' or '// ...'). "
            "Please provide the complete content"
            + (
                ""
                if operation == "append"
                else " or use the patch tool for partial changes"
            )
            + ".",
        )
        return

    path = get_path(code, args, kwargs)
    if not path:
        yield Message("system", "No path provided")
        return

    # Opening a FIFO or device blocks (the preview reads it before the user is
    # even asked), so refuse anything that exists but is not a regular file.
    if _is_non_regular(path):
        yield Message("system", f"Cannot {operation} to {path}: not a regular file")
        return

    preview_lang = _get_preview_lang(path)
    confirm_msg = f"Save to {path}?" if operation == "save" else f"Append to {path}?"
    execute_fn: Callable[[str, Path | None], Generator[Message, None, None]] = (
        execute_save_impl if operation == "save" else execute_append_impl
    )
    preview_fn = preview_save if operation == "save" else preview_append
    if operation == "save":
        try:
            baseline = _SaveBaseline.capture(path)
        except OSError as err:
            yield Message(
                "system",
                f"Cannot preview save to {path}: {err}",
                metadata={"tool_status": "failed"},
            )
            return

        def save_confirmed(
            content: str, destination: Path | None
        ) -> Generator[Message, None, None]:
            yield from execute_save_impl(content, destination, baseline=baseline)

        execute_fn = save_confirmed
        preview_fn = baseline.preview

    yield from execute_with_confirmation(
        code,
        args,
        kwargs,
        execute_fn=execute_fn,
        get_path_fn=get_path,
        preview_fn=preview_fn,
        preview_lang=preview_lang,
        confirm_msg=confirm_msg,
        allow_edit=True,
    )


def execute_save(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Save code to a file."""
    yield from _validate_and_execute(code, args, kwargs, "save")


def execute_append(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Append code to a file."""
    yield from _validate_and_execute(code, args, kwargs, "append")


tool_save = ToolSpec(
    name="save",
    desc="Write text to file",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_save,
    block_types=["save"],
    parameters=[
        Parameter(
            name="path",
            type="string",
            description="The path of the file",
            required=True,
        ),
        Parameter(
            name="content",
            type="string",
            description="The content to save",
            required=True,
        ),
    ],
    hints=frozenset({"file-ops", "destructive"}),
)
__doc__ = tool_save.get_doc(__doc__)

tool_append = ToolSpec(
    name="append",
    desc="Append text to file",
    instructions=instructions_append,
    instructions_format=instructions_format_append,
    examples=examples_append,
    execute=execute_append,
    block_types=["append"],
    parameters=[
        Parameter(
            name="path",
            type="string",
            description="The path of the file",
            required=True,
        ),
        Parameter(
            name="content",
            type="string",
            description="The content to append",
            required=True,
        ),
    ],
    hints=frozenset({"file-ops", "destructive"}),
)
__doc__ = tool_append.get_doc(__doc__)
