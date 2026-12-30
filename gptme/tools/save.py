"""
Gives the assistant the ability to save whole files, or append to them.
"""

import codecs
import os
import re
import stat as stat_module
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from ..hooks import ConfirmAction, get_confirmation
from ..hooks.confirm import declined_message
from ..message import Message
from ..util import file_history, path_with_tilde
from ..util.ask_execute import execute_with_confirmation
from ..util.file_write import write_text_preserving_original
from ..util.workspace import (
    check_not_conversation_config,
    current_workspace,
    resolve_in_workspace,
)
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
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


def _read_tail_text(path: Path) -> str | None:
    """Read the end of a file as text, or None when it is unreadable or not UTF-8.

    An append only changes the end of the file, so its preview does not need the
    rest. Files up to ``_APPEND_TAIL_BYTES`` are read whole; from a longer one the
    first, probably cut, line is dropped.
    """
    try:
        with path.open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            start = max(0, size - _APPEND_TAIL_BYTES)
            f.seek(start)
            data = f.read(_APPEND_TAIL_BYTES)
        if start:
            _, newline, rest = data.partition(b"\n")
            if newline and rest:
                data = rest
            else:
                # One long line: only skip a character cut in half.
                while data and data[0] & 0xC0 == 0x80:
                    data = data[1:]
        text = data.decode("utf-8")
    except (UnicodeDecodeError, OSError):
        return None
    return text.replace("\r\n", "\n").replace("\r", "\n")


# UTF-32-LE starts with the mark of UTF-16-LE, so it has to come first.
_WIDE_ENCODINGS = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)


# FAT counts time in steps of two seconds, and some network drives do too. A file
# changed this recently can change again and keep its times.
_SETTLED_SECONDS = 3


@dataclass(frozen=True)
class _AppendTarget:
    """What append has to know about a file before it adds to it."""

    # Device, inode, size and times: tells whether the file changed since.
    # None if they can't tell, because the file is new or was changed just now.
    stamp: tuple[int, ...] | None = None
    # As ``detect_newline`` on the whole content; "" for a new or empty file.
    newline: str = ""
    last_line_ended: bool = True
    # The codec if the file starts with the mark of UTF-16 or UTF-32.
    wide_codec: str | None = None
    is_utf8: bool = True

    @classmethod
    def inspect(
        cls, path: Path, seen: "_AppendTarget | None" = None
    ) -> "_AppendTarget":
        """Read the file once, in chunks, or not at all if it is still as ``seen``."""
        try:
            f = os.fdopen(_open_without_waiting(path), "rb")
        except FileNotFoundError:
            return cls()
        with f:
            stat = os.fstat(f.fileno())
            if not stat_module.S_ISREG(stat.st_mode):
                raise OSError("not a regular file")
            stamp: tuple[int, ...] | None = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
            if time.time() - max(stat.st_mtime, stat.st_ctime) < _SETTLED_SECONDS:
                stamp = None
            if seen and stamp and seen.stamp == stamp:
                return seen

            start = f.read(4)
            for bom, codec in _WIDE_ENCODINGS:
                if start.startswith(bom):
                    return cls(stamp, wide_codec=codec)
            f.seek(0)

            crlf = lf = 0
            last = b""
            is_utf8 = True
            decoder = codecs.getincrementaldecoder("utf-8")()
            while chunk := f.read(_READ_CHUNK_BYTES):
                lf += chunk.count(b"\n")
                crlf += chunk.count(b"\r\n")
                if last == b"\r" and chunk.startswith(b"\n"):
                    crlf += 1
                last = chunk[-1:]
                if is_utf8:
                    is_utf8 = _decodes(decoder, chunk)
            is_utf8 = is_utf8 and _decodes(decoder, b"", final=True)
        if not last:
            return cls(stamp)
        newline = "\r\n" if crlf and crlf >= lf - crlf else "\n"
        return cls(stamp, newline, last == b"\n", is_utf8=is_utf8)

    def encoding_conflict(self, content: str) -> str | None:
        """Why ``content``, written as UTF-8, would garble the end of this file.

        A CSV from a bank or from Excel is often Windows-1252: a UTF-8 "ä" added to
        it shows up as "Ã¤" in every program that opens the file. Plain ASCII is the
        same in both, so it can still be added. In UTF-16 and UTF-32 no text is.
        """
        if self.wide_codec:
            return f"is {self.wide_codec.upper()} text (encoding='{self.wide_codec}')"
        if not self.is_utf8 and not content.isascii():
            return "is not valid UTF-8 (older programs often write Windows-1252)"
        return None


def _open_without_waiting(path: Path) -> int:
    """Opening a FIFO waits for a writer, and a file can be swapped for one."""
    # Windows has no O_NONBLOCK, and changes line endings without O_BINARY.
    flags = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    return os.open(path, os.O_RDONLY | flags)


def _decodes(
    decoder: codecs.IncrementalDecoder, data: bytes, final: bool = False
) -> bool:
    try:
        decoder.decode(data, final)
    except UnicodeDecodeError:
        return False
    return True


def _inspect_for_append(
    path: Path, path_display: Path, content: str, seen: _AppendTarget | None = None
) -> _AppendTarget | Message:
    """Inspect the file at ``path``, or say why ``content`` can't be added to it."""
    try:
        target = _AppendTarget.inspect(path, seen)
    except OSError as err:
        return Message(
            "system",
            f"Append aborted: cannot inspect {path_display}: {err}",
            metadata={"tool_status": "failed"},
        )
    if conflict := target.encoding_conflict(content):
        return Message(
            "system",
            f"Append aborted: {path_display} {conflict}, and append writes UTF-8, "
            "which would garble the new text. The file is unchanged. Find out its "
            "encoding and line endings and add the text with those instead, e.g. "
            "with Python's open(path, 'a', encoding=..., newline='').",
            metadata={"tool_status": "failed"},
        )
    return target


def _resolve_writable(path_display: Path) -> Path:
    """Resolve a path that save and append may write, or raise ValueError."""
    path = resolve_in_workspace(path_display)
    check_not_conversation_config(path)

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
    return path


def _is_non_regular(path: Path) -> bool:
    """True if path exists but is not a regular file (FIFO, device, directory).

    Checked in the session workspace, the same place the preview and write use.
    """
    path = resolve_in_workspace(path)
    return path.exists() and not path.is_file()


def _get_preview_lang(
    path: Path, read: Callable[[Path], str | None] = _read_text_safe
) -> str | None:
    """Use diff highlighting only when the existing file can be previewed as text."""
    path = resolve_in_workspace(path)
    if not path.exists():
        return None
    return "diff" if read(path) is not None else None


def _refuse_other_encoding(path: Path, content: str) -> Message | None:
    """Refuse to replace an existing file that is not UTF-8 with UTF-8 text.

    The model may have read it through a guessed encoding (see
    ``util.text_encoding``). Saving that text would make every wrong letter, and
    the change of encoding, permanent. Emptying the file garbles nothing.
    """
    resolved = resolve_in_workspace(path)
    if not content or not resolved.is_file():
        return None
    try:
        resolved.read_bytes().decode("utf-8")
    except UnicodeDecodeError as e:
        return Message(
            "system",
            f"Save aborted: {path} is not valid UTF-8 (byte 0x{e.object[e.start]:02x} "
            f"at offset {e.start}), and save writes UTF-8, which would change its "
            "encoding and could garble its text for good. The file is unchanged. Find "
            "out its encoding and line endings and write it with those instead, e.g. "
            "with Python's Path(path).write_bytes(text.encode(encoding)), or save to a "
            "new path.",
            metadata={"tool_status": "failed"},
        )
    except OSError:
        return None  # reported where the file is read for the preview or written
    return None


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


# A longer file gets no diff on the web approval card: computing one could hold up
# the reply, and the card still shows the full new content.
_PENDING_DIFF_MAX_BYTES = 100_000


def preview_pending_save(call: ToolUse, path: Path) -> str | None:
    """What a ``save`` waiting for approval changes in the file at ``path``.

    The terminal shows this diff before it asks (see ``preview_save``). A
    server registers the call before running it, so it asks for the diff here.
    None when there is nothing to compare: a new file, content that is missing or
    not text, or a file too large to diff quickly.
    """
    content = (call.kwargs or {}).get("content", call.content)
    if not isinstance(content, str) or len(content) > _PENDING_DIFF_MAX_BYTES:
        return None
    if not path.is_file() or path.stat().st_size > _PENDING_DIFF_MAX_BYTES:
        return None
    if _read_text_safe(path) is None:
        return None
    return preview_save(content, path)


def preview_append(content: str, path: Path | None) -> str | None:
    """Prepare preview content for append operation."""
    assert path
    path = resolve_in_workspace(path)
    if not path.exists():
        return content
    current = _read_tail_text(path)
    if current is None:
        return content  # can't diff binary files, show new content only
    new = current if not current or current.endswith("\n") else current + "\n"
    diff_str = Patch(current, new + content).diff_minimal()
    return diff_str if diff_str.strip() else None


# How much of the end of a file an append preview reads.
_APPEND_TAIL_BYTES = 64 * 1024
_READ_CHUNK_BYTES = 1024 * 1024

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
    path = _resolve_writable(path)

    # Re-check at use time: the target may have been swapped for a FIFO while
    # the confirmation prompt was pending.
    if _is_non_regular(path):
        yield Message("system", f"Cannot save to {path_display}: not a regular file")
        return

    # Again at use time: the content can be edited while the prompt is pending.
    if refusal := _refuse_other_encoding(path_display, content):
        yield refusal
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
        answer = get_confirmation(
            preview=f"Folder {path_display.parent} doesn't exist, create it?"
        )
        if answer.action != ConfirmAction.CONFIRM:
            yield declined_message(answer)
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
    content: str, path: Path | None, *, seen: _AppendTarget | None = None
) -> Generator[Message, None, None]:
    """Append with save hooks: PRE receives the request, POST the written chunk."""
    from ..hooks import HookType, trigger_hook

    assert path
    path_display = path
    path = _resolve_writable(path)

    # Re-check at use time: the target may have been swapped for a FIFO while
    # the confirmation prompt was pending.
    if _is_non_regular(path):
        yield Message("system", f"Cannot append to {path_display}: not a regular file")
        return

    # Remember initial existence before confirmations or hooks can create the file.
    created = not path.exists()

    # Check if folder exists first
    if not path.parent.exists():
        answer = get_confirmation(
            preview=f"Folder {path_display.parent} doesn't exist, create it?"
        )
        if answer.action != ConfirmAction.CONFIRM:
            yield declined_message(answer)
            return
        path.parent.mkdir(parents=True)

    if created:
        answer = get_confirmation(
            preview=f"File {path_display} doesn't exist, create it?"
        )
        if answer.action != ConfirmAction.CONFIRM:
            yield declined_message(answer)
            return
        # The target can appear while this second confirmation is pending.
        if _is_non_regular(path):
            yield Message(
                "system", f"Cannot append to {path_display}: not a regular file"
            )
            return

    # Refuse before a hook acts on an append that won't happen.
    target = _inspect_for_append(path, path_display, content, seen)
    if isinstance(target, Message):
        yield target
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

    # Again, because a hook may have changed the file. The separator and line ending
    # come from raw bytes: a non-UTF-8 file is not empty, and a CRLF file must not
    # get LF lines appended.
    target = _inspect_for_append(path, path_display, content, target)
    if isinstance(target, Message):
        yield target
        return
    if target.newline:
        content = content.replace("\r\n", "\n")
    if not target.last_line_ended:
        content = "\n" + content

    # Hooks may have replaced the destination; do not open a FIFO or device.
    if _is_non_regular(path):
        yield Message("system", f"Cannot append to {path_display}: not a regular file")
        return

    file_history.before_write(path)
    try:
        with open(path, "a", encoding="utf-8", newline=target.newline) as f:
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

    if operation == "append":
        # Before the checks and the preview below read the file.
        try:
            _resolve_writable(path)
        except ValueError as err:
            yield Message(
                "system",
                f"Append aborted: {err}",
                metadata={"tool_status": "failed"},
            )
            return

    # Opening a FIFO or device blocks (the preview reads it before the user is
    # even asked), so refuse anything that exists but is not a regular file.
    if _is_non_regular(path):
        yield Message("system", f"Cannot {operation} to {path}: not a regular file")
        return

    # Before anybody is asked to approve it.
    if operation == "save" and (refusal := _refuse_other_encoding(path, code)):
        yield refusal
        return

    preview_lang = _get_preview_lang(
        path, _read_text_safe if operation == "save" else _read_tail_text
    )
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
    else:
        # Before anybody is asked to approve it.
        target = _inspect_for_append(resolve_in_workspace(path), path, code)
        if isinstance(target, Message):
            yield target
            return
        execute_fn = partial(execute_append_impl, seen=target)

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
