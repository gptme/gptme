"""
Read the contents of one or more files, or list the contents of a directory.

Provides a sandboxed file reading capability that works without shell access.
Useful for restricted tool sets (e.g., ``--tools read,patch,save``).

Multiple paths can be passed in the code block (one per line) to read several
files in a single tool call, reducing roundtrips when exploring a codebase.
"""

import codecs
import os
from collections.abc import Generator
from pathlib import Path

from ..message import Message
from ..util.context import md_codeblock
from ..util.context_savings import record_context_savings
from ..util.documents import (
    DocumentError,
    attached_scan_note,
    document_to_text,
    is_document,
)
from ..util.output_storage import save_large_output
from ..util.text_encoding import (
    ENCODING_NAMES,
    encoding_note,
    guess_text,
    is_garbled_utf8,
)
from ..util.tokens import len_tokens
from ..util.workspace import current_workspace, resolve_in_workspace
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
)
from .pruner import plan_tool_output_prune

instructions = """
Read current file contents with line numbers, or list immediate directory entries.
Paths may be relative or absolute. PDF, Word, Excel and PowerPoint files are read as
their extracted text (by page, sheet or slide). For files over 1 MiB, supply start_line/end_line
and paginate from the next unseen line. Large-file ranges cannot support
hashline_edit; use patch or save instead.
""".strip()

instructions_format = {
    "markdown": (
        "Use a code block with the language tag: `read <path>` to read a file. "
        "For multiple files, place one path per line inside the code block; "
        "blank lines and # comments are skipped. Line ranges apply to single files only."
    ),
}


def examples(tool_format):
    batch_paths = "hello.py\ngoodbye.py"
    return f"""
> User: read hello.py
> Assistant:
{ToolUse("read", ["hello.py"], "").to_output(tool_format)}
> System: ```hello.py
>    1\tprint("Hello world")
>    2\tprint("Goodbye world")
> ```

> User: read both source files
> Assistant:
{ToolUse("read", [], batch_paths).to_output(tool_format)}
> System: ```hello.py
>    1\tprint("Hello world")
> ```
> ```goodbye.py
>    1\tprint("Goodbye world")
> ```
""".strip()


def _get_read_paths(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> list[Path]:
    """Extract one or more file paths from args or kwargs.

    The kwargs and args entry points always carry a single path (tool-format
    callers and CLI invocations). The markdown code-block entry point may
    contain multiple newline-separated paths for batch reading.

    A call that names nothing at all means the working directory: models make
    one to look around, and asking the user to approve "{}" helps nobody.
    """
    if kwargs and kwargs.get("path"):
        return [Path(kwargs["path"]).expanduser()]
    if args:
        return [Path(" ".join(args)).expanduser()]
    if code and code.strip():
        paths = [
            Path(line.strip()).expanduser()
            for line in code.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        return paths
    if kwargs and ("start_line" in kwargs or "end_line" in kwargs):
        return []  # lines of a file whose name is missing
    return [Path(".")]


_MAX_DIR_ENTRIES = 100
# Files above this size are never loaded whole: a whole-file read needs an
# explicit line range, which is streamed and capped at the same size.
_MAX_READ_BYTES = 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_READ_ROOT_ENV = "GPTME_READ_ROOT"


def _configured_read_root() -> tuple[Path | None, str | None]:
    """Return the optional root that confines every read-tool path.

    The normal read tool remains unrestricted for backwards compatibility.
    Security-sensitive child sessions can opt into confinement by setting
    ``GPTME_READ_ROOT`` to an absolute directory.  Invalid configuration fails
    closed rather than silently widening access.
    """
    value = os.environ.get(_READ_ROOT_ENV)
    if not value:
        return None, None
    configured = Path(value).expanduser()
    if not configured.is_absolute():
        return None, f"{_READ_ROOT_ENV} must be an absolute path: {value!r}"
    try:
        root = configured.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        return None, f"Invalid {_READ_ROOT_ENV} {value!r}: {exc}"
    if not root.is_dir():
        return None, f"{_READ_ROOT_ENV} is not a directory: {root}"
    return root, None


def _list_directory(path: Path) -> Generator[Message, None, None]:
    """List directory contents in a tree-like format."""
    try:
        entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError:
        yield Message("system", f"Permission denied: {path}")
        return

    if not entries:
        yield Message("system", md_codeblock(str(path), "(empty directory)"))
        return

    lines = []
    truncated = len(entries) > _MAX_DIR_ENTRIES
    for entry in entries[:_MAX_DIR_ENTRIES]:
        name = entry.name + ("/" if entry.is_dir() else "")
        lines.append(name)

    if truncated:
        lines.append(f"... and {len(entries) - _MAX_DIR_ENTRIES} more entries")

    summary = f"{len(entries)} entries"
    yield Message(
        "system",
        md_codeblock(f"{path} ({summary})", "\n".join(lines)),
    )


def _read_text_bounded(path: Path) -> str | None:
    """Return UTF-8 text up to the read limit, or ``None`` if it exceeds it."""
    with path.open("rb") as f:
        data = f.read(_MAX_READ_BYTES + 1)
    if len(data) > _MAX_READ_BYTES:
        return None
    # Match base.read_text_lf() so snapshots remain byte-for-byte comparable
    # with hashline_edit's later read. A lone "\r" is kept: it is still a line
    # boundary for numbering (str.splitlines), but must survive an edit.
    return data.decode("utf-8").replace("\r\n", "\n")


def _cap_lines(lines: list[str], start_idx: int) -> tuple[list[str], bool]:
    """Keep the leading lines that fit the read limit with their line numbers."""
    content_bytes = 0
    for i, line in enumerate(lines):
        content_bytes += len(line.encode())
        # All numbers are padded to the last one; tab and newline are the other two.
        width = len(str(start_idx + i + 1))
        if content_bytes + (i + 1) * (width + 2) - 1 > _MAX_READ_BYTES:
            return lines[:i], True
    return lines, False


def _mark_invalid(error: UnicodeError) -> tuple[str, int]:
    """Decode what is no character to the first of the escapes for single bytes."""
    if not isinstance(error, UnicodeDecodeError):
        raise error
    return "\udc80", error.end


_MARK_INVALID = "gptme.mark_invalid"
codecs.register_error(_MARK_INVALID, _mark_invalid)


def _read_line_range(
    path: Path, start_idx: int, end_line: int | None, codec: str = "utf-8"
) -> tuple[list[str], int, bool, bool, bool]:
    """Stream lines ``start_idx:end_line`` with bounded input and output.

    Line boundaries match ``str.splitlines()`` on the full content. Reading
    stops as soon as ``end_line`` or the output byte cap is reached, so neither
    a huge physical line nor the unselected remainder is buffered. The byte cap
    includes rendered line-number prefixes and separators. Invalid bytes
    inside selected lines are shown as U+FFFD and reported.
    Returns (selected, total, truncated, total_exact, has_invalid_utf8).
    """
    selected: list[str] = []
    selected_content_bytes = 0
    total = 0
    has_invalid_utf8 = False
    pending: list[str] = []
    pending_bytes = 0
    line_has_content = False
    skip_lf = False
    separators = "\n\v\f\r\x1c\x1d\x1e\x85\u2028\u2029"

    def rendered_size(content_bytes: int, count: int, last_line_no: int) -> int:
        """Bytes used by numbered lines, including tabs and joining newlines."""
        if count == 0:
            return 0
        width = len(str(last_line_no))
        return content_bytes + count * (width + 1) + (count - 1)

    def consume() -> tuple[bool, bool]:
        """Consume one logical line; return (stop, truncated)."""
        nonlocal selected_content_bytes, total, has_invalid_utf8, pending_bytes
        nonlocal line_has_content
        if total >= start_idx:
            count = len(selected) + 1
            if (
                rendered_size(selected_content_bytes + pending_bytes, count, total + 1)
                > _MAX_READ_BYTES
            ):
                return True, True
            line = "".join(pending)
            if any("\udc80" <= char <= "\udcff" for char in line):
                has_invalid_utf8 = True
                line = "".join(
                    "�" if "\udc80" <= char <= "\udcff" else char for char in line
                )
            selected.append(line)
            selected_content_bytes += pending_bytes
        total += 1
        pending.clear()
        pending_bytes = 0
        line_has_content = False
        return end_line is not None and total >= end_line, False

    def process(text: str) -> tuple[bool, bool]:
        """Process decoded text; return (stop, truncated)."""
        nonlocal pending_bytes, line_has_content, skip_lf
        for char in text:
            if skip_lf:
                skip_lf = False
                if char == "\n":
                    continue
            if char in separators:
                stop, truncated = consume()
                if stop:
                    return stop, truncated
                skip_lf = char == "\r"
                continue
            line_has_content = True
            if total >= start_idx:
                char_bytes = (
                    3 if "\udc80" <= char <= "\udcff" else len(char.encode("utf-8"))
                )
                count = len(selected) + 1
                if (
                    rendered_size(
                        selected_content_bytes + pending_bytes + char_bytes,
                        count,
                        total + 1,
                    )
                    > _MAX_READ_BYTES
                ):
                    return True, True
                pending.append(char)
                pending_bytes += char_bytes
        return False, False

    # In UTF-16, not every byte that can't be decoded has an escape.
    errors = _MARK_INVALID if codec == "utf-16" else "surrogateescape"
    decoder = codecs.getincrementaldecoder(codec)(errors=errors)
    with path.open("rb") as f:
        while chunk := f.read(_READ_CHUNK_BYTES):
            stop, truncated = process(decoder.decode(chunk))
            if stop:
                return selected, total, truncated, False, has_invalid_utf8
        stop, truncated = process(decoder.decode(b"", final=True))
        if stop:
            return selected, total, truncated, False, has_invalid_utf8

    if line_has_content:
        stop, truncated = consume()
        if stop:
            return selected, total, truncated, False, has_invalid_utf8
    return selected, total, False, True, has_invalid_utf8


_IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".heic", ".heif"}
)


def _image_hint(path: Path) -> str:
    """Point at the vision tool when a picture is read as text and vision is loaded."""
    if path.suffix.lower() not in _IMAGE_SUFFIXES:
        return ""
    from . import has_tool

    if not has_tool("vision"):
        return ""
    return " (an image: look at it with `view_image` from the vision tool)"


def _current_logdir() -> Path | None:
    from ..logmanager import LogManager

    manager = LogManager.get_current_log()
    return manager.logdir if manager and manager.logdir else None


def _read_one(
    path: Path,
    start_line: int = 1,
    end_line: int | None = None,
) -> Generator[Message, None, None]:
    """Read a single file or directory and yield messages with the result."""
    # Path traversal protection: relative paths stay within cwd. A caller may
    # additionally confine *all* reads (including absolute paths and symlink
    # targets) by setting GPTME_READ_ROOT for the session. In that mode, resolve
    # relative paths from the configured root so the process can run from a
    # separate, trusted directory without loading project configuration from the
    # untrusted readable tree.
    path_display = path
    read_root, read_root_error = _configured_read_root()
    if read_root_error is not None:
        yield Message("system", f"Read denied: {read_root_error}")
        return
    try:
        expanded_path = path.expanduser()
        if read_root is not None and not expanded_path.is_absolute():
            path = (read_root / expanded_path).resolve()
        else:
            path = resolve_in_workspace(expanded_path)
    except (RuntimeError, OSError, ValueError) as exc:
        # e.g. a symlink loop, or a NUL byte in the path (ValueError: embedded
        # null byte): report it for this path only, so later paths in a batch
        # are still read.
        yield Message("system", f"Cannot resolve path {path_display}: {exc}")
        return
    containment_root = read_root or (
        current_workspace() if not path_display.is_absolute() else None
    )
    if containment_root is not None:
        try:
            path.relative_to(containment_root)
        except ValueError:
            label = (
                "configured read root" if read_root is not None else "current directory"
            )
            yield Message(
                "system",
                f"Path traversal detected: {path_display} resolves to {path} "
                f"which is outside {label} {containment_root}",
            )
            return

    try:
        exists = path.exists()
        is_dir = exists and path.is_dir()
        is_file = exists and not is_dir and path.is_file()
    except (OSError, ValueError) as exc:
        # e.g. ENAMETOOLONG for an over-long path component: report it for this
        # path only, so later paths in a batch are still read.
        yield Message("system", f"Cannot access path {path_display}: {exc}")
        return

    if not exists:
        yield Message("system", f"File not found: {path}")
        return

    if is_dir:
        yield from _list_directory(path)
        return

    if not is_file:
        yield Message("system", f"Not a file: {path}")
        return

    document_note = ""
    codec = "utf-8"
    document_text: str | None = None
    if is_document(path):
        try:
            doc = document_to_text(path)
        except DocumentError as e:
            yield Message("system", f"Cannot read {path}: {e}")
            return
        document_text = doc.text
        if doc.scanned:
            # Attached, its pages reach a model that can see as pictures.
            yield Message(
                "system", attached_scan_note(path, doc), files=[path.absolute()]
            )
            return
        if (
            start_line == 1
            and end_line is None
            and len(document_text.encode()) > _MAX_READ_BYTES
        ):
            yield Message(
                "system",
                f"The text of {path} is too large to read whole "
                f"({len(document_text.splitlines())} lines, {doc.summary}). "
                f"Pass start_line/end_line to read a range.",
            )
            return
        document_note = (
            f"Text extracted from {path.name} ({doc.summary}"
            + (", truncated" if doc.truncated else "")
            + "). Line numbers refer to this text; save and patch cannot edit "
            "the original file."
        )

    start_idx = max(0, start_line - 1)
    content: str | None = None
    range_truncated = False
    total_exact = True
    has_invalid_utf8 = False
    try:
        try:
            content = (
                document_text if document_text is not None else _read_text_bounded(path)
            )
        except UnicodeDecodeError:
            # The file was within the limit, but it may have grown since.
            with path.open("rb") as f:
                data = f.read(_MAX_READ_BYTES + 1)
            if len(data) <= _MAX_READ_BYTES and (guessed := guess_text(data)):
                document_text = content = guessed[0].replace("\r\n", "\n")
                document_note = encoding_note(guessed[1])
            elif start_line == 1 and end_line is None:
                raise
            else:
                # Explicit ranges use the same bounded decoder for damaged small
                # files as for large files. Unselected bytes must not reject the
                # requested text; no full, exact snapshot exists in this case.
                content = None
        if content is None:
            if start_line == 1 and end_line is None:
                size = path.stat().st_size
                yield Message(
                    "system",
                    f"File too large to read whole: {path} ({size} bytes, limit "
                    f"{_MAX_READ_BYTES}). Pass start_line/end_line to read a range.",
                )
                return
            # A file above the limit is judged by its start.
            with path.open("rb") as f:
                data = f.read(_MAX_READ_BYTES + 1)
            if len(data) > _MAX_READ_BYTES and (
                guessed := guess_text(data, complete=False)
            ):
                codec = guessed[1]
                document_note = encoding_note(codec)
            selected, total_lines, range_truncated, total_exact, has_invalid_utf8 = (
                _read_line_range(path, start_idx, end_line, codec)
            )
            if codec == "cp1252" and is_garbled_utf8("\n".join(selected), data):
                # One damaged byte in the start of a UTF-8 file led to the guess.
                document_note, codec = "", "utf-8"
                (
                    selected,
                    total_lines,
                    range_truncated,
                    total_exact,
                    has_invalid_utf8,
                ) = _read_line_range(path, start_idx, end_line)
            elif codec == "cp1252":
                # Another range of the same file can still turn out to be UTF-8.
                document_note += (
                    "\n[Only the start of this large file and the lines shown were "
                    "checked. It can also be UTF-8 with a few damaged bytes, so "
                    "check all of it for UTF-8 letters before changing it.]"
                )
        else:
            lines = content.splitlines()
            total_lines = len(lines)
            selected = lines[start_idx:end_line]
            if document_text is not None:
                selected, range_truncated = _cap_lines(selected, start_idx)
        if range_truncated and not selected:
            yield Message(
                "system",
                f"The first line in the requested range exceeds the "
                f"{_MAX_READ_BYTES} byte read limit including line numbers "
                f"(the file may be minified or binary). Use a text editor "
                f"or binary tool to inspect it.",
            )
            return
    except UnicodeDecodeError:
        yield Message("system", f"Cannot read binary file: {path}{_image_hint(path)}")
        return
    except PermissionError:
        yield Message("system", f"Permission denied: {path}")
        return
    except FileNotFoundError:
        yield Message("system", f"File not found: {path}")
        return

    # Apply line range
    end_idx = min(total_lines, end_line) if end_line is not None else total_lines
    if range_truncated:
        end_idx = start_idx + len(selected)

    # A range that selects nothing has to say why. An empty code block headed
    # "lines 99-5 of 5" reads as if the file had content in that span, which is
    # the one thing the caller asked for.
    if not selected and (start_line > 1 or end_line is not None):
        if end_line is not None and end_line < start_line:
            yield Message(
                "system",
                f"end_line={end_line} is before start_line={start_line}; "
                f"{path} has {total_lines} lines.",
            )
        else:
            yield Message(
                "system",
                f"start_line={start_line} is past the end of {path}, "
                f"which has {total_lines} lines.",
            )
        return

    display_pairs = list(enumerate(selected, start=start_idx + 1))

    pruned_message_prefix = ""
    if display_pairs:
        display_text = "\n".join(line for _, line in display_pairs)
        plan = plan_tool_output_prune("read", display_text, context_label=str(path))
        if plan:
            display_pairs = [
                pair
                for start, end in plan.ranges
                for pair in display_pairs[start - 1 : end]
            ]
            logdir = _current_logdir()
            saved_path: Path | None = None
            if logdir:
                _, saved_path = save_large_output(
                    content=display_text,
                    logdir=logdir,
                    output_type="read",
                    command_info=str(path),
                )

            pruned_message_prefix = f"Pruned to {plan.kept_lines} of {plan.total_lines} lines for the current query."
            if saved_path:
                pruned_message_prefix += f" Full output saved to {saved_path}; read that file for the complete result."
            else:
                pruned_message_prefix += " Full output was not saved because no conversation logdir is active."

            if logdir:
                final_preview = md_codeblock(
                    str(path),
                    "\n".join(f"{line_no}\t{line}" for line_no, line in display_pairs),
                )
                try:
                    kept_tokens = len_tokens(
                        pruned_message_prefix + "\n\n" + final_preview, plan.model
                    )
                except Exception:
                    kept_tokens = plan.kept_tokens
                record_context_savings(
                    logdir=logdir,
                    source="read",
                    original_tokens=plan.original_tokens,
                    kept_tokens=kept_tokens,
                    command_info=str(path),
                    saved_path=saved_path,
                )

    # Format with line numbers (cat -n style)
    last_line_number = display_pairs[-1][0] if display_pairs else end_idx
    width = len(str(last_line_number)) if last_line_number > 0 else 1
    numbered = "\n".join(
        f"{line_no:>{width}}\t{line}" for line_no, line in display_pairs
    )

    range_info = ""
    if start_line > 1 or end_line is not None:
        shown = f"{start_idx + 1}-{end_idx}"
        range_info = (
            f" (lines {shown} of {total_lines})" if total_exact else f" (lines {shown})"
        )

    # Only store a snapshot and show [path#tag] when hashline_edit is active.
    # notify_file_read returns the tag when hashline_edit is loaded, else None,
    # so read.py never imports _hashline_snapshot directly.
    from . import notify_file_read

    # A streamed range of a large file is not the whole content, so it must not
    # become a hashline snapshot. Such a snapshot could not safely support
    # hashline_edit, whose stale-write check compares against the full file.
    tag = (
        notify_file_read(str(path), content)
        if content is not None and document_text is None
        else None
    )

    if tag is not None:
        body = md_codeblock(f"{path}{range_info}", f"[{path}#{tag}]\n" + numbered)
    else:
        body = md_codeblock(f"{path}{range_info}", numbered)
    if document_note:
        body = document_note + "\n\n" + body
    if pruned_message_prefix:
        body = pruned_message_prefix + "\n\n" + body
    if range_truncated:
        body += (
            f"\n\nRange truncated at {_MAX_READ_BYTES} bytes; "
            f"continue with start_line={end_idx + 1}."
        )
    if has_invalid_utf8:
        body += (
            f"\n\nWarning: the selected range contains invalid {ENCODING_NAMES[codec]} bytes "
            "(shown as \N{REPLACEMENT CHARACTER}). "
            "The displayed content does not exactly match the file."
        )

    yield Message("system", body)


def execute_read(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Read one or more files (or a directory) and return their contents."""
    paths = _get_read_paths(code, args, kwargs)
    if not paths:
        yield Message("system", "No path provided")
        return

    # Secret-path policy for reads lives at the central TOOL_EXECUTE_PRE seam
    # (gptme/hooks/guardrails.py), which fires before this function runs. That
    # seam can deny without prompting, so read still never enters the
    # TOOL_CONFIRM chain — falling through to server_confirm/cli_confirm would
    # prompt (and in server mode wait up to an hour) in shadow/off, which those
    # modes promise never to do.

    # Parse optional line range from kwargs (single-path only)
    start_line = 1
    end_line = None
    if kwargs:
        if "start_line" in kwargs:
            try:
                start_line = int(kwargs["start_line"])
            except ValueError:
                yield Message(
                    "system",
                    f"Invalid start_line: {kwargs['start_line']!r} (expected integer)",
                )
                return
        if "end_line" in kwargs:
            try:
                end_line = int(kwargs["end_line"])
            except ValueError:
                yield Message(
                    "system",
                    f"Invalid end_line: {kwargs['end_line']!r} (expected integer)",
                )
                return

    # Line ranges only meaningful for single-file reads.
    if len(paths) > 1 and (start_line != 1 or end_line is not None):
        yield Message(
            "system",
            "start_line/end_line ignored when reading multiple paths",
        )
        start_line, end_line = 1, None

    # Reject non-positive range bounds instead of silently producing a wrong
    # slice: start_line <= 0 clamps to the first line (hiding the bad input),
    # and end_line <= 0 yields an empty or last-line-truncated codeblock
    # (e.g. end_line=0 -> lines[N:0] == [], end_line=-1 -> lines[N:-1] drops
    # the last line).  Same class of silent mislabel #3494 fixed for inverted
    # ranges; checked after the multi-path reset for the same reason.
    if start_line < 1:
        yield Message(
            "system",
            f"Invalid line range: start_line ({start_line}) must be >= 1.",
        )
        return
    if end_line is not None and end_line < 1:
        yield Message(
            "system",
            f"Invalid line range: end_line ({end_line}) must be >= 1.",
        )
        return

    # Reject an inverted line range instead of silently yielding an empty
    # codeblock mislabeled with the requested range (e.g. lines[7:3] == []).
    # Checked after the multi-path reset so an inverted range on a batch read
    # is still treated as "ignored" (ranges don't apply to multi-path reads).
    if end_line is not None and start_line > end_line:
        yield Message(
            "system",
            f"Invalid line range: start_line ({start_line}) is greater than "
            f"end_line ({end_line}).",
        )
        return

    for path in paths:
        yield from _read_one(path, start_line=start_line, end_line=end_line)


tool = ToolSpec(
    name="read",
    desc="Read files or list directories",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_read,
    block_types=["read"],
    parameters=[
        Parameter(
            name="path",
            type="string",
            description="File or directory path (default: working directory).",
            required=False,
        ),
        Parameter(
            name="start_line",
            type="integer",
            description="First line (1-indexed, default 1); single-file reads only.",
            required=False,
        ),
        Parameter(
            name="end_line",
            type="integer",
            description="Last line (inclusive, default EOF); single-file reads only.",
            required=False,
        ),
    ],
    hints=frozenset({"file-ops", "read-only"}),
    read_only=True,
)
__doc__ = tool.get_doc(__doc__)
