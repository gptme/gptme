"""
Gives the LLM agent the ability to patch multiple files atomically in one tool call.

Intended for cross-cutting changes ("rename this class", "add a param and update callers")
where the model would otherwise issue N separate patch calls, one per file.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from ..hooks import HookType, trigger_hook
from ..message import Message
from ..util import file_history
from ..util.ask_execute import execute_with_confirmation
from ..util.workspace import (
    check_not_conversation_config,
    current_workspace,
    resolve_in_workspace,
)
from .base import (
    Parameter,
    ToolSpec,
)
from .patch import DIVIDER, ORIGINAL, UPDATED, Patch, apply

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    from .base import ToolUse

# Keep this under 1024 chars: it is the OpenAI tool description
# (tests/test_tools.py::test_tool_descriptions_within_openai_limit).
instructions = """
Apply patches to multiple files atomically.
Patches are validated in-memory: if ANY fails, NO files are written.

Simple (one hunk per file), paths in the fence header:
  ```patch_many path1.py
  <<<<<<< ORIGINAL
  old content
  =======
  new content
  >>>>>>> UPDATED
  ```

Multi-hunk (any number of hunks per file), using `=== PATH: ... ===` headers:
  ```patch_many
  === PATH: path1.py ===
  <<<<<<< ORIGINAL
  first hunk original
  =======
  first hunk updated
  >>>>>>> UPDATED
  <<<<<<< ORIGINAL
  second hunk original
  =======
  second hunk updated
  >>>>>>> UPDATED
  ```

Tool-call: `patches` is a JSON array of {"path": "...", "patch": "..."} entries.
Each patch string may hold multiple ORIGINAL/UPDATED blocks, so one entry lands
several hunks.

Repeated paths apply in order, each hunk seeing the previous result. Prefer one
entry per path with multiple blocks; repeat a path only when a later hunk depends
on an earlier one landing.
""".strip()


def _resolve_path(raw_path: str, *, resolve_symlinks: bool = True) -> Path:
    """Resolve a path and reject relative traversal outside the current directory."""
    path_display = Path(raw_path).expanduser()
    try:
        path = resolve_in_workspace(path_display)
    except (OSError, RuntimeError) as err:
        raise ValueError(f"Cannot resolve path {path_display}: {err}") from err
    check_not_conversation_config(path)

    if not path_display.is_absolute():
        cwd = current_workspace()
        try:
            path.relative_to(cwd)
        except ValueError as err:
            raise ValueError(
                f"Path traversal detected: {path_display} resolves to {path} "
                f"which is outside current directory {cwd}"
            ) from err

    return path if resolve_symlinks else path_display.absolute()


_SIMPLE_OPENER_RE = re.compile(r"<<<<<<< ORIGINAL(?:\r\n|\n)")


def _split_simple_patch_blocks(content: str) -> list[str]:
    """Split simple-format hunks on openers outside a hunk body.

    An LF-framed hunk may contain a literal line ``<<<<<<< ORIGINAL\\r`` in
    UPDATED (for example a CRLF conflict-marker fixture). Scanning to the
    closing marker first keeps that line inside its hunk instead of treating it
    as the start of another block.
    """
    blocks: list[str] = []
    pos = 0
    length = len(content)
    while pos < length:
        while pos < length and content[pos].isspace():
            pos += 1
        if pos >= length:
            break
        opener = _SIMPLE_OPENER_RE.match(content, pos)
        if opener is None and blocks:
            # Like Patch._from_codeblock, ignore text after a closed hunk
            # (a model's note between or after blocks).
            opener = _SIMPLE_OPENER_RE.search(content, pos)
            if opener is None:
                break
            pos = opener.start()
        if opener is None:
            blocks.append(content[pos:])
            break

        block_start = pos
        hunk_crlf = content[opener.start() : opener.end()].endswith("\r\n")
        pos = opener.end()
        first_line = True
        saw_divider = False
        block_end: int | None = None
        while pos < length:
            line_end = content.find("\n", pos)
            next_pos = length if line_end == -1 else line_end + 1
            raw_line = content[pos:next_pos].removesuffix("\n")
            # Match markers with the hunk's framing ending: in an LF-framed
            # hunk a trailing CR is content, not a line-ending artifact.
            marker_line = raw_line.removesuffix("\r") if hunk_crlf else raw_line
            if first_line:
                # DIVIDER includes its leading newline, which the opener
                # already consumed, so a marker-like first line is content.
                first_line = False
            elif not saw_divider:
                if marker_line == "=======":
                    saw_divider = True
            elif marker_line.startswith(">>>>>>> UPDATED"):
                block_end = pos + len(">>>>>>> UPDATED")
                break
            pos = next_pos

        if block_end is None:
            blocks.append(content[block_start:])
            break
        blocks.append(content[block_start:block_end])
        pos = block_end
    return blocks


def _parse_patches_from_content(
    content: str, paths: list[Path]
) -> list[tuple[Path, str]]:
    """Parse multiple conflict-marker patches from markdown content and pair with paths."""
    # The markdown format pairs one complete ORIGINAL/UPDATED block per path.
    # Parse blocks separately so CRLF framing in one block does not collapse a
    # trailing content CR in an LF-framed sibling block.
    patches: list[str] = []
    for block in _split_simple_patch_blocks(content):
        if not block.strip():
            continue
        try:
            parsed = list(Patch._from_codeblock(block))
        except ValueError:
            if "\r\n" not in block:
                raise
            parsed = list(Patch._from_codeblock(block.replace("\r\n", "\n")))
        patches.extend(_stringify_patch(patch) for patch in parsed)
    if len(patches) != len(paths):
        if len(patches) > len(paths):
            raise ValueError(
                f"Got {len(patches)} patch(es) but {len(paths)} file path(s). "
                "The markdown format supports exactly one hunk per file. "
                "For multi-hunk patches, use the kwargs format: pass a 'patches' array "
                "where each entry's 'patch' field contains all hunks for that file."
            )
        raise ValueError(
            f"Got {len(patches)} patch(es) but {len(paths)} file path(s). "
            "Each file path must have a corresponding conflict-marker patch."
        )
    return list(zip(paths, patches))


def _parse_patches_from_kwargs(
    kwargs: Mapping[str, object], *, resolve_symlinks: bool = True
) -> list[tuple[Path, str]]:
    """Parse patches from kwargs format: {patches: [{path, patch}, ...]}."""
    raw = kwargs.get("patches")
    if raw is None:
        raise ValueError("Missing 'patches' in kwargs")

    if isinstance(raw, str):
        raw = json.loads(raw)

    if not isinstance(raw, list):
        raise ValueError("'patches' must be a list or a JSON-encoded list")

    result: list[tuple[Path, str]] = []
    for i, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Patch entry {i} must be an object")

        path_value = entry.get("path")
        patch_value = entry.get("patch")
        if path_value is None or patch_value is None:
            raise ValueError(f"Patch entry {i} must include both 'path' and 'patch'")
        if not isinstance(path_value, str) or not isinstance(patch_value, str):
            raise ValueError(
                f"Patch entry {i} must use string 'path' and 'patch' values"
            )

        result.append(
            (_resolve_path(path_value, resolve_symlinks=resolve_symlinks), patch_value)
        )

    return result


_CONFIRM_HEADER = "=== PATH: "
_CONFIRM_HEADER_RE = re.compile(
    rf"(?s)^{re.escape(_CONFIRM_HEADER)}(?P<path>.+?) ===\r?(?=\n|\Z)"
)


def _stringify_patch(patch_src: str | Patch) -> str:
    """Serialize a patch source into the standard conflict-marker format."""
    if isinstance(patch_src, Patch):
        return (
            f"{ORIGINAL}{patch_src.original}{DIVIDER}{patch_src.updated}{UPDATED}"
        ).strip()
    return patch_src.strip()


def _serialize_confirmation_payload(
    patches: Sequence[tuple[Path, str | Patch]],
) -> str:
    """Build an editable multi-file payload for the confirmation hook."""
    return "\n\n".join(
        f"{_CONFIRM_HEADER}{path} ===\n{_stringify_patch(patch_src)}"
        for path, patch_src in patches
    )


def _parse_confirmation_payload(
    content: str, *, resolve_symlinks: bool = True
) -> list[tuple[Path, str]]:
    """Parse file sections, treating headers inside patch hunks as literal text."""
    sections: list[tuple[Path, list[str]]] = []
    end_marker: str | None = None
    first_original_line = False
    hunk_crlf = False
    lines = iter(content.strip().split("\n"))
    for raw_line in lines:
        if end_marker is not None:
            # Match line endings per hunk: CRLF-framed hunks strip the line
            # ending before checking markers, while LF-framed hunks keep a
            # trailing CR as content (e.g. ORIGINAL ending in "old\r").
            line = raw_line[:-1] if hunk_crlf and raw_line.endswith("\r") else raw_line
            sections[-1][1].append(line)
            # DIVIDER includes a leading newline within ORIGINAL's content.
            # Even an empty ORIGINAL needs a content line before its separator.
            if line == end_marker and not first_original_line:
                if end_marker == DIVIDER.strip():
                    end_marker = UPDATED.strip()
                else:
                    end_marker = None
                    hunk_crlf = False
            first_original_line = False
        elif raw_line.startswith(_CONFIRM_HEADER):
            # POSIX paths can contain newlines; consume their whole header only
            # outside hunks, where header-looking content remains literal.
            header = [raw_line]
            while not header[-1].endswith((" ===", " ===\r")):
                try:
                    header.append(next(lines))
                except StopIteration as err:
                    raise ValueError(
                        "Invalid patch_many payload: incomplete path header"
                    ) from err
            match = _CONFIRM_HEADER_RE.fullmatch("\n".join(header))
            if match is None:
                raise ValueError("Invalid patch_many payload: empty path header")
            sections.append(
                (
                    _resolve_path(
                        match.group("path"), resolve_symlinks=resolve_symlinks
                    ),
                    [],
                )
            )
        elif sections and raw_line in (ORIGINAL.strip(), ORIGINAL.strip() + "\r"):
            hunk_crlf = raw_line.endswith("\r")
            sections[-1][1].append(raw_line[:-1] if hunk_crlf else raw_line)
            end_marker = DIVIDER.strip()
            first_original_line = True
        elif raw_line.strip():
            raise ValueError(
                "Invalid patch_many payload: expected a path header or ORIGINAL block"
            )
        elif sections:
            sections[-1][1].append(raw_line.removesuffix("\r"))

    if end_marker is not None:
        raise ValueError(
            f"Invalid patch_many payload: incomplete hunk, expected {end_marker}"
        )
    if not sections or any(
        not "\n".join(section_lines).strip() for _, section_lines in sections
    ):
        raise ValueError(
            "Invalid patch_many payload: each '=== PATH: ... ===' section needs a patch"
        )

    return [
        (path, "\n".join(section_lines).strip()) for path, section_lines in sections
    ]


def _get_confirmation_path(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> Path | None:
    """patch_many confirms a multi-file payload, so there is no single target path."""
    del code, args, kwargs
    return None


def _execute_patch_many_confirmed(
    content: str, path: Path | None
) -> Generator[Message, None, None]:
    """Execute a confirmed patch_many payload."""
    del path
    patches = _parse_confirmation_payload(content)
    yield from execute_patch_many_impl(patches)


def _stage_patch_content(path: Path, content: bytes, mode: int) -> Path:
    """Prepare a same-directory replacement without touching its target."""
    fd, name = tempfile.mkstemp(prefix=".patch-many-", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        info = path.stat()
        if hasattr(os, "chown"):
            staged_info = staged.stat()
            if (staged_info.st_uid, staged_info.st_gid) != (info.st_uid, info.st_gid):
                os.chown(staged, info.st_uid, info.st_gid)
        # Preserve access ACLs (and other xattrs) rather than granting the new
        # inode's default audience access. Failure aborts staging before writes.
        if hasattr(os, "listxattr"):
            removexattr = getattr(os, "removexattr", None)
            setxattr = getattr(os, "setxattr", None)
            getxattr = getattr(os, "getxattr", None)
            if removexattr is None or setxattr is None or getxattr is None:
                raise OSError("Cannot preserve extended attributes on this platform")
            source_attrs = set(os.listxattr(path))
            for name in set(os.listxattr(staged)) - source_attrs:
                removexattr(staged, name)
            for name in source_attrs:
                setxattr(staged, name, getxattr(path, name))
        # Widen permissions only after installing the source access ACL. Its
        # group mode bits are an ACL mask, not necessarily group permissions.
        staged.chmod(mode)
    except BaseException as error:
        try:
            staged.unlink(missing_ok=True)
        except BaseException as cleanup_error:
            error.add_note(f"staging cleanup failed for `{staged}`: {cleanup_error}")
        raise
    return staged


def _publish_patches(
    order: list[Path],
    contents: dict[Path, bytes],
    originals: dict[Path, bytes],
    modes: dict[Path, int],
    cleanup_errors: list[str],
) -> str | None:
    """Stage every replacement and backup, then publish with best-effort rollback."""
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    retained: set[Path] = set()
    attempted: list[Path] = []
    result: str | None = None
    pending_error: BaseException | None = None
    try:
        try:
            for path in order:
                backups[path] = _stage_patch_content(path, originals[path], modes[path])
                staged[path] = _stage_patch_content(path, contents[path], modes[path])
        except OSError as error:
            result = f"Atomic patch failed: staging write error: {error}. No files were written."
            if notes := getattr(error, "__notes__", []):
                result += "\n" + "\n".join(notes)
            return result

        try:
            for path in order:
                # Include the failing target: a publication wrapper can mutate then
                # raise. Restore from a fully prepared original, not another write.
                attempted.append(path)
                os.replace(staged[path], path)
        except BaseException as error:
            # Protect originals even if rollback itself is interrupted. Only a
            # successful restoration makes its recovery copy safe to clean up.
            retained.update(backups[target] for target in attempted)
            failures: list[str] = []
            for target in reversed(attempted):
                try:
                    os.replace(backups[target], target)
                    retained.discard(backups[target])
                except BaseException as restore_error:
                    failures.append(
                        f"`{target}`: {restore_error}; original retained at `{backups[target]}`"
                    )
            result = f"Atomic patch failed: write error on `{path}`: {error}. "
            if failures:
                result += (
                    "Restoration incomplete; files may be modified:\n"
                    + "\n".join(failures)
                )
            else:
                result += (
                    f"Rolled back {len(attempted)} file(s). Original contents restored."
                )
            if not isinstance(error, OSError):
                error.add_note(result)
                raise
            return result
    except BaseException as error:
        pending_error = error
        raise
    finally:
        cleanup_interrupt: BaseException | None = None
        for temporary in [*staged.values(), *backups.values()]:
            if temporary not in retained:
                try:
                    temporary.unlink(missing_ok=True)
                except BaseException as cleanup_error:
                    cleanup_errors.append(f"`{temporary}`: {cleanup_error}")
                    if (
                        not isinstance(cleanup_error, OSError)
                        and cleanup_interrupt is None
                    ):
                        cleanup_interrupt = cleanup_error
        # Exceptional exits bypass the caller's normal cleanup report. Keep
        # their diagnostics on the original exception, even if cleanup is
        # itself interrupted, and finish attempting the remaining removals.
        escaping_error = pending_error or cleanup_interrupt
        if escaping_error is not None:
            if pending_error is None and result:
                escaping_error.add_note(result)
            if cleanup_errors:
                escaping_error.add_note(
                    "Temporary-file cleanup incomplete:\n" + "\n".join(cleanup_errors)
                )
            if pending_error is None:
                raise escaping_error
    return None


def _holds(path: Path, content: bytes) -> bool:
    try:
        return path.read_bytes() == content
    except OSError:
        return False


def _aborted(text: str) -> Message:
    """Result of a call that changed no file."""
    return Message("system", text, metadata={"tool_status": "failed"})


def execute_patch_many_impl(
    patches: Sequence[tuple[Path, str | Patch]],
) -> Generator[Message, None, None]:
    """Resolve all patches in-memory before writing any files."""
    if not patches:
        yield _aborted("Atomic patch aborted: no patches were provided.")
        return

    # Repeated paths accumulate: each entry patches the working content built by
    # earlier entries for that path, not the pristine on-disk text. Without this,
    # a second entry for one path would be applied to the original text and its
    # write would clobber the first (silent partial application).
    current: dict[Path, str] = {}
    originals: dict[Path, bytes] = {}
    modes: dict[Path, int] = {}
    order: list[Path] = []
    hunks = 0

    for path, patch_src in patches:
        path = path.resolve()
        if path not in current:
            if not path.exists():
                yield _aborted(
                    f"Atomic patch aborted: file not found `{path}`. No files were written."
                )
                return
            if not path.is_file():
                yield _aborted(
                    f"Atomic patch aborted: cannot patch non-regular file `{path}`. No files were written."
                )
                return

            try:
                info = path.stat()
                # Replacing one hardlinked name would detach it from its aliases;
                # writing in place would clobber edits through another name.
                if info.st_nlink > 1:
                    yield _aborted(
                        f"Atomic patch aborted: hardlink alias target `{path}`. No files were written."
                    )
                    return
                original_bytes = path.read_bytes()
                # Match in LF, but splice each hunk into the actual raw text.
                original = original_bytes.decode("utf-8")
                modes[path] = stat.S_IMODE(info.st_mode)
            except (UnicodeDecodeError, PermissionError, OSError) as e:
                yield _aborted(
                    f"Atomic patch aborted: could not read `{path}`: {e}. No files were written."
                )
                return

            originals[path] = original_bytes
            current[path] = original
            order.append(path)

        try:
            # Count hunks: a Patch is one hunk; a codeblock string may hold
            # multiple ORIGINAL/UPDATED blocks, each applying as its own hunk.
            if isinstance(patch_src, Patch):
                hunks += 1
                new_content = patch_src.apply(current[path], preserve_line_endings=True)
            else:
                hunks += patch_src.count(ORIGINAL)
                new_content = apply(
                    patch_src, current[path], preserve_line_endings=True
                )
        except ValueError as e:
            yield _aborted(
                f"Atomic patch aborted: patch failed for `{path}`: {e}. "
                "No files were written."
            )
            return

        current[path] = new_content

    # Replacement needs directory permission, not target write permission. Preserve
    # the old in-place writer's access check without truncating or changing bytes.
    # Check every target before staging or publishing any of them.
    for path in order:
        try:
            fd = os.open(path, os.O_WRONLY)
            os.close(fd)
        except OSError as access_error:
            yield _aborted(
                f"Atomic patch aborted: cannot write `{path}`: {access_error}. No files were written."
            )
            return

    # Each hunk already restored its own endings, without touching other lines.
    contents = {path: current[path].encode("utf-8") for path in order}
    # file.patch.pre/post fire per file, as for the single-file patch tool.
    # PRE runs only once every target has resolved and is writable, so a
    # rejected batch never reports a patch that was not attempted.
    for path in order:
        yield from trigger_hook(
            HookType.FILE_PATCH_PRE,
            log=None,
            workspace=None,
            path=path,
            content=current[path].replace("\r\n", "\n"),
        )
    cleanup_errors: list[str] = []
    for path in order:
        file_history.before_write(path)
    error: str | None = "not published"
    try:
        error = _publish_patches(order, contents, originals, modes, cleanup_errors)
    finally:
        # After a failure `forget` keeps the entry of a file that did change.
        for path in order:
            if error:
                file_history.forget(path)
            else:
                file_history.after_write(path)
    if not error:
        for path in order:
            yield from trigger_hook(
                HookType.FILE_PATCH_POST,
                log=None,
                workspace=None,
                path=path,
                content=current[path].replace("\r\n", "\n"),
                created=False,
            )
    result = error or (
        f"Applied {hunks} hunk(s) atomically to {len(order)} file(s):\n"
        + "\n".join(f"  - {p}" for p in order)
    )
    if cleanup_errors:
        result += "\nTemporary-file cleanup incomplete:\n" + "\n".join(cleanup_errors)
    if error and all(_holds(path, originals[path]) for path in order):
        yield _aborted(result)
    else:
        yield Message("system", result)


class _CallInputError(ValueError):
    """The call's input is unusable; the message is what the model is told."""


def _entries_from_call(
    code: str | None,
    args: list[str] | None,
    kwargs: Mapping[str, str] | None,
    *,
    resolve_symlinks: bool = True,
) -> list[tuple[Path, str | Patch]]:
    """Resolve a call's ``(path, patch)`` entries from whichever of the three
    input shapes it uses (kwargs ``patches``, ``=== PATH: ===`` headers, or
    positional paths plus one conflict-marker patch per path).

    Shared by execution and :func:`get_patch_many_targets` so what a policy
    hook sees is exactly what the tool will write.
    """
    if code is None and kwargs is not None and "patches" in kwargs:
        try:
            return list(
                _parse_patches_from_kwargs(kwargs, resolve_symlinks=resolve_symlinks)
            )
        except (ValueError, json.JSONDecodeError) as e:
            raise _CallInputError(f"Error parsing patches from kwargs: {e}") from e

    if not code:
        raise _CallInputError("No patch content provided")

    # Multi-hunk format: paths embedded in content with === PATH: ... === headers
    # Only the first line selects this format: a simple-format patch may contain
    # literal path headers inside its ORIGINAL or UPDATED content.
    if _CONFIRM_HEADER_RE.match(code.lstrip()):
        try:
            return list(
                _parse_confirmation_payload(code, resolve_symlinks=resolve_symlinks)
            )
        except ValueError as e:
            raise _CallInputError(f"Error parsing patches: {e}") from e

    # Simple format: space-separated paths in fence header, one hunk per file
    if not args or not args[0]:
        raise _CallInputError(
            "No file paths provided. Usage: ```patch_many path1 path2 ..."
        )

    try:
        paths = [_resolve_path(arg, resolve_symlinks=resolve_symlinks) for arg in args]
        return list(_parse_patches_from_content(code, paths))
    except ValueError as e:
        raise _CallInputError(f"Error parsing patches: {e}") from e


def get_patch_many_targets(
    tool_use: ToolUse, *, resolve_symlinks: bool = True
) -> list[tuple[Path, str]] | None:
    """Public structured input of a ``patch_many`` call, for policy hooks.

    Returns the resolved ``(path, patch)`` pairs the call would write, in
    order, or ``None`` when ``tool_use`` is not a ``patch_many`` call. An
    unusable call (malformed, or a relative path escaping the working
    directory) returns ``[]``: the tool rejects it before writing anything.

    Set ``resolve_symlinks=False`` to inspect requested names as well as resolved
    destinations (e.g. a protected ``.env`` alias to an ordinary filename).
    Traversal validation still applies in both modes.

    Intended for ``TOOL_EXECUTE_PRE`` hooks, e.g.::

        from gptme.tools.patch_many import get_patch_many_targets

        def deny_ssh(data):
            for path, _ in get_patch_many_targets(data.tool_use) or []:
                if ".ssh" in path.parts:
                    data.deny("patch_many may not touch ~/.ssh")
    """
    if tool_use.tool != "patch_many":
        return None
    try:
        entries = _entries_from_call(
            tool_use.content,
            tool_use.args,
            tool_use.kwargs,
            resolve_symlinks=resolve_symlinks,
        )
    except _CallInputError:
        return []
    # Execution serializes the entries and re-parses that payload, so a patch
    # string embedding a ``=== PATH: ===`` header after a complete hunk becomes
    # an extra target. Report the round-tripped targets: what will be written.
    try:
        return _parse_confirmation_payload(
            _serialize_confirmation_payload(entries),
            resolve_symlinks=resolve_symlinks,
        )
    except ValueError:
        return []


def execute_patch_many(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Execute patch_many from a markdown block or tool/function-call kwargs."""
    try:
        entries = _entries_from_call(code, args, kwargs)
    except _CallInputError as e:
        yield _aborted(str(e))
        return

    yield from execute_with_confirmation(
        _serialize_confirmation_payload(entries),
        args,
        kwargs,
        execute_fn=_execute_patch_many_confirmed,
        get_path_fn=_get_confirmation_path,
        allow_edit=True,
    )


tool_patch_many = ToolSpec(
    name="patch_many",
    desc="Apply multiple patches to multiple files atomically",
    instructions=instructions,
    execute=execute_patch_many,
    block_types=["patch_many"],
    parameters=[
        Parameter(
            name="patches",
            type="string",
            description=(
                "JSON array string of {path, patch} objects. Each patch string uses "
                "the same conflict-marker format as the patch tool."
            ),
            required=True,
        )
    ],
)
__doc__ = tool_patch_many.get_doc(__doc__)
