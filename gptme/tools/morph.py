"""
Gives the LLM agent the ability to edit files using Morph Fast Apply v2.

Morph is a specialized code-patching LLM that applies edits at 4000+ tokens per second.
It uses a different format than the patch tool: <code>original</code><update>changes</update>

Environment Variables:
    OPENROUTER_API_KEY: Required for accessing Morph via OpenRouter
"""

import difflib
from collections.abc import Generator
from pathlib import Path

from ..llm import _chat_complete, list_available_providers
from ..message import Message
from ..util.ask_execute import execute_with_confirmation
from ..util.file_write import write_text_preserving_original
from ..util.text_encoding import keep_bom
from ..util.workspace import (
    check_not_conversation_config,
    current_workspace,
    resolve_in_workspace,
)
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
    detect_newline,
    get_path,
    read_text_lf,
)

# Prompt from Morph Fast Apply v2 documentation
# https://docs.morphllm.com/api-reference/endpoint/apply
instructions = """
Use this tool to propose an edit to an existing file.

### When to use morph vs patch

Use morph for large or complex edits where the changed lines are scattered
across a file and patch context markers would be verbose. Prefer patch for
small, targeted edits with clear context. Morph requires OPENROUTER_API_KEY.

Write a clear edit while minimizing unchanged code.
List each edit in sequence, using `// ... existing code ...` for untouched spans.
Repeat only enough original context to disambiguate the change.
If you delete a section, include surrounding context to show what is removed.
"""


def examples(tool_format) -> str:
    return f"""{
        ToolUse(
            "morph",
            ["example.py"],
            '''
// ... existing code ...
FIRST_EDIT
// ... existing code ...
SECOND_EDIT
// ... existing code ...
THIRD_EDIT
// ... existing code ...
'''.strip(),
        ).to_output(tool_format)
    }"""


def is_openrouter_available() -> bool:
    """Check if OpenRouter is available for Morph tool."""
    available_providers = list_available_providers()
    return any(provider == "openrouter" for provider, _ in available_providers)


def preview_morph(content: str, path: Path | None) -> str | None:
    """Prepare preview content for morph operation."""
    try:
        if not path or not path.exists():
            return "File does not exist"
        if not path.is_file():
            return f"Cannot morph `{path}`: not a regular file"

        # Read original content
        original_content = read_text_lf(path)

        # Generate a diff between original and edited content
        diff_lines = list(
            difflib.unified_diff(
                original_content.splitlines(),
                content.splitlines(),
                fromfile=str(path),
                tofile=str(path),
                lineterm="",
            )
        )

        if not diff_lines:
            return "No changes would be made"

        return "\n".join(diff_lines)

    except Exception as e:
        return f"Preview failed: {e}"


def execute_morph(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Applies the morph edit."""
    if code is None and kwargs is not None:
        code = kwargs.get("edit", code)

    if not code:
        yield Message("system", "Error: No edit instructions provided")
        return

    # Get the file path
    file_path = get_path(code, args, kwargs)
    if not file_path:
        yield Message("system", "Error: No file path provided")
        return

    # Resolve path and check for path traversal
    # (matches the same pattern used by save/patch/append tools)
    path_display = file_path
    file_path = resolve_in_workspace(file_path)
    check_not_conversation_config(file_path)
    if not path_display.is_absolute():
        cwd = current_workspace()
        try:
            file_path.relative_to(cwd)
        except ValueError as err:
            raise ValueError(
                f"Path traversal detected: {path_display} resolves to {file_path} "
                f"which is outside current directory {cwd}"
            ) from err

    try:
        if file_path.exists() and not file_path.is_file():
            yield Message(
                "system", f"Cannot morph `{path_display}`: not a regular file"
            )
            return

        # Read the original file
        original_content = read_text_lf(file_path)
    except FileNotFoundError:
        yield Message("system", f"Error: File not found: {file_path}")
        return
    except PermissionError:
        yield Message("system", f"Error: Permission denied reading file: {file_path}")
        return

    # Format the prompt for Morph
    morph_prompt = f"<code>{original_content}</code><update>{code}</update>"

    # Create message for Morph
    messages = [Message("user", morph_prompt)]

    # Call Morph via OpenRouter
    try:
        response, metadata = _chat_complete(
            messages, "openrouter/morph/morph-v3-fast", tools=None
        )
    except Exception as e:
        yield Message("system", f"Error: failed Morph API call: {e}")
        return

    # A cut-off reply would otherwise replace the file with a truncated tail.
    if metadata and metadata.get("incomplete"):
        yield Message(
            "system",
            "Error: Morph response was cut off at the output token limit; "
            "the edit was not applied. Retry with a smaller edit.",
        )
        return

    # Reject empty responses without stripping meaningful indentation or newlines.
    if not response.strip():
        yield Message("system", "Error: Morph returned empty content")
        return

    # Before the preview, so that it doesn't show line 1 as changed for the mark.
    response = keep_bom(original_content, response)

    # Create a closure that captures the original content for verification
    def execute_morph_with_verification(
        content: str, path: Path | None
    ) -> Generator[Message, None, None]:
        yield from execute_morph_impl(content, path, original_content)

    # Use execute_with_confirmation with the edited content
    yield from execute_with_confirmation(
        response,
        args,
        kwargs,
        execute_fn=execute_morph_with_verification,
        get_path_fn=lambda *_: file_path,
        preview_fn=preview_morph,
        preview_lang="diff",
        confirm_msg=f"Apply edit to {file_path}?",
        allow_edit=False,  # Don't allow editing the computed result
    )


def _normalize_response(response: str, source: str) -> str:
    """Normalize provider line endings and retain trailing CRs on unchanged lines.

    Normalize provider CRLF boundaries before aligning the lines. Recover
    unchanged source lines verbatim, even when the provider omits the final LF.
    """
    normalized = response.replace("\r\n", "\n")
    if "\r" not in source:
        return normalized

    source_lines = source.split("\n")
    lines = normalized.split("\n")
    matcher = difflib.SequenceMatcher(
        None,
        [line.rstrip("\r") for line in source_lines],
        [line.rstrip("\r") for line in lines],
        autojunk=False,
    )
    for source_start, response_start, size in matcher.get_matching_blocks():
        lines[response_start : response_start + size] = source_lines[
            source_start : source_start + size
        ]
    return "\n".join(lines)


def _mixed_ending_output(raw: str, source: str, text: str) -> str | None:
    """Preserve separators for in-place replacements only.

    A whole-file response has no edit spans. If a changed line occurs on
    the other side, it may have moved, even when the line count is unchanged.
    """
    # A trailing empty split field is a terminator, not an extra line.
    if source.endswith("\n") != text.endswith("\n"):
        return None
    before = source.removesuffix("\n").split("\n")
    after = text.removesuffix("\n").split("\n")
    if len(before) != len(after) or "\r" in source or "\r" in text:
        return None
    old_lines, new_lines = set(before), set(after)
    for old, new in zip(before, after, strict=True):
        if old != new and (old in new_lines or new in old_lines):
            return None

    physical = raw.split("\n")
    if text.endswith("\n"):
        after.append("")
    for i in range(len(after) - 1):
        if physical[i].endswith("\r"):
            after[i] += "\r"
    return "\n".join(after)


def execute_morph_impl(
    content: str,
    path: Path | None,
    expected_original_content: str,
) -> Generator[Message, None, None]:
    """Actual morph implementation - writes the edited content to file."""
    if not path:
        raise ValueError("Error: No file path provided")
    try:
        # Confirmation may have left time for the source to become a FIFO or device.
        # This admission check is not an atomic guarantee against later path swaps.
        if path.exists() and not path.is_file():
            yield Message("system", f"Cannot morph `{path}`: not a regular file")
            return

        # Read current content to verify it hasn't changed
        data = path.read_bytes()
        raw = data.decode("utf-8")
        current_content = raw.replace("\r\n", "\n")

        # Verify that the file hasn't changed since we generated the patch
        if current_content != expected_original_content:
            yield Message(
                "system",
                f"Failed morph edit: File `{path}` has been modified since the patch was generated. "
                f"The file content has changed and applying the edit could overwrite recent changes. "
                f"Please retry the morph operation with the current file content.",
            )
            return

        text = _normalize_response(content, current_content)
        if text == current_content:
            yield Message(
                "system", f"Warning: Morph edit resulted in no changes to `{path}`"
            )
            return

        if 0 < data.count(b"\r\n") < data.count(b"\n"):
            preserved = _mixed_ending_output(raw, current_content, text)
            if preserved is None:
                yield Message(
                    "system",
                    "Morph: ambiguous mixed line endings. No changes written. "
                    "Use hashline_edit with explicit line numbers.",
                )
                return
            output = preserved
            newline = ""
        else:
            output = text
            newline = detect_newline(data)

        # Generate diff for feedback
        diff_lines = list(
            difflib.unified_diff(
                current_content.splitlines(),
                text.splitlines(),
                fromfile=str(path),
                tofile=str(path),
                lineterm="",
            )
        )

        # Validate UTF-8 before touching the file, then replace it atomically so an
        # encode error or a full disk cannot leave the target truncated.
        output.encode("utf-8")
        write_text_preserving_original(path, output, newline=newline)

        # Provide detailed success message with diff
        if diff_lines:
            diff_str = "\n".join(diff_lines)
            yield Message(
                "system",
                f"Edit successfully applied with morph to `{path}`\n\nDiff:\n{diff_str}",
            )
        else:
            # This shouldn't happen if we checked for changes above, but just in case
            yield Message(
                "system", f"Morph edit applied to `{path}` (no diff available)"
            )

    except FileNotFoundError:
        raise ValueError(
            f"Morph failed: No such file or directory `{path}` (pwd: `{current_workspace()}`)"
        ) from None
    except PermissionError:
        raise ValueError(
            f"Morph failed: Permission denied when writing to `{path}`"
        ) from None
    except Exception as e:
        raise ValueError(f"Morph failed: {e}") from e


tool = ToolSpec(
    name="morph",
    desc="Edit files using Morph Fast Apply v2 - an AI specialized for fast, precise code edits",
    instructions=instructions,
    examples=examples,
    execute=execute_morph,
    block_types=["morph"],
    available=is_openrouter_available,
    available_hint="morph needs an OpenRouter API key (OPENROUTER_API_KEY)",
    parameters=[
        Parameter(
            name="path",
            type="string",
            description="The path of the file to edit.",
            required=True,
        ),
        Parameter(
            name="edit",
            type="string",
            description="Updated content, using '// ... existing code ...' markers.",
            required=True,
        ),
    ],
)
__doc__ = tool.get_doc(__doc__)
