"""
Gives the LLM agent the ability to patch text files, by using a adapted version git conflict markers.

Environment Variables:
    GPTME_PATCH_RECOVERY: If set to "true" or "1", returns the file content in error messages
                         when patches don't match. This helps the assistant recover faster
                         by seeing the actual file contents.
"""

import difflib
import re
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

from ..config import get_config
from ..hooks import HookType, trigger_hook
from ..message import Message
from ..util import path_with_tilde
from ..util.ask_execute import execute_with_confirmation
from ..util.context import md_codeblock
from ..util.file_write import splice_line_endings, write_text_preserving_original
from ..util.workspace import (
    check_not_conversation_config,
    current_workspace,
    resolve_in_workspace,
)
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
    get_path,
)

instructions = """
To patch/modify files, we use an adapted version of git conflict markers.

Keep patches small. ORIGINAL must match the file exactly, including ellipsis
comments (`# ...`): these are literal, not wildcards. Use separate
ORIGINAL/UPDATED blocks to skip unchanged code. ORIGINAL must have exactly one
match, including overlapping occurrences; add surrounding context to disambiguate.

### When to use patch vs save

Use `patch` for targeted edits to existing files.
Use `save` for new files, full rewrites, or changes too large for patch markers.

Note: When patching markdown, avoid replacing partial codeblocks (just the opening
or closing backticks). The parser needs complete codeblocks. For simple
codeblock-boundary changes (like a language tag), use `sed` or `perl` instead.
""".strip()

instructions_format = {
    "markdown": f"""
The $PATH parameter MUST be on the same line as the code block start, not on the line after.

The patch block should be written in the following format:

{
        ToolUse(
            "patch",
            ["$PATH"],
            '''
<<<<<<< ORIGINAL
$ORIGINAL_CONTENT
=======
$UPDATED_CONTENT
>>>>>>> UPDATED
'''.strip(),
        ).to_output("markdown")
    }
""",
    "tool": "The `patch` parameter must be a string containing conflict markers without any code block.",
}

ORIGINAL = "<<<<<<< ORIGINAL\n"
DIVIDER = "\n=======\n"
UPDATED = "\n>>>>>>> UPDATED"

patch_content = """
<<<<<<< ORIGINAL
    print("Hello world")
=======
    name = input("What is your name? ")
    print(f"Hello {name}")
>>>>>>> UPDATED
""".strip()


def examples(tool_format):
    return f"""
> User: patch `src/hello.py` to ask for the name of the user
```src/hello.py
def hello():
    print("Hello world")

if __name__ == "__main__":
    hello()
```
> Assistant:
{ToolUse("patch", ["src/hello.py"], patch_content).to_output(tool_format)}
> System: Patch applied
""".strip()


# Above this size the hint names the line numbers only.
_MAX_HINT_CHARS = 2000
# Bounds for looking for similar lines when none is the same.
# The cost of a comparison grows with the length of both lines.
_MAX_FUZZY_COST = 10_000_000
_MAX_FUZZY_LINE = 300


def _closest_lines(content: str, original: str) -> str:
    """Describe the lines of ``content`` that ``original`` most likely meant.

    Models often get single lines right but not the blank lines or the
    indentation between them, for example after seeing the lines in grep output.
    Returns an empty string if no line of ``original`` is in ``content``.
    """
    lines = content.removesuffix("\n").split("\n")
    original_lines = original.split("\n")
    # Lines without a letter or digit, such as "}", occur everywhere.
    wanted = {line.strip() for line in original_lines if any(map(str.isalnum, line))}
    hits = [i for i, line in enumerate(lines) if line.strip() in wanted]
    if not hits:
        # Fall back to fuzzy line matching so even a 1-line patch with a typo
        # gets the closest lines instead of no hint at all.
        # A hint is not worth a wait: nothing for big inputs, no overlong lines.
        if len(content) * sum(map(len, wanted)) > _MAX_FUZZY_COST:
            return ""
        ratios: dict[int, float] = {}
        for w in wanted:
            matcher = difflib.SequenceMatcher(None, "", w[:_MAX_FUZZY_LINE])
            for i, line in enumerate(lines):
                if not line.strip() or len(line) > _MAX_FUZZY_LINE:
                    continue
                matcher.set_seq1(line.strip())
                if matcher.real_quick_ratio() >= 0.6 and matcher.quick_ratio() >= 0.6:
                    ratios[i] = max(ratios.get(i, 0.0), matcher.ratio())
        threshold = max(0.6, max(ratios.values(), default=0.0) - 0.1)
        hits = sorted(i for i, ratio in ratios.items() if ratio >= threshold)
        if not hits:
            return ""

    # The stretch, a little longer than the original, with the most known lines.
    size = len(original_lines) + 4
    first = last = 0
    end = 0
    for begin, line_no in enumerate(hits):
        while end < len(hits) and hits[end] < line_no + size:
            end += 1
        if end - begin > last - first:
            first, last = begin, end
    start, stop = hits[first], hits[last - 1] + 1

    only_blank_lines_differ = [x for x in lines[start:stop] if x.strip()] == [
        x for x in original_lines if x.strip()
    ]
    if not only_blank_lines_differ:
        # The lines that did not match are inside this range or next to it.
        start, stop = max(0, start - 2), min(len(lines), stop + 2)

    where = f"The closest match is lines {start + 1}-{stop}"
    if only_blank_lines_differ:
        where += ", where only the blank lines (or spaces on them) differ"
    text = "\n".join(lines[start:stop])
    if len(text) > _MAX_HINT_CHARS:
        return f"{where}."
    return f"{where}:\n{md_codeblock('original', text)}"


@dataclass
class Patch:
    original: str
    updated: str

    def apply(
        self,
        content: str,
        hint_lines: bool = True,
        *,
        preserve_line_endings: bool = False,
    ) -> str:
        raw_content = content
        if preserve_line_endings:
            content = content.replace("\r\n", "\n")
        # ORIGINAL with a trailing content CR identifies a literal replacement.
        # Otherwise the closing marker can leave the CR from its preceding CRLF.
        updated = self.updated
        if "\r\n" not in self.original and not self.original.endswith("\r"):
            updated = normalize_patch_text(updated.removesuffix("\r"))
        # Fast path: try exact match first (backward compatible)
        chunk = self.original
        first_match = content.find(chunk)
        if first_match == -1 and (
            "\r\n" in chunk or (len(chunk) > 1 and chunk.endswith("\r"))
        ):
            # Markers written with LF but content lines copied with CRLF: a
            # multi-line ORIGINAL keeps its inner CRLFs, and a CRLF right
            # before the divider leaves the divider's own CR on the end of both
            # chunks (where the trailing CR above then suppresses the
            # normalization that would drop it). read_text_lf() removes CRLF
            # from the file, so only the chunk without them can match. This
            # runs only after the literal reading failed, so a chunk that
            # really contains CRs is unaffected.
            # A chunk of nothing but that CR is left alone: the empty string
            # matches everywhere and would splice the update in at offset 0.
            if len(chunk) > 1 and chunk.endswith("\r"):
                chunk = chunk[:-1]
            # The file is LF-normalized here, so any CRLF or lone CR left inside
            # the chunk or updated must go: ORIGINAL can mix LF and CRLF (typed
            # markers around pasted content), and UPDATED came from the same
            # paste, or the replacement would write a stray CRLF (or a doubled
            # CR on a CRLF target) into the file.
            chunk = chunk.replace("\r\n", "\n")
            updated = normalize_patch_text(updated.removesuffix("\r"))
            first_match = content.find(chunk)
        if first_match != -1:
            # Start one character later, not after the chunk: matches can overlap.
            if content.find(chunk, first_match + 1) != -1:
                raise ValueError(
                    "original chunk is not unique (at least 2 matches found). "
                    "Provide more surrounding context to make the match unique."
                )
            new_content = content.replace(chunk, updated, 1)
            if new_content == content:
                raise ValueError(
                    "patch did not change the file "
                    "(original and updated chunks are identical)"
                )
            if preserve_line_endings:
                return splice_line_endings(
                    raw_content, first_match, first_match + len(chunk), updated
                )
            return new_content

        # Fallback: try relaxed matching (treat whitespace-only lines as equivalent)
        # Use the last exact-match candidate so a retry-normalized ORIGINAL is
        # compared in the same line-ending form. A CR-only candidate is the
        # divider's leftover content CR, not a whitespace-only line; relaxed
        # matching would splice it into an unrelated blank line.
        match_span = (
            None
            if chunk and not chunk.strip("\r")
            else self._find_relaxed_match(content, chunk)
        )
        if match_span is None:
            # Say what the file has instead, so the next attempt can be right
            # without reading the file again.
            hint = (
                f"Here are the actual file contents:\n```original\n{content}\n```"
                if get_config().get_env_bool("GPTME_PATCH_RECOVERY")
                else _closest_lines(content, chunk)
                if hint_lines
                else ""
            )
            raise ValueError(f"original chunk not found in file\n{hint}".strip())

        # Splice at the matched lines. str.replace would hit the first
        # occurrence of the matched text, which can be earlier in the file
        # (e.g. the tail of a more-indented line) than the relaxed match.
        start, end = match_span
        new_content = content[:start] + updated + content[end:]
        if new_content == content:
            raise ValueError(
                "patch did not change the file "
                "(original and updated chunks are identical)"
            )
        if preserve_line_endings:
            return splice_line_endings(raw_content, start, end, updated)
        return new_content

    def _find_relaxed_match(
        self, content: str, original: str | None = None
    ) -> tuple[int, int] | None:
        """
        Find a match for self.original in content using relaxed whitespace matching.
        Returns the (start, end) character span of the matched lines in content,
        or None if no match found.
        Treats lines with only whitespace as equivalent regardless of whitespace content.
        """
        if original is None:
            original = self.original
        original_lines = original.splitlines(keepends=True)
        content_lines = content.splitlines(keepends=True)
        # ORIGINAL usually has no line end after its last line, but the file's
        # line has one if more text follows. Leave it out of the match then, so
        # that it neither prevents the match nor gets replaced.
        ends_mid_line = original_lines[-1:] == original.splitlines()[-1:]

        def window_at(i: int) -> list[str]:
            window = content_lines[i : i + len(original_lines)]
            if ends_mid_line and window:
                window[-1] = window[-1].splitlines()[0]
            return window

        # Slide a window through content looking for matches
        matches = [
            i
            for i in range(len(content_lines) - len(original_lines) + 1)
            if self._lines_match_relaxed(window_at(i), original_lines)
        ]

        if len(matches) == 0:
            return None
        if len(matches) > 1:
            raise ValueError(
                f"original chunk is not unique ({len(matches)} matches with "
                "relaxed whitespace matching). "
                "Provide more surrounding context to make the match unique."
            )

        # Only calculate character offsets for the unique matching window.
        i = matches[0]
        start = sum(len(line) for line in content_lines[:i])
        end = start + sum(len(line) for line in window_at(i))
        return start, end

    def _lines_match_relaxed(
        self, window_lines: list[str], original_lines: list[str]
    ) -> bool:
        """
        Check if lines match using relaxed whitespace rules.
        Lines containing only whitespace (spaces, tabs, etc.) are treated as equivalent.
        """
        if len(window_lines) != len(original_lines):
            return False

        for window_line, original_line in zip(window_lines, original_lines):
            # If both lines are whitespace-only, they match
            if window_line.strip() == "" and original_line.strip() == "":
                continue
            # Otherwise they must match exactly
            if window_line != original_line:
                return False

        return True

    def diff_minimal(self, strip_context=False) -> str:
        """
        Show a minimal diff of the patch.
        Note that a minimal diff isn't necessarily a unique diff.
        """
        # TODO: replace previous patches with the minimal version

        diff = list(
            difflib.unified_diff(
                self.original.splitlines(),
                self.updated.splitlines(),
                lineterm="",
            )
        )[3:]
        if strip_context:
            # find first and last lines with changes
            markers = [line[0] for line in diff]
            start = min(
                markers.index("+") if "+" in markers else len(markers),
                markers.index("-") if "-" in markers else len(markers),
            )
            end = min(
                markers[::-1].index("+") if "+" in markers else len(markers),
                markers[::-1].index("-") if "-" in markers else len(markers),
            )
            diff = diff[start : len(diff) - end]
        return "\n".join(diff)

    @classmethod
    def _from_codeblock(cls, codeblock: str) -> Generator["Patch", None, None]:
        codeblock = codeblock.strip()

        # The markers below are matched with LF endings, so a patch written with
        # CRLF endings never reaches the first one and is rejected as "no
        # `<<<<<<< ORIGINAL`" while the marker sits in the error message. A
        # model on Windows emits exactly that. Collapsing the CRLF endings is
        # only tried when the strict parse found nothing, so the LF path is
        # untouched and a patch that really carries CRs still fails the same way.
        #
        # Only "\r\n" is collapsed, never a lone "\r": read_text_lf keeps those
        # as content, so rewriting them would make the chunk match a different,
        # newline-separated occurrence in the same file.
        try:
            parsed = list(cls._parse_blocks(codeblock))
        except ValueError:
            collapsed = codeblock.replace("\r\n", "\n")
            if collapsed == codeblock:
                raise
            parsed = list(cls._parse_blocks(collapsed))
        yield from parsed

    @classmethod
    def _parse_blocks(cls, codeblock: str) -> Generator["Patch", None, None]:
        # Split the codeblock into multiple patches
        patches = re.split(f"(?={re.escape(ORIGINAL)})", codeblock)

        for patch in patches:
            if not patch.strip():
                continue

            if ORIGINAL not in patch:  # pragma: no cover
                raise ValueError(f"invalid patch, no `{ORIGINAL.strip()}`", patch)

            # First split on ORIGINAL to get the content after it
            _, after_original = re.split(re.escape(ORIGINAL), patch, maxsplit=1)

            # Then split on DIVIDER to get the original content
            if DIVIDER not in after_original:  # pragma: no cover
                raise ValueError("invalid patch format: missing =======")
            original, after_divider = re.split(
                re.escape(DIVIDER), after_original, maxsplit=1
            )

            # Finally split on UPDATED to get the modified content
            # Use UPDATED[1:] to ignore the leading newline in the marker,
            # allowing us to detect truly empty content between ======= and >>>>>>> UPDATED
            if after_divider.startswith(UPDATED[1:]):
                # Special case: empty content followed immediately by UPDATED marker
                modified = ""
                rest = after_divider[len(UPDATED[1:]) :]
            else:
                if UPDATED not in after_divider:  # pragma: no cover
                    raise ValueError("invalid patch format: missing >>>>>>> UPDATED")
                modified, rest = re.split(re.escape(UPDATED), after_divider, maxsplit=1)

                # Check for extra ======= markers in the updated content
                # Match a whole line of exactly 7 equals signs, not a text prefix.
                # This avoids matching longer sequences like RST heading underlines
                # (e.g., ===================) while still catching actual extra dividers.
                # Also match at the very start: an ORIGINAL ending in a 7-character
                # underline (e.g. "Install\n=======") makes the real divider the
                # first line of the updated text.
                if re.search(r"(?:^|\n)=======(?=\r?\n|\r?$)", modified):
                    raise ValueError(
                        "invalid patch format: extra ======= marker found in updated content. "
                        "Use only one ======= between original and updated content. "
                        "If the file contains a literal ======= line (such as an RST "
                        "heading underline), leave that line out of both patch chunks "
                        "when possible, or use `save` to rewrite the file."
                    )

            remainder = rest.replace("\r\n", "\n")
            if (
                "<<<<<<< ORIGINAL" in rest
                or DIVIDER in "\n" + remainder
                or UPDATED in "\n" + remainder
            ):
                # Hunks are split on the LF ORIGINAL marker above, so a following
                # hunk whose markers use CRLF never becomes its own segment: it
                # used to be dropped here while the earlier hunks still applied.
                # Parse trailing hunks one by one instead of losing the edit, and
                # keep the body intact when only the opener is CRLF so a trailing
                # content CR before an LF divider stays part of ORIGINAL. The
                # divider and closing markers are checked too: a near-miss opener
                # (different case or spacing) still leaves those in the remainder
                # and must not be dropped in silence either.
                if ORIGINAL not in remainder:
                    raise ValueError(
                        "invalid patch format: a hunk after `>>>>>>> UPDATED` "
                        "could not be parsed. Use the same LF markers for every hunk."
                    )
                yield Patch(original, modified)
                first_trailing = re.search(r"<<<<<<< ORIGINAL(?:\r\n|\n)", rest)
                if first_trailing is None:  # pragma: no cover
                    raise ValueError(
                        "invalid patch format: a hunk after `>>>>>>> UPDATED` "
                        "could not be parsed. Use the same LF markers for every hunk."
                    )
                prefix = rest[: first_trailing.start()]
                if re.search(r"(?m)^(?:<<<<<<<|=======|>>>>>>>)", prefix):
                    raise ValueError(
                        "invalid patch format: a hunk after `>>>>>>> UPDATED` "
                        "could not be parsed. Use the same LF markers for every hunk."
                    )
                trailing_rest = rest[first_trailing.start() :]
                for block in re.split(
                    r"(?=<<<<<<< ORIGINAL(?:\r\n|\n))", trailing_rest
                ):
                    if not block.strip():
                        continue
                    candidate = block.replace(
                        "<<<<<<< ORIGINAL\r\n", "<<<<<<< ORIGINAL\n", 1
                    )
                    try:
                        trailing = list(cls._from_codeblock(candidate))
                    except ValueError:
                        if "\r\n" not in candidate:
                            raise
                        trailing = list(
                            cls._from_codeblock(candidate.replace("\r\n", "\n"))
                        )
                    yield from trailing
                continue

            yield Patch(original, modified)

    @classmethod
    def from_codeblock(cls, codeblock: str) -> Generator["Patch", None, None]:
        # Keep comment text literal; implicit omission markers discard edits and
        # let mismatched ORIGINAL context pass as a wildcard.
        yield from cls._from_codeblock(codeblock)


def apply(codeblock: str, content: str, *, preserve_line_endings: bool = False) -> str:
    """
    Applies multiple patches in ``codeblock`` to ``content``.
    Provides detailed error messages when patches fail.
    """
    patches = list(Patch.from_codeblock(codeblock))
    total_hunks = len(patches)
    new_content = content

    for i, patch in enumerate(patches, 1):
        try:
            # After the first hunk the text is half patched: line numbers and
            # excerpts from it would not match the file.
            new_content = patch.apply(
                new_content,
                hint_lines=i == 1,
                preserve_line_endings=preserve_line_endings,
            )
        except ValueError as e:
            error_msg = str(e.args[0]) if e.args else str(e)
            # Create a preview of the failing hunk (first few lines)
            original_preview = patch.original[:100].replace("\n", "\\n")
            if len(patch.original) > 100:
                original_preview += "..."

            if total_hunks == 1:
                raise ValueError(error_msg) from None
            status = f"Hunk {i}/{total_hunks} failed"
            if i > 1:
                # apply() is all-or-nothing: the file is only written on success
                status += (
                    f" ({i - 1} hunk(s) before it matched, but no changes were written;"
                    " fix this hunk and resend the full patch)"
                )
            raise ValueError(
                f"{status}: {error_msg}\nFailed hunk starts with: {original_preview!r}"
            ) from None

    return new_content


def normalize_patch_text(text: str) -> str:
    """Normalize model-emitted CRLF and lone CR in patch text to LF.

    Only the patch is normalized. The file's own lone ``"\\r"`` characters are
    content and must survive an edit elsewhere (see ``read_text_lf``).
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def preview_patch(content: str, path: Path | None) -> str | None:
    """Prepare preview content for patch operation."""
    try:
        patches = Patch.from_codeblock(content)
        return "\n@@@\n".join(p.diff_minimal() for p in patches)
    except ValueError as e:
        raise ValueError(f"Invalid patch: {e.args[0]}") from None


def execute_patch_impl(
    content: str, path: Path | None
) -> Generator[Message, None, None]:
    """Actual patch implementation."""
    if path is None:
        raise ValueError("Path is required to apply a patch")

    # Print full path to give agent feedback about exactly which file is being patched
    path_display = path
    path = resolve_in_workspace(path)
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

    try:
        if path.exists() and not path.is_file():
            raise ValueError(f"Cannot patch non-regular file `{path}`")

        # Keep lone "\r" characters: universal-newline mode would turn them into
        # line breaks on write-back, even far away from the patched hunk.
        original_content = path.read_bytes().decode("utf-8")

        # Carry the actual matched span through every hunk, including repeats.
        patched_content = apply(content, original_content, preserve_line_endings=True)

        # Compare token counts and generate warnings
        patch_len = len(content)
        full_file_len = len(patched_content)
        warnings = []
        if patch_len > 1000 and patch_len > full_file_len:
            warnings.append(
                "Note: The patch was big and larger than the file. In the future, try writing smaller patches or use the save tool instead."
            )

        # Write the patched content, keeping the file's line endings

        # Re-check before the write: the read above is fast but not atomic with this write.
        if path.exists() and not path.is_file():
            raise ValueError(f"Cannot patch non-regular file `{path}`")
        # Each hunk already restored its own endings; do not normalize again.
        text = patched_content
        # Validate UTF-8 before staging the replacement.
        text.encode("utf-8")

        # Hooks keep their LF-normalized contract; only the disk write is raw.
        hook_content = text.replace("\r\n", "\n")
        # file.patch.pre: same arguments as file.save.pre, so one hook function
        # can serve both. ``content`` is the full patched file text.
        yield from trigger_hook(
            HookType.FILE_PATCH_PRE,
            log=None,
            workspace=None,
            path=path,
            content=hook_content,
        )

        write_text_preserving_original(path, text, newline="")

        # file.patch.post: only after a successful write (as for file.save.post).
        yield from trigger_hook(
            HookType.FILE_PATCH_POST,
            log=None,
            workspace=None,
            path=path,
            content=hook_content,
            created=False,
        )

        # Return success message with any warnings
        warnings_str = "\n".join(warnings)
        yield Message(
            "system",
            f"Patch successfully applied to `{path_with_tilde(path)}`\n{warnings_str}".strip(),
        )

    except FileNotFoundError:
        raise ValueError(
            f"Patch failed: No such file or directory `{path}` (pwd: `{current_workspace()}`)"
        ) from None
    except UnicodeEncodeError as e:
        raise ValueError(
            f"Patch failed: content is not encodable as UTF-8 at character {e.start}."
        ) from None
    except UnicodeDecodeError as e:
        # Subclass of ValueError whose args[0] is just the codec name ("utf-8")
        raise ValueError(
            f"Patch failed: `{path}` is not valid UTF-8 (byte 0x{e.object[e.start]:02x}"
            f" at offset {e.start}). Edit it with the shell tool (e.g. sed, iconv) instead."
        ) from None
    except ValueError as e:
        raise ValueError(f"Patch failed: {e.args[0]}") from None


def execute_patch(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Applies the patch."""
    if code is None and kwargs is not None:
        code = kwargs.get("patch", code)

    if not code:
        yield Message("system", "Error: No patch provided by the assistant")
        return

    yield from execute_with_confirmation(
        code,
        args,
        kwargs,
        execute_fn=execute_patch_impl,
        get_path_fn=get_path,
        preview_fn=preview_patch,
        preview_lang="diff",
        confirm_msg=f"Apply patch to {get_path(code, args, kwargs)}?",
        allow_edit=True,
    )


tool = ToolSpec(
    name="patch",
    desc="Apply a patch to a file",
    instructions=instructions,
    examples=examples,
    execute=execute_patch,
    block_types=["patch"],
    parameters=[
        Parameter(
            name="path",
            type="string",
            description="The path of the file to patch.",
            required=True,
        ),
        Parameter(
            name="patch",
            type="string",
            description=f"The patch to apply. Use conflict markers! Example:\n{patch_content}",
            required=True,
        ),
    ],
    hints=frozenset({"file-ops", "destructive"}),
)
__doc__ = tool.get_doc(__doc__)
