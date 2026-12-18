"""Markdown fence recognition shared by block extraction and thinking-tag scans."""

import re


def _is_valid_lang_tag(potential_lang: str) -> bool:
    # A backtick in the info string means inline code, not an opener (#6022).
    return (
        bool(potential_lang)
        and "`" not in potential_lang
        and (potential_lang[0].isalnum() or potential_lang[0] in "_/.~")
    )


def _recover_repeated_closer(line: str, after_triple_closer: bool) -> str:
    """Strip a duplicated triple closer unless the caller confirmed a wide pair."""
    if after_triple_closer and re.match(r"^`{6}[^`\s]", line):
        return line[3:]
    return line


# Languages where a bare fence at depth 1 is never a nested opener.
# Shell/ipython have no triple-backtick syntax; the look-ahead heuristic
# only produces false positives (swallowing prose + output blocks into
# the command). See gptme/gptme#3697.
_EXEC_LANGS = frozenset(
    {
        "shell",
        "sh",
        "bash",
        "zsh",
        "fish",
        "ksh",
        "nu",
        "ps1",
        "powershell",
        "ipython",
        "py",  # python tool block type, executed like ipython
    }
)

# gptme tool tags that start a new call. A following fence with one of these
# confirms that a non-exec block (save/patch) closed, even without a blank
# line (gptme/gptme#6520). Documentation langs (python, bash, json, text)
# stay nested examples inside the file body.
_TOOL_OPENER_LANGS = frozenset(
    {
        "shell",
        "ipython",
        "py",
        "save",
        "append",
        "patch",
        "patch_many",
        "read",
        "morph",
        "hashline_edit",
        "tmux",
        "complete",
    }
)

# gptme's own shell-result framing. If the model writes this in a reply, the
# text is not a real tool result (gptme/gptme#6520).
_RAN_COMMAND_PREFIXES = ("Ran command:", "Ran allowlisted command:")


# A bare run cannot be both a closer and a tagged opener.
_JOINED_FENCE = re.compile(r"^`{3,}[^`\s]")


def _is_tool_opener_line(line: str) -> bool:
    """True if ``line`` opens a gptme tool block (```shell, ```save path, …)."""
    match = _match_fence_opener(line)
    if not match:
        return False
    tag = line[match.end() :].strip().split(" ", 1)[0]
    return tag in _TOOL_OPENER_LANGS


def _is_glued_result_closer(line: str) -> bool:
    """True if a fence has gptme's 'Ran command' framing glued onto it.

    That line is a closer with trailing junk, not a language-tagged opener.
    """
    match = re.match(r"^(`{3,})", line)
    if not match:
        return False
    rest = line[match.end() :].lstrip()
    return rest.startswith(_RAN_COMMAND_PREFIXES)


def _is_hallucinated_result_line(line: str) -> bool:
    """True if this assistant line is gptme's own tool-result framing."""
    if _is_glued_result_closer(line):
        return True
    return line.lstrip().startswith(_RAN_COMMAND_PREFIXES)


def _rewrite_hallucinated_result_line(line: str) -> str:
    """Keep a glued closer as a bare fence; drop a standalone result line."""
    if _is_glued_result_closer(line):
        match = re.match(r"^(`{3,})", line)
        assert match is not None
        return match.group(1)
    return ""


def strip_hallucinated_tool_results(content: str) -> str:
    """Drop gptme-style tool results the model wrote itself (gptme/gptme#6520).

    A ``Ran command:`` line outside a fence, or a closing fence with that
    framing glued on, is not a real tool result. Keep a glued closer as a
    bare fence so the preceding tool call still parses; drop the rest.
    File content inside save/patch blocks is left alone.
    """
    if "Ran command:" not in content and "Ran allowlisted command:" not in content:
        return content
    lines = content.split("\n")
    kept: list[str] = []
    prefix = ""
    for line in lines:
        if _is_hallucinated_result_line(line) and _hallucinated_result_is_actionable(
            prefix + line, line
        ):
            rewritten = _rewrite_hallucinated_result_line(line)
            if rewritten:
                kept.append(rewritten)
            break
        kept.append(line)
        prefix += line + "\n"
    return "\n".join(kept)


def _hallucinated_result_is_actionable(output: str, line: str) -> bool:
    """True if ``line`` is fake tool output rather than file/example content."""
    if _is_glued_result_closer(line):
        return True
    if not _is_hallucinated_result_line(line):
        return False
    # Lazy import: extraction state lives in codeblock, which imports this module.
    from .codeblock import _line_fence_states

    states = _line_fence_states(output)
    if not states:
        return True
    depth, _, _ = states[-1]
    return depth == 0


def _match_fence_opener(line: str) -> re.Match[str] | None:
    """Match a backtick fence opener at the start of ``line``.

    CommonMark forbids backticks in a backtick fence's info string, so a line
    starting with inline code such as ```ls``` is prose, not an opener (#6022).
    """
    match = re.match(r"^(`{3,})", line)
    if match and "`" in line[match.end() :]:
        return None
    return match


def _wide_fence_openers(lines: list[str], *, streaming: bool = False) -> set[int]:
    """Distinguish a complete wide block from a repeated/joined triple closer.

    A six-tick opener followed by a triple closer still needs recovery. Prefer
    the original width only with a matching six-tick closer, counting tagged
    examples inside the block. Index once, not once per ambiguous opener.
    """
    # Reserve bare six-tick output pairs from the right, but only within
    # one run of untagged fences. A tagged block of ANY width starts a
    # separate run: its closer (or a literal six in its body) must never
    # affect the preceding save. Two bare sixes leave a recovered triple
    # plus output; three leave a wide closer plus output.
    output_openers: set[int] = set()
    unmatched = False
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if not line.startswith("```"):
            continue
        if line.rstrip() == "``````":
            if unmatched:
                output_openers.add(i)
            unmatched = not unmatched
        elif (opener := _match_fence_opener(line)) and line[opener.end() :].strip():
            unmatched = False

    stack: list[tuple[int, bool]] = []
    wide: set[int] = set()
    triple_boundary: set[int] = set()
    for i, line in enumerate(lines):
        if not line.startswith("```"):
            continue
        match = _match_fence_opener(line)
        if not match:
            continue
        width = match.end()
        tag = line[width:].strip()
        if _is_valid_lang_tag(tag):
            # Exec languages already accept a wider closer on a triple
            # opener. Keep their existing recovery precedence.
            candidate = (
                width == 6 and not line[width].isspace() and tag not in _EXEC_LANGS
            )
            # A blank line after a literal triple can arrive before the
            # six-tick closer. Never signal a completed file write from that
            # prefix; defer duplicate-closer recovery to the final parse.
            if (
                streaming
                and candidate
                and tag.partition(" ")[0] in {"save", "append", "patch", "patch_many"}
            ):
                wide.add(i)
            stack.append((i, candidate))
        elif not tag and stack:
            start, candidate = stack[-1]
            if candidate:
                # A literal bare triple (or any other width) is file content.
                # Only a tagged example nested inside this pair can consume it.
                if width != 6:
                    if (
                        width == 3
                        and i + 1 < len(lines)
                        and (not lines[i + 1].strip() or lines[i + 1].startswith("```"))
                    ):
                        triple_boundary.add(start)
                    continue
                if start not in triple_boundary or i not in output_openers:
                    wide.add(start)
            stack.pop()
    return wide
