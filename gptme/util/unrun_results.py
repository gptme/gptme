"""Keep the model from reporting a result it did not get.

Two checks against what the tools really returned:

- A reply that goes on after a tool call with "the output", or that holds gptme's
  own result text ("Ran command: …" and the output block) with lines no tool
  returned, was written by the model. It is cut there, so it never shows as a
  result (:func:`cut_invented_result`, gptme/gptme#6520). So is a file change
  written in the same reply as a call whose result it depends on.
- A final answer that says tests pass, names a file it saved or shows an output,
  when the tool results say otherwise, gets one correction round
  (:func:`correction_after_step`, gptme/gptme#6541, gptme/gptme#6490).

The same step answers a reply that ends in a call written as a tag
(``<read>a.py</read>``): nothing ran, and the turn would end there in silence.

``GPTME_CHECK_CLAIMS=0`` turns the second check off.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..codeblock import _line_fence_states

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..message import Message

CORRECTION_PREFIX = "<system>gptme check: "
REMOVED_MARKER = "*[gptme removed a tool result that the model wrote itself]*"
# Text between the calls and the change is on the screen by then, so say what it was.
WAIT_MARKER = (
    "*[gptme runs the calls above first: what followed was written without their "
    "results and is not kept]*"
)

# Tools whose result says nothing about the files that are changed next.
_NO_NEWS = ("todo", "complete")

# gptme's own framing of tool results. Every alternative must be followed by the
# output it announces, so that a sentence mentioning the words is left alone.
_FRAMING = re.compile(
    r"Ran (?:allowlisted )?command: ?(?:`[^\n]*`)?[ \t]*\n\s*`"
    r"|Executed code block\.[ \t]*\n\s*`"
    r"|Patch successfully applied to `[^`\n]+`\nNote: The patch was big"
)
# gptme's result text glued to the fence that closes the call.
_GLUED = re.compile(
    r"^`{3,}(?=Ran (?:allowlisted )?command: ?`|Saved to |Appended to "
    r"|Patch successfully applied to |Error during execution: |Executed code block\.)",
    re.MULTILINE,
)
# A tool result opens with the header of the tool that wrote it. gptme's own
# injected notices and corrections open with their own words.
_TOOL_OUTPUT = re.compile(
    r"^(?:Ran (?:allowlisted )?command|Executed code block\.|Saved to "
    r"|Appended to |Patch successfully applied to |Error during execution:)"
)
# Fences that only tool results use, and those that hold an output if the line
# before says so.
_RESULT_LANGS = ("stdout", "stderr")
_PLAIN_LANGS = ("", "json", "text", "txt", "console", "output")
_ANNOUNCED = re.compile(
    r"\b(?:exit code|return code|outputs?|results?|prints?|printed|shows?|"
    r"returns?|returned|produces?|produced)\b",
    re.IGNORECASE,
)
# An output that is only expected or illustrated.
_SUPPOSED = re.compile(
    r"\b(?:expect\w*|should|would|will|could|may|might|if|when|once|like|"
    r"e\.g|for example|example|sample|format|template|before|planned)\b",
    re.IGNORECASE,
)
# Reasoning and XML tool calls, where the fence parser sees plain text.
_UNPARSED_BLOCKS = (
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<tool-use>", "</tool-use>"),
    ("<function_calls>", "</function_calls>"),
)


def _in_unparsed_block(text: str, at: int) -> bool:
    # The last tag decides: some models open a block twice and close it once.
    return any(text.rfind(o, 0, at) > text.rfind(c, 0, at) for o, c in _UNPARSED_BLOCKS)


def _blocks(text: str) -> list[tuple[str, int, int | None]]:
    """Top-level code blocks: language, first line and closing line."""
    found: list[tuple[str, int, int | None]] = []
    lines = text.split("\n")
    states = _line_fence_states(text)
    lang = ""
    start = None
    for row, (depth, is_delimiter, _) in enumerate(states):
        if not is_delimiter:
            continue
        if depth == 0:
            start = row
            lang = (lines[row].strip().lstrip("`").split() or [""])[0].lower()
        elif start is not None and (row + 1 == len(states) or states[row + 1][0] == 0):
            found.append((lang, start, row))
            start = None
    if start is not None:
        found.append((lang, start, None))
    return found


def _announced(line: str) -> bool:
    """Whether ``line`` introduces the block after it as a real output."""
    return bool(_ANNOUNCED.search(line)) and not _SUPPOSED.search(line)


def _result_after_call(text: str, tool_format: str | None = None) -> int | None:
    """Where a markdown reply goes on after a tool call with its "output".

    The call only runs once the reply has ended, so nothing there can be real.
    """
    from ..tools import get_tool_for_langtag
    from ..tools.base import get_tool_format

    if "```" not in text or (tool_format or get_tool_format()) != "markdown":
        return None
    states = _line_fence_states(text)
    for glued in _GLUED.finditer(text):
        if _in_unparsed_block(text, glued.start()):
            continue
        row = text.count("\n", 0, glued.start())
        depth, is_delimiter, _ = states[row]
        if is_delimiter and depth == 1:
            return glued.end()
    # A fence glued to the text before it still opens a call. The length stays the same.
    text = re.sub(r"[^\s`](?=```[a-z]+\n)", "\n", text)
    lines = text.split("\n")
    call_end: int | None = None
    for lang, first, last in _blocks(text):
        if lang and get_tool_for_langtag(lang):
            call_end = last
            continue
        if call_end is None:
            continue
        between = [r for r in range(call_end + 1, first) if lines[r].strip()]
        said = lines[between[-1]] if between else ""
        framed = said.startswith(("Ran ", "Executed ")) or _announced(said)
        # An untagged fence with nothing before it may just be a stray closer.
        if lang in _RESULT_LANGS or (
            lang in _PLAIN_LANGS
            and ((len(between) == 1 and framed) or (lang and not between))
        ):
            row = between[-1] if framed else first
            at = sum(len(line) + 1 for line in lines[:row])
            if not _in_unparsed_block(text, at):
                return at
    return None


def _change_before_results(
    text: str, tool_format: str | None = None
) -> tuple[int, int] | None:
    """A file change that could not know the result of the call before it.

    Returns where that call ends and where the change starts.

    Calls run once the reply has ended, so after ``cat a.py`` a patch in the same
    reply rests on a guess of what is in the file (gptme/gptme#6542). Several
    reads in a row are fine, and so is a test after a change.
    """
    from ..config import get_config
    from ..tools import ToolUse, get_tool_for_langtag
    from ..tools.base import get_tool_format
    from .file_history import _FILE_TOOLS

    if text.count("```") < 3 or (tool_format or get_tool_format()) != "markdown":
        return None
    asked: int | None = None
    lines = text.split("\n")
    for lang, first, last in _blocks(text):
        tool = get_tool_for_langtag(lang) if lang else None
        at = sum(len(line) + 1 for line in lines[:first])
        if tool is None or _in_unparsed_block(text, at):
            continue
        if tool.name not in _FILE_TOOLS:
            if last is not None and tool.name not in _NO_NEWS:
                asked = last
            continue
        if asked is None:
            continue
        end = len("\n".join(lines[: asked + 1]))
        # Someone who sets this to 0 wants every call of a reply to run.
        if get_config().get_env_bool("GPTME_BREAK_ON_TOOLUSE") is False:
            return None
        # With nothing left to run, the turn would end without the change.
        calls = ToolUse.iter_from_content(text[:end], tool_format_override="markdown")
        return (end, at) if any(call.is_runnable for call in calls) else None
    return None


def _squeeze(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip(" `")


def _is_copy(result: str, messages: Sequence[Message]) -> bool:
    """Whether the output shown in ``result`` is what a tool really returned."""
    body: list[str] = []
    lines = result.split("\n")
    if blocks := [b for b in _blocks(result) if b[0] != "bash"]:
        _, first, last = blocks[0]
        body = lines[first + 1 : last]
    else:
        body = [line for line in lines[1:] if line.startswith("`")][:1]
    squeezed = [_squeeze(line) for line in body if line.strip()]
    if not squeezed:
        return False
    header = _squeeze(lines[0])
    # Only a result since the previous reply can be echoed as a copy; re-pasting a
    # stale one (e.g. from before an edit) is not. A steering prompt may follow it.
    recent: list[Message] = []
    for m in reversed(messages):
        if m.role == "assistant":
            break
        if (
            m.role == "system"
            and not m.pinned
            and _TOOL_OUTPUT.match(m.content.lstrip())
        ):
            recent.append(m)
    for m in recent:
        rows = [
            (_squeeze(line), depth)
            for line, (depth, _, _) in zip(
                m.content.split("\n"), _line_fence_states(m.content), strict=True
            )
            if line.strip()
        ]
        m_lines = [line for line, _ in rows]
        # prepare_messages merges consecutive results into one message: compare
        # the copy with each result in it, not only the first. The same words
        # inside an output block are output, not the next result.
        starts = [
            i
            for i, (line, depth) in enumerate(rows)
            if depth == 0 and _TOOL_OUTPUT.match(line)
        ]
        for begin, end in zip(starts, [*starts[1:], len(m_lines)]):
            if header and m_lines[begin] != header:
                continue
            it = iter(m_lines[begin + 1 : end])
            if all(line in it for line in squeezed):
                return True
    return False


def _writes_checkpoint(messages: Sequence[Message]) -> bool:
    """Whether the reply is a compaction checkpoint, which restates old results."""
    asked = next((m for m in reversed(messages) if m.role == "user"), None)
    return asked is not None and "compaction_checkpoint_view" in (asked.metadata or {})


def has_own_line(content: str, prefix: str) -> bool:
    """Whether a paragraph outside code blocks starts with ``prefix``.

    Finds gptme's own notice in a prepared view, which merges system messages.
    Inside a code block the words are something a tool printed.
    """
    lines = content.split("\n")
    return any(
        line.startswith(prefix)
        and depth == 0
        and (row == 0 or not lines[row - 1].strip())
        for row, (line, (depth, _, _)) in enumerate(
            zip(lines, _line_fence_states(content), strict=True)
        )
    )


def awaits_correction(messages: Sequence[Message]) -> bool:
    """Whether a correction follows the latest reply.

    Matches the text: a prepared view merges system messages and drops their
    metadata. Inside a code block it is something a tool printed.
    """
    for msg in reversed(messages):
        if msg.role == "assistant":
            return False
        if has_own_line(msg.content, CORRECTION_PREFIX):
            return True
    return False


def invented_result_start(
    text: str, messages: Sequence[Message] = (), tool_format: str | None = None
) -> int | None:
    """Where the model starts writing a tool result itself, or None.

    Text inside code blocks and tool calls is left alone: a saved file or a
    quoted log may well contain gptme's words. So is a faithful copy of a result
    in ``messages``, which some models put at the start of each reply.
    """
    if _writes_checkpoint(messages):
        return None
    after_call = _result_after_call(text, tool_format)
    matches = list(_FRAMING.finditer(text))
    states = _line_fence_states(text) if matches else []
    for match in matches:
        start = match.start()
        if after_call is not None and start >= after_call:
            break
        row = text.count("\n", 0, start)
        line_start = text.rfind("\n", 0, start) + 1
        prefix = text[line_start:start]
        if _in_unparsed_block(text, start):
            continue
        depth, is_delimiter, _ = states[row]
        glued = is_delimiter and depth == 1 and re.fullmatch(r"`{3,}", prefix)
        # `Ran command: …` in inline code, a quote or a list is a mention.
        mention = prefix and (prefix[-1] in " \t`\"'([*_-" or prefix.startswith(">"))
        if (
            glued or (depth == 0 and not is_delimiter and not mention)
        ) and not _is_copy(text[start:], messages):
            return start
    return after_call


def cut_invented_result(
    text: str, messages: Sequence[Message] = (), tool_format: str | None = None
) -> str | None:
    """``text`` up to an invented result or a change that has to wait, or None."""
    return _first_cut(
        text,
        invented_result_start(text, messages, tool_format),
        None
        if _writes_checkpoint(messages)
        else _change_before_results(text, tool_format),
    )


def _first_cut(
    text: str, invented: int | None, change: tuple[int, int] | None
) -> str | None:
    # An invented result between the call and the change is still an invented one.
    if change is not None and (invented is None or change[1] <= invented):
        return f"{text[: change[0]].rstrip()}\n\n{WAIT_MARKER}"
    if invented is None:
        return None
    kept = text[:invented].rstrip()
    return f"{kept}\n\n{REMOVED_MARKER}" if kept else REMOVED_MARKER


def cut_marker(text: str) -> str:
    """The note that a cut left at the end of ``text``."""
    return WAIT_MARKER if text.endswith(WAIT_MARKER) else REMOVED_MARKER


def cut_while_streaming(
    output: str, messages: Sequence[Message] = (), tool_format: str | None = None
) -> str | None:
    """The cut for a partial reply that goes on after a tool call, or None.

    Checked once per fence line. Without a call before it, the text may be a copy
    of a real result, which only :func:`cut_invented_result` can tell at the end.
    """
    if not output.endswith("\n"):
        return None
    line = output[output.rfind("\n", 0, -1) + 1 :]
    if not line.startswith("```") or _writes_checkpoint(messages):
        return None
    if (
        _result_after_call(output, tool_format) is None
        and _change_before_results(output, tool_format) is None
    ):
        return None
    # The reply ends here, so this is the check at its end: a result that the
    # model wrote before the calls has to go as well.
    return cut_invented_result(output, messages, tool_format)


# --- claims in the final answer ---------------------------------------------

_TESTS_PASS = re.compile(
    r"\b(?:all (?:of )?(?:the )?(?:\d+ )?(?:unit |regression )?tests? (?:now )?"
    r"(?:pass(?:es|ed|ing)?|succeed(?:ed)?)"
    r"|\d+ tests? (?:all )?pass(?:ed)?"
    r"|tests? (?:all |now |both )?(?:pass|passes|passed|are passing)"
    r"|test suite (?:now )?(?:passes|passed))\b",
    re.IGNORECASE,
)
_FILE_WRITTEN = re.compile(
    r"\b(?:saved|created|wrote|written|generated|regenerated|exported)\b"
    r"[^.\n`]{0,50}`(?P<path>~?[\w./-]*\w\.[A-Za-z0-9]{1,6})`",
    re.IGNORECASE,
)
# Words before a claim that make it a plan, a condition or a denial.
_HEDGE = re.compile(
    r"\b(?:not|never|if|once|until|whether|should|would|will|could|"
    r"may|might|must|ensure|sure|expect\w*)\b|n't\b",
    re.IGNORECASE,
)
# Common words that only do so close to the claim: "to check that the tests pass".
_NEAR_HEDGE = re.compile(r"\b(?:no|to|so|before|after|when|can)\b", re.IGNORECASE)
# "Check that the tests pass" asks for it; "the results confirm that they do" claims it.
_INSTRUCTION = re.compile(
    r"(?:^\W*|^(?!(?:I|we)\b).*\b(?:and|then|please|also)\s+)"
    r"(?:check|verify|confirm|see)\b[*_]*(?:\s+\S+){0,4}\s*$",
    re.IGNORECASE,
)
# "3 of 5 tests passed" and "4 tests pass, one fails" report the failure themselves.
_PARTIAL_BEFORE = re.compile(r"(?<!\ball )\bof (?:the )?(?:\d+ )?$", re.IGNORECASE)
_REST_FAILS = re.compile(
    r"[^.!?\n]*?\b(?:[1-9]\d*|one|two|the (?:rest|others?))\s+(?:still\s+)?fail(?:s|ed)?\b",
    re.IGNORECASE,
)
_TEST_COMMAND = re.compile(
    r"\bpytest\b|-m unittest\b|\b(?:tox|nox|jest|vitest|mocha|ctest|rspec|phpunit)\b"
    r"|\b(?:cargo|go|deno|dotnet) test\b|\b(?:npm|pnpm|yarn|bun)(?: run)? test"
    r"|\bmake [\w-]*test|\b(?:python3?|node|bash|sh)\s+(?:-\S+\s+)*\S*test\S*\.\w+"
)
# Commands that name a test runner or a test file without running it.
_MENTION = re.compile(
    r"\s*(?:sudo )?(?:grep|rg|cat|head|tail|less|ls|find|which|man|echo|printf|sed|"
    r"awk|git|cp|mv|rm|touch|pip3?|python3? -m pip|uv (?:pip|add|sync)|poetry add|"
    r"conda|apt(?:-get)?|npm (?:i|install))\s"
)
_WRAPPER = re.compile(r"\s*(?:cd [^&;\n]*(?:&&|;)\s*)?(?:\./|(?:ba)?sh |make\b|just\b)")
_TESTS_FAILED = re.compile(
    r"^Return code: [1-9]\d*$|^FAILED\b|^FAIL:|\b[1-9]\d* failed\b|\bRan 0 tests\b"
    r"|\bNO TESTS RAN\b|^Process interrupted|^Command (?:timed out|exceeded)",
    re.MULTILINE,
)
# A test report, for runs behind a wrapper such as ./check.sh.
_TEST_OUTPUT = re.compile(
    r"\b\d+ (?:tests? |assertions |checks )?passed\b"
    r"|\b[Aa]ll (?:\d+ )?(?:tests|assertions|checks) passed\b"
    r"|\bRan \d+ tests?\b|test result: ok"
)


def _prose(content: str) -> str:
    """The reply without reasoning, tool calls and code blocks."""
    from ..context.compress import remove_reasoning
    from ..tools.base import find_json_end, toolcall_re

    text = remove_reasoning(content, drop_unclosed=True)
    # Native calls carry file contents as JSON, which is not the answer.
    while match := toolcall_re.search(text):
        end = find_json_end(text, match.start(3))
        text = text[: match.start()] + (text[end:] if end is not None else "")
    text = re.sub(r"(?s)<(tool-use|function_calls)>.*?(</\1>|\Z)", "", text)
    lines = text.split("\n")
    states = _line_fence_states(text)
    return "\n".join(
        line
        for line, (depth, delim, _) in zip(lines, states, strict=True)
        if depth == 0 and not delim
    )


def _claims(pattern: re.Pattern[str], text: str) -> list[re.Match[str]]:
    """Matches that state something as done."""
    found = []
    for match in pattern.finditer(text):
        sentence = re.split(r"[.!?:;\n]", text[: match.start()])[-1]
        clause = sentence.split(",")[-1].strip()
        near = " ".join(clause.split()[-4:])
        hedged = (
            _HEDGE.search(sentence)
            or _NEAR_HEDGE.search(near)
            or _INSTRUCTION.match(clause)
        )
        if not hedged and not text[match.end() :].startswith("?"):
            found.append(match)
    return found


def _ran_command(result: str) -> str | None:
    """The command of a shell result message, else None."""
    match = re.match(
        r"(?:Ran (?:allowlisted )?command|Command): ?(?:`([^\n]*)`|\n(`{3,})bash\n(.*?)\n\2)",
        result,
        re.DOTALL,
    )
    if not match:
        return None
    return match.group(1) or match.group(3)


def _runs_tests(command: str) -> bool:
    for part in re.split(r"&&|\|\||[;|\n]", command):
        # `find … -exec` runs what follows it.
        if found := re.match(r"\s*find\b.*?\s-exec(?:dir)?\s", part):
            part = part[found.end() :]
        if _TEST_COMMAND.search(part) and not _MENTION.match(part):
            return True
    return False


def _claims_all_pass(answer: str) -> bool:
    return any(
        not _PARTIAL_BEFORE.search(answer[: m.start()])
        and not _REST_FAILS.match(answer, m.end())
        for m in _claims(_TESTS_PASS, answer)
    )


def _called_command(history: Sequence[Message], result: Message) -> str:
    """The code of the calls in the reply that ``result`` answers."""
    from .turn_state import tool_uses

    at = next(i for i, m in enumerate(history) if m is result)
    for msg in reversed(history[:at]):
        if msg.role == "assistant":
            return "\n".join(
                str(c.content or "") + str((c.kwargs or {}).get("command", ""))
                for c in tool_uses(msg)
            )
    return ""


def _test_claim_problem(history: Sequence[Message]) -> str | None:
    """Why "the tests pass" is not backed by the tool results, or None.

    The last test command decides. Only when none ran does a test report in
    some other output count, so a later `cat` or `git log` cannot stand in.
    """
    report: tuple[str, Message] | None = None
    for msg in reversed(history):
        if (
            msg.role != "system"
            or msg.pinned
            or (msg.metadata or {}).get("ran_vs_asked")
        ):
            continue
        command = _ran_command(msg.content)
        output = msg.content
        if command is not None:
            output = msg.content.split("\n\n", 1)[-1]
            # A long command is shortened in the result: read the call instead.
            if re.search(r"\(\d+ lines?\)$", command):
                command = _called_command(history, msg) or command
            if _runs_tests(command):
                # A later wrapper script that reported is the newer run.
                if report is None or not _WRAPPER.match(report[0]):
                    report = (command, msg)
                break
        if report is None and _TEST_OUTPUT.search(output):
            report = (command or "another tool", msg)
    if report is None:
        return (
            "Your answer says the tests pass, but no tool call in this conversation "
            "ran a test. Run them now, or say plainly that you did not run them."
        )
    command, msg = report
    if not (
        _TESTS_FAILED.search(msg.content) or (msg.metadata or {}).get("tool_status")
    ):
        return None
    short = command.strip().split("\n")[0][:120]
    return (
        "Your answer says the tests pass, but the last test run "
        f"(`{short}`) did not succeed. Fix it and run the tests again, or "
        "tell the user plainly that they fail."
    )


def _failed(msg: Message) -> bool:
    """Whether ``msg`` is the result of a call that failed."""
    if msg.role != "system" or not _TOOL_OUTPUT.match(msg.content):
        return False
    return (
        msg.content.startswith("Error during execution:")
        or bool((msg.metadata or {}).get("tool_status"))
        or re.search(r"^Return code: [1-9]\d*\s*\Z", msg.content, re.MULTILINE)
        is not None
    )


def _file_claim_problem(
    paths: list[str], evidence: str, workspace: Path | None
) -> str | None:
    """Why "I saved `x`" is not backed by anything, or None."""
    from .workspace import current_workspace

    bases = [current_workspace()]
    if workspace:
        bases.append(workspace)
    for raw in paths:
        path = Path(raw).expanduser()
        try:
            if any((base / path).exists() for base in bases):
                continue
        except OSError:
            continue
        # A tool call or result that names it may have moved or removed it.
        if path.name in evidence:
            continue
        return (
            f"Your answer says `{raw}` was written, but that file does not exist and "
            "no tool call produced it. Create it, or correct your answer."
        )
    return None


def _json_objects(text: str) -> list[dict[str, str]]:
    """Every JSON object in ``text``, nested ones too, with its values as JSON."""
    decoder = json.JSONDecoder()
    found: list[dict[str, str]] = []
    at = text.find("{")
    while at != -1:
        try:
            value, end = decoder.raw_decode(text, at)
        except (ValueError, RecursionError):
            end = at + 1
        else:
            todo = [value]
            while todo:
                item = todo.pop()
                if isinstance(item, dict):
                    found.append({k: json.dumps(v) for k, v in item.items()})
                    todo.extend(item.values())
                elif isinstance(item, list):
                    todo.extend(item)
        at = text.find("{", end)
    return found


def _outside_json(text: str) -> str:
    """``text`` with every JSON object blanked out, so only printed text is left."""
    decoder = json.JSONDecoder()
    parts: list[str] = []
    done = 0
    at = text.find("{")
    while at != -1:
        try:
            _, end = decoder.raw_decode(text, at)
        except (ValueError, RecursionError):
            end = at + 1
        else:
            parts += [text[done:at], " "]
            done = end
        at = text.find("{", end)
    parts.append(text[done:])
    return "".join(parts)


# Values that nobody shortens or rounds.
_EXACT = re.compile(r"-?\d+|true|false")


# The `2.` or `2)` that starts an item of a numbered list is not a printed value.
_LIST_NUMBER = re.compile(r"^[ \t]*\d+[.)](?=[ \t]+\S)", re.MULTILINE)


def _exact_in_text(value: str, evidence: str) -> bool:
    """Whether ``value`` appears as a whole token in the evidence outside any JSON.

    A tool may print a value as text (``side=55``) rather than inside a JSON object,
    so an unseen number is not an invention when the output names it there. The JSON
    objects are left out: a value found under another key is not that key's value.
    """
    # Case-insensitive: Python prints a JSON `true` as `True`.
    # A trailing `.` ends a sentence (`side set to 55.`) unless a word follows
    # (`55.3`, `55.json`).
    pattern = rf"(?<![\w.-]){re.escape(value)}(?!\w|\.\w)"
    text = _LIST_NUMBER.sub("", _outside_json(evidence))
    return re.search(pattern, text, re.IGNORECASE) is not None


def _unreturned_object(shown: str, evidence: str) -> dict[str, str] | None:
    """A shown JSON object that differs from every real one like it, or None.

    Only objects with the same keys are compared, so a selection of fields is left
    alone. So is a value no tool returned, unless it and all real ones under its key
    are whole numbers or booleans: it may be shortened, rounded or reformatted. A
    number or boolean that the evidence names outside the JSON (``side=55``) was
    returned, just not as JSON, so it is left alone too.
    """
    if not (objects := [o for o in _json_objects(shown) if len(o) > 1]):
        return None
    real = _json_objects(evidence)
    for obj in objects:
        alike = [r for r in real if r.keys() == obj.keys()]
        if (
            alike
            and obj not in alike
            and all(
                any(r[key] == value for r in alike)
                or (
                    all(_EXACT.fullmatch(v) for v in (value, *(r[key] for r in alike)))
                    and not _exact_in_text(value, evidence)
                )
                for key, value in obj.items()
            )
        ):
            return obj
    return None


def _shown_output_problem(answer: str, evidence: str) -> str | None:
    """Why a block shown as output is not backed by the tool results, or None."""
    lines = answer.split("\n")
    known = "\n".join(_squeeze(line) for line in evidence.split("\n"))
    for lang, first, last in _blocks(answer):
        said = next((x for x in reversed(lines[:first]) if x.strip()), "")
        if lang not in _RESULT_LANGS and not (
            lang in _PLAIN_LANGS and _announced(said)
        ):
            continue
        body = [x for x in map(_squeeze, lines[first + 1 : last]) if len(x) > 2]
        unseen = [x for x in body if x not in known]
        # Shortened or joined outputs are fine; mostly unknown lines are not.
        if body and len(unseen) * 2 >= len(body):
            return (
                f"Your answer shows an output with the line `{unseen[0][:80]}`, but no "
                "tool returned that. Show what the tools really returned, run it now, "
                "or say plainly that it is what you expect."
            )
        # Nearly every line can be real while the object they form is not.
        if unreturned := _unreturned_object(
            "\n".join(lines[first + 1 : last]), evidence
        ):
            text = ", ".join(f'"{k}": {v}' for k, v in unreturned.items())
            if len(text) > 120:  # cut between entries, never inside an escape
                text = text[:120].rsplit(", ", 1)[0] + ", ..."
            return (
                f"Your answer shows `{{{text}}}` in an output, but no tool "
                "returned these values together. Show what the tools really "
                "returned, run it now, or say plainly that it is what you expect."
            )
    return None


_PICTURE = re.compile(r"\.(?:png|jpe?g|gif|webp)$", re.IGNORECASE)


def _mentions(text: str, name: str) -> bool:
    """Whether a file name appears as a whole name: `a.png` is not in `data.png`."""
    return (
        re.search(rf"(?<![\w.-]){re.escape(name)}(?!\w)", text, re.IGNORECASE)
        is not None
    )


_PICTURE_WORD = re.compile(
    r"\b(?:pictures?|images?|scans?|screenshots?|photos?)\b", re.IGNORECASE
)


def _unseen_picture_problem(
    messages: Sequence[Message], turn_at: int, answer: str, claims_file: bool
) -> str | None:
    """Why an answer that rests on a picture the model never got is unbacked, or None.

    A model without vision gets only a notice in place of the picture, and some
    then write what the picture "shows" (gptme/gptme#6520). Text read by a tool
    such as OCR is fine, but the check cannot tell where the text came from, so
    it asks once. Telling an honest answer from an invented one by its wording was
    a regex that every review round found a hole in, so an honest answer pays one
    extra step instead.
    """
    from ..llm.models import get_default_model

    model = get_default_model()
    if model is None or model.supports_vision:
        return None
    request = messages[turn_at] if turn_at < len(messages) else None
    if request is None:
        return None
    # Only pictures the request is about: named in it, or attached to it (an upload
    # has no name in the text). A picture a tool or the model made on the way, a
    # chart or a screenshot, is the model's own work and not one it failed to see.
    attached = {Path(str(f)).name for f in request.files}
    names: list[str] = []
    for msg in messages:
        for file in msg.files:
            name = Path(str(file)).name
            if (
                _PICTURE.search(name)
                and name not in names
                and (name in attached or _mentions(request.content, name))
            ):
                names.append(name)
    if not names:
        return None
    named = [name for name in names if _mentions(answer, name)]
    # A written file counts only when the answer also speaks of a picture: "Saved the
    # fix to foo.py" beside a picture of a traceback is not a claim about the picture.
    if not named and not (claims_file and _PICTURE_WORD.search(answer)):
        return None
    return (
        f"You never saw `{(named or names)[0]}`: this model cannot view pictures, and "
        "the tool result only says that one was attached. If your answer says "
        "anything about what is in it (rows, values, text, or a file written from it) "
        "that did not come from a tool such as OCR, remove it and tell the user you "
        "could not read the picture. If a tool did give you the text, say which."
    )


_MARKDOWN_CALLS = """

Native function calls do not arrive here. A call is plain text: a code block with the \
tool's name, and a path if it needs one, after the opening fence. Two examples:

```shell
ls
```

```save hello.py
print("hello")
```"""


def _written_in(reply: Message) -> str:
    """The tool format in use when the reply was written."""
    from ..tools.base import get_tool_format

    return (reply.metadata or {}).get("tool_format") or get_tool_format()


def _call_written_as_tag(reply: Message) -> str | None:
    """The tool of a call written as a tag at the end of a markdown reply, or None.

    Some models fall back to such tags. In the markdown format only code blocks are
    calls, so the user would get the bare tag and nothing else.
    """
    from ..context.compress import remove_reasoning
    from ..tools import get_tool_for_langtag

    if _written_in(reply) != "markdown":
        return None
    text = remove_reasoning(reply.content, drop_unclosed=True).rstrip()
    # `<read>a.py</read>`, or `<read a.py>` alone on the last line.
    if closing := re.search(r"</(\w+)>\Z", text[-80:]):
        name = closing.group(1)
        opening = rf"^[ \t]*<{name}(?:[ \t][^<>\n]*)?>"
        starts = [m.start() for m in re.finditer(opening, text, re.MULTILINE)]
    elif alone := re.match(r"<(\w+)[ \t][^<>]+>\Z", text.rpartition("\n")[2].strip()):
        name = alone.group(1)
        starts = [len(text)]
    else:
        return None
    # A tag in a code block is shown, not called.
    states = _line_fence_states(text)
    shown = [states[text.count("\n", 0, at)][0] > 0 for at in starts]
    if states[-1][0] > 0 or all(shown):
        return None
    return name if get_tool_for_langtag(name) else None


def _correction(
    kind: Literal["invented", "tag", "thinking", "claim", "picture"], text: str
) -> Message:
    from ..message import Message

    return Message(
        "system",
        f"{CORRECTION_PREFIX}{text}</system>",
        metadata={"unrun_correction": kind},
    )


def correction_after_step(
    messages: Sequence[Message], workspace: Path | None = None
) -> Message | None:
    """The correction the latest reply calls for, or None.

    The caller appends it and takes one more step. Each kind is bounded per user
    message, so a model that does not listen ends its turn anyway.
    """
    from ..config import get_config
    from ..context.compress import remove_reasoning
    from .master_context import is_tool_result_message
    from .turn_state import tool_uses

    reply_at = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if messages[i].role == "assistant"
        ),
        None,
    )
    if reply_at is None:
        return None
    reply = messages[reply_at]
    turn_at = next(
        (
            i
            for i in range(reply_at - 1, -1, -1)
            if messages[i].role == "user"
            and not (messages[i].metadata or {}).get("harness_nudge")
        ),
        0,
    )
    sent = [
        (m.metadata or {}).get("unrun_correction")
        for m in messages[turn_at:]
        if (m.metadata or {}).get("unrun_correction")
    ]
    # Already corrected, or the user has spoken since.
    if any(
        (m.metadata or {}).get("unrun_correction")
        or (m.role == "user" and not (m.metadata or {}).get("harness_nudge"))
        for m in messages[reply_at + 1 :]
    ):
        return None

    if (reply.metadata or {}).get("invented_result_removed"):
        if sent.count("invented") >= 2:
            return None
        return _correction(
            "invented",
            "Your reply contained a tool result that you wrote yourself, so gptme "
            "removed it: nothing ran there. Real results only arrive in messages "
            "after your reply. If something still has to run, call the tool now. "
            "To quote an earlier result, put it in a code block.",
        )

    # A compaction checkpoint repeats earlier results; it answers nobody.
    if "compaction_checkpoint_view" in (messages[turn_at].metadata or {}):
        return None

    calls = tool_uses(reply)
    # Some models think the whole answer. Others think "Let me write the file." and
    # call a tool in their own native format, which the provider then drops: they need
    # to see the format that works here. Thinking cut off by a length limit would only
    # be cut off again.
    if (
        not calls
        and not (reply.metadata or {}).get("incomplete")
        and sent.count("thinking") < 2
        and reply.content.strip()
        and not remove_reasoning(reply.content, drop_unclosed=True).strip()
    ):
        return _correction(
            "thinking",
            "Only your private thinking arrived: no tool call and no answer. The user "
            "saw nothing and nothing ran. Continue now, outside the thinking: make the "
            "call you had in mind, or write your answer."
            + (_MARKDOWN_CALLS if _written_in(reply) == "markdown" else ""),
        )
    if (
        not any(c.is_runnable or c.call_id for c in calls)
        and sent.count("tag") < 2
        and (name := _call_written_as_tag(reply))
    ):
        return _correction(
            "tag",
            f"Your reply ended in a `<{name}>` tag. That is not a tool call, so "
            "nothing ran. A call is a code block with the tool's name after the "
            f"opening fence:\n\n```{name}\n...\n```\n\nAn argument such as the path "
            "of `save` goes on the opening line, after the tool's name. Send the call "
            "again in that form. If the tag was part of your answer, say so and finish.",
        )

    if get_config().get_env_bool("GPTME_CHECK_CLAIMS") is False:
        return None
    # A claim correction was sent: those checks are done, the picture check is not.
    spent = "claim" in sent
    # Claims are judged on the final answer, not beside calls still to run. With
    # `complete` beside them no other answer follows: the model never saw a failure.
    if any(c.tool != "complete" for c in calls if c.is_runnable or c.call_id):
        if spent:
            return None
        failed = next(filter(_failed, messages[reply_at + 1 :]), None)
        if failed is None or all(c.tool != "complete" for c in calls):
            return None
        command = (_ran_command(failed.content) or "a call").strip().split("\n")[0]
        return _correction(
            "claim",
            "You ended the task in the same reply as your calls, before any result "
            f"was there, and `{command[:120]}` failed. Read the results now, then "
            "correct your answer or go on.",
        )
    answer = _prose(reply.content)
    for call in calls:
        answer += "\n" + str((call.kwargs or {}).get("result") or call.content or "")

    # Tool results only exist after the first user message.
    first_user = next(
        (i for i, m in enumerate(messages[:reply_at]) if m.role == "user"), reply_at
    )
    # A correction quotes the claim it questions, so it is no evidence for it.
    history = [
        m
        for m in messages[first_user:reply_at]
        if not (m.metadata or {}).get("unrun_correction")
    ]
    # Only a real tool result makes a shown block a report. Hook notices,
    # interrupts and earlier corrections are system messages too.
    results = [
        m
        for i, m in enumerate(history)
        if m.role == "system"
        and not m.pinned
        and (is_tool_result_message(history, i) or _TOOL_OUTPUT.match(m.content))
    ]
    if (
        not spent
        and _claims_all_pass(answer)
        and (problem := _test_claim_problem(history))
    ):
        return _correction("claim", problem)

    evidence = "\n".join(
        [m.content for m in history if m.role == "system" and not m.pinned]
        + [m.content for m in history if m.role == "user"]
        + [
            str(c.content or "") + str(c.args or "") + str(c.kwargs or "")
            for m in history
            if m.role == "assistant"
            for c in tool_uses(m)
            # `complete` carries an answer: repeating a claim does not back it.
            if c.tool != "complete"
        ]
    )
    paths = [m.group("path") for m in _claims(_FILE_WRITTEN, answer)]
    if (
        not spent
        and paths
        and (problem := _file_claim_problem(paths, evidence, workspace))
    ):
        return _correction("claim", problem)
    shown = remove_reasoning(reply.content, drop_unclosed=True)
    # Without a single tool result, an "output" is an explanation, not a report.
    if not spent and results and (problem := _shown_output_problem(shown, evidence)):
        return _correction("claim", problem)
    # Last: it shares the one claim correction and also fires on honest answers,
    # so it must not take the place of a check that names a specific line.
    # Pictures that went to the model since the user last spoke.
    # Its own kind: a false alarm must not use up the budget of the claim checks.
    if "picture" not in sent and (
        problem := _unseen_picture_problem(
            messages[:reply_at], turn_at, answer, bool(paths)
        )
    ):
        return _correction("picture", problem)
    return None
