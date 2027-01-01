"""Which tool format an ACP chat uses, and the text a client is shown for it."""

import json
import logging
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast, get_args

from ..config import get_config, get_project_config
from ..config.cli_setup import _get_model_default_tool_format
from ..message import Message
from ..tools.base import ToolFormat, toolcall_re
from ..util.context import md_codeblock

logger = logging.getLogger(__name__)


def resolve_tool_format(model: str | None, workspace: Path | None = None) -> ToolFormat:
    """The format for a chat, as in the CLI: TOOL_FORMAT, the model's default, markdown.

    The agent may run in another folder than the chat, so the settings of the
    chat's ``workspace`` are read from there.
    """
    config = get_config()
    if workspace:
        config = replace(config, project=get_project_config(workspace))
    configured = config.get_env("TOOL_FORMAT")
    if configured in get_args(ToolFormat):
        return cast("ToolFormat", configured)
    if configured:
        logger.warning("Ignoring invalid TOOL_FORMAT=%r", configured)
    return cast("ToolFormat", _get_model_default_tool_format(model) or "markdown")


def prompted_tool_format(log: Iterable[Message]) -> ToolFormat | None:
    """The format the chat's newest system prompt explains to the model.

    None for prompts from before the stamp; they were always markdown in ACP.
    """
    for msg in reversed(list(log)):
        stamped = (msg.metadata or {}).get("prompt_tool_format")
        if stamped in get_args(ToolFormat):
            return cast("ToolFormat", stamped)
    return None


def with_host_tools(
    log: Iterable[Message], host_prompt: list[Message]
) -> list[Message]:
    """The chat as the model gets it, with the host's tools after the startup prompt.

    Not inside it: a newer prompt replaces the pinned messages at the start only
    up to the first other message, and the host's are not pinned.
    """
    msgs = list(log)
    end = 0
    while end < len(msgs) and msgs[end].role == "system" and msgs[end].pinned:
        end += 1
    end = max(end, 1)  # a chat may begin with an unpinned system prompt
    return [*msgs[:end], *host_prompt, *msgs[end:]]


# The argument that holds what a call runs or writes, as its body in markdown.
_BODY_ARGS = ("command", "code", "patch", "content")
# "@name(id): " is short; a longer line that starts with "@" is prose.
_MAX_CALL_HEAD = 300
# What JSON has outside its strings, with the words true, false, null, NaN, Infinity.
_JSON_CHARS = frozenset(' \t\r\n{}[]:,"+-.0123456789eE' + "truefalsenullNaNInfinity")


def call_body(arguments: dict[str, Any]) -> str:
    """What a native call runs or writes, for a person to read.

    With other arguments, all of them: they can say whom a message goes to.
    """
    if len(arguments) == 1:
        [(name, body)] = arguments.items()
        if name in _BODY_ARGS and isinstance(body, str):
            return body
    return json.dumps(arguments, indent=2, ensure_ascii=False) if arguments else ""


def _call_block(tool: str, arguments: dict[str, Any]) -> str:
    path = arguments.get("path")
    rest = {name: value for name, value in arguments.items() if name != "path"}
    if isinstance(path, str) and len(rest) == 1 and call_body(rest) in rest.values():
        if path.isprintable() and "`" not in path:
            return md_codeblock(f"{tool} {path}", call_body(rest)) + "\n"
        # The model chooses the path: a line break or a backtick in it would
        # end the block's first line or the block, and pass for text around it.
        return md_codeblock(tool, json.dumps(arguments, indent=2)) + "\n"
    return md_codeblock(tool, call_body(arguments)) + "\n"


class NativeCallText:
    """Turns ``@tool(id): {json}`` in streamed text into a readable code block.

    That is how calls look in a markdown chat, and clients rely on it: the web
    UI's server keeps only the text, and without a permission question it is the
    only place that shows what a call does. Anything that isn't a complete call
    outside a code fence is passed on as it is.
    """

    def __init__(self) -> None:
        self._head = ""  # start of a line that may still become a call
        self._line = ""  # start of the current line, to recognise fences
        self._fence = 0  # backticks that opened the current fence
        self._after_block = False  # its line break is shown already
        self._call: list[str] = []  # text of the call being received
        self._tool = ""
        self._json_start = 0
        self._depth = 0  # its open braces
        self._in_string = False
        self._escaped = False
        self._broken = False  # it can't be JSON, so it is shown as it arrives

    def feed(self, text: str) -> str:
        """Return what can be shown now, of ``text`` and of earlier held text."""
        shown: list[str] = []
        while text:
            if self._after_block:
                self._after_block = False
                text = text.removeprefix("\n")
            elif self._depth:
                text = self._read_call(text, shown)
            elif self._head or (text[0] == "@" and not self._line and not self._fence):
                self._head += text
                text = ""
                if match := toolcall_re.match(self._head):
                    start = match.start(3)
                    self._tool, self._json_start = match.group(1), start
                    self._call, text = (
                        [self._head[: start + 1]],
                        self._head[start + 1 :],
                    )
                    self._head, self._depth = "", 1
                elif not self._may_become_call():
                    text, self._head = self._show_line(self._head, shown), ""
            else:
                text = self._show_line(text, shown)
        return "".join(shown)

    def held(self) -> str:
        """The end of the text fed so far that is not shown yet, as written."""
        return self._head + "".join(self._call)

    def finish(self) -> str:
        """End the reply: return held text that never became a complete call."""
        held = self.held()
        self.__init__()  # type: ignore[misc]
        return held

    def _show_line(self, text: str, shown: list[str]) -> str:
        """Show up to the end of the line; return the rest."""
        line, newline, rest = text.partition("\n")
        shown.append(line + newline)
        self._line += line[: _MAX_CALL_HEAD - len(self._line)]
        if newline:
            start = self._line.strip()
            ticks = len(start) - len(start.lstrip("`"))
            if not self._fence:
                self._fence = ticks if ticks >= 3 else 0
            elif ticks >= self._fence and ticks == len(start):
                self._fence = 0
            self._line = ""
        return rest

    def _may_become_call(self) -> bool:
        head, newline, rest = self._head.partition("\n")
        if not newline:
            return len(head) < _MAX_CALL_HEAD
        # The JSON may start on a later line, after "@tool(id):".
        return head.rstrip().endswith("):") and not rest.strip()

    def _read_call(self, text: str, shown: list[str]) -> str:
        """Read to the end of the call and show it; return the text after it.

        Text that can't be JSON isn't held back: with a brace missing, that would
        be the whole rest of the reply.
        """
        for i, char in enumerate(text):
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif char == "\\":
                    self._escaped = True
                elif char == '"':
                    self._in_string = False
            elif char == '"':
                self._in_string = True
            elif char == "{":
                self._depth += 1
            elif char == "}":
                self._depth -= 1
                if not self._depth:
                    raw = "".join(self._call) + text[: i + 1]
                    self._call = []
                    self._line = " "  # a call only starts on a new line
                    if self._broken:
                        self._broken = False
                        shown.append(raw)
                        return text[i + 1 :]
                    try:
                        arguments = json.loads(raw[self._json_start :], strict=False)
                        shown.append(_call_block(self._tool, arguments))
                        self._line = ""
                        self._after_block = True
                        return text[i + 1 :]
                    except ValueError:
                        shown.append(raw)
                        return text[i + 1 :]
            elif char not in _JSON_CHARS:
                self._broken = True
        self._call.append(text)
        if self._broken:
            shown.extend(self._call)
            self._call = []
        return ""


def visible_text(msg: Message) -> str:
    """A saved reply as the client saw it while it was streamed."""
    if (msg.metadata or {}).get("tool_format") != "tool":
        return msg.content
    calls = NativeCallText()
    return calls.feed(msg.content) + calls.finish()
