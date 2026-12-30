"""Which tool format an ACP chat uses, and the text a client is shown for it."""

import json
import logging
from collections.abc import Iterable
from typing import Any, cast, get_args

from ..config import get_config
from ..config.cli_setup import _get_model_default_tool_format
from ..message import Message
from ..tools.base import ToolFormat, toolcall_re
from ..util.context import md_codeblock

logger = logging.getLogger(__name__)


def resolve_tool_format(model: str | None) -> ToolFormat:
    """The format for a new chat, as in the CLI: TOOL_FORMAT, the model's default, markdown."""
    configured = get_config().get_env("TOOL_FORMAT")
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


# The argument that holds what a call runs or writes, as its body in markdown.
_BODY_ARGS = ("command", "code", "patch", "content")
# "@name(id): " is short; a longer line that starts with "@" is prose.
_MAX_CALL_HEAD = 300


def call_body(arguments: dict[str, Any]) -> str:
    """What a native call runs or writes, for a person to read."""
    for name in _BODY_ARGS:
        if isinstance(body := arguments.get(name), str):
            return body
    return json.dumps(arguments, indent=2, ensure_ascii=False) if arguments else ""


def _call_block(tool: str, arguments: dict[str, Any]) -> str:
    body = call_body(arguments)
    path = arguments.get("path")
    # Without a body argument, the path is in the JSON already.
    named = isinstance(path, str) and any(name in arguments for name in _BODY_ARGS)
    return md_codeblock(f"{tool} {path}" if named else tool, body) + "\n"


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
        """Read to the end of the call and show it; return the text after it."""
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
                    try:
                        arguments = json.loads(raw[self._json_start :], strict=False)
                        shown.append(_call_block(self._tool, arguments))
                        self._line = ""
                        self._after_block = True
                        return text[i + 1 :]
                    except ValueError:
                        shown.append(raw)
                        return text[i + 1 :]
        self._call.append(text)
        return ""


def visible_text(msg: Message) -> str:
    """A saved reply as the client saw it while it was streamed."""
    if (msg.metadata or {}).get("tool_format") != "tool":
        return msg.content
    calls = NativeCallText()
    return calls.feed(msg.content) + calls.finish()
