"""Cheap pre-check for a finished tool call in a reply that is still streaming.

Parsing the whole reply again at every ``}`` or ``>`` costs quadratic time when a
call carries a large file. ``ToolBreakGate`` reads each character once and says
whether the parser could find a call now that it could not find before.
"""

import re

from ..tools.base import get_tool_format

_json_event_re = re.compile(r'\\.|["{}]', re.DOTALL)
_fence_re = re.compile(r"[^\S\n]*```")
_xml_block_ends = ("</tool-use>", "</function_calls>")


def fence_line_done(output: str) -> bool:
    """Whether the newline that ends ``output`` can complete a markdown block.

    That takes a fence line, or a blank line after one (a block may need that
    blank line to be confirmed).
    """
    end = len(output) - 1  # index of the newline just appended
    last = output[output.rfind("\n", 0, end) + 1 : end].rstrip()
    if not last.strip():
        # Blank line: it can only confirm a fence line, past any earlier blanks.
        body = output.rstrip()
        last = body[body.rfind("\n") + 1 :]
    # The parser also ends a line at a lone "\r", so that line may hold a fence.
    return "\r" in last or last.lstrip().startswith("```")


class ToolBreakGate:
    """Tracks one streamed reply. Call ``may_complete`` at every break character."""

    def __init__(self) -> None:
        self._pos = 0  # everything before this has been read
        self._in_call = False
        self._depth = 0
        self._in_string = False
        self._give_up = False
        self._line_pos = 0
        self._line_start = 0
        self._line_cr = False
        self._line_fence: bool | None = None
        self._header_state = "line_start"
        self._header_has_name = False
        self._header_id_chars = 0
        self._header_same_line = True

    def may_complete(self, output: str, char: str) -> bool:
        """Whether to parse ``output``, which ends with ``char``, for a call."""
        tool_format = get_tool_format()
        if tool_format == "xml":
            return output.endswith(_xml_block_ends)
        if char == "\n":
            fence = fence_line_done(output)
            # A fence line inside an open call may turn it into an example in a
            # code block, which the parser skips. Leave that to the parser.
            if fence and self._find_call(output):
                self._give_up = True
            return fence
        if tool_format != "tool" or self._give_up:
            return True
        # Text on a fence line, or after a lone "\r" (a line end to the parser),
        # can confirm a markdown block before the newline does.
        # Search only newly appended text; even C-level scans of a whole long
        # line on every brace would retain a quadratic term.
        if (nl := output.rfind("\n", self._line_pos)) >= 0:
            self._line_start = nl + 1
            self._line_cr = False
            self._line_fence = None
        self._line_cr |= output.find("\r", max(self._line_pos, self._line_start)) >= 0
        if self._line_fence is None:
            # This path ends in `}`, so the line already has a non-space
            # character and its fence status cannot change as it grows.
            self._line_fence = bool(_fence_re.match(output, self._line_start))
        self._line_pos = len(output)
        return self._closes_call(output) or self._line_fence or self._line_cr

    def _find_call(self, output: str) -> bool:
        """Whether a native call is open, looking for its start if none is known."""
        if self._in_call:
            return True
        # Recognize ^@[^\r\n]+?\([\w\-:.]+\):\s*{ incrementally. A regex
        # search would repeatedly scan a growing unfinished line, even in prose.
        for i in range(self._pos, len(output)):
            char = output[i]
            state = self._header_state
            if state == "space":
                if char.isspace():
                    if char in "\r\n":
                        self._header_same_line = False
                    continue
                if char == "{":
                    self._in_call = True
                    self._pos = i  # the JSON scanner must count this brace
                    self._header_state = "discard"
                    return True
                state = (
                    "name"
                    if self._header_same_line
                    else "line_start"
                    if i and output[i - 1] == "\n"
                    else "discard"
                )
            if char == "\n":
                state = "line_start"
            elif char == "\r":
                state = "discard"
            elif state == "line_start":
                state = "name" if char == "@" else "discard"
                self._header_has_name = False
            elif state != "discard":
                if char == "(" and self._header_has_name:
                    state = "id"
                    self._header_id_chars = 0
                elif state == "id":
                    if char.isalnum() or char in "_-:.":
                        self._header_id_chars += 1
                    else:
                        state = (
                            "colon" if char == ")" and self._header_id_chars else "name"
                        )
                elif state == "colon":
                    state = "space" if char == ":" else "name"
                    self._header_same_line = True
                self._header_has_name = True
            self._header_state = state
        self._pos = len(output)
        return False

    def _closes_call(self, output: str) -> bool:
        """Whether the ``}`` that ends ``output`` closes a native call's JSON.

        The parser stops at the first call with open JSON, so only that one counts.
        """
        if not self._find_call(output):
            return False
        for event in _json_event_re.finditer(output, self._pos):
            token = event.group()
            if token == '"':
                self._in_string = not self._in_string
            elif self._in_string or len(token) == 2:
                continue
            elif token == "{":
                self._depth += 1
            else:
                self._depth -= 1
                if not self._depth:
                    self._in_call = False
                    self._pos = event.end()
                    return True
        self._pos = len(output)
        return False
