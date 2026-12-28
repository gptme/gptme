"""Map the Markdown parser's transformed text back to original source spans."""

import re
from bisect import bisect_right
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .codeblock import Codeblock


class SourceMap:
    def __init__(self, source: str) -> None:
        self.line_starts = [0, *(m.end() for m in re.finditer(r"\r\n?|\n", source))]
        # CRLF becomes one character; lone CR becomes LF without changing width.
        self.offsets = [
            i
            for i, char in enumerate(source)
            if not (char == "\n" and i > 0 and source[i - 1] == "\r")
        ] + [len(source)]

    def remove(self, start: int, end: int, padding: str) -> None:
        # Match the default parser's deletion exactly, including its synthetic
        # separator. Track coordinates rather than changing the parsed text.
        self.offsets[start:end] = [self.offsets[start]] * len(padding)


class BlockFactory:
    def __init__(
        self, cls: type["Codeblock"], source: SourceMap | None, lines: list[str]
    ) -> None:
        self.cls, self.source, self.lines = cls, source, lines
        self.starts = [0]
        self.columns: list[int] = []
        if source is not None:
            for line in lines:
                self.starts.append(self.starts[-1] + len(line) + 1)
            self.columns = [0] * len(lines)

    def advance(self, row: int, width: int) -> None:
        """Consume a recovered closer without losing the next opener's column."""
        if self.source is not None:
            self.columns[row] += width

    def __call__(
        self,
        lang: str,
        content: str,
        *,
        start: int,
        fence: str,
        end: int,
        closing_width: int | None = None,
    ) -> "Codeblock":
        block = self.cls(lang, content, start=start, fence=fence, end=end)
        if self.source is not None:
            left = self.source.offsets[self.starts[start] + self.columns[start]]
            width = len(self.lines[end]) if closing_width is None else closing_width
            right = self.source.offsets[self.starts[end] + self.columns[end] + width]
            block = replace(
                block,
                start=bisect_right(self.source.line_starts, left) - 1,
                end=bisect_right(self.source.line_starts, max(left, right - 1)) - 1,
                source_start=left,
                source_end=right,
            )
        return block
