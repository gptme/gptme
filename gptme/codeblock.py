import re
from bisect import bisect_left
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass, field
from xml.etree import ElementTree
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr

from ._codeblock_ansi import _decode_ansi_c_quote
from ._codeblock_fences import (
    _EXEC_LANGS,
    _JOINED_FENCE,
    _is_glued_result_closer,
    _is_tool_opener_line,
    _is_valid_lang_tag,
    _match_fence_opener,
    _recover_repeated_closer,
    _wide_fence_openers,
)
from ._codeblock_source import BlockFactory, SourceMap
from .telemetry import trace_function


@dataclass(frozen=True)
class Codeblock:
    lang: str
    content: str
    path: str | None = None
    start: int | None = field(default=None, compare=False)
    fence: str = field(default_factory=lambda: "```", compare=False, repr=False)
    end: int | None = field(default=None, compare=False, repr=False)
    source_start: int | None = field(default=None, compare=False, repr=False)
    source_end: int | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        # init path if path is None and lang is pathy
        if self.path is None and self.is_filename:
            object.__setattr__(self, "path", self.lang)  # frozen dataclass workaround

    def to_markdown(self) -> str:
        return f"{self.fence}{self.lang}\n{self.content}\n{self.fence}"

    def to_xml(self) -> str:
        """Converts codeblock to XML with proper escaping."""
        # Use quoteattr for attributes to handle quotes and special chars safely
        # Use xml_escape for content to handle <, >, & characters
        path_attr = f" path={quoteattr(self.path)}" if self.path else ""
        return f"<codeblock lang={quoteattr(self.lang)}{path_attr}>\n{xml_escape(self.content)}\n</codeblock>"

    @classmethod
    @trace_function(name="codeblock.from_markdown", attributes={"component": "parser"})
    def from_markdown(cls, content: str) -> "Codeblock":
        """Parse a single fenced code block (as emitted by ``to_markdown``).

        Splits on lines so the body is reconstructed verbatim: leading
        indentation, interior blank lines, and trailing whitespace are all
        preserved, matching ``iter_from_markdown``. The opening fence may carry
        an info string (the language tag); a whitespace-only remainder means
        there is no tag and the body starts on the next line. The closing fence
        is the last non-blank line of bare backticks whose length matches the
        opening fence (CommonMark); the newline before it is a separator, not
        content.
        """
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        lines = content.split("\n")

        fence_len = 0
        lang = ""
        body_lines: list[str] = []

        # Opening fence: 3+ backticks at the start of the first line.
        start_match = re.match(r"^(`{3,})", lines[0]) if lines else None
        if start_match:
            fence_len = len(start_match.group(1))
            # The rest of the opening line is the info string. A fence like
            # "``` python" carries a tag, while a bare "```" or "``` " has no
            # tag, so the body starts on the next line.
            lang = lines[0][fence_len:].strip()
            body_lines = lines[1:]
        else:
            # No opening fence: treat the whole input as an untagged body.
            body_lines = lines

        # Closing fence: the last non-blank line of bare backticks whose count
        # matches the opening fence. Trailing blank lines after it are dropped.
        if fence_len:
            while body_lines and not body_lines[-1].strip():
                body_lines.pop()
            if body_lines:
                last = body_lines[-1].strip()
                close_match = re.fullmatch(r"`{3,}", last)
                if close_match and len(close_match.group(0)) == fence_len:
                    body_lines.pop()

        fence = "`" * fence_len if fence_len else "```"
        return cls(lang, "\n".join(body_lines), fence=fence)

    @classmethod
    @trace_function(name="codeblock.from_xml", attributes={"component": "parser"})
    def from_xml(cls, content: str) -> "Codeblock":
        """
        Example:
          <codeblock lang="python" path="example.py">
          print("Hello, world!")
          </codeblock>
        """
        root = ElementTree.fromstring(content)
        # to_xml() pads the element with exactly one leading and one trailing
        # newline for readability. Strip only that padding so content that
        # itself begins or ends with newlines round-trips losslessly (the old
        # .strip("\n") also removed the content's own leading/trailing newlines).
        text = (root.text or "").removeprefix("\n").removesuffix("\n")
        return cls(
            root.attrib.get("lang", ""),
            text,
            root.attrib.get("path"),
        )

    @property
    def is_filename(self) -> bool:
        return "." in self.lang or "/" in self.lang

    @classmethod
    def iter_from_markdown(
        cls, markdown: str, streaming: bool = False, *, preserve_positions: bool = False
    ) -> list["Codeblock"]:
        """Extract codeblocks from markdown.

        Note: Tracing removed from this function as it's called hundreds of times
        per conversation, creating ~97% of all trace spans (see Issue #199).

        ``start`` and ``end`` are inclusive line indices. With
        ``preserve_positions=True``, they refer to the original input, and
        ``source_start``/``source_end`` delimit its half-open character span.
        Parsing is identical in both modes, including reasoning removal.
        """
        return list(
            _extract_codeblocks(
                markdown, streaming=streaming, preserve_positions=preserve_positions
            )
        )


@dataclass(frozen=True)
class UnterminatedHeredoc:
    """A shell block dropped because its heredoc never reached its delimiter."""

    lang: str
    line: int  # 1-based line of the block's opening fence
    delimiter: str


def find_unterminated_heredocs(markdown: str) -> list[UnterminatedHeredoc]:
    """Return shell blocks whose unterminated heredoc swallowed the rest of a message.

    Such a block, and every code block after it, is not extracted by
    :meth:`Codeblock.iter_from_markdown`. Fences can still be balanced, so this
    cannot be derived from fence counts. Call once per complete message, not
    from the hot parsing path.
    """
    losses: list[UnterminatedHeredoc] = []
    for _ in _extract_codeblocks(markdown, heredoc_losses=losses):
        pass
    return losses


_SHELL_OPERATORS = ";&|()<>"
_HEREDOC_WORD = re.compile(
    r"""(?:\$'(?:[^'\\]|\\.)*'|[^ \t;&|()<>'"\\$]+|\$(?!['"])|'[^']*'|\$?"(?:[^"\\]|\\.)*"|\\.)+"""
)
_HEREDOC_WORD_PART = re.compile(
    r"""\$'((?:[^'\\]|\\.)*)'|'([^']*)'|\$?"((?:[^"\\]|\\.)*)"|\\(.)|."""
)
_DOUBLE_QUOTE_ESCAPE = re.compile(r'\\([$\x60"\\])')

_ARITHMETIC_KEYWORD = re.compile(
    r"(?:^|[ \t;&|()])(?:if|elif|while|until|for|then|do|else)\Z"
)


def _scan_expansion(
    line: str, start: int, opener: str, nesting: int
) -> tuple[int | None, int]:
    """Scan a ``${...}``/``$[...]`` expansion from ``start`` at depth ``nesting``.

    ``start`` points at the opening ``{``/``[`` (depth 0), or at the start of a
    continuation line of a multiline expansion (its open depth). Returns
    ``(end, depth)``: ``end`` is the index just past the closer, or ``None``
    with the nesting still open at end of line. If scanning bails out at a
    command substitution or unclosed quote, ``end`` instead points at that
    construct so the caller scans it as shell without rescanning the literal
    prefix of the expansion.

    Quotes are honoured, so ``${v:-"}"}`` and ``${v:-'}'}`` find the *real*
    closer instead of stopping at the first ``}`` inside the quoted default.
    Nested ``${...}`` is counted, so ``${a/${b}/c}`` skips correctly.

    Command substitution inside the expansion can legitimately contain a
    heredoc (``${v:-$(cat <<'EOF' ...)}``), so it bails out: the caller scans
    it as shell and picks up the heredoc opener. A quote left open at end of
    line bails out too, since the ordinary scan tracks quotes across lines.
    """
    n = len(line)
    closer = "}" if opener == "{" else "]"
    in_single = in_double = in_ansi_c = False
    quote_start = start
    j = start if nesting else start + 1
    nesting = nesting or 1
    while j < n:
        ch = line[j]
        if in_ansi_c:
            # ANSI-C ``$'...'``: a backslash escapes the next char.
            if ch == "\\":
                j += 2
                continue
            if ch == "'":
                in_ansi_c = False
            j += 1
            continue
        if ch == "\\" and not in_single:
            j += 2
            continue
        if ch == "$" and not in_single and not in_double and j + 1 < n:
            nxt = line[j + 1]
            if nxt == "'":
                in_ansi_c = True
                quote_start = j
                j += 2
                continue
            if nxt == "(":
                # Resume at the substitution, not at the expansion's start.
                return j, 0
            if nxt == "{" and opener == "{":
                nesting += 1
                j += 2
                continue
        if ch == "`" and not in_single:
            # Replay the enclosing quote too, so its closer cannot open one.
            return quote_start if in_double else j, 0
        if in_single:
            if ch == "'":
                in_single = False
        elif in_double:
            if ch == '"':
                in_double = False
        elif ch == "'":
            in_single = True
            quote_start = j
        elif ch == '"':
            in_double = True
            quote_start = j
        elif ch == "[" and opener == "[":
            # Bare braces are literal; legacy arithmetic brackets balance.
            nesting += 1
        elif ch == closer:
            nesting -= 1
            if nesting == 0:
                return j + 1, 0
        j += 1
    if in_single or in_double or in_ansi_c:
        return quote_start, 0
    return None, nesting


@dataclass(frozen=True)
class _Heredoc:
    delimiter: str
    strip_tabs: bool
    quoted: bool


@dataclass
class _CmdSub:
    """A ``$(...)`` opened outside single quotes.

    ``depth`` counts parentheses still open in that substitution. ``quote``
    (``"`` or ``""``) is restored when the depth returns to 0.
    ``continues_word`` records, for each parenthesis opened inside the
    substitution, whether closing it continues the current word (the ``(`` of
    a nested ``$(``) or starts a new one (a grouping subshell).
    """

    depth: int
    quote: str
    continues_word: list[bool] = field(default_factory=list)


@dataclass
class _ShellFenceState:
    """Track the shell syntax that can make Markdown fence lines literal."""

    quote: str = ""
    arithmetic_depth: int = 0
    in_word: bool = False
    continued: bool = False
    heredocs: deque[_Heredoc] = field(default_factory=deque)
    heredoc_fragments: list[str] = field(default_factory=list)
    # An unclosed multiline ``${...}``/``$[...]``: (opener, depth). Its ``<<``
    # is a pattern or a shift, never a heredoc operator.
    expansion: tuple[str, int] | None = None
    # ``$(...)`` opened unquoted or in double quotes. The body is shell, so a
    # heredoc there is real and its ``"`` does not close the outer string.
    cmdsubs: list[_CmdSub] = field(default_factory=list)
    # posix: backslash escapes except inside single quotes.
    # powershell: backtick escapes except inside single quotes; backslash is literal.
    # fish: POSIX double/unquoted escapes, plus \\ and \\' inside single quotes.
    quoting: str = "posix"
    case_ends: set[tuple[int, int]] = field(default_factory=set)

    def consume_heredoc_line(self, line: str) -> bool:
        """Consume one body line, including the terminator itself."""
        if (
            not self.heredocs
            or self.quote
            or self.arithmetic_depth
            or self.continued
            or self.expansion is not None
        ):
            return False
        heredoc = self.heredocs[0]
        if not heredoc.quoted and _line_ends_with_continuation(line):
            self.heredoc_fragments.append(line[:-1])
            return True
        if self.heredoc_fragments:
            self.heredoc_fragments.append(line)
            line = "".join(self.heredoc_fragments)
            self.heredoc_fragments.clear()
        if (line.lstrip("\t") if heredoc.strip_tabs else line) == heredoc.delimiter:
            self.heredocs.popleft()
        return True

    def scan(self, line: str, *, allow_heredoc: bool, row: int) -> None:
        if not self.continued and not self.quote and not self.arithmetic_depth:
            self.in_word = False
        self.continued = False
        i = 0
        if self.expansion is not None:
            opener, depth = self.expansion
            self.expansion = None
            end, depth = _scan_expansion(line, 0, opener, depth)
            if end is None and depth:
                self.expansion = (opener, depth)
                return
            if end is not None:
                self.in_word = True
                i = end
        while i < len(line):
            char = line[i]
            escaped_to = self._consume_escape(line, i)
            if escaped_to is not None:
                i = escaped_to
                continue
            if (
                char == "$"
                and self.quote in ("", '"')
                and line[i + 1 : i + 2] in ("{", "[")
            ):
                # `<<` inside `${...}` or `$[...]` is a pattern or a bit-shift,
                # never a heredoc operator. Resume at a command substitution
                # or open quote when the helper cannot skip the whole expansion.
                end, depth = _scan_expansion(line, i + 1, line[i + 1], 0)
                if end is not None:
                    self.in_word = True
                    i = end
                    continue
                if depth:
                    # Multiline expansion: its later lines are literal too.
                    self.expansion = (line[i + 1], depth)
                    self.in_word = True
                    return
            # ``$(...)`` is a command substitution, not quoted text or a word
            # boundary. Scan it as shell so ``<<`` is a heredoc and a ``"`` in
            # its body cannot close the outer string (gptme/gptme#6021). Not
            # ``$((``: ``<<`` there is an arithmetic shift.
            if (
                self.quote in ("", '"')
                and not self.arithmetic_depth
                and char == "$"
                and line.startswith("$(", i)
                and not line.startswith("$((", i)
            ):
                self.cmdsubs.append(_CmdSub(1, self.quote))
                self.quote = ""
                self.in_word = False
                i += 2
                continue
            if self.quote:
                if char == self.quote[-1]:
                    self.quote = ""
                i += 1
                continue
            if char == "#" and not self.in_word and not self.arithmetic_depth:
                break
            if line.startswith("$'", i):
                self.quote = "$'"
                self.in_word = True
                i += 2
                continue
            if char in "'\"":
                self.quote = char
            elif self.arithmetic_depth:
                if char == "(":
                    self.arithmetic_depth += 1
                elif char == ")":
                    self.arithmetic_depth -= 1
            elif line.startswith("$((", i) or (
                line.startswith("((", i)
                and (not self.in_word or _ARITHMETIC_KEYWORD.search(line, 0, i))
            ):
                self.arithmetic_depth = 2
                self.in_word = True
                i += 3 if char == "$" else 2
                continue
            elif line.startswith("<<<", i):
                self.in_word = False
                i += 3
                continue
            elif line.startswith("<<", i):
                i += 2
                if allow_heredoc:
                    i = self._read_heredoc(line, i)
                self.in_word = False
                continue
            elif self.cmdsubs and char in "()":
                if char == ")" and (row, i) in self.case_ends:
                    self.in_word = False
                    i += 1
                    continue
                frame = self.cmdsubs[-1]
                if char == "(":
                    frame.depth += 1
                    # The ``(`` of a nested ``$(`` continues the surrounding
                    # word when it closes (``$(date)#tag``). A grouping ``(``
                    # does not: ``(echo hi)#note`` starts a comment.
                    frame.continues_word.append(
                        i > 0
                        and line[i - 1] == "$"
                        and not line.startswith("$((", i - 1)
                    )
                    self.in_word = False
                else:
                    frame.depth -= 1
                    if frame.depth == 0:
                        # Back in the word that opened this substitution
                        # (``"$(date)"#tag`` / ``$(date)#tag``): still one word.
                        self.quote = self.cmdsubs.pop().quote
                        self.in_word = True
                    else:
                        self.in_word = (
                            frame.continues_word.pop()
                            if frame.continues_word
                            else False
                        )
                i += 1
                continue
            elif char in " \t" or char in _SHELL_OPERATORS:
                self.in_word = False
                i += 1
                continue
            self.in_word = True
            i += 1

    def _consume_escape(self, line: str, i: int) -> int | None:
        """Advance past a dialect-specific escape, or None if this char is not one."""
        char = line[i]
        if self.quoting == "powershell":
            if char != "`" or self.quote == "'":
                return None
        elif self.quoting == "fish" and self.quote == "'":
            if char != "\\" or line[i + 1 : i + 2] not in ("'", "\\"):
                return None
            self.in_word = True
            return i + 2
        elif char != "\\" or self.quote == "'":
            return None
        if i + 1 == len(line):
            self.continued = True
        else:
            self.in_word = True
        return i + 2

    def _read_heredoc(self, line: str, start: int) -> int:
        strip_tabs = line.startswith("-", start)
        start += strip_tabs
        while start < len(line) and line[start] in " \t":
            start += 1
        word = _HEREDOC_WORD.match(line, start)
        if (
            word is None
            or line[start] == "#"
            or line[word.end() : word.end() + 1] in ("'", '"', "\\")
        ):
            return start

        parts = []
        quoted = False
        for part in _HEREDOC_WORD_PART.finditer(word.group()):
            ansi, single, double, escaped = part.groups()
            if ansi is not None:
                parts.append(_decode_ansi_c_quote(ansi))
            elif single is not None:
                parts.append(single)
            elif double is not None:
                # Parse locale quotes like Bash without a message catalog.
                parts.append(_DOUBLE_QUOTE_ESCAPE.sub(r"\1", double))
            else:
                parts.append(escaped if escaped is not None else part.group())
            quoted |= any(value is not None for value in part.groups())
        self.heredocs.append(_Heredoc("".join(parts), strip_tabs, quoted))
        return word.end()


def _line_ends_with_continuation(line: str) -> bool:
    """True if ``line`` ends with an unescaped backslash (Python line continuation)."""
    n = 0
    i = len(line) - 1
    while i >= 0 and line[i] == "\\":
        n += 1
        i -= 1
    return n % 2 == 1


def _scan_ipython_triple_quote(
    line: str,
    in_triple_double: bool,
    in_triple_single: bool,
    in_single: bool = False,
    in_double: bool = False,
) -> tuple[bool, bool, bool, bool]:
    """Scan one line of IPython content and return updated quote state.

    IPython embeds Python, which supports triple-single-quote and
    triple-double-quote strings spanning multiple lines.  A fence
    (bare `` ``` `` or language-tagged) inside such a string is literal
    Python source, not a markdown block delimiter.

    Ordinary ``'...'`` / ``"..."`` strings are tracked so
    ``value = '\"\"\"'`` does not open triple-double state and
    ``prefix = "#"; text = \"\"\"`` does not treat the ``#`` as a comment
    that hides the real opener.  Backslash escapes skip the next character
    inside any string.  ``#`` starts a comment only at top-level.

    Ordinary strings persist across a physical line break only when the
    line ends in an unescaped backslash (Python line continuation).  An
    unterminated quote without continuation is a syntax error and must
    not poison the next line — otherwise ``s = 'abc \\`` followed by
    ``\"\"\"`` falsely opens triple-double state.

    It does not attempt to resolve f-string expressions ``{...}`` or raw /
    bytes prefixes as a distinct mode.

    Returns ``(in_triple_double, in_triple_single, in_single, in_double)``
    after processing the line.
    """
    i = 0
    n = len(line)
    while i < n:
        c = line[i]

        # Inside a triple-quoted string: only look for closer and escapes.
        if in_triple_double or in_triple_single:
            if c == "\\":
                i += 2
                continue
            if in_triple_double and i + 2 < n and line[i : i + 3] == '"""':
                in_triple_double = False
                i += 3
                continue
            if in_triple_single and i + 2 < n and line[i : i + 3] == "'''":
                in_triple_single = False
                i += 3
                continue
            i += 1
            continue

        # Inside an ordinary quoted string: skip until closer. Triple-quote
        # characters and ``#`` are literal content here.
        if in_single:
            if c == "\\":
                i += 2
                continue
            if c == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_double = False
            i += 1
            continue

        # Top-level: comments, string openers.
        if c == "#":
            break

        # Triple quotes before single (``"""`` is not ``"`` + ``""``).
        if i + 2 < n and line[i : i + 3] == '"""':
            in_triple_double = True
            i += 3
            continue
        if i + 2 < n and line[i : i + 3] == "'''":
            in_triple_single = True
            i += 3
            continue

        if c == "'":
            in_single = True
            i += 1
            continue
        if c == '"':
            in_double = True
            i += 1
            continue

        i += 1

    # Ordinary strings do not span lines unless this line is backslash-continued.
    if (in_single or in_double) and not _line_ends_with_continuation(line):
        in_single = False
        in_double = False

    return in_triple_double, in_triple_single, in_single, in_double


def _in_inline_code_span(before: str, after: str, may_continue: bool = False) -> bool:
    """True if ``before`` ends inside an inline code span that ``after`` closes.

    CommonMark spans open and close on backtick runs of the same length, so
    ``code`` and ``` ``code`` ``` both count (a lone parity check misses the latter).
    ``may_continue`` means the line is still streaming in, so an open span
    counts even though its closing run has not arrived yet.
    """
    # Pair runs left to right the CommonMark way: a run with no later run of the
    # same length is literal text, so skip it and try the next run as an opener.
    # Outside a span, a backslash escapes the first backtick of a run, so the run
    # opens with one backtick fewer. Inside a span backslashes are literal, so a
    # closer keeps its full length.
    runs = [
        (len(m.group(2)), len(m.group(1)) % 2, in_before, m.end() == len(text))
        for text, in_before in ((before, True), (after, False))
        for m in re.finditer(r"(\\*)(`+)", text)
    ]
    i = 0
    while i < len(runs):
        length, escaped, in_before, at_tag = runs[i]
        opener = length - escaped
        if not opener:
            i += 1
            continue
        j = next((k for k in range(i + 1, len(runs)) if runs[k][0] == opener), None)
        if j is None:
            # While streaming, count an unmatched run as still open only when it
            # sits right before the tag (`</think>): wrongly keeping a span runs
            # a reasoning-only tool call, wrongly closing one only delays the
            # break until the line completes (#6040).
            if in_before and may_continue and at_tag:
                return True
            i += 1
            continue
        if in_before and not runs[j][2]:
            return True
        i = j + 1
    return False


def _is_thinking_lang(lang: str) -> bool:
    """True for thinking-section language tags, including Gemini's `thinking>`."""
    token = lang.strip().rstrip(">")
    first = token.split()[0] if token else ""
    return first in ("thinking", "think")


# Quote tracking for languages whose fences can sit inside quoted strings.
# POSIX shells use backslash escapes; PowerShell uses backtick; fish allows
# \' inside single quotes. Applying POSIX rules to PowerShell/fish left a
# quote open and swallowed later blocks (#6020). Heredocs use Bourne syntax.
_SHELL_LANGS = _EXEC_LANGS - {"ipython", "py"}
_HEREDOC_LANGS = frozenset({"shell", "sh", "bash", "zsh", "ksh"})


def _case_terminators(
    lines: list[str], start: int, width: int, lang: str
) -> set[tuple[int, int]]:
    """Find unpaired case closers, skipping literal fences before the first pattern."""
    if lang not in _HEREDOC_LANGS:
        return set()
    end = start
    fence = "`" * width
    shell = _ShellFenceState()
    has_case = has_sub = False
    while end < len(lines):
        line = lines[end]
        if not shell.consume_heredoc_line(line):
            if line.startswith(fence) and (has_case and has_sub or not shell.quote):
                break
            has_case |= "case" in line
            has_sub |= "$(" in line
            if not (has_case and has_sub):
                shell.scan(line, row=end, allow_heredoc=True)
        end += 1
    if not (has_case and has_sub):
        return set()

    from ._shell_patterns import parse_case_patterns

    positions, incomplete = parse_case_patterns(lines[start:end], start)
    if not incomplete or end == len(lines):
        return positions

    # A literal fence can interrupt the first parse inside a heredoc or
    # multiline string. Look ahead for the end of the case, then verify each
    # crossed fence with the real shell scanner before trusting that parse.
    # Only mask the leading ticks for the grammar, preserving byte offsets.
    candidate = lines[start:end]
    saw_esac = False
    for row in range(end, len(lines)):
        line = lines[row]
        if line.startswith(fence):
            ticks = len(line) - len(line.lstrip("`"))
            line = " " * ticks + line[ticks:]
        candidate.append(line)
        saw_esac |= "esac" in line
        if not saw_esac or (
            row + 1 < len(lines) and not lines[row + 1].startswith(fence)
        ):
            continue
        saw_esac = False
        recovered, _ = parse_case_patterns(candidate, start)
        if not recovered:
            return positions
        shell = _ShellFenceState(case_ends=recovered)
        for index in range(start, row + 1):
            original = lines[index]
            if shell.consume_heredoc_line(original):
                continue
            if original.startswith(fence) and not shell.quote:
                return positions
            shell.scan(original, row=index, allow_heredoc=True)
        if not shell.heredocs and not shell.quote:
            return recovered
    return positions


def _shell_quoting(lang: str) -> str:
    """Quote dialect for fence tracking in ``lang`` blocks."""
    if lang in ("ps1", "powershell"):
        return "powershell"
    if lang == "fish":
        return "fish"
    return "posix"


def _line_fence_states(
    text: str, streaming: bool = False
) -> list[tuple[int, bool, str]]:
    """Per-line fence state matching `_extract_codeblocks` recovery rules.

    Each entry is `(content_depth, is_fence_delimiter, outer_lang)`:
    - `content_depth` is nesting depth of the line's payload (0 = outside any fence)
    - `is_fence_delimiter` is True for open/close/recovery lines (skip tag checks)
    - `outer_lang` is the current top-level fence language, or "" at depth 0

    Replicates adjacent-fence recovery (` ``` ```lang` / ` ``````lang`) and
    language-tagged nested openers so thinking-tag checks agree with extraction.
    """
    lines = text.split("\n")
    wide_openers = (
        _wide_fence_openers(lines, streaming=streaming) if "``````" in text else set()
    )
    outer_closer_scans: dict[int, tuple[dict[int, bool | None], list[bool | None]]] = {}
    # Suffix queries only need to know whether a tagged fence remains. Compute
    # its last position once rather than rescanning for every literal example.
    last_tagged_fence = next(
        (
            i
            for i in range(len(lines) - 1, -1, -1)
            if _match_fence_opener(lines[i]) and re.match(r"^`{3,}\s*[^`\s]", lines[i])
        ),
        -1,
    )
    # Index literal substring occurrences too: missing closers otherwise cause
    # a full suffix scan for every unclosed thinking-tag example.
    thinking_closer_lines = {
        tag: [i for i, line in enumerate(lines) if tag in line]
        for tag in ("</think>", "</thinking>")
    }
    # Prose can separate a completed tool fence from a reasoning opener.
    # Index both boundaries so recovery need not rescan every remaining suffix.
    thinking_opener_lines = [
        i for i, line in enumerate(lines) if line.startswith(("<think>", "<thinking>"))
    ]
    fence_lines = [i for i, line in enumerate(lines) if line.startswith("```")]
    states: list[tuple[int, bool, str]] = []
    depth = 0
    fence_len = 0
    outer_lang = ""
    ipy_td = ipy_ts = ipy_s = ipy_d = False
    shell = _ShellFenceState()
    # Mirrors extraction's `ambiguous_fence_kept` for the current outer block.
    ambiguous_fence_kept = False
    after_triple_closer = False
    for i, line in enumerate(lines):
        if depth == 0:
            scan = _recover_repeated_closer(
                line, after_triple_closer and i not in wide_openers
            )
            after_triple_closer = False
            fence_match = _match_fence_opener(scan)
            if fence_match:
                fence_len = len(fence_match.group(1))
                outer_lang = scan[fence_len:].strip()
                states.append((0, True, ""))
                depth = 1
                ambiguous_fence_kept = False
                ipy_td = ipy_ts = ipy_s = ipy_d = False
                shell = _ShellFenceState(
                    quoting=_shell_quoting(outer_lang),
                    case_ends=_case_terminators(lines, i + 1, fence_len, outer_lang),
                )
                continue
            states.append((0, False, ""))
            continue

        if shell.consume_heredoc_line(line):
            states.append((depth, False, outer_lang))
            continue

        if depth == 1 and line.startswith("`" * fence_len):
            rest = line[fence_len:]
            if _JOINED_FENCE.match(rest):
                # A confirmed wide block after a missing closer starts
                # at the full width, not at the remaining three ticks.
                if i in wide_openers:
                    rest = line
                rest_match = re.match(r"^(`{3,})", rest)
                if not rest_match:
                    states.append((1, False, outer_lang))
                    continue
                states.append((1, True, outer_lang))
                fence_len = len(rest_match.group(1))
                outer_lang = rest[fence_len:].strip()
                depth = 1
                ambiguous_fence_kept = False
                ipy_td = ipy_ts = ipy_s = ipy_d = False
                shell = _ShellFenceState(
                    quoting=_shell_quoting(outer_lang),
                    case_ends=_case_terminators(lines, i + 1, fence_len, outer_lang),
                )
                continue
            if rest.startswith(("<think>", "<thinking>")):
                states.append((1, True, outer_lang))
                depth = 0
                fence_len = 0
                outer_lang = ""
                continue

        if outer_lang in _SHELL_LANGS:
            shell.scan(line, row=i, allow_heredoc=outer_lang in _HEREDOC_LANGS)
        elif outer_lang in ("ipython", "py"):
            ipy_td, ipy_ts, ipy_s, ipy_d = _scan_ipython_triple_quote(
                line, ipy_td, ipy_ts, ipy_s, ipy_d
            )

        line_fence_match = re.match(r"^(`{3,})", line)
        if line_fence_match:
            line_fence_len = len(line_fence_match.group(1))
            is_bare_fence = line.strip() == "`" * line_fence_len
            is_glued_result = outer_lang in _EXEC_LANGS and _is_glued_result_closer(
                line
            )
            # Mirror extraction: exec-lang outer blocks accept a closer at
            # least as long as the opener; non-exec blocks keep exact width.
            # Only at depth 1: a longer bare fence inside a nested level closes
            # that level via the `depth > 1` branch below, as before.
            is_outer_close = (is_bare_fence or is_glued_result) and (
                line_fence_len == fence_len
                or (
                    outer_lang in _EXEC_LANGS
                    and depth == 1
                    and line_fence_len >= fence_len
                )
            )
            if is_outer_close or (is_bare_fence and depth > 1):
                if shell.quote or ipy_td or ipy_ts:
                    states.append((depth, False, outer_lang))
                    continue
                next_has_content = i + 1 < len(lines) and bool(lines[i + 1].strip())
                next_is_fence = i + 1 < len(lines) and bool(
                    re.match(r"^`{3,}", lines[i + 1])
                )
                next_is_tool_opener = i + 1 < len(lines) and _is_tool_opener_line(
                    lines[i + 1]
                )
                # Mirror extraction: a longer bare fence for an exec-lang block
                # stays literal if ordinary content follows. A standalone
                # thinking opener starts a new Markdown section rather than
                # continuing the command.
                if (
                    outer_lang in _EXEC_LANGS
                    and line_fence_len > fence_len
                    and depth == 1
                    and next_has_content
                    and not next_is_fence
                    and lines[i + 1].strip() not in ("<think>", "<thinking>")
                ):
                    states.append((depth, False, outer_lang))
                    continue
                if (
                    depth == 1
                    and next_has_content
                    and not next_is_fence
                    and outer_lang not in _EXEC_LANGS
                ):
                    # Match extraction's bounded nested-fence lookahead. Without
                    # a confirmed inner closer, non-streaming keeps this fence
                    # literal; streaming conservatively opens another level.
                    has_closing_fence = False
                    has_following_tagged_fence = False
                    following_tagged_idx: int | None = None
                    nested_closer_idx: int | None = None
                    for j in range(i + 1, min(i + 20, len(lines))):
                        if re.match(r"^(`{3,})$", lines[j].strip()):
                            nested_closer_idx = j
                            has_closing_fence = any(
                                lines[k].strip()
                                for k in range(j + 1, min(j + 5, len(lines)))
                            )
                            break
                        if _match_fence_opener(lines[j]) and len(lines[j].strip()) > 3:
                            has_following_tagged_fence = True
                            following_tagged_idx = j
                            break
                    # Mirror extraction's recovered-closer rule: with no
                    # confirmed nested closer, this fence closes the outer
                    # block when nothing after it can (either the window hit
                    # a tagged block with no outer closer after it, or no
                    # fence is in the window and none remains before EOF).
                    no_outer_closer_after = False
                    if (
                        not streaming
                        and not has_closing_fence
                        and (
                            following_tagged_idx is not None
                            or nested_closer_idx is None
                        )
                    ):
                        if fence_len not in outer_closer_scans:
                            outer_closer_scans[fence_len] = _outer_closer_scan(
                                lines, fence_len, wide_openers
                            )
                        verdicts, suffix = outer_closer_scans[fence_len]
                        no_outer_closer_after = (
                            verdicts.get(following_tagged_idx)
                            if following_tagged_idx is not None
                            else None
                            if ambiguous_fence_kept
                            else suffix[i + 1]
                        ) is False
                    states.append((depth, True, outer_lang))
                    next_line = lines[i + 1]
                    opener_pos = bisect_left(thinking_opener_lines, i + 1)
                    fence_pos = bisect_left(fence_lines, i + 1)
                    if opener_pos < len(thinking_opener_lines):
                        opener_line = lines[thinking_opener_lines[opener_pos]]
                        opener_close = (
                            "</thinking>"
                            if opener_line.startswith("<thinking>")
                            else "</think>"
                        )
                        # Intervening output/example fences must not hide an
                        # unfinished reasoning opener from the fail-closed path.
                        if (
                            fence_pos == len(fence_lines)
                            or thinking_opener_lines[opener_pos]
                            < fence_lines[fence_pos]
                            or bisect_left(
                                thinking_closer_lines[opener_close],
                                thinking_opener_lines[opener_pos],
                            )
                            == len(thinking_closer_lines[opener_close])
                        ):
                            next_line = opener_line
                    if next_line.startswith(("<think>", "<thinking>")):
                        # Only this branch reads `nested_example_continues`.
                        # Scanning the remaining suffix on every bare fence
                        # made large Markdown quadratic even when no thinking
                        # tags were present.
                        nested_example_continues = False
                        if nested_closer_idx is not None:
                            # A later tagged fence after the nested closer is a
                            # tool call. That shape is also unfinished reasoning
                            # after a completed save (`Considering:` then ```draft
                            # then ```shell): unlabelled content between the tag
                            # and nested fence cannot tell those apart, so fail
                            # closed. Nested unclosed-think saves still extract
                            # when no later tagged command follows. Search the
                            # rest of the message, not a 4-line window: blank
                            # lines between the nested closer and a later
                            # ```shell would otherwise hide the command.
                            nested_example_continues = (
                                last_tagged_fence <= nested_closer_idx
                            )
                        start_tag = (
                            "<thinking>"
                            if next_line.startswith("<thinking>")
                            else "<think>"
                        )
                        close_tag = start_tag.replace("<", "</")
                        closer_lines = thinking_closer_lines[close_tag]
                        closer_pos = bisect_left(closer_lines, i + 1)
                        thinking_closer_idx = (
                            closer_lines[closer_pos]
                            if closer_pos < len(closer_lines)
                            else None
                        )
                        thinking_closed = thinking_closer_idx is not None
                        # A tagged fence can itself be inside a literal nested
                        # example. Confirm the unlabelled example's closer after
                        # the thinking span instead of truncating the outer save
                        # at its opener merely because lookahead hit ```shell.
                        if thinking_closer_idx is not None:
                            after_thinking = bisect_left(
                                fence_lines, thinking_closer_idx + 1
                            )
                            if after_thinking < len(fence_lines):
                                example_close = fence_lines[after_thinking]
                                if (
                                    re.fullmatch(r"`{3,}", lines[example_close])
                                    and example_close + 1 < len(lines)
                                    and lines[example_close + 1].strip()
                                    and not lines[example_close + 1].startswith("```")
                                ):
                                    has_closing_fence = True
                                    nested_example_continues = True
                        # A bare fence *before* the reasoning closer belongs
                        # to reasoning, not a literal example beginning with
                        # thinking tags. A later tagged tool confirms that the
                        # preceding save ended; otherwise keep nested examples.
                        reasoning_contains_fence = (
                            nested_closer_idx is not None
                            and thinking_closer_idx is not None
                            and nested_closer_idx < thinking_closer_idx
                        )
                        # Unclosed reasoning after this fence means the tool
                        # block completed — nested unlabelled examples close
                        # their thinking tags because those tags are content.
                        # An unclosed opener as the first nested-example line
                        # still continues the save when lookahead finds a
                        # nested closer and no later tagged command.
                        # During streaming, closed tags alone cannot distinguish
                        # reasoning from a still-growing literal nested example.
                        # Wait for a following tagged fence before recovering a
                        # completed tool block; never execute a truncated save.
                        if (
                            streaming
                            and thinking_closer_idx is not None
                            and has_following_tagged_fence
                            and fence_pos < len(fence_lines)
                            and fence_lines[fence_pos] < thinking_closer_idx
                            and not has_closing_fence
                        ):
                            # A growing literal example may not have emitted
                            # its closing fence yet. Do not expose a prefix save.
                            depth += 1
                        elif (
                            (not thinking_closed or reasoning_contains_fence)
                            and not nested_example_continues
                        ) or (
                            not has_closing_fence
                            and (not streaming or has_following_tagged_fence)
                        ):
                            depth = 0
                            fence_len = 0
                            outer_lang = ""
                        else:
                            depth += 1
                    elif no_outer_closer_after:
                        # Match extraction's recovered save boundary before
                        # classifying later reasoning tags as literal content:
                        # either the window hit a tagged block with no outer
                        # closer after it, or no fence follows in the window
                        # and none can close the outer block before EOF.
                        depth = 0
                        fence_len = 0
                        outer_lang = ""
                    elif has_closing_fence or streaming:
                        depth += 1
                    if depth:
                        ambiguous_fence_kept = True
                    continue
                if (
                    depth == 1
                    and streaming
                    and outer_lang not in _EXEC_LANGS
                    and not next_is_tool_opener
                    and not (i + 1 < len(lines) - 1 and not lines[i + 1].strip())
                ):
                    states.append((depth, True, outer_lang))
                    depth += 1
                    continue
                states.append((depth, True, outer_lang))
                depth -= 1
                if depth == 0:
                    after_triple_closer = fence_len == 3
                    fence_len = 0
                    outer_lang = ""
                continue
            potential_lang = line[line_fence_len:].strip()
            if _is_valid_lang_tag(potential_lang) and not (ipy_td or ipy_ts):
                states.append((depth, True, outer_lang))
                depth += 1
                continue
            states.append((depth, False, outer_lang))
            continue

        states.append((depth, False, outer_lang))
    return states


def _is_standalone_outside_fences(text: str, tag: str, streaming: bool = False) -> bool:
    """
    Return True if `tag` appears at the start of a line in `text` that is NOT inside a code fence.

    Used to distinguish genuine thinking-section markers from the same tags appearing
    as literal file content inside a save/patch code block. Fence tracking follows
    `_extract_codeblocks` (adjacent-fence recovery and nested language tags).
    """
    if tag not in text:
        return False
    lines = text.split("\n")
    for line, (depth, is_delim, _) in zip(
        lines, _line_fence_states(text, streaming=streaming), strict=True
    ):
        if is_delim:
            continue
        if depth == 0 and line.startswith(tag):
            return True
    return False


def _literal_thinking_closers(text: str, streaming: bool = False) -> set[int]:
    """Offsets of closing thinking tags inside non-thinking code fences.

    Compute all offsets in one pass so repeated literal tags in templates do
    not each rescan the whole message during streaming extraction.

    A closer that appears after a genuine standalone thinking opener is still
    a thinking-section end even if a code fence opened *inside* that reasoning
    and was never closed (Claude sometimes forgets to close those). Skipping
    it would hide later tool blocks.
    """
    lines = text.split("\n")
    states = _line_fence_states(text, streaming=streaming)
    literal_closers: set[int] = set()
    offset = 0
    in_thinking = False
    for line, (depth, is_delim, outer_lang) in zip(lines, states, strict=True):
        if (
            (not is_delim and depth == 0) or (is_delim and line.startswith("```"))
        ) and line.lstrip("`").startswith(("<thinking>", "<think>")):
            in_thinking = True
        if not in_thinking and depth > 0 and not _is_thinking_lang(outer_lang):
            literal_closers.update(
                offset + match.start()
                for match in re.finditer(r"</(?:thinking|think)>", line)
            )
        if in_thinking and re.search(r"</(?:thinking|think)>", line):
            # Inline reasoning can open and close on the same line. A closer
            # also ends reasoning whose inner code fence was left unclosed.
            in_thinking = False
        offset += len(line) + 1
    return literal_closers


def _unclosed_standalone_after(
    text: str, after_pos: int, streaming: bool = False
) -> bool:
    """True if a fence-outside thinking opener after `after_pos` has no closer."""
    # The closer ends reasoning even when its inner fence was left unclosed.
    # Fence state from that reasoning must not hide openers in the new suffix.
    text = text[after_pos:]
    lines = text.split("\n")
    states = _line_fence_states(text, streaming=streaming)
    offset = 0
    for line, (depth, is_delim, _) in zip(lines, states, strict=True):
        line_start = offset
        offset += len(line) + 1
        if is_delim or depth != 0:
            continue
        for start_tag in ("<thinking>", "<think>"):
            if line.startswith(start_tag):
                close_tag = start_tag.replace("<", "</")
                if close_tag not in text[line_start:]:
                    return True
    return False


def _outer_closer_index(lines: list[str]) -> dict[int, bool | None]:
    """Index outer-closer verdicts for tagged fence lines in linear time."""
    return _outer_closer_scan(lines, 3, _wide_fence_openers(lines))[0]


def _outer_closer_scan(
    lines: list[str], outer_fence_len: int, wide_openers: set[int]
) -> tuple[dict[int, bool | None], list[bool | None]]:
    """Index outer-closer verdicts in linear time for one outer fence length.

    Returns `(verdicts, suffix)`. `suffix[k]` answers the same question for
    the text starting at line `k`: True if an unmatched bare closer remains,
    False if none does (EOF), None if an unclosed tagged block intervenes.

    A True verdict means a later unmatched bare closer continues the outer
    save/patch, so its earlier candidate closer is literal content. False
    means no outer closer remains; None means an unclosed tagged block makes
    the decision ambiguous. Invalid candidate openers are absent (also None).

    Match tagged openers with bare closers first, then walk backward, skipping
    complete tagged blocks. An unmatched bare closer proves continuation;
    an unmatched opener makes the suffix ambiguous; only EOF proves absence.
    Invalid tags stay literal. This preserves the forward scan's depth semantics
    without repeated suffix scans or a process-wide cache of message content.
    """
    openers: list[int] = []
    matching: dict[int, int] = {}
    bare: set[int] = set()
    verdicts: dict[int, bool | None] = {}
    for i, line in enumerate(lines):
        fence = re.match(r"^(`{3,})(.*)$", line)
        if fence is None:
            continue
        tag = fence.group(2).strip()
        # Extraction splits a closer joined to the next opener ("``````shell")
        # into both: the line closes the open block, then opens a tagged one.
        rest = line[outer_fence_len:]
        joined = i not in wide_openers and bool(_JOINED_FENCE.match(rest))
        # Extraction also accepts a closer concatenated with a reasoning tag.
        # It closes the outer block but does not open another fenced block.
        thinking_close = rest.startswith(("<think>", "<thinking>"))
        if not tag or joined or thinking_close:
            # Nested tagged blocks accept any bare width, but only an exact
            # outer-width fence (or a joined closer) can continue the save.
            if len(fence.group(1)) == outer_fence_len or joined or thinking_close:
                bare.add(i)
            # A bare triple inside a confirmed wide block must not end it
            # early: a second literal triple would then look like an outer
            # closer and pull intervening prose into the preceding save.
            if openers and (
                openers[-1] not in wide_openers or len(fence.group(1)) == 6
            ):
                matching[openers.pop()] = i
        if tag and (joined or _is_valid_lang_tag(tag)):
            openers.append(i)
            verdicts[i] = None

    suffix: list[bool | None] = [False] * (len(lines) + 1)
    for i in range(len(lines) - 1, -1, -1):
        if i in verdicts:
            closer = matching.get(i)
            # A joined line closes the outer block before opening the next
            # one. Lookahead queries at that line must see the closer too,
            # not just suffix queries that encounter it from farther away.
            if i in bare:
                verdicts[i] = True
            else:
                verdicts[i] = None if closer is None else suffix[closer + 1]
        if i in bare:
            suffix[i] = True
        elif i in verdicts:
            suffix[i] = verdicts[i]
        else:
            suffix[i] = suffix[i + 1]
    return verdicts, suffix


def _extract_codeblocks(
    markdown: str,
    streaming: bool = False,
    heredoc_losses: list[UnterminatedHeredoc] | None = None,
    preserve_positions: bool = False,
) -> Generator[Codeblock, None, None]:
    """
    Extracts code blocks from a markdown string using context-aware pattern matching.

    Note: Tracing removed from this function as it's called hundreds of times
    per conversation, creating ~97% of all trace spans (see Issue #199).

    Args:
        markdown: The markdown string to extract code blocks from
        streaming: If True, requires blank line after ``` to confirm block closure.
                   This prevents extracting incomplete blocks during streaming.
        heredoc_losses: If given, a shell block whose heredoc never terminates
                   (so it and every later block are dropped) is appended here.
                   Recorded only when not streaming, where an open heredoc is
                   just an unfinished message.

    Tricks used:
    - Opening ``` must be at start of line, optionally preceded by blank lines
    - Closing ``` must be alone on line, optionally followed by blank lines or EOF
    - ``` with content immediately before/after is treated as literal text, not delimiter

    This handles nested cases where ``` appears inside string literals or other content.
    """
    # Normalize line endings first: the thinking-tag boundary checks below match
    # on "\n", so a CR-only "<think>" would otherwise escape the unclosed-tag exit
    # and normalization would then expose its fences as code blocks.
    source_map = SourceMap(markdown) if preserve_positions else None
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")
    # Line count of the reply as the user sees it, before reasoning is stripped.
    reply_line_count = markdown.count("\n") + 1

    # dont extract codeblocks from thinking blocks
    # (since claude sometimes forgets to close codeblocks in its thinking,
    #  and gemini uses </thinking> instead of </think>)
    # Only strip when the closing tag is genuine: the corresponding opening tag
    # must be either (a) standalone at a line boundary, or (b) absent entirely
    # (Gemini uses "```thinking>" with no "<" before "thinking>", so no <thinking>
    # appears in the prefix at all).  We must NOT strip when <think> appears only
    # concatenated with a fence closer (e.g. "```<think>") — that is handled later
    # by the inner-loop fence-recovery logic.
    while True:
        _concatenated_end_found = False
        _concatenated_end_pos = -1
        _stripped = False
        _literal_closers = (
            _literal_thinking_closers(markdown, streaming=streaming)
            if "</think" in markdown
            else set()
        )
        for _think_end_tag in ["</thinking>", "</think>"]:
            _search_from = 0
            # ``markdown`` only changes in the strip branch, which breaks, so
            # the line split and fence states are reusable across closers.
            _lines_cache: list[str] | None = None
            _states_cache: list | None = None
            while True:
                _think_end = markdown.find(_think_end_tag, _search_from)
                if _think_end == -1:
                    break
                # Literal closer inside save/patch/shell/etc. is file content, not a
                # thinking-section end. Skip it and keep looking (Gemini `thinking>`
                # fences are still actionable — they are thinking langs).
                if _think_end in _literal_closers:
                    _search_from = _think_end + 1
                    continue
                _think_start_tag = _think_end_tag.replace("/", "")  # e.g. "<think>"
                # Use the complete message for fence lookahead, not a prefix
                # truncated just before this closer. Keep tool calls preceding
                # the opener when removing a later reasoning section.
                _standalone_start = None
                _concatenated_start = None
                _gemini_fence_start = None
                _has_any = False
                _offset = 0
                if _states_cache is None or _lines_cache is None:
                    _lines_cache = markdown.split("\n")
                    _states_cache = list(
                        _line_fence_states(markdown, streaming=streaming)
                    )
                for _line, (_depth, _delim, _outer) in zip(
                    _lines_cache, _states_cache, strict=True
                ):
                    if _offset >= _think_end:
                        break
                    # Only text before this closer can open it. A second
                    # `<think>` after `</think>` on the same line is a new
                    # section, not an opener preceding this closer.
                    _line_before = _line[: max(0, _think_end - _offset)]
                    _payload = _line_before.lstrip("`")
                    _concat_here = _delim and _payload.startswith(_think_start_tag)
                    if _think_start_tag in _line_before and (
                        _depth == 0 or _is_thinking_lang(_outer) or _concat_here
                    ):
                        _has_any = True
                    if _concat_here and _concatenated_start is None:
                        # Keep the fence closer (` ``` `) and strip from the
                        # thinking tag. Leaving the span in place lets fence
                        # recovery split ```<think> and extract inner commands.
                        _concatenated_start = (
                            _offset + len(_line_before) - len(_payload)
                        )
                    if (
                        not _delim
                        and _depth == 0
                        and _line.startswith(_think_start_tag)
                    ):
                        if _standalone_start is None:
                            # Repeated openers are one span: keep the first.
                            _standalone_start = _offset
                    if _delim and _depth == 0:
                        _fence_match = re.match(r"^(`{3,})", _line)
                        if _fence_match and _is_thinking_lang(
                            _line[len(_fence_match.group(1)) :].strip()
                        ):
                            _gemini_fence_start = _offset
                    _offset += len(_line) + 1
                _has_standalone = _standalone_start is not None
                # With no opener, a closer inside an inline code span is prose
                # mentioning the tag, not the end of reasoning. Stripping from
                # offset 0 would delete every tool call before it.
                _line_start = markdown.rfind("\n", 0, _think_end) + 1
                _after_tag = _think_end + len(_think_end_tag)
                _line_end = markdown.find("\n", _after_tag)
                if _line_end == -1:
                    _line_end = len(markdown)
                if (
                    not _has_any
                    and _gemini_fence_start is None
                    and _in_inline_code_span(
                        markdown[_line_start:_think_end],
                        markdown[_after_tag:_line_end],
                        may_continue=streaming and _line_end == len(markdown),
                    )
                ):
                    _search_from = _think_end + 1
                    continue
                # Strip if standalone opening exists, concatenated ```<think>
                # is closed, or there is no real opening tag outside literal
                # file content (Gemini ```thinking>).
                if _has_standalone or not _has_any or _concatenated_start is not None:
                    # Ordinary reasoning removes only its own span. Concatenated
                    # ```<think> keeps the fence closer. Gemini's ```thinking>
                    # opener has no <thinking> tag; strip from that fence so a
                    # prior save with literal tags survives.
                    if _standalone_start is not None or _concatenated_start is not None:
                        # Repeated openers form one span regardless of whether
                        # the first opener was standalone or fence-concatenated.
                        _start = min(
                            pos
                            for pos in (_standalone_start, _concatenated_start)
                            if pos is not None
                        )
                    elif _gemini_fence_start is not None:
                        _start = _gemini_fence_start
                    else:
                        _start = 0
                    _end = _think_end + len(_think_end_tag)
                    _padding = "\n" if _start > 0 else ""
                    if source_map is not None:
                        source_map.remove(_start, _end, _padding)
                    markdown = markdown[:_start] + _padding + markdown[_end:]
                    _stripped = True
                    break
                # Found </think> but didn't strip: opening was inline in prose,
                # not a line-start or ```<think> fence. Inner-loop recovery
                # still needs the closer position for unclosed-after checks.
                # NOTE: if both </thinking> and </think> appear concatenated in the same message,
                # _concatenated_end_pos is overwritten by the second iteration (the later position).
                # This means the _after_concat scan misses standalone think blocks between the two
                # concatenated end-tags. Emitting both concatenated closers in one message is
                # extremely unlikely in practice so this edge case is acceptable.
                _concatenated_end_found = True
                _concatenated_end_pos = _think_end + len(_think_end_tag)
                break  # first actionable closer of this tag type
            if _stripped:
                break
        if not _stripped:
            break
        # Recheck both variants after stripping; offsets and fence state belong
        # to the remaining suffix, and it may contain another thinking section.

    # if start thinking tag but no end, early exit (only for standalone tags;
    # concatenated occurrences like "```<think>" are handled by inner-loop logic).
    if not _concatenated_end_found:
        for _think_start_tag in ["<thinking>", "<think>"]:
            if _is_standalone_outside_fences(
                markdown, _think_start_tag, streaming=streaming
            ):
                return
    else:
        # A concatenated </think> was found (not stripped). Check if any standalone
        # <think> appearing AFTER that closing tag is genuinely unclosed. If so,
        # early-exit to avoid extracting blocks from inside an unclosed thinking section.
        if _unclosed_standalone_after(
            markdown, _concatenated_end_pos, streaming=streaming
        ):
            return

    # speed check (early exit): check if message contains a code block
    # Check for at least 2 fence markers (3+ backticks each)
    fence_pattern = re.compile(r"`{3,}")
    if len(fence_pattern.findall(markdown)) < 2:
        return

    lines = markdown.split("\n")
    make_block = BlockFactory(Codeblock, source_map, lines)
    wide_openers = (
        _wide_fence_openers(lines, streaming=streaming)
        if "``````" in markdown
        else set()
    )
    outer_closer_scans: dict[int, tuple[dict[int, bool | None], list[bool | None]]] = {}
    i = 0
    after_triple_closer = False

    while i < len(lines):
        line = _recover_repeated_closer(
            lines[i], after_triple_closer and i not in wide_openers
        )
        make_block.advance(i, len(lines[i]) - len(line))
        after_triple_closer = False

        # Look for code block start (3+ backticks)
        # Count the backticks at the start of the line
        fence_match = _match_fence_opener(line)
        if fence_match:
            fence_len = len(fence_match.group(1))
            start_line = i  # Track the starting line number
            lang = line[fence_len:].strip()
            content_lines: list[str] = []
            i += 1
            reprocess_current_line = False

            # Track nesting depth to handle nested code blocks
            nesting_depth = 1
            # Set once a depth-1 bare fence was kept open by the nested-block
            # heuristic. After such a guess, a final fence before prose is no
            # longer a trustworthy closer (it may merge several blocks).
            ambiguous_fence_kept = False
            shell = _ShellFenceState(
                quoting=_shell_quoting(lang),
                case_ends=_case_terminators(lines, i, fence_len, lang),
            )
            # For IPython blocks: track whether we are inside a Python triple-quoted
            # string (``"""`` or ``'''``).  A bare fence inside such a string is
            # literal Python source, not a markdown block delimiter.
            # Ordinary quote flags persist only across backslash-continued lines
            # so ``s = 'abc \\`` + ``\"\"\"`` does not open triple-double state.
            _ipython_in_triple_double: bool = False
            _ipython_in_triple_single: bool = False
            _ipython_in_single: bool = False
            _ipython_in_double: bool = False

            # Collect content until we find the matching closing ```
            while i < len(lines):
                line = lines[i]

                if shell.consume_heredoc_line(line):
                    content_lines.append(line)
                    i += 1
                    continue

                # Recover from malformed adjacent fences where a closing fence for the
                # current block is directly concatenated with the opening fence of the
                # next block, e.g. "``````shell" instead of "```\n```shell".
                if nesting_depth == 1 and line.startswith("`" * fence_len):
                    rest = line[fence_len:]
                    if _JOINED_FENCE.match(rest):
                        yield make_block(
                            lang,
                            "\n".join(content_lines),
                            start=start_line,
                            fence="`" * fence_len,
                            end=i,
                            closing_width=0 if i in wide_openers else fence_len,
                        )
                        # Keep a confirmed wide opener intact when the
                        # preceding block is missing its own closer.
                        if i not in wide_openers:
                            make_block.advance(i, fence_len)
                            lines[i] = rest
                        reprocess_current_line = True
                        break

                    # Some models concatenate the closing fence with a thinking tag,
                    # e.g. "```<think>". Recover by treating the leading fence as the
                    # closing delimiter and reprocessing the remainder on the same line.
                    if rest.startswith(("<think>", "<thinking>")):
                        yield make_block(
                            lang,
                            "\n".join(content_lines),
                            start=start_line,
                            fence="`" * fence_len,
                            end=i,
                            closing_width=fence_len,
                        )
                        make_block.advance(i, fence_len)
                        lines[i] = rest
                        reprocess_current_line = True
                        break

                if lang in _SHELL_LANGS:
                    shell.scan(line, row=i, allow_heredoc=lang in _HEREDOC_LANGS)
                elif lang in ("ipython", "py"):
                    # Update triple-quoted-string state line-by-line so that
                    # bare fences inside ``"""..."""`` or ``'''...'''`` are
                    # treated as literal Python content rather than block closers.
                    (
                        _ipython_in_triple_double,
                        _ipython_in_triple_single,
                        _ipython_in_single,
                        _ipython_in_double,
                    ) = _scan_ipython_triple_quote(
                        line,
                        _ipython_in_triple_double,
                        _ipython_in_triple_single,
                        _ipython_in_single,
                        _ipython_in_double,
                    )

                # Check if this line starts with backticks (potential opening or closing)
                line_fence_match = re.match(r"^(`{3,})", line)
                if line_fence_match:
                    line_fence_len = len(line_fence_match.group(1))
                    # Check if this is a bare fence (only backticks on the line)
                    is_bare_fence = line.strip() == "`" * line_fence_len
                    # 'Ran command' glued to a shell closer is trailing junk, not a
                    # tag (#6520). In a save/patch body it may be file content, and
                    # closing there would write a truncated file.
                    is_glued_result = lang in _EXEC_LANGS and _is_glued_result_closer(
                        line
                    )
                    # For closing the outer block, need exact match of opening
                    # fence length, except for exec langs: a bare fence at depth
                    # 1 is never a nested opener there (shell/ipython have no
                    # triple-backtick syntax), so a closer at least as long as
                    # the opener closes the block (CommonMark). Non-exec save
                    # blocks keep the exact-width rule so a longer bare fence in
                    # their body stays literal content.
                    # For inner nested blocks, any bare fence can close them.
                    is_outer_close = (is_bare_fence or is_glued_result) and (
                        line_fence_len == fence_len
                        or (
                            lang in _EXEC_LANGS
                            and nesting_depth == 1
                            and line_fence_len >= fence_len
                        )
                    )
                    if is_outer_close or (is_bare_fence and nesting_depth > 1):
                        # Bare fence - determine if opening or closing based on context
                        # A fence inside an open quoted string or a Python
                        # triple-quoted string is literal content, not a markdown
                        # delimiter (same rationale as heredoc bodies).
                        if (
                            shell.quote
                            or _ipython_in_triple_double
                            or _ipython_in_triple_single
                        ):
                            content_lines.append(line)
                            i += 1
                            continue

                        # Check next line
                        has_next_line = i + 1 < len(lines)
                        next_has_content = has_next_line and lines[i + 1].strip() != ""
                        next_is_blank = has_next_line and lines[i + 1].strip() == ""
                        # In streaming mode, a trailing empty string from split("\n")
                        # is indistinguishable from a real blank line. When the blank
                        # line is the last element, it's likely a split artifact from
                        # content ending with "\n", not a real confirmation line.
                        # Only treat it as a real blank if there's more content after.
                        if streaming and next_is_blank and i + 1 == len(lines) - 1:
                            next_is_blank = False
                        next_is_fence = has_next_line and bool(
                            re.match(r"^`{3,}", lines[i + 1])
                        )
                        next_is_tool_opener = has_next_line and _is_tool_opener_line(
                            lines[i + 1]
                        )

                        # A bare fence *longer* than the opener is a closer for an
                        # exec-lang block at a Markdown boundary (blank, EOF,
                        # another fence, or a standalone thinking opener).
                        # When ordinary content follows, the line is a
                        # literal content line of backticks, not a delimiter — see
                        # test_adjacent_fences_bare_multifence_content_line. An
                        # exact-width fence keeps the existing "always a closer for
                        # exec langs" rule (shell has no nested fences).
                        if (
                            lang in _EXEC_LANGS
                            and line_fence_len > fence_len
                            and nesting_depth == 1
                            and next_has_content
                            and not next_is_fence
                            and lines[i + 1].strip() not in ("<think>", "<thinking>")
                        ):
                            content_lines.append(line)
                            i += 1
                            continue

                        # Decision logic:
                        # 1. If we have nested blocks open (depth > 1), prefer closing
                        #    This fixes the case where ``` appears after a nested block
                        #    like ```text, where it should close that block.
                        # 2. If next line has content and isn't a fence -> opening
                        # 3. If streaming mode:
                        #    - Require blank line after ``` to confirm closure
                        #    - Otherwise treat as incomplete (don't extract)
                        # 4. If not streaming:
                        #    - Blank line or EOF -> closing

                        if nesting_depth > 1:
                            # We have nested blocks open, this should close the innermost one
                            nesting_depth -= 1
                            if nesting_depth == 0:
                                # Check streaming condition before yielding
                                if streaming and not next_is_blank:
                                    # Streaming mode requires blank line to confirm closure
                                    # Incomplete block - don't extract
                                    break
                                # Either not streaming, or streaming with blank line - extract
                                yield make_block(
                                    lang,
                                    "\n".join(content_lines),
                                    start=start_line,
                                    fence="`" * fence_len,
                                    end=i,
                                )
                                i += 1
                                break
                            else:
                                content_lines.append(line)
                        elif (
                            next_has_content
                            and not next_is_fence
                            and lang not in _EXEC_LANGS
                        ):
                            # Next line has content - check if this is a real nested block.
                            if nesting_depth > 1:
                                # We're already nested, this opens another level
                                nesting_depth += 1
                                content_lines.append(line)
                            elif nesting_depth == 1:
                                # At depth 1, look ahead to see if there's a matching closing fence.
                                # This distinguishes real nested blocks from bare backticks in content.
                                # Paths that yield break out of the block, so this
                                # flag only survives when the fence was kept open.
                                was_ambiguous = ambiguous_fence_kept
                                ambiguous_fence_kept = True
                                has_closing_fence = False
                                lang_tagged_fence_j: int | None = None
                                for j in range(i + 1, min(i + 20, len(lines))):
                                    # Check if this line is a bare fence (only backticks)
                                    inner_fence_match = re.match(
                                        r"^(`{3,})$", lines[j].strip()
                                    )
                                    if inner_fence_match:
                                        # Found a bare fence — check if content follows it
                                        has_more_content = any(
                                            lines[k].strip() != ""
                                            for k in range(
                                                j + 1, min(j + 5, len(lines))
                                            )
                                        )
                                        if has_more_content:
                                            # Looks like a nested block: opener → content → closer → more
                                            has_closing_fence = True
                                        break
                                    elif (
                                        _match_fence_opener(lines[j])
                                        and len(lines[j].strip()) > 3
                                    ):
                                        # Hit a language-tagged fence before any bare inner fence.
                                        # Determine whether the outer block continues after this
                                        # inner block closes, or whether the bare fence at `i`
                                        # is actually the outer block's closer.
                                        lang_tagged_fence_j = j
                                        break

                                if has_closing_fence:
                                    # Confirmed nested block: opener → content → closer → more content
                                    nesting_depth += 1
                                    content_lines.append(line)
                                elif lang_tagged_fence_j is not None:
                                    # Lookahead crossed into a language-tagged block. Use
                                    # the per-parse suffix index to decide: does the
                                    # outer block have an explicit bare-fence closer AFTER
                                    # the inner block closes?
                                    # If YES → outer block has its own closer later, so the
                                    #           bare fence at i is literal content (original).
                                    # If NO  → no outer closer after the inner block, so the
                                    #           bare fence at i IS the outer closer; yield now.
                                    if fence_len not in outer_closer_scans:
                                        outer_closer_scans[fence_len] = (
                                            _outer_closer_scan(
                                                lines, fence_len, wide_openers
                                            )
                                        )
                                    outer_has_closer = outer_closer_scans[fence_len][
                                        0
                                    ].get(lang_tagged_fence_j)
                                    if outer_has_closer is True:
                                        # Outer block has an explicit closer later.
                                        # Streaming: use the original increment so the
                                        # nesting-depth chain resolves correctly as more
                                        # tokens arrive (matches original behaviour).
                                        # Non-streaming: append as literal content; the
                                        # explicit outer closer will close at depth 1.
                                        if streaming:
                                            nesting_depth += 1
                                        content_lines.append(line)
                                    elif outer_has_closer is False:
                                        # No outer closer found after the inner block.
                                        # Non-streaming (complete message): bare fence IS
                                        # the outer closer; yield the block now.
                                        # Streaming: may be a truncated prefix — the outer
                                        # closer may not have arrived yet; stay conservative
                                        # and use the original increment to avoid a premature
                                        # partial yield.
                                        if not streaming:
                                            nesting_depth -= 1
                                            if nesting_depth == 0:
                                                yield make_block(
                                                    lang,
                                                    "\n".join(content_lines),
                                                    start=start_line,
                                                    fence="`" * fence_len,
                                                    end=i,
                                                )
                                                i += 1
                                                break
                                            else:
                                                content_lines.append(line)
                                        else:
                                            # Streaming: conservative — increment so more
                                            # content can still resolve this correctly.
                                            nesting_depth += 1
                                            content_lines.append(line)
                                    else:
                                        # An unfinished tagged block is ambiguous. Streaming
                                        # must retain the same conservative depth increment
                                        # as the other lookahead outcomes, including prefixes.
                                        if streaming:
                                            nesting_depth += 1
                                        content_lines.append(line)
                                elif streaming:
                                    # In streaming mode, be conservative: treat bare fence
                                    # followed by content as a nested block opener even without
                                    # confirmed closing pattern. This prevents incorrectly
                                    # extracting incomplete blocks when later bare fences
                                    # would close this nested block but leave the outer unclosed.
                                    nesting_depth += 1
                                    content_lines.append(line)
                                else:
                                    # No fence inside the lookahead window. If nothing
                                    # after this line can close the outer block (only
                                    # prose, or complete tagged blocks, until EOF), this
                                    # fence IS the closer: treating it as literal would
                                    # leave the block unclosed and drop it along with
                                    # every later block (gptme/gptme#4817). Otherwise a
                                    # later bare closer exists, so this one is content.
                                    if fence_len not in outer_closer_scans:
                                        outer_closer_scans[fence_len] = (
                                            _outer_closer_scan(
                                                lines, fence_len, wide_openers
                                            )
                                        )
                                    if (
                                        not was_ambiguous
                                        and outer_closer_scans[fence_len][1][i + 1]
                                        is False
                                    ):
                                        yield make_block(
                                            lang,
                                            "\n".join(content_lines),
                                            start=start_line,
                                            fence="`" * fence_len,
                                            end=i,
                                        )
                                        i += 1
                                        break
                                    content_lines.append(line)
                            else:
                                content_lines.append(line)
                        elif streaming:
                            # Exec langs (shell, bash, ipython, …) have no
                            # triple-backtick syntax of their own, so a bare
                            # fence at depth 1 is unambiguously a block closer
                            # even in streaming mode — no blank-line confirmation
                            # is required.  This makes streaming extraction
                            # consistent with non-streaming for exec langs and
                            # prevents the trailing-blank-line sensitivity where
                            # an extra ``\n`` at end-of-message flips the result
                            # from no-block to an oversized block.
                            if (
                                lang in _EXEC_LANGS
                                and not shell.quote
                                and not _ipython_in_triple_double
                                and not _ipython_in_triple_single
                            ):
                                # A bare fence *longer* than the opener may still
                                # turn out to be literal content: the following
                                # line has not arrived yet. Yield only once a real
                                # blank line (or a following fence) confirms
                                # closure; otherwise keep the block open so the
                                # streamed tail is not dropped (gptme/gptme#5386
                                # Greptile P1 "Streamed commands lose their tail").
                                if (
                                    line_fence_len > fence_len
                                    and not next_is_blank
                                    and not next_is_fence
                                ):
                                    break
                                yield make_block(
                                    lang,
                                    "\n".join(content_lines),
                                    start=start_line,
                                    fence="`" * fence_len,
                                    end=i,
                                )
                                i += 1
                                break
                            # For non-exec langs: require blank line to confirm
                            # closure, unless the next line is a gptme tool
                            # fence (gptme/gptme#6520).
                            elif next_is_blank or next_is_tool_opener:
                                nesting_depth -= 1
                                if nesting_depth == 0:
                                    yield make_block(
                                        lang,
                                        "\n".join(content_lines),
                                        start=start_line,
                                        fence="`" * fence_len,
                                        end=i,
                                    )
                                    i += 1
                                    break
                                else:
                                    content_lines.append(line)
                            else:
                                # No blank line in streaming mode - incomplete block
                                # Don't extract, treat as opening to keep block open
                                nesting_depth += 1
                                content_lines.append(line)
                        else:
                            # Not streaming: blank line, EOF, or other -> closing
                            nesting_depth -= 1
                            if nesting_depth == 0:
                                # This closes our top-level block
                                yield make_block(
                                    lang,
                                    "\n".join(content_lines),
                                    start=start_line,
                                    fence="`" * fence_len,
                                    end=i,
                                )
                                i += 1  # Move past the closing ```
                                break
                            else:
                                # This closes a nested block, add to content
                                content_lines.append(line)
                    else:
                        # Language-tagged fence. Inside a Python triple-quoted
                        # string this is literal source, not a nested markdown
                        # opener — incrementing nesting_depth here would leave
                        # the depth elevated because the matching bare closer
                        # is also treated as literal (see gptme/gptme#3773).
                        if _ipython_in_triple_double or _ipython_in_triple_single:
                            content_lines.append(line)
                            i += 1
                            continue
                        # Line has content after backticks - check if it looks like a valid language tag
                        # to determine if it opens a nested block or is just content
                        potential_lang = line[line_fence_len:].strip()
                        # Valid language tags start with alphanumeric, underscore, slash, or dot
                        # They should NOT start with quotes or other special characters
                        # Examples of valid: python, js, save path/to/file.py, .env
                        # Examples of invalid: ''', "", ===
                        is_valid_lang = _is_valid_lang_tag(potential_lang)
                        if is_valid_lang:
                            # This starts a nested block (has valid language tag)
                            nesting_depth += 1
                        # Either way, add to content (nested blocks appear as content)
                        content_lines.append(line)
                else:
                    content_lines.append(line)

                i += 1
            else:
                # Reached the end without closing the block. An open heredoc
                # consumed every fence after its opener, so this block and all
                # later ones are dropped (accepted, gptme/gptme#5287); record it
                # so the caller can say so instead of losing them silently.
                if heredoc_losses is not None and not streaming and shell.heredocs:
                    heredoc_losses.append(
                        UnterminatedHeredoc(
                            lang=lang,
                            # Reasoning stripped above shifts line numbers, but
                            # the open heredoc runs to the end of the reply, so
                            # count back from the end to stay in reply lines.
                            line=reply_line_count - (len(lines) - start_line) + 1,
                            delimiter=shell.heredocs[0].delimiter,
                        )
                    )

            # If we reached the end without completing the block, don't yield it
            # (this handles the unfinished nested test case)
            if reprocess_current_line:
                continue
            # A joined closer is handled above. At top level, only an immediately
            # preceding standalone triple closer can justify stripping another.
            after_triple_closer = fence_len == 3 and lines[i - 1].rstrip() == "```"
        else:
            i += 1
