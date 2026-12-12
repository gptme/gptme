"""Shell syntax tracked inside a double-quoted ``$(...)`` by the fence scanner.

Split from :mod:`gptme.codeblock`, whose ``_ShellFenceState`` mixes this in.
"""

import re
from dataclasses import dataclass, field

_ASSIGNMENT_PREFIX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^]]*\])?\+?=\Z")
# Reserved words after which the next word is still in command position.
_KEEPS_COMMAND_POSITION = frozenset(
    {"!", "{", "then", "do", "else", "elif", "if", "while", "until", "time"}
)


@dataclass
class _ShellContext:
    """One frame of shell syntax inside a double-quoted ``$(...)``.

    ``kind`` decides what a ``)`` means there (gptme/gptme#6067):

    - ``list``: a command list (the substitution itself, a subshell, a nested
      ``$(`` or a process substitution). ``)`` closes it.
    - ``case``: a ``case`` command. ``)`` ends a pattern; ``esac`` closes it.
    - ``cond``: ``[[ ... ]]``. Its words are operands, never commands.
    - ``array``: ``name=(...)``. Its words are data.
    - ``paren``: any other parenthesis (extglob, ``f()``). Its words are data.

    Command position is a property of the frame, so reserved words are only
    recognized where the frame says a command starts.
    """

    kind: str
    continues_word: bool = False
    cmd_pos: bool = True
    cmd_words: int = 0
    redirect: bool = False
    after_function: bool = False
    after_for: bool = False
    after_time: bool = False
    after_compound: bool = False
    # ``paren`` opened right after a command name: an empty ``()`` is a
    # function definition, so the body after it starts in command position.
    funcdef: bool = False
    has_words: bool = False
    # ``case`` progress: subject, in, pattern_start, pattern, body.
    case_state: str = ""
    # Pending word: (line number, start index on that line).
    word: tuple[int, int] | None = None
    word_prefix: str = ""

    @property
    def is_command_list(self) -> bool:
        return self.kind == "list" or (
            self.kind == "case" and self.case_state == "body"
        )


@dataclass
class _CmdSub:
    """A ``$(...)`` opened while a double quote was active.

    ``quote`` is restored when its outermost context closes. ``contexts`` is
    the stack of shell syntax open inside the substitution.
    """

    quote: str
    contexts: list[_ShellContext] = field(
        default_factory=lambda: [_ShellContext("list")]
    )


class _CmdSubContexts:
    """Context-stack handling for ``_ShellFenceState`` inside ``"$(...)"``."""

    cmdsubs: list[_CmdSub]
    quote: str
    arithmetic_depth: int
    in_word: bool
    quoting: str
    line_number: int

    def _end_cmdsub_line(self, line: str, end: int) -> None:
        """A newline outside quotes ends the pending word and, in a list, the command."""
        if not self.cmdsubs or self.quote or self.arithmetic_depth:
            return
        self._end_word(line, end)
        context = self.cmdsubs[-1].contexts[-1]
        if context.is_command_list:
            self._start_command(context)

    @staticmethod
    def _start_command(context: _ShellContext) -> None:
        context.cmd_pos = True
        context.cmd_words = 0
        context.redirect = False
        context.after_function = False
        context.after_for = False
        context.after_time = False
        context.after_compound = False

    def _pending_word(self, line: str, end: int) -> str | None:
        word = self.cmdsubs[-1].contexts[-1].word
        if word is None or word[0] != self.line_number:
            return None
        return self.cmdsubs[-1].contexts[-1].word_prefix + line[word[1] : end]

    def _continue_cmdsub_word(self, line: str, end: int) -> None:
        """Remove an unquoted backslash-newline before recognizing a word."""
        if not self.cmdsubs or self.quote or self.arithmetic_depth:
            return
        context = self.cmdsubs[-1].contexts[-1]
        text = self._pending_word(line, end)
        if text is not None:
            context.word_prefix = text
            context.word = (self.line_number + 1, 0)

    def _end_word(self, line: str, end: int) -> None:
        contexts = self.cmdsubs[-1].contexts
        context = contexts[-1]
        if context.word is None:
            return
        text = self._pending_word(line, end)
        context.word = None
        context.word_prefix = ""
        if context.redirect:
            context.redirect = False
            return
        if context.kind == "cond":
            if text == "]]":
                contexts.pop()
                contexts[-1].cmd_pos = False
            return
        if context.kind in ("array", "paren"):
            context.has_words = True
            return
        if context.kind == "case" and context.case_state != "body":
            state = context.case_state
            if state == "subject":
                context.case_state = "in"
            elif state == "in":
                if text == "in":
                    context.case_state = "pattern_start"
            elif state == "pattern_start" and text == "esac":
                contexts.pop()
                contexts[-1].cmd_pos = False
                contexts[-1].after_compound = True
            else:
                context.case_state = "pattern"
            return
        if context.after_function:
            # ``function NAME``: the body starts in command position.
            self._start_command(context)
            return
        if (
            context.after_compound
            and text == "esac"
            and context.kind == "case"
            and self.quoting == "posix"
        ):
            contexts.pop()
            contexts[-1].cmd_pos = False
            contexts[-1].after_compound = True
            return
        context.after_compound = False
        if not context.cmd_pos:
            context.after_for = False
            context.cmd_words += 1
            return
        after_time = context.after_time
        context.after_time = False
        if after_time and text in ("-p", "--"):
            context.after_time = text == "-p"
            return
        if self.quoting != "posix" or text is None:
            context.cmd_pos = False
            context.cmd_words = 1
        elif text == "case":
            context.cmd_pos = False
            contexts.append(_ShellContext("case", case_state="subject"))
        elif text == "[[":
            context.cmd_pos = False
            contexts.append(_ShellContext("cond"))
        elif text == "esac" and context.kind == "case":
            contexts.pop()
            contexts[-1].cmd_pos = False
            contexts[-1].after_compound = True
        elif text == "time":
            context.after_time = True
        elif text == "for":
            context.cmd_pos = False
            context.after_for = True
        elif text == "function":
            context.cmd_pos = False
            context.after_function = True
        elif text in _KEEPS_COMMAND_POSITION or _ASSIGNMENT_PREFIX.match(text):
            pass
        else:
            context.cmd_pos = False
            context.cmd_words = 1

    def _scan_cmdsub_operator(self, line: str, i: int) -> int:
        """Handle whitespace, an operator or a parenthesis inside ``"$(...)"``."""
        char = line[i]
        contexts = self.cmdsubs[-1].contexts
        if char == "(":
            return self._open_paren(line, i)
        if char == ")":
            return self._close_paren(line, i)
        if (
            char in "<>"
            and (text := self._pending_word(line, i)) is not None
            and text.isdigit()
        ):
            # ``2>``: the descriptor belongs to the redirection.
            contexts[-1].word = None
        self._end_word(line, i)
        self.in_word = False
        context = contexts[-1]
        if char in " \t":
            return i + 1
        if char in "<>" or line.startswith("&>", i):
            n = 1
            while i + n < len(line) and line[i + n] in "<>&|" and n < 3:
                n += 1
            if context.kind != "cond":
                context.redirect = True
            return i + n
        if context.kind == "case" and context.case_state != "body":
            if char == "|":
                context.case_state = "pattern"
            return i + 1
        n = 1
        if char == ";" and context.kind == "case":
            for op in (";;&", ";;", ";&"):
                if line.startswith(op, i):
                    context.case_state = "pattern_start"
                    return i + len(op)
        elif char in "&|" and line[i + 1 : i + 2] in (char, "&"):
            n = 2
        if context.is_command_list:
            self._start_command(context)
        return i + n

    def _open_paren(self, line: str, i: int) -> int:
        contexts = self.cmdsubs[-1].contexts
        context = contexts[-1]
        prev = line[i - 1] if i else ""
        text = self._pending_word(line, i)
        pending = context.word is not None
        self.in_word = False
        if context.kind == "case" and context.case_state in (
            "pattern_start",
            "pattern",
        ):
            if context.case_state == "pattern_start" and not pending:
                # Leading ``(`` of a pattern: ``esac`` after it is a pattern.
                context.case_state = "pattern"
            else:
                contexts.append(_ShellContext("paren", continues_word=pending))
            return i + 1
        if pending and prev == "$":
            contexts.append(_ShellContext("list", continues_word=True))
        elif context.redirect and prev in "<>":
            # Process substitution ``<(...)`` is a word, not a target.
            context.redirect = False
            context.word = (self.line_number, i)
            contexts.append(_ShellContext("list", continues_word=True))
        elif not context.is_command_list:
            contexts.append(_ShellContext("paren", continues_word=pending))
        elif (
            pending
            and context.cmd_pos
            and self.quoting == "posix"
            and text is not None
            and _ASSIGNMENT_PREFIX.match(text)
        ):
            contexts.append(_ShellContext("array", continues_word=True))
        elif not pending and context.cmd_pos:
            contexts.append(_ShellContext("list"))
        else:
            funcdef = (
                context.after_function
                or (pending and context.cmd_pos)
                or (not pending and context.cmd_words == 1)
            )
            contexts.append(
                _ShellContext("paren", continues_word=pending, funcdef=funcdef)
            )
        return i + 1

    def _close_paren(self, line: str, i: int) -> int:
        self._end_word(line, i)
        contexts = self.cmdsubs[-1].contexts
        context = contexts[-1]
        while context.kind == "cond" or (
            context.kind == "case" and context.case_state in ("subject", "in")
        ):
            # Malformed shell: let the enclosing frame own this ``)``.
            contexts.pop()
            context = contexts[-1]
        if context.kind == "case" and context.case_state in (
            "pattern_start",
            "pattern",
        ):
            context.case_state = "body"
            self._start_command(context)
            self.in_word = False
            return i + 1
        contexts.pop()
        if not contexts:
            # Back in the double-quoted word that opened this substitution.
            # ``"$(date)"#tag`` is still one word.
            self.quote = self.cmdsubs.pop().quote
            self.in_word = True
            return i + 1
        parent = contexts[-1]
        if context.kind == "paren" and context.funcdef and not context.has_words:
            parent.word = None
            self._start_command(parent)
            self.in_word = False
        else:
            self.in_word = context.continues_word
            if context.kind == "list" and not context.continues_word:
                parent.cmd_pos = False
                parent.after_compound = True
        return i + 1
