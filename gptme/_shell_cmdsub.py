"""Command-substitution state for the shell fence scanner in ``codeblock``."""

import re
from dataclasses import dataclass, field

_SHELL_KEYWORD = re.compile(
    r"(?:case|in|esac|if|then|elif|else|while|until|do|time|function|!|\{|\[\[|\]\])(?=$|[ \t;&|()<>])"
)


def _closes_empty_parens(line: str, i: int) -> bool:
    """True when ``line[i]`` is the ``)`` of ``()`` / ``( )``."""
    j = i - 1
    while j >= 0 and line[j] in " \t":
        j -= 1
    return j >= 0 and line[j] == "("


@dataclass
class Case:
    depth: int
    phase: str = "subject"


@dataclass
class CmdSub:
    """A ``$(...)`` opened while a double quote was active.

    ``depth`` counts parentheses still open in that substitution. ``quote`` is
    restored when the depth returns to 0. ``continues_word`` records, for each
    parenthesis opened inside the substitution, whether closing it continues
    the current word (the ``(`` of a nested ``$(``) or starts a new one (a
    grouping subshell).
    """

    depth: int
    quote: str
    continues_word: list[bool] = field(default_factory=list)
    command_start: bool = True
    conditional_depth: int = 0
    cases: list[Case] = field(default_factory=list)
    # ``function name {`` / ``function name() {``: keep command-start through the name.
    after_function: bool = False

    def scan_case(self, line: str, i: int) -> int:
        """Track reserved words and return the length of any case syntax consumed."""
        char = line[i]
        match = _SHELL_KEYWORD.match(line, i)
        word = match[0] if match else ""
        if self.conditional_depth == self.depth:
            if word == "]]":
                self.conditional_depth = 0
                self.command_start = False
            return 0

        case = self.cases[-1] if self.cases else None
        if case and case.depth == self.depth:
            if case.phase == "subject":
                case.phase = "in"
                return 0
            if case.phase == "in":
                if word == "in":
                    case.phase = "pattern_start"
                return 0
            if case.phase == "pattern_start" and word != "esac":
                # Once the pattern starts, even a literal esac is pattern text.
                case.phase = "pattern"
                if char == "(":
                    return 1
            if case.phase == "pattern":
                if char == ")":
                    case.phase = "body"
                    self.command_start = True
                    return 1
                return 0
            if line.startswith((";;", ";&"), i):
                case.phase = "pattern_start"
                self.command_start = True
                return 3 if line.startswith(";;&", i) else 2
            if word == "esac" and (case.phase == "pattern_start" or self.command_start):
                self.cases.pop()
                self.command_start = False
                return 0

        if self.command_start:
            if word == "case":
                self.cases.append(Case(self.depth))
            elif word == "[[":
                self.conditional_depth = self.depth
            elif word == "function":
                self.after_function = True
        self.command_start = (
            char in ";&|("
            # ``name() {`` / ``name() case``: the body follows the empty ``()``.
            or (char == ")" and _closes_empty_parens(line, i))
            or self.after_function
            or (
                self.command_start
                and word
                in (
                    "if",
                    "then",
                    "elif",
                    "else",
                    "while",
                    "until",
                    "do",
                    "time",
                    "function",
                    "!",
                    "{",
                )
            )
        )
        if word == "{" or char in ";&|(":
            self.after_function = False
        return 0
