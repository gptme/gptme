"""Heredoc and shell-quoting scanners for command validation.

Moved from :mod:`gptme.tools.shell_heredoc` so ``gptme.guards`` can use it
without importing ``gptme.tools``. That module is now an alias of this one; new
code imports from here.
"""

import re
from bisect import bisect_left


def _skip_line_continuations(cmd: str, i: int) -> int:
    """Return the first index at or after ``i`` that is not a continued newline.

    Bash deletes ``\\<newline>`` before it tokenizes a command, so ``$``,
    a continued newline and ``$`` are the two characters of ``$$`` rather than
    a dollar followed by an ANSI-C string.
    """
    n = len(cmd)
    while i + 1 < n and cmd[i] == "\\" and cmd[i + 1] == "\n":
        i += 2
    return i


# Per-character shell quoting context. The scanners below classify every
# character once, so they all agree with ``_find_quotes`` about ANSI-C strings.
_UNQUOTED = 0
_SINGLE = 1  # plain '...' — a backslash is literal
_ANSI_C = 2  # $'...' — a backslash escapes the next character
_DOUBLE = 3
_COMMENT = 4


def _starts_shell_comment(cmd: str, i: int) -> bool:
    """Return True when the ``#`` at ``i`` begins an unquoted shell comment.

    Bash starts a comment only at the beginning of a *word*: after unquoted
    whitespace or a control operator. An escaped space (``echo \\ #$(id)``)
    is part of the word, so the ``#`` is literal and what follows still runs.

    A ``\\<newline>`` continuation is deleted before tokenizing, so the word
    boundary is whatever precedes it: in ``cat <<echo \\`` / ``# ...`` the
    ``#`` follows a space and *does* start a comment, even though the raw
    character before it is a newline.
    """
    j = i - 1
    while j >= 0:
        if cmd[j] == "\n":
            # A newline is deleted before tokenizing only when preceded by an
            # odd run of backslashes. An escaped backslash (``\\\\``) leaves a
            # real newline, so the ``#`` still starts a comment.
            k = j - 1
            backslashes = 0
            while k >= 0 and cmd[k] == "\\":
                backslashes += 1
                k -= 1
            if backslashes % 2 == 1:
                # Only the final backslash-newline pair is deleted before
                # tokenizing. Any remaining backslashes become literal
                # characters in the word, so the ``#`` is mid-word and its
                # substitutions still run: ``echo \\\<newline>#$(id)`` prints
                # ``\#...`` from a real substitution. Step back over just the
                # deleted pair and let the loop classify the character that now
                # precedes the ``#`` (a literal backslash ⇒ not a comment).
                j -= 2
                continue
            return True
        char = cmd[j]
        if not char.isspace() and char not in ";&|":
            # A normal word character: the ``#`` is mid-word and literal.
            return False
        # Whitespace and control operators separate words unless a backslash
        # escapes them, in which case they join the word and the ``#`` is
        # literal (``echo \;#$(id)`` keeps ``#`` inside the word).
        backslashes = 0
        k = j - 1
        while k >= 0 and cmd[k] == "\\":
            backslashes += 1
            k -= 1
        return backslashes % 2 == 0
    return True


def _shell_context(cmd: str) -> list[int]:
    """Classify each character of ``cmd`` by its bash quoting context.

    ANSI-C strings (``$'...'``) are ``_ANSI_C``, where a backslash escapes the
    next character; plain ``'...'`` is ``_SINGLE``, where it is literal.
    Escaped characters inherit the context of their backslash, a
    backslash-newline continuation is ``_UNQUOTED`` whitespace, and a shell
    comment's ``#`` and text are ``_COMMENT``.

    This is the single source of truth for quote state, so the scanners that
    guard the allowlist cannot drift from ``_find_quotes``.
    """
    n = len(cmd)
    ctx = [_UNQUOTED] * n
    in_single = in_double = ansi_c = in_comment = False
    i = 0
    while i < n:
        c = cmd[i]
        if in_comment:
            if c == "\n":
                in_comment = False
            else:
                ctx[i] = _COMMENT
            i += 1
            continue
        if ansi_c:
            quoted = _ANSI_C
        elif in_single:
            quoted = _SINGLE
        elif in_double:
            quoted = _DOUBLE
        else:
            quoted = _UNQUOTED

        # A backslash escapes the next character outside plain single quotes
        # (so it also escapes inside ANSI-C strings and double quotes).
        if c == "\\" and i + 1 < n and (ansi_c or not in_single):
            ctx[i] = quoted
            ctx[i + 1] = quoted
            i += 2
            continue

        if c == "$" and not in_single and not in_double:
            # Bash deletes ``\<newline>`` before tokenizing, so a dollar pair
            # (or ``$'``) can be split across a continued line.
            nxt = _skip_line_continuations(cmd, i + 1)
            following = cmd[nxt : nxt + 1]
            if following == "$":
                # ``$$`` is the shell PID; a quote after it is a plain one.
                for j in range(i, nxt + 1):
                    ctx[j] = _UNQUOTED
                i = nxt + 1
                continue
            if following == "'":
                for j in range(i, nxt + 1):
                    ctx[j] = _ANSI_C
                in_single = ansi_c = True
                i = nxt + 1
                continue

        if c == "'" and not in_double:
            if in_single:
                ctx[i] = _ANSI_C if ansi_c else _SINGLE
                in_single = ansi_c = False
            else:
                ctx[i] = _SINGLE
                in_single = True
            i += 1
            continue

        if c == '"' and not in_single:
            ctx[i] = _DOUBLE
            in_double = not in_double
            i += 1
            continue

        if (
            c == "#"
            and not in_single
            and not in_double
            and _starts_shell_comment(cmd, i)
        ):
            ctx[i] = _COMMENT
            in_comment = True
            i += 1
            continue

        ctx[i] = quoted
        i += 1
    return ctx


def _find_quotes(cmd: str) -> list[tuple[int, int]]:
    """Find all quoted regions in a command string.

    Returns a list of (start, end) tuples for each quoted region. An ANSI-C
    string (``$'...'``) starts at its quote and may contain escaped quotes.
    """
    quoted_regions = []
    in_single = False
    in_double = False
    ansi_c = False
    start = -1

    i = 0
    while i < len(cmd):
        c = cmd[i]

        # Handle escape sequences. Plain single-quoted strings treat
        # backslashes as literal; ``$'...'`` strings do not.
        if c == "\\" and i + 1 < len(cmd) and (ansi_c or not in_single):
            i += 2
            continue

        if c == "$" and not in_single and not in_double:
            # Bash deletes ``\<newline>`` before tokenizing, so a dollar pair
            # (or ``$'``) can be split across a continued line. Look past those
            # continuations when deciding what this dollar starts.
            nxt = _skip_line_continuations(cmd, i + 1)
            following = cmd[nxt : nxt + 1]
            if following == "$":
                # ``$$`` is the shell PID, so a quote after it is a plain one.
                i = nxt + 1
                continue
            if following == "'":
                start = nxt
                in_single = ansi_c = True
                i = nxt + 1
                continue

        # Handle single quotes
        if c == "'" and not in_double:
            if not in_single:
                start = i
                in_single = True
            else:
                quoted_regions.append((start, i + 1))
                in_single = ansi_c = False

        # Handle double quotes
        elif c == '"' and not in_single:
            if not in_double:
                start = i
                in_double = True
            else:
                quoted_regions.append((start, i + 1))
                in_double = False

        i += 1

    return quoted_regions


def _heredoc_delimiter(cmd: str, start: int) -> tuple[str, int, bool] | None:
    """Return bash's delimiter for the heredoc word at ``start``, its end, and
    whether any part of the word was quoted.

    Bash applies quote removal to the delimiter word, and any part of it may be
    quoted: ``<<E\\OF``, ``<<'E'OF``, ``<<E"O"F`` and ``<<E''OF`` all end at an
    ``EOF`` line. The delimiter must match bash's exactly. A different one
    would let the region run past bash's terminator and hide real commands.

    A quoted delimiter (including a backslash-escaped character) makes the
    heredoc body literal: bash does not expand it and does not remove
    backslash-newline pairs, so the terminator is matched per physical line.
    An unquoted delimiter has continuations removed before matching.

    Returns None for a word this does not model exactly (``$'...'``,
    ``$"..."``, backquotes, newlines, unterminated quotes). The caller must
    then stop modelling further openers: this opener's body is scanned as
    ordinary shell text, and a ``<<`` inside that body has to stay visible too.
    Recording such an inner opener as a region would hide lines bash executes.
    """
    out: list[str] = []
    quoted = False
    i = start
    n = len(cmd)
    while i < n:
        c = cmd[i]
        if c.isspace() or c in ";&|<>)\n":
            break
        if c == "`":
            return None
        if c == "$":
            # Bash keeps ``$(x)``, ``${x}`` and ``$[...]`` literal in a heredoc
            # delimiter word, so stopping at the ``(`` would return ``$`` and
            # then match a different terminator than bash. Do not model them.
            return None
        if c == "(":
            # An unquoted ``(`` is a metacharacter that ends the word; the
            # prefix is not the delimiter bash would match.
            return None
        if c == "\\":
            if i + 1 >= n or cmd[i + 1] == "\n":
                return None
            quoted = True
            out.append(cmd[i + 1])
            i += 2
        elif c == "'":
            end = cmd.find("'", i + 1)
            if end == -1 or "\n" in cmd[i + 1 : end]:
                return None
            quoted = True
            out.append(cmd[i + 1 : end])
            i = end + 1
        elif c == '"':
            quoted = True
            i += 1
            while i < n and cmd[i] != '"':
                if cmd[i] in "\n`":
                    return None
                # Inside double quotes a backslash only escapes $ ` " \ and
                # newline; before any other character it stays literal.
                if cmd[i] == "\\" and cmd[i + 1 : i + 2] in ("$", "`", '"', "\\"):
                    i += 1
                out.append(cmd[i])
                i += 1
            if i >= n:
                return None
            i += 1
        else:
            out.append(c)
            i += 1
    if i == start:
        return None
    return "".join(out), i, quoted


def _char_before(cmd: str, pos: int) -> str:
    """Return the character bash sees before ``pos``, or ``""`` at the start.

    Bash removes backslash-newline before reading words, so look past it.
    """
    while cmd[:pos].endswith("\\\n"):
        pos -= 2
    return cmd[pos - 1] if pos else ""


def _scan_nesting(
    cmd: str,
    start: int,
    end: int,
    stack: list[str],
    skip: list[tuple[int, int]],
) -> None:
    """Update ``stack`` with the brackets opened and closed in ``cmd[start:end]``.

    Entries are ``[``, ``$[``, ``${``, ``((`` (arithmetic), ``=(`` (compound
    assignment) and ``(`` (any other paren).
    """
    i = start
    while i < end:
        if _is_in_quoted_region(i, skip):
            i += 1
            continue
        c = cmd[i]
        if c == "\\":
            i += 2
            continue
        if c == "#" and (i == 0 or _starts_shell_comment(cmd, i) or cmd[i - 1] in "()"):
            newline = cmd.find("\n", i)
            i = newline + 1 if newline != -1 else end
            continue
        if cmd.startswith("$[", i):
            # ``$[...]`` is arithmetic, and its ``]`` may be on a later line.
            # Track it explicitly so a bare ``[`` can require a same-line
            # closing bracket without losing this form.
            stack.append("$[")
            i += 2
            continue
        if cmd.startswith("${", i):
            stack.append("${")
            i += 2
            continue
        if cmd.startswith("((", i):
            stack.extend(["((", "(("])
            i += 2
            continue
        if c == "(":
            # ``name=(`` is a compound array assignment, where a ``[`` after
            # ``(`` or a blank is a subscript too (``a=( [1<<X]=2 )``).
            prev = _char_before(cmd, i)
            stack.append("=(" if prev == "=" else "(")
        elif c == "[":
            # ``[`` glued to a word may open an array subscript (``a[1 << X]=2``)
            # or be literal text (``echo a[``). Push it either way; the caller
            # stops modelling heredocs while it is open.
            prev = _char_before(cmd, i)
            # Inside an open ``[`` or ``$[`` every ``[`` counts, or its ``]``
            # would close the outer one early (``$[ [1] <<X ]``).
            if prev.isalnum() or prev in ("_", "]") or "[" in stack or "$[" in stack:
                stack.append(c)
        elif c == ")" and stack and stack[-1] in ("(", "=("):
            stack.pop()
        elif cmd.startswith("))", i) and stack and stack[-1] == "((":
            # Only ``))`` ends arithmetic: a lone ``)`` (a ``case`` pattern
            # in a substitution) must not.
            del stack[-2:]
            i += 2
            continue
        elif c == "]" and stack and stack[-1] in ("[", "$["):
            stack.pop()
        elif c == "}" and stack and stack[-1] == "${":
            stack.pop()
        i += 1


def _position_in_shell_comment(
    cmd: str, pos: int, skip: list[tuple[int, int]] | None = None
) -> bool:
    """Return True when ``pos`` lies inside an unquoted shell comment.

    Comments run to the end of the line, so a backslash there is data: bash
    does not treat the newline as a continuation.

    ``skip`` lists regions already known to be heredoc bodies. Their contents
    are data: an apostrophe there does not open a shell string, so counting it
    would leave a string open and hide a later comment marker. Those regions
    are blanked (preserving newlines) before classification.

    Classification uses the shared ANSI-C-aware ``_shell_context`` state
    machine, so an escaped quote inside ``$'...'`` is not mistaken for a plain
    single quote.
    """
    if pos < 0 or pos >= len(cmd):
        return False
    masked = list(cmd)
    for start, end in skip or []:
        for k in range(max(0, start), min(len(masked), end)):
            if masked[k] != "\n":
                masked[k] = " "
    return _shell_context("".join(masked))[pos] == _COMMENT


def _find_heredoc_regions(cmd: str) -> list[tuple[int, int]]:
    """Find all heredoc regions in a command string.

    Heredoc syntax: << DELIMITER or <<- DELIMITER
    The delimiter can be quoted: << 'EOF' or << "EOF"

    Returns a list of (start, end) tuples for each heredoc content region.
    """
    heredoc_regions: list[tuple[int, int]] = []

    # A delimiter is a shell word, not necessarily an identifier. Support
    # punctuation commonly used to make delimiters distinctive (for example
    # ``END-TAG``), while stopping unquoted words at shell metacharacters.
    #
    # ``<<<`` is a here-string, not a heredoc: it has no body, so the lookarounds
    # keep its operand (and the lines after it) visible to validation.
    heredoc_pattern = re.compile(r"(?<!<)<<(?!<)-?[ \t]*")

    quoted_regions = _find_quotes(cmd)

    # Inside ``$((...))``, ``((...))``, ``$[...]``, ``${...}`` and array
    # subscripts ``<<`` is a shift or literal text, not a redirection. Treating
    # it as an opener would hide the following commands. Skipping a real opener
    # only makes validation stricter.
    nesting: list[str] = []
    scanned = 0

    for match in heredoc_pattern.finditer(cmd):
        # ``<<`` text inside an earlier heredoc body is data. Treating it as an
        # opener would start a region that runs past that body's terminator.
        if _is_in_quoted_region(match.start(), heredoc_regions):
            continue
        # Quoted or escaped ``<<`` text is inert to the shell and must not hide
        # later lines from command validation.
        if _is_in_quoted_region(match.start(), quoted_regions):
            continue
        _scan_nesting(
            cmd, scanned, match.start(), nesting, quoted_regions + heredoc_regions
        )
        scanned = match.start()
        if "[" in nesting or "=(" in nesting:
            # Without bash's assignment-word context these cannot be told
            # apart: ``a[1 <<X]=2`` is a shift, ``echo a[ <<X`` a real
            # heredoc. Stop modelling rather than guess. Every later line then
            # stays visible to validation, so neither a misread shift nor an
            # inner ``<<`` in an unmodelled body can hide executed commands.
            break
        if any(entry != "(" for entry in nesting):
            continue
        backslashes = 0
        pos = match.start() - 1
        while pos >= 0 and cmd[pos] == "\\":
            backslashes += 1
            pos -= 1
        if backslashes % 2:
            continue

        # A comment begins at an unquoted ``#`` at the start of a shell word.
        # Besides whitespace, a shell control operator starts a new word, so
        # ``;#`` and ``|#`` begin comments too. Markers inside a comment are
        # inert and must not hide later executable lines from validation.
        line_start = cmd.rfind("\n", 0, match.start()) + 1
        prefix = cmd[line_start : match.start()]
        prefix_quotes = _find_quotes(prefix)
        if any(
            char == "#"
            and (i == 0 or prefix[i - 1].isspace() or prefix[i - 1] in ";&|")
            and not _is_in_quoted_region(i, prefix_quotes)
            for i, char in enumerate(prefix)
        ):
            continue

        word = _heredoc_delimiter(cmd, match.end())
        if word is None:
            # The opener is real but its delimiter is not modelled, so the
            # lines after it are scanned as ordinary shell text. A ``<<`` in
            # that body is data to bash; accepting it as a new opener would
            # blank the lines up to a later fake terminator, including commands
            # bash actually runs. Stop modelling openers from here on: every
            # remaining line stays visible to validation.
            break
        delimiter, search_start, delimiter_quoted = word
        strip_tabs = cmd.startswith("<<-", match.start())

        # Find where the content starts: after the newline that ends the
        # command line. A backslash-newline is removed by bash before
        # tokenizing, so it does not end the line and the heredoc body starts
        # further down.
        newline_idx = search_start
        while True:
            newline_idx = cmd.find("\n", newline_idx)
            if newline_idx == -1:
                break
            backslashes = 0
            pos = newline_idx - 1
            while pos >= 0 and cmd[pos] == "\\":
                backslashes += 1
                pos -= 1
            if backslashes % 2 == 0:
                break
            # A backslash inside a shell comment is data, not a line
            # continuation: bash ends the command line there. Treating it as a
            # continuation would push the body start past real command lines
            # and hide them as heredoc data.
            if _position_in_shell_comment(cmd, newline_idx - 1, heredoc_regions):
                break
            newline_idx += 1
        if newline_idx == -1:
            continue  # No content

        content_start = newline_idx + 1

        # Find the line with just the delimiter
        pos = content_start
        while True:
            newline_idx = cmd.find("\n", pos)
            if newline_idx == -1:
                # No terminator line: the body runs to EOF. Register it so the
                # shared scanners treat a leading ``#`` as heredoc data (never
                # a comment) and still fail closed on ``$(...)``/backticks in
                # the body. Whether the remaining text is the delimiter itself
                # or a truncated body, the region extends to EOF; the delimiter
                # line, if present, is shell syntax, not a following command.
                heredoc_regions.append((content_start, len(cmd)))
                break

            if delimiter_quoted:
                # A quoted delimiter makes the body literal: bash does not
                # remove backslash-newline pairs, so match the raw line.
                line = cmd[pos:newline_idx]
                if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                    heredoc_regions.append((content_start, newline_idx))
                    break
                pos = newline_idx + 1
                continue

            # An unquoted delimiter has each backslash-newline pair removed
            # before bash compares the line, so a delimiter split across
            # continued physical lines still terminates the heredoc. Build the
            # logical line by joining continuations (a physical line continues
            # when it ends in an odd number of backslashes).
            logical: list[str] = []
            line_pos = pos
            nl = newline_idx
            while True:
                nl = cmd.find("\n", line_pos)
                if nl == -1:
                    break
                physical = cmd[line_pos:nl]
                trailing = 0
                k = len(physical) - 1
                while k >= 0 and physical[k] == "\\":
                    trailing += 1
                    k -= 1
                if trailing % 2:
                    logical.append(physical[:-1])
                    line_pos = nl + 1
                    continue
                logical.append(physical)
                break

            if nl == -1:
                # The continuation chain runs to EOF; bash ends the heredoc at
                # EOF. Register the remainder as body.
                heredoc_regions.append((content_start, len(cmd)))
                break
            # ``<<-`` strips the leading tabs of the joined line, not those of
            # each physical line.
            line = "".join(logical)
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                # Include the terminator line but preserve its newline, so a
                # real command on the following line stays independently
                # visible.
                heredoc_regions.append((content_start, nl))
                break

            pos = nl + 1

    return heredoc_regions


def _has_multiple_heredoc_openers(cmd: str) -> bool:
    """Whether ``cmd`` contains more than one heredoc opener.

    Bash reads several heredocs on one command line in order: the first body
    follows the newline, then the next body starts after the first terminator.
    The allowlist's region finder models every opener's body as starting at the
    same newline, so a later body stays unmasked and can hide command
    substitution behind a leading ``#``. Refuse auto-approval instead of
    modelling that layout: an extra confirmation prompt is cheap, a bypass is
    not.
    """
    quoted_regions = _find_quotes(cmd)
    openers = 0
    for match in re.finditer(r"(?<!<)<<(?!<)", cmd):
        if _is_in_quoted_region(match.start(), quoted_regions):
            continue
        openers += 1
        if openers > 1:
            return True
    return False


def _is_in_quoted_region(pos: int, quoted_regions: list[tuple[int, int]]) -> bool:
    """Check if a position is within any quoted region."""
    return any(start <= pos < end for start, end in quoted_regions)


# Heredoc opener plus optional attached ``-`` (indent) flag plus the delimiter
# word. ``<<<`` (here-string) is excluded via ``(?<!<)...(?!<)`` because an
# unquoted here-string takes a real filename operand that must stay visible:
# for a run ``<<<``, neither ``<<`` start position passes both lookarounds,
# so nothing is blanked and the operand reaches the sensitive-path scan.
_HEREDOC_HEADER = re.compile(
    r"(?<!<)<<(?!<)-?\s*(?:\"[^\"\n]+\"|'[^'\n]+'|[^\s;&|<>]+)"
)


def _blank_heredoc_bodies(cmd: str) -> str:
    """Replace heredoc bodies with blanks, preserving offsets.

    Heredoc content is *data* fed to a command's stdin, not command
    arguments. Leaving it in place would make a body line such as
    ``-exec`` look like a flag to the permitted-flag checker.
    """
    regions = _find_heredoc_regions(cmd)
    if not regions:
        return cmd

    chars = list(cmd)
    for start, end in regions:
        for i in range(start, min(end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _blank_heredoc_headers(cmd: str) -> str:
    """Blank heredoc opener + delimiter words, preserving everything else.

    Heredoc openers (``<<`` / ``<<-`` and the delimiter word) are shell
    syntax, not filesystem arguments. Blanking them keeps a path-like
    delimiter (``cat <<- /etc/shadow``) out of the sensitive-path scan.

    Critically, only the *attached* ``<<-`` form treats the following word as
    a delimiter. In the spaced ``<< -`` form bash treats ``-`` *itself* as the
    delimiter and the next token as a real argument, so ``cat << - /etc/shadow``
    genuinely reads ``/etc/shadow`` and must remain visible to the scan. The
    regex handles this because the optional ``-`` is attached to ``<<`` with no
    intervening whitespace; a spaced ``-`` is matched only as the delimiter word
    and any further token after it is untouched.
    """
    chars = list(cmd)
    quoted_regions = _find_quotes(cmd)
    for match in _HEREDOC_HEADER.finditer(cmd):
        # Keep the same lexical guards as ``_find_heredoc_regions``. Quoted or
        # escaped apparent openers are data, not heredoc syntax. In particular,
        # ``cat \<< /etc/shadow`` leaves one real ``<`` redirection whose path
        # must remain visible to the sensitive-argument scan.
        if _is_in_quoted_region(match.start(), quoted_regions):
            continue
        backslashes = 0
        pos = match.start() - 1
        while pos >= 0 and cmd[pos] == "\\":
            backslashes += 1
            pos -= 1
        if backslashes % 2:
            continue

        for i in range(match.start(), match.end()):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


_ANSI_C_STRING = re.compile(r"\$'(?:\\.|[^'\\])*'", re.DOTALL)
_SINGLE_STRING = re.compile(r"'[^']*'")
_DOUBLE_STRING = re.compile(r'"(?:\\.|[^"\\])*"', re.DOTALL)
_PLAIN_TEXT = re.compile(r"[^\s\\'\"$#<;&|()]+")
_LEXER_CHARS = re.compile(r"['\"\\]")
# ``$((1<<X))`` is a shift, not a heredoc opener.
_ARITHMETIC_CLOSE = re.compile(r"[ \t]*\)\)")


_SUBSTITUTION_START = re.compile(r"\\.|\$\(|`", re.DOTALL)
_BACKTICK_TOKEN = re.compile(r"\\.|`", re.DOTALL)
# A comment is matched so that a ``)`` inside it does not close the substitution.
# The comment arms take the blank before ``#``, so ``\ #`` stays one escaped word.
_PAREN_TOKEN = re.compile(
    r"\\.|'[^']*'|\"(?:\\.|[^\"\\])*\"|\s#[^\n]*|(?<=[;&|()])(?<!\\.)#[^\n]*|[()]",
    re.DOTALL,
)


def _spaces(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def _heredoc_body(text: str, literal: bool) -> str:
    """Blank a heredoc body, except the substitutions bash runs in it.

    An unquoted delimiter leaves ``$(...)`` and backticks live. They are kept as
    written, because their quotes are real ones, and the text around them is not.
    """
    if literal:
        return _spaces(text)
    out: list[str] = []
    done = 0
    while match := _SUBSTITUTION_START.search(text, done):
        start, inner = match.span()
        if text[start] == "\\":
            out.append(_spaces(text[done:inner]))
            done = inner
            continue
        end = _substitution_end(text, inner, text[start] == "`")
        if end is None:
            break  # never closed: bash rejects it
        out += [_spaces(text[done:start]), text[start:end]]
        done = end
    out.append(_spaces(text[done:]))
    return "".join(out)


def _substitution_end(text: str, inner: int, backtick: bool) -> int | None:
    """Offset just past the substitution whose content starts at ``inner``."""
    depth = 1
    for token in (_BACKTICK_TOKEN if backtick else _PAREN_TOKEN).finditer(text, inner):
        depth += {"(": 1, ")": -1, "`": -1}.get(token.group(), 0)
        if depth == 0:
            return token.end()
    return None


def blank_inert_text(cmd: str) -> str:
    """Return ``cmd`` with comments and heredoc bodies blanked.

    ``shlex`` pairs quotes over the whole command, but an apostrophe in a comment
    or a heredoc body is not a quote to bash. Two of them hide everything in
    between. Substitutions that bash runs in a heredoc body are kept.

    Returns ``cmd`` itself when they hold no quote or backslash, since the lexer
    already reads such a command correctly. Newlines are kept.

    This is an approximation: a comment inside a quoted ``"$(...)"`` is left
    alone, and a heredoc whose delimiter or terminator is not recognised keeps
    its body. Scan the result in addition to the command as written, never
    instead of it.
    """
    if not ("#" in cmd or "<<" in cmd) or not _LEXER_CHARS.search(cmd):
        return cmd

    # Start offsets of each distinct line, for finding heredoc terminators.
    lines: dict[str, list[int]] = {}
    # Lines that end an unquoted heredoc only after bash joins a backslash-newline.
    joined: dict[tuple[bool, str], list[int]] = {}
    offset = 0
    split = cmd.split("\n")
    for number, line in enumerate(split):
        lines.setdefault(line, []).append(offset)
        if line.endswith("\\") and split[number + 1 : number + 2] == [""]:
            for strip_tabs, text in (
                (False, line[:-1]),
                (True, line[:-1].lstrip("\t")),
            ):
                joined.setdefault((strip_tabs, text), []).append(offset)
        offset += len(line) + 1
    tabbed: dict[str, list[int]] = {}
    for line, starts in lines.items():
        tabbed.setdefault(line.lstrip("\t"), []).extend(starts)
    for starts in tabbed.values():
        starts.sort()
    # Merged once per delimiter: unquoted heredocs also end at a joined line.
    unquoted = {
        (strip_tabs, word): sorted(
            (tabbed if strip_tabs else lines).get(word, []) + extra
        )
        for (strip_tabs, word), extra in joined.items()
    }

    out: list[str] = []
    pending: list[tuple[str, bool, bool]] = []  # delimiter, literal body, <<-
    changed = False
    word_start = True
    i = 0
    while i < len(cmd):
        char = cmd[i]
        end = i + 1
        if char == "\\":
            end = min(i + 2, len(cmd))
            # A continued newline is deleted, so it does not start or end a word.
            word_start = word_start and cmd[i:end] == "\\\n"
        elif char in "'\"$":
            pattern = {"'": _SINGLE_STRING, '"': _DOUBLE_STRING, "$": _ANSI_C_STRING}[
                char
            ]
            if match := pattern.match(cmd, i):
                end = match.end()
            elif char != "$":
                break  # unterminated quote: the rest is not modelled
            word_start = False
        elif char == "#" and word_start:
            newline = cmd.find("\n", i)
            end = newline if newline != -1 else len(cmd)
            changed = changed or bool(_LEXER_CHARS.search(cmd, i, end))
            out.append(" " * (end - i))
            i = end
            continue
        elif cmd.startswith("<<<", i):
            end = i + 3
            word_start = True
        elif cmd.startswith("<<", i):
            end = i + 2
            strip_tabs = cmd.startswith("-", end)
            end += strip_tabs
            while cmd[end : end + 1] in (" ", "\t"):
                end += 1
            if word := _heredoc_delimiter(cmd, end):
                delimiter, end, literal = word
                if not _ARITHMETIC_CLOSE.match(cmd, end):
                    pending.append((delimiter, literal, strip_tabs))
            word_start = False
        elif char == "\n":
            out.append(char)
            i = end
            for delimiter, literal, strip_tabs in pending:
                starts = (tabbed if strip_tabs else lines).get(delimiter, [])
                if not literal:
                    starts = unquoted.get((strip_tabs, delimiter), starts)
                at = bisect_left(starts, i)
                if at == len(starts):
                    continue  # no terminator: `$((1<<X))`, or a cut-off command
                body = cmd[i : starts[at]]
                changed = changed or bool(_LEXER_CHARS.search(body))
                out.append(_heredoc_body(body, literal))
                terminator_end = cmd.find("\n", starts[at])
                i = terminator_end + 1 if terminator_end != -1 else len(cmd)
                out.append(cmd[starts[at] : i])
            pending.clear()
            word_start = True
            continue
        elif char.isspace() or char in ";&|()<":
            word_start = True
        else:
            match = _PLAIN_TEXT.match(cmd, i)
            end = match.end() if match else end
            word_start = False
        out.append(cmd[i:end])
        i = end
    out.append(cmd[i:])
    return "".join(out) if changed else cmd
