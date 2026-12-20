"""Heredoc and shell-quoting scanners for command validation.

Extracted byte-identically from :mod:`gptme.tools.shell_validation` so that
module stays under the file-size ratchet. The names here are re-exported by
``gptme.tools.shell_validation``; callers should keep importing from there.
"""

import re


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


def _region_has_substitution(cmd: str, start: int, end: int) -> bool:
    """True when bash can run a command substitution inside the region."""
    region = cmd[start:end]
    return "$(" in region or "`" in region


def _inert_body_regions(
    cmd: str, start: int, end: int, *, literal: bool
) -> list[tuple[int, int]]:
    """Body spans bash cannot execute commands from.

    A quoted delimiter makes the whole body literal. An unquoted delimiter
    still expands ``$(...)`` and backticks, so those spans stay out of the
    inert set and remain visible to validation, while the rest of the body is
    masked so a leading ``#`` is heredoc data, not a shell comment.
    """
    if literal:
        return [(start, end)]
    spans: list[tuple[int, int]] = []
    cursor = start
    index = start
    while index < end:
        if cmd.startswith("$(", index):
            depth = 0
            close = -1
            probe = index + 2
            while probe < end:
                if cmd[probe] == "(":
                    depth += 1
                elif cmd[probe] == ")":
                    if depth == 0:
                        close = probe
                        break
                    depth -= 1
                probe += 1
            if close == -1:
                break  # unbalanced: leave the rest visible to validation
            if index > cursor:
                spans.append((cursor, index))
            cursor = close + 1
            index = cursor
            continue
        if cmd[index] == "`":
            close = cmd.find("`", index + 1, end)
            if close == -1:
                break
            if index > cursor:
                spans.append((cursor, index))
            cursor = close + 1
            index = cursor
            continue
        index += 1
    if cursor < end:
        spans.append((cursor, end))
    return spans


def _find_quotes(
    cmd: str, skip: list[tuple[int, int]] | None = None
) -> list[tuple[int, int]]:
    """Find all quoted regions in a command string.

    Returns a list of (start, end) tuples for each quoted region. An ANSI-C
    string (``$'...'``) starts at its quote and may contain escaped quotes.

    ``skip`` names regions that are inert to shell quoting, such as heredoc
    bodies: an apostrophe there is data, not a quote that opens a region
    covering (and thereby hiding) later commands.
    """
    quoted_regions = []
    in_single = False
    in_double = False
    ansi_c = False
    start = -1

    i = 0
    while i < len(cmd):
        if skip:
            end = next((e for s, e in skip if s <= i < e), None)
            if end is not None:
                i = end
                continue
        c = cmd[i]

        # A shell comment is not quoting, so an apostrophe in one (``# don't``)
        # is literal and must not open a region over the lines that follow.
        if (
            c == "#"
            and not in_single
            and not in_double
            and _starts_shell_comment(cmd, i)
        ):
            newline = cmd.find("\n", i)
            end = len(cmd) if newline == -1 else newline
            quoted_regions.append((i, end))
            i = end
            continue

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
                # Double quotes do not make command substitution inert: bash
                # still runs ``$(...)`` and backticks inside them. Only treat
                # the region as literal when it contains no substitution.
                if not _region_has_substitution(cmd, start, i + 1):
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
                # An unquoted delimiter still expands substitutions in the
                # body, so those spans stay visible to validation.
                heredoc_regions.extend(
                    _inert_body_regions(
                        cmd, content_start, len(cmd), literal=delimiter_quoted
                    )
                )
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
                # EOF. Register the remainder as body, keeping any ``$(...)``
                # or backtick spans visible to validation.
                heredoc_regions.extend(
                    _inert_body_regions(cmd, content_start, len(cmd), literal=False)
                )
                break
            # ``<<-`` strips the leading tabs of the joined line, not those of
            # each physical line.
            line = "".join(logical)
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                # Include the terminator line but preserve its newline, so a
                # real command on the following line stays independently
                # visible. An unquoted delimiter expands substitutions, so
                # keep those spans visible to validation.
                heredoc_regions.extend(
                    _inert_body_regions(cmd, content_start, nl, literal=False)
                )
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
