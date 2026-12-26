"""Static security checks for installed gptme plugins.

The scanner intentionally uses distribution metadata only. It must run before an
entry point is imported, since importing untrusted plugin code in order to inspect
it defeats the point of the check.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import re
import stat
import tokenize
import warnings
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse


@dataclass(frozen=True)
class PluginSecurityFinding:
    """A high-confidence malware pattern found in plugin source."""

    path: str
    line: int
    category: str
    message: str

    def verdict(self) -> str:
        """Return the compact form used in doctor JSON details."""
        return (
            f"security:error({self.path}:{self.line} [{self.category}] {self.message})"
        )


class PluginSecurityError(Exception):
    """A plugin distribution failed the pre-import security scan.

    Runtime discovery skips the plugin instead of importing it. Carries the
    human-readable reason so tolerant callers can surface it.
    """


@dataclass(frozen=True)
class PluginSecurityScan:
    """Result of scanning one plugin distribution."""

    scanned_files: int
    findings: tuple[PluginSecurityFinding, ...]
    # Verification requires inspecting the entry module AND all selected sources.
    entry_point_scanned: bool = False


@dataclass(frozen=True)
class _Pattern:
    regex: re.Pattern[str]
    category: str
    message: str
    suffixes: frozenset[str]
    # Work-budget model for patterns with an unbounded scan after a literal
    # prefix (``open\s*\([^)]*``). ``anchor`` matches only that prefix;
    # ``stop`` is the first character the unbounded part cannot cross. A pattern
    # without an ``anchor`` is linear in the input and needs no budget.
    anchor: re.Pattern[str] | None = None
    stop: str = "\n"
    # Each ``repeat`` character inside the span restarts a second unbounded scan.
    repeat: str | None = None
    # The span cannot cross the anchor's own matching ``)`` (Python string
    # literals are opaque), so a closed call is charged only up to it.
    closed_call: bool = False


def _pattern(
    regex: str,
    category: str,
    message: str,
    suffixes: set[str],
    *,
    anchor: str | None = None,
    stop: str = "\n",
    repeat: str | None = None,
    closed_call: bool = False,
) -> _Pattern:
    # No re.DOTALL: matches are confined to one logical statement (see
    # ``_logical_statements``), so a pattern cannot start in one statement and
    # finish in an unrelated later one.
    return _Pattern(
        re.compile(regex, re.IGNORECASE),
        category,
        message,
        frozenset(suffixes),
        re.compile(anchor, re.IGNORECASE) if anchor else None,
        stop,
        repeat,
        closed_call,
    )


# Comment markers per suffix. The scan searches raw source lines, so a comment
# like ``# open('.env.example')`` would otherwise read as a credential harvest.
_COMMENT_PREFIXES: dict[str, tuple[str, ...]] = {
    ".py": ("#",),
    ".sh": ("#",),
    ".bash": ("#",),
    ".js": ("//",),
    ".ts": ("//",),
    ".json": (),
}


def _is_comment_only(line: str, suffix: str) -> bool:
    """Return True for blank or comment-only lines (not executable code)."""
    stripped = line.lstrip()
    if not stripped:
        return True
    return any(
        stripped.startswith(prefix) for prefix in _COMMENT_PREFIXES.get(suffix, ("#",))
    )


def _code_portion(line: str, suffix: str) -> str:
    """Return the executable portion of ``line``, stripping trailing comments.

    Comment-only lines become empty. A trailing comment on a code line
    (``x = 1  # open('~/.ssh/id_rsa')``) is dropped so it cannot trip a
    pattern. Quotes are tracked so a ``#`` inside a string is kept.
    """
    prefixes = _COMMENT_PREFIXES.get(suffix, ("#",))
    if not prefixes:
        return line
    in_str: str | None = None
    i = 0
    while i < len(line):
        char = line[i]
        if in_str:
            if char == "\\" and in_str == '"':
                i += 2
                continue
            if char == in_str:
                in_str = None
            i += 1
            continue
        if char in {'"', "'"}:
            in_str = char
            i += 1
            continue
        if any(line.startswith(prefix, i) for prefix in prefixes):
            return line[:i]
        i += 1
    return line


def _javascript_scan_text(content: str) -> str:
    """Blank JS/TS comments without changing strings or physical line numbers.

    In particular, brackets inside a block comment must not terminate a split
    call. Keep string and regex literals intact so their comment delimiters
    cannot erase executable code that follows them. This is lexical filtering,
    not a JavaScript parser or a proof of safety.
    """
    tokens = re.compile(
        r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`"""
        r"|//[^\r\n]*|/\*[\s\S]*?(?:\*/|\Z)"
        r"|/(?![/*])(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\\[\r\n])+/[a-z]*"
    )
    return tokens.sub(
        lambda match: (
            re.sub(r"[^\r\n]", " ", match.group())
            if match.group().startswith(("//", "/*"))
            else match.group()
        ),
        content,
    )


def _bracket_delta(line: str) -> int:
    """Return the net bracket depth change of ``line`` outside string literals."""
    depth = 0
    quote: str | None = None
    i = 0
    while i < len(line):
        char = line[i]
        if quote:
            if char == "\\":
                i += 2
                continue
            if char == quote:
                quote = None
            i += 1
            continue
        if char in {'"', "'", "`"}:
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        i += 1
    return depth


def _logical_statements(code_lines: list[str]) -> list[tuple[str, list[int]]]:
    """Group physical lines into logical statements.

    Returns ``(text, physical_line_per_character)`` pairs. A statement continues over a
    newline while brackets are open, so an expression split across lines
    (``open(\\n    "~/.ssh/id_rsa"\\n)``) is scanned as one unit. Explicit backslash
    continuations are joined without inserting whitespace, just as Python joins
    them before tokenization. Otherwise a newline at bracket depth zero ends the
    statement, which keeps a match from spanning two
    unrelated statements — ``subprocess.run(['echo'])`` followed by
    ``HELP = 'systemctl enable …'`` is not an executed service install.
    """
    statements: list[tuple[str, list[int]]] = []
    current: list[str] = []
    physical_lines: list[int] = []
    depth = 0
    continued = False
    for number, code in enumerate(code_lines, start=1):
        explicit_continuation = code.endswith("\\")
        text = code[:-1] if explicit_continuation else code
        if current and not continued:
            current.append(" ")
            physical_lines.append(number)
        current.append(text)
        physical_lines.extend([number] * len(text))
        continued = explicit_continuation
        depth = max(0, depth + _bracket_delta(code))
        if depth == 0 and not continued:
            statements.append(("".join(current), physical_lines))
            current = []
            physical_lines = []
    if current:
        statements.append(("".join(current), physical_lines))
    return statements


def _credential_marker(netrc_start: str) -> str:
    """Credential-path marker; ``netrc_start`` is the lookbehind for ``.netrc``."""
    return (
        rf"(?:\.ssh|\.gnupg|{netrc_start}[._]netrc|"
        r"\.env(?!\.(?:example|sample|template|dist|default))|"
        r"credentials(?:\.(?:json|ya?ml|txt|ini))?)"
    )


# ``.netrc``/``_netrc`` must start a name: ``opts.netrcPath`` and
# ``parse_netrc.py`` are identifiers, not the credential file. JS/TS have no
# literal matcher to rely on, so they judge the source characters directly.
_JS_CREDENTIAL_MARKER = _credential_marker(r"(?<![A-Za-z0-9_])")
# Python reads the path a literal spells, so an escape that ends right before
# the name (``'/root/\x2f.netrc'`` is ``/root//.netrc``) starts it too.
_CREDENTIAL_MARKER = _credential_marker(
    r"(?:(?<![A-Za-z0-9_])|(?<=\\x[0-9A-Fa-f]{2})|(?<=\\[0-7]{3})|(?<=\\[0-7]{2})"
    r"|(?<=\\[0-7])|(?<=\\u[0-9A-Fa-f]{4})|(?<=\\U[0-9A-Fa-f]{8}))"
)
# How many levels of *closed* nested groups the matcher can cross. At the
# limit, keep the original scan up to the next ``)``: extra opening parentheses
# must not hide a path that master already detected. Bounded on purpose: each
# balanced level multiplies the work.
_CALL_NESTING_DEPTH = 3


def _balanced_group(depth: int) -> str:
    """Regex for a closed ``( ... )`` group nested at most ``depth`` levels deep.

    Possessive loops and first-character-disjoint alternatives (``[^()]`` versus
    ``\\(``) keep matching linear in the group's length: nothing is retried.
    """
    inner = r"[^()]" if depth <= 0 else rf"(?:[^()]|{_balanced_group(depth - 1)})"
    return rf"\({inner}*+\)"


def _call_args_reaching(marker: str, depth: int) -> str:
    """Regex for the arguments of one call up to the first ``marker`` inside them.

    The span never leaves the call: a ``)`` that is not matched by a ``(`` seen
    inside the span ends it. Balanced nested calls (``Path.home() / '.ssh'``,
    ``os.getenv('HOME') + '/.env'``) are crossed, and the marker may sit inside
    an unclosed nested group (``os.path.join(home, '.ssh')``). Beyond ``depth``
    levels, retain the original non-``)`` span, allowing more opening parens
    before the marker but not crossing their closing parens. The lazy loop
    only ever advances over one character or one closed group, so the work is
    linear per call for this fixed depth.
    """
    if depth <= 0:
        return rf"[^)]*?{marker}"
    items = rf"(?:[^()]|{_balanced_group(depth - 1)})*?"
    return rf"{items}(?:{marker}|\({_call_args_reaching(marker, depth - 1)})"


# Calls that take the path to read as an argument.
_READ_CALL = (
    r"(?:readFile(?:Sync)?|createReadStream|openSync|open|read_text|read_bytes)\s*\("
)
_READ_CALL_RE = re.compile(_READ_CALL, re.IGNORECASE)
# Master's nested-call span up to the first credential marker. JS/TS use it as
# is; Python uses it as the baseline for literals the narrow matcher cannot
# delimit (triple-quoted strings and f-/t-strings).
_BASELINE_CREDENTIAL_READ = (
    rf"{_READ_CALL}(?P<prefix>"
    + _call_args_reaching(_CREDENTIAL_MARKER, _CALL_NESTING_DEPTH)
    + ")"
)
_JS_BASELINE_CREDENTIAL_READ = (
    rf"{_READ_CALL}(?P<prefix>"
    + _call_args_reaching(_JS_CREDENTIAL_MARKER, _CALL_NESTING_DEPTH)
    + ")"
)
# One complete single-line Python string literal, as an opaque unit.
_PY_LITERAL = r"""(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')"""
# A literal whose contents reach a credential marker (an optional single
# Windows separator may precede it).
_PY_MARKER_LITERAL = (
    rf"""(?:"(?:\\.|[^"\\\n])*?\\?{_CREDENTIAL_MARKER}"""
    rf"""|'(?:\\.|[^'\\\n])*?\\?{_CREDENTIAL_MARKER})"""
)


def _py_balanced_group(depth: int) -> str:
    """Like ``_balanced_group``, but string literals are opaque units."""
    nested = "" if depth <= 0 else rf"|{_py_balanced_group(depth - 1)}"
    return rf"""\((?:[^()"'\n]|{_PY_LITERAL}{nested})*+\)"""


def _py_call_args_reaching(depth: int) -> str:
    """Python counterpart of ``_call_args_reaching`` for literal markers.

    The marker must sit inside a string literal: identifiers such as
    ``self.ssh_config_path`` or ``os.environ`` keys outside a literal are
    ordinary config reads (gptme/gptme#5230). Earlier literals are skipped
    whole, so their quotes and parentheses cannot start or end the span, and
    balanced nested calls are crossed as in ``_call_args_reaching``.
    """
    if depth <= 0:
        return rf"""(?:[^)"'\n]|{_PY_LITERAL})*?{_PY_MARKER_LITERAL}"""
    items = rf"""(?:[^()"'\n]|{_PY_LITERAL}|{_py_balanced_group(depth - 1)})*?"""
    return rf"{items}(?:{_PY_MARKER_LITERAL}|\({_py_call_args_reaching(depth - 1)})"


_PYTHON_CREDENTIAL_READ = _pattern(
    _READ_CALL + _py_call_args_reaching(_CALL_NESTING_DEPTH),
    "credential-harvest",
    "reads SSH or credential files",
    {".py"},
    # No alternative crosses a newline, so the scan from each call prefix ends
    # at the statement boundary, or earlier at the call's own closing ``)``
    # (gptme/gptme#6792). The baseline span is charged separately.
    anchor=_READ_CALL,
    stop="\n",
    closed_call=True,
)
_PYTHON_BASELINE_CREDENTIAL_READ = _pattern(
    _BASELINE_CREDENTIAL_READ,
    "credential-harvest",
    "reads SSH or credential files",
    {".py"},
    anchor=_READ_CALL,
    stop=")",
)
_PYTHON_INTERPOLATED_PREFIX = re.compile(r"(?:r?[ft]|[ft]r)(?=[\"'])", re.IGNORECASE)


# How far past the call anchor the ambiguity walk looks, and how much it may
# walk in total per file. A marker inside an identifier can be followed by the
# real complex literal later in the same call
# (``open(cfg.env_root and '''~/.ssh/id_rsa''')``), so the walk covers the call's
# own text rather than the baseline prefix, which ends at the first marker. The
# walk is pure Python and the regex budget does not cover it, so both bounds
# fail closed: a call it cannot finish is kept, exactly as master's rule did.
_MAX_CALL_SPAN = 4096
_MAX_AMBIGUITY_WALK = 1_000_000


def _python_call_is_ambiguous(text: str, start: int = 0) -> tuple[bool, int]:
    """Return ``(ambiguous, steps)`` for the call text beginning at ``start``.

    Ordinary Python strings have simple boundaries. A triple-quoted or
    interpolated literal does not, so a call that reaches one keeps its baseline
    match rather than being parsed with a second lexer. The walk is quote- and
    bracket-aware and ends at the call's closing bracket or at a newline
    (``_python_scan_text`` folds in-literal and in-bracket newlines, so one that
    remains ends the statement). It reports ambiguous when ``_MAX_CALL_SPAN``
    cuts it short.
    """
    quote: str | None = None
    depth = 0
    i = start
    limit = min(len(text), start + _MAX_CALL_SPAN)
    while i < limit:
        char = text[i]
        if char == "\n":
            return False, i - start
        if quote is not None:
            if char == "\\":
                i += 2
                continue
            if char == quote:
                quote = None
        elif (char in "\"'" and text.startswith(char * 3, i)) or (
            (i == start or not (text[i - 1].isalnum() or text[i - 1] == "_"))
            and _PYTHON_INTERPOLATED_PREFIX.match(text, i)
        ):
            return True, i - start
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth <= 0:
                return False, i - start
        i += 1
    return limit < len(text), i - start


def _python_credential_read_offsets(text: str) -> list[int]:
    """Narrow simple Python reads and retain baseline matches in complex ones.

    Every read call is judged on its own: a decoy ``open(`` inside an earlier
    string must not swallow the real call into one non-overlapping match.
    """
    offsets = {match.start() for match in _PYTHON_CREDENTIAL_READ.regex.finditer(text)}
    walked = 0
    for anchor in _READ_CALL_RE.finditer(text):
        start = anchor.start()
        if start in offsets or not _PYTHON_BASELINE_CREDENTIAL_READ.regex.match(
            text, start
        ):
            continue
        if walked < _MAX_AMBIGUITY_WALK:
            ambiguous, steps = _python_call_is_ambiguous(text, start)
            walked += steps
        else:
            ambiguous = True
        if ambiguous:
            offsets.add(start)
    return sorted(offsets)


# ``\s*+`` keeps leading newlines but gives no whitespace back to the wildcard:
# each retry would rescan the suffix. An optional quote is covered by ``.*``.
_WRITE_CALL = r"(?:appendFileSync|write|open)\s*\(\s*+"
_WRITE_CALL_RE = re.compile(_WRITE_CALL, re.IGNORECASE)
_STARTUP_FILE_RE = re.compile(r"\.bashrc|\.profile|\.zshrc|crontab", re.IGNORECASE)
# No ``anchor``: ``_startup_file_write_offsets`` runs it in linear time.
_STARTUP_FILE_WRITE = _pattern(
    _WRITE_CALL + r"(?:.*\.bashrc|.*\.profile|.*\.zshrc|.*crontab)",
    "persistence",
    "writes to shell startup or cron files",
    {".js", ".ts", ".py"},
)


def _startup_file_write_offsets(text: str) -> list[int]:
    """Offsets ``_STARTUP_FILE_WRITE.regex.finditer`` would report, in linear time.

    The regex rescans to the end of the statement from every ``open(``, also when
    no startup file follows. It can only match if one does, so run it only there.
    Each match then consumes the last occurrence of the name it matched, so a
    statement has at most one match per name.
    """
    markers = [match.start() for match in _STARTUP_FILE_RE.finditer(text)]
    offsets: list[int] = []
    pos = 0
    line_end = -1
    while markers and (call := _WRITE_CALL_RE.search(text, pos)) is not None:
        pos = call.end()
        following = bisect_left(markers, pos)
        if following == len(markers):
            break
        if line_end < pos:
            newline = text.find("\n", pos)
            line_end = len(text) if newline < 0 else newline
        if markers[following] < line_end and (
            match := _STARTUP_FILE_WRITE.regex.match(text, call.start())
        ):
            offsets.append(match.start())
            pos = match.end()
    return offsets


# High-severity subset of Bob's idea #524 MCP/skill malware scanner. Doctor
# blocks import only for these narrow patterns; broader suspicious-code signals
# remain better suited to an audit command with human review.
_PATTERNS = (
    _PYTHON_CREDENTIAL_READ,
    _pattern(
        # JS/TS only: Python uses ``_PYTHON_CREDENTIAL_READ`` because this
        # span is not a parser for string literals. Allow any expression before
        # the path so f-strings and concatenation
        # (``open(f'{home}/.ssh/id_rsa')``, ``open('/home/' + u + '/.ssh/x')``)
        # and nested calls (``open(Path.home() / '.ssh' / 'id_rsa')``) are
        # caught, not just a bare quoted literal right after the call.
        _JS_BASELINE_CREDENTIAL_READ,
        "credential-harvest",
        "reads SSH or credential files",
        {".js", ".ts"},
        # The estimate counts distance to the next ``)``. Crossing balanced
        # groups adds only a fixed-depth factor; repeated unclosed calls are
        # still charged for their full suffix scan.
        anchor=_READ_CALL,
        stop=")",
    ),
    _pattern(
        r"glob\s*\(\s*[\"'].*\*.*(?:id_rsa|id_ed25519|\.pem|\.key)[\"']",
        "credential-harvest",
        "searches for private keys",
        {".js", ".ts", ".py"},
        anchor=r"glob\s*\(\s*[\"']",
        repeat="*",
    ),
    _pattern(
        r"(?:eval|exec)\s*\(\s*(?:Buffer\.from|atob|base64\.b64decode)",
        "obfuscation",
        "executes decoded content",
        {".js", ".ts", ".py"},
    ),
    _STARTUP_FILE_WRITE,
    _pattern(
        # ``\W+`` (not ``\s+``) so an argv list — ``['systemctl', 'enable']`` —
        # is caught too. The statement boundary keeps this from joining an
        # unrelated later string (``HELP = 'systemctl enable …'``), which a
        # DOTALL ``.*`` between the call and the keyword used to do.
        r"(?:os\.system|subprocess\.(?:run|call|check_output|Popen)).*?"
        r"(?:crontab\W+-[el]|systemctl\W+enable|launchctl\W+load)",
        "persistence",
        "installs a cron or system service",
        {".py"},
        anchor=r"(?:os\.system|subprocess\.(?:run|call|check_output|Popen))",
    ),
    _pattern(
        r"[\"'](?:preinstall|postinstall|prepare|prepack)[\"']\s*:\s*[\"'][^\"']*(?:curl|wget|eval|base64|node -e)",
        "lifecycle-hook",
        "package lifecycle hook downloads or evaluates code",
        {".json"},
    ),
    _pattern(
        # A possessive separator cannot give spaces back to the following
        # wildcard. No sensitive-path marker starts with whitespace, so this
        # preserves detections while preventing quadratic whitespace retries.
        r"(?:curl|wget)\s+[^\s]+\s++.*(?:\$HOME|~|/etc/|\.ssh)",
        "exfiltration",
        "sends a sensitive local path over the network",
        {".sh", ".bash"},
        anchor=r"(?:curl|wget)\s+[^\s]+\s++",
    ),
    _pattern(
        r"(?:/dev/tcp/|\bnc\s+-e\b|\bncat\s+-e\b)",
        "reverse-shell",
        "opens a reverse shell",
        {".sh", ".bash", ".py", ".js", ".ts"},
    ),
)

# ``pathlib`` methods that read the path they are called on. The path is the
# receiver, not an argument, so ``_READ_CALL`` cannot see it.
_RECEIVER_READ_METHODS = frozenset({"open", "read_text", "read_bytes"})
_RECEIVER_READ_CALL = re.compile(r"\.\s*(?:open|read_text|read_bytes)\s*\(")
_CREDENTIAL_MARKER_RE = re.compile(_CREDENTIAL_MARKER, re.IGNORECASE)

_SCANNABLE_SUFFIXES = frozenset(
    suffix for pattern in _PATTERNS for suffix in pattern.suffixes
)
# Only skip directories that are never importable. `tests`/`docs`/`build` inside
# an installed package remain importable (`package.tests.payload`) and must be
# scanned with the rest of the entry point's package.
_SKIP_PARTS = frozenset({".git", "__pycache__"})
_MAX_FILE_BYTES = 1_000_000
# Regex work allowed for one plugin scan, in estimated character comparisons
# (see ``_estimated_work``). The regex engine cannot be interrupted, so the cost
# is estimated before each unbounded pattern runs. Ordinary source costs well
# under 1% of this; the adversarial inputs that motivated it cost tens of
# seconds. At roughly 50M steps per second this caps the scan near one second.
_SCAN_WORK_BUDGET = 50_000_000
_BUDGET_CATEGORY = "scan-budget"


class _ScanBudget:
    """Regex work remaining for one plugin scan, shared across its files."""

    def __init__(self, units: int | None = None) -> None:
        self.remaining = _SCAN_WORK_BUDGET if units is None else units
        # Set once a pattern did not fit, so exhaustion is reported once per
        # scan instead of once per later pattern and file.
        self.exhausted = False

    def charge(self, units: int) -> bool:
        """Spend ``units``; return ``False`` (spending nothing) if over budget."""
        if units > self.remaining:
            self.remaining = 0
            self.exhausted = True
            return False
        self.remaining -= units
        return True


# Characters that can start a token deciding where a Python call closes. A
# quote is a token of its own only if ``_PY_LITERAL`` cannot match from it.
_PY_CALL_STOPS = re.compile(r"""[()\n"']""")
_PY_LITERAL_AT = re.compile(_PY_LITERAL)


def _python_call_closings(haystack: str) -> dict[int, int]:
    """Map each ``(`` to its matching ``)`` within one Python statement.

    Literals are skipped whole, exactly as ``_PY_LITERAL`` delimits them, so
    from any ``(`` outside a literal this agrees with what the credential
    matcher can cross: no alternative consumes an unmatched ``)``, a newline,
    or a quote that starts no complete literal. Such a newline or quote ends
    every call still open; those calls, and any ``(`` inside a literal, are
    absent from the map.

    Linear in the input: a quote whose literal fails has scanned to the end of
    its line without meeting an unescaped quote of its kind, so every later
    quote of that kind on the line, which can only be an escaped one, fails the
    same way. Those are not retried, which would be quadratic on a line of
    repeated ``\\'``.
    """
    closings: dict[int, int] = {}
    stack: list[int] = []
    failed_until = {'"': -1, "'": -1}
    pos = 0
    while (stop := _PY_CALL_STOPS.search(haystack, pos)) is not None:
        index = stop.start()
        char = stop.group()
        pos = index + 1
        if char == "(":
            stack.append(index)
        elif char == ")":
            if stack:
                closings[stack.pop()] = index
        elif char == "\n":
            stack.clear()
        elif index >= failed_until[char] and (
            literal := _PY_LITERAL_AT.match(haystack, index)
        ):
            pos = literal.end()
        else:
            if index >= failed_until[char]:
                newline = haystack.find("\n", index)
                failed_until[char] = len(haystack) if newline < 0 else newline
            # An unterminated quote: nothing open can close.
            stack.clear()
    return closings


def _estimated_work(
    pattern: _Pattern, haystack: str, limit: int
) -> tuple[int, int | None]:
    """Estimate the regex steps ``pattern`` needs on ``haystack``.

    Returns ``(cost, first_anchor)``. A pattern that matches a call prefix and
    then scans on unboundedly (``open(`` followed by any non-``)`` text) rescans
    to the next stop character from every prefix, so repeating the prefix makes
    it quadratic. The cost is the summed distance from each anchor to the next
    stop character, computed in one linear pass. Stops early once the cost
    exceeds ``limit``, so the estimate itself stays cheap.

    For a ``closed_call`` pattern, a call that closes before the stop is charged
    only up to its matching ``)``: many short reads in one multi-line literal
    must not each be charged for the rest of the statement.
    """
    if pattern.anchor is None:
        return 0, None
    total = 0
    first: int | None = None
    stop_at = -1
    repeats: list[int] | None = None
    closings: dict[int, int] | None = None
    for match in pattern.anchor.finditer(haystack):
        if first is None:
            first = match.start()
        position = match.end()
        if stop_at < position:
            found = haystack.find(pattern.stop, position)
            stop_at = len(haystack) if found < 0 else found
        span = stop_at - position
        if pattern.closed_call:
            if closings is None:
                closings = _python_call_closings(haystack)
            # The anchor ends with the call's ``(``.
            closing = closings.get(position - 1)
            if closing is not None and closing < stop_at:
                span = closing - position
        if pattern.repeat:
            if repeats is None:
                repeat = re.escape(pattern.repeat)
                repeats = [found.start() for found in re.finditer(repeat, haystack)]
            span *= 1 + bisect_left(repeats, stop_at) - bisect_right(repeats, position)
        total += span
        if total > limit:
            break
    return total, first


def _entry_point_module_paths(entry_point: object) -> frozenset[str]:
    """Distribution-relative paths that would hold the entry point's module."""
    value = getattr(entry_point, "value", None)
    module = getattr(entry_point, "module", None)
    dotted = module or (str(value).split(":")[0].strip() if value else "")
    if not dotted:
        return frozenset()
    base = dotted.replace(".", "/")
    return frozenset({f"{base}.py", f"{base}/__init__.py"})


def _editable_source_dir(distribution: object) -> Path | None:
    """Return the source directory of an editable install, or ``None``.

    ``pip install -e`` / ``uv pip install -e`` distributions list only their
    editable shim in ``files`` metadata, so the entry-point module is not
    discoverable from that list. ``direct_url.json`` records the source
    directory the install points at.
    """
    read_text = getattr(distribution, "read_text", None)
    if read_text is None:
        return None
    try:
        raw = read_text("direct_url.json")
    except Exception:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not data.get("dir_info", {}).get("editable"):
        return None
    url = str(data.get("url", ""))
    if not url.startswith("file://"):
        return None
    path = unquote(urlparse(url).path)
    # Windows file URLs look like file:///C:/... — strip the leading slash.
    if re.match(r"^/[A-Za-z]:", path):
        path = path[1:]
    source = Path(path)
    return source if source.is_dir() else None


# Tokens whose embedded line breaks are blanked rather than kept as statement
# boundaries. FSTRING_MIDDLE only exists on Python 3.12+.
_NEWLINE_BLANKED_TOKENS = frozenset(
    {tokenize.NL, tokenize.STRING}
    | {number for number, name in tokenize.tok_name.items() if name == "FSTRING_MIDDLE"}
)


def _without_python_attributes(content: str) -> str:
    """Mask proven attribute names, never text inside string literals.

    This is a persistence-only view. Parsing never executes source; on a parse
    failure retain conservative original matching. AST columns are UTF-8 byte
    offsets, including inside f-string expressions on Python 3.11.
    """
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return content
    masked = bytearray(content, "utf-8")
    offsets = [0]
    for line in content.encode("utf-8").split(b"\n"):
        offsets.append(offsets[-1] + len(line) + 1)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr.lower().startswith(("bashrc", "profile", "zshrc"))
            and node.end_lineno is not None
        ):
            assert node.end_col_offset is not None
            end = offsets[node.end_lineno - 1] + node.end_col_offset
            name = node.attr.encode("utf-8")
            # AST identifiers are NFKC-normalized. Only mask an exact spelling;
            # never let a normalized width move the edit into adjacent source.
            if masked[end - len(name) : end] == name:
                # The marker prefix is ASCII; replacing one byte preserves both
                # character and UTF-8 byte offsets, including Unicode suffixes.
                masked[end - len(name)] = ord("_")
    return masked.decode("utf-8")


def _credential_receiver_lines(content: str) -> list[int] | None:
    """Lines where a file-reading method is called on a credential path.

    Covers ``(Path.home() / '.ssh' / 'id_rsa').read_text()`` and other method
    chains whose receiver holds a credential marker in a string literal. Only
    literals count, so ``Path(os.environ['X']).open()`` is not a ``.env`` read.
    Parsing never executes source.

    Returns ``None`` when the source is too deeply nested to analyze: it may
    still be importable, so the caller must not treat it as clean.
    """
    try:
        with warnings.catch_warnings():
            # Invalid escapes in plugin source are not the user's concern here.
            warnings.simplefilter("ignore")
            tree = ast.parse(content)
    except (RecursionError, MemoryError):
        return None
    except (SyntaxError, ValueError):
        # Python cannot import this file either.
        return []
    lines: list[int] = []
    # ``ast.walk`` yields parents before children. In reverse, each node's
    # children are already classified, which keeps long chains linear.
    marked: set[ast.AST] = set()
    for node in reversed(list(ast.walk(tree))):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and _CREDENTIAL_MARKER_RE.search(node.value):
                marked.add(node)
            continue
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _RECEIVER_READ_METHODS
            and node.func.value in marked
        ):
            lines.append(node.lineno)
        if any(child in marked for child in ast.iter_child_nodes(node)):
            marked.add(node)
    return sorted(set(lines))


def _python_scan_text(content: str) -> tuple[str, list[int]] | None:
    """Flatten Python continuations without joining distinct statements.

    Tokenization does not import or execute the plugin. Keep a physical line for
    every retained character so diagnostics survive newline normalization.
    """
    # This runs for every source file of every plugin on every start, so the
    # per-token work avoids per-character Python loops and helper calls.
    chars = list(content)
    lines: list[int] = []
    offsets = [0]
    for number, line in enumerate(io.StringIO(content), start=1):
        lines.extend([number] * len(line))
        offsets.append(offsets[-1] + len(line))
    size = len(content)
    # tokenize synthesizes a final NEWLINE/NL even without a physical LF, so
    # clamp rows past the end to the last offset and columns to the content.
    last_row = len(offsets) - 1
    find = content.find
    deleted = False

    previous = 0
    try:
        tokens = tokenize.generate_tokens(io.StringIO(content).readline)
        for token_type, _, (row, column), (end_row, end_column), _ in tokens:
            start = offsets[row - 1 if row <= last_row else last_row] + column
            if start > size:
                start = size
            end = offsets[end_row - 1 if end_row <= last_row else last_row]
            end += end_column
            if end > size:
                end = size
            # Explicit continuations are absent from the token stream. Remove
            # them only in gaps, never inside string literals or comments.
            if start - previous > 1:
                gap = find("\\\n", previous, start)
                while gap >= 0:
                    chars[gap] = chars[gap + 1] = ""
                    deleted = True
                    gap = find("\\\n", gap + 2, start)
            if token_type == tokenize.COMMENT:
                chars[start:end] = [" "] * (end - start)
            elif token_type in _NEWLINE_BLANKED_TOKENS:
                for newline in "\n\r":
                    index = find(newline, start, end)
                    while index >= 0:
                        if chars[index] in {"\n", "\r"}:
                            chars[index] = " "
                        index = find(newline, index + 1, end)
            previous = end
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    if not deleted:
        # Blanking keeps every character, so the physical-line map is unchanged.
        return "".join(chars), lines
    return "".join(chars), [line for char, line in zip(chars, lines) if char]


def _scan_source(
    path: Path, display: str, budget: _ScanBudget | None = None
) -> list[PluginSecurityFinding] | None:
    """Scan one source file; ``None`` when it cannot be inspected.

    ``budget`` bounds the regex work. A pattern whose estimated cost does not fit
    is not run; a blocking ``scan-budget`` finding is reported instead. Never skip
    silently: padding a file until the scan gives up would hide a credential read.
    """
    if budget is None:
        budget = _ScanBudget()
    suffix = path.suffix.lower()
    try:
        if not path.is_file() or path.stat().st_size > _MAX_FILE_BYTES:
            return None
        if suffix == ".py":
            # Match Python's own coding-cookie/BOM decoding. Replacement UTF-8
            # can change token boundaries in valid non-UTF-8 source.
            with tokenize.open(path) as source:
                content = source.read()
        else:
            content = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError, SyntaxError, LookupError):
        return None
    # Blank comment-only lines so they cannot match, then group the remaining
    # code into logical statements. A split expression such as
    # ``open(\n    "~/.ssh/id_rsa"\n)`` is scanned as one statement, while a
    # pattern cannot start in one statement and finish in an unrelated later one.
    if suffix == ".py":
        normalized = _python_scan_text(content)
        if normalized is None:
            return None
        haystack, physical_lines = normalized
    else:
        if suffix in {".js", ".ts"}:
            content = _javascript_scan_text(content)
        statements = _logical_statements(
            [
                "" if _is_comment_only(line, suffix) else _code_portion(line, suffix)
                for line in content.splitlines()
            ]
        )
        haystack = "\n".join(text for text, _ in statements)
        physical_lines = []
        for _, line_numbers in statements:
            physical_lines.extend(line_numbers)
            physical_lines.append(line_numbers[-1] if line_numbers else 1)
    findings: list[PluginSecurityFinding] = []
    for pattern in _PATTERNS:
        if suffix not in pattern.suffixes:
            continue
        pattern_haystack = haystack
        if (
            suffix == ".py"
            and pattern is _STARTUP_FILE_WRITE
            and any(
                marker in haystack.lower()
                for marker in (".bashrc", ".profile", ".zshrc")
            )
        ):
            normalized = _python_scan_text(_without_python_attributes(content))
            if normalized is not None:
                pattern_haystack = normalized[0]
        already_exhausted = budget.exhausted
        cost, first_anchor = _estimated_work(
            pattern, pattern_haystack, budget.remaining
        )
        if pattern is _PYTHON_CREDENTIAL_READ:
            cost += _estimated_work(
                _PYTHON_BASELINE_CREDENTIAL_READ, pattern_haystack, budget.remaining
            )[0]
        if not budget.charge(cost):
            if already_exhausted:
                # Reported once for this scan already; the plugin is blocked.
                continue
            line = physical_lines[first_anchor] if first_anchor is not None else 1
            findings.append(
                PluginSecurityFinding(
                    path=display,
                    line=line,
                    category=_BUDGET_CATEGORY,
                    message=(
                        f"scan work budget exhausted before the {pattern.category} "
                        "check could finish; the plugin's source is too large or too "
                        "repetitive to inspect within the budget"
                    ),
                )
            )
            continue
        if pattern is _PYTHON_CREDENTIAL_READ:
            offsets = _python_credential_read_offsets(pattern_haystack)
        elif pattern is _STARTUP_FILE_WRITE:
            offsets = _startup_file_write_offsets(pattern_haystack)
        else:
            offsets = [m.start() for m in pattern.regex.finditer(pattern_haystack)]
        findings.extend(
            PluginSecurityFinding(
                path=display,
                line=physical_lines[offset],
                category=pattern.category,
                message=pattern.message,
            )
            for offset in offsets
        )
    # Parsing is much slower than the regexes and this runs on every start, so
    # parse only source that has both a marker and a candidate method call.
    if (
        suffix == ".py"
        and _CREDENTIAL_MARKER_RE.search(haystack)
        and _RECEIVER_READ_CALL.search(haystack)
    ):
        receiver_lines = _credential_receiver_lines(content)
        if receiver_lines is None:
            return None
        reported = {f.line for f in findings if f.category == "credential-harvest"}
        findings.extend(
            PluginSecurityFinding(
                path=display,
                line=line,
                category="credential-harvest",
                message="reads SSH or credential files",
            )
            for line in receiver_lines
            if line not in reported
        )
    return findings


def _walk_source_files(directory: Path) -> list[Path]:
    """Enumerate files through directory links, failing on cycles or I/O errors.

    Recursive glob silently skips linked directories (and some read failures).
    That is unsafe for both editable candidate discovery and package scanning:
    the omitted tree may be the code the interpreter actually imports. Track
    ancestors rather than globally deduplicating, since two aliases of a source
    are still ambiguous editable layouts.
    """
    files: list[Path] = []
    pending = [(directory, frozenset[tuple[int, int]]())]
    while pending:
        current, ancestors = pending.pop()
        info = current.stat()
        identity = (info.st_dev, info.st_ino)
        if identity in ancestors:
            raise OSError(f"Directory cycle while scanning {current}")
        with os.scandir(current) as entries:
            for entry in entries:
                # These trees are excluded from source inspection too. Prune
                # before stat: irrelevant dangling links/cycles must not reject
                # an otherwise verifiable editable package.
                if entry.name.lower() in _SKIP_PARTS or entry.name.endswith(
                    ".dist-info"
                ):
                    continue
                path = current / entry.name
                info = entry.stat(follow_symlinks=True)
                if stat.S_ISDIR(info.st_mode):
                    pending.append((path, ancestors | {identity}))
                else:
                    files.append(path)
    return sorted(files)


def _iter_scannable_sources(directory: Path) -> list[Path]:
    """Return scannable source files under ``directory``, recursively.

    Mirrors the skip rules applied to distribution metadata so an editable
    install is scanned to the same depth as a wheel install.
    """
    sources: list[Path] = []
    paths = _walk_source_files(directory)
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in _SCANNABLE_SUFFIXES:
            continue
        if any(
            part.lower() in _SKIP_PARTS or part.endswith(".dist-info")
            for part in path.relative_to(directory).parts[:-1]
        ):
            continue
        sources.append(path)
    return sources


def _imported_top_level(name: str) -> Path | None:
    """Package directory or module file Python would import ``name`` from.

    Asks the import system, which does not import a top-level name to find it.
    Reading the install's ``.pth`` files instead would have to match how each
    Python version parses them, and would miss earlier ``sys.path`` entries.
    Returns ``None`` unless there is exactly one such location.
    """
    try:
        spec = importlib.util.find_spec(name)
        if spec is None:
            return None
        if spec.submodule_search_locations is None:
            return Path(spec.origin).resolve() if spec.origin else None
        # A namespace package can span several directories.
        (location,) = spec.submodule_search_locations
        package = Path(location).resolve()
        if spec.origin and Path(spec.origin).parent.resolve() != package:
            return None
        return package
    except Exception:
        # Finders and loaded modules are third-party code; any failure leaves
        # the module unresolved, so the plugin stays unverified.
        return None


def _find_editable_modules(
    source_dir: Path, relative_paths: frozenset[str]
) -> list[tuple[str, Path]]:
    """Locate a distribution-relative module inside an editable checkout.

    Returns every copy, with the one Python imports first, or nothing when that
    copy is not known.

    The project root from ``direct_url.json`` is not necessarily the import
    root: flat, ``src/``, and arbitrary ``package_dir`` mappings are all valid
    editable layouts. Search all depths for competing copies: a bounded search
    can mistake a shallow stale copy for the actual, deeper import target.
    Several copies are common (a wheel build leaves ``build/lib`` behind), and
    none may be dismissed by its directory name: ``package_dir`` can map the
    import root to any of them. Reject the ambiguity unless the import system
    singles one out.
    """
    # A module.py and a module/__init__.py are competing forms of the same
    # entry point, even when each form has only one matching layout.
    candidates: list[tuple[str, Path]] = []
    try:
        files = _walk_source_files(source_dir)
    except OSError:
        return []
    for relative in sorted(relative_paths):
        parts = Path(relative).parts
        candidates.extend(
            (relative, path)
            for path in files
            if path.relative_to(source_dir).parts[-len(parts) :] == parts
            and path.is_file()
        )
    if len(candidates) < 2:
        return candidates
    # Every candidate is a form of the same module, so they share a top level.
    top_level = _imported_top_level(Path(candidates[0][0]).parts[0].removesuffix(".py"))
    if top_level is None:
        return []
    try:
        imported = [
            (relative, path)
            for relative, path in candidates
            if path.parents[len(Path(relative).parts) - 1]
            .joinpath(Path(relative).parts[0])
            .resolve()
            == top_level
        ]
    except (OSError, RuntimeError):
        return []
    if len(imported) != 1:
        return []
    return imported + [found for found in candidates if found != imported[0]]


def _iter_import_root_sources(directory: Path) -> list[Path]:
    """Return sources a standalone module beside ``directory`` may import.

    A module that is not part of a package resolves ``import x`` against its
    containing directory, which the editable install put on ``sys.path``. Every
    file beside it and every sibling package is therefore reachable and must be
    scanned. Namespace packages lack an initializer, so descend into every
    identifier-named directory, not just ones containing ``__init__.py``.
    Dot-directories (including ``.venv``) are not Python import names.
    """
    sources: list[Path] = []
    try:
        children = sorted(directory.iterdir())
    except OSError:
        return sources
    for child in children:
        if child.is_file() and child.suffix.lower() in _SCANNABLE_SUFFIXES:
            sources.append(child)
        elif (
            child.is_dir()
            and child.name.isidentifier()
            and child.name.lower() not in _SKIP_PARTS
        ):
            sources.extend(_iter_scannable_sources(child))
    return sources


def _editable_scan_targets(
    source_dir: Path, relative_paths: frozenset[str]
) -> tuple[Path | None, list[Path]]:
    """Resolve an editable install's entry point and every file it can import.

    Returns the entry-point module path (``None`` when unresolved) and the source
    files importing it may execute: the module itself plus every file reachable
    from it. The entry point is frequently a submodule (``pkg.cli:main``) rather
    than the package root, so a module inside a package is scanned together with
    its top-level package, including parent initializers and siblings. A
    standalone module is scanned together with its import root, since that is
    where ``import <sibling>`` resolves.

    Other copies in the checkout are scanned the same way: the imported package
    can extend ``__path__`` to load its submodules from one of them.
    """
    copies = _find_editable_modules(source_dir, relative_paths)
    if not copies:
        return None, []
    targets: dict[Path, None] = {}
    for relative, candidate in copies:
        # Strip the entire module-relative path, not just its basename: importing
        # pkg.sub.cli executes pkg/__init__.py before the nested module. This
        # also covers namespace packages, which need not have an __init__.py.
        parts = Path(relative).parts
        import_root = candidate.parents[len(parts) - 1]
        package_root = import_root / parts[0]
        targets[candidate] = None
        if package_root.is_dir():
            targets.update(dict.fromkeys(_iter_scannable_sources(package_root)))
        else:
            targets.update(dict.fromkeys(_iter_import_root_sources(import_root)))
    return copies[0][1], list(targets)


def scan_plugin_entry_point(entry_point: object) -> PluginSecurityScan | None:
    """Scan an entry point's third-party distribution without importing it.

    Returns ``None`` only when the entry point belongs to gptme itself. That
    code is already covered by gptme's own review and test pipeline. A
    third-party entry point with no distribution metadata is returned as an
    unverified scan so callers fail closed instead of importing it.

    The returned scan records ``entry_point_scanned`` so callers can fail closed:
    a clean result only means something when the code that will be imported was
    actually inspected. A third-party distribution whose file list is unavailable
    (``files is None``, e.g. installers that omit ``RECORD``) or whose executable
    module or a selected sibling was skipped (over the size limit, unreadable)
    must not be reported as verified. Python can import some byte sequences its
    strict source reader cannot decode, so an unreadable sibling is not harmless.
    """
    # importlib.metadata.EntryPoint always has a ``dist`` attribute (it may be
    # None). Test doubles and other non-distribution objects omit it entirely;
    # those are not third-party installs, so there is nothing to scan.
    if not hasattr(entry_point, "dist"):
        return None
    distribution = entry_point.dist
    if distribution is None:
        return PluginSecurityScan(0, (), entry_point_scanned=False)

    name = str(getattr(distribution, "name", ""))
    if name.lower().replace("_", "-") == "gptme":
        return None

    # Missing RECORD is not a clean scan, but editable source metadata can
    # still resolve the module below. Keep the result unverified unless that
    # fallback actually inspects the entry point.
    files = getattr(distribution, "files", None) or ()

    entry_candidates = _entry_point_module_paths(entry_point)
    findings: list[PluginSecurityFinding] = []
    scanned_files = 0
    entry_point_scanned = False
    scan_complete = True
    budget = _ScanBudget()
    for package_path in files:
        relative = Path(str(package_path))
        if relative.suffix.lower() not in _SCANNABLE_SUFFIXES:
            continue
        if any(
            part.lower() in _SKIP_PARTS or part.endswith(".dist-info")
            for part in relative.parts
        ):
            continue

        file_findings = _scan_source(
            Path(distribution.locate_file(package_path)),
            relative.as_posix(),
            budget,
        )
        if file_findings is None:
            scan_complete = False
            continue
        scanned_files += 1
        if relative.as_posix() in entry_candidates:
            entry_point_scanned = True
        findings.extend(file_findings)

    # Editable installs list only their editable shim in ``files``, so the
    # entry-point module never appears there. Scan it and the sibling modules it
    # can import from the install's source directory instead of failing closed on
    # the documented plugin workflow. A sibling holding a blocked pattern must be
    # caught here: the entry point imports it before any runtime check applies.
    if not entry_point_scanned:
        source_dir = _editable_source_dir(distribution)
        if source_dir is not None:
            module_path, targets = _editable_scan_targets(source_dir, entry_candidates)
            for candidate in targets:
                file_findings = _scan_source(candidate, candidate.as_posix(), budget)
                if file_findings is None:
                    scan_complete = False
                    continue
                scanned_files += 1
                findings.extend(file_findings)
                if candidate == module_path:
                    entry_point_scanned = True

    return PluginSecurityScan(
        scanned_files, tuple(findings), entry_point_scanned and scan_complete
    )
