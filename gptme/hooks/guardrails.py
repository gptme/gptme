"""Deterministic pre-execution guardrail hook.

Provides a TOOL_CONFIRM hook that blocks clearly dangerous tool executions
before they reach the OS, independent of human review or model decisions.

Secret-path ``read`` calls are enforced at the central TOOL_EXECUTE_PRE seam
instead (``guardrail_pre_hook``): ``read`` is read-only and deliberately skips
``execute_with_confirmation()``, so the confirmation chain cannot see it, and
a pre-hook denial can block without ever prompting. Both hooks are registered
under the same name, so ``HOOK_ALLOWLIST`` and ``disable_hook("guardrails")``
apply to both.

This addresses the "confused deputy" problem for headless/autonomous gptme runs:
when ``auto_confirm`` or ``--no-confirm`` is used, there is no human in the
loop to catch dangerous commands. This hook inserts a deterministic layer
BELOW the model and ABOVE the OS that:

1. **Blocks destructive shell commands** — ``rm -rf /``, ``curl | bash``, etc.
2. **Blocks secret-path reads** — ``~/.ssh``, ``~/.aws``, ``.env``, ``*.pem``
   files, etc., from ``shell`` (cat/grep/less), ``read``, file tools, and
   ``rag_index``.
3. **Blocks obvious credential output** — shell xtrace, environment/state
   dumps, and sensitive variable expansions printed by echo/printf. Uses
   literal shell syntax, not a sandbox: arbitrary programs, dynamic command
   names and obfuscated expansions remain outside this policy. Quoted prose
   and non-executed heredoc data are not commands. ``printenv PATH/HOME/LANG``
   and other explicitly non-secret diagnostics are allowed; ``compgen -e``
   lists names only. Existing secret-path rules still apply independently.

**Modes** (set via ``GPTME_GUARDRAILS`` env var):
  ``shadow``  — log what would be blocked, return ``None`` (allow, fall through).
                This is the default — zero behavior change, fully observable.
  ``enforce`` — return ``ConfirmationResult.skip(reason)`` to block execution.
  ``off``     — return ``None`` always (hook is a no-op; disable fully).

**Priority** is 200 — higher than ``server_confirm`` (100) and ``cli_confirm``
(0), so the guardrail fires before any interactive prompt in server/CLI mode
and before ``auto_confirm`` in autonomous mode. In shadow mode the hook falls
through, so existing behavior is fully preserved.

Example usage in a plugin or gptme.toml::

    GPTME_GUARDRAILS=enforce gptme --no-confirm "rm -rf /"
    # → Tool execution skipped: Blocked by guardrail: Destructive file operations…

The ``GPTME_GUARDRAILS`` env var is intentionally a runtime knob so a single
installed hook implementation can run in shadow mode during evaluation and be
promoted to enforcement without changing code.

Hook types: TOOL_CONFIRM (priority 200) for the confirmation-gated tools, and
TOOL_EXECUTE_PRE (priority 200) for ``read``'s secret-path rule.
"""

import ast
import logging
import os
import re
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from ..message import Message
from ._policy_block import policy_block_message
from .confirm import ConfirmationResult
from .types import StopPropagation, ToolExecutePreData

if TYPE_CHECKING:
    from ..tools.base import ToolUse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Secret-path detection (for both shell and read tools)
# ---------------------------------------------------------------------------

# Sensitive home-relative directory prefixes (resolved against "~").
# If a tool reads a path under one of these, it's a secret-path access.
_SECRET_HOME_DIRS: tuple[str, ...] = (
    "~/.ssh",
    "~/.aws",
    "~/.gnupg",
    "~/.pgp",
    "~/.kube",
    "~/.docker",
    "~/.config/gcloud",
    "~/.azure",
    "~/.netrc",
    "~/.npmrc",
    "~/.pypirc",
    "~/.git-credentials",
    "~/.config/gptme/config.toml",
    "~/.config/gptme/config.local.toml",
    "~/.config/gptme",
)

# Absolute path prefixes that are always sensitive.
_SECRET_ABS_PREFIXES: tuple[str, ...] = (
    "/etc/shadow",
    "/etc/passwd",
    "/etc/sudoers",
    "/root/",
    "/proc/",
    "/sys/",
    "/boot/",
    "/etc/ssh/",
)

# File extension patterns that typically contain secrets.
_SECRET_EXTENSIONS: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".pkcs12",
    ".id_rsa",
    ".id_ecdsa",
    ".id_ed25519",
    ".keystore",
)


def _normalize_path_token(path: str) -> str:
    """Expand ``~``, ``$HOME``, ``${HOME}``, and env vars; collapse no-op separators.

    Shell commands reach this scanner *before* the shell expands them, so a
    literal ``$HOME/.ssh/id_rsa`` token must be treated as the same path as
    ``~/.ssh/id_rsa``. ``os.path.expandvars`` is not sufficient on its own:
    it is a no-op when ``HOME`` is unset, so we also rewrite the two common
    spellings against ``Path.home()``.
    """
    token = path.strip().strip("'\"")
    home = str(Path.home())
    if token.startswith("${HOME}"):
        token = home + token[len("${HOME}") :]
    elif token.startswith("$HOME"):
        token = home + token[len("$HOME") :]
    token = os.path.expandvars(token)
    token = os.path.expanduser(token)
    while "//" in token:
        token = token.replace("//", "/")
    while "/./" in token:
        token = token.replace("/./", "/")
    return token


def _path_has_prefix(path: str, prefix: str) -> bool:
    """True if ``path`` is ``prefix`` or a descendant, not a sibling.

    ``~/.ssh-backup`` must not match ``~/.ssh``; ``~/.ssh/id_rsa`` must.
    """
    # Case-folded: case-insensitive filesystems (macOS, Windows) map
    # ``~/.SSH/config`` to ``~/.ssh/config``.
    path, prefix = path.casefold(), prefix.rstrip("/").casefold()
    return path == prefix or path.startswith(prefix + "/")


def _path_spellings(expanded: str, workspace: Path | None = None) -> list[str]:
    """Literal spelling plus its ``..``-collapsed, tool-cwd-anchored form.

    The prefix rules below match text, so ``~/work/../.ssh/config`` and a
    relative ``.ssh/config`` slip past a literal comparison. Symlink targets
    are not resolved here: :func:`_links_to_secret` does that for literal shell
    operands, and the reader-reach scan does it for glob matches.
    Metacharacters may be literal filename characters after shell quoting
    (``work$/../.ssh/config``), including operands of arbitrary programs that
    the reader-reach analysis does not inspect. Check the collapsed spelling
    too; this does not evaluate substitutions or resolve symlinks.
    """
    if not expanded:
        return [expanded]
    try:
        anchored = os.path.abspath(
            os.path.join(workspace, expanded) if workspace is not None else expanded
        )
    except (OSError, ValueError):
        return [expanded]
    return [expanded] if anchored == expanded else [expanded, anchored]


_ENV_TEMPLATE_SUFFIXES = (".example", ".sample", ".template", ".dist")
_ENV_TEMPLATE_WORDS = frozenset({"example", "sample", "template", "dist"})


def _is_secret_path(path: str, workspace: Path | None = None) -> bool:
    """Return True if ``path`` looks like it leads to a secret/credential file.

    ``workspace`` is both the anchor for a relative ``path`` and the directory
    exempted from broad system prefixes (see :func:`_is_secret_spelling`).
    """
    expanded = _normalize_path_token(path)
    exempt = str(workspace) if workspace is not None else None
    return any(
        _is_secret_spelling(s, exempt) for s in _path_spellings(expanded, workspace)
    )


def _is_secret_spelling(expanded: str, exempt_under: str | None = None) -> bool:
    for secret_dir in _SECRET_HOME_DIRS:
        if _path_has_prefix(expanded, _normalize_path_token(secret_dir)):
            return True

    for prefix in _SECRET_ABS_PREFIXES:
        normalized = _normalize_path_token(prefix)
        if not _path_has_prefix(expanded, normalized):
            continue
        # ``exempt_under`` is the workspace the tool operates in. Only the
        # user's own home directory is exempt: a container running as root has
        # HOME=/root, so its workspace lives under the broad ``/root/`` prefix
        # and would otherwise have every file blocked. Do NOT exempt other
        # system prefixes (``/proc``, ``/sys``, ``/etc/ssh``, ``/boot``): the
        # agent controls its cwd, so ``cd /proc`` would otherwise make
        # ``/proc/self/environ`` readable in enforce mode. The enumerated
        # credential directories above still apply either way.
        home = _normalize_path_token("~")
        if (
            exempt_under
            and _path_has_prefix(expanded, exempt_under)
            and normalized.rstrip("/").casefold() == home.rstrip("/").casefold()
        ):
            continue
        return True

    # Check for secret file extensions (basename only to avoid false positives)
    basename = Path(expanded).name.lower()
    for ext in _SECRET_EXTENSIONS:
        if basename.endswith(ext):
            return True
    # Common literal filenames without extensions
    if basename in ("id_rsa", "id_ecdsa", "id_ed25519", "id_dsa", "credentials"):
        return True

    # .env and its environment variants (.env.production, .env.test.local,
    # prod.env.local, app.env.bak, ...), but not .envrc or templates such as
    # .env.example and .env.production.example. The template exemption is scoped
    # to this branch so it cannot mask a non-.env name that happens to end in a
    # template suffix. A `.env` token counts at any dot-separated position, so
    # named variants (prod.env), dash/underscore markers (.env-staging,
    # .env_local) and environment suffixes after a name (prod.env.local) match.
    if basename.endswith(".env") or any(
        marker in basename for marker in (".env.", ".env-", ".env_")
    ):
        # Templates are exempt whether the marker is dot-, dash- or
        # underscore-separated: .env.example, .env-example and .env_sample are
        # all checked-in placeholders, not live secrets.
        return re.split(r"[._-]", basename)[-1] not in _ENV_TEMPLATE_WORDS
    return False


def _is_secret_target(literal: str, exempt_under: str | None = None) -> bool:
    """True if an absolute tool target, or the file it resolves to, is secret.

    Unlike shell text, a file tool's target is one concrete path, so its
    symlinks are resolved: an in-workspace link to ``~/.ssh/id_rsa`` is the key.
    ``exempt_under`` is the tool's workspace, exempted from broad system
    prefixes (see :func:`_is_secret_spelling`).
    """
    if _is_secret_spelling(literal, exempt_under):
        return True
    try:
        resolved = os.path.realpath(literal)
    except (OSError, ValueError):
        return False
    return resolved != literal and _is_secret_spelling(resolved, exempt_under)


# These link into /proc, which the broad secret prefixes would otherwise block.
_DEV_STREAM_LINKS = ("/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/fd")


def _links_to_secret(operand: str, workspace: Path | None = None) -> bool:
    """True if a literal shell operand leads through a symlink to a secret file.

    Only the resolved target is judged here; the operand's own spelling is the
    caller's job. The broad ``/root/`` prefix is not applied to targets inside
    the user's own home, so ``.venv/bin/python`` linking into ``~/.local`` still
    runs as root. Credential directories and file names always apply.

    Globs and substitutions are not evaluated here. Glob matches are resolved by
    :func:`._secret_reach.find_secret_reach`; substitution output is not. The
    standard stream aliases are skipped (see :data:`_DEV_STREAM_LINKS`).
    """
    # A quoted operand is opened exactly as written (trailing spaces, a literal
    # ``$``); an unquoted one is expanded first. Check both spellings.
    return any(
        _spelling_links_to_secret(spelling, workspace)
        for spelling in {operand, _normalize_path_token(operand)}
        if spelling
    )


def _spelling_links_to_secret(spelling: str, workspace: Path | None) -> bool:
    from ..util.workspace import current_workspace

    try:
        # Resolve the workspace first, so a link on the way to it does not make
        # every word look linked.
        base = os.path.realpath(workspace or current_workspace())
        anchored = os.path.join(base, spelling)
        spelled = os.path.abspath(anchored)
        if any(_path_has_prefix(spelled, alias) for alias in _DEV_STREAM_LINKS):
            return False
        resolved = os.path.realpath(anchored)
        if resolved == spelled:
            return False  # no link on the path
    except (OSError, ValueError):
        return False
    return _is_secret_spelling(resolved, exempt_under=str(Path.home()))


def _shell_words(tokens: list[str]) -> Iterator[tuple[str, bool, bool]]:
    """Yield each word, whether it is an operand, and whether it follows an option.

    A word following ``--`` or a redirect is a file name even if it starts with a
    dash. Redirects (including their fd and target) do not consume an option's
    value. Words still wrapped in backticks are also yielded without them.
    """
    options_ended = redirected = after_option = False
    for index, word in enumerate(tokens):
        is_operand = options_ended or redirected
        follows_option = after_option
        if word and set(word) <= set(";&|()<>"):
            # Still yielded below: a quoted file name looks like this too.
            redirected = "<" in word or ">" in word
            options_ended = options_ended and redirected
            if not redirected:
                after_option = False
        else:
            # shlex splits `2>/dev/null` into `2`, `>`, `/dev/null`.
            is_fd = (
                word.isdecimal()
                and index + 1 < len(tokens)
                and bool(re.fullmatch(r"[<>][<>&|]*", tokens[index + 1]))
            )
            if not redirected and not is_fd:
                # The unmatched-quote fallback retains surrounding quotes.
                # Track options using the same spelling as the path scan below.
                token = word.strip("'\"")
                after_option = (
                    token.startswith("-") and "=" not in token and token != "--"
                )
            redirected = False
            options_ended = options_ended or word == "--"
        for spelling in dict.fromkeys((word, word.strip("`"))):
            if spelling:
                yield spelling, is_operand, follows_option


# `$(< file)` and `` `< file` `` read a file without a command word. Inside a
# double-quoted string the whole substitution is one shell word, so the token
# scan below never sees the path as its own operand.
_SUBSTITUTION_READ = re.compile(
    r"(?:\$\(|`)\s*<\s*((?:\"[^\"]*\"|'[^']*'|[^\s)`\"'])+)"
)


def _substitution_read_secret(cmd: str, workspace: Path | None) -> str | None:
    import shlex

    for match in _SUBSTITUTION_READ.finditer(cmd):
        operand = match.group(1)
        try:
            token = shlex.split(operand)[0]
        except (ValueError, IndexError):
            token = operand.strip("'\"")
        if _is_secret_path(token, workspace) or _links_to_secret(token, workspace):
            return operand
    return None


_SHORT_CLUSTER = re.compile(r"-[A-Za-z0-9]+(-.+)\Z", re.DOTALL)


_BRACE_LIMIT = 512
# An unmatched `{` costs a scan to the end of the word each, so refuse a word
# with many of them or a very long one instead of timing the check out.
_BRACE_OPEN_LIMIT = 64
_BRACE_WORD_LIMIT = 16384

# Private-use stand-ins for a `{`, `}` or `,` that bash does not treat as brace
# syntax (quoted or backslash-escaped). Masking them before the word is dequoted
# keeps the expander from reading them as delimiters, which bash does not.
_MASK = {"{": "\ue000", "}": "\ue001", ",": "\ue002"}
_UNMASK = str.maketrans({v: k for k, v in _MASK.items()})
_PRIVATE_USE = re.compile("[\ue000-\ue003]")


def _mask_quoted_braces(cmd: str) -> str:
    """Mask quoted/escaped ``{ } ,`` in ``cmd`` so the expander ignores them.

    A linear quote scanner: single quotes, double quotes with backslash escapes,
    ``$'...'``, ``$"..."`` and backslash escapes. It does not model what bash
    can use to confuse it (a comment after ``)``, a quote nested in ``${...}``,
    a heredoc), so nothing may rely on it to *hide* something: the caller also
    reads the unmasked command and refuses whatever those readings reach.
    """
    out: list[str] = []
    quote = ""  # "'" | '"' | "$'" for ANSI-C
    i = 0
    n = len(cmd)

    def put(char: str) -> None:
        out.append(_MASK.get(char, char))

    while i < n:
        char = cmd[i]
        if quote == "'":
            if char == "'":
                quote = ""
                out.append(char)
            else:
                put(char)
        elif quote == "$'":
            if char == "\\" and i + 1 < n:
                out.append(char)
                put(cmd[i + 1])
                i += 1
            elif char == "'":
                quote = ""
                out.append(char)
            else:
                put(char)
        elif quote == '"':
            if char == "\\" and i + 1 < n:
                out.append(char)
                put(cmd[i + 1])
                i += 1
            elif char == '"':
                quote = ""
                out.append(char)
            else:
                put(char)
        elif char == "\\" and i + 1 < n:
            out.append(char)
            put(cmd[i + 1])
            i += 1
        elif char == "'":
            quote = "'"
            out.append(char)
        elif char == '"':
            quote = '"'
            out.append(char)
        elif char == "$" and cmd[i + 1 : i + 2] == "'":
            quote = "$'"
            out.append("$'")
            i += 1
        elif char == "$" and cmd[i + 1 : i + 2] == '"':
            quote = '"'
            out.append('$"')
            i += 1
        else:
            out.append(char)
        i += 1
    return "".join(out)


# Commands that run a quoted argument as shell: its braces are unquoted in the
# inner shell (`bash -c 'cat {a,.env}'`), so the quoted reading is not enough.
_SCRIPT_RUNNERS = frozenset(
    "sh bash dash zsh ksh fish eval su runuser script flock watch parallel xargs "
    "ssh sudo doas env nice nohup timeout time busybox setsid stdbuf".split()
)


_PARAMETER = re.compile(r"\$\{[^{}]*\}")
_NAMES = re.compile(r"[\w.+-]+")
# Commands that run a string argument as shell, so a reader can hide in it.
_STRING_RUNNERS = frozenset(
    "sh bash dash zsh ksh fish eval su runuser script ssh parallel xargs watch "
    "busybox source".split()
)
# Commands that move a file's bytes elsewhere, so they read it too.
_COPIERS = frozenset("cp mv ln scp rsync tar zip install dd cpio 7z".split())
# Commands whose arguments are another command, word for word.
_WRAPPERS = _SCRIPT_RUNNERS - _STRING_RUNNERS


def _may_read_files(tokens: list[str]) -> bool:
    """Whether ``tokens`` hold a reader, or a shell that could run one.

    A quoted script (`bash -c 'cat {a,b}'`) is one token, so every name in a
    word counts; so does a brace list in command position (`{cat,x} ~/.env`),
    also behind a wrapper (`sudo -u x {cat,y} ~/.env`).
    """
    from ._secret_reach import _READERS

    names = _READERS | _COPIERS | _STRING_RUNNERS
    command_position = True
    for token in tokens:
        if command_position and "{" in token:
            return True
        if any(name.rsplit("/", 1)[-1] in names for name in _NAMES.findall(token)):
            return True
        base = token.rsplit("/", 1)[-1]
        command_position = (
            bool(token)
            and set(token) <= set(";&|()")
            or (
                command_position
                and (
                    base in _WRAPPERS
                    or token.startswith("-")
                    or token.isdigit()
                    or "=" in token.split("{", 1)[0]
                )
            )
        )
    return False


def _brace_expand_masked(word: str) -> list[str]:
    """:func:`_brace_expand` on a masked word, with the masks removed again."""
    return [variant.translate(_UNMASK) for variant in _brace_expand(word)]


# What may surround a numeric range whose ends stand in for it: digits and
# separators only, so no spelling in the range can name a secret.
_BARE_NUMERIC_WORD = re.compile(r"[0-9/._-]*")

# Stands in for the `$` of a `${` the word already holds, so that any `${` a
# variant still has afterwards was built by the expansion itself.
_PARAM_DOLLAR = "\ue003"


def _brace_expand(word: str) -> list[str]:
    """Bash brace expansion of ``word``: ``{a,b}`` lists and ``{x..y}`` ranges.

    Runs on the dequoted word, so a quoted brace is also expanded; for a
    secret-path check that only fails closed. ``${...}`` written in the word is
    a parameter, not a brace; a ``${`` that the expansion itself creates
    (``{$,}{HOME,x}``) is a real parameter expansion bash performs after
    this one, so the word is refused. Raises ValueError rather than return
    unchecked partial results when the word or work budget is exceeded.
    Iterative to bound stack usage too.
    """
    if "{" in word and (
        len(word) > _BRACE_WORD_LIMIT or word.count("{") > _BRACE_OPEN_LIMIT
    ):
        raise ValueError("brace expansion exceeds inspection budget")
    pending = [word.replace("${", _PARAM_DOLLAR + "{")]
    out: list[str] = []
    work = 0
    while pending:
        word = pending.pop()
        start = 0
        while (open_at := word.find("{", start)) >= 0:
            work += 1
            if work > _BRACE_LIMIT:
                raise ValueError("brace expansion exceeds inspection budget")
            close_at = _brace_close(word, open_at)
            if close_at < 0:
                start = open_at + 1
                continue
            if open_at > 0 and word[open_at - 1] == _PARAM_DOLLAR:
                start = close_at + 1
                continue
            prefix, suffix = word[:open_at], word[close_at + 1 :]
            try:
                options = _brace_options(word[open_at + 1 : close_at])
            except _NumericRangeBudget as exc:
                # A bare range (`for i in {1..1000}`, `seq`-style words) has
                # only digits around it, which cannot spell a secret name, so
                # its ends stand in for it. Any other word is unchecked.
                if not _BARE_NUMERIC_WORD.fullmatch(prefix + suffix):
                    raise ValueError(str(exc)) from None
                options = re.findall(r"-?[0-9]+", word[open_at + 1 : close_at])[:2]
            if options is None:
                start = open_at + 1
                continue
            if len(out) + len(pending) + len(options) > _BRACE_LIMIT:
                raise ValueError("brace expansion exceeds inspection budget")
            pending.extend(prefix + option + suffix for option in reversed(options))
            break
        else:
            if "${" in word:
                raise ValueError("brace expansion builds a parameter expansion")
            out.append(word.replace(_PARAM_DOLLAR, "$"))
            continue
    return out


def _brace_close(word: str, open_at: int) -> int:
    """Index of the ``}`` matching the ``{`` at ``open_at``, or -1."""
    depth = 0
    for i in range(open_at, len(word)):
        if word[i] == "{":
            depth += 1
        elif word[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


class _NumericRangeBudget(ValueError):
    """A numeric ``{x..y}`` range too long to list."""


def _brace_options(body: str) -> list[str] | None:
    """The alternatives of one brace body, or None if it is not an expansion."""
    parts: list[str] = []
    depth = 0
    last = 0
    for i, char in enumerate(body):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(body[last:i])
            if len(parts) >= _BRACE_LIMIT:
                raise ValueError("brace list exceeds inspection budget")
            last = i + 1
    if parts:
        return [*parts, body[last:]]
    m = re.fullmatch(
        r"(-?[0-9]+|[a-zA-Z])\.\.(-?[0-9]+|[a-zA-Z])(?:\.\.(-?[0-9]+))?", body
    )
    if m is None:
        return None
    a, b, increment = m.groups()
    numeric = a.lstrip("-").isdigit() and b.lstrip("-").isdigit()
    if not numeric and not (a.isalpha() and b.isalpha()):
        return None
    lo, hi = (int(a), int(b)) if numeric else (ord(a), ord(b))
    step = (abs(int(increment)) or 1) if increment else 1
    if abs(hi - lo) // step + 1 > _BRACE_LIMIT:
        # Digits can finish a secret name (`cert.p{1..600}` reaches cert.p12),
        # so only the caller, who sees the word around the range, may let the
        # ends stand in for it.
        raise _NumericRangeBudget("brace range exceeds inspection budget")
    direction = 1 if hi >= lo else -1
    values = range(lo, hi + direction, step * direction)
    if not numeric:
        return [chr(n) for n in values]
    padded = any(
        len(s.lstrip("-")) > 1 and s.lstrip("-").startswith("0") for s in (a, b)
    )
    width = max(len(a), len(b)) if padded else 0
    return [str(n).zfill(width) for n in values]


def _lex_command(cmd: str) -> list[str]:
    """Split ``cmd`` into shell words, keeping every reading of broken quoting."""
    import shlex

    try:
        # punctuation_chars splits shell operators glued to a word, so
        # `cd ~/.config/gptme;` yields the path rather than `~/.config/gptme;`.
        lexer = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        # Match shlex.split's comments=False; a word-internal # is literal in shell.
        lexer.commenters = ""
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        # Unmatched quotes etc. — check both readings: whitespace words, which
        # keep a quoted name like 'a;b' whole, then words with operators split
        # off, as the lexer above does.
        split = re.findall(r"[;&|<>()]+|[^\s;&|<>()]+", cmd)
        tokens = [*cmd.split(), ";", *split]
        # Recover shell quoting on each complete fallback word. Unlike strip,
        # shlex preserves literal quote characters inside a quoted filename.
        for index, word in enumerate(tokens):
            try:
                words = shlex.split(word)
            except ValueError:
                continue
            if len(words) == 1:
                tokens[index] = words[0]
    return tokens


def _find_secret_path_in_cmd(cmd: str, workspace: Path | None = None) -> str | None:
    """Return the first token in ``cmd`` that looks like a secret path, or None."""
    # U+E000..E003 are this module's private mask characters. A literal one in
    # the input would be read back as a masked brace or `${`, hiding a real
    # brace list from the expander (`cat <U+E003>{/.aws/config,}`), and a
    # stand-in would stop a link named with it from resolving. No real command
    # carries them, so refuse rather than guess.
    if _PRIVATE_USE.search(cmd):
        return cmd
    if read := _substitution_read_secret(cmd, workspace):
        return read

    tokens = _lex_command(cmd)

    # Brace expansion is as static as the globs checked below:
    # `cat ~/.{aws,x}/config` reads ~/.aws/config. Only unquoted braces expand,
    # so quoted and escaped ones are masked first (`cat ~/.{a,\\}}ws/config`
    # reads ~/.aws/config, `-d '{"a":1,"b":2}'` expands nothing). The mask is a
    # heuristic that bash can fool (a comment started after `)`, a quote nested
    # in `${...}`), so it never decides anything on its own: a secret-path hit
    # in any reading blocks, and a word over the expansion budget in any reading
    # blocks when a reader could print it. A wrong mask can only over-block.
    masked = _mask_quoted_braces(cmd)
    readings = [masked]
    if masked != cmd:
        # shlex shares the scanner's blind spots, so also read the command with
        # its quote characters removed.
        readings += [cmd, re.sub(r"['\"\\]", "", cmd)]
    from ._secret_reach import word_names_a_path

    has_reader = _may_read_files(tokens)
    for reading in readings:
        for token in _lex_command(reading):
            if "{" not in token:
                continue
            try:
                variants = _brace_expand(token)
            except ValueError:
                # Nothing here can print a file, and the word names no path.
                # Any command can still open a path it is given as an operand
                # (`curl -T ~/.{a..z}w{a..z}/config`), so a path-shaped word is
                # refused whatever runs it. Brace alternatives count too:
                # `{x0,...,.env}` is not path-shaped as a whole, but `.env` is.
                if not (
                    has_reader
                    or word_names_a_path(
                        token,
                        lambda s: _is_secret_path(s.translate(_UNMASK), workspace),
                    )
                ):
                    continue
                return token.translate(_UNMASK)  # unchecked: never fail open
            for variant in variants:
                if variant == token:
                    continue
                variant = variant.translate(_UNMASK)
                # A parameter written in the word may expand to nothing, so
                # also read the variant without it (`${Q,HOME}$HOME/.aws/c`).
                for spelling in dict.fromkeys((variant, _PARAMETER.sub("", variant))):
                    # An option carries its path after '=' (`--key=~/.{aws,x}/c`).
                    value = (
                        spelling.split("=", 1)[-1]
                        if spelling.startswith("-")
                        else spelling
                    )
                    if value and (
                        _is_secret_path(value, workspace)
                        or _links_to_secret(value, workspace)
                    ):
                        return token.translate(_UNMASK)

    for operand, is_operand, after_option in _shell_words(tokens):
        token = operand.strip("'\"")
        # Option flags: check a value carried after '='
        # (`python script.py --aws_key=~/.aws/credentials`).
        if token.startswith("-"):
            if "=" in token:
                value = token.split("=", 1)[1].strip("'\"")
                if value and _is_secret_path(value, workspace):
                    return value
                linked = operand.split("=", 1)[1]
                if _links_to_secret(linked, workspace):
                    return linked
            # A short option can carry a dash-named value without a separator
            # (`ssh -F-notes`, `xargs -a-notes`), including after other
            # switches in a cluster (`xargs -ra-notes`, `tar -xf-notes`).
            # Each dash after the leading alphanumerics starts a candidate;
            # `-la` has none, so it never becomes an unrelated file name `a`.
            # Consecutive switches (`-ab-c`) still check `-c`: fail closed.
            # Checked even after the '=' split above: the file name itself can
            # contain '=' (`xargs -ra-notes=backup`).
            if not is_operand and (cluster := _SHORT_CLUSTER.match(operand)):
                linked = cluster.group(1)
                if _links_to_secret(linked, workspace):
                    return linked
            # After `--` or a redirect, a leading dash is part of a file name.
            if not is_operand:
                # A separate option value can name a file
                # (`openssl base64 -in -notes`). `ls -notes` is a flag
                # cluster, so only a word after an option is checked.
                if after_option and _links_to_secret(operand, workspace):
                    return operand
                continue
        # A bare name can be a link too (`cat notes.txt`), so check links
        # before the path-shape heuristic below.
        if _links_to_secret(operand, workspace):
            return operand
        # Skip command names (heuristic: no path separators and no home marker)
        if (
            "/" not in token
            and "~" not in token
            and "$HOME" not in token
            and "${HOME}" not in token
            and not token.startswith(".")
        ):
            continue
        if _is_secret_path(token, workspace):
            return token

    from ..util.workspace import current_workspace
    from ._secret_reach import find_secret_reach

    try:
        base = workspace or current_workspace()
    except OSError:
        base = None  # the process cwd was removed; keep the lexical scan

    # Words are dequoted, so `grep -r 'a{1,3}'` and `grep -r a{1,3}` look alike
    # but differ in argv. Check the literal reading and the expanded ones. The
    # reach scan refuses an over-budget word only when a reader could print it.
    passes = [(cmd, lambda word: [word])]
    passes += [(reading, _brace_expand_masked) for reading in readings]
    for text, expand in passes:
        if hit := find_secret_reach(
            text,
            _is_secret_path,
            _normalize_path_token,
            links_to_secret=lambda path: _spelling_links_to_secret(path, base),
            workspace=base,
            brace_expand=expand,
        ):
            return hit.translate(_UNMASK)
    return None


def _read_paths_from_tool_use(tool_use: "ToolUse") -> list[str]:
    """Extract read-tool paths from the production ToolUse layout.

    Markdown ``read <path>`` stores the path in ``args``; native/tool-format
    calls store it in ``kwargs["path"]``; a markdown code-block may list one
    path per line in ``content``. Tests that stuff the path into ``content``
    still work as the last fallback.
    """
    kwargs = getattr(tool_use, "kwargs", None)
    if kwargs and kwargs.get("path"):
        return [kwargs["path"]]
    args = getattr(tool_use, "args", None)
    if args:
        return [" ".join(args)]
    content = (getattr(tool_use, "content", None) or "").strip()
    if content:
        return [
            line.strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    return []


def _read_secret_path_reason(
    tool_use: "ToolUse",
    preview: str | None = None,
) -> str | None:
    """Return the block reason if a ``read`` call references a secret path.

    Shared by the TOOL_CONFIRM hook (for callers that do route ``read``
    through the confirmation chain) and the TOOL_EXECUTE_PRE seam, so the two
    cannot drift apart.

    A relative target is anchored exactly where ``read`` resolves it: the
    configured read root if set, otherwise the live session workspace
    (``resolve_in_workspace``), which follows a CLI ``cd``. The workspace a
    caller passes to ``ToolUse.execute`` is the initial session workspace, not
    the live one, so it is not used as the anchor.
    """
    path_candidates = _read_paths_from_tool_use(tool_use)
    if preview:
        path_candidates = path_candidates or [
            line.strip()
            for line in preview.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    from ..tools.read import _configured_read_root
    from ..util.workspace import current_workspace

    for path_arg in path_candidates:
        # read expands ~, not shell variables or substitutions. Check its
        # literal spelling too: work$/../.ssh/config still reaches ~/.ssh.
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            read_root, _ = _configured_read_root()
            base = read_root if read_root is not None else current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
            # Keep symlink/.. ordering: collapsing .. before realpath can
            # check a different file than read's Path.resolve() opens.
        except (OSError, ValueError, RuntimeError):
            # A bad relative operand must not hide a later absolute secret
            # in a batch (e.g. when the process cwd has been deleted).
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: read tool references {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _patch_many_secret_path_reason(
    tool_use: "ToolUse", preview: str | None = None
) -> str | None:
    """Return the block reason if a ``patch_many`` call writes a secret path.

    Uses the tool's public targets accessor, so the paths checked are exactly
    the ones the call would write, whichever of the three input shapes it uses.
    """
    from ..tools.base import ToolUse
    from ..tools.patch_many import get_patch_many_targets

    # execute_with_confirmation previews the canonical editable payload. MCP
    # previews serialized kwargs instead; in that case inspect the actual call.
    if preview is not None and preview.lstrip().startswith("=== PATH: "):
        tool_use = ToolUse("patch_many", [], preview)
    for resolve_symlinks in (False, True):
        for path, _ in (
            get_patch_many_targets(tool_use, resolve_symlinks=resolve_symlinks) or []
        ):
            if _is_secret_path(str(path)):
                return (
                    f"Secret path access blocked: patch_many writes {str(path)!r}. "
                    "Use a dedicated secrets manager or explicit user approval."
                )
    return None


# Tools whose target is a single path argument (see ``tools.base.get_path``).
_FILE_PATH_TOOLS: tuple[str, ...] = (
    "save",
    "append",
    "patch",
    "morph",
    "hashline_edit",
)

# ipython helper confirmation rewrites a ``rag_index(...)`` cell as tool="rag"
# with the cell as content. Native function-subtoolspec calls use rag.rag_index.
_RAG_INDEX_TOOLS: tuple[str, ...] = (
    "rag",
    "rag.rag_index",
)


def _file_tool_paths(tool_use: "ToolUse") -> list[str]:
    """Every spelling of the target a save/append/patch/morph call may write."""
    candidates: list[str] = []
    kwargs = getattr(tool_use, "kwargs", None) or {}
    if kwargs.get("path"):
        candidates.append(str(kwargs["path"]))
    args = getattr(tool_use, "args", None)
    if args:
        fn = " ".join(args)
        if fn.startswith(("save ", "append ", "patch ")):
            fn = fn.split(" ", 1)[1]
        candidates.append(fn)
    return [c for c in candidates if c.strip()]


def _file_tool_secret_path_reason(tool_use: "ToolUse") -> str | None:
    """Return the block reason if a file tool targets a secret path.

    Checked before the tool runs: ``patch`` reads the file and ``morph``
    uploads it before any confirmation, so a later check would be too late.

    A relative target is anchored at the live session workspace, which is
    exactly what these tools use (``resolve_in_workspace``) and which follows
    a CLI ``cd``. The workspace a caller passes to ``ToolUse.execute`` is the
    initial session workspace, not the live one, so it is not used here.
    """
    from ..util.workspace import current_workspace

    for path_arg in _file_tool_paths(tool_use):
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            base = current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
            # Do not abspath/normpath here: realpath must follow symlinks
            # before interpreting .., just like resolve_in_workspace().
        except (OSError, ValueError, RuntimeError):
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: {tool_use.tool} targets {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _rag_index_call_paths(code: str) -> tuple[list[str], bool] | None:
    """Return ``(literal_paths, has_non_literal)`` if *code* is a rag_index call.

    Matches the confirmation payload ipython builds for a registered helper: a
    single call statement. Every path argument is classified rather than
    filtered, so a call shape the parser does not understand cannot silently
    skip the check — callers must treat ``has_non_literal`` as unverifiable
    rather than as "no paths to check".
    """
    if not code.strip():
        return None
    try:
        body = ast.parse(code.strip(), mode="exec").body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        return None
    call = body[0].value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr
    else:
        return None
    if name != "rag_index":
        return None
    literals: list[str] = []
    non_literal = False
    # ``*paths`` is the only path parameter; ``path``/``paths`` keywords are
    # accepted defensively so a signature change cannot reopen the gap.
    values = list(call.args) + [
        kw.value for kw in call.keywords if kw.arg in ("path", "paths")
    ]
    for arg in values:
        elements: list[ast.expr] = [arg]
        if isinstance(arg, ast.Starred):
            inner = arg.value
            if isinstance(inner, (ast.List, ast.Tuple)):
                elements = list(inner.elts)
            else:
                non_literal = True
                continue
        for element in elements:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                literals.append(element.value)
            else:
                non_literal = True
    return literals, non_literal


def _rag_index_paths(
    tool_use: "ToolUse", preview: str | None = None
) -> tuple[list[str], bool]:
    """Collect the paths a ``rag_index`` call would index.

    Returns ``(paths, unverifiable)``. ``rag_index()`` with no paths indexes
    ``"."`` (see ``tools.rag.rag_index``); that default applies only to an
    actual index call, never to ``rag_search`` and friends.
    """
    paths: list[str] = []
    unverifiable = False
    code = (getattr(tool_use, "content", None) or preview or "").strip()
    parsed = _rag_index_call_paths(code)
    if parsed is not None:
        literals, unverifiable = parsed
        paths.extend(literals)
    kwargs = getattr(tool_use, "kwargs", None) or {}
    for key in ("path", "paths"):
        value = kwargs.get(key)
        if not value:
            continue
        if isinstance(value, str):
            paths.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str):
                    paths.append(item)
                else:
                    unverifiable = True
        else:
            unverifiable = True
    # Native rag.rag_index puts the indexed paths in args.
    native = getattr(tool_use, "tool", None) == "rag.rag_index"
    if native:
        for arg in getattr(tool_use, "args", None) or []:
            if isinstance(arg, str) and arg.strip():
                paths.append(arg)
            elif arg:
                unverifiable = True
    if not paths and not unverifiable and (parsed is not None or native):
        paths.append(".")
    return paths, unverifiable


def _rag_index_secret_path_reason(
    tool_use: "ToolUse", preview: str | None = None
) -> str | None:
    """Return the block reason if ``rag_index`` would read a secret path.

    ipython confirmation rewrites a ``rag_index(...)`` cell as ``tool="rag"``
    with the cell as content, so --no-confirm + enforce still sees the call.
    ``rag_search`` / ``rag_status`` / ``rag_index_conversations`` are not
    this check; they do not take source paths to index.

    A path argument that is not a literal cannot be verified, so enforce mode
    refuses it instead of letting a dynamic expression (f-string, concatenation,
    starred variable) index an unchecked directory.
    """
    from ..util.workspace import current_workspace

    paths, unverifiable = _rag_index_paths(tool_use, preview)
    if unverifiable:
        return (
            "rag_index target is not a literal path, so guardrails cannot "
            "verify it in enforce mode. Pass an explicit path or get user approval."
        )
    for path_arg in paths:
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            base = current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
        except (OSError, ValueError, RuntimeError):
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: rag_index references {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _shell_text_block_reason(
    cmd: str, subject: str, workspace: Path | None = None
) -> str | None:
    """Return the block reason for shell text, or None if it is allowed.

    The one rule set for anything that ends up in a shell: ``shell`` commands,
    and the text ``tmux`` hands to one (``new-session`` commands, ``send-keys``).
    ``subject`` names the source in the message.
    """
    from ..tools.shell_validation import is_denylisted  # local import for speed

    denied, reason, matched = is_denylisted(cmd)
    if denied:
        block_reason = f"Destructive shell command blocked: {reason}"
        if matched:
            block_reason += f" (matched: {matched!r})"
        return block_reason

    from ._credential_output import credential_output_reason

    credential_reason = credential_output_reason(cmd)
    if credential_reason:
        return credential_reason
    secret = _find_secret_path_in_cmd(cmd, workspace)
    if secret:
        return (
            f"Secret path access blocked: {subject} references {secret!r}. "
            "Use a dedicated secrets manager or explicit user approval."
        )
    return None


def _tmux_block_reason(tool_use: "ToolUse") -> str | None:
    """Return the block reason if a ``tmux`` call runs a disallowed shell text.

    ``tmux`` starts shells (``new-session``) and types into them
    (``send-keys``), so it would otherwise bypass every rule that polices the
    ``shell`` tool. The operations come from the tool's public accessor.
    """
    from ..tools.tmux import (
        get_tmux_key_text,
        get_tmux_operations,
        get_tmux_pane_cwd,
    )

    for verb, arguments in get_tmux_operations(tool_use) or []:
        directory: Path | None
        if verb == "new-session":
            # new_session passes this workspace explicitly via tmux's -c option;
            # the server process cwd may belong to a different conversation.
            from ..util.workspace import current_workspace

            text = arguments
            try:
                directory = current_workspace()
            except OSError:
                directory = None
        elif verb == "send-keys":
            parts = arguments.split(maxsplit=1)
            text = get_tmux_key_text(parts[1]) if len(parts) > 1 else ""
            directory = get_tmux_pane_cwd(parts[0]) if parts else None
        else:
            continue
        # This is a snapshot, not shell emulation: a preceding cd or dynamic
        # shell code can still change how later input resolves paths.
        reason = _shell_text_block_reason(text.strip(), f"tmux {verb}", directory)
        if reason:
            return reason
    return None


# ---------------------------------------------------------------------------
# Mode helpers
# ---------------------------------------------------------------------------

_GUARDRAILS_MODE_ENV = "GPTME_GUARDRAILS"
_VALID_MODES = {"shadow", "enforce", "off"}


def _get_mode() -> str:
    """Read the guardrail mode from the environment (default: shadow)."""
    raw = os.environ.get(_GUARDRAILS_MODE_ENV, "shadow").strip().lower()
    if raw not in _VALID_MODES:
        logger.warning(
            f"Unknown GPTME_GUARDRAILS mode {raw!r}, defaulting to 'shadow'. "
            f"Valid modes: {', '.join(sorted(_VALID_MODES))}"
        )
        return "shadow"
    return raw


# ---------------------------------------------------------------------------
# The guardrail hook
# ---------------------------------------------------------------------------


def guardrail_hook(
    tool_use: "ToolUse",
    preview: str | None = None,
    workspace: Path | None = None,
) -> ConfirmationResult | None:
    """Deterministic pre-execution guardrail hook (TOOL_CONFIRM, priority 200).

    In shadow mode (default) — logs what would be blocked but returns ``None``
    to fall through to the next hook (no behavior change).

    In enforce mode — returns ``ConfirmationResult.skip(reason)`` to prevent
    the tool from running.

    In off mode — returns ``None`` always (hook is a no-op).
    """
    mode = _get_mode()
    if mode == "off":
        return None

    try:
        block_reason = _tool_block_reason(tool_use, preview, workspace)
    except Exception:
        # The hook registry logs and skips a raising hook, which would let the
        # call through. A policy that cannot evaluate a call must not allow it.
        logger.exception("Guardrail check failed")
        block_reason = "guardrail check failed internally (fail closed)"

    if block_reason is None:
        return None  # Allow — fall through to next hook

    if mode == "shadow":
        logger.warning("Guardrail (shadow): would block — %s", block_reason)
        return None  # Shadow mode: log but don't actually block

    # Enforce mode — policy_block_message logs the block once at WARNING
    message = f"Blocked by guardrail: {block_reason}"
    if tool_use.tool == "shell":
        from ..tools.shell_validation import format_denial  # fmt: skip

        message = format_denial(message)
    return ConfirmationResult.skip(policy_block_message("guardrail", message).content)


def _tool_block_reason(
    tool_use: "ToolUse", preview: str | None, workspace: Path | None
) -> str | None:
    block_reason: str | None = None

    if tool_use.tool == "shell":
        cmd = (preview or tool_use.preview_content or "").strip()
        if cmd:
            block_reason = _shell_text_block_reason(cmd, "shell command", workspace)

    elif tool_use.tool == "read":
        # Not dead code: reads dispatched by ToolUse.execute() are policed at
        # the TOOL_EXECUTE_PRE seam, but direct executors (the in-process MCP
        # server) call tool.execute() themselves and dispatch TOOL_CONFIRM.
        # Dropping this branch would silently reopen that MCP gap.
        block_reason = _read_secret_path_reason(tool_use, preview)

    elif tool_use.tool == "patch_many":
        block_reason = _patch_many_secret_path_reason(tool_use, preview)

    elif tool_use.tool == "tmux":
        block_reason = _tmux_block_reason(tool_use)

    elif tool_use.tool in _FILE_PATH_TOOLS:
        block_reason = _file_tool_secret_path_reason(tool_use)

    elif tool_use.tool in _RAG_INDEX_TOOLS:
        block_reason = _rag_index_secret_path_reason(tool_use, preview)

    return block_reason


def guardrail_pre_hook(
    data: ToolExecutePreData,
) -> Generator[Message | StopPropagation, None, None]:
    """TOOL_EXECUTE_PRE hook: deny secret-path file tool calls and disallowed ``tmux`` shell text.

    ``read`` is read-only and never calls ``execute_with_confirmation()``, so
    the confirmation chain cannot see it. Blocking here keeps that no-prompt
    guarantee: nothing in this path can ask for consent, and in shadow/off
    modes it does not block at all. A denial is reported to the model by
    ``ToolUse.execute`` as the call's result.

    ``patch_many`` and ``tmux`` are checked here too, through their public
    structured-input accessors: one secret-path target denies the whole
    (atomic) ``patch_many`` call, and ``tmux`` ``new-session``/``send-keys``
    text gets the same rules as the ``shell`` tool. ``save``, ``append``,
    ``patch`` and ``morph`` targets are checked here, before the tool can read
    or upload the file. ``rag`` / ``rag.rag_index`` catch a native
    ``rag_index`` of a secret path (ipython helper confirmation is the
    TOOL_CONFIRM branch).

    These are literal-input policies, not a sandbox for arbitrary programs.
    """
    mode = _get_mode()
    if mode == "off":  # pragma: no cover - register() skips registration
        return

    tool_use = data.tool_use
    if tool_use is None or tool_use.tool not in (
        "read",
        "patch_many",
        "tmux",
        *_FILE_PATH_TOOLS,
        *_RAG_INDEX_TOOLS,
    ):
        return

    try:
        if tool_use.tool == "read":
            block_reason = _read_secret_path_reason(tool_use)
        elif tool_use.tool in _FILE_PATH_TOOLS:
            block_reason = _file_tool_secret_path_reason(tool_use)
        elif tool_use.tool == "patch_many":
            block_reason = _patch_many_secret_path_reason(tool_use)
        elif tool_use.tool in _RAG_INDEX_TOOLS:
            block_reason = _rag_index_secret_path_reason(tool_use)
        else:
            block_reason = _tmux_block_reason(tool_use)
    except Exception:
        # The registry logs and skips a raising hook, which would allow the call.
        logger.exception("Guardrail check failed")
        block_reason = "guardrail check failed internally (fail closed)"
    if block_reason is None:
        return

    if mode == "shadow":
        logger.warning("Guardrail (shadow): would block — %s", block_reason)
        return

    data.deny(
        policy_block_message(
            "guardrail", f"Blocked by guardrail: {block_reason}"
        ).content
    )
    return
    yield  # make generator (hook protocol shape; the registry always iterates)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def is_guardrail_active() -> bool:
    """True when a guardrail hook is registered and enabled in the registry.

    The guardrail registers under one name at two seams: TOOL_CONFIRM for the
    tools that route through ``execute_with_confirmation()``, and
    TOOL_EXECUTE_PRE for ``read``. Both are gated by ``HOOK_ALLOWLIST`` and
    ``disable_hook``, so this answers whether *any* guardrail enforcement is
    live rather than assuming a particular hook type.
    """
    from . import HookType, get_hooks

    return any(
        h.name == "guardrails" and h.enabled
        for hook_type in (HookType.TOOL_CONFIRM, HookType.TOOL_EXECUTE_PRE)
        for h in get_hooks(hook_type)
    )


def register() -> None:
    """Register the guardrail hooks with the hook registry."""
    from . import HookType, register_hook

    mode = _get_mode()
    if mode == "off":
        logger.debug("Guardrail hook disabled (GPTME_GUARDRAILS=off)")
        return

    register_hook(
        name="guardrails",
        hook_type=HookType.TOOL_CONFIRM,
        func=guardrail_hook,
        priority=200,  # above server_confirm (100) and cli_confirm (0)
        enabled=True,
    )
    # read never reaches TOOL_CONFIRM, so its secret-path policy lives on the
    # central pre-execution seam instead. patch_many and tmux are checked at
    # both seams: MCP dispatches only TOOL_CONFIRM, and patch_many edits must
    # be checked again using the canonical confirmation payload.
    register_hook(
        name="guardrails",
        hook_type=HookType.TOOL_EXECUTE_PRE,
        func=guardrail_pre_hook,
        priority=200,  # before anomaly_watchdog (150) and auto snapshots (90)
        enabled=True,
    )
    logger.debug(f"Registered guardrail hooks (mode={mode})")
