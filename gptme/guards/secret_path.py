"""Secret-path detection rule for ``gptme.guards`` and ``gptme.hooks.guardrails``.

Moved from :mod:`gptme.hooks.guardrails` so every harness shares the same
secret-path shell command checks without importing ``gptme.hooks`` or
``gptme.tools``.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

from ._secret_reach import find_secret_reach

RULE = "secret-path"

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
    "~/.config/gh",  # gh stores oauth_token in hosts.yml without a keyring
    "~/.config/hub",
    "~/.cargo/credentials.toml",
    "~/.cargo/credentials",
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


def _is_secret_path(
    path: str, workspace: Path | None = None, exempt: Path | None = None
) -> bool:
    """Return True if ``path`` looks like it leads to a secret/credential file.

    ``workspace`` anchors a relative ``path``. The directory exempted from broad
    system prefixes (see :func:`_is_secret_spelling`) is ``exempt`` if given,
    otherwise ``workspace``.
    """
    expanded = _normalize_path_token(path)
    root = exempt if exempt is not None else workspace
    exempt_under = str(root) if root is not None else None
    return any(
        _is_secret_spelling(s, exempt_under)
        for s in _path_spellings(expanded, workspace)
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
        # A filesystem-root workspace would "contain" every path: no exemption.
        if (
            exempt_under
            and exempt_under.strip("/")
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


def _default_workspace() -> Path:
    ws_mod = sys.modules.get("gptme.util.workspace")
    if ws_mod is not None:
        return ws_mod.current_workspace()
    return Path.cwd()


def _spelling_links_to_secret(spelling: str, workspace: Path | None) -> bool:
    try:
        # Resolve the workspace first, so a link on the way to it does not make
        # every word look linked.
        base = os.path.realpath(
            workspace if workspace is not None else _default_workspace()
        )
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


def _substitution_read_secret(
    cmd: str, workspace: Path | None, exempt: Path | None = None
) -> str | None:
    for match in _SUBSTITUTION_READ.finditer(cmd):
        operand = match.group(1)
        try:
            token = shlex.split(operand)[0]
        except (ValueError, IndexError):
            token = operand.strip("'\"")
        if _is_secret_path(token, workspace, exempt) or _links_to_secret(
            token, workspace
        ):
            return operand
    return None


_SHORT_CLUSTER = re.compile(r"-[A-Za-z0-9]+(-.+)\Z", re.DOTALL)


def _substitution_end(cmd: str, index: int) -> int:
    """Return the index of the ``)`` closing a ``$(`` whose body starts at ``index``.

    Quotes, escapes and nested substitutions inside the body are skipped the way
    bash reads them, so ``$(echo ")"; cat x)`` ends after ``cat x``. Returns -1
    when the substitution is never closed.
    """
    depth = 1
    while index < len(cmd):
        char = cmd[index]
        if char == "\\":
            index += 2
        elif char == "'":
            close = cmd.find("'", index + 1)
            if close < 0:
                return -1
            index = close + 1
        elif char == '"':
            index += 1
            while index < len(cmd) and cmd[index] != '"':
                if cmd[index] == "\\":
                    index += 2
                elif cmd.startswith("$(", index):
                    close = _substitution_end(cmd, index + 2)
                    if close < 0:
                        return -1
                    index = close + 1
                else:
                    index += 1
            index += 1
        elif cmd.startswith("$(", index):
            depth += 1
            index += 2
        else:
            depth += {"(": 1, ")": -1}.get(char, 0)
            if depth == 0:
                return index
            index += 1
    return -1


def _substitution_bodies(cmd: str) -> list[str]:
    """Return the bodies of ``$(...)`` and backtick substitutions in ``cmd``.

    They run as commands of their own, so their braces expand too, but the span
    is opaque to the outer scan (a quoted ``"$(cat ~/.{a,b}/x)"`` reads as one
    quoted word). An unclosed ``$(`` yields the rest of the command, so misreading
    one can add a finding but never hide one.
    """
    bodies: list[str] = []
    index = 0
    in_double = False
    while index < len(cmd):
        char = cmd[index]
        if char == "\\":
            index += 2
        elif char == "'" and not in_double:
            # Single-quoted text is literal, so a backtick or ``$(`` inside it
            # starts nothing. An unclosed quote is read as a plain character.
            close = cmd.find("'", index + 1)
            index = close + 1 if close >= 0 else index + 1
        elif char == '"':
            in_double = not in_double
            index += 1
        elif cmd.startswith("$(", index):
            end = _substitution_end(cmd, index + 2)
            if end < 0:
                bodies.append(cmd[index + 2 :])
                break
            bodies.append(cmd[index + 2 : end])
            index = end + 1
        elif char == "`":
            end = index + 1
            while end < len(cmd) and cmd[end] != "`":
                end += 2 if cmd[end] == "\\" else 1
            if end >= len(cmd):
                index += 1
                continue
            bodies.append(cmd[index + 1 : end])
            index = end + 1
        else:
            index += 1
    return bodies


def _find_secret_path_in_cmd(
    cmd: str, workspace: Path | None = None, exempt: Path | None = None
) -> str | None:
    """Return the first token in ``cmd`` that looks like a secret path, or None.

    ``workspace`` anchors relative operands; ``exempt`` (default ``workspace``)
    is the directory exempted from broad system prefixes.

    Brace lists are checked as written and as bash writes them out, so misreading
    one can add a finding but never hide one. Command substitutions are scanned
    the same way, since their braces expand when bash runs them.
    """
    from ._brace_expand import expand_braces

    if secret := _scan_secret_path(cmd, workspace, exempt):
        return secret
    expanded, unverifiable = expand_braces(cmd)
    if unverifiable:
        return unverifiable
    if expanded != cmd:
        if secret := _scan_secret_path(expanded, workspace, exempt):
            return secret
    for body in _substitution_bodies(cmd):
        if secret := _find_secret_path_in_cmd(body, workspace, exempt):
            return secret
    return None


def _scan_secret_path(
    cmd: str, workspace: Path | None, exempt: Path | None
) -> str | None:
    if read := _substitution_read_secret(cmd, workspace, exempt):
        return read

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

    for operand, is_operand, after_option in _shell_words(tokens):
        token = operand.strip("'\"")
        # Option flags: check a value carried after '='
        # (`python script.py --aws_key=~/.aws/credentials`).
        if token.startswith("-"):
            if "=" in token:
                value = token.split("=", 1)[1].strip("'\"")
                if value and _is_secret_path(value, workspace, exempt):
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
        if _is_secret_path(token, workspace, exempt):
            return token

    try:
        base: Path | None = workspace if workspace is not None else _default_workspace()
    except OSError:
        base = None  # the process cwd was removed; keep the lexical scan
    return find_secret_reach(
        cmd,
        lambda path: _is_secret_path(path, workspace, exempt),
        _normalize_path_token,
        links_to_secret=lambda path: _spelling_links_to_secret(path, base),
        workspace=base,
    )


def detect(
    cmd: str,
    cwd: Path | None = None,
    subject: str = "shell command",
    exempt: Path | None = None,
) -> str | None:
    """Return a denial reason if *cmd* references a secret path, else None.

    Relative operands resolve against *cwd*. *exempt* (default *cwd*) is the
    workspace exempted from broad system prefixes such as ``/root``.
    """
    secret = _find_secret_path_in_cmd(cmd, cwd, exempt)
    if not secret:
        return None
    return (
        f"Secret path access blocked: {subject} references {secret!r}. "
        "Use a dedicated secrets manager or explicit user approval."
    )
