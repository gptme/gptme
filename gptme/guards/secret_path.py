"""Secret-path detection rule for ``gptme.guards`` and ``gptme.hooks.guardrails``.

Moved from :mod:`gptme.hooks.guardrails` so every harness shares the same
secret-path shell command checks without importing ``gptme.hooks`` or
``gptme.tools``.
"""

from __future__ import annotations

import fnmatch
import functools
import itertools
import os
import re
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

from ._bash_parse import _split_lines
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

    # Secret file names (basename only to avoid false positives)
    return _is_secret_basename(Path(expanded).name)


def _is_secret_basename(name: str) -> bool:
    """Whether a bare file name is a secret by name alone.

    Shared with the shell allowlist (``shell_validation._token_is_sensitive``)
    so ``cat .env`` is not auto-approved while guardrails would block it.
    """
    basename = name.lower()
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


_SECRET_LITERAL_NAMES = ("id_rsa", "id_ecdsa", "id_ed25519", "id_dsa", "credentials")
# A ``*`` stands for part of a secret name, and which part depends on where it
# sits: the tail after a literal (``cred*`` -> ``credentials``), the head before
# one (``*_rsa`` -> ``id_rsa``), or the middle (``c*ls``). Plus a few fixed
# strings for plain gaps.
_GLOB_NAME_PARTS = (*_SECRET_LITERAL_NAMES, *_SECRET_EXTENSIONS)
# "nv"/"v" finish ``.e*``/``.en*`` to ``.env``; a whole ".env" filler is left
# out so ``test_*.py`` does not become ``test_.env.py``.
_GLOB_FILLER_BASE = {"", "x", ".", "x.", "env", "local", "nv", "v"}
_GLOB_STAR_TAILS: tuple[str, ...] = tuple(
    sorted(_GLOB_FILLER_BASE | {n[i:] for n in _GLOB_NAME_PARTS for i in range(len(n))})
)
_GLOB_STAR_HEADS: tuple[str, ...] = tuple(
    sorted(
        _GLOB_FILLER_BASE
        | {n[:i] for n in _GLOB_NAME_PARTS for i in range(1, len(n) + 1)}
    )
)
_GLOB_STAR_MIDDLES: tuple[str, ...] = tuple(
    sorted(
        _GLOB_FILLER_BASE
        | {
            n[i:j]
            for n in _GLOB_NAME_PARTS
            for i in range(len(n))
            for j in range(i + 1, len(n) + 1)
        }
    )
)
# "env" is spelled out: no other secret name has a "v", so ``.en?`` and
# ``.en[v]`` could not complete to ``.env`` without it.
_GLOB_CHAR_ALPHABET = tuple(
    sorted(set("x" + "".join(_SECRET_LITERAL_NAMES + _SECRET_EXTENSIONS) + "._-env"))
)
_GLOB_MAX_CANDIDATES = 20000
# A wildcard can stand for the *separator* inside an env marker, so the filler
# fragments above cannot complete ``.e*local`` to ``.env.local`` (they contain
# no ``nv.``). Match the pattern against concrete marker-bearing names instead,
# which also handles several wildcards at once (``.e*.l*al``).
_GLOB_ENV_QUALIFIERS = (
    "local",
    "production",
    "prod",
    "test",
    "staging",
    "dev",
    "development",
    "secret",
    "x",
)
_GLOB_ENV_TAILS: tuple[str, ...] = (
    ".env",
    *(
        f"{marker}{qualifier}"
        for marker in (".env.", ".env-", ".env_")
        for qualifier in _GLOB_ENV_QUALIFIERS
    ),
)
_GLOB_ENV_CANONICAL: tuple[str, ...] = tuple(
    f"{prefix}{marker}{qualifier}"
    for marker in (".env.", ".env-", ".env_")
    for prefix in ("", "app", "prod", "dev")
    for qualifier in _GLOB_ENV_QUALIFIERS
)


def _brace_expand(pattern: str, limit: int = 64) -> list[str] | None:
    """Expand flat ``{a,b}`` groups; ``None`` if nested or over ``limit``."""
    out = [pattern]
    while any("{" in p for p in out):
        nxt: list[str] = []
        for p in out:
            m = re.search(r"\{([^{}]*)\}", p)
            if m is None:
                if "{" in p or "}" in p:
                    return None
                nxt.append(p)
                continue
            nxt.extend(p[: m.start()] + alt + p[m.end() :] for alt in m[1].split(","))
        if len(nxt) > limit:
            return None
        out = nxt
    return out


def _glob_can_end_with(pattern: str, suffix: str) -> bool:
    """Whether some string matched by ``pattern`` ends with ``suffix``.

    Walks the pattern backwards: ``*`` absorbs whatever is left, ``?`` matches
    one character, a class matches a member, and a literal run must end with
    the character. A leftover pattern is a free prefix, so it is satisfiable.
    This catches ``prod*.pe?``, where the wildcard stands for the whole file
    stem and the filler fragments above cannot know the stem.
    """
    parts = re.findall(r"\*+|\?|\[[^\]]*\]|[^*?\[]+|\[", pattern)
    index = len(parts) - 1
    pos = len(suffix) - 1
    while pos >= 0:
        if index < 0:
            return False
        part = parts[index]
        if part.startswith("*"):
            return True
        if part == "?":
            pos -= 1
        elif part.startswith("[") and part.endswith("]") and len(part) > 2:
            cls = "[!" + part[2:] if part.startswith("[^") else part
            char = suffix[pos]
            if not (
                fnmatch.fnmatchcase(char, cls) or fnmatch.fnmatchcase(char.upper(), cls)
            ):
                return False
            pos -= 1
        else:
            if part[-1] != suffix[pos]:
                return False
            pos -= 1
            if len(part) > 1:
                parts[index] = part[:-1]
                continue
        index -= 1
    return True


def _glob_anchors_env_marker(pattern: str) -> bool:
    """Whether a literal run beside a wildcard can reach the ``.env`` marker.

    ``.e*r`` and ``.e*docker`` can expand to ``.env`` and ``.env.docker``: the
    literal before the wildcard already ends in the marker or its stem. A
    leading ``e*``/``en*``/``env*`` reaches ``.env`` from the other side.
    ``log*``, ``test_*`` and a bare ``*`` cannot, and prompting for them is
    noise (maintainer review, 2026-12-23).
    """
    runs = re.split(r"[*?\[\]]+", pattern.lower())
    if runs and runs[0] in ("e", "en", "env"):
        return True
    return any(run.endswith((".", ".e", ".en", ".env")) for run in runs[:-1])


@functools.lru_cache(maxsize=512)
def _glob_may_name_secret(pattern: str) -> bool:
    """Whether a slash-free glob or brace pattern can expand to a secret name.

    The shell expands these after validation, so ``cat .env*`` reads ``.env``
    even though the literal token is not a secret name. Candidates are built by
    filling wildcards with fragments of secret names; a pattern too wide to
    enumerate is treated as sensitive. A bare ``*`` stays sensitive: it does
    not match dotfiles, but it does match ``id_rsa`` and ``credentials`` in the
    cwd, so ``cat *`` can print a secret. A *trailing* ``*`` that would have to
    supply a dot to reach a name (``log*`` -> ``log.pem``) is not.
    """
    if not any(char in pattern for char in "*?[{"):
        return False
    # A space is a legal filename character and can come from a quoted segment
    # of a glob (``cat 'prod '*.pe?`` reads ``prod server.pem``). Regex intent
    # is carried by the caller's ``is_pattern`` flag, not by whitespace.
    # Bracket forms the tokenizer below cannot read (``[]n]``, ``[[:alpha:]]``,
    # ``[.x.]``, ``[=x=]``) fail closed instead of mis-splitting.
    if re.search(r"\[[!^]?\]|\[:|\[\.[^\]]*\.\]|\[=[^\]]*=\]", pattern):
        return True
    expanded = _brace_expand(pattern)
    if expanded is None:
        return True
    budget = _GLOB_MAX_CANDIDATES  # shared by every brace alternative
    for alt in expanded:
        # A literal next to a wildcard can already commit the pattern to the
        # ``.env`` marker (``.e*r`` -> ``.env``, ``.e*docker`` ->
        # ``.env.docker``) without any fragment of a full secret name.
        if _glob_anchors_env_marker(alt):
            return True
        # A wildcard may stand for the whole file stem (``prod*.pe?``) or for
        # the separator inside an env marker (``.e*local``); neither shape is
        # reachable by filling wildcards with fragments of secret names.
        # A *trailing* ``*`` matches any suffix, so it would make every
        # ``log*`` look like it could end in a key extension; only trust the
        # suffix test when a literal tail follows the last wildcard.
        # ``.env`` is not in ``_SECRET_EXTENSIONS`` but ends the same family of
        # names (``*nv`` -> ``prod.env``), so test it explicitly.
        if not alt.endswith("*") and any(
            _glob_can_end_with(alt, ext) for ext in (*_SECRET_EXTENSIONS, ".env")
        ):
            return True
        # The leading literal can be the stem of an env file the canonical
        # stems do not know (``staging*v`` -> ``staging.env``, ``st*.local`` ->
        # ``st.env.local``). A trailing ``*`` is left out: ``log*`` would match
        # ``log.env`` and prompt for every ordinary prefix glob.
        if not alt.endswith("*"):
            stem = re.split(r"[*?\[{]", alt, maxsplit=1)[0]
            if any(
                fnmatch.fnmatchcase(f"{stem}{tail}", alt) for tail in _GLOB_ENV_TAILS
            ):
                return True
        # ``fnmatch`` lets ``*`` match a leading dot, unlike bash. Keep the
        # concrete-name check for anchored patterns (``*v.local``) but not for
        # a pattern that is nothing but wildcards (``*``, ``**``).
        if not re.fullmatch(r"\*+", alt) and any(
            fnmatch.fnmatchcase(name, alt) for name in _GLOB_ENV_CANONICAL
        ):
            return True
        # Split into literal runs and wildcard slots.
        parts = re.findall(r"\*+|\?|\[[^\]]*\]|[^*?\[]+|\[", alt)
        slots: list[tuple[str, ...]] = []
        for part_index, part in enumerate(parts):
            if part.startswith("*"):
                slots.append(
                    _GLOB_STAR_HEADS
                    if part_index == 0
                    else _GLOB_STAR_TAILS
                    if part_index == len(parts) - 1
                    else _GLOB_STAR_MIDDLES
                )
            elif part == "?":
                slots.append(_GLOB_CHAR_ALPHABET)
            elif part.startswith("[") and part.endswith("]") and len(part) > 2:
                # Bash negates with ``[^..]`` too; fnmatch only knows ``[!..]``.
                cls = "[!" + part[2:] if part.startswith("[^") else part
                # Case-insensitive: ``_is_secret_basename`` lowercases, so
                # ``ID_RS[A]`` must reach ``id_rsa``.
                chars = [
                    c
                    for c in _GLOB_CHAR_ALPHABET
                    if fnmatch.fnmatchcase(c, cls)
                    or fnmatch.fnmatchcase(c.upper(), cls)
                ]
                if not cls.startswith("[!"):
                    # Members outside the alphabet (``[w]eb.key``) still count.
                    chars.extend(c for c in part[1:-1] if c != "-" and c not in chars)
                slots.append(tuple(chars) or ("x",))
            else:
                slots.append((part,))
        total = 1
        for slot in slots:
            total *= max(len(slot), 1)
            if total > budget:
                return True
        budget -= total
        # ``*``/``?`` at the start never match a leading dot in bash.
        no_dot = alt.startswith(("*", "?"))
        # A trailing ``*`` that has to supply a dot only reaches an extension
        # (``log*`` -> ``log.pem``), which is the false positive the maintainer
        # rejected. A dotless tail (``cred*`` -> ``credentials``) is real.
        trailing_star = bool(parts) and parts[-1].startswith("*")
        for combo in itertools.product(*slots):
            name = "".join(combo)
            if no_dot and name.startswith("."):
                continue
            if trailing_star and combo[-1].startswith("."):
                continue
            if name and _is_secret_basename(name):
                return True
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
# Option letters whose attached value is a pattern, delimiter or replace
# string, not a file: grep/sed -e, xargs -d/-I. Not -i (`ssh -i~/.ssh/key`) and
# not -E (`curl -E./client.pem` reads a client certificate; `xargs -E.env` is
# a false block we accept). Only the letter directly before the value counts:
# `grep -If~/x` is a boolean -I then `-f`, so an earlier exempt letter never
# hides a later one. Fail closed: `grep -ef.env` (a pattern glued to -e) is
# blocked too.
_SHORT_NON_PATH_OPTIONS = frozenset("edI")
_OPTION_LETTER = re.compile(r"[A-Za-z0-9]\Z")


def _attached_short_values(word: str) -> Iterator[str]:
    """Candidate file values glued to a short option or cluster (gptme#5954).

    The option's arity is unknown, so every plausible split is a candidate:
    `-a.env` (value right after the first letter), and `-ra.env` (value after
    a cluster). A value must be path-shaped, as in the spaced form, where
    `xargs -a prod.env` is a bare name that only a link check can flag: this
    keeps `curl -oserver.key out` from reading as `.key`.
    """
    glued = ""
    for i in range(2, len(word)):
        # `word[1:i]` must be option letters. Check only the letter this step
        # adds and slice only on a match: re-checking the prefix and slicing
        # the rest at every index was quadratic in the word (gptme#6842).
        letter = word[i - 1]
        if not _OPTION_LETTER.match(letter):
            break
        if letter in _SHORT_NON_PATH_OPTIONS:
            continue
        # `/`, `~` and `$` start a path anywhere. A `.` is also a file
        # extension, so it only counts after a short cluster (`-0rta.env`),
        # unless it is unmistakably a path (`./x`) or an env file (`.env*`),
        # which a longer cluster must not hide (`xargs -0prta.env`).
        first = word[i]
        if first in "/~$" or (
            first == "."
            and (
                i <= 5 or word.startswith("./", i) or word[i : i + 4].lower() == ".env"
            )
        ):
            yield word[i:]
        elif i == 2 and "/" in word[2:]:
            glued = word[2:]
    # The whole remainder after the first letter (`-asub/.env`) comes last: in a
    # cluster it is a run of switches plus the path, so a real split names the
    # file the command opens (`-rnHf~/.ssh/id_rsa` -> `~/.ssh/id_rsa`).
    if glued:
        yield glued


def _command_readings(cmd: str) -> list[str]:
    """``cmd`` as written, plus its readings with line continuations joined.

    ``shlex`` keeps a backslash-newline inside the word: ``cat .env\\`` plus a
    newline lexes to ``".env\\ncat"``, so the raw text alone hides the name. But
    no join is right everywhere (quotes, heredocs, comments ending in a
    backslash), so each one is scanned *in addition to* the original. A wrong
    join can then only add a match, never hide one. ``_split_lines`` drops what
    it takes for a comment, which the plain replacement keeps.
    """
    if "\\\n" not in cmd:
        return [cmd]
    joined = (cmd.replace("\\\n", ""), "\n".join(_split_lines(cmd)))
    return list(dict.fromkeys((cmd, *joined)))


def _find_secret_path_in_cmd(
    cmd: str, workspace: Path | None = None, exempt: Path | None = None
) -> str | None:
    """Return the first token in ``cmd`` that looks like a secret path, or None.

    ``workspace`` anchors relative operands; ``exempt`` (default ``workspace``)
    is the directory exempted from broad system prefixes.
    """
    for reading in _command_readings(cmd):
        if secret := _scan_for_secret_path(reading, workspace, exempt):
            return secret
    return None


def _scan_for_secret_path(
    cmd: str, workspace: Path | None, exempt: Path | None
) -> str | None:
    """Scan one reading of a command (see :func:`_command_readings`)."""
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
            # The plain attached form reads the file the same way as the
            # spaced one (`xargs -a.env`, `grep -f.env`, gptme#5954).
            if not is_operand and token.startswith("-") and not token.startswith("--"):
                for value in _attached_short_values(token):
                    if _is_secret_path(value, workspace, exempt) or _links_to_secret(
                        value, workspace
                    ):
                        return value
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
