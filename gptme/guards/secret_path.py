"""Secret-path detection rule for ``gptme.guards`` and ``gptme.hooks.guardrails``.

Moved from :mod:`gptme.hooks.guardrails` so every harness shares the same
secret-path shell command checks without importing ``gptme.hooks`` or
``gptme.tools``.
"""

from __future__ import annotations

import functools
import glob
import os
import re
import shlex
import sys
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import unquote, urlsplit

if TYPE_CHECKING:
    from collections.abc import Iterator

from ._bash_parse import _split_lines
from ._secret_reach import find_secret_reach

RULE = "secret-path"

# Where gptme keeps its own logins inside its config directory. ``auth``,
# ``oauth`` and ``mcp-oauth`` hold one token file per account or server.
GPTME_LOGIN_FILES = (
    "config.toml",
    "config.local.toml",
    "config.runtime.toml",
    "credentials.toml",
)
GPTME_LOGIN_DIRS = ("credentials", "auth", "oauth", "mcp-oauth")
_GPTME_CONFIG_DIR = "~/.config/gptme"
# Folders in there that hold the user's own notes, which gptme edits when asked to
# remember or forget something. Everything else in the config directory stays
# secret, so that a login file added later is covered without being listed.
_GPTME_NOTE_DIRS = ("memory", "lessons", "skills")
# What can lead out of a folder again: ``..``, a glob that matches it, or text
# only the shell knows the value of.
_MAY_LEAVE_FOLDER = re.compile(r"\.\.|\.[*?]|[$`{\[(\\]")
# The only commands that may use a note folder: they stay with the files they are
# given. A list of the others (``cd``, ``git -C``, ``xargs``, ``env -C``) is never
# complete, because each has more names (``/usr/lib/git-core/git``, ``hub``).
_NOTE_COMMANDS = frozenset(
    "cat cp cut echo egrep fgrep find grep head ls mkdir mv printf rg rm sed sort"
    " stat tail tee touch tr true uniq wc".split()
)
# Options of these that run a program, read file names from a file, set a variable
# or follow links found inside a folder.
_LEAVING_OPTION = {
    # --dereference, --link, --symbolic-link, --target-directory
    "cp": re.compile(r"-[A-Za-z]*[LHlst]|--[dlst]"),
    "find": re.compile(r"-(?:exec|ok|files0-from|[LH]|follow)"),
    "grep": re.compile(r"-[A-Za-z0-9]*R|--der"),  # --dereference-recursive
    "mv": re.compile(r"-[A-Za-z]*t|--t"),  # --target-directory
    "printf": re.compile(r"-v"),  # sets a variable, also ``HOME``
    "rg": re.compile(r"-[A-Za-z0-9.]*L|--(?:(?:pre|hostname-bin)(?:=|$)|follow)"),
    "sort": re.compile(r"--[cf]"),  # --compress-program, --files0-from
    "wc": re.compile(r"--f"),  # --files0-from
}
_LEAVING_OPTION["egrep"] = _LEAVING_OPTION["fgrep"] = _LEAVING_OPTION["grep"]
# ``sed`` can run programs too (``1e cmd``, ``s/a/b/e``), so only plain scripts.
_PLAIN_SED_OPTION = re.compile(r"-[nEr]*(?:i\S*)?")
_PLAIN_SED_SCRIPT = re.compile(
    r"(?:\d+(?:,\d+)?|/[^/\n]*/)?"
    r"(?:[dp]|s(?P<sep>[/|#,])(?:(?!(?P=sep)).)*(?P=sep)(?:(?!(?P=sep)).)*(?P=sep)[gIip\d]*)"
)
_HEREDOC = re.compile(
    r"(?<!<)<<(-)?[ \t]*(['\"]?)(\w+)\2(?=[\s;&|>])([^\n]*)\n(?:.*\n)*?(?(1)\t*)\3(?=\n|\Z)"
)
_MAX_GLOB_CANDIDATES = 2000
# Silences errors at the very end of a command; its ``2`` is no operand.
_STDERR_AT_END = re.compile(r"[ \t]2>(?:/dev/null|&1)\s*\Z")
_REDIRECTIONS = frozenset({">", ">>", "<", ">&", "<&", "&>", "&>>", ">|", "<<<"})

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
    "~/.pgpass",
    "~/.my.cnf",
    "~/.vault-token",
    "~/.claude/.credentials.json",
    "~/.codex/auth.json",
    "~/.config/gh",  # gh stores oauth_token in hosts.yml without a keyring
    "~/.config/hub",
    "~/.cargo/credentials.toml",
    "~/.cargo/credentials",
    # Agent login tokens: only the file, the directory also holds settings.
    "~/.grok/auth.json",
    _GPTME_CONFIG_DIR,
    "~/.local/share/gptme/server-token",
    # macOS keeps what goes through ``gptme.dirs`` in one folder of its own.
    "~/Library/Application Support/gptme/server-token",
    "~/Library/Application Support/gptme/mcp-oauth",
)

# Agent CLIs that keep a login file under a directory an environment variable can
# move: (variable, credential file or directory in it). The default spellings are in
# ``_SECRET_HOME_DIRS``.
_AGENT_CREDENTIAL_ENV: tuple[tuple[str, str], ...] = (
    ("CLAUDE_CONFIG_DIR", ".credentials.json"),
    ("CODEX_HOME", "auth.json"),
    ("XDG_CONFIG_HOME", "gptme"),
    ("XDG_DATA_HOME", "gptme/server-token"),
)


# Result of ``_agent_credential_files`` shared by every spelling check of one
# scan (see ``_credential_files_scoped``); ``None`` outside a scan.
_credential_files_scan: ContextVar[list[str] | None] = ContextVar(
    "_credential_files_scan", default=None
)

_F = TypeVar("_F", bound=Callable[..., object])


def _credential_files_scoped(func: _F) -> _F:
    """Compute ``_agent_credential_files`` once per call of ``func``.

    A scan checks thousands of spellings, and each lookup costs a ``realpath``
    per file. The list is not kept past the call: the environment, the cwd and
    the symlinks it resolves can all change between two tool calls.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if _credential_files_scan.get() is not None:
            return func(*args, **kwargs)
        token = _credential_files_scan.set(_agent_credential_files())
        try:
            return func(*args, **kwargs)
        finally:
            _credential_files_scan.reset(token)

    return wrapper  # type: ignore[return-value]


def _agent_credential_files() -> list[str]:
    """Login files of agent CLIs, at the directory the environment points them to.

    The variables in ``_AGENT_CREDENTIAL_ENV`` move the file, so the default entries
    alone leave the login file of a relocated profile readable. Claude ignores
    relative config dirs; Codex resolves them against the process cwd, not the
    tool workspace. Each file is listed as spelled, ``..``-collapsed and
    symlink-resolved, because targets are compared in their resolved form too.
    """
    scanned = _credential_files_scan.get()
    if scanned is not None:
        return scanned
    files: list[str] = []
    for var, name in _AGENT_CREDENTIAL_ENV:
        raw = os.environ.get(var, "")
        if var.startswith("XDG_"):
            raw = raw.strip()  # as ``gptme.dirs`` reads them
        if not raw:
            continue
        directory = os.path.expanduser(raw)
        if var == "CODEX_HOME" and not os.path.isabs(directory):
            try:
                directory = os.path.join(os.getcwd(), directory)
            except OSError:
                continue  # no relative home can be resolved from a deleted cwd
        if os.path.isabs(directory):
            path = os.path.join(directory, name)
            for spelling in (path, os.path.abspath(path), os.path.realpath(path)):
                if spelling not in files:
                    files.append(spelling)
    return files


# True while judging code that could leave a note folder by a path the guard does
# not see (``cd ~/.config/gptme/memory && cat ../config.toml``).
_note_dirs_secret: ContextVar[bool] = ContextVar("_note_dirs_secret", default=False)


@contextmanager
def note_dirs_secret(secret: bool = True) -> Iterator[None]:
    """Treat gptme's note folders like the rest of its config directory."""
    token = _note_dirs_secret.set(_note_dirs_secret.get() or secret)
    try:
        yield
    finally:
        _note_dirs_secret.reset(token)


def _command_may_leave_folder(cmd: str, cwd: Path | None = None) -> bool:
    """Whether ``cmd`` could lead from a note folder to the logins next to it.

    Quotes are dropped first, because ``"."./config.toml`` is ``../config.toml``.
    """
    text = re.sub(r"\$(?:HOME|XDG_CONFIG_HOME)\b", "", re.sub(r"['\"]", "", cmd))
    text = re.sub(r"\$\{(?:HOME|XDG_CONFIG_HOME)\}", "", text)
    return bool(_MAY_LEAVE_FOLDER.search(text)) or not _only_note_commands(cmd, cwd)


def _shell_tokens(text: str) -> list[str]:
    """Words and operators of ``text``; raises ``ValueError`` on an open quote."""
    lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|<>\n")
    lexer.whitespace = " \t"
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def _only_note_commands(cmd: str, cwd: Path | None = None) -> bool:
    """Whether ``cmd`` runs nothing but ``_NOTE_COMMANDS``; False if in doubt."""
    try:
        while heredoc := _HEREDOC.search(cmd):
            # Raise if the ``<<`` is quoted, or a quote after it goes past the line.
            _shell_tokens(cmd[: heredoc.start()])
            _shell_tokens(heredoc[4])
            cmd = cmd[: heredoc.start()] + heredoc[4] + cmd[heredoc.end() :]
        while stderr := _STDERR_AT_END.search(cmd):
            _shell_tokens(cmd[: stderr.start()])  # raises if it is in quotes
            cmd = cmd[: stderr.start()]
        if re.search(r"(?:^|[\s;&|<>])#", cmd):
            return False  # quotes in a comment would hide the lines after it
        if re.search(r"(['\"])[;&|<>\n]*\1", cmd):
            return False  # a quoted ``;`` would look like the end of a command
        tokens = _shell_tokens(cmd)
    except ValueError:
        return False
    words: list[str] = []
    names: list[str] = []
    after_redirection = False
    for token in [*tokens, "\n"]:
        if token in _REDIRECTIONS:
            if not words or after_redirection:
                return False
            after_redirection = True
        elif not token.strip(";&|\n"):  # the end of a command
            if words and not _is_note_command(words, cwd):
                return False
            names += words[:1]
            words, after_redirection = [], False
        elif token.strip(";&|<>\n") == "":
            return False  # an operator not known here
        else:  # also the file redirected to
            words.append(token)
            after_redirection = False
    # What ``cp`` and ``mv`` put somewhere can only be checked once it is there, so
    # no other command may run with them.
    return len(names) < 2 or not {"cp", "mv"}.intersection(names)


def _is_note_command(words: list[str], cwd: Path | None = None) -> bool:
    name, *args = words
    if name not in _NOTE_COMMANDS:
        return False
    if name == "sed":
        options = [arg for arg in args if arg.startswith("-")]
        script = next((arg for arg in args if not arg.startswith("-")), "")
        return all(map(_PLAIN_SED_OPTION.fullmatch, options)) and bool(
            _PLAIN_SED_SCRIPT.fullmatch(script)
        )
    leaving = _LEAVING_OPTION.get(name)
    if leaving and any(map(leaving.match, args)):
        return False
    if name in ("cp", "mv"):
        # After ``--`` a word like ``-up`` is a file, and with POSIXLY_CORRECT set
        # also after the first file.
        operands = args
        while operands and operands[0][:1] == "-" and operands[0] not in ("-", "--"):
            operands = operands[1:]
        if operands[:1] == ["--"]:
            operands = operands[1:]
        return all(_is_plain_source(source, cwd) for source in operands[:-1])
    return True


def _is_plain_source(source: str, cwd: Path | None) -> bool:
    """Whether ``source`` names only regular files, not links or folders.

    A link moved into a note folder, or copied out of one, gives a login a name
    the guard does not know. False too for a file that does not exist yet, and for
    a glob or ``~+``: what they stand for depends on the shell's own state.
    """
    expanded = os.path.expandvars(os.path.expanduser(source))
    if glob.has_magic(source) or expanded.startswith("~"):
        return False
    try:
        base = str(cwd if cwd is not None else _default_workspace())
    except OSError:
        return False  # the process cwd was removed
    files = [
        path
        for path in {os.path.join(base, source), os.path.join(base, expanded)}
        if os.path.lexists(path)
    ]
    return bool(files) and all(
        os.path.isfile(path) and not os.path.islink(path) for path in files
    )


def _glob_candidates(pattern: str) -> list[str] | None:
    """Every path the glob ``pattern`` could stand for; None if there are too many.

    A part with a glob counts as matching the whole folder, hidden names too:
    what it really matches depends on the shell's options.
    """
    paths = ["/"]
    for part in Path(pattern).parts[1:]:
        if part == "**":
            return None  # any depth with ``globstar``
        if not glob.has_magic(part):
            paths = [os.path.join(path, part) for path in paths]
            continue
        found: list[str] = []
        for path in paths:
            try:
                with os.scandir(path) as entries:
                    found += (entry.path for entry in entries)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                return None
            if len(found) > _MAX_GLOB_CANDIDATES:
                return None
        paths = found
    return paths


def _is_gptme_note(expanded: str, config_dir: str) -> bool:
    """Whether ``expanded`` is one of the user's notes in gptme's ``config_dir``.

    False for a link to a secret, also where ``config_dir`` or the login in it is a
    link itself: the target has another name, which no other rule knows.
    """
    if _note_dirs_secret.get():
        return False
    folders = [os.path.join(config_dir, name) for name in _GPTME_NOTE_DIRS]
    if not any(_path_has_prefix(expanded, folder) for folder in folders):
        return False
    paths = [expanded]
    if glob.has_magic(expanded):
        candidates = _glob_candidates(expanded)
        if candidates is None:
            return False
        paths += candidates
    return all(_is_note_target(path, config_dir) for path in paths)


def _is_note_target(expanded: str, config_dir: str) -> bool:
    """Whether a path in a note folder does not lead to a secret through a link."""
    try:
        resolved = os.path.realpath(expanded)
        if resolved == expanded:
            return True  # no link on the path
        real_dir = os.path.realpath(config_dir)
        others = [
            os.path.realpath(os.path.join(real_dir, name))
            for name in os.listdir(real_dir)
            if name.casefold() not in _GPTME_NOTE_DIRS
        ]
    except (OSError, ValueError):
        return False
    if any(_path_has_prefix(resolved, other) for other in others):
        return False
    if _path_has_prefix(resolved, real_dir):
        return any(
            _path_has_prefix(resolved, os.path.join(real_dir, name))
            for name in _GPTME_NOTE_DIRS
        )
    return not _is_secret_spelling(resolved, exempt_under=str(Path.home()))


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
# Statistics under /proc and /sys: counters, limits and a program's name or file.
# Whole paths, so ``/proc/1/environ``, ``cmdline``, ``fd``, ``root``, globs and
# ``..`` stay refused. The process is often a shell variable (``/proc/$pid/io``),
# which the reader-reach scan drops if it is unset.
#
# Nothing here can change anything when written, because the guard cannot tell
# a write (``tee``, ``cp``, ``sed -i``, ``ln -s`` then ``>``) from a read. So
# ``oom_score_adj`` and ``comm`` (the process name) are out, and so are the
# counters a write resets (``memory.peak``, ``memory.max_usage_in_bytes``). In a
# control group only files known to be read-only are let through
# (:data:`_CGROUP_READ_ONLY_FILE`). A directory is not let through either: after ``cd /sys/fs/cgroup`` a bare ``echo 1 > cgroup.kill``
# names no path the guard could check.
_STATISTICS_FILE = re.compile(
    r"/proc/(?:cpuinfo|diskstats|filesystems|loadavg|meminfo|swaps|uptime|version"
    r"|vmstat|pressure/(?:cpu|io|memory))"
    r"|/proc/(?:(?:\d+|self|\$\w+|\$\{\w+\})/)?"
    r"(?:cgroup|exe|io|limits|oom_score|schedstat|stat|statm|status)"
    r"|/sys/fs/cgroup(?:/(?!\.\.?(?:/|\Z))[\w.@:,\\-]+)+",
    re.ASCII,
)
_CGROUP_READ_ONLY_FILE = re.compile(
    r"cgroup\.(?:controllers|events|stat)"
    r"|cpu\.stat|cpuacct\.(?:stat|usage_all)|io\.stat"
    r"|memory\.(?:current|events|events\.local|stat|numa_stat|swap\.current"
    r"|swap\.events|usage_in_bytes)"
    r"|pids\.(?:current|events|peak)"
    r"|blkio\.(?:throttle\.io_service_bytes|throttle\.io_serviced|io_service_bytes"
    r"|io_serviced)",
    re.ASCII,
)


def _is_statistics_file(expanded: str) -> bool:
    """True for a path :data:`_STATISTICS_FILE` names that cannot be written to control.

    A file of a control group is named ``<controller>.<name>``: ``cgroup.kill``,
    ``cgroup.procs`` and ``memory.max`` kill, move or limit processes when written.
    """
    if not _STATISTICS_FILE.fullmatch(expanded):
        return False
    if not expanded.startswith("/sys/fs/cgroup"):
        return True
    name = expanded.rstrip("/").rpartition("/")[2]
    return bool(_CGROUP_READ_ONLY_FILE.fullmatch(name))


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


def _normalize_path_token(path: str, *, decode_file_uri: bool = True) -> str:
    """Normalize file URIs or expand shell paths; collapse no-op separators.

    Shell commands reach this scanner *before* the shell expands them, so a
    literal ``$HOME/.ssh/id_rsa`` token must be treated as the same path as
    ``~/.ssh/id_rsa``. ``os.path.expandvars`` is not sufficient on its own:
    it is a no-op when ``HOME`` is unset, so we also rewrite the two common
    spellings against ``Path.home()``.
    """
    token = path.strip().strip("'\"")
    if decode_file_uri and token.lower().startswith("file:"):
        try:
            uri = urlsplit(token)
        except ValueError:
            return token
        # Any authority may name this machine (its hostname or an address), so
        # check the path whatever the authority says.
        if not uri.path.startswith("/"):
            return token
        # URI paths are literal: decode once, without expanding filenames
        # that happen to contain environment-variable or home syntax.
        token = unquote(uri.path)
    else:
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


def _path_token_interpretations(path: str) -> set[str]:
    literal = _normalize_path_token(path, decode_file_uri=False)
    return {
        path,
        literal,
        _normalize_path_token(path),
        _normalize_path_token(os.path.expandvars(path)),
    }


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
    # URI-aware and filesystem consumers interpret the same token differently.
    # Keep both interpretations: decoding must not replace the literal path.
    expanded = _path_token_interpretations(path)
    root = exempt if exempt is not None else workspace
    exempt_under = str(root) if root is not None else None
    # A quoted shell operand may name a literal '$' rather than an expansion.
    return any(
        _is_secret_spelling(s, exempt_under)
        for token in expanded
        for s in _path_spellings(token, workspace)
    )


def _is_secret_spelling(expanded: str, exempt_under: str | None = None) -> bool:
    for secret_dir in _SECRET_HOME_DIRS:
        prefix = _normalize_path_token(secret_dir)
        if _path_has_prefix(expanded, prefix) and not (
            secret_dir == _GPTME_CONFIG_DIR and _is_gptme_note(expanded, prefix)
        ):
            return True
    for secret_file in _agent_credential_files():
        if _path_has_prefix(expanded, secret_file) and not _is_gptme_note(
            expanded, secret_file
        ):  # the other files in this list have no folders in them
            return True

    for prefix in _SECRET_ABS_PREFIXES:
        normalized = _normalize_path_token(prefix)
        if not _path_has_prefix(expanded, normalized):
            continue
        if _is_statistics_file(expanded):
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
    if basename in _SECRET_LITERAL_NAMES:
        return True
    # gptme's own secrets file, also next to a project's gptme.toml.
    if basename == "config.local.toml":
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
# What a secret name looks like, as globs. :func:`_globs_overlap` decides exactly
# whether a command's glob can match one, so no wildcard spelling needs its own
# rule. Only common ``.env`` qualifiers are listed: with any qualifier, ``*.py``
# would prompt because it matches ``prod.env.py``.
_ENV_QUALIFIERS = (
    "local",
    "production",
    "prod",
    "test",
    "staging",
    "dev",
    "development",
    "secret",
)
_SECRET_NAME_GLOBS: tuple[str, ...] = (
    *_SECRET_LITERAL_NAMES,
    *(f"*{ext}" for ext in _SECRET_EXTENSIONS),
    "*.env",
    *(f"*.env[._-]{qualifier}" for qualifier in _ENV_QUALIFIERS),
)
# Any qualifier (``.env.docker``) counts once the pattern itself supplies part of
# the ``.env`` marker (``.e*docker``, ``*v.qa``).
_ENV_ANY_QUALIFIER_GLOB = "*.env[._-]*"

_TEMPLATE_TAILS = tuple(
    f"{sep}{word}" for sep in "._-" for word in sorted(_ENV_TEMPLATE_WORDS)
)
# Total length after brace expansion; bounds the work on a hostile token.
_GLOB_MAX_LENGTH = 1024

# One pattern element: a set of characters, its complement, or ``*``.
_GlobElement = tuple[str, bool] | None


def _parse_glob(pattern: str) -> list[_GlobElement]:
    """Split a bash glob into elements; ``None`` stands for ``*``."""
    elements: list[_GlobElement] = []
    for part in re.findall(r"\*+|\[[^\]]+\]|.", pattern, re.DOTALL):
        if part[0] == "*":
            elements.append(None)
        elif part == "?":
            elements.append(("", True))
        elif part[0] == "[" and len(part) > 2:
            negated = part[1] in "!^"
            body = part[2:-1] if negated else part[1:-1]
            # Secret names are ASCII, so a range is cut there; ``[a-\uffff]``
            # would otherwise expand to 65k characters.
            chars = re.sub(
                r"(.)-(.)",
                lambda m: "".join(map(chr, range(ord(m[1]), min(ord(m[2]), 127) + 1))),
                body,
                flags=re.DOTALL,
            )
            # ``_is_secret_basename`` ignores case, so ``ID_RS[A]`` counts. A
            # negated class only excludes a letter if it excludes both cases.
            if negated:
                excluded = set(chars)
                chars = "".join(
                    c for c in excluded if {c.lower(), c.upper()} <= excluded
                )
            elements.append((chars.lower(), negated))
        else:
            elements.append((part.lower(), False))
    return elements


def _elements_meet(a: tuple[str, bool], b: tuple[str, bool]) -> bool:
    """Whether some character satisfies both elements."""
    (a_chars, a_not), (b_chars, b_not) = a, b
    if a_not and b_not:
        return True
    if a_not:
        return any(c not in a_chars for c in b_chars)
    if b_not:
        return any(c not in b_chars for c in a_chars)
    return any(c in b_chars for c in a_chars)


def _globs_overlap(
    pattern: list[_GlobElement], name: list[_GlobElement], *, anchor_env: bool = False
) -> bool:
    """Whether some file name matches both ``pattern`` and ``name``.

    A trailing ``*`` in ``pattern`` does not supply a dot: ``log*`` could match
    ``log.pem``, but prompting for every prefix glob is noise (maintainer
    review, 2026-12-23). With ``anchor_env``, ``*`` alone may not supply the
    whole ``.env`` marker of ``name`` (``_ENV_ANY_QUALIFIER_GLOB``).
    """
    last = len(pattern) - 1
    marker = range(1, 5)  # ".env" in "*.env[._-]*"
    seen: set[tuple[int, int, bool]] = set()
    todo = [(0, 0, not anchor_env)]
    while todo:
        state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        i, j, anchored = state
        if i == len(pattern) and j == len(name):
            if anchored:
                return True
            continue
        p = pattern[i] if i < len(pattern) else None
        n = name[j] if j < len(name) else None
        p_star = i < len(pattern) and p is None
        n_star = j < len(name) and n is None
        if p_star:
            todo.append((i + 1, j, anchored))
        if n_star:
            todo.append((i, j + 1, anchored))
        if p_star and n is not None:
            if i != last or n[1] or n[0] != ".":
                todo.append((i, j + 1, anchored))
        elif n_star and p is not None:
            todo.append((i + 1, j, anchored))
        elif p is not None and n is not None and _elements_meet(p, n):
            todo.append((i + 1, j + 1, anchored or j in marker))
    return False


def _brace_expand(pattern: str, limit: int = 64) -> list[str] | None:
    """Expand flat ``{a,b}`` groups; ``None`` if unbalanced or over ``limit``.

    A range (``{a..z}``) becomes ``*``, which covers whatever it expands to.
    """
    out = [re.sub(r"\{[^{},]*\.\.[^{},]*\}", "*", pattern)]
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


@functools.lru_cache(maxsize=512)
def _glob_may_name_secret(pattern: str) -> bool:
    """Whether a slash-free glob or brace pattern can expand to a secret name.

    The shell expands these after validation, so ``cat .env*`` reads ``.env``
    even though the literal token is not a secret name. Two trade-offs keep
    ordinary globs quiet: see :func:`_globs_overlap`.
    """
    if not any(char in pattern for char in "*?[{"):
        return False
    # Bracket forms ``_parse_glob`` cannot read (``[]n]``, ``[[:alpha:]]``,
    # ``[.x.]``, ``[=x=]``) fail closed instead of mis-splitting.
    if re.search(r"\[[!^]?\]|\[:|\[\.[^\]]*\.\]|\[=[^\]]*=\]", pattern):
        return True
    expanded = _brace_expand(pattern)
    if expanded is None or sum(map(len, expanded)) > _GLOB_MAX_LENGTH:
        return True
    for alt in expanded:
        if not any(char in alt for char in "*?["):
            if _is_secret_basename(alt):
                return True
            continue
        # Everything it matches is a template (``*.env.example``).
        if alt.lower().endswith(_TEMPLATE_TAILS):
            continue
        # Maintainer review (2026-12-23): ``e*``, ``en*`` and ``env*`` ask too.
        if re.match(r"(e|en|env)[*?\[]", alt.lower()):
            return True
        elements = _parse_glob(alt)
        if any(
            _globs_overlap(elements, _parse_glob(name)) for name in _SECRET_NAME_GLOBS
        ) or _globs_overlap(
            elements, _parse_glob(_ENV_ANY_QUALIFIER_GLOB), anchor_env=True
        ):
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
        for spelling in _path_token_interpretations(operand)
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


# `dd if=.env`, `curl -d @.env`, `curl -F f=@.env`, `-F 'f=<.env'`: the file name
# sits behind a `key=` and/or a `@`/`<` that makes the program read the file.
_FILE_MARKERS = "@<"
_FILE_KEYS = frozenset({"if", "of"})  # dd's file operands
# `name@file` as curl's `--data-urlencode` reads it, with any name (`q[]@.env`)
# except one with a space, which is prose far more often. The file must be
# path-shaped or a dotfile, so `user@host` and `a@b.com` are not read as files.
_NAMED_FILE = re.compile(r"[^\s=@]+@([/~.$][^@]*)")


def _decorated_files(word: str) -> Iterator[str]:
    """Yield the file names ``word`` can carry behind ``key=``, ``@`` or ``<``.

    Not ``word`` itself. A `;type=...` suffix (curl's form options) is cut off
    from names behind a marker, and both readings are yielded.
    """
    seen = {word}
    pending = [word]
    for _ in range(3):
        nxt: list[str] = []
        for item in pending:
            options = []
            if "=" in item:
                key, value = item.split("=", 1)
                # Only `dd if=`/`of=` reads a bare `key=file`. Elsewhere a `=`
                # is prose, a sed delimiter or a URL query (`?path=/proc/..`),
                # so a path after it is read only behind a `@`/`<` marker.
                if key in _FILE_KEYS or (value and value[0] in _FILE_MARKERS):
                    options.append(value)
            if item[:1] and item[0] in _FILE_MARKERS:
                rest = item[1:].strip("'\"")
                options.extend((rest, rest.split(";", 1)[0]))
            elif named := _NAMED_FILE.fullmatch(item):
                # `curl --data-urlencode name@file`: the marker sits mid-word.
                options.append(named.group(1))
            for option in options:
                if option and option not in seen:
                    seen.add(option)
                    nxt.append(option)
                    yield option
        pending = nxt


def _path_shaped(value: str) -> bool:
    return (
        "/" in value
        or "~" in value
        or "$HOME" in value
        or "${HOME}" in value
        or value.startswith(".")
    )


def _decorated_secret(
    word: str, workspace: Path | None, exempt: Path | None
) -> str | None:
    """The file name behind a ``key=``/``@``/``<`` in ``word`` if it is a secret."""
    for value in _decorated_files(word):
        if _links_to_secret(value, workspace) or (
            _path_shaped(value) and _is_secret_path(value, workspace, exempt)
        ):
            return value
    # `name@notes`: without a path shape only a link shows what it reads.
    name, marker, file = word.partition("@")
    if name and marker and "=" not in name and _links_to_secret(file, workspace):
        return file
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
        # `curl -d@file` is an exempt letter, but `@` and `<` mark a file read.
        # Behind an `-e` they belong to a script (`sed -es@/root/@x@`).
        if word[i] in _FILE_MARKERS:
            if "e" in word[1:i]:
                continue
        elif letter in _SHORT_NON_PATH_OPTIONS:
            continue
        # `/`, `~` and `$` start a path anywhere. A `.` is also a file
        # extension, so it only counts after a short cluster (`-0rta.env`),
        # unless it is unmistakably a path (`./x`) or an env file (`.env*`),
        # which a longer cluster must not hide (`xargs -0prta.env`).
        first = word[i]
        if first in "/~$" + _FILE_MARKERS or (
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


@_credential_files_scoped
def _find_secret_path_in_cmd(
    cmd: str, workspace: Path | None = None, exempt: Path | None = None
) -> str | None:
    """Return the first token in ``cmd`` that looks like a secret path, or None.

    ``workspace`` anchors relative operands; ``exempt`` (default ``workspace``)
    is the directory exempted from broad system prefixes.
    """
    with note_dirs_secret(_command_may_leave_folder(cmd, workspace)):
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

    # A word is judged from this tuple alone, so check each distinct one once.
    for operand, is_operand, after_option in dict.fromkeys(_shell_words(tokens)):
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
                if decorated := _decorated_secret(
                    operand.split("=", 1)[1], workspace, exempt
                ):
                    return decorated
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
                    if (
                        _is_secret_path(value, workspace, exempt)
                        or _links_to_secret(value, workspace)
                        or _decorated_secret(value, workspace, exempt)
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
        if decorated := _decorated_secret(operand, workspace, exempt):
            return decorated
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
        lambda path: _normalize_path_token(path, decode_file_uri=False),
        links_to_secret=lambda path: _spelling_links_to_secret(path, base),
        workspace=base,
    )


@_credential_files_scoped
def reads_secret(cmd: str, cwd: Path | None = None) -> bool:
    """Whether a reader in ``cmd`` reaches a secret file through its operands.

    Narrower than :func:`detect`: a secret name that is only listed (``ls .env``)
    or searched for (``grep .env src``) does not count.
    """
    with note_dirs_secret(_command_may_leave_folder(cmd, cwd)):
        return any(
            find_secret_reach(
                reading,
                lambda path: _is_secret_path(path, cwd, cwd),
                lambda path: _normalize_path_token(path, decode_file_uri=False),
                links_to_secret=lambda path: _spelling_links_to_secret(path, cwd),
                workspace=cwd,
            )
            for reading in _command_readings(cmd)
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
