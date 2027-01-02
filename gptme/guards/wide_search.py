"""Rule: don't search the whole disk, a home folder or a large repository.

``find / -name x`` reads every directory on the machine to answer a question
that a narrower lookup answers in a second. It often outlives the tool call and
keeps loading the disk after the agent has moved on.

Denied when the search starts at ``/``, ``/Users``, ``/home`` or a home folder
(also as ``.`` after ``cd ~``, in ``ssh host '...'`` and in ``bash -c '...'``):

* ``find``, ``fd``, ``tree`` and ``rg`` without a depth limit of 3 or less
* ``grep -r`` and ``ls -R``
* ``du``, unless ``timeout`` ends it within 30 seconds: what fills a disk is a
  fair question, and there is no index to ask

Also denied: ``grep -r`` from the top of a large git repository, where it reads
virtualenvs, submodules, ``.git`` and ignored logs too. In a repository with
112,000 files it took 23 seconds, ``git grep`` and ``rg`` under one.

This is about a slow habit, not about safety, so what the rule cannot read it
allows. Ported from gptme-contrib's ``wide-search-guard.py``.
"""

from __future__ import annotations

import itertools
import os
import posixpath
import re
from typing import TYPE_CHECKING, NamedTuple

from .shell import (
    _KEYWORDS,
    WRAPPERS,
    Op,
    Stdin,
    _cluster_ends_with_value_option,
    strip_wrappers,
    tokenize,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

RULE = "wide-search"

MAX_DEPTH = 3
MAX_DU_SECONDS = 30
BIG_INDEX = 2_000_000  # bytes of .git/index, about 20,000 files
_MAX_NESTING = 3  # bash -c inside ssh inside ...

_HOME_RE = re.compile(r"/(?:Users|home)/[^/]+")
_REMOTE_HOME = "/home/~"  # stands for the unknown home folder behind ssh
_SUBSTITUTED = "$(...)"  # stands for a process substitution, `<(...)`

REASON = (
    "Blocked: `{cmd}` searches {root}, which can take minutes and loads the disk. "
    "Name the folders it is likely in (`fd name ~/code ~/Downloads`) or list the top "
    f"levels first (`find ~ -maxdepth 2`, up to {MAX_DEPTH}). In a repository use "
    "`git ls-files '*name*'` or `git grep`, for a program `command -v`, for disk use "
    f"`df -h` or `timeout {MAX_DU_SECONDS} du ...`. If none of these fit, ask the user "
    "where to look."
)
REPO_REASON = (
    "Blocked: `{cmd}` reads everything under {root}, a large repository, with its "
    "virtualenvs, submodules, .git and ignored logs. `git grep -n pattern` (tracked "
    "files) or `rg pattern .` (new files too) take about a second. For ignored files, "
    "name the file or folder."
)

# Options that take a separate argument, per program, from their --help.
_VALUES: dict[str, frozenset[str]] = {
    "grep": frozenset(
        "-e -f -m -A -B -C -d -D --regexp --file --max-count --after-context "
        "--before-context --context --directories --devices --include --exclude "
        "--exclude-from --exclude-dir --label --binary-files --group-separator".split()
    ),
    "rg": frozenset(
        "-e -f -g -t -T -m -A -B -C -j -M -d -r -E --regexp --file --glob --iglob "
        "--type --type-not --type-add --type-clear --max-count --after-context "
        "--before-context --context --threads --max-columns --max-depth --maxdepth "
        "--replace --encoding --sort --sortr --max-filesize --max-bytes --ignore-file "
        "--pre --pre-glob --engine --dfa-size-limit --regex-size-limit --color "
        "--colors --context-separator --field-context-separator --path-separator "
        "--field-match-separator --hostname-bin --hyperlink-format --generate "
        "--in --in0".split()
    ),
    "fd": frozenset(
        "-t -e -E -S -d -c -j -o -C --type --extension --exclude --size --max-depth "
        "--maxdepth --min-depth --exact-depth --color --threads --owner --max-results "
        "--changed-within --changed-before --ignore-file --ignore-contain --and "
        "--batch-size --path-separator --search-path --base-directory --format".split()
    ),
    "du": frozenset(
        "-d -t -B -I -X --max-depth --threshold --block-size --exclude --exclude-from "
        "--files0-from --time-style".split()
    ),
    "ls": frozenset(
        "-I -w -T --ignore --hide --width --tabsize --block-size --format --sort "
        "--time --time-style --indicator-style --quoting-style".split()
    ),
    "tree": frozenset(
        "-L -I -P -o -H -T --filelimit --gitfile --infofile --charset --sort "
        "--timefmt --hintro --houtro --compress --scheme --authority".split()
    ),
}
_FIND_RUNS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
# Their folders come from a file.
_LISTED = frozenset({"--in", "--in0", "--files0-from"})
_SSH_VALUES = frozenset(f"-{c}" for c in "BbcDEeFIiJLlmOoPpQRSWw")
_DEPTH = {
    "rg": ("-d", "--max-depth", "--maxdepth"),
    "fd": ("-d", "--max-depth", "--maxdepth", "--exact-depth"),
    "tree": ("-L",),
}
_NAMES = {
    "gfind": "find",
    "fdfind": "fd",
    "gdu": "du",
    "gls": "ls",
    "egrep": "grep",
    "fgrep": "grep",
    "ggrep": "grep",
}
_CHDIR = {"env": ("-C", "--chdir"), "sudo": ("-D", "--chdir")}
_OPENERS = frozenset({"{", "if", "while", "until", "for", "select", "case"})
_CLOSERS = frozenset({"}", "fi", "done", "esac"})
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "fish"})
_SCREEN_RE = re.compile(r"find|fd|rg|grep|du|ls|tree")
_SECONDS = {"m": 60, "h": 3600, "d": 86400}


class _Group(NamedTuple):
    """``( ... )``, ``{ ...; }``, ``if ... fi`` and the like, while it is open."""

    kind: str  # what opened it
    shell: tuple[int, ...]  # around it
    piped: bool
    sure: bool  # it runs: not a function, and not after `||`
    words: list[str]  # of the command that `(` cuts in two


def _commands(
    tokens: Sequence[str],
) -> Iterator[tuple[tuple[int, ...], bool, bool | None, list[str]]]:
    """``(shell, reads a pipe, moves, words)`` of each simple command.

    A shell is a number for each group around the command, outermost first, and
    one for the branch of an ``if`` or ``case``. *moves* says whether a ``cd`` here
    moves that shell: not from a pipeline or the background, and None after ``||``.
    For the word that closes a group: whether a ``cd`` in it moves the shell around.
    """
    ids = itertools.count()
    shell: tuple[int, ...] = ()
    groups: list[_Group] = []
    words: list[str] = []
    piped = maybe = function = False
    previous: str | None = None
    for token in [*tokens, Op(";")]:
        if not isinstance(token, Op):
            words.append(token)
            previous = None
            continue
        if token == "(" and words[-1:] != ["in"]:
            if previous != ";;":  # else it is part of a `case` pattern
                groups.append(_Group("(", shell, piped, True, words))
                shell += (next(ids),)
                words, piped = [], False
            previous = token
            continue
        opened = False
        for word in words:
            if word in _OPENERS:
                sure = opened or not (maybe or function)
                groups.append(_Group(word, shell, piped and not opened, sure, []))
                shell += (next(ids), next(ids))
                opened, function = True, False
            elif word in ("else", "elif"):
                shell = (*shell[:-1], next(ids))
            elif word not in _KEYWORDS:
                break
        kind = groups[-1].kind if groups else ""
        apart = token in ("|", "|&", "&")
        if words and words[0] in _CLOSERS:
            if kind not in ("", "("):
                group = groups.pop()
                stays = group.piped or apart
                surely = group.sure and kind == "{"
                yield shell, False, False if stays else surely or None, words[:1]
                shell = group.shell
                kind = groups[-1].kind if groups else ""
        elif words and not (token == ")" and kind == "case"):
            reads = piped or any(group.piped for group in groups)
            moves = None if maybe and not opened else True
            yield shell, reads, False if apart or piped and not opened else moves, words
        words, piped, maybe = [], token in ("|", "|&"), token == "||"
        if token == ")" and kind == "case":
            shell = (*shell[:-1], next(ids))
        elif token == ")" and kind == "(":
            _, shell, piped, _, words = groups.pop()
            # `name()` starts a function; anything else goes on after `<(...)`.
            if words and previous == "(":
                words, function = [], True
            elif words:
                words = [*words, _SUBSTITUTED]
        previous = token


def _unwrap(words: list[str]) -> tuple[list[str], float | None]:
    """The command behind its wrappers, and its ``timeout`` in seconds."""
    args = strip_wrappers(words)
    before = words[: len(words) - len(args)]
    names = [posixpath.basename(w) for w in before]
    if (
        "xargs" in names  # its folders come from the pipe
        or any(  # another folder
            name in names and any(w.startswith(options) for w in before)
            for name, options in _CHDIR.items()
        )
        or ("command" in names and any(re.match(r"-p?[vV]$", w) for w in before))
    ):
        return [], None
    if "timeout" not in names:
        return args, None
    i = names.index("timeout") + 1
    while i < len(before) and before[i].startswith("-"):
        takes = WRAPPERS["timeout"][0]
        cluster = _cluster_ends_with_value_option(before[i], takes)
        i += 2 if before[i] in takes or cluster else 1
    duration = "".join(before[i : i + 1])
    unit = _SECONDS.get(duration[-1:], 1)
    try:
        return args, float(duration.rstrip("smhd")) * unit or None  # 0 is no limit
    except ValueError:
        return args, 0  # not known, such as $LIMIT: take it as short


def _resolve(path: str, cwd: str | None, home: str) -> str | None:
    """Absolute folder a path argument starts from, or None when it isn't known."""
    path = re.sub(r"^(?:~|\$HOME|\$\{HOME\})(?=/|$)", lambda _: home, path)
    path = re.sub(r"(?:^|(?<=/))\*{1,2}$", "", path) or (
        "/" if path.startswith("/") else "."
    )
    if "$" in path or "`" in path or (not path.startswith("/") and cwd is None):
        return None
    return "/" + posixpath.normpath(posixpath.join(cwd or "/", path)).lstrip("/")


def _options(prog: str, args: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Positional arguments, and options with their values ("" when they take none)."""
    positional: list[str] = []
    options: list[tuple[str, str]] = []
    takes = _VALUES[prog]
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        if a == "--":
            positional += args[i:]
            break
        if prog == "fd" and a in ("-x", "-X", "--exec", "--exec-batch"):
            break  # the rest is the command to run
        if a.startswith("--"):
            name, eq, value = a.partition("=")
            if not eq and name in takes and i < len(args):
                value = args[i]
                i += 1
            options.append((name, value))
        elif a.startswith("-") and len(a) > 1:
            for j, ch in enumerate(a[1:], start=1):
                if f"-{ch}" in takes:
                    value = a[j + 1 :]
                    if not value and i < len(args):
                        value = args[i]
                        i += 1
                    options.append((f"-{ch}", value))
                    break
                options.append((f"-{ch}", ""))
        else:
            positional.append(a)
    return positional, options


def _shallow(values: list[str]) -> bool:
    return any(v.isdecimal() and int(v) <= MAX_DEPTH for v in values)


def _roots(prog: str, args: list[str], reads_stdin: bool) -> list[str]:
    """Where an unlimited recursive search starts; empty when it is not one."""
    if prog == "find":
        while args and re.fullmatch(r"-(?:[HLPEXxds]+|O\d?)", args[0]):
            args = args[1:]
        end = next(
            (i for i, a in enumerate(args) if a[0:1] in ("-", "(", "!")), len(args)
        )
        runs = next((i for i, a in enumerate(args) if a in _FIND_RUNS), len(args))
        depth = [v for a, v in zip(args[:runs], args[1:]) if a == "-maxdepth"]
        return [] if _shallow(depth) else args[:end] or ["."]

    positional, options = _options(prog, args)
    names = {name for name, _ in options}
    if _shallow([v for name, v in options if name in _DEPTH.get(prog, ())]):
        return []
    if prog == "ls":
        return (positional or ["."]) if names & {"-R", "--recursive"} else []
    if names & _LISTED:
        return []
    if prog in ("du", "tree"):
        return positional or ["."]
    if prog == "fd":
        roots = [v for name, v in options if name == "--search-path"]
        based = [v for name, v in options if name in ("-C", "--base-directory")]
        base = based[-1] if based else ""
        return [
            root if root.startswith(("/", "~", "$")) else posixpath.join(base, root)
            for root in roots or positional[1:] or ["."]
        ]
    if prog == "grep" and not (
        names & {"-r", "-R", "--recursive", "--dereference-recursive"}
        or {("-d", "recurse"), ("--directories", "recurse")} & set(options)
    ):
        return []
    if not names & {"-e", "-f", "--regexp", "--file", "--files"}:
        positional = positional[1:]  # the pattern
    if prog == "rg" and reads_stdin and not positional:
        return []
    return positional or ["."]


def _broad_name(path: str, home: str) -> str | None:
    if path in ("/", "/System/Volumes/Data"):
        return "the whole disk"
    if path in ("/Users", "/home"):
        return "every home folder"
    # In a container /home/app is often the project: a home is a folder next to the
    # user's own, and one that is itself a repository is searched like any other.
    # So is a home at the top of the disk, such as Heroku's /app.
    beside = posixpath.dirname(path) in ("/Users", posixpath.dirname(home))
    own = path == home and posixpath.dirname(home) != "/"
    if path == "/root" or own or (beside and _HOME_RE.fullmatch(path)):
        here = home != _REMOTE_HOME
        in_git = here and os.path.exists(os.path.join(path, ".git"))
        return None if in_git else "the home folder"
    return None


def _is_big_repo(path: str) -> bool:
    """True for the top folder of a git repository or worktree with a large index."""
    git = os.path.join(path, ".git")
    try:
        if os.path.isfile(git):  # a linked worktree or submodule
            with open(git, encoding="utf-8") as f:
                git = os.path.join(path, f.read(4096).partition("gitdir:")[2].strip())
        return os.path.getsize(os.path.join(git, "index")) >= BIG_INDEX
    except (OSError, ValueError):
        return False


def _script(args: list[str], fed: str | None) -> str | None:
    """What a shell runs: its ``-c``, or the heredoc *fed* to it."""
    i, flags = 0, ""
    while i < len(args) and args[i][:1] in ("-", "+") and args[i] != "--":
        option = args[i]
        i += 1
        if option in ("--rcfile", "--init-file"):
            i += 1
        elif not option.startswith("--"):
            flags += option
            i += option.count("o") + option.count("O")  # each names a shell option
    rest = [a for a in args[i:] if a != "--"]
    if "c" in flags:
        return rest[0] if rest else None
    return fed if "s" in flags or not rest else None


def _remote(args: list[str]) -> str:
    """What ssh runs on the other host. It reads options on both sides of the host."""
    i, host = 0, False
    while i < len(args) and (args[i].startswith("-") or not host):
        a = args[i]
        if not a.startswith("-"):
            host = True
        elif a in _SSH_VALUES or _cluster_ends_with_value_option(a, _SSH_VALUES):
            i += 1
        i += 1
    return " ".join(args[i:])


def _find_wide(
    command: str,
    cwd: str | None,
    home: str,
    outer: float | None = None,
    level: int = 0,
    from_stdin: bool = False,
) -> str | None:
    """Why the first search that is too wide is denied.

    *outer* is the ``timeout`` in seconds around the shell that runs *command*,
    and *from_stdin* says that the shell reads it from its input.
    """
    if level > _MAX_NESTING:
        return None
    tokens = tokenize(command, keep_stdin=True)
    if tokens is None:
        return None
    fed: str | None = None  # the heredoc that reaches this command
    # A cd in a subshell ends with it.
    folders: dict[tuple[int, ...], str | None] = {(): cwd}
    for shell, piped, moves, words in _commands(tokens):
        cwd = next(
            folders[shell[:n]]
            for n in range(len(shell), -1, -1)
            if shell[:n] in folders
        )
        if words[0] in _CLOSERS:
            group = shell[:-1]
            if moves is not False and any(f[: len(group)] == group for f in folders):
                folders[group[:-1]] = cwd if moves else None
            continue
        own = [w for w in words if isinstance(w, Stdin)]
        fed = own[-1] if own else fed if piped else None
        args, limit = _unwrap([w for w in words if not isinstance(w, Stdin)])
        if not args:
            continue
        limit = min((x for x in (limit, outer) if x is not None), default=None)
        head = posixpath.basename(args[0])
        prog, rest = _NAMES.get(head, head), args[1:]
        if prog in ("cd", "pushd", "popd") and moves is not True:
            folders[shell] = cwd if moves is False else None
        elif prog == "popd":
            folders[shell] = None
        elif prog in ("cd", "pushd"):
            where = [a for a in rest if not a.startswith("-") or a == "-"]
            to = where[0] if where else "~" if prog == "cd" else "-"
            folders[shell] = None if to == "-" else _resolve(to, cwd, home)
        elif prog in _SHELLS:
            script = _script(rest, fed)
            if script and (
                hit := _find_wide(script, cwd, home, limit, level + 1, script is fed)
            ):
                return hit
        elif prog == "ssh":
            remote = _remote(rest)
            run = strip_wrappers(remote.split())
            shell_there = not run or posixpath.basename(run[0]) in _SHELLS
            if fed and shell_there and _script(run[1:], fed) is fed:
                remote = fed  # the heredoc is the script, not data
            # A timeout around ssh ends ssh, not what it started on the other host.
            if hit := _find_wide(
                remote, _REMOTE_HOME, _REMOTE_HOME, None, level + 1, remote is fed
            ):
                return hit
        elif prog in _VALUES or prog == "find":
            if rest[:1] in (["--version"], ["--help"]):
                continue
            if prog == "du" and limit is not None and limit <= MAX_DU_SECONDS:
                continue
            cmd = " ".join(args)[:80]
            for root in _roots(prog, rest, piped or bool(own) or from_stdin):
                path = _resolve(root, cwd, home)
                if path is None:
                    continue
                if name := _broad_name(path, home):
                    return REASON.format(cmd=cmd, root=name)
                if prog == "grep" and home != _REMOTE_HOME and _is_big_repo(path):
                    return REPO_REASON.format(cmd=cmd, root=path)
    return None


def detect(command: str, cwd: str | None = None, home: str | None = None) -> str | None:
    """Return a deny reason if *command* searches far more than it needs to."""
    if not _SCREEN_RE.search(command.translate(str.maketrans("", "", "'\"\\\n"))):
        return None
    home = posixpath.normpath(home or os.path.expanduser("~"))
    try:
        return _find_wide(command, cwd, home)
    except RecursionError:  # substitutions nested very deep
        return None
