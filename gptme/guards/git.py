"""Rules for git commands that lose or sweep up other sessions' work.

Ported from gptme-contrib's ``shared-checkout-git-guard.py``.

* **Shared checkouts** (``git config safety.sharedCheckout true``): whole-tree
  operations are denied.
* **Any repo**: broad staging (``add -A``/``-u``/``.``, ``commit -a``) is denied,
  except in a repo with no commits yet, or with
  ``git config safety.allowBroadStaging true``.
* **Any repo with linked worktrees**: writes to the shared stash stack are denied.

``cd``/``pushd`` are followed; a directory that cannot be determined
(``cd "$DIR"``) fails closed where a rule applies.

Repo-env (``GIT_DIR`` / ``GIT_WORK_TREE``) is taken from the inherited
environment, a prefix assignment on the git command, ``env``/``--git-dir``,
or an unconditional literal ``export NAME=/path``. Conditional, name-only,
unresolvable, backgrounded, or already-exported bare assignments are not
modelled: a later destructive git command is denied as unverifiable.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .shell import WRAPPERS, Op, tokenize

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

SHARED_CHECKOUT = "git-shared-checkout"
BROAD_STAGING = "git-broad-staging"
STASH_STACK = "git-shared-stash"
UNPARSED = "git-unverifiable"

# Stands for a directory the guard cannot determine from the command text
# (``cd "$DIR"``, ``git -C "$(...)"``). Destructive commands there are denied.
UNKNOWN_DIR = Path("<unresolvable>")

# Paths that mean "the whole tree" to add/checkout/restore/reset.
_WHOLE_TREE = {".", "./", ":/", ":", "*"}
# Leading words that run the rest of the command as a program, and shell
# keywords that can precede a command (`if true; then git ...; fi`).
# name -> (options that take an argument, positionals before the command).
_WRAPPERS: dict[str, tuple[frozenset[str], int]] = {
    **WRAPPERS,
    "chrt": (
        frozenset(
            {"-T", "-P", "-D", "--sched-runtime", "--sched-period", "--sched-deadline"}
        ),
        1,
    ),
    "taskset": (frozenset(), 1),
}
# Wrapper options that change the directory the wrapped command runs in.
_CHDIR_OPTS = {"env": ("-C", "--chdir"), "sudo": ("-D", "--chdir")}
_ENV_UNSET_OPTS = ("-u", "--unset")
_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_KEYWORDS = {"if", "then", "elif", "else", "while", "until", "do", "!", "{"}
_QUOTING = str.maketrans("", "", "'\"\\")


_REPO_ENV = ("GIT_DIR", "GIT_WORK_TREE")


def _query_env() -> dict[str, str]:
    """Environment for the guard's own git queries, which name their repo."""
    drop = (*_REPO_ENV, "GIT_COMMON_DIR")
    return {k: v for k, v in os.environ.items() if k not in drop}


def _git_dir_marker(start: Path) -> Path | None:
    """The ``.git`` entry (dir or worktree file) or git metadata dir for *start*."""
    if (start / "HEAD").is_file() and (
        (start / "objects").is_dir() or (start / "commondir").is_file()
    ):
        return start
    for directory in (start, *start.parents):
        dot_git = directory / ".git"
        if dot_git.exists():
            return dot_git
    return None


def _existing(path: Path) -> Path:
    """*path*, or its nearest existing parent (a `cd` target not created yet)."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def shares_stash_stack(cwd: Path) -> bool:
    """True when *cwd* is in a repo whose ``refs/stash`` other worktrees share."""
    dot_git = _git_dir_marker(cwd)
    if dot_git is None:
        return False
    try:
        if (dot_git / "commondir").is_file():
            # ``--git-dir`` / ``GIT_DIR`` pointed at a linked worktree's
            # metadata dir (``.../.git/worktrees/name``): stash lives in the
            # common dir, same as every other worktree.
            return True
        if dot_git.is_file():  # a linked worktree
            return "/worktrees/" in dot_git.read_text(errors="replace")
        linked = dot_git / "worktrees"
        return linked.is_dir() and any(linked.iterdir())
    except OSError:
        return True  # can't tell: fail closed


def is_shared_checkout(cwd: Path) -> bool:
    """True when the repo at *cwd* opted in with ``safety.sharedCheckout``."""
    import subprocess  # lazy: most commands never ask git

    if _git_dir_marker(cwd) is None:
        return False
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(_existing(cwd)),
                "config",
                "--bool",
                "safety.sharedCheckout",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=_query_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return True  # inside a repo but can't read its config: fail closed
    if result.returncode == 1:  # the key is unset
        return False
    return result.returncode != 0 or result.stdout.strip() == "true"


def broad_staging_guarded(cwd: Path) -> bool:
    """True when broad staging at *cwd* should be denied.

    That is any repo, except one with no commits yet (``git init && git add .``
    is the initial import) or one that set ``safety.allowBroadStaging true``.
    """
    import subprocess  # lazy: most commands never ask git

    if _git_dir_marker(cwd) is None:
        return False
    where = str(_existing(cwd))
    try:
        opt_out = subprocess.run(
            ["git", "-C", where, "config", "--bool", "safety.allowBroadStaging"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=_query_env(),
        )
        # Any commit reachable from any ref (HEAD included)? A corrupt or
        # dangling ref makes this fail, which must not read as "no commits".
        commits = subprocess.run(
            ["git", "-C", where, "rev-list", "-n", "1", "--all"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=_query_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return True  # inside a repo but can't ask git: fail closed
    if opt_out.returncode == 0 and opt_out.stdout.strip() == "true":
        return False
    no_commits = commits.returncode == 0 and not commits.stdout.strip()
    return not no_commits


def broad_staging_allowed(cwd: Path) -> bool:
    """Explicit config opt-out, including for a repo not created on disk yet."""
    import subprocess

    try:
        result = subprocess.run(
            [
                "git",
                f"--git-dir={cwd / '.git'}",
                "config",
                "--bool",
                "safety.allowBroadStaging",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=_query_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and result.stdout.strip() == "true"


def autostash_enabled(cwd: Path, subcommand: str) -> bool:
    """Whether a plain ``pull``/``rebase``/``merge`` at *cwd* would autostash.

    Reads the effective config (any scope). Errors count as enabled.
    """
    import subprocess  # lazy: most commands never ask git

    keys = {
        "rebase": ["rebase.autoStash"],
        "merge": ["merge.autoStash"],
        "pull": ["rebase.autoStash", "merge.autoStash"],
    }.get(subcommand, [])
    for key in keys:
        try:
            result = subprocess.run(
                [
                    "git",
                    "-C",
                    str(_existing(cwd)),
                    "config",
                    "--type=bool",
                    "--get",
                    key,
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env=_query_env(),
            )
        except (OSError, subprocess.TimeoutExpired):
            return True
        if result.returncode not in (0, 1) or result.stdout.strip() == "true":
            return True
    return False


def _split_commands(tokens: list[str]) -> list[tuple[str, list[str], str]]:
    """``(kind, argv, separator after it)`` items.

    ``kind`` is ``"cmd"`` for a simple command, or ``"("`` / ``")"`` for the
    bounds of a subshell (or command substitution), whose ``cd`` doesn't leak.
    """
    items: list[tuple[str, list[str], str]] = []
    argv: list[str] = []
    for token in tokens:
        if isinstance(token, Op) and token in ("(", ")"):
            if argv:
                items.append(("cmd", argv, ""))
                argv = []
            items.append((token, [], ""))
        elif isinstance(token, Op):
            if argv:
                items.append(("cmd", argv, token))
                argv = []
            elif items and items[-1][0] in ("cmd", ")"):
                items[-1] = (items[-1][0], items[-1][1], token)
        else:
            argv.append(token)
    if argv:
        items.append(("cmd", argv, ""))
    return items


def _wrapper_option(
    opt: str, args: list[str], i: int, with_arg: frozenset[str]
) -> tuple[str, str | None, int, bool]:
    """Parse one wrapper option at ``args[i - 1]``.

    Returns ``(option name, its argument or None, next index, whether a short
    option cluster contained env's ``-i``)``.
    """
    if opt.startswith("--"):
        name, eq, attached = opt.partition("=")
        if eq:
            return name, attached, i, False
        if name in with_arg and i < len(args):
            return name, args[i], i + 1, False
        return name, None, i, False
    ignore_env = False
    for k, ch in enumerate(opt[1:], start=2):
        if ch == "i":
            ignore_env = True
        flag = "-" + ch
        if flag in with_arg:
            if opt[k:]:
                return flag, opt[k:], i, ignore_env
            if i < len(args):
                return flag, args[i], i + 1, ignore_env
            return flag, None, i, ignore_env
    return opt, None, i, ignore_env


def _is_env_split_string(opt: str) -> bool:
    """env's ``-S`` (also inside a short cluster) or ``--split-string``."""
    if opt.startswith("--"):
        name = opt.partition("=")[0]
        return len(name) > 2 and "--split-string".startswith(name)
    if not opt.startswith("-"):
        return False
    for ch in opt[1:]:
        if ch in "uC":  # the rest of the cluster is that option's argument
            return False
        if ch == "S":
            return True
    return False


def _strip_wrappers(
    argv: list[str],
) -> tuple[list[str], dict[str, str], list[str], set[str], bool]:
    """The command without leading assignments, keywords and wrappers.

    Also returns the ``NAME=value`` assignments passed over (``GIT_DIR=...
    git``, ``env GIT_DIR=... git``), the directories wrappers change into,
    the variables ``env -u`` removes and whether ``env -i`` / ``env -``
    cleared the inherited environment. Wrapper options are parsed with their
    arity, so an option value named ``git`` (``sudo -u git git ...``) is not
    mistaken for the wrapped command.

    ``env -S`` carries the command inside one string, so the walk stops there
    and that option stays first in the returned words.
    """
    env: dict[str, str] = {}
    chdirs: list[str] = []
    unset: set[str] = set()
    clear = False
    i = 0
    while i < len(argv):
        word = argv[i]
        assignment = _ASSIGNMENT_RE.match(word)
        if assignment:
            env[assignment.group(1)] = assignment.group(2)
            i += 1
            continue
        if word in _KEYWORDS:
            i += 1
            continue
        head = os.path.basename(word)
        if head not in _WRAPPERS:
            break
        with_arg, positionals = _WRAPPERS[head]
        chdir_opts = _CHDIR_OPTS.get(head, ())
        i += 1
        while i < len(argv) and argv[i].startswith("-"):
            opt = argv[i]
            i += 1
            if opt == "--":
                break
            is_env = head == "env"
            if opt == "-":
                if not is_env:
                    i -= 1
                    break
                env.clear()
                unset.clear()
                clear = True
                continue
            if is_env and _is_env_split_string(opt):
                return argv[i - 1 :], env, chdirs, unset, clear
            name, value, i, cluster_i = _wrapper_option(opt, argv, i, with_arg)
            if is_env and (
                cluster_i
                or (len(name) >= 10 and "--ignore-environment".startswith(name))
            ):
                env.clear()
                unset.clear()
                clear = True
            if value is None:
                continue
            if name in chdir_opts:
                chdirs.append(value)
            elif is_env and name in _ENV_UNSET_OPTS:
                env.pop(value, None)
                unset.add(value)
        for _ in range(positionals):
            if i < len(argv):
                i += 1
        if i < len(argv) and os.path.basename(argv[i]) != "git":
            # An option the arity table doesn't know may have swallowed or
            # left a word; fall back to the next `git` word, if any.
            rest = argv[i:]
            git_at = next(
                (k for k, tok in enumerate(rest) if os.path.basename(tok) == "git"),
                None,
            )
            if git_at is not None and not _ASSIGNMENT_RE.match(argv[i]):
                if os.path.basename(argv[i]) not in _WRAPPERS:
                    i += git_at
    return argv[i:], env, chdirs, unset, clear


def _unresolvable(text: str) -> bool:
    return "$" in text or "`" in text


def _resolve(path: str, base: Path) -> Path:
    if _unresolvable(path) or path == "-":
        return UNKNOWN_DIR
    candidate = Path(os.path.expanduser(path))
    if not candidate.is_absolute():
        if base == UNKNOWN_DIR:
            return UNKNOWN_DIR
        candidate = base / candidate
    try:
        return candidate.resolve()
    except OSError:
        return candidate


def _git_invocation(
    argv: list[str],
    dirs: list[Path],
    env: Mapping[str, str] | None = None,
    seen: set[Path] | None = None,
) -> tuple[list[Path], str | None, list[str], tuple[str, ...]]:
    """Target directories, subcommand, its arguments and ``-c`` settings.

    Each known directory a ``-C`` chain passes through is added to *seen*.
    """
    c_paths: list[str] = []
    configs: list[str] = []
    # GIT_DIR / GIT_WORK_TREE act like --git-dir / --work-tree (which win).
    git_dir = (env or {}).get("GIT_DIR")
    work_tree = (env or {}).get("GIT_WORK_TREE")
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg in ("-C", "-c") or arg in (
            "--git-dir",
            "--work-tree",
            "--namespace",
            "--config-env",
            "--super-prefix",
        ):
            value = argv[i + 1] if i + 1 < len(argv) else ""
            if arg == "-C":
                c_paths.append(value)
            elif arg == "-c":
                configs.append(value)
            elif arg == "--git-dir":
                git_dir = value
            elif arg == "--work-tree":
                work_tree = value
            i += 2
            continue
        if arg.startswith("-C"):
            c_paths.append(arg[2:])
        elif arg.startswith("-c"):
            configs.append(arg[2:])
        elif arg.startswith("--git-dir="):
            git_dir = arg.split("=", 1)[1]
        elif arg.startswith("--work-tree="):
            work_tree = arg.split("=", 1)[1]
        elif not arg.startswith("-"):
            break
        i += 1
    sub = argv[i] if i < len(argv) else None
    args = argv[i + 1 :]
    targets: list[Path] = []
    for base in dirs:
        repo = base
        for c_path in c_paths:  # -C options chain, as in git
            repo = _resolve(c_path, repo)
            if seen is not None and repo != UNKNOWN_DIR:
                seen.add(repo)
        # --git-dir picks the repository (the predicates find a repo from
        # inside its .git too); --work-tree only adds the tree it touches.
        if git_dir is not None:
            targets.append(_resolve(git_dir, repo))
            if work_tree is None:
                # Explicit metadata without a work tree makes cwd the tree
                # by default; core.worktree may override it. Check both.
                targets.append(repo)
        else:
            targets.append(repo)
        if work_tree is not None:
            targets.append(_resolve(work_tree, repo))
    return targets, sub, args, tuple(configs)


def _split_args(
    args: list[str],
    short_with_value: str = "",
    long_with_value: tuple = (),
    short_attached_value: str = "",
) -> tuple[list[str], list[str], str]:
    """``(long flags, positionals incl. after --, short option letters)``.

    ``short_with_value`` letters take a value (the rest of the cluster or the
    next token); ``short_attached_value`` letters take an optional value only
    in the same cluster (``commit -S<key>``, ``-u<mode>``).
    """
    longs: list[str] = []
    positionals: list[str] = []
    shorts = ""
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            positionals.extend(args[i + 1 :])
            break
        if arg.startswith("--"):
            longs.append(arg.split("=", 1)[0])
            if "=" not in arg and any(
                option.startswith(arg) for option in long_with_value
            ):
                i += 1  # exact or abbreviated option: the value is next
        elif arg.startswith("-") and arg != "-":
            for j, letter in enumerate(arg[1:], start=1):
                if letter in short_attached_value:
                    shorts += letter
                    break  # the rest of the cluster (if any) is the value
                if letter in short_with_value:
                    if j == len(arg) - 1:
                        i += 1  # the value is the next token
                    break  # the rest of the cluster is the value
                shorts += letter
        else:
            positionals.append(arg)
        i += 1
    return longs, positionals, shorts


def _all_glob(path: str) -> bool:
    """A pathspec made only of wildcards (``**``, ``*/**``, ``./*``) and
    separators matches every file below where it starts."""
    stripped = path.removeprefix("./")
    return "*" in stripped and set(stripped) <= set("*/")


def _whole_tree(
    paths: list[str],
    base: Path | None = None,
    *,
    conservative_unresolvable: bool = True,
) -> bool:
    """Whether a pathspec covers the whole tree: `.`, `:/`, ..., or (from
    *base*) a path that resolves to the repository root or above it.

    Magic pathspecs are conservatively broad: filesystem resolution cannot
    verify their matching or exclusion semantics.
    """
    if any(
        path in _WHOLE_TREE
        or path.startswith(":")
        or (conservative_unresolvable and _unresolvable(path))
        or _all_glob(path)
        for path in paths
    ):
        return True
    dot_git = (
        _git_dir_marker(base) if base is not None and base != UNKNOWN_DIR else None
    )
    if dot_git is None or base is None:
        return False
    root = dot_git.parent
    for path in paths:
        if _unresolvable(path) or path.startswith(":"):
            continue
        resolved = _resolve(path, base)
        if resolved != UNKNOWN_DIR and (resolved == root or resolved in root.parents):
            return True
    return False


# Rules that apply in every repo (see broad_staging_guarded), not only in
# shared checkouts.
_BROAD_STAGING_ADD = "git add -A / -u / . (broad staging)"
_BROAD_STAGING_COMMIT = "git commit -a (broad staging)"
_BROAD_STAGING = {_BROAD_STAGING_ADD, _BROAD_STAGING_COMMIT}


_AUTOSTASH_CONFIG_RE = re.compile(
    r"^(?:rebase|merge)\.autostash(?:=(?:true|yes|on|1))?$", re.IGNORECASE
)
_AUTOSTASH_OFF_RE = re.compile(
    r"^(rebase|merge)\.autostash=(?:false|no|off|0)$", re.IGNORECASE
)


def _autostash_flag(longs: list[str]) -> bool | None:
    """Last-option-wins state of ``--autostash`` / ``--no-autostash``."""
    state: bool | None = None
    for flag in longs:
        if flag == "--autostash":
            state = True
        elif flag == "--no-autostash":
            state = False
    return state


def _autostash_overridden_off(sub: str, args: list[str], configs: tuple) -> bool:
    """Whether ``-c ...autoStash=false`` disables every autostash key *sub* reads."""
    off = {m.group(1).lower() for c in configs if (m := _AUTOSTASH_OFF_RE.match(c))}
    if sub == "rebase":
        rebasing = True
    elif sub == "pull":
        rebasing = False
        for a in args:
            if a == "--":
                break
            if a in ("-r", "--rebase") or (
                a.startswith("--rebase=") and a.split("=", 1)[1] not in ("false", "no")
            ):
                rebasing = True
            elif a == "--no-rebase" or (
                a.startswith("--rebase=") and a.split("=", 1)[1] in ("false", "no")
            ):
                rebasing = False
    else:
        rebasing = False
    needed = (
        {"rebase"}
        if rebasing
        else {"merge"}
        if sub == "merge"
        else {
            "rebase",
            "merge",
        }
    )
    return needed <= off


# Options that take a value, per subcommand: (short letters, long names,
# short letters whose optional value is attached).
_ARITY: dict[str, tuple[str, tuple[str, ...], str]] = {
    "add": ("", ("--chmod", "--pathspec-from-file"), ""),
    "commit": (
        "mFcCt",
        (
            "--message",
            "--file",
            "--author",
            "--date",
            "--reuse-message",
            "--reedit-message",
            "--fixup",
            "--squash",
            "--template",
            "--cleanup",
            "--trailer",
            "--pathspec-from-file",
        ),
        "Su",
    ),
    "checkout": ("bB", ("--orphan", "--conflict", "--pathspec-from-file"), ""),
    "restore": ("s", ("--source", "--pathspec-from-file"), ""),
    "reset": ("", ("--pathspec-from-file",), ""),
}


def _is_pathspec_from_file(arg: str) -> bool:
    name = arg.split("=", 1)[0]
    return len(name) >= len("--pathspec-fr") and "--pathspec-from-file".startswith(name)


def _classify(
    sub: str | None,
    args: list[str],
    configs: tuple[str, ...] = (),
    base: Path | None = None,
) -> tuple[str | None, bool]:
    """``(shared-checkout rule it breaks, whether it writes the stash stack)``."""
    # Git accepts unambiguous prefixes of long options. Only parsed options
    # count: an option's value (`-m '...'`) or a path after `--` doesn't.
    if sub in _ARITY and any(
        _is_pathspec_from_file(flag) for flag in _split_args(args, *_ARITY[sub])[0]
    ):
        if sub in ("add", "commit"):
            rule = _BROAD_STAGING_ADD if sub == "add" else _BROAD_STAGING_COMMIT
            return rule, False
        if sub in ("checkout", "restore", "reset"):
            return f"git {sub} --pathspec-from-file (paths not verifiable)", False
    if sub == "stash":
        op = args[0] if args else "push"
        if op in ("list", "show", "create"):
            return None, False
        if op == "apply":
            _l, refs, _s = _split_args(args[1:])
            # A specific object is fine; no ref, stash@{n} or n is an index
            # into the stack a sibling worktree can shift.
            ref = refs[0] if refs else ""
            # `stash^0`, `refs/stash~0`, `stash@{1}^{commit}` still resolve
            # through the shared refs/stash: judge the ref before any suffix.
            stack_ref = re.split(r"[~^@:]", ref.removeprefix("refs/"), maxsplit=1)[0]
            if ref and stack_ref != "stash" and not ref.isdigit():
                return None, False
        return "git stash", True
    if sub == "reset":
        longs, positionals, shorts = _split_args(args)
        if "--hard" in longs:
            return "git reset --hard", False
        if "--soft" in longs or "--patch" in longs or "p" in shorts:
            return None, False
        if "--" in args:
            # Before `--`: at most a commit. After it: the paths (maybe none,
            # as in `reset HEAD --`, which resets the whole index).
            paths = args[args.index("--") + 1 :]
        else:
            paths = positionals[1:]
        if _whole_tree(paths, base):
            return "git reset -- . (whole index)", False
        if paths:
            return None, False
        # No paths: rewrites the whole index (and moves the branch with a
        # commit). One bare argument may be a commit or a path; only git
        # knows, so it is treated as a commit. Paths use `reset -- <path>`.
        return "git reset (whole index)", False
    if sub == "clean":
        longs, _p, shorts = _split_args(args, "e", ("--exclude",))
        forced = any("--force".startswith(flag) for flag in longs) or "f" in shorts
        dry = "--dry-run" in longs or "n" in shorts
        return ("git clean -f" if forced and not dry else None), False
    if sub == "checkout":
        longs, positionals, shorts = _split_args(args, *_ARITY["checkout"])
        if any("--force".startswith(flag) for flag in longs) or "f" in shorts:
            return "git checkout/switch -f", False
        if _whole_tree(positionals, base):
            return "git checkout .", False
        return None, False
    if sub == "switch":
        longs, _p, shorts = _split_args(args, "cC", ("--orphan", "--conflict"))
        if (
            any(
                option.startswith(flag)
                for flag in longs
                for option in ("--force", "--discard-changes")
            )
            or "f" in shorts
        ):
            return "git checkout/switch -f", False
        return None, False
    if sub == "restore":
        _l, positionals, _s = _split_args(args, *_ARITY["restore"])
        return ("git restore ." if _whole_tree(positionals, base) else None), False
    if sub == "add":
        longs, paths, shorts = _split_args(args, *_ARITY["add"])
        if "--dry-run" in longs or "n" in shorts:
            return None, False
        every = any(len(flag) > 2 and "--all".startswith(flag) for flag in longs)
        update = any("--update".startswith(flag) for flag in longs) or "u" in shorts
        broad_flag = every or "A" in shorts or update
        if (broad_flag and not paths) or _whole_tree(
            paths, base, conservative_unresolvable=broad_flag
        ):
            return _BROAD_STAGING_ADD, False
        return None, False
    if sub == "commit":
        longs, paths, shorts = _split_args(args, *_ARITY["commit"])
        # `commit -n` is --no-verify, so only the long form is a dry run.
        if (
            "--all" in longs or "a" in shorts or _whole_tree(paths, base)
        ) and "--dry-run" not in longs:
            return _BROAD_STAGING_COMMIT, False
        return None, False
    if sub in ("pull", "rebase", "merge"):
        longs, _p, _s = _split_args(args)
        cli_autostash = _autostash_flag(longs)
        if cli_autostash is True or (
            cli_autostash is None
            and any(_AUTOSTASH_CONFIG_RE.match(c) for c in configs)
        ):
            return "git pull/rebase/merge --autostash", False
        return None, False
    return None, False


def _shared_reason(rule: str, target: Path) -> str:
    return (
        f"Blocked `{rule}` in a shared checkout ({target}): other sessions' "
        "uncommitted work lives in this tree, and this command can stash, "
        "revert, unstage or sweep it up. Commit your own explicit paths "
        "(`git add <paths>` / `git-safe-commit <paths>`), unstage paths with "
        "`git reset -- <paths>`, pull with `git pull --ff-only` / "
        "`git-safe-pull`, and do experiments that need reset/clean in a "
        "separate worktree."
    )


def _staging_reason(rule: str, target: Path) -> str:
    return (
        f"Blocked `{rule}` in {target}: it stages everything in the tree, "
        "including other sessions' edits, generated files and anything "
        "secret that isn't ignored. Stage the paths you changed "
        "(`git add <paths>`, `git commit <paths>`)."
    )


def _stack_reason(target: Path) -> str:
    return (
        f"Blocked `git stash` in a repo with linked worktrees ({target}): all "
        "worktrees share one stash stack, so a sibling's stash between your "
        "push and pop makes you pop THEIR entry. For a baseline use `git show "
        "origin/master:PATH` or a separate worktree; to set work aside use "
        "`sha=$(git stash create)` then `git stash apply $sha`, or a temporary "
        "commit."
    )


def _unknown_reason(rule: str) -> str:
    return (
        f"Blocked `{rule}`: it runs in a directory given by a shell variable or "
        "substitution, so the guard cannot tell which repository it targets "
        "or whether the rule applies there (fail closed). Use a literal path (`cd /path/to/repo && ...` "
        "or `git -C /path/to/repo ...`)."
    )


def _unverified_env_reason(rule: str) -> str:
    return (
        f"Blocked `{rule}`: GIT_DIR or GIT_WORK_TREE is set by a shell variable, "
        "wrapper, or a conditional/name-only export, so the guard cannot tell "
        "which repository it targets (fail closed). Use a literal "
        "`export GIT_DIR=/path; git ...`, `GIT_DIR=/path git ...`, or "
        "`git --git-dir=/path ...`."
    )


def _repo_assignment(word: str) -> tuple[str, str] | None:
    matched = _ASSIGNMENT_RE.match(word)
    if matched and matched.group(1) in _REPO_ENV:
        return matched.group(1), matched.group(2)
    return None


def _touches_repo_env(argv: list[str]) -> bool:
    for word in argv[1:]:
        if word.startswith("-"):
            continue
        if _repo_assignment(word) or word in _REPO_ENV:
            return True
        if _ASSIGNMENT_RE.match(word):
            continue
        if _unresolvable(word):
            return True
    return False


def _unsupported_export_option(argv: list[str]) -> bool:
    """True for ``export``/``unset`` options other than the variable forms.

    ``export -f`` / ``unset -f`` act on functions, not variables, and ``-p`` /
    ``unset -n`` change what the operands mean. Only ``export [-n]`` and
    ``unset [-v]`` are modelled; every other form is unverifiable.
    """
    allowed = "v" if argv[0] == "unset" else "n"
    for word in argv[1:]:
        if word == "--" or not word.startswith("-") or word == "-":
            break
        if set(word[1:]) - set(allowed):
            return True
    return False


def _export_repo_unverifiable(argv: list[str]) -> bool:
    """True when export/unset of a repo var cannot be applied without a shell model.

    Name-only ``export GIT_DIR`` would need prior shell assignments.
    Unresolvable values (``$VAR``, backticks) cannot be followed.
    ``export "$X"`` / ``unset "$X"`` could name GIT_DIR.
    """
    remove = argv[0] == "unset" or "-n" in argv[1:]
    if _unsupported_export_option(argv):
        return True
    for word in argv[1:]:
        if word.startswith("-"):
            continue
        assignment = _ASSIGNMENT_RE.match(word)
        if assignment:
            name, value = assignment.group(1), assignment.group(2)
            if name in _REPO_ENV and _unresolvable(value):
                return True
            continue
        if _unresolvable(word):
            return True
        if word in _REPO_ENV and not remove:
            return True
    return False


def _apply_repo_export(argv: list[str], state: dict[str, str]) -> None:
    """Apply an unconditional literal ``export``/``unset`` of repo env vars."""
    remove = argv[0] == "unset" or "-n" in argv[1:]
    for word in argv[1:]:
        if word.startswith("-"):
            continue
        assigned = _repo_assignment(word)
        if assigned:
            name, value = assigned
            if remove:
                state.pop(name, None)
            else:
                state[name] = value
        elif word in _REPO_ENV and remove:
            state.pop(word, None)


_DESTRUCTIVE_WORDS = re.compile(
    r"\bgit\b.*\b(stash|reset|clean|checkout|switch|restore|add|commit|pull|rebase|merge)\b",
    re.DOTALL,
)


def detect(
    command: str,
    cwd: Path,
    *,
    env: Mapping[str, str] | None = None,
    shared_checkout: Callable[[Path], bool] = is_shared_checkout,
    stash_stack_shared: Callable[[Path], bool] = shares_stash_stack,
    autostash: Callable[[Path, str], bool] = autostash_enabled,
    broad_staging: Callable[[Path], bool] = broad_staging_guarded,
    allow_broad_staging: Callable[[Path], bool] = broad_staging_allowed,
) -> tuple[str, str] | None:
    """Return ``(rule id, reason)`` if *command* (run in *cwd*) must be denied.

    The predicates are injectable for tests and other runtimes.
    """
    tokens = tokenize(command)
    if tokens is None:
        # Only where the guard applies: unmarked repos keep their contract.
        guarded = shared_checkout(cwd) or stash_stack_shared(cwd)
        if guarded and _DESTRUCTIVE_WORDS.search(command):
            return UNPARSED, (
                "Blocked: the command could not be tokenized (unbalanced "
                "quotes?), so the guard cannot check its git invocations."
            )
        return None
    dirs: list[Path] = [cwd]
    # Directories to fall back to if a `cd X && ...` chain is broken by a
    # later `;`, `||`, `|` or `&` (the rest then runs where the cd failed).
    fallback: list[Path] = []
    # Subshell snapshots: directory stack, repo env, unverifiable, block depth.
    scopes: list[
        tuple[list[Path], list[Path], dict[str, str], bool, int, list[list[Path]]]
    ] = []
    env_state = {k: v for k, v in (env or {}).items() if k in _REPO_ENV}
    # Conditional / name-only / unresolvable repo-env changes are not modelled.
    unverifiable = False
    previous = ""  # separator before the current command
    dir_stack: list[list[Path]] = []  # pushd/popd
    # Every known directory the command passes through: an unresolvable
    # path reached from any of them may be inside it.
    seen: set[Path] = {cwd}
    # Repos created by `git init` earlier in this command (only when the init
    # ran in a single known directory): their initial import may stage broadly.
    fresh: set[Path] = set()
    # Repos created and then potentially committed earlier in this string do
    # not exist on disk yet, so the real broad-staging predicate cannot see them.
    committed: set[Path] = set()
    # Count compound statements, not their ``then``/``do`` bodies: an ``elif``
    # has another ``then`` but still only one matching ``fi``.
    block_depth = 0
    for kind, argv, separator in _split_commands(tokens):
        # Conditional directory changes can branch at every step. Never drop
        # candidates and then claim a destructive command has a known target.
        # Collapse to uncertainty for read-only commands; fail closed otherwise.
        if len(dirs) > 32 or len(fallback) > 32:
            if _DESTRUCTIVE_WORDS.search(command):
                return UNPARSED, (
                    "Blocked: too many possible working directories to verify "
                    "the git targets. Split the command into smaller steps."
                )
            dirs, fallback = [UNKNOWN_DIR], []
        if kind == "(":  # a subshell: its cd's and exports end with it
            scopes.append(
                (
                    list(dirs),
                    list(fallback),
                    dict(env_state),
                    unverifiable,
                    block_depth,
                    list(dir_stack),
                )
            )
            continue
        if kind == ")":
            if scopes:
                dirs, fallback, env_state, unverifiable, block_depth, dir_stack = (
                    scopes.pop()
                )
            previous = separator
            if separator and separator != "&&" and fallback:
                dirs = list(dict.fromkeys(dirs + fallback))
                fallback = []
            continue
        raw0 = argv[0] if argv else ""
        for keyword in argv:
            if keyword in ("if", "while", "until", "for", "select"):
                block_depth += 1
            elif keyword in ("fi", "done"):
                block_depth = max(0, block_depth - 1)
            elif keyword not in _KEYWORDS:
                break
        # A command after `&&` / `||` or inside `then`/`else`/`do` may not run.
        conditional = (
            previous in ("&&", "||")
            or raw0 in ("then", "else", "elif", "do")
            or block_depth > 0
        )
        skipped_cd = previous == "||" or block_depth > 0
        in_pipeline = previous == "|" or separator == "|"
        backgrounded = separator == "&"
        previous = separator
        privilege_wrapper = any(
            os.path.basename(word) in ("sudo", "doas") for word in argv
        )
        argv, prefix_env, chdirs, unset, clear = _strip_wrappers(argv)
        if argv and _is_env_split_string(argv[0]):
            # env has its own quoting for that string. Do not model it.
            if any("git" in w.translate(_QUOTING) for w in argv):
                return UNPARSED, (
                    "Blocked: `env -S` / `--split-string` carries the git command "
                    "inside one string, so the guard cannot check it (fail "
                    "closed). Run it as `env NAME=value git ...`."
                )
        if privilege_wrapper and (env_state or any(k in _REPO_ENV for k in prefix_env)):
            # Environment preservation is sudoers/doas-policy dependent.
            # Neither inherited nor stripped repo vars are a verified target.
            unverifiable = True
        if any(_unresolvable(name) for name in unset) or any(
            k in _REPO_ENV and _unresolvable(v) for k, v in prefix_env.items()
        ):
            unverifiable = True
        if argv and argv[0] in ("export", "unset") and _touches_repo_env(argv):
            if (
                conditional
                or in_pipeline
                or backgrounded
                or _export_repo_unverifiable(argv)
            ):
                unverifiable = True
            else:
                _apply_repo_export(argv, env_state)
            argv = []
        elif not argv:
            # Bare `GIT_DIR=x;` is a shell assignment. Unexported, git does not
            # see it (`GIT_DIR=x git ...` is a prefix in prefix_env). Once the
            # name is already exported, bash updates it; `env GIT_DIR=x;` does
            # not. Do not model that split: fail closed.
            if any(name in _REPO_ENV and name in env_state for name in prefix_env):
                unverifiable = True
            # No `continue`: the separator below must still restore the
            # directory a failed `cd X && NAME=v;` leaves the shell in.
        if argv:
            word = argv[0]
            if word == "pushd":
                dir_stack.append(list(dirs))
            if word in ("cd", "pushd"):
                rest = [a for a in argv[1:] if not a.startswith("-") or a == "-"]
                cd_target = rest[0] if rest else "~"
                new = list(dict.fromkeys(_resolve(cd_target, d) for d in dirs))
                seen.update(d for d in new if d != UNKNOWN_DIR)
                # A cd in a pipeline runs in a subshell: the parent keeps its
                # directory, so `true | cd X && git ...` may run in either.
                if separator == "&&" and not skipped_cd and not in_pipeline:
                    fallback = list(dict.fromkeys(fallback + dirs))
                    dirs = new
                else:
                    dirs = list(dict.fromkeys(new + dirs))
            elif word == "popd":
                popped = dir_stack.pop() if dir_stack else dirs + [UNKNOWN_DIR]
                # Like cd: a popd that may be skipped keeps the current dirs.
                if not conditional and not in_pipeline:
                    dirs = popped
                elif separator == "&&" and not skipped_cd and not in_pipeline:
                    fallback = list(dict.fromkeys(fallback + dirs))
                    dirs = popped
                else:
                    dirs = list(dict.fromkeys(popped + dirs))
            elif os.path.basename(word) == "git":
                here = dirs
                for chdir in chdirs:
                    here = [_resolve(chdir, d) for d in here]
                    seen.update(d for d in here if d != UNKNOWN_DIR)
                inherited = (
                    {}
                    if clear
                    else {k: v for k, v in env_state.items() if k not in unset}
                )
                targets, sub, args, configs = _git_invocation(
                    argv, here, {**inherited, **prefix_env}, seen
                )
                base = next((t for t in targets if t != UNKNOWN_DIR), None)
                if sub == "init" and len(targets) == 1 and base is not None:
                    init_longs, init_dirs, init_shorts = _split_args(
                        args,
                        "b",
                        (
                            "--initial-branch",
                            "--template",
                            "--separate-git-dir",
                            "--object-format",
                            "--ref-format",
                        ),
                    )
                    created = _resolve(init_dirs[0], base) if init_dirs else base
                    # Re-running init in an existing repo is a harmless no-op,
                    # so only a directory without a `.git` yet becomes fresh.
                    # An existing directory inside a guarded repo doesn't
                    # either: the init may never run (`git rev-parse ||
                    # git init`), and then the add goes to the outer repo.
                    if (
                        created != UNKNOWN_DIR
                        and "--help" not in init_longs
                        and "h" not in init_shorts
                        and not os.path.lexists(created / ".git")
                        and not (
                            created.is_dir()
                            and (shared_checkout(created) or broad_staging(created))
                        )
                    ):
                        fresh.add(created)
                # A failed cd can leave several possible repositories. A
                # relative path may cover the whole tree in any one of them.
                classifications = [
                    _classify(sub, args, configs, target)
                    for target in targets or [UNKNOWN_DIR]
                ]
                rule = next((r for r, _ in classifications if r), None)
                stack_write = any(writes for _, writes in classifications)
                if (
                    rule in _BROAD_STAGING
                    and targets
                    and set(targets) <= fresh - committed
                ):
                    rule = None
                if (
                    sub == "commit"
                    and "--dry-run" not in _split_args(args, *_ARITY["commit"])[0]
                ):
                    committed.update(set(targets) & fresh)
                if (
                    rule is None
                    and sub in ("pull", "rebase", "merge")
                    and _autostash_flag(_split_args(args)[0]) is not False
                    and not _autostash_overridden_off(sub, args, configs)
                ):
                    # Config autostash produces no `_classify` rule. Fail closed
                    # when the target repo cannot be determined; otherwise ask
                    # the repo whether autostash is on.
                    if unverifiable:
                        return UNPARSED, _unverified_env_reason(
                            f"git {sub} (autostash may be enabled)"
                        )
                    if UNKNOWN_DIR in targets:
                        if any(
                            shared_checkout(d) for d in sorted(seen) if d != UNKNOWN_DIR
                        ):
                            return UNPARSED, _unknown_reason(
                                f"git {sub} (autostash may be enabled)"
                            )
                    else:
                        for target in targets:
                            if shared_checkout(target) and autostash(target, sub):
                                return SHARED_CHECKOUT, _shared_reason(
                                    f"git {sub} (autostash enabled in config)",
                                    target,
                                )
                if rule or stack_write:
                    name = rule or "git stash"
                    if unverifiable:
                        return UNPARSED, _unverified_env_reason(name)
                    staging = rule in _BROAD_STAGING
                    if UNKNOWN_DIR in targets:
                        # Fail closed where the guard applies (from any
                        # directory it was reached from); an unmarked repo
                        # keeps its contract (`cd "$X"` idioms work).
                        if any(
                            shared_checkout(d)
                            or stash_stack_shared(d)
                            or (staging and broad_staging(d))
                            for d in sorted(seen)
                        ):
                            return UNPARSED, _unknown_reason(name)
                        targets = [t for t in targets if t != UNKNOWN_DIR]
                    if rule:
                        for target in targets:
                            if shared_checkout(target):
                                return SHARED_CHECKOUT, _shared_reason(rule, target)
                            if staging and (
                                (
                                    target in committed
                                    and not allow_broad_staging(target)
                                )
                                or broad_staging(target)
                            ):
                                return BROAD_STAGING, _staging_reason(rule, target)
                    if stack_write:
                        for target in targets:
                            if stash_stack_shared(target):
                                return STASH_STACK, _stack_reason(target)
        if separator and separator != "&&" and fallback:
            dirs = list(dict.fromkeys(dirs + fallback))
            fallback = []
    return None
