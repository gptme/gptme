"""What the user no longer wants to be asked about in one project.

Two answers can be remembered: "don't ask again for ``pytest`` in this project"
and "don't ask again for changes to files in this folder". Plain ``git status``,
``git diff`` and ``git log`` need no answer, as long as no repository setting can
make them run something else.

Rules are kept per project in gptme's state directory, never in the project: a
repository must not bring its own permissions. A rule names one program with the
word or file that says what it does (``ruff``, ``npm run build``,
``python3 test_pages.py``). A chain passes only if each part alone does, and
whatever this module does not understand is asked as before.

This reduces prompts; it is not a sandbox. A remembered program runs the code in
the project, and that includes code the agent has just written. The project's own
settings also tell it which files to read and where to write.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..dirs import get_state_dir

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..tools.base import ToolUse

logger = logging.getLogger(__name__)

Rule = tuple[str, ...]

_WRITE_TOOLS = ("save", "append", "patch", "patch_many")

# What can be remembered is a list of what is known, not of what is forbidden: a
# program or an option missing here is asked about every time. Many programs have
# an option that runs another one (``pylint --init-hook``, ``mypy
# --python-executable``, ``go build -ldflags=-extld``) or writes anywhere.
_COMMON_OPTIONS = r"-[vqh] | -vv | --(?:version|help|verbose|quiet|color|no-color)"
_CHECK_OPTIONS = r"--(?:check|diff|fix|write|strict|list-different|noEmit|no-cache)"
# Programs with one job: the first word is the whole rule.
_CHECKERS = {
    "pytest": r"""-[xsl] | -[kmn] | -n(?:\d+|auto) | -r[A-Za-z]+ | --(?:lf|ff|co|sw
        | last-failed|failed-first|exitfirst|collect-only|no-header|no-summary
        | tb|maxfail|durations|timeout|cov) | --(?:tb|maxfail|durations|timeout)=\w+
        | --cov=[\w./-]+ | --cov-report=(?:term|term-missing|xml|html)""",
    "ruff": r"""--(?:unsafe-fixes|statistics|preview|exit-zero|show-fixes|select|ignore)
        | --(?:select|ignore|extend-select)=[\w,]+ | --output-format=[\w-]+""",
    "mypy": r"""--(?:ignore-missing-imports|pretty|show-error-codes|no-incremental
        | check-untyped-defs|show-error-context|no-error-summary)""",
    "tsc": r"-[pb] | --(?:project|build|pretty|skipLibCheck)",
    "eslint": r"--(?:ext|max-warnings)(?:=[\w.,]+)?",
} | dict.fromkeys(
    """black isort flake8 pylint pyright prettier biome jest vitest mocha shellcheck
    rspec rubocop phpunit""".split(),
    "",
)
# These do other things than check as well (``ruff clean``, ``biome lsp-proxy``).
_FIRST_WORDS = {"ruff": "check format", "biome": "check format lint ci"}
# They rewrite what they find below a folder, also through a link.
_REWRITERS = frozenset("ruff black isort eslint prettier biome rubocop fmt".split())
_MAX_ENTRIES = 100_000
# Installers fill these folders with hard links to their cache (uv, pnpm). The
# rewriters named here leave them alone unless a call goes there.
_VENVS = frozenset({".venv", "venv"})
_INSTALLED = {
    "ruff": _VENVS | {"node_modules"},
    "isort": _VENVS | {"node_modules"},
    "black": _VENVS,
    "eslint": frozenset({"node_modules"}),
    "prettier": frozenset({"node_modules"}),
}
# ``cargo build`` links its results twice in ``target``; ``cargo fmt`` and
# ``go fmt`` rewrite nothing but source files.
_SOURCES: dict[Rule, str] = {("cargo", "fmt"): ".rs", ("go", "fmt"): ".go"}
# Interpreters: the rule names the file that is run, or one of these modules.
_INTERPRETER = re.compile(r"python|python\d(?:\.\d+)?|node|ruby|bash|sh")
_MODULES = frozenset({"pytest", "ruff", "mypy", "black", "isort", "flake8", "pylint"})
# Build tools: the rule is the program with its first argument. The options of
# the checkers don't count here: ``cargo clippy --fix`` rewrites the sources.
_BUILD_TOOLS = {
    "cargo": (
        "test check build clippy fmt",
        r"""--(?:all|workspace|release|lib|bins|tests|all-features|all-targets|no-run
        | locked|offline|check)? | -D""",
    ),
    "go": ("test vet build fmt", r"-(?:race|short|cover|run|count) | -count=\d+"),
}
_SCRIPT_RUNNERS = frozenset({"npm", "pnpm", "yarn", "bun"})
# ``uv run pytest``: the rule goes on with the program behind it.
_RUNNERS = {("uv", "run"), ("poetry", "run"), ("pdm", "run"), ("bundle", "exec")}

_SCRIPT = re.compile(r"[A-Za-z][\w:.-]*")
# Expansions, globs, redirections, subshells, comments and history: any of them
# can turn the text into something other than what it says, so ask. ``~`` only
# expands at the start of a word (``HEAD~1`` is fine).
_UNREADABLE = re.compile(r"[$`\\<>(){}\[\]*?#!^%\x00-\x1f\x7f]|(?<!\w)~")


@dataclass(frozen=True)
class Offer:
    """What could be remembered so that this call is not asked about again."""

    label: str
    rules: tuple[Rule, ...] = ()
    edits: bool = False


@dataclass(frozen=True)
class Verdict:
    """``reason`` is set if the call needs no question, else maybe ``offer``."""

    reason: str | None = None
    offer: Offer | None = None


@dataclass(frozen=True)
class Permissions:
    rules: frozenset[Rule] = frozenset()
    edits: bool = False


# ------------------------------------------------------------------- storage


def _store_dir() -> Path:
    return get_state_dir() / "project-permissions"


def _store_path(root: Path) -> Path:
    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:32]
    return _store_dir() / f"{key}.json"


def _created(root: Path) -> str:
    """When the folder was made, or a constant where the system doesn't say."""
    birth = getattr(root.stat(), "st_birthtime", None)
    if birth is not None or os.name == "nt":  # NTFS doesn't reuse its file numbers
        return str(birth)
    # Bookkeeping must not execute a program supplied on the project's PATH.
    stat = shutil.which("stat", path=os.defpath)
    if stat is None:
        return ""
    try:  # Python has no name for it on Linux
        return subprocess.run(
            [stat, "-c", "%w", str(root.resolve())],
            cwd=root.anchor or "/",
            env={**os.environ, "TZ": "UTC", "LC_ALL": "C"},
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=2,
            check=False,
        ).stdout.strip()
    except subprocess.SubprocessError as e:
        raise OSError("cannot tell when the folder was made") from e


def _identity(root: Path) -> dict:
    """Another folder that later appears at the same path starts from nothing."""
    return {
        "path": str(root.resolve()),
        "inode": root.stat().st_ino,  # ext4 gives the number of a deleted folder away
        "created": _created(root),
    }


def _read(root: Path) -> Permissions:
    """Like :func:`load`, but an ``OSError`` that may pass is raised."""
    try:
        record = json.loads(_store_path(root).read_text(encoding="utf-8"))
        if record["project"] != _identity(root):
            return Permissions()
        rules = record["programs"]
        if not all(
            rule and isinstance(rule, list) and all(isinstance(w, str) for w in rule)
            for rule in rules
        ):
            raise ValueError("malformed rule")
        return Permissions(
            frozenset(tuple(rule) for rule in rules), record["edits"] is True
        )
    except FileNotFoundError:
        return Permissions()
    except (ValueError, KeyError, TypeError, RecursionError):
        logger.warning("Unreadable permissions for %s; asking", root)
        return Permissions()


def load(root: Path) -> Permissions:
    """Return what is allowed in ``root``; nothing if that cannot be told."""
    try:
        return _read(root)
    except OSError:
        logger.warning("Could not read the permissions for %s; asking", root)
        return Permissions()


def _save(root: Path, permissions: Permissions) -> None:
    path = _store_path(root)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "project": _identity(root),
                    "programs": sorted(permissions.rules),
                    "edits": permissions.edits,
                },
                f,
            )
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextmanager
def _changing() -> Iterator[None]:
    """One change at a time, or a parallel session brings back a removed rule."""
    from ..util.history import _history_lock

    folder = _store_dir()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _history_lock(folder / "changes"):
        yield


def remember(root: Path, offer: Offer) -> None:
    """Keep what the user agreed to for this project."""
    with _changing():
        old = _read(root)  # not load(): a failure must not drop the older rules
        _save(root, Permissions(old.rules | set(offer.rules), old.edits or offer.edits))


def load_all() -> list[tuple[Path, Permissions]]:
    """Every project that is still there and has something allowed."""
    found = []
    for file in _store_dir().glob("*.json"):
        try:
            root = Path(json.loads(file.read_text(encoding="utf-8"))["project"]["path"])
            permissions = load(root)
            if _store_path(root) == file and permissions != Permissions():
                found.append((root, permissions))
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            logger.warning("Unreadable permissions in %s", file)
    return sorted(found, key=lambda entry: str(entry[0]))


def describe(permissions: Permissions) -> list[tuple[Rule | None, str]]:
    """The list to show, in a stable order. ``None`` stands for file changes."""
    entries: list[tuple[Rule | None, str]] = [
        (rule, f"run `{shlex.join(rule)}`") for rule in sorted(permissions.rules)
    ]
    if permissions.edits:
        entries.append((None, "change files in this folder"))
    return entries


def forget(root: Path, entry: Rule | None) -> None:
    """Remove one line of :func:`describe`."""
    with _changing():
        old = _read(root)
        if entry is None:
            _save(root, Permissions(old.rules, False))
        else:
            _save(root, Permissions(old.rules - {entry}, old.edits))


# ------------------------------------------------------------------ decision


def session_root() -> Path:
    """The folder the session was started in, wherever the shell is now."""
    from ..util.workspace import get_sandbox_root

    return get_sandbox_root()


def assess(
    tool_use: ToolUse, root: Path, cwd: Path, command: str | None = None
) -> Verdict:
    """Decide whether ``tool_use`` needs a question in the project ``root``.

    ``command`` is the full shell text where ``tool_use`` holds only a part.
    """
    try:
        return _assess(tool_use, root.resolve(), cwd.resolve(), command)
    except Exception:
        logger.warning("Could not check project permissions; asking", exc_info=True)
        return Verdict()


def _assess(tool_use: ToolUse, root: Path, cwd: Path, command: str | None) -> Verdict:
    from ..server.risk_approval import MODE_OFF, auto_approve_mode
    from .guardrails import _tool_block_reason

    # A confirmation without a default asks for more than running the tool.
    if not tool_use.confirmation_default or auto_approve_mode() == MODE_OFF:
        return Verdict()
    # A folder that holds the home directory or the rules is no project.
    if (
        Path.home().resolve().is_relative_to(root)
        or _store_path(root).resolve().is_relative_to(root)
        or not cwd.is_relative_to(root)
    ):
        return Verdict()
    if tool_use.tool == "shell":
        from ..tools.shell import get_shell_command

        text = command or get_shell_command(
            tool_use.content, tool_use.args, tool_use.kwargs
        )
        if _tool_block_reason(tool_use, None, cwd) is not None:
            return Verdict()
        return _assess_command(text, root, cwd)
    if tool_use.tool in _WRITE_TOOLS:
        if _tool_block_reason(tool_use, None, cwd) is not None:
            return Verdict()
        if not _writes_ordinary_files(tool_use, root, cwd):
            return Verdict()
        if load(root).edits:
            return Verdict(reason="you allowed changes to files in this folder")
        return Verdict(offer=Offer("changes to files in this folder", edits=True))
    return Verdict()


def _writes_ordinary_files(tool_use: ToolUse, root: Path, cwd: Path) -> bool:
    from ..server.risk_approval import _assess_write
    from ..tools.base import ToolUse

    if tool_use.tool != "patch_many":
        return _assess_write(tool_use, root, cwd) is not None
    from ..tools.patch_many import _entries_from_call

    def paths(resolve_symlinks: bool) -> list[Path]:
        entries = _entries_from_call(
            tool_use.content,
            tool_use.args,
            tool_use.kwargs,
            resolve_symlinks=resolve_symlinks,
        )
        return [path for path, _ in entries]

    # The files it will write, and the names it was given: a link called
    # AGENTS.md is refused for its name. Relative names come back anchored at the
    # process's folder, which on a server is not the project.
    process_cwd = Path.cwd()
    names = [
        path.relative_to(process_cwd) if path.is_relative_to(process_cwd) else path
        for path in paths(resolve_symlinks=False)
    ]
    targets = paths(resolve_symlinks=True) + names
    return bool(names) and all(
        _assess_write(ToolUse("save", [str(path)], ""), root, cwd) is not None
        for path in targets
    )


def _split(command: str) -> list[tuple[str, list[str]]] | None:
    """``(separator before it, words)`` for each part, or None if unsure."""
    from ..server.risk_approval import _SEPARATORS, _separators, _shell_tokens
    from ..util.file_history import _NO_FILE_REDIRECT

    command = command.strip(" \t\n")
    # Between quotes ``2>&1`` is part of a name, and has to stay in it.
    text = re.sub(
        rf"""('[^']*'|"[^"]*")|{_NO_FILE_REDIRECT.pattern}""",
        lambda match: match[1] or "",
        command,
    )
    # The command as it was: a line break or a blank only Python knows.
    if _UNREADABLE.search(text) or re.search(r"[^\S ]", command):
        return None
    if os.name == "nt" and ("'" in text or '"' in text):
        return None  # cmd.exe does not know single quotes
    try:
        tokens = _shell_tokens(text, posix=True)
        # A quoted ``"|"`` looks like a separator once the quotes are gone.
        if _separators(tokens) != _separators(_shell_tokens(text, posix=False)):
            return None
    except ValueError:
        return None
    parts: list[tuple[str, list[str]]] = [("", [])]
    for token in tokens:
        if token in _SEPARATORS:
            if token in ("&", "|&"):
                return None
            parts.append((token, []))
        elif not token or not token.strip("();<>|&"):
            return None
        else:
            parts[-1][1].append(token)
    return parts if all(words for _, words in parts) else None


def _assess_command(command: str, root: Path, cwd: Path) -> Verdict:
    from ..server.risk_approval import _assess_shell
    from ..tools.base import ToolUse

    parts = _split(command)
    if parts is None:
        return Verdict()
    # ``cd sub && pytest``: only in front, where it surely happens.
    if len(parts) > 1 and parts[0][1][0] == "cd" and parts[1][0] == "&&":
        words = parts[0][1]
        if len(words) != 2 or words[1].startswith("-") or _climbs(words[1]):
            return Verdict()
        if os.environ.get("CDPATH"):  # may lead to another folder of that name
            return Verdict()
        target = (cwd / words[1]).resolve()
        if not target.is_relative_to(root) or not target.is_dir():
            return Verdict()
        cwd, parts = target, parts[1:]

    allowed = load(root).rules
    used: list[Rule] = []
    missing: list[Rule] = []
    for _, words in parts:
        if words[0] == "git":
            if not _git_only_reads(words, root, cwd):
                return Verdict()
            continue
        if _assess_shell(ToolUse("shell", [], shlex.join(words)), root, cwd):
            continue
        rule = rule_for(words, root, cwd)
        if rule is None or not _stays_inside(words[1:], root, cwd):
            return Verdict()
        rewriter = next((word for word in rule if word in _REWRITERS), None)
        if rewriter:
            skipped = _INSTALLED.get(rewriter, frozenset())
            if _goes_to(skipped, words[1:], root, cwd):
                skipped = frozenset()
            if _links_lead_out(root, skipped, _SOURCES.get(rule[-2:], "")):
                return Verdict()
        (used if rule in allowed else missing).append(rule)
    if missing:
        rules = tuple(dict.fromkeys(missing))
        label = " and ".join(f"`{shlex.join(rule)}`" for rule in rules)
        return Verdict(offer=Offer(label, rules=rules))
    if used:
        names = " and ".join(f"`{shlex.join(rule)}`" for rule in dict.fromkeys(used))
        return Verdict(reason=f"you allowed {names} in this project")
    return Verdict(reason="only reads the project")


def rule_for(words: list[str], root: Path, cwd: Path) -> Rule | None:
    """The rule that would cover this call, or None if it is asked every time."""
    name, args = words[0], words[1:]
    if name in _CHECKERS:
        if name in _FIRST_WORDS and args[:1] not in (
            [word] for word in _FIRST_WORDS[name].split()
        ):
            return None
        if name in ("vitest", "mocha") and "init" in args:
            return None
        return (name,) if _known_options(args, _CHECKERS[name]) else None
    if _INTERPRETER.fullmatch(name):
        if len(args) > 1 and args[0] == "-m" and name.startswith("python"):
            module = args[1]
            if module not in _MODULES or not rule_for(args[1:], root, cwd):
                return None
            return (name, "-m", module)
        if not args or args[0].startswith("-"):
            return None
        # What follows the file goes to the project's own program.
        script = (cwd / args[0]).resolve()
        if not script.is_file() or not script.is_relative_to(root):
            return None
        return (name, script.relative_to(root).as_posix())
    if name in _BUILD_TOOLS:
        actions, options = _BUILD_TOOLS[name]
        if not args or args[0] not in actions.split():
            return None
        known = _known_options(args[1:], options, checks="")
        return (name, args[0]) if known else None
    if (name, *args[:1]) in _RUNNERS:
        inner = rule_for(args[1:], root, cwd) if len(args) > 1 else None
        return (name, args[0], *inner) if inner else None
    if name in _SCRIPT_RUNNERS:
        words = args[:2] if args[:1] == ["run"] else args[:1]
        if words != ["test"] and len(words) != 2:
            return None
        # ``bun run rm`` runs the system's ``rm`` if no script has that name.
        if not _SCRIPT.fullmatch(words[-1]):
            return None
        if (name, *words) != ("bun", "test") and words[-1] not in _scripts(root, cwd):
            return None
        # Behind ``--`` they go to the script; before it npm itself reads them,
        # shortened ones too (``--script-she=…``).
        for arg in args[len(words) :]:
            if arg == "--":
                break
            if arg.startswith("-"):
                return None
        return (name, *words)
    if name in ("make", "just"):
        # Everything behind the target is another target or a variable.
        if len(args) > 1 or not all(re.fullmatch(r"[A-Za-z][\w-]*", a) for a in args):
            return None
        return (name, *args)
    return None


def _scripts(root: Path, cwd: Path) -> list[str]:
    """The scripts of the package that ``npm run`` uses in ``cwd``."""
    for folder in (cwd, *cwd.parents):
        file = folder / "package.json"
        if file.exists():
            scripts = json.loads(file.read_text(encoding="utf-8")).get("scripts")
            if not isinstance(scripts, dict):
                return []
            return [name for name, text in scripts.items() if text]
        if folder == root:
            break
    return []


def _goes_to(folders: frozenset[str], args: list[str], root: Path, cwd: Path) -> bool:
    """Whether a call may enter one of ``folders`` in ``root``: from there, or by name."""
    if any(char in arg for arg in args for char in "*?["):
        return True  # can't tell
    names = [piece for arg in args for piece in arg.split("=")]
    # Resolved: another link or, on macOS, another spelling leads there too.
    paths = [cwd, *((cwd / name).resolve() for name in names)]
    # Only below ``root``: the project itself may lie in a folder called ``venv``.
    return any(
        not path.is_relative_to(root)
        or any(part.lower() in folders for part in path.relative_to(root).parts)
        for path in paths
    )


def _links_lead_out(
    root: Path, skipped: frozenset[str] | None = None, ending: str = ""
) -> bool:
    """Whether a link in ``root`` leads to a file outside it.

    With ``skipped``, for a program that rewrites files, hard links count too,
    except in ``.git`` and the folders named there, which it does not enter.
    ``ending`` is that of the only files it rewrites.
    """
    folders, seen = [root], 0
    while folders:
        folder = folders.pop()
        parts = folder.relative_to(root).parts
        hard_links = (
            skipped is not None and ".git" not in parts and skipped.isdisjoint(parts)
        )
        with os.scandir(folder) as entries:
            for entry in entries:
                seen += 1
                if seen > _MAX_ENTRIES:
                    return True  # can't tell
                if entry.is_dir(follow_symlinks=False):
                    folders.append(Path(entry.path))
                elif entry.is_symlink():
                    target = Path(entry.path).resolve()
                    # Every virtual environment has a link to its interpreter.
                    if not target.is_relative_to(root) and not (
                        re.fullmatch(r"python[\d.]*", entry.name)
                        and Path(entry.path).parent.name == "bin"
                        and os.path.basename(target).startswith("python")
                        and target.is_file()
                    ):
                        return True
                # ``entry.stat()`` always says 0 links on Windows.
                elif hard_links and entry.name.lower().endswith(ending):
                    if os.lstat(entry.path).st_nlink > 1:
                        return True
    return False


def _known_options(args: list[str], options: str, checks: str = _CHECK_OPTIONS) -> bool:
    known = re.compile(
        " | ".join(filter(None, (_COMMON_OPTIONS, checks, options))), re.VERBOSE
    )
    return all(known.fullmatch(arg) for arg in args if arg.startswith("-"))


def _stays_inside(args: list[str], root: Path, cwd: Path) -> bool:
    """Whether no argument names something outside the project or a secret."""
    from ..server.risk_approval import _may_hold_credentials, _resolve_in_root

    for arg in args:
        if arg.startswith("@"):  # a file with more arguments
            return False
        if arg.startswith("-") and "=" not in arg and ("/" in arg or ".." in arg):
            return False  # an attached value: ``-f/etc/x``
        # A path can hide in ``a=b=/etc/x``, ``src:/etc``, ``dir="/etc"`` or
        # ``tests/test_a.py::test_b``, so look at the whole and at every piece.
        for name in {arg, *re.split(r"[=:,;|&\s'\"]+", arg)} - {""}:
            if _climbs(name):
                return False
            resolved = _resolve_in_root(Path(name), root, cwd)
            if resolved is None or _may_hold_credentials(resolved, root):
                return False
    return True


def _climbs(path: str) -> bool:
    """``link/..`` is one folder to bash and pytest, and another to the system."""
    return ".." in re.split(r"[/\\]", path)


# ----------------------------------------------------------------- git reads

_GIT_FLAGS = r"""-- | --(?:stat|shortstat|numstat|name-only|name-status|no-color
    | no-ext-diff|no-textconv|summary)"""
_GIT_READS = {
    "status": re.compile(
        r"-[sbz] | -sb | --(?:short|branch|porcelain(?:=v?[12])?|no-color)", re.VERBOSE
    ),
    "diff": re.compile(
        _GIT_FLAGS + r"| -[wb] | -U\d+ | --(?:cached|staged|word-diff|unified=\d+)",
        re.VERBOSE,
    ),
    # Without patches: they would show secrets that were committed once.
    "log": re.compile(
        _GIT_FLAGS
        + r"""| -\d+ | -n\d* | --(?:oneline|graph|decorate|all|reverse
        | merges|no-merges|abbrev-commit|max-count=\d+)""",
        re.VERBOSE,
    ),
}
# Repository settings that cannot start a program or lead elsewhere. Everything
# else (core.fsmonitor, core.pager, diff.*.textconv, filter.*, include.path,
# core.worktree, alias.*, gpg.*, a promisor remote, …) means asking.
_GIT_HARMLESS = re.compile(
    r"""core\.(?:repositoryformatversion|filemode|bare|logallrefupdates|ignorecase
    | precomposeunicode|symlinks|autocrlf|eol|quotepath|abbrev|untrackedcache)
    | lfs\.repositoryformatversion | lfs\..+\.access | commit\.gpgsign
    | user\.(?:name|email) | init\.defaultbranch | pull\.(?:rebase|ff)
    | push\.(?:default|autosetupremote) | gc\.\w+
    | remote\..+\.(?:url|fetch|pushurl|gh-resolved|tagopt|prune)
    | branch\..+\.(?:remote|pushremote|merge|rebase|vscode-merge-base|gh-merge-base)""",
    re.VERBOSE | re.IGNORECASE,
)


def _git_only_reads(words: list[str], root: Path, cwd: Path) -> bool:
    args = words[1:]
    if args[:1] == ["--no-pager"]:
        args = args[1:]
    if not args or args[0] not in _GIT_READS:
        return False
    operands = [arg for arg in args[1:] if not arg.startswith("-")]
    if not all(
        _GIT_READS[args[0]].fullmatch(arg) for arg in args[1:] if arg.startswith("-")
    ):
        return False
    if any(":" in arg for arg in operands):  # ``HEAD:.env``
        return False
    try:
        return _stays_inside(operands, root, cwd) and _git_runs_nothing_else(
            args, root, cwd
        )
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        logger.debug("Not a repository gptme can read without asking: %s", e)
        return False


def _git_runs_nothing_else(args: list[str], root: Path, cwd: Path) -> bool:
    """Whether this repository is the project's and can't make a read do more."""
    from ..server.risk_approval import _may_hold_credentials

    git = shutil.which("git")
    if git is None or not Path(git).is_absolute():
        return False
    # With the project's own folder on PATH, ``git`` may be a file it brought.
    theirs = [root, *(p for p in root.parents if (p / ".git").exists())]
    for found in (Path(git).parent.resolve(), Path(git).resolve()):
        if any(found.is_relative_to(folder) for folder in theirs):
            return False
    # cmd.exe looks in the current folder first.
    if os.name == "nt" and any(p.stem.lower() == "git" for p in cwd.iterdir()):
        return False

    def ask(*args: str) -> str:
        return subprocess.run(
            [git, *args],
            cwd=cwd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=2,
            check=True,  # an error means asking, see assess()
        ).stdout

    # None of these run hooks, pagers or filters.
    config = ask("config", "--list", "--show-scope", "--name-only", "-z").split("\0")
    for scope, key in zip(config[:-1:2], config[1::2], strict=True):
        # The user's own settings are theirs; the project can't write them.
        if scope not in ("system", "global") and not _GIT_HARMLESS.fullmatch(key):
            return False
    top, common, git_dir = (
        Path(line)
        for line in ask(
            "rev-parse", "--path-format=absolute",
            "--show-toplevel", "--git-common-dir", "--git-dir",
        ).splitlines()
    )  # fmt: skip
    if not top.resolve().is_relative_to(root):
        return False  # it would show files next to the project as well
    # ``.git`` may be a link or a file that leads to somebody else's repository.
    # A linked worktree is known to its repository: the record lies there, where
    # the project can't put one, and points back.
    dot_git = top / ".git"
    if dot_git.is_symlink():
        return False
    if dot_git.is_file():
        if git_dir.resolve().parent != (common / "worktrees").resolve():
            return False
        back = (git_dir / "gitdir").read_text(encoding="utf-8").strip()
        if (git_dir / back).resolve() != dot_git.resolve():
            return False
    elif dot_git.resolve() != git_dir.resolve() or git_dir != common:
        return False
    for folder in (common, common / "objects", common / "objects" / "pack", git_dir):
        if folder.is_dir() and any(entry.is_symlink() for entry in folder.iterdir()):
            return False
        # Reading refreshes the index, which runs this hook. Submodules have
        # settings of their own.
        if (folder / "hooks" / "post-index-change").exists():
            return False
        if (folder / "modules").exists():
            return False
    if _links_lead_out(common / "objects") or _links_lead_out(common / "refs"):
        return False
    if (common / "objects" / "info" / "alternates").exists():
        return False
    # The same for a repository inside this one that is recorded as a submodule.
    index = ask("ls-files", "--stage", "--full-name", ":/")
    if re.search(r"^160000 ", index, re.MULTILINE):
        return False
    if args[0] == "diff":
        # The same comparison, with names for output.
        what = [
            arg
            for arg in args[1:]
            if arg in ("--", "--cached", "--staged") or not arg.startswith("-")
        ]
        # A file or folder named by its hash shows no name to judge it by.
        for rev in ask("rev-parse", "--revs-only", *what).split():
            ask("rev-parse", "--verify", rev.lstrip("^") + "^{commit}")
        # A renamed file is listed under its new name only, unless told otherwise.
        names = ask("diff", "--no-renames", "--name-only", "-z", *what).split("\0")
        return not any(_may_hold_credentials(top / n, top) for n in names if n)
    return True
