import logging
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from platformdirs import (
        user_config_dir as user_config_dir,
    )
    from platformdirs import (
        user_data_dir as user_data_dir,
    )
    from platformdirs import (
        user_state_dir as user_state_dir,
    )

    from .util.git_cmd import GIT_CMD as GIT_CMD

logger = logging.getLogger(__name__)
_warned_claude_config_dirs: set[str] = set()


def __getattr__(name: str) -> Any:
    if name == "subprocess":
        import subprocess as _subprocess

        globals()["subprocess"] = _subprocess
        return _subprocess
    if name == "shutil":
        import shutil as _shutil

        globals()["shutil"] = _shutil
        return _shutil
    if name == "GIT_CMD":
        from .util.git_cmd import GIT_CMD as _git_cmd

        globals()["GIT_CMD"] = _git_cmd
        return _git_cmd
    if name in ("user_config_dir", "user_data_dir", "user_state_dir"):
        import platformdirs as _platformdirs

        fn = getattr(_platformdirs, name)
        globals()[name] = fn
        return fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_subprocess() -> Any:
    mod = globals().get("subprocess")
    if mod is None:
        return __getattr__("subprocess")
    return mod


def _get_shutil() -> Any:
    mod = globals().get("shutil")
    if mod is None:
        return __getattr__("shutil")
    return mod


def _get_git_cmd() -> str:
    cmd = globals().get("GIT_CMD")
    if cmd is None:
        return str(__getattr__("GIT_CMD"))
    return str(cmd)


def _subprocess_is_patched() -> bool:
    mod = globals().get("subprocess")
    if mod is None:
        return False
    run_fn = getattr(mod, "run", None)
    return run_fn is None or getattr(run_fn, "__module__", "") != "subprocess"


def _user_config_dir(appname: str) -> str:
    fn = globals().get("user_config_dir")
    if fn is None:
        fn = __getattr__("user_config_dir")
    return str(fn(appname))


def _user_data_dir(appname: str) -> str:
    fn = globals().get("user_data_dir")
    if fn is None:
        fn = __getattr__("user_data_dir")
    return str(fn(appname))


def _user_state_dir(appname: str) -> str:
    fn = globals().get("user_state_dir")
    if fn is None:
        fn = __getattr__("user_state_dir")
    return str(fn(appname))


def _get_env_path(var: str) -> str | None:
    """Return the env-var value, or None if unset or empty/whitespace.

    Treats an empty or whitespace-only value the same as "not set" —
    this is intentional: empty XDG_* vars (common in Docker or misconfigured
    environments) must not produce relative paths like ``Path("") / "gptme"``.

    Surrounding whitespace is stripped. ``Path(" /tmp/foo")`` is relative
    (it does not start with ``/``), so a leading space on ``XDG_DATA_HOME``
    would otherwise write data under CWD. Accidental padding is the
    misconfiguration this helper exists to tolerate.
    """
    stripped = os.environ.get(var, "").strip()
    return stripped or None


def resolve_claude_config_dir(raw: str | None) -> Path | None:
    """Validate a ``CLAUDE_CONFIG_DIR`` value: the expanded absolute path, or ``None``.

    Padding is stripped and ``~`` expanded. An empty or whitespace-only value is
    simply unset. A non-empty value that is unresolvable or relative is rejected
    with a warning: a relative root would resolve against the launch directory
    and scatter memory under whichever cwd gptme happened to start in. Every
    reader of the variable goes through here so they agree on the root.
    """
    value = (raw or "").strip()
    if not value:
        return None
    try:
        path = Path(value).expanduser()
    except RuntimeError:  # ``~user`` that does not exist
        path = None
    if path is not None and path.is_absolute():
        return path
    if value not in _warned_claude_config_dirs:
        _warned_claude_config_dirs.add(value)
        logger.warning(
            "Ignoring CLAUDE_CONFIG_DIR=%r: it must be an absolute path (``~`` is "
            "expanded). Claude Code memory and MCP import are disabled until it is "
            "fixed or unset",
            value,
        )
    return None


def claude_config_dir_rejected(raw: str | None) -> bool:
    """True when ``raw`` is a non-empty ``CLAUDE_CONFIG_DIR`` that was rejected.

    The user pointed away from the default profile, so readers must not fall
    back to ``~/.claude`` / ``~/.claude.json``: they disable the Claude Code
    memory scope and the Claude Code import source instead.
    """
    return bool((raw or "").strip()) and resolve_claude_config_dir(raw) is None


def _claude_config_dir() -> Path:
    """Resolve Claude Code's config root: ``CLAUDE_CONFIG_DIR`` or ``~/.claude``.

    A rejected non-empty value (see :func:`claude_config_dir_rejected`) still
    yields ``~/.claude`` here; callers that must not read that profile check the
    sentinel first.
    """
    return resolve_claude_config_dir(os.environ.get("CLAUDE_CONFIG_DIR")) or (
        Path.home() / ".claude"
    )


def get_config_dir() -> Path:
    return Path(_user_config_dir("gptme"))


def get_readline_history_file() -> Path:
    return get_data_dir() / "history"


def get_pt_history_file() -> Path:
    return get_data_dir() / "history.pt"


def get_data_dir() -> Path:
    # used in testing, so must take precedence
    # Relative values are invalid per the XDG spec.
    if (xdg := _get_env_path("XDG_DATA_HOME")) and Path(xdg).is_absolute():
        return Path(xdg) / "gptme"

    # just a workaround for me personally
    old = Path("~/.local/share/gptme").expanduser()
    if old.exists():
        return old

    path = Path(_user_data_dir("gptme"))
    # Older supported platformdirs versions accept relative XDG overrides.
    return path if path.is_absolute() else old


def get_state_dir() -> Path:
    """Get the path for **transient state** (XDG_STATE_HOME).

    Used for recovery artifacts and other state that should persist between
    invocations but is not important enough to back up — checkpoints, etc.
    """
    # Relative values are invalid per the XDG spec.
    if (xdg := _get_env_path("XDG_STATE_HOME")) and Path(xdg).is_absolute():
        return Path(xdg) / "gptme"
    path = Path(_user_state_dir("gptme"))
    # Older supported platformdirs versions accept relative XDG overrides.
    return path if path.is_absolute() else Path("~/.local/state/gptme").expanduser()


def get_logs_dir(*, create: bool = True) -> Path:
    """Get the conversation logs path, optionally without creating it."""
    if logs_home := _get_env_path("GPTME_LOGS_HOME"):
        path = Path(logs_home).expanduser()
    else:
        path = get_data_dir() / "logs"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_gptme_dir() -> Path | None:
    """
    Walks up the directory tree from the working dir to find the project root,
    which is a directory containing a `gptme.toml` file.
    Or if none exists, the first parent directory with a git repo.

    Meant to be used in scripts/tools to detect a suitable location to store agent data/logs.
    """
    path = Path.cwd()
    while True:
        if (path / "gptme.toml").exists():
            return path
        if path == path.parent:  # reached the filesystem root (cross-platform)
            break
        path = path.parent

    # Keep both searches anchored at the process cwd, including the Git fallback.
    return _get_project_git_dir_walk(Path.cwd())


def get_project_git_dir() -> Path | None:
    # Prompt/project lookups follow the conversation workspace when one is set.
    from .util.workspace import current_workspace

    return _get_project_git_dir_walk(current_workspace())


def _get_project_git_dir_walk(path: Path | None = None) -> Path | None:
    # Callers supply an absolute start (current_workspace() or Path.cwd()).
    path = path if path is not None else Path.cwd()
    while True:
        if (path / ".git").exists():
            return path
        if path == path.parent:  # reached the filesystem root (cross-platform)
            return None
        path = path.parent


def _get_project_git_dir_call() -> Path | None:
    sp = _get_subprocess()
    git_cmd = _get_git_cmd()

    try:
        projectdir = sp.run(
            [git_cmd, "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=True,
            timeout=10,
        ).stdout.strip()
        return Path(projectdir)
    except (sp.CalledProcessError, sp.TimeoutExpired):
        return None


def _is_own_plain_git_dir(git_root: Path, cwd: Path) -> bool:
    """Whether the walk's result is what ``git rev-parse`` would return.

    Only a ``.git`` directory owned by the current user, on cwd's filesystem,
    with no ``GIT_CEILING_DIRECTORIES``, is accepted. Anything else (worktree or
    submodule ``.git`` files, another user's repository that ``safe.directory``
    would refuse, a mount boundary) goes through git itself.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None or os.environ.get("GIT_CEILING_DIRECTORIES"):
        return False
    try:
        st = os.stat(git_root / ".git")
        return (
            stat.S_ISDIR(st.st_mode)
            and st.st_uid == getuid()
            and st.st_dev == os.stat(cwd).st_dev
        )
    except OSError:
        return False


def get_workspace() -> Path:
    """Get the agent workspace directory.

    Detection order:
    1. GPTME_WORKSPACE environment variable (ignored if empty)
    2. Git root, traversing to parent repo if in a submodule
    3. Current working directory

    Handles git submodules: if `.git` is a file (not a directory),
    we're in a submodule and the parent repo root is returned instead.
    """
    if workspace := _get_env_path("GPTME_WORKSPACE"):
        return Path(workspace).expanduser()

    # Fast path: walk up looking for .git without spawning a git subprocess
    # when neither GIT_DIR nor GIT_WORK_TREE overrides discovery and tests
    # have not mocked `gptme.dirs.subprocess.run`.
    if (
        not _subprocess_is_patched()
        and not os.environ.get("GIT_DIR")
        and not os.environ.get("GIT_WORK_TREE")
    ):
        cwd = Path.cwd()
        git_root = _get_project_git_dir_walk(cwd)
        if git_root is None:
            return cwd
        if _is_own_plain_git_dir(git_root, cwd):
            return git_root

    sp = _get_subprocess()
    git_cmd = _get_git_cmd()

    try:
        result = sp.run(
            [git_cmd, "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            # Git for Windows emits UTF-8 paths even under a legacy locale.
            # Preserve undecodable POSIX filename bytes as well.
            encoding="utf-8",
            errors="surrogateescape",
            timeout=5,
        )
        if result.returncode == 0:
            git_root = Path(result.stdout.strip())
            # If .git is a file, we're in a submodule — find the parent repo
            if (git_root / ".git").is_file():
                try:
                    super_result = sp.run(
                        [git_cmd, "rev-parse", "--show-superproject-working-tree"],
                        check=False,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="surrogateescape",
                        timeout=5,
                    )
                    if super_result.returncode == 0 and super_result.stdout.strip():
                        return Path(super_result.stdout.strip())
                except (sp.TimeoutExpired, FileNotFoundError):
                    pass
            return git_root
    except (sp.TimeoutExpired, FileNotFoundError):
        pass

    return Path.cwd()


def get_profile_memory_dir(profile_name: str) -> Path:
    """Get the persistent memory directory for an agent profile.

    Each profile gets its own memory directory where the subagent can store
    learnings that persist across invocations. The primary file is MEMORY.md.

    Args:
        profile_name: Name of the agent profile (e.g. 'explorer', 'researcher').
            Must be a non-empty path component other than ``.`` or ``..``.

    Returns:
        Path to the memory directory (created if it doesn't exist)

    Raises:
        ValueError: If ``profile_name`` is not a safe single path component.
    """
    if (
        not profile_name
        or profile_name in {".", ".."}
        or "/" in profile_name
        or "\\" in profile_name
        or "\n" in profile_name
        or "\r" in profile_name
        or "\0" in profile_name
        or Path(profile_name).name != profile_name
    ):
        raise ValueError(
            f"Invalid profile name {profile_name!r}: must be a safe path component."
        )
    path = get_data_dir() / "memories" / "profiles" / profile_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _claude_project_dirname(path: str) -> str:
    """Replicate Claude Code's cwd → project-directory-name encoding.

    Mirrors CC's own implementation (bundle functions ``wv`` / ``pL`` / ``y9t``
    in ``cli.js`` — also in the VS Code extension's ``extension.js`` — verified
    against v2.1.239)::

        sanitize(e) = e.replace(/[^a-zA-Z0-9]/g, "-")
        dirname(e)  = sanitize(e).length <= 200
                          ? sanitize(e)
                          : sanitize(e).slice(0, 200) + "-" + hash(e)
        hash(e)     = Math.abs(e.split("").reduce(
                          (t, c) => (t * 31 + c.charCodeAt(0)) | 0, 0)).toString(36)

    Every non-alphanumeric character (``/``, ``\\``, ``:``, ``_``, ``.``,
    spaces, non-ASCII, ...) becomes a dash, with no collapsing of runs — so
    ``C:\\`` → ``C--``. Overlong names are truncated and disambiguated with a
    hash of the *original* path.

    CC runs on JS, where strings, ``.length``, ``.charCodeAt()`` and the regex
    all operate on UTF-16 code units. We iterate the same units so that paths
    with astral characters (emoji, ...) — two units each, ``"--"`` when
    sanitized — encode identically.
    """
    # 16-bit code units of the string, matching JS string/charCodeAt semantics.
    # An empty path yields no units (struct.unpack("<0H", b"") -> ()) and an
    # empty dirname, same as JS.
    import struct

    utf16 = path.encode("utf-16-le", errors="surrogatepass")
    units = struct.unpack(f"<{len(utf16) // 2}H", utf16)

    def _is_alnum_unit(u: int) -> bool:
        return 48 <= u <= 57 or 65 <= u <= 90 or 97 <= u <= 122

    sanitized = "".join(chr(u) if _is_alnum_unit(u) else "-" for u in units)
    if len(sanitized) <= 200:
        return sanitized

    # CC's y9t(): t = (t * 31 + codeUnit), coerced to a signed int32 after each
    # step (JS `| 0`), then Math.abs(...).toString(36). Not canonical djb2
    # (which multiplies by 33) — this is the 31-multiplier variant CC ships.
    h = 0
    for u in units:
        h = (h * 31 + u) & 0xFFFFFFFF
        if h >= 0x80000000:
            h -= 0x100000000
    n = abs(h)
    if n == 0:
        suffix = "0"
    else:
        digits = "0123456789abcdefghijklmnopqrstuvwxyz"
        chars = []
        while n:
            n, r = divmod(n, 36)
            chars.append(digits[r])
        suffix = "".join(reversed(chars))
    return sanitized[:200] + "-" + suffix


def _up_to_git_root(directory: Path) -> list[Path]:
    """``directory`` and its parents up to the nearest git root, inclusive.

    Without a git root, only ``directory`` itself.
    """
    chain = []
    for d in (directory, *directory.parents):
        chain.append(d)
        if (d / ".git").exists():
            return chain
    return [directory]


def _claude_code_project_root(directory: Path) -> Path:
    """Directory Claude Code stores ``directory``'s local scope under.

    The repository root, and for a linked worktree that of the main checkout.

    A ``.git`` file can arrive in an unpacked archive and name any local path,
    so it counts as a linked worktree only if the main repository registers
    this tree: its git directory is ``<commondir>/worktrees/<name>`` and that
    directory's ``gitdir`` file points back here.
    """
    root = _up_to_git_root(directory)[-1]
    if not (root / ".git").exists():
        return directory
    try:
        # only a linked worktree's git directory has a commondir file
        pointer = (root / ".git").read_text(encoding="utf-8").strip()
        git_dir = (root / pointer.removeprefix("gitdir:").strip()).resolve()
        common = (
            git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip()
        ).resolve()
        if common.name != ".git" or git_dir.parent != common / "worktrees":
            return root
        back_link = git_dir / (git_dir / "gitdir").read_text(encoding="utf-8").strip()
        # compare the containing directory: following a symlinked ``.git``
        # would let this tree borrow another worktree's registration
        if back_link.name != ".git" or not back_link.parent.samefile(root):
            return root
    except (OSError, ValueError, RuntimeError):  # RuntimeError: symlink loop
        return root
    return common.parent


def _cc_auto_memory_directory(config_dir: Path) -> Path | None:
    """Read ``autoMemoryDirectory`` from Claude Code's user settings only.

    Both project settings files (including ``settings.local.json``) can arrive
    in a clone or archive. Without a separate approval they must not redirect
    memory reads or writes. Managed policy settings are not read either.
    ``~/`` expands; a relative path is ignored rather than guessed at.
    """
    import json

    try:
        data = json.loads((config_dir / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    value = data.get("autoMemoryDirectory") if isinstance(data, dict) else None
    if isinstance(value, str) and value.strip():
        try:
            custom = Path(value.strip()).expanduser()
        except RuntimeError:  # e.g. ~user when the account does not exist
            return None
        if custom.is_absolute() and "\0" not in str(custom):
            return custom
    return None


def get_cc_memory_dir(workspace: Path, *, env: Mapping[str, str] | None = None) -> Path:
    """Get the Claude Code memory directory for a given workspace.

    Claude Code stores per-project memories at:
        ~/.claude/projects/<workspace-hash>/memory/

    where ``<workspace-hash>`` is the absolute workspace path encoded via
    :func:`_claude_project_dirname` (every non-alphanumeric character replaced
    by a dash), e.g. ``/home/user/my_project`` → ``-home-user-my-project`` and
    ``C:\\Users\\user\\project`` → ``C--Users-user-project``.

    This allows gptme sessions to read memories written by CC sessions (and vice
    versa when the memory tool writes to this location).

    A registered linked git worktree encodes the main checkout's path, matching
    Claude Code's "worktrees of one repository share auto-memory" contract.
    Ordinary subdirectory workspaces still encode their own path so existing
    memories are not silently migrated.

    A user-set ``autoMemoryDirectory`` (see ``_cc_auto_memory_directory``)
    replaces the whole path; existing memories are not migrated into it.

    Args:
        workspace: Absolute path to the workspace root
        env: Environment containing CLAUDE_CONFIG_DIR; defaults to os.environ.

    Returns:
        Path to the CC memory directory (may not exist)

    Note:
        The encoding is non-injective: paths that differ only by a dash versus
        any other non-alphanumeric character (e.g. ``/a/b``, ``/a-b`` and
        ``/a_b``) map to the same identifier. This is CC's own encoding scheme;
        gptme replicates it faithfully so it reads the correct memory directory.
        The collision risk is inherited from CC's design and cannot be resolved
        without diverging from CC's path formula.
    """
    env = os.environ if env is None else env
    config_dir = resolve_claude_config_dir(env.get("CLAUDE_CONFIG_DIR")) or (
        Path.home() / ".claude"
    )
    resolved = workspace.resolve()
    encoded = resolved
    # Tests patch Path.resolve to a non-Path stand-in; keep hashing str() only.
    if isinstance(resolved, Path):
        project_root = _claude_code_project_root(resolved)
        custom = _cc_auto_memory_directory(config_dir)
        if custom is not None:
            return custom
        git_root = _up_to_git_root(resolved)[-1]
        if project_root != git_root and resolved == git_root:
            encoded = project_root
    workspace_hash = _claude_project_dirname(str(encoded))
    return config_dir / "projects" / workspace_hash / "memory"


def get_cc_memory_file(workspace: Path) -> Path:
    """Get the Claude Code MEMORY.md file path for a given workspace.

    Args:
        workspace: Absolute path to the workspace root

    Returns:
        Path to MEMORY.md inside the CC memory directory (may not exist)
    """
    return get_cc_memory_dir(workspace) / "MEMORY.md"


def _migrate_readline_history():
    """Migrate readline history from config dir to data dir."""
    old_path = get_config_dir() / "history"
    new_path = get_data_dir() / "history"
    try:
        if not (old_path.exists() and not new_path.exists()):
            return
        sh = _get_shutil()

        logger.info(f"Migrating readline history: {old_path} -> {new_path}")
        sh.move(str(old_path), str(new_path))
    except OSError as e:
        logger.warning(f"Failed to migrate readline history: {e}")


def _init_paths():
    # Best effort: this runs at import time, so a read-only HOME (container with
    # a read-only rootfs, locked-down CI) or an XDG_* variable pointing at a file
    # must not make every command, even --version/--help, die with a traceback.
    # Commands that really need a directory report the failure where they use it,
    # and gptme-doctor reports it as a check result.
    for getter in (get_config_dir, get_data_dir):
        try:
            getter().mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.debug(f"Could not create {getter.__name__}(): {e}")
    try:
        get_logs_dir(create=False).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.debug(f"Could not create logs dir: {e}")

    _migrate_readline_history()


# run once on init
_init_paths()
