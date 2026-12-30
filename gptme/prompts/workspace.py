import fnmatch
import locale
import logging
import os
import re
import stat
import subprocess
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import config_path, get_config, get_project_config
from ..memory import MemoryRoot, MemoryStore, resolve_roots
from ..memory.policy import POLICY_FILENAME
from ..message import CheckoutTrustMetadata, Message
from ..util.context import md_codeblock
from ..util.context_dedup import _content_hash
from ..util.git_cmd import git_inspect_cmd, git_inspect_env
from ..util.tree import get_tree_output
from . import AGENT_FILES, DEFAULT_CONTEXT_FILES, _loaded_agent_files_var
from .context_cmd import get_project_context_cmd_output

_HASH_PREFIX = "ch:"
_MEMORY_BUDGET_BYTES = 64 * 1024  # 64 KB cap to avoid consuming excessive prompt budget
# Instruction files are loaded verbatim. Above this size, warn so a later
# context-limit error can be traced to the file that caused it.
_LARGE_INSTRUCTION_FILE_BYTES = 256 * 1024
_MEMORY_PROMPT_BUDGET_ENV = "GPTME_MEMORY_PROMPT_BUDGET"

if TYPE_CHECKING:
    from ..lessons.parser import Lesson
    from ..message import MessageMetadata
    from ..util.uri import FilePath

logger = logging.getLogger(__name__)


def _memory_prompt_budget() -> int:
    """Byte budget for the always-on Persistent Memory view.

    ``GPTME_MEMORY_PROMPT_BUDGET`` can only lower the built-in cap: a launcher
    running short, narrow sessions can shrink the view or turn it off with
    ``0``. Memory roots, the memory tool and recall are unaffected. A
    non-integer or negative value warns and keeps the default.
    """
    raw = os.environ.get(_MEMORY_PROMPT_BUDGET_ENV, "").strip()
    if not raw:
        return _MEMORY_BUDGET_BYTES
    try:
        budget = int(raw)
    except ValueError:
        budget = -1
    if budget < 0:
        logger.warning(
            "%s=%r is not a non-negative integer, using default %d",
            _MEMORY_PROMPT_BUDGET_ENV,
            raw,
            _MEMORY_BUDGET_BYTES,
        )
        return _MEMORY_BUDGET_BYTES
    return min(budget, _MEMORY_BUDGET_BYTES)


# Canonical checkout root and the UID vouched for within it.
CheckoutTrust = tuple[Path, int]

CONTEXT_FILE_ORDER: dict[str, int] = {
    "README.md": 10,
    "README.rst": 11,
    "README.txt": 12,
    "README": 13,
    "gptme.toml": 20,
    "AGENTS.md": 30,
    "CLAUDE.md": 31,
    "COPILOT.md": 32,
    "GEMINI.md": 33,
    "pyproject.toml": 40,
    "package.json": 50,
    "Cargo.toml": 60,
    "Makefile": 70,
    "docker-compose.yml": 80,
    "docker-compose.yaml": 81,
}


def _context_file_sort_key(path: Path) -> tuple[int, str]:
    """Sort key for stable prompt-file ordering.

    We keep pattern order from gptme.toml/defaults, but sort each glob's matches
    deterministically so prompt assembly does not depend on filesystem traversal
    order. Known high-signal files get fixed priority, then we fall back to the
    path for lexical stability.
    """
    # tail is "parent/filename" — reserved for future path-qualified keys in
    # CONTEXT_FILE_ORDER (e.g. ".cursor/rules.md"). With current bare-filename
    # keys this lookup is always a miss; the fallback to `name` is what fires.
    tail = "/".join(path.parts[-2:])
    name = path.name
    priority = CONTEXT_FILE_ORDER.get(tail, CONTEXT_FILE_ORDER.get(name, 1000))
    return priority, path.as_posix()


def _sorted_workspace_matches(workspace: Path, fileglob: str) -> list[Path]:
    """Return glob matches in a deterministic order.

    Absolute patterns (including ``~`` entries after expansion) are globbed from
    their anchor, since ``Path.glob`` rejects them. Callers still drop matches
    outside the workspace. Raises ``ValueError`` for an unusable pattern.
    """
    pattern = Path(fileglob)
    base = Path(pattern.anchor) if pattern.is_absolute() else workspace
    relative = pattern.relative_to(base) if pattern.is_absolute() else pattern
    if not relative.parts:
        # ".", "./", "" and "/" name a directory, not files. pathlib rejects
        # them as globs with a version-dependent exception (gptme#5979).
        raise ValueError(f"{fileglob!r} names a directory, not files")
    matches = base.glob(str(relative))
    return sorted(matches, key=_context_file_sort_key)


def _get_git_status(workspace: Path) -> str | None:
    """Get git branch and working tree status for the workspace.

    Returns a formatted string with the current branch and any
    modified/untracked files, or None if not a git repo.
    """
    try:
        # Check if in a git repo
        result = subprocess.run(
            [*git_inspect_cmd(), "rev-parse", "--is-inside-work-tree"],
            check=False,
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=2,
            env=git_inspect_env(),
        )
        if result.returncode != 0:
            return None

        # Get current branch
        branch_result = subprocess.run(
            [*git_inspect_cmd(), "rev-parse", "--abbrev-ref", "HEAD"],
            check=False,
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=2,
            env=git_inspect_env(),
        )
        branch = (
            branch_result.stdout.strip() if branch_result.returncode == 0 else "unknown"
        )

        # Get short status (modified/untracked files)
        status_result = subprocess.run(
            [
                *git_inspect_cmd(workspace),
                "status",
                "--short",
                "--ignore-submodules=dirty",
            ],
            check=False,
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=5,
            env=git_inspect_env(),
        )
        if status_result.returncode != 0:
            return f"**Branch:** `{branch}`"  # unknown is not "clean"
        status_lines = status_result.stdout.strip()

        if status_lines:
            # Truncate if too many changes (keep it concise)
            lines = status_lines.splitlines()
            if len(lines) > 20:
                shown = "\n".join(lines[:20])
                status_lines = f"{shown}\n... and {len(lines) - 20} more files"
            return f"**Branch:** `{branch}`\n\n{md_codeblock('', status_lines)}"
        return f"**Branch:** `{branch}` (clean)"
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
        logger.debug(f"Error getting git status: {e}")
        return None


def _workspace_runtime_sections(
    workspace: Path, *, include_path: bool = False
) -> list[str]:
    """Build session-volatile workspace sections."""
    sections = []
    if include_path:
        sections.append(f"**Path:** {workspace.resolve()}")
    if tree_output := get_tree_output(workspace):
        sections.append(f"## Project Structure\n\n{md_codeblock('', tree_output)}\n\n")
    if git_status := _get_git_status(workspace):
        sections.append(f"## Git Status\n\n{git_status}")
    return sections


def prompt_workspace_runtime(
    workspace: Path | None = None,
    title: str = "Project Workspace",
    include_path: bool = False,
) -> Generator[Message, None, None]:
    """Generate session-volatile workspace metadata."""
    if workspace is None:
        return
    if sections := _workspace_runtime_sections(workspace, include_path=include_path):
        yield Message("system", f"# {title}\n\n" + "\n\n".join(sections))


def _agent_name_of(directory: Path) -> str | None:
    """Return the ``[agent]`` name declared by ``directory``'s gptme.toml, if any.

    Only consults the project config when a ``gptme.toml`` actually exists, so
    walking many plain directories doesn't churn the project-config cache.
    """
    if not (
        (directory / "gptme.toml").is_file()
        or (directory / ".github" / "gptme.toml").is_file()
    ):
        return None
    try:
        config = get_project_config(directory, quiet=True)
    except Exception as e:  # a malformed config shouldn't break callers
        logger.debug(f"Could not load project config in {directory}: {e}")
        return None
    if config and config.agent and config.agent.name:
        return config.agent.name
    return None


def _nearest_agent_root(start: Path) -> tuple[Path, str] | None:
    """Walk up from ``start`` to the nearest agent workspace root.

    Returns the resolved root and its declared agent name, or None when no
    agent workspace is found before reaching the home directory.
    """
    home = Path.home().resolve()
    current = start
    while True:
        name = _agent_name_of(current)
        if name is not None:
            return current.resolve(), name
        if current.resolve() == home or current == current.parent:
            return None
        current = current.parent


def _is_agent_instruction_file(path: Path) -> bool:
    """Return True if path is a known agent instruction filename.

    A loaded file is evidence for an agent workspace only when it is itself an
    instruction file, not any other file from that workspace.
    """
    parts = path.parts
    for pattern in AGENT_FILES:
        pattern_parts = Path(pattern).parts
        if parts[-len(pattern_parts) :] == pattern_parts:
            return True
    return False


def _configured_locations(configured: Path) -> list[Path]:
    """Locations a configured or matched file was loaded from.

    The parent is resolved so a directory symlink followed by ``..`` keeps
    filesystem semantics. A path without ``..`` also keeps its absolute
    lexical form: resolving the parent loses the name of a symlinked
    directory such as ``.github`` in ``.github/copilot-instructions.md``.
    """
    origin = configured.parent.resolve() / configured.name
    if configured.is_absolute() and ".." not in configured.parts:
        if configured != origin:
            return [origin, configured]
    return [origin]


def resolve_prompt_file_paths(
    entries: list[str], config_dir: Path
) -> list[tuple[Path, Path]]:
    """Resolve configured prompt files, keeping both the configured and target path.

    - absolute paths are used as-is
    - ``~`` is expanded
    - relative paths resolve against the config directory (e.g. ~/.config/gptme)
    - files that don't exist are skipped, since startup skips them too

    The configured path matters for symlinked files: it tells which workspace
    the file was loaded *from*, which the target path does not.

    All valid entries are returned, including multiple configured paths that
    resolve to the same target. Callers are responsible for deduplicating
    content when that matters; retaining every alias is necessary so the
    agents_md_inject hook can find the workspaces for all configured files.
    """
    pairs: list[tuple[Path, Path]] = []
    for entry in entries:
        p = Path(entry).expanduser()
        if not p.is_absolute():
            p = config_dir / entry
        try:
            resolved = p.resolve()
        except (OSError, RuntimeError, ValueError):
            # If resolve fails (e.g., symlink loop, over-long name, NUL byte), keep as-is
            resolved = p
        if not os.path.exists(resolved):
            logger.debug(f"User-configured file not found: {resolved}")
            continue
        pairs.append((p, resolved))
    return pairs


def resolve_prompt_files(entries: list[str], config_dir: Path) -> list[Path]:
    """Resolve configured prompt files the way startup does.

    See :func:`resolve_prompt_file_paths` for the resolution rules.
    Deduplicates by resolved path; use :func:`resolve_prompt_file_paths`
    directly when all configured aliases must be retained.
    """
    seen: set[str] = set()
    result: list[Path] = []
    for _, resolved in resolve_prompt_file_paths(entries, config_dir):
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    return result


def _file_owner_uid(path: Path, *, follow_symlinks: bool = True) -> int | None:
    """Owner uid of ``path`` (its target unless ``follow_symlinks`` is False),
    or None where ownership is unavailable."""
    try:
        return path.stat(follow_symlinks=follow_symlinks).st_uid
    except (OSError, AttributeError):
        return None


def _agent_file_entries(path: Path) -> list[Path]:
    """Resolve one component at a time, retaining every selecting symlink."""
    path = path.absolute()
    pending = list(path.parts[1:])
    current = Path(path.anchor)
    entries = [path]
    links = 0
    while pending:
        part = pending.pop(0)
        if part == "..":
            current = current.parent
            continue
        current = current / part
        if current.is_symlink():
            entries.append(current)
            links += 1
            if links > 40:
                raise OSError("Too many instruction-file symlinks")
            target = current.readlink()
            if target.is_absolute():
                current = Path(target.anchor)
                pending = list(target.parts[1:]) + pending
            else:
                current = current.parent
                pending = list(target.parts) + pending
    # A direct path selects the final file only once.
    if not links and path == current:
        return [current]
    entries.append(current)
    return entries


def _user_prompt_files() -> list[str]:
    try:
        user = get_config().user
        return user.prompt.files if user and user.prompt else []
    except (ImportError, OSError, ValueError, AttributeError):
        return []


def _agent_file_scope(agent_file: Path) -> Path:
    """Directory where discovery looked for this instruction file."""
    # Keep the discovery location even if an ancestor has since become a link.
    agent_file = agent_file.absolute()
    for name in AGENT_FILES:
        parts = Path(name).parts
        if agent_file.parts[-len(parts) :] == parts:
            return agent_file.parents[len(parts) - 1]
    return agent_file.parent


def _symlink_scope(agent_file: Path) -> Path | None:
    """Directory an instruction symlink may point into without consent.

    The nearest git checkout holding the discovery directory, or just that
    directory without one. The session checkout never widens it: a session
    started in home would cover every clone below. None for home or above.
    """
    directory = _agent_file_scope(agent_file)
    home = Path.home().resolve()
    owner = _file_owner_uid(directory)
    scope = directory
    for candidate in (directory, *directory.parents):
        # Stop at another user's directory, such as a shared parent with a .git.
        if candidate == home or _file_owner_uid(candidate) != owner:
            break
        if (candidate / ".git").exists():
            scope = candidate
            break
    return None if home.is_relative_to(scope) else scope


def _is_loadable_agent_file(
    agent_file: Path,
    checkout: CheckoutTrust | None = None,
    *,
    selected_entries: list[Path] | None = None,
) -> bool:
    """Whether a discovered agent file is safe to embed in the prompt.

    - A symlink can select an instruction file within the instruction path's
      own git checkout, or its discovery directory without one (see
      ``_symlink_scope``). External targets require explicit consent in the
      user's prompt files.
    - Only regular files load, so a FIFO or device under an agent-file name
      cannot block startup on ``read_text()``.
    - On POSIX, files owned by another (non-root) user are skipped unless that
      user also owns the session's own checkout and the file is inside it
      (see ``_checkout_owner_vouches_for``; never in a shared ancestor). For a symlink
      that holds for the link and its target separately, so an external
      target must be ours or root's. Outside home
      the walk reaches shared directories such as ``/tmp``, where any local
      user can plant an ``AGENTS.md``. Both the symlink itself and its target
      must be ours or root's: another user's link to one of our files is their
      choice of instructions, and in a sticky directory they cannot replace an
      entry they do not own.
    """
    if not agent_file.is_file():
        return False
    try:
        entries = (
            selected_entries
            if selected_entries is not None
            else _agent_file_entries(agent_file)
        )
    except OSError:
        return False
    # Between the requested path and the final target are the selecting links.
    if len(entries) > 2:
        target = entries[-1]
        if target.name not in AGENT_FILES and target.suffix.lower() != ".md":
            logger.warning(
                "Skipping agent file %s: symlink target %s is not an instruction file",
                agent_file,
                target,
            )
            return False
        scope = _symlink_scope(agent_file)
        if (
            scope is None or not target.is_relative_to(scope)
        ) and target not in resolve_prompt_files(
            _user_prompt_files(), Path(config_path).expanduser().resolve().parent
        ):
            logger.warning(
                "Skipping agent file %s: external instruction target %s "
                "is not listed in user prompt files",
                agent_file,
                target,
            )
            return False
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        trusted = {getuid(), 0}
        for entry in entries:
            owner = _file_owner_uid(entry, follow_symlinks=False)
            if owner is None or owner in trusted:
                continue
            # The session checkout's owner vouches for files in it: a
            # bind-mounted checkout owned by uid 1000 still loads when gptme
            # runs as root, and so does a teammate's checkout. The directory
            # holding the file must be inside that checkout: another user can
            # create /tmp/.github and own both it and the file inside.
            if (
                checkout is not None
                and owner == checkout[1]
                and _checkout_owner_vouches_for(entry.parent.resolve(), checkout)
            ):
                continue
            logger.warning(
                "Skipping agent file %s: owned by another user (uid %s)",
                agent_file,
                owner,
            )
            return False
    return True


def read_agent_file(
    agent_file: Path,
    workspace: Path | None = None,
    *,
    checkout: CheckoutTrust | None = None,
    warn_large: bool = True,
) -> str:
    """Validate and read discovered instructions without reopening a mutable path.

    Resolve the selecting links once, then open the canonical path component by
    component with no-follow descriptors. Compare the selected entries before
    and after validation/opening; changed links or files fail closed. Callers
    embed the returned text, never a pathname for a later attachment read.

    ``warn_large`` logs the oversize warning at read time. Callers that may skip
    the file afterwards (per-event budget) pass False and call
    ``warn_if_large_instruction_file`` once they commit to including it.
    """
    entries = _agent_file_entries(agent_file)
    selected = [entry.lstat() for entry in entries]
    if workspace is not None:
        checkout = _trusted_checkout(workspace)
    if not _is_loadable_agent_file(agent_file, checkout, selected_entries=entries):
        raise OSError(f"Not an eligible instruction file: {agent_file}")
    target = entries[-1]
    if target.name not in AGENT_FILES and target.suffix.lower() != ".md":
        raise OSError(f"Not an instruction target: {target}")

    def unchanged() -> bool:
        return all(
            (before.st_dev, before.st_ino, before.st_uid, before.st_mode)
            == (after.st_dev, after.st_ino, after.st_uid, after.st_mode)
            for before, after in zip(selected, (p.lstat() for p in entries))
        )

    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        # Search permission suffices for ancestors; do not require listing them.
        has_o_path = hasattr(os, "O_PATH")
        directory_flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY
        remainder: list[str] = []
        directory = os.open(target.anchor, directory_flags)
        try:
            parts = target.parts[1:-1]
            for index, part in enumerate(parts):
                try:
                    child = os.open(
                        part,
                        directory_flags | os.O_NOFOLLOW,
                        dir_fd=directory,
                    )
                except PermissionError:
                    if has_o_path:
                        raise
                    # Without O_PATH (macOS/BSD) a directory descriptor needs
                    # read permission, so a search-only (0711) ancestor fails.
                    # Open the rest relative to the last descriptor: macOS
                    # O_NOFOLLOW_ANY rejects symlinks in every remaining
                    # component. Where that flag is absent the join follows an
                    # intermediate symlink, so the read may traverse it; a
                    # substituted file is still refused, because the opened
                    # descriptor's (dev, ino, uid) must match the validated
                    # target and every selected entry must be unchanged.
                    remainder = list(parts[index:])
                    break
                os.close(directory)
                directory = child
            # O_NOFOLLOW_ANY subsumes O_NOFOLLOW; macOS rejects the pair (EINVAL).
            nofollow = os.O_NOFOLLOW
            if remainder:
                nofollow = getattr(os, "O_NOFOLLOW_ANY", nofollow)
            fd = os.open(
                os.path.join(*remainder, target.name),
                os.O_RDONLY | nofollow | os.O_NONBLOCK,
                dir_fd=directory,
            )
        finally:
            os.close(directory)
    else:
        # Platforms without openat/no-follow still bind validation to the opened
        # regular file by identity; POSIX uses the stronger descriptor walk.
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        expected = selected[-1]
        if (
            not stat.S_ISREG(opened.st_mode)
            or (opened.st_dev, opened.st_ino, opened.st_uid)
            != (expected.st_dev, expected.st_ino, expected.st_uid)
            or not unchanged()
        ):
            raise OSError(f"Instruction file changed during validation: {agent_file}")
        data = stream.read()
        if warn_large:
            warn_if_large_instruction_file(agent_file, len(data))
        return _decode_instruction_bytes(data)


def warn_if_large_instruction_file(path: Path, size: int) -> None:
    if size > _LARGE_INSTRUCTION_FILE_BYTES:
        logger.warning(
            "Agent instruction file %s is %d KB; it is loaded verbatim into the "
            "system prompt and may exceed the model's context window",
            path,
            size // 1024,
        )


def _decode_instruction_bytes(data: bytes, *, strict: bool = False) -> str:
    """Decode instruction-file bytes UTF-8 first, as the attachment reader does.

    ``Path.read_text()`` uses the locale codec, which garbles valid UTF-8 on a
    C/POSIX or cp1252 locale. Fall back to the locale codec only when UTF-8
    fails, and escape bytes neither can decode (unless ``strict``) rather than
    dropping the file; each byte keeps its own escape, so different files still
    hash differently. Newlines are normalized like text-mode reads.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode(
            locale.getpreferredencoding(False),
            errors="strict" if strict else "backslashreplace",
        )
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _trusted_checkout(workspace: Path) -> CheckoutTrust | None:
    """Capture the current checkout boundary for a newly opened workspace."""
    start = workspace.resolve()
    owner = _file_owner_uid(start)
    if owner is None:
        return None

    home_dir = Path.home().resolve()
    root = start
    for dir_path in (start, *start.parents):
        # Never the filesystem root, as in the walk itself.
        if dir_path == dir_path.parent or _file_owner_uid(dir_path) != owner:
            break
        if (dir_path / ".git").exists():
            root = dir_path
            break
        if dir_path == home_dir:
            break
    return root, owner


def _has_foreign_config(root: Path, owner: int) -> bool:
    """Whether another user wrote a project config file in this checkout.

    The owner of the directory does not vouch for it in a shared one: in ``/tmp``
    any local user can plant a ``.git`` and a ``gptme.toml``, and for a session
    run by root both ``/tmp`` and the workspace below it belong to root.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return False
    trusted = {getuid(), 0, owner}
    return any(
        # The link and its target separately, as for agent files.
        _file_owner_uid(folder / name, follow_symlinks=follow) not in {None, *trusted}
        for folder in (root, root / ".github")
        for name in ("gptme.toml", "gptme.local.toml")
        for follow in (False, True)
    )


def _capture_checkout_trust(
    *workspaces: Path | None,
) -> dict[str, CheckoutTrustMetadata]:
    trust: dict[str, CheckoutTrustMetadata] = {}
    for workspace in workspaces:
        if workspace is None:
            continue
        key = str(workspace.absolute())
        if key in trust:
            continue
        resolved = workspace.resolve()
        if (checkout := _trusted_checkout(resolved)) is not None:
            root, owner = checkout
            entry: CheckoutTrustMetadata = {"root": str(root), "owner": owner}
            trust[key] = entry
            # ChatConfig can canonicalize the path when it reloads. Match only
            # the original spelling or the canonical spelling captured here.
            trust.setdefault(str(resolved), entry)
    return trust


def _recorded_checkout_trust(
    messages: Iterable[Message],
) -> dict[str, CheckoutTrustMetadata] | None:
    """Read the startup snapshot from the log, including after a server reload."""
    history = iter(messages)
    for msg in history:
        if msg.role != "system":
            break
        if msg.metadata and "checkout_trust" in msg.metadata:
            return msg.metadata["checkout_trust"]
    # A legacy conversation can first record its boundary in a replacement
    # prompt appended by /model or /tools load rather than the startup prefix.
    for msg in reversed(list(history)):
        if (
            msg.role == "system"
            and msg.pinned
            and msg.metadata
            and "prompt_generation" in msg.metadata
            and "checkout_trust" in msg.metadata
        ):
            return msg.metadata["checkout_trust"]
    return None


def mark_no_workspace(messages: list[Message]) -> list[Message]:
    """Record that the conversation was started without workspace context.

    Stored as metadata on the first startup message, so hooks that would add
    workspace content can still tell after a resume (gptme/gptme#6641).
    """
    if not messages:
        return messages
    first = messages[0]
    metadata: MessageMetadata = {**(first.metadata or {}), "no_workspace": True}
    return [first.replace(metadata=metadata), *messages[1:]]


def has_no_workspace(messages: Iterable[Message]) -> bool:
    """Whether :func:`mark_no_workspace` marked this conversation."""
    return any(
        msg.role == "system" and bool(msg.metadata and msg.metadata.get("no_workspace"))
        for msg in messages
    )


def _checkout_for_workspace(
    trust: dict[str, CheckoutTrustMetadata], workspace: Path | None
) -> CheckoutTrust | None:
    if workspace is not None and (entry := trust.get(str(workspace.absolute()))):
        root, owner = Path(entry["root"]), entry["owner"]
        if root.is_absolute():
            return root, owner
    return None


def _checkout_owner_vouches_for(target: Path, checkout: CheckoutTrust) -> bool:
    """Whether the checkout owner owns every directory from its root to target.

    Starting a session in a directory is the user's decision to trust that
    directory's owner, inside that checkout and nowhere else. So the trusted
    owner is the owner of ``workspace`` (where the session started), and the
    trusted area is its git checkout, or just ``workspace`` without one:

    - Going up, the checkout only extends through directories the same owner
      owns. A ``.git`` in a shared parent owned by someone else must not make
      their ``AGENTS.md`` trusted for a project opened below it.
    - Going down, vouching stops at the first directory the owner does not own.
    - A target outside the checkout, such as a ``/tmp/build-xyz`` another local
      user created, gets no exception, whoever owns it. Paths are resolved, so
      a symlink out of the checkout does not carry the trust along.
    """
    root, owner = checkout
    if not target.is_relative_to(root):
        return False
    below_root = [p for p in (target, *target.parents) if p.is_relative_to(root)]
    return all(_file_owner_uid(dir_path) == owner for dir_path in reversed(below_root))


def find_agent_files_in_tree(
    directory: Path,
    exclude: set[str] | None = None,
    *,
    vouching_workspace: Path | None = None,
    checkout: CheckoutTrust | None = None,
    discovery_aliases: dict[Path, list[Path]] | None = None,
) -> list[Path]:
    """Find agent instruction files from home down to the given directory.

    Discovers instruction files from multiple AI coding tools (AGENTS.md, CLAUDE.md,
    COPILOT.md, GEMINI.md, .github/copilot-instructions.md, .cursorrules,
    .windsurfrules) for cross-tool compatibility.

    Walks from home -> directory (most general first, most specific last), checking
    each directory for agent instruction files. Returns one discovery path per
    resolved target. Names already in ``exclude``, and later aliases of a target
    already returned in this scan (for example ``CLAUDE.md -> AGENTS.md``), are
    skipped. When supplied, ``discovery_aliases`` records all loadable discovery
    locations by resolved target, retaining aliases for startup metadata without
    embedding their content again.

    Used by both :func:`~gptme.prompts.prompt_workspace` at session start and the
    ``agents_md_inject`` hook mid-session when the CWD changes.

    Pass the conversation's recorded ``checkout`` to vouch for its owner.
    Standalone callers can pass ``vouching_workspace`` to discover a boundary
    for this scan. Ownership along the selected path is checked each time.
    """
    result: list[Path] = []
    home_dir = Path.home().resolve()
    target = directory.resolve()
    _exclude = set(exclude or ())
    if vouching_workspace is not None:
        checkout = _trusted_checkout(vouching_workspace)

    dirs_to_check: list[Path] = []
    current = target
    while current != current.parent:  # Stop at filesystem root
        dirs_to_check.append(current)
        if current == home_dir:
            break  # Don't go above home directory
        current = current.parent

    # Reverse: most general (home) first, most specific (target) last
    dirs_to_check.reverse()

    # Files authored for other AI tools — loaded for cross-tool compatibility,
    # but users should be aware they may contain instructions not intended for gptme.
    _cross_tool_files = frozenset({".cursorrules", ".windsurfrules"})

    for dir_path in dirs_to_check:
        for filename in AGENT_FILES:
            agent_file = dir_path / filename
            if agent_file.exists() and _is_loadable_agent_file(agent_file, checkout):
                target_path = agent_file.resolve()
                if discovery_aliases is not None:
                    discovery_aliases.setdefault(target_path, []).extend(
                        _configured_locations(agent_file)
                    )
                resolved = str(target_path)
                if resolved not in _exclude:
                    if filename in _cross_tool_files:
                        logger.debug(
                            "Loading cross-tool instruction file %s"
                            " (authored for a different AI tool — instructions may not be gptme-compatible)",
                            agent_file,
                        )
                    result.append(agent_file)
                    _exclude.add(resolved)

    return result


def prompt_workspace(
    workspace: Path | None = None,
    title="Project Workspace",
    include_path: bool = False,
    include_context_cmd: bool = False,
    include_user_context: bool = True,
    include_runtime_context: bool = True,
    *,
    checkout_trust: dict[str, CheckoutTrustMetadata] | None = None,
    seen_paths: set[str] | None = None,
    reserved_instruction_paths: set[str] | None = None,
) -> Generator[Message, None, None]:
    """Generate the workspace context prompt.

    ``include_context_cmd`` defaults to False. Production prompt construction
    runs ``context_cmd`` separately after a trust check. Passing True still
    requires an existing approval; this helper does not prompt.

    Pass a shared ``seen_paths`` set when assembling agent and project
    workspaces in one prompt so user-level files are attached once.
    ``reserved_instruction_paths`` defers context attachments that a later
    workspace will load as instructions; it never suppresses instruction loading.
    """
    # TODO: update this prompt if the files change
    sections = []

    if workspace is None:
        return

    # Keep the path at the top for direct callers, matching the historical
    # prompt_workspace() ordering. The tree and git status stay at the end.
    # Path is static/deterministic, so include_path controls it independently
    # of include_runtime_context (which gates the volatile tree/git sections).
    if include_path:
        sections.append(f"**Path:** {workspace.resolve()}")

    project = get_project_config(workspace)

    # Agent instruction files: loaded with tree-walking (most general first, most specific last)
    # These are agent instruction files that should always be included
    # Loading order:
    #   1. User config dir (~/.config/gptme/AGENTS.md) - global defaults
    #   2. Walk from home dir down to workspace, loading any AGENTS.md found
    #      e.g., ~/Programming/AGENTS.md -> ~/Programming/gptme/AGENTS.md -> workspace
    agent_files: list[Path] = []  # Agent instruction files (AGENTS.md, etc.)
    captured_instructions: dict[Path, str] = {}
    captured_sources: dict[str, str] = {}
    context_files: list[Path] = []  # Regular context files (README, etc.)
    if seen_paths is None:
        seen_paths = set()
    context_exclude = reserved_instruction_paths or set()
    configured_paths: dict[Path, list[Path]] = {}
    instruction_aliases: dict[Path, list[Path]] = {}
    workspace_resolved = workspace.resolve()
    config_dir = Path(config_path).expanduser().resolve().parent

    # Initialize the loaded agent files ContextVar so the agents_md_inject hook
    # (gptme/hooks/agents_md_inject.py) can check which files were already loaded
    # and skip re-injecting them when the CWD changes mid-session.
    loaded_agent_files = _loaded_agent_files_var.get()
    if loaded_agent_files is None:
        loaded_agent_files = set()
        _loaded_agent_files_var.set(loaded_agent_files)

    # 1. Load user-level agent files from ~/.config/gptme/ (global)
    if include_user_context:
        for filename in AGENT_FILES:
            user_file = config_dir / filename
            # Only regular files: exists() is true for a FIFO or directory, and
            # reading either could block startup or list unread content as an
            # instruction. The tree walk applies the same check.
            if not user_file.is_file():
                continue
            resolved = str(user_file.resolve())
            if resolved in seen_paths:
                continue
            try:
                data = user_file.read_bytes()
            except OSError:
                continue
            warn_if_large_instruction_file(user_file, len(data))
            try:
                # Same order as the attachment reader: UTF-8, then locale.
                user_hash = _content_hash(_decode_instruction_bytes(data, strict=True))
            except UnicodeDecodeError:
                # The attachment reader cannot decode it either, so it
                # would never reach the model. Embed it escaped, as the
                # tree walk does, so its hash is recorded and server
                # mode does not inject it a second time.
                content = _decode_instruction_bytes(data)
                captured_instructions[user_file] = content
                user_hash = _content_hash(content)
            # Record the file only after a successful read: a directory, FIFO,
            # or unreadable file must not be listed as a MUST-FOLLOW instruction.
            agent_files.append(user_file)
            seen_paths.add(resolved)
            loaded_agent_files.add(resolved)
            loaded_agent_files.add(f"{_HASH_PREFIX}{user_hash}")
            # Server mode rebuilds the loaded set from this metadata;
            # without it a same-content file in the tree is re-injected.
            captured_sources[resolved] = user_hash
            logger.debug(f"Loaded user-level agent file: {user_file}")

    # 2. Walk from home down to workspace, loading any AGENT_FILES found
    #    Uses find_agent_files_in_tree() -- shared with the agents_md_inject hook
    #    With include_user_context=False only files inside the workspace load:
    #    eval workspaces often live under ~/.local/share/gptme/, so the walk would
    #    otherwise leak ~/AGENTS.md, but the workspace's own AGENTS.md is the task's.
    checkout = (
        _trusted_checkout(workspace)
        if checkout_trust is None
        else _checkout_for_workspace(checkout_trust, workspace)
    )
    for agent_file in find_agent_files_in_tree(
        workspace_resolved,
        exclude=seen_paths,
        checkout=checkout,
        discovery_aliases=instruction_aliases,
    ):
        if not include_user_context and (
            not agent_file.resolve().is_relative_to(workspace_resolved)
            # a workspace that is the home dir: ~/AGENTS.md is the user's file.
            # Not keyed on the discovered path's scope: a ~/AGENTS.md link into
            # the workspace is the only path discovery returns for that target.
            or workspace_resolved == Path.home().resolve()
        ):
            continue  # an ancestor's file, such as ~/AGENTS.md
        try:
            content = read_agent_file(agent_file, checkout=checkout)
        except (OSError, UnicodeError) as exc:
            logger.warning("Could not read agent file %s: %s", agent_file, exc)
            continue
        resolved = str(agent_file.resolve())
        if resolved in seen_paths:
            continue
        content_hash = _content_hash(content)
        agent_files.append(agent_file)
        captured_instructions[agent_file] = content
        captured_sources[resolved] = content_hash
        seen_paths.add(resolved)
        loaded_agent_files.add(resolved)
        loaded_agent_files.add(f"{_HASH_PREFIX}{content_hash}")
        logger.debug(f"Loaded agent file from tree: {agent_file}")

    # Determine which additional file patterns to use (from config or defaults)
    if project is None or project.files is None:
        # No project config or no files specified in config
        file_patterns = DEFAULT_CONTEXT_FILES
        if project is None:
            logger.debug("No project config found, using default context files")
        else:
            logger.debug(
                "Project config has no files specified, using default context files"
            )
    else:
        # Project config exists with files explicitly set (could be empty list)
        file_patterns = project.files
        if not project.files:
            logger.debug(
                "Project config has files explicitly set to empty, not including any files"
            )

    # Process file patterns (additional files from config/defaults)
    for fileglob in file_patterns:
        # expand user
        fileglob = str(Path(fileglob).expanduser())
        # expand with glob
        try:
            new_files = _sorted_workspace_matches(workspace, fileglob)
        except ValueError as e:
            # One bad entry must not make the workspace unstartable.
            logger.warning(f"Skipping invalid file glob '{fileglob}': {e}")
            continue
        if new_files:
            for f in new_files:
                # Validate file is within workspace (prevent path traversal)
                try:
                    f.resolve().relative_to(workspace_resolved)
                    resolved = str(f.resolve())
                    # Record the matched location even when its target was
                    # already loaded, as for user-configured files below.
                    configured_paths.setdefault(f.resolve(), []).extend(
                        _configured_locations(f)
                    )
                    # Skip if already loaded (e.g., from agent files)
                    if resolved not in seen_paths and resolved not in context_exclude:
                        context_files.append(f)
                        seen_paths.add(resolved)
                except ValueError:
                    logger.warning(
                        f"Skipping file outside workspace: {f} (from glob '{fileglob}')"
                    )
                except (OSError, RuntimeError) as e:
                    logger.warning(f"Skipping unresolvable file {f}: {e}")
        else:
            # Only warn for explicitly configured files, not defaults
            if project and project.files is not None:
                logger.warning(
                    f"File glob '{fileglob}' specified in project config does not match any files."
                )

    # Also include user-level files from ~/.config/gptme/config.toml
    # Resolution rules:
    # - Absolute paths: used as-is
    # - ~ expansion supported
    # - Relative paths: resolved relative to the config directory (e.g. ~/.config/gptme)
    if include_user_context:
        for configured, p in resolve_prompt_file_paths(
            _user_prompt_files(), config_dir
        ):
            rp = str(p)
            # Keep the final file symlink's origin in the startup message
            # (see _configured_locations for how directory symlinks count).
            # Always record the alias so that symlinked files pointing to
            # the same content as an earlier entry are still tracked — their
            # configured paths matter for the foreign-workspace exemption.
            configured_paths.setdefault(p, []).extend(_configured_locations(configured))
            if rp not in seen_paths and rp not in context_exclude:
                context_files.append(p)
                seen_paths.add(rp)

    # Apply exclude patterns from project config (glob-matched against file names and paths)
    if project and project.exclude:
        before_count = len(context_files)
        workspace_bases = (workspace, workspace.absolute(), workspace_resolved)

        def _is_excluded(f: Path, patterns: list[str]) -> bool:
            assert workspace is not None
            # Glob matches are relative to the workspace as given, which may
            # be a symlink or relative path, so try both spellings.
            rels: list[str] = []
            for base in workspace_bases:
                try:
                    rels.append(str(f.relative_to(base)))
                except ValueError:
                    pass
            for pat in patterns:
                if fnmatch.fnmatch(f.name, pat):
                    return True
                if any(fnmatch.fnmatch(rel, pat) for rel in rels):
                    return True
            return False

        kept_files = [f for f in context_files if not _is_excluded(f, project.exclude)]
        # Shared seen_paths is "attached in this prompt", not "considered here".
        # Drop excluded context files so a later workspace can still attach them
        # (agent exclude of a user [prompt].files entry must not hide it from
        # the project). Keep paths also loaded as agent instruction files.
        agent_resolved = {str(f.resolve()) for f in agent_files}
        seen_paths.difference_update(
            {str(f.resolve()) for f in context_files}
            - {str(f.resolve()) for f in kept_files}
            - agent_resolved
        )
        context_files = kept_files
        # Recorded aliases are evidence of what startup loaded, so an excluded
        # alias of a file loaded through another path must not count either.
        configured_paths = {
            target: [a for a in aliases if not _is_excluded(a, project.exclude)]
            for target, aliases in configured_paths.items()
        }
        excluded_count = before_count - len(context_files)
        if excluded_count:
            logger.debug(
                f"Excluded {excluded_count} file(s) via project config exclude patterns"
            )

    if include_runtime_context:
        sections.extend(_workspace_runtime_sections(workspace))

    if sections:
        yield Message("system", f"# {title}\n\n" + "\n\n".join(sections))

    def _startup_metadata(files: "list[FilePath]") -> "MessageMetadata | None":
        roots = _startup_agent_roots(files)
        return {"startup_agent_roots": roots} if roots else None

    def _startup_agent_roots(files: "list[FilePath]") -> list[str]:
        """Agent workspaces whose instruction files these loaded files are.

        Each file counts at the location it was loaded from, at its target,
        and at every configured alias of that target (including aliases
        deduplicated against an earlier agent or context file), but only where
        it is the workspace's own root instruction file. The resolved roots are
        recorded now, so the agents_md_inject hook never re-derives them from
        a filesystem that may have changed since.
        """
        roots: list[str] = []
        for f in files:
            if not isinstance(f, Path):
                continue
            target = f.resolve()
            for location in (
                *_configured_locations(f),
                target,
                *configured_paths.get(target, []),
                *instruction_aliases.get(target, []),
            ):
                if not _is_agent_instruction_file(location):
                    continue
                found = _nearest_agent_root(location.parent)
                if found is None or str(found[0]) in roots:
                    continue
                # Only the workspace's own root instruction file (AGENTS.md,
                # .github/copilot-instructions.md, ...) carries its identity;
                # scoped rules such as docs/AGENTS.md do not. Compare against
                # the location's own prefix, which may be lexical.
                for pattern in AGENT_FILES:
                    parts = Path(pattern).parts
                    if (
                        location.parts[-len(parts) :] == parts
                        and Path(*location.parts[: -len(parts)]).resolve() == found[0]
                    ):
                        roots.append(str(found[0]))
                        break
        return roots

    # Yield agent instruction files first with explicit framing
    valid_agent_files: list[FilePath] = [f for f in agent_files if f.exists()]
    # A separate agent section may have embedded every target already. Retain
    # this workspace's discovery identity without attaching the content twice.
    instruction_metadata_files: list[FilePath] = [
        *valid_agent_files,
        *(p for p in instruction_aliases if str(p) in loaded_agent_files),
    ]
    metadata: MessageMetadata = _startup_metadata(instruction_metadata_files) or {}
    if valid_agent_files:
        agent_file_list = "\n".join(f"- {file}" for file in valid_agent_files)
        if captured_sources:
            metadata["startup_agent_instructions"] = captured_sources
        yield Message(
            "system",
            "## Agent Instructions\n\n"
            "The following files contain user-defined rules, preferences, and workflows. "
            "**You MUST follow these instructions** - they take precedence over default behaviors.\n\n"
            f"{agent_file_list}"
            + "".join(
                "\n\n" + md_codeblock(path, content)
                for path, content in captured_instructions.items()
            ),
            files=[f for f in valid_agent_files if f not in captured_instructions],
            metadata=metadata or None,
        )
    elif metadata:
        yield Message(
            "system",
            "## Agent Instructions\n\n"
            "This workspace's instruction targets were already loaded above.",
            metadata=metadata,
        )

    # Yield context files separately (informational, not directives)
    valid_context_files: list[FilePath] = [f for f in context_files if f.exists()]
    context_metadata_files: list[FilePath] = [
        *valid_context_files,
        *(p for p in configured_paths if str(p) in seen_paths),
    ]
    context_metadata = _startup_metadata(context_metadata_files)
    if valid_context_files:
        context_file_list = "\n".join(f"- {file}" for file in valid_context_files)
        yield Message(
            "system",
            f"## Selected files\n\nRead more with `cat`.\n\n{context_file_list}",
            files=valid_context_files,
            metadata=context_metadata,
        )
    elif context_metadata:
        yield Message(
            "system",
            "## Selected files\n\n"
            "This workspace's selected file targets were already loaded above.",
            metadata=context_metadata,
        )

    # Load persistent memories from all layered roots (project, CC, agent, user).
    # This makes memories written by any harness (gptme, Claude Code, Codex) visible
    # in gptme sessions — the cross-harness read path for #3625.
    memory_budget = _memory_prompt_budget() if include_user_context else 0
    if memory_budget > 0:
        try:
            roots = resolve_roots(workspace_resolved)
            existing_roots = [r for r in roots if r.exists]
            if existing_roots:
                parts: list[str] = []
                loaded_roots: list[MemoryRoot] = []
                remaining = memory_budget
                for root in existing_roots:
                    # Separators count against the shared prompt budget too.
                    separator_bytes = 2 if parts else 0
                    available = remaining - separator_bytes
                    if available <= 0:
                        break
                    try:
                        root_store = MemoryStore([root])
                        charged_bytes: int | None = None
                        policy_path = root.path / POLICY_FILENAME
                        if policy_path.is_symlink():
                            raise ValueError(
                                "memory index policy must not be a symlink"
                            )
                        entries = list(root_store.entries())
                        if policy_path.exists():
                            # A policy is authoritative even with no entries.
                            # Missing selections or overflow must never revive
                            # an obsolete on-disk MEMORY.md through fallback.
                            root_content = root_store.render_root_index(
                                budget=available
                            ).strip()
                        elif entries:
                            # Preserve an unmanaged MEMORY.md as the authoritative
                            # compatibility view, then add entries it does not link.
                            # Normal saves already put their pointers in MEMORY.md;
                            # rendering every entry before appending that file would
                            # inject those memories twice and consume the shared budget.
                            index_path = root.path / "MEMORY.md"
                            raw = b""
                            if index_path.is_file() and not index_path.is_symlink():
                                with index_path.open("rb") as binary_index_file:
                                    raw = binary_index_file.read(available + 1)
                            legacy = (
                                raw[:available].decode("utf-8", errors="ignore").strip()
                            )

                            if len(raw) > available:
                                # The compatibility index consumed this root's budget.
                                # Do not parse a partial link or append pointers that may
                                # duplicate links in the undisplayed suffix.
                                root_content = legacy
                            else:
                                # Match only local .md destinations, including relative
                                # paths and optional anchors. Parenthesized destinations,
                                # URLs, and Markdown titles stay unmatched; parsing arbitrary
                                # Markdown correctly would require a real parser.
                                linked_filenames = set()
                                for match in re.finditer(
                                    r"]\((?:<(?P<angle>[^<>():]+\.md)>|"
                                    r"(?P<plain>[^<>():]+\.md))(?:#[^)]+)?\)",
                                    legacy,
                                ):
                                    target = (
                                        match.group("angle") or match.group("plain")
                                    ).removeprefix("./")
                                    # Only root-relative links identify an entry in
                                    # this root; a subdirectory basename can collide.
                                    if "/" not in target:
                                        linked_filenames.add(target.split("#", 1)[0])
                                missing_entries = [
                                    entry
                                    for entry in entries
                                    if entry.filename not in linked_filenames
                                ]
                                root_content = legacy
                                entry_budget = available - len(legacy.encode("utf-8"))
                                if legacy:
                                    entry_budget -= (
                                        2  # separator before generated entries
                                    )
                                if missing_entries and entry_budget > 0:
                                    try:
                                        generated = root_store.render_index(
                                            missing_entries, budget=entry_budget
                                        ).strip()
                                    except ValueError:
                                        # The preserved legacy view leaves too little room
                                        # even for the generated index header.
                                        generated = ""
                                    if generated:
                                        root_content = (
                                            legacy + "\n\n" + generated
                                            if legacy
                                            else generated
                                        )
                        else:
                            # Keep legacy index-only roots compatible, bounding
                            # the read itself rather than slicing a full read.
                            index_path = root.path / "MEMORY.md"
                            if not index_path.is_file() or index_path.is_symlink():
                                continue
                            with index_path.open("rb") as binary_index_file:
                                raw = binary_index_file.read(available)
                            root_content = raw.decode("utf-8", errors="ignore").strip()
                            charged_bytes = len(raw)
                    except Exception as e:
                        logger.warning(
                            "Failed to load memory root %s: %s", root.path, e
                        )
                        continue
                    if root_content:
                        parts.append(root_content)
                        loaded_roots.append(root)
                        remaining -= separator_bytes + (
                            charged_bytes
                            if charged_bytes is not None
                            else len(root_content.encode("utf-8"))
                        )
                if parts:
                    # A path does not say which scope to save a correction to.
                    sources = [f"`{r.path}`, scope: {r.scope}" for r in loaded_roots]
                    if len(parts) == 1:
                        source, memory_content = sources[0], parts[0]
                    else:
                        source = "several folders, named above each list"
                        memory_content = "\n\n".join(
                            f"From {src}:\n\n{part}"
                            for src, part in zip(sources, parts, strict=True)
                        )
                    yield Message(
                        "system",
                        f"## Persistent Memory\n\n"
                        f"The following memories are shared across sessions "
                        f"(from {source}):\n\n{memory_content}",
                    )
                    logger.debug(
                        "Loaded %d memory indexes from %d root(s): %s",
                        len(parts),
                        len(existing_roots),
                        [r.scope for r in existing_roots],
                    )
        except Exception as e:
            logger.debug(f"Failed to load layered memory: {e}")

    # Computed context last (changes most often, least cacheable).
    # Opt-in only: get_prompt() runs context_cmd after a TOFU check. Direct
    # callers that pass True still need an existing approval (no prompt here).
    #
    # Use check_project_trust() (full project hash) rather than the shell-only
    # check: startup stores one approval over every trust-gated surface, so a
    # project that also has [env], MCP, plugin paths or RAG would otherwise miss
    # its approval here and silently drop an approved context_cmd. With
    # interactive=False this never prompts; the legacy shell-only approval is
    # still honored for configs that predate the full-hash scheme.
    if include_context_cmd and project and project.context_cmd:
        from ..config.trust import check_project_trust

        if check_project_trust(project, workspace, interactive=False) and (
            cmd_output := get_project_context_cmd_output(project.context_cmd, workspace)
        ):
            yield Message("system", "## Computed context\n\n" + cmd_output)


def _dir_has_entries(path: Path) -> bool:
    try:
        return path.is_dir() and any(path.iterdir())
    except OSError:
        return False


def _loaded_lessons(workspace: Path) -> "dict[Path, Lesson]":
    """The lessons and skills a session in *workspace* loads, by relative path."""
    from ..lessons.index import LessonIndex
    from ..util.workspace import current_workspace, workspace_scope

    with workspace_scope(workspace):
        root = current_workspace()
        return {
            lesson.path.relative_to(root): lesson
            for lesson in LessonIndex().lessons
            if lesson.path.is_relative_to(root)
        }


def format_other_agent_files_notice(
    workspace: Path, *, lessons_loaded: bool = True
) -> str | None:
    """Summarize in one line which other-agent files in *workspace* gptme uses or skips.

    Cursor rules and skills reach the model through the lessons tool, so without
    it (``lessons_loaded=False``) they count as skipped.
    """
    used: list[str] = []
    skipped: list[str] = []
    checkout = _trusted_checkout(workspace)
    for filename in AGENT_FILES:
        if (workspace / filename).is_file():
            # The loader's own check: a link may point elsewhere in its checkout,
            # and the checkout's owner vouches for the files in it.
            loadable = _is_loadable_agent_file(workspace / filename, checkout)
            (used if loadable else skipped).append(filename)
    via_lessons = used if lessons_loaded else skipped

    # Ask the index: it leaves out templates, hidden directories, links out of
    # the workspace and skills the user has under the same name. The line must
    # not claim a file that never loads.
    lesson_dirs = [
        name
        for name in (".cursor/rules", ".claude/skills", ".agents/skills")
        if _dir_has_entries(workspace / name)
    ]
    lessons = _loaded_lessons(workspace) if lesson_dirs else {}
    # Rules only arrive by auto-inclusion; skills can also be read when asked for.
    rules_arrive = get_config().get_env_bool("GPTME_LESSONS_AUTO_INCLUDE", True)
    for name in lesson_dirs:
        loaded = any(
            path.is_relative_to(name)
            # Manual Cursor rules (neither alwaysApply nor globs) are only
            # listed by path.
            and (
                name != ".cursor/rules"
                or rules_arrive
                and (lesson.metadata.always_apply or lesson.metadata.globs)
            )
            for path, lesson in lessons.items()
        )
        (via_lessons if loaded else skipped).append(name)

    skipped.extend(
        rel_file
        for rel_file in (".mcp.json", ".cursor/mcp.json", ".codex/config.toml")
        if (workspace / rel_file).is_file()
    )
    skipped.extend(
        rel_dir
        for rel_dir in (".claude/agents", ".codex/rules", ".codex/skills")
        if _dir_has_entries(workspace / rel_dir)
    )

    if not used and not skipped:
        return None
    if used and skipped:
        return (
            f"Agent files: using {', '.join(used)} (not loaded: {', '.join(skipped)})"
        )
    if used:
        return f"Agent files: using {', '.join(used)}"
    return f"Agent files: not loaded: {', '.join(skipped)}"
