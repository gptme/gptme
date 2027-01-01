"""Keep what gptme's own file tools replace, once per turn, so a turn can be taken back.

A turn is what one user message starts, up to the next one. Before the first
write of a turn to a path, the file's earlier bytes are kept in
``<logdir>/file-history/<turn>/``, with a ``manifest.json`` that records whether
the file existed and its hash after gptme's last write. Taking a turn back
restores those bytes, or removes a file the turn created, but never overwrites a
file somebody changed since without being told to (``force``).

Only gptme's own file tools are covered. Shell commands are not: callers name
them instead of pretending they were taken back.
"""

from __future__ import annotations

import difflib
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..logmanager import LogManager
    from ..message import Message

logger = logging.getLogger(__name__)

HISTORY_DIR = "file-history"
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_CONVERSATION_BYTES = 200 * 1024 * 1024
MAX_AGE_SECONDS = 14 * 24 * 3600
MAX_DIFF_BYTES = 200_000


def open_regular(path: Path) -> BinaryIO:
    """Open a file for reading; OSError for a pipe or device, which could wait forever."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"Not a regular file: {path}")
    return os.fdopen(fd, "rb")


def _hash(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with open_regular(path) as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
        return digest.hexdigest()
    except FileNotFoundError:
        return None


def starts_turn(msg: Message) -> bool:
    """Whether ``msg`` is a prompt that starts a turn.

    Neither a command nor a prompt gptme wrote itself does. The checkpoint request
    of automatic compaction comes mid-turn; counted as a start, it split the files
    of one prompt over two turns.
    """
    from ..tools.complete import _is_harness_user_message
    from .content import is_message_command

    return (
        msg.role == "user"
        and not _is_harness_user_message(msg)
        and not is_message_command(msg.content)
    )


def turn_id(manager: LogManager) -> str | None:
    """Id of the turn the newest user message started; None if there is none."""
    # Not ``log``: compaction can drop the message that started a long turn.
    for msg in reversed(manager.history_log.messages):
        if starts_turn(msg):
            return msg.timestamp.strftime("%Y%m%dT%H%M%S%f")
    return None


def turns_of_tail(messages, n: int) -> tuple[list[str], tuple[str, int] | None]:
    """Turns wholly inside the last ``n`` messages, newest first, and the partly undone one.

    The second value is ``(turn, k)`` for a turn whose start stays, where
    ``/undo k`` would undo all of it; None if no turn is cut in two.
    """
    from .content import is_message_command

    cut = len(messages) - n
    prompts = [
        (i, m.timestamp.strftime("%Y%m%dT%H%M%S%f"))
        for i, m in enumerate(messages)
        if m.role == "user" and not is_message_command(m.content)
    ]
    starts = [(i, turn) for i, turn in prompts if starts_turn(messages[i])]
    # All ``prompts``: older versions kept files under the id of one gptme wrote.
    # Messages from before gptme stored timestamps all get the file's, so ids can
    # repeat; each is offered once.
    whole = list(dict.fromkeys(turn for i, turn in reversed(prompts) if i >= cut))
    before = [(i, turn) for i, turn in starts if i < cut]
    partial = None
    if before and 0 <= cut < len(messages) and all(i != cut for i, _ in starts):
        i, turn = before[-1]
        partial = (turn, len(messages) - i)
    return whole, partial


def turn_compacted_away(history, removed) -> tuple[str, int] | None:
    """The turn that ``removed`` belongs to when the view no longer has its start.

    ``removed`` are messages of a compacted view. Returns the turn's id and where
    the first of them is in ``history``; None if ``history`` has none of them.
    """
    # Matched from the end: messages from before gptme stored timestamps share one.
    start = len(history)
    for m in reversed(removed):
        for i in range(start - 1, -1, -1):
            if (history[i].role, history[i].timestamp) == (m.role, m.timestamp):
                start = i
                break
    if start == len(history):
        return None
    for m in reversed(history[: start + 1]):
        if starts_turn(m):
            return m.timestamp.strftime("%Y%m%dT%H%M%S%f"), start
    return None


# One plain git command that only reads; anything chained or redirected is not.
_GIT_READ = re.compile(
    r"git (?:status|log|show|diff|blame|ls-files|rev-parse)\b(?!.*--output)[^;&|<>$`\n]*"
)
_CD = re.compile(r"cd [\w./~-]+")
# Output that goes to no file: `2>/dev/null`, `2>&1`.
_NO_FILE_REDIRECT = re.compile(r"\s2>(?:\s?/dev/null|&1)(?=\s|$)")


def turn_at_view_start(manager: LogManager) -> str | None:
    """Id of the turn a compacted view begins in; None if the view has its prompt."""
    if not manager.current_view:
        return None
    history = manager.history_log.messages
    before = itertools.takewhile(lambda m: not starts_turn(m), manager.log.messages)
    # From the end: the view begins with a copy of the system prompt and a summary.
    for m in reversed(list(before)):
        if away := turn_compacted_away(history, [m]):
            return away[0]
    return None


def _only_reads(command: str) -> bool:
    """Whether every part of a shell command is known to only read."""
    from ..tools.shell_validation import is_allowlisted

    text = _NO_FILE_REDIRECT.sub("", command.strip())
    return is_allowlisted(text) or all(
        _CD.fullmatch(part) or _GIT_READ.fullmatch(part) or is_allowlisted(part)
        for part in map(str.strip, text.split("&&"))
    )


# gptme's own file tools, whose earlier versions are kept.
_FILE_TOOLS = ("save", "append", "patch", "patch_many", "morph", "hashline_edit")

# Fallback langtag -> tool name map used when tools are not initialized yet
# (e.g. a fresh gptme-server before init_tools() runs).
_FALLBACK_LANGTAGS = {
    "shell": "shell",
    "sh": "shell",
    "bash": "shell",
    "zsh": "shell",
    "tmux": "tmux",
    "ipython": "ipython",
    "python": "ipython",
    "py": "ipython",
    "save": "save",
    "append": "append",
    "patch": "patch",
    "patch_many": "patch_many",
    "morph": "morph",
    "hashline_edit": "hashline_edit",
    "convert": "convert",
}


def _call_status(messages, i: int, index: int, use) -> str | None:
    """``tool_status`` of the ``index``-th call in message ``i``; None if it has none."""
    for m in messages[i + 1 :]:
        if m.role == "assistant":
            break  # ids can repeat in later replies
        meta = m.metadata or {}
        # Only the last message of a native call carries its id.
        own = meta.get("tool_call") == index or (
            use.call_id and m.call_id == use.call_id
        )
        if own and (status := meta.get("tool_status")):
            return status
    return None


def _tool_uses_in_turn(
    messages, turn: str, from_index: int, skip: tuple[str, ...] = ("denied",)
):
    """Tool calls the assistant made in ``turn``, at or after ``from_index``.

    Calls whose result has a status in ``skip`` are left out; a denied one
    never ran.
    """
    from ..codeblock import Codeblock
    from ..tools import get_tools
    from ..tools.base import ToolUse

    tools_loaded = bool(get_tools())
    current = None
    for i, m in enumerate(messages):
        if starts_turn(m):
            current = m.timestamp.strftime("%Y%m%dT%H%M%S%f")
        elif m.role == "assistant" and current == turn and i >= from_index:
            # `/model` or `/tools` may have switched the format since.
            made_in = (m.metadata or {}).get("tool_format")
            uses = list(ToolUse.iter_from_content(m.content, made_in))
            if (
                not tools_loaded
                and not any(u._format == "markdown" for u in uses)
                and made_in in (None, "markdown")
                and m.content.count("`") >= 6
            ):
                for cb in Codeblock.iter_from_markdown(m.content):
                    tag = (cb.lang or "").split()[0].lower() if cb.lang else ""
                    if tool_name := _FALLBACK_LANGTAGS.get(tag):
                        args = (
                            [cb.lang]
                            if tool_name in ("save", "append", "patch")
                            else cb.lang.split()[1:]
                        )
                        uses.append(
                            ToolUse(
                                tool_name,
                                args,
                                cb.content,
                                start=cb.start,
                                _format="markdown",
                            )
                        )
            for index, use in enumerate(uses):
                if _call_status(messages, i, index, use) not in skip:
                    yield use


def _target_of(use) -> str:
    """The file or files a call of one of gptme's file tools names."""
    kwargs = use.kwargs or {}
    if path := kwargs.get("path"):
        return str(path)
    patches = kwargs.get("patches")
    if isinstance(patches, str):
        try:
            patches = json.loads(patches)
        except ValueError:
            patches = None
    if isinstance(patches, list):
        return " ".join(
            str(p["path"]) for p in patches if isinstance(p, dict) and "path" in p
        )
    # A code block's arguments start with the tool's own name.
    return " ".join(use.args or []).removeprefix(f"{use.tool} ")


def edits_without_history(
    logdir: Path, messages, turn: str, *, from_index: int = 0
) -> list[str]:
    """File edits of ``turn`` when nothing at all was kept for it.

    That is a turn from before a fork, from an older gptme, or one that was
    dropped for its age or size. ``/undo`` must not stay silent about its files.
    A declined or failed edit changed nothing, and nothing is kept for it either.
    """
    if (Path(logdir) / HISTORY_DIR / turn).exists():
        return []
    found = [
        f"{use.tool} {_target_of(use)}".strip()
        for use in _tool_uses_in_turn(
            messages, turn, from_index, skip=("denied", "failed")
        )
        if use.tool in _FILE_TOOLS
    ]
    return list(dict.fromkeys(found))


def commands_in_turn(messages, turn: str, *, from_index: int = 0) -> list[str]:
    """Commands run in ``turn`` that may have changed files gptme can't take back.

    Only messages at or after ``from_index`` count: a partly undone turn reports
    the commands in the part that was removed, and earlier turns that share the
    id (old messages without a timestamp) stay out.
    """
    from ..tools import get_tool
    from ..tools._allowlist import is_mcp_allowlist_entry

    found: list[str] = []
    for use in _tool_uses_in_turn(messages, turn, from_index):
        if use.tool in ("shell", "tmux", "ipython"):
            # Native tool calls carry their input in kwargs, not content.
            arg = "code" if use.tool == "ipython" else "command"
            text = use.content or str((use.kwargs or {}).get(arg, ""))
            # Everything but commands known to only read: a missed one would
            # look as if /undo had taken it back.
            if use.tool != "shell" or not _only_reads(text):
                lines = text.strip().splitlines() or [""]
                # Name the line that may write, not a harmless one before it.
                line = lines[0]
                if use.tool == "shell":
                    line = next((ln for ln in lines if not _only_reads(ln)), line)
                found.append(line.strip()[:80])
        elif use.tool == "convert":
            kwargs = use.kwargs or {}
            if str(kwargs.get("dry_run", "")).lower() != "true":
                found.append(f"convert {kwargs.get('output_path', '')}".strip())
        elif spec := get_tool(use.tool):
            if spec.is_mcp and "read-only" not in spec.hints:
                found.append(use.tool)
        elif is_mcp_allowlist_entry(use.tool):
            # Its server was unloaded since, and what the tool may do with it.
            found.append(use.tool)
    return found


def _manifest_path(turn_dir: Path) -> Path:
    return turn_dir / "manifest.json"


def _load(turn_dir: Path) -> dict:
    try:
        return json.loads(_manifest_path(turn_dir).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"files": {}}


def _save(turn_dir: Path, manifest: dict) -> None:
    from .file_write import write_private_text

    write_private_text(_manifest_path(turn_dir), json.dumps(manifest, indent=1))


def _current_turn_dir() -> Path | None:
    from ..logmanager import LogManager

    manager = LogManager.get_current_log()
    if manager is None or manager.logdir is None:
        return None
    turn = turn_id(manager)
    if turn is None:
        return None
    return Path(manager.logdir) / HISTORY_DIR / turn


def before_write(path: Path) -> None:
    """Keep ``path``'s bytes before this turn's first write to it. Never raises."""
    try:
        turn_dir = _current_turn_dir()
        if turn_dir is None:
            return
        path = path.resolve()
        key = str(path)
        turn_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        manifest = _load(turn_dir)
        known = manifest["files"].get(key)
        if known and not known.get("taken_back"):
            # Somebody edited it between two of our writes. Only the version from
            # before the turn is kept, so taking it back must ask first.
            if "after" in known and _hash(path) != known["after"]:
                known["edited"] = True
                _save(turn_dir, manifest)
            return
        entry: dict = {"existed": path.exists(), "kept": True}
        if entry["existed"]:
            info = path.stat()
            size = info.st_size
            entry["size"] = size
            entry["mode"] = stat.S_IMODE(info.st_mode)
            if size > MAX_FILE_BYTES:
                entry["kept"] = False
            else:
                blob = hashlib.sha256(key.encode()).hexdigest()[:24]
                shutil.copyfile(path, turn_dir / blob)
                entry["blob"] = blob
        manifest["files"][key] = entry
        _save(turn_dir, manifest)
        prune(turn_dir.parent, keep=(turn_dir,))
    except Exception as exc:  # keeping history must never stop a write
        logger.warning(f"Could not keep the earlier version of {path}: {exc}")


def _unchanged(path: Path, turn_dir: Path, entry: dict) -> bool:
    """Whether ``path`` still holds what ``before_write`` kept for it."""
    if not entry.get("existed"):
        return not path.exists()
    if not entry.get("kept"):
        # Too large to keep: the earlier size is all that can be compared.
        try:
            return path.stat().st_size == entry.get("size")
        except OSError:
            return False
    try:
        return (turn_dir / entry["blob"]).read_bytes() == path.read_bytes()
    except OSError:
        return False


def forget(path: Path) -> None:
    """Drop the entry ``before_write`` made unless the failed write changed the file.

    A write that failed partway may have left bytes behind. The kept original is
    then the only way a take-back can restore the file, so the entry stays; it
    has no ``after`` hash, so taking it back asks before overwriting.
    """
    try:
        turn_dir = _current_turn_dir()
        if turn_dir is None or not turn_dir.exists():
            return
        manifest = _load(turn_dir)
        key = str(path.resolve())
        entry = manifest["files"].get(key)
        if entry is None or "after" in entry:
            return  # an earlier write of this turn succeeded: keep its entry
        if not _unchanged(Path(key), turn_dir, entry):
            return
        del manifest["files"][key]
        if "blob" in entry:
            (turn_dir / entry["blob"]).unlink(missing_ok=True)
        _save(turn_dir, manifest)
    except Exception as exc:
        logger.warning(f"Could not drop the record for {path}: {exc}")


def unmodified_in_current_turn() -> list[Path]:
    """Paths in the current turn whose on-disk bytes still match gptme's last write."""
    try:
        turn_dir = _current_turn_dir()
        if turn_dir is None or not turn_dir.exists():
            return []
        manifest = _load(turn_dir)
        out: list[Path] = []
        for key, entry in manifest["files"].items():
            if (
                entry.get("taken_back")
                or entry.get("edited")
                or not entry.get("kept")
                or "after" not in entry
            ):
                continue
            path = Path(key)
            try:
                if _hash(path) == entry["after"]:
                    out.append(path)
            except OSError:
                continue  # one unreadable file must not hide the others
        return out
    except Exception as exc:
        logger.warning(f"Could not check current turn history: {exc}")
        return []


def after_write(path: Path) -> None:
    """Record the hash gptme left ``path`` with, to notice later changes."""
    try:
        turn_dir = _current_turn_dir()
        if turn_dir is None or not turn_dir.exists():
            return
        manifest = _load(turn_dir)
        entry = manifest["files"].get(str(path.resolve()))
        if entry is None:
            return
        entry["after"] = _hash(path)
        _save(turn_dir, manifest)
    except Exception as exc:
        logger.warning(f"Could not record the change to {path}: {exc}")


def _origin(name: str) -> str:
    """The turn that a ``<turn>-back-<ns>`` directory belongs to."""
    return name.split("-back-")[0]


def prune(history: Path, now: float | None = None, keep: tuple[Path, ...] = ()) -> None:
    """Drop turns older than 14 days, then the oldest until under 200 MB.

    A turn goes or stays together with its ``-back-`` directories: without them
    it can't be put back. Turns in ``keep`` are never dropped, and the newest
    not for its size.
    """
    now = time.time() if now is None else now
    turns: dict[str, list[Path]] = {}
    for directory in sorted(p for p in history.iterdir() if p.is_dir()):
        turns.setdefault(_origin(directory.name), []).append(directory)
    kept = {_origin(p.name) for p in keep}

    def drop(turn: str) -> None:
        for directory in turns[turn]:
            shutil.rmtree(directory, ignore_errors=True)

    sizes = {}
    for turn, directories in turns.items():
        newest = max(d.stat().st_mtime for d in directories)
        if turn not in kept and now - newest > MAX_AGE_SECONDS:
            drop(turn)
            continue
        sizes[turn] = sum(f.stat().st_size for d in directories for f in d.iterdir())
    total = sum(sizes.values())
    for turn in sizes:  # oldest first; the newest turn always stays
        if total <= MAX_CONVERSATION_BYTES:
            break
        if turn == max(turns) or turn in kept:
            continue
        drop(turn)
        total -= sizes[turn]


@dataclass
class TurnChanges:
    turn: str
    changed: list[Path] = field(default_factory=list)
    created: list[Path] = field(default_factory=list)
    not_kept: list[Path] = field(default_factory=list)
    # Changed by somebody else since gptme's last write in this turn.
    changed_since: list[Path] = field(default_factory=list)
    # Could not be written back (a hard link, a folder others can write to).
    failed: list[Path] = field(default_factory=list)

    @property
    def paths(self) -> list[Path]:
        return self.changed + self.created + self.not_kept


def changes(logdir: Path, turn: str) -> TurnChanges | None:
    """What gptme's file tools changed in ``turn``; None if it changed nothing."""
    turn_dir = Path(logdir) / HISTORY_DIR / turn
    if not turn_dir.exists():
        return None
    result = TurnChanges(turn)
    for key, entry in _load(turn_dir)["files"].items():
        path = Path(key)
        if entry.get("taken_back"):
            continue
        if not entry["kept"]:
            result.not_kept.append(path)
            continue
        (result.changed if entry["existed"] else result.created).append(path)
        try:
            same = not entry.get("edited") and _hash(path) == entry.get("after")
        except OSError:
            same = False
        if not same:
            result.changed_since.append(path)
    return result if result.paths else None


def kept_bytes(logdir: Path, turn: str, path: Path) -> bytes:
    """``path`` as it was before ``turn``; empty if it did not exist."""
    turn_dir = Path(logdir) / HISTORY_DIR / turn
    entry = _load(turn_dir)["files"][str(path)]
    return (turn_dir / entry["blob"]).read_bytes() if entry["existed"] else b""


def diff_lines(logdir: Path, turn: str, path: Path) -> list[str] | None:
    """Diff from the kept version to the file now; None if not text or not readable."""
    try:
        before = kept_bytes(logdir, turn, path)
        try:
            with open_regular(path) as f:
                after = f.read(MAX_DIFF_BYTES + 1)
        except FileNotFoundError:
            after = b""
        if max(len(before), len(after)) > MAX_DIFF_BYTES or b"\0" in before + after:
            return None
        return list(
            difflib.unified_diff(
                before.decode().splitlines(),
                after.decode().splitlines(),
                "before",
                "after",
                lineterm="",
            )
        )
    except (OSError, KeyError, ValueError):  # one lost copy must not hide the others
        return None


def _restore(path: Path, data: bytes, mode: int) -> None:
    """Write ``data`` to ``path``; a file that is gone gets its old permissions again."""
    from .file_write import write_bytes_preserving_original

    try:
        # Private from the start: the bytes must not be readable by others first.
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        write_bytes_preserving_original(path, data)
        return
    try:
        write_bytes_preserving_original(path, data)
        path.chmod(mode)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def take_back(
    logdir: Path,
    turn: str,
    force: bool = False,
    only: set[str] | None = None,
    keep: Iterable[str] = (),
) -> TurnChanges:
    """Restore what ``turn`` changed, or the paths in ``only``. Returns what was taken back.

    Files changed since by somebody else are skipped unless ``force``; their
    paths are in ``changed_since`` of the result. What the take-back replaces
    is kept in a turn of its own (``<turn>-back``), so it can be taken back too.
    Turns in ``keep`` are not dropped to make room for that.
    """
    from .workspace import check_not_conversation_config

    turn_dir = Path(logdir) / HISTORY_DIR / turn
    manifest = _load(turn_dir)
    back_dir = turn_dir.with_name(f"{turn}-back-{time.time_ns()}")
    back: dict = {"files": {}}
    done = TurnChanges(turn)
    for key, entry in manifest["files"].items():
        path = Path(key)
        if entry.get("taken_back") or (only is not None and key not in only):
            continue
        if not entry["kept"]:
            done.not_kept.append(path)
            continue
        try:
            # The record is a file too: it must not reach what the file tools may not.
            check_not_conversation_config(path.resolve(), Path(logdir))
            current = _hash(path)
            if not force and (entry.get("edited") or current != entry.get("after")):
                done.changed_since.append(path)
                continue
            # A command may have grown it since. Without a copy, replacing it is final.
            if current is not None and path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("it is now too large to keep a copy of")
            undo: dict = {"existed": current is not None, "kept": True}
            back_dir.mkdir(mode=0o700, exist_ok=True)  # only when needed
            if current is not None:
                undo["mode"] = stat.S_IMODE(path.stat().st_mode)
                undo["blob"] = hashlib.sha256(key.encode()).hexdigest()[:24]
                shutil.copyfile(path, back_dir / undo["blob"])
            # Both records first, so that a full disk stops here, before the file
            # changes. Without "after" the link is safe: put_back skips a file
            # whose hash it can't compare.
            back["files"][key] = undo
            entry["taken_back"] = back_dir.name
            _save(back_dir, back)
            _save(turn_dir, manifest)
            if entry["existed"]:
                data = (turn_dir / entry["blob"]).read_bytes()
                _restore(path, data, entry.get("mode", 0o600))
            else:
                path.unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            logger.warning(f"Could not take back {path}: {exc}")
            done.failed.append(path)
            # The file is as it was: drop the link and the copy nothing refers to.
            back["files"].pop(key, None)
            entry.pop("taken_back", None)
            if back_dir.exists():
                blob = hashlib.sha256(key.encode()).hexdigest()[:24]
                (back_dir / blob).unlink(missing_ok=True)
                if not back["files"]:
                    shutil.rmtree(back_dir, ignore_errors=True)
            try:
                if back_dir.exists():
                    _save(back_dir, back)
                _save(turn_dir, manifest)
            except OSError as save_exc:
                logger.warning(f"Could not drop the link for {path}: {save_exc}")
            continue
        (done.changed if entry["existed"] else done.created).append(path)
        try:
            undo["after"] = _hash(path)
            # Saved per file: stopping halfway must not lose what was replaced.
            _save(back_dir, back)
        except OSError as exc:
            logger.warning(f"Could not record what {path} was left with: {exc}")
    still_offered = (turn_dir.with_name(name) for name in keep)
    prune(turn_dir.parent, keep=(turn_dir, *still_offered))
    return done


def taken_back(logdir: Path, turn: str) -> list[Path]:
    """Files of ``turn`` that were taken back and can still be put back."""
    turn_dir = Path(logdir) / HISTORY_DIR / turn
    return [
        Path(key)
        for key, entry in _load(turn_dir)["files"].items()
        if entry.get("taken_back") and turn_dir.with_name(entry["taken_back"]).exists()
    ]


def put_back(logdir: Path, turn: str, force: bool = False) -> TurnChanges:
    """Put back what taking back ``turn`` replaced, so it can be taken back again.

    Like ``take_back``, this skips files changed since unless ``force``.
    """
    turn_dir = Path(logdir) / HISTORY_DIR / turn
    manifest = _load(turn_dir)
    done = TurnChanges(turn)
    names = {e.get("taken_back") for e in manifest["files"].values()}
    for name in sorted(n for n in names if n):
        record = turn_dir.with_name(name)
        if not record.exists():
            continue  # pruned
        # A file written again since then isn't linked any more: the newer version stays.
        linked = {
            k for k, e in manifest["files"].items() if e.get("taken_back") == name
        }
        result = take_back(logdir, name, force=force, only=linked)
        restored = {str(p) for p in result.changed + result.created}
        for key, entry in manifest["files"].items():
            if entry.get("taken_back") == name and key in restored:
                del entry["taken_back"]
                entry["after"] = _hash(Path(key))
        _save(turn_dir, manifest)
        done.changed += result.changed + result.created
        done.changed_since += result.changed_since
        done.failed += result.failed
        if all(_load(record)["files"][key].get("taken_back") for key in linked):
            for spent in record.parent.glob(f"{name}*"):
                shutil.rmtree(spent, ignore_errors=True)
    return done
