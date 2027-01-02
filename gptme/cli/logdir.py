"""Find, create and clean up the folder a conversation is kept in."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path
from typing import Literal

from ..dirs import create_logs_dir, get_logs_dir


def get_logdir(logdir: Path | str | Literal["random"]) -> Path:
    from ..logmanager import conversation_name_error
    from ..util.auto_naming import generate_conversation_id

    logs_dir = get_logs_dir()
    if logdir == "random":
        logdir = logs_dir / generate_conversation_id(name="random", logs_dir=logs_dir)
    elif isinstance(logdir, str):
        error = conversation_name_error(logdir)
        if error:
            raise ValueError(error)
        logdir = logs_dir / logdir

    create_logs_dir(logdir)
    return logdir


def get_logdir_resume(name: str = "random", workspace: Path | None = None) -> Path:
    from ..logmanager import get_user_conversations

    if name != "random":
        logdir = get_logs_dir() / name
        if (logdir / "conversation.jsonl").exists():
            return logdir
        raise ValueError(f"No conversation named '{name}' to resume")

    conversations = get_user_conversations(detail=False)
    if workspace is not None:
        workspace = workspace.resolve()
        conversations = (
            conv
            for conv in conversations
            if Path(conv.workspace).resolve() == workspace
        )

    for conv in conversations:
        if _has_conversation_turn(Path(conv.path)):
            return Path(conv.path).parent

    if workspace is not None:
        raise ValueError(
            f"No previous conversations to resume for workspace '{workspace}'"
        )
    raise ValueError("No previous conversations to resume")


def _has_conversation_turn(log_file: Path) -> bool:
    """Keep startup-only logs out of automatic resume without deleting them."""
    import json

    try:
        with log_file.open("rb") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(row, dict) and row.get("role") in ("user", "assistant"):
                    return True
    except OSError:
        # A conversation may disappear or become unreadable during the scan.
        pass
    return False


def _should_print_resume_hint(logdir: Path, output_format: str) -> bool:
    if output_format == "json":
        return False

    log_file = logdir / "conversation.jsonl"
    try:
        return log_file.stat().st_size > 0
    except OSError:
        return False


def _format_resume_hint(name: str) -> str:
    return f"gptme --name {shlex.quote(name)}"


def _cleanup_aborted_new_logdir(logdir: Path, *, preexisting: bool) -> None:
    """Remove logdirs created for a conversation that never actually started."""
    if preexisting:
        return

    log_file = logdir / "conversation.jsonl"
    try:
        if log_file.exists() and log_file.stat().st_size > 0:
            return
    except OSError:
        return

    try:
        shutil.rmtree(logdir)
    except OSError:
        pass
