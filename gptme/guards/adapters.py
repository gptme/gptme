"""PreToolUse adapters: read a harness's hook JSON, answer in its format.

Hook formats:

* ``claude``: https://docs.anthropic.com/en/docs/claude-code/hooks
* ``codex``: https://developers.openai.com/codex/hooks. Codex does not support
  ``ask`` (it reports the hook as failed and runs the tool), so ``ask`` is
  sent as ``deny``.
* ``agy`` (Antigravity): https://antigravity.google/docs/hooks. ``decision`` is
  required even to allow, and ``allow`` leaves the harness's own policy in force.

Input that is not a shell tool call is left alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import ALLOW, Decision, check

if TYPE_CHECKING:
    from collections.abc import Sequence

FORMATS = ("claude", "codex", "agy")
USAGE = f"usage: gptme-util guard check --format {{{','.join(FORMATS)}}}"


def _shell_call(fmt: str, payload: Any) -> tuple[str, str | None] | None:
    """``(command, cwd)`` if *payload* is a shell tool call."""
    if not isinstance(payload, dict):
        return None
    cwd = payload.get("cwd")
    if fmt == "agy":
        call = payload.get("toolCall")
        if not isinstance(call, dict) or call.get("name") != "run_command":
            return None
        args = call.get("args")
        if not isinstance(args, dict):
            return None
        command, cwd = args.get("CommandLine"), args.get("Cwd") or cwd
    else:
        args = payload.get("tool_input")
        if payload.get("tool_name") != "Bash" or not isinstance(args, dict):
            return None
        command = args.get("command")
    if not isinstance(command, str):
        return None
    return command, cwd if isinstance(cwd, str) else None


def _render(fmt: str, decision: Decision) -> dict[str, Any] | None:
    reason = f"{decision.reason} [rule: {decision.rule}]"
    if fmt == "agy":
        if decision.action == "allow":
            return {"decision": "allow"}
        return {"decision": decision.action, "reason": reason}
    if decision.action == "allow":
        return None
    action = "deny" if fmt == "codex" else decision.action
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": action,
            "permissionDecisionReason": reason,
        }
    }


def respond(fmt: str, payload: Any) -> dict[str, Any] | None:
    """The hook response for one PreToolUse *payload*, or None for no output."""
    call = _shell_call(fmt, payload)
    if call is None:
        return _render(fmt, ALLOW)
    command, cwd = call
    return _render(fmt, check(command, cwd=Path(cwd) if cwd else None))


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``guard check``; *argv* is what follows ``check``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 1 and args[0].startswith("--format="):
        args = ["--format", args[0].split("=", 1)[1]]
    if len(args) != 2 or args[0] != "--format" or args[1] not in FORMATS:
        # Not 2: harnesses read exit code 2 as "block this tool call".
        print(USAGE, file=sys.stderr)
        return 1
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = None  # never break the shell tool on malformed hook input
    result = respond(args[1], payload)
    if result is not None:
        json.dump(result, sys.stdout)
    return 0
