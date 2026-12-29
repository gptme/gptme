"""PreToolUse adapters: read a harness's hook JSON, answer in its format.

Hook formats:

* ``claude``: https://docs.anthropic.com/en/docs/claude-code/hooks
* ``codex``: https://developers.openai.com/codex/hooks. Codex does not support
  ``ask`` (it reports the hook as failed and runs the tool), so ``ask`` is
  sent as ``deny``.
* ``agy`` (Antigravity): https://antigravity.google/docs/hooks. ``decision`` is
  required even to allow, and ``allow`` leaves the harness's own policy in force.

Only ``claude`` lets a hook change the command and tell the model. There ``--rewrite``
turns a ``verify-pipe`` denial into a corrected command when one can be built. It is
an option because with the matcher ``Bash`` Claude Code runs a Monitor command
uncorrected, and the payload does not show which tool it came from.

Input that is not a shell tool call is left alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import ALLOW, Decision, check, rule_names

if TYPE_CHECKING:
    from collections.abc import Sequence

FORMATS = ("claude", "codex", "agy")
USAGE = (
    f"usage: gptme-util guard check --format {{{','.join(FORMATS)}}} "
    "[--rewrite] [--only RULE[,RULE...]] [--secret-policy {default,contrib}]"
)


# Two rules report an id (the one in the docs and in denials) that differs from
# the name they are registered under; --only takes either.
_REPORTED_AS = {"tmux-kill-server": "tmux-server", "gh-body-quoting": "gh-quoting"}


class _AllBut:
    """``check(skip=...)`` container: every rule except the selected ones."""

    def __init__(self, selected: frozenset[str], also: tuple[str, ...] = ()):
        self.selected, self.also = selected, also

    def __contains__(self, name: object) -> bool:
        return name in self.also or name not in self.selected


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
        # Claude Code's Monitor runs a shell command too, named as such when the
        # hook's matcher includes it.
        tools = ("Bash", "Monitor") if fmt == "claude" else ("Bash",)
        if payload.get("tool_name") not in tools or not isinstance(args, dict):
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


def respond(
    fmt: str,
    payload: Any,
    rewrite: bool = False,
    only: frozenset[str] | None = None,
    secret_policy: str = "default",
) -> dict[str, Any] | None:
    """The hook response for one PreToolUse *payload*, or None for no output.

    With *only*, just those rules run: a hook that replaces one older, narrower
    hook keeps that hook's scope.
    """
    call = _shell_call(fmt, payload)
    if call is None:
        return _render(fmt, ALLOW)
    command = call[0]
    cwd = Path(call[1]) if call[1] else None
    decision = check(
        command,
        cwd=cwd,
        skip=() if only is None else _AllBut(only),
        secret_policy=secret_policy,
    )
    if rewrite and fmt == "claude" and decision.rule == "verify-pipe":
        fixed = _claude_rewrite(payload["tool_input"], cwd, only, secret_policy)
        if fixed is not None:
            return fixed
    return _render(fmt, decision)


def _claude_rewrite(
    tool_input: dict[str, Any],
    cwd: Path | None,
    only: frozenset[str] | None = None,
    secret_policy: str = "default",
) -> dict[str, Any] | None:
    """Run the masked check so that its failure stops the call, instead of denying.

    No ``permissionDecision``: Claude Code documents ``updatedInput`` without one,
    checks its permission rules against the new input and still asks as it would have.
    """
    try:
        from . import verify_pipe

        command = verify_pipe.rewrite(tool_input["command"])
    except Exception:
        command = None  # a crashed hook would let the command run
    if command is None:
        return None
    # The first denial wins, so the rules after verify-pipe have not run yet.
    skip = (
        (verify_pipe.RULE,) if only is None else _AllBut(only, also=(verify_pipe.RULE,))
    )
    if (
        check(command, cwd=cwd, skip=skip, secret_policy=secret_policy).action
        != "allow"
    ):
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "updatedInput": {**tool_input, "command": command},
            "additionalContext": f"{verify_pipe.REWRITE_NOTE} [rule: {verify_pipe.RULE}]",
        }
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``guard check``; *argv* is what follows ``check``."""
    args = list(sys.argv[1:] if argv is None else argv)
    secret_policy = "default"
    for i, arg in enumerate(args):
        if arg == "--secret-policy" and i + 1 < len(args):
            secret_policy, args = args[i + 1], args[:i] + args[i + 2 :]
            break
        if arg.startswith("--secret-policy="):
            secret_policy, args = arg.split("=", 1)[1], args[:i] + args[i + 1 :]
            break
    if secret_policy not in ("default", "contrib"):
        print("guard check: unknown secret-path policy", file=sys.stderr)
        return 1
    rewrite = "--rewrite" in args
    if rewrite:
        args.remove("--rewrite")
    only: frozenset[str] | None = None
    for i, arg in enumerate(args):
        if arg == "--only" and i + 1 < len(args):
            names, args = args[i + 1], args[:i] + args[i + 2 :]
            break
        if arg.startswith("--only="):
            names, args = arg.split("=", 1)[1], args[:i] + args[i + 1 :]
            break
    else:
        names = None
    if len(args) == 1 and args[0].startswith("--format="):
        args = ["--format", args[0].split("=", 1)[1]]
    if len(args) != 2 or args[0] != "--format" or args[1] not in FORMATS:
        # Not 2: harnesses read exit code 2 as "block this tool call".
        print(USAGE, file=sys.stderr)
        return 1
    if names is not None:
        wanted = [n for n in names.split(",") if n]
        only = frozenset(_REPORTED_AS.get(n, n) for n in wanted)
        unknown = sorted(
            n for n in wanted if _REPORTED_AS.get(n, n) not in rule_names()
        )
        if not wanted or unknown:
            # A typo, or a rule this gptme lacks, must not read as "no rules":
            # fail visibly (exit 1 lets the tool run) so a stub can fall back.
            print(
                f"guard check: unknown rule(s) {', '.join(unknown) or '(none given)'};"
                f" known: {', '.join((*rule_names(), *_REPORTED_AS))}",
                file=sys.stderr,
            )
            return 1
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = None  # never break the shell tool on malformed hook input
    result = respond(args[1], payload, rewrite, only, secret_policy)
    if result is not None:
        json.dump(result, sys.stdout)
    return 0
