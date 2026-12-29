"""Pre-execution command guards shared by gptme and other agent harnesses.

``check()`` runs every registered rule against a shell command line and returns
a :class:`Decision`. The rules are guards against common mistakes, not a sandbox.

This package must stay import-light (stdlib plus its own modules): external
harnesses run it once per tool call. Do not import ``gptme.tools``,
``gptme.message`` or anything that reaches the LLM stack.

Plugins add rules through the ``gptme.guards`` entry-point group. The entry
point's name is the rule's registry name and its value is a :data:`Rule`::

    [project.entry-points."gptme.guards"]
    merge-policy = "my_agent.guards:check_merge"
"""

from __future__ import annotations

import contextvars
import os
import sys
import threading
from collections.abc import Callable, Container, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from . import (
    _credential_output,
    denylist,
    gh,
    secret_path,
    tmux,
    verify_pipe,
)

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

__all__ = ["ALLOW", "Decision", "Rule", "check", "register_rule"]

ENTRYPOINT_GROUP = "gptme.guards"


@dataclass(frozen=True)
class Decision:
    """What to do with a command, why, and which rule said so."""

    action: Literal["allow", "deny", "ask"] = "allow"
    reason: str = ""
    rule: str = ""


ALLOW = Decision()

# ``(command, cwd, env)``; return None (or ALLOW) to leave the command alone.
Rule = Callable[[str, Path, Mapping[str, str]], "Decision | None"]

_rules: dict[str, Rule] = {}
_plugins_loaded = False
# Reentrant: a plugin that calls check() while loading must not deadlock.
_plugins_lock = threading.RLock()
_plugins_loading = False  # only touched while holding _plugins_lock
# Preserve unavailable cwd separately from the other rules' neutral root fallback.
_unknown_cwd: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "gptme_unknown_cwd", default=False
)

_secret_policy: contextvars.ContextVar[str] = contextvars.ContextVar(
    "gptme_secret_policy", default="default"
)

# The session workspace, apart from cwd (for broad system-prefix exemptions).
_workspace: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "gptme_guards_workspace", default=None
)


def _warn(message: str, name: str) -> None:
    import logging  # only on failure: keeps hook startup cheap

    logging.getLogger(__name__).warning(message, name, exc_info=True)


def register_rule(name: str, rule: Rule) -> None:
    """Add a rule. Names are unique, so a plugin cannot replace a built-in."""
    if _rules.get(name, rule) is not rule:
        raise ValueError(f"guard rule {name!r} is already registered")
    _rules[name] = rule


def _denylist_rule(command: str, cwd: Path, env: Mapping[str, str]) -> Decision | None:
    reason = denylist.detect(command)
    return Decision("deny", reason, denylist.RULE) if reason else None


def _credential_output_rule(
    command: str, cwd: Path, env: Mapping[str, str]
) -> Decision | None:
    reason = _credential_output.credential_output_reason(command)
    return Decision("deny", reason, "credential-output") if reason else None


def _secret_path_rule(
    command: str, cwd: Path, env: Mapping[str, str]
) -> Decision | None:
    reason = secret_path.detect(
        command,
        None if _unknown_cwd.get() and _secret_policy.get() == "contrib" else cwd,
        exempt=_workspace.get(),
        policy=_secret_policy.get(),
        env=env,
    )
    return Decision("deny", reason, secret_path.RULE) if reason else None


def _tmux_rule(command: str, cwd: Path, env: Mapping[str, str]) -> Decision | None:
    reason = tmux.detect(command, env.get("TMUX"))
    return Decision("deny", reason, tmux.RULE) if reason else None


def _gh_rule(command: str, cwd: Path, env: Mapping[str, str]) -> Decision | None:
    reason = gh.evaluate(command)
    return Decision("deny", reason, "gh-body-quoting") if reason else None


def _verify_pipe_rule(
    command: str, cwd: Path, env: Mapping[str, str]
) -> Decision | None:
    reason = verify_pipe.evaluate(command)
    return Decision("deny", reason, verify_pipe.RULE) if reason else None


register_rule("shell-denylist", _denylist_rule)
register_rule("credential-output", _credential_output_rule)
register_rule("secret-path", _secret_path_rule)
register_rule("verify-pipe", _verify_pipe_rule)
register_rule("tmux-server", _tmux_rule)
register_rule("gh-quoting", _gh_rule)


def _plugin_entry_points() -> Iterable[EntryPoint]:
    """Entry points of installed guard plugins.

    ``importlib.metadata.entry_points`` reads every installed distribution
    (about 45 ms in a venv of 250), which would be most of the budget of a hook
    that runs once per tool call. Nearly nothing declares this group, so look for
    it in the raw ``entry_points.txt`` files first. Whatever this scan cannot see
    the way ``importlib.metadata`` does goes to ``importlib.metadata``: a path
    entry that is not a directory (a zip), an ``.egg`` directory (or an unpacked egg on ``sys.path``), or a finder
    other than the standard one that supplies distributions.
    """
    from importlib.machinery import PathFinder

    marker = f"[{ENTRYPOINT_GROUP}]"
    found = any(
        f is not PathFinder and hasattr(f, "find_distributions") for f in sys.meta_path
    )
    for entry in () if found else sys.path:
        try:
            with os.scandir(entry or ".") as listing:
                for item in listing:
                    name = item.name.lower()
                    if name.endswith(".egg") or name == "egg-info":
                        # An .egg directory next to us, or the EGG-INFO of an
                        # unpacked egg that is itself on sys.path: let
                        # importlib read it.
                        found = True
                        break
                    if not name.endswith((".dist-info", ".egg-info")):
                        continue
                    try:
                        with open(
                            os.path.join(item.path, "entry_points.txt"),
                            encoding="utf-8",
                            errors="replace",
                        ) as f:
                            found = marker in f.read()
                    except OSError:
                        continue
                    if found:
                        break
        except NotADirectoryError:
            found = True
        except OSError:
            continue
        if found:
            break
    if not found:
        return ()
    from importlib.metadata import entry_points

    return entry_points(group=ENTRYPOINT_GROUP)


def _load_plugins() -> None:
    global _plugins_loaded, _plugins_loading
    if _plugins_loaded:
        return
    # Concurrent conversations: other threads wait on the lock until every
    # plugin rule is registered, so none runs check() with a half-loaded rule
    # set. A plugin that calls check() while loading re-enters on its own thread
    # and sees _plugins_loading, so it returns instead of recursing.
    with _plugins_lock:
        if _plugins_loaded or _plugins_loading:
            return
        _plugins_loading = True
        try:
            for ep in _plugin_entry_points():
                try:
                    register_rule(ep.name, ep.load())
                except Exception:
                    # A broken plugin must not make every command unrunnable.
                    _warn("Failed to load guard rule %r", ep.name)
        finally:
            _plugins_loading = False
            _plugins_loaded = True


def rule_names() -> tuple[str, ...]:
    """Names of every registered rule, plugins included."""
    _load_plugins()
    return tuple(_rules)


def check(
    command: str,
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    workspace: Path | None = None,
    skip: Container[str] = (),
    secret_policy: str = "default",
) -> Decision:
    """Judge *command* as run from *cwd* with environment *env*.

    *workspace* is the session's fixed workspace when it differs from *cwd*
    (a persistent shell that has ``cd``-ed): the secret-path rule exempts it,
    not *cwd*, from broad system prefixes. It defaults to *cwd*.

    *secret_policy* selects the default content-aware secret-path check or
    the opt-in "contrib" reach-only compatibility policy. It affects no other
    rule and is scoped to this call.

    *skip* names registered rules to leave out, for a caller that has already
    dealt with what they object to.

    The first ``deny`` wins; otherwise the first ``ask``; otherwise ``allow``.
    A rule that raises, or returns anything but ``None`` or a ``Decision``,
    denies the command (fail closed).
    """
    if secret_policy not in ("default", "contrib"):
        raise ValueError("unknown secret-path policy")
    _load_plugins()
    environ = os.environ if env is None else env
    unknown_cwd = False
    if cwd is None:
        try:
            cwd = Path(os.getcwd())
        except OSError:
            # The process cwd was removed. That says nothing about the command,
            # so it must not make every rule fail closed.
            cwd = Path(os.sep)
            unknown_cwd = True
    ws_token = _workspace.set(workspace)
    policy_token = _secret_policy.set(secret_policy)
    cwd_token = _unknown_cwd.set(unknown_cwd)
    try:
        return _run_rules(command, cwd, environ, skip)
    finally:
        _workspace.reset(ws_token)
        _secret_policy.reset(policy_token)
        _unknown_cwd.reset(cwd_token)


def _run_rules(
    command: str, cwd: Path, environ: Mapping[str, str], skip: Container[str] = ()
) -> Decision:
    result = ALLOW
    for name, rule in list(_rules.items()):
        if name in skip:
            continue
        try:
            decision = rule(command, cwd, environ)
        except Exception:
            _warn("Guard rule %r failed", name)
            decision = Decision(
                "deny",
                f"Blocked: guard rule {name!r} failed internally (fail closed).",
                name,
            )
        if decision is None:
            continue
        if not isinstance(decision, Decision):
            # A bare string or True is a plugin bug; treat it like a raise.
            _warn("Guard rule %r returned a non-Decision result", name)
            return Decision(
                "deny",
                f"Blocked: guard rule {name!r} returned a non-Decision result "
                "(fail closed).",
                name,
            )
        if decision.action not in ("allow", "ask", "deny"):
            # A typo such as "block" must not silently disable the rule.
            _warn("Guard rule %r returned an unknown action", name)
            return Decision(
                "deny",
                f"Blocked: guard rule {name!r} returned an unknown action "
                f"{decision.action!r} (fail closed).",
                name,
            )
        if decision.action == "deny":
            return decision
        if decision.action == "ask" and result.action == "allow":
            result = decision
    return result
