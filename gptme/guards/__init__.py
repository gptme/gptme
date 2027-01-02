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

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint
    from types import ModuleType

    from . import (
        _credential_output as _credential_output,
    )
    from . import (
        denylist as denylist,
    )
    from . import (
        gh as gh,
    )
    from . import (
        git as git,
    )
    from . import (
        secret_path as secret_path,
    )
    from . import (
        tmux as tmux,
    )
    from . import (
        verify_pipe as verify_pipe,
    )
    from . import (
        wide_search as wide_search,
    )

__all__ = ["ALLOW", "Decision", "Rule", "check", "register_rule"]

ENTRYPOINT_GROUP = "gptme.guards"


def __getattr__(name: str) -> ModuleType:
    # Preserve the package attributes plugins used before rules became lazy.
    if name in {
        "_credential_output",
        "denylist",
        "gh",
        "git",
        "secret_path",
        "tmux",
        "verify_pipe",
        "wide_search",
    }:
        from importlib import import_module

        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
# What rules get as ``cwd`` when the process has none. Compare with ``is``.
_NO_CWD = Path(os.sep)
# The session workspace of the running ``check()``, for rules that need it apart
# from ``cwd`` (the secret-path rule exempts it from broad system prefixes).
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
    from . import denylist

    reason = denylist.detect(command, cwd, env)
    return Decision("deny", reason, denylist.RULE) if reason else None


def _credential_output_rule(
    command: str, cwd: Path, env: Mapping[str, str]
) -> Decision | None:
    from . import _credential_output

    reason = _credential_output.credential_output_reason(command)
    return Decision("deny", reason, "credential-output") if reason else None


def _secret_path_rule(
    command: str, cwd: Path, env: Mapping[str, str]
) -> Decision | None:
    from . import secret_path

    reason = secret_path.detect(command, cwd, exempt=_workspace.get())
    return Decision("deny", reason, secret_path.RULE) if reason else None


def _tmux_rule(command: str, cwd: Path, env: Mapping[str, str]) -> Decision | None:
    from . import tmux

    reason = tmux.detect(command, env.get("TMUX"))
    return Decision("deny", reason, tmux.RULE) if reason else None


def _git_rule(command: str, cwd: Path, env: Mapping[str, str]) -> Decision | None:
    if "git" not in command.translate(str.maketrans("", "", "'\"\\\n")):
        return None
    from . import git

    found = git.detect(command, cwd.resolve(), env=env)
    return Decision("deny", found[1], found[0]) if found else None


def _gh_rule(command: str, cwd: Path, env: Mapping[str, str]) -> Decision | None:
    from . import gh

    reason = gh.evaluate(command)
    return Decision("deny", reason, "gh-body-quoting") if reason else None


def _verify_pipe_rule(
    command: str, cwd: Path, env: Mapping[str, str]
) -> Decision | None:
    from . import verify_pipe

    reason = verify_pipe.evaluate(command)
    return Decision("deny", reason, verify_pipe.RULE) if reason else None


def _wide_search_rule(
    command: str, cwd: Path, env: Mapping[str, str]
) -> Decision | None:
    from . import wide_search

    where = None if cwd is _NO_CWD else str(cwd)
    try:
        reason = wide_search.detect(command, where, env.get("HOME"))
    except Exception:
        # This is about slow commands, not safety: a bug here must not stop work.
        _warn("Guard rule %r failed, command allowed", wide_search.RULE)
        return None
    return Decision("deny", reason, wide_search.RULE) if reason else None


register_rule("shell-denylist", _denylist_rule)
register_rule("credential-output", _credential_output_rule)
register_rule("secret-path", _secret_path_rule)
register_rule("verify-pipe", _verify_pipe_rule)
register_rule("tmux-server", _tmux_rule)
register_rule("git-safety", _git_rule)
register_rule("gh-quoting", _gh_rule)
register_rule("wide-search", _wide_search_rule)


def _plugin_entry_points() -> Iterable[EntryPoint]:
    """Entry points of installed guard plugins.

    ``importlib.metadata.entry_points`` reads every installed distribution
    (about 45 ms in a venv of 250), which would be most of the budget of a hook
    that runs once per tool call. Nearly nothing declares this group, so look for
    it in the raw ``entry_points.txt`` files first, then let importlib parse
    only the matching distributions. Nonstandard layouts use full importlib
    discovery. Readable legacy metadata and duplicate names require that scan
    only when a candidate exists, to preserve discovery precedence.
    """
    from importlib.machinery import PathFinder

    marker = f"[{ENTRYPOINT_GROUP}]"
    unscannable = any(
        f is not PathFinder and hasattr(f, "find_distributions") for f in sys.meta_path
    )
    fallback = False
    candidates: list[str] = []
    seen: set[str] = set()
    for entry in () if unscannable else sys.path:
        try:
            with os.scandir(entry or ".") as listing:
                for item in listing:
                    name = item.name.lower()
                    if name.endswith(".egg") or name == "egg-info":
                        unscannable = True
                        break
                    if name.endswith(".egg-info"):
                        # Readable legacy metadata only needs precedence handling
                        # when some distribution actually declares our group.
                        fallback = True
                    elif name.endswith(".dist-info"):
                        stem = name.removesuffix(".dist-info")
                        if not item.name.endswith(".dist-info") or stem.count("-") != 1:
                            unscannable = True
                            break
                        project = stem.partition("-")[0]
                        # PEP 503 normalization; repeated separators and dots
                        # denote the same distribution name. A duplicate without
                        # our group can still shadow a later plugin distribution.
                        project = "_".join(
                            filter(None, project.replace(".", "_").split("_"))
                        )
                        if not project:
                            unscannable = True
                            break
                        if project in seen:
                            fallback = True
                        seen.add(project)
                    else:
                        continue
                    try:
                        with open(
                            os.path.join(item.path, "entry_points.txt"),
                            encoding="utf-8",
                            errors="replace",
                        ) as f:
                            if marker in f.read():
                                candidates.append(item.path)
                    except OSError:
                        continue
        except NotADirectoryError:
            unscannable = True
        except OSError:
            continue
        if unscannable:
            break
    if unscannable or (fallback and candidates):
        from importlib.metadata import entry_points

        return entry_points(group=ENTRYPOINT_GROUP)
    if not candidates:
        return ()
    from importlib.metadata import Distribution

    return (
        ep
        for path in candidates
        for ep in Distribution.at(path).entry_points
        if ep.group == ENTRYPOINT_GROUP
    )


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
) -> Decision:
    """Judge *command* as run from *cwd* with environment *env*.

    *workspace* is the session's fixed workspace when it differs from *cwd*
    (a persistent shell that has ``cd``-ed): the secret-path rule exempts it,
    not *cwd*, from broad system prefixes. It defaults to *cwd*.

    *skip* names registered rules to leave out, for a caller that has already
    dealt with what they object to.

    The first ``deny`` wins; otherwise the first ``ask``; otherwise ``allow``.
    A rule that raises, or returns anything but ``None`` or a ``Decision``,
    denies the command (fail closed).
    """
    _load_plugins()
    environ = os.environ if env is None else env
    if cwd is None:
        try:
            cwd = Path(os.getcwd())
        except OSError:
            # The process cwd was removed. That says nothing about the command,
            # so it must not make every rule fail closed.
            cwd = _NO_CWD
    ws_token = _workspace.set(workspace)
    try:
        return _run_rules(command, cwd, environ, skip)
    finally:
        _workspace.reset(ws_token)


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
