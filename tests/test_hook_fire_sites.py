"""Every declared hook type must have a dispatch site (gptme/gptme#5091).

Dispatch sites are found by parsing each module, not by scanning its text: a
mention inside a comment, docstring or string literal must not count as a call
site, or a ``# TODO: trigger_hook(HookType.FOO)`` note would silently satisfy
the guard for a type that never fires.
"""

import ast
import logging
from pathlib import Path

import pytest

import gptme
from gptme.hooks import (
    UNFIRED_HOOK_TYPES,
    HookType,
    register_hook,
    unregister_hook,
)

_SRC = Path(gptme.__file__).parent
# TOOL_CONFIRM and ELICIT return data instead of yielding Messages, so they are
# dispatched by looking their hooks up with get_hooks() and invoking them, not
# by trigger_hook(). Only these modules dispatch them: a bare get_hooks()
# lookup anywhere else is an availability check (gptme/util/context.py asks
# whether a cli_confirm hook is registered) and must not count as a dispatch
# site. If a dispatch moves, the guard fails loudly and this map is updated.
_LOOKUP_DISPATCH_SITES = {
    "TOOL_CONFIRM": "hooks/confirm.py",
    "ELICIT": "hooks/elicitation.py",
}


def _hook_type_member(node: ast.expr) -> str | None:
    """Return the member name for a ``HookType.X`` expression, else None."""
    if not isinstance(node, ast.Attribute):
        return None
    owner = node.value
    # HookType.X
    if isinstance(owner, ast.Name) and owner.id == "HookType":
        return node.attr
    # Qualified forms, e.g. hooks.HookType.X or gptme.hooks.HookType.X.
    if isinstance(owner, ast.Attribute) and owner.attr == "HookType":
        return node.attr
    return None


def _call_args(node: ast.Call) -> list[ast.expr]:
    """Hook-type candidates of a call: first positional plus ``hook_type=``."""
    return list(node.args[:1]) + [
        kw.value for kw in node.keywords if kw.arg == "hook_type"
    ]


def _call_name(node: ast.Call) -> str | None:
    """Bare callee name, e.g. ``trigger_hook`` for ``hooks.trigger_hook(...)``."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _dispatched_in_source(source: str, filename: str = "<test>") -> set[str]:
    """Hook types passed to ``trigger_hook()`` in ``source``.

    Only real calls count. Comments and string literals never reach the AST as
    ``ast.Call`` nodes, so they cannot fake a dispatch site. Both the positional
    and the ``hook_type=`` keyword form are accepted. ``get_hooks()`` never
    counts here: a lookup may be an availability check, so lookup-dispatched
    hook types are pinned to their dispatching module instead.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not isinstance(node, ast.Call) or _call_name(node) != "trigger_hook":
            continue
        for candidate in _call_args(node):
            member = _hook_type_member(candidate)
            if member is not None:
                found.add(member)
    return found


def _looks_up(source: str, member: str, filename: str = "<test>") -> bool:
    """True when ``source`` calls ``get_hooks(HookType.<member>)``."""
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not isinstance(node, ast.Call) or _call_name(node) != "get_hooks":
            continue
        if any(_hook_type_member(c) == member for c in _call_args(node)):
            return True
    return False


def _dispatched() -> set[str]:
    found: set[str] = set()
    sources: dict[str, str] = {}
    for path in sorted(_SRC.rglob("*.py")):
        relative = path.relative_to(_SRC)
        if "tests" in relative.parts:
            continue
        source = path.read_text(encoding="utf-8")
        sources[relative.as_posix()] = source
        found |= _dispatched_in_source(source, filename=str(path))
    for member, module in _LOOKUP_DISPATCH_SITES.items():
        assert module in sources, (
            f"{module} is gone; update _LOOKUP_DISPATCH_SITES for {member}."
        )
        assert _looks_up(sources[module], member, filename=module), (
            f"{module} no longer calls get_hooks(HookType.{member}); if the "
            "dispatch moved, update _LOOKUP_DISPATCH_SITES."
        )
        found.add(member)
    return found


def test_every_hook_type_is_dispatched() -> None:
    assert not UNFIRED_HOOK_TYPES
    missing = {hook.name for hook in HookType} - _dispatched()
    assert not missing, f"Missing hook dispatch sites: {sorted(missing)}"


def test_dispatch_scan_accepts_real_call_shapes():
    source = """
from gptme.hooks import HookType, get_hooks, trigger_hook

def run(manager):
    yield from trigger_hook(
        HookType.FILE_PATCH_PRE,
        log=None,
    )
    trigger_hook(hook_type=HookType.TOOL_CONFIRM)
    return get_hooks(HookType.ELICIT)
"""
    # get_hooks() is a lookup, not dispatch: the ELICIT lookup is ignored here.
    assert _dispatched_in_source(source) == {"FILE_PATCH_PRE", "TOOL_CONFIRM"}


def test_dispatch_scan_handles_qualified_types_and_ignores_lookups():
    source = """
import gptme.hooks

get_hooks(HookType.GENERATION_CHUNK)  # Availability check, not dispatch.
get_hooks(HookType.STEP_POST)  # Merely looking up a hook cannot wire it.
gptme.hooks.trigger_hook(gptme.hooks.HookType.FILE_PATCH_POST)
gptme.hooks.get_hooks(gptme.hooks.HookType.TOOL_CONFIRM)
get_hooks(hook_type=gptme.hooks.HookType.ELICIT)
"""
    assert _dispatched_in_source(source) == {"FILE_PATCH_POST"}


def test_availability_lookup_does_not_count_as_dispatch():
    # Shaped like gptme/util/context.py, which asks whether a cli_confirm hook
    # is registered. That lookup must not satisfy the guard for TOOL_CONFIRM.
    source = """
from gptme.hooks import HookType, get_hooks

def has_cli_confirm() -> bool:
    return any(h.name == "cli_confirm" and h.enabled for h in get_hooks(HookType.TOOL_CONFIRM))
"""
    assert _dispatched_in_source(source) == set()
    assert _looks_up(source, "TOOL_CONFIRM")


def test_lookup_dispatch_sites_exist_and_look_up_their_type():
    for member, module in _LOOKUP_DISPATCH_SITES.items():
        path = _SRC / module
        assert path.is_file(), f"{module} is gone; update _LOOKUP_DISPATCH_SITES."
        assert _looks_up(path.read_text(encoding="utf-8"), member, filename=module), (
            f"{module} no longer calls get_hooks(HookType.{member})."
        )


def test_dispatch_scan_ignores_comments_docstrings_and_strings():
    source = '''
"""Module docstring: trigger_hook(HookType.STEP_POST) is not wired yet."""

# TODO: trigger_hook(HookType.MESSAGE_TRANSFORM) once the signature lands
NOTE = "trigger_hook(HookType.TOOL_TRANSFORM)"


def helper():
    """See get_hooks(HookType.GENERATION_INTERRUPT)."""
    return None
'''
    assert _dispatched_in_source(source) == set()


@pytest.mark.parametrize(
    "value", ["message.transform", "tool.transform", "generation.interrupt"]
)
def test_removed_hooks_do_not_disable_other_tool_hooks(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    from typing import cast
    from unittest.mock import Mock

    from gptme.hooks import get_hooks
    from gptme.tools.base import ToolSpec

    noop = Mock()
    with pytest.raises(ValueError, match="not a valid HookType"):
        HookType(value)
    register_hook("legacy.direct", cast(HookType, value), noop)
    warning = f"hook type {value!r} was removed. See https://gptme.org/docs/hooks.html#unfired-hook-types"
    assert "legacy.direct" in caplog.text and warning in caplog.text
    assert all(h.name != "legacy.direct" for h in get_hooks())
    caplog.clear()
    tool = ToolSpec(
        name="legacy",
        desc="legacy tool",
        hooks={
            "old": (value, noop, 0),
            "live": ("turn.post", noop, 0),
        },
    )
    try:
        tool.register_hooks()
        assert warning in caplog.text
        assert any(h.name == "legacy.live" for h in get_hooks(HookType.TURN_POST))
    finally:
        unregister_hook("legacy.live", HookType.TURN_POST)


def test_unknown_hook_is_not_reported_as_removed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from typing import cast
    from unittest.mock import Mock

    from gptme.hooks import get_hooks

    register_hook("typo", cast(HookType, "turn.typo"), Mock())
    assert "unknown hook type 'turn.typo'" in caplog.text
    assert all(h.name != "typo" for h in get_hooks())


def test_registering_fired_hook_type_does_not_warn(caplog):
    def noop(manager):
        yield from ()

    with caplog.at_level(logging.WARNING, logger="gptme.hooks.registry"):
        register_hook("test_fired_no_warn", HookType.TURN_POST, noop)
    try:
        assert not [
            r
            for r in caplog.records
            if r.name == "gptme.hooks.registry" and r.levelno >= logging.WARNING
        ]
    finally:
        unregister_hook("test_fired_no_warn", HookType.TURN_POST)
