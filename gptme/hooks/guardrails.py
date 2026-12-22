"""Deterministic pre-execution guardrail hook.

Provides a TOOL_CONFIRM hook that blocks clearly dangerous tool executions
before they reach the OS, independent of human review or model decisions.

Secret-path ``read`` calls are enforced at the central TOOL_EXECUTE_PRE seam
instead (``guardrail_pre_hook``): ``read`` is read-only and deliberately skips
``execute_with_confirmation()``, so the confirmation chain cannot see it, and
a pre-hook denial can block without ever prompting. Both hooks are registered
under the same name, so ``HOOK_ALLOWLIST`` and ``disable_hook("guardrails")``
apply to both.

This addresses the "confused deputy" problem for headless/autonomous gptme runs:
when ``auto_confirm`` or ``--no-confirm`` is used, there is no human in the
loop to catch dangerous commands. This hook inserts a deterministic layer
BELOW the model and ABOVE the OS that:

1. **Blocks destructive shell commands** — ``rm -rf /``, ``curl | bash``, etc.
2. **Blocks secret-path reads** — ``~/.ssh``, ``~/.aws``, ``.env``, ``*.pem``
   files, etc., from ``shell`` (cat/grep/less), ``read``, file tools, and
   ``rag_index``.
3. **Blocks obvious credential output** — shell xtrace, environment/state
   dumps, and sensitive variable expansions printed by echo/printf. Uses
   literal shell syntax, not a sandbox: arbitrary programs, dynamic command
   names and obfuscated expansions remain outside this policy. Quoted prose
   and non-executed heredoc data are not commands. ``printenv PATH/HOME/LANG``
   and other explicitly non-secret diagnostics are allowed; ``compgen -e``
   lists names only. Existing secret-path rules still apply independently.

**Modes** (set via ``GPTME_GUARDRAILS`` env var):
  ``shadow``  — log what would be blocked, return ``None`` (allow, fall through).
                This is the default — zero behavior change, fully observable.
  ``enforce`` — return ``ConfirmationResult.skip(reason)`` to block execution.
  ``off``     — return ``None`` always (hook is a no-op; disable fully).

**Priority** is 200 — higher than ``server_confirm`` (100) and ``cli_confirm``
(0), so the guardrail fires before any interactive prompt in server/CLI mode
and before ``auto_confirm`` in autonomous mode. In shadow mode the hook falls
through, so existing behavior is fully preserved.

Example usage in a plugin or gptme.toml::

    GPTME_GUARDRAILS=enforce gptme --no-confirm "rm -rf /"
    # → Tool execution skipped: Blocked by guardrail: Destructive file operations…

The ``GPTME_GUARDRAILS`` env var is intentionally a runtime knob so a single
installed hook implementation can run in shadow mode during evaluation and be
promoted to enforcement without changing code.

Hook types: TOOL_CONFIRM (priority 200) for the confirmation-gated tools, and
TOOL_EXECUTE_PRE (priority 200) for ``read``'s secret-path rule.
"""

import ast
import logging
import os
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

from ..guards.secret_path import (
    _DEV_STREAM_LINKS as _DEV_STREAM_LINKS,
)
from ..guards.secret_path import (
    _ENV_TEMPLATE_SUFFIXES as _ENV_TEMPLATE_SUFFIXES,
)
from ..guards.secret_path import (
    _ENV_TEMPLATE_WORDS as _ENV_TEMPLATE_WORDS,
)
from ..guards.secret_path import (
    _SECRET_ABS_PREFIXES as _SECRET_ABS_PREFIXES,
)
from ..guards.secret_path import (
    _SECRET_EXTENSIONS as _SECRET_EXTENSIONS,
)
from ..guards.secret_path import (
    _SECRET_HOME_DIRS as _SECRET_HOME_DIRS,
)
from ..guards.secret_path import (
    _SHORT_CLUSTER as _SHORT_CLUSTER,
)
from ..guards.secret_path import (
    _SUBSTITUTION_READ as _SUBSTITUTION_READ,
)
from ..guards.secret_path import (
    _find_secret_path_in_cmd as _find_secret_path_in_cmd,
)
from ..guards.secret_path import (
    _is_secret_path as _is_secret_path,
)
from ..guards.secret_path import (
    _is_secret_spelling as _is_secret_spelling,
)
from ..guards.secret_path import (
    _is_secret_target as _is_secret_target,
)
from ..guards.secret_path import (
    _links_to_secret as _links_to_secret,
)
from ..guards.secret_path import (
    _normalize_path_token as _normalize_path_token,
)
from ..guards.secret_path import (
    _path_has_prefix as _path_has_prefix,
)
from ..guards.secret_path import (
    _path_spellings as _path_spellings,
)
from ..guards.secret_path import (
    _shell_words as _shell_words,
)
from ..guards.secret_path import (
    _spelling_links_to_secret as _spelling_links_to_secret,
)
from ..guards.secret_path import (
    _substitution_read_secret as _substitution_read_secret,
)
from ..message import Message
from ._policy_block import policy_block_message
from .confirm import ConfirmationResult
from .types import StopPropagation, ToolExecutePreData

if TYPE_CHECKING:
    from ..tools.base import ToolUse

logger = logging.getLogger(__name__)


def _read_paths_from_tool_use(tool_use: "ToolUse") -> list[str]:
    """Extract read-tool paths from the production ToolUse layout.

    Markdown ``read <path>`` stores the path in ``args``; native/tool-format
    calls store it in ``kwargs["path"]``; a markdown code-block may list one
    path per line in ``content``. Tests that stuff the path into ``content``
    still work as the last fallback.
    """
    kwargs = getattr(tool_use, "kwargs", None)
    if kwargs and kwargs.get("path"):
        return [kwargs["path"]]
    args = getattr(tool_use, "args", None)
    if args:
        return [" ".join(args)]
    content = (getattr(tool_use, "content", None) or "").strip()
    if content:
        return [
            line.strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    return []


def _read_secret_path_reason(
    tool_use: "ToolUse",
    preview: str | None = None,
) -> str | None:
    """Return the block reason if a ``read`` call references a secret path.

    Shared by the TOOL_CONFIRM hook (for callers that do route ``read``
    through the confirmation chain) and the TOOL_EXECUTE_PRE seam, so the two
    cannot drift apart.

    A relative target is anchored exactly where ``read`` resolves it: the
    configured read root if set, otherwise the live session workspace
    (``resolve_in_workspace``), which follows a CLI ``cd``. The workspace a
    caller passes to ``ToolUse.execute`` is the initial session workspace, not
    the live one, so it is not used as the anchor.
    """
    path_candidates = _read_paths_from_tool_use(tool_use)
    if preview:
        path_candidates = path_candidates or [
            line.strip()
            for line in preview.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    from ..tools.read import _configured_read_root
    from ..util.workspace import current_workspace

    for path_arg in path_candidates:
        # read expands ~, not shell variables or substitutions. Check its
        # literal spelling too: work$/../.ssh/config still reaches ~/.ssh.
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            read_root, _ = _configured_read_root()
            base = read_root if read_root is not None else current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
            # Keep symlink/.. ordering: collapsing .. before realpath can
            # check a different file than read's Path.resolve() opens.
        except (OSError, ValueError, RuntimeError):
            # A bad relative operand must not hide a later absolute secret
            # in a batch (e.g. when the process cwd has been deleted).
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: read tool references {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _patch_many_secret_path_reason(
    tool_use: "ToolUse", preview: str | None = None
) -> str | None:
    """Return the block reason if a ``patch_many`` call writes a secret path.

    Uses the tool's public targets accessor, so the paths checked are exactly
    the ones the call would write, whichever of the three input shapes it uses.
    """
    from ..tools.base import ToolUse
    from ..tools.patch_many import get_patch_many_targets

    # execute_with_confirmation previews the canonical editable payload. MCP
    # previews serialized kwargs instead; in that case inspect the actual call.
    if preview is not None and preview.lstrip().startswith("=== PATH: "):
        tool_use = ToolUse("patch_many", [], preview)
    for resolve_symlinks in (False, True):
        for path, _ in (
            get_patch_many_targets(tool_use, resolve_symlinks=resolve_symlinks) or []
        ):
            if _is_secret_path(str(path)):
                return (
                    f"Secret path access blocked: patch_many writes {str(path)!r}. "
                    "Use a dedicated secrets manager or explicit user approval."
                )
    return None


# Tools whose target is a single path argument (see ``tools.base.get_path``).
_FILE_PATH_TOOLS: tuple[str, ...] = (
    "save",
    "append",
    "patch",
    "morph",
    "hashline_edit",
)

# ipython helper confirmation rewrites a ``rag_index(...)`` cell as tool="rag"
# with the cell as content. Native function-subtoolspec calls use rag.rag_index.
_RAG_INDEX_TOOLS: tuple[str, ...] = (
    "rag",
    "rag.rag_index",
)


def _file_tool_paths(tool_use: "ToolUse") -> list[str]:
    """Every spelling of the target a save/append/patch/morph call may write."""
    candidates: list[str] = []
    kwargs = getattr(tool_use, "kwargs", None) or {}
    if kwargs.get("path"):
        candidates.append(str(kwargs["path"]))
    args = getattr(tool_use, "args", None)
    if args:
        fn = " ".join(args)
        if fn.startswith(("save ", "append ", "patch ")):
            fn = fn.split(" ", 1)[1]
        candidates.append(fn)
    return [c for c in candidates if c.strip()]


def _file_tool_secret_path_reason(tool_use: "ToolUse") -> str | None:
    """Return the block reason if a file tool targets a secret path.

    Checked before the tool runs: ``patch`` reads the file and ``morph``
    uploads it before any confirmation, so a later check would be too late.

    A relative target is anchored at the live session workspace, which is
    exactly what these tools use (``resolve_in_workspace``) and which follows
    a CLI ``cd``. The workspace a caller passes to ``ToolUse.execute`` is the
    initial session workspace, not the live one, so it is not used here.
    """
    from ..util.workspace import current_workspace

    for path_arg in _file_tool_paths(tool_use):
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            base = current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
            # Do not abspath/normpath here: realpath must follow symlinks
            # before interpreting .., just like resolve_in_workspace().
        except (OSError, ValueError, RuntimeError):
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: {tool_use.tool} targets {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _rag_index_call_paths(code: str) -> tuple[list[str], bool] | None:
    """Return ``(literal_paths, has_non_literal)`` if *code* is a rag_index call.

    Matches the confirmation payload ipython builds for a registered helper: a
    single call statement. Every path argument is classified rather than
    filtered, so a call shape the parser does not understand cannot silently
    skip the check — callers must treat ``has_non_literal`` as unverifiable
    rather than as "no paths to check".
    """
    if not code.strip():
        return None
    try:
        body = ast.parse(code.strip(), mode="exec").body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        return None
    call = body[0].value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr
    else:
        return None
    if name != "rag_index":
        return None
    literals: list[str] = []
    non_literal = False
    # ``*paths`` is the only path parameter; ``path``/``paths`` keywords are
    # accepted defensively so a signature change cannot reopen the gap.
    values = list(call.args) + [
        kw.value for kw in call.keywords if kw.arg in ("path", "paths")
    ]
    for arg in values:
        elements: list[ast.expr] = [arg]
        if isinstance(arg, ast.Starred):
            inner = arg.value
            if isinstance(inner, (ast.List, ast.Tuple)):
                elements = list(inner.elts)
            else:
                non_literal = True
                continue
        for element in elements:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                literals.append(element.value)
            else:
                non_literal = True
    return literals, non_literal


def _rag_index_paths(
    tool_use: "ToolUse", preview: str | None = None
) -> tuple[list[str], bool]:
    """Collect the paths a ``rag_index`` call would index.

    Returns ``(paths, unverifiable)``. ``rag_index()`` with no paths indexes
    ``"."`` (see ``tools.rag.rag_index``); that default applies only to an
    actual index call, never to ``rag_search`` and friends.
    """
    paths: list[str] = []
    unverifiable = False
    code = (getattr(tool_use, "content", None) or preview or "").strip()
    parsed = _rag_index_call_paths(code)
    if parsed is not None:
        literals, unverifiable = parsed
        paths.extend(literals)
    kwargs = getattr(tool_use, "kwargs", None) or {}
    for key in ("path", "paths"):
        value = kwargs.get(key)
        if not value:
            continue
        if isinstance(value, str):
            paths.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str):
                    paths.append(item)
                else:
                    unverifiable = True
        else:
            unverifiable = True
    # Native rag.rag_index puts the indexed paths in args.
    native = getattr(tool_use, "tool", None) == "rag.rag_index"
    if native:
        for arg in getattr(tool_use, "args", None) or []:
            if isinstance(arg, str) and arg.strip():
                paths.append(arg)
            elif arg:
                unverifiable = True
    if not paths and not unverifiable and (parsed is not None or native):
        paths.append(".")
    return paths, unverifiable


def _rag_index_secret_path_reason(
    tool_use: "ToolUse", preview: str | None = None
) -> str | None:
    """Return the block reason if ``rag_index`` would read a secret path.

    ipython confirmation rewrites a ``rag_index(...)`` cell as ``tool="rag"``
    with the cell as content, so --no-confirm + enforce still sees the call.
    ``rag_search`` / ``rag_status`` / ``rag_index_conversations`` are not
    this check; they do not take source paths to index.

    A path argument that is not a literal cannot be verified, so enforce mode
    refuses it instead of letting a dynamic expression (f-string, concatenation,
    starred variable) index an unchecked directory.
    """
    from ..util.workspace import current_workspace

    paths, unverifiable = _rag_index_paths(tool_use, preview)
    if unverifiable:
        return (
            "rag_index target is not a literal path, so guardrails cannot "
            "verify it in enforce mode. Pass an explicit path or get user approval."
        )
    for path_arg in paths:
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            base = current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
        except (OSError, ValueError, RuntimeError):
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: rag_index references {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _shell_cwd(workspace: Path | None) -> Path | None:
    """Where the ``shell`` tool will run: its persistent shell may have moved."""
    from ..tools.shell import _shell_var

    shell = _shell_var.get(None)
    return shell.get_cwd() if shell is not None else workspace


def _shell_text_block_reason(
    cmd: str,
    subject: str,
    workspace: Path | None = None,
    cwd: Path | None = None,
) -> str | None:
    """Return the block reason for shell text, or None if it is allowed.

    The one rule set for anything that ends up in a shell: ``shell`` commands,
    and the text ``tmux`` hands to one (``new-session`` commands, ``send-keys``).
    ``subject`` names the source in the message.
    """
    from ..guards import check

    # The directory the command runs in: the caller's ``cwd`` (the persistent
    # shell may have ``cd``-ed), else the workspace it passed, else the live one.
    # Every rule, including plugin rules, resolves relative paths against it.
    explicit_workspace = workspace is not None
    if workspace is None:
        from ..util.workspace import current_workspace, get_session_workspace

        try:
            workspace = get_session_workspace() or current_workspace()
        except OSError:
            workspace = None
    run_cwd = cwd
    if run_cwd is None and not explicit_workspace:
        from ..util.workspace import current_workspace

        try:
            run_cwd = current_workspace()
        except OSError:
            run_cwd = None
    # The secret-path rule exempts the fixed workspace, never the live shell cwd,
    # from broad system prefixes (``/root``, ``/home``): ``workspace=`` carries it.
    decision = check(cmd, cwd=run_cwd or workspace, workspace=workspace)
    if decision.action == "allow":
        return None
    reason = decision.reason
    if decision.rule == "secret-path" and subject != "shell command":
        reason = reason.replace(
            "Secret path access blocked: shell command references ",
            f"Secret path access blocked: {subject} references ",
            1,
        )
    if decision.action == "ask":
        # Fail closed: the guardrail can't prompt, and passing ``ask`` on to
        # gptme's confirmation chain would auto-run under auto-confirm.
        return (
            f"{reason} [rule: {decision.rule}; the rule asked for "
            "confirmation, which gptme's guardrail treats as a block]"
        )
    return f"{reason} [rule: {decision.rule}]"


def _watch_block_reason(tool_use: "ToolUse", preview: str | None) -> str | None:
    """Return the block reason if a ``watch`` call runs a disallowed shell text.

    ``watch run/until/stream`` hands its command to a shell, so it gets the same
    rules as the ``shell`` tool. The other verbs run no caller-supplied command.
    """
    from ..tools.watch import _command_from_watch_content
    from ..util.workspace import current_workspace

    try:
        # The watched child runs here, not in the hook's workspace (the logdir).
        directory: Path | None = current_workspace()
    except OSError:
        directory = None

    # Check every text that may run, not one preferred source: MCP previews are
    # all argument values joined, while only ``content`` is executed.
    content = (tool_use.kwargs or {}).get("content")
    for text in (preview, tool_use.content, content):
        command = _command_from_watch_content((text or "").strip())
        if command is not None:
            if reason := _shell_text_block_reason(command, "watch command", directory):
                return reason
    return None


def _tmux_block_reason(tool_use: "ToolUse") -> str | None:
    """Return the block reason if a ``tmux`` call runs a disallowed shell text.

    ``tmux`` starts shells (``new-session``) and types into them
    (``send-keys``), so it would otherwise bypass every rule that polices the
    ``shell`` tool. The operations come from the tool's public accessor.
    """
    from ..tools.tmux import (
        get_tmux_key_text,
        get_tmux_operations,
        get_tmux_pane_cwd,
    )

    for verb, arguments in get_tmux_operations(tool_use) or []:
        directory: Path | None
        if verb == "new-session":
            # new_session passes this workspace explicitly via tmux's -c option;
            # the server process cwd may belong to a different conversation.
            from ..util.workspace import current_workspace

            text = arguments
            try:
                directory = current_workspace()
            except OSError:
                directory = None
        elif verb == "send-keys":
            parts = arguments.split(maxsplit=1)
            text = get_tmux_key_text(parts[1]) if len(parts) > 1 else ""
            directory = get_tmux_pane_cwd(parts[0]) if parts else None
        else:
            continue
        # This is a snapshot, not shell emulation: a preceding cd or dynamic
        # shell code can still change how later input resolves paths.
        reason = _shell_text_block_reason(text.strip(), f"tmux {verb}", directory)
        if reason:
            return reason
    return None


# ---------------------------------------------------------------------------
# Mode helpers
# ---------------------------------------------------------------------------

_GUARDRAILS_MODE_ENV = "GPTME_GUARDRAILS"
_VALID_MODES = {"shadow", "enforce", "off"}


def _get_mode() -> str:
    """Read the guardrail mode from the environment (default: shadow)."""
    raw = os.environ.get(_GUARDRAILS_MODE_ENV, "shadow").strip().lower()
    if raw not in _VALID_MODES:
        logger.warning(
            f"Unknown GPTME_GUARDRAILS mode {raw!r}, defaulting to 'shadow'. "
            f"Valid modes: {', '.join(sorted(_VALID_MODES))}"
        )
        return "shadow"
    return raw


# ---------------------------------------------------------------------------
# The guardrail hook
# ---------------------------------------------------------------------------


def guardrail_hook(
    tool_use: "ToolUse",
    preview: str | None = None,
    workspace: Path | None = None,
) -> ConfirmationResult | None:
    """Deterministic pre-execution guardrail hook (TOOL_CONFIRM, priority 200).

    In shadow mode (default) — logs what would be blocked but returns ``None``
    to fall through to the next hook (no behavior change).

    In enforce mode — returns ``ConfirmationResult.skip(reason)`` to prevent
    the tool from running.

    In off mode — returns ``None`` always (hook is a no-op).
    """
    mode = _get_mode()
    if mode == "off":
        return None

    try:
        block_reason = _tool_block_reason(tool_use, preview, workspace)
    except Exception:
        # The hook registry logs and skips a raising hook, which would let the
        # call through. A policy that cannot evaluate a call must not allow it.
        logger.exception("Guardrail check failed")
        block_reason = "guardrail check failed internally (fail closed)"

    if block_reason is None:
        return None  # Allow — fall through to next hook

    if mode == "shadow":
        logger.warning("Guardrail (shadow): would block — %s", block_reason)
        return None  # Shadow mode: log but don't actually block

    # Enforce mode — policy_block_message logs the block once at WARNING
    message = f"Blocked by guardrail: {block_reason}"
    if tool_use.tool == "shell":
        from ..tools.shell_validation import format_denial  # fmt: skip

        message = format_denial(message)
    return ConfirmationResult.skip(policy_block_message("guardrail", message).content)


def _tool_block_reason(
    tool_use: "ToolUse", preview: str | None, workspace: Path | None
) -> str | None:
    block_reason: str | None = None

    if tool_use.tool == "shell":
        cmd = (preview or tool_use.preview_content or "").strip()
        if cmd:
            block_reason = _shell_text_block_reason(
                cmd, "shell command", workspace, _shell_cwd(workspace)
            )

    elif tool_use.tool == "read":
        # Not dead code: reads dispatched by ToolUse.execute() are policed at
        # the TOOL_EXECUTE_PRE seam, but direct executors (the in-process MCP
        # server) call tool.execute() themselves and dispatch TOOL_CONFIRM.
        # Dropping this branch would silently reopen that MCP gap.
        block_reason = _read_secret_path_reason(tool_use, preview)

    elif tool_use.tool == "patch_many":
        block_reason = _patch_many_secret_path_reason(tool_use, preview)

    elif tool_use.tool == "tmux":
        block_reason = _tmux_block_reason(tool_use)

    elif tool_use.tool == "watch":
        block_reason = _watch_block_reason(tool_use, preview)

    elif tool_use.tool in _FILE_PATH_TOOLS:
        block_reason = _file_tool_secret_path_reason(tool_use)

    elif tool_use.tool in _RAG_INDEX_TOOLS:
        block_reason = _rag_index_secret_path_reason(tool_use, preview)

    return block_reason


def guardrail_pre_hook(
    data: ToolExecutePreData,
) -> Generator[Message | StopPropagation, None, None]:
    """TOOL_EXECUTE_PRE hook: deny secret-path file tool calls and disallowed ``tmux`` shell text.

    ``read`` is read-only and never calls ``execute_with_confirmation()``, so
    the confirmation chain cannot see it. Blocking here keeps that no-prompt
    guarantee: nothing in this path can ask for consent, and in shadow/off
    modes it does not block at all. A denial is reported to the model by
    ``ToolUse.execute`` as the call's result.

    ``patch_many`` and ``tmux`` are checked here too, through their public
    structured-input accessors: one secret-path target denies the whole
    (atomic) ``patch_many`` call, and ``tmux`` ``new-session``/``send-keys``
    text gets the same rules as the ``shell`` tool. ``save``, ``append``,
    ``patch`` and ``morph`` targets are checked here, before the tool can read
    or upload the file. ``rag`` / ``rag.rag_index`` catch a native
    ``rag_index`` of a secret path (ipython helper confirmation is the
    TOOL_CONFIRM branch).

    These are literal-input policies, not a sandbox for arbitrary programs.
    """
    mode = _get_mode()
    if mode == "off":  # pragma: no cover - register() skips registration
        return

    tool_use = data.tool_use
    if tool_use is None or tool_use.tool not in (
        "read",
        "patch_many",
        "tmux",
        *_FILE_PATH_TOOLS,
        *_RAG_INDEX_TOOLS,
    ):
        return

    try:
        if tool_use.tool == "read":
            block_reason = _read_secret_path_reason(tool_use)
        elif tool_use.tool in _FILE_PATH_TOOLS:
            block_reason = _file_tool_secret_path_reason(tool_use)
        elif tool_use.tool == "patch_many":
            block_reason = _patch_many_secret_path_reason(tool_use)
        elif tool_use.tool in _RAG_INDEX_TOOLS:
            block_reason = _rag_index_secret_path_reason(tool_use)
        else:
            block_reason = _tmux_block_reason(tool_use)
    except Exception:
        # The registry logs and skips a raising hook, which would allow the call.
        logger.exception("Guardrail check failed")
        block_reason = "guardrail check failed internally (fail closed)"
    if block_reason is None:
        return

    if mode == "shadow":
        logger.warning("Guardrail (shadow): would block — %s", block_reason)
        return

    data.deny(
        policy_block_message(
            "guardrail", f"Blocked by guardrail: {block_reason}"
        ).content
    )
    return
    yield  # make generator (hook protocol shape; the registry always iterates)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def is_guardrail_active() -> bool:
    """True when a guardrail hook is registered and enabled in the registry.

    The guardrail registers under one name at two seams: TOOL_CONFIRM for the
    tools that route through ``execute_with_confirmation()``, and
    TOOL_EXECUTE_PRE for ``read``. Both are gated by ``HOOK_ALLOWLIST`` and
    ``disable_hook``, so this answers whether *any* guardrail enforcement is
    live rather than assuming a particular hook type.
    """
    from . import HookType, get_hooks

    return any(
        h.name == "guardrails" and h.enabled
        for hook_type in (HookType.TOOL_CONFIRM, HookType.TOOL_EXECUTE_PRE)
        for h in get_hooks(hook_type)
    )


def register() -> None:
    """Register the guardrail hooks with the hook registry."""
    from . import HookType, register_hook

    mode = _get_mode()
    if mode == "off":
        logger.debug("Guardrail hook disabled (GPTME_GUARDRAILS=off)")
        return

    register_hook(
        name="guardrails",
        hook_type=HookType.TOOL_CONFIRM,
        func=guardrail_hook,
        priority=200,  # above server_confirm (100) and cli_confirm (0)
        enabled=True,
    )
    # read never reaches TOOL_CONFIRM, so its secret-path policy lives on the
    # central pre-execution seam instead. patch_many and tmux are checked at
    # both seams: MCP dispatches only TOOL_CONFIRM, and patch_many edits must
    # be checked again using the canonical confirmation payload.
    register_hook(
        name="guardrails",
        hook_type=HookType.TOOL_EXECUTE_PRE,
        func=guardrail_pre_hook,
        priority=200,  # before anomaly_watchdog (150) and auto snapshots (90)
        enabled=True,
    )
    logger.debug(f"Registered guardrail hooks (mode={mode})")
