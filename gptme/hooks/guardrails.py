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
  ``shadow``  — warn about what ``enforce`` would block, return ``None`` (allow,
                fall through).
                This is the default and is fully observable. Exception: the
                ``read`` tool is denied in shadow mode too (secret paths, and
                a guardrail check that fails internally), because ``read`` has
                no confirmation step to fall back on.
  ``enforce`` — return ``ConfirmationResult.skip(reason)`` to block execution.
  ``off``     — return ``None`` always (hook is a no-op; disable fully).

**Advice** (``_ADVICE_RULES``) is refused in ``shadow`` mode too, by a hook of its
own (``advice_hook``): a search of the whole disk is slow, not dangerous, and the
model only has to name a narrower one.

**Priority** is 200 — higher than ``server_confirm`` (100) and ``cli_confirm``
(0), so the guardrail fires before any interactive prompt in server/CLI mode
and before ``auto_confirm`` in autonomous mode. In shadow mode the hook falls
through (except for ``read`` secret paths, see above).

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
import re
from collections.abc import Container, Generator
from contextvars import ContextVar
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
    _credential_files_scoped,
    note_dirs_open,
)
from ..guards.secret_path import (
    _find_secret_path_in_cmd as _find_secret_path_in_cmd,
)
from ..guards.secret_path import (
    _glob_may_name_secret as _glob_may_name_secret,
)
from ..guards.secret_path import (
    _is_secret_basename as _is_secret_basename,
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

# Rules of ``gptme.guards`` about slow commands, not about safety: see ``advice_hook``.
_ADVICE_RULES = frozenset({"wide-search"})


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


@note_dirs_open()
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
    if not path_candidates:
        path_candidates = [
            line.strip()
            for line in (preview or "").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        # Without a path, read lists the working directory. The preview doesn't say
        # so: it can be the arguments themselves, "{}".
        path_candidates = [*path_candidates, "."]
    from ..tools.read import _configured_read_root
    from ..util.workspace import current_workspace

    for path_arg in path_candidates:
        if not isinstance(path_arg, str):
            # A tool-format call can carry a list or a number as ``path``.
            # ``read`` rejects it with its own argument error before it opens
            # anything, so there is no file for this check to protect.
            continue
        # read expands ~, not shell variables or substitutions. Check its
        # literal spelling too: work$/../.ssh/config still reaches ~/.ssh.
        # Path() first, as read does: it turns ./~/x into ~/x.
        literal = os.path.expanduser(Path(path_arg))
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


@note_dirs_open()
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
    # convert reads input_path and writes output_path (see _file_tool_paths).
    "convert",
)

# ipython helper confirmation rewrites a ``rag_index(...)`` cell as tool="rag"
# with the cell as content. Native function-subtoolspec calls use rag.rag_index.
_RAG_INDEX_TOOLS: tuple[str, ...] = (
    "rag",
    "rag.rag_index",
)


def _file_tool_paths(tool_use: "ToolUse") -> list[str]:
    """Every spelling of the paths a save/append/patch/morph/convert call touches."""
    candidates: list[str] = []
    kwargs = getattr(tool_use, "kwargs", None) or {}
    if kwargs.get("path"):
        candidates.append(str(kwargs["path"]))
    candidates.extend(
        str(kwargs[key]) for key in ("input_path", "output_path") if kwargs.get(key)
    )
    args = getattr(tool_use, "args", None)
    if args:
        fn = " ".join(args)
        if fn.startswith(("save ", "append ", "patch ")):
            fn = fn.split(" ", 1)[1]
        candidates.append(fn)
    return [c for c in candidates if c.strip()]


@note_dirs_open()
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
        # Path() first, as these tools do: it turns ./~/x into ~/x.
        literal = os.path.expanduser(Path(path_arg))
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


# Cell/line magics whose body is Python, so it gets the literal rules; every
# other magic (``%cat``, ``%sx``, ``%%bash``, ``%%writefile``, ...) takes
# shell-style operands and gets the ``shell`` tool's rules.
_IPYTHON_PYTHON_MAGICS = frozenset(
    {"time", "timeit", "prun", "capture", "debug", "pdb", "memit", "lprun"}
)
# Cell magics whose body is data (written to a file, or only rendered): only the
# line (a path) is checked.
_IPYTHON_DATA_MAGICS = frozenset(
    {"writefile", "file", "markdown", "html", "latex", "svg", "js", "javascript"}
)
_IPYTHON_SHELL_CALLS = frozenset({"system", "getoutput", "system_raw", "system_piped"})
# Cell magics that run their body with a Python interpreter in a subprocess
# (``%%python3``, ``%%script python3``): the body is Python, so it gets the
# literal rules rather than the shell's command-name skip.
_IPYTHON_PYTHON_INTERPRETERS = re.compile(r"^pypy\d*$|^python[\d.]*$")
# Cell magics (or ``%%script`` interpreters) whose body is shell: it gets only
# the shell rules. Parsing it as Python too would read ``key="example.key"`` as
# a string literal naming a secret.
_IPYTHON_SHELL_INTERPRETERS = frozenset(
    {"sh", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "fish"}
)
# Calls that hand a literal command to a shell or run it as an argv:
# ``os.system("cat ~/.netrc")``. The string is one token to the literal rules,
# so ``~`` is not expanded and the path is never seen. Keyed by qualified name;
# the value is ``(start, variadic)``: the command is the positional argument at
# ``start``, or every positional argument from ``start`` on when ``variadic``
# (``os.execl(path, arg0, arg1, ...)``).
_PYTHON_SHELL_CALLS: dict[str, tuple[int, bool]] = {
    **{f"os.{n}": (0, False) for n in ("system", "popen")},
    **{
        f"subprocess.{n}": (0, False)
        for n in (
            "run",
            "call",
            "check_call",
            "check_output",
            "Popen",
            "getoutput",
            "getstatusoutput",
        )
    },
    "asyncio.create_subprocess_shell": (0, False),
    "asyncio.create_subprocess_exec": (0, True),
    "pty.spawn": (0, False),
    **{f"os.exec{v}": (1, False) for v in ("v", "ve", "vp", "vpe")},
    **{f"os.exec{v}": (1, True) for v in ("l", "le", "lp", "lpe")},
    **{f"os.spawn{v}": (2, False) for v in ("v", "ve", "vp", "vpe")},
    **{f"os.spawn{v}": (2, True) for v in ("l", "le", "lp", "lpe")},
    "os.posix_spawn": (1, False),
    "os.posix_spawnp": (1, False),
}
_PYTHON_SHELL_MODULES = frozenset(q.split(".")[0] for q in _PYTHON_SHELL_CALLS)
# Keyword spellings of the command a ``_PYTHON_SHELL_CALLS`` runner executes.
_PYTHON_SHELL_CALL_KEYWORDS = frozenset({"args", "command", "cmd", "argv", "program"})
# ``-n 1``, ``-s cumulative``, ``-T out.txt``: a flag and an optional plain value.
_IPYTHON_MAGIC_OPTIONS = re.compile(
    r"^(?:\s*-\w+(?:\s+[^\s'\"()\[\]{}=-][^\s'\"()\[\]{}=]*(?=\s))?)+\s*"
)
# Bare flags only (``-n1 -r1``): the next token is code, not a value.
_IPYTHON_MAGIC_FLAGS = re.compile(r"^(?:\s*-\w+)+\s*")
_QUOTED = re.compile(r"""(['\"])(.+?)\1""")


def _str_args(call: ast.Call) -> list[str]:
    return [
        a.value
        for a in call.args
        if isinstance(a, ast.Constant) and isinstance(a.value, str)
    ]


def _is_get_ipython_method(func: ast.expr) -> bool:
    """Whether ``func`` is ``get_ipython().<attr>``."""
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Call)
        and isinstance(func.value.func, ast.Name)
        and func.value.func.id == "get_ipython"
    )


# IPython's magic runners and their parameter names, in call order.
_IPYTHON_MAGIC_RUNNERS = {
    "run_line_magic": ("magic_name", "line"),
    "run_cell_magic": ("magic_name", "line", "cell"),
}


def _magic_runner_bound(call: ast.Call, func: ast.Attribute) -> dict[str, ast.expr]:
    """Arguments of ``<x>.run_line_magic``/``run_cell_magic`` by parameter name,
    whether passed by position or keyword."""
    params = _IPYTHON_MAGIC_RUNNERS[func.attr]
    bound: dict[str, ast.expr] = dict(zip(params, call.args))
    bound.update({k.arg: k.value for k in call.keywords if k.arg in params})
    return bound


def _magic_runner_args(call: ast.Call, func: ast.Attribute) -> list[str]:
    """Literal arguments of ``<x>.run_line_magic``/``run_cell_magic``, by position
    or keyword; empty unless every parameter is a string literal."""
    params = _IPYTHON_MAGIC_RUNNERS[func.attr]
    bound = _magic_runner_bound(call, func)
    texts: list[str] = []
    for name in params:
        node = bound.get(name)
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            return []
        texts.append(node.value)
    return texts


def _python_import_aliases(tree: ast.AST) -> dict[str, set[str]]:
    """Every shell-runner module or function a cell may bind a name to, by import.

    ``import subprocess as sp`` maps ``sp`` to ``{"subprocess"}``; ``from os import
    system`` maps ``system`` to ``{"os.system"}``. A name keeps all its bindings,
    and ``_call_qualnames`` also keeps the name itself, so a rebinding later in
    the cell (``from os import path as subprocess``) adds a reading of an earlier
    call instead of replacing it.
    """
    aliases: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _IPYTHON_MAGIC_RUNNERS
        ):
            # ``%time from os import system``: a Python magic runs in the user
            # namespace, so its imports bind names for the rest of the cell.
            args = _magic_runner_args(node, node.func)
            if len(args) in (2, 3) and args[0] in _IPYTHON_PYTHON_MAGICS:
                # ``%%timeit -n1 from os import system``: setup line and body both.
                for text in args[1:]:
                    # Options may carry a value (``-n 1``) or not (``-n1``), and
                    # the two cannot be told apart from the text: try both.
                    for code in (
                        _IPYTHON_MAGIC_OPTIONS.sub("", text),
                        _IPYTHON_MAGIC_FLAGS.sub("", text),
                    ):
                        try:
                            inner = _python_import_aliases(ast.parse(code))
                        except SyntaxError:
                            continue
                        for name, targets in inner.items():
                            aliases.setdefault(name, set()).update(targets)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.asname and a.name.split(".")[0] in _PYTHON_SHELL_MODULES:
                    aliases.setdefault(a.asname, set()).add(a.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] in _PYTHON_SHELL_MODULES
        ):
            # ``from asyncio.subprocess import create_subprocess_shell`` is the
            # package's runner under a submodule spelling.
            package = node.module.split(".")[0]
            for a in node.names:
                if a.name == "*":
                    # ``from os import *`` binds every runner of the module by name.
                    for qual in _PYTHON_SHELL_CALLS:
                        mod, _, fn = qual.rpartition(".")
                        if mod == package:
                            aliases.setdefault(fn, set()).add(qual)
                else:
                    aliases.setdefault(a.asname or a.name, set()).update(
                        {f"{node.module}.{a.name}", f"{package}.{a.name}"}
                    )
    return aliases


def _imported_modules(node: ast.expr) -> list[str]:
    """Modules ``__import__("subprocess")`` / ``importlib.import_module(
    "subprocess")`` may return.

    ``__import__("os.path")`` returns the top-level ``os`` (unless ``fromlist``
    is given), so a dotted name is read as both the full name and its package.
    """
    if not (isinstance(node, ast.Call) and node.args):
        return []
    func, arg = node.func, node.args[0]
    if not (
        (isinstance(func, ast.Name) and func.id == "__import__")
        or (isinstance(func, ast.Attribute) and func.attr == "import_module")
    ):
        return []
    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
        return []
    return sorted({arg.value, arg.value.split(".")[0]})


def _dotted_name(node: ast.expr) -> str | None:
    """``a.b.c`` for a chain of attribute accesses on a name, else ``None``."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _call_qualnames(func: ast.expr, aliases: dict[str, set[str]]) -> list[str]:
    """``module.function`` readings of a call target, through the cell's import
    aliases. The unaliased name is always one of them, since an import later in
    the cell does not change what an earlier call resolved to. A submodule
    (``asyncio.subprocess.create_subprocess_exec``) is also read as its package's
    runner, which is where the table keys it."""
    if isinstance(func, ast.Name):
        return sorted(aliases.get(func.id, ()))
    if not isinstance(func, ast.Attribute):
        return []
    base = _dotted_name(func.value)
    if base is not None:
        root, _, rest = base.partition(".")
        modules: set[str] = {base}
        for target in aliases.get(root, ()):
            modules.add(f"{target}.{rest}" if rest else target)
    else:
        modules = set(_imported_modules(func.value))
    return sorted(
        {f"{m}.{func.attr}" for m in modules}
        | {f"{m.split('.')[0]}.{func.attr}" for m in modules}
    )


def _positional_args(call: ast.Call) -> list[ast.expr]:
    """Positional arguments with literal ``*[...]`` / ``*(...)`` expanded."""
    args: list[ast.expr] = []
    for a in call.args:
        if isinstance(a, ast.Starred) and isinstance(a.value, (ast.List, ast.Tuple)):
            args.extend(a.value.elts)
        else:
            args.append(a)
    return args


def _python_shell_call_texts(
    call: ast.Call, aliases: dict[str, set[str]] | None = None
) -> list[str]:
    """The literal commands of ``os.system("...")``-style calls, one per reading.

    A callee that may resolve to several runners (a name imported twice) is
    read under each spec. The commands stay separate: joined, one reading's
    operands would change how the shell rules read another's.
    """
    func = call.func
    # ``ip = get_ipython(); ip.system(...)``: IPython's shell runners on any
    # reference to the shell.
    if isinstance(func, ast.Attribute) and func.attr in _IPYTHON_SHELL_CALLS:
        specs = [(0, False)]
    else:
        specs = sorted(
            {
                _PYTHON_SHELL_CALLS[q]
                for q in _call_qualnames(func, aliases or {})
                if q in _PYTHON_SHELL_CALLS
            }
        )
    texts = [_call_text_for_spec(call, *spec) for spec in specs]
    # ``os.execv(path, argv)``: the OS runs ``path``; ``argv[0]`` is only a
    # display name. Read the call with ``path`` as the command as well.
    texts += [_exec_path_text(call, *spec) for spec in specs if spec[0] > 0]
    return [t for t in texts if t]


def _exec_path_text(call: ast.Call, start: int, variadic: bool) -> str | None:
    """The literal command of an ``exec``/``spawn``-style call read as
    ``path argv[1:]``, where ``path`` is the argument before the argv at ``start``."""
    args = _positional_args(call)
    if any(isinstance(a, ast.Starred) for a in args[:start]) or len(args) < start:
        return None  # the position is unknown; the argv reading already covers it
    path = _literal_command(args[start - 1])
    if path is None:
        return None
    rest: list[ast.expr] = []
    if len(args) > start:
        argv = args[start]
        if variadic:
            rest = args[start + 1 :]
        elif isinstance(argv, (ast.List, ast.Tuple)):
            rest = list(argv.elts[1:])
    parts = [path, *(t for t in (_literal_command(a) for a in rest) if t)]
    return " ".join(parts)


def _call_text_for_spec(call: ast.Call, start: int, variadic: bool) -> str | None:
    """The literal command of ``call`` when its command starts at ``start``."""
    args = _positional_args(call)
    if any(isinstance(a, ast.Starred) for a in args[: start + 1]):
        # ``*a`` of unknown length shifts every later position: read them all.
        start, variadic = 0, True
    if len(args) > start:
        # A positional argument wins, because that is the one the call binds.
        parts = [
            _literal_command(a)
            for a in (args[start:] if variadic else args[start : start + 1])
        ]
        texts = [t for t in parts if t]
        return " ".join(texts) if texts else None
    # The same command is often spelled as a keyword: ``subprocess.run(
    # args="cat ~/.netrc", shell=True)``, ``os.system(command=...)``,
    # ``subprocess.getoutput(cmd=...)``.
    for keyword in call.keywords:
        if keyword.arg in _PYTHON_SHELL_CALL_KEYWORDS:
            return _literal_command(keyword.value)
    return None


def _literal_command(node: ast.expr) -> str | None:
    """A command given as a string (also bytes or a placeholder-free f-string),
    or as a list/tuple of them (``subprocess.run(["sh", "-c", "cat ~/.netrc"])``),
    joined by spaces."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bytes):
            return node.value.decode("utf-8", "replace")
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        if all(isinstance(v, ast.Constant) for v in node.values):
            return "".join(
                str(v.value) for v in node.values if isinstance(v, ast.Constant)
            )
        return None
    if isinstance(node, ast.Starred):
        return _literal_command(node.value)
    if isinstance(node, (ast.List, ast.Tuple)):
        parts = [t for t in (_literal_command(e) for e in node.elts) if t]
        return " ".join(parts) if parts else None
    return None


def _ipython_magic_block_reason(
    call: ast.Call,
    workspace: Path | None,
    depth: int,
    aliases: dict[str, set[str]] | None = None,
) -> str | None:
    """Reason for an IPython-transformed ``get_ipython().<call>(...)`` node,
    or for a Python call that hands a literal string to a shell."""
    func = call.func
    # ``ip = get_ipython(); ip.run_cell_magic(...)``: the magic runners on any
    # reference to the shell, as for ``ip.system_raw`` below.
    is_magic_runner = (
        isinstance(func, ast.Attribute) and func.attr in _IPYTHON_MAGIC_RUNNERS
    )
    if not (
        isinstance(func, ast.Attribute)
        and (_is_get_ipython_method(func) or is_magic_runner)
    ):
        for text in _python_shell_call_texts(call, aliases):
            if not text.strip():
                continue
            reason = _shell_text_block_reason(
                text, "ipython shell command", workspace, workspace
            )
            if reason is not None:
                return reason
        return None
    args = _magic_runner_args(call, func) if is_magic_runner else _str_args(call)
    if not args and func.attr in _IPYTHON_SHELL_CALLS:
        # ``get_ipython().system(cmd="...")``: the keyword spelling of the command.
        args = _python_shell_call_texts(call)[:1]
    texts: list[str] = []
    nested: list[str] = []
    if func.attr in _IPYTHON_SHELL_CALLS and args:
        texts = args[:1]  # ``!cmd`` and ``x = !cmd``
    elif func.attr == "run_line_magic" and len(args) == 2:
        name, line = args
        if name in _IPYTHON_PYTHON_MAGICS:
            # Drop magic options (``%timeit -n 1 -r 3 expr``): not Python.
            nested = [
                _IPYTHON_MAGIC_OPTIONS.sub("", line),
                _IPYTHON_MAGIC_FLAGS.sub("", line),
            ]
            reason = _quoted_secret_reason(line, workspace)
            if reason is not None:
                return reason
        elif name in ("sx", "system"):
            texts = [line]
        else:
            texts = [f"{name} {line}"]  # ``%cat``-style aliases, ``%run``, ``%load``
    elif func.attr == "run_cell_magic" and len(args) == 3:
        name, line, body = args
        interpreter = line.split()[0] if name == "script" and line.split() else name
        if name in _IPYTHON_PYTHON_MAGICS or _IPYTHON_PYTHON_INTERPRETERS.match(
            interpreter.rsplit("/", 1)[-1]
        ):
            nested = [body]
            if name in _IPYTHON_PYTHON_MAGICS:
                # ``%%timeit -n1 setup``: the line is options plus setup code.
                nested.extend(
                    (
                        _IPYTHON_MAGIC_OPTIONS.sub("", line),
                        _IPYTHON_MAGIC_FLAGS.sub("", line),
                    )
                )
                reason = _quoted_secret_reason(line, workspace)
                if reason is not None:
                    return reason
        else:
            parts = (line,) if name in _IPYTHON_DATA_MAGICS else (line, body)
            texts = [t for t in parts if t.strip()]
            if (
                name not in _IPYTHON_DATA_MAGICS
                and interpreter.rsplit("/", 1)[-1] not in _IPYTHON_SHELL_INTERPRETERS
            ):
                # ``%%script --bg python3``, ``%%script /usr/bin/env python3``,
                # ``%%script ipython``: an interpreter we cannot name from the
                # line still runs a Python body. A known shell is skipped: its
                # body can parse as Python (``key="example.key"``) and match.
                nested = [body]
                # ``%%script ruby``: not Python, so ``nested`` cannot parse it;
                # its quoted strings are still checked for secret paths.
                reason = _quoted_secret_reason(body, workspace)
                if reason is not None:
                    return reason
    if is_magic_runner and not args:
        # A parameter is not a literal (``m = "bash"; ip.run_cell_magic(m, "",
        # "cat ~/.netrc")``): the magic cannot be named, so every literal passed
        # to it is checked as shell text.
        texts = [
            a.value
            for a in (*call.args, *(k.value for k in call.keywords))
            if isinstance(a, ast.Constant)
            and isinstance(a.value, str)
            and a.value.strip()
        ]
    for text in texts:
        reason = _shell_text_block_reason(
            # IPython escapes run in the process's cwd, not the shell tool's.
            text,
            "ipython shell escape",
            workspace,
            workspace,
        )
        if reason is not None:
            return reason
    for text in nested:
        reason = _ipython_secret_path_reason(text, workspace, depth + 1, aliases)
        if reason is not None:
            return reason
    return None


def _walk_module_scope(tree: ast.AST) -> Generator[ast.AST, None, None]:
    """``ast.walk`` that yields functions, lambdas and classes but not their bodies."""
    todo: list[ast.AST] = [tree]
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            todo.extend(ast.iter_child_nodes(node))


def _ipython_shell_names(tree: ast.AST) -> set[str]:
    """Names that, at the cell's top level, hold IPython's shell and nothing else.

    ``ip = get_ipython()``. A name assigned more than once, or assigned inside a
    function, may hold another object at the call, so its ``run_cell_magic`` is
    ordinary code and gets no data-body exemption.
    """
    stores: dict[str, int] = {}
    shells: set[str] = set()
    for node in _walk_module_scope(tree):
        # Every way to bind a name: assignment targets, ``import x as ip``,
        # ``def ip`` / ``class ip``.
        bound = (
            [node.id]
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            else [(node.asname or node.name).split(".")[0]]
            if isinstance(node, ast.alias)
            else [node.name]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            else []
        )
        for name in bound:
            stores[name] = stores.get(name, 0) + 1
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "get_ipython"
        ):
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            ):
                if isinstance(target, ast.Name):
                    shells.add(target.id)
    rebound_in_function = {
        name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Global, ast.Nonlocal))
        for name in node.names
    }
    return {
        name
        for name in shells
        if stores.get(name) == 1 and name not in rebound_in_function
    }


@_credential_files_scoped
def _ipython_secret_path_reason(
    code: str,
    workspace: Path | None = None,
    depth: int = 0,
    outer_aliases: dict[str, set[str]] | None = None,
) -> str | None:
    """Return the block reason if an ``ipython`` cell names a secret path.

    Like the other rules here this is a literal-input policy, not a sandbox:
    it catches a string literal that is a secret path (``open("~/.ssh/id_rsa")``)
    and the IPython escapes that run a shell or a magic (``!cmd``, ``x = !cmd``,
    ``%cat path``, ``%%bash``), which get the ``shell`` tool's rules. A path
    built at runtime is out of reach, as it is for shell text.

    The cell is first run through IPython's own input transformer, so escapes
    are recognised by its tokenizer (a ``!`` inside a string is just text) and
    the result is valid Python for ``ast``.
    """
    if depth > 3:
        # ``%%capture`` nested past the limit: unverifiable, so not allowed.
        return (
            "Secret path access blocked: ipython cell magics nested too deeply "
            "to check. Split the cell."
        )
    try:
        from IPython.core.inputtransformer2 import TransformerManager
    except ImportError:
        return None  # the ipython tool cannot run without IPython
    if workspace is None:
        from ..util.workspace import current_workspace

        # Where the cell's relative paths resolve; the home-prefix exemption for a
        # root container (HOME=/root) needs it, as in the rag_index rule.
        try:
            workspace = current_workspace()
        except (OSError, ValueError, RuntimeError):
            workspace = None
    try:
        tree = ast.parse(TransformerManager().transform_cell(code))
    except (SyntaxError, ValueError):
        return None  # the cell fails before it can read anything
    # Bodies of data magics (``%%writefile``) are file content, not paths.
    data_bodies: set[int] = set()
    shell_names = _ipython_shell_names(tree)
    aliases = _python_import_aliases(tree)
    # A magic body (``%time``, ``%%capture``) runs in the cell's namespace.
    for bound_name, targets in (outer_aliases or {}).items():
        aliases.setdefault(bound_name, set()).update(targets)
    for node in ast.walk(tree):
        # IPython's own runner, directly or through a name bound to it, by
        # position or keyword. Another object's method is ordinary code.
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run_cell_magic"
            and (
                _is_get_ipython_method(node.func)
                or (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in shell_names
                )
            )
        ):
            continue
        bound = _magic_runner_bound(node, node.func)
        name, cell = bound.get("magic_name"), bound.get("cell")
        if (
            cell is not None
            and isinstance(name, ast.Constant)
            and name.value in _IPYTHON_DATA_MAGICS
        ):
            data_bodies.add(id(cell))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            reason = _ipython_magic_block_reason(node, workspace, depth, aliases)
            if reason is not None:
                return reason
        if not (
            isinstance(node, ast.Constant)
            and id(node) not in data_bodies
            and isinstance(node.value, (str, bytes))
        ):
            continue
        # ``open(b".env")``: the file APIs accept bytes paths too.
        text = (
            node.value.decode("utf-8", "replace")
            if isinstance(node.value, bytes)
            else node.value
        )
        if (
            text.strip()
            and "\n" not in text
            # Long prose is not a path; a short name may contain spaces
            # ("production secrets.env"), and a longer path has a separator.
            and ("/" in text or len(text.split()) <= 3)
            and (
                _is_secret_path(text, workspace)
                # ``open("notes.txt")`` where notes.txt links to ~/.ssh/id_rsa:
                # a literal is one concrete path, so its symlinks are followed.
                or _links_to_secret(text, workspace)
            )
        ):
            return _secret_literal_reason(text)
    return None


def _quoted_secret_reason(line: str, workspace: Path | None) -> str | None:
    """Check the quoted strings of a magic's line directly.

    Options we cannot strip make the line unparseable; this keeps that from
    hiding a literal path.
    """
    for _, text in _QUOTED.findall(line):
        if _is_secret_path(text, workspace):
            return _secret_literal_reason(text)
    return None


def _secret_literal_reason(value: str) -> str:
    return (
        f"Secret path access blocked: ipython code references {value!r}. "
        "Use a dedicated secrets manager or explicit user approval."
    )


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
    skip: Container[str] = _ADVICE_RULES,
) -> str | None:
    """Return the block reason for shell text, or None if it is allowed.

    The one rule set for anything that ends up in a shell: ``shell`` commands,
    and the text ``tmux`` hands to one (``new-session`` commands, ``send-keys``).
    ``subject`` names the source in the message, ``skip`` the rules to leave out.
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
    decision = check(cmd, cwd=run_cwd or workspace, workspace=workspace, skip=skip)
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
            f"confirmation{_ASK_IS_A_BLOCK}]"
        )
    return f"{reason} [rule: {decision.rule}]"


def _watch_block_reason(
    tool_use: "ToolUse", preview: str | None, skip: Container[str] = _ADVICE_RULES
) -> str | None:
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
            if reason := _shell_text_block_reason(
                command, "watch command", directory, skip=skip
            ):
                return reason
    return None


def _tmux_block_reason(
    tool_use: "ToolUse", skip: Container[str] = _ADVICE_RULES
) -> str | None:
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
        reason = _shell_text_block_reason(
            text.strip(), f"tmux {verb}", directory, skip=skip
        )
        if reason:
            return reason
    return None


# ---------------------------------------------------------------------------
# Mode helpers
# ---------------------------------------------------------------------------

_GUARDRAILS_MODE_ENV = "GPTME_GUARDRAILS"
_VALID_MODES = {"shadow", "enforce", "off"}
# Ends the reason for a rule that answered ``ask``; not true in shadow mode.
_ASK_IS_A_BLOCK = ", which gptme's guardrail treats as a block"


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


def _warning_reason(block_reason: str) -> str:
    """Reword a block reason for shadow mode, where the guardrail only warns.

    The reasons are written for a refusal ("Secret path access blocked: ...",
    "Blocked: ...", "... operations are blocked.", "... (fail closed)"), which would be
    wrong here. Don't say that the call ran, either: the user may still decline it.
    """
    reason = block_reason.removeprefix("Blocked: ").replace(" blocked: ", ": ", 1)
    reason = re.sub(r"\b(is|are) blocked\.", r"\1 risky.", reason, count=1)
    reason = reason.replace(" (fail closed)", "").rstrip()
    reason = reason.replace(_ASK_IS_A_BLOCK, "")
    return reason if reason.endswith(".") else f"{reason}."


def _warn_not_blocked(block_reason: str) -> None:
    """Tell the user about a match in shadow mode, where the guardrail only warns."""
    logger.warning(
        "Guardrail warning: %s Not blocked: guardrails only warn by default. "
        "Set GPTME_GUARDRAILS=enforce to block this, or =off to hide the warning.",
        _warning_reason(block_reason),
    )


def _blocks_in_shadow(tool_use: "ToolUse") -> bool:
    """True for calls that shadow mode must still block.

    ``read`` is loaded by default and never asks for confirmation, so in shadow
    mode a secret-path rule that only logs would let every default session read
    ``~/.ssh/id_rsa`` or ``.env`` with no prompt. ``GPTME_GUARDRAILS=off`` is the
    explicit opt-out.
    """
    return tool_use.tool == "read"


# ---------------------------------------------------------------------------
# The guardrail hook
# ---------------------------------------------------------------------------

# The call guardrail_pre_hook warned about last, and why. save, patch, tmux and others
# are checked by both hooks, and one call should give one warning.
_warned_call: ContextVar[tuple["ToolUse", str] | None] = ContextVar(
    "guardrail_warned_call", default=None
)


def guardrail_hook(
    tool_use: "ToolUse",
    preview: str | None = None,
    workspace: Path | None = None,
) -> ConfirmationResult | None:
    """Deterministic pre-execution guardrail hook (TOOL_CONFIRM, priority 200).

    In shadow mode (default) — warns about what it would block but returns ``None``
    to fall through to the next hook, except for ``read``, which is blocked as in
    enforce mode (see ``_blocks_in_shadow``).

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

    if mode == "shadow" and not _blocks_in_shadow(tool_use):
        warned = _warned_call.get()
        if warned is None or warned[0] is not tool_use or warned[1] != block_reason:
            _warn_not_blocked(block_reason)
        return None  # Shadow mode: log but don't actually block

    # Enforce mode — policy_block_message logs the block once at WARNING
    message = f"Blocked by guardrail: {block_reason}"
    if tool_use.tool == "shell":
        from ..tools.shell_validation import format_denial  # fmt: skip

        message = format_denial(message)
    return ConfirmationResult.skip(policy_block_message("guardrail", message).content)


def _ipython_cell_text(tool_use: "ToolUse", preview: str | None) -> str:
    """The cell ``execute_python`` will run, selected the way it selects it.

    A tool-format call can carry both ``command`` and ``code``. Checked by the
    wrong key, it would pass as harmless while ``execute_python`` runs ``code``.
    """
    if tool_use.content is not None and tool_use.args is not None:
        return tool_use.content.strip()
    if tool_use.kwargs is not None:
        code = tool_use.kwargs.get("code")
        return code.strip() if isinstance(code, str) else ""
    return (tool_use.content or preview or "").strip()


def _shell_block_reason(
    tool_use: "ToolUse",
    preview: str | None,
    workspace: Path | None,
    skip: Container[str] = _ADVICE_RULES,
) -> str | None:
    """Return the block reason if a ``shell`` call runs a disallowed command."""
    # Check every text that may run, not one preferred source: a Markdown
    # call keeps its command in ``content`` while ``preview`` is a rendered
    # (fenced) copy, so judging only the preview lets command-position rules
    # (the secret-name glob check) miss the executed command.
    content = getattr(tool_use, "content", None)
    kwargs_command = (getattr(tool_use, "kwargs", None) or {}).get("command")
    texts: list[str] = []
    for text in (
        content,
        kwargs_command,
        preview,
        getattr(tool_use, "preview_content", None),
    ):
        cmd = (text or "").strip()
        if cmd and cmd not in texts:
            texts.append(cmd)
    for cmd in texts:
        block_reason = _shell_text_block_reason(
            cmd, "shell command", workspace, _shell_cwd(workspace), skip
        )
        if block_reason:
            return block_reason
    return None


def _advice_reason(
    tool_use: "ToolUse", preview: str | None, workspace: Path | None
) -> str | None:
    """What the advice rules say about the shell text of this call, or None."""
    from ..guards import rule_names

    skip = frozenset(rule_names()) - _ADVICE_RULES
    if tool_use.tool == "shell":
        return _shell_block_reason(tool_use, preview, workspace, skip)
    if tool_use.tool == "watch":
        return _watch_block_reason(tool_use, preview, skip)
    if tool_use.tool == "tmux":
        return _tmux_block_reason(tool_use, skip)
    return None


def advice_hook(
    tool_use: "ToolUse",
    preview: str | None = None,
    workspace: Path | None = None,
) -> ConfirmationResult | None:
    """Refuse a needlessly slow command, such as a search of the whole disk.

    Like the ``sleep N; check`` refusal of the watch tool: on by default, before
    any prompt, and not for a command that a person typed (``/shell``) or approved.
    The model gets the reason alone. A policy block would tell it not to reach the
    same outcome another way, and count towards ending the session.
    """
    if _get_mode() == "off" or getattr(tool_use, "_human_approved", False):
        return None
    try:
        reason = _advice_reason(tool_use, preview, workspace)
    except Exception:
        logger.exception("Advice check failed, call allowed")
        return None
    if reason is None:
        return None
    from ..tools.shell_validation import format_denial

    logger.debug("Refused with advice: %s", reason)
    result = ConfirmationResult.skip(format_denial(reason))
    result.ends_turn = False  # for the model to read and try something narrower
    return result


def _tool_block_reason(
    tool_use: "ToolUse", preview: str | None, workspace: Path | None
) -> str | None:
    block_reason: str | None = None

    if tool_use.tool == "shell":
        block_reason = _shell_block_reason(tool_use, preview, workspace)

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

    elif tool_use.tool == "ipython":
        code = _ipython_cell_text(tool_use, preview)
        if code:
            # Not the hook's workspace (the logdir): the cell runs in the current one.
            block_reason = _ipython_secret_path_reason(code)

    elif tool_use.tool in _FILE_PATH_TOOLS:
        block_reason = _file_tool_secret_path_reason(tool_use)

    elif tool_use.tool in _RAG_INDEX_TOOLS:
        block_reason = _rag_index_secret_path_reason(tool_use, preview)

    return block_reason or _helper_call_secret_path_reason(tool_use)


def guardrail_warning(tool_use: "ToolUse") -> str | None:
    """The warning to show next to a call that waits for approval, or None.

    The hooks below warn in the log, when the call is already approved. A client
    that asks for the approval elsewhere (the web UI) needs the reason before that.
    Paths resolve against the current workspace.

    Only for shadow mode: ``enforce`` refuses the call itself, ``off`` says nothing.
    Nor does a ``HOOK_ALLOWLIST`` without the guardrail. It is read here because hooks
    are registered per context, and a server request thread has none to look at.
    """
    from ..config import get_config

    if _get_mode() != "shadow":
        return None
    allowlist = get_config().get_env("HOOK_ALLOWLIST")
    if allowlist and "guardrails" not in allowlist.split(","):
        return None
    try:
        block_reason = _tool_block_reason(tool_use, None, None) or _advice_reason(
            tool_use, None, None
        )
    except Exception:
        logger.exception("Guardrail check failed")
        block_reason = "guardrail check failed internally"
    if block_reason is None:
        return None
    # The rule's name helps in a log, not on an approval card.
    return _warning_reason(re.sub(r"\s*\[rule: [^\]]*\]$", "", block_reason))


# Helpers whose string arguments are search queries, not paths.
_QUERY_HELPERS = frozenset({"rag_search", "search", "search_chats"})


def _helper_call_secret_path_reason(tool_use: "ToolUse") -> str | None:
    """Apply the ``ipython`` rule to a cell that is one registered helper call.

    ``execute_python`` confirms ``view_image("x")`` as the helper's owning tool,
    with the cell as content, so the ``ipython`` branch above never sees it.
    """
    from ..tools.python import (
        _single_registered_function_owner,
        registered_function_tools,
    )

    # Only tools that own helpers: a file tool's content is not Python.
    if tool_use.tool not in registered_function_tools.values():
        return None
    code = (tool_use.content or "").strip()
    if _single_registered_function_owner(code) != tool_use.tool:
        return None
    # The owner check guarantees one call to a plain name with literal arguments.
    call = ast.parse(code).body[0].value  # type: ignore[attr-defined]
    if call.func.id in _QUERY_HELPERS:
        return None
    return _ipython_secret_path_reason(code)


def guardrail_pre_hook(
    data: ToolExecutePreData,
) -> Generator[Message | StopPropagation, None, None]:
    """TOOL_EXECUTE_PRE hook: deny secret-path file tool calls and disallowed ``tmux`` shell text.

    ``read`` is read-only and never calls ``execute_with_confirmation()``, so
    the confirmation chain cannot see it. Blocking here keeps that no-prompt
    guarantee: nothing in this path can ask for consent. Because ``read`` has
    no confirmation step to fall back on, its secret-path rule blocks in
    shadow mode too; the other tools here only log in shadow mode. A denial is
    reported to the model by ``ToolUse.execute`` as the call's result.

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

    if mode == "shadow" and not _blocks_in_shadow(tool_use):
        _warn_not_blocked(block_reason)
        _warned_call.set((tool_use, block_reason))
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
    register_hook(
        name="guardrails_advice",
        hook_type=HookType.TOOL_CONFIRM,
        func=advice_hook,
        priority=190,  # after guardrails, before any prompt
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
