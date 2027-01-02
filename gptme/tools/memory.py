"""Persistent memory tool backed by the shared layered memory store.

Use explicit user scope for cross-project preferences; project and CC scopes
remain workspace-local. Startup loading depends on the harness configuration.
"""

import shlex
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path

from ..dirs import get_workspace
from ..memory import MemoryEntry, MemoryRoot, MemoryStore, slugify, update_index_line
from ..memory.roots import SCOPES, MemoryLookupError, is_chat_folder
from ..memory.schema import (
    DISGUISED_NAME_RE,
    TYPE_ORDER,
    MemoryParseError,
    parse_entry,
)
from ..memory.schema import printable as _show
from ..message import Message
from ..util.ask_execute import execute_with_confirmation
from ..util.workspace import get_session_workspace
from .base import Parameter, ToolSpec, ToolUse, get_current_tool_use

instructions = """
Save durable knowledge for future sessions.

Remember durable corrections, preferences and facts absent from code/instructions;
honor "remember this". Skip secrets, one-off task state and file-derived trivia.

Types: user (preference), feedback (correction), project (local fact),
reference (pointer), general (default); omit type to preserve an existing type.

Scopes: user = cross-project; project = existing workspace memory/;
cc = workspace Claude Code directory; agent = configured agent workspace;
explicit = GPTME_MEMORY_DIRS. Unavailable scopes error without fallback.
Default: explicit, existing project memory/, else CC (NOT user-wide).

First line: index summary; rest: details. Destination shown before approval.
Correct a memory or drop one fact from it: read it whole first (shell
`gptme-util memory show <name>`; the loaded index is only its summary), then save
it again under the same name and scope (shown above the loaded index) with the
full corrected text (first line = new summary). Leave a dropped fact out without
a remark about it. Never patch/edit the note file: MEMORY.md keeps the old line
and the next chat still believes it.
Forget a whole memory: shell `gptme-util memory delete <name> --yes`.

gptme loads budgeted MEMORY.md indexes; recall retrieves full entries.
Claude Code natively loads only its project CC root; other roots and Codex
need recall hooks, explicit recall or an AGENTS.md export.
Saving sets up no harness.
""".strip()

instructions_format = {
    "markdown": "Use a code block tagged `memory <name> [--scope <scope>] [--type <type>]`. The first line is the description; the rest is the body.",
    "xml": 'Use <tool-use><memory args="name --scope user --type user">Summary and body</memory></tool-use>. The args attribute uses shell quoting.',
}


def examples(tool_format):
    content = "User prefers short, direct answers without preamble."
    call = ToolUse(
        "memory",
        ["prefer-short-answers", "--scope", "user", "--type", "user"],
        content,
        kwargs={
            "name": "prefer-short-answers",
            "content": content,
            "scope": "user",
            "type": "user",
        },
    )
    return f"""
> User: remember that I prefer short answers across projects
> Assistant:
{call.to_output(tool_format)}
> System: Memory 'prefer-short-answers' saved (scope: user).
""".strip()


def _printable(text: str) -> str:
    """Escape controls and invisible characters, and keep a typed escape distinct."""
    return _show(_show(text, DISGUISED_NAME_RE))


def _save_prompt(name: str, scope: str, target: Path) -> str:
    """Confirmation text for a save; the name comes from the model.

    A save under a name in use drops the earlier text, so the question says so.
    """
    if not target.is_file():
        return _printable(f"Save memory '{name}' (scope: {scope}) to `{target}`?")
    question = f"Replace memory '{name}' (scope: {scope}) at `{target}`?"
    try:
        current = parse_entry(target, scope=scope).description
    except (OSError, ValueError, MemoryParseError):
        current = ""
    if current:
        short = current if len(current) <= 200 else current[:200].rstrip() + "…"
        question += f" It now says: {short}"
    return _printable(question)


# Kept as module-level names for callers and tests; the implementation lives
# in gptme.memory so gptme-util and other harnesses share it.
_slugify = slugify


def _update_memory_index(
    memory_dir: Path, slug: str, filename: str, description: str
) -> None:
    """Add or update an entry line in MEMORY.md (delegates to gptme.memory)."""
    update_index_line(
        memory_dir,
        MemoryEntry(name=slug, description=description, path=memory_dir / filename),
    )


def _save_to_root(
    name: str, content: str, root: MemoryRoot, *, type: str | None = None
) -> str:
    lines = content.strip().splitlines()
    description = lines[0].strip() if lines else name
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else content.strip()
    return str(
        MemoryStore([root]).save(name, description, body, scope=root.scope, type=type)
    )


def save_memory(
    name: str,
    content: str,
    workspace: Path | None = None,
    *,
    scope: str | None = None,
    type: str | None = None,
) -> str:
    """Save through the layered store, returning the selected file path.

    Omitted scope follows the CLI's default (explicit, project, else CC).
    Explicit scopes must be available in the resolved roots; no fallback occurs.
    Omitted type preserves an existing entry's type, else defaults to general.
    """
    store = MemoryStore.from_workspace(workspace or get_workspace())
    return _save_to_root(name, content, store.root(scope), type=type)


def prepare_pending_memory(call: ToolUse, workspace: Path | None = None) -> ToolUse:
    """Resolve a server's initial approval without creating directories or files.

    The same normalization as execution is used for native, Markdown and XML
    calls. Invalid calls keep their normal execution-time error reporting.
    """
    try:
        name, _content, scope, _type, _args = _parse_memory_call(
            call.content, call.args, call.kwargs, call._format == "xml"
        )
        workspace = (workspace or get_workspace()).resolve()
        selected = MemoryStore.from_workspace(workspace).root(scope)
        root = MemoryRoot(selected.scope, selected.path.resolve())
        target = MemoryStore([root]).destination(name, root.scope)
    except (KeyError, OSError, RuntimeError, ValueError):
        return call
    return replace(
        call,
        confirmation_header=_save_prompt(name, root.scope, target),
        _memory_root=(root.scope, root.path),
    )


_MEMORY_FLAGS = ("--scope", "--type")
_MEMORY_USAGE = "Error: expected `memory <name> [--scope <scope>] [--type <type>]`."


def _is_memory_flag(token: str) -> bool:
    """Whether *token* is a reserved memory flag, bare or as ``--flag=value``."""
    return token.split("=", 1)[0] in _MEMORY_FLAGS


def _parse_memory_flags(
    args: list[str],
    *,
    scope: str | None,
    type: str | None,
    literal_name: bool = False,
) -> tuple[str, str | None, str | None]:
    """Parse `name [--scope <scope>] [--type <type>]` in either flag order.

    Each flag also accepts the ``--flag=value`` form.
    """
    if not args or (not literal_name and _is_memory_flag(args[0])):
        raise ValueError(
            "Error: memory tool requires a name argument, e.g. `memory my-memory-name`"
        )
    name, rest = args[0], args[1:]
    values: dict[str, str | None] = {"--scope": scope, "--type": type}
    i = 0
    while i < len(rest):
        flag, eq, inline = rest[i].partition("=")
        if flag not in values or values[flag] is not None:
            raise ValueError(_MEMORY_USAGE)
        if eq:
            if not inline:
                raise ValueError(f"Error: {flag} requires a value.")
            values[flag] = inline
            i += 1
            continue
        if i + 1 >= len(rest):
            raise ValueError(f"Error: {flag} requires a value.")
        values[flag] = rest[i + 1]
        i += 2
    return name, values["--scope"], values["--type"]


def _parse_memory_call(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
    xml: bool,
) -> tuple[str, str, str | None, str | None, list[str]]:
    if kwargs and any(
        not isinstance(value, str)
        for key, value in kwargs.items()
        if key in ("name", "content", "scope", "type")
    ):
        raise ValueError("Error: memory name, content, scope and type must be strings.")
    scope = kwargs.get("scope") if kwargs else None
    type_ = kwargs.get("type") if kwargs else None
    literal_name = False
    if not args and kwargs:
        literal_name = True
        name = kwargs.get("name", "").strip()
        if name:
            args = [name]
        code = code or kwargs.get("content", "")
    if xml and args and len(args) == 1:
        tokens = args[0].split()
        if any(_is_memory_flag(tok.strip("\"'")) for tok in tokens):
            try:
                literal_name = args[0].lstrip().startswith(("'", '"'))
                args = shlex.split(args[0])
            except ValueError as e:
                raise ValueError(f"Error parsing memory arguments: {e}") from e
    if not args:
        raise ValueError(
            "Error: memory tool requires a name argument, e.g. `memory my-memory-name`"
        )
    name, scope, type_ = _parse_memory_flags(
        args, scope=scope, type=type_, literal_name=literal_name
    )
    if type_ is not None and type_ not in TYPE_ORDER:
        raise ValueError(
            "Error: unknown memory type "
            f"{type_!r}. Expected one of: {', '.join(TYPE_ORDER)}."
        )
    content = (code or "").strip()
    if not content:
        raise ValueError(
            "Error: memory content is empty. Provide the memory text in the code block body."
        )
    return name, content, scope, type_, args


def _scopes_holding(name: str, workspace: Path) -> list[str]:
    """Scopes that already have a memory called ``name``, nearest first."""
    scopes = []
    for root in MemoryStore.from_workspace(workspace).roots:
        try:
            if MemoryStore([root]).destination(name, root.scope).is_file():
                scopes.append(root.scope)
        except (OSError, ValueError):
            continue
    return scopes


def execute_memory(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None = None,
) -> Generator[Message, None, None]:
    """Save a memory after confirming its exact scope, path and content."""
    current_call = get_current_tool_use()
    try:
        name, code, scope, type_, args = _parse_memory_call(
            code, args, kwargs, bool(current_call and current_call._format == "xml")
        )
    except ValueError as e:
        yield Message("system", str(e))
        return

    # On the server get_workspace() is where the server was started.
    workspace = get_session_workspace() or get_workspace()
    try:
        # Resolve once: environment/workspace changes during confirmation must not
        # redirect the approved write to another root.
        if current_call and current_call._memory_root is not None:
            root = MemoryRoot(*current_call._memory_root)
        else:
            selected = MemoryStore.from_workspace(workspace).root(scope)
            root = MemoryRoot(selected.scope, selected.path.resolve())
    except (KeyError, OSError, RuntimeError, ValueError) as e:
        error = f"Error selecting memory scope: {e}"
        scopes = (
            {r.scope for r in MemoryStore.from_workspace(workspace).roots}
            if isinstance(e, MemoryLookupError) and is_chat_folder(workspace)
            else set()
        )
        # GPTME_MEMORY_DIRS offers no user scope, autoMemoryDirectory keeps cc
        if "user" in scopes and "cc" not in scopes:
            error += (
                ". This chat has no project folder: its workspace is a folder of its "
                "own that no new chat reads, so a file there is not remembered "
                "either. Save with scope user and name the project in the text."
            )
        elif scope and isinstance(e, MemoryLookupError):
            holding = _scopes_holding(name, workspace)
            if holding:
                error += (
                    f". '{name}' is saved in scope {' and '.join(holding)}: "
                    "to correct it, save it again with that scope."
                )
        yield Message("system", _printable(error))
        return
    try:
        # The file a legacy name already lives in, not the one it would get now.
        target_path = MemoryStore([root]).destination(name, root.scope)
    except (OSError, ValueError) as e:
        yield Message("system", _printable(f"Error saving memory '{name}': {e}"))
        return

    def _get_path(
        _code: str | None,
        _args: list[str] | None,
        _kwargs: dict[str, str] | None,
    ) -> Path:
        return target_path

    def _do_save(
        save_content: str, path: Path | None
    ) -> Generator[Message, None, None]:
        try:
            replaced = target_path.is_file()
            file_path = _save_to_root(name, save_content, root, type=type_)
            yield Message(
                "system",
                _printable(
                    f"Memory '{name}' saved (scope: {root.scope}) to `{file_path}`"
                    + (" (overwritten)." if replaced else ".")
                ),
            )
        except (OSError, ValueError, MemoryParseError) as e:
            yield Message("system", _printable(f"Error saving memory '{name}': {e}"))

    yield from execute_with_confirmation(
        code,
        args,
        kwargs,
        execute_fn=_do_save,
        get_path_fn=_get_path,
        # The question belongs to the confirmation; the result names the path again.
        preview_header=_save_prompt(name, root.scope, target_path),
        preview_lang="markdown",
    )


tool = ToolSpec(
    name="memory",
    desc="Save a persistent memory with explicit workspace, agent or user-wide scope.",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_memory,
    block_types=["memory"],
    parameters=[
        Parameter(
            name="name",
            type="string",
            description="Slug-friendly name for the memory (e.g. 'prefer-short-answers').",
            required=True,
        ),
        Parameter(
            name="content",
            type="string",
            description="The memory body text. First line is the one-line summary; rest is the detail.",
            required=True,
        ),
        Parameter(
            name="scope",
            type="string",
            description="Write scope: user for cross-project feedback; project/cc for workspace facts. Omit for the layered store default (not user-wide).",
            enum=list(SCOPES),
        ),
        Parameter(
            name="type",
            type="string",
            description="Entry type: user, feedback, project, reference, or general. Omit to keep an existing type or default to general.",
            enum=list(TYPE_ORDER),
        ),
    ],
)
