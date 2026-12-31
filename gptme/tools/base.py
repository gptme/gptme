from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import json
import logging
import re
import shlex
import traceback
import types
import xml.etree.ElementTree as _ElementTree
from collections.abc import Callable, Collection, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import indent
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    TypeAlias,
    Union,
    cast,
    get_args,
    get_origin,
)
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr

import json_repair

try:
    from lxml import etree as _lxml_etree

    _LXML_AVAILABLE = True
except ImportError:
    _LXML_AVAILABLE = False

_XML_PARSE_ERRORS: tuple[type[Exception], ...] = (_ElementTree.ParseError,)
if _LXML_AVAILABLE:
    _XML_PARSE_ERRORS = (_lxml_etree.XMLSyntaxError, _ElementTree.ParseError)

from ..codeblock import Codeblock
from ..message import Message
from ..util import clean_example, transform_examples_to_chat_directives
from ..util.install import missing_module_help
from ..util.workspace import (
    current_workspace as current_workspace,
)
from ..util.workspace import (
    resolve_in_workspace as resolve_in_workspace,
)
from ._required_args import missing_required, missing_required_error
from ._results import describe_error, no_result_message, tool_result_message
from ._xml_calls import iter_xml_blocks, trim_content

if TYPE_CHECKING:
    from ..hooks import HookFunc
    from ..logmanager import Log
    from ..mcp.imports import LoadDefinition
    from ..mcp.registry import RegistryResolution

logger = logging.getLogger(__name__)
_DICT_CHANGED_DURING_ITERATION = "dictionary changed size during iteration"

InitFunc: TypeAlias = Callable[[], "ToolSpec"]

ToolFormat: TypeAlias = Literal["markdown", "xml", "tool"]

# tooluse format
# Process-wide default tool format, set once by the first init() call.
# Threads that start with an empty context (e.g. server request threads) fall
# back to it.
tool_format: ToolFormat = "markdown"

# Context-local tool format. Nested chat() sessions (thread-mode subagents)
# call init()/set_tool_format() with their own format; keeping it in a
# ContextVar prevents that from switching the parent session's parser, which
# would make the parent's later tool calls silently unparseable.
_tool_format_var: ContextVar[ToolFormat | None] = ContextVar(
    "tool_format", default=None
)

# Canonical MCP names can contain spaces, slashes, colons, and parentheses.
# Bound the name to one line; the call-id suffix delimits it from the JSON.
toolcall_re = re.compile(
    r"^@([^\r\n]+?)\(([\w\-:\.]+)\):\s*({.*)", re.MULTILINE | re.DOTALL
)


# Outside a string only escapes, quotes and braces change the scan state.
_json_scan_re = re.compile(r'\\.|["{}]', re.DOTALL)
# The rest of a string after its opening quote, escapes included, through the
# closing quote. Consuming it in one match keeps long string values at C speed.
_json_string_re = re.compile(r'[^"\\]*(?:\\.[^"\\]*)*"', re.DOTALL)


def find_json_end(s: str, start: int) -> int | None:
    """Find the end of a JSON object by counting braces"""
    depth = 0
    pos = start

    while m := _json_scan_re.search(s, pos):
        c = m.group()
        pos = m.end()
        if c == '"':
            if not (m := _json_string_re.match(s, pos)):
                return None  # still inside a string (or a dangling backslash)
            pos = m.end()
        elif len(c) == 2:
            continue
        elif c == "{":
            depth += 1
        else:
            if not depth:
                return None
            depth -= 1
            if not depth:
                return pos
    return None


def _codeblock_char_ranges(content: str) -> list[tuple[int, int]]:
    """Get character ranges of markdown fenced code blocks.

    Returns a list of (start, end) character positions for each fenced code block,
    used to skip tool call matches that appear inside code blocks.
    """
    ranges = []
    fence_re = re.compile(r"^(`{3,})", re.MULTILINE)
    fences = list(fence_re.finditer(content))

    i = 0
    while i < len(fences):
        open_match = fences[i]
        open_len = len(open_match.group(1))

        # Find matching closing fence (same length, bare line)
        for j in range(i + 1, len(fences)):
            close_match = fences[j]
            close_len = len(close_match.group(1))
            # Closing fence: same backtick count, nothing else on the line
            line_end_pos = content.find("\n", close_match.end())
            if line_end_pos == -1:
                line_end_pos = len(content)
            after_backticks = content[close_match.end() : line_end_pos].strip()
            if close_len == open_len and after_backticks == "":
                ranges.append((open_match.start(), line_end_pos))
                i = j + 1
                break
        else:
            # No matching close found
            i += 1

    return ranges


def extract_json(content: str, match: re.Match) -> str | None:
    """Extract complete JSON object starting from a regex match"""
    json_start = match.start(3)  # start of the JSON content
    json_end = find_json_end(content, json_start)
    if json_end is None:
        return None
    return content[json_start:json_end]


ConfirmFunc = Callable[[str], bool]

# Context var to track the current ToolUse being executed
# This allows get_confirmation() to work without explicit tool_use parameter
_current_tool_use: ContextVar[ToolUse | None] = ContextVar(
    "current_tool_use", default=None
)


def get_current_tool_use() -> ToolUse | None:
    """Get the currently executing ToolUse from context."""
    return _current_tool_use.get()


@contextmanager
def using_current_tool_use(tool_use: ToolUse) -> Generator[ToolUse, None, None]:
    """Bind *tool_use* as the currently executing ToolUse for this context.

    Direct executors (the MCP server, tests) that call ``tool.execute()``
    instead of ``ToolUse.execute()`` must wrap the call so
    ``get_confirmation()`` dispatches TOOL_CONFIRM instead of auto-confirming
    when no ToolUse is in context.
    """
    token = _current_tool_use.set(tool_use)
    try:
        yield tool_use
    finally:
        _current_tool_use.reset(token)


def set_tool_format(new_format: ToolFormat, *, process_default: bool = False) -> None:
    """Set the tool format for the current context.

    With ``process_default=True`` the format also becomes the fallback for
    contexts that never set one (only the first ``init()`` should do this).
    """
    global tool_format
    _tool_format_var.set(new_format)
    if process_default:
        tool_format = new_format


def get_tool_format() -> ToolFormat:
    fmt = _tool_format_var.get()
    return tool_format if fmt is None else fmt


class ExecuteFuncGen(Protocol):
    def __call__(
        self,
        code: str | None,
        args: list[str] | None,
        kwargs: dict[str, str] | None,
    ) -> Generator[Message, None, None]: ...


class ExecuteFuncMsg(Protocol):
    def __call__(
        self,
        code: str | None,
        args: list[str] | None,
        kwargs: dict[str, str] | None,
    ) -> Message: ...


ExecuteFunc: TypeAlias = ExecuteFuncGen | ExecuteFuncMsg


@dataclass(frozen=True)
class Parameter:
    """A wrapper for function parameters to convert them to JSON schema."""

    name: str
    type: str | None  # None preserves an omitted JSON Schema type.
    description: str | None = None
    enum: list[Any] | None = None
    required: bool = False


@dataclass(frozen=True)
class ToolFunction:
    """A structured callable exposed as a tool function, independent of execution runtime.

    Replaces bare ``Callable`` entries in ``ToolSpec.functions`` with explicit
    metadata so prompt rendering, IPython registration, and future runtimes all
    consume the same description instead of introspecting raw Python objects.

    Args:
        name: Function name used in prompts and lookups.
        fn: The actual callable to invoke.
        description: Human-readable description shown in the tool prompt.
        group: Logical grouping (e.g. "discord", "github") for allowlist patterns.
        parameters: Explicit parameter schema; if empty, derived from fn's annotations.
        hints: Capability tags (e.g. ``{"read-only"}``, ``{"destructive"}``).
    """

    name: str
    fn: Callable
    description: str = ""
    group: str | None = None
    parameters: list[Parameter] = field(default_factory=list)
    hints: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_callable(cls, fn: Any, group: str | None = None) -> ToolFunction:
        """Construct a ToolFunction from a plain callable, inferring metadata.

        Populates name, description (first docstring paragraph), and parameters
        (from type annotations + inspect.signature). No IPython import required.
        """
        sig = inspect.signature(fn)
        doc = inspect.getdoc(fn) or ""
        description = doc.split("\n\n")[0] if doc else ""

        _SKIP_KINDS = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        params: list[Parameter] = []
        for param_name, param in sig.parameters.items():
            if param.kind in _SKIP_KINDS:
                continue
            annotation = param.annotation
            type_str = (
                "any"
                if annotation is inspect.Parameter.empty
                else derive_type(annotation)
            )
            required = param.default is inspect.Parameter.empty
            params.append(Parameter(name=param_name, type=type_str, required=required))

        return cls(
            name=fn.__name__,
            fn=fn,
            description=description,
            group=group,
            parameters=params,
        )


def _is_dict_changed_during_iteration(exc: RuntimeError) -> bool:
    return _DICT_CHANGED_DURING_ITERATION in str(exc)


def _module_member_names(module: types.ModuleType) -> tuple[str, ...]:
    """Return a stable snapshot of module member names.

    Some module-level ``__dir__`` implementations mutate module globals while
    Python is building the member list. Retrying once and then falling back to a
    copied module dict keeps tool discovery deterministic under concurrent or
    dynamic imports.
    """
    for _ in range(2):
        try:
            return tuple(dir(module))
        except RuntimeError as exc:
            if not _is_dict_changed_during_iteration(exc):
                raise

    return tuple(module.__dict__.copy())


def _iter_tool_specs(module: types.ModuleType) -> Generator[ToolSpec, None, None]:
    """Yield ToolSpec instances from a module using a stable member snapshot."""
    for name in _module_member_names(module):
        try:
            obj = getattr(module, name)
        except AttributeError:
            continue
        except RuntimeError as exc:
            if _is_dict_changed_during_iteration(exc):
                continue
            raise
        if isinstance(obj, ToolSpec):
            yield obj


def derive_type(t) -> str:
    """Convert a type annotation to a human-readable string for tool signatures.

    Python's stdlib has no clean public API for this — ``str(t)`` includes
    the ``typing.`` prefix and ``__repr__`` is inconsistent across versions.
    This produces the concise form used in JSON schemas and LLM-readable
    function descriptions (``Literal["foo"]``, ``Union[int, str]``, etc.).
    """
    # Handle None value (e.g., return type of Callable[[...], None])
    if t is None:
        return "None"

    # Handle string annotations (forward references)
    if isinstance(t, str):
        return t

    # Handle list instances (e.g., from Callable[[arg1, arg2], ret])
    if isinstance(t, list):
        inner = ", ".join(derive_type(item) for item in t)
        return f"[{inner}]"

    origin = get_origin(t)

    # Handle Literal types
    if origin is Literal:
        v = ", ".join(f'"{a}"' for a in get_args(t))
        return f"Literal[{v}]"

    # Handle Union types (both typing.Union and types.UnionType)
    if origin is Union or origin is types.UnionType:
        v = ", ".join(derive_type(a) for a in get_args(t))
        return f"Union[{v}]"

    # Handle other generic types (list[int], dict[str, int], etc.)
    if origin is not None:
        args = get_args(t)
        if args:
            type_args = ", ".join(derive_type(arg) for arg in args)
            return f"{origin.__name__}[{type_args}]"

    # Special case for NoneType
    if t is type(None):
        return "None"

    # Fallback to type name
    return t.__name__


def callable_signature(func: Callable) -> str:
    # returns a signature f(arg1: type1, arg2: type2, ...) -> return_type
    args = ", ".join(
        f"{k}: {derive_type(v)}"
        for k, v in func.__annotations__.items()
        if k != "return"
    )
    ret_type = func.__annotations__.get("return")
    ret = f" -> {derive_type(ret_type)}" if ret_type else ""
    return f"{func.__name__}({args}){ret}"


ToolFunctionInput: TypeAlias = ToolFunction | Callable[..., Any]


_TOOL_COND_RE = re.compile(
    r"\{%\s*(?P<kw>if|elif)\s+tools?\s*:\s*(?P<names>[^%]*?)\s*%\}"
    r"|\{%\s*(?P<kw2>else|endif)\s*%\}"
)
_TOOL_COND_START_RE = re.compile(r"\{%\s*if\s+tools?\s*:")


def render_tool_conditionals(text: str, loaded: Collection[str] | None) -> str:
    """Resolve ``{% if tools: a, b %}...{% elif tools: c %}...{% else %}...{% endif %}``.

    Tool docs often describe how tools interact ("fetch with `read`", "use
    after `read`"). Such text is only true when the other tool is loaded, so
    it is wrapped in a conditional and rendered against the loaded toolset at
    prompt time. ``loaded=None`` means "assume every tool is loaded", which is
    what documentation rendering wants.

    A branch is taken when *all* listed tools are loaded. Blocks do not nest.
    A marker that occupies a whole line takes that line with it, so lists and
    paragraphs stay tidy; inline markers only remove themselves.
    """
    # Other templating languages use the same ``{% ... %}`` delimiters. Only
    # interpret the text when it opts into this syntax with an ``if tools:``.
    if not _TOOL_COND_START_RE.search(text):
        return text
    loaded_set = None if loaded is None else {name.lower() for name in loaded}

    def _taken(names: str) -> bool:
        wanted = [n.strip().lower() for n in names.split(",") if n.strip()]
        if not wanted:
            raise ValueError("{% if tools %} requires at least one tool name")
        if loaded_set is None:
            return True
        return all(n in loaded_set for n in wanted)

    out: list[str] = []
    pos = 0
    # state: None outside a block; inside: (branch_taken_already, emitting)
    state: tuple[bool, bool] | None = None
    for m in _TOOL_COND_RE.finditer(text):
        start, end = m.span()
        # whole-line marker: swallow the surrounding newline as well
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        line_end = len(text) if line_end == -1 else line_end
        whole_line = (
            text[line_start:start].strip() == "" and text[end:line_end].strip() == ""
        )
        chunk = text[pos:start]
        if state is None or state[1]:
            out.append(chunk)
        if whole_line:
            # Drop leading indentation already included in this chunk, then
            # swallow the marker line and its trailing newline.
            if state is None or state[1]:
                out[-1] = chunk[: line_start - pos]
            end = line_end + 1 if line_end < len(text) else line_end
        kw = m.group("kw") or m.group("kw2")
        if kw == "if":
            if state is not None:
                raise ValueError("nested {% if tools %} blocks are not supported")
            taken = _taken(m.group("names"))
            state = (taken, taken)
        elif kw == "elif":
            if state is None:
                raise ValueError("{% elif %} without {% if tools %}")
            taken = (not state[0]) and _taken(m.group("names"))
            state = (state[0] or taken, taken)
        elif kw == "else":
            if state is None:
                raise ValueError("{% else %} without {% if tools %}")
            state = (True, not state[0])
        else:  # endif
            if state is None:
                raise ValueError("{% endif %} without {% if tools %}")
            state = None
        pos = end
    if state is not None:
        raise ValueError("unterminated {% if tools %} block")
    trailing = text[pos:]
    out.append(trailing)
    return "".join(out)


def _loaded_tool_names() -> set[str] | None:
    """Names of the currently loaded tools, or None before init_tools ran."""
    # noreorder
    from . import get_tools, tools_initialized  # fmt: skip

    try:
        if not tools_initialized():
            return None
        return {tool.name for tool in get_tools()}
    except Exception:  # pragma: no cover - defensive; never break prompt rendering
        return None


# Provider-independent ceiling on tool descriptions. Tool descriptions (notably
# MCP server descriptions) are untrusted text that reaches the system prompt, so
# a buggy or hostile server must not be able to put unbounded text into every
# request. The ceiling is generous on purpose: complex tools legitimately need a
# few thousand characters, and clipping them mid-sentence drops the guidance
# that tells the model when to use them. Matches Claude Code's ceiling for MCP
# tools loaded on demand (its default for always-loaded ones is 4096). Providers
# accept more: OpenAI took a 3000-char description on both APIs (#1697's 1024
# was gptme's own warning, not an API limit).
MAX_TOOL_DESCRIPTION_LENGTH = 16384
# Above this a description is kept whole but noted once at info level, so
# context-hungry tools are visible without nagging on every startup.
LONG_TOOL_DESCRIPTION_NOTICE = 4096

_noted_long_descriptions: set[str] = set()


def _note_long_description(tool_name: str, length: int) -> None:
    if tool_name in _noted_long_descriptions:
        return
    _noted_long_descriptions.add(tool_name)
    logger.info(
        "Description for tool `%s` is long (%d chars); sending it whole.",
        tool_name,
        length,
    )


# A single MCP server can expose many tools, so cap the combined text from its
# descriptions as well as each description individually.
MAX_MCP_SERVER_DESCRIPTION_LENGTH = MAX_TOOL_DESCRIPTION_LENGTH * 16


def truncate_tool_description(
    description: str,
    tool_name: str = "",
    *,
    limit: int = MAX_TOOL_DESCRIPTION_LENGTH,
) -> str:
    """Cap a tool description at ``limit`` characters, logging when it clips."""
    if len(description) <= limit:
        if len(description) > LONG_TOOL_DESCRIPTION_NOTICE:
            _note_long_description(tool_name, len(description))
        return description
    logger.warning(
        "Description for tool `%s` is too long (%d > %d chars). Truncating...",
        tool_name,
        len(description),
        limit,
    )
    return description[:limit]


def truncate_tool_description_xml(
    description: str,
    tool_name: str = "",
    *,
    limit: int = MAX_TOOL_DESCRIPTION_LENGTH,
) -> str:
    """XML-escape a tool description, capped so the *rendered* form fits ``limit``.

    ``truncate_tool_description`` bounds the raw text, but XML escaping can
    expand it (``&`` becomes ``&amp;``), so the rendered form could overshoot
    the cap by up to 5x. Cap the escaped text instead, backing off a trailing
    partial entity (``&am``) so the result stays valid XML.
    """
    escaped = xml_escape(description)
    if len(escaped) <= limit:
        if len(escaped) > LONG_TOOL_DESCRIPTION_NOTICE:
            _note_long_description(tool_name, len(escaped))
        return escaped
    logger.warning(
        "Description for tool `%s` is too long when XML-escaped (%d > %d chars). Truncating...",
        tool_name,
        len(escaped),
        limit,
    )
    truncated = escaped[:limit]
    # xml_escape emits an entity for every '&', so an '&' after the last ';'
    # starts a partial entity — cut it so the output remains well-formed XML.
    amp = truncated.rfind("&")
    if amp > truncated.rfind(";"):
        truncated = truncated[:amp]
    return truncated


# Parameter metadata has the same untrusted origin as tool descriptions: MCP
# servers supply it in ``inputSchema``. Bound each description and enum so a
# single parameter cannot flood every native tool definition.
MAX_PARAMETER_DESCRIPTION_LENGTH = 1024
MAX_PARAMETER_ENUM_VALUES = 100
MAX_PARAMETER_ENUM_LENGTH = 4096
MAX_PARAMETER_ENUM_VALUE_LENGTH = 256


def truncate_parameter_description(
    description: str | None,
    parameter_name: str = "",
    *,
    limit: int = MAX_PARAMETER_DESCRIPTION_LENGTH,
) -> str | None:
    """Cap a parameter description at ``limit`` characters."""
    if description is None or len(description) <= limit:
        return description
    logger.warning(
        "Description for parameter `%s` is too long (%d > %d chars). Truncating...",
        parameter_name,
        len(description),
        limit,
    )
    return description[:limit]


def bounded_parameter_enum(
    values: list[Any] | None,
    parameter_name: str = "",
    *,
    max_values: int = MAX_PARAMETER_ENUM_VALUES,
    max_length: int = MAX_PARAMETER_ENUM_LENGTH,
    max_value_length: int = MAX_PARAMETER_ENUM_VALUE_LENGTH,
) -> list[Any] | None:
    """Return the complete enum if it fits; otherwise omit the constraint.

    A partial enum can rule out valid server choices, and shortening a value
    can advertise a choice the server never declared.
    """
    if not values:
        return None

    if len(values) <= max_values:
        used = 2  # JSON brackets
        for i, value in enumerate(values):
            if isinstance(value, str) and len(value) > max_value_length:
                break
            try:
                used += len(json.dumps(value, allow_nan=False)) + (2 if i else 0)
            except (TypeError, ValueError, RecursionError):
                break
            if used > max_length:
                break
        else:
            return values

    logger.warning(
        "Enum for parameter `%s` exceeds metadata limits; omitting it.",
        parameter_name,
    )
    return None


# init=False is intentional: ToolSpec needs a wide constructor input type while
# storing normalized fields. Dataclasses will not call __post_init__ here.
@dataclass(frozen=True, eq=False, init=False)
class ToolSpec:
    """
    Tool specification. Defines a tool that can be used by the agent.

    Args:
        name: The name of the tool.
        desc: A description of the tool.
        instructions: Instructions for the agent on how to use the tool. This will be included in the prompt.
        instructions_format: Per tool format instructions when needed.
        examples: Example usage of the tool.
        functions: Functions registered in the IPython REPL.
        init: An optional function that is called when the tool is first loaded.
        execute: An optional function that is called when the tool executes a block.
            It returns or yields its result, as text or as a Message.
        block_types: A list of block types that the tool will execute.
        available: Whether the tool is available for use.
        available_hint: Optional guidance shown when the tool is explicitly
            requested but currently unavailable (e.g. "start the TTS server").
        parameters: Descriptor of parameters use by this tool.
        load_priority: Influence the loading order of this tool. The higher the later.
        disabled_by_default: Whether this tool should be disabled by default.
        requires_tools: Names of companion tools that are loaded together with
            this one (a tool whose docs or workflow depend on another tool).
        hooks: Hooks to register when this tool is loaded.
        commands: User slash-commands (/example) to register when this tool is loaded.
        text_only: Leave the tool out of the native tool schema sent to the
            provider. It stays callable as a text block (see ``get_native_tools``).
    """

    name: str
    desc: str
    instructions: str = ""
    instructions_format: dict[str, str] = field(default_factory=dict)
    examples: str | Callable[[str], str] = ""
    # Stored as ToolFunction, but bare callables are also accepted at runtime and
    # normalized in __init__ — the documented plugin API (docs/plugins.rst)
    # passes plain functions here.
    functions: list[ToolFunction] | None = None
    init: InitFunc | None = None
    execute: ExecuteFunc | None = None
    block_types: list[str] = field(default_factory=list)
    available: bool | Callable[[], bool] = True
    available_hint: str | None = None
    parameters: list[Parameter] = field(default_factory=list)
    load_priority: int = 0
    disabled_by_default: bool = False
    # Companion tools this tool needs to be useful (e.g. hashline_edit needs
    # read for its snapshot tags). Loaded alongside this tool even when
    # disabled_by_default; see get_toolchain.
    requires_tools: list[str] = field(default_factory=list)
    is_mcp: bool = False
    hints: frozenset[str] = field(default_factory=frozenset)
    read_only: bool = False
    hooks: dict[str, tuple[str, HookFunc, int]] = field(default_factory=dict)
    commands: dict[str, Callable] = field(default_factory=dict)
    text_only: bool = False

    def __init__(
        self,
        name: str,
        desc: str,
        instructions: str = "",
        instructions_format: dict[str, str] | None = None,
        examples: str | Callable[[str], str] = "",
        functions: Sequence[ToolFunctionInput] | None = None,
        init: InitFunc | None = None,
        execute: ExecuteFunc | None = None,
        block_types: list[str] | None = None,
        available: bool | Callable[[], bool] = True,
        available_hint: str | None = None,
        parameters: list[Parameter] | None = None,
        load_priority: int = 0,
        disabled_by_default: bool = False,
        requires_tools: list[str] | None = None,
        is_mcp: bool = False,
        hints: frozenset[str] | None = None,
        read_only: bool = False,
        hooks: dict[str, tuple[str, HookFunc, int]] | None = None,
        commands: dict[str, Callable] | None = None,
        text_only: bool = False,
    ):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "desc", desc)
        object.__setattr__(self, "instructions", instructions)
        object.__setattr__(
            self,
            "instructions_format",
            instructions_format or {},
        )
        object.__setattr__(self, "examples", examples)
        object.__setattr__(self, "functions", self._normalize_functions(functions))
        object.__setattr__(self, "init", init)
        object.__setattr__(self, "execute", execute)
        object.__setattr__(self, "block_types", block_types or [])
        object.__setattr__(self, "available", available)
        object.__setattr__(self, "available_hint", available_hint)
        object.__setattr__(self, "parameters", parameters or [])
        object.__setattr__(self, "load_priority", load_priority)
        object.__setattr__(self, "disabled_by_default", disabled_by_default)
        object.__setattr__(self, "requires_tools", list(requires_tools or []))
        object.__setattr__(self, "is_mcp", is_mcp)
        object.__setattr__(self, "hints", hints or frozenset())
        object.__setattr__(self, "read_only", read_only)
        object.__setattr__(self, "hooks", hooks or {})
        object.__setattr__(self, "commands", commands or {})
        object.__setattr__(self, "text_only", text_only)

    @staticmethod
    def _normalize_functions(
        functions: Sequence[ToolFunctionInput] | None,
    ) -> list[ToolFunction] | None:
        # Normalize bare callables in `functions` to ToolFunction. The public
        # plugin API (docs/plugins.rst) lets tools pass plain functions, while
        # consumers (python.init, get_functions_description, as_function_subtoolspecs)
        # expect ToolFunction. Without this, any plugin using the documented API
        # crashes gptme at startup with "'function' object has no attribute 'fn'".
        if functions:
            return [
                fn if isinstance(fn, ToolFunction) else ToolFunction.from_callable(fn)
                for fn in functions
            ]
        return None

    def __repr__(self):
        return f"ToolSpec({self.name})"

    def register_hooks(self) -> None:
        """Register all hooks defined in this tool with the global hook registry."""
        # Avoid circular import
        from ..hooks import register_hook
        from ..hooks.registry import registration_hook_type

        for hook_name, (hook_type_str, func, priority) in self.hooks.items():
            try:
                hook_type = registration_hook_type(hook_type_str)
                full_hook_name = f"{self.name}.{hook_name}"
                register_hook(full_hook_name, hook_type, func, priority)
            except (ValueError, KeyError) as e:
                logger.warning(
                    f"Failed to register hook '{hook_name}' for tool '{self.name}': {e}"
                )

    def register_commands(self) -> None:
        """Register all commands defined in this tool with the global command registry."""
        # Avoid circular import
        from ..commands import register_command

        for cmd_name, handler in self.commands.items():
            try:
                register_command(cmd_name, handler, owner_tool=self.name)
            except Exception as e:
                logger.warning(
                    f"Failed to register command '{cmd_name}' for tool '{self.name}': {e}"
                )

    def get_doc(self, doc: str | None = None) -> str:
        """Returns an updated docstring with examples."""
        if not doc:
            doc = ""
        else:
            doc += "\n\n"
        if self.instructions:
            doc += f"""
.. rubric:: Instructions

.. code-block:: markdown

{indent(render_tool_conditionals(self.instructions, None), "    ")}\n\n"""
        if self.get_examples():
            examples_raw = self.get_examples()
            examples_rst = transform_examples_to_chat_directives(examples_raw)
            if ".. chat::" not in examples_rst:
                # examples not in conversation format; render as literal code block
                examples_rst = ".. code-block:: text\n\n" + indent(examples_raw, "   ")
            doc += f"""
.. rubric:: Examples

{examples_rst}\n\n
"""
        # doc += """.. rubric:: Members"""
        return doc.strip()

    def __eq__(self, other):
        if not isinstance(other, ToolSpec):
            return False
        return self.name == other.name

    def __lt__(self, other):
        if not isinstance(other, ToolSpec):
            return NotImplemented
        return (self.load_priority, self.name) < (other.load_priority, other.name)

    @property
    def is_available(self) -> bool:
        """Check if the tool is available for use."""
        if callable(self.available):
            return self.available()
        return self.available

    @property
    def is_runnable(self) -> bool:
        """Check if the tool can be executed."""
        return bool(self.execute)

    @property
    def is_native(self) -> bool:
        """Whether ``tool`` format offers this tool in the provider's schema."""
        return self.is_runnable and not self.text_only

    @property
    def is_function_only(self) -> bool:
        """Whether the tool is only usable through Python functions.

        Such tools (e.g. ``subagent``, ``browser``) have no ``execute`` handler
        of their own: their ``functions`` are registered in the IPython REPL, so
        the model can only call them through the ``ipython`` tool.
        """
        return bool(self.functions) and not self.execute

    def get_instructions(self, tool_format: ToolFormat):
        instructions = []
        loaded = _loaded_tool_names()

        if self.instructions:
            instructions.append(render_tool_conditionals(self.instructions, loaded))

        if tool_format in self.instructions_format:
            # A format-specific override replaces the auto-generated function listing
            # for that format. This is intentional: if a tool defines
            # instructions_format["tool"], it takes responsibility for providing a
            # concise summary (needed to stay within the provider-independent
            # tool description cap, #1697).
            # The same applies to any other format that has an override.
            instructions.append(
                render_tool_conditionals(self.instructions_format[tool_format], loaded)
            )
        elif self.functions:
            instructions.append(self.get_functions_description())

        return "\n\n".join(instructions)

    def get_tool_prompt(self, examples: bool, tool_format: ToolFormat):
        if tool_format == "xml":
            return self._get_tool_prompt_xml(examples, tool_format)
        instructions = self.get_instructions(tool_format)
        # Native providers carry this text in their schema description. Only
        # omit text actually present there: compact overrides and truncation can
        # leave base instructions (or a distinct short purpose) prompt-only.
        schema_description = ""
        if tool_format == "tool" and self.is_native:
            schema_description = truncate_tool_description(
                self.instructions_format.get("tool") or instructions or self.desc or "",
                self.name,
            )
        prompt = ""
        if self.desc:
            desc = truncate_tool_description(self.desc, self.name)
            if desc not in schema_description:
                prompt += f"\n\n**Description:** {desc}"
        if instructions and instructions not in schema_description:
            prompt += f"\n\n**Instructions:** {instructions}"
        if examples and (
            examples_content := self.get_examples(
                tool_format, quote=True, strip_system=True
            ).strip()
        ):
            prompt += f"\n\n### Examples\n\n{examples_content}"
        if prompt or tool_format != "tool" or not self.is_native:
            return f"\n\n## {self.name}{prompt}"
        return ""

    def _get_tool_prompt_xml(self, examples: bool, tool_format: ToolFormat):
        """Generate tool prompt with XML-sectioned structure."""
        parts = [f"\n<tool name={quoteattr(self.name)}>"]
        if self.desc:
            desc = truncate_tool_description_xml(self.desc, self.name)
            parts.append(f"<description>{desc}</description>")
        # Note: xml_escape is applied here, so any instructions_format["xml"] entry
        # should NOT embed raw XML markup — it would be double-escaped.
        # If a future tool needs unescaped XML in instructions, add a separate tag here.
        instructions = self.get_instructions(tool_format)
        if instructions:
            parts.append(f"<instructions>\n{xml_escape(instructions)}\n</instructions>")
        if examples and (
            examples_content := self.get_examples(
                tool_format, quote=True, strip_system=True
            ).strip()
        ):
            parts.append(f"<examples>\n{examples_content}\n</examples>")
        parts.append("</tool>")
        return "\n".join(parts)

    def get_examples(
        self,
        tool_format: ToolFormat = "markdown",
        quote=False,
        strip_system=False,
    ):
        if callable(self.examples):
            examples = self.examples(tool_format)
        else:
            examples = self.examples
        examples = render_tool_conditionals(examples, _loaded_tool_names())
        # make sure headers have exactly two newlines after them
        examples = re.sub(r"\n*(\n#+.*?)\n+", r"\n\1\n\n", examples)
        return clean_example(examples, quote=quote, strip_system=strip_system)

    def get_functions_description(self) -> str:
        # return a prompt with a brief description of the available functions
        if self.functions:
            description = "The following Python functions are available:\n\n```txt\n"
            lines = []
            for tf in self.functions:
                sig = callable_signature(tf.fn)
                doc = tf.description or "No description"
                lines.append(f"{sig}: {doc}")
            return description + "\n".join(lines) + "\n```"
        return "None"

    def as_function_subtoolspecs(self) -> list[ToolSpec]:
        """Expand each ToolFunction into its own independently invocable ToolSpec.

        Returns one ToolSpec per ToolFunction, each with a direct ``execute``
        handler that calls ``fn(**kwargs)`` without requiring IPython.
        Sub-spec names follow the ``<parent>.<function_name>`` pattern, which
        mirrors the MCP tool naming convention (e.g. ``discord.send_message``).

        This allows agents to invoke helper functions even when the IPython
        tool is not loaded.

        Example::

            for sub in browser_tool.as_function_subtoolspecs():
                if sub.name == "browser.view_image":
                    list(sub.execute(None, None, {"path": "screenshot.png"}))
        """
        if not self.functions:
            return []
        specs = []
        for tf in self.functions:
            sub = ToolSpec.from_function(tf.fn)
            specs.append(
                dataclasses.replace(
                    sub,
                    name=f"{self.name}.{tf.name}",
                    hints=tf.hints,
                    desc=tf.description or sub.desc,
                    parameters=list(tf.parameters) if tf.parameters else sub.parameters,
                    available=self.available,
                )
            )
        return specs

    @classmethod
    def from_function(cls, fn: Callable) -> ToolSpec:
        """Create a ToolSpec from a plain Python function.

        Auto-generates name, description, and parameters from the function
        signature and docstring. The returned ToolSpec has an execute handler
        that calls ``fn(**kwargs)`` directly — no IPython required.

        Note: All values received via the ``kwargs`` channel are strings
        (``dict[str, str]``). Functions whose parameters require non-string
        types (``int``, ``float``, ``bool``, etc.) must perform their own
        coercion inside the function body.
        """
        tf = ToolFunction.from_callable(fn)
        captured_params = tf.parameters
        sig = inspect.signature(fn)
        pos_only_names = [
            name
            for name, p in sig.parameters.items()
            if p.kind == inspect.Parameter.POSITIONAL_ONLY
        ]

        def execute(
            code: str | None,
            args: list[str] | None,
            kwargs: dict[str, str] | None,
        ) -> Generator[Message, None, None]:
            call_kwargs: dict[str, Any] = {}
            if kwargs:
                call_kwargs = dict(kwargs)
            elif args:
                for i, param in enumerate(captured_params):
                    if i < len(args):
                        call_kwargs[param.name] = args[i]
            if pos_only_names:
                pos_vals = [
                    call_kwargs.pop(name)
                    for name in pos_only_names
                    if name in call_kwargs
                ]
                result = fn(*pos_vals, **call_kwargs)
            else:
                result = fn(**call_kwargs)
            if result is not None:
                yield Message("system", str(result))

        return cls(
            name=tf.name,
            desc=tf.description,
            parameters=list(captured_params),
            execute=execute,
        )


@dataclass(frozen=True)
class ToolUse:
    tool: str
    args: list[str] | None
    content: str | None
    kwargs: dict[str, str] | None = None
    call_id: str | None = None
    start: int | None = None
    _format: ToolFormat | None = "markdown"
    _occurrence: int | None = None
    # Parser provenance, not command equality: identical independent calls
    # must not be mistaken for a pending call in a persisted message.
    _source_content: str | None = field(default=None, compare=False, repr=False)
    # Confirmation-only metadata, separate from editable execution content.
    confirmation_header: str | None = field(default=None, compare=False)
    confirmation_question: str | None = field(default=None, compare=False)
    confirmation_default: bool = field(default=True, compare=False)
    # Set only where a person approved this exact call before it started (typed
    # it as a command, or confirmed it in a server client). Never parsed from
    # model output.
    _human_approved: bool = field(default=False, compare=False, repr=False)
    # Runtime-only destination selected before a server approval, never serialized
    # into model arguments or persisted assistant messages.
    _memory_root: tuple[str, Path] | None = field(
        default=None, compare=False, repr=False
    )
    # Runtime-only registry entry shown with a server approval of an MCP load;
    # the load uses it instead of asking the registry again.
    _mcp_registry: RegistryResolution | None = field(
        default=None, compare=False, repr=False
    )
    # Runtime-only: the config definition shown with that approval. The load is
    # refused if it is no longer the same.
    _mcp_definition: LoadDefinition | None = field(
        default=None, compare=False, repr=False
    )
    # Runtime-only: the load override shown with that approval. The load is
    # refused unless it runs with the same one.
    _mcp_override: str | None = field(default=None, compare=False, repr=False)

    def execute(
        self,
        log: Log | None = None,
        workspace: Path | None = None,
        on_result_message: Callable[[Message], None] | None = None,
        call_index: int | None = None,
    ) -> Generator[Message, None, None]:
        """Executes a tool-use tag and returns the output.

        ``call_index`` (this call's position among the tool calls of its
        assistant message) is recorded on the tool's own output as
        ``metadata["tool_call"]``, not on hook messages, so UIs can show
        results under their call (see execute_msg).
        """
        # noreorder
        from ..hooks import HookType, trigger_hook  # fmt: skip
        from ..telemetry import record_tool_call, trace_function  # fmt: skip
        from . import get_tool  # fmt: skip

        # A call built or parsed before its tool was loaded can still say ``py``.
        # Hooks and the approval must see the tool that runs.
        if (spec := get_tool(self.tool)) and spec.name != self.tool:
            yield from dataclasses.replace(self, tool=spec.name).execute(
                log, workspace, on_result_message, call_index
            )
            return

        def own(msg: Message) -> Message:
            """Mark a message as this call's output (not a hook's)."""
            if call_index is None:
                return msg
            return msg.replace(
                metadata={**(msg.metadata or {}), "tool_call": call_index}
            )

        @trace_function(name=f"tool.{self.tool}", attributes={"tool_name": self.tool})
        def _execute_tool():
            tool = get_tool(self.tool)
            if tool and tool.execute:
                import time

                # Pre-hooks and result callbacks can fail before the tool starts.
                start_time = time.time()
                result_msgs: list[Message] = []
                execution_completed = False
                try:
                    from ..hooks._policy_block import TOOL_DENIAL_PREFIX  # fmt: skip
                    from ..hooks.types import ToolExecutePreData  # fmt: skip

                    # Trigger pre-execution hooks (tool.execute.pre)
                    pre_data = ToolExecutePreData(
                        log=log,
                        workspace=workspace,
                        tool_use=self,
                    )
                    if pre_hook_msgs := trigger_hook(
                        HookType.TOOL_EXECUTE_PRE,
                        pre_data,
                    ):
                        yield from pre_hook_msgs

                    # A pre-hook that denied the call stops it here, before any
                    # tool-specific confirmation or execution. Denials are
                    # reported to the model as the call's result.
                    if pre_data.denied:
                        denial = own(
                            Message(
                                "system",
                                TOOL_DENIAL_PREFIX + "; ".join(pre_data.denials),
                                call_id=self.call_id,
                                metadata={"tool": self.tool, "tool_status": "denied"},
                            )
                        )
                        if on_result_message:
                            on_result_message(denial)
                        yield denial
                        return

                    missing = (
                        missing_required(tool.parameters, self.kwargs)
                        if self.kwargs is not None and self.content is None
                        else []
                    )
                    if missing:
                        error = own(
                            Message(
                                "system",
                                missing_required_error(
                                    self.tool, missing, self.kwargs or {}
                                ),
                                call_id=self.call_id,
                                metadata={"tool": self.tool, "tool_status": "failed"},
                            )
                        )
                        if on_result_message:
                            on_result_message(error)
                        record_tool_call(
                            self.tool,
                            duration=0.0,
                            success=False,
                            error_type="MissingArgument",
                            error_message=f"missing {', '.join(p.name for p in missing)}",
                            tool_format=self._format,
                        )
                        yield error
                        return

                    # IPython resolves the owning tool of registered helpers
                    # when it parses the cell for confirmation.
                    if tool.name != "ipython":
                        from ..util.sound import play_tool_start

                        play_tool_start(tool.name)

                    # Measure tool execution time
                    start_time = time.time()

                    # Set context var so tools can access current ToolUse
                    # via get_current_tool_use() or implicitly in get_confirmation()
                    token = _current_tool_use.set(self)
                    try:
                        with LogManager.preserve_current():
                            ex = tool.execute(self.content, self.args, self.kwargs)
                            tool_owner = LogManager.get_current_log()
                        generator_result = (
                            preserve_generator_owner(ex, tool_owner)
                            if isinstance(ex, Generator)
                            else None
                        )
                        single_result = (
                            None
                            if generator_result is not None or ex is None
                            else tool_result_message(ex)
                        )
                        if generator_result is not None:
                            if self.call_id:
                                # Buffer the generator so we can identify the last
                                # message and stamp call_id plus tool provenance on it.
                                # The Responses API expects exactly one
                                # function_call_output per call_id; stamping only the
                                # last message ensures the actual tool result (not an
                                # earlier warning such as a shellcheck notice) becomes
                                # the function_call_output.
                                # Earlier messages pass through without call_id and
                                # become system context instead.
                                #
                                # Catch KeyboardInterrupt so partial output from an
                                # interrupted shell command is still forwarded and
                                # on_result_message callbacks are still invoked.
                                all_result_msgs: list[Message] = []
                                _ki: KeyboardInterrupt | None = None
                                try:
                                    for msg in generator_result:
                                        all_result_msgs.append(msg)  # noqa: PERF402
                                except KeyboardInterrupt as e:
                                    _ki = e
                                last_idx = len(all_result_msgs) - 1
                                for idx, msg in enumerate(all_result_msgs):
                                    result_msgs.append(msg)
                                    if on_result_message:
                                        on_result_message(msg)
                                    if idx == last_idx and _ki is None:
                                        metadata = (
                                            dict(msg.metadata) if msg.metadata else {}
                                        )
                                        metadata["tool"] = self.tool
                                        yield own(
                                            msg.replace(
                                                call_id=self.call_id,
                                                metadata=metadata,
                                            )
                                        )
                                    else:
                                        yield own(msg)
                                if _ki is not None:
                                    raise _ki
                            else:
                                # No call_id: stream immediately to preserve
                                # progressive callback ordering for callers that
                                # interleave on_result_message with the generator.
                                for msg in generator_result:
                                    result_msgs.append(msg)
                                    if on_result_message:
                                        on_result_message(msg)
                                    yield own(msg)
                        elif single_result is not None:
                            result_msgs = [single_result]
                            if on_result_message:
                                on_result_message(single_result)
                            if self.call_id:
                                metadata = (
                                    dict(single_result.metadata)
                                    if single_result.metadata
                                    else {}
                                )
                                metadata["tool"] = self.tool
                                yield own(
                                    single_result.replace(
                                        call_id=self.call_id,
                                        metadata=metadata,
                                    )
                                )
                            else:
                                yield own(single_result)
                        tool_output = tuple(result_msgs)  # for the hooks
                        if not result_msgs:
                            nothing = no_result_message(self.tool, self.call_id)
                            if on_result_message:
                                on_result_message(nothing)
                            result_msgs = [nothing]  # if that raised, the error answers
                            yield own(nothing)
                    finally:
                        _current_tool_use.reset(token)

                    execution_completed = True

                    # Calculate duration
                    duration = time.time() - start_time

                    # Record successful tool call with duration
                    record_tool_call(
                        self.tool,
                        duration=duration,
                        success=True,
                        tool_format=self._format,
                    )

                    from ..hooks.types import ToolExecutePostData  # fmt: skip

                    # Trigger post-execution hooks (tool.execute.post)
                    post_data = ToolExecutePostData(
                        log=log,
                        workspace=workspace,
                        tool_use=self,
                        result_msgs=tool_output
                        if generator_result is not None
                        else None,
                    )
                    if post_hook_msgs := trigger_hook(
                        HookType.TOOL_EXECUTE_POST,
                        post_data,
                    ):
                        yield from post_hook_msgs

                except Exception as e:
                    # Calculate duration even for failed calls
                    duration = time.time() - start_time

                    # Record failed tool call with error details and duration
                    record_tool_call(
                        self.tool,
                        duration=duration,
                        success=False,
                        error_type=type(e).__name__,
                        error_message=str(e),
                        tool_format=self._format,
                    )

                    # if we are testing, raise the exception
                    logger.exception(e)
                    if "pytest" in globals():
                        raise e
                    # Only attribute the error to this call_id if no real result
                    # was already emitted — a post-hook exception after yielding a
                    # result would create a duplicate function_call_output entry.
                    # Output is not proof of completion: a streaming tool may
                    # yield progress before raising. Only errors after execution
                    # finished (e.g. a post-hook) leave its status unchanged.
                    failed = not execution_completed
                    error_msg = Message(
                        "system",
                        f"Error executing tool '{self.tool}': {describe_error(e)}",
                        call_id=self.call_id if not result_msgs else None,
                        metadata=(
                            {"tool": self.tool, "tool_status": "failed"}
                            if failed
                            else {"tool": self.tool}
                        ),
                    )
                    if failed and on_result_message:
                        try:
                            on_result_message(error_msg)
                        except Exception as cb_err:
                            logger.warning(
                                "on_result_message failed for tool error: %s", cb_err
                            )
                    yield own(error_msg)
            else:
                logger.warning(f"Tool '{self.tool}' is not available for execution.")
                if self.call_id is not None:
                    yield own(
                        Message(
                            "system",
                            f"Tool '{self.tool}' is not available for execution.",
                            call_id=self.call_id,
                        )
                    )

        from ..logmanager import LogManager, _current_log_var

        def preserve_generator_owner(
            generator: Generator[Message, None, None], owner: LogManager | None
        ) -> Generator[Message, None, None]:
            # Preserve only conversation ownership: tools intentionally update
            # other context state (shell sessions, enabled tools, etc.).
            try:
                while True:
                    with LogManager.preserve_current():
                        _current_log_var.set(owner)
                        try:
                            msg = tool_result_message(next(generator))
                        except StopIteration:
                            return
                        finally:
                            owner = LogManager.get_current_log()
                    yield msg
            finally:
                with LogManager.preserve_current():
                    _current_log_var.set(owner)
                    generator.close()

        yield from preserve_generator_owner(
            _execute_tool(), LogManager.get_current_log()
        )

    @property
    def is_runnable(self) -> bool:
        # noreorder
        from . import get_tool  # fmt: skip

        tool = get_tool(self.tool)
        return bool(tool.execute) if tool else False

    @property
    def preview_content(self) -> str | None:
        """What to show when asking to confirm this call.

        Tool-format calls (``@ipython(id): {...}``) carry their arguments in
        ``kwargs`` and have no ``content``: show what the tool will run
        (``ipython`` runs ``code``, shell and tmux run ``command``, and a call can
        carry both), else all arguments. Non-string values fall through to the
        full dump.
        """
        if self.content:
            return self.content
        if not self.kwargs:
            return None
        keys = ("command", "code", "content")
        if self.tool == "ipython":
            keys = ("code", "command", "content")
        for key in keys:
            value = self.kwargs.get(key)
            if isinstance(value, str) and value:
                return value
        return json.dumps(self.kwargs, indent=2, default=str)

    @classmethod
    def _from_codeblock(cls, codeblock: Codeblock) -> ToolUse | None:
        """Parses a codeblock into a ToolUse. Codeblock must be a supported type.

        Example:
          ```lang
          content
          ```
        """
        # noreorder
        from . import get_tool_for_langtag  # fmt: skip

        if tool := get_tool_for_langtag(codeblock.lang):
            # NOTE: special case
            args = (
                codeblock.lang.split(" ")[1:]
                if tool.name not in ["save", "append", "patch"]
                else [codeblock.lang]
            )
            return ToolUse(
                tool.name,
                args,
                codeblock.content,
                start=codeblock.start,
                _format="markdown",
            )
        # no_op_langs = ["csv", "json", "html", "xml", "stdout", "stderr", "result"]
        # if codeblock.lang and codeblock.lang not in no_op_langs:
        #     logger.warning(
        #         f"Unknown codeblock type '{codeblock.lang}', neither supported language or filename."
        #     )
        return None

    @classmethod
    def iter_from_content(
        cls,
        content: str,
        tool_format_override: ToolFormat | None = None,
        streaming: bool = False,
    ) -> Generator[ToolUse, None, None]:
        """Returns all ToolUse in a message, markdown or XML, in order.

        Args:
            content: The message content to parse
            tool_format_override: Optional tool format override
            streaming: If True, requires blank line after code blocks for completion
        """
        from . import get_tool  # fmt: skip

        def tool_name_of(name: str) -> str:
            """``py`` is ``ipython``: approval and guardrails go by the tool's name."""
            tool = get_tool(name)
            return tool.name if tool else name

        # Use override if provided, otherwise the current context's format
        active_format = tool_format_override or get_tool_format()

        # collect all tool uses
        tool_uses: list[ToolUse] = []
        if active_format == "xml":
            tool_uses = list(cls._iter_from_xml(content))
            # XML start offsets can repeat for the same tag. Keep an explicit
            # occurrence so identical calls remain distinguishable on resume.
            tool_uses = [
                dataclasses.replace(call, _occurrence=index)
                for index, call in enumerate(tool_uses)
            ]
        if active_format in ("markdown", "tool"):
            # Always try markdown parsing: "tool" format also needs to parse
            # markdown blocks for /impersonate content and user-provided tool calls
            tool_uses = list(cls._iter_from_markdown(content, streaming=streaming))

        # return them in the order they appear
        # sort by position; tools with unknown position (None) go last
        tool_uses.sort(key=lambda x: x.start if x.start is not None else len(content))
        for call in tool_uses:
            yield dataclasses.replace(
                call, tool=tool_name_of(call.tool), _source_content=content
            )

        # don't continue unless tool format (or override allows it)
        if active_format != "tool":
            return

        # Find all tool calls by iterating through the content.
        # We can't use finditer() directly because the DOTALL pattern would consume
        # everything from the first { to the end. Instead, we search from after
        # each extracted JSON end position to handle multiple tool calls.
        #
        # Skip matches inside markdown fenced code blocks to prevent
        # false positives when tool call syntax appears in examples/docs.
        codeblock_ranges = _codeblock_char_ranges(content)
        search_from = 0
        while match := toolcall_re.search(content, search_from):
            match_pos = match.start()
            # Skip tool calls inside markdown fenced code blocks
            block_end = next(
                (end for start, end in codeblock_ranges if start <= match_pos < end),
                None,
            )
            if block_end is not None:
                search_from = block_end
                continue
            from .native_names import canonical_tool_name

            tool_name = tool_name_of(canonical_tool_name(match.group(1)))
            call_id = match.group(2)
            json_start = match.start(3)
            json_end = find_json_end(content, json_start)
            if json_end is None:
                # Incomplete JSON (e.g. during streaming), stop here
                break
            json_str = content[json_start:json_end]
            search_from = json_end  # advance past this JSON for next iteration
            try:
                kwargs = json_repair.loads(json_str)
                if not isinstance(kwargs, dict):
                    logger.debug(f"JSON repair result is not a dict: {kwargs}")
                    continue
                yield ToolUse(
                    tool_name,
                    None,
                    None,
                    kwargs=cast(dict[str, str], kwargs),
                    call_id=call_id,
                    start=match.start(),
                    _format="tool",
                    _source_content=content,
                )
            except json.JSONDecodeError:
                logger.debug(f"Failed to parse JSON: {json_str}")

    @classmethod
    def _iter_from_markdown(
        cls, content: str, streaming: bool = False
    ) -> Generator[ToolUse, None, None]:
        """Returns all markdown-style ToolUse in a message.

        Args:
            content: The message content to parse
            streaming: If True, requires blank line after code blocks for completion

        Example:
          ```ipython
          print("Hello, world!")
          ```
        """
        # No codeblock without two fences, i.e. six backticks (reasoning
        # stripping only deletes text): skip the fence scans for such replies.
        if content.count("`") < 6:
            return
        for codeblock in Codeblock.iter_from_markdown(content, streaming=streaming):
            if tool_use := cls._from_codeblock(codeblock):
                yield tool_use

    @classmethod
    def _iter_from_xml(cls, content: str) -> Generator[ToolUse, None, None]:
        """Returns all XML-style ToolUse in a message.

        Supports two formats:
        1. gptme format:
          <tool-use>
          <ipython>
          print("Hello, world!")
          </ipython>
          </tool-use>

        2. Haiku format:
          <function_calls>
          <invoke name="ipython">
          print("Hello, world!")
          </invoke>
          </function_calls>
        """
        from . import get_tool  # fmt: skip

        parse = cls._iter_from_xml_lxml if _LXML_AVAILABLE else cls._iter_from_xml_etree
        for offset, block, calls in iter_xml_blocks(content):
            if calls is None:
                for use in parse(block):
                    start = None if use.start is None else offset + use.start
                    yield dataclasses.replace(use, start=start)
                continue
            for call in calls:
                # Models write <Shell> too, but an MCP tool may have capitals.
                name = call.tool if get_tool(call.tool) else call.tool.lower()
                yield ToolUse(
                    name, call.args, call.content, start=call.start, _format="xml"
                )

    @staticmethod
    def _find_tag(content: str, tag: str, after: int) -> int | None:
        """Where the next ``<tag`` begins, so that repeated calls keep their order.

        HTMLParser lowercases tag names, so the case is ignored.
        """
        found = re.compile(re.escape(f"<{tag}"), re.IGNORECASE).search(content, after)
        return found.start() if found else None

    @classmethod
    def _iter_from_xml_lxml(cls, content: str) -> Generator[ToolUse, None, None]:
        """lxml-based XML parser: lenient HTML parsing + XPath."""
        try:
            tree: Any
            # lxml's HTMLParser is lenient with malformed XML/HTML
            parser = _lxml_etree.HTMLParser()
            tree = _lxml_etree.fromstring(content, parser)
            tool_use_nodes = tree.xpath("//tool-use")
            function_call_nodes = tree.xpath("//function_calls")

            def _invoke_nodes(fc):
                return fc.xpath(".//invoke")

            # Handle gptme format: <tool-use><toolname>...</toolname></tool-use>
            after = 0
            for tooluse in tool_use_nodes:
                after = cls._find_tag(content, "tool-use", after) or after
                for child in tooluse:
                    tool_name = child.tag
                    args = list(child.attrib.values())
                    # Use itertext() to capture text across child elements
                    # (handles <, > in code and angle-bracket tokens like <filename>)
                    tool_content = trim_content("".join(child.itertext()))

                    start_pos = cls._find_tag(content, tool_name, after)
                    if start_pos is not None:
                        after = start_pos + 1

                    yield ToolUse(
                        tool_name,
                        args,
                        tool_content,
                        start=start_pos,
                        _format="xml",
                    )

            # Handle Haiku format: <function_calls><invoke name="toolname">...</invoke></function_calls>
            after = 0
            for function_calls in function_call_nodes:
                for invoke in _invoke_nodes(function_calls):
                    # Before the name check: a skipped invoke has a tag too.
                    start_pos = cls._find_tag(content, "invoke", after)
                    if start_pos is not None:
                        after = start_pos + 1
                    # Get tool name from 'name' attribute
                    tool_name = invoke.get("name")
                    if not tool_name:
                        continue

                    # Get any other attributes as args (excluding 'name')
                    args = [v for k, v in invoke.attrib.items() if k != "name"]
                    # Use itertext() to capture text across child elements
                    # (handles <, > in code and angle-bracket tokens like <filename>)
                    tool_content = trim_content("".join(invoke.itertext()))

                    yield ToolUse(
                        tool_name,
                        args,
                        tool_content,
                        start=start_pos,
                        _format="xml",
                    )
        except _XML_PARSE_ERRORS as e:
            logger.warning(f"Failed to parse XML content: {e}")
            return

    @classmethod
    def _iter_from_xml_etree(cls, content: str) -> Generator[ToolUse, None, None]:
        """stdlib xml.etree.ElementTree fallback (no C extension required).

        Used when lxml is not installed. Requires structurally valid XML but avoids
        any native extension dependencies.
        """
        try:
            tree = _ElementTree.fromstring(f"<root>{content}</root>")

            # Handle gptme format: <tool-use><toolname>...</toolname></tool-use>
            after = 0
            for tooluse in tree.findall(".//tool-use"):
                after = cls._find_tag(content, "tool-use", after) or after
                for child in tooluse:
                    tool_name = child.tag
                    args = list(child.attrib.values())
                    tool_content = trim_content("".join(child.itertext()))
                    start_pos = cls._find_tag(content, tool_name, after)
                    if start_pos is not None:
                        after = start_pos + 1
                    yield ToolUse(
                        tool_name,
                        args,
                        tool_content,
                        start=start_pos,
                        _format="xml",
                    )

            # Handle Haiku format: <function_calls><invoke name="toolname">...</invoke></function_calls>
            after = 0
            for function_calls in tree.findall(".//function_calls"):
                for invoke in function_calls.findall(".//invoke"):
                    start_pos = cls._find_tag(content, "invoke", after)
                    if start_pos is not None:
                        after = start_pos + 1
                    invoke_name = invoke.get("name")
                    if not invoke_name:
                        continue
                    tool_name = invoke_name
                    args = [v for k, v in invoke.attrib.items() if k != "name"]
                    tool_content = trim_content("".join(invoke.itertext()))
                    yield ToolUse(
                        tool_name,
                        args,
                        tool_content,
                        start=start_pos,
                        _format="xml",
                    )
        except _ElementTree.ParseError as e:
            logger.warning(f"Failed to parse XML content: {e}")
            return

    def to_output(self, tool_format: ToolFormat = "markdown") -> str:
        if tool_format == "markdown":
            return self._to_markdown()
        if tool_format == "xml":
            return self._to_xml()
        if tool_format == "tool":
            return self._to_toolcall()

    def _to_markdown(self) -> str:
        assert self.args is not None
        args = " ".join(self.args)
        # Match _to_xml: a call without a body renders an empty block, not "None".
        content = self.content or ""
        return f"```{self.tool}{' ' if args else ''}{args}\n{content}\n```"

    def _to_xml(self) -> str:
        """Converts ToolUse to XML with proper escaping."""
        assert self.args is not None
        wrapper_tag = "tool-use"
        # Use quoteattr for args attribute to handle quotes and special chars safely
        args = " ".join(self.args)
        if self.tool == "memory" and self._format != "xml" and self.args:
            from .memory import _is_memory_flag

            if any(_is_memory_flag(a) for a in self.args) or (
                len(self.args) == 1
                and any(
                    _is_memory_flag(tok.strip("\"'")) for tok in self.args[0].split()
                )
            ):
                # Parsed XML already contains the complete quoted attribute.
                # Quote only tokenized calls, not that attribute again on each
                # round trip.
                args = shlex.join(self.args)
                if len(self.args) == 1 and _is_memory_flag(self.args[0]):
                    # shlex.join leaves shell-safe flag-looking names unquoted.
                    # Force a literal name marker so parsing can reject a bare
                    # flag-only call without breaking legacy name round trips.
                    args = "'" + self.args[0].replace("'", "'\"'\"'") + "'"
        args_str = "" if not args else f" args={quoteattr(args)}"
        # Use xml_escape for content to handle <, >, & characters
        escaped_content = xml_escape(self.content) if self.content else ""
        # Special case for Haiku format (testing purposes)
        haiku_adapted = False
        if haiku_adapted:
            wrapper_tag = "function_calls"
            args_str = f" name={quoteattr(self.tool)}" + args_str
            call = f"<invoke name={quoteattr(self.tool)}{args_str}>\n{escaped_content}\n</invoke>"
        else:
            call = f"<{self.tool}{args_str}>\n{escaped_content}\n</{self.tool}>"
        return f"<{wrapper_tag}>\n{call}\n</{wrapper_tag}>"

    def _to_params(self) -> dict:
        # noreorder
        from . import get_tool  # fmt: skip

        if self.kwargs is not None:
            return self.kwargs
        if self.args is not None and self.content is not None:
            # match positional args with kwargs
            if tool := get_tool(self.tool):
                args = list(self.args) if self.args else []
                if self.tool == "memory":
                    from .memory import _parse_memory_call

                    name, content, scope, type_, _ = _parse_memory_call(
                        self.content, args, None, self._format == "xml"
                    )
                    params = {"name": name, "content": content}
                    if scope is not None:
                        params["scope"] = scope
                    if type_ is not None:
                        params["type"] = type_
                    return params
                # Only append content as a positional parameter if the next
                # parameter slot is *required*. This prevents display-only
                # content from leaking into optional parameters (e.g. read's
                # start_line/end_line) while correctly mapping content for
                # tools like save/append/shell where the body IS required.
                next_idx = len(args)
                if (
                    next_idx < len(tool.parameters)
                    and tool.parameters[next_idx].required
                ):
                    args.append(self.content)

                json_parameters: dict[str, str] = {}
                for index, param in enumerate(tool.parameters):
                    if index < len(args):
                        json_parameters[param.name] = args[index]
                    elif param.required:
                        break  # required param missing, stop mapping

                return json_parameters
        return {}

    def _to_json(self) -> str:
        return json.dumps({"name": self.tool, "parameters": self._to_params()})

    def _to_toolcall(self) -> str:
        self._to_json()
        return f"@{self.tool}: {json.dumps(self._to_params(), indent=2)}"


def get_path(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> Path:
    """Get the path from args/kwargs for save, append, and patch."""
    if code is not None and args is not None:
        fn = " ".join(args)
        if fn.startswith(("save ", "append ", "patch ")):
            fn = fn.split(" ", 1)[1]
    elif kwargs is not None:
        fn = kwargs.get("path", "")
    else:
        raise ValueError("No filename provided")

    return Path(fn).expanduser()


def read_text_lf(path: Path) -> str:
    """Read UTF-8 text with ``"\\r\\n"`` normalized to ``"\\n"``.

    Unlike universal-newline mode, a lone ``"\\r"`` inside a line (e.g. a
    progress-bar string literal) is preserved, so an edit elsewhere in the file
    cannot turn it into a line break. Pair with ``newline=file_newline(path)``
    on write.
    """
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def keep_bom(original: str, content: str) -> str:
    """Return ``content`` with the byte order mark that ``original`` starts with.

    A model sees the mark as an invisible character at best, so it leaves it out
    when it writes the first line again. Windows PowerShell 5.1 and Excel need it
    to read a file as UTF-8.
    """
    if content and original.startswith("\ufeff") and not content.startswith("\ufeff"):
        return "\ufeff" + content
    return content


def file_newline(path: Path) -> str:
    """Return the dominant line ending of an existing file: ``"\\r\\n"`` or ``"\\n"``.

    Edit tools read files in universal-newline mode (so edits match on ``"\\n"``)
    and should write back with ``newline=file_newline(path)`` so that CRLF files
    aren't rewritten as LF (and LF files aren't rewritten as CRLF on Windows).
    """
    return detect_newline(path.read_bytes())


def detect_newline(data: bytes) -> str:
    """Return the dominant line ending from already-inspected file bytes."""
    crlf = data.count(b"\r\n")
    return "\r\n" if crlf and crlf >= data.count(b"\n") - crlf else "\n"


def load_from_file(path: Path) -> list[ToolSpec]:
    """Import a tool from a Python file and return discovered ToolSpec instances.

    Supports use via ``--tools path/to/tool.py`` or ``/tools load path/to/tool.py``.

    Security:
        - Path must exist and be a regular file
        - Path must have .py extension
        - Resolved path is used to prevent symlink attacks
    """
    # Validate path before import
    try:
        resolved_path = path.resolve()
    except (OSError, RuntimeError) as err:
        raise ValueError(f"Cannot resolve tool file {path}: {err}") from err
    if not resolved_path.exists():
        raise ValueError(f"Tool file does not exist: {path}")
    if not resolved_path.is_file():
        raise ValueError(f"Tool path is not a file: {path}")
    if resolved_path.suffix != ".py":
        raise ValueError(f"Tool file must be a .py file: {path}")

    # Import using spec_from_file_location to avoid module name collisions
    # (importlib.import_module caches by stem, so two files named "tool.py"
    # from different directories would collide in sys.modules)
    module_name = f"gptme_tool_{resolved_path.stem}_{hash(resolved_path)}"
    spec = importlib.util.spec_from_file_location(module_name, resolved_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load spec for tool file: {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as err:
        # The user's own file is broken: say where, without gptme's stack.
        lines = [
            frame.lineno
            for frame in traceback.extract_tb(err.__traceback__)
            if frame.filename == str(resolved_path)
        ]
        where = f" (line {lines[-1]})" if lines else ""
        raise ValueError(
            f"Could not load tool file {path}: {type(err).__name__}: {err}{where}"
            f"{missing_module_help(err, resolved_path)}"
        ) from err

    # Discover ToolSpec instances in the imported module
    tools = list(_iter_tool_specs(module))

    if tools:
        tool_names = [t.name for t in tools]
        logger.info("Loaded tools %s from %s", tool_names, path)
    else:
        logger.warning("No ToolSpec instances found in %s", path)

    return tools


def unanswered_call_ids(messages: Sequence[Message]) -> list[str]:
    """Native tool calls of the latest assistant turn that have no result yet."""
    last = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].role != "system"),
        None,
    )
    if last is None or messages[last].role != "assistant":
        return []
    done = {m.call_id for m in messages[last + 1 :] if m.call_id}
    return [
        tooluse.call_id
        for tooluse in ToolUse.iter_from_content(
            messages[last].content,
            (messages[last].metadata or {}).get("tool_format"),
        )
        if tooluse.call_id and tooluse.call_id not in done
    ]
