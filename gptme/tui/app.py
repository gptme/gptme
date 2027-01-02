"""The gptme Textual application.

Drives conversations with the same machinery as the CLI (``gptme.chat.step``),
but runs generation in a background worker thread so the input stays live:
prompts submitted while the agent is working are queued (#569), and tool
output is rendered in collapsible sections for a compact view.
"""

import asyncio
import contextlib
import contextvars
import functools
import io
import json
import logging
import math
import os.path
import re
import signal
import sys
from collections.abc import (
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Sequence,
)
from dataclasses import dataclass, replace

try:
    import termios
except ImportError:
    termios = None  # type: ignore[assignment]
import threading
import time
from functools import partial
from itertools import islice
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, TypeVar, cast
from uuid import uuid4

from markdown_it import MarkdownIt
from markdown_it.token import Token
from rich.cells import get_character_cell_size
from rich.console import Console as RichConsole
from rich.control import STRIP_CONTROL_CODES, Control
from rich.markdown import Markdown as RichMarkdown
from rich.markup import escape as markup_escape
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment
from rich.syntax import Syntax
from rich.text import Text
from textual import events
from textual._arrange import DockArrangeResult
from textual.app import App, ComposeResult
from textual.await_complete import AwaitComplete
from textual.binding import Binding
from textual.color import Color
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.errors import NoWidget
from textual.filter import ANSIToTruecolor, LineFilter
from textual.geometry import Offset, Region, Size, Spacing
from textual.message import Message as TextualMessage
from textual.screen import ModalScreen, Screen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import (
    Collapsible,
    Input,
    Markdown,
    OptionList,
    SelectionList,
    Static,
    TextArea,
)
from textual.widgets.markdown import MarkdownBlock
from textual.widgets.text_area import Edit, EditResult, Selection
from textual.worker import Worker, WorkerState

from ..chat import (
    StepPersister,
    _close_interrupted_tool_calls,
    _should_prompt_for_input,
    _trigger_turn_post,
    maybe_start_auto_naming,
    step,
)
from ..commands import execute_cmd, get_command_completer, get_user_commands
from ..commands.side import SIDE_COMMANDS, run_side_command
from ..config import ChatConfig, get_config
from ..constants import (
    DECLINED_CONTENT,
    INTERRUPT_CONTENT,
    LLM_REQUEST_FAILED_PREFIX,
    color_to_hex,
    configured_role_color,
)
from ..dirs import get_pt_history_file
from ..hooks import HookType, register_hook, trigger_hook, unregister_hook
from ..hooks.cli_confirm import _get_lang_for_tool, confirmation_question
from ..hooks.confirm import ConfirmationResult, set_confirmation_waived
from ..hooks.elicitation import (
    ElicitationRequest,
    ElicitationResponse,
    _cli_form,
    _confirmation_default,
)
from ..hooks.guardrails import guardrail_warning
from ..hooks.types import ToolExecutePreData, emit_turn_blocked
from ..lessons.skill_events import (
    SkillPhase,
    abandon_skill_invocations,
    record_skill_phase,
    skill_invocation_owner,
)
from ..llm import is_provider_error
from ..llm.credential_errors import describe_provider_failure
from ..llm.models import ModelMeta, get_default_model
from ..llm.partial_reply import save_partial_reply
from ..llm.recovery import (
    RetryNotice,
    describe_failed_attempt,
    recovery_notifications,
)
from ..logmanager import LogManager
from ..message import Message, get_output_format, set_output_format, turn_messages
from ..prompt_queue import drain_peer_prompts, drain_prompt_queue
from ..step_follow_up import StepFollowUp
from ..tools import ToolFormat, ToolUse
from ..tools.base import ToolUse as ToolUseType
from ..tools.base import find_json_end, get_tool_format
from ..tools.base import toolcall_re as _TOOL_CALL_RE
from ..tools.complete import SessionCompleteException, is_turn_end_marker
from ..tools.restart import (
    Interface,
    RestartError,
    parse_restart_target,
    prepare_web_switch,
)
from ..util import url_confirm
from ..util.content import is_message_command
from ..util.context import extract_urls, include_paths
from ..util.context_measurement import format_context_status, last_provider_input_tokens
from ..util.cost_display import inline_cost_text
from ..util.cost_tracker import CostTracker, session_id_for_logdir
from ..util.history import append_history, load_history
from ..util.interrupt import (
    clear_pending,
    kill_processes,
    raise_in_thread,
    start_tracking,
    stop_tracking,
)
from ..util.notification_ready import subscribe as subscribe_notifications
from ..util.program_status import Kind, State, encode_report
from ..util.rich_text import WithoutControls, clean_segments
from ..util.terminal import (
    POP_TITLE,
    PUSH_TITLE,
    app_title,
    show_terminal_controls,
    title_sequence,
)
from ..util.tokens import len_tokens
from ..util.turn_state import mid_turn_hook_msg
from ..util.unrun_results import correction_after_step
from ..util.url_confirm import (
    PASTED_LINKS_NOTE,
    display_url,
    has_pasted_urls,
    note_paste,
)
from .gc_policy import TurnGC
from .statusline import LogStats, build_payload, run_statusline
from .work import (
    _build_work_sections,
    format_work_indicator,
    is_unviewed,
    load_viewed,
    needs_attention,
    running_background_jobs,
    save_viewed,
    viewed_stamp,
    work_key,
)

if TYPE_CHECKING:
    from textual._compositor import CompositorMap, MapGeometry

    from ..tools.subagent import SubagentSnapshot


logger = logging.getLogger(__name__)

# Max messages rendered when resuming a long conversation
MAX_INITIAL_MESSAGES = 100
# Messages drawn at once when compaction replaces the chat during a turn
REDRAW_BATCH = 5
# Max lines of the inline queued-prompts view (matches #queued max-height)
MAX_QUEUED_SHOWN = 5


def _queued_prompt_text(item: str | Message) -> str:
    """Return the user-visible text for a TUI-queued prompt."""
    return item.content if isinstance(item, Message) else item


def _join_queued_prompts(items: Sequence[str | Message]) -> str:
    """Join queued prompts into one draft, separated by a blank line."""
    return "\n\n".join(_queued_prompt_text(item) for item in items)


def _restore_input_text(existing: str, queued_text: str) -> str:
    """Keep a live input draft and append restored queued prompts.

    Whitespace-only drafts are treated as empty so they don't add a gap.
    Nonempty drafts keep leading indentation and internal newlines; trailing
    newlines are collapsed into the blank-line separator.
    """
    if not queued_text:
        return existing
    if not existing.strip():
        return queued_text
    return existing.rstrip("\n") + "\n\n" + queued_text


SUMMARY_MAXLEN = 80


def _drop_summary_line(content: str) -> str:
    """Body for an expanded section whose title is ``_summarize(content)``.

    The title already shows the first line, so don't repeat it, unless the
    title doesn't show it in full: a code fence (the title then just says
    "output") or a line truncated to fit.
    """
    lines = content.strip().splitlines()
    if not lines:
        return content
    first = lines[0].strip()
    if first.startswith("```") or len(first) > SUMMARY_MAXLEN:
        return content
    return "\n".join(lines[1:]).strip("\n") or content


def _summarize(content: str, maxlen: int = SUMMARY_MAXLEN) -> str:
    """One-line summary of message content, for collapsed sections."""
    lines = content.strip().splitlines() or [""]
    first = next((line for line in lines if line.strip()), "").strip()
    # strip codeblock fence from summary
    if first.startswith("```"):
        first = first.lstrip("`") or "output"
    if len(first) > maxlen:
        first = first[: maxlen - 1] + "…"
    n = len(lines)
    return f"{first} ({n} line{'s' if n != 1 else ''})"


def _summarize_result(content: str) -> str:
    """As _summarize(), for a system message; says so when a shell command failed."""
    summary = _summarize(content)
    if content.lstrip().startswith(("Ran command", "Ran allowlisted command")):
        # after the output, so a command that prints this text doesn't count
        after_output = content.rpartition("```")[2]
        if m := re.search(r"^Return code: (-?\d+)$", after_output, re.MULTILINE):
            head, _, count = summary.rpartition("(")
            return f"{head}(failed, code {m.group(1)}, {count}"
    return summary


_THINK_RE = re.compile(
    r"<think(?:ing)?(?:\s[^>]*)?>(.*?)</think(?:ing)?(?:\s[^>]*)?>", re.DOTALL
)
_THINK_OPEN_RE = re.compile(r"<think(?:ing)?(?:\s[^>]*)?>")
_THINK_SIG_RE = re.compile(r"<!--\s*think-sig:.*?-->\s*", re.DOTALL)

# Recognize the same native names/IDs as the executor, including MCP names.
# JSON boundaries come from find_json_end, not a regex over quoted braces.
_NATIVE_HEADER_RE = re.compile(r"^@[^\r\n]+?\([\w\-:\.]+\):\s*(?=\{|\Z)", re.MULTILINE)
_LITERAL_OR_THINK_RE = re.compile(
    r"(?P<native>" + _NATIVE_HEADER_RE.pattern + r")"
    r"|^ {0,3}(?P<fence>`{3,}(?!`)(?=[^`\n]*(?:\n|\Z))|~{3,})[^\n]*"
    r"|(?P<inline>`+)"
    r"|(?P<xml>(?i:<(?:tool-use|function_calls)(?=\s|>)[^>]*>))"
    r"|(?P<thinking><think(?:ing)?(?:\s[^>]*)?>)",
    re.MULTILINE,
)

# Matches XML tool-call blocks (<tool-use>...</tool-use> or <function_calls>...</function_calls>).
_XML_TOOLUSE_RE = re.compile(
    r"(<tool-use>.*?</tool-use>|<function_calls>.*?</function_calls>)",
    re.DOTALL | re.IGNORECASE,
)


def _split_thinking(content: str) -> list[tuple[bool, str]]:
    """Split message content into (is_thinking, text) segments.

    Detects <think>/<thinking> blocks and separates them from normal content
    so the TUI can render them in collapsible sections. An unclosed trailing
    block (interrupted or malformed output) is treated as thinking too, matching
    ``_strip_thinking`` — otherwise hidden mode would print the reasoning as
    ordinary content.
    """
    segments: list[tuple[bool, str]] = []
    last_end = 0
    for start, end, inner in _thinking_spans(content):
        before = content[last_end:start]
        if before.strip():
            segments.append((False, before))
        inner = _THINK_SIG_RE.sub("", inner).strip()
        if inner:
            segments.append((True, inner))
        last_end = end
    tail = content[last_end:]
    if tail.strip():
        segments.append((False, tail))
    return segments


def _literal_region_end(content: str, match: re.Match[str]) -> int:
    """Skip a literal region without interpreting any reasoning tags inside it.

    Open tool payloads/fences protect the rest of a streaming buffer too.
    This is display-only: execution/recovery policy stays in the core parsers.
    """
    if match.group("native"):
        return find_json_end(content, match.end()) or len(content)
    if fence := match.group("fence"):
        closing = re.compile(
            r"^ {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*\r?$",
            re.MULTILINE,
        )
        end = closing.search(content, match.end())
        return end.end() if end else len(content)
    if match.group("xml"):
        tag = match.group().split(">", 1)[0].split()[0][1:]
        end = re.search(
            r"</" + re.escape(tag) + r"\s*>", content[match.end() :], re.IGNORECASE
        )
        return match.end() + end.end() if end else len(content)
    # Only complete inline-code spans protect tags; an unmatched or escaped
    # backtick in prose must not hide subsequent genuine reasoning.
    start = match.start()
    while start > 0 and content[start - 1] == "\\":
        start -= 1
    delimiter = match.group()
    if (match.start() - start) % 2:
        # Markdown escapes one character, not the whole run: any remaining
        # backticks can still open a shorter inline span.
        delimiter = delimiter[1:]
        if not delimiter:
            return match.end()
    closing = re.compile(r"(?<!`)" + re.escape(delimiter) + r"(?!`)")
    # Inline code can include soft line breaks, but cannot consume another
    # paragraph. An unrelated later backtick must not hide real reasoning.
    paragraph_end = re.search(r"\r?\n[ \t]*\r?\n", content[match.end() :])
    limit = match.end() + paragraph_end.start() if paragraph_end else len(content)
    end = closing.search(content, match.end(), limit)
    return end.end() if end else match.end()


_DSML_DISPLAY_RE = re.compile(
    _LITERAL_OR_THINK_RE.pattern + r"|(?P<dsml></?｜DSML｜[ \t]*(?P<tag>\w*))",
    re.MULTILINE,
)


def _display_reply(
    content: str, *, streaming: bool = False, reasoning: bool = False
) -> str:
    """Fold leaked calls in the view only, never in the execution buffer."""
    if "｜" not in content:
        return content
    pieces: list[str] = []
    start = pos = 0
    reasoning_end = 0
    while match := _DSML_DISPLAY_RE.search(content, pos):
        if match.group("thinking"):
            closed = _THINK_RE.match(content, match.start())
            reasoning_end = closed.end() if closed else len(content)
            pos = match.end()
            continue
        if not match.group("dsml"):
            pos = _literal_region_end(content, match)
            if match.start() < reasoning_end:
                pos = min(pos, reasoning_end)
            continue
        gap = content[start : match.start()]
        adjacent = bool(pieces) and pieces[-1] == "[tool draft]" and not gap.strip()
        if not adjacent:
            pieces.append(gap)
        tag = match.group("tag")
        if tag in ("calls", "invoke", "parameter") and not match[0].startswith("</"):
            if not adjacent:
                pieces.append("[tool draft]")
            # Never pair a draft with a closer inside a later tool or answer.
            boundary = re.compile(
                r"(?P<close></｜DSML｜\s*"
                + tag
                + r"\s*>)|<｜DSML｜\s*(?:calls|"
                + tag
                + r")\b|</?think(?:ing)?\b|"
                + _NATIVE_HEADER_RE.pattern
                + r"|<(?:tool-use|function_calls)\b",
                re.MULTILINE,
            ).search(content, match.end())
            if boundary and boundary.group("close"):
                pos = boundary.end()
            elif (
                (streaming or reasoning)
                and tag == "parameter"
                and re.compile(r"\s+name\s*=").match(content, match.end())
            ):
                # A truncated named parameter still owns its value, including
                # blank lines, up to the next independent block.
                if not boundary:
                    return "".join(pieces)
                pos = boundary.start()
                if content[pos - 1] == "\n":
                    pos -= 1
            else:
                # Interrupted draft: drop only its header, not later prose.
                header = re.compile(r"[^<>\r\n]*(?:>|\Z)").match(content, match.end())
                pos = header.end() if header else match.end()
        else:
            # A malformed header must not consume the next tag or line.
            header = re.compile(r"[^<>\r\n]*(?:>|\Z)").match(content, match.end())
            pos = header.end() if header else match.end()
        start = pos
    tail = content[start:]
    partial = tail.rfind("<")
    if (
        streaming
        and partial >= pos - start
        and tail[partial:].startswith(("<｜", "</｜"))
        and any(
            marker.startswith(tail[partial:]) for marker in ("<｜DSML｜", "</｜DSML｜")
        )
    ):
        tail = tail[:partial]
    return "".join(pieces) + tail


def _thinking_spans(content: str) -> Generator[tuple[int, int, str], None, None]:
    """Find reasoning outside literal regions, in source order.

    A genuine reasoning opener owns its entire span (including fenced draft
    commands). Conversely, an earlier tool/code opener owns its payload, so
    neither closed nor partial literal tags split that payload.
    """
    pos = 0
    while match := _LITERAL_OR_THINK_RE.search(content, pos):
        if not match.group("thinking"):
            pos = _literal_region_end(content, match)
            continue
        closed = _THINK_RE.match(content, match.start())
        end = closed.end() if closed else len(content)
        inner = closed.group(1) if closed else content[match.end() :]
        yield match.start(), end, inner
        pos = end


def _strip_thinking(text: str) -> str:
    """Drop thinking from (possibly still-streaming) content, for previews.

    Removes closed ``<think>`` blocks and cuts an unclosed trailing one.
    """
    parts = []
    last_end = 0
    for start, end, _inner in _thinking_spans(text):
        parts.append(text[last_end:start])
        last_end = end
    parts.append(text[last_end:])
    return "".join(parts)


def _thinking_stub(text: str) -> str:
    """One-line placeholder for a hidden thinking block."""
    n = len(text.splitlines())
    lines = f"{n} line{'s' if n != 1 else ''}"
    return f"▸ Thinking ({lines} hidden, /display thinking to show)"


def _role_label(role: str) -> str:
    """Display name for a message role, matching the CLI.

    Uses the configured user name and the agent name from ``[agent].name``
    in gptme.toml, falling back to the capitalized role.
    """
    config = get_config()
    if role == "user":
        return config.user.user.name
    if role == "assistant":
        agent_config = config.chat and config.chat.agent_config
        if agent_config and agent_config.name:
            return agent_config.name
    return role.capitalize()


def _show_thinking_default() -> bool:
    """Whether thinking is displayed at startup (``GPTME_TUI_DISPLAY_THINKING``)."""
    return bool(get_config().get_env_bool("GPTME_TUI_DISPLAY_THINKING", default=False))


def _group_turns_default() -> bool:
    """Whether an agent turn's steps and tool results show as one block
    (``GPTME_TUI_DISPLAY_GROUPING``; off: one block per log message)."""
    return bool(get_config().get_env_bool("GPTME_TUI_DISPLAY_GROUPING", default=True))


def _flow_kind(msg: Message) -> str:
    """Where a message sits in a turn: "user", "step" (an assistant step),
    "result" (output of one of its tool calls) or "other" (e.g. hook output)."""
    if msg.role in ("user", "assistant"):
        return "user" if msg.role == "user" else "step"
    if msg.call_id or "tool_call" in (msg.metadata or {}):
        return "result"
    return "other"


def _watch_burst(msg: Message) -> str | None:
    """Which burst of one watch a message belongs to (take_queued_watch_messages)."""
    event = (msg.metadata or {}).get("watch_event")
    return event.get("burst") if event else None


def _watch_event_text(msg: Message) -> str:
    """The event itself, without the "Watch w1 fired:" the burst's title replaces."""
    event = (msg.metadata or {}).get("watch_event")
    content = msg.content.strip()
    if not event:
        return content
    return content.removeprefix(f"Watch {event['watch_id']} {event['status']}: ")


def _watch_burst_title(first: Message, count: int) -> str:
    """One line for a burst: its watch, its size and the first event."""
    event = (first.metadata or {})["watch_event"]
    head = f"Watch {event['watch_id']} · {count} event{'s' if count != 1 else ''} · "
    lines = _watch_event_text(first).splitlines() or [""]
    room = SUMMARY_MAXLEN - len(head)
    preview = lines[0] if len(lines[0]) <= room else lines[0][: room - 1] + "…"
    return head + preview


def _call_index(msg: Message) -> int | None:
    """Which tool call of its step a result came from (see execute_msg)."""
    call = (msg.metadata or {}).get("tool_call")
    return call if isinstance(call, int) else None


def _keep_turn_place(widget: Widget, replaced: Widget) -> None:
    """A widget replacing another (stream -> message) keeps its place in the
    turn, so the swap doesn't change the layout."""
    for cls in ("turn-step", "turn-result"):
        widget.set_class(replaced.has_class(cls), cls)


def _highlight_default() -> bool:
    """Whether titles are syntax-highlighted at startup (``GPTME_TUI_DISPLAY_HIGHLIGHT``)."""
    return bool(get_config().get_env_bool("GPTME_TUI_DISPLAY_HIGHLIGHT", default=True))


def _show_hidden_default() -> bool:
    """Whether hidden messages are displayed at startup (``GPTME_TUI_DISPLAY_HIDDEN``).

    Hidden messages (e.g. token/time notices) are sent to the model but not
    normally shown.
    """
    return bool(get_config().get_env_bool("GPTME_TUI_DISPLAY_HIDDEN", default=False))


def _split_tool_calls(text: str) -> list[tuple[bool, str]]:
    """Split a text block into (is_toolcall, segment) pairs.

    Detects ``@tool_name(call_id): {...}`` lines emitted by the ``tool``
    format so they can be rendered as collapsible blocks instead of raw JSON.
    """
    segments: list[tuple[bool, str]] = []
    last_end = 0
    for start, end in _native_call_spans(text):
        before = text[last_end:start]
        if before.strip():
            segments.append((False, before))
        segments.append((True, text[start:end]))
        last_end = end
    tail = text[last_end:]
    if tail.strip():
        segments.append((False, tail))
    return segments or [(False, text)]


# Tools that run ``command``. The others run ``code``, and a call can carry both.
_COMMAND_TOOLS = ("shell", "tmux", "gh", "mcp", "todo")


def _tool_call_renderable(call_text: str) -> tuple[str, str, str]:
    """Parse a tool-format line into (title, code, lang) for a Collapsible."""
    import json  # local import — json not used elsewhere in this module

    call_text = call_text.strip()
    m = _TOOL_CALL_RE.match(call_text)
    if not m:
        return call_text, call_text, "text"
    tool_name = m.group(1)
    json_body = call_text[m.start(3) : find_json_end(call_text, m.start(3))]
    try:
        args = json.loads(json_body)
    except Exception:
        args = None
    if not isinstance(args, dict):
        return _tool_renderable(tool_name, None, json_body)
    keys = ("command", "code") if tool_name in _COMMAND_TOOLS else ("code", "command")
    if text := args.get(keys[0]) or args.get(keys[1]):
        return _tool_renderable(tool_name, None, str(text))
    if tool_name == "patch_many":
        return _patch_many_renderable(args.get("patches"))
    path = args.get("path")
    text = args.get("content") or args.get("patch") or args.get("edit")
    # a text argument beside others that aren't shown: those come first, as JSON
    other = {k: v for k, v in args.items() if k != "content"}
    content = args.get("content")
    titled_by_path = tool_name in (*_FILE_CONTENT_TOOLS, "patch")
    if isinstance(text, str) and path and (titled_by_path or text != content):
        title, body, lang = _tool_renderable(tool_name, str(path), text)
        if titled_by_path:
            other.pop("path")
        if other and text == content:
            body = f"{json.dumps(other, indent=2)}\n\n{body}"
        return title, body, lang
    if (
        isinstance(content, str)
        and content.strip()
        and not {"patch", "edit"} & other.keys()
    ):
        # the same key as in the line while the call streams in
        named_by = path or args.get("file") or content
        title, _, _ = _tool_renderable(tool_name, None, str(named_by).strip())
        prefix = f"{json.dumps(other, indent=2)}\n\n" if other else ""
        return title, prefix + content, "text"
    # unknown shape: title by path if any, expand to all arguments
    title, _, _ = _tool_renderable(tool_name, None, str(path or json_body))
    return title, json.dumps(args, indent=2), "json"


_PATCH_BLOCK_RE = re.compile(
    r"<<<<<<< ORIGINAL\n(.*?)\n?=======\n(.*?)\n?>>>>>>> UPDATED", re.DOTALL
)

# tools whose content is a file's text, highlighted by the file's type
_FILE_CONTENT_TOOLS = ("save", "append", "morph")


def _patch_as_diff(patch: str) -> str | None:
    """Conflict-marker patch (ORIGINAL/UPDATED blocks) as -/+ diff lines."""
    blocks = _PATCH_BLOCK_RE.findall(patch)
    if not blocks:
        return None
    lines: list[str] = []
    for original, updated in blocks:
        lines.append("@@")
        lines += [f"-{line}" for line in original.splitlines()]
        lines += [f"+{line}" for line in updated.splitlines()]
    return "\n".join(lines)


def _tool_renderable(
    tool_name: str, path: str | None, text: str
) -> tuple[str, str, str]:
    """(title, body, lang) for a tool call, shared by all tool formats.

    File tools are titled by path and show the file content (highlighted by
    file type) or, for patches, a -/+ diff; other tools show their code.
    """
    body, lang = (
        text.strip("\n"),
        ("python" if tool_name in ("ipython", "python") else "bash"),
    )
    summary = body
    if path and tool_name in _FILE_CONTENT_TOOLS:
        lang = Syntax.guess_lexer(path, body)
        summary = path
    elif path and tool_name == "patch":
        if diff := _patch_as_diff(text):
            body, lang = diff, "diff"
        else:
            lang = Syntax.guess_lexer(path, body)
        summary = path
    first_line = summary.split("\n")[0].strip()
    if len(first_line) > 55:
        first_line = first_line[:54] + "…"
    elif "\n" in summary.strip():
        first_line += " …"  # more lines follow
    title = f"▶ {tool_name}: {first_line}" if first_line else f"▶ {tool_name}"
    return title, body, lang


def _patch_many_renderable(patches: object) -> tuple[str, str, str]:
    """patch_many: one diff section per file."""
    import json

    items = patches
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except Exception:
            return _tool_renderable("patch_many", None, str(items))
    if not isinstance(items, list):
        return _tool_renderable("patch_many", None, str(patches))
    sections, paths = [], []
    for item in items:
        if not isinstance(item, dict):
            continue
        path, patch = str(item.get("path", "?")), str(item.get("patch", ""))
        paths.append(path)
        sections.append(f"--- {path}\n{_patch_as_diff(patch) or patch}")
    n = len(paths)
    if n == 0:
        return "▶ patch_many", "", "diff"
    title = f"▶ patch_many: {paths[0]}" + (f" (+{n - 1} more)" if n > 1 else "")
    return title, "\n".join(sections), "diff"


def _split_markdown_tool_calls(content: str) -> list[tuple[bool, str]]:
    """Split content into (is_tool, segment) pairs for markdown-format tool codeblocks.

    Uses Codeblock.iter_from_markdown to find tool codeblocks (identified by their
    language tag) and splits the raw content at those boundaries so they can be
    rendered as collapsible sections instead of inline code fences.
    """
    from ..codeblock import _JOINED_FENCE, Codeblock
    from ..tools.base import ToolUse as _ToolUse

    # Collect (start_line, codeblock) pairs for tool-call codeblocks.
    tool_blocks: list[tuple[int, Codeblock]] = [
        (cb.start, cb)
        for cb in Codeblock.iter_from_markdown(content)
        if cb.start is not None and _ToolUse._from_codeblock(cb) is not None
    ]

    if not tool_blocks:
        return [(False, content)]

    lines = content.split("\n")
    segments: list[tuple[bool, str]] = []
    prose_lines: list[str] = []
    i = 0
    # Build a dict for O(1) lookup by start line
    blocks_by_line = dict(tool_blocks)

    while i < len(lines):
        cb = blocks_by_line.get(i)
        if cb is not None:
            if prose_lines:
                prose = "\n".join(prose_lines).strip()
                if prose:
                    segments.append((False, prose))
                prose_lines = []
            cb_text = f"{cb.fence}{cb.lang}\n{cb.content}\n{cb.fence}"
            segments.append((True, cb_text))
            # Skip: 1 opening-fence line + N content lines + 1 closing-fence line
            n_content = len(cb.content.splitlines()) if cb.content else 0
            closing_line_idx = i + 1 + n_content
            # When the closing fence is also an adjacent opening fence (e.g. ``````lang),
            # _extract_codeblocks normalizes it in-place and keeps start_line pointing at
            # that same raw line. Don't advance past it so the next block can be matched.
            adjacent_opening = (
                closing_line_idx < len(lines)
                and lines[closing_line_idx].startswith(cb.fence)
                and _JOINED_FENCE.match(lines[closing_line_idx][len(cb.fence) :])
            )
            i = closing_line_idx if adjacent_opening else closing_line_idx + 1
        else:
            prose_lines.append(lines[i])
            i += 1

    if prose_lines:
        prose = "\n".join(prose_lines).strip()
        if prose:
            segments.append((False, prose))

    return segments or [(False, content)]


def _find_open_tool_fence_pos(text: str) -> int | None:
    """Return the char offset of the last unclosed tool-call fence, or None.

    Scans *text* line by line tracking open/closed code fences.  If the last
    unclosed fence carries a lang tag that is a supported tool (via
    ``is_supported_langtag``), its starting character offset is returned so
    the caller can split the prose before it from the still-streaming body.
    """
    from ..tools import is_supported_langtag

    lines = text.split("\n")
    pos = 0
    # stack of (char_pos, fence_chars, lang)
    open_fences: list[tuple[int, str, str]] = []

    for line in lines:
        stripped = line.rstrip()
        open_m = re.match(r"^(`{3,})(\S+)", stripped)
        close_m = re.match(r"^(`{3,})\s*$", stripped)
        if open_m:
            fchar, lang = open_m.group(1), open_m.group(2)
            open_fences.append((pos, fchar, lang))
        elif close_m and open_fences:
            if open_fences[-1][1] == close_m.group(1):
                open_fences.pop()
        pos += len(line) + 1  # +1 for '\n'

    # Return the outermost unclosed tool fence so nested fences (e.g. a shell
    # example inside a save block) don't split at the inner fence and expose
    # the outer block's raw content lines.
    for char_pos, _fchar, lang in open_fences:
        if is_supported_langtag(lang):
            return char_pos
    return None


def _split_streaming_markdown_tool_calls(text: str) -> list[tuple[bool, str]]:
    """Extends _split_markdown_tool_calls to also detect open (streaming) fences.

    After applying the standard closed-fence parser, inspects the last prose
    segment for an unclosed opening fence whose lang is a supported tool.  If
    found, the prose is split at the fence start so the partial tool body is
    returned as a tool segment (``is_tool=True``).  The caller renders it as a
    collapsed stub instead of raw lines.
    """
    segments = _split_markdown_tool_calls(text)

    # If the last segment is already a tool call there is nothing left to do.
    if segments and segments[-1][0]:
        return segments

    last_text = segments[-1][1] if segments else text
    open_pos = _find_open_tool_fence_pos(last_text)
    if open_pos is None:
        return segments

    before = last_text[:open_pos]
    tool_body = last_text[open_pos:]
    result = segments[:-1]
    if before.strip():
        result.append((False, before))
    result.append((True, tool_body))
    return result or [(False, text)]


def _streaming_tool_stub(tool_body: str) -> str:
    """One-line stub for a streaming (open/incomplete) markdown tool call."""
    first_line = tool_body.lstrip("\n").split("\n")[0].rstrip()
    if native := re.match(r"^@(\w+)\(", first_line):
        # native call: show its main argument, if any yet. For a tool we know, only
        # the one that runs, even while just the other has arrived.
        tool_name = native.group(1)
        keys: tuple[str, ...] = ("code", "command", "path", "file")
        if tool_name in _COMMAND_TOOLS:
            keys = ("command",)
        elif tool_name in ("ipython", "py"):
            keys = ("code",)
        elif tool_name not in (*_FILE_CONTENT_TOOLS, "patch"):
            # a file tool's text can arrive before the path that names the call
            keys += ("content",)
        # the whole call, not its first line: the JSON can be spread over several
        # patch_many has a path per patch: the first stays, as in the finished line
        args: dict[str, str] = {}
        for key, value in _NATIVE_ARG_RE.findall(tool_body):
            args.setdefault(key, value)
        raw = next((args[key] for key in keys if args.get(key)), "")
        summary = ""
        if raw:
            with contextlib.suppress(ValueError):
                summary = json.loads(f'"{raw}"')
            summary = summary or raw
            summary = summary.strip().split("\n")[0]
        if summary:
            summary = summary if len(summary) <= 55 else summary[:54] + "…"
            return f"▶ {tool_name}: {summary}…"
        return f"▶ {tool_name}…"
    m = re.match(r"^`{3,}(\S+)(?:\s+(.+?))?[ \t]*$", first_line)
    if not m:
        return "▶ tool…"
    full_lang, path = m.group(1), m.group(2)
    tool_name = full_lang.split(" ")[0]
    if path:
        summary = path if len(path) <= 55 else path[:54] + "…"
        return f"▶ {tool_name}: {summary}…"
    return f"▶ {tool_name}…"


def _streaming_all_segments(buffer: str) -> list[tuple[str, str]]:
    """Split *buffer* into (kind, text) pairs for the streaming preview.

    Kinds: ``"thinking"``, ``"tool_call"``, ``"prose"``.
    Empty/whitespace segments are omitted.
    """
    out: list[tuple[str, str]] = []
    for is_think, text in _split_thinking(buffer):
        if is_think:
            if text.strip():
                out.append(("thinking", text))
        else:
            # Native JSON owns its contents, including XML/fence examples.
            for is_native, native_part in _split_streaming_native_tool_calls(text):
                if is_native:
                    out.append(("tool_call", native_part))
                    continue
                # XML bodies likewise own nested Markdown examples, just as
                # they do in finalized rendering. The XML scanner itself skips
                # openers quoted inside earlier Markdown literal regions.
                for is_xml, xml_part in _split_streaming_xml_tool_calls(native_part):
                    if is_xml:
                        out.append(("tool_call", xml_part))
                        continue
                    for is_call, part in _split_streaming_markdown_tool_calls(xml_part):
                        if part.strip():
                            out.append(("tool_call" if is_call else "prose", part))
    return out


def _preview_segments(buffer: str) -> list[tuple[str, str]]:
    # As in the final transcript, recognize tool calls before folding drafts.
    segments = _streaming_all_segments(buffer)
    out = []
    for i, (kind, text) in enumerate(segments):
        if kind != "tool_call":
            live = i == len(segments) - 1 and buffer.rstrip().endswith(text.rstrip())
            text = _display_reply(text, streaming=live, reasoning=kind == "thinking")
        if text.strip():
            out.append((kind, text))
    return out


def _native_call_spans(
    text: str, *, streaming: bool = False
) -> Generator[tuple[int, int], None, None]:
    """Native JSON spans, including pretty-printed/partial objects."""
    pos = 0
    while match := _LITERAL_OR_THINK_RE.search(text, pos):
        if match.group("thinking"):
            closed = _THINK_RE.match(text, match.start())
            pos = closed.end() if closed else len(text)
            continue
        if not match.group("native"):
            pos = _literal_region_end(text, match)
            continue
        end = find_json_end(text, match.end())
        pos = end if end is not None else len(text)
        if end is not None or streaming:
            yield match.start(), pos


def _split_streaming_native_tool_calls(text: str) -> list[tuple[bool, str]]:
    """Keep an entire native payload together, even before the JSON closes."""
    out: list[tuple[bool, str]] = []
    last = 0
    for start, end in _native_call_spans(text, streaming=True):
        if text[last:start].strip():
            out.append((False, text[last:start]))
        out.append((True, text[start:end]))
        last = end
    if text[last:].strip() or not out:
        out.append((False, text[last:]))
    return out


def _split_streaming_xml_tool_calls(text: str) -> list[tuple[bool, str]]:
    """Protect closed and still-streaming XML tool bodies."""
    out: list[tuple[bool, str]] = []
    last = 0
    for start, end in _xml_call_spans(text, streaming=True):
        if text[last:start].strip():
            out.append((False, text[last:start]))
        out.append((True, text[start:end]))
        last = end
    if text[last:].strip() or not out:
        out.append((False, text[last:]))
    return out


_NATIVE_ARG_RE = re.compile(
    r'"(command|code|path|file|content)"\s*:\s*"((?:[^"\\]|\\.)*)'
)


def _xml_call_spans(
    text: str, *, streaming: bool = False
) -> Generator[tuple[int, int], None, None]:
    """XML calls outside earlier native payloads and Markdown examples."""
    pos = 0
    while match := _LITERAL_OR_THINK_RE.search(text, pos):
        if match.group("thinking"):
            closed = _THINK_RE.match(text, match.start())
            pos = closed.end() if closed else len(text)
            continue
        pos = _literal_region_end(text, match)
        if match.group("xml") and (
            streaming or _XML_TOOLUSE_RE.match(text, match.start())
        ):
            yield match.start(), pos


def _split_xml_tool_calls(content: str) -> list[tuple[bool, str]]:
    """Split content into (is_tool, segment) pairs for XML-format tool-call blocks."""
    segments: list[tuple[bool, str]] = []
    last_end = 0
    for start, end in _xml_call_spans(content):
        before = content[last_end:start]
        if before.strip():
            segments.append((False, before))
        segments.append((True, content[start:end]))
        last_end = end
    tail = content[last_end:]
    if tail.strip():
        segments.append((False, tail))
    return segments or [(False, content)]


def _markdown_tool_renderable(segment: str) -> tuple[str, str, str]:
    """Parse a markdown tool codeblock into (title, code, lang) for a Collapsible."""
    from ..codeblock import Codeblock

    cb = Codeblock.from_markdown(segment)
    tool_name, _, path = (cb.lang or "tool").partition(" ")
    return _tool_renderable(tool_name, path.strip() or None, cb.content)


def _xml_tool_renderables(segment: str) -> list[tuple[str, str, str]]:
    """Parse an XML tool-call block into (title, code, lang) tuples, one per invoke."""
    from ..tools.base import ToolUse as _ToolUse

    tool_uses = list(_ToolUse._iter_from_xml(segment))
    if not tool_uses:
        return [("▶ tool", segment, "xml")]
    return [
        _tool_renderable(tu.tool, tu.args[0] if tu.args else None, tu.content or "")
        for tu in tool_uses
    ]


def _split_all_tool_calls(text: str) -> list[tuple[bool, str, str]]:
    """Split *text* on all three tool-call formats in priority order.

    Returns ``(is_tool, fmt, segment)`` triples where ``fmt`` is ``"tool"``,
    ``"xml"``, ``"markdown"``, or ``"prose"``.  Non-tool prose from each
    parser is fed into the next parser, so mixed-format segments are handled
    correctly: e.g. a segment that contains both ``@tool`` calls and XML
    ``<function_calls>`` blocks renders all of them as collapsibles.
    """
    out: list[tuple[bool, str, str]] = []
    for is_t, seg1 in _split_tool_calls(text):
        if is_t:
            out.append((True, "tool", seg1))
        else:
            for is_x, seg2 in _split_xml_tool_calls(seg1):
                if is_x:
                    out.append((True, "xml", seg2))
                else:
                    for is_m, seg3 in _split_markdown_tool_calls(seg2):
                        if is_m:
                            out.append((True, "markdown", seg3))
                        elif seg3.strip():
                            out.append((False, "prose", seg3))
    return out or [(False, "prose", text)]


def _has_tool_calls(text: str) -> bool:
    """Return True if *text* contains any tool call in any supported format."""
    if _TOOL_CALL_RE.search(text) or _XML_TOOLUSE_RE.search(text):
        return True
    return any(is_tool for is_tool, _ in _split_markdown_tool_calls(text))


def _role_color_hex(role: str) -> str | None:
    """Configured ``[agent]``/``[user]`` color as hex, or None for the theme's."""
    return color_to_hex(configured_role_color(role))


def _apply_role_color(widget: Widget, role: str) -> None:
    """Color a message's role label and left border with the configured color."""
    if color := _role_color_hex(role):
        widget.styles.border_left = ("thick", color)
        widget.query_one(".role").styles.color = color


async def _after_refresh(widget: Widget) -> None:
    done: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def finish() -> None:
        if not done.done():
            done.set_result(None)

    widget.call_after_refresh(finish)
    await done


async def _rendered(widget: Widget, markdowns: Sequence[Awaitable[object]]) -> None:
    """Wait for Markdown widgets to render, then for the widget's height to
    settle: nested blocks (list items, tables) build their children later.

    Ends early if the widget is removed, e.g. by a redraw of the chat: what it
    waits for never comes then, and later messages would stay hidden meanwhile.
    """
    rendered = asyncio.gather(*markdowns)

    async def settled() -> None:
        await rendered
        height = -1
        while widget.outer_size.height != height:
            height = widget.outer_size.height
            await _after_refresh(widget)

    waiting = asyncio.create_task(settled())
    try:
        while widget.is_attached and not waiting.done():
            await asyncio.wait([waiting], timeout=0.05)
    finally:
        waiting.cancel()
        rendered.cancel()


def _stage(widget: Widget) -> None:
    """Keep a widget out of view (and out of the layout) until revealed.

    Not ``position: absolute``: an absolute child still counts towards its
    parent's auto height, reserving blank space.
    """
    widget.display = False


def _unstage(widget: Widget) -> None:
    widget.display = True


class ChatScroll(VerticalScroll):
    """The chat's scroll area, anchored at the bottom.

    Works around Textual (8.2) placing an anchored container's content for
    its previous height for one frame when the container resizes: the
    compositor reads ``container_size`` before updating it. When the input
    box shrinks (a multi-line prompt was sent), the chat grows and would
    show a blank band at the bottom for a frame. ``arrange()`` already
    receives the new size, so ``container_size`` reports that.

    Messages far out of view are left out of the screen's layout. Textual
    otherwise places every widget of every message again at each change, which
    in a long chat blocks typing for over 100 ms per streamed update. Their
    heights still count, so the scroll range is that of the whole chat.
    """

    _arranged_height: int | None = None
    # the messages left out of the last layout
    _left_out: frozenset[Widget] = frozenset()
    _place_all = False

    def arrange(self, size: Size, optimal: bool = False) -> DockArrangeResult:
        result = super().arrange(size, optimal)
        if optimal:
            return result
        self._arranged_height = size.height
        if self._place_all:
            return result
        # one more screenful each way: a scroll position may still be adjusted
        # to the new layout after this
        top = self.scroll_offset.y
        # is_anchored stays true while the user has scrolled up
        if self._anchored and not self._anchor_released:
            top = result.total_region.bottom - size.height
        near = Region(0, top - size.height, size.width, 3 * size.height)
        placements = result.get_visible_placements(near)
        if len(placements) == len(result.placements):
            self._left_out = frozenset()
            return result
        # Textual takes the focus from a widget that leaves the layout
        focused = self.screen.focused
        if focused is not None and self in focused.ancestors:
            message = self._message_of(focused)
            if all(placement.widget is not message for placement in placements):
                placements += [p for p in result.placements if p.widget is message]
        self._left_out = frozenset(result.widgets).difference(
            placement.widget for placement in placements
        )
        # with the spatial map of all messages: the total height comes from it
        return replace(result, placements=placements, _spatial_map=result.spatial_map)

    def _message_of(self, widget: Widget) -> Widget | None:
        """The direct child that ``widget`` is in, or is."""
        for node in widget.ancestors_with_self:
            if node.parent is self:
                return cast(Widget, node)
        return None

    def leaves_out(self, widget: Widget) -> bool:
        return bool(self._left_out) and self._message_of(widget) in self._left_out

    @contextlib.contextmanager
    def placing_all(self) -> Generator[None, None, None]:
        self._place_all = True
        try:
            yield
        finally:
            self._place_all = False

    @property
    def container_size(self) -> Size:
        size = self._container_size
        if self._arranged_height is None:
            return size
        # arranged inside the scrollbars; container_size includes them
        return Size(size.width, self._arranged_height + self.scrollbar_size_horizontal)


class ChatScreen(Screen):
    """The main screen. It also knows where the messages are that ChatScroll
    leaves out of the layout, e.g. to scroll to one or to copy a selection."""

    _whole_map: "CompositorMap | None" = None

    def _refresh_layout(self, size: Size | None = None, scroll: bool = False) -> None:
        self._whole_map = None
        super()._refresh_layout(size, scroll)

    def find_widget(self, widget: Widget) -> "MapGeometry":
        try:
            return super().find_widget(widget)
        except NoWidget:
            chat = next(
                (n for n in widget.ancestors if isinstance(n, ChatScroll)), None
            )
            if chat is None or not chat.leaves_out(widget):
                raise
            if self._whole_map is None:
                with chat.placing_all():
                    self._whole_map, _ = self._compositor._arrange_root(
                        self, self._compositor.size, visible_only=False
                    )
            if widget not in self._whole_map:
                raise
            return self._whole_map[widget]


def _keep_line_breaks(tokens: list[Token]) -> list[Token]:
    """Show the line breaks the user typed or pasted; Markdown joins the lines."""
    for token in tokens:
        for child in token.children or ():
            if child.type == "softbreak":
                child.type = "hardbreak"
    return tokens


_LIST_ITEM = re.compile(r" {0,3}(?:[-*+]|\d{1,9}[.)])[ \t]+\S")
_FENCE = re.compile(r"\s*(`{3,}|~{3,})(.*)")


def _end_lists(src: str) -> str:
    """Give a line typed directly after a list its own paragraph.

    Markdown reads an unindented line there as part of the last item.
    """
    lines: list[str] = []
    fence = ""
    in_list = False
    for line in src.split("\n"):
        if match := _FENCE.match(line):
            mark = match.group(1)
            if not fence:
                fence = mark
            elif mark.startswith(fence) and not match.group(2).strip():
                fence = ""
            in_list = False
        elif not fence:
            if _LIST_ITEM.match(line):
                in_list = True
            elif not line.strip():
                in_list = False
            elif in_list and not line[0].isspace():
                lines.append("")
                in_list = False
        lines.append(line)
    return "\n".join(lines)


class _UserMarkdownIt(MarkdownIt):
    def parse(self, src, env=None):
        return _keep_line_breaks(super().parse(_end_lists(src), env))


# Neither Textual nor Rich draws HTML: "replace <name>" would lose its `<name>`, and
# an unfenced `<Button>` its whole block. Read it as the text it is instead.
_HTML_AS_TEXT = {"html": False}


def _parser() -> MarkdownIt:
    return MarkdownIt("gfm-like", _HTML_AS_TEXT)  # what Textual's Markdown uses


def _user_parser() -> MarkdownIt:
    return _UserMarkdownIt("gfm-like", _HTML_AS_TEXT)


def _rich_markdown(content: str) -> RichMarkdown:
    markdown = RichMarkdown("")
    markdown.markup = content
    # the parser Rich uses, except for HTML
    parser = MarkdownIt("commonmark", _HTML_AS_TEXT).enable(["strikethrough", "table"])
    markdown.parsed = parser.parse(content)
    return markdown


def _user_rich_markdown(content: str) -> RichMarkdown:
    markdown = _rich_markdown(_end_lists(content))
    _keep_line_breaks(markdown.parsed)
    return markdown


def _mark_ends(blocks: Iterable[MarkdownBlock]) -> Iterator[MarkdownBlock]:
    """Give the first and the last of the blocks, at each level, a class.

    For the stylesheet, instead of ``:first-child`` and ``:last-child``: with
    those, Textual styles all blocks of a message again whenever one is added.
    """
    previous: MarkdownBlock | None = None
    for block in blocks:
        block._blocks[:] = _mark_ends(block._blocks)
        if previous is None:
            block.add_class("first-block", update=False)
        else:
            yield previous
        previous = block
    if previous is not None:
        previous.add_class("last-block", update=False)
        yield previous


# blocks that a hidden ChatMarkdown mounts before it lets keys and frames through
MARKDOWN_PIECE = 10


class ChatMarkdown(Markdown):
    """Markdown that tells when its first render is done.

    Textual parses Markdown off-thread and mounts its blocks later, so a new
    Markdown widget shows blank space for a frame or more. Live chat widgets
    stay hidden until theirs have rendered (see GptmeApp._mount_in_chat).
    """

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("parser_factory", _parser)
        super().__init__(*args, **kwargs)
        self.rendered = asyncio.Event()

    def update(self, markdown: str) -> AwaitComplete:
        """Render the text. The first time, a few blocks at a time.

        Textual mounts up to 200 blocks in one go and draws no frame until all
        are styled. At the end of a long answer, when the finished message
        replaces the streamed one, typed keys waited about a second for it.
        Hidden live messages can yield frames between pieces. History messages
        are already visible, so batch their frames until all blocks are mounted.
        """
        if self.children:
            return super().update(markdown)
        self._theme = self.app.theme
        self._markdown = markdown
        parser = (self._parser_factory or partial(MarkdownIt, "gfm-like"))()

        async def render() -> None:
            async with self.lock:
                tokens = await asyncio.to_thread(parser.parse, markdown)
                if self.children:  # from an update just before this one
                    await self.remove_children()
                blocks = self._parse_markdown(tokens)
                visible = all(node.display for node in self.ancestors_with_self)
                with self.app.batch_update() if visible else contextlib.nullcontext():
                    while piece := list(islice(blocks, MARKDOWN_PIECE)):
                        await self.mount_all(piece)
                        await asyncio.sleep(0)
                # cached when read; an update just before this one has read it
                self._table_of_contents = None
            lines = markdown.splitlines()
            self._last_parsed_line = len(lines) - (1 if lines and lines[-1] else 0)
            self.post_message(
                Markdown.TableOfContentsUpdated(
                    self, self.table_of_contents
                ).set_sender(self)
            )

        return AwaitComplete(render())

    def _parse_markdown(self, tokens: Iterable[Token]) -> Iterable[MarkdownBlock]:
        return _mark_ends(super()._parse_markdown(tokens))

    def on_markdown_table_of_contents_updated(
        self, event: Markdown.TableOfContentsUpdated
    ) -> None:
        # posted when an update (the first one included) has mounted its blocks
        if event.markdown is self:
            self.rendered.set()


class UserMessage(Vertical):
    """A user message, rendered with a distinct border."""

    def __init__(self, content: str, queued: bool = False):
        super().__init__(classes="message user" + (" queued" if queued else ""))
        self.content = content.strip()

    def compose(self) -> ComposeResult:
        label = _role_label("user")
        if "queued" in self.classes:
            label += " (queued)"
        yield Static(Text(label), classes="role")
        yield ChatMarkdown(self.content, parser_factory=_user_parser)

    def on_mount(self) -> None:
        _apply_role_color(self, "user")


def _highlight(code: str, lang: str) -> Text:
    """Syntax-highlight a snippet into one line of styled text."""
    text = Syntax(code, lang, theme="ansi_dark", word_wrap=True).highlight(code)
    text.rstrip()
    return text


_TITLE_RE = re.compile(r"([\w.-]+): (.*)", re.DOTALL)


def _tool_title(title: str, lang: str, highlight: bool, marker: bool = True) -> Text:
    """Tool-call title ``▶ tool: first line`` with the code highlighted.

    Collapsible draws its own ▶, so ``marker=False`` drops ours.
    """
    bare = title.removeprefix("▶ ")
    prefix = "▶ " if marker and bare != title else ""
    m = _TITLE_RE.fullmatch(bare)
    if not highlight or not m:
        return Text(prefix + bare)
    text = Text(prefix)
    text.append(f"{m.group(1)}:")
    text.append(" ")
    text.append_text(_highlight(m.group(2), lang))
    return text


def _summary_title(summary: str, highlight: bool) -> Text:
    """Output summary with `inline code` spans highlighted as shell."""
    parts = summary.split("`")
    if not highlight or len(parts) < 3:
        return Text(summary)
    text = Text()
    for i, part in enumerate(parts):
        # odd parts sit between backticks; an unmatched last one stays plain
        if i % 2 and i < len(parts) - 1:
            text.append_text(_highlight(part, "bash"))
        else:
            text.append(part)
    return text


class AssistantMessage(Vertical):
    """A completed assistant message, rendered as markdown."""

    def __init__(
        self, content: str, show_thinking: bool = False, highlight: bool = True
    ):
        super().__init__(classes="message assistant")
        self.content = content.strip()
        self.show_thinking = show_thinking
        self.highlight = highlight
        # under each tool call, where its results go in a grouped turn
        self.result_slots: list[CallResults] = []
        # (call index, message) of the results placed there
        self.results: list[tuple[int, Message]] = []
        self._call_ids: list[str | None] | None = None  # of the executed calls
        self._body = self._build_body()

    def on_mount(self) -> None:
        _apply_role_color(self, "assistant")

    def compose(self) -> ComposeResult:
        yield Static(Text(_role_label("assistant")), classes="role")
        yield from self._body

    def call_slot(
        self, call: int | None, call_id: str | None, tool_format: ToolFormat
    ) -> "CallResults | None":
        """Where results of one of the message's tool calls go: the call's
        index (execute_msg's), else its ID (logs from before the index), if
        the calls shown are the ones executed."""
        if self._call_ids is None:
            uses = ToolUse.iter_from_content(
                self.content, tool_format_override=tool_format
            )
            self._call_ids = [use.call_id for use in uses]
        ids = self._call_ids
        # tool-format calls mixed with markdown blocks are executed markdown
        # first, not in the order shown: no telling which call is which
        mixed = None in ids and any(ids)
        if mixed or len(ids) != len(self.result_slots):
            return None
        if call is None and call_id is not None and call_id in ids:
            call = ids.index(call_id)
        if call is not None and 0 <= call < len(self.result_slots):
            return self.result_slots[call]
        return None

    def _build_body(self) -> list[Widget]:
        # Split the original just like call_slot; fold only display text.
        think_segs = _split_thinking(self.content)
        has_thinking = any(is_think for is_think, _ in think_segs)
        has_tool_calls = any(
            not is_think and _has_tool_calls(text) for is_think, text in think_segs
        )

        if not has_thinking and not has_tool_calls:
            self.add_class("has-text")
            return [ChatMarkdown(_display_reply(self.content))]

        parts: list[tuple[str, Widget]] = []
        for is_think, text in think_segs:
            if is_think:
                thinking = Collapsible(
                    ChatMarkdown(_display_reply(text, reasoning=True)),
                    title="Thinking",
                    collapsed=not self.show_thinking,
                    classes="thinking-block",
                )
                parts.append(("thinking", thinking))
                continue
            for is_tool, fmt, seg in _split_all_tool_calls(text):
                if not is_tool:
                    if (prose := _display_reply(seg)).strip():
                        parts.append(("prose", ChatMarkdown(prose)))
                    continue
                if fmt == "xml":
                    renderables = list(_xml_tool_renderables(seg))
                elif fmt == "tool":
                    renderables = [_tool_call_renderable(seg)]
                else:  # markdown
                    renderables = [_markdown_tool_renderable(seg)]
                for title, code, lang in renderables:
                    call = Collapsible(
                        Static(Syntax(code, lang, theme="ansi_dark", word_wrap=True)),
                        title=_tool_title(title, lang, self.highlight, marker=False),  # type: ignore[arg-type]
                        collapsed=True,
                        classes="tool-call-block",
                    )
                    parts.append(("tool", call))
        kinds = [kind for kind, _ in parts]
        # a later step that says something is set apart from the tool steps
        self.set_class("prose" in kinds, "has-text")
        body: list[Widget] = []
        for index, (kind, widget) in enumerate(parts):
            for cls in _prose_gaps(kinds, index):
                widget.add_class(cls)
            body.append(widget)
            if kind == "tool":
                slot = CallResults()
                self.result_slots.append(slot)
                body.append(slot)
        return body


class CallResults(Vertical):
    """A tool call's results, under the call in a grouped turn (empty and
    zero height otherwise)."""

    def __init__(self) -> None:
        super().__init__(classes="call-results")
        # placed before the slot was mounted (e.g. while loading history)
        self.pending: list[Widget] = []

    def compose(self) -> ComposeResult:
        yield from self.pending


def _prose_gaps(kinds: list[str], index: int) -> list[str]:
    """Space between the agent's own text and tool lines in a step, so the
    text stands out: a blank line between a tool call and text after it, and
    between text and a tool call after it. Thinking directly above the text
    needs none (see also ``.turn-step.has-text``)."""
    if kinds[index] != "prose":
        return []
    gaps = []
    if index > 0 and kinds[index - 1] == "tool":
        gaps.append("prose-gap-above")
    if index + 1 < len(kinds) and kinds[index + 1] != "prose":
        gaps.append("prose-gap-below")
    return gaps


_SYSTEM_TAG_RE = re.compile(r"\A<(system(?:_\w+)?)>(.*)</\1>\Z", re.DOTALL)


def _system_display_text(content: str) -> str:
    """System message text for display, without a wrapping <system> or <system_*> tag.

    Hooks wrap notices (cwd changes, warnings) in tags meant for the model.
    """
    content = content.strip()
    m = _SYSTEM_TAG_RE.match(content)
    # a closer inside means siblings or nesting, not one wrapper: keep as written
    if m and f"</{m.group(1)}>" not in m.group(2):
        return m.group(2).strip()
    return content


class SystemMessage(Vertical):
    """A system/tool-output message, collapsed by default (like <details>).

    Short one-line messages are shown as-is; long lines get a bounded summary.
    """

    def __init__(
        self, content: str, highlight: bool = True, expanded: bool = False
    ) -> None:
        super().__init__(classes="message system")
        self.content = _system_display_text(content)
        self.highlight = highlight
        self.expanded = expanded

    def compose(self) -> ComposeResult:
        single_line = "\n" not in self.content
        if single_line and len(self.content) <= SUMMARY_MAXLEN:
            yield Static(
                _summary_title(self.content, self.highlight), classes="system-line"
            )
            return
        yield Collapsible(
            Static(Text(self.content))
            if single_line
            else ChatMarkdown(_drop_summary_line(self.content)),
            title=_summary_title(_summarize_result(self.content), self.highlight),  # type: ignore[arg-type]
            collapsed=not self.expanded,
        )


class _ContinuedMarkdownIt(MarkdownIt):
    """Parses the rest of a text whose start defined these link addresses."""

    def __init__(self, references: dict) -> None:
        super().__init__("gfm-like", _HTML_AS_TEXT)
        self._references = references

    def parse(self, src, env=None):
        # a copy: an address defined in src may still be coming in
        return super().parse(src, {"references": dict(self._references)})


class StreamProse(Vertical):
    """Streamed prose, double-buffered.

    Updating a Markdown widget in place re-parses it and rebuilds its blocks,
    which shows blank or half-built rows for a frame or more. Each update
    instead renders into a hidden widget that replaces the shown one in a
    single frame once ready; text arriving meanwhile is rendered next.

    Only the end of the text is rendered again: later lines can't change a
    block once the next one has begun, so finished blocks stay as they are.
    Rendering all of a long answer at each update blocks typing for seconds.
    """

    DEFAULT_CSS = "StreamProse { height: auto; }"

    def __init__(self, text: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._wanted = text
        self._finished = ""  # the start of the text, in widgets that stay
        self._references: dict = {}  # link addresses defined in it: "[1]: https://…"
        self._shown: ChatMarkdown | None = None  # the text after it
        self._pending: ChatMarkdown | None = None
        # the last of the widgets that stay, and the space its last block wants
        self._above: ChatMarkdown | None = None
        self._space_below = 0

    @property
    def text(self) -> str:
        """The latest text, whether shown yet or not."""
        return self._wanted

    @property
    def shown(self) -> bool:
        """Whether any of its text is on screen yet."""
        return self._shown is not None

    def on_mount(self) -> None:
        self._render_next()

    def set_text(self, text: str) -> None:
        self._wanted = text
        if self._pending is None and self.is_mounted:
            self._render_next()

    def _up_to_date(self) -> bool:
        return (
            self._shown is not None
            and self._finished + self._shown._markdown == self._wanted
        )

    def _first_open_block(self) -> tuple[int, int]:
        """Index of the first shown block that can still change, and where its
        text starts. (0, 0) when nothing is finished yet."""
        if self._shown is None or "\r" in self._shown._markdown:
            return 0, 0
        lines = self._shown._markdown.split("\n")
        blocks = self._shown.children
        for index in range(len(blocks) - 1, 0, -1):
            block = blocks[index]
            if not isinstance(block, MarkdownBlock):
                break
            line = block.source_range[0]
            # A last line that is still coming in may turn out to belong to the
            # block before: "*" starts a list, "**bold**" continues a paragraph
            if 0 < line < len(lines) - 1:
                return index, len("\n".join(lines[:line])) + 1
        return 0, 0

    def _render_next(self) -> None:
        if self._up_to_date():
            return
        keep = 0
        replaced = [child for child in self.children if isinstance(child, ChatMarkdown)]
        if self._shown is not None and self._wanted.startswith(
            self._finished + self._shown._markdown
        ):
            replaced = [self._shown]
            keep, start = self._first_open_block()
            finished = self._shown._markdown[:start]
            self._finished += finished
            if "]:" in finished:
                env = {"references": self._references}
                _parser().parse(finished, env)  # adds the new ones
        else:  # not a continuation: start over
            self._finished = ""
            self._references = {}
            self._above = None
        markdown = ChatMarkdown(
            self._wanted[len(self._finished) :],
            parser_factory=partial(_ContinuedMarkdownIt, dict(self._references)),
            classes="continues" if self._finished else None,
        )
        _stage(markdown)
        self._pending = markdown
        self.mount(markdown)
        task = asyncio.create_task(self._swap_in(markdown, replaced, keep))
        # held by the app (asyncio keeps only weak references to tasks), which
        # also lets GptmeApp.wait_rendered() wait for it
        tasks: set[asyncio.Task] | None = getattr(self.app, "_render_tasks", None)
        if tasks is not None:
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    async def _swap_in(
        self, markdown: ChatMarkdown, replaced: list[ChatMarkdown], keep: int
    ) -> None:
        """Show ``markdown`` instead of ``replaced``, or, with ``keep``, instead
        of what follows the first ``keep`` blocks of the one shown."""
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                _rendered(markdown, [markdown.rendered.wait()]), REVEAL_TIMEOUT
            )
        if not self.is_attached:
            return
        with self.app.batch_update():
            _unstage(markdown)
            if keep and self._shown is not None:
                blocks = list(self._shown.children)
                last = blocks[keep - 1]
                # The last block that stays gets no space of its own below it:
                # how much there is depends on the block that follows (below)
                top, right, bottom, left = last.styles.margin
                last.styles.margin = (top, right, 0, left)
                self._above, self._space_below = self._shown, bottom
                for block in blocks[keep:]:
                    block.display = False
                    block.remove()
            elif replaced:
                for old in replaced:
                    old.remove()
            elif isinstance(self.parent, StreamingMessage):
                # first text: replaces the "Generating…" line in this frame
                self.parent._sync_body(shown=True)
            if self._above is not None and markdown.children:
                # two blocks are as far apart as the larger of their margins
                top = markdown.children[0].styles.margin.top
                self._above.styles.margin = (0, 0, max(0, self._space_below - top), 0)
        self._shown, self._pending = markdown, None
        if not self._up_to_date():
            self._render_next()


class StreamingMessage(Vertical):
    """Live view of the assistant response while tokens stream in."""

    def __init__(self, show_thinking: bool = True) -> None:
        super().__init__(classes="message assistant streaming")
        self._buffer = ""
        self.show_thinking = show_thinking
        self._body = Static(Text("Generating…"), classes="progress-placeholder")
        # Keep one row per thinking/prose segment, in final-render order.
        # Prose segments use Markdown widgets so heights match AssistantMessage at finalize.
        self._segments: list[Static | StreamProse] = []

    def on_mount(self) -> None:
        _apply_role_color(self, "assistant")
        if self._buffer:  # tokens that arrived before it was mounted
            # Replay once mounted (is_mounted is still False in this handler).
            # call_later runs right after this handler, in our own queue, so
            # pilot.pause()/wait_for_idle covers it. call_after_refresh waits
            # on the screen's next refresh, which under load can land after
            # the stream is already expected to carry its has-text class.
            self.call_later(self._update_hidden_segments)

    def compose(self) -> ComposeResult:
        yield Static(Text(_role_label("assistant")), classes="role")
        yield self._body

    def _visible(self) -> str:
        return self._buffer if self.show_thinking else _strip_thinking(self._buffer)

    def _update_hidden_segments(self) -> None:
        if not self.is_mounted:
            return
        segments = _preview_segments(self._buffer)
        if self.show_thinking and not any(kind == "tool_call" for kind, _ in segments):
            # Body mode is safe only without tool payloads. Showing reasoning
            # must not also expand a large native JSON or file-writing call.
            content = _display_reply(self._buffer, streaming=True).strip()
            if self._body.content != Text(content or "Generating…"):
                self._body.update(Text(content or "Generating…"))
            self._body.display = True
            # as in segment mode (_space_prose), so the finished message's
            # spacing matches
            self.set_class(
                any(kind == "prose" and text.strip() for kind, text in segments),
                "has-text",
            )
            with self.app.batch_update():
                for row in self._segments:
                    row.display = False
            return
        # Segment mode: collapse thinking into stubs; the body ("Generating…")
        # stays until a row is on screen (after the loop), so it never shrinks
        with self.app.batch_update():
            for index, (kind, text) in enumerate(segments):
                if index == len(self._segments):
                    # Use Markdown for prose so heights match AssistantMessage at finalize.
                    new_row: Static | StreamProse
                    if kind == "prose":
                        new_row = StreamProse(text.strip(), classes="stream-prose")
                    else:
                        css = "thinking-stub" if kind == "thinking" else "tool-stub"
                        new_row = Static(classes=css)
                    self._segments.append(new_row)
                    self.mount(new_row)
                row = self._segments[index]
                # If the kind changed (e.g. prose→thinking during streaming),
                # the existing widget type may not match. Replace it in place.
                needs_markdown = kind == "prose"
                type_ok = (needs_markdown and isinstance(row, StreamProse)) or (
                    not needs_markdown and isinstance(row, Static)
                )
                if not type_ok:
                    if needs_markdown:
                        replacement: Static | StreamProse = StreamProse(
                            text.strip(), classes="stream-prose"
                        )
                    else:
                        css = "thinking-stub" if kind == "thinking" else "tool-stub"
                        replacement = Static(classes=css)
                    row.remove()
                    anchor = self._segments[index - 1] if index > 0 else self._body
                    self.mount(replacement, after=anchor)
                    self._segments[index] = replacement
                    row = replacement
                row.set_class(kind == "thinking", "thinking-stub")
                row.set_class(kind == "tool_call", "tool-stub")
                row.set_class(kind == "prose", "stream-prose")
                if kind == "thinking":
                    assert isinstance(row, Static)
                    n = len(text.splitlines())
                    label = (
                        text
                        if self.show_thinking
                        else f"▸ Thinking ({n} line{'s' if n != 1 else ''})"
                    )
                    if row.content != (value := Text(label, style="dim")):
                        row.update(value)
                elif kind == "tool_call":
                    assert isinstance(row, Static)
                    if row.content != (
                        value := Text(_streaming_tool_stub(text), style="dim")
                    ):
                        row.update(value)
                else:
                    # Prose: Markdown renders the same as in AssistantMessage
                    if isinstance(row, StreamProse):
                        row.set_text(text.strip())
                    else:
                        row.update(Text(text.strip()))
            # Reuse existing rows; hide any the parser no longer emits.
            for index, row in enumerate(self._segments):
                row.display = index < len(segments)
            self._space_prose(segments)
            self._sync_body()

    def _space_prose(self, segments: list[tuple[str, str]]) -> None:
        """The same space around prose as the finished message gets
        (AssistantMessage), so replacing the stream doesn't move anything."""
        # whitespace-only prose isn't shown in the finished message
        shown = [
            (index, "tool" if kind == "tool_call" else kind)
            for index, (kind, text) in enumerate(segments)
            if kind != "prose" or text.strip()
        ]
        kinds = [kind for _, kind in shown]
        gaps = {
            index: _prose_gaps(kinds, position)
            for position, (index, _) in enumerate(shown)
        }
        self.set_class("prose" in kinds, "has-text")
        for index, row in enumerate(self._segments[: len(segments)]):
            row.set_class("prose-gap-above" in gaps.get(index, []), "prose-gap-above")
            row.set_class("prose-gap-below" in gaps.get(index, []), "prose-gap-below")

    def _sync_body(self, shown: bool = False) -> None:
        """Show the body ("Generating…") until a segment row is on screen."""
        segments = _preview_segments(self._buffer)
        if self.show_thinking and not any(kind == "tool_call" for kind, _ in segments):
            return  # body mode: the body shows the stream itself
        rows = self._segments[: len(segments)]
        shown = shown or any(
            row.shown if isinstance(row, StreamProse) else True for row in rows
        )
        self._body.display = not shown

    def _refresh_thinking_display(self) -> None:
        """Sync widget visibility after show_thinking changes mid-stream."""
        self._update_hidden_segments()

    def append_token(self, token: str) -> None:
        self._buffer += token
        self._update_hidden_segments()

    def set_thinking(self, is_thinking: bool) -> None:
        """Update the placeholder when the model transitions in/out of thinking."""
        if not self._visible().strip():
            label = "Thinking…" if is_thinking else "Generating…"
            self._body.update(Text(label))


@dataclass
class _RunningTool:
    """A tool call in progress, for the running-tool line."""

    tool: str
    summary: str  # the command/args, one line
    started: float  # time.monotonic()
    # (seconds, what happens then): e.g. shell moving to the background
    limit: tuple[float, str] | None = None

    @classmethod
    def from_tool_use(cls, tool_use: ToolUse) -> "_RunningTool":
        content = tool_use.content or ""
        if not content and tool_use.kwargs:
            runs = "command" if tool_use.tool in _COMMAND_TOOLS else "code"
            content = tool_use.kwargs.get(runs) or " ".join(
                str(v) for v in tool_use.kwargs.values()
            )
        if not content and tool_use.args:
            content = " ".join(tool_use.args)
        return cls(
            tool=tool_use.tool,
            summary=_first_line(content),
            started=time.monotonic(),
            limit=_tool_limit(tool_use),
        )

    def render(self) -> Text:
        """One line, so the status line, its finished form and the stream
        that replaces it are all the same height (no jump when they swap).
        Timing first: a long command is cut short, not the timing."""
        elapsed = time.monotonic() - self.started
        text = Text(no_wrap=True, overflow="ellipsis")
        text.append(f"Running {self.tool}", style="bold")
        text.append(f" · {_duration(elapsed)}", style="dim")
        if self.limit:
            seconds, what = self.limit
            left = max(0.0, math.ceil(seconds - elapsed))
            text.append(f" · {what} in {_duration(left)}", style="dim")
        if self.summary:
            text.append(f"  {self.summary}")
        return text

    def render_waiting(self) -> Text:
        """As render(), while the confirmation dialog is open."""
        text = Text(no_wrap=True, overflow="ellipsis")
        text.append(f"Waiting for your approval to run {self.tool}", style="bold")
        if self.summary:
            text.append(f"  {self.summary}")
        return text

    def render_finished(self, verb: str = "Ran") -> Text:
        """As render(), once done."""
        text = Text(no_wrap=True, overflow="ellipsis")
        text.append(f"{verb} {self.tool}", style="bold")
        text.append(f" · {_duration(time.monotonic() - self.started)}", style="dim")
        if self.summary:
            text.append(f"  {self.summary}")
        return text


def _first_line(content: str, maxlen: int = 100) -> str:
    """First line of a command, truncated, noting any further lines."""
    lines = content.strip().splitlines()
    if not lines:
        return ""
    first = lines[0] if len(lines[0]) <= maxlen else lines[0][: maxlen - 1] + "…"
    return first + (f" (+{len(lines) - 1} lines)" if len(lines) > 1 else "")


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _tool_limit(tool_use: ToolUse) -> tuple[float, str] | None:
    """When a running tool call stops waiting, if known (shell only)."""
    if tool_use.tool != "shell":
        return None
    if tool_use.kwargs and str(tool_use.kwargs.get("background", "")).lower() in (
        "true",
        "1",
    ):
        return None
    from ..tools.shell import _get_foreground_timeout, _get_timeout

    foreground = _get_foreground_timeout() if os.name == "posix" else None
    if foreground:
        return foreground, "moves to background"
    if timeout := _get_timeout():
        return timeout, "times out"
    return None


class ToolPlaceholder(Vertical):
    """Transient widget shown in the chat while a tool is running."""

    def __init__(self) -> None:
        super().__init__(classes="message system tool-placeholder")
        self._body = Static(Text("Running tool…"), classes="progress-placeholder")
        self.finished = False  # its tools have run

    def compose(self) -> ComposeResult:
        yield Static(Text("Tool"), classes="role")
        yield self._body

    def set_tool(self, tool_name: str) -> None:
        self._body.update(Text(f"Running {tool_name}…"))

    def set_running(self, text: Text) -> None:
        self._body.update(text)

    def set_finished(self, text: Text) -> None:
        self.finished = True
        self._body.update(text)


class InfoMessage(Static):
    """Dim informational line (help text, errors, hints)."""

    def __init__(self, content: str, error: bool = False):
        super().__init__(Text(content), classes="info" + (" error" if error else ""))


class CostMessage(Static):
    """Dim per-message cost line rendered by the Textual TUI."""

    def __init__(self, content: str):
        super().__init__(Text(content, style="dim"), classes="cost")


class BouncingError(Static):
    """An opt-in error line that briefly draws attention to recovery hints."""

    DEFAULT_CSS = """
    BouncingError {
        border-left: tall $error;
        color: $error;
        padding: 0 1;
    }
    """

    def __init__(self, content: str):
        super().__init__(Text(content), classes="info error")
        self.error_text = content

    def on_mount(self) -> None:
        self.styles.animate("background", "#ff6600", duration=0.1)
        self.set_timer(
            0.1,
            lambda: self.styles.animate("background", "transparent", duration=0.2),
        )
        self.styles.animate("opacity", 0.7, duration=0.06)
        self.set_timer(
            0.06,
            lambda: self.styles.animate("opacity", 1.0, duration=0.18),
        )
        self.set_timer(0.3, self._show_recovery)

    def _show_recovery(self) -> None:
        self.update(
            Text.from_markup(
                f"{markup_escape(self.error_text)}\n[dim]Recovery:[/dim] edit the command and resubmit, "
                "or retry the action."
            )
        )


class WatchBurst(Vertical):
    """Events one watch delivered together: one row, expanding to all of them."""

    def __init__(
        self, first: Message, highlight: bool = True, expanded: bool = False
    ) -> None:
        super().__init__(classes="message system")
        self.events = [first]
        self.highlight = highlight
        self._body = Static(self._text())
        self._row = Collapsible(self._body, title=self._title(), collapsed=not expanded)

    def compose(self) -> ComposeResult:
        yield self._row

    def add_event(self, msg: Message) -> None:
        self.events.append(msg)
        self._row.title = self._title()
        self._body.update(self._text())

    def _title(self) -> str:
        title = _watch_burst_title(self.events[0], len(self.events))
        return _summary_title(title, self.highlight)  # type: ignore[return-value]

    def _text(self) -> Text:
        # plain text: event lines come from a command, not from the agent
        return Text("\n".join(f"• {_watch_event_text(e)}" for e in self.events))


def renderables_for_message(
    msg: Message,
    expanded: bool = False,
    show_thinking: bool = True,
    highlight: bool = True,
) -> list:
    """Rich renderables for a message, for native-scrollback (inline) mode."""

    content = msg.content.strip()
    if msg.role == "user":
        return [
            Text(
                _role_label("user"),
                style=f"bold {configured_role_color('user') or 'green'}",
            ),
            Padding(_user_rich_markdown(content), (0, 0, 0, 2)),
            Text(),
        ]
    if msg.role == "assistant":
        color = configured_role_color("assistant") or "blue"
        items: list = [Text(_role_label("assistant"), style=f"bold {color}")]
        think_segs = _split_thinking(content)
        has_tool_calls = any(
            not is_think and _has_tool_calls(t) for is_think, t in think_segs
        )
        has_thinking = any(is_think for is_think, _ in think_segs)

        if not has_tool_calls and not has_thinking:
            items.append(Padding(_rich_markdown(_display_reply(content)), (0, 0, 0, 2)))
        else:
            for is_think, text in think_segs:
                if is_think and not show_thinking:
                    items.append(Text(_thinking_stub(text), style="dim"))
                elif is_think:
                    items.append(
                        Panel(
                            _rich_markdown(_display_reply(text, reasoning=True)),
                            title="Thinking",
                            expand=False,
                        )
                    )
                else:
                    for is_tool, fmt, seg in _split_all_tool_calls(text):
                        if not is_tool:
                            items.append(
                                Padding(
                                    _rich_markdown(_display_reply(seg)), (0, 0, 0, 2)
                                )
                            )
                        elif fmt == "tool":
                            title, code, lang = _tool_call_renderable(seg)
                            items.append(
                                Panel(
                                    Syntax(
                                        code, lang, theme="ansi_dark", word_wrap=True
                                    ),
                                    title=_tool_title(title, lang, highlight),
                                    expand=False,
                                )
                            )
                        elif fmt == "xml":
                            for title, code, lang in _xml_tool_renderables(seg):
                                items.append(
                                    Panel(
                                        Syntax(
                                            code,
                                            lang,
                                            theme="ansi_dark",
                                            word_wrap=True,
                                        ),
                                        title=_tool_title(title, lang, highlight),
                                        expand=False,
                                    )
                                )
                        else:  # markdown
                            title, code, lang = _markdown_tool_renderable(seg)
                            items.append(
                                Panel(
                                    Syntax(
                                        code, lang, theme="ansi_dark", word_wrap=True
                                    ),
                                    title=_tool_title(title, lang, highlight),
                                    expand=False,
                                )
                            )
        items.append(Text())
        return items
    # system/tool output: compact summary line, optionally expanded
    content = _system_display_text(content)
    if "\n" not in content and len(content) <= SUMMARY_MAXLEN:
        line = _summary_title(content, highlight)
        line.stylize("dim")
        return [line, Text()]
    summary = Text("▶ ")
    summary.append_text(_summary_title(_summarize_result(content), highlight))
    summary.stylize("dim")
    renderables: list = [summary]
    if expanded:
        body = Text(content) if "\n" not in content else _rich_markdown(content)
        renderables.append(Padding(body, (0, 0, 0, 2)))
    renderables.append(Text())
    return renderables


# display-only settings toggled by /display (they never affect the model)
DISPLAY_SETTINGS = ("thinking", "outputs", "hidden", "highlight", "grouping")
_ON = ("on", "show", "expanded", "true", "1")
_OFF = ("off", "hide", "collapsed", "false", "0")

# TUI-local commands (handled by the app, not the shared registry) and the
# completion candidates for each positional argument
TUI_COMMANDS: dict[str, list[list[str]]] = {
    "quit": [],
    "display": [list(DISPLAY_SETTINGS), ["on", "off"]],
}


def complete_path(text: str) -> list[str]:
    """Full-text candidates completing the last word as a filesystem path.

    Directories get a trailing slash ("journ<Tab>" -> "journal/"), bare cwd
    files without an extension get "./" ("./Makefile"), and names with spaces
    are backtick-quoted. An @ prefix is preserved for explicit attachments;
    completing an ordinary path leaves it as prose. The input widget keeps the cursor inside
    a quoted directory, so it can be submitted or completed further.

    Names containing backticks are skipped: wrapping them would close the
    quote early and expose an inner ``@path`` as a separate attachment.
    Type those names instead of completing them.
    """
    quoted = text.count("`") % 2 == 1  # completing inside an open `...
    seg = text[text.rindex("`") + 1 :] if quoted else re.split(r"\s", text)[-1]
    if not seg:
        return []
    at = "@" if seg.startswith("@") else ""
    dir_part, slash, prefix = seg[len(at) :].rpartition("/")
    dir_part += slash
    try:
        entries = list(os.scandir(os.path.expanduser(dir_part or ".")))
    except OSError:
        return []
    candidates = []
    for e in entries:
        if not e.name.startswith(prefix):
            continue
        if e.name.startswith(".") and not prefix.startswith("."):
            continue
        try:
            is_dir = e.is_dir()
        except OSError:  # e.g. a symlink loop
            continue
        path = at + dir_part + e.name + ("/" if is_dir else "")
        # Nested ticks would close the wrapper early and expose an inner
        # `@path` token. Skip those names; the user can type them.
        if "`" in path:
            continue
        if not at and not dir_part and not is_dir and "." not in e.name.strip("."):
            path = "./" + path
        if quoted:
            path += "`"
        elif any(c.isspace() for c in path):
            path = f"`{path}`"
        candidates.append(text[: len(text) - len(seg)] + path)
    return sorted(candidates)


def complete_input(text: str) -> list[str]:
    """Full-line completion candidates: slash-commands (reusing the CLI
    command completers) or else a path for the last word."""

    if not text.startswith("/") or "/" in text.split(None, 1)[0][1:]:
        return complete_path(text)  # text, or an absolute path like /tmp/x
    parts = text.split(None, 1)
    if len(parts) == 1 and not text.endswith(" "):
        # completing the command name itself, else a root path like /tm
        commands = set(get_user_commands()) | {f"/{c}" for c in TUI_COMMANDS}
        return sorted(c for c in commands if c.startswith(text)) or complete_path(text)
    # completing command arguments
    arg_text = parts[1] if len(parts) > 1 else ""
    args = arg_text.split()
    partial = args[-1] if args and not arg_text.endswith(" ") else ""
    prev_args = args[:-1] if args and not arg_text.endswith(" ") else args
    base = text[: len(text) - len(partial)]
    if (positional := TUI_COMMANDS.get(parts[0][1:])) is not None:
        if len(prev_args) >= len(positional):
            return []
        choices = positional[len(prev_args)]
        return [base + c for c in choices if c.startswith(partial)]
    completer = get_command_completer(parts[0][1:])
    if completer is None:
        return [] if parts[0] in get_user_commands() else complete_path(text)
    try:
        return sorted(
            base + candidate
            for candidate, _desc in completer(partial, prev_args)
            if candidate.startswith(partial)
        )
    except Exception as e:
        logger.debug(f"Command completer error: {e}")
        return []


def _load_pt_history(path: Path) -> list[str]:
    """Read a prompt-toolkit history file; return entries oldest-first."""
    return load_history(path)


def _append_pt_history(path: Path, text: str) -> None:
    """Append one entry under the lock shared with the CLI."""
    append_history(path, text)


# Pastes at least this long collapse into a placeholder token in the input
PASTE_COLLAPSE_LINES = 3
PASTE_COLLAPSE_CHARS = 800


def _paste_label(n: int, text: str) -> str:
    lines = len(text.splitlines())
    size = f"+{lines} lines" if lines > 1 else f"{len(text)} chars"
    return f"[Pasted text #{n} {size}]"


class ChatInput(TextArea):
    """Multi-line input: Enter submits, Alt+Enter/Ctrl+J inserts a newline,
    Tab completes slash-commands, Up/Down navigates history."""

    class Submitted(TextualMessage):
        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    class CompletionsChanged(TextualMessage):
        """Posted when the tab-completion candidate list changes.
        candidates=[] means hide the overlay."""

        def __init__(self, candidates: list[str], selected: int) -> None:
            super().__init__()
            self.candidates = candidates
            self.selected = selected

    def __init__(self, **kwargs) -> None:
        # placeholder token -> pasted text, expanded on submit; set before
        # TextArea's init, which already fires the selection watcher
        self._pastes: dict[str, str] = {}
        super().__init__(**kwargs)
        # steady cursor, like shells; hidden while the terminal is unfocused
        self.cursor_blink = False
        self._tab_candidates: list[str] = []
        self._tab_index = -1
        self._tab_last = ""
        self._tab_suffix = ""
        self._history_file = get_pt_history_file()
        self._history: list[str] = _load_pt_history(self._history_file)
        self._history_idx = -1  # -1 = not browsing; 0 = most recent
        self._history_saved = ""  # text buffered when browsing started
        self._history_edits: dict[str, str] = {}
        self._history_filter: list[str] = []  # prefix-filtered view; empty = unfiltered
        # text and selection when the user turned from this message to a dialog
        self.left_at: tuple[str, Selection] | None = None

    @property
    def _draw_cursor(self) -> bool:
        # the input keeps focus when the terminal loses it (see
        # GptmeApp._watch_app_focus), so hide the cursor then instead
        return super()._draw_cursor and self.app.app_focus

    def redraw_cursor(self) -> None:
        """Re-render after the terminal gains/loses focus.

        TextArea caches rendered lines, and with blinking off the cache key
        doesn't depend on focus, so a plain refresh would redraw the cursor
        from cache.
        """
        self._line_cache.clear()
        self.refresh()

    def _push_history(self, text: str) -> None:
        """Record a submitted entry and persist it to the shared history file."""
        if text and (not self._history or self._history[-1] != text):
            self._history.append(text)
            try:
                _append_pt_history(self._history_file, text)
            except OSError as e:
                logger.warning(
                    "failed to persist history to %s: %s", self._history_file, e
                )
        self._history_idx = -1
        self._history_saved = ""
        self._history_edits.clear()
        self._history_filter = []

    def _clear_completions(self) -> None:
        """Clear tab completion state and hide the overlay."""
        if self._tab_candidates:
            self._tab_candidates = []
            self._tab_index = -1
            self.post_message(self.CompletionsChanged([], -1))

    async def _on_paste(self, event: events.Paste) -> None:
        """Collapse long or multi-line pastes into a placeholder token."""
        text = event.text
        note_paste(text)
        if (
            len(text.splitlines()) < PASTE_COLLAPSE_LINES
            and len(text) < PASTE_COLLAPSE_CHARS
        ):
            return  # Textual also dispatches TextArea's handler: plain insert
        event.stop()
        event.prevent_default()  # skip TextArea's insert
        # terminals send CR or CRLF line breaks in pastes; TextArea's insert
        # normalizes them, so the stored text must too
        text = re.sub(r"\r\n?", "\n", text)
        number = len(self._pastes) + 1
        label = _paste_label(number, text)
        while label in self.text or label in self._pastes:
            number += 1
            label = _paste_label(number, text)
        self._pastes[label] = text
        result = self.replace(label, *self.selection)
        self.move_cursor(result.end_location)

    def action_paste(self) -> None:
        """Ctrl+V: what was copied on this screen comes without a paste event."""
        note_paste(self.app.clipboard)
        super().action_paste()

    def _expand_pastes(self, text: str) -> str:
        """Replace placeholder tokens still in *text* with the pasted text.

        One pass, so pasted text that happens to contain a label is not
        itself expanded.
        """
        if not self._pastes:
            return text
        pattern = "|".join(re.escape(label) for label in self._pastes)
        return re.sub(pattern, lambda m: self._pastes[m.group()], text)

    def _paste_spans(self, row: int) -> list[tuple[int, int]]:
        """Column spans of placeholder tokens on *row*."""
        line = self.document.get_line(row)
        spans = []
        for label in self._pastes:
            start = line.find(label)
            while start != -1:
                spans.append((start, start + len(label)))
                start = line.find(label, start + len(label))
        return spans

    def watch_selection(self, previous: Selection, selection: Selection) -> None:
        """Keep the cursor out of placeholder tokens, so each acts as one unit.

        A cursor that lands inside a token snaps to its far edge in the
        direction of travel (nearest edge when the move came from elsewhere).
        """
        row, col = selection.end
        for start, end in self._paste_spans(row):
            if start < col < end:
                prev_row, prev_col = previous.end
                if prev_row == row and prev_col <= start:
                    col = end
                elif prev_row == row and prev_col >= end:
                    col = start
                else:
                    col = start if col - start <= end - col else end
                # a plain cursor move stays collapsed; a selection keeps its anchor
                anchor = (row, col) if selection.is_empty else selection.start
                self.selection = Selection(anchor, (row, col))
                return

    def edit(self, edit: Edit) -> EditResult:
        """Widen deletions and replacements to cover whole placeholder tokens.

        Every edit path (Backspace/Delete, word and line deletes, cutting a
        selection) goes through here, so no edit can leave half a token,
        which could no longer be expanded.
        """
        top, bottom = sorted((edit.from_location, edit.to_location))
        if top != bottom:
            for start, end in self._paste_spans(top[0]):
                if start < top[1] < end:
                    top = (top[0], start)
            for start, end in self._paste_spans(bottom[0]):
                if start < bottom[1] < end:
                    bottom = (bottom[0], end)
            edit = Edit(edit.text, top, bottom, edit.maintain_selection_offset)
        return super().edit(edit)

    async def _on_key(self, event: events.Key) -> None:
        self.left_at = None  # the user is back at this message
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            if self.id == "input" and getattr(self.app, "secret_forms", None):
                return
            self._clear_completions()
            self.post_message(self.Submitted(self._expand_pastes(self.text)))
            # Only the parent composer: a child view's has no height to hold.
            if self.id == "input" and (
                hold_height := getattr(self.app, "_hold_input_height", None)
            ):
                hold_height()
            # Now, not when the app gets to the message: that would also wipe
            # what is typed in between.
            self.text = ""
            self._pastes.clear()
            return
        if event.key == "ctrl+d" and not self.text:
            # like a shell: Ctrl+D quits on empty input, else deletes forward
            event.stop()
            event.prevent_default()
            await self.run_action("app.quit")
            return
        if event.key in ("alt+enter", "shift+enter", "ctrl+j"):
            event.stop()
            event.prevent_default()
            self._clear_completions()
            self.insert("\n")
            return
        if event.key == "tab":
            # consume Tab so it completes instead of switching focus
            event.stop()
            event.prevent_default()
            self._cycle_completion()
            return
        # Any non-Tab key dismisses the completion overlay
        if self._tab_candidates:
            self._clear_completions()
        if event.key == "up":
            # rows as shown: one long line can be several
            row = self.wrapped_document.location_to_offset(self.cursor_location).y
            if row == 0 and self._history:
                event.stop()
                event.prevent_default()
                history = self._history_filter or self._history
                if self._history_idx == -1:
                    self._history_saved = self.text
                    # Build prefix-filtered view on first Up press
                    prefix = self.text
                    self._history_filter = (
                        [e for e in self._history if e.startswith(prefix)]
                        if prefix
                        else []
                    )
                    history = self._history_filter or self._history
                else:
                    orig = history[-(self._history_idx + 1)]
                    self._history_edits[orig] = self.text
                new_idx = self._history_idx + 1
                if new_idx < len(history):
                    self._history_idx = new_idx
                    orig = history[-(new_idx + 1)]
                    self._set_text(self._history_edits.get(orig, orig))
                return
        if event.key == "down":
            row = self.wrapped_document.location_to_offset(self.cursor_location).y
            if row == self.wrapped_document.height - 1 and self._history_idx >= 0:
                event.stop()
                event.prevent_default()
                history = self._history_filter or self._history
                orig = history[-(self._history_idx + 1)]
                self._history_edits[orig] = self.text
                new_idx = self._history_idx - 1
                if new_idx < 0:
                    self._history_idx = -1
                    self._history_filter = []
                    self._set_text(self._history_saved)
                else:
                    self._history_idx = new_idx
                    orig = history[-(new_idx + 1)]
                    self._set_text(self._history_edits.get(orig, orig))
                return
        if event.key == "alt+left":
            event.stop()
            event.prevent_default()
            self.action_cursor_word_left()
            return
        if event.key == "alt+right":
            event.stop()
            event.prevent_default()
            self.action_cursor_word_right()
            return
        await super()._on_key(event)

    def _set_text(self, text: str) -> None:
        self.text = text
        self.move_cursor(self.document.end)

    def _cycle_completion(self) -> None:
        if "\n" in self.text and is_message_command(self.text):
            return  # commands are single-line
        if self._tab_candidates and self.text == self._tab_last:
            # repeated Tab: cycle through candidates
            self._tab_index = (self._tab_index + 1) % len(self._tab_candidates)
            self._set_text(self._tab_candidates[self._tab_index])
        else:
            cursor = len(self.document.get_text_range((0, 0), self.cursor_location))
            before, after = self.text[:cursor], self.text[cursor:]
            # Complete inside a closed quoted reference without duplicating its
            # closing quote. Other input retains full-text completion behavior.
            quoted = before.count("`") % 2 and after.startswith("`")
            self._tab_suffix = after[1:] if quoted else ""
            if quoted:
                candidates = complete_input(before)
            else:
                candidates = complete_input(self.text)
            if not candidates:
                return
            # Compute the common prefix before adding the untouched suffix:
            # otherwise differing paths truncate the closing quote and prose.
            prefix = os.path.commonprefix(
                [candidate.removesuffix("`") for candidate in candidates]
                if quoted
                else candidates
            )
            if quoted:
                prefix += "`"
            candidates = [candidate + self._tab_suffix for candidate in candidates]
            prefix += self._tab_suffix
            self._tab_candidates = candidates
            self._tab_index = -1
            if len(candidates) == 1:
                self._set_text(candidates[0])
                self._tab_candidates = []
            elif len(prefix) > len(self.text):
                self._set_text(prefix)
            else:
                # Nothing to add. The common part can even be shorter than what was
                # typed: names with a space are quoted, and "./" goes before others.
                self._tab_index = 0
                self._set_text(candidates[0])
        completed = (
            self.text[: -len(self._tab_suffix)] if self._tab_suffix else self.text
        )
        if (
            self._tab_suffix
            or completed.endswith("/`")
            or (
                self._tab_candidates
                and self._tab_index == -1
                and completed.endswith("`")
            )
        ):
            # Stay at the completed reference, not at the end of trailing prose.
            lines = completed.removesuffix("`").split("\n")
            self.move_cursor((len(lines) - 1, len(lines[-1])))
        self._tab_last = self.text
        # Notify the app to show/update the completion overlay
        if len(self._tab_candidates) > 1:
            self.post_message(
                self.CompletionsChanged(self._tab_candidates, self._tab_index)
            )
        else:
            self.post_message(self.CompletionsChanged([], -1))


_DialogResult = TypeVar("_DialogResult")


class DialogScreen(ModalScreen[_DialogResult]):
    """A modal docked just above the prompt, with the conversation left visible.

    The screen itself is transparent (see ``GptmeApp.CSS``), so the chat,
    draft and statusline beneath stay on screen: a pending question keeps the
    context it is about, instead of blanking the terminal. While it is open
    the chat gets bottom padding of the dialog's height, so its latest
    message (usually what the dialog asks about) scrolls into view above it.
    """

    BINDINGS = [
        # before the part with the focus, which only knows about itself
        Binding("pagedown", "page(1)", "Scroll down", show=False, priority=True),
        Binding("pageup", "page(-1)", "Scroll up", show=False, priority=True),
    ]

    # what gives way when the dialog has less room than its content
    SCROLL_AREAS = (
        ".dialog-text, #confirm-preview, #elicit-preview, #elicit-choice, #elicit-multi"
    )

    # the chat we padded and its padding before, restored on close (by
    # then this screen is off the stack, so the chat can't be looked up)
    _padded: tuple[ChatScroll, Spacing] | None = None

    # what the lower edge says about lines that are out of view
    _more = ""

    # The user was writing a message when the dialog opened. Then the keyboard
    # stays with that message until Esc (or a click on the answer) hands it to
    # the dialog: the next letter of a sentence ("please a...") must never
    # answer a question nobody has read.
    drafting = False
    # Set once the user has turned from that message to the dialog.
    answering = False
    # The next question of the same form: it keeps the keyboard if the user had
    # turned to the one before. Anything else that opens has to be read first.
    follow_up = False
    DRAFT_HELP = "[esc] answer   (you are writing: other keys go to your message)"
    # These keep their meaning while the user writes: scroll the question into
    # view, and interrupt.
    DIALOG_KEYS = ("pageup", "pagedown", "ctrl+c", "super+c")

    # With no message yet, a letter is either an answer or the first one of a
    # message ("also add tests"). A letter that answers waits this long: if more
    # text follows, it was a message.
    ANSWER_DELAY = 0.5
    _held: tuple[events.Key, Timer] | None = None
    # A letter ignored as a second press of the last answer. It comes back if
    # more text follows at once: then it began a message ("yes but...").
    _ignored: events.Key | None = None

    class Page(TextualMessage):
        """PageDown or PageUp was pressed: 1 or -1."""

        def __init__(self, direction: int) -> None:
            super().__init__()
            self.direction = direction

    class AnswerDue(TextualMessage):
        """The wait for more text is over; takes the way that keys take."""

        def __init__(self, key: events.Key) -> None:
            super().__init__()
            self.key = key

    def _sync_draft(self) -> ChatInput | None:
        """The composer if its unsent message keeps the keyboard, else None."""
        if self.answering:
            return None
        if (composer := self._composer()) is None:
            return None
        if composer.text and not self.drafting:
            if self.follow_up and composer.left_at == (
                composer.text,
                composer.selection,
            ):
                # turned from this message to the form, and not back since
                self.answering = True
                return None
            self.drafting = True
            self._show_draft(composer)
        return composer if self.drafting else None

    def _composer(self) -> ChatInput | None:
        try:
            return self.app.screen_stack[0].query_one("#input", ChatInput)
        except NoMatches:
            return None

    def _show_draft(self, composer: ChatInput) -> None:
        """Say where the keys go. Inline, the dialog hides the message: show it."""
        text = Text(self.DRAFT_HELP)
        if getattr(self.app, "inline", False):
            row, column = composer.cursor_location
            line = composer.document.get_line(row) + " "
            text.append("\n> " + line[:column])
            text.append(line[column], style="reverse")
            text.append(line[column + 1 :])
        self._show_help(text)

    @staticmethod
    def _text(text: Text, id: str) -> VerticalScroll:
        """A text that scrolls when it is too long, and never has the focus."""
        return VerticalScroll(
            Static(text, id=id), classes=f"dialog-text {id}-text", can_focus=False
        )

    def _hint(self) -> str:
        """Name the keys that answer this dialog."""
        raise NotImplementedError

    def _show_help(self, text: Text) -> None:
        # none if the dialog was closed before it was built (Ctrl+C as it opens)
        for line in self.query("#confirm-help").results(Static):
            line.update(text)
        self.call_after_refresh(self._settle)  # it can take more rows, or fewer

    def _start_answering(self) -> None:
        """Hand the keyboard from the message to the dialog."""
        self.answering = True
        if (composer := self._composer()) is not None:
            composer.left_at = (composer.text, composer.selection)
        self._show_help(Text(self._hint()))

    def _letter_answers(self) -> dict[str, Callable[[], None]] | None:
        """What each letter answers; None if a message can't be begun here."""
        return None

    def _release_held(self) -> events.Key | None:
        """Take back the letter that is waiting to answer."""
        if self._held is None:
            return None
        event, timer = self._held
        timer.stop()
        self._held = None
        self._show_help(Text(self._hint()))
        return event

    def _hold(self, event: events.Key) -> None:
        """Let a letter wait before it answers."""

        def due() -> None:
            # behind the keys that are typed but not handled yet
            (self.focused or self).post_message(self.AnswerDue(event))

        timer = self.set_timer(self.ANSWER_DELAY, lambda: self.app.call_later(due))
        self._held = (event, timer)
        self._show_help(
            Text(f"[{event.key}] in a moment   (or go on writing your message)")
        )

    def on_dialog_screen_answer_due(self, message: AnswerDue) -> None:
        message.stop()
        if self._held is not None and self._held[0] is message.key:
            self._answer_held()

    def _answer_held(self) -> None:
        event = self._release_held()
        answers = self._letter_answers()
        # not if the dialog was closed, or covered by another, in the meantime
        if event is not None and answers and self.is_active:
            until = TextualMessage().time + self.ANSWER_DELAY
            cast("GptmeApp", self.app).answered_with = (event.key, until)
            answers[event.key]()

    def _is_pressed_again(
        self, event: events.Key | None = None, *, enter_at: float = 0.0
    ) -> bool:
        """An impatient second press must not answer the next dialog.

        Without an event it is an Enter that was pressed at `enter_at`.
        """
        key, until = getattr(self.app, "answered_with", ("", 0.0))
        # when it was pressed, which can be long before a busy screen handles it
        at = event.time if event else enter_at
        if (event and event.key not in (key, "enter")) or at >= until:
            return False
        # a key held down goes on for as long as it repeats
        cast("GptmeApp", self.app).answered_with = (key, max(until, at + 0.15))
        return True

    async def _begin_message(self, event: events.Key) -> bool:
        """Tell the first letters of a message from an answer; True if handled."""
        answers = self._letter_answers()
        if self.answering or answers is None:
            return False
        ignored, self._ignored = self._ignored, None
        if self._held is not None:
            if event.key in ("enter", self._held[0].key):
                self._answer_held()
            elif event.is_printable or event.key in (
                "ctrl+j",
                "alt+enter",
                "shift+enter",
            ):
                await self._write(event)
            else:  # Backspace, Ctrl+U, Esc...: no longer an answer
                self._release_held()
                return False
        elif self._is_pressed_again(event):
            if event.is_printable:
                self._ignored = event
        elif (
            ignored is not None
            and event.is_printable
            and event.key != ignored.key
            and event.time - ignored.time < self.ANSWER_DELAY
        ):
            await self._write(ignored, event)
        elif event.key in answers:
            if not self.ANSWER_DELAY:
                return False  # its binding answers now
            self._hold(event)
        elif event.is_printable and not (event.character or "").isspace():
            await self._write(event)
        else:
            return False
        event.stop()
        event.prevent_default()
        return True

    async def _write(self, *keys: events.Key) -> None:
        """Begin a message, with the letter that was waiting and these keys."""
        first = self._release_held()
        if (composer := self._composer()) is not None:
            for key in (first, *keys) if first else keys:
                await composer._on_key(key)
            self._sync_draft()

    async def _type_into_draft(self, event: events.Key) -> bool:
        """Pass a key on to the message being written; True if it went there."""
        composer = self._sync_draft()
        if composer is None:
            return await self._begin_message(event)
        # what the composer itself would do with the key: move, select, delete...
        edits = composer._bindings.key_to_bindings.get(event.key, [])
        if event.key == "escape":
            self._start_answering()
        elif event.key == "shift+tab":
            pass  # would move the focus, and with it the keyboard, to the answer
        elif event.key in self.DIALOG_KEYS:
            return False
        elif event.key == "ctrl+d":
            composer.action_delete_right()  # never quits here, even without text
        elif (
            edits
            or event.is_printable
            or event.key in ("enter", "alt+enter", "shift+enter", "ctrl+j", "tab")
            or event.key in ("alt+left", "alt+right")  # by word, as ctrl+left
        ):
            await composer._on_key(event)
            # it handles some keys itself, like Up for the history
            if edits and not event._no_default_action:
                await composer.run_action(edits[0].action)
        else:
            return False
        if not self.answering:
            self._show_draft(composer)
        event.stop()
        event.prevent_default()
        return True

    async def on_paste(self, event: events.Paste) -> None:
        """Pasted text joins the message being written, or begins one."""
        if not event.text:
            return
        composer = self._sync_draft()
        if composer is None and not self.answering:
            if self._letter_answers() is not None:
                await self._write()  # the letter before it, if one is waiting
                composer = self._composer()
        if composer is None:
            return
        event.stop()
        # handed over directly: a posted Paste bubbles to the app, which sends
        # it back to this dialog
        before = composer.text
        await composer._on_paste(event)  # collapses a long paste
        if composer.text == before:
            result = composer.replace(event.text, *composer.selection)
            composer.move_cursor(result.end_location)
        if self._sync_draft() is not None:
            self._show_draft(composer)

    def on_mount(self) -> None:
        self._sync_draft()
        self._dock_above_input()
        self.call_after_refresh(self._settle)
        # the composer can move while the dialog is open without the screen
        # resizing: a held input height is released, the statusline wraps
        # ("awaiting confirmation"), the work indicator appears
        self.set_interval(0.25, self._settle)
        for area in self.query(self.SCROLL_AREAS):
            self.watch(area, "scroll_y", self._show_more, init=False)

    def on_resize(self) -> None:
        self.call_after_refresh(self._settle)

    def on_unmount(self) -> None:
        if self._padded is not None:
            chat, padding = self._padded
            chat.styles.padding = padding
            self._padded = None

    def _base_screen(self) -> Screen | None:
        stack = self.app.screen_stack
        if self not in stack[1:]:
            return None
        return stack[stack.index(self) - 1]

    def _base_chat(self) -> ChatScroll | None:
        base = self._base_screen()
        if base is None:
            return None
        try:
            return base.query_one("#chat", ChatScroll)
        except NoMatches:  # inline mode has no chat view
            return None

    def _dock_above_input(self) -> None:
        """Bottom-margin the dialog so it ends on the row above the composer."""
        base = self._base_screen()
        offset = 0
        # inline mode: the conversation is in terminal scrollback above the
        # (auto-height) region, which the dialog replaces, so it needs no offset
        if base is not None and not getattr(self.app, "inline", False):
            try:
                row = base.query_one("#input-row")
            except NoMatches:
                row = None
            if row is not None and row.region.height:
                offset = max(base.size.height - row.region.y, 0)
        for dialog in self.query("#confirm-dialog"):
            if dialog.styles.margin != Spacing(0, 1, offset, 1):
                dialog.styles.margin = (0, 1, offset, 1)

    def _settle(self) -> None:
        """Fit the dialog to the room it has now. Changes nothing if it fits."""
        self._dock_above_input()
        self._fit_scroll_areas()
        self.call_after_refresh(self._reserve_chat_space)
        self.call_after_refresh(self._show_more)

    def _room(self, dialog: Widget) -> int:
        """The most rows the dialog can have for its content."""
        size = self.size
        if self.app.is_inline:  # the region grows with the dialog, up to its limit
            size = self.app.size
            if (limit := self.styles.max_height) is not None:
                size = Size(size.width, int(limit.resolve(size, size)))
        size = Size(size.width, size.height - dialog.styles.margin.height)
        if (limit := dialog.styles.max_height) is not None:
            size = Size(size.width, int(limit.resolve(size, self.app.size)))
        return size.height - dialog.gutter.height

    @staticmethod
    def _most_rows(area: Widget) -> int:
        """The most rows the stylesheet gives this part."""
        most = area.styles.base.max_height
        return int(most.value) if most is not None and most.is_cells else sys.maxsize

    def _fit_scroll_areas(self) -> None:
        """Share the rows the dialog has among the parts that scroll.

        At its full height the dialog would cut off its last lines, out of
        reach of scrolling and with no scrollbar to say that there is more.
        A short part gets all it needs, long ones the same share of the rest. A
        list of answers gets more, as long as a few lines of the others show.
        """
        for dialog in self.query("#confirm-dialog"):
            # A part that is wholly cut off has no region: its rows count as
            # taken, so the others make way and it gets its share after that.
            areas = [a for a in dialog.query(self.SCROLL_AREAS) if a.region.height]
            taken = dialog.virtual_size.height - sum(a.region.height for a in areas)
            left = self._room(dialog) - taken
            most = {area: self._most_rows(area) for area in areas}
            needs = {
                area: min(area.region.height + area.max_scroll_y, most[area])
                for area in areas
            }
            heights: dict[Widget, int] = {}
            for i, area in enumerate(sorted(areas, key=needs.__getitem__)):
                others = len(areas) - i - 1
                share = left // (others + 1)
                if isinstance(area, OptionList):
                    share = max(share, left - 3 * others)
                heights[area] = max(min(needs[area], share), 1)
                left -= heights[area]
            changed = False
            for area, height in heights.items():
                height = min(height + max(left, 0), most[area])  # room to grow
                limit = area.styles.inline.max_height
                if limit is not None and limit.value == height:
                    continue
                changed = True
                area.styles.max_height = height
                if isinstance(area, OptionList):  # Enter picks this one
                    area.call_after_refresh(area.scroll_to_highlight)
            if changed:
                self.call_after_refresh(self._settle)

    def action_page(self, direction: int) -> None:
        # behind the keys that are typed but not handled yet: a `y` before this
        # one is taken back, so it has to be known
        (self.focused or self).post_message(self.Page(direction))

    def on_dialog_screen_page(self, message: Page) -> None:
        message.stop()
        self._release_held()
        # the app handles End and the like, after they were here
        self.app.call_later(self._page, message.direction)

    def _page(self, direction: int) -> None:
        """Scroll through the texts of the dialog as if they were one.

        A list only moves if there is no text to read: one PageDown too many
        would mark another answer, and Enter sends the marked one.
        """
        # a list that is out of view would crash
        areas = [
            area
            for area in self.query(self.SCROLL_AREAS)
            if area.scrollable_content_region.height
        ]
        texts = [a for a in areas if a.max_scroll_y and not isinstance(a, OptionList)]
        for text in texts[::direction]:
            # not scroll_target_y: it keeps an old value when the window changes
            if text.scroll_offset.y != (text.max_scroll_y if direction > 0 else 0):
                if direction > 0:
                    text.scroll_page_down()
                else:
                    text.scroll_page_up()
                return
        for area in areas:
            if isinstance(area, OptionList) and area.has_focus and not texts:
                if direction > 0:
                    area.action_page_down()
                else:
                    area.action_page_up()

    def _show_more(self) -> None:
        """Say on the lower edge how many lines are out of view below it."""
        for dialog in self.query("#confirm-dialog"):
            areas = list(dialog.query(self.SCROLL_AREAS))
            below = {
                area: max(area.max_scroll_y - area.scroll_offset.y, 0) for area in areas
            }
            lines = sum(below.values())
            more = ""
            if dialog.virtual_size.height > dialog.content_size.height or any(
                area.outer_size.height and not area.scrollable_content_region.height
                for area in areas
            ):
                # not even one line of the part that scrolls fits
                more = "↓ the window is too small for the rest"
            elif lines:
                more = f"↓ {lines} more line{'s' if lines > 1 else ''}"
                # a list has keys of its own, and none while a message is written
                if any(n and not isinstance(a, OptionList) for a, n in below.items()):
                    more += " [pgdn]"
            if more != self._more:
                self._more = more
                dialog.border_subtitle = Text(more)

    def _reserve_chat_space(self) -> None:
        """Pad the chat's end by the dialog's height, keeping it at the end."""
        chat = self._base_chat()
        if chat is None or not self.is_attached:
            return
        try:
            dialog = self.query_one("#confirm-dialog")
        except NoMatches:
            return
        if self._padded is None:
            self._padded = (chat, chat.styles.padding)
        at_end = chat.scroll_y >= chat.max_scroll_y
        top, right, _, left = self._padded[1]
        padding = Spacing(top, right, dialog.outer_size.height, left)
        if chat.styles.padding == padding:
            return
        chat.styles.padding = padding
        if at_end:
            chat.call_after_refresh(chat.scroll_end, animate=False)


class ConfirmScreen(DialogScreen[ConfirmationResult]):
    """Modal asking the user to confirm a tool execution."""

    BINDINGS = [
        Binding("y", "confirm", "Execute"),
        Binding("enter", "default", "Default answer"),
        Binding("n,escape", "skip", "Skip"),
        Binding("a", "auto", "Auto-confirm session"),
    ]

    def __init__(
        self,
        tool_use: ToolUseType | None,
        preview: str | None,
        warning: str | None = None,
    ):
        super().__init__()
        self.tool_name = tool_use.tool if tool_use else "tool"
        self.warning = warning
        self.confirmation_header = tool_use.confirmation_header if tool_use else None
        self.confirmation_default = tool_use.confirmation_default if tool_use else True
        self.confirmation_question = (
            confirmation_question(tool_use) if tool_use else "Execute tool?"
        )
        content = preview or (tool_use.preview_content if tool_use else "") or ""
        self.preview_content = content
        self.lang = _get_lang_for_tool(self.tool_name, content)

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog"):
            yield self._text(
                Text(self.confirmation_question, style="bold"), id="confirm-title"
            )
            # key hints go above the preview: a tall preview can push the
            # dialog past the (height-capped) inline region and clip its end
            yield Static(
                Text(self._hint()),
                id="confirm-help",
            )
            if self.confirmation_header:
                yield self._text(Text(self.confirmation_header), id="confirm-header")
            with VerticalScroll(id="confirm-preview"):
                # In the part that scrolls: the warning quotes paths, and a long
                # one must not push the command out of reach.
                if self.warning:
                    yield Static(
                        Text(show_terminal_controls(f"Warning: {self.warning}")),
                        id="confirm-warning",
                    )
                yield Static(
                    Syntax(
                        show_terminal_controls(self.preview_content),
                        self.lang,
                        word_wrap=True,
                        background_color="default",
                    )
                )

    def _hint(self) -> str:
        if self.confirmation_default:
            return "[y/enter] execute   [n] skip   [a] auto-confirm session"
        return "[y] execute   [n/enter] skip"

    def _letter_answers(self) -> dict[str, Callable[[], None]]:
        answers = {"y": self.action_confirm, "n": self.action_skip}
        if self.confirmation_default:
            answers["a"] = self.action_auto
        return answers

    async def on_key(self, event: events.Key) -> None:
        await self._type_into_draft(event)

    def action_confirm(self) -> None:
        self.dismiss(ConfirmationResult.confirm(human=True))

    def action_default(self) -> None:
        if self.confirmation_default:
            self.action_confirm()
        else:
            self.action_skip()

    def action_skip(self) -> None:
        self.dismiss(ConfirmationResult.skip("Declined by user"))

    def action_auto(self) -> None:
        if not self.confirmation_default:
            return
        cast("GptmeApp", self.app).auto_confirm = True
        self.dismiss(ConfirmationResult.confirm(human=True))


class UrlConfirmScreen(DialogScreen[list[str]]):
    """Modal asking the user to confirm fetching URLs found in their message."""

    BINDINGS = [
        Binding("y", "confirm", "Fetch URL(s)"),
        Binding("enter", "default", "Default"),
        Binding("n,escape", "skip", "Skip"),
    ]

    def __init__(self, urls: list[str], confirmation_default: bool = True) -> None:
        super().__init__()
        self.urls = urls
        self.confirmation_default = confirmation_default
        self.opened_at = TextualMessage().time

    def compose(self) -> ComposeResult:
        title = "Fetch URL?" if len(self.urls) == 1 else f"Fetch {len(self.urls)} URLs?"
        shown = [display_url(url) for url in self.urls]
        if len(shown) > 1:
            shown = [f"{i}. {url}" for i, url in enumerate(shown, 1)]
        with Vertical(id="confirm-dialog"):
            yield Static(Text(title, style="bold"), id="confirm-title")
            yield Static(Text(self._hint()), id="confirm-help")
            with VerticalScroll(id="confirm-preview"):
                # Text: brackets in an address are not markup
                yield Static(Text("\n".join(shown)))

    def _hint(self) -> str:
        if self.confirmation_default:
            return "[y/enter] fetch   [n/esc] skip"
        return f"[y] fetch   [n/enter/esc] skip\n{PASTED_LINKS_NOTE}"

    def _letter_answers(self) -> dict[str, Callable[[], None]]:
        return {"y": self.action_confirm, "n": self.action_skip}

    async def on_key(self, event: events.Key) -> None:
        early = event.time < self.opened_at + url_confirm.READ_DELAY
        if (
            early
            and event.key == "enter"
            and self._held is None
            and self._sync_draft() is None
        ):
            # Lines pasted into a terminal that doesn't mark a paste: a blank one
            # must not answer. The rest becomes the next message.
            event.stop()
            event.prevent_default()
            return
        await self._type_into_draft(event)
        if early and self._held is not None:
            await self._write()  # a line "y" of such a paste is no answer, either

    def on_mount(self) -> None:
        cast("GptmeApp", self.app)._report_program_status("blocked", "permission")

    def on_unmount(self) -> None:
        app = cast("GptmeApp", self.app)
        app.call_later(app._sync_program_status)

    def action_confirm(self) -> None:
        self.dismiss(self.urls)

    def action_default(self) -> None:
        if self.confirmation_default:
            self.action_confirm()
        else:
            self.action_skip()

    def action_skip(self) -> None:
        self.dismiss([])


class AnswerInput(Input):
    """Remembers when the Enter that submits it was pressed.

    `Submitted` arrives later: by then the app may be handling the next key.
    """

    submitted_at = 0.0

    @property
    def _value(self) -> Text:
        # Keep real newlines in the value; only their display is one-line. A
        # literal ␤ in an answer must not be decoded as a pasted line break.
        # Rich drops bell, backspace, VT, FF and CR from drawn text, which would
        # move every later index off the value: draw each as its own sign.
        if self.password:
            return super()._value
        shown = self.value.replace("\n", "\N{SYMBOL FOR NEWLINE}")
        for code in STRIP_CONTROL_CODES:
            shown = shown.replace(chr(code), chr(0x2400 + code))
        text = Text(shown, no_wrap=True, overflow="ignore", end="")
        if self.highlighter is not None:
            text = self.highlighter(text)
        return text

    def _position_to_cell(self, position: int) -> int:
        text = self._value[:position]
        text.expand_tabs(4)
        return text.cell_len

    def _cell_offset_to_index(self, offset: int) -> int:
        # Mouse selection must count the displayed newline sign, too.
        offset += self.scroll_offset.x
        cell = 0
        for index, char in enumerate(self._value.plain):
            width = 4 - cell % 4 if char == "\t" else get_character_cell_size(char)
            if cell <= offset < cell + width:
                return index
            cell += width
        return 0 if offset < 0 else len(self.value)

    def _on_paste(self, event: events.Paste) -> None:
        text = re.sub(r"\r\n?", "\n", event.text.strip("\r\n"))
        # prevent_default: else Input's own handler pastes the first line as well
        event.prevent_default()
        self.replace(text, *self.selection)
        event.stop()

    async def action_submit(self) -> None:
        self.submitted_at = getattr(self.app, "pressed_at", 0.0)
        await super().action_submit()


class ElicitScreen(DialogScreen[ElicitationResponse]):
    """Docked dialog answering an agent's ``elicit`` request.

    Handles the single-question types: text, secret, choice (arrows or number
    keys), multi_choice (space toggles) and confirmation (y/n). Forms are a
    sequence of these, driven by ``GptmeApp._tui_elicit_hook``.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        # SelectionList toggles on enter; here enter submits the selection
        Binding("enter", "done_multi", "Done", priority=True),
    ]
    # on_mount decides who gets the keyboard: the answer or an unsent message
    AUTO_FOCUS = ""

    def __init__(
        self,
        request: ElicitationRequest,
        follow_up: bool = False,
        secret_form: bool = False,
    ) -> None:
        super().__init__()
        self.request = request
        self.follow_up = follow_up
        # A login typed in one go starts at the user name, before the password.
        self.hold_message = secret_form or request.type == "secret"
        if self.hold_message:
            self.DRAFT_HELP = (
                "[esc] answer   (you are writing: keys go to your message, "
                "[enter] doesn't send it now)"
            )

    @property
    def _confirm_default(self) -> bool:
        return _confirmation_default(self.request)

    def _hint(self) -> str:
        """Name the keys that answer this type of question."""
        req = self.request
        if req.type == "confirmation":
            hint = "[y] yes   [n] no   [enter] " + (
                "yes" if self._confirm_default else "no"
            )
            return hint + "   [↑/↓] scroll" if req.description else hint
        if req.type == "choice" and req.options:
            return "[↑/↓ or 1-9] select   [enter] choose   [esc] cancel"
        if req.type == "multi_choice" and req.options:
            return "[↑/↓] move   [space] toggle   [enter] done   [esc] cancel"
        return "[enter] submit   [esc] cancel"

    def _letter_answers(self) -> dict[str, Callable[[], None]] | None:
        if self.hold_message or self.query("#elicit-input"):
            return None  # the field takes the letters, or a login is being typed
        if self.request.type == "confirmation":
            return {
                "y": lambda: self._answer_yes_no(True),
                "n": lambda: self._answer_yes_no(False),
            }
        return {}

    def compose(self) -> ComposeResult:
        req = self.request
        options = req.options or []
        with Vertical(id="confirm-dialog"):
            yield self._text(Text(req.prompt, style="bold"), id="confirm-title")
            yield Static(Text(self._hint()), id="confirm-help")
            if req.description:
                if req.type == "confirmation":
                    with VerticalScroll(id="elicit-preview"):
                        yield Static(Text(req.description))
                else:
                    yield self._text(Text(req.description), id="confirm-header")
            if req.type == "choice" and options:
                # Labels are markup-enabled by default: an option containing
                # "[bold]x[/bold]" would render differently from its value, and
                # an unmatched closing tag raises instead of showing the
                # question. Text renders option contents literally.
                yield OptionList(
                    *(Text(f"{i}. {opt}") for i, opt in enumerate(options, 1)),
                    id="elicit-choice",
                )
            elif req.type == "multi_choice" and options:
                yield SelectionList[int](
                    *((Text(opt), i) for i, opt in enumerate(options)),
                    id="elicit-multi",
                )
            elif req.type != "confirmation":
                default = "" if req.default is None else str(req.default)
                yield AnswerInput(
                    value=default,
                    password=req.type == "secret",
                    id="elicit-input",
                )

    def on_mount(self) -> None:
        super().on_mount()
        cast("GptmeApp", self.app)._report_program_status("blocked", "question")
        if self.request.type == "confirmation" or not self.drafting:
            self._focus_answer()
        for widget in self.query("#elicit-choice"):
            options = self.request.options or []
            if self.request.default in options:
                cast(OptionList, widget).highlighted = options.index(
                    cast(str, self.request.default)
                )
            else:
                cast(OptionList, widget).highlighted = 0

    def _dock_above_input(self) -> None:
        # A consent preview needs room to scroll even when the composer wraps.
        if self.request.type != "confirmation" or not self.request.description:
            super()._dock_above_input()

    def on_unmount(self) -> None:
        super().on_unmount()
        app = cast("GptmeApp", self.app)
        app.call_later(app._sync_program_status)

    def _start_answering(self) -> None:
        super()._start_answering()
        self._focus_answer()

    async def _write(self, *keys: events.Key) -> None:
        await super()._write(*keys)
        if self.request.type != "confirmation":
            self.set_focus(None)  # Enter would still pick the marked option

    def _focus_answer(self) -> None:
        for widget in self.query(
            "#elicit-preview, #elicit-choice, #elicit-multi, #elicit-input"
        ):
            if isinstance(widget, Input):
                # Select now: the focus arrives later, and selecting then would
                # let the next key replace what was typed in between.
                widget.select_on_focus = False
                widget.select_all()
            self.set_focus(widget)  # now: a message may begin with the next key

    async def on_paste(self, event: events.Paste) -> None:
        """A paste answers a request for a secret, even while a message is written.

        In the message, a pasted key would be readable, saved in the input
        history and sent to the model.
        """
        if self.answering:
            for answer in self.query("#elicit-input").results(Input):
                # pasted right after Esc, before the field had the focus
                event.stop()
                event.prevent_default()
                answer._on_paste(event)
            return
        if self.request.type != "secret" or self._sync_draft() is None:
            return  # DialogScreen.on_paste handles the rest
        event.stop()
        self._paste_secret(event)

    def _paste_secret(self, event: events.Paste) -> None:
        self._start_answering()
        answer = self.query_one("#elicit-input", Input)
        answer.value = ""  # a paste replaces the default, as when it has the focus
        answer._on_paste(event)

    def on_descendant_focus(self) -> None:
        """A click on the answer moves the keyboard there, like Esc."""
        if (
            self.drafting
            and not self.answering
            and self.focused is not None  # a late one, from when it opened
            and self.request.type != "confirmation"
        ):
            super()._start_answering()

    async def on_key(self, event: events.Key) -> None:
        req = self.request
        if (
            req.type == "secret"
            and event.key in ("ctrl+v", "super+v")
            and self.app.clipboard
            and self._sync_draft() is not None
        ):
            event.stop()
            event.prevent_default()
            self._paste_secret(events.Paste(self.app.clipboard))
            return
        if (
            self.hold_message
            and event.key == "enter"
            and self._sync_draft() is not None
        ):
            # A password typed (by hand or by a password manager) without Esc is
            # in the message now. Sending would save it in the input history and
            # give it to the model.
            event.stop()
            event.prevent_default()
            return
        digit = bool(event.character and event.character.isdigit())
        picks = req.type == "choice" and digit and self._sync_draft() is None
        if not picks and await self._type_into_draft(event):
            return
        if self.answering and event.is_printable:
            for answer in self.query("#elicit-input").results(Input):
                # typed right after Esc, before the field had the focus
                await answer._on_key(event)
                return
        if req.type == "confirmation":
            if event.key == "y":
                self._answer_yes_no(True)
            elif event.key == "n":
                self._answer_yes_no(False)
            elif event.key == "enter":
                self._answer_yes_no(self._confirm_default)
            else:
                return
            event.stop()
        elif req.type == "choice" and event.character and event.character.isdigit():
            idx = int(event.character) - 1
            if 0 <= idx < len(req.options or []):
                self.dismiss(ElicitationResponse.text((req.options or [])[idx]))
                event.stop()

    def _answer_yes_no(self, yes: bool) -> None:
        self.dismiss(ElicitationResponse.text("yes" if yes else "no"))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if self.drafting and not self.answering:
            return  # the Enter of a message begun just before
        options = self.request.options or []
        self.dismiss(ElicitationResponse.text(options[event.option_index]))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        default = self.request.default
        untouched = event.value == ("" if default is None else str(default))
        enter_at = cast(AnswerInput, event.input).submitted_at
        if untouched and self._is_pressed_again(enter_at=enter_at):
            return
        value = event.value
        if self.request.type != "secret":
            value = value.strip()
        if not value and self.request.default is not None:
            value = str(self.request.default)
        self.dismiss(
            ElicitationResponse.text(value, sensitive=self.request.type == "secret")
        )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "done_multi":
            return (
                self.request.type == "multi_choice"
                and bool(self.request.options)
                and (self.answering or not self.drafting)
            )
        return True

    def action_done_multi(self) -> None:
        options = self.request.options or []
        selected = self.query_one("#elicit-multi", SelectionList).selected
        enter_at = getattr(self.app, "pressed_at", 0.0)
        if not selected and self._is_pressed_again(enter_at=enter_at):
            return
        self.dismiss(ElicitationResponse.multi([options[i] for i in sorted(selected)]))

    def action_cancel(self) -> None:
        self.dismiss(ElicitationResponse.cancel())


def _plain_output(printed: str) -> str:
    """What a command printed, as plain text.

    The shared rich console chose its colours when stdout was the terminal and
    keeps using them: `/tokens` showed their codes as text. It also pads its
    lines to the width of the terminal, which wrapped each of them.
    """
    plain = Text.from_ansi(printed).plain
    return "\n".join(line.rstrip() for line in plain.splitlines()).strip("\n")


@dataclass
class _CommandResult:
    """Outcome of a registry command, handed back to the UI thread."""

    handled: bool = False
    output: str = ""
    error: str | None = None
    exit: bool = False


# Seconds between statusline refreshes when nothing else triggers one.
STATUSLINE_REFRESH = 10

# Max stream re-renders per second; each re-lays out the whole buffer.
STREAM_FPS = 20
# /display settings that re-render the chat (deferred while a turn runs)
REBUILDING_SETTINGS = ("hidden", "highlight", "grouping")
# Longest a new chat widget stays hidden waiting for its Markdown to render:
# a backstop (rendering takes a few frames), generous for loaded CI machines.
REVEAL_TIMEOUT = 3.0


class _SequentialPrompt(str):
    """A queued command-line prompt: sent when the previous turn ends (like
    the CLI), never joined into a running turn."""


def message_widget(
    msg: Message,
    *,
    show_thinking: bool = False,
    highlight: bool = True,
    expanded: bool = False,
) -> Widget | None:
    """Normal transcript widgets, independent of live conversation state."""
    if msg.role == "user":
        return UserMessage(msg.content)
    if msg.role == "assistant":
        return AssistantMessage(
            msg.content, show_thinking=show_thinking, highlight=highlight
        )
    if msg.role == "system":
        return SystemMessage(msg.content, highlight=highlight, expanded=expanded)
    return None


class WorkScreen(ModalScreen):
    """Read-only transcript viewer for a child agent's log.

    Opens on top of the parent conversation. Pressing Escape or 'q' returns
    to the parent without touching parent state (no lock acquisition, no
    LogManager load, no input redirect).
    """

    BINDINGS = [
        Binding("escape,q", "close", "Back to parent"),
    ]

    CSS = """
    WorkScreen {
        background: ansi_default;
        align: center middle;
    }
    #work-screen-container {
        width: 90%;
        height: 90%;
        background: ansi_default;
        border: round $primary;
    }
    #work-screen-title {
        background: $primary;
        color: $text;
        padding: 0 1;
        text-style: bold;
        height: 1;
    }
    #work-screen-scroll {
        background: ansi_default;
        padding: 0 1;
    }
    """

    def __init__(self, logdir: Path, agent_id: str) -> None:
        super().__init__()
        self._logdir = logdir
        self._agent_id = agent_id

    def compose(self) -> ComposeResult:
        with Vertical(id="work-screen-container"):
            yield Static(
                Text(f"Child: {self._agent_id}  [q/esc] back", style="bold"),
                id="work-screen-title",
            )
            with VerticalScroll(id="work-screen-scroll"):
                yield Static(Text(self._load_transcript()), id="work-screen-content")

    def _load_transcript(self) -> str:
        """Load the child's JSONL log as plain text (best-effort, tolerates incomplete records)."""
        jsonl_path = self._logdir / "conversation.jsonl"
        if not jsonl_path.exists():
            return f"No log at {jsonl_path}"
        lines: list[str] = []
        try:
            raw = jsonl_path.read_text(errors="replace", encoding="utf-8")
            # JSONL records end at LF; Unicode separators inside strings are data.
            for line in raw.split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    if not isinstance(msg, dict):
                        continue
                    role = msg.get("role", "?")
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        # Anthropic native format: list of content blocks
                        content = " ".join(
                            b.get("text", "") for b in content if isinstance(b, dict)
                        )
                    # Truncate very long messages so the viewer stays usable
                    preview = str(content)[:500]
                    if len(str(content)) > 500:
                        preview += " …"
                    # The widget receives Text, never a markup-parsed string.
                    lines.append(f"{role}: {preview}")
                except json.JSONDecodeError:
                    # Tolerate incomplete trailing record while child is writing
                    pass
        except OSError as e:
            return f"Could not read log: {e}"
        return "\n\n".join(lines) if lines else "Empty log"

    def action_close(self) -> None:
        self.dismiss()


class WorkOverviewScreen(ModalScreen):
    """Overview screen: children + armed monitors for this conversation.

    Navigate to a child by pressing Enter; Escape returns.
    """

    BINDINGS = [
        Binding("escape,q", "close", "Close"),
        Binding("enter", "open_child", "View transcript"),
        Binding("j,down", "cursor_down", "Down", priority=True),
        Binding("k,up", "cursor_up", "Up", priority=True),
    ]

    CSS = """
    WorkOverviewScreen {
        background: ansi_default;
        align: center middle;
    }
    #work-overview-container {
        width: 85%;
        height: 80%;
        background: ansi_default;
        border: round $primary;
    }
    #work-overview-title {
        background: $primary;
        color: $text;
        padding: 0 1;
        text-style: bold;
        height: 1;
    }
    #work-overview-scroll {
        background: ansi_default;
        padding: 0 1;
    }
    /* one physical row per child: cut long tasks/progress, never wrap (the
       selected child's transcript has the full details); monitors wrap */
    #work-overview-content {
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    """

    def __init__(self, logdir: Path | None, branch: str | None) -> None:
        super().__init__()
        self._logdir = logdir
        self._branch = branch
        self._children: list[SubagentSnapshot] = []
        self._watches: list = []
        self._jobs: list = []
        self._cursor = 0
        self._reading = False
        self._loaded = False  # first read landed; before it, rows are placeholders

    def _read_inputs(self) -> "tuple[list[SubagentSnapshot], list, list]":
        """Read child and monitor snapshots from disk (blocking).

        Also lists the running background shell jobs (in memory).

        Restored children can reload their whole history, so the periodic
        refresh runs this in a thread (see ``_refresh_off_loop``); only the
        explicit, one-shot refreshes call it on the UI loop.
        """
        if not self._logdir:
            return [], [], []
        try:
            from ..tools.subagent import subagent_snapshots

            children = subagent_snapshots(self._logdir, parent_branch=self._branch)
        except Exception:
            children = []
        try:
            from ..tools.watch import watch_snapshots

            watches = watch_snapshots(self._logdir, branch=self._branch)
        except Exception:
            watches = []
        return (
            children,
            watches,
            running_background_jobs(self._logdir, self._branch),
        )

    def _snapshot_summary(
        self, inputs: "tuple[list[SubagentSnapshot], list, list] | None" = None
    ) -> tuple[str, str]:
        """Render the summary from ``inputs`` (read now when omitted)."""
        # Planner runs reuse their logdir, so run_id alone can repeat; the
        # start time disambiguates which of those rows is selected.
        selected_key = (
            (
                self._children[self._cursor].run_id,
                self._children[self._cursor].started_at,
            )
            if self._children
            else None
        )
        self._children, self._watches, self._jobs = inputs or self._read_inputs()
        self._loaded = True

        keys = [(c.run_id, c.started_at) for c in self._children]
        if selected_key in keys:
            self._cursor = keys.index(selected_key)
        else:
            self._cursor = min(self._cursor, max(0, len(self._children) - 1))
        return self._render_summary()

    def _render_summary(self) -> tuple[str, str]:
        """Build the sections from the last-read snapshots (no disk access)."""
        children, monitors = _build_work_sections(
            self._logdir,
            self._branch,
            children=self._children,
            cursor=self._cursor,
            width=self._child_row_width(),
            watches=self._watches,
            jobs=self._jobs,
            unread={
                (c.run_id, c.started_at, c.status)
                for c in self._children
                if isinstance(self.app, GptmeApp)
                and self.app._work_unread(self._logdir, self._branch, c)
            },
        )
        if not children and not monitors:
            children = "(No children, monitors or jobs for this conversation)"
        return children, monitors

    def compose(self) -> ComposeResult:
        # No disk read here: ``on_mount`` starts the first off-loop read, and
        # opening the overview must not wait on large restored histories.
        children, monitors = "Loading…", ""
        with Vertical(id="work-overview-container"):
            yield Static(
                Text(
                    "Work overview  [enter] view transcript  [q/esc] back",
                    style="bold",
                ),
                id="work-overview-title",
            )
            with VerticalScroll(id="work-overview-scroll"):
                content = Static(Text(children), id="work-overview-content")
                content.display = bool(children)
                yield content
                monitor_view = Static(Text(monitors), id="work-overview-monitors")
                monitor_view.display = bool(monitors)
                yield monitor_view

    def action_close(self) -> None:
        self.dismiss()

    def _child_row_width(self) -> int | None:
        """Cells available to one child row, once the overview is laid out."""
        try:
            width = self.query_one("#work-overview-content", Static).content_size.width
        except NoMatches:
            return None
        return width or None

    def on_mount(self) -> None:
        self.set_interval(1.0, self._start_refresh)
        # Rows are fitted to the laid-out width, unknown until the first refresh.
        self.call_after_refresh(self._start_refresh)

    def on_resize(self) -> None:
        # Only the row width changed: re-fit the rows already read. Before the
        # first read there are none, and redrawing would replace "Loading…" with
        # a false "No children" frame.
        if self._loaded:
            self.call_after_refresh(self._show_summary)

    def on_screen_resume(self) -> None:
        self.call_after_refresh(self._start_refresh)

    def _start_refresh(self) -> None:
        # Awaiting even an off-thread read inside a timer/refresh callback blocks
        # Textual's message pump. A worker leaves it free to handle keys.
        if not self._reading:
            self.run_worker(self._refresh_off_loop())

    async def _refresh_off_loop(self) -> None:
        """Re-read the snapshots in a thread, then redraw on the UI loop.

        One read at a time: a read slower than the 1s interval must not stack
        up threads, and the next tick simply picks up the newest state.
        """
        if self._reading:
            return
        self._reading = True
        try:
            inputs = await asyncio.to_thread(self._read_inputs)
        finally:
            self._reading = False
        if not self.is_attached:  # closed while the read was in flight
            return
        self._show_summary(inputs)

    def _refresh_summary(self, *, scroll: bool = False) -> None:
        """Re-read and redraw now, on the calling thread (one-shot refreshes)."""
        self._show_summary(self._read_inputs(), scroll=scroll)

    def _show_summary(
        self,
        inputs: "tuple[list[SubagentSnapshot], list, list] | None" = None,
        *,
        scroll: bool = False,
    ) -> None:
        """Draw the summary from ``inputs``, or from the last read when omitted."""
        cursor_before = self._cursor
        if inputs is None:
            children, monitors = self._render_summary()
        else:
            children, monitors = self._snapshot_summary(inputs)
        for view_id, text in (
            ("#work-overview-content", children),
            ("#work-overview-monitors", monitors),
        ):
            view = self.query_one(view_id, Static)
            view.update(Text(text))
            view.display = bool(text)
        # A refresh can move the selected child to another row; follow it.
        if (scroll or self._cursor != cursor_before) and self._children:
            self.query_one("#work-overview-scroll", VerticalScroll).scroll_to(
                y=self._selected_row(), animate=False
            )

    def _selected_row(self) -> int:
        # Child lines never wrap (see CSS), so the row is the child's index
        # plus the "Children:" header line.
        return self._cursor + 1

    def action_open_child(self) -> None:
        if not self._children:
            return
        idx = max(0, min(self._cursor, len(self._children) - 1))
        sa = self._children[idx]
        if sa.logdir and sa.logdir.exists():
            if not isinstance(self.app, GptmeApp):
                return
            self.dismiss()
            self.app.open_child(sa)
            if isinstance(self.app, GptmeApp):
                self.app._mark_child_viewed(self._logdir, self._branch, sa)

    def action_cursor_down(self) -> None:
        if self._cursor >= len(self._children) - 1:
            self.query_one("#work-overview-scroll", VerticalScroll).scroll_down(
                animate=False
            )
            return
        self._cursor += 1
        self._show_summary(scroll=True)

    def action_cursor_up(self) -> None:
        scroll = self.query_one("#work-overview-scroll", VerticalScroll)
        if not self._children or scroll.scroll_y > self._selected_row():
            scroll.scroll_up(animate=False)
            return
        self._cursor = max(0, self._cursor - 1)
        self._show_summary(scroll=True)


class NoControlCharacters(LineFilter):
    """Keep control characters in messages from reaching the terminal."""

    def apply(self, segments: list[Segment], background: Color) -> list[Segment]:
        return list(clean_segments(segments))


NO_CONTROL_CHARACTERS = NoControlCharacters()


class GptmeApp(App):
    """gptme TUI: streaming chat with live input, queueing and collapsible output."""

    TITLE = "gptme"

    # the status line and the key hints share a row only when both fit
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (52, "-medium"), (110, "-wide")]

    CSS = """
    Screen {
        background: ansi_default;
    }
    Screen:inline {
        height: auto;
        max-height: 40%;
        /* Textual pads the inline region with blank lines above and below;
           the full-screen layout has neither */
        border-top: none;
        border-bottom: none;
    }
    Screen.child-inspection {
        height: 100%;
        max-height: 100%;
    }
    #live {
        height: auto;
        max-height: 8;
        margin: 0 1;
        background: ansi_default;
    }
    #chat {
        padding: 0 1;
        background: ansi_default;
    }
    .message {
        height: auto;
        margin: 1 0 0 0;
        background: transparent;
    }
    .message > .role {
        color: $text-muted;
        text-style: bold;
    }
    .message.user {
        border-left: thick $success;
        padding-left: 1;
    }
    .message.user > .role {
        color: $success;
    }
    .message.user.queued {
        opacity: 0.5;
    }
    .message.assistant {
        border-left: thick $primary;
        padding-left: 1;
    }
    .message.assistant > .role {
        color: $primary;
    }
    .message.system {
        border-left: thick $surface-lighten-2;
        padding-left: 1;
    }
    .message.system > .system-line {
        color: $text-muted;
    }
    .message.system Collapsible {
        border: none;
        padding: 0;
        background: transparent;
    }
    .thinking-block {
        border: none;
        padding: 0;
        background: transparent;
        color: $text-muted;
    }
    /* a tool call is one line like the thinking line above it: no border
       row (▔▔▔), padding row, extra indent or box (Collapsible defaults) */
    .tool-call-block {
        border: none;
        padding: 0;
        background: transparent;
    }
    .thinking-block CollapsibleTitle {
        color: $text-muted;
    }
    /* tool calls and their outputs recede like thinking: the agent's own
       text is what to read */
    .tool-call-block CollapsibleTitle, .message.system CollapsibleTitle {
        color: $text-muted;
        text-style: none;
    }
    /* full margins: a margin-bottom rule would reset another rule's top */
    .message .prose-gap-above {
        margin: 1 0 0 0;
    }
    .message .prose-gap-below {
        margin: 0 0 1 0;
    }
    .message .prose-gap-above.prose-gap-below {
        margin: 1 0 1 0;
    }
    .thinking-block Markdown {
        color: $text-muted;
        margin-bottom: 1;
    }
    /* compact markdown: the widget defaults add blank lines around
       codeblocks (MarkdownFence margin 1 0) and after the last block */
    .message Markdown {
        padding: 0;
        background: transparent;
    }
    /* headers: bold in the text color, one blank line above and none below
       (Textual's defaults: 2 above, 1 below, a blue underlined H2, a
       centered H1 on a background) */
    .message MarkdownHeader {
        margin: 1 0 0 0;
        color: $text;
        background: transparent;
        text-style: bold;
        content-align: left middle;
    }
    .message MarkdownHeader.first-block {
        margin-top: 0;
    }
    /* the rest of a streamed text (StreamProse): not the first block there */
    .message .continues > MarkdownHeader.first-block {
        margin-top: 1;
    }
    .message Static {
        background: transparent;
    }
    .message > .progress-placeholder {
        color: $text-muted;
    }
    /* the tool status is one line however long the command: cut, not
       wrapped (a taller line would make the chat jump when replaced) */
    .tool-placeholder > .progress-placeholder {
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    /* grouped turns (group_turns): steps after the first continue the block
       without a name or blank line; tool results and the running tool sit
       indented under the step, in the agent's bar */
    .message.turn-step, .message.turn-result {
        margin-top: 0;
    }
    /* a later step with text: a blank line sets it apart from the tool steps
       before it (steps that only think and call tools stay compact) */
    .message.turn-step.has-text {
        padding: 1 0 0 1;  /* padding, not margin: the bar continues */
    }
    .message.turn-step > .role, .message.turn-result > .role {
        display: none;
    }
    .message.turn-result {
        border-left: thick $primary;
        padding-left: 3;
    }
    .call-results {
        height: auto;
    }
    /* a result under its call, in the step's bar (no bar of its own) */
    .call-results > .message.turn-result {
        border-left: none;
        padding-left: 2;
    }
    .message MarkdownFence {
        margin: 0;
    }
    /* expanded sections: body directly under the title */
    .message Collapsible > Contents {
        padding: 0 0 0 3;
    }
    /* the fence's inner label pads a blank line above and below */
    .message MarkdownFence > Label {
        padding: 0 1;
    }
    .message MarkdownBlock.last-block {
        margin-bottom: 0;
    }
    .info {
        color: $text-muted;
        margin: 1 0 0 1;
    }
    .cost {
        color: $text-muted;
        margin: 0 0 0 2;
    }
    .info.error {
        color: $error;
    }
    #bottom {
        dock: bottom;
        height: auto;
        background: ansi_default;
    }
    #work-indicator {
        height: 1;
        margin: 0 2;
        color: $text-muted;
    }
    #queued {
        height: auto;
        max-height: 5;
        margin: 0 1;
        color: $text-muted;
        background: ansi_default;
    }
    /* input between two horizontal rules, prompt marker on the left */
    #input-row {
        height: auto;
        margin-top: 1;
        border-top: solid $foreground 25%;
        border-bottom: solid $foreground 25%;
        background: ansi_default;
    }
    #prompt-marker {
        width: 2;
        background: ansi_default;
    }
    #input {
        border: none;
        padding: 0;
        height: auto;
        max-height: 10;
        background: ansi_default;
    }
    #input .text-area--cursor-line {
        background: transparent;
    }
    /* status lines up with the input text, key hints on the right */
    #status-row {
        height: auto;
        max-height: 4;
        margin: 0 2;
        background: ansi_default;
    }
    #status-row Static {
        color: $text-muted;
        background: ansi_default;
    }
    #status {
        width: 1fr;
    }
    #keys {
        width: auto;
    }
    /* no room side by side: the hints go below, then away */
    .-medium #status-row, .-narrow #status-row {
        layout: vertical;
    }
    .-medium #status, .-narrow #status {
        width: 100%;
    }
    .-narrow #keys {
        display: none;
    }
    /* dialogs sit above the composer over a see-through screen, so the
       conversation they are about stays visible (after the Screen rule) */
    DialogScreen {
        align: center bottom;
        background: transparent;
    }
    /* inline: the conversation is in scrollback above; replace the region */
    DialogScreen:inline {
        background: ansi_default;
        max-height: 80%;
    }
    #confirm-dialog {
        width: 1fr;
        max-height: 80%;
        height: auto;
        border: round $warning;
        background: $surface;
        padding: 0 1;
    }
    /* the inline region is already as high as the dialog: a share of it would
       always cut off the end of the command */
    DialogScreen:inline #confirm-dialog {
        max-height: 100%;
    }
    .dialog-text {
        height: auto;
    }
    .confirm-header-text {
        margin-top: 1;
    }
    #confirm-preview {
        height: auto;
        max-height: 20;
        margin: 1 0 0 0;
    }
    #elicit-preview {
        height: auto;
        margin-top: 1;
    }
    #confirm-help {
        color: $text-muted;
    }
    #confirm-warning {
        color: $text-error;
        margin-bottom: 1;
    }
    #completions {
        display: none;
        height: auto;
        max-height: 10;
        margin: 0 1;
        padding: 0 1;
        background: $surface;
        border: round $primary;
    }
    """

    BINDINGS = [
        Binding("escape", "interrupt", "Interrupt", show=True),
        Binding("ctrl+c", "interrupt_or_quit", "Interrupt/Quit", priority=True),
        Binding("ctrl+d", "quit", "Quit", show=True),
        Binding(
            "ctrl+o", "toggle_details", "Expand/collapse outputs+thinking", show=True
        ),
        # Ctrl+W belongs to the draft editor (delete word left); a priority app
        # binding on it hijacks word deletion, and some macOS terminals map
        # Cmd/Option+Backspace to it. Keep app shortcuts off editor keys.
        Binding(
            "ctrl+t", "show_work", "Show children/monitors", show=True, priority=True
        ),
    ]

    def __init__(
        self,
        manager: LogManager,
        tool_format: ToolFormat = "markdown",
        workspace: Path | None = None,
        auto_confirm: bool = False,
        inline: bool = False,
        experimental_jelly_errors: bool = False,
        initial_prompts: list[str] | None = None,
    ):
        super().__init__()
        # Keep Textual's truecolor theme, but preserve ANSI default through the
        # final output filter so terminal foreground/background remain native.
        self._filters = [
            filter_
            for filter_ in self._filters
            if not isinstance(filter_, ANSIToTruecolor)
        ]
        self.manager = manager
        # Repair a process death before accepting another prompt: a new user
        # message would hide the trailing unanswered native call from recovery.
        _close_interrupted_tool_calls(manager, quiet=True)
        # Inspection never replaces the parent manager, context or widgets.
        self._child_view: Widget | None = None
        self._pending_parent_submissions: list[str] = []
        # the letter that answered a dialog, and until when it is ignored
        self.answered_with: tuple[str, float] = ("", 0.0)
        # when the key or mouse button being handled was pressed
        self.pressed_at = 0.0
        self._child_drafts: dict[str, tuple[str, Selection, dict[str, str]]] = {}
        self._child_sends: set[tuple[str, float]] = set()
        self._pending_parent_confirm: (
            tuple[DialogScreen[Any], Callable[[Any], None]] | None
        ) = None
        # Threads of commands that run beside the turn; they open no dialogs.
        self._side_threads: set[int] = set()
        self._side_output_shown = False  # since the agent's last step
        self._parent_visibility: list[tuple[Widget, bool]] = []
        self._parent_scroll: tuple[float, float, bool, bool] | None = None
        # Opened transcripts belong to this TUI, not the model delivery queues.
        self._work_viewed: set[tuple[str, str, str, float, str]] = set()
        self._viewed_logdir: Path | None = None
        self._viewed_stamp: tuple[int, int] | None = None
        self.tool_format: ToolFormat = tool_format
        self.workspace = workspace or manager.workspace
        self.auto_confirm = auto_confirm
        self.inline = inline
        self.experimental_jelly_errors = experimental_jelly_errors
        # prompts from the command line, submitted once mounted (see on_mount)
        self._initial_prompts = list(initial_prompts or [])
        self._stream_text = ""
        # Snapshot the caller's context (default model, output format, …) so
        # worker threads see it — gptme stores this state in ContextVars,
        # which fresh threads do not inherit. Workers run sequentially
        # (exclusive=True), so reusing one Context is safe, and mutations
        # (e.g. /model-style changes) persist across turns.
        self._chat_ctx = contextvars.copy_context()
        # Own one CostTracker window for this TUI run so command admission
        # and generation workers share the same tracking_id.
        # kept for the status bar, which can't enter _chat_ctx mid-generation
        self._session_costs = self._chat_ctx.run(
            CostTracker.ensure_session, session_id_for_logdir(self.manager.logdir)
        )
        self._skill_session_id = str(uuid4())
        self._active_skill_invocation_id: str | None = None
        # [tui] statusline: a command rendering the status bar (see statusline.py)
        self._statusline_cmd = get_config().user.tui.statusline
        self._statusline_stats = LogStats()
        self._statusline_running = False
        self._statusline_pending: dict | None = None
        self._statusline_output: str | None = None
        self._started = time.monotonic()
        # tokens in the log for the status, counted off the event loop
        self._log_tokens: int | None = None
        self._counting_tokens = False
        self._token_count_due = False

        # conversation display name (config.toml ``name``), for the statusline
        # and terminal title; None until auto-named or renamed
        self._conversation_name: str | None = None
        # the conversation that name belongs to (/fork switches logdir)
        self._named_logdir: Path | None = None
        self.prompt_queue: list[str | Message] = []
        # URLs confirmed for fetching when a prompt was queued, by id(Message)
        self._confirmed_urls: dict[int, list[str]] = {}
        # A prompt whose approved URLs the next generation worker fetches.
        self._pending_fetch: tuple[Message, list[str]] | None = None
        self._queued_widgets: list[Widget] = []
        # a queued prompt's widget, popped from the queue and waiting to be
        # replaced in place by the user message it becomes
        self._delivered_widget: Widget | None = None
        self._turn_gc = TurnGC()
        self._generating = False
        # While a form asks for a secret, Enter doesn't send the message: between
        # two of its questions no dialog is open, and a password typed then lands
        # in the composer. A set, because forms from two threads can overlap.
        self.secret_forms: set[object] = set()
        self.state = "idle"
        self._terminal_outcome: State = "idle"
        self._last_program_status: tuple[State, Kind | None] | None = None
        self._interrupt_event = threading.Event()
        # see _interrupt_step()
        self._generation_thread: int | None = None
        self._step_lock = threading.Lock()
        self._in_step = False
        self._step_processes: set[int] = set()  # started during the step
        self._quitting = False
        self._unsubscribe_notifications = lambda: None
        self._stream_widget: StreamingMessage | None = None
        # Streamed chunks are buffered by the worker and rendered at most
        # STREAM_FPS times a second: each render re-lays out the whole buffer.
        self._stream_lock = threading.Lock()
        self._stream_pending: list[str] = []
        self._stream_flush_scheduled = False
        self._stream_last_flush = 0.0
        self._tool_placeholder: ToolPlaceholder | None = None
        # chat widgets wait hidden until rendered; revealed in mount order
        self._reveal_tail: asyncio.Task | None = None
        # streamed prose updates rendering off-screen (StreamProse)
        self._render_tasks: set[asyncio.Task] = set()
        # the tool call running now (set by the TOOL_EXECUTE_PRE hook)
        self._running_tool: _RunningTool | None = None
        self._running_tool_timer: Timer | None = None
        # assistant message rendered from the stream when its tools started,
        # replaced by the final message once they finish
        self._provisional_assistant: Widget | None = None
        # True when _on_before_tool_execution has already rendered the reply so
        # _on_step_message must not render the same message again.
        self._message_pre_rendered = False
        self._outputs_expanded = False
        self.show_thinking = _show_thinking_default()
        self.show_hidden = _show_hidden_default()
        self.highlight = _highlight_default()
        self.group_turns = _group_turns_default()
        self._rebuild_pending = False  # see _rebuild_chat
        self._drawn_view: str | None = None  # the compacted view in the chat, if any
        # notices shown meanwhile (not in the log): re-shown after the rebuild
        self._notices_since_pending: list[tuple[str, bool]] = []
        # the last chat item's place in the turn (see _place_in_turn)
        self._flow_prev: str | None = None
        # the turn's latest step, whose tool calls take their results
        self._turn_step: Widget | None = None
        # the last chat item if it is a watch burst: its next events join it
        self._watch_burst: WatchBurst | None = None
        self._stdio_sink: IO[str] | None = None
        self._real_stdout: IO[str] | None = None
        self._real_stderr: IO[str] | None = None
        self._term_attrs: list | None = None
        # tracked separately for the status bar: the authoritative value
        # lives in a ContextVar inside _chat_ctx, which the UI thread
        # cannot enter while a worker is running
        self._model: ModelMeta | None = None
        # set by /restart [cli|web]; main() re-execs (gptme-tui, or gptme for
        # "cli") or opens restart_web_url after the app has exited
        self.restart_requested = False
        self.restart_target: Interface | None = None
        self.restart_web_url: str | None = None
        # id of the /restart web check running in a worker, if any; only the
        # current one may act, and new input cancels it
        self._web_restart_seq = 0
        self._web_restart_pending: int | None = None
        # True while our SIGWINCH handler is installed (inline mode only)
        self._inline_sigwinch_installed = False

    # ------------------------------------------------------------------ UI

    def open_child(self, child: "SubagentSnapshot") -> None:
        """Inspect a child while the parent keeps running underneath."""
        from .child_view import ChildView

        if self._child_view is not None:
            self.call_later(self._switch_child, child)
            return
        view = ChildView(
            child,
            self.manager.logdir,
            self.manager.current_branch,
            show_thinking=self.show_thinking,
            highlight=self.highlight,
        )
        self._child_view = view
        if not self.inline:
            chat = self.query_one("#chat", ChatScroll)
            self._parent_scroll = (
                chat.scroll_x,
                chat.scroll_y,
                chat.is_anchored,
                chat._anchor_released,
            )
        self._parent_visibility = [
            (widget, widget.display) for widget in self.default_screen.children
        ]
        for widget, _ in self._parent_visibility:
            widget.display = False
        # Inline inspection expands the region, not the parent's scrollback.
        self.default_screen.add_class("child-inspection")
        self.default_screen.mount(view)

    def _save_child_draft(self) -> None:
        from .child_view import ChildView

        if isinstance(self._child_view, ChildView):
            editor = self._child_view.query_one("#child-input", ChatInput)
            self._child_drafts[self._child_view.child.run_id] = (
                editor.text,
                editor.selection,
                dict(editor._pastes),
            )

    async def _switch_child(self, child: "SubagentSnapshot") -> None:
        """Replace only the child view, without restoring/waking the parent."""
        from .child_view import ChildView

        previous = self._child_view
        if previous is None:
            self.open_child(child)
            return
        if (
            isinstance(previous, ChildView)
            and previous.child.run_id == child.run_id
            and previous.child.started_at == child.started_at
        ):
            return
        self._save_child_draft()
        await previous.remove()
        view = ChildView(
            child,
            self.manager.logdir,
            self.manager.current_branch,
            show_thinking=self.show_thinking,
            highlight=self.highlight,
        )
        self._child_view = view
        await self.default_screen.mount(view)

    def close_child(self) -> None:
        if self._child_view is None:
            return
        self._save_child_draft()
        self._child_view.remove()
        self._child_view = None
        if self._pending_parent_submissions:
            chat_input = self.query_one("#input", ChatInput)
            # Restore the whole batch once, in arrival order, before the draft
            # typed after Enter. Submitted pastes are already expanded.
            restored = "\n\n".join(
                text.rstrip("\n") for text in self._pending_parent_submissions
            )
            # Keep live draft labels from re-expanding literal labels in the
            # already-expanded submissions when Enter is pressed again.
            draft = chat_input._expand_pastes(chat_input.text)
            chat_input._pastes.clear()
            chat_input._set_text(_restore_input_text(restored, draft))
            self._pending_parent_submissions.clear()
        self.default_screen.remove_class("child-inspection")
        for widget, visible in self._parent_visibility:
            widget.display = visible
        self._parent_visibility.clear()
        if self.inline:
            self._update_queued_view()
        self.call_after_refresh(self._restore_parent_view)
        if self._pending_parent_confirm is not None:
            dialog, callback = self._pending_parent_confirm
            self._pending_parent_confirm = None
            self.push_screen(dialog, callback)

    def _restore_parent_view(self) -> None:
        if self._child_view is not None:
            return
        if self._parent_scroll is not None:
            x, y, anchored, released = self._parent_scroll
            self._parent_scroll = None
            chat = self.query_one("#chat", ChatScroll)
            chat.anchor(anchored)
            if released or not anchored:
                # is_anchored describes the policy, not whether the user has
                # released it by scrolling up. Preserve both independently.
                chat.release_anchor()
                chat.scroll_to(x, y, animate=False, force=True, immediate=True)
        if not self._is_modal_open():
            self.query_one("#input", ChatInput).focus(scroll_visible=False)
        self.post_message(self.NotificationReady())

    def get_default_screen(self) -> Screen:
        return ChatScreen(id="_default")

    def get_line_filters(self) -> Sequence[LineFilter]:
        return [*super().get_line_filters(), NO_CONTROL_CHARACTERS]

    def compose(self) -> ComposeResult:
        if self.inline:
            # native-scrollback mode: no in-app chat view; completed messages
            # are printed into the terminal's scrollback via _print_above
            yield Static(id="live")
            # queued prompts stay visible here until dispatched: printing them
            # into scrollback would duplicate them once they are submitted
            yield Static(id="queued")
            yield from self._compose_input()
            return
        yield ChatScroll(id="chat")
        with Vertical(id="bottom"):
            yield Static("", id="completions")
            yield from self._compose_input()

    def _compose_input(self) -> ComposeResult:
        with Horizontal(id="input-row"):
            yield Static(Text("❯"), id="prompt-marker")
            yield ChatInput(id="input")
        # below the composer, directly above the statusline (gptme/gptme#4897)
        yield Static(id="work-indicator")
        with Horizontal(id="status-row"):
            yield Static(id="status")
            yield Static(
                Text("Enter send · Ctrl+J newline · Ctrl+O details"), id="keys"
            )

    async def on_mount(self) -> None:
        # Redirect stdout/stderr to a log file: core machinery (tool output
        # streaming, terminal titles, stray logs) writes to stdout, which
        # would corrupt the display. The Textual driver renders via
        # sys.__stderr__ and is unaffected.
        self._reload_viewed_if_needed()
        self._stdio_sink = open(
            self.manager.logdir / "tui.log", "a", encoding="utf-8", buffering=1
        )
        self._real_stdout, self._real_stderr = sys.stdout, sys.stderr
        sys.stdout = self._stdio_sink
        sys.stderr = self._stdio_sink

        # Snapshot raw-mode terminal attributes as set up by the Textual
        # driver, so we can restore them after tools (e.g. ipython) reset
        # the terminal to cooked/echo mode — which would otherwise echo
        # mouse-tracking reports as garbage input.
        try:
            self._term_attrs = termios.tcgetattr(sys.__stdin__.fileno())  # type: ignore[union-attr]
        except Exception:
            self._term_attrs = None

        self._report_program_status("idle")
        self._model = get_default_model()
        self.sub_title = self.manager.logdir.name
        # a resumed conversation may already be named; save the shell's title
        # to restore on exit (see on_unmount)
        self._conversation_name = self._read_conversation_name()
        self._named_logdir = self.manager.logdir
        self._write_title(push=True)
        if not self.inline:  # inline mode has no chat to rebuild
            self.watch(
                self.query_one("#chat", VerticalScroll),
                "scroll_y",
                lambda: (
                    self.call_next(self._rebuild_when_back)
                    if self._rebuild_pending
                    else None
                ),
                init=False,
            )
        # confirmation dialog for tool execution; takes precedence over the
        # CLI hook (priority 0) registered by init(), but runs after the shell
        # and watch allowlists (10), so read-only commands need no answer
        register_hook(
            name="tui_confirm",
            hook_type=HookType.TOOL_CONFIRM,
            func=self._tui_confirm_hook,
            priority=5,
        )
        # same for agent questions (elicit): without this they fall back to
        # input()/getpass on a terminal Textual owns
        register_hook(
            name="tui_elicit",
            hook_type=HookType.ELICIT,
            func=self._tui_elicit_hook,
            priority=100,
        )
        # show each tool call as it starts: step() yields the assistant message
        # only after all of its tools have finished
        register_hook(
            name="tui_tool_start",
            hook_type=HookType.TOOL_EXECUTE_PRE,
            func=self._tui_tool_start_hook,
        )
        if self.inline:
            self._install_inline_resize_handler()
        else:
            # inline mode prints history to the terminal before the app starts
            self._render_history()
            chat = self.query_one("#chat", VerticalScroll)
            # prevent the chat scroll area from stealing focus; input is always
            # the active widget for keyboard input
            chat.can_focus = False
            self.watch(chat, "virtual_size", self._anchor_chat, init=False)
            self.watch(chat, "size", self._anchor_chat, init=False)
        self.query_one("#input", ChatInput).focus()
        self._update_status()
        await self._update_work_indicator()
        self.set_interval(1.0, self._update_work_indicator)
        # watchdog: tools can reset the tty at any point during execution
        self.set_interval(0.5, self._restore_terminal)
        # Peer producers may live in another process; readiness signals alone
        # cannot wake an idle TUI. Poll only at a safe turn boundary.
        self.set_interval(0.5, self._wake_queued_prompts)
        if self._statusline_cmd:
            # durations and other time-based fields change without events
            self.set_interval(STATUSLINE_REFRESH, self._update_status)

        # Subscribe before the initial drain: an event arriving during mount
        # either remains in the inbox or posts a readiness message (or both).
        def signal_ready() -> None:
            self.post_message(self.NotificationReady())

        self._unsubscribe_notifications = subscribe_notifications(
            self.manager.logdir, signal_ready
        )
        self.screen_change_signal.subscribe(
            self, lambda screen: self.post_message(self.NotificationReady())
        )
        self.post_message(self.NotificationReady())
        if self._initial_prompts:
            self.call_after_refresh(self._submit_initial_prompts)

    class NotificationReady(TextualMessage):
        """Payload-free signal; the existing tool queues own delivery."""

    async def on_gptme_app_notification_ready(self, event: NotificationReady) -> None:
        await self._deliver_notifications()

    async def _deliver_notifications(self) -> None:
        # Never touch the log while a worker/command owns its context. Its
        # release path retries the inbox, even if this signal arrived busy.
        # Startup and queued user prompts have priority over notification wakes.
        # Their dispatcher owns the next turn; its step hooks drain the inbox.
        if (
            self.generating
            or self._quitting
            or self._initial_prompts
            or self.prompt_queue
            or len(self.screen_stack) > 1
            or self._child_view is not None
        ):
            return
        from ..tools.subagent.hooks import (
            _completion_message,
            progress_message,
            take_queued_completions,
            take_queued_progress,
        )
        from ..tools.watch import take_queued_watch_messages

        manager = self.manager
        branch = manager.current_branch
        messages = [
            progress_message(agent, text)
            for agent, text in take_queued_progress(manager.logdir, branch=branch)
        ]
        terminal = [
            _completion_message(agent, status, text)
            for agent, status, text, _ in take_queued_completions(
                manager.logdir, branch=branch
            )
        ]
        terminal.extend(take_queued_watch_messages(manager.logdir, branch=branch))
        for msg in messages + terminal:
            manager.append(msg)
            self._on_step_message(msg)
        config = self._chat_ctx.copy().run(get_config)
        autowake = config.chat is None or config.chat.watch_autowake is not False
        if terminal and autowake and not self._interrupt_event.is_set():
            # Do not submit/clear the input: it is an unsent draft, including
            # its cursor/selection. _start_generation reserves exactly one worker.
            self._start_generation()

    def _wake_queued_prompts(self) -> None:
        """Deliver peer input without submitting or disturbing the live draft."""
        if (
            self.generating
            or self._quitting
            or self._initial_prompts
            or self.prompt_queue
            or self._web_restart_pending is not None
            or self._interrupt_event.is_set()
            or len(self.screen_stack) > 1
        ):
            return
        config = self._chat_ctx.copy().run(get_config)
        if config.chat is not None and config.chat.watch_autowake is False:
            return
        manager = self.manager
        messages = drain_peer_prompts(manager.logdir, branch=manager.current_branch)
        if not messages:
            return
        for msg in messages:
            manager.append(msg)
            self._show_message(msg)
        # Never route peer content through commands, attachments, or URL consent
        # as though the local user had submitted it. Keep provenance intact.
        self._start_generation()

    def _enqueue_prompt(self, prompt: str | Message) -> None:
        """Queue a prompt and, in full-screen mode, show it as a queued widget."""
        self.prompt_queue.append(prompt)
        if not self.inline:
            widget = UserMessage(_queued_prompt_text(prompt), queued=True)
            self._queued_widgets.append(widget)
            self._mount_in_chat(widget, at_end=True)
        self._update_status()

    def _take_steer_prompts(self) -> list[Message]:
        """Queued prompts that can join the running turn at its next step.

        Taken in order, stopping at the first that must wait for the turn to
        end: a slash-command, a prompt with unconfirmed or approved URLs, a
        queued skill invocation (it starts its own turn), or a command-line
        prompt (those run one turn each, like the CLI).
        """
        taken: list[Message] = []
        while self.prompt_queue and not self._interrupt_event.is_set():
            prompt = self.prompt_queue[0]
            if isinstance(prompt, Message):
                # queued with its URLs confirmed, or a skill invocation. Approved
                # URLs still need fetching: that waits for its own turn, where
                # the worker fetches off the event loop (#4771).
                if self._confirmed_urls.get(id(prompt)) != []:
                    break
                urls = self._confirmed_urls.pop(id(prompt))
            elif (
                isinstance(prompt, _SequentialPrompt)
                or is_message_command(prompt)
                or extract_urls(prompt)
            ):
                break
            else:
                prompt, urls = Message("user", prompt, quiet=True), []
            self._pop_queued_prompt()
            msg = include_paths(prompt, self.workspace, pre_confirmed_urls=urls)
            self._show_message(msg)
            taken.append(msg)
        if taken:
            self._drop_delivered_widget()
            if not self.inline:  # inline mode has no chat widget
                self._move_tool_line_below_delivered()
            self._update_status()
        return taken

    def _move_tool_line_below_delivered(self) -> None:
        """Delivered prompts sit where they were queued, below the tool
        status line; the next step's output (which replaces that line)
        belongs after them."""
        chat = self.query_one("#chat", VerticalScroll)
        placeholder = self._tool_placeholder
        if placeholder is None or placeholder.parent is not chat:
            return
        insert = self._queued_widgets[0] if self._queued_widgets else None
        if insert is not None and insert.parent is chat:
            chat.move_child(placeholder, before=insert)
        else:
            chat.move_child(placeholder, after=chat.children[-1])

    def _pop_queued_prompt(self) -> str | Message:
        """Take the next queued prompt. Its widget stays until the user
        message it becomes replaces it in place (see _show_message)."""
        prompt = self.prompt_queue.pop(0)
        self._drop_delivered_widget()
        if self._queued_widgets:
            self._delivered_widget = self._queued_widgets.pop(0)
        return prompt

    def _drop_delivered_widget(self) -> None:
        """Remove a popped prompt's widget that no user message replaced
        (e.g. it was a command)."""
        if (widget := self._delivered_widget) is not None:
            self._delivered_widget = None
            widget.remove()

    async def _submit_user_input(self, prompt: str | Message) -> None:
        """Submit a prompt, or run it as a slash-command like typed input."""
        if not isinstance(prompt, Message) and is_message_command(prompt):
            self._drop_delivered_widget()  # commands aren't shown as messages
            self._handle_command(prompt)
            if self.generating or self._quitting or not self.prompt_queue:
                return
            await self._submit_user_input(self._pop_queued_prompt())
            return
        await self._submit(prompt)

    async def _submit_initial_prompts(self) -> None:
        """Submit command-line prompts like the CLI: the first now, the rest
        queued, each sent when the previous turn finishes."""
        first, *rest = self._initial_prompts
        self._initial_prompts = []
        for prompt in rest:
            self._enqueue_prompt(
                _SequentialPrompt(prompt) if isinstance(prompt, str) else prompt
            )
        await self._submit_user_input(first)
        # Local startup commands may finish without a worker release callback.
        # Retry the mount-time inbox; busy/modal/shutdown guards still apply.
        await self._deliver_notifications()

    @property
    def generating(self) -> bool:
        return self._generating

    @generating.setter
    def generating(self, value: bool) -> None:
        self._generating = value
        # Full garbage collections stall typing for ~0.5 s each in a long
        # conversation: keep them out of a turn, run one after it (#7857).
        if value:
            self._turn_gc.turn_started()
        else:
            self._turn_gc.turn_ended()
            self._gc_tick_later(self._turn_gc.idle)

    def _gc_tick_later(self, delay: float) -> None:
        if self._quitting or not self.is_running:
            return
        self.set_timer(delay, self._gc_tick)

    def _gc_tick(self) -> None:
        wait = self._turn_gc.collect_if_idle()
        if wait is not None:
            self._gc_tick_later(wait)

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, (events.Key, events.MouseDown)):
            self.pressed_at = event.time
            self._turn_gc.note_input()
        # A click can land on a widget removed since the last frame (e.g. the
        # "Generating…" placeholder on interrupt). Textual would start a text
        # selection in its parent, which is None, and crash: drop the click.
        if isinstance(event, events.MouseDown) and not self.mouse_captured:
            widget, _ = self.screen.get_widget_and_offset_at(event.x, event.y)
            if widget is not None and widget is not self.screen and not widget.parent:
                return
        await super().on_event(event)

    def on_unmount(self) -> None:
        self._report_program_status("clear")
        if self._driver is not None:
            with contextlib.suppress(OSError):
                self._driver.write(POP_TITLE)
        self._quitting = True
        self._turn_gc.close()
        self._unsubscribe_notifications()
        self._restore_inline_resize_handler()
        self._interrupt_event.set()
        abandon_skill_invocations(self.manager.logdir, self._skill_session_id)
        record_skill_phase(
            self.manager.logdir, self._active_skill_invocation_id, "abandoned"
        )
        unregister_hook("tui_confirm", HookType.TOOL_CONFIRM)
        unregister_hook("tui_elicit", HookType.ELICIT)
        unregister_hook("tui_tool_start", HookType.TOOL_EXECUTE_PRE)
        # The saved streams are Textual's stdout/stderr captures, and unmount
        # can run after Textual has already restored the real streams:
        # only undo our own redirect, or later prints go to a dead capture.
        if self._real_stdout is not None and sys.stdout is self._stdio_sink:
            sys.stdout = self._real_stdout
        if self._real_stderr is not None and sys.stderr is self._stdio_sink:
            sys.stderr = self._real_stderr
        if self._stdio_sink is not None:
            self._stdio_sink.close()
            self._stdio_sink = None

    def _install_inline_resize_handler(self) -> None:
        """Replace the inline driver's SIGWINCH handler.

        Textual's inline driver clears the whole visible screen (``ESC[2J``)
        on resize, blanking the native scrollback shown above the app. Clear
        only the app region instead. After the terminal reflows a narrower
        width, fragments of the old region may remain above; that is
        preferable to wiping the visible transcript.
        """
        if not hasattr(signal, "SIGWINCH") or self._driver is None:
            return
        loop = asyncio.get_running_loop()

        def on_resize(signum, frame) -> None:
            if self._quitting:
                return
            try:
                loop.call_soon_threadsafe(self._on_inline_resize)
            except RuntimeError:
                # loop closed between unmount and SIG_DFL restore
                return

        signal.signal(signal.SIGWINCH, on_resize)
        self._inline_sigwinch_installed = True

    def _restore_inline_resize_handler(self) -> None:
        """Drop our SIGWINCH handler so post-exit resizes don't hit a dead app.

        Textual's Linux inline driver already resets SIGWINCH to SIG_DFL in
        ``disable_input()``, which runs before Unmount. Restoring the previous
        handler here would reinstall Textual's dead callback. Tests use the
        headless driver, whose ``disable_input`` is a no-op, so we must reset
        ourselves. SIG_DFL is the right post-exit default in both cases.
        """
        if not self._inline_sigwinch_installed or not hasattr(signal, "SIGWINCH"):
            return
        signal.signal(signal.SIGWINCH, signal.SIG_DFL)
        self._inline_sigwinch_installed = False

    def _on_inline_resize(self) -> None:
        if self._quitting:
            return
        driver = self._driver
        if driver is None:
            return
        width, height = driver._get_terminal_size()  # type: ignore[attr-defined]
        # Between frames the cursor is parked at the caret offset from the
        # region origin (see _print_above); move to the origin and clear down.
        # Region lines are full-width, so on a narrower terminal each one the
        # terminal reflowed now spans several rows.
        # Textual parks this on App after the first inline frame. SIGWINCH can
        # fire before that, so match _print_above and don't assume it exists.
        caret = getattr(self, "_previous_cursor_position", None)
        if caret is None:
            caret = Offset(0, 0)
        old_width = self.size.width
        rows_per_line = -(-old_width // width) if 0 < width < old_width else 1
        up = caret.y * rows_per_line + (caret.x // width if width else 0)
        sequence = "\r"
        if up:
            sequence += Control.move(0, -up).segment.text
        driver.write(sequence + "\x1b[J")
        self._previous_cursor_position = Offset(0, 0)
        size = Size(width, height)
        self.post_message(events.Resize(size, size))

    def end_session(self) -> None:
        """Run SESSION_END hooks (e.g. the cost summary), like the CLI on exit.

        Called after the app has exited, so hook output reaches the terminal.
        """
        from ..tools.mcp_adapter import close_mcp_clients

        notes: list[str] = []

        def run_hooks() -> None:
            if msgs := trigger_hook(
                HookType.SESSION_END,
                logdir=self.manager.logdir,
                manager=self.manager,
            ):
                for msg in msgs:
                    self.manager.append(msg)
                    if not msg.hide:
                        notes.append(msg.content)

        try:
            try:
                # cost tracking and other session state live in the chat context
                self._chat_ctx.run(run_hooks)
            except RuntimeError:
                # a generation thread that outlived the app still holds the context
                logger.warning("Skipping session-end hooks: generation still running")
            self.manager.write(sync=True)
            # The app keeps the log's own printing quiet. A terminal that is gone
            # or can't show the text must not stop the rest of the exit.
            with contextlib.suppress(OSError, UnicodeError):
                for note in notes:
                    RichConsole().print(WithoutControls(Text(note)), end="\n\n")
        finally:
            close_mcp_clients()

    def _render_history(self) -> None:
        self._render_messages(self._start_history())
        self.query_one("#chat", VerticalScroll).anchor(False)  # for the new content
        self.call_after_refresh(self._anchor_chat)

    def _start_history(self) -> list[Message]:
        """Prepare an empty chat for the log. Returns the messages to show in it."""
        self._drawn_view = self.manager.current_view
        chat = self.query_one("#chat", VerticalScroll)
        msgs = [m for m in self.manager.log if self.show_hidden or not m.hide]
        if len(msgs) > MAX_INITIAL_MESSAGES:
            chat.mount(
                InfoMessage(
                    f"… {len(msgs) - MAX_INITIAL_MESSAGES} earlier messages not shown"
                ),
                before=self._chat_insert_point(),  # not below queued prompts
            )
            msgs = msgs[-MAX_INITIAL_MESSAGES:]
        self._flow_prev = None
        self._turn_step = None
        self._watch_burst = None
        return msgs

    def _render_messages(
        self, msgs: list[Message]
    ) -> list[tuple[Widget, Awaitable[object]]]:
        """Add messages to the chat. Returns what was mounted, to wait for it."""
        mounted: list[tuple[Widget, Awaitable[object]]] = []
        chat = self.query_one("#chat", VerticalScroll)
        before = self._chat_insert_point()
        for msg in msgs:
            if self._join_watch_burst(msg):
                continue
            widget = self._widget_for(msg)
            if not widget:
                continue
            self._watch_burst = widget if isinstance(widget, WatchBurst) else None
            slot = self._place_in_turn(widget, _flow_kind(msg), msg)
            if slot is None:
                mounted.append((widget, chat.mount(widget, before=before)))
            elif slot.is_attached:
                mounted.append((widget, slot.mount(widget)))
            else:
                slot.pending.append(widget)
        return mounted

    def _anchor_chat(self, *_: object) -> None:
        """Anchor the chat to the bottom once its content overflows.

        Anchored, it stays at the bottom as content grows or shrinks, without
        a scroll per update, until the user scrolls up (scrolling back down
        re-anchors). Not before overflowing: Textual would then bottom-align
        a short chat instead of starting it at the top.
        """
        if self._child_view is not None:
            return
        chat = self.query_one("#chat", VerticalScroll)
        height = chat.container_size.height
        if not chat.is_anchored and 0 < height < chat.virtual_size.height:
            chat.anchor()

    def _widget_for(self, msg: Message) -> Widget | None:
        if _watch_burst(msg):
            return WatchBurst(
                msg, highlight=self.highlight, expanded=self._outputs_expanded
            )
        return message_widget(
            msg,
            show_thinking=self.show_thinking,
            highlight=self.highlight,
            expanded=self._outputs_expanded,
        )

    def _join_watch_burst(self, msg: Message) -> bool:
        """Add a watch event to the row of its burst, if that is the last item."""
        row = self._watch_burst
        if row is None or _watch_burst(msg) != _watch_burst(row.events[0]):
            return False
        row.add_event(msg)
        return True

    def _print_above(self, *renderables) -> None:
        """Print rich renderables into the terminal's native scrollback,
        above the inline app (must be called on the UI thread).

        Exploits the inline driver's frame invariant: between frames the
        cursor sits at the top-left of the app region. Clear the region,
        write the content (scrolling the terminal naturally), and repaint
        the app below it.
        """
        driver = self._driver
        if driver is None:
            return

        buf = io.StringIO()
        console = RichConsole(
            file=buf,
            force_terminal=True,
            color_system="truecolor",
            width=self.size.width or 80,
        )
        for renderable in renderables:
            console.print(WithoutControls(renderable))
        # Between frames the cursor is parked at the caret position, offset
        # from the region origin by App._previous_cursor_position (see
        # App._display's inline branch). Move back to the origin, clear the
        # region and print (scrolling the terminal), which leaves the cursor at
        # the new origin. Don't move it back to the caret: on the last row that
        # goes nowhere, and the next frame would cover the last printed lines.
        caret = getattr(self, "_previous_cursor_position", None)
        sequence = ""
        if caret is not None:
            sequence += Control.move(-caret.x, -caret.y).segment.text
        driver.write(sequence + "\x1b[J" + buf.getvalue())
        self._previous_cursor_position = Offset(0, 0)
        self.refresh()

    def _show_message(self, msg: Message) -> None:
        if msg.hide and not self.show_hidden:  # e.g. token/time notices
            return
        cost_text = inline_cost_text(msg) if msg.role == "assistant" else None
        if self.inline:
            renderables = renderables_for_message(
                msg,
                self._outputs_expanded,
                show_thinking=self.show_thinking,
                highlight=self.highlight,
            )
            if cost_text:
                renderables.insert(-1, Text(cost_text, style="dim"))
            self._print_above(*renderables)
            return
        if self._join_watch_burst(msg):
            return
        widget = self._widget_for(msg)
        slot = self._place_in_turn(widget, _flow_kind(msg), msg) if widget else None
        delivered = self._delivered_widget if msg.role == "user" else None
        if delivered is not None:
            # a queued prompt becoming the message: take its place
            self._delivered_widget = None
            if widget:
                self._mount_in_chat(widget, replaces=delivered)
            else:
                delivered.remove()
        elif widget:
            self._mount_in_chat(widget, into=slot)
            self._watch_burst = widget if isinstance(widget, WatchBurst) else None
        if cost_text:
            self._mount_in_chat(CostMessage(cost_text))

    def _place_in_turn(
        self, widget: Widget, kind: str, msg: Message | None = None
    ) -> "CallResults | None":
        """Group an agent turn into one block (``group_turns``).

        A step continuing the turn drops its name and the blank line above;
        a tool result goes indented under the tool call it came from (the
        running tool's line under the step), in the turn's bar. Anything
        else (hook output, notices) keeps its own block and ends the
        grouping, so items never leave log order: a result after hook output
        isn't pulled up.

        Returns the slot under the call to mount a result in, None for the
        chat.
        """
        prev, self._flow_prev = self._flow_prev, kind
        if kind == "step":
            self._turn_step = widget
            if self._side_output_shown:  # it is above: show the agent's name again
                self._side_output_shown, prev = False, "other"
        if not self.group_turns or prev not in ("step", "result"):
            if kind == "result":
                # shown on its own (e.g. after hook output): the block is
                # interrupted, so the next step shows the agent's name again
                self._flow_prev = "other"
            return None
        if kind == "step":
            widget.add_class("turn-step")
        elif kind == "result":
            step = self._turn_step
            if isinstance(step, AssistantMessage) and msg is not None:
                call, call_id = _call_index(msg), msg.call_id
                if slot := step.call_slot(call, call_id, self.tool_format):
                    widget.add_class("turn-result")
                    step.results.append((step.result_slots.index(slot), msg))
                    return slot
            if self._side_output_shown:
                # This line mounts below the side answer, away from its step.
                # Matched results above still go under their own tool calls.
                return None
            widget.add_class("turn-result")
            # e.g. the running tool's line: under the step
            if color := _role_color_hex("assistant"):
                widget.styles.border_left = ("thick", color)
        return None

    def _take_turn_place(self, widget: Widget, replaced: Widget) -> None:
        """``widget`` replaces ``replaced`` (stream -> message) in its turn."""
        _keep_turn_place(widget, replaced)
        if self._turn_step is replaced:
            self._turn_step = widget

    def _show_info(self, text: str, error: bool = False) -> None:
        if self._rebuild_pending or self._view_changed():
            self._notices_since_pending.append((text, error))
        if self.inline:
            self._print_above(Text(text, style="red" if error else "bright_black"))
            return
        widget: Widget
        if error and self.experimental_jelly_errors:
            widget = BouncingError(text)
        else:
            widget = InfoMessage(text, error=error)
        self._place_in_turn(widget, "other")
        self._mount_in_chat(widget)

    def _mount_in_chat(
        self,
        widget: Widget,
        *,
        before: Widget | None = None,
        replaces: Widget | None = None,
        at_end: bool = False,
        into: "CallResults | None" = None,
    ) -> None:
        """Add a widget to the chat once it has rendered, never half-built.

        Markdown renders a frame or more after mounting, showing blank space
        meanwhile. The widget is mounted hidden and shown when its Markdown
        is ready, after any widget mounted before it; ``replaces`` is removed
        in that same frame, so a swap never shows a gap or a jump.

        Placement: the conversation grows above the running tool's status
        line, and both stay above queued prompts (``at_end``), which wait at
        the bottom until delivered. A tool result can go ``into`` the slot
        under its call instead.
        """
        if into is not None and not into.is_attached:
            into.pending.append(widget)  # shown with the message it is in
            return
        chat = self.query_one("#chat", VerticalScroll)
        if not at_end:  # queued prompts wait below the conversation
            self._watch_burst = None
        if before is None:
            before = replaces
        if before is None and not at_end and into is None:
            before = self._chat_insert_point()
        _stage(widget)
        if into is not None:
            mounted = into.mount(widget)
        elif before is not None:
            mounted = chat.mount(widget, before=before)
        else:
            mounted = chat.mount(widget)
        previous = self._reveal_tail
        self._reveal_tail = asyncio.create_task(
            self._reveal(widget, mounted, previous, replaces)
        )

    def _hold_input_height(self) -> None:
        """Keep the input box's height until what was submitted shows up.

        Clearing a multi-line input shrinks it at once, growing the chat,
        while the submitted message appears a few frames later (once
        rendered): the chat would slide down and back. Both change in the
        same frame instead (_reveal), or after REVEAL_TIMEOUT.
        """
        chat_input = self.query_one("#input", ChatInput)
        chat_input.styles.min_height = chat_input.outer_size.height
        self.set_timer(REVEAL_TIMEOUT, self._release_input_height)

    def _release_input_height(self) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#input", ChatInput).styles.min_height = None

    async def wait_rendered(self) -> None:
        """Wait until chat widgets and streamed text added so far are shown
        (and what they replace removed)."""
        while True:
            pending = [t for t in self._render_tasks if not t.done()]
            if (tail := self._reveal_tail) is not None and not tail.done():
                pending.append(tail)
            if not pending:
                return
            await asyncio.gather(*pending, return_exceptions=True)

    def _chat_insert_point(self) -> Widget | None:
        """Where new conversation content goes: above the tool status line,
        else above the queued prompts; None for the end of the chat."""
        chat = self.query_one("#chat", VerticalScroll)
        placeholder = self._tool_placeholder
        if placeholder is not None and placeholder.parent is chat:
            return placeholder
        queued = [w for w in self._queued_widgets if w.parent is chat]
        return queued[0] if queued else None

    async def _reveal(
        self,
        widget: Widget,
        mounted: Awaitable[object],
        previous: "asyncio.Task | None",
        replaces: Widget | None,
    ) -> None:
        try:
            if previous is not None:
                with contextlib.suppress(Exception):
                    await previous
            await mounted
            markdowns = [md.rendered.wait() for md in widget.query(ChatMarkdown)]
            if markdowns:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(_rendered(widget, markdowns), REVEAL_TIMEOUT)
        finally:
            with self.batch_update():
                if widget.is_attached:
                    _unstage(widget)
                self._release_input_height()
                if replaces is not None and replaces.is_attached:
                    replaces.remove()

    def _restore_terminal(self) -> None:
        """Reassert raw mode if tool execution reset the tty (e.g. ipython).

        Cooked mode line-buffers input (keys appear dead) and echoes typed
        chars and mouse reports as garbage. Only writes when attrs drifted,
        so it is cheap enough to call often (also runs on an interval while
        the app is alive, since tools can reset the tty mid-execution).
        """
        if self._term_attrs is None:
            return
        with contextlib.suppress(Exception):
            fd = sys.__stdin__.fileno()  # type: ignore[union-attr]
            if termios.tcgetattr(fd) != self._term_attrs:
                termios.tcsetattr(fd, termios.TCSANOW, self._term_attrs)

    @staticmethod
    def _work_key(
        logdir: Path | None, branch: str | None, child: "SubagentSnapshot"
    ) -> tuple[str, str, str, float, str]:
        return work_key(logdir, branch, child)

    def _reload_viewed_if_needed(self) -> None:
        logdir = self.manager.logdir
        stamp = viewed_stamp(logdir)
        if logdir == self._viewed_logdir:
            if stamp == self._viewed_stamp:
                return
            # Another TUI on this conversation saved markers: keep ours too.
            self._work_viewed |= load_viewed(logdir)
        else:
            self._work_viewed = load_viewed(logdir)
        self._viewed_logdir = logdir
        self._viewed_stamp = stamp

    def _mark_child_viewed(
        self,
        logdir: Path | None,
        branch: str | None,
        child: "SubagentSnapshot",
    ) -> None:
        if child.status in ("running", "unknown"):
            return
        self._work_viewed.add(self._work_key(logdir, branch, child))
        self.run_worker(self._persist_work_viewed(logdir, self._work_viewed.copy()))
        self.run_worker(self._update_work_indicator())

    async def _persist_work_viewed(
        self, logdir: Path | None, viewed: set[tuple[str, str, str, float, str]]
    ) -> None:
        def persist() -> set[tuple[str, str, str, float, str]]:
            # Both reads and the blocking cross-process save gate stay off the
            # UI loop. Capture this conversation's markers before scheduling.
            merged = viewed | load_viewed(logdir)
            save_viewed(logdir, merged)
            return merged

        merged = await asyncio.to_thread(persist)
        if self.manager.logdir == logdir:
            self._work_viewed |= merged

    def _work_unread(
        self, logdir: Path | None, branch: str | None, child: "SubagentSnapshot"
    ) -> bool:
        """True when a finished child's transcript has not been opened."""
        return is_unviewed(self._work_viewed, logdir, branch, child)

    def _work_attention(
        self, logdir: Path | None, branch: str | None, child: "SubagentSnapshot"
    ) -> bool:
        return needs_attention(
            child.status, viewed=not self._work_unread(logdir, branch, child)
        )

    async def _update_work_indicator(self) -> None:
        """Read child logs off-loop, even while a modal covers the parent."""
        from ..tools.subagent import subagent_snapshots
        from ..tools.watch import watch_snapshots

        logdir, branch = self.manager.logdir, self.manager.current_branch
        children = await asyncio.to_thread(
            subagent_snapshots, logdir, parent_branch=branch
        )
        # Textual prunes the DOM on shutdown before on_unmount sets _quitting,
        # so a tick resuming from the thread may find the indicator gone.
        if (
            self._quitting
            or not self.is_running
            or self.manager.logdir != logdir
            or self.manager.current_branch != branch
        ):
            return
        watches = watch_snapshots(logdir, branch=branch)
        self._reload_viewed_if_needed()
        running = sum(c.status == "running" for c in children)
        attention = sum(
            self._work_attention(self.manager.logdir, self.manager.current_branch, c)
            for c in children
        )
        armed = sum(w.status == "armed" for w in watches)
        jobs = len(running_background_jobs(logdir, branch))
        indicator = self.screen_stack[0].query_one("#work-indicator", Static)
        # one line that never wraps: a count change must not grow the bottom
        # area and push the composer around
        line = format_work_indicator(
            running=running, armed=armed, attention=attention, jobs=jobs
        )
        indicator.update(Text(line or "", no_wrap=True, overflow="ellipsis"))
        self._set_parent_display(indicator, line is not None)

    def _update_status(self, run_statusline: bool = True) -> None:
        parts = []
        model = self._model
        request_tokens: int | None = None
        if model:
            parts.append(model.full)
            try:
                request_tokens = last_provider_input_tokens(
                    self.manager.log.messages, model.full
                )
                if self._log_tokens is not None:
                    parts.append(
                        format_context_status(
                            self._log_tokens, model.context, request_tokens
                        )
                    )
            except Exception:  # token counting must never break the UI
                pass
            if run_statusline:  # not when only showing a finished count
                self._request_token_count()
        cost = sum(e.cost for e in self._session_costs.snapshot_entries())
        if cost:
            parts.append(f"${cost:.2f}")
        parts.append(self.state)
        if self.prompt_queue:
            parts.append(f"{len(self.prompt_queue)} queued")
        if self._statusline_cmd and run_statusline:
            self._statusline_stats.update(self.manager.log.messages)
            self._request_statusline(
                build_payload(
                    session=self.manager.logdir.name,
                    name=self._conversation_name,
                    logdir=self.manager.logdir,
                    workspace=self.workspace,
                    model=model.full if model else None,
                    context_size=model.context if model else None,
                    tokens=request_tokens,
                    cost=cost,
                    duration_ms=int((time.monotonic() - self._started) * 1000),
                    state=self.state,
                    queued=len(self.prompt_queue),
                    stats=self._statusline_stats,
                )
            )
        if not self._statusline_output:
            self.query_one("#status", Static).update(Text(" | ".join(parts)))
        if self.inline:
            self._update_queued_view()

    def _request_token_count(self) -> None:
        """Count the log's tokens; while a count runs, one more follows it."""
        self._token_count_due = True
        if not self._counting_tokens:
            self._counting_tokens = True
            # The function, not its coroutine: quitting may cancel it unstarted.
            count: Callable[[], Awaitable[None]] = self._count_log_tokens
            self.run_worker(count, group="token-count")

    async def _count_log_tokens(self) -> None:
        """Count off the event loop: a long log, or the first use of a tokenizer
        (which may download it), can take seconds, and typing would freeze."""
        try:
            while self._token_count_due and (model := self._model):
                self._token_count_due = False
                try:
                    tokens = await asyncio.to_thread(
                        len_tokens, list(self.manager.log.messages), model.model
                    )
                except Exception:  # token counting must never break the UI
                    logger.debug("counting the log's tokens failed", exc_info=True)
                    continue
                if self._quitting or not self.is_running:
                    return
                if tokens != self._log_tokens:
                    self._log_tokens = tokens
                    self._update_status(run_statusline=False)
        finally:
            self._counting_tokens = False

    def _update_queued_view(self) -> None:
        """Show pending prompts above the input (inline mode)."""
        # the view is capped at MAX_QUEUED_SHOWN lines (CSS max-height)
        shown = self.prompt_queue
        if len(shown) > MAX_QUEUED_SHOWN:
            shown = shown[: MAX_QUEUED_SHOWN - 1]
        lines = [
            f"⏳ queued: {_summarize(_queued_prompt_text(item), maxlen=100)}"
            for item in shown
        ]
        if hidden := len(self.prompt_queue) - len(shown):
            lines.append(f"   … +{hidden} more queued")
        text = Text("\n".join(lines))
        queued = self.query_one("#queued", Static)
        queued.update(text)
        self._set_parent_display(queued, bool(self.prompt_queue))

    def _set_parent_display(self, widget: Widget, visible: bool) -> None:
        """Remember live parent visibility without exposing inline rows in a child."""
        if self._child_view is not None:
            for i, (parent_widget, _) in enumerate(self._parent_visibility):
                if parent_widget is widget:
                    self._parent_visibility[i] = (widget, visible)
                    widget.display = False
                    return
        widget.display = visible

    def _request_statusline(self, payload: dict) -> None:
        """Run the statusline command off the UI thread; while one runs, keep
        only the latest payload, sent when it finishes."""
        if self._statusline_running:
            self._statusline_pending = payload
            return
        self._statusline_running = True
        self.run_worker(
            functools.partial(self._statusline_worker, payload),
            thread=True,
            group="statusline",
        )

    def _statusline_worker(self, payload: dict) -> None:
        output = run_statusline(self._statusline_cmd or "", payload, self.workspace)
        if not self._quitting:
            self.call_from_thread(self._show_statusline, output)

    def _show_statusline(self, output: str | None) -> None:
        self._statusline_running = False
        self._statusline_output = output
        try:
            self.query_one("#status", Static)
        except NoMatches:  # shutting down: the screen is gone
            return
        if output:
            self.query_one("#status", Static).update(Text.from_ansi(output))
        else:
            self._update_status(run_statusline=False)  # the built-in status
        if (payload := self._statusline_pending) is not None:
            self._statusline_pending = None
            self._request_statusline(payload)

    # ------------------------------------------------- conversation name

    def _read_conversation_name(self) -> str | None:
        try:
            return ChatConfig.from_logdir(self.manager.logdir).name or None
        except Exception:  # the name is cosmetic: never break the UI over it
            logger.debug("Failed to read conversation name", exc_info=True)
            return None

    def _write_title(self, push: bool = False) -> None:
        """Set the terminal title to ``gptme: <name>`` (the ID until named).

        Written through Textual's driver on the UI thread, like
        _report_program_status: stdout is captured while the app runs.
        """
        if self._quitting or self._driver is None:
            return
        title = app_title(self._conversation_name or self.manager.logdir.name)
        try:
            self._driver.write((PUSH_TITLE if push else "") + title_sequence(title))
        except OSError:
            pass  # optional metadata must not break the UI

    def _refresh_conversation_name(self) -> None:
        """UI thread: show the current conversation's saved name.

        Reads config.toml rather than trusting a caller's value: it is the
        source of truth after /rename, /fork or a concurrent auto-name.
        """
        logdir = self.manager.logdir
        name = self._read_conversation_name()
        if name == self._conversation_name and logdir == self._named_logdir:
            return
        self._conversation_name = name
        self._named_logdir = logdir
        if self._quitting:  # e.g. a name generated while the app exited
            return
        self._write_title()
        self._update_status()

    def _apply_auto_name(self, logdir: Path) -> None:
        """UI thread: an auto-name was saved for *logdir*."""
        # a name for the conversation forked from must not reach the fork
        if logdir == self.manager.logdir:
            self._refresh_conversation_name()

    def _on_auto_named(self, logdir: Path, name: str) -> None:
        """Naming thread: tell the UI thread a name was saved for *logdir*."""
        # the app may have exited while the name was generated
        with contextlib.suppress(Exception):
            self.call_from_thread(self._apply_auto_name, logdir)

    def _report_program_status(self, state: State, kind: Kind | None = None) -> None:
        """Write on the UI thread through Textual, never the captured stdout."""
        if (self._quitting and state != "clear") or self._driver is None:
            return
        if os.environ.get("GPTME_PROGRAM_STATUS") == "0":
            return
        report = (state, kind)
        if report == self._last_program_status:
            return
        try:
            self._driver.write(encode_report(state, kind))
        except OSError:
            return  # optional metadata must not break the UI
        self._last_program_status = report

    def _sync_program_status(self) -> None:
        if isinstance(self.screen, ElicitScreen):
            self._report_program_status("blocked", "question")
        elif isinstance(self.screen, (ConfirmScreen, UrlConfirmScreen)):
            self._report_program_status("blocked", "permission")
        elif self.state == "awaiting confirmation":
            self._report_program_status("blocked", "permission")
        elif self.generating:
            self._report_program_status("working")
        else:
            self._report_program_status(self._terminal_outcome)

    def _set_state(self, state: str) -> None:
        self.state = state
        if self._child_view is not None:
            from .child_view import ChildView

            if isinstance(self._child_view, ChildView):
                self._child_view.update_parent_status()
        self._sync_program_status()
        self._update_status()

    # -------------------------------------------------------------- input

    def on_chat_input_completions_changed(
        self, event: ChatInput.CompletionsChanged
    ) -> None:
        """Show or hide the tab-completion overlay above the input."""
        try:
            w = self.query_one("#completions", Static)
        except Exception:
            return
        candidates = event.candidates
        if len(candidates) <= 1:
            w.display = False
            return
        max_visible = 8
        start = max(
            0,
            min(
                event.selected - max_visible // 2,
                len(candidates) - max_visible,
            ),
        )
        visible = candidates[start : start + max_visible]
        t = Text()
        for i, c in enumerate(visible, start=start):
            prefix = "▶ " if i == event.selected else "  "
            style = "bold" if i == event.selected else "dim"
            t.append(f"{prefix}{c}\n", style=style)
        w.update(t)
        w.display = True

    async def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        chat_input = self.query_one("#input", ChatInput)
        if self._child_view is not None:
            # ChildView owns its composer; never route it to parent.
            if event._sender is chat_input:
                # Keep submits delayed by opening the view in arrival order.
                # close_child restores the batch before any newer draft. An empty
                # Enter leaves no text to restore.
                if event.value.strip():
                    self._pending_parent_submissions.append(event.value)
            return
        text = event.value.strip()
        if text:
            chat_input._push_history(text)
            if self._web_restart_pending is not None:
                # new input wins over a /restart web still being checked
                self._web_restart_pending = None
                self._show_info("Cancelled /restart web: new input was submitted.")
        logger.debug(
            "input submitted: %r (generating=%s, queue=%d)",
            text[:80],
            self.generating,
            len(self.prompt_queue),
        )
        # Sent while a dialog waits for its answer (see DialogScreen): queue it,
        # so that no turn starts under the dialog and none opens on top of it.
        in_dialog = isinstance(self.screen, DialogScreen)
        if not text:
            # empty submit resumes generation (e.g. after interrupt/decline)
            if not self.generating and not in_dialog and self._can_resume():
                self._start_generation()
            return

        if is_message_command(text) and (self.generating or not in_dialog):
            # A real /command; paths like /tmp/foo.md fall through as prose.
            # Explicit @paths are attached by _submit via include_paths.
            self._handle_command(text, from_user=True)
            return
        if in_dialog:
            self._enqueue_prompt(text)  # its URLs are asked about when it is sent
        elif self.generating and extract_urls(text):
            # confirm URL fetching now, not when the queued prompt is sent
            self.push_screen(
                UrlConfirmScreen(extract_urls(text), not has_pasted_urls(text)),
                callback=lambda confirmed: self._enqueue_confirmed(text, confirmed),
            )
        elif self.generating:
            self._enqueue_prompt(text)
        else:
            await self._submit(text)

    def _enqueue_confirmed(self, text: str, confirmed: list[str] | None) -> None:
        """Queue a prompt whose URLs were confirmed (or declined) at queue time."""
        msg = Message("user", text, quiet=True)
        self._confirmed_urls[id(msg)] = confirmed or []
        if self.generating:
            self._enqueue_prompt(msg)
        elif self._interrupt_event.is_set():
            # the turn was interrupted meanwhile: hand the text back, as for
            # the rest of the queue, instead of starting a new turn
            self._confirmed_urls.pop(id(msg))
            chat_input = self.query_one("#input", ChatInput)
            chat_input._set_text(_restore_input_text(chat_input.text, text))
        else:  # the turn ended while the dialog was open
            self.call_later(self._submit, msg)

    def _can_resume(self) -> bool:
        # Notices, such as the jobs that quitting stopped, leave nothing to answer.
        turns = turn_messages(self.manager.log)
        last = next((m for m in reversed(turns) if not m.hide), None)
        return last is not None and last.role != "assistant"

    # commands that take over the terminal (e.g. spawn $EDITOR), which would
    # corrupt the TUI display
    UNSUPPORTED_COMMANDS = frozenset({"edit"})

    def _request_exit(self) -> None:
        """Request a clean exit, marking us as quitting first.

        ``_quitting`` gates queued-prompt draining and worker callbacks, so it
        must be set before ``exit()``: otherwise a prompt queued behind a
        ``/quit`` or ``/restart`` command would still be submitted (and even
        start a generation) while the app is shutting down.
        """
        self._quitting = True
        self.exit()

    def _handle_command(self, text: str, *, from_user: bool = False) -> None:
        """Run a slash-command through the CLI command registry."""

        cmd = text.split()[0].lstrip("/")
        if cmd in ("quit", "q"):  # TUI-local alias for /exit
            self._request_exit()
            return
        if cmd == "display":  # TUI-local: display only, allowed while working
            self._display_command(text.split()[1:])
            return
        if cmd == "log":  # would print nothing: the messages are on screen
            if "--hidden" in text.split():
                self._display_command(["hidden", "on"])
            else:
                self._show_info(
                    "The conversation is shown above; /display hidden also shows "
                    "the messages that are normally left out."
                )
            return
        if cmd in self.UNSUPPORTED_COMMANDS:
            self._show_info(
                f"/{cmd} takes over the terminal and is not supported in the "
                "TUI; switch to the CLI with /restart cli to use it."
            )
            return
        if self.generating:
            if cmd in SIDE_COMMANDS:
                self._start_side_command(text, cmd)
                return
            allowed = ", ".join(f"/{c}" for c in sorted(SIDE_COMMANDS))
            self._show_info(
                f"/{cmd} can't run while the agent is working; retry when idle. "
                f"These can: {allowed}, /display, /log, /quit."
            )
            return
        if cmd == "exit":
            # The shared command runs the session-end hooks while the app is on
            # screen, where nothing they say is shown: closing the shell there
            # left end_session() no background jobs to name. Exit instead, and
            # let end_session() run them once, after the app has closed.
            self._request_exit()
            return
        if cmd == "restart":
            # The shared command prompts on stdin and execs in place, which
            # can't work under Textual: exit cleanly, main() re-execs (or
            # opens the web UI). Check the target first so a failure keeps
            # the session open.
            try:
                target = parse_restart_target(text.split()[1:])
            except RestartError as e:
                self._show_info(str(e))
                return
            if target == "web":
                # network checks: off the event loop so the UI stays responsive
                self._show_info("Looking for a gptme-server…")
                self._web_restart_seq += 1
                self._web_restart_pending = self._web_restart_seq
                self.run_worker(
                    functools.partial(self._web_restart_worker, self._web_restart_seq),
                    thread=True,
                    group="restart",
                )
                return
            self._request_restart("cli" if target == "cli" else None, None)
            return

        msg = Message("user", text, quiet=True)
        before = self.manager.log.messages
        self.manager.append(msg)
        # Off the event loop: commands like /compact call the LLM and would
        # freeze the UI. Input queues meanwhile, as during generation.
        self.generating = True
        self._interrupt_event.clear()  # only a Ctrl+C during this command counts
        self._terminal_outcome = "done"
        self._set_state(f"running /{cmd}…")
        self.run_worker(
            functools.partial(
                self._command_worker, msg, cmd, before, from_user=from_user
            ),
            thread=True,
            group="command",
        )

    def _show_beside_turn(self, text: str, error: bool) -> None:
        """Show a side command's output. A tool's result still goes under its
        call; the agent's next step starts a new block, with its name."""
        flow = self._flow_prev
        self._show_info(text, error)
        self._flow_prev = flow
        self._side_output_shown = True

    def _start_side_command(self, text: str, cmd: str) -> None:
        """Run a read-only command beside the running turn, and show its output."""
        if cmd == "btw":
            self.notify("Answering your side question…")

        def work() -> None:
            self._side_threads.add(threading.get_ident())
            try:
                output, error = run_side_command(text, self.manager), False
            except Exception as e:
                logger.exception("Side command failed")
                output, error = f"Command failed: {e}", True
            finally:
                self._side_threads.discard(threading.get_ident())
            if self._quitting:
                return
            # It appears amid the agent's output: say what it answers.
            shown = f"{text}\n\n{_plain_output(output)}"
            # The app can close between the check above and this call.
            with contextlib.suppress(RuntimeError):
                self.call_from_thread(self._show_beside_turn, shown, error)

        # A copy of the chat context: the turn is inside the context itself.
        # A daemon thread, so that quitting does not wait for the model.
        threading.Thread(
            target=self._chat_ctx.copy().run,
            args=(work,),
            name=f"side-{cmd}",
            daemon=True,
        ).start()

    def _command_worker(
        self,
        msg: Message,
        cmd: str,
        before: list[Message],
        *,
        from_user: bool = False,
    ) -> None:
        self._generation_thread = threading.get_ident()
        self._step_processes = start_tracking()
        result = _CommandResult(handled=True)
        try:
            with self._step_lock:
                self._in_step = True
            if not self._interrupt_event.is_set() and not self._quitting:
                result = self._execute_command(msg, cmd, from_user=from_user)
        except KeyboardInterrupt:
            pass
        finally:
            self._leave_step()
            self._restore_terminal()
        if self._interrupt_event.is_set():
            self.manager.append(Message("system", INTERRUPT_CONTENT))
        # from (a copy of) the chat context, like the generation worker: the
        # callback, and widgets it mounts (e.g. the chat re-rendered after
        # /compact), run in the context it's sent from, and this thread's own
        # is empty: config would be a default one, without the agent's name.
        # A copy: the callback enters _chat_ctx itself (a context can't be
        # entered twice at once).
        self._chat_ctx.copy().run(
            self.call_from_thread, self._background_command_done, cmd, before, result
        )

    def _background_command_done(
        self, cmd: str, before: list[Message], result: _CommandResult
    ) -> None:
        self.generating = False
        if self._quitting:
            return
        # /replay runs tools: their output follows as the command's own
        self._stop_running_tool()
        self._clear_tool_placeholder()
        if self._rebuild_pending:
            self._rebuild_chat()
        if self._interrupt_event.is_set():
            # Interrupted (e.g. Esc during /compact): back at the prompt, as
            # in _generation_done, while _dispatch_queue restores queued input.
            self._terminal_outcome = "idle"
        else:
            self._terminal_outcome = "error" if result.error else "done"
        self._set_state("idle")
        self._finish_command(cmd, before, result)
        if not self.generating and not self._quitting:
            # e.g. /skill:<name> already started a turn, which dispatches later
            self.call_later(self._dispatch_queue)

    def _execute_command(
        self, msg: Message, cmd: str, *, from_user: bool = False
    ) -> _CommandResult:
        """Run a registry command, capturing output. Thread-safe: no UI calls."""
        # capture command output (print/rich console both write to sys.stdout);
        # give commands an empty stdin so ones that prompt interactively fail
        # fast (EOFError) instead of hanging the UI on a raw-mode tty
        buf = io.StringIO()
        real_stdin = sys.stdin
        try:
            sys.stdin = io.StringIO("")
            with contextlib.redirect_stdout(buf):
                # run inside the chat context so state changes (e.g. /model
                # switching the default-model ContextVar) are seen by workers
                def execute_owned_command() -> bool:
                    with skill_invocation_owner(
                        self.manager.logdir, self._skill_session_id
                    ):
                        # Capture these commands' printed results in the TUI,
                        # without weakening quiet output in subagent threads.
                        output_format = get_output_format()
                        try:
                            if cmd in ("summarize", "replay"):
                                set_output_format("text")
                            return execute_cmd(
                                msg,
                                self.manager,
                                from_user=from_user,
                                ask=functools.partial(self._ask_for_command, cmd),
                            )
                        finally:
                            set_output_format(output_format)

                handled = self._chat_ctx.run(execute_owned_command)
        except SystemExit:  # /exit
            return _CommandResult(exit=True)
        except (EOFError, RuntimeError) as e:
            # interactive prompts hit the empty stdin (EOFError), or fail on
            # an event loop; other RuntimeErrors are real failures
            if isinstance(e, RuntimeError) and "event loop" not in str(e):
                logger.exception("Command failed")
                return _CommandResult(error=f"Command failed: {e}")
            return _CommandResult(
                error=f"/{cmd} needs interactive input, which the TUI doesn't "
                f"support; pass arguments directly (e.g. /{cmd} <args>) or "
                "use the CLI."
            )
        except Exception as e:
            logger.exception("Command failed")
            reason = describe_provider_failure(e) if is_provider_error(e) else str(e)
            return _CommandResult(error=f"Command failed: {reason}")
        finally:
            sys.stdin = real_stdin
        return _CommandResult(handled=handled, output=_plain_output(buf.getvalue()))

    def _finish_command(
        self, cmd: str, before: list[Message], result: _CommandResult
    ) -> None:
        if result.exit:
            self._request_exit()
            return
        if result.error:
            # The model would otherwise answer what a failed command left at the
            # end of the log: its own line and partial output (as in execute_cmd).
            messages = self.manager.log.messages
            if len(messages) > len(before) and messages[: len(before)] == before:
                self.manager.undo(len(messages) - len(before), quiet=True)
            self._show_info(result.error, error=True)
            return
        self._model = self._chat_ctx.run(get_default_model)
        # Sync tool format — /model may have called set_tool_format()
        self.tool_format = self._chat_ctx.run(get_tool_format)
        if self.manager.log.messages != before:
            # command changed the log (undo, appended messages, …): re-render
            self._rebuild_chat()
        if result.output:
            self._show_info(result.output)
        if not result.handled:
            logger.warning("Command %r not handled by registry", cmd)
            self._show_info(f"Unknown command: /{cmd}")
        else:
            # Commands like /skill:<name> queue a follow-up user prompt.
            # Drain it and start a turn, matching the CLI chat loop.
            self._drain_command_queued_prompts()
        # e.g. /rename, /fork
        self._refresh_conversation_name()
        self._update_status()
        self.post_message(self.NotificationReady())

    def _display_command(self, args: list[str]) -> None:
        """``/display [thinking|outputs|hidden|highlight|grouping] [on|off]``: display-only settings.

        No setting lists the current state; no value toggles.
        """
        usage = "Usage: /display [thinking|outputs|hidden|highlight|grouping] [on|off]"
        # name -> (current value, setter, on/off wording)
        settings = {
            "thinking": (self.show_thinking, self._set_thinking, ("shown", "hidden")),
            "outputs": (
                self._outputs_expanded,
                self._set_outputs,
                ("expanded", "collapsed"),
            ),
            "hidden": (
                self.show_hidden,
                self._set_hidden,
                ("messages shown", "messages hidden"),
            ),
            "highlight": (self.highlight, self._set_highlight, ("on", "off")),
            "grouping": (self.group_turns, self._set_group_turns, ("on", "off")),
        }
        if not args:
            state = ", ".join(
                f"{name}: {words[0] if value else words[1]}"
                for name, (value, _, words) in settings.items()
            )
            self._show_info(f"{state}\n{usage}")
            return
        name = args[0].lower()
        value = args[1].lower() if len(args) > 1 else None
        if name not in settings or len(args) > 2:
            self._show_info(usage, error=True)
            return
        current, setter, words = settings[name]
        if value is None:
            on = not current
        elif value in _ON:
            on = True
        elif value in _OFF:
            on = False
        else:
            self._show_info(usage, error=True)
            return
        setter(on)
        note = " (applies to new output)" if self.inline else ""
        if name == "grouping" and self.inline:
            note = " (full-screen mode only: inline output isn't grouped)"
        elif self.generating and not self.inline and name in REBUILDING_SETTINGS:
            note = " (new output now; earlier messages when this turn ends)"
        self._show_info(f"{name.capitalize()} {words[0 if on else 1]}{note}.")

    def _set_group_turns(self, on: bool) -> None:
        """Grouped: an agent turn is one block, tool results under their step.
        Flat: one block per log message (closer to the log; for debugging)."""
        self.group_turns = on
        self._rebuild_chat()

    def _set_hidden(self, on: bool) -> None:
        self.show_hidden = on
        self._rebuild_chat()

    def _set_highlight(self, on: bool) -> None:
        self.highlight = on
        self._rebuild_chat()

    def _refocus_input_after_toggle(self) -> None:
        # Clicking a title focuses it (drawn bold) and takes keyboard focus
        # from the input; hand it back so typing keeps working.
        if self._child_view is not None:
            self._child_view.query_one("#child-input").focus()
        elif not isinstance(self.screen, ModalScreen):
            self.query_one("#input").focus()

    # Textual posts the Toggled subclasses, whose handler names differ
    def on_collapsible_expanded(self, event: Collapsible.Expanded) -> None:
        self._refocus_input_after_toggle()

    def on_collapsible_collapsed(self, event: Collapsible.Collapsed) -> None:
        self._refocus_input_after_toggle()

    def _set_thinking(self, on: bool) -> None:
        self.show_thinking = on
        if self._stream_widget is not None:
            self._stream_widget.show_thinking = on
            self._stream_widget._refresh_thinking_display()
        if not self.inline:
            for block in self.query(".thinking-block").results(Collapsible):
                block.collapsed = not on

    def _drain_command_queued_prompts(self) -> None:
        """Turn durable prompts queued by a command into a TUI user turn.

        Skill commands write to the durable prompt queue instead of yielding a
        message. The CLI drains that queue at the top of its chat loop; without
        this, the prompt sits until a CLI session opens the same log.
        """
        drained = drain_prompt_queue(
            self.manager.logdir, branch=self.manager.current_branch
        )
        if not drained:
            return
        first, *rest = drained
        self.manager.append(first)
        self._show_message(first)
        # Keep drained Message objects so later batched skill prompts retain
        # skill_invocation_id instead of being rebuilt from content strings.
        self.prompt_queue.extend(rest)
        self._start_generation()

    def _rebuild_chat(self) -> None:
        if self.inline:
            # scrollback can't be rewritten; the change is noted via output
            return
        if self.generating:
            # the live stream/tool widgets would be removed from under the
            # running turn: rebuild once it ends (_generation_done)
            self._rebuild_pending = True
            return
        self._rebuild_pending = False
        self._queued_widgets.clear()  # removed with the rest, mounted again below
        chat = self.query_one("#chat", VerticalScroll)
        chat.remove_children()
        self._render_history()
        self._remount_queued_prompts()
        self._show_notices_again()

    def _show_notices_again(self) -> None:
        """E.g. the error that ended the turn: not in the log, keep it shown."""
        if self._rebuild_pending:
            return  # that rebuild shows them
        notices, self._notices_since_pending = self._notices_since_pending, []
        for text, error in notices:
            self._show_info(text, error=error)

    def _view_changed(self) -> bool:
        """Whether the log was compacted since it was drawn, by a hook or by a
        step recovering from a context overflow."""
        # scrollback can't be rewritten
        return not self.inline and self.manager.current_view != self._drawn_view

    def _redraw_compacted(self) -> bool:
        """Show a compacted log between two steps. In the worker.

        Drawn a few messages at a time: a long chat takes a second or more,
        and the user may be typing. False if there was nothing to draw, or not
        now.
        """
        msgs = self.call_from_thread(self._start_redraw)
        if msgs is None:
            return False
        for start in range(0, len(msgs), REDRAW_BATCH):
            if self._quitting:
                break
            self.call_from_thread(
                self._redraw_batch,  # type: ignore[arg-type]
                msgs[start : start + REDRAW_BATCH],
            )
        self.call_from_thread(self._show_notices_again)
        return True

    def _start_redraw(self) -> list[Message] | None:
        if not self._view_changed():
            return None
        if self._reading_back():
            self._rebuild_pending = True  # see _rebuild_when_back
            return None
        self._rebuild_pending = False  # this draws the current log
        # The step is over, so nothing streams into the widgets removed here.
        self._clear_stream_view()
        self._clear_tool_placeholder()
        self._provisional_assistant = None
        self._message_pre_rendered = False
        chat = self.query_one("#chat", VerticalScroll)
        chat.remove_children(
            [w for w in chat.children if w not in self._queued_widgets]
        )
        chat.anchor(False)
        return self._start_history()

    async def _redraw_batch(self, msgs: list[Message]) -> None:
        widgets = []
        for widget, mounted in self._render_messages(msgs):
            await mounted
            widgets.append(widget)
        self.call_after_refresh(self._anchor_chat)
        # Textual paints nothing while any Markdown is being built. Without a
        # pause between batches, typed keys would show only after the last one.
        markdowns = [
            md.rendered.wait()
            for widget in widgets
            for md in widget.query(ChatMarkdown)
        ]
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                _rendered(self.query_one("#chat"), markdowns), REVEAL_TIMEOUT
            )

    def _reading_back(self) -> bool:
        """Whether the user has scrolled up, away from the end of the chat."""
        chat = self.query_one("#chat", VerticalScroll)
        # is_anchored stays true while the user has scrolled up
        return chat.is_anchored and chat._anchor_released

    def _rebuild_when_back(self) -> None:
        """Do a rebuild that waited for the user to scroll back to the end."""
        if self._rebuild_pending and not self.generating and not self._reading_back():
            self._rebuild_chat()

    def _remount_queued_prompts(self) -> None:
        """Queued prompts live only in the TUI, not the log.

        Commands that rebuild the chat (``/model``, ``/display highlight``, …)
        would otherwise drop the waiting widgets while the queue still runs.
        """
        self._queued_widgets.clear()
        for prompt in self.prompt_queue:
            widget = UserMessage(_queued_prompt_text(prompt), queued=True)
            self._queued_widgets.append(widget)
            self._mount_in_chat(widget, at_end=True)

    async def _submit(self, prompt: str | Message) -> None:
        if isinstance(prompt, Message):
            msg = prompt
            text = msg.content
        else:
            text = prompt
            msg = Message("user", text, quiet=True)
        # Confirm before fetching any URLs, matching CLI behavior (TUI can't
        # use prompt_toolkit's sync dialog inside the running event loop).
        # A callback, not push_screen_wait: callers aren't workers (#3351).
        urls = extract_urls(text)
        if isinstance(prompt, Message) and id(prompt) in self._confirmed_urls:
            # confirmed when it was queued
            self._send(msg, self._confirmed_urls.pop(id(prompt)))
        elif urls:
            self.push_screen(
                UrlConfirmScreen(urls, not has_pasted_urls(text)),
                callback=lambda confirmed: self._send(msg, confirmed),
            )
        else:
            self._send(msg, None)

    def _send(self, msg: Message, pre_confirmed_urls: list[str] | None) -> None:
        if pre_confirmed_urls and not self.generating and not self._quitting:
            # Fetching approved URLs can be slow: do it in the generation
            # worker so the event loop stays responsive (#4771).
            self._pending_fetch = (msg, pre_confirmed_urls)
            self._start_generation()
            return
        self._report_program_status("working")
        msg = include_paths(msg, self.workspace, pre_confirmed_urls=pre_confirmed_urls)
        self.manager.append(msg)
        self._show_message(msg)
        self._start_generation()

    # --------------------------------------------------------- generation

    def _start_generation(self) -> None:
        if self.generating or self._quitting:
            return
        logger.debug("starting generation worker")
        self._terminal_outcome = "done"
        # Snapshot the submitted prompt before hooks or generation mutate the log.
        prompt = (
            self._pending_fetch[0]
            if self._pending_fetch is not None
            else next((m for m in reversed(self.manager.log) if m.role == "user"), None)
        )
        self._active_skill_invocation_id = (
            prompt.metadata.get("skill_invocation_id")
            if prompt and prompt.metadata
            else None
        )
        self.generating = True
        self._interrupt_event.clear()
        self._set_state("generating")
        self.run_worker(
            self._generation_worker, thread=True, exclusive=True, group="generation"
        )

    def _web_restart_worker(self, request: int) -> None:
        """Thread worker: check the web UI can take over, then exit to it."""
        try:
            url = prepare_web_switch(self.manager.logdir.name)
        except RestartError as e:
            self.call_from_thread(self._finish_web_check, request, str(e))
            return
        self.call_from_thread(self._finish_web_check, request, None, url)

    def _finish_web_check(
        self, request: int, error: str | None, url: str | None = None
    ) -> None:
        """Back on the UI thread: act on the web check if it's still current."""
        if self._web_restart_pending != request:
            return  # cancelled by new input, or superseded by a newer check
        self._web_restart_pending = None
        if error is not None:
            self._show_info(error)
        else:
            self._request_restart(None, url)

    def _request_restart(self, target: Interface | None, web_url: str | None) -> None:
        """Exit so main() re-execs into ``target`` (or opens ``web_url``)."""
        if self.generating or len(self.screen_stack) > 1:
            # e.g. a prompt started while the web check ran, or a dialog
            # (tool/URL confirmation) is open: don't drop it by exiting
            self._show_info("Not restarting: the agent is busy; retry when idle.")
            return
        self.manager.write(sync=True)
        self.restart_requested = True
        self.restart_target = target
        self.restart_web_url = web_url
        self._request_exit()

    def _generation_worker(self) -> None:
        """Thread worker: run the step loop inside the captured chat context."""
        self._generation_thread = threading.get_ident()
        pending, self._pending_fetch = self._pending_fetch, None
        self._chat_ctx.run(self._generation_turn, pending)

    def _generation_turn(self, pending: tuple[Message, list[str]] | None) -> None:
        """Fetch a pending prompt's approved URLs, then run the step loop."""
        if pending is not None:
            prompt, urls = pending
            try:
                msg = include_paths(prompt, self.workspace, pre_confirmed_urls=urls)
            except Exception as e:
                # Keep the typed prompt; it just lacks the fetched content.
                logger.exception("Error fetching prompt URLs")
                self.manager.append(prompt)
                if not self._quitting:
                    self.call_from_thread(self._generation_failed)
                    self.call_from_thread(self._show_message, prompt)
                    self.call_from_thread(self._show_info, f"Error: {e}", True)
                return
            # Persist first: Ctrl+C or quit during the fetch keeps the prompt.
            self.manager.append(msg)
            if self._quitting:
                return
            self.call_from_thread(self._show_message, msg)
            if self._interrupt_event.is_set():
                return
        self._generation_body()

    def _tui_tool_start_hook(
        self, data: ToolExecutePreData
    ) -> Generator[Message, None, None]:
        """TOOL_EXECUTE_PRE, on the worker thread: show the starting tool call."""
        # only this TUI's own turn, not e.g. a thread-mode subagent's tools
        if data.tool_use is not None and (
            threading.get_ident() == self._generation_thread
        ):
            running = _RunningTool.from_tool_use(data.tool_use)
            with contextlib.suppress(Exception):  # never block the tool
                self.call_from_thread(self._on_tool_start, running)
        yield from ()

    def _on_tool_start(self, running: _RunningTool) -> None:
        if not self.inline and self._stream_widget is not None:
            # render the streamed response now, not after its tools finish;
            # the last chunks go straight into the final message: rendering
            # them in the stream widget about to be replaced would re-lay it
            # out mid-swap (its height wobbles while Markdown re-parses)
            with self._stream_lock:
                pending = "".join(self._stream_pending)
                self._stream_pending.clear()
                self._stream_flush_scheduled = False
            content = self._stream_widget._buffer + pending
            self._finalize_stream_in_place(Message("assistant", content))
            self._provisional_assistant = self._last_assistant_widget()
        else:
            self._flush_stream()
        self._running_tool = running
        self._set_state(f"running {running.tool}")
        self._show_tool_placeholder()
        self._tick_running_tool()
        if self._running_tool_timer is None:
            self._running_tool_timer = self.set_interval(1, self._tick_running_tool)

    def _last_assistant_widget(self) -> Widget | None:
        assistants = self.query_one("#chat", VerticalScroll).query(AssistantMessage)
        return assistants.last() if assistants else None

    def _tick_running_tool(self) -> None:
        if (running := self._running_tool) is None:
            return
        waiting = self.state == "awaiting confirmation"
        text = running.render_waiting() if waiting else running.render()
        if self.inline:
            self.query_one("#live", Static).update(text)
        elif self._tool_placeholder is not None:
            self._tool_placeholder.set_running(text)

    def _after_confirm(self) -> None:
        if (running := self._running_tool) is not None:
            running.started = time.monotonic()  # time running, not awaiting you
            self._set_state(f"running {running.tool}")
            self._tick_running_tool()
        else:
            self._set_state("executing tools")

    def _stop_running_tool(self) -> None:
        self._running_tool = None
        if self._running_tool_timer is not None:
            self._running_tool_timer.stop()
            self._running_tool_timer = None

    def _generation_body(self) -> None:
        """Runs the step loop until no more runnable tools."""
        turn_started_at = time.time()
        manager = self.manager
        persister = StepPersister(manager)
        pending_reply: Message | None = None

        def before_tools(msg: Message) -> None:
            nonlocal pending_reply
            # Persist the reply while its tools run, then update the view.
            pending_reply = msg
            persister.before_tools(msg)
            self.call_from_thread(self._on_before_tool_execution, msg)

        max_steps: int | None = None
        if max_steps_str := os.environ.get("GPTME_MAX_STEPS"):
            with contextlib.suppress(ValueError):
                max_steps = int(max_steps_str)
        step_count = 0
        follow_up = StepFollowUp()
        turn_post_ran = False

        def turn_post(manager: LogManager) -> None:
            nonlocal turn_post_ran
            turn_post_ran = True
            _trigger_turn_post(manager)

        invocation_id = self._active_skill_invocation_id
        outcome: SkillPhase = "abandoned"
        error_type: str | None = None
        try:
            # Same boundary as the CLI chat loop: TURN_PRE after the user
            # prompt is in the log, before the first generation step.
            if turn_msgs := trigger_hook(HookType.TURN_PRE, manager=manager):
                for msg in turn_msgs:
                    manager.append(msg)
                    self.call_from_thread(self._on_step_message, msg)
            while True:
                # step() itself does not run this lifecycle boundary. Keep
                # cancel/steer and completion hooks consistent with the CLI.
                for msg in (
                    trigger_hook(
                        HookType.STEP_PRE,
                        manager=manager,
                        notification_branch=manager.current_branch,
                    )
                    or []
                ):
                    manager.append(msg)
                    self.call_from_thread(self._on_step_message, msg)
                if self._interrupt_event.is_set() or self._quitting:
                    break
                follow_up.before_step(manager)
                self.call_from_thread(self._begin_stream)
                interrupted = False
                interrupt_recorded = False
                interrupt: KeyboardInterrupt | None = None
                declined = False
                turn_ended = False
                response: Message | None = None
                # Ctrl+C raises KeyboardInterrupt into this thread while in
                # step() (see action_interrupt): Textual's raw-mode Ctrl+C is a
                # key, not SIGINT, so a running tool would never see it.
                self._step_processes = start_tracking()
                try:
                    with self._step_lock:
                        if self._interrupt_event.is_set() or self._quitting:
                            break
                        self._in_step = True
                    with recovery_notifications(
                        lambda notice: self.call_from_thread(self._on_retry, notice)
                    ):
                        for msg in step(
                            manager.log,
                            stream=True,
                            tool_format=self.tool_format,
                            workspace=self.workspace,
                            logdir=manager.logdir,
                            on_token=self._on_token,
                            on_thinking=self._on_thinking,
                            on_before_tool_execution=before_tools,
                        ):
                            # each yield may follow a tool execution that reset
                            # the tty (e.g. ipython init) — reassert raw mode
                            # immediately, not just at end of step, so later
                            # confirmations in the same step get a sane terminal
                            self._restore_terminal()
                            persister.append(msg)
                            if msg.role == "assistant":
                                response = msg
                            elif is_turn_end_marker(msg):
                                turn_ended = True
                            if msg.content == DECLINED_CONTENT:
                                declined = True
                            if (
                                msg.role == "system"
                                and not msg.call_id
                                and (msg.metadata or {}).get("interrupt_marker") is True
                            ):
                                interrupted = True
                                interrupt_recorded = True
                            self.call_from_thread(self._on_step_message, msg)
                            if msg.role == "assistant":
                                pending_reply = None
                except KeyboardInterrupt as error:
                    interrupted = True
                    interrupt = error
                finally:
                    self._leave_step()
                    # tools (e.g. ipython) may have reset the tty out of raw mode
                    self._restore_terminal()
                if interrupted and not interrupt_recorded:
                    # Record outside the window Ctrl+C can reach. An executor
                    # interrupt already yielded paired results and its marker.
                    # Ctrl+C can hit after early persistence but before the
                    # executor's own interrupt handler starts (e.g. waiting
                    # for the before-tools UI callback). Pair those calls
                    # before another user prompt hides the trailing reply.
                    if pending_reply is not None:
                        # The UI callback may not have run yet. The normal
                        # step renderer also handles an already-rendered reply
                        # without duplicating it.
                        self.call_from_thread(self._on_step_message, pending_reply)
                        pending_reply = None
                    first_repair = len(manager.log)
                    if interrupt is not None:
                        save_partial_reply(manager, interrupt)
                    if not _close_interrupted_tool_calls(manager, quiet=True):
                        manager.append(Message("system", INTERRUPT_CONTENT))
                    for msg in manager.log.messages[first_repair:]:
                        self.call_from_thread(self._on_step_message, msg)

                if interrupted or declined:
                    # Back at the prompt waiting for the user, not done.
                    self._terminal_outcome = "idle"
                if interrupted or self._interrupt_event.is_set():
                    break
                if declined:
                    self._run_hooks(manager, turn_post)
                    break
                # Name the conversation after its first replies, like the CLI.
                try:
                    maybe_start_auto_naming(
                        manager.logdir,
                        manager.log.messages,
                        functools.partial(self._on_auto_named, manager.logdir),
                    )
                except Exception:  # cosmetic: never fail the turn over it
                    logger.warning("Failed to start auto-naming", exc_info=True)
                if turn_ended:  # on an empty reply, before the step limit counts it
                    outcome = "completed"
                    self._run_hooks(manager, turn_post)
                    break

                def finish_step(manager: LogManager) -> None:
                    for msg in trigger_hook(HookType.STEP_POST, manager=manager):
                        manager.append(mid_turn_hook_msg(msg))
                    follow_up.after_step(manager)

                if not self._run_hooks(manager, finish_step):
                    break
                goes_on = follow_up.goes_on(manager)
                step_count += 1
                if max_steps is not None and step_count >= max_steps:
                    self.call_from_thread(
                        self._show_info,
                        f"Reached max steps limit ({max_steps}), stopping.",
                    )
                    # Mirror the natural-exit check: a step-boundary exit on a
                    # nonempty final response (no tools or compaction pending)
                    # is a completion, not an abandonment.
                    if (
                        response is not None
                        and response.content.strip()
                        and not goes_on
                    ):
                        outcome = "completed"
                    else:
                        # The limit cut the turn short with work still pending:
                        # the session outcome stays abandoned, so the terminal
                        # must not say done either. The user is back at the
                        # prompt and has to decide whether to continue.
                        self._terminal_outcome = "idle"
                    before = len(manager.log)
                    if (
                        self._run_hooks(manager, turn_post)
                        and len(manager.log) > before
                        and not _should_prompt_for_input(manager.log, manager)
                    ):  # e.g. failed checks that the model can no longer fix
                        outcome = "abandoned"
                        self._terminal_outcome = "idle"
                    break
                # A reply that reports what no tool did gets one more step.
                if not follow_up.compacting and (
                    correction := correction_after_step(
                        manager.log.messages, self.workspace
                    )
                ):
                    manager.append(correction)
                    self.call_from_thread(self._on_step_message, correction)
                    continue
                # continue stepping while the last assistant msg has runnable tools
                if response is None:
                    break
                if not goes_on:
                    if response.content.strip():
                        outcome = "completed"
                    before = len(manager.log)
                    if (
                        self._run_hooks(manager, turn_post)
                        and len(manager.log) > before
                        and not _should_prompt_for_input(manager.log, manager)
                    ):
                        outcome = "abandoned"  # unless the next step ends well
                        turn_post_ran = False
                        continue  # e.g. failed checks, for the model to fix
                    break
                # Steering: prompts queued meanwhile join the turn now, so the
                # next step sees them instead of waiting for the turn to end.
                for msg in self.call_from_thread(self._take_steer_prompts):
                    manager.append(msg)
        except SessionCompleteException:
            # complete tool is filtered out in interactive TUI mode, but a
            # resumed autonomous conversation may still have it loaded
            outcome = "completed"
            if not turn_post_ran:  # or the signal came from one of these hooks
                try:
                    self._run_hooks(manager, turn_post)
                except Exception:  # as in the CLI, the turn still counts as done
                    logger.exception("TURN_POST during session-complete failed")
            self.call_from_thread(self._show_info, "Session marked complete.")
        except Exception as e:
            outcome = "failed"
            error_type = type(e).__name__
            self.call_from_thread(self._generation_failed)
            logger.exception("Error in generation worker")
            reason = describe_provider_failure(e)
            if partial := save_partial_reply(manager, e):
                self.call_from_thread(self._on_step_message, partial)
                # As in the CLI. Without it the half reply would count as the
                # answer, and an empty Enter could not try again.
                manager.append(
                    Message("system", f"{LLM_REQUEST_FAILED_PREFIX} {reason}")
                )
            self.call_from_thread(self._show_info, f"Error: {reason}", True)
        finally:
            if self._interrupt_event.is_set():
                from ..tools.subagent.stop import stop_turn_subagents

                stop_turn_subagents(manager, turn_started_at)
            if self._interrupt_event.is_set() or self._quitting:
                outcome = "abandoned"
            record_skill_phase(
                manager.logdir, invocation_id, outcome, error_type=error_type
            )
        # NOTE: completion handling (queue dispatch etc.) happens in
        # on_worker_state_changed, which fires only after this thread has
        # fully exited self._chat_ctx — dispatching from here would make the
        # next worker re-enter a still-entered Context and crash.

    def _run_hooks(
        self, manager: LogManager, run: Callable[[LogManager], None]
    ) -> bool:
        """Run hooks between steps or after a turn, and show what they add.

        In the worker. Ctrl+C stops them like a step, since they can take long
        (compaction asks the model, checks run commands). False if it did.
        """
        view, before = manager.current_view, len(manager.log)
        self._step_processes = start_tracking()
        try:
            with self._step_lock:
                if self._interrupt_event.is_set() or self._quitting:
                    return False
                self._in_step = True
            run(manager)
        except KeyboardInterrupt:
            self._interrupt_event.set()
        finally:
            self._leave_step()
            self._restore_terminal()
        if interrupted := self._interrupt_event.is_set():
            self._terminal_outcome = "idle"
            manager.append(Message("system", INTERRUPT_CONTENT))
        # If these hooks compacted, the messages are in another log.
        if not self._redraw_compacted() and manager.current_view == view:
            for msg in manager.log.messages[before:]:
                self.call_from_thread(self._on_step_message, msg)
        return not interrupted

    def _on_retry(self, notice: RetryNotice) -> None:
        """Discard only the failed attempt's preview before streaming restarts.

        Runs synchronously on the UI thread: no failed buffered tokens may be
        flushed into the next attempt. Committed messages, tools, and queued
        steering remain untouched.
        """
        self._clear_stream_view()
        with self._stream_lock:
            self._stream_flush_scheduled = False
        detail = (
            "Failed preview discarded; restarting response. "
            if self.inline and notice.partial_output
            else ""
        )
        reason = describe_failed_attempt(notice.error)
        self._show_info(
            f"{detail}Retrying after failed attempt "
            f"{notice.attempt}/{notice.max_attempts} "
            f"in {notice.delay:g}s: {reason or type(notice.error).__name__}"
        )
        self._begin_stream()

    def _on_token(self, token: str) -> None:
        # called from the worker thread, per streamed line/chunk: buffer it and
        # post (without blocking the worker on the UI) at most one flush
        if self._interrupt_event.is_set():
            raise KeyboardInterrupt
        with self._stream_lock:
            self._stream_pending.append(token)
            if self._stream_flush_scheduled:
                return
            self._stream_flush_scheduled = True
        self.post_message(self.StreamPending())

    class StreamPending(TextualMessage):
        """Streamed chunks are waiting in the buffer (posted from the worker)."""

    def on_gptme_app_stream_pending(self, _: StreamPending) -> None:
        delay = self._stream_last_flush + 1 / STREAM_FPS - time.monotonic()
        if delay > 0:
            self.set_timer(delay, self._flush_stream)
        else:
            self._flush_stream()

    def _flush_stream(self) -> None:
        with self._stream_lock:
            text = "".join(self._stream_pending)
            self._stream_pending.clear()
            self._stream_flush_scheduled = False
        self._stream_last_flush = time.monotonic()
        if text:
            self._on_stream_token(text)

    def _on_thinking(self, is_thinking: bool) -> None:
        # called from the worker thread when thinking state changes
        self.call_from_thread(self._set_stream_thinking, is_thinking)

    def _set_stream_thinking(self, is_thinking: bool) -> None:
        if self._stream_widget is not None:
            self._stream_widget.set_thinking(is_thinking)
        if self.inline and not self._stream_preview().strip():
            label = "Thinking…" if is_thinking else "Generating…"
            with contextlib.suppress(Exception):
                self.query_one("#live", Static).update(Text(label, style="dim"))

    def _begin_stream(self) -> None:
        # A new model step starts only after the previous tool batch finished.
        # The stream takes the tool status line's place: removing that first
        # would shrink the chat and make everything above it jump.
        placeholder = None if self.inline else self._tool_placeholder
        self._tool_placeholder = None
        if placeholder is None:
            self._clear_tool_placeholder()
        self._message_pre_rendered = False
        self._set_state("generating")
        if self.inline:
            self.query_one("#live", Static).update(Text("Generating…", style="dim"))
        elif self._stream_widget is None:
            self._stream_widget = StreamingMessage(self.show_thinking)
            self._place_in_turn(self._stream_widget, "step")
            self._mount_in_chat(self._stream_widget, replaces=placeholder)
        elif placeholder is not None:
            placeholder.remove()

    def _stream_preview(self) -> str:
        segments = _preview_segments(self._stream_text)
        if any(kind == "tool_call" for kind, _ in segments):
            return "\n".join(
                _streaming_tool_stub(text) if kind == "tool_call" else text
                for kind, text in segments
                if kind != "thinking" or self.show_thinking
            )
        display = _display_reply(self._stream_text, streaming=True)
        if self.show_thinking:
            return display
        return _strip_thinking(display)

    def _on_stream_token(self, token: str) -> None:
        if self.inline:
            # live preview in the inline region: show the last few lines
            self._stream_text += token
            lines = self._stream_preview().strip().splitlines()[-6:]
            self.query_one("#live", Static).update(
                Text("\n".join(lines), style="bright_black")
                if lines
                else Text(
                    "Thinking…"
                    if _THINK_OPEN_RE.search(self._stream_text)
                    else "Generating…",
                    style="dim",
                )
            )
            return
        if self._stream_widget is None:
            self._stream_widget = StreamingMessage(self.show_thinking)
            self._place_in_turn(self._stream_widget, "step")
            self._mount_in_chat(self._stream_widget)
        self._stream_widget.append_token(token)

    def _clear_stream_view(self) -> None:
        self._stream_text = ""
        with self._stream_lock:
            # a pending flush belongs to the stream being replaced
            self._stream_pending.clear()
        if self.inline:
            self.query_one("#live", Static).update("")
        if self._stream_widget is not None:
            self._stream_widget.remove()
            self._stream_widget = None

    def _show_tool_placeholder(self) -> None:
        if self.inline:
            self.query_one("#live", Static).update(Text("Running tool…", style="dim"))
            return
        if self._tool_placeholder is not None:
            return
        self._tool_placeholder = ToolPlaceholder()
        self._place_in_turn(self._tool_placeholder, "result")
        self._mount_in_chat(self._tool_placeholder)

    def _clear_tool_placeholder(self) -> None:
        if self.inline:
            self.query_one("#live", Static).update("")
            return
        if self._tool_placeholder is not None:
            self._tool_placeholder.remove()
            self._tool_placeholder = None

    def _finalize_stream_in_place(self, msg: Message) -> None:
        """Mount the final AssistantMessage before the streaming widget and remove it.

        Doing both inside batch_update() avoids an intermediate frame with a
        gap: the chat scroll never sees the stream widget disappear before its
        replacement is present.
        """
        assert self._stream_widget is not None
        stream_widget = self._stream_widget
        self._stream_text = ""
        with self._stream_lock:
            # a pending flush belongs to the stream being replaced
            self._stream_pending.clear()
        self._stream_widget = None

        if msg.hide and not self.show_hidden:
            stream_widget.remove()
            return

        am = AssistantMessage(
            msg.content, show_thinking=self.show_thinking, highlight=self.highlight
        )
        self._take_turn_place(am, stream_widget)
        chat = self.query_one("#chat", VerticalScroll)
        stick = chat.scroll_offset.y >= chat.max_scroll_y - 2
        self._mount_in_chat(am, replaces=stream_widget)
        if stick:
            self.call_after_refresh(chat.scroll_end, animate=False)
        cost_text = inline_cost_text(msg)
        if cost_text:
            self._mount_in_chat(CostMessage(cost_text))

    def _on_before_tool_execution(self, msg: Message) -> None:
        """Called before tool execution: show the completed message, then the tool indicator.

        Replaces the streaming preview with the final reply so the user can
        read it while tools run. Sets _message_pre_rendered so
        _on_step_message skips the re-render when it fires after tools complete.
        """
        if not any(
            tool_use.is_runnable
            for tool_use in ToolUse.iter_from_content(
                msg.content, tool_format_override=self.tool_format
            )
        ):
            return
        if not self.inline and self._stream_widget is not None:
            # Swap stream preview for the final rendered message in one DOM update.
            self._finalize_stream_in_place(msg)
        else:
            # Clear pending tokens before printing the inline reply or rendering
            # a response that completed before its stream widget was mounted.
            self._clear_stream_view()
            self._show_message(msg)
        self._message_pre_rendered = True
        self._set_state("executing tools")
        self._show_tool_placeholder()
        self._update_status()

    def _on_step_message(self, msg: Message) -> None:
        if msg.role == "assistant" and self._running_tool is not None:
            # step() yields the assistant message once all its tools finished;
            # the status line stays until the next step's stream replaces it
            # (or the turn ends), so the chat doesn't shrink in between
            if self.inline:
                self._clear_tool_placeholder()  # the live line, not the chat
            elif self._tool_placeholder is not None:
                self._tool_placeholder.set_finished(
                    self._running_tool.render_finished()
                )
            self._stop_running_tool()
            self._set_state("generating")
        if msg.role == "assistant" and self._provisional_assistant is not None:
            self._replace_provisional_assistant(msg)
        elif msg.role == "assistant":
            if not self.inline and self._stream_widget is not None:
                # Swap streaming preview for final rendering without a DOM gap.
                self._finalize_stream_in_place(msg)
            elif self._message_pre_rendered:
                # _on_before_tool_execution already rendered the reply (including
                # inline scrollback) — skip re-render to avoid a duplicate.
                self._message_pre_rendered = False
            else:
                # Inline path or no stream widget: clear preview and show normally.
                self._clear_stream_view()
                self._show_message(msg)
        else:
            self._show_message(msg)
        self._update_status()

    def _replace_provisional_assistant(self, msg: Message) -> None:
        """Swap the message rendered when its tools started for the final one."""
        provisional = self._provisional_assistant
        self._provisional_assistant = None
        assert provisional is not None
        if not provisional.is_attached:
            self._show_message(msg)
            return
        # remove the stream widget a final message may still have
        self._clear_stream_view()
        if msg.hide and not self.show_hidden:
            provisional.remove()
            return
        if not isinstance(provisional, AssistantMessage):
            return
        if provisional.content == msg.content.strip():
            return  # already shown as it is, with its tools' results
        final = AssistantMessage(
            msg.content, show_thinking=self.show_thinking, highlight=self.highlight
        )
        if not self._carry_results(provisional, final):
            return  # the calls differ: keep the results under their calls
        self._take_turn_place(final, provisional)
        self._mount_in_chat(final, replaces=provisional)

    def _carry_results(self, old: "AssistantMessage", new: "AssistantMessage") -> bool:
        """Show results placed under ``old``'s tool calls under ``new``'s."""
        if len(old.result_slots) != len(new.result_slots):
            return False
        for call, result in old.results:
            if widget := self._widget_for(result):
                widget.add_class("turn-result")
                new.result_slots[call].pending.append(widget)
                new.results.append((call, result))
        return True

    async def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker.group != "generation":
            return
        if event.state in (
            WorkerState.SUCCESS,
            WorkerState.ERROR,
            WorkerState.CANCELLED,
        ):
            if event.state == WorkerState.ERROR:
                self._generation_failed()
            elif event.state == WorkerState.CANCELLED:
                self._terminal_outcome = "idle"
            await self._generation_done()

    def _generation_failed(self) -> None:
        self._terminal_outcome = "error"

    async def _generation_done(self) -> None:
        # Cancellation can prevent the worker body from running at all. Successful
        # and failed turns already have a terminal event; this is then a no-op.
        record_skill_phase(
            self.manager.logdir, self._active_skill_invocation_id, "abandoned"
        )
        self._active_skill_invocation_id = None
        self.generating = False
        if self._interrupt_event.is_set():
            self._terminal_outcome = "idle"
        # stream may have ended without a final message (interrupt mid-stream)
        self._clear_stream_view()
        running = self._running_tool
        self._stop_running_tool()
        self._provisional_assistant = None
        self._settle_tool_placeholder(running)
        if self._view_changed():
            self._rebuild_pending = True  # e.g. compacted in a step that failed
        self._rebuild_when_back()  # or a display change made during the turn
        await self._dispatch_queue()

    def _settle_tool_placeholder(self, running: _RunningTool | None) -> None:
        """At turn end, keep a tool's status line as a record of what ran
        rather than remove it: removing would shrink the chat (a jump).
        One for a tool that never started (e.g. declined) is removed."""
        placeholder = None if self.inline else self._tool_placeholder
        if placeholder is None:
            self._clear_tool_placeholder()
            return
        self._tool_placeholder = None
        if running is not None:  # interrupted while running
            placeholder.set_finished(running.render_finished("Stopped"))
        elif not placeholder.finished:
            placeholder.remove()

    async def _dispatch_queue(self) -> None:
        """After a turn or command: send the next queued prompt, or hand the
        queue back to the input if the user interrupted."""
        # A delayed command-release callback may run after another path has
        # reserved a worker. Leave its live log and step-boundary input alone.
        if self.generating or self._quitting:
            return
        if self._interrupt_event.is_set() and self.prompt_queue:
            # user interrupted: hand queued text back instead of auto-submitting
            queued_text = _join_queued_prompts(self.prompt_queue)
            for item in self.prompt_queue:
                if isinstance(item, Message) and item.metadata:
                    record_skill_phase(
                        self.manager.logdir,
                        item.metadata.get("skill_invocation_id"),
                        "abandoned",
                    )
            chat_input = self.query_one("#input", ChatInput)
            chat_input._set_text(_restore_input_text(chat_input.text, queued_text))
            self.prompt_queue.clear()
            self._confirmed_urls.clear()
            self._drop_delivered_widget()
            for w in self._queued_widgets:
                w.remove()
            self._queued_widgets.clear()
        elif self.prompt_queue:
            # everything you queued goes in one turn, not one per turn
            if steer := self._take_steer_prompts():
                for msg in steer:
                    self.manager.append(msg)
                self._start_generation()
                return
            prompt = self._pop_queued_prompt()
            self._set_state("idle")
            await self._submit_user_input(prompt)
            # Local commands may consume the queue without starting a worker.
            # Retry readiness deferred to that queue; busy/modal guards apply.
            await self._deliver_notifications()
            return
        self._set_state("idle")
        await self._deliver_notifications()

    # ------------------------------------------------------- confirmation

    def _tui_confirm_hook(
        self,
        tool_use: ToolUseType,
        preview: str | None = None,
        workspace: Path | None = None,
    ) -> ConfirmationResult:
        """TOOL_CONFIRM hook; called from the worker thread, blocks on dialog."""
        # Subagents this call starts inherit an "always" answer (#6729).
        set_confirmation_waived(self.auto_confirm)
        if self.auto_confirm:
            return ConfirmationResult.confirm()

        # Notify out-of-band sinks that the agent is about to block on the human.
        emit_turn_blocked(
            "confirmation",
            f"Approve {tool_use.tool} execution",
            tool=tool_use.tool,
        )

        # a previously-executed tool in this step may have left the tty in
        # cooked/echo mode (ICANON line-buffers input, so dialog keys would
        # not respond and typed chars/mouse reports would echo as garbage)
        self._restore_terminal()

        # The hook's own warning goes to the log, which is not on the screen.
        warning = guardrail_warning(tool_use)
        result: dict[str, ConfirmationResult] = {}
        done = threading.Event()

        def show() -> None:
            self._set_state("awaiting confirmation")
            self._tick_running_tool()

            def on_result(r: ConfirmationResult | None) -> None:
                result["r"] = r or ConfirmationResult.skip("Dialog dismissed")
                done.set()

            dialog = ConfirmScreen(tool_use, preview, warning)
            if self._child_view is not None:
                self._pending_parent_confirm = (dialog, on_result)
            else:
                self.push_screen(dialog, on_result)

        self.call_from_thread(show)
        while not done.wait(timeout=0.5):
            if self._quitting:
                return ConfirmationResult.skip("App exiting")
        self._restore_terminal()
        self.call_from_thread(self._after_confirm)
        set_confirmation_waived(self.auto_confirm)
        return result["r"]

    # ---------------------------------------------------------- elicitation

    def _tui_elicit_hook(self, request: ElicitationRequest) -> ElicitationResponse:
        """ELICIT hook; called from the worker thread, blocks on the dialog."""
        if threading.get_ident() in self._side_threads:
            # The turn owns the dialogs: one of a command beside it could cover
            # an approval, or outlive the turn. /feedback then sends nothing and
            # gives a link instead.
            return ElicitationResponse(cancelled=True, unavailable=True)
        if request.type == "form":
            asked = False
            secret_form = any(f.type == "secret" for f in request.fields or [])

            def ask(question: ElicitationRequest) -> ElicitationResponse:
                nonlocal asked
                follow_up, asked = asked, True
                return self._ask_elicit(question, follow_up, secret_form)

            this_form = object()
            if secret_form:
                self.secret_forms.add(this_form)
            try:
                return _cli_form(request, ask=ask, say=self._elicit_notice)
            finally:
                self.secret_forms.discard(this_form)
        return self._ask_elicit(request)

    def _ask_for_command(
        self, cmd: str, request: ElicitationRequest
    ) -> ElicitationResponse:
        """A slash-command's own question. Ctrl+C there answers it, like Esc.

        The command goes on, so the log must not say that it was interrupted.
        """
        self._interrupt_event.clear()  # an earlier one, which the command handled
        try:
            answer = self._tui_elicit_hook(request)
        except KeyboardInterrupt:
            self._interrupt_event.clear()
            answer = ElicitationResponse.cancel()
        if not self._quitting:
            self.call_from_thread(self._set_state, f"running /{cmd}…")
        return answer

    def _elicit_notice(self, message: str) -> None:
        if message := message.strip():
            self.call_from_thread(self.notify, message, severity="warning")

    def _ask_elicit(
        self,
        request: ElicitationRequest,
        follow_up: bool = False,
        secret_form: bool = False,
    ) -> ElicitationResponse:
        if request.type == "confirmation":
            try:
                _confirmation_default(request)
            except ValueError:
                logger.warning("confirmation elicitation has an unsupported default")
                return ElicitationResponse.cancel()
        elif (
            request.type == "choice"
            and request.options
            and request.default is not None
            and request.default not in request.options
        ):
            logger.warning("choice elicitation has a default outside its options")
            return ElicitationResponse.cancel()
        # Notify out-of-band sinks that the agent is about to block on the human.
        emit_turn_blocked("elicitation", request.prompt)
        self._restore_terminal()
        result: dict[str, ElicitationResponse] = {}
        done = threading.Event()

        def show() -> None:
            self._set_state("awaiting input")

            def on_result(r: ElicitationResponse | None) -> None:
                result["r"] = r or ElicitationResponse.cancel()
                done.set()

            dialog = ElicitScreen(request, follow_up, secret_form)
            if self._child_view is not None:
                self._pending_parent_confirm = (dialog, on_result)
            else:
                self.push_screen(dialog, on_result)

        self.call_from_thread(show)
        while not done.wait(timeout=0.5):
            if self._quitting:
                return ElicitationResponse.cancel()
        self._restore_terminal()
        self.call_from_thread(self._after_confirm)
        return result["r"]

    # ------------------------------------------------------------ actions

    def _dismiss_dialog(self) -> bool:
        """Cancel an open confirmation dialog; True if there was one.

        The generation thread blocks on the tool-confirm dialog, so an
        interrupt has to answer it (as declined) to take effect.
        """
        screen: object = self.screen
        if isinstance(screen, ConfirmScreen):
            screen.dismiss(ConfirmationResult.skip(INTERRUPT_CONTENT))
        elif isinstance(screen, UrlConfirmScreen):
            screen.dismiss([])
        elif isinstance(screen, ElicitScreen):
            screen.dismiss(ElicitationResponse.cancel())
        else:
            return False
        return True

    def action_interrupt(self) -> None:
        if self._child_view is not None:
            self.close_child()
            return
        self._dismiss_dialog()
        # An idle parent can still have children or watches in flight. Keep
        # their notifications visible, but suppress autowake until a user turn.
        self._interrupt_event.set()
        if self.generating:
            self._set_state("interrupting…")
            self._interrupt_step()

    def _leave_step(self) -> None:
        """End the window in which Ctrl+C raises into this (worker) thread.

        A raise can land while we wait for the lock or before the pending one
        is cleared; retry until the flag is down and nothing is pending.
        """
        while True:
            try:
                with self._step_lock:
                    self._in_step = False
                    clear_pending(threading.get_ident())
                break
            except KeyboardInterrupt:
                continue
        stop_tracking(self._step_processes)

    def _interrupt_step(self) -> None:
        """Stop a running tool: raise KeyboardInterrupt in the worker (the
        shell tool then kills its command, ipython stops the cell) and kill
        processes started during the step (unblocking e.g. subprocess.run)."""
        with self._step_lock:
            if not self._in_step or self._generation_thread is None:
                return
            raise_in_thread(self._generation_thread, KeyboardInterrupt)
        threading.Thread(
            target=kill_processes, args=(set(self._step_processes),), daemon=True
        ).start()

    def stop_turn(self) -> None:
        """Stop a running turn without touching the UI, which may be gone."""
        self._quitting = True
        self._interrupt_event.set()
        self._interrupt_step()

    def action_interrupt_or_quit(self) -> None:
        if self._child_view is not None:
            if isinstance(self.screen, WorkOverviewScreen):
                self.screen.dismiss()
                return
            self.close_child()
            return
        if self.generating:
            self.action_interrupt()
        elif not self._dismiss_dialog():  # e.g. the URL dialog before a turn
            self._request_exit()

    def action_toggle_details(self) -> None:
        """Ctrl+O: expand outputs and thinking, or collapse both if expanded."""
        if self._child_view is not None:
            from .child_view import ChildView

            if isinstance(self._child_view, ChildView):
                self._child_view.toggle_details()
            return
        on = not (self._outputs_expanded and self.show_thinking)
        self._set_outputs(on)
        self._set_thinking(on)
        if self.inline:
            # scrollback is immutable; the toggle affects future output
            state = "expanded" if on else "collapsed"
            self._show_info(f"Tool output and thinking {state} from now on.")

    def _set_outputs(self, expanded: bool) -> None:
        self._outputs_expanded = expanded
        if self.inline:
            return
        # thinking has its own setting (/display thinking)
        for collapsible in self.query(Collapsible):
            if not collapsible.has_class("thinking-block"):
                collapsible.collapsed = not expanded

    # ---------------------------------------------------- terminal focus

    async def _on_app_focus(self, event: events.AppFocus) -> None:
        event.prevent_default()  # skip App's refresh_bindings(): no footer
        self.app_focus = True

    async def _on_app_blur(self, event: events.AppBlur) -> None:
        event.prevent_default()
        self.app_focus = False

    def _watch_app_focus(self, focus: bool) -> None:
        """Replace Textual's handling of terminal focus changes (FocusIn/Out).

        Textual restyles every widget on the screen and drops keyboard focus
        on blur, restoring it on the next focus-in. With a long conversation
        that is thousands of widgets, freezing the UI for seconds on every
        tmux pane switch, and focus stays lost if the focus-in is missed or
        a dialog opened meanwhile. The TUI's CSS has no app :focus/:blur
        rules, and the input should simply keep focus.
        """
        chat_input = self.query_one("#input", ChatInput)
        if self._child_view is not None:
            chat_input = self._child_view.query_one("#child-input", ChatInput)
        if focus and self.screen.focused is None and not self._is_modal_open():
            self.screen.set_focus(chat_input, scroll_visible=False)
        chat_input.redraw_cursor()

    def _is_modal_open(self) -> bool:
        return isinstance(self.screen, ModalScreen)

    def action_show_work(self) -> None:
        """Ctrl+T: open the work overview screen (children + monitors)."""
        if self._is_modal_open():
            return
        manager = self.manager
        logdir = manager.logdir if manager else None
        branch = manager.current_branch if manager else None
        self.push_screen(WorkOverviewScreen(logdir, branch))

    async def action_quit(self) -> None:
        self._request_exit()
