import dataclasses
import hashlib
import json
import logging
import re
import shutil
import sys
import textwrap
import uuid
from collections.abc import Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr

import tomlkit
from dateutil.parser import isoparse
from rich.markup import escape as escape_markup
from rich.syntax import Syntax
from rich.text import Span, Text
from tomlkit._utils import escape_string
from tomlkit.items import Item
from typing_extensions import NotRequired, Required, Self

from .codeblock import Codeblock
from .constants import role_color
from .util import console
from .util.rich_text import rich_to_str
from .util.stdio import json_stdout
from .util.tokens import len_tokens
from .util.uri import URI, FilePath, parse_file_reference

logger = logging.getLogger(__name__)


# Per-context output format. Defaults to "text".
# Using ContextVar makes this thread-local: each thread (including subagent threads)
# gets its own copy, so a subagent can set "quiet" without affecting the parent thread.
# Set to "json" via set_output_format() to emit line-delimited JSON to stdout.
# Set to "quiet" to suppress all terminal output (used by thread-mode subagents).
_output_format: ContextVar[str] = ContextVar("_output_format", default="text")

#: Valid output format identifiers.
_VALID_OUTPUT_FORMATS = ("text", "json", "quiet")


def set_output_format(fmt: str) -> None:
    """Set the output format for print_msg and related rendering.

    Args:
        fmt: "text" for Rich-formatted output (default), "json" for JSONL stdout,
             "quiet" to suppress all terminal output (used by thread-mode subagents).
    """
    assert fmt in _VALID_OUTPUT_FORMATS, f"Invalid output format: {fmt}"
    _output_format.set(fmt)


def get_output_format() -> str:
    """Return the current output format ("text", "json", or "quiet")."""
    return _output_format.get()


def is_output_json() -> bool:
    """Return True if the output format is set to JSON (JSONL stdout mode)."""
    return _output_format.get() == "json"


def is_output_quiet() -> bool:
    """Return True if output is suppressed (quiet mode, used by subagent threads)."""
    return _output_format.get() == "quiet"


def attachment_hash_key(path: Path) -> str:
    """Key for ``Message.file_hashes``: the path exactly as ``to_dict`` persists it.

    ``files`` are saved resolved, so a hash keyed by the path as typed (a
    symlinked or ``..`` path) would not be found after a reload. A path that
    cannot be resolved (a symlink loop raises on Python < 3.13) keys as given.
    """
    try:
        return str(path.resolve())
    except (OSError, RuntimeError):
        return str(path)


class UsageData(TypedDict, total=False):
    """Token usage data from LLM API responses.

    Nested under ``usage`` in :class:`MessageMetadata` to mirror the structure
    returned by LLM provider APIs (Anthropic, OpenAI, etc.).
    """

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    # Reasoning/thinking tokens, when the provider reports them separately
    # (OpenAI ``completion_tokens_details.reasoning_tokens`` /
    # ``output_tokens_details.reasoning_tokens``, OpenRouter usage accounting).
    # Anthropic bills thinking inside ``output_tokens`` and does not split it out.
    reasoning_tokens: int


class ArtifactDescriptor(TypedDict, total=False):
    """A tool/plugin-emitted artifact descriptor (see ErikBjare/bob#830).

    Phase 2 of the webui artifact surface: tools attach these to a message's
    metadata so the server can surface artifacts via typed declarations instead
    of filename heuristics. Only ``source_type`` plus one of ``path``/``url`` is
    required; the server fills in id, timestamps, preview hint, and actions.
    """

    source_type: Literal["attachment", "workspace", "external", "inline"]
    path: str  # logdir-relative (attachment) or workspace path
    url: str  # external URL (external sources)
    kind: str  # optional kind override; server classifies when absent
    title: str  # optional human-readable title; defaults to basename/url
    mime_type: str  # optional MIME type
    tool: str  # producing tool name (provenance)


class SourceDescriptor(TypedDict, total=False):
    """Where a tool result's external context came from, for UIs.

    Shown in previews, so it must never hold tool arguments or result content.
    It records that context was retrieved, not that the answer relied on it.
    """

    provider: Required[str]  # recognizable origin, e.g. the MCP server name
    label: Required[str]  # what kind of lookup ran, e.g. the tool's title
    # True only when the tool declares itself read-only. Absent means the tool
    # did not say, so a UI should not claim the call was purely a retrieval.
    read_only: bool


class PanelHint(TypedDict, total=False):
    """Tool-emitted panel metadata, validated by the server panel registry."""

    id: str
    kind: Literal["iframe", "live_app"]
    title: str
    src: str
    url: str
    status: Literal["loading", "running", "stopped", "error", "unavailable"]
    status_message: str | None
    sandbox: list[str]
    allow: str | None
    resize: Literal["auto", "fixed"] | None
    bootstrap: dict[str, object] | None
    icon: str | None


class MessageTimings(TypedDict, total=False):
    """Generation timings on assistant messages and execution timings on results.

    All fields are in milliseconds (wall-clock).  All are optional — only the
    phases that were instrumented for a given step will be present.

    Persisted under ``timings`` in :class:`MessageMetadata` so that session
    records can be used for bottleneck analysis (model latency vs. tool
    execution time) without any overhead on the hot path — values are summed
    during streaming and written once at message completion.

    Example session record entry::

        {
          "role": "assistant",
          "content": "...",
          "metadata": {
            "model": "anthropic/claude-sonnet-4-6",
            "cost": 0.0018,
            "usage": {"input_tokens": 2100, "output_tokens": 340},
            "timings": {
              "ttft_ms": 820,
              "gen_ms": 4200,
              "tool_ms": 1850,
              "tool_ms_by_name": {"shell": 1600, "read": 250}
            }
          }
        }
    """

    ttft_ms: float
    """Wall-clock from prompt send to first token (model dispatch latency)."""
    gen_ms: float
    """Time from first token to last token (generation time only, not TTFT)."""
    tool_ms: float
    """Wall-clock execution time for this result's call. Legacy assistant messages
    and buffered step() replies may carry a per-step aggregate instead."""
    tool_ms_by_name: dict[str, float]
    """Legacy/buffered per-step breakdown, e.g. ``{"shell": 1200, "browser": 450}``.
    Persisted tool results instead have tool_ms and call_id/tool_call identity."""


class DegenerationData(TypedDict, total=False):
    """Recorded when the degeneration guard trips on a streamed response."""

    provider: str  # the subprovider that produced the degenerate output
    score: float  # repetition score at the time the guard tripped
    retried: bool  # whether the response was retried on another subprovider


class ResponsesTextItem(TypedDict):
    """Replayable assistant text, not an opaque provider output object."""

    type: Literal["message"]
    text: str
    phase: NotRequired[str]


class ResponsesCallItem(TypedDict):
    """An ordering anchor only; arguments always come from current content."""

    type: Literal["function_call"]
    call_id: str


class ResponsesOutput(TypedDict):
    """Ordered Responses items anchored to the visible generated content."""

    content_digest: str
    reasoning_stripped_digest: NotRequired[str]
    items: list[ResponsesTextItem | ResponsesCallItem]


class CheckoutTrustMetadata(TypedDict):
    """Trusted checkout boundary recorded when a conversation starts."""

    root: str
    owner: int


class SubagentCompletionMetadata(TypedDict):
    """Identity and outcome of a subagent completion notice, for UIs."""

    agent_id: str
    status: str


class WatchEventMetadata(TypedDict):
    """Identity and outcome of one delivered watch event, for UIs.

    ``burst`` is shared by adjacent events of one watch that were delivered
    together, so a UI can show them as one row; absent on a single event.
    """

    watch_id: str
    status: str
    burst: NotRequired[str]


class MessageMetadata(TypedDict, total=False):
    """
    Metadata stored with each message.

    All fields are optional for compact storage - only non-None values are serialized.
    Opaque payload values use ``object`` so consumers must narrow their types
    before use, while unknown provider/plugin fields remain intact.

    Token/cost fields are populated for assistant messages when telemetry is enabled.

    Token counts are nested under ``usage`` to match LLM API response structure::

        {
            "model": "claude-sonnet",
            "cost": 0.005,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_tokens": 80,
                "cache_creation_tokens": 10,
            }
        }
    """

    # Resolved agent workspace roots whose instruction files this prompt
    # message loaded, recorded when the prompt was built (see
    # prompt_workspace and the agents_md_inject foreign-workspace guard).
    startup_agent_roots: list[str]
    # Checkout boundaries for the conversation, keyed by selected directory.
    checkout_trust: dict[str, CheckoutTrustMetadata]
    # Resolved source path to captured content hash for startup instructions.
    startup_agent_instructions: dict[str, str]
    # Provider-visible context, not a conversational turn or retrieval query.
    context_only: bool
    # Set on a startup prompt message when the conversation was started without
    # workspace context (``--no-workspace``, subagent ``context_window=0``).
    no_workspace: bool
    # This startup prompt belongs to a conversation using the web UI HTML hint,
    # even when the current base prompt temporarily suppresses the hint.
    webui_html_hint: bool
    # Marks a persisted --persist pushback so later turns still see the instruction.
    persist_pushback: bool
    # Marks the instruction to a silent ``complete`` to tell the user the result.
    answer_pushback: bool
    model: str
    # Parser active when the assistant message was generated. Replay must not
    # infer executable syntax from examples in another tool format.
    tool_format: Literal["markdown", "xml", "tool"]
    # The reply was cut where the model wrote a tool result itself, and the
    # correction that a step appended for that, for a call written as a tag, for a
    # reply that was only thinking or for an unbacked claim
    # (gptme.util.unrun_results).
    invented_result_removed: bool
    unrun_correction: Literal["invented", "tag", "thinking", "claim", "picture"]
    # The subprovider that actually served the request, in @provider suffix form
    # (e.g. "openrouter/deepseek/deepseek-v4-flash-0731@together"). Only set when
    # it differs from `model`, i.e. when OpenRouter auto-routed to a provider
    # different from what the model string alone implies.
    resolved_model: str
    # The model id exactly as the provider reported it in its response (raw,
    # unprefixed, e.g. "gpt-5.6-sol", "claude-sonnet-4-6-20250929",
    # "deepseek/deepseek-v4-flash-0731"). Set whenever the response carried a
    # non-empty model string, EVEN WHEN it equals the requested model: presence
    # means the served model was verified, absence means the provider did not
    # report one. Distinct from `model` (what gptme requested) and from
    # `resolved_model` (OpenRouter subprovider @suffix form), which is unchanged.
    served_model: str
    # Provider's own finish reason, recorded only when it reports a failed
    # generation (e.g. Gemini's ``MALFORMED_RESPONSE`` behind OpenRouter's
    # generic ``stop``), so an empty response can say what went wrong.
    native_finish_reason: str
    cost: float  # Cost in USD
    # "provider" when ``cost`` is the amount the provider billed (OpenRouter
    # usage accounting); absent when ``cost`` is a catalog-price estimate.
    cost_source: Literal["provider"]
    usage: UsageData
    # Anchor provider usage to the stored input prefix. Compaction, edits, or
    # branch changes invalidate it rather than replaying a stale large count.
    input_log_messages: int
    input_log_digest: str
    # Qualified model identity that produced the anchored provider usage, so a
    # provider switch serving the same bare model name invalidates the anchor.
    input_log_model: str
    # Active view (empty for master) warned before reaching the compaction budget.
    # Stored on the reminder so reloads do not repeat it on every tool step.
    compaction_reminder_view: str
    # Marks the user message that starts a normal, tool-capable checkpoint turn.
    # The value is the active view (empty for master), so a persisted request is
    # resumed only on the view where it was created.
    compaction_checkpoint_view: str
    # Durable rejection marker for a checkpoint request on this view. Requests
    # before the latest marker are not retried after process reload.
    compaction_checkpoint_failed_view: str
    # Whether the task interrupted by the checkpoint request still owed a
    # model response (tool results pending an answer). The CLI/server loop
    # resumes that work after the checkpoint turn completes instead of
    # stopping.
    compaction_checkpoint_needs_continuation: bool
    # Marks a system message as the generated dropped-result catalog, so
    # re-compaction filters it by metadata instead of by content prefix
    # (a user message that merely quotes the catalog must not be dropped).
    result_stubs: bool
    # Written by the CLI when GPTME_MAX_STEPS ends a turn; never inferred from text.
    max_steps_stop: bool
    # Output a slash command printed for the user: the chat loop returns to the
    # prompt instead of answering it. Set by handle_cmd, never inferred from text.
    command_output: bool
    # Complete hook accepted a stop after verification (not the tool ack).
    session_stop_outcome: str
    # Hidden marker: the turn ended on an empty reply after a tool result (see
    # complete.empty_reply_marker). In a headless run with `complete` loaded,
    # auto_reply_hook reads it as a reply without a tool call.
    empty_reply: bool
    # Provider cut the response off (Responses `response.incomplete`, Chat
    # Completions `length`/`content_filter`):
    # an empty reply then is a cut-off, not the model ending its turn.
    incomplete: bool
    # The provider closed a message whose text is empty (Responses API): the
    # model had nothing to add, no output was lost.
    empty_message: bool
    # Idle child/watch notice. Transparent to crash-recovery so a progress or
    # notification-only completion does not start an unrequested model turn.
    idle_notification: bool
    # The note /backtrack leaves in the conversation. It can follow the system
    # prompt directly, but is not part of it: /undo can take it back.
    backtrack_summary: bool
    # Executor-generated return-to-input signal, distinct from tool output text.
    interrupt_marker: bool
    # Failed pre-commit or autocommit output consumes edits for both hooks,
    # preventing re-triggering when the agent replies with text alone.
    modification_check: bool
    # Successful pre-commit consumes edits only for pre-commit; autocommit
    # must still see them when it runs next in the same TURN_POST.
    precommit_success: bool
    # Set by the harness on its own auto-reply/completion nudges (user-role).
    # Provenance, never inferred from text: consumers such as subagent result
    # recovery treat the nudge as transparent, while a real user message that
    # merely quotes the nudge text remains a task boundary.
    harness_nudge: bool
    # Set on the system message announcing a subagent's result, so clients can
    # list subagents and their status without parsing the notice text.
    subagent_completion: SubagentCompletionMetadata
    # Set on the system message of a watch event. Provenance for display only.
    watch_event: WatchEventMetadata
    # Durable identity of a user prompt ("<timestamp isoformat>#<content
    # digest>#<ordinal among prompts sharing both>"). Assigned before the
    # prompt is first answered and kept on the message, so editing its text
    # does not change the identity a reply was tagged with.
    acp_prompt_id: str
    # ID of the prompt an ACP reply answers (see ``acp_prompt_id``), so a
    # fresh or stale session knows which prompts are done from the log itself.
    # Not a position: deleting an older message must not shift it.
    acp_answered_user_id: str
    # Set on a user prompt while ACP is running it, and removed when its reply is
    # saved (also by a step interrupted meanwhile) or the prompt fails. It stays
    # when the prompt fails after its step was interrupted, or the server stops
    # before the reply is saved, so a command the agent may already have
    # executed is not sent again.
    acp_prompt_sent: bool
    # Set in a lossless archive on an ACP prompt an edit or undo removed from
    # the view, so a late reply to it is dropped. Cleared if it is restored.
    acp_prompt_deleted: bool
    # Set on an ACP reply saved by a step that was interrupted while the agent
    # was answering: the turn happened, but its step no longer owned the session.
    acp_interrupted: bool
    # Effective reasoning effort level applied to the request (e.g. "high"),
    # set only when ``GPTME_THINKING_EFFORT`` (or a model ``:level`` suffix)
    # actually shaped the request. Absent means the provider default applied.
    reasoning_effort: str
    timings: MessageTimings  # Per-step timing breakdown (ttft_ms, gen_ms, tool_ms, …)
    voice_call: dict[str, object]  # Voice call metadata (call_sid, source, etc.)
    artifacts: list[ArtifactDescriptor]  # tool/plugin-emitted artifact descriptors
    panel_hints: list[PanelHint]
    sources: list[SourceDescriptor]  # external context this tool result holds
    tool: str  # tool that produced this result message
    # Server decision that let this call run without prompting, kept for clients.
    approval_source: str
    risk_class: str
    approval_reason: str
    # "denied": the call did not run (policy block, user skip, aborted edit);
    # "failed": the tool ran and raised or reported failure.
    # Structured signals, never inferred from text.
    tool_status: Literal["denied", "failed"]
    # which tool call produced this message: its index among the tool calls of
    # the preceding assistant message (set by execute_msg; not sent to models)
    tool_call: int
    # Identifies one generated startup-prompt generation. A newer generation
    # supersedes older ones in provider context while all remain on disk.
    prompt_generation: str
    # How many messages that generation has. A resume cut off mid-write saved
    # fewer, and the next resume must finish it.
    prompt_generation_len: int
    # Model (full name), tool format, tools and agent profile of a startup prompt;
    # stamped on its first message so a resume can tell a stale prompt apart.
    prompt_model: str
    prompt_tool_format: str
    # Resolved workspace and agent directory (None: none) the prompt was made with.
    prompt_workspace: str | None
    prompt_agent: str | None
    prompt_tools: list[str]
    prompt_tools_transient: bool
    prompt_profile: str | None
    # The profile section inside that prompt, when the profile has instructions.
    prompt_profile_text: str
    # Explicit --system/--no-workspace/--context-include choices behind a startup
    # prompt (gptme.commands.resume_prompt.ResumePromptArgs as a dict).
    prompt_args: dict[str, Any]
    # Provenance marker for system messages generated around a compaction checkpoint.
    compaction_artifact: str
    skill_invocation_id: str  # Explicit skill invocation that queued this prompt
    # Durable queue routing and same-user peer provenance (not authentication).
    branch: str
    steer: bool
    client_id: str  # The sender's id, to recognise a prompt that is sent again
    peer_sender: str
    peer_sender_pid: int
    peer_message_id: str
    peer_sender_logdir: str
    # Set when the degeneration guard aborted mid-stream and retried on another provider.
    degeneration: DegenerationData
    # Opaque Gemini thought signatures keyed by tool call_id. Gemini's
    # OpenAI-compatible API rejects a tool turn unless each signature is sent
    # back on the function call it came with.
    thought_signatures: dict[str, str]
    # Stable key for resume-only prompt messages (e.g. a re-applied agent
    # profile) so repeated resumes replace the same message instead of
    # stacking duplicates or matching by content substring.
    resume_key: str
    # A resume_key message without content of its own: it ends an earlier one.
    resume_only_replaces: bool
    # The section of the startup prompt that a resume_key message replaces. It is
    # left out of provider context for as long as the message applies.
    resume_replaces: str
    # Marks a resume-only message as belonging to one process's run (see
    # ``RUN_SCOPE``). It is saved with the log but provider-visible only while
    # that process runs, so a one-run setting leaves nothing behind.
    run_scope: str
    # Signed Anthropic native-compaction block (compact-2026-09-04 beta),
    # round-tripped verbatim as the first content block of later requests.
    anthropic_compaction_block: dict[str, object]
    # Responses-only replay data. Consumers validate current content before use.
    responses_output: ResponsesOutput


# Identifies this process. A resume message tagged with it (``run_scope``
# metadata) is for this run only: a later process reads it as left over.
RUN_SCOPE = uuid.uuid4().hex


def is_other_run_msg(msg: "Message") -> bool:
    """Whether ``msg`` was written for a run of another process.

    Such a resume message stays in the log, but nothing may apply it again.
    """
    scope = msg.metadata.get("run_scope") if msg.metadata else None
    return scope is not None and scope != RUN_SCOPE


_TOKEN_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
)


def _native_toml(value: object) -> object:
    """Convert tomlkit items to native Python values.

    tomlkit cannot subclass ``bool``, so a TOML ``true`` inside an array stays
    a ``tomlkit.items.Bool``. Those are not JSON-serializable, and ``str()``
    emits invalid TOML ``True``. Nested tables already unwrap scalars; arrays
    do not. Recurse through plain dicts/lists so a shallow ``dict(table)`` is
    covered too.
    """
    if isinstance(value, Item):
        return value.unwrap()
    if isinstance(value, dict):
        return {str(k): _native_toml(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_native_toml(v) for v in value]
    return value


def _plain_metadata_dict(meta: object) -> dict:
    native = _native_toml(meta)
    if not isinstance(native, dict):
        raise TypeError(f"metadata must be a mapping, got {type(native).__name__}")
    return native


def _migrate_metadata(meta: dict, *, from_json: bool = False) -> MessageMetadata:
    """Migrate flat token format to nested ``usage`` format.

    Old format had token fields at the top level alongside ``model`` and ``cost``.
    New format nests them under ``usage``.  This function detects the old format
    and converts it, allowing transparent deserialization of old logs.
    """
    # json.loads output holds no tomlkit values, so skip the recursive conversion
    if not (from_json and isinstance(meta, dict)):
        meta = _plain_metadata_dict(meta)
    # Already migrated (or new format)
    if "usage" in meta or not any(k in meta for k in _TOKEN_KEYS):
        return MessageMetadata(**meta)

    usage: dict[str, int] = {}
    remaining: dict = {}
    for k, v in meta.items():
        if k in _TOKEN_KEYS:
            usage[k] = v
        else:
            remaining[k] = v
    if usage:
        remaining["usage"] = usage
    return MessageMetadata(**remaining)


def _format_toml_value(value: object) -> str:
    """Format a value for TOML inline table, properly escaping strings."""
    if isinstance(value, Item):
        value = value.unwrap()
    if isinstance(value, str):
        return f'"{escape_string(value)}"'
    if isinstance(value, bool):
        # Not str(value): Python renders booleans as "True"/"False", TOML wants
        # the lowercase literals. tomlkit.Bool is not a bool subclass, so unwrap
        # above first.
        return "true" if value else "false"
    if isinstance(value, float):
        # repr() is the shortest exact form and valid TOML (incl. inf/nan);
        # fixed-point truncated small costs such as 3e-07 to 0.0.
        return repr(value)
    return str(value)


def _format_toml_inline_table(d: dict) -> str:
    """Format a dict as a TOML inline table, recursing into nested dicts/lists.

    Members whose value is ``None`` are omitted: TOML has no null literal, and
    an absent key is what the ``total=False`` metadata types read back as
    ``None``.
    """
    items = [
        f'"{escape_string(str(k))}" = {_format_toml_member(v)}'
        for k, v in d.items()
        if v is not None
    ]
    return f"{{ {', '.join(items)} }}"


def _format_toml_array(lst: list) -> str:
    """Format a list as a TOML array, recursing into nested dicts/lists.

    ``None`` members are dropped like the inline-table keys above; metadata
    arrays are value lists (artifacts, panel hints), not positional ones.
    """
    return f"[{', '.join(_format_toml_member(v) for v in lst if v is not None)}]"


def _format_toml_member(value: object) -> str:
    """Format any metadata member (scalar, dict, or list) for TOML."""
    if isinstance(value, dict):
        return _format_toml_inline_table(value)
    if isinstance(value, list):
        return _format_toml_array(value)
    return _format_toml_value(value)


def _format_metadata_toml(metadata: MessageMetadata) -> str:
    """Format metadata as a TOML inline table.

    Handles scalars, nested dicts (e.g. ``usage``), and lists of inline tables
    (e.g. ``artifacts``) so all metadata round-trips through hand-editing.
    """
    return f"metadata = {_format_toml_inline_table(dict(metadata))}"


@dataclass(frozen=True, eq=False)
class Message:
    """
    A message in the assistant conversation.

    Attributes:
        role: The role of the message sender (system, user, or assistant).
        content: The content of the message.
        timestamp: The timestamp of the message.
        files: Files attached to the message, could e.g. be images for vision.
        pinned: Whether this message should be pinned to the top of the chat, and never context-trimmed.
        hide: Whether this message should be hidden from the chat output (but still be sent to the assistant).
        quiet: Whether this message should be printed on execution (will still print on resume, unlike hide).
               This is not persisted to the log file.
        ui_only: Whether this message is a UI/status message that must not be sent to
               the provider. Kept in the log for display, but excluded by prepare_messages().
        metadata: Optional metadata including token usage and cost information.
    """

    role: Literal["system", "user", "assistant"]
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    files: list[FilePath] = field(default_factory=list)
    # {attachment_hash_key(filepath): hash}
    file_hashes: dict[str, str] = field(default_factory=dict)
    call_id: str | None = None

    pinned: bool = False
    hide: bool = False
    quiet: bool = False
    # Status/progress messages are shown in the UI but never sent to the provider.
    # Unlike ``hide`` (which is display-only), this removes the message from the
    # provider-visible context entirely (see prepare_messages()).
    ui_only: bool = False
    # Number of later assistant turns after which this message is pruned from context.
    # None means the message is never automatically pruned.
    # ephemeral_ttl=2 means: keep for 2 more assistant turns, then drop from prepare_messages().
    ephemeral_ttl: int | None = None

    # Metadata for token usage and cost tracking
    metadata: MessageMetadata | None = None
    # Content shown only by the immediate text-terminal render. It is deliberately
    # not persisted, so resumed logs render the complete message content.
    terminal_display_content: str | None = None
    # Row keys this version does not know (e.g. written by a newer gptme).
    # Kept so a full transcript rewrite (undo, edit, fork, ...) writes them back
    # instead of deleting them from rows the operation did not touch. They are
    # bound to the content they were read with: once the content is edited
    # they may describe stale data, so to_dict stops writing them.
    unknown_fields: dict[str, Any] = field(default_factory=dict, repr=False)
    _unknown_fields_content: str | None = field(default=None, repr=False)

    def __post_init__(self):
        assert isinstance(self.timestamp, datetime)

    def __repr__(self):
        content = textwrap.shorten(self.content, 20, placeholder="...")
        return f"<Message role={self.role} content={content}>"

    def __str__(self):
        """The full content, so ``print(job_output(1))`` shows the output."""
        return self.content

    def __eq__(self, other):
        if not isinstance(other, Message):
            return False
        return self.role == other.role and self.content == other.content

    def concat(self, other: "Message", separator: str = "\n\n") -> "Message":
        """Concatenate two messages of the same role.

        Merges content with separator, and combines files and file_hashes.
        Preserves timestamp from the first message.

        Args:
            other: Message to concatenate with this one
            separator: String to join content with (default: "\\n\\n")

        Returns:
            New Message with merged content and files

        Raises:
            ValueError: If messages have different roles
        """
        if self.role != other.role:
            raise ValueError(
                f"Cannot concatenate messages with different roles: {self.role} vs {other.role}"
            )

        # Merge file_hashes (other's hashes take precedence for same paths)
        merged_hashes = {**self.file_hashes, **other.file_hashes}

        # Use the shorter TTL when concatenating (the message expires sooner)
        ttls = [t for t in (self.ephemeral_ttl, other.ephemeral_ttl) if t is not None]
        merged_ttl = min(ttls) if ttls else None

        return self.replace(
            content=f"{self.content}{separator}{other.content}",
            files=self.files + other.files,
            file_hashes=merged_hashes,
            # Keep pinned/hide/quiet/ui_only if either message has it set
            pinned=self.pinned or other.pinned,
            hide=self.hide or other.hide,
            quiet=self.quiet or other.quiet,
            ui_only=self.ui_only or other.ui_only,
            ephemeral_ttl=merged_ttl,
        )

    def __hash__(self):
        return hash((self.role, self.content))

    def len_tokens(self, model: str) -> int:
        return len_tokens(self, model=model)

    def replace(self, **kwargs) -> Self:
        """Replace attributes of the message."""
        return dataclasses.replace(self, **kwargs)

    def to_dict(self, keys=None) -> dict:
        """Return a dict representation of the message, serializable to JSON."""

        d: dict = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }
        # ISO strings omit fold. Keep the second pass of a repeated local hour
        # without making naive timestamps aware (which would break comparisons).
        if self.timestamp.fold:
            d["timestamp_fold"] = self.timestamp.fold
        if self.files:
            # Resolve Paths to absolute paths, keep URIs as-is
            d["files"] = [
                str(f) if isinstance(f, URI) else attachment_hash_key(f)
                for f in self.files
            ]
        if self.file_hashes:
            d["file_hashes"] = self.file_hashes
        if self.pinned:
            d["pinned"] = True
        if self.hide:
            d["hide"] = True
        if self.ui_only:
            d["ui_only"] = True
        if self.ephemeral_ttl is not None:
            d["ephemeral_ttl"] = self.ephemeral_ttl
        if self.call_id:
            d["call_id"] = self.call_id
        # Only serialize metadata if it has content (compact storage)
        if self.metadata:
            meta_dict = _plain_metadata_dict(self.metadata)
            # Ensure nested usage dict is also a plain dict (not tomlkit types)
            usage = meta_dict.get("usage")
            if isinstance(usage, dict):
                meta_dict["usage"] = dict(usage)
            d["metadata"] = meta_dict
        if self.unknown_fields and self._unknown_fields_content == self.content:
            for key, value in self.unknown_fields.items():
                d.setdefault(key, value)
        if keys:
            return {k: d[k] for k in keys if k in d}
        return d

    def to_xml(self) -> str:
        """Converts a message to an XML string with proper escaping."""
        # Use quoteattr for role to handle quotes and special chars safely
        # Use xml_escape for content to handle <, >, & characters
        return f"<message role={quoteattr(self.role)}>\n{xml_escape(self.content)}\n</message>"

    def format(
        self,
        oneline: bool = False,
        highlight: bool = False,
        max_length: int | None = None,
    ) -> str:
        """Format the message for display.

        Args:
            oneline: Whether to format the message as a single line
            highlight: Whether to highlight code blocks
            max_length: Maximum length of the message. If None, no truncation is applied.
                       If set, will truncate at first newline or max_length, whichever comes first.
        """
        if max_length is not None:
            # Leading blank lines (incl. CRLF/whitespace-only ones) would make
            # the first line empty; keep the first text line's indentation.
            stripped = re.sub(r"^(?:[^\S\n]*\n)+", "", self.content)
            if not stripped.strip():
                # All-blank message: keep the original so the preview still
                # shows the sender with a "..." placeholder.
                stripped = self.content
            first_newline = stripped.find("\n")
            max_length = (
                min(max_length, first_newline) if first_newline != -1 else max_length
            )
            content = stripped[:max_length]
            if len(content) < len(stripped):
                content += "..."
            temp_msg = self.replace(content=content)
            return format_msgs([temp_msg], oneline=True, highlight=highlight)[0]
        return format_msgs([self], oneline=oneline, highlight=highlight)[0]

    def print(self, oneline: bool = False, highlight: bool = True) -> None:
        print_msg(self, oneline=oneline, highlight=highlight)

    def _unknown_fields_toml(self) -> str:
        """The unknown fields for :meth:`to_toml`, if they still apply.

        They are JSON in a string, because TOML has no null, and carry a digest of
        the content, so that :func:`_unknown_fields_from_toml` can tell whether it
        was edited.
        """
        if not self.unknown_fields or self._unknown_fields_content != self.content:
            return ""
        fields = escape_string(json.dumps(self.unknown_fields))
        return (
            f'unknown_fields = "{fields}"\n'
            f'unknown_fields_for = "{_content_digest(self.content)}"'
        )

    def to_toml(self) -> str:
        """Converts a message to a TOML string, for easy editing by hand in editor to then be parsed back."""
        flags = []
        if self.pinned:
            flags.append("pinned")
        if self.hide:
            flags.append("hide")
        if self.ui_only:
            flags.append("ui_only")
        flags_toml = "\n".join(f"{flag} = true" for flag in flags)
        if self.ephemeral_ttl is not None:
            sep = "\n" if flags_toml else ""
            flags_toml += f"{sep}ephemeral_ttl = {self.ephemeral_ttl}"
        # Use proper TOML array syntax with escaped strings (not Python repr)
        if self.files:
            escaped_files = ", ".join(f'"{escape_string(str(f))}"' for f in self.files)
            files_toml = f"files = [{escaped_files}]"
        else:
            files_toml = ""
        # Serialize file_hashes as TOML inline table with proper escaping
        if self.file_hashes:
            items = ", ".join(
                f'"{escape_string(k)}" = "{escape_string(v)}"'
                for k, v in self.file_hashes.items()
            )
            file_hashes_toml = f"file_hashes = {{ {items} }}"
        else:
            file_hashes_toml = ""
        # Serialize metadata as TOML inline table if present
        if self.metadata:
            metadata_toml = _format_metadata_toml(self.metadata)
        else:
            metadata_toml = ""
        # Serialize call_id only if present (avoid serializing "None" as string)
        call_id_toml = (
            f'call_id = "{escape_string(self.call_id)}"' if self.call_id else ""
        )
        extra = (
            flags_toml
            + "\n"
            + files_toml
            + "\n"
            + file_hashes_toml
            + "\n"
            + metadata_toml
            + "\n"
            + call_id_toml
            + ("\ntimestamp_fold = 1" if self.timestamp.fold else "")
            + "\n"
            + self._unknown_fields_toml()
        ).strip()

        # Escape each real line separately: replacing escaped \\n globally also
        # changes literal backslash-n (e.g. JSON arguments) into TOML line
        # continuations, silently corrupting the content on reload.
        content = "\n".join(escape_string(line) for line in self.content.split("\n"))
        # Don't strip - preserve whitespace for data integrity

        return f'''[message]
role = "{self.role}"
content = """
{content}
"""
timestamp = "{self.timestamp.isoformat()}"
{extra}
'''

    @classmethod
    def from_toml(cls, toml: str) -> Self:
        """
        Converts a TOML string to a message.

        The string can be a single [[message]].
        """

        t = tomlkit.parse(toml)
        assert "message" in t and isinstance(t["message"], dict)
        msg: dict = t["message"]

        # Parse metadata if present (migrate old flat format if needed)
        metadata: MessageMetadata | None = None
        if msg.get("metadata"):
            metadata = _migrate_metadata(dict(msg["metadata"]))

        return cls(
            msg["role"],
            _fix_toml_content(msg["content"]),
            pinned=msg.get("pinned", False),
            hide=msg.get("hide", False),
            ui_only=msg.get("ui_only", False),
            ephemeral_ttl=msg.get("ephemeral_ttl"),
            files=[parse_file_reference(f) for f in msg.get("files", [])],
            file_hashes=msg.get("file_hashes", {}),
            timestamp=isoparse(msg["timestamp"]).replace(
                fold=msg.get("timestamp_fold", 0)
            ),
            call_id=msg.get("call_id"),
            metadata=metadata,
            **_unknown_fields_from_toml(msg),
        )

    def get_codeblocks(self) -> list[Codeblock]:
        """
        Get all codeblocks from the message content.
        """
        content_str = self.content

        # prepend newline to make sure we get the first codeblock
        if not content_str.startswith("\n"):
            content_str = "\n" + content_str

        # check if message contains a code block
        backtick_count = content_str.count("\n```")
        if backtick_count < 2:
            return []

        return Codeblock.iter_from_markdown(content_str)

    def cost(self, model: str | None = None, output=False) -> float:
        """Get the input cost of the message in USD."""
        from .llm.models import get_default_model, get_model  # noreorder

        m = get_model(model) if model else get_default_model()
        assert m, "No model specified or loaded"
        tok = len_tokens(self, f"{m.provider}/{m.model}")
        price = (m.price_output if output else m.price_input) / 1_000_000
        return tok * price


_THINK_SIG_OPEN = re.compile(r"<!--\s*think-sig:")
_WHITESPACE_RUN = re.compile(r"\s*")


def _strip_think_sig(content: str) -> str:
    """Strip think-sig comments from message content.

    Anthropic extended thinking signatures may be serialized into message
    content as multiline comments. They are implementation noise the user
    shouldn't see, while the surrounding thinking text can still be useful.
    """
    # Scan with str.find instead of one lazy regex: an opener with no closer
    # makes ``.*?-->`` rescan to the end of the text for every opener (quadratic).
    parts: list[str] = []
    pos = 0
    while opener := _THINK_SIG_OPEN.search(content, pos):
        close = content.find("-->", opener.end())
        if close < 0:
            break
        parts.append(content[pos : opener.start()])
        pos = _WHITESPACE_RUN.match(content, close + 3).end()  # type: ignore[union-attr]
    parts.append(content[pos:])
    return "".join(parts)


def _escape_markup_exact(text: str) -> str:
    # Rich's escape handles tags like \[red], but its renderer also consumes
    # one backslash before non-tags like \[0-9] or an unmatched bracket.
    if r"\[" in text:
        text = re.sub(r"\\\[(?![a-z#/@][^[]*?])", r"\\\\[", text)
    # Rich also doubles a trailing backslash, in case a tag follows. None does
    # here, so the extra one would be shown; the newline keeps it from being added.
    return escape_markup(text + "\n")[:-1]


def _code_markup(code: str, label: str) -> str:
    """``code`` as Rich markup with syntax colours, every character kept."""
    lang, _, path = label.strip().partition(" ")
    if lang in ("save", "append") and path:
        lang = Syntax.guess_lexer(path.strip())
    # The terminal's own colours, which stay readable on a light background.
    # tab_size=0: expanding tabs would shift every later colour.
    text = Syntax("", lang, theme="ansi_dark", tab_size=0).highlight(code)
    if text.plain != code + "\n":  # e.g. "\r\n" was changed: colours would be off
        return _escape_markup_exact(code)
    # Neighbouring pieces with the same style are joined: a literal "[red]" must
    # not be split, or its parts would be escaped as if they were no tag.
    pieces: list[tuple[str, list[str]]] = []
    end = 0
    for span in [*text.spans, Span(len(code), len(code), "")]:
        style = "" if str(span.style) == "none" else str(span.style)
        for piece, piece_style in (
            (code[end : span.start], ""),
            (code[span.start : span.end], style),
        ):
            if piece and pieces and pieces[-1][0] == piece_style:
                pieces[-1][1].append(piece)
            elif piece:
                pieces.append((piece_style, [piece]))
        end = span.end

    markup = []
    for style, parts in pieces:
        escaped = _escape_markup_exact("".join(parts))
        # A tag follows every piece, and backslashes before a tag would escape it.
        escaped += "\\" * (len(escaped) - len(escaped.rstrip("\\")))
        markup.append(f"[{style or 'default'}]{escaped}[/]")
    return "".join(markup)


def _split_fenced_code_blocks(
    text: str,
) -> list[tuple[bool, str | tuple[str, str, str, str, str, str]]]:
    """Split text into literal prose segments and matched fenced code blocks."""
    lines = text.splitlines(keepends=True)
    segments: list[tuple[bool, str | tuple[str, str, str, str, str, str]]] = []
    prose: list[str] = []
    opener_re = re.compile(r"^([ \t]*)(`{3,})([^`\r\n]*)(\r?\n)$")
    idx = 0
    while idx < len(lines):
        opener = opener_re.match(lines[idx])
        if opener is None:
            prose.append(lines[idx])
            idx += 1
            continue
        open_ws, fence, lang, _ = opener.groups()
        closer_re = re.compile(rf"^([ \t]*)(`{{{len(fence)},}})[ \t]*(\r?\n|$)")
        closer_idx = None
        closer_match = None
        for j in range(idx + 1, len(lines)):
            closer_match = closer_re.match(lines[j])
            if closer_match is not None:
                closer_idx = j
                break
        if closer_idx is None or closer_match is None:
            prose.append(lines[idx])
            idx += 1
            continue
        if prose:
            segments.append((False, "".join(prose)))
            prose.clear()
        close_ws, close_fence, trailing_nl = closer_match.groups()
        body = "".join(lines[idx + 1 : closer_idx])
        segments.append((True, (open_ws, fence, lang, body, close_ws, close_fence)))
        if trailing_nl:
            prose.append(trailing_nl)
        idx = closer_idx + 1
    if prose:
        segments.append((False, "".join(prose)))
    return segments


def format_msgs(
    msgs: list[Message],
    oneline: bool = False,
    highlight: bool = False,
    indent: int = 0,
    terminal_projection: bool = True,
    echo_limits: bool = False,
) -> list[str]:
    """Formats messages for printing to the console.

    terminal_projection: use `terminal_display_content` in place of `content`
        when set (the default, matching terminal rendering). Callers that need
        complete content (e.g. summarization or a full log view) must pass False.
    echo_limits: bound display text after signature stripping and native-call
        projection, before Rich rendering.
    """
    # Import here to avoid circular import
    from .config import get_config
    from .util.terminal import strip_terminal_controls
    from .util.tool_display import ToolCallDisplay, ToolCodeDisplay, dump_arguments

    outputs = []
    for msg in msgs:
        # Use configured username for user messages, otherwise capitalize the role
        if msg.role == "user":
            userprefix = get_config().user.user.name
        else:
            userprefix = msg.role.capitalize()
        if highlight:
            color = role_color(msg.role)
            userprefix = f"[bold {color}]{userprefix}[/bold {color}]"

        # get terminal width
        max_len = shutil.get_terminal_size().columns - len(userprefix)
        content = (
            msg.terminal_display_content
            if terminal_projection and msg.terminal_display_content is not None
            else msg.content
        )
        raw_content = _strip_think_sig(content)
        # Before highlighting, whose own colour codes must reach the terminal.
        stripped_content = strip_terminal_controls(raw_content)
        output = ""
        if oneline:
            content = (
                _clip_for_echo(stripped_content) if echo_limits else stripped_content
            ).replace("\n", "\\n")
            if highlight:
                content = _escape_markup_exact(content)
            output += textwrap.shorten(content, width=max_len, placeholder="...")
            if len(output) < 20 and len(content) > max_len:
                # shorten() collapsed to (almost) nothing, e.g. one very long word
                output = content[:max_len] + "..."
        else:
            multiline = "\n" in stripped_content
            output += "\n" + indent * " " if multiline else ""
            parts: list[str | Text | ToolCodeDisplay] = [stripped_content]
            if terminal_projection and msg.role == "assistant":
                # Parse the raw text: stripping it first could change argument names.
                display = ToolCallDisplay()
                parts = [
                    strip_terminal_controls(p)
                    if isinstance(p, str)
                    else Text(strip_terminal_controls(p.plain))
                    if isinstance(p, Text)
                    else p
                    for p in [*display.feed(raw_content), Text(display.finish())]
                ]
            budget = _ECHO_MAX_CHARS
            for part_index, part in enumerate(parts):
                if echo_limits:
                    if budget <= 0:
                        # The previous part already consumed the display budget;
                        # even a notice must not extend it (nor an empty tail).
                        break
                    # Keep room for a truncation notice while later parts remain,
                    # so a part dropped for lack of budget is never silent.
                    part_budget = budget - (
                        len(_ECHO_TRUNCATED)
                        if any(_has_echo_content(p) for p in parts[part_index + 1 :])
                        else 0
                    )
                    if isinstance(part, ToolCodeDisplay):
                        # Parse complete native JSON before clipping its display body.
                        # Fall back to bounded plain text only when a single rendered
                        # line exceeds _ECHO_MAX_LINE or the total exceeds part_budget.
                        if part.fallback is not None:
                            arguments = dump_arguments(part.fallback, indent=2)
                        elif part.arguments:
                            arguments = "arguments: " + dump_arguments(part.arguments)
                        else:
                            arguments = ""
                        if (
                            len(arguments) + len(part.header) > part_budget
                            or len(part.header) > _ECHO_MAX_LINE
                            or any(
                                len(line) > _ECHO_MAX_LINE
                                for line in arguments.split("\n")
                            )
                        ):
                            part = Text(
                                "\n".join(
                                    s for s in (part.header, arguments, part.code) if s
                                )
                            )
                        else:
                            part = dataclasses.replace(
                                part,
                                code=_clip_or_notice(
                                    part.code,
                                    max_chars=part_budget
                                    - len(arguments)
                                    - len(part.header),
                                    room=budget - len(arguments) - len(part.header),
                                ),
                            )
                            budget -= len(part.code) + len(arguments) + len(part.header)
                    if isinstance(part, (str, Text)):
                        plain = part.plain if isinstance(part, Text) else part
                        clipped = _clip_or_notice(
                            plain, max_chars=part_budget, room=budget
                        )
                        budget -= len(clipped)
                        part = Text(clipped) if isinstance(part, Text) else clipped
                if isinstance(part, ToolCodeDisplay):
                    rendered = rich_to_str(
                        part.render(highlight), force_terminal=highlight
                    )
                    output += textwrap.indent(
                        Text.from_ansi(rendered).markup if highlight else rendered,
                        prefix=indent * " ",
                    )
                    continue
                if isinstance(part, Text):
                    output += textwrap.indent(
                        _escape_markup_exact(part.plain) if highlight else part.plain,
                        prefix=indent * " ",
                    )
                    continue
                for is_fence, chunk in _split_fenced_code_blocks(part):
                    if not is_fence:
                        assert isinstance(chunk, str)
                        # Escape Rich markup in non-code-block content
                        block = _escape_markup_exact(chunk) if highlight else chunk
                        output += textwrap.indent(block, prefix=indent * " ")
                        continue
                    assert not isinstance(chunk, str)
                    open_ws, fence, lang, body, close_ws, close_fence = chunk
                    if highlight:
                        fmt = "underline blue"
                        # Escape label and newline together: escaping the label
                        # alone doubles a trailing backslash, which then renders.
                        lang_line = _escape_markup_exact(lang + "\n")
                        highlighted = _code_markup(body.rstrip(), lang)
                        if highlighted:
                            output += (
                                f"{open_ws}{fence}[{fmt}]{lang_line}[/{fmt}]"
                                f"{highlighted.rstrip()}\n{close_ws}{close_fence}"
                            )
                        else:
                            output += (
                                f"{open_ws}{fence}[{fmt}]{lang_line}[/{fmt}]"
                                f"{close_ws}{close_fence}"
                            )
                    else:
                        output += (
                            f"{open_ws}{fence}{lang}\n{body}{close_ws}{close_fence}"
                        )

        status_emoji = ""
        if msg.role == "system":
            first_line = stripped_content.split("\n", 1)[0].lower()
            first_three_words = first_line.split()[:3]
            isSuccess = first_line.startswith(("saved", "appended")) or any(
                word in ["success", "successfully"] for word in first_three_words
            )
            isError = first_line.startswith(("error", "failed"))
            if isSuccess:
                status_emoji = "✅ "
            elif isError:
                status_emoji = "❌ "

        if stripped_content:
            outputs.append(f"{userprefix}: {status_emoji}{output.rstrip()}")
        else:
            outputs.append("")
    return outputs


# Bound input before terminal formatting: Rich's repr highlighter is quadratic
# on long whitespace-free lines. These limits affect the echo, not stored data.
_ECHO_MAX_LINE = 4096
_ECHO_MAX_CHARS = 200_000
_ECHO_TRUNCATED = "\n... [output truncated for display]"


def _has_echo_content(part: object) -> bool:
    # Tool-call displays always render a header; only str/Text can be empty.
    if isinstance(part, Text):
        return bool(part.plain)
    if isinstance(part, str):
        return bool(part)
    return True


def _clip_for_echo(text: str, *, max_chars: int = _ECHO_MAX_CHARS) -> str:
    if len(text) <= min(_ECHO_MAX_LINE, max_chars):
        return text
    # Slice before splitting so even enormous messages need only bounded work.
    prefix = text[:max_chars]
    lines = []
    prefix_lines = prefix.split("\n")
    for index, line in enumerate(prefix_lines):
        if len(line) > _ECHO_MAX_LINE:
            # The last prefix line may continue past the total display limit.
            qualifier = (
                "at least "
                if len(text) > len(prefix) and index == len(prefix_lines) - 1
                else ""
            )
            line = (
                f"{line[:_ECHO_MAX_LINE]}... "
                f"[{qualifier}{len(line) - _ECHO_MAX_LINE} more chars]"
            )
        lines.append(line)
    clipped = "\n".join(lines)
    if len(text) > len(prefix) or len(clipped) > max_chars:
        if max_chars < len(_ECHO_TRUNCATED):
            # Skip this part rather than displaying a fragment of the notice.
            return ""
        clipped = clipped[: max_chars - len(_ECHO_TRUNCATED)] + _ECHO_TRUNCATED
    return clipped


def _clip_or_notice(text: str, *, max_chars: int, room: int) -> str:
    """Clip `text`, but never let a non-empty part vanish without a notice.

    `_clip_for_echo` returns "" when `max_chars` is too small for a notice.
    When the real remaining `room` can hold one, show that instead of an empty
    part (e.g. a tool call with a blank command).
    """
    clipped = _clip_for_echo(text, max_chars=max_chars)
    notice = _ECHO_TRUNCATED.lstrip("\n")
    if text and not clipped and len(notice) <= room:
        return notice
    return clipped


def _print_raw(text: str) -> None:
    """Print without Rich, after Rich failed. Never raises.

    Callers print while persisting messages, so an unprintable message must not
    fail the operation that produced it.
    """
    try:
        # Rich keeps text it failed to write and retries it on every later
        # print, which would then fail too. Capturing discards it.
        with console.capture():
            pass
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(encoding, "backslashreplace").decode(encoding))
    except Exception:
        logger.exception("Could not print message")


def print_msg(
    msg: Message | list[Message],
    oneline: bool = False,
    highlight: bool = True,
    show_hidden: bool = False,
) -> int:
    """Prints the log to the console. Returns the number of messages shown."""
    # Quiet mode: suppress terminal output (not JSON — JSON is the structured interface).
    # Only skip if we're not in JSON mode.
    if is_output_quiet() and not is_output_json():
        return 0

    # if not tty, force highlight=False (for tests and such)
    if not sys.stdout.isatty():
        highlight = False

    msgs = msg if isinstance(msg, list) else [msg]

    # JSON output mode: emit line-delimited dicts to stdout
    if is_output_json():
        out = json_stdout()
        shown = 0
        for m in msgs:
            if m.hide and not show_hidden:
                continue
            shown += 1
            event: dict = {
                "type": "message",
                "role": m.role,
                "content": m.content,
                "timestamp": m.timestamp.isoformat(),
            }
            if m.files:
                event["files"] = [
                    str(f) if isinstance(f, URI) else str(f.resolve()) for f in m.files
                ]
            if m.call_id:
                event["call_id"] = m.call_id
            if m.metadata:
                meta_dict = _plain_metadata_dict(m.metadata)
                # Ensure nested usage dict is also a plain dict (not tomlkit types),
                # same as to_dict() — avoids default=str garbling structured data.
                usage = meta_dict.get("usage")
                if isinstance(usage, dict):
                    meta_dict["usage"] = dict(usage)
                event["metadata"] = meta_dict
            out.write(json.dumps(event, default=str) + "\n")
        out.flush()
        return shown

    msgstrs = format_msgs(msgs, highlight=highlight, oneline=oneline, echo_limits=True)
    skipped_hidden = 0
    shown = 0
    for m, s in zip(msgs, msgstrs):
        if m.hide and not show_hidden:
            skipped_hidden += 1
            continue
        if not s:
            continue
        try:
            # Plain-text formatting intentionally preserves literal Rich syntax.
            # Disable markup and emoji parsing at the rendering boundary so strings
            # such as "[/home/runner/run.sh]" and ":warning:" stay unchanged.
            console.print(s, markup=highlight, emoji=False)
        except Exception:
            # rich can throw errors, if so then print the raw message
            logger.exception("Error printing message")
            _print_raw(s)
        shown += 1
    # Only show the skip notice when printing a multi-message log (e.g. /log),
    # not when a single appended message happens to be hidden (spammy mid-reply).
    if skipped_hidden and len(msgs) > 1:
        console.print(
            f"[dim]Skipped {skipped_hidden} hidden system messages (/log --hidden to show)[/]"
        )
    return shown


def msgs_to_toml(msgs: Iterable[Message]) -> str:
    """Converts a list of messages to a TOML string, for easy editing by hand in editor to then be parsed back."""
    t = ""
    for msg in msgs:
        # Only the table header at the top is the header: a message may talk
        # about "[message]" in its own text, and replacing those occurrences
        # rewrites the content on the way back in.
        t += msg.to_toml().replace("[message]", "[[messages]]", 1) + "\n\n"

    return t


def _fix_toml_content(content: str) -> str:
    """
    Remove exactly one trailing newline that TOML multiline format adds.

    TOML multiline strings (using triple quotes) add a newline before the
    closing delimiter. This function removes that artifact while preserving
    all other whitespace.
    """
    content = content.removesuffix("\n")
    return content


def _content_digest(content: str) -> str:
    # surrogatepass: a truncated emoji can leave half of one in a message.
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()


def _unknown_fields_from_toml(msg: dict) -> dict[str, Any]:
    """Message arguments for the unknown fields, none if the content was edited.

    Their line can be edited too: without a JSON object in it there are none.
    """
    content = _fix_toml_content(msg["content"])
    if msg.get("unknown_fields_for") != _content_digest(content):
        return {}
    try:
        fields = json.loads(msg["unknown_fields"])
    except (KeyError, TypeError, ValueError):
        return {}
    if not isinstance(fields, dict):
        return {}
    return {"unknown_fields": fields, "_unknown_fields_content": content}


def toml_to_msgs(toml: str) -> list[Message]:
    """
    Converts a TOML string to a list of messages.

    The string can be a whole file with multiple [[messages]].
    """
    t = tomlkit.parse(toml)
    if "messages" not in t:
        raise ValueError("TOML document has no [[messages]] table")
    if not isinstance(t["messages"], list):
        raise ValueError("TOML messages must be an array of [[messages]] tables")
    msgs: list[dict] = t["messages"]

    return [
        Message(
            msg["role"],
            _fix_toml_content(msg["content"]),
            pinned=msg.get("pinned", False),
            hide=msg.get("hide", False),
            ui_only=msg.get("ui_only", False),
            ephemeral_ttl=msg.get("ephemeral_ttl"),
            timestamp=isoparse(msg["timestamp"]).replace(
                fold=msg.get("timestamp_fold", 0)
            ),
            files=[parse_file_reference(f) for f in msg.get("files", [])],
            file_hashes=dict(msg.get("file_hashes", {})),
            call_id=msg.get("call_id"),
            metadata=_migrate_metadata(dict(msg["metadata"]))
            if msg.get("metadata")
            else None,
            **_unknown_fields_from_toml(msg),
        )
        for msg in msgs
    ]


def msgs2dicts(msgs: list[Message]) -> list[dict]:
    """Convert a list of Message objects to a list of dicts ready to pass to an LLM."""
    return [msg.to_dict(keys=["role", "content", "files", "call_id"]) for msg in msgs]


def _transparent_system_notice(msg: Message) -> bool:
    """True for system notices that must not look like crash recovery."""
    if msg.role != "system" or msg.call_id:
        return False
    meta = msg.metadata or {}
    return (
        "compaction_reminder_view" in meta
        or meta.get("idle_notification") is True
        # The model never sees these, so there is nothing in them to answer.
        # Output of a command is kept: it ends the turn of the command's line.
        or (msg.ui_only and not meta.get("command_output"))
    )


def conversation_start(msgs: Sequence[Message]) -> int:
    """The index after the system prompt, the earliest point to go back to.

    Without those messages the model has neither its instructions nor its tools.
    """
    for i, msg in enumerate(msgs):
        meta = msg.metadata or {}
        if (
            msg.role != "system"
            or meta.get("command_output")
            or meta.get("backtrack_summary")
            or meta.get("idle_notification")
        ):
            return i
    return len(msgs)


def turn_messages(msgs: Iterable[Message]) -> list[Message]:
    """The messages that say whose turn it is, without notices and context."""
    return [
        msg
        for msg in msgs
        if not (msg.metadata or {}).get("context_only")
        and not _transparent_system_notice(msg)
    ]
