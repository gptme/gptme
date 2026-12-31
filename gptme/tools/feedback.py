"""
Feedback tool — report product friction to the gptme developers, with the user's approval.

The agent drafts a short structured report (category, severity, title,
summary, optional repro) when the user hits a gptme defect, a missing
capability or confusing behaviour. Nothing is sent until the **user** approves
the exact payload in a direct prompt.

How this differs from :doc:`vent`: ``vent`` is the agent's *own* friction
ledger — it writes locally, involves no human, and nothing leaves the machine.
``feedback`` is *user-facing*: it is about the product, it is addressed to the
developers, and it is sent only after the user says yes to this specific
report.

**Approval cannot be bypassed.** The question is asked through the elicitation
channel (the same one the agent uses to ask the user a question), not through
the tool-confirmation hook. Auto-confirm, ``--no-confirm``, tool allowlists,
"Accept this turn" and a saved "Accept for this session" policy all act on tool
confirmations only, so none of them can answer it. Where no person can be
asked (a non-interactive run without a terminal), nothing is sent.

Users can also report a problem themselves: type ``/feedback`` and what went
wrong. The first line becomes the title.

**What is sent.** Only what the report fields contain, after secret
redaction and length limits, plus environment metadata. The PostHog payload
includes the gptme version, OS, model, instance id and conversation id when
available. The GitHub draft includes the gptme and Python versions, OS and
model. The conversation transcript, file contents and credentials stay local.
PostHog receives the connection IP address. Feedback events disable GeoIP
enrichment. Whether the IP is stored with the event depends on the destination
project's IP data capture setting.

**Where it goes:**

- If ``GPTME_FEEDBACK_POSTHOG_KEY`` is set to a public PostHog project key
  (``phc_...``), the report is sent as a ``feedback_submitted`` event to
  ``GPTME_FEEDBACK_POSTHOG_HOST`` (default ``https://eu.i.posthog.com``) with
  ``source: "agent"``. ``GPTME_FEEDBACK_ENVIRONMENT`` (default ``prod``) sets
  the event's ``environment`` property.
- Otherwise the tool returns a prefilled ``github.com/gptme/gptme/issues/new``
  link. Nothing is transmitted; the user reviews and submits the issue on
  GitHub, which is the approval in that case.

Either way a local copy is appended to ``feedback-reports.jsonl`` in the gptme
data directory.

Rate limits: one report per generation step, and one offer per distinct issue
(by title) per conversation, whether the user accepted or declined.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from ..hooks import HookType
from ..message import Message
from .base import Parameter, ToolSpec, ToolUse

if TYPE_CHECKING:
    from collections.abc import Generator

    from ..logmanager import LogManager

logger = logging.getLogger(__name__)

# Report categories the agent picks from, mapped onto the ``feedback_type``
# values the gptme.ai feedback widget already sends (bug | feature | general),
# so existing PostHog consumers need no new type.
CATEGORY_TO_FEEDBACK_TYPE = {
    "bug": "bug",
    "ux": "general",
    "gap": "feature",
    "docs": "general",
    "general": "general",
}
VALID_CATEGORIES = tuple(CATEGORY_TO_FEEDBACK_TYPE)
VALID_SEVERITIES = ("low", "medium", "high")

MAX_TITLE = 120
MAX_SUMMARY = 2000
MAX_REPRO = 2000

DEFAULT_POSTHOG_HOST = "https://eu.i.posthog.com"
GITHUB_NEW_ISSUE_URL = "https://github.com/gptme/gptme/issues/new"
# Browsers and GitHub reject very long URLs; bound the encoded URL, not characters.
MAX_GITHUB_URL = 6000
HTTP_TIMEOUT_S = 10

# Shared across the separate request contexts used for web tool approvals.
# STEP_PRE clears the conversation's slot before its next generation step.
_step_offered: OrderedDict[str, None] = OrderedDict()
_limit_lock = Lock()

# Issues already offered per conversation: conversation id -> normalized titles.
# Bounded so a long-lived server does not grow it without limit.
_MAX_TRACKED_CONVERSATIONS = 256
_offered: OrderedDict[str, set[str]] = OrderedDict()

_FIELD_RE = re.compile(r"^(category|severity|title|retry)\s*:\s*(.*)$", re.IGNORECASE)
_SUMMARY_LABEL_RE = re.compile(r"^summary\s*:\s*", re.IGNORECASE)
_REPRO_RE = re.compile(r"^repro(?:duction)?(?:\s+steps)?\s*:\s*(.*)$", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(r"(?i)\b(bearer|basic|token)(\s+)[A-Za-z0-9._~+/=-]{16,}")


@dataclass
class FeedbackReport:
    """A structured product-feedback report drafted by the agent."""

    category: str
    severity: str
    title: str
    summary: str
    repro: str | None = None
    environment: dict[str, str] = field(default_factory=dict)
    conversation_id: str | None = None

    @property
    def feedback_type(self) -> str:
        return CATEGORY_TO_FEEDBACK_TYPE[self.category]

    def message(self) -> str:
        """Plain-text message, title first (consumers use its first line)."""
        parts = [self.title, "", self.summary]
        if self.repro:
            parts += ["", "Repro:", self.repro]
        env = ", ".join(f"{k}: {v}" for k, v in self.environment.items())
        parts += ["", "---", f"category: {self.category}, severity: {self.severity}"]
        if env:
            parts.append(env)
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Drafting
# ---------------------------------------------------------------------------


def redact(text: str) -> str:
    """Remove credentials and the home-directory path from report text."""
    from ..util.redact import redact_secret_values_from_output

    text, _ = redact_secret_values_from_output(text)
    text = _AUTH_HEADER_RE.sub(r"\1\2[REDACTED]", text)
    home = str(Path.home())
    if len(home) > 1:
        text = re.sub(re.escape(home) + r"(?=[/\\\s\"'`:;,\)\]}]|$)", "~", text)
    return text


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def parse_block(code: str) -> dict[str, str]:
    """Parse the markdown block form into report fields.

    Leading ``category:``, ``severity:`` and ``title:`` lines, then the
    summary; an optional ``Repro:`` line starts the reproduction steps.

    Without a ``title:`` the first line of the summary is the title, so a user
    can type ``/feedback`` and what went wrong.
    """
    fields: dict[str, str] = {}
    lines = code.strip().splitlines()
    i = 0
    while i < len(lines):
        match = _FIELD_RE.match(lines[i].strip())
        if not match:
            break
        fields[match.group(1).lower()] = match.group(2).strip()
        i += 1
    summary: list[str] = []
    repro: list[str] | None = None
    for line in lines[i:]:
        if repro is None and (match := _REPRO_RE.match(line.strip())):
            repro = [match.group(1)] if match.group(1) else []
            continue
        (summary if repro is None else repro).append(line)
    fields["summary"] = _SUMMARY_LABEL_RE.sub("", "\n".join(summary).strip())
    if fields["summary"] and not fields.get("title"):
        fields["title"] = fields["summary"].splitlines()[0]
    if repro is not None:
        fields["repro"] = "\n".join(repro).strip()
    return fields


def _conversation_id() -> str | None:
    from ..hooks.server_confirm import current_conversation_id
    from ..logmanager import LogManager

    if conversation_id := current_conversation_id.get():
        return conversation_id
    manager = LogManager.get_current_log()
    if manager and manager.logdir:
        return Path(manager.logdir).name
    return None


def _environment() -> dict[str, str]:
    from ..__version__ import __version__

    env = {
        "gptme_version": str(__version__),
        "os": f"{platform.system()} {platform.release()}".strip(),
        "python": platform.python_version(),
    }
    try:
        from ..llm.models import get_default_model

        if model := get_default_model():
            env["model"] = model.full
    except Exception:  # pragma: no cover - model lookup must never block feedback
        pass
    if instance_id := os.environ.get("GPTME_INSTANCE_ID", "").strip():
        env["instance_id"] = instance_id
    return env


def build_report(fields: dict[str, str]) -> FeedbackReport | str:
    """Validate and redact fields into a report, or return an error message."""
    category = (fields.get("category") or "general").strip().lower()
    if category not in CATEGORY_TO_FEEDBACK_TYPE:
        return (
            f"unknown category {category!r}; use one of: {', '.join(VALID_CATEGORIES)}"
        )
    severity = (fields.get("severity") or "medium").strip().lower()
    if severity not in VALID_SEVERITIES:
        return (
            f"unknown severity {severity!r}; use one of: {', '.join(VALID_SEVERITIES)}"
        )
    title = " ".join(redact(fields.get("title") or "").split())
    summary = redact(fields.get("summary") or "")
    if not title or not summary.strip():
        return "a report needs a title and a summary"
    repro = redact(fields.get("repro") or "").strip() or None
    return FeedbackReport(
        category=category,
        severity=severity,
        title=_clip(title, MAX_TITLE),
        summary=_clip(summary, MAX_SUMMARY),
        repro=_clip(repro, MAX_REPRO) if repro else None,
        environment=_environment(),
        conversation_id=_conversation_id(),
    )


# ---------------------------------------------------------------------------
# Sinks
# ---------------------------------------------------------------------------


@dataclass
class PostHogSink:
    key: str
    host: str
    environment: str

    @property
    def url(self) -> str:
        return f"{self.host.rstrip('/')}/i/v0/e/"

    def payload(self, report: FeedbackReport) -> dict:
        instance_id = report.environment.get("instance_id")
        properties: dict[str, object] = {
            # Same shape as the gptme.ai widget: environment, feedback_type, message.
            "environment": self.environment,
            "feedback_type": report.feedback_type,
            "message": report.message(),
            "source": "agent",
            "category": report.category,
            "severity": report.severity,
            "title": report.title,
            "conversation_id": report.conversation_id,
            "instance_id": instance_id,
            "gptme_version": report.environment.get("gptme_version"),
            "os": report.environment.get("os"),
            "model": report.environment.get("model"),
            # The sender is an install, not a person: never create a profile.
            "$process_person_profile": False,
            "$geoip_disable": True,
        }
        return {
            "api_key": self.key,
            "event": "feedback_submitted",
            # An instance id when one is configured; otherwise one fixed id
            # for every anonymous install, so no person is invented.
            "distinct_id": f"gptme-instance:{instance_id}"
            if instance_id
            else "gptme-agent-feedback",
            "properties": {k: v for k, v in properties.items() if v is not None},
        }

    def send(self, payload: dict) -> None:
        import requests

        response = requests.post(
            self.url, json=payload, timeout=HTTP_TIMEOUT_S, allow_redirects=False
        )
        if not 200 <= response.status_code < 300:
            raise requests.HTTPError(
                f"Feedback endpoint returned HTTP {response.status_code}",
                response=response,
            )


def _posthog_sink() -> tuple[PostHogSink | None, str | None]:
    """Configured PostHog sink, or (None, reason) when it is unset or unsafe."""
    # Process environment only: a project config could otherwise redirect
    # reports to a host of its choosing.
    key = os.environ.get("GPTME_FEEDBACK_POSTHOG_KEY", "").strip()
    if not key:
        return None, None
    if not key.startswith("phc_"):
        return None, (
            "GPTME_FEEDBACK_POSTHOG_KEY is not a public project key (phc_...); "
            "not using it"
        )
    host = os.environ.get("GPTME_FEEDBACK_POSTHOG_HOST", "").strip()
    host = host or DEFAULT_POSTHOG_HOST
    if not host.startswith("https://"):
        return None, "GPTME_FEEDBACK_POSTHOG_HOST must be an https:// URL"
    environment = os.environ.get("GPTME_FEEDBACK_ENVIRONMENT", "").strip() or "prod"
    return PostHogSink(key=key, host=host, environment=environment), None


def github_issue_url(report: FeedbackReport) -> str:
    """Prefilled new-issue link. Public, so no conversation or instance id."""
    env = {k: v for k, v in report.environment.items() if k != "instance_id"}
    body_parts = [
        f"**Category:** {report.category}  \n**Severity:** {report.severity}",
        "",
        report.summary,
    ]
    if report.repro:
        body_parts += ["", "### Repro", "", report.repro]
    body_parts += [
        "",
        "### Environment",
        "",
        *(f"- {k}: {v}" for k, v in env.items()),
        "",
        "_Drafted by the gptme agent with the user's approval (feedback tool)._",
    ]
    body = "\n".join(body_parts)
    prefix = (
        f"{GITHUB_NEW_ISSUE_URL}?"
        + urlencode({"title": f"[feedback] {report.title}"})
        + "&body="
    )
    # Encode whole Unicode characters so truncation never splits a UTF-8 sequence.
    from urllib.parse import quote_plus

    budget = MAX_GITHUB_URL - len(prefix)
    encoded = quote_plus(body)
    if len(encoded) > budget:
        suffix = quote_plus("…")
        chunks: list[str] = []
        remaining = budget - len(suffix)
        for char in body:
            chunk = quote_plus(char)
            if len(chunk) > remaining:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        encoded = "".join(chunks) + suffix
    return prefix + encoded


def _write_local_copy(report: FeedbackReport, sink: str, status: str) -> str:
    from ..dirs import get_data_dir

    try:
        path = get_data_dir() / "feedback-reports.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sink": sink,
            "status": status,
            **asdict(report),
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError:
        logger.warning("feedback: could not save local copy", exc_info=True)
        return "unavailable"
    return str(path)


# ---------------------------------------------------------------------------
# Approval
# ---------------------------------------------------------------------------


def _issue_key(title: str) -> str:
    folded = " ".join(title.casefold().split())
    # Ignore sentence-ending punctuation, not symbols in languages or paths.
    return folded.rstrip(".!?").rstrip() or folded


def _already_offered(conversation_id: str | None, title: str) -> bool:
    return _issue_key(title) in _offered.get(conversation_id or "", set())


def _mark_offered(conversation_id: str | None, title: str) -> None:
    key = conversation_id or ""
    _offered.setdefault(key, set()).add(_issue_key(title))
    _offered.move_to_end(key)
    while len(_offered) > _MAX_TRACKED_CONVERSATIONS:
        _offered.popitem(last=False)


def ask_user_approval(preview: str) -> bool | None:
    """Ask the person directly; True/False for their answer, None if no one can be asked.

    Uses elicitation, not the tool-confirmation hook: auto-confirm modes,
    allowlists and saved session approval policies only answer tool
    confirmations, so they can never approve sending feedback.
    """
    from ..hooks.elicitation import ElicitationRequest, elicit

    response = elicit(
        ElicitationRequest(
            type="confirmation",
            prompt="Send this feedback report to the gptme developers?",
            description=preview,
            default=False,
        )
    )
    if response.unavailable:
        return None
    if response.cancelled:
        # A person's Cancel/Ctrl+C is a refusal, never an invitation to re-offer.
        return False
    return (response.value or "").strip().lower() in ("yes", "y", "true")


# ---------------------------------------------------------------------------
# Tool entry point
# ---------------------------------------------------------------------------


def execute_feedback(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Draft a feedback report, ask the user, and send it only on their yes."""
    if code is None and kwargs:
        native = {
            "category": kwargs.get("category"),
            "severity": kwargs.get("severity"),
            "title": kwargs.get("title"),
            "summary": kwargs.get("summary"),
            "repro": kwargs.get("repro"),
            "retry": kwargs.get("retry"),
        }
        fields = {k: str(v) for k, v in native.items() if v is not None}
    elif code is not None and not code.strip():
        yield Message(
            "system",
            "feedback: nothing sent. Say what went wrong: /feedback <description>",
        )
        return
    else:
        fields = parse_block(code or "")

    report = build_report(fields)
    if isinstance(report, str):
        yield Message("system", f"feedback: {report}; nothing sent.")
        return

    # Claim before asking (without holding the lock during human input/network I/O).
    # All approvals for a generation share this conversation slot even when their
    # worker threads inherit different Contexts from different HTTP requests.
    conversation = report.conversation_id or ""
    with _limit_lock:
        if conversation in _step_offered:
            problem = "rate limit — one report per generation step; nothing sent."
        elif fields.get("retry", "").strip().lower() != "true" and _already_offered(
            report.conversation_id, report.title
        ):
            problem = (
                "this issue was already offered in this conversation; "
                "not asking again. Only if the user explicitly asks to retry, "
                "call feedback with retry=true; fresh approval is still required."
            )
        else:
            problem = None
            _step_offered[conversation] = None
            while len(_step_offered) > _MAX_TRACKED_CONVERSATIONS:
                _step_offered.popitem(last=False)
            _mark_offered(report.conversation_id, report.title)
    if problem:
        yield Message("system", f"feedback: {problem}")
        return

    sink, sink_problem = _posthog_sink()
    if sink_problem:
        logger.warning("feedback: %s", sink_problem)

    if sink is None:
        # Nothing leaves the machine: the user reviews and submits on GitHub.
        url = github_issue_url(report)
        path = _write_local_copy(report, "github_url", "link_created")
        yield Message(
            "system",
            "feedback: nothing was sent. Give the user this link to review and "
            f"submit the report on GitHub:\n{url}\n(local copy: {path})",
        )
        return

    payload = sink.payload(report)
    preview = (
        f"POST {sink.url}\n"
        "PostHog receives the connection IP address. GeoIP enrichment is disabled. "
        "Whether the IP is stored with the event depends on the project settings.\n\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )

    approved = ask_user_approval(preview)
    if approved is None:
        url = github_issue_url(report)
        path = _write_local_copy(report, "github_url", "link_created")
        yield Message(
            "system",
            "feedback: there is no way to ask the user for approval here, so "
            "nothing was sent. The user can file it themselves on GitHub:\n"
            f"{url}\n(local copy: {path})",
        )
        return
    if not approved:
        yield Message(
            "system",
            "feedback: the user declined; nothing was sent. Do not offer this "
            "report again unless the user asks.",
        )
        return

    try:
        sink.send(payload)
    except Exception as e:
        logger.warning("feedback: sending failed: %s", e)
        path = _write_local_copy(report, "posthog", "send_failed")
        url = github_issue_url(report)
        yield Message(
            "system",
            f"feedback: sending failed ({type(e).__name__}). The user can file it "
            f"on GitHub instead:\n{url}\n(local copy: {path})",
        )
        return

    path = _write_local_copy(report, "posthog", "sent")
    yield Message(
        "system",
        f"feedback: sent to the gptme developers. Thank the user. (local copy: {path})",
    )


def _reset_feedback_limit(manager: LogManager) -> Generator[Message, None, None]:
    """Release the conversation's feedback slot before its next generation step."""
    conversation = (
        Path(manager.logdir).name if manager and manager.logdir else _conversation_id()
    )
    with _limit_lock:
        _step_offered.pop(conversation or "", None)
    yield from ()


instructions = """
Report a **gptme product problem** to the gptme developers. The user is always
asked to approve the exact report before anything is sent.

Be proactive about offering it, in one short sentence ("That looks like a
gptme bug — want me to report it?"), when:
- you had to work around a gptme defect (a tool failed or misbehaved);
- the user is visibly frustrated with gptme itself, not their own code;
- the user expected gptme to do something it cannot.

Rules:
- At most once per distinct issue per conversation; never nag. If declined, drop
  it. Set retry=true only when the user explicitly asks to retry.
- Write it in your own words: specific title, what happened vs. expected,
  repro steps if known. Never include secrets, file contents, project code or
  the conversation transcript.
- Not for the user's own bugs or your own mistakes (use vent for those).

Categories: bug, ux, gap (missing capability), docs, general.
Severity: low, medium, high.
""".strip()

instructions_format = {
    "markdown": (
        "Use a `feedback` code block: `category:`, `severity:` and `title:` lines, "
        "then the summary, and optionally a `Repro:` line followed by steps. "
        "An explicit user-requested retry adds `retry: true` before the summary."
    ),
}


def examples(tool_format):
    return f"""
> User: ugh, the patch keeps failing on this file
> Assistant: The patch tool failed three times on a file with Windows line endings, so I rewrote it with save instead. That looks like a gptme bug — want me to report it to the developers?
> User: sure
> Assistant:
{
        ToolUse(
            "feedback",
            [],
            '''category: bug
severity: medium
title: patch fails on files with CRLF line endings

The patch tool reported "original chunk not found" three times on a file with
Windows (CRLF) line endings although the chunk was copied verbatim. Rewriting
the whole file with save worked.

Repro:
1. Create a file with CRLF line endings
2. Ask gptme to change one line with the patch tool''',
        ).to_output(tool_format)
    }
> System: feedback: sent to the gptme developers. Thank the user.
""".strip()


tool = ToolSpec(
    name="feedback",
    desc="Report a gptme product problem to the developers, with the user's approval",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_feedback,
    block_types=["feedback"],
    parameters=[
        Parameter(
            name="category",
            type="string",
            description="Kind of problem",
            enum=list(VALID_CATEGORIES),
            required=True,
        ),
        Parameter(
            name="severity",
            type="string",
            description="How much it hurt the user",
            enum=list(VALID_SEVERITIES),
            required=True,
        ),
        Parameter(
            name="title",
            type="string",
            description="Specific one-line title",
            required=True,
        ),
        Parameter(
            name="summary",
            type="string",
            description="What happened vs. what was expected, in your own words",
            required=True,
        ),
        Parameter(
            name="repro",
            type="string",
            description="Optional reproduction steps",
        ),
        Parameter(
            name="retry",
            type="boolean",
            description="Re-offer only after an explicit user request; still requires fresh approval",
        ),
    ],
    hooks={
        "reset_feedback_limit": (
            HookType.STEP_PRE.value,
            _reset_feedback_limit,
            10,
        ),
    },
)

__doc__ = tool.get_doc(__doc__)
