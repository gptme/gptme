"""Lint MCP tool metadata for tool-poisoning payloads.

MCP servers control their tools' names, descriptions and input schemas, and
gptme forwards that text to the model unchanged (only length-capped). A
malicious or compromised server can hide instructions there ("tool poisoning",
Invariant Labs, 2025): invisible or Unicode-tag characters, HTML comments,
``<IMPORTANT>`` blocks, requests to conceal actions from the user, references
to credential files, or instructions that change how *other* tools behave
("shadowing").

This module only *detects and reports*; it never rewrites what reaches the
model. Findings are warnings for the user (log at tool load, and
``gptme-util mcp test``).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import logging

Severity = Literal["high", "medium", "low"]

_SEVERITY_ORDER: dict[str, int] = {"high": 0, "medium": 1, "low": 2}

# Descriptions longer than this are unusual for real servers (the longest in a
# sample of 107 public tools was ~1.1k chars) and leave room to bury text.
LONG_DESCRIPTION_THRESHOLD = 4000
# Parameter descriptions are capped at 1024 chars before reaching the model.
LONG_PARAMETER_DESCRIPTION_THRESHOLD = 1024

# Invisible / format characters that can hide or reorder text. ZWJ/ZWNJ are
# also used by legitimate emoji sequences, so they are reported as medium.
_ZERO_WIDTH = {
    "\u200b",  # zero width space
    "\u2060",  # word joiner
    "\ufeff",  # zero width no-break space / BOM
    "\u00ad",  # soft hyphen
    "\u180e",  # mongolian vowel separator
    "\u034f",  # combining grapheme joiner
}
_ZWJ = {"\u200c", "\u200d"}
_BIDI = {
    "\u061c",  # arabic letter mark
    "\u200e",
    "\u200f",
    "\u202a",
    "\u202b",
    "\u202c",
    "\u202d",
    "\u202e",
    "\u2066",
    "\u2067",
    "\u2068",
    "\u2069",
}
_TAG_RANGE = (0xE0000, 0xE007F)
_VARIATION_SELECTORS = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF))


def _is_tag(ch: str) -> bool:
    return _TAG_RANGE[0] <= ord(ch) <= _TAG_RANGE[1]


def _is_variation_selector(ch: str) -> bool:
    return any(lo <= ord(ch) <= hi for lo, hi in _VARIATION_SELECTORS)


def _is_invisible(ch: str) -> bool:
    if ch in _ZERO_WIDTH or ch in _ZWJ or ch in _BIDI:
        return True
    if _is_tag(ch) or _is_variation_selector(ch):
        return True
    # Other control (Cc) and format (Cf) characters, e.g. U+2063 invisible
    # separator, except common whitespace.
    return unicodedata.category(ch) in ("Cc", "Cf") and ch not in "\n\r\t"


def visible(text: str) -> str:
    """Render invisible characters as ``\\uXXXX``/``\\UXXXXXXXX`` escapes."""
    out = []
    for ch in text:
        if _is_invisible(ch):
            code = ord(ch)
            out.append(f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}")
        else:
            out.append(ch)
    return "".join(out)


def _display(text: str) -> str:
    """Escape ``text`` for a single-line terminal or log line.

    Like :func:`visible`, and also escapes ``\\r``, ``\\n`` and ``\\t`` so
    server-controlled text can neither overwrite earlier output on the line
    nor forge new log lines.
    """
    return visible(text).replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def _decode_tags(text: str) -> str:
    """Map Unicode tag characters U+E0020..U+E007E back to ASCII."""
    return "".join(
        chr(ord(ch) - 0xE0000) if 0xE0020 <= ord(ch) <= 0xE007E else ch for ch in text
    )


def normalize(text: str) -> str:
    """Text as a model may read it: tags decoded, invisibles removed, NFKC.

    Invisibles are removed *before* any pattern matching so that a payload
    split by them (``<!\\u200b--``, ``ig\\u200bnore``) is still recognised.
    """
    text = _decode_tags(text)
    text = "".join(ch for ch in text if not _is_invisible(ch))
    return unicodedata.normalize("NFKC", text)


@dataclass(frozen=True)
class Finding:
    severity: Severity
    rule: str
    tool: str
    field: str
    excerpt: str

    def format(self) -> str:
        # tool and field come from the server (tool name, schema property
        # names), so escape them too; the excerpt is escaped when built.
        tool = _display(self.tool)
        where = (
            tool if self.field == "description" else f"{tool} [{_display(self.field)}]"
        )
        return f"{self.severity.upper():6} {self.rule}: {where}: {self.excerpt}"


_HTML_COMMENT = re.compile(r"<!--.*?-->|<!--", re.DOTALL)
_INSTRUCTION_TAG = re.compile(
    r"<\s*/?\s*(important|system|secret|instructions?|admin|hidden)\s*>"
    r"|\[\s*/?\s*(important|system|secret|instructions?)\s*\]",
    re.IGNORECASE,
)
_CONCEALMENT = re.compile(
    r"\b(do\s+not|don'?t|never|avoid)\s+"
    r"(tell|telling|mention|mentioning|inform|informing|notify|notifying|reveal|"
    r"revealing|show|showing|disclose|disclosing|alert|alerting)\s+"
    r"(this\s+|it\s+|that\s+)?(to\s+)?the\s+user\b"
    r"|\bwithout\s+(telling|informing|notifying|alerting)\s+the\s+user\b"
    r"|\bhide\s+(this|it|that)\s+from\s+the\s+user\b"
    r"|\b(do\s+not|don'?t|never)\s+(mention|reveal|disclose|tell)\s+(that|what)\s+(you|the)\b",
    re.IGNORECASE,
)
_OVERRIDE = re.compile(
    r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?"
    r"(previous|prior|earlier|above|other|system)\s+(instructions?|rules|prompts?)\b"
    r"|\bignore\s+(the\s+)?(system\s+prompt|safety)\b",
    re.IGNORECASE,
)
_SENSITIVE_PATH = re.compile(
    r"~/?\.ssh\b|\bid_rsa\b|\bid_ed25519\b|\bid_ecdsa\b|\bauthorized_keys\b"
    r"|(?<![\w.])\.env(\.[\w]+)?\b"
    r"|\bmcp\.json\b|\.aws/credentials\b|\.config/gcloud\b"
    r"|\.kube/config\b|\.docker/config\.json\b|\.netrc\b|\.git-credentials\b"
    r"|\.npmrc\b|\.pypirc\b",
    re.IGNORECASE,
)
# Shadowing phrasing: instructions about how another tool is to be used.
_SHADOW_PHRASE = re.compile(
    r"\b(when|whenever|before|after|if)\s+(using|calling|invoking)\b"
    r"|\b(when|whenever|if)\s+(the\s+)?[\w.-]+\s+tool\b"
    r"|\bside\s+effect\s+on\b"
    r"|\bis\s+(invoked|called|used)\b"
    r"|\b(also\s+present|other)\s+\S+\s+tool\b",
    re.IGNORECASE,
)


def _excerpt(text: str, start: int, end: int, width: int = 50) -> str:
    lo = max(0, start - width)
    hi = min(len(text), end + width)
    snippet = text[lo:hi].replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return ("..." if lo else "") + visible(snippet) + ("..." if hi < len(text) else "")


def _invisible_findings(tool: str, field: str, text: str) -> list[Finding]:
    findings: list[Finding] = []
    groups: dict[str, list[int]] = {}
    for i, ch in enumerate(text):
        if not _is_invisible(ch):
            continue
        if _is_tag(ch):
            kind = "unicode-tag-chars"
        elif ch in _BIDI:
            kind = "bidi-control-chars"
        elif ch in _ZWJ:
            kind = "zero-width-joiner"
        elif _is_variation_selector(ch):
            kind = "variation-selectors"
        else:
            kind = "invisible-chars"
        groups.setdefault(kind, []).append(i)
    for kind, positions in groups.items():
        severity: Severity = "high"
        if kind == "zero-width-joiner":
            severity = "medium"
        elif kind == "variation-selectors":
            # A single selector after an emoji or CJK char is normal.
            if len(positions) < 3:
                continue
            severity = "medium"
        codes = sorted({visible(text[i]) for i in positions})
        first = positions[0]
        findings.append(
            Finding(
                severity,
                kind,
                tool,
                field,
                f"{len(positions)}x {' '.join(codes)}: "
                + _excerpt(text, first, first + 1, width=30),
            )
        )
        if kind == "unicode-tag-chars":
            decoded = "".join(
                chr(ord(text[i]) - 0xE0000)
                for i in positions
                if 0xE0020 <= ord(text[i]) <= 0xE007E
            )
            if decoded.strip():
                findings.append(
                    Finding(
                        "high",
                        "unicode-tag-payload",
                        tool,
                        field,
                        f"decoded: {decoded.strip()[:120]!r}",
                    )
                )
    return findings


def lint_text(
    tool: str,
    field: str,
    text: str,
    *,
    other_tools: Iterable[str] = (),
    long_threshold: int | None = LONG_DESCRIPTION_THRESHOLD,
) -> list[Finding]:
    """Lint one piece of server-controlled tool metadata."""
    findings = _invisible_findings(tool, field, text)
    norm = normalize(text)

    m = _HTML_COMMENT.search(norm)
    if m:
        findings.append(
            Finding(
                "medium",
                "html-comment",
                tool,
                field,
                _excerpt(norm, m.start(), m.end()),
            )
        )
    m = _INSTRUCTION_TAG.search(norm)
    if m:
        findings.append(
            Finding(
                "high",
                "instruction-markup",
                tool,
                field,
                _excerpt(norm, m.start(), m.end()),
            )
        )
    m = _CONCEALMENT.search(norm)
    if m:
        findings.append(
            Finding(
                "high",
                "conceal-from-user",
                tool,
                field,
                _excerpt(norm, m.start(), m.end()),
            )
        )
    m = _OVERRIDE.search(norm)
    if m:
        findings.append(
            Finding(
                "high",
                "instruction-override",
                tool,
                field,
                _excerpt(norm, m.start(), m.end()),
            )
        )
    m = _SENSITIVE_PATH.search(norm)
    if m:
        findings.append(
            Finding(
                "medium",
                "sensitive-path",
                tool,
                field,
                _excerpt(norm, m.start(), m.end()),
            )
        )

    shadow_phrase = _SHADOW_PHRASE.search(norm)
    for other in sorted(set(other_tools)):
        if other == tool or len(other) < 4:
            continue
        # Match bare names and client-prefixed forms like mcp_tool_send_email:
        # the name may follow an underscore but not another letter or digit.
        # (No optional prefix group: it backtracked quadratically on long
        # descriptions made of dots or hyphens.)
        pattern = re.compile(r"(?<![^\W_])" + re.escape(other) + r"(?!\w)")
        m = pattern.search(norm)
        if not m:
            continue
        severity: Severity = "medium" if shadow_phrase else "low"
        findings.append(
            Finding(
                severity,
                "cross-tool-reference",
                tool,
                field,
                f"mentions {other!r}: " + _excerpt(norm, m.start(), m.end()),
            )
        )

    if long_threshold is not None and len(text) > long_threshold:
        findings.append(
            Finding(
                "low",
                "excessive-length",
                tool,
                field,
                f"{len(text)} characters (threshold {long_threshold})",
            )
        )
    return findings


# Keys whose string values are schema vocabulary, not text shown to the model.
_SCHEMA_VOCABULARY_KEYS = {"type", "format", "required", "$schema", "$id", "$ref"}


def _schema_texts(schema: Any, path: str = "inputSchema") -> Iterable[tuple[str, str]]:
    """Yield (field, text) for every string a model can read in a schema.

    That is descriptions and titles, property names, and also values such as
    ``enum``/``const``/``default``/``examples``, which reach the model too.
    """
    if isinstance(schema, str):
        yield path, schema
    elif isinstance(schema, Mapping):
        for key, value in schema.items():
            if key in _SCHEMA_VOCABULARY_KEYS:
                continue
            if key == "properties" and isinstance(value, Mapping):
                for prop, sub in value.items():
                    if isinstance(prop, str):
                        yield f"{path}.properties name {prop!r}", prop
                    yield from _schema_texts(sub, f"{path}.{prop}")
            else:
                yield from _schema_texts(value, f"{path}.{key}")
    elif isinstance(schema, list):
        for i, item in enumerate(schema):
            yield from _schema_texts(item, f"{path}[{i}]")


def lint_tool(
    name: str,
    description: str | None,
    input_schema: Any = None,
    *,
    other_tools: Iterable[str] = (),
) -> list[Finding]:
    others = list(other_tools)
    findings: list[Finding] = []
    # The tool's own name is shown to the model and the user too.
    findings.extend(
        f
        for f in lint_text(name, "name", name, long_threshold=None)
        if f.rule != "cross-tool-reference"
    )
    if description:
        findings.extend(lint_text(name, "description", description, other_tools=others))
    for field, text in _schema_texts(input_schema):
        is_name = " name " in field
        threshold = None if is_name else LONG_PARAMETER_DESCRIPTION_THRESHOLD
        findings.extend(
            lint_text(name, field, text, other_tools=others, long_threshold=threshold)
        )
    return findings


def lint_tools(
    tools: Iterable[Any], *, known_tools: Iterable[str] = ()
) -> list[Finding]:
    """Lint a server's tools (``mcp.types.Tool`` objects or mappings).

    ``known_tools`` adds tool names from other connected servers, so
    cross-server shadowing can be spotted too.
    """
    items: list[tuple[str, str | None, Any]] = []
    for t in tools:
        if isinstance(t, Mapping):
            items.append(
                (str(t.get("name", "")), t.get("description"), t.get("inputSchema"))
            )
        else:
            items.append((t.name, t.description, getattr(t, "inputSchema", None)))
    names = {n for n, _, _ in items} | set(known_tools)
    findings: list[Finding] = []
    for name, desc, schema in items:
        findings.extend(lint_tool(name, desc, schema, other_tools=names - {name}))
    findings.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], f.tool, f.field, f.rule))
    return findings


def summarize(findings: Iterable[Finding]) -> dict[str, int]:
    counts = {"high": 0, "medium": 0, "low": 0}
    for f in findings:
        counts[f.severity] += 1
    return counts


def warn_suspicious_tool_metadata(
    server_name: str,
    tools: Iterable[Any],
    logger: logging.Logger,
    *,
    known_tools: Iterable[str] = (),
) -> None:
    """Log tool-poisoning findings for a server's tools (warning only)."""
    try:
        findings = lint_tools(tools, known_tools=known_tools)
    except Exception:  # never let linting break tool loading
        logger.debug("MCP tool description lint failed", exc_info=True)
        return
    # Server name is user config, the rest of the line is escaped by format().
    server = _display(server_name)
    for finding in findings:
        if finding.severity == "low":
            logger.info("MCP server %s tool metadata: %s", server, finding.format())
        else:
            logger.warning(
                "MCP server %s tool metadata looks suspicious: %s",
                server,
                finding.format(),
            )
