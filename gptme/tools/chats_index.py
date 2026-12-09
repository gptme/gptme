"""Optional indexed search/read for the chats tool, backed by gptme-sessions.

``search_chats(..., indexed=True)`` ranks normalized transcript turns with the
gptme-sessions FTS5/BM25 index; ``read_chat(id, citation=...)`` reads them back.
Normalized turn numbers are not original-log message positions (one assistant
message can become several turns), so indexed hits carry their own versioned
citation token and are never converted to ``start_message``.

Scope is native gptme conversations in the configured logs root, excluding
test/eval conversations, as for native search. The index is a snapshot: it is
refreshed by ``gptme-sessions index``, never by this module.
"""

import base64
import binascii
import inspect
import json
import sqlite3
from dataclasses import fields
from pathlib import Path
from types import ModuleType

CITATION_PREFIX = "gptme-index-v1:"
# Allow JSON escaping/base64 expansion of long filesystem paths while bounding
# the amount of untrusted data decoded from a citation.
_MAX_TOKEN_CHARS = 65536
_SEARCH_ATTEMPTS = 2
_PREVIEW_CHARS = 500
_PREVIEW_LINES = 8
_REFRESH_HINT = "run `gptme-sessions index` to refresh it"


class IndexUnavailable(Exception):
    """The optional backend, or the scoped API this adapter needs, is absent."""


def _backend() -> ModuleType:
    """Import gptme-sessions lazily and admit it by capability, not version."""
    try:
        from gptme_sessions import (
            session_index,
        )
    except ImportError as exc:
        raise IndexUnavailable(
            "gptme-sessions (from gptme-contrib) is not installed"
        ) from exc
    needed = {"sources", "exclude_roles"}
    try:
        admitted = (
            needed <= inspect.signature(session_index.search_index).parameters.keys()
            and needed <= inspect.signature(session_index.read_turns).parameters.keys()
            and callable(getattr(session_index, "source_fingerprint", None))
            and "source_fingerprints"
            in {f.name for f in fields(session_index.IndexSearch)}
        )
    except (AttributeError, TypeError, ValueError):
        admitted = False
    if not admitted:
        raise IndexUnavailable(
            "installed gptme-sessions lacks the scoped index API "
            "(gptme/gptme-contrib#3021); upgrade it"
        )
    return session_index


def _safe(text: str) -> str:
    """Strip terminal control characters from indexed text before printing."""
    try:
        from gptme_sessions.search import (
            strip_controls,
        )
    except ImportError:  # pragma: no cover - admitted backends ship it
        return "".join(ch for ch in text if ch in "\n\t" or ch.isprintable())
    return strip_controls(text)


def _logs_root() -> Path:
    from ..dirs import get_logs_dir  # fmt: skip

    return get_logs_dir(create=False).resolve()


def _authorized(path: Path, root: Path) -> Path | None:
    """The exact canonical ``<root>/<conversation>/conversation.jsonl``, else None.

    Symlinked conversations, branch logs, other file names and test/eval
    conversations are out of scope. Only metadata is inspected.
    """
    from ..logmanager.conversations import is_test_conversation_id  # fmt: skip

    if not path.is_absolute():
        return None
    try:
        canonical = path.resolve(strict=True)
    except (OSError, RuntimeError, UnicodeError):
        return None
    if canonical != path or canonical.name != "conversation.jsonl":
        return None
    if canonical.parent.parent != root or not canonical.is_file():
        return None
    if is_test_conversation_id(canonical.parent.name):
        return None
    return canonical


def _scope(si: ModuleType, root: Path) -> dict[Path, tuple[int, int]]:
    """Live fingerprints of every in-scope conversation (metadata only)."""
    scope: dict[Path, tuple[int, int]] = {}
    for candidate in root.glob("*/conversation.jsonl"):
        path = _authorized(candidate, root)
        if path is None:
            continue
        try:
            scope[path] = si.source_fingerprint(path)
        except OSError:
            continue  # deleted after the directory scan
    return scope


def _coverage(si: ModuleType, scope: dict[Path, tuple[int, int]]) -> str | None:
    """How much of the scope the index snapshot covers; None when unknown."""
    indexed_fingerprints = getattr(si, "indexed_fingerprints", None)
    if indexed_fingerprints is None:  # backend predates the public coverage API
        return None
    try:
        indexed = indexed_fingerprints()
    except (si.SessionIndexError, sqlite3.Error):
        return None
    current = stale = 0
    for path, fingerprint in scope.items():
        stored = indexed.get(str(path))
        if stored is None:
            continue
        if stored == fingerprint:
            current += 1
        else:
            stale += 1
    missing = len(scope) - current - stale
    line = f"Coverage: {current} of {len(scope)} conversations searchable"
    if stale or missing:
        line += (
            f"; {stale} changed since the last index build and {missing} not "
            f"indexed are excluded ({_REFRESH_HINT}, or search with indexed=False)"
        )
    return line + "."


def encode_citation(source: Path, seq: int, fingerprint: tuple[int, int]) -> str:
    payload = json.dumps(
        {
            "source_fingerprint": list(fingerprint),
            "source_path": str(source),
            "seq": seq,
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    encoded = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    return CITATION_PREFIX + encoded


def _nonneg_int(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def decode_citation(token: str) -> tuple[Path, int, tuple[int, int]]:
    """Validate an untrusted citation token's shape. Not an authorization check."""
    if not isinstance(token, str) or not token.startswith(CITATION_PREFIX):
        raise ValueError(f"citation must start with {CITATION_PREFIX!r}")
    if len(token) > _MAX_TOKEN_CHARS:
        raise ValueError("citation is too long")
    raw = token[len(CITATION_PREFIX) :]
    try:
        payload = base64.b64decode(
            raw + "=" * (-len(raw) % 4), altchars=b"-_", validate=True
        )
        data = json.loads(payload)
    except (binascii.Error, ValueError, RecursionError) as exc:
        raise ValueError("citation is not a valid indexed citation") from exc
    if not isinstance(data, dict) or set(data) != {
        "source_fingerprint",
        "source_path",
        "seq",
    }:
        raise ValueError("citation has unexpected fields")
    source, seq, fingerprint = (
        data["source_path"],
        data["seq"],
        data["source_fingerprint"],
    )
    if (
        not isinstance(source, str)
        or "\x00" in source
        or not Path(source).is_absolute()
    ):
        raise ValueError("citation source must be an absolute path")
    if not _nonneg_int(seq) or seq >= 2**31:
        raise ValueError("citation turn must be a non-negative integer")
    if (
        not isinstance(fingerprint, list)
        or len(fingerprint) != 2
        or not all(_nonneg_int(v) for v in fingerprint)
    ):
        raise ValueError("citation fingerprint is invalid")
    return Path(source), seq, (fingerprint[0], fingerprint[1])


def _call(conversation_id: str, token: str, **kwargs: object) -> str:
    args = "".join(f", {k}={v!r}" for k, v in kwargs.items())
    return f"read_chat({conversation_id!r}, citation={token!r}{args})"


def search(query: str, max_results: int, system: bool, max_matches: int) -> bool:
    """Print indexed results; False means the caller should fall back natively."""
    try:
        si = _backend()
    except IndexUnavailable as exc:
        print(f"Indexed search unavailable: {exc}.")
        return False
    if not si.query_terms(query):
        print(f"Indexed search: '{query}' has no searchable words; nothing matched.")
        return True
    # A conversation appended to mid-search aborts the backend's snapshot;
    # re-stat the scope once rather than abandoning indexed mode for it.
    for attempt in range(_SEARCH_ATTEMPTS):
        try:
            scope = _scope(si, _logs_root())
            found = si.search_index(
                query,
                max_results=max_results,
                sources=scope,
                exclude_roles=() if system else ("system", "tool_result"),
            )
            coverage = _coverage(si, scope)
            break
        except si.IndexMissing as exc:
            print(f"Indexed search unavailable: {_safe(str(exc))}.")
            return False
        except (si.SessionIndexError, sqlite3.Error) as exc:
            if attempt + 1 < _SEARCH_ATTEMPTS and isinstance(exc, si.SessionIndexError):
                continue
            print(f"Indexed search unavailable: {_safe(str(exc))}.")
            return False
    built = found.updated_at or "unknown"
    print(
        f"Indexed search for '{query}' (FTS5/BM25 ranking over normalized turns; "
        f"index built {built}, newer history is not searchable until rebuilt):"
    )
    if coverage:
        print(coverage)
    if found.partial:
        print("No turn matched every word; showing turns matching any word.")
    if not found.results:
        print(f"No indexed results for query: '{query}'")
        return True
    print("Turn numbers are index positions, not read_chat start_message values.")
    for i, result in enumerate(found.results, 1):
        source = Path(result.path)
        conversation_id = source.parent.name
        fingerprint = found.source_fingerprints[result.path]
        print(f"\n{i}. {_safe(conversation_id)} ({result.hit_count} matching turns):")
        for snippet in result.snippets[:max_matches]:
            _, seq = si.parse_citation(snippet.citation)
            if seq is None:  # pragma: no cover - scoped citations carry a seq
                continue
            token = encode_citation(source, seq, fingerprint)
            extra = {"incl_system": True} if system else {}
            print(_safe(f"  Turn {seq} ({snippet.role}): {snippet.text}"))
            print(f"     {_call(conversation_id, token, full=True, **extra)}")
    return True


_PROBE_WINDOW = 256


def _next_visible(
    si: ModuleType,
    source: Path,
    fingerprint: tuple[int, int],
    start: int,
    total: int,
    exclude: tuple[str, ...],
) -> int | None:
    """Seq of the first turn at or after ``start`` whose role is not excluded.

    Probes unfiltered, one-character windows because the backend refuses an
    excluded center; excluded turns are never printed or cited.
    """
    while start < total:
        _, _, later = si.read_turns(
            str(source),
            around=start,
            window=_PROBE_WINDOW,
            max_chars=1,
            sources={source: fingerprint},
        )
        found = next(
            (t.seq for t in later if t.seq >= start and t.role not in exclude), None
        )
        if found is not None:
            return found
        start += _PROBE_WINDOW + 1
    return None


def read(
    conversation_id: str,
    citation: str,
    *,
    max_results: int,
    incl_system: bool,
    full: bool,
    content_offset: int,
    max_chars: int,
) -> None:
    """Print normalized turns starting at an indexed citation."""
    try:
        source, seq, fingerprint = decode_citation(citation)
    except ValueError as exc:
        print(f"Error: {exc}.")
        return
    try:
        si = _backend()
    except IndexUnavailable as exc:
        print(
            f"Error: cannot read an indexed citation: {exc}. Indexed citations "
            "are not start_message values; search with indexed=False instead."
        )
        return
    root = _logs_root()
    if _authorized(source, root) != source:
        print("Error: citation is outside this chats scope; search again.")
        return
    if source.parent.name != conversation_id:
        print(
            f"Error: citation belongs to conversation {source.parent.name!r}, "
            f"not {conversation_id!r}."
        )
        return
    exclude = () if incl_system else ("system", "tool_result")
    window = 2 * max_results
    try:
        # Fill the page: each filtered read yields only the visible turns of its
        # window, so a run of hidden turns can leave it short. Keep reading from
        # the next visible turn until there is one more than the page holds (its
        # seq is the "More turns" cursor) or the conversation ends.
        cursor, visible, total = seq, [], 0
        while True:
            _, total, turns = si.read_turns(
                str(source),
                around=cursor,
                window=window,
                max_chars=max_chars if full else _PREVIEW_CHARS,
                offset=content_offset if cursor == seq else 0,
                sources={source: fingerprint},
                exclude_roles=exclude,
            )
            visible += [t for t in turns if t.seq >= cursor]
            cursor += window + 1
            if len(visible) > max_results or cursor >= total:
                break
            found = _next_visible(si, source, fingerprint, cursor, total, exclude)
            if found is None:
                break
            cursor = found
        shown, rest = visible[:max_results], visible[max_results:]
        next_seq = rest[0].seq if rest else None
    except (si.SessionIndexError, sqlite3.Error) as exc:
        print(f"Error: cannot read indexed citation: {_safe(str(exc))}")
        return
    mode = "stored normalized text" if full else "preview; full=True for stored text"
    print(
        f"{_safe(conversation_id)}: normalized turns from index ({total} total, {mode})"
    )
    for turn in shown:
        tool = f" [{turn.tool_name}]" if turn.tool_name else ""
        error = " (error)" if turn.is_error else ""
        print(_safe(f"\n--- turn {turn.seq} {turn.role}{tool}{error}"))
        text = turn.text
        if not full:
            lines = text.splitlines()
            text = "\n".join(lines[:_PREVIEW_LINES])
            if len(lines) > _PREVIEW_LINES or turn.total_chars > len(turn.text):
                text += "\n…"
        print(_safe(text))
        end = turn.offset + len(turn.text)
        if full and end < turn.total_chars:
            token = encode_citation(source, turn.seq, fingerprint)
            hint = _call(
                conversation_id,
                token,
                full=True,
                max_results=1,
                incl_system=incl_system,
                max_chars=max_chars,
                content_offset=end,
            )
            print(
                f"(showing chars {turn.offset}-{end} of {turn.total_chars}; continue: {hint})"
            )
    if next_seq is not None:
        token = encode_citation(source, next_seq, fingerprint)
        more = _call(
            conversation_id,
            token,
            full=full,
            max_results=max_results,
            incl_system=incl_system,
            max_chars=max_chars,
        )
        print(f"\nMore turns: {more}")
