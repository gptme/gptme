"""Lexical recall over a :class:`~gptme.memory.store.MemoryStore`.

The optional gptme-rag TF-IDF backend is preferred when installed. A small
stdlib token-overlap scorer keeps ``gptme-util memory recall`` useful in a
minimal gptme installation and makes the fallback explicit in every result.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .schema import MemoryEntry
    from .store import MemoryStore

RecallBackend = Literal["auto", "tfidf", "overlap"]
DEFAULT_BODY_CHARS = 1200
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "them",
        "this",
        "to",
        "use",
        "when",
        "with",
        "you",
        "your",
    }
)


class RecallBackendUnavailable(ImportError):
    """Raised when a caller forces a recall backend that is not installed."""


@dataclass(frozen=True)
class RecallHit:
    """One ranked memory entry."""

    entry: MemoryEntry
    score: float
    matched_terms: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            **self.entry.to_dict(),
            "score": self.score,
            "matched_terms": self.matched_terms,
            "body": self.entry.body,
        }


@dataclass(frozen=True)
class RecallResult:
    """Ranked hits plus the backend that actually produced them."""

    backend: Literal["tfidf", "overlap"]
    hits: list[RecallHit]

    def to_dict(self) -> dict[str, object]:
        return {"backend": self.backend, "hits": [hit.to_dict() for hit in self.hits]}


class _WordChars(dict[int, int]):
    """``str.translate`` table: every character that is not part of a word → space.

    Filled as characters turn up, so each one is classified once per process and
    not once per occurrence: a recall reads the full text of every memory.
    """

    def __missing__(self, char: int) -> int:
        in_word = unicodedata.category(chr(char))[0] in "LNM"
        self[char] = char if in_word else ord(" ")
        return self[char]


_WORD_CHARS = _WordChars()


def _words(text: str) -> list[str]:
    """Runs of letters, digits and combining marks (``re`` splits Hindi at the marks)."""
    return text.translate(_WORD_CHARS).split()


# Scripts written without spaces (Chinese, Japanese) or with particles joined to
# the word (Korean). Runs of one script, so a word is not glued to its particle.
_CJK_RUN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3005\U00020000-\U0003ffff]+"  # Han
    r"|[\u30a1-\u30ff]+"  # Katakana
    r"|[\u3041-\u309f]+"  # Hiragana
    r"|[\uac00-\ud7a3]+"  # Hangul
)


def _pairs(run: str) -> list[str]:
    """Neighboring characters, the usual stand-in for words in these scripts."""
    return [run[i : i + 2] for i in range(len(run) - 1)] or [run]


def _query_tokens(query: str) -> dict[str, str]:
    """Like ``_tokens``, but leaves out what is weak evidence if there is better:
    single characters and Hiragana, which is mostly grammar."""
    tokens = _tokens(query)
    strong = {
        token: word
        for token, word in tokens.items()
        if not _CJK_RUN.fullmatch(token)
        or (len(token) > 1 and not "\u3041" <= token[0] <= "\u309f")
    }
    return strong or tokens


def _matched_terms(
    query: str, query_tokens: dict[str, str], common: set[str]
) -> list[str]:
    """The words found, with overlapping pairs joined: 東京, 京都 → 東京都.

    One long word then counts as one word in common, not as several.
    """
    terms = {query_tokens[t] for t in common if not _CJK_RUN.fullmatch(t)}
    for run in _CJK_RUN.findall(unicodedata.normalize("NFC", query.lower())):
        term = ""
        for pair in _pairs(run):
            if pair in common:
                term = term + pair[1:] if term else pair
            elif term:
                terms.add(term)
                term = ""
        if term:
            terms.add(term)
    return sorted(terms)


def _tokens(text: str) -> dict[str, str]:
    """Words worth matching, in any script: comparison form → word as written.

    A plural ``s`` is ignored, so "answer" finds "answers" and the reverse.
    """
    text = unicodedata.normalize("NFC", text.lower())
    runs = [] if text.isascii() else _CJK_RUN.findall(text)
    tokens = {pair: pair for run in runs for pair in _pairs(run)}
    if runs:
        text = _CJK_RUN.sub(" ", text)
    for word in dict.fromkeys(_words(text)):
        if len(word) < 3 or word in STOPWORDS:
            continue
        plural = len(word) > 3 and word.endswith("s") and not word.endswith("ss")
        tokens.setdefault(word[:-1] if plural else word, word)
    return tokens


def _entry_text(entry: MemoryEntry) -> str:
    return "\n".join(
        part
        for part in (
            entry.name.replace("-", " ").replace("_", " "),
            entry.title or "",
            entry.description,
            " ".join(entry.keywords),
            entry.body,
        )
        if part
    )


def _recall_overlap(
    entries: list[MemoryEntry], query: str, limit: int, *, single_term: bool = False
) -> list[RecallHit]:
    query_tokens = _query_tokens(query)

    hits: list[RecallHit] = []
    for entry in entries:
        text = _entry_text(entry)
        common = query_tokens.keys() & _tokens(text).keys()
        # One character on its own can be part of a longer word: 猫 in 黒猫.
        common |= {
            t
            for t in query_tokens
            if len(t) == 1 and t in unicodedata.normalize("NFC", text)
        }
        if not common:
            continue
        matched = _matched_terms(query, query_tokens, common)
        score = round(len(common) / len(query_tokens), 4)
        hits.append(RecallHit(entry=entry, score=score, matched_terms=matched[:5]))
    # One shared word is weak evidence: good enough for a direct question that
    # finds nothing better, too noisy to inject into every prompt.
    strong = [hit for hit in hits if len(hit.matched_terms) >= 2]
    if strong or not single_term:
        hits = strong
    return sorted(hits, key=lambda hit: (-hit.score, hit.entry.name))[:limit]


def _install_hint() -> str:
    return "install gptme-rag[lexical] or use --backend overlap"


def _recall_tfidf(
    entries: list[MemoryEntry], query: str, limit: int
) -> list[RecallHit]:
    try:
        from gptme_rag.indexing.document import Document
        from gptme_rag.lexical import TfidfIndex
    except ImportError as exc:
        raise RecallBackendUnavailable(
            f"gptme-rag lexical retrieval is unavailable; {_install_hint()}"
        ) from exc

    documents = [
        Document(
            content=_entry_text(entry),
            metadata={"memory_entry": entry},
            source_path=entry.path,
            doc_id=entry.name,
        )
        for entry in entries
    ]
    try:
        index = TfidfIndex(relevance_floor=0.05)
        index.index(documents)
        ranked = index.search(query, n_results=limit)
    except ImportError as exc:
        raise RecallBackendUnavailable(
            f"gptme-rag lexical retrieval is unavailable; {_install_hint()}"
        ) from exc

    return [
        RecallHit(
            entry=hit.document.metadata["memory_entry"],
            score=float(hit.score),
            matched_terms=[],
        )
        for hit in ranked
    ]


def recall(
    store: MemoryStore,
    query: str,
    *,
    limit: int = 3,
    backend: RecallBackend = "auto",
    single_term: bool = False,
) -> RecallResult:
    """Recall living entries across every layered root.

    ``auto`` prefers gptme-rag's TF-IDF backend and falls back to the built-in
    overlap scorer only when the optional backend is unavailable. A forced
    ``tfidf`` request fails instead of silently changing semantics.

    The overlap scorer wants two words in common. With ``single_term`` it settles
    for one when no entry has two, for a query a person or agent asked directly.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    query = query.strip()
    entries = store.entries(status="living")

    # TF-IDF splits at spaces, so it finds only whole phrases in these scripts.
    if backend == "tfidf" or (backend == "auto" and not _CJK_RUN.search(query)):
        try:
            return RecallResult(
                backend="tfidf", hits=_recall_tfidf(entries, query, limit)
            )
        except RecallBackendUnavailable:
            if backend == "tfidf":
                raise

    return RecallResult(
        backend="overlap",
        hits=_recall_overlap(entries, query, limit, single_term=single_term),
    )


def _shorten(text: str, limit: int) -> str:
    """``text`` on one line, at most ``limit`` characters."""
    text = re.sub(r"\s+", " ", text.strip())
    if len(text) <= limit:
        return text
    return text[:limit] if limit <= 3 else text[: limit - 3].rstrip() + "..."


def render_recall(result: RecallResult, *, body_chars: int = DEFAULT_BODY_CHARS) -> str:
    """Render bounded context suitable for injection into another harness."""
    if body_chars <= 0:
        raise ValueError("body_chars must be positive")
    if not result.hits:
        return ""
    lines = [
        "<memory_relevant_entries>",
        f"## Relevant Memory (backend={result.backend})",
    ]
    for hit in result.hits:
        entry = hit.entry
        description = _shorten(entry.description, body_chars)
        # Named here unless the summary below is or contains the description.
        shown = (
            ""
            if not entry.body.strip()
            or entry.description_in(_shorten(entry.body, body_chars))
            else description
        )
        lines.append(
            f"- [{entry.type}] {entry.name}{': ' if shown else ''}{shown} "
            f"(score {hit.score:.3f}, scope {entry.scope or 'unknown'})"
        )
        if hit.matched_terms:
            lines.append(f"  Match: {', '.join(hit.matched_terms)}")
        # Description and body share the budget.
        left = body_chars - len(shown)
        if summary := _shorten(entry.body, left) if entry.body.strip() else description:
            lines.append(f"  {summary}")
    lines.append("</memory_relevant_entries>")
    return "\n".join(lines)
