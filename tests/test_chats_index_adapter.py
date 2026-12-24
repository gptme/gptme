"""Core-only adapter contracts; real SQLite integration stays in test_chats_indexed.

The optional package is deliberately absent here. These tests exercise gptme's
scope, role-policy forwarding, rendering and error handling, not backend ranking.
"""

import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from gptme.tools import chats_index
from gptme.tools.chats import read_chat, search_chats


@pytest.fixture
def backend(tmp_path, monkeypatch):
    root = tmp_path / "logs"
    source = root / "conv" / "conversation.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text("{}\n")
    fingerprint = (source.stat().st_size, source.stat().st_mtime_ns)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(root))

    class SessionIndexError(Exception):
        pass

    class IndexMissing(SessionIndexError):
        pass

    @dataclass
    class IndexSearch:
        source_fingerprints: dict

    si: Any = ModuleType("gptme_sessions.session_index")
    si.SessionIndexError = SessionIndexError
    si.IndexMissing = IndexMissing
    si.IndexSearch = IndexSearch
    si.source_fingerprint = lambda path: (path.stat().st_size, path.stat().st_mtime_ns)
    si.query_terms = lambda query: query.split() if query.isalnum() else []
    si.parse_citation = lambda citation: ("conv", int(citation.rsplit(":", 1)[1]))
    si.search_calls = []
    si.read_calls = []
    si.search_errors = []
    si.turns = [
        SimpleNamespace(
            seq=i,
            role=role,
            text=text,
            total_chars=len(text),
            offset=0,
            tool_name="shell" if role == "tool_result" else None,
            is_error=role == "tool_result",
        )
        for i, (role, text) in enumerate(
            [
                ("user", "needle " + "x" * 600),
                ("system", "hidden"),
                ("assistant", "line\n" * 12),
                ("tool_result", "failed output"),
            ]
        )
    ]

    def search_index(query, *, max_results, sources, exclude_roles):
        si.search_calls.append((sources, exclude_roles, max_results))
        if si.search_errors:
            raise si.search_errors.pop(0)
        return SimpleNamespace(
            updated_at="synthetic snapshot",
            partial=False,
            source_fingerprints={str(source): fingerprint},
            results=[
                SimpleNamespace(
                    path=str(source),
                    hit_count=1,
                    snippets=[
                        SimpleNamespace(citation="conv:0", role="user", text="needle")
                    ],
                )
            ]
            if query == "needle"
            else [],
        )

    def read_turns(
        path, *, around, window, max_chars, sources, exclude_roles=(), offset=0
    ):
        si.read_calls.append((path, sources, exclude_roles, max_chars, offset))
        if si.turns[around].role in exclude_roles:
            raise SessionIndexError("excluded role")
        turns = [
            SimpleNamespace(
                **{
                    **vars(t),
                    "text": t.text[offset : offset + max_chars],
                    "offset": offset,
                }
            )
            for t in si.turns
            if abs(t.seq - around) <= window and t.role not in exclude_roles
        ]
        return "conv", len(si.turns), turns

    si.search_index = search_index
    si.read_turns = read_turns
    si.indexed_fingerprints = lambda: {str(source): fingerprint}
    package: Any = ModuleType("gptme_sessions")
    package.session_index = si
    search: Any = ModuleType("gptme_sessions.search")
    search.strip_controls = lambda text: "".join(
        c for c in text if c in "\n\t" or c.isprintable()
    )
    monkeypatch.setitem(sys.modules, "gptme_sessions", package)
    monkeypatch.setitem(sys.modules, "gptme_sessions.session_index", si)
    monkeypatch.setitem(sys.modules, "gptme_sessions.search", search)
    return si, root, source, fingerprint


def test_search_forwards_scoped_role_policy_and_prints_followable_call(backend, capsys):
    si, root, source, fingerprint = backend
    search_chats("needle", indexed=True, max_results=2)
    output = capsys.readouterr().out
    assert "Coverage: 1 of 1 conversations searchable." in output
    assert "FTS5/BM25" in output and "Turn 0 (user): needle" in output
    assert si.search_calls == [({source: fingerprint}, ("system", "tool_result"), 2)]
    call = next(line.strip() for line in output.splitlines() if "read_chat(" in line)
    eval(call, {"read_chat": read_chat})
    assert "--- turn 0 user" in capsys.readouterr().out
    assert si.read_calls[0][1:3] == ({source: fingerprint}, ("system", "tool_result"))
    search_chats("needle", indexed=True, system=True)
    assert "incl_system=True" in capsys.readouterr().out
    assert si.search_calls[-1][1] == ()


def test_read_preview_and_character_continuation(backend, capsys):
    si, _, source, fingerprint = backend
    token = chats_index.encode_citation(source, 0, fingerprint)
    read_chat("conv", citation=token, max_results=1)
    preview = capsys.readouterr().out
    assert "preview; full=True" in preview and "…" in preview
    read_chat("conv", citation=token, max_results=1, full=True, max_chars=40)
    output = capsys.readouterr().out
    assert "showing chars 0-40" in output
    assert "max_chars=40" in output and "content_offset=40" in output
    token = chats_index.encode_citation(source, 2, fingerprint)
    read_chat("conv", citation=token, incl_system=True)
    output = capsys.readouterr().out
    assert "line\n" * 8 in output and "…" in output
    assert "[shell] (error)" in output


@pytest.mark.parametrize("error_kind", ["missing", "sqlite", "retry", "exhausted"])
def test_search_backend_errors_fall_back_or_retry(backend, capsys, error_kind):
    si, _, _, _ = backend
    errors = {
        "missing": [si.IndexMissing("missing snapshot")],
        "sqlite": [sqlite3.DatabaseError("bad database")],
        "retry": [si.SessionIndexError("source changed")],
        "exhausted": [si.SessionIndexError("source changed")] * 2,
    }
    si.search_errors = errors[error_kind]
    search_chats("needle", indexed=True)
    output = capsys.readouterr().out
    if error_kind == "retry":
        assert len(si.search_calls) == 2
        assert "FTS5/BM25" in output and "Falling back" not in output
    else:
        assert "Indexed search unavailable" in output
        assert "Falling back to native substring search" in output
        assert len(si.search_calls) == (2 if error_kind == "exhausted" else 1)


def test_native_fallback_skips_unreadable_history_and_finds_readable_match(
    backend, capsys
) -> None:
    si, root, unreadable, _ = backend
    original = unreadable.read_bytes()
    matching = root / "readable" / "conversation.jsonl"
    matching.parent.mkdir()
    matching.write_text('{"role":"user","content":"needle visible in readable chat"}\n')
    os.utime(matching, (1, 1))  # scan unreadable first
    si.search_errors = [si.IndexMissing("missing snapshot")]

    search_chats("needle", indexed=True)

    output = capsys.readouterr().out
    assert "Falling back to native substring search" in output
    assert "**needle** visible in readable chat" in output
    assert unreadable.read_bytes() == original


def test_empty_queries_and_no_hits_remain_indexed(backend, capsys):
    si, _, _, _ = backend
    search_chats("!!!", indexed=True)
    assert "no searchable words" in capsys.readouterr().out
    assert not si.search_calls
    search_chats("absent", indexed=True)
    assert "No indexed results" in capsys.readouterr().out


def test_read_rejects_bad_scope_mismatch_and_hidden_center(backend, capsys):
    _, root, source, fingerprint = backend
    for path, conv, message in [
        (
            root.parent / "outside" / "conversation.jsonl",
            "outside",
            "outside this chats scope",
        ),
        (source, "other", "belongs to conversation"),
    ]:
        read_chat(conv, citation=chats_index.encode_citation(path, 0, fingerprint))
        assert message in capsys.readouterr().out
    read_chat("conv", citation=chats_index.encode_citation(source, 1, fingerprint))
    assert "excluded role" in capsys.readouterr().out
    read_chat("conv", citation="gptme-index-v1:!!!")
    assert "not a valid indexed citation" in capsys.readouterr().out


@pytest.mark.parametrize("broken", ["signature", "fingerprint", "result", "attribute"])
def test_incompatible_backend_is_refused(backend, monkeypatch, broken):
    si, _, _, _ = backend
    if broken == "signature":
        monkeypatch.setattr(si, "search_index", lambda query: None)
    elif broken == "fingerprint":
        monkeypatch.setattr(si, "source_fingerprint", None)
    elif broken == "result":
        monkeypatch.setattr(si, "IndexSearch", object)
    else:
        monkeypatch.delattr(si, "read_turns")
    with pytest.raises(
        chats_index.IndexUnavailable, match="lacks the scoped index API"
    ):
        chats_index._backend()


def test_scope_excludes_noncanonical_test_and_deleted_sources(backend, monkeypatch):
    si, root, source, fingerprint = backend
    assert chats_index._authorized(Path("relative"), root) is None
    assert (
        chats_index._authorized(root / "missing" / "conversation.jsonl", root) is None
    )
    other = root / "test-hidden" / "conversation.jsonl"
    other.parent.mkdir()
    other.write_text("{}")
    link = root / "linked"
    link.symlink_to(source.parent, target_is_directory=True)
    assert chats_index._scope(si, root) == {source: fingerprint}

    def vanished(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(si, "source_fingerprint", vanished)
    assert chats_index._scope(si, root) == {}


def test_coverage_reports_unindexed_sources_and_unreadable_database(
    backend, monkeypatch
):
    si, root, source, fingerprint = backend
    output = chats_index._coverage(
        si,
        {
            source: (fingerprint[0] + 1, fingerprint[1]),
            root / "new" / "conversation.jsonl": (1, 1),
        },
    )
    assert output is not None
    assert "0 of 2" in output and "1 changed" in output and "1 not indexed" in output

    def unreadable():
        raise sqlite3.DatabaseError("unreadable")

    monkeypatch.setattr(si, "indexed_fingerprints", unreadable)
    assert chats_index._coverage(si, {source: fingerprint}) is None
    monkeypatch.delattr(si, "indexed_fingerprints")  # backend predating the API
    assert chats_index._coverage(si, {source: fingerprint}) is None


def test_read_paginates_past_hidden_gap_without_enabling_system(backend, capsys):
    si, _, source, fingerprint = backend
    visible = si.turns[2]
    visible.seq = 5
    si.turns = (
        [si.turns[0]]
        + [SimpleNamespace(**{**vars(si.turns[1]), "seq": i}) for i in range(1, 5)]
        + [visible]
    )
    token = chats_index.encode_citation(source, 0, fingerprint)
    read_chat("conv", citation=token, max_results=1, full=True, max_chars=1000)
    output = capsys.readouterr().out
    more = output.split("More turns: ")[1].strip()
    assert "incl_system=False" in more and "hidden" not in output
    eval(more, {"read_chat": read_chat})
    output = capsys.readouterr().out
    assert "--- turn 5 assistant" in output and "hidden" not in output
    assert "More turns" not in output


def test_read_fills_page_across_long_hidden_run_in_few_reads(backend, capsys):
    si, _, source, fingerprint = backend
    base = si.turns[0]
    roles = ["user"] + ["system"] * 600 + ["assistant"] * 6
    si.turns = [
        SimpleNamespace(**{**vars(base), "seq": i, "role": r, "text": f"t{i}"})
        for i, r in enumerate(roles)
    ]
    token = chats_index.encode_citation(source, 0, fingerprint)
    read_chat("conv", citation=token, max_results=2)
    output = capsys.readouterr().out
    assert "--- turn 0 user" in output and "--- turn 601 assistant" in output
    assert "--- turn 602" not in output and " system" not in output
    assert "More turns" in output
    # One filtered read, three probe windows over 600 hidden turns, one filtered read.
    assert len(si.read_calls) <= 6


def test_partial_search_reports_relaxed_match(backend, monkeypatch, capsys):
    si, _, _, _ = backend
    original = si.search_index

    def partial(query, *, max_results, sources, exclude_roles):
        result = original(
            query, max_results=max_results, sources=sources, exclude_roles=exclude_roles
        )
        result.partial = True
        return result

    monkeypatch.setattr(si, "search_index", partial)
    search_chats("needle", indexed=True)
    assert "showing turns matching any word" in capsys.readouterr().out


def test_authorization_rejects_wrong_filename_and_citation_prefix(backend):
    _, root, source, _ = backend
    branch = source.with_name("branch.jsonl")
    branch.write_text("{}")
    assert chats_index._authorized(branch, root) is None
    with pytest.raises(ValueError, match="citation must start"):
        chats_index.decode_citation("not-an-index-citation")


def test_zero_snippet_limit_keeps_summary_without_turn_text(backend, capsys):
    search_chats("needle", indexed=True, max_matches=0)
    output = capsys.readouterr().out
    assert "1. conv (1 matching turns):" in output
    assert "Turn 0 (user): needle" not in output
    assert "citation=" not in output
