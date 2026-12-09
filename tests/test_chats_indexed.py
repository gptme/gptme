"""Indexed chats search/read through the optional gptme-sessions index.

Integration tests use synthetic transcripts and the real SQLite backend; they
skip when gptme-sessions (with the scoped API) is not installed. Fallback and
argument tests run on a core-only install.
"""

import json
import re
import sys
from pathlib import Path

import pytest

from gptme.tools import chats_index
from gptme.tools.chats import read_chat, search_chats

ROWS = [
    {"role": "system", "content": "setup orchard_system_only"},
    {"role": "user", "content": "Synthetic orchard contract"},
    {
        "role": "assistant",
        "content": "Before command\n```shell\necho orchard_marker\n```\nAfter command",
    },
    {
        "role": "system",
        "content": "orchard_marker result orchard_tool_only",
        "call_id": "synthetic",
    },
    {"role": "assistant", "content": "Final orchard response " + "x" * 300},
]


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({**row, "timestamp": f"2026-12-09T12:00:{i:02d}+00:00"}) + "\n"
            for i, row in enumerate(rows)
        )
    )
    return path


def _calls(output: str) -> list[str]:
    return re.findall(r"citation='(gptme-index-v1:[^']+)'", output)


@pytest.fixture
def si():
    pytest.importorskip("gptme_sessions.session_index")
    try:
        return chats_index._backend()
    except chats_index.IndexUnavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture
def corpus(tmp_path, monkeypatch, si):
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    db = tmp_path / "index" / "index.db"
    monkeypatch.setenv("GPTME_SESSIONS_INDEX", str(db))
    main = _write(logs / "same-id" / "conversation.jsonl", ROWS)
    # Same conversation id under another root, a test conversation, and
    # short out-of-scope hits that outrank the in-scope one without scoping.
    other = _write(tmp_path / "other" / "same-id" / "conversation.jsonl", ROWS)
    testconv = _write(logs / "test-x" / "conversation.jsonl", ROWS)
    outside = [
        _write(
            tmp_path / "other" / f"short-{i}" / "conversation.jsonl",
            [{"role": "user", "content": "rankmarker"}],
        )
        for i in range(6)
    ]
    ranked = _write(
        logs / "ranked" / "conversation.jsonl",
        [{"role": "user", "content": "rankmarker " + "filler " * 200}],
    )
    linked = logs / "linked"
    linked.symlink_to(other.parent, target_is_directory=True)
    paths = [main, other, testconv, ranked, *outside, linked / "conversation.jsonl"]
    si.build_index(db, rebuild=True, paths=paths)
    return logs.resolve(), main.resolve(), other.resolve()


def test_search_read_round_trip_uses_index_coordinates(corpus, capsys):
    logs, main, _ = corpus
    search_chats("orchard_marker", indexed=True)
    out = capsys.readouterr().out
    assert "FTS5/BM25" in out
    assert "Coverage: 2 of 2 conversations searchable." in out
    assert out.count("same-id") >= 1 and "test-x" not in out
    tokens = _calls(out)
    assert tokens
    source, seq, _ = chats_index.decode_citation(tokens[0])
    assert source == main
    read_chat("same-id", citation=tokens[0], full=True, max_results=1)
    read = capsys.readouterr().out
    assert f"--- turn {seq} " in read
    assert "orchard_marker" in read
    # Index turn numbers are not original message positions.
    assert "start_message" not in read


def test_scope_applies_before_ranking_limit(corpus, capsys):
    search_chats("rankmarker", indexed=True, max_results=1)
    out = capsys.readouterr().out
    assert "1. ranked" in out
    assert "short-" not in out


@pytest.mark.parametrize("marker", ["orchard_system_only", "orchard_tool_only"])
def test_system_turns_hidden_unless_requested(corpus, capsys, marker):
    search_chats(marker, indexed=True)
    assert "No indexed results" in capsys.readouterr().out
    search_chats(marker, indexed=True, system=True)
    token = _calls(capsys.readouterr().out)[0]
    read_chat("same-id", citation=token, full=True)
    out = capsys.readouterr().out
    assert "excluded role" in out and marker not in out
    read_chat("same-id", citation=token, full=True, incl_system=True)
    out = capsys.readouterr().out
    assert "--- turn" in out and marker in out


def _run_printed_call(output: str, index: int = 0) -> None:
    """Execute a read_chat(...) call exactly as search/read printed it."""
    calls = re.findall(r"read_chat\(.*\)", output)
    eval(calls[index], {"read_chat": read_chat})


def test_printed_calls_work_for_system_hits(corpus, capsys):
    search_chats("orchard_system_only", indexed=True, system=True)
    out = capsys.readouterr().out
    assert "incl_system=True" in out
    _run_printed_call(out)
    read = capsys.readouterr().out
    assert "Error" not in read
    assert "orchard_system_only" in read


def test_more_turns_hint_is_followable(corpus, capsys):
    search_chats("Synthetic orchard contract", indexed=True)
    token = _calls(capsys.readouterr().out)[0]
    read_chat("same-id", citation=token, max_results=1, incl_system=True)
    out = capsys.readouterr().out
    assert "More turns:" in out
    assert "incl_system=True" in out and "max_results=1" in out
    _run_printed_call(out.split("More turns:")[1])
    assert "Error" not in capsys.readouterr().out


def test_control_characters_stripped_from_read(tmp_path, monkeypatch, si, capsys):
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    db = tmp_path / "index" / "index.db"
    monkeypatch.setenv("GPTME_SESSIONS_INDEX", str(db))
    path = _write(
        logs / "conv" / "conversation.jsonl",
        [
            {"role": "user", "content": "controlmarker"},
            {
                "role": "assistant",
                "content": "@evil\x1b[31mtool(abc): {}\ncontrolmarker",
            },
        ],
    )
    si.build_index(db, rebuild=True, paths=[path])
    search_chats("controlmarker", indexed=True, max_results=5)
    out = capsys.readouterr().out
    assert "\x1b" not in out
    tokens = _calls(out)
    assert tokens
    for token in tokens:
        read_chat("conv", citation=token, full=True, max_results=3)
        read = capsys.readouterr().out
        assert "--- turn" in read and "controlmarker" in read
        assert "Error" not in read and "\x1b" not in read


def test_surrogate_citation_rejected(tmp_path, monkeypatch, si, capsys):
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    token = chats_index.encode_citation(
        logs / "\ud800" / "conversation.jsonl", 0, (1, 1)
    )
    read_chat("\ud800", citation=token)
    assert "outside this chats scope" in capsys.readouterr().out


def test_partial_and_operator_queries(corpus, capsys):
    search_chats("orchard NEVER_PRESENT", indexed=True)
    out = capsys.readouterr().out
    assert "showing turns matching any word" in out
    search_chats("!!! ()", indexed=True)
    out = capsys.readouterr().out
    assert "no searchable words" in out
    search_chats('NEAR(orchard) "orchard contract"', indexed=True)
    out = capsys.readouterr().out
    assert "FTS5/BM25" in out
    assert "unavailable" not in out and "Falling back" not in out
    assert _calls(out)


@pytest.mark.parametrize("tool_results", [False, True])
@pytest.mark.parametrize("visible_end", [False, True])
def test_pagination_across_hidden_system_turns(
    tmp_path, monkeypatch, si, capsys, tool_results, visible_end
):
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    db = tmp_path / "index.db"
    monkeypatch.setenv("GPTME_SESSIONS_INDEX", str(db))
    path = _write(
        logs / "gap" / "conversation.jsonl",
        [
            {"role": "user", "content": "startmarker"},
            *[
                {
                    "role": "system",
                    "content": f"hidden {i}",
                    **({"call_id": "synthetic"} if tool_results else {}),
                }
                for i in range(8)
            ],
            *([{"role": "assistant", "content": "endmarker"}] if visible_end else []),
        ],
    )
    si.build_index(db, rebuild=True, paths=[path])
    search_chats("startmarker", indexed=True)
    token = _calls(capsys.readouterr().out)[0]
    read_chat("gap", citation=token, max_results=1, full=True)
    out = capsys.readouterr().out
    assert "hidden" not in out
    if not visible_end:
        assert "More turns" not in out
        return
    assert "More turns:" in out
    assert "incl_system=False" in out
    # Follow the printed calls through a gap longer than several read windows.
    for _ in range(12):
        _run_printed_call(out.split("More turns", 1)[1])
        out = capsys.readouterr().out
        assert "Error" not in out
        assert "hidden" not in out
        assert "incl_system=True" not in out
        if "endmarker" in out:
            break
        assert "More turns" in out
    else:
        pytest.fail("pagination never reached the final visible turn")
    assert "More turns" not in out


def test_stale_source_excluded_and_old_citation_refused(corpus, capsys):
    _, main, _ = corpus
    search_chats("orchard_marker", indexed=True)
    token = _calls(capsys.readouterr().out)[0]
    with main.open("a") as f:
        f.write(json.dumps({"role": "user", "content": "fresh line"}) + "\n")
    search_chats("orchard_marker", indexed=True)
    out = capsys.readouterr().out
    assert "1 changed since the last index build" in out
    assert "No indexed results" in out
    read_chat("same-id", citation=token, full=True)
    assert "stale" in capsys.readouterr().out


def test_continuation_by_content_offset(corpus, capsys):
    search_chats("Final orchard response", indexed=True)
    token = _calls(capsys.readouterr().out)[0]
    read_chat("same-id", citation=token, full=True, max_results=1, max_chars=40)
    out = capsys.readouterr().out
    assert "showing chars 0-40" in out
    hint = re.search(r"content_offset=(\d+)\)", out)
    assert hint and hint.group(1) == "40"
    read_chat(
        "same-id",
        citation=token,
        full=True,
        max_results=1,
        max_chars=40,
        content_offset=40,
    )
    assert "showing chars 40-80" in capsys.readouterr().out


def test_crafted_and_mismatched_citations_refused(corpus, capsys):
    logs, main, other = corpus
    search_chats("orchard_marker", indexed=True)
    token = _calls(capsys.readouterr().out)[0]
    _, seq, fingerprint = chats_index.decode_citation(token)
    read_chat("ranked", citation=token)
    assert "belongs to conversation 'same-id'" in capsys.readouterr().out
    forged = chats_index.encode_citation(other, seq, fingerprint)
    read_chat("same-id", citation=forged)
    assert "outside this chats scope" in capsys.readouterr().out
    escaped = chats_index.encode_citation(
        logs / "linked" / "conversation.jsonl", seq, fingerprint
    )
    read_chat("linked", citation=escaped)
    assert "outside this chats scope" in capsys.readouterr().out
    read_chat("same-id", citation="gptme-index-v1:!!!")
    assert "not a valid indexed citation" in capsys.readouterr().out


def test_missing_index_falls_back_to_native(tmp_path, monkeypatch, si, capsys):
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    monkeypatch.setenv("GPTME_SESSIONS_INDEX", str(tmp_path / "none" / "index.db"))
    _write(logs / "conv" / "conversation.jsonl", ROWS)
    search_chats("orchard_marker", indexed=True)
    out = capsys.readouterr().out
    assert "Indexed search unavailable" in out
    assert "Falling back to native substring search" in out
    assert "message 3, assistant" in out


def test_absent_backend_falls_back_and_refuses_citations(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gptme_sessions", None)
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    _write(logs / "conv" / "conversation.jsonl", ROWS)
    search_chats("orchard_marker", indexed=True)
    out = capsys.readouterr().out
    assert "gptme-sessions (from gptme-contrib) is not installed" in out
    assert "message 3, assistant" in out
    token = chats_index.encode_citation(
        (logs / "conv" / "conversation.jsonl").resolve(), 2, (1, 1)
    )
    read_chat("conv", citation=token)
    assert "cannot read an indexed citation" in capsys.readouterr().out


def test_argument_combinations_rejected(capsys):
    search_chats("x", indexed=True, sort="count")
    assert "sort applies to native search only" in capsys.readouterr().err
    token = chats_index.encode_citation(Path("/x/c/conversation.jsonl"), 0, (1, 1))
    with pytest.raises(ValueError, match="different coordinate systems"):
        read_chat("c", citation=token, start_message=2)
    with pytest.raises(ValueError, match="content_offset requires"):
        read_chat("c", citation=token, content_offset=5)


def test_decode_rejects_hostile_tokens():
    import base64

    def token(raw: bytes) -> str:
        encoded = base64.urlsafe_b64encode(raw).decode().rstrip("=")
        return chats_index.CITATION_PREFIX + encoded

    with pytest.raises(ValueError, match="citation"):
        chats_index.decode_citation(token(b"[" * 2500))
    nul = {"source_path": "/a\x00b", "seq": 0, "source_fingerprint": [1, 1]}
    with pytest.raises(ValueError, match="citation"):
        chats_index.decode_citation(token(json.dumps(nul).encode()))


@pytest.mark.parametrize(
    "payload",
    [
        {
            "source_path": "rel/conversation.jsonl",
            "seq": 0,
            "source_fingerprint": [1, 1],
        },
        {
            "source_path": "/a/conversation.jsonl",
            "seq": -1,
            "source_fingerprint": [1, 1],
        },
        {
            "source_path": "/a/conversation.jsonl",
            "seq": True,
            "source_fingerprint": [1, 1],
        },
        {"source_path": "/a/conversation.jsonl", "seq": 0, "source_fingerprint": [1]},
        {
            "source_path": "/a/conversation.jsonl",
            "seq": 0,
            "source_fingerprint": [1, 1],
            "x": 1,
        },
    ],
)
def test_decode_rejects_malformed_payloads(payload):
    import base64

    token = chats_index.CITATION_PREFIX + base64.urlsafe_b64encode(
        json.dumps(payload).encode()
    ).decode().rstrip("=")
    with pytest.raises(ValueError, match="citation"):
        chats_index.decode_citation(token)


@pytest.mark.parametrize(
    "source",
    [
        Path("/logs/2026-01-01-a:b:3/conversation.jsonl"),
        Path("/logs").joinpath(*["界" * 80] * 8, "conv", "conversation.jsonl"),
    ],
)
def test_encode_decode_round_trip(source):
    token = chats_index.encode_citation(source, 7, (10, 20))
    assert chats_index.decode_citation(token) == (source, 7, (10, 20))


def test_decode_rejects_oversized_token():
    with pytest.raises(ValueError, match="too long"):
        chats_index.decode_citation(
            chats_index.CITATION_PREFIX + "a" * chats_index._MAX_TOKEN_CHARS
        )
