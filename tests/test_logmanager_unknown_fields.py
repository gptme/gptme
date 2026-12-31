"""Full transcript rewrites must keep row keys this version does not know.

The lenient JSONL reader sets unknown top-level keys aside (forward
compatibility with logs written by a newer gptme). Rewrites that only touch
later rows must write them back unchanged instead of deleting them.
"""

import json

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message, msgs_to_toml, toml_to_msgs


def _rewrite_undo(m: LogManager) -> None:
    m.undo(1, quiet=True)


def _rewrite_edit(m: LogManager) -> None:
    msgs = list(m.log.messages)
    msgs[-1] = msgs[-1].replace(content="a2-edited")
    m.edit(msgs)


def _rewrite_edit_command(m: LogManager) -> None:
    toml = msgs_to_toml(reversed(m.log))
    m.edit(list(reversed(toml_to_msgs(toml.replace("a2", "a2-edited")))))


def _rewrite_insert_after(m: LogManager) -> None:
    m.insert_after(lambda x: x.content == "u2", Message("system", "note"))


def _rewrite_map_logs(m: LogManager) -> None:
    m.map_logs(lambda msgs: [*msgs[:-1], msgs[-1].replace(content="a2-tagged")])


def _rewrite_branch(m: LogManager) -> None:
    m.branch("b")
    m.append(Message("user", "on-branch"))


def _rewrite_fork(m: LogManager) -> None:
    m.fork("unknown-keys-forked")


@pytest.mark.parametrize(
    "rewrite",
    [
        _rewrite_undo,
        _rewrite_edit,
        _rewrite_edit_command,
        _rewrite_insert_after,
        _rewrite_map_logs,
        _rewrite_branch,
        _rewrite_fork,
    ],
    ids=lambda f: f.__name__.removeprefix("_rewrite_"),
)
def test_rewrite_keeps_unknown_fields_on_untouched_rows(tmp_path, monkeypatch, rewrite):
    """A full transcript rewrite must not delete row keys this version does
    not know (e.g. written by a newer gptme) from rows it did not touch."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    logdir = tmp_path / "logs" / "conv"
    logdir.mkdir(parents=True)
    seeded = {
        "role": "user",
        "content": "u1",
        "timestamp": "2026-01-01T00:00:01+00:00",
        "future_field": {"x": 1, "none": None, "text": '"é"\n'},
    }
    rows = [
        {"role": "system", "content": "sys", "timestamp": "2026-01-01T00:00:00+00:00"},
        seeded,
        {
            "role": "assistant",
            "content": "a1",
            "timestamp": "2026-01-01T00:00:02+00:00",
        },
        {"role": "user", "content": "u2", "timestamp": "2026-01-01T00:00:03+00:00"},
        {
            "role": "assistant",
            "content": "a2",
            "timestamp": "2026-01-01T00:00:04+00:00",
        },
    ]
    (logdir / "conversation.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    rewrite(LogManager.load(logdir, lock=False))

    # Every transcript the rewrite left behind (main, branches, the fork copy);
    # events.jsonl is an operation log, not a transcript.
    outputs = [
        p for p in (tmp_path / "logs").rglob("*.jsonl") if p.name != "events.jsonl"
    ]
    assert outputs
    for path in outputs:
        stored = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert seeded in stored, f"{path}: untouched row lost its unknown key"


def test_editing_a_row_drops_its_unknown_fields(tmp_path):
    """Unknown keys may be derived from the content (a digest, a verdict), so
    they are only written back while the row's content is unchanged."""
    import dataclasses

    from gptme.logmanager import Log

    path = tmp_path / "conversation.jsonl"
    path.write_text(
        json.dumps(
            {
                "role": "user",
                "content": "u1",
                "timestamp": "2026-01-01T00:00:01+00:00",
                "future_field": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    [msg] = Log.read_jsonl(path).messages

    assert msg.to_dict()["future_field"] == 1
    assert msg.replace(pinned=True).to_dict()["future_field"] == 1
    assert "future_field" not in msg.replace(content="edited").to_dict()
    assert "future_field" not in dataclasses.replace(msg, content="x").to_dict()
    for restore in (toml_to_msgs, lambda toml: [Message.from_toml(toml)]):
        toml = msgs_to_toml([msg]) if restore is toml_to_msgs else msg.to_toml()
        assert restore(toml)[0].to_dict() == msg.to_dict()
        edited = restore(toml.replace("u1", "edited"))[0].to_dict()
        assert edited["content"] == "edited"
        assert "future_field" not in edited


@pytest.mark.parametrize("line", ["", 'unknown_fields = "{"', 'unknown_fields = "[1]"'])
def test_a_broken_line_of_unknown_fields_is_left_out(line):
    msg = Message(
        "user", "u1", unknown_fields={"future_field": 1}, _unknown_fields_content="u1"
    )
    toml = msgs_to_toml([msg])
    [written] = [x for x in toml.splitlines() if x.startswith("unknown_fields = ")]
    [restored] = toml_to_msgs(toml.replace(written, line))
    assert restored.content == "u1"
    assert "future_field" not in restored.to_dict()
