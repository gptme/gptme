"""Read-path tolerance: legacy/bad *saved* state must degrade (warn + default), not 500/crash.

from_dict is strict on purpose (API boundary, gptme#6222 family). Loading a saved
conversation goes through ChatConfig.from_logdir and must not inherit that strictness.
"""

import json

import pytest

from gptme.config import ChatConfig

ROW = {"role": "user", "content": "hello", "timestamp": "2026-01-01T00:00:00"}


def _mkconv(logs, cid, config_bytes):
    d = logs / cid
    d.mkdir(parents=True)
    (d / "conversation.jsonl").write_text(json.dumps(ROW) + "\n")
    (d / "config.toml").write_bytes(config_bytes)
    return d


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    (tmp_path / "logs").mkdir()
    return tmp_path / "logs"


BAD_SAVED_VALUES = [
    'temperature = "0.7"',
    'top_p = "x"',
    'max_tokens = "1000"',
    "max_tokens = 1.5",
    'reasoning_effort = "ultra"',
    'context_budget = "lots"',
    'watch_autowake = "yes"',
    "system_prompt = 5",
    "agent_profile = 5",
    "workspace = 5",
    "agent = 5",
    'workspace = "~nouser/x"',
    'workspace = "a\\u0000b"',
]


@pytest.mark.parametrize("bad", BAD_SAVED_VALUES)
def test_from_logdir_drops_only_the_bad_value(logs, bad):
    d = _mkconv(logs, "c", f'[chat]\nmodel = "openai/gpt-4o"\n{bad}\n'.encode())
    cfg = ChatConfig.from_logdir(d, create_workspace=False)  # must not raise
    assert cfg.model == "openai/gpt-4o"  # valid sibling value survives
    assert cfg._logdir == d  # still saveable: not treated as unreadable


@pytest.mark.parametrize(
    "toml",
    [
        b'env = "x"\n',
        b"env = [1]\n",
        b"mcp = 5\n",
        b"[mcp]\nservers = 5\n",
        b"[mcp]\nservers = [5]\n",
        b"chat = 5\n",
        b'chat = "x"\n',
        b"a = " + b"[" * 500 + b"]" * 500 + b"\n",  # tomllib RecursionError
        b"[chat]\nmax_tokens = " + b"9" * 5000 + b"\n",  # int-digits ValueError
    ],
    ids=lambda b: b[:20].decode(),
)
def test_from_logdir_never_raises(logs, toml):
    d = _mkconv(logs, "c", toml)
    ChatConfig.from_logdir(d, create_workspace=False)


def test_from_dict_stays_strict():
    with pytest.raises(ValueError, match="temperature"):
        ChatConfig.from_dict({"chat": {"temperature": "hot"}})


flask = pytest.importorskip("flask")


@pytest.fixture
def client(logs, monkeypatch):
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    from gptme.server.app import create_app

    app = create_app()
    app.testing = False
    return app.test_client()


@pytest.mark.parametrize(
    "toml",
    [
        b'[chat]\ntemperature = "0.7"\n',  # legacy/bad type -> was 500
        b'[chat]\nreasoning_effort = "ultra"\n',
        b'env = "x"\n',
        b"[chat\nname=1\n",  # TOML syntax error -> was 500 (save() with no logdir)
        b'[chat]\nname = "abc',  # truncated
        b'[chat]\nworkspace = "' + b"a" * 5000 + b'"\n',  # ENAMETOOLONG on re-save
    ],
    ids=lambda b: b[:24].decode(),
)
def test_get_conversation_survives_bad_saved_config(client, logs, toml):
    _mkconv(logs, "c", toml)
    for url in (
        "/api/v2/conversations/c",
        "/api/v2/conversations/c/config",
        "/api/v2/conversations",
    ):
        r = client.get(url)
        assert r.status_code == 200, (url, r.status_code)


def test_unreadable_config_is_not_overwritten_by_get(client, logs):
    raw = b"[chat\nname=1\n"
    d = _mkconv(logs, "c", raw)
    client.get("/api/v2/conversations/c")
    assert (d / "config.toml").read_bytes() == raw


@pytest.mark.parametrize(
    "toml",
    [
        b'[chat]\nmodel = "openai/gpt-4o"\ntemperature = "0.7"\n',
        # host-dependent failure: the path may resolve on the machine that wrote it
        b'[chat]\nmodel = "openai/gpt-4o"\nworkspace = "~nouser/x"\n',
        # a value only a newer gptme accepts
        b'[chat]\nmodel = "openai/gpt-4o"\nreasoning_effort = "ultra"\n',
    ],
    ids=["legacy-type", "unresolvable-workspace", "newer-enum"],
)
def test_get_does_not_persist_dropped_values(client, logs, toml):
    d = _mkconv(logs, "c", toml)
    assert client.get("/api/v2/conversations/c").status_code == 200
    assert (d / "config.toml").read_bytes() == toml
    assert not (d / "workspace").is_symlink()


def test_get_still_materializes_a_missing_config(client, logs):
    d = logs / "c"
    d.mkdir()
    (d / "conversation.jsonl").write_text(json.dumps(ROW) + "\n")
    assert client.get("/api/v2/conversations/c").status_code == 200
    assert (d / "config.toml").exists()
