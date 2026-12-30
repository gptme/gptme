"""Tests for `gptme-util chats fork` session forking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_chats import _slice_at_turn
from gptme.message import Message

# ── _slice_at_turn unit tests ─────────────────────────────────────────

_Role = Literal["system", "user", "assistant"]


def _msgs(*roles: _Role) -> list[Message]:
    """Build a minimal message list from a role sequence."""
    role_content = {
        "system": "You are helpful.",
        "user": "A question.",
        "assistant": "An answer.",
    }
    return [Message(r, role_content[r]) for r in roles]


def test_slice_turn_0_keeps_only_system():
    msgs = _msgs("system", "user", "assistant", "user", "assistant")
    result = _slice_at_turn(msgs, 0)
    assert [m.role for m in result] == ["system"]


def test_slice_turn_0_no_system():
    """Turn 0 with no leading system messages returns empty list."""
    msgs = _msgs("user", "assistant", "user", "assistant")
    result = _slice_at_turn(msgs, 0)
    assert result == []


def test_slice_turn_1_through_first_exchange():
    msgs = _msgs("system", "user", "assistant", "user", "assistant")
    result = _slice_at_turn(msgs, 1)
    assert [m.role for m in result] == ["system", "user", "assistant"]


def test_slice_turn_2_through_second_exchange():
    msgs = _msgs(
        "system", "user", "assistant", "user", "assistant", "user", "assistant"
    )
    result = _slice_at_turn(msgs, 2)
    assert [m.role for m in result] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_slice_turn_equals_total_returns_all():
    msgs = _msgs("system", "user", "assistant", "user", "assistant")
    result = _slice_at_turn(msgs, 2)
    assert result == msgs


def test_slice_turn_exceeds_total_returns_all():
    msgs = _msgs("system", "user", "assistant")
    result = _slice_at_turn(msgs, 99)
    assert result == msgs


def test_slice_turn_1_last_turn_includes_all():
    """When there's only one user turn, from-turn 1 returns everything."""
    msgs = _msgs("system", "user", "assistant")
    result = _slice_at_turn(msgs, 1)
    assert result == msgs


def test_slice_negative_turn_raises_error():
    """Negative turn values should raise ValueError."""
    msgs = _msgs("system", "user", "assistant")
    with pytest.raises(ValueError, match="Turn must be non-negative"):
        _slice_at_turn(msgs, -1)


def test_slice_negative_turn_large_raises_error():
    """Large negative turn values should also raise ValueError."""
    msgs = _msgs("system", "user", "assistant")
    with pytest.raises(ValueError, match="Turn must be non-negative"):
        _slice_at_turn(msgs, -100)


def test_slice_preserves_content():
    msgs = [
        Message("system", "System prompt"),
        Message("user", "Hello"),
        Message("assistant", "Hi there"),
        Message("user", "Goodbye"),
        Message("assistant", "Bye"),
    ]
    result = _slice_at_turn(msgs, 1)
    assert result[1].content == "Hello"
    assert result[2].content == "Hi there"


def test_slice_multi_assistant_same_turn():
    """Multiple assistant messages in one turn (tool calls) all get included."""
    msgs = [
        Message("system", "You are helpful."),
        Message("user", "Do a thing."),
        Message("assistant", "Let me run this."),
        Message("assistant", "Tool result received."),
        Message("user", "Thanks."),
        Message("assistant", "Done."),
    ]
    result = _slice_at_turn(msgs, 1)
    # Should include everything up to (not including) the second user message
    assert len(result) == 4
    assert result[-1].content == "Tool result received."


# ── gptme-util chats fork CLI integration tests ───────────────────────


def _write_conversation(logdir: Path, messages: list[dict]) -> None:
    logdir.mkdir(parents=True, exist_ok=True)
    conv = logdir / "conversation.jsonl"
    conv.write_text("\n".join(json.dumps(m) for m in messages) + "\n")


@pytest.fixture()
def source_session(tmp_path: Path) -> Path:
    """A source session with 3 user turns in a temp logs dir."""
    logs_dir = tmp_path / "logs"
    src_dir = logs_dir / "my-session"
    _write_conversation(
        src_dir,
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Turn 1 question."},
            {"role": "assistant", "content": "Turn 1 answer."},
            {"role": "user", "content": "Turn 2 question."},
            {"role": "assistant", "content": "Turn 2 answer."},
            {"role": "user", "content": "Turn 3 question."},
            {"role": "assistant", "content": "Turn 3 answer."},
        ],
    )
    return logs_dir


def test_chats_fork_creates_forked_session(source_session: Path, monkeypatch):
    """chats fork my-session --at-turn 2 --name my-fork creates a new session."""
    from gptme.cli.cmd_chats import chats_fork

    logs_dir = source_session
    monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

    runner = CliRunner()
    result = runner.invoke(
        chats_fork,
        ["my-session", "--at-turn", "2", "--name", "my-fork"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0, f"Exit {result.exit_code}. Output:\n{result.output}"
    fork_dir = logs_dir / "my-fork"
    assert fork_dir.exists(), "Fork dir not created"
    conv = fork_dir / "conversation.jsonl"
    assert conv.exists()
    messages = [json.loads(line) for line in conv.read_text().splitlines() if line]
    roles = [m["role"] for m in messages]
    # system + 2 user+assistant pairs = 5 messages
    assert roles == ["system", "user", "assistant", "user", "assistant"]


def test_chats_fork_name_collision(monkeypatch):
    """Forking into an existing session name should error."""
    from gptme.cli.cmd_chats import chats_fork

    runner = CliRunner()
    with runner.isolated_filesystem():
        logs_dir = Path("logs")
        existing_dir = logs_dir / "existing-session"
        _write_conversation(
            existing_dir,
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Question."},
                {"role": "assistant", "content": "Answer."},
            ],
        )
        src_dir = logs_dir / "source-session"
        _write_conversation(
            src_dir,
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Q1."},
                {"role": "assistant", "content": "A1."},
                {"role": "user", "content": "Q2."},
                {"role": "assistant", "content": "A2."},
            ],
        )

        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

        result = runner.invoke(
            chats_fork,
            ["source-session", "--at-turn", "1", "--name", "existing-session"],
            catch_exceptions=False,
        )

        assert result.exit_code != 0
        assert "already exists" in result.output


def test_chats_fork_twice_in_the_same_second(monkeypatch, tmp_path):
    """The name gptme picks itself must not collide with its previous fork."""
    import datetime as datetime_module

    from gptme.cli import cmd_chats

    class FrozenDatetime(datetime_module.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(datetime_module, "datetime", FrozenDatetime)
    monkeypatch.setattr(cmd_chats, "get_logs_dir", lambda: tmp_path)
    _write_conversation(
        tmp_path / "source-session",
        [
            {"role": "user", "content": "Q1."},
            {"role": "assistant", "content": "A1."},
        ],
    )

    for _ in range(3):
        result = CliRunner().invoke(
            cmd_chats.chats_fork, ["source-session", "--at-turn", "1"]
        )
        assert result.exit_code == 0, result.output

    base = "source-session-fork-20260102-030405"
    forks = {p.parent.name for p in tmp_path.glob("*/conversation.jsonl")}
    assert forks == {"source-session", base, f"{base}-2", f"{base}-3"}


def test_chats_fork_name_collision_stale_state(monkeypatch):
    """Forking into a dir with stale state (no conversation.jsonl) should also error."""
    from gptme.cli.cmd_chats import chats_fork

    runner = CliRunner()
    with runner.isolated_filesystem():
        logs_dir = Path("logs")
        stale_dir = logs_dir / "stale-fork"
        stale_dir.mkdir(parents=True)
        (stale_dir / "config.toml").write_text("[session]\n")

        src_dir = logs_dir / "source-session"
        _write_conversation(
            src_dir,
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Q1."},
                {"role": "assistant", "content": "A1."},
            ],
        )

        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

        result = runner.invoke(
            chats_fork,
            ["source-session", "--at-turn", "1", "--name", "stale-fork"],
            catch_exceptions=False,
        )

        assert result.exit_code != 0
        assert "already exists" in result.output


def test_chats_fork_out_of_range_turn_errors(monkeypatch):
    """Forking with --at-turn beyond the session's turn count should error."""
    from gptme.cli.cmd_chats import chats_fork

    runner = CliRunner()
    with runner.isolated_filesystem():
        logs_dir = Path("logs")
        src_dir = logs_dir / "source-session"
        _write_conversation(
            src_dir,
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Q1."},
                {"role": "assistant", "content": "A1."},
                {"role": "user", "content": "Q2."},
                {"role": "assistant", "content": "A2."},
            ],
        )
        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

        result = runner.invoke(
            chats_fork,
            ["source-session", "--at-turn", "99", "--name", "my-fork"],
            catch_exceptions=False,
        )

        assert result.exit_code != 0
        assert "out of range" in result.output


def test_chats_fork_copies_files_dir(monkeypatch):
    """Forking copies the source session's files/ and attachments/ directories."""
    from gptme.cli.cmd_chats import chats_fork

    runner = CliRunner()
    with runner.isolated_filesystem():
        logs_dir = Path("logs")
        src_dir = logs_dir / "source-session"
        _write_conversation(
            src_dir,
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Q1."},
                {"role": "assistant", "content": "A1."},
            ],
        )
        # Create files/ (content-addressed store) and attachments/ (paste/upload store)
        files_dir = src_dir / "files"
        files_dir.mkdir()
        (files_dir / "abc123.png").write_bytes(b"\x89PNG\r\n")
        attachments_dir = src_dir / "attachments"
        attachments_dir.mkdir()
        (attachments_dir / "pasted.txt").write_text("pasted content")

        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

        result = runner.invoke(
            chats_fork,
            ["source-session", "--at-turn", "1", "--name", "my-fork"],
            catch_exceptions=False,
        )

        assert result.exit_code == 0, (
            f"Exit {result.exit_code}. Output:\n{result.output}"
        )
        fork_files = logs_dir / "my-fork" / "files"
        assert fork_files.exists(), "files/ dir not copied to fork"
        assert (fork_files / "abc123.png").exists(), "content-addressed file not copied"
        fork_attachments = logs_dir / "my-fork" / "attachments"
        assert fork_attachments.exists(), "attachments/ dir not copied to fork"
        assert (fork_attachments / "pasted.txt").exists(), "paste attachment not copied"


def test_chats_fork_attachment_references_survive_source_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copied images must be referenced locally, not through the source session."""
    from PIL import Image

    from gptme.cli.cmd_chats import chats_fork
    from gptme.llm.llm_anthropic import _process_file
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.util.file_storage import store_file
    from gptme.util.uri import URI, FilePath

    logs_dir = tmp_path / "logs"
    source = logs_dir / "source"
    attachments = source / "attachments"
    attachments.mkdir(parents=True)
    image = attachments / "pixel.png"
    Image.new("RGB", (2, 2), "red").save(image)
    relative = attachments / "note.txt"
    relative.write_text("original note")
    external = tmp_path / "workspace.txt"
    external.write_text("external workspace file")
    uri = URI("https://example.com/image.png")
    refs: list[FilePath] = [image, relative, external, uri]
    image_hash, _ = store_file(source, image)
    note_hash, _ = store_file(source, relative)
    external_hash, _ = store_file(source, external)
    hashes = {
        str(image): image_hash,
        str(relative): note_hash,
        str(external): external_hash,
    }
    Log(
        [
            Message("user", "Describe", files=refs, file_hashes=hashes),
            Message("assistant", "Red"),
            Message("user", "Not included"),
        ]
    ).write_jsonl(source / "conversation.jsonl")
    original = (source / "conversation.jsonl").read_bytes()
    monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

    result = CliRunner().invoke(
        chats_fork,
        ["source", "--at-turn", "1", "--name", "fork"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert (source / "conversation.jsonl").read_bytes() == original
    fork = logs_dir / "fork"
    messages = Log.read_jsonl(fork / "conversation.jsonl").messages
    assert len(messages) == 2
    user = messages[0]
    assert user.files == [
        fork / "attachments/pixel.png",
        fork / "attachments/note.txt",
        external,
        uri,
    ]
    assert user.file_hashes == {
        str(fork / "attachments/pixel.png"): image_hash,
        str(fork / "attachments/note.txt"): note_hash,
        str(external): external_hash,
    }
    source.rename(tmp_path / "preserved-original")
    assert isinstance(user.files[0], Path)
    assert (
        user.files[0].read_bytes()
        == (tmp_path / "preserved-original/attachments/pixel.png").read_bytes()
    )
    rendered = _process_file({"content": "Describe", "files": [str(user.files[0])]})
    assert sum(block["type"] == "image" for block in rendered["content"]) == 1
    assert (fork / "attachments/note.txt").read_text() == "original note"


def test_fork_relative_attachment_with_missing_snapshot(tmp_path: Path) -> None:
    """A stale hash must not drop a live conversation-relative attachment."""
    from gptme.logmanager.fork import copy_messages_for_fork

    source = tmp_path / "source"
    attachment = source / "attachments" / "note.txt"
    attachment.parent.mkdir(parents=True)
    attachment.write_text("live attachment")
    message = Message(
        "user",
        "Read note",
        files=[Path("attachments/note.txt")],
        file_hashes={"attachments/note.txt": "missing-snapshot"},
    )
    dest = tmp_path / "fork"
    copied = copy_messages_for_fork([message], source, dest)
    assert copied[0].files == [dest / "attachments/note.txt"]
    assert copied[0].file_hashes == {}
    assert (dest / "attachments/note.txt").read_text() == "live attachment"


@pytest.mark.parametrize("at_turn", [0, 2])
@pytest.mark.parametrize(
    "policy",
    [
        None,
        (None, None, None),
        ([], [], "explorer"),
        (["read"], ["docs.example.test"], "explorer"),
    ],
)
def test_chats_fork_retains_only_explicit_policy(
    source_session: Path,
    monkeypatch: pytest.MonkeyPatch,
    at_turn: int,
    policy: tuple[list[str] | None, list[str] | None, str | None] | None,
) -> None:
    """Saved restrictions survive a fork and resume without sharing runtime state."""
    from gptme.cli.cmd_chats import chats_fork
    from gptme.config.chat import ChatConfig
    from gptme.config.models import MCPConfig, MCPServerConfig

    source = source_session / "my-session"
    workspace = source / "workspace"
    workspace.mkdir()
    (workspace / "private.txt").write_text("not a fork attachment")
    (source / "lock").write_text("source owner")
    (source / "costs.json").write_text('{"total": 42}')
    if policy is not None:
        tools, hosts, profile = policy
        ChatConfig(
            _logdir=source,
            name="source identity",
            workspace=workspace,
            agent=workspace,
            model="openai/source-model",
            tools=tools,
            allow_hosts=hosts,
            agent_profile=profile,
            env={"PRIVATE_TOKEN": "synthetic-secret"},
            mcp=MCPConfig(
                enabled=True,
                servers=[MCPServerConfig(name="private", env={"TOKEN": "mcp-secret"})],
            ),
            no_confirm=True,
            system_prompt="private runtime override",
        ).save()
    before = {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }
    monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: source_session)

    result = CliRunner().invoke(
        chats_fork,
        ["my-session", "--at-turn", str(at_turn), "--name", "policy-fork"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    fork_dir = source_session / "policy-fork"
    fork = ChatConfig.from_logdir(fork_dir)
    expected = policy if policy is not None else (None, None, None)
    assert (fork.tools, fork.allow_hosts, fork.agent_profile) == expected
    assert fork._logdir == fork_dir
    assert fork.workspace == (fork_dir / "workspace").resolve()
    assert fork.agent is None
    assert fork.model is None  # Keep the existing default-model behavior.
    assert fork.env == {}
    assert fork.mcp is None
    assert fork.no_confirm is None
    assert fork.system_prompt is None
    assert not (fork.workspace / "private.txt").exists()
    assert not (fork_dir / "lock").exists()
    assert not (fork_dir / "costs.json").exists()
    assert {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    } == before
    messages = (fork_dir / "conversation.jsonl").read_text().splitlines()
    assert len(messages) == 1 + 2 * at_turn

    # Exercise the real saved-config/CLI merge used when resuming the fork.
    resumed = ChatConfig.load_or_create(fork_dir, ChatConfig())
    assert (resumed.tools, resumed.allow_hosts, resumed.agent_profile) == expected
    assert resumed.workspace == fork.workspace
    overridden = ChatConfig.load_or_create(
        fork_dir,
        ChatConfig(
            tools=["shell"],
            allow_hosts=["override.example.test"],
            agent_profile="developer",
        ),
    )
    assert overridden.tools == ["shell"]
    assert overridden.allow_hosts == ["override.example.test"]
    assert overridden.agent_profile == "developer"
    assert {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    } == before


@pytest.mark.parametrize("config_kind", ["malformed", "dangling_symlink"])
def test_chats_fork_unreadable_policy_fails_closed(
    source_session: Path, monkeypatch: pytest.MonkeyPatch, config_kind: str
) -> None:
    """Unreadable saved configs must not silently produce an unrestricted fork."""
    from gptme.cli.cmd_chats import chats_fork

    source = source_session / "my-session"
    config = source / "config.toml"
    if config_kind == "dangling_symlink":
        try:
            config.symlink_to("missing-config.toml")
        except OSError:
            pytest.skip("Creating symlinks is not supported")
    else:
        config.write_text('[chat]\ntools = ["read"\n')
    original_conversation = (source / "conversation.jsonl").read_bytes()
    monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: source_session)
    result = CliRunner().invoke(
        chats_fork, ["my-session", "--at-turn", "1", "--name", "policy-fork"]
    )
    assert result.exit_code != 0
    assert "config" in result.output.lower()
    assert not (source_session / "policy-fork").exists()
    assert (source / "conversation.jsonl").read_bytes() == original_conversation
    if config_kind == "dangling_symlink":
        assert config.is_symlink()
        assert config.readlink() == Path("missing-config.toml")
        assert not config.exists()
        assert not (source / "workspace").exists()
    else:
        assert config.read_text() == '[chat]\ntools = ["read"\n'


def test_chats_fork_ignores_unknown_saved_chat_key(
    source_session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fork preserves known settings even if a newer client saved an extra key."""
    from gptme.cli.cmd_chats import chats_fork
    from gptme.config.chat import ChatConfig

    monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: source_session)
    config = source_session / "my-session" / "config.toml"
    original = '[chat]\ntools = ["read"]\nfuture_key = 1\n'
    config.write_text(original)
    result = CliRunner().invoke(
        chats_fork, ["my-session", "--at-turn", "1", "--name", "my-fork"]
    )

    assert result.exit_code == 0, result.output
    assert ChatConfig.from_logdir(source_session / "my-fork").tools == ["read"]
    assert config.read_text() == original
