"""Tests for gptme-util hooks subcommands (install, run, status, uninstall)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

import gptme.cli.cmd_hooks as cmd_hooks
from gptme.cli.cmd_hooks import (
    _extract_pretooluse_text,
    _is_gptme_entry,
    _is_hook_installed,
)
from gptme.cli.util import main

# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    """A temporary workspace directory with a minimal gptme.toml."""
    (tmp_path / "gptme.toml").write_text("[agent]\nname = 'Test'\n")
    return tmp_path


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def isolated_state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect _STATE_DIR to a per-test tmp directory to prevent cross-test interference."""
    monkeypatch.setattr(cmd_hooks, "_STATE_DIR", tmp_path / "hook-state")


# ---------------------------------------------------------------------------
# _is_gptme_entry / _is_hook_installed helpers
# ---------------------------------------------------------------------------


def test_is_gptme_entry_detects_hook_command() -> None:
    entry = {"hooks": [{"type": "command", "command": "gptme-util hooks run"}]}
    assert _is_gptme_entry(entry)


def test_is_gptme_entry_ignores_unrelated() -> None:
    entry = {"hooks": [{"type": "command", "command": "python3 other_script.py"}]}
    assert not _is_gptme_entry(entry)


def test_is_hook_installed_true_when_present() -> None:
    cfg = {
        "UserPromptSubmit": [
            {"hooks": [{"type": "command", "command": "gptme-util hooks run"}]}
        ]
    }
    assert _is_hook_installed(cfg, "UserPromptSubmit")


def test_is_hook_installed_false_when_absent() -> None:
    assert not _is_hook_installed({}, "UserPromptSubmit")
    cfg = {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": "other"}]}]}
    assert not _is_hook_installed(cfg, "UserPromptSubmit")


# ---------------------------------------------------------------------------
# hooks install
# ---------------------------------------------------------------------------


def test_install_creates_settings_file(runner: CliRunner, workspace: Path) -> None:
    result = runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    settings_path = workspace / ".claude" / "settings.json"
    assert settings_path.exists()
    settings = json.loads(settings_path.read_text())
    assert "hooks" in settings
    assert "UserPromptSubmit" in settings["hooks"]
    assert "PreToolUse" in settings["hooks"]


def test_install_registers_correct_command(runner: CliRunner, workspace: Path) -> None:
    runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    settings = json.loads((workspace / ".claude" / "settings.json").read_text())
    # UserPromptSubmit hook
    ups_entries = settings["hooks"]["UserPromptSubmit"]
    assert len(ups_entries) == 1
    cmd = ups_entries[0]["hooks"][0]["command"]
    assert cmd == "gptme-util hooks run"
    # PreToolUse hook has a matcher
    ptu_entries = settings["hooks"]["PreToolUse"]
    assert len(ptu_entries) == 1
    assert "matcher" in ptu_entries[0]


def test_install_idempotent(runner: CliRunner, workspace: Path) -> None:
    runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    result = runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    assert "already present" in result.output
    # Settings file should still have exactly one hook entry each
    settings = json.loads((workspace / ".claude" / "settings.json").read_text())
    assert len(settings["hooks"]["UserPromptSubmit"]) == 1
    assert len(settings["hooks"]["PreToolUse"]) == 1


def test_install_force_overwrites(runner: CliRunner, workspace: Path) -> None:
    runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    result = runner.invoke(
        main, ["hooks", "install", "--workspace", str(workspace), "--force"]
    )
    assert result.exit_code == 0, result.output
    # Should still be exactly one entry after force
    settings = json.loads((workspace / ".claude" / "settings.json").read_text())
    assert len(settings["hooks"]["UserPromptSubmit"]) == 1


def test_install_merges_with_existing_hooks(runner: CliRunner, workspace: Path) -> None:
    """Existing non-gptme hooks should be preserved."""
    settings_path = workspace / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    existing_settings = {
        "hooks": {
            "UserPromptSubmit": [
                {"hooks": [{"type": "command", "command": "other_hook.py"}]}
            ]
        }
    }
    settings_path.write_text(json.dumps(existing_settings))
    runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    settings = json.loads(settings_path.read_text())
    entries = settings["hooks"]["UserPromptSubmit"]
    # Both hooks present: the original + the new gptme one
    assert len(entries) == 2
    commands = [e["hooks"][0]["command"] for e in entries]
    assert "other_hook.py" in commands
    assert "gptme-util hooks run" in commands


def test_install_partial_install_completed(runner: CliRunner, workspace: Path) -> None:
    """If only UserPromptSubmit is present, install should add the missing PreToolUse."""
    settings_path = workspace / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    # Pre-install with only UserPromptSubmit hook
    partial = {
        "hooks": {
            "UserPromptSubmit": [
                {"hooks": [{"type": "command", "command": "gptme-util hooks run"}]}
            ]
        }
    }
    settings_path.write_text(json.dumps(partial))
    result = runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    settings = json.loads(settings_path.read_text())
    # Both hooks should now be present, with exactly one entry each (no duplicates)
    assert len(settings["hooks"]["UserPromptSubmit"]) == 1
    assert len(settings["hooks"]["PreToolUse"]) == 1


def test_install_no_gptme_toml_fails(runner: CliRunner, tmp_path: Path) -> None:
    """Without gptme.toml and without --force, install should exit non-zero."""
    result = runner.invoke(main, ["hooks", "install", "--workspace", str(tmp_path)])
    assert result.exit_code != 0


def test_install_no_gptme_toml_force_succeeds(
    runner: CliRunner, tmp_path: Path
) -> None:
    result = runner.invoke(
        main, ["hooks", "install", "--workspace", str(tmp_path), "--force"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / ".claude" / "settings.json").exists()


# ---------------------------------------------------------------------------
# hooks uninstall
# ---------------------------------------------------------------------------


def test_uninstall_removes_hooks(runner: CliRunner, workspace: Path) -> None:
    runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    result = runner.invoke(main, ["hooks", "uninstall", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    settings = json.loads((workspace / ".claude" / "settings.json").read_text())
    assert not _is_hook_installed(settings.get("hooks", {}), "UserPromptSubmit")
    assert not _is_hook_installed(settings.get("hooks", {}), "PreToolUse")


def test_uninstall_preserves_other_hooks(runner: CliRunner, workspace: Path) -> None:
    settings_path = workspace / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    initial = {
        "hooks": {
            "UserPromptSubmit": [
                {"hooks": [{"type": "command", "command": "other.py"}]},
                {"hooks": [{"type": "command", "command": "gptme-util hooks run"}]},
            ]
        }
    }
    settings_path.write_text(json.dumps(initial))
    runner.invoke(main, ["hooks", "uninstall", "--workspace", str(workspace)])
    settings = json.loads(settings_path.read_text())
    entries = settings["hooks"]["UserPromptSubmit"]
    assert len(entries) == 1
    assert entries[0]["hooks"][0]["command"] == "other.py"


@pytest.mark.parametrize("before", [{}, {"model": "x"}, {"hooks": {"Stop": []}}])
def test_uninstall_restores_the_settings_from_before_install(
    runner: CliRunner, workspace: Path, before: dict
) -> None:
    """No empty event lists or empty "hooks" object stay behind."""
    settings_path = workspace / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(json.dumps(before))
    runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    assert json.loads(settings_path.read_text()) != before
    result = runner.invoke(main, ["hooks", "uninstall", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    assert json.loads(settings_path.read_text()) == before


def test_uninstall_no_settings_is_ok(runner: CliRunner, workspace: Path) -> None:
    result = runner.invoke(main, ["hooks", "uninstall", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# hooks status
# ---------------------------------------------------------------------------


def test_status_shows_not_installed(runner: CliRunner, workspace: Path) -> None:
    result = runner.invoke(main, ["hooks", "status", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    assert "UserPromptSubmit" in result.output


def test_status_shows_installed(runner: CliRunner, workspace: Path) -> None:
    runner.invoke(main, ["hooks", "install", "--workspace", str(workspace)])
    result = runner.invoke(main, ["hooks", "status", "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    assert "✅" in result.output


# ---------------------------------------------------------------------------
# --codex
# ---------------------------------------------------------------------------


@pytest.fixture()
def codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "codex-home"
    monkeypatch.setenv("CODEX_HOME", str(home))
    return home


def test_codex_lifecycle_keeps_other_hooks(
    runner: CliRunner, tmp_path: Path, codex_home: Path
) -> None:
    """Install, status and uninstall edit only gptme's entries in hooks.json."""
    codex_home.mkdir()
    hooks_file = codex_home / "hooks.json"
    other = {"hooks": [{"type": "command", "command": "other_hook.py"}]}
    hooks_file.write_text(json.dumps({"hooks": {"UserPromptSubmit": [other]}}))
    # User-level, like --global: a directory without gptme.toml is fine.
    where = ["--workspace", str(tmp_path)]

    result = runner.invoke(main, ["hooks", "install", "--codex", *where])
    assert result.exit_code == 0, result.output
    assert "/hooks" in result.output  # Codex skips hooks that are not approved
    cfg = json.loads(hooks_file.read_text())["hooks"]
    assert cfg["UserPromptSubmit"][0] == other
    assert _is_hook_installed(cfg, "UserPromptSubmit")
    assert _is_hook_installed(cfg, "PreToolUse")
    assert not (tmp_path / ".claude").exists()

    # Installing again changes nothing, but still says what Codex needs.
    result = runner.invoke(main, ["hooks", "install", "--codex", *where])
    assert "already present" in result.output
    assert "/hooks" in result.output

    result = runner.invoke(main, ["hooks", "status", *where])
    codex_status = result.output.split("[codex]")[1]
    assert str(hooks_file) in codex_status
    assert codex_status.count("✅") == 2

    result = runner.invoke(main, ["hooks", "uninstall", "--codex", *where])
    assert result.exit_code == 0, result.output
    cfg = json.loads(hooks_file.read_text())["hooks"]
    assert cfg == {"UserPromptSubmit": [other]}


@pytest.mark.parametrize("command", ["install", "uninstall"])
def test_codex_with_global_is_refused(
    runner: CliRunner, codex_home: Path, command: str
) -> None:
    """Not silently one of the two."""
    result = runner.invoke(main, ["hooks", command, "--codex", "--global"])
    assert result.exit_code == 2
    assert "one at a time" in result.output
    assert not codex_home.exists()


def test_codex_defaults_to_home(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    result = runner.invoke(main, ["hooks", "install", "--codex"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / ".codex" / "hooks.json").exists()


# ---------------------------------------------------------------------------
# hooks run
# ---------------------------------------------------------------------------


def _make_event(
    event_type: str = "UserPromptSubmit",
    session_id: str | None = "test-session",
    prompt: str = "",
    tool_name: str = "",
    tool_input: dict | None = None,
    transcript: list | None = None,
) -> str:
    data: dict = {
        "hook_event_name": event_type,
    }
    if session_id is not None:
        data["session_id"] = session_id
    if prompt:
        data["prompt"] = prompt
    if tool_name:
        data["tool_name"] = tool_name
    if tool_input is not None:
        data["tool_input"] = tool_input
    if transcript is not None:
        data["transcript"] = transcript
    return json.dumps(data)


def test_run_empty_stdin_returns_continue(runner: CliRunner) -> None:
    result = runner.invoke(main, ["hooks", "run"], input="")
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out.get("continue") is True


def test_run_invalid_json_returns_continue(runner: CliRunner) -> None:
    result = runner.invoke(main, ["hooks", "run"], input="not-json")
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out.get("continue") is True


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("[1, 2, 3]", id="json-array"),
        pytest.param("12345", id="json-int"),
        pytest.param('"a bare string"', id="json-string"),
        pytest.param("null", id="json-null"),
        pytest.param("true", id="json-bool"),
        pytest.param(
            '{"hook_event_name": "UserPromptSubmit", "prompt": 123}', id="prompt-int"
        ),
        pytest.param(
            '{"hook_event_name": "UserPromptSubmit", "prompt": ["a", "b"]}',
            id="prompt-list",
        ),
        pytest.param(
            '{"hook_event_name": "PreToolUse", "tool_name": 123}',
            id="tool-name-int",
        ),
        pytest.param(
            '{"hook_event_name": "PreToolUse", "tool_name": "Bash", "transcript": 999}',
            id="transcript-not-list",
        ),
        pytest.param(
            '{"hook_event_name": "PreToolUse", "tool_name": "Bash", "transcript": ["x", 42]}',
            id="transcript-nondict-entries",
        ),
    ],
)
def test_run_malformed_input_returns_continue(runner: CliRunner, payload: str) -> None:
    """Valid-JSON-but-malformed events must never crash the hook.

    The command is the registered CC hook entrypoint; if it raises instead of
    emitting valid JSON, the hook integration breaks. Non-object top-level JSON
    and wrong-typed fields (prompt, transcript) previously raised AttributeError
    / TypeError.
    """
    result = runner.invoke(
        main, ["hooks", "run"], input=payload, catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out.get("continue") is True


def test_run_no_matching_lesson_returns_continue(
    runner: CliRunner, tmp_path: Path
) -> None:
    """An event with no keyword matches returns continue without additionalContext."""
    (tmp_path / "gptme.toml").write_text(f'[lessons]\ndirs = ["{tmp_path}/lessons"]\n')
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    # Write a lesson that won't match the prompt
    (lessons_dir / "test.md").write_text(
        textwrap.dedent("""\
            ---
            match:
              keywords:
                - very specific phrase xyz
            status: active
            ---
            # Test Lesson
            body text
        """)
    )
    event = _make_event(prompt="unrelated query about something else")
    result = runner.invoke(
        main,
        ["hooks", "run", "--workspace", str(tmp_path)],
        input=event,
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out == {"continue": True}


def test_run_matching_lesson_returns_context(runner: CliRunner, tmp_path: Path) -> None:
    """An event matching a lesson keyword returns additionalContext."""
    (tmp_path / "gptme.toml").write_text(f'[lessons]\ndirs = ["{tmp_path}/lessons"]\n')
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    (lessons_dir / "my_lesson.md").write_text(
        textwrap.dedent("""\
            ---
            match:
              keywords:
                - frobnicate the widget
            status: active
            ---
            # Frob Lesson
            Always frobnicate widgets before use.
        """)
    )
    event = _make_event(
        session_id="unique-session-abc",
        prompt="I need to frobnicate the widget in my code",
    )
    result = runner.invoke(
        main,
        ["hooks", "run", "--workspace", str(tmp_path)],
        input=event,
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "Frob Lesson" in out["hookSpecificOutput"]["additionalContext"]
    assert out.get("continue") is True


def test_run_archived_lesson_skipped(runner: CliRunner, tmp_path: Path) -> None:
    """Lessons with status: archived are not injected."""
    (tmp_path / "gptme.toml").write_text(f'[lessons]\ndirs = ["{tmp_path}/lessons"]\n')
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    (lessons_dir / "archived.md").write_text(
        textwrap.dedent("""\
            ---
            match:
              keywords:
                - frobnicate the widget
            status: archived
            ---
            # Archived Lesson
            This is archived.
        """)
    )
    event = _make_event(
        session_id="session-archived",
        prompt="I need to frobnicate the widget",
    )
    result = runner.invoke(
        main,
        ["hooks", "run", "--workspace", str(tmp_path)],
        input=event,
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    # Archived lesson should not appear
    assert "Archived Lesson" not in out.get("hookSpecificOutput", {}).get(
        "additionalContext", ""
    )


def test_run_unknown_event_returns_continue(runner: CliRunner) -> None:
    event = _make_event(event_type="SomeOtherEvent")
    result = runner.invoke(main, ["hooks", "run"], input=event, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out.get("continue") is True


def test_run_stale_workspace_returns_valid_json(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Stale GPTME_WORKSPACE must not cause Click to exit without JSON output."""
    stale_path = tmp_path / "deleted-workspace"
    # Intentionally do NOT create this directory — it's stale.
    event = _make_event(prompt="something interesting")
    result = runner.invoke(
        main,
        ["hooks", "run", "--workspace", str(stale_path)],
        input=event,
        catch_exceptions=False,
    )
    # Must exit 0 and output valid JSON (the hook contract).
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out.get("continue") is True


def test_run_missing_session_id_uses_unique_fallback(
    runner: CliRunner, tmp_path: Path
) -> None:
    """When CC omits session_id, each invocation gets an isolated dedup state.

    Two invocations without session_id must not share the same anonymous session
    (which would cause the second invocation to silently skip lessons already
    seen in the first).
    """
    (tmp_path / "gptme.toml").write_text(f'[lessons]\ndirs = ["{tmp_path}/lessons"]\n')
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    (lessons_dir / "frob.md").write_text(
        textwrap.dedent("""\
            ---
            match:
              keywords:
                - frobnicate the widget
            status: active
            ---
            # Frob Lesson
            Always frobnicate widgets before use.
        """)
    )
    # Two events with no session_id — each should get its own anon ID and thus
    # its own fresh dedup state, so both invocations return the matching lesson.
    event = _make_event(session_id=None, prompt="I need to frobnicate the widget")
    for _ in range(2):
        result = runner.invoke(
            main,
            ["hooks", "run", "--workspace", str(tmp_path)],
            input=event,
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        out = json.loads(result.output)
        # Each anonymous invocation should see the lesson (no cross-session dedup)
        assert "hookSpecificOutput" in out, "lesson should be injected for anon session"
        assert "Frob Lesson" in out["hookSpecificOutput"]["additionalContext"]


# ---------------------------------------------------------------------------
# _extract_pretooluse_text helper
# ---------------------------------------------------------------------------


def test_extract_pretooluse_text_tool_name() -> None:
    hook_input = {"tool_name": "Bash", "tool_input": {"command": "git status"}}
    text = _extract_pretooluse_text(hook_input)
    assert "Bash" in text
    assert "git status" in text


def test_extract_pretooluse_text_transcript() -> None:
    hook_input = {
        "tool_name": "Bash",
        "tool_input": {},
        "transcript": [
            {"role": "assistant", "content": "I'll fix the merge conflict"},
            {"role": "tool", "content": "CONFLICT (content): Merge conflict"},
        ],
    }
    text = _extract_pretooluse_text(hook_input)
    assert "merge conflict" in text.lower()


@pytest.mark.parametrize("event", ["UserPromptSubmit", "PreToolUse"])
@pytest.mark.parametrize("action", ["uninstall", "force-install"])
@pytest.mark.parametrize("standalone", [False, True])
def test_hook_lifecycle_preserves_mixed_entry(
    runner: CliRunner, workspace: Path, event: str, action: str, standalone: bool
) -> None:
    """Owning one command does not imply ownership of its enclosing entry."""
    settings_path = workspace / ".claude" / "settings.json"
    settings_path.parent.mkdir()
    own = {"type": "command", "command": "gptme-util hooks run", "timeout": 10}
    before = {"type": "command", "command": "printf before-å", "timeout": 7}
    after = {"type": "prompt", "prompt": "Independent policy β"}
    sibling = {"hooks": [{"type": "command", "command": "printf sibling"}]}
    mixed = {
        "matcher": "Read",
        "fixture_metadata": "preserve me",
        "hooks": [before, own, after, own],
    }
    initial = {
        "permissions": {"deny": ["Bash(rm:*)"]},
        "env": {"FIXTURE": "å β 🧪"},
        "hooks": {
            event: [sibling, mixed] + ([{"hooks": [own]}] if standalone else []),
            "Stop": [sibling],
        },
    }
    settings_path.write_text(json.dumps(initial))
    args = ["hooks", "uninstall", "--workspace", str(workspace)]
    if action == "force-install":
        args = ["hooks", "install", "--force", "--workspace", str(workspace)]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    settings = json.loads(settings_path.read_text())
    expected = {**mixed, "hooks": [before, after]}
    assert settings["hooks"][event][:2] == [sibling, expected]
    assert settings["hooks"]["Stop"] == [sibling]
    assert settings["permissions"] == initial["permissions"]
    assert settings["env"] == initial["env"]
    entries = settings["hooks"][event]
    if action == "uninstall":
        assert entries == [sibling, expected]
        assert not _is_hook_installed(settings["hooks"], event)
    else:
        assert len(entries) == 3
        replacement: dict[str, object] = {"hooks": [own]}
        if event == "PreToolUse":
            replacement["matcher"] = cmd_hooks._PRETOOLUSE_MATCHER
        assert entries[-1] == replacement
    # A repeat must not further change settings or duplicate the new registration.
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert json.loads(settings_path.read_text()) == settings


# ---------------------------------------------------------------------------
# Keyworded memories fire through the same hook (gptme/gptme#4868)
# ---------------------------------------------------------------------------


@pytest.fixture()
def memory_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace with no lessons and one keyworded memory."""
    from gptme.memory.schema import MemoryEntry

    (tmp_path / "gptme.toml").write_text("[agent]\nname = 'Test'\n")
    mem = tmp_path / "memory"
    mem.mkdir()
    (mem / "persist-transcripts.md").write_text(
        MemoryEntry(
            name="persist-transcripts",
            type="feedback",
            keywords=["no-session-persistence"],
            body="Never disable session persistence, even for one-shot calls.",
        ).to_markdown()
    )
    (mem / "ambient.md").write_text(
        MemoryEntry(name="ambient", body="no-session-persistence facts").to_markdown()
    )
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(mem))
    monkeypatch.setenv("GPTME_LESSONS_INCLUDE_MEMORIES", "true")
    # Memory-only assertions must not depend on the developer's user lessons.
    monkeypatch.setattr(cmd_hooks, "_user_lesson_dirs", lambda: [])
    return tmp_path


def _run_hook(runner: CliRunner, workspace: Path, event: str) -> dict:
    result = runner.invoke(
        main,
        ["hooks", "run", "--workspace", str(workspace)],
        input=event,
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


@pytest.mark.parametrize("event_type", ["UserPromptSubmit", "PreToolUse"])
def test_run_context_uses_claude_code_event_envelope(
    runner: CliRunner, memory_workspace: Path, event_type: str
) -> None:
    """Claude Code consumes context from hookSpecificOutput, not the top level."""
    event = _make_event(
        event_type=event_type,
        prompt="should we use no-session-persistence?",
        tool_name="SendMessage",
        tool_input={"message": "add --no-session-persistence"},
    )
    out = _run_hook(runner, memory_workspace, event)
    assert out["continue"] is True
    assert "additionalContext" not in out
    specific = out["hookSpecificOutput"]
    assert specific["hookEventName"] == event_type
    assert "Never disable session persistence" in specific["additionalContext"]


def test_run_injects_keyworded_memory_on_pending_tool_call(
    runner: CliRunner, memory_workspace: Path
) -> None:
    """The incident: a SendMessage carrying the flag triggers the memory pre-send."""
    event = _make_event(
        event_type="PreToolUse",
        tool_name="SendMessage",
        tool_input={
            "message": "add --no-session-persistence to both, looks safe",
        },
    )
    out = _run_hook(runner, memory_workspace, event)
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "Never disable session persistence" in context
    assert "ambient" not in context


def test_run_memory_in_nested_tool_arguments(
    runner: CliRunner, memory_workspace: Path
) -> None:
    event = _make_event(
        event_type="PreToolUse",
        tool_name="SendMessage",
        tool_input={"args": [{"text": "add --no-session-persistence"}, None, 3]},
    )
    out = _run_hook(runner, memory_workspace, event)
    assert (
        "Never disable session persistence"
        in out["hookSpecificOutput"]["additionalContext"]
    )


def test_run_injects_keyworded_memory_on_prompt_once_per_session(
    runner: CliRunner, memory_workspace: Path
) -> None:
    event = _make_event(prompt="should we use no-session-persistence here?")
    first = _run_hook(runner, memory_workspace, event)
    assert (
        "Never disable session persistence"
        in first["hookSpecificOutput"]["additionalContext"]
    )
    # Same session: already delivered, so the hook stays silent.
    assert _run_hook(runner, memory_workspace, event) == {"continue": True}


def test_run_memory_from_git_root_without_gptme_config(
    runner: CliRunner, memory_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Global hooks find the same project memories as memory save/match."""
    import subprocess

    (memory_workspace / "gptme.toml").unlink()
    subprocess.run(
        ["git", "init", str(memory_workspace)], check=True, capture_output=True
    )
    subdir = memory_workspace / "src"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
    monkeypatch.delenv("GPTME_WORKSPACE", raising=False)
    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    monkeypatch.setenv("HOME", str(memory_workspace / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(memory_workspace / "config"))
    result = runner.invoke(
        main,
        ["hooks", "run"],
        input=_make_event(prompt="add no-session-persistence?"),
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert (
        "Never disable session persistence"
        in out["hookSpecificOutput"]["additionalContext"]
    )


def test_run_memory_only_does_not_scan_lessons(
    runner: CliRunner, memory_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No lesson dirs means no default discovery, even when memories match."""
    (memory_workspace / "gptme.toml").write_text("[lessons]\ndirs = []\n")
    monkeypatch.setattr(cmd_hooks, "_user_lesson_dirs", lambda: [])
    scans: list[object] = []

    def unexpected_index(*args: object, **kwargs: object) -> None:
        scans.append(kwargs)
        raise AssertionError("Memory-only hooks must not construct a lesson index")

    monkeypatch.setattr("gptme.lessons.index.LessonIndex", unexpected_index)
    out = _run_hook(
        runner, memory_workspace, _make_event(prompt="add no-session-persistence?")
    )
    assert scans == []
    assert (
        "Never disable session persistence"
        in out["hookSpecificOutput"]["additionalContext"]
    )


def test_run_memory_opt_out(
    runner: CliRunner, memory_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_LESSONS_INCLUDE_MEMORIES", "false")
    event = _make_event(prompt="should we use no-session-persistence here?")
    assert _run_hook(runner, memory_workspace, event) == {"continue": True}


def test_run_memory_store_failure_is_silent(
    runner: CliRunner, memory_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("unreadable memory dir")

    monkeypatch.setattr("gptme.memory.MemoryStore.from_workspace", boom)
    event = _make_event(prompt="should we use no-session-persistence here?")
    out = _run_hook(runner, memory_workspace, event)
    assert out == {"continue": True}


def test_run_memory_and_lesson_together(
    runner: CliRunner, memory_workspace: Path
) -> None:
    lessons = memory_workspace / "lessons"
    lessons.mkdir()
    (memory_workspace / "gptme.toml").write_text(f'[lessons]\ndirs = ["{lessons}"]\n')
    (lessons / "persist.md").write_text(
        textwrap.dedent("""\
            ---
            match:
              keywords:
                - no-session-persistence
            status: active
            ---
            # Trajectory Persistence
            Never disable trajectories.
        """)
    )
    event = _make_event(prompt="add no-session-persistence?")
    ctx = _run_hook(runner, memory_workspace, event)["hookSpecificOutput"][
        "additionalContext"
    ]
    assert "Trajectory Persistence" in ctx
    assert "Never disable session persistence" in ctx


# ---------------------------------------------------------------------------
# CLAUDE_CONFIG_DIR policy for hooks install / status / uninstall
# ---------------------------------------------------------------------------


def test_global_hooks_respect_claude_config_dir(
    runner: CliRunner,
    workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir = tmp_path / "home"
    custom_dir = tmp_path / "custom-claude"
    monkeypatch.setattr(Path, "home", lambda: home_dir)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(custom_dir))

    install_res = runner.invoke(
        main, ["hooks", "install", "--workspace", str(workspace), "--global"]
    )
    assert install_res.exit_code == 0, install_res.output
    assert (custom_dir / "settings.json").exists()
    assert not (home_dir / ".claude" / "settings.json").exists()

    status_res = runner.invoke(main, ["hooks", "status", "--workspace", str(workspace)])
    assert status_res.exit_code == 0, status_res.output
    assert str(custom_dir / "settings.json") in status_res.output
    assert "✅ UserPromptSubmit" in status_res.output

    uninstall_res = runner.invoke(
        main, ["hooks", "uninstall", "--workspace", str(workspace), "--global"]
    )
    assert uninstall_res.exit_code == 0, uninstall_res.output
    settings = json.loads((custom_dir / "settings.json").read_text())
    assert not _is_hook_installed(settings.get("hooks", {}), "UserPromptSubmit")


def test_global_hooks_reject_invalid_claude_config_dir(
    runner: CliRunner,
    workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir = tmp_path / "home"
    default_settings = home_dir / ".claude" / "settings.json"
    default_settings.parent.mkdir(parents=True)
    default_settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "UserPromptSubmit": [
                        {
                            "hooks": [
                                {"type": "command", "command": "gptme-util hooks run"}
                            ]
                        }
                    ],
                    "PreToolUse": [
                        {
                            "matcher": "*",
                            "hooks": [
                                {"type": "command", "command": "gptme-util hooks run"}
                            ],
                        }
                    ],
                }
            }
        )
    )
    before = default_settings.read_text()

    monkeypatch.setattr(Path, "home", lambda: home_dir)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "relative/claude-dir")

    install_res = runner.invoke(
        main, ["hooks", "install", "--workspace", str(workspace), "--global"]
    )
    assert install_res.exit_code != 0
    assert default_settings.read_text() == before

    uninstall_res = runner.invoke(
        main, ["hooks", "uninstall", "--workspace", str(workspace), "--global"]
    )
    assert uninstall_res.exit_code != 0
    assert default_settings.read_text() == before

    status_res = runner.invoke(main, ["hooks", "status", "--workspace", str(workspace)])
    assert status_res.exit_code == 0, status_res.output
    assert str(default_settings) not in status_res.output
