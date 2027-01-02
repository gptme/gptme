"""Tests for the gptme memory write tool (cross-runtime memory store)."""

from contextvars import copy_context
from pathlib import Path

import pytest

from gptme.dirs import get_cc_memory_dir, get_cc_memory_file
from gptme.tools.base import ToolUse
from gptme.tools.memory import (
    _slugify,
    _update_memory_index,
    execute_memory,
    prepare_pending_memory,
    save_memory,
    tool,
)
from gptme.util.workspace import set_workspace_cwd


@pytest.fixture(autouse=True)
def cc_memory_fallback(
    no_memory_lessons: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the default CC fallback without touching the real home directory."""
    # The suite's isolation override takes precedence over CC after layered saves.
    # Remove it only here, after no_memory_lessons has installed it.
    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    monkeypatch.delenv("GPTME_AGENT_WORKSPACE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


class TestSlugify:
    def test_basic(self):
        assert _slugify("hello world") == "hello-world"

    def test_already_slug(self):
        assert _slugify("my-memory") == "my-memory"

    def test_uppercase(self):
        assert _slugify("My Memory Name") == "my-memory-name"

    def test_special_chars(self):
        assert _slugify("prefer short answers!") == "prefer-short-answers"

    def test_empty_falls_back(self):
        assert _slugify("") == "memory"

    def test_leading_trailing_dashes_stripped(self):
        assert _slugify("  --hello--  ") == "hello"


class TestUpdateMemoryIndex:
    def test_creates_index_when_missing(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        _update_memory_index(memory_dir, "test", "test.md", "A test memory")
        index = (memory_dir / "MEMORY.md").read_text()
        assert "- [test](test.md) — A test memory" in index

    def test_appends_new_entry(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        (memory_dir / "MEMORY.md").write_text(
            "# Persistent Memory\n\n- [old](old.md) — Old\n"
        )
        _update_memory_index(memory_dir, "new", "new.md", "New memory")
        index = (memory_dir / "MEMORY.md").read_text()
        assert "- [old](old.md)" in index
        assert "- [new](new.md) — New memory" in index

    def test_updates_existing_entry(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        (memory_dir / "MEMORY.md").write_text(
            "# Persistent Memory\n\n- [test](test.md) — Old description\n"
        )
        _update_memory_index(memory_dir, "test", "test.md", "Updated description")
        index = (memory_dir / "MEMORY.md").read_text()
        assert "Updated description" in index
        assert "Old description" not in index
        # Should not duplicate
        assert index.count("test.md") == 1


class TestSaveMemory:
    def test_creates_memory_file(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory("my-fact", "This is a fact about the project.", workspace=workspace)
        memory_dir = get_cc_memory_dir(workspace)
        assert (memory_dir / "my-fact.md").exists()

    def test_memory_file_has_frontmatter(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory(
            "my-fact", "Short description.\nBody text here.", workspace=workspace
        )
        memory_dir = get_cc_memory_dir(workspace)
        content = (memory_dir / "my-fact.md").read_text()
        assert "---" in content
        assert 'name: "my-fact"' in content
        assert "description:" in content
        assert "type: general" in content

    def test_first_line_is_description(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory(
            "pref",
            "User prefers short answers.\nMore detail here.",
            workspace=workspace,
        )
        memory_dir = get_cc_memory_dir(workspace)
        content = (memory_dir / "pref.md").read_text()
        assert 'description: "User prefers short answers."' in content
        assert "More detail here." in content

    def test_single_line_content(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory("one-liner", "Just this one line.", workspace=workspace)
        memory_dir = get_cc_memory_dir(workspace)
        content = (memory_dir / "one-liner.md").read_text()
        assert "Just this one line." in content

    def test_updates_memory_index(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory("fact-a", "First fact.", workspace=workspace)
        save_memory("fact-b", "Second fact.", workspace=workspace)
        memory_dir = get_cc_memory_dir(workspace)
        index = (memory_dir / "MEMORY.md").read_text()
        assert "fact-a" in index
        assert "fact-b" in index

    def test_overwrite_existing_memory(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory("my-fact", "First version.", workspace=workspace)
        save_memory("my-fact", "Second version.", workspace=workspace)
        memory_dir = get_cc_memory_dir(workspace)
        content = (memory_dir / "my-fact.md").read_text()
        assert "Second version." in content
        assert "First version." not in content

    def test_returns_file_path(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        path = save_memory("fact", "Some content.", workspace=workspace)
        assert path.endswith("fact.md")

    def test_slug_collision_produces_one_index_entry(self, tmp_path):
        """Distinct noncanonical names that normalise to the same slug are rejected without overwriting."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        # Both names slugify to "prefer-short-answers"
        save_memory("prefer short answers", "First version.", workspace=workspace)
        with pytest.raises(ValueError, match="already exists"):
            save_memory("prefer-short answers", "Second version.", workspace=workspace)
        memory_dir = get_cc_memory_dir(workspace)
        index = (memory_dir / "MEMORY.md").read_text()
        # Only one entry for the slug, not two
        assert index.count("prefer-short-answers.md") == 1
        # The original file content remains intact
        content = (memory_dir / "prefer-short-answers.md").read_text()
        assert "First version." in content
        # Updating via the canonical slug succeeds and keeps one index entry
        save_memory("prefer-short-answers", "Updated version.", workspace=workspace)
        assert (memory_dir / "MEMORY.md").read_text().count(
            "prefer-short-answers.md"
        ) == 1
        assert (
            "Updated version." in (memory_dir / "prefer-short-answers.md").read_text()
        )

    def test_index_uses_slug_not_raw_name(self, tmp_path):
        """The MEMORY.md index key is the slug, not the original name with spaces."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory("My Cool Fact", "Some detail.", workspace=workspace)
        memory_dir = get_cc_memory_dir(workspace)
        index = (memory_dir / "MEMORY.md").read_text()
        assert "my-cool-fact" in index
        # Raw name with spaces must not appear as the index key
        assert "[My Cool Fact]" not in index

    def test_name_slugified_in_filename(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory("My Cool Fact", "Content.", workspace=workspace)
        memory_dir = get_cc_memory_dir(workspace)
        assert (memory_dir / "my-cool-fact.md").exists()

    def test_memory_dir_created_if_missing(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        memory_dir = get_cc_memory_dir(workspace)
        assert not memory_dir.exists()
        save_memory("test", "Content.", workspace=workspace)
        assert memory_dir.exists()

    def test_memory_readable_by_cc_memory_file_path(self, tmp_path):
        """Memory saved by gptme is at the path CC expects to read."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        save_memory("shared-fact", "Shared fact content.", workspace=workspace)
        # The CC memory file should now exist (gptme already reads this in prompt_workspace)
        cc_file = get_cc_memory_file(workspace)
        assert cc_file.exists(), "MEMORY.md index not created at CC memory path"
        index_content = cc_file.read_text()
        assert "shared-fact" in index_content


class TestExecuteMemory:
    def test_yields_success_message(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        workspace = tmp_path / "ws"
        workspace.mkdir()

        # Patch get_workspace to return our tmp workspace
        import gptme.tools.memory as mem_module

        monkeypatch.setattr(mem_module, "get_workspace", lambda: workspace)

        messages = list(execute_memory("Test content.", ["test-mem"], None))
        # One line in the chat: the question is for the confirmation (gptme/gptme#8327).
        assert len(messages) == 1
        assert "saved (scope: cc)" in messages[0].content
        assert "test-mem.md" in messages[0].content

    def test_error_on_no_args(self):
        messages = list(execute_memory("content", [], None))
        assert len(messages) == 1
        assert "error" in messages[0].content.lower()

    def test_error_on_empty_content(self):
        messages = list(execute_memory("", ["name"], None))
        assert len(messages) == 1
        assert "empty" in messages[0].content.lower()

    def test_error_on_none_content(self):
        messages = list(execute_memory(None, ["name"], None))
        assert len(messages) == 1
        assert "empty" in messages[0].content.lower()

    def test_positional_type_writes_frontmatter(self, tmp_path, monkeypatch):
        import gptme.tools.memory as mem_module
        from gptme.memory import parse_entry

        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        messages = list(
            execute_memory("User prefers short answers.", ["pref", "--type", "user"])
        )
        assert "saved" in messages[-1].content.lower()
        path = messages[-1].content.split("`")[1]
        entry = parse_entry(Path(path))
        assert entry.type == "user"
        assert entry.description == "User prefers short answers."

    def test_kwargs_type_writes_frontmatter(self, tmp_path, monkeypatch):
        import gptme.tools.memory as mem_module
        from gptme.memory import parse_entry

        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        messages = list(
            execute_memory(
                None,
                None,
                {
                    "name": "stage-explicit-paths",
                    "content": "Stage explicit paths, not git add -A.",
                    "type": "feedback",
                },
            )
        )
        path = messages[-1].content.split("`")[1]
        assert parse_entry(Path(path)).type == "feedback"

    def test_type_and_scope_flags_in_either_order(self, tmp_path, monkeypatch):
        import gptme.tools.memory as mem_module
        from gptme.memory import parse_entry

        monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path))
        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        messages = list(
            execute_memory(
                "Project uses uv, not pip.",
                ["build", "--type", "project", "--scope", "explicit"],
            )
        )
        path = messages[-1].content.split("`")[1]
        entry = parse_entry(Path(path))
        assert entry.type == "project"
        assert Path(path).parent == tmp_path

    def test_equals_form_type_flag_writes_frontmatter(self, tmp_path, monkeypatch):
        import gptme.tools.memory as mem_module
        from gptme.memory import parse_entry

        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        messages = list(
            execute_memory("User prefers short answers.", ["pref", "--type=user"])
        )
        path = messages[-1].content.split("`")[1]
        assert Path(path).name == "pref.md"
        assert parse_entry(Path(path)).type == "user"

    @pytest.mark.parametrize(
        "args", [["pref", "--type="], ["pref", "--type=user", "--type", "user"]]
    )
    def test_bad_equals_form_errors_without_writing(self, tmp_path, monkeypatch, args):
        import gptme.tools.memory as mem_module

        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        messages = list(execute_memory("Nope.", args))
        assert len(messages) == 1
        assert "error" in messages[0].content.lower()
        assert list(tmp_path.rglob("*.md")) == []

    def test_invalid_type_errors_without_writing(self, tmp_path, monkeypatch):
        import gptme.tools.memory as mem_module

        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        messages = list(execute_memory("Nope.", ["pref", "--type", "secret"]))
        assert len(messages) == 1
        assert "error" in messages[0].content.lower()
        assert "secret" in messages[0].content
        assert list(tmp_path.rglob("*.md")) == []


class TestMemoryTypeGuidance:
    def test_tool_exposes_type_parameter(self):
        names = [p.name for p in tool.parameters]
        assert "type" in names
        type_param = next(p for p in tool.parameters if p.name == "type")
        assert type_param.enum == [
            "user",
            "feedback",
            "project",
            "reference",
            "general",
        ]

    def test_instructions_cover_remember_skip_and_types(self):
        text = tool.instructions.lower()
        assert "remember" in text
        assert "skip" in text or "do not save" in text
        for kind in ("user", "feedback", "project", "reference"):
            assert kind in text

    @pytest.mark.parametrize(
        "guidance",
        [
            "same name and scope",
            "gptme-util memory show",
            "leave a dropped fact out without a remark",
            "never patch/edit the note file: memory.md keeps the old line",
            "memory delete",
        ],
    )
    def test_instructions_say_how_to_take_one_fact_out(self, guidance):
        """Patching the note alone leaves the fact in MEMORY.md (#7665)."""
        text = " ".join(tool.instructions.lower().split())
        assert guidance in text

    @pytest.mark.parametrize("scope", ["project", "cc", "user"])
    @pytest.mark.parametrize("native", [False, True])
    def test_saving_again_under_the_same_name_updates_the_index_line(
        self, tmp_path, monkeypatch, scope, native
    ):
        import gptme.tools.memory as mem_module
        from gptme.memory import MemoryStore

        (tmp_path / "memory").mkdir()
        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        store = MemoryStore.from_workspace(tmp_path)
        root = store.root(scope).path

        def save(content):
            if native:
                messages = list(
                    execute_memory(
                        None,
                        None,
                        {"name": "diet", "content": content, "scope": scope},
                    )
                )
            else:
                messages = list(execute_memory(content, ["diet", "--scope", scope]))
            assert "saved" in messages[-1].content.lower()

        save("User is vegetarian and allergic to walnuts\nCooks for three.")
        assert "walnut" in (root / "MEMORY.md").read_text()

        save("User is vegetarian\nCooks for three.")
        assert "walnut" not in (root / "MEMORY.md").read_text()
        assert "walnut" not in (root / "diet.md").read_text()
        assert "Cooks for three." in (root / "diet.md").read_text()
        assert (root / "MEMORY.md").read_text().count("diet.md") == 1
        for other in store.roots:
            if other.path != root:
                assert not (other.path / "diet.md").exists()


class TestConfirmationText:
    @pytest.mark.parametrize(
        "char", ["\x1b[2K", "\r", "\n", "\x9b", "\u202e", "\u200b"]
    )
    def test_save_prompt_escapes_disguising_characters(
        self, tmp_path, monkeypatch, char
    ):
        import gptme.tools.memory as mem_module

        monkeypatch.setattr(mem_module, "get_workspace", lambda: tmp_path)
        name = f"note{char}(scope: user)"

        prepared = prepare_pending_memory(ToolUse("memory", [name], "body"), tmp_path)
        messages = list(execute_memory("body", [name]))

        assert prepared.confirmation_header is not None
        for text in [prepared.confirmation_header, *(m.content for m in messages)]:
            assert not any(c in text for c in char if not c.isprintable())

    def test_save_prompt_distinguishes_a_typed_escape_from_the_character(self):
        from gptme.tools.memory import _save_prompt

        target = Path("/mem/x.md")
        shown = {
            _save_prompt(n, "user", target)
            for n in ("keep\\u202etxt", "keep\u202etxt", "keep\\\u202etxt")
        }
        assert len(shown) == 3


class TestToolSpec:
    def test_tool_name(self):
        assert tool.name == "memory"

    def test_tool_block_types(self):
        assert "memory" in tool.block_types

    def test_tool_has_instructions(self):
        assert len(tool.instructions) > 0

    def test_tool_has_execute(self):
        assert tool.execute is not None


def test_a_server_chat_saves_in_its_own_workspace(tmp_path, monkeypatch):
    """The server's start folder is not the chat's; ``get_workspace`` returns it."""
    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    server = tmp_path / "server"
    chat = tmp_path / "logs" / "a-chat" / "workspace"
    server.mkdir()
    chat.mkdir(parents=True)
    monkeypatch.chdir(server)

    def save() -> list:
        set_workspace_cwd(str(chat))
        return list(execute_memory("Dates as 24.12.2026.", ["dates", "--scope", "cc"]))

    messages = copy_context().run(save)
    assert "saved (scope: cc)" in messages[-1].content
    assert (get_cc_memory_dir(chat) / "dates.md").exists()
    assert not get_cc_memory_dir(server).exists()

    # without a chosen folder there is no project to save for, and it says so
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    messages = copy_context().run(save)
    assert "available: user" in messages[-1].content
    assert "Save with scope user" in messages[-1].content

    # the advice is left out where that scope is not offered
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path / "notes"))
    messages = copy_context().run(save)
    assert "available: explicit" in messages[-1].content
    assert "Save with scope user" not in messages[-1].content


def test_chats_inside_a_repo_do_not_share_its_scope(tmp_path, monkeypatch):
    """With ``~`` in git, every chat without a folder has it as project root."""
    from gptme.memory.roots import resolve_roots

    (tmp_path / ".git").mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    chat = tmp_path / "logs" / "a-chat" / "workspace"
    project = tmp_path / "project"
    for folder in (chat, project):
        folder.mkdir(parents=True)
    env = {"HOME": str(tmp_path)}
    assert [r.scope for r in resolve_roots(chat, env=env)] == ["user"]
    assert [r.scope for r in resolve_roots(project, env=env)] == ["cc", "user"]


def test_a_wrong_scope_names_the_scope_that_has_the_memory(tmp_path, monkeypatch):
    """Models guess ``explicit``; without the right scope they gave up (#7665)."""
    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(
        "gptme.memory.roots.get_config_dir", lambda: tmp_path / "config" / "gptme"
    )
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    save_memory("diet", "Allergic to walnuts.", workspace, scope="user")

    def error(name: str) -> str:
        return list(execute_memory("Eats all.", [name, "--scope", "explicit"]))[
            -1
        ].content

    assert "no memory root for scope 'explicit'" in error("diet")
    assert "'diet' is saved in scope user" in error("diet")
    assert "is saved in" not in error("unknown")


def test_save_over_a_memory_says_so_before_and_after(tmp_path, monkeypatch):
    """A name already in use loses its earlier text, so neither line may read as new."""
    from gptme.hooks.confirm import ConfirmationResult
    from gptme.tools.base import ToolUse
    from gptme.tools.memory import prepare_pending_memory

    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path))
    asked: list[str] = []

    def answer(**kwargs):
        asked.append(kwargs["preview_header"])
        return ConfirmationResult.confirm()

    monkeypatch.setattr("gptme.hooks.get_confirmation", answer)
    first = "Deploy key lives in vault A\n\nAsk Anna."
    results = [
        next(execute_memory(text, ["notes"], None)).content
        for text in (first, "Erik prefers tabs")
    ]

    target = tmp_path / "notes.md"
    assert asked == [
        f"Save memory 'notes' (scope: explicit) to `{target}`?",
        f"Replace memory 'notes' (scope: explicit) at `{target}`? "
        "It now says: Deploy key lives in vault A",
    ]
    assert results == [
        f"Memory 'notes' saved (scope: explicit) to `{target}`.",
        f"Memory 'notes' saved (scope: explicit) to `{target}` (overwritten).",
    ]
    # The server builds its approval card before the tool runs.
    header = prepare_pending_memory(
        ToolUse("memory", ["notes"], "new"), tmp_path
    ).confirmation_header
    assert header is not None
    assert header.endswith("It now says: Erik prefers tabs")


def test_save_over_an_unreadable_file_still_asks(tmp_path):
    from gptme.tools.memory import _save_prompt

    target = tmp_path / "notes.md"
    target.write_bytes(b"\xff\xfe broken")
    assert (
        _save_prompt("notes", "user", target)
        == f"Replace memory 'notes' (scope: user) at `{target}`?"
    )


@pytest.mark.parametrize("text", ["word " * 200, "長" * 900])
def test_replace_question_escapes_and_shortens_the_earlier_text(tmp_path, text):
    from gptme.memory import MemoryRoot, MemoryStore
    from gptme.tools.memory import _save_prompt

    store = MemoryStore([MemoryRoot("user", tmp_path)])
    target = store.save("notes", "a\u202eb " + text, "body", scope="user")
    prompt = _save_prompt("notes", "user", target)
    assert "\u202e" not in prompt
    assert prompt.endswith("…")
    assert text[:50] in prompt
    assert len(prompt) < 300 + len(str(target))


def test_a_save_that_will_be_refused_is_not_asked_about(tmp_path, monkeypatch):
    """Two names with one slug: the store refuses, so there is nothing to approve."""
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path))
    list(execute_memory("First version", ["prefer short-answers"], None))

    def must_not_ask(**kwargs):
        raise AssertionError(kwargs["preview_header"])

    monkeypatch.setattr("gptme.hooks.get_confirmation", must_not_ask)
    (message,) = execute_memory("Other", ["prefer-short answers"], None)
    assert message.content.startswith("Error saving memory 'prefer-short answers'")
    assert "already exists" in message.content
    assert "First version" in (tmp_path / "prefer-short-answers.md").read_text()
