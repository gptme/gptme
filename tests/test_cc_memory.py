"""Tests for Claude Code memory integration in gptme workspace context."""

import json
import re
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.dirs import _claude_project_dirname, get_cc_memory_dir, get_cc_memory_file
from gptme.memory import MemoryRoot, MemoryStore
from gptme.memory.roots import MemoryLookupError, resolve_roots


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """A developer's own ~/.claude/settings.json must not steer these tests."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("GPTME_AGENT_WORKSPACE", raising=False)
    monkeypatch.setattr("gptme.dirs._warned_claude_config_dirs", set(), raising=False)


class TestClaudeProjectDirname:
    """Tests for _claude_project_dirname (CC's cwd → project-dir encoding).

    Expected values cross-checked against Claude Code's own implementation
    (cli.js, v2.1.239): sanitize = s.replace(/[^a-zA-Z0-9]/g, "-"), with a
    truncate-to-200 + base36-hash fallback for overlong names.

    The hash suffixes below were produced by running CC's own functions in
    Node; regenerate with (charCodeAt is per UTF-16 unit, like CC)::

        node -e 'const wv=e=>e.replace(/[^a-zA-Z0-9]/g,"-");
          const y9t=e=>{let t=0;for(let r=0;r<e.length;r++)t=(t<<5)-t+e.charCodeAt(r)|0;
            return Math.abs(t).toString(36)};
          const pL=e=>{const t=wv(e);return t.length<=200?t:t.slice(0,200)+"-"+y9t(e)};
          console.log(pL(process.argv[1]))' "<path>"
    """

    def test_posix_path(self):
        assert _claude_project_dirname("/home/user/myproject") == "-home-user-myproject"

    def test_empty_path(self):
        # struct.unpack("<0H", b"") -> (); no units -> empty dirname (matches JS)
        assert _claude_project_dirname("") == ""

    def test_windows_path(self):
        assert (
            _claude_project_dirname("C:\\Users\\user\\project")
            == "C--Users-user-project"
        )

    def test_underscores_dots_spaces(self):
        assert (
            _claude_project_dirname("/home/user/my_project.v2 backup")
            == "-home-user-my-project-v2-backup"
        )

    def test_runs_not_collapsed(self):
        # C:\ -> "C" + ":" + "\" -> "C--"
        assert _claude_project_dirname("C:\\").startswith("C--")
        assert _claude_project_dirname("/a/./b") == "-a---b"

    def test_non_ascii_becomes_dashes(self):
        # BMP non-alphanumeric -> one dash per code unit
        assert _claude_project_dirname("/tmp/café") == "-tmp-caf-"

    def test_astral_char_is_two_dashes(self):
        # CC runs on JS: an astral char is two UTF-16 code units, so it
        # sanitizes to "--" and counts as length 2. Node reference:
        # "/home/user/\U0001F600/proj" -> "-home-user----proj"
        assert (
            _claude_project_dirname("/home/user/\U0001f600/proj")
            == "-home-user----proj"
        )

    def test_overlong_path_truncated_and_hashed(self):
        path = "/" + "a_very/deep.path " * 30 + "end"
        result = _claude_project_dirname(path)
        # CC: slice(0, 200) + "-" + hash; node reference gives hash "xs0et0"
        assert len(result) == 207
        assert result.endswith("-xs0et0")
        assert result[:200] == re.sub(r"[^a-zA-Z0-9]", "-", path)[:200]

    def test_overlong_path_with_astral_char(self):
        # Node reference: "/a/🚀🚀/b" + "y"*210 -> hash "jga4eu"
        path = "/a/\U0001f680\U0001f680/b" + "y" * 210
        result = _claude_project_dirname(path)
        assert result.endswith("-jga4eu")
        assert result[:200].startswith("-a------b")


class TestGetCcMemoryDir:
    """Tests for get_cc_memory_dir."""

    def test_path_formula(self, tmp_path):
        """CC memory dir uses workspace path with slashes replaced by dashes."""
        workspace = Path("/home/user/myproject")
        cc_dir = get_cc_memory_dir(workspace)
        assert (
            cc_dir
            == Path.home() / ".claude" / "projects" / "-home-user-myproject" / "memory"
        )

    def test_non_alphanumeric_replaced(self):
        """Every non-alphanumeric char is replaced by a dash, matching CC's encoding.

        CC encodes the cwd as ``cwd.replace(/[^a-zA-Z0-9]/g, '-')``, so
        underscores, dots and spaces must map to dashes too — not just path
        separators. e.g. ``/home/user/my_project`` → ``-home-user-my-project``.
        Patched resolve() keeps this independent of the host OS.
        """

        class _Resolved:
            def __str__(self):
                return "/home/user/my_project.v2 backup"

        with patch.object(Path, "resolve", return_value=_Resolved()):
            hash_part = get_cc_memory_dir(Path("/irrelevant")).parent.name
        assert hash_part == "-home-user-my-project-v2-backup"

    def test_nested_workspace(self, tmp_path):
        """Deeper workspace paths produce correct hash."""
        workspace = Path("/home/alice/code/myorg/myrepo")
        cc_dir = get_cc_memory_dir(workspace)
        expected_hash = "-home-alice-code-myorg-myrepo"
        assert cc_dir.name == "memory"
        assert cc_dir.parent.name == expected_hash

    def test_resolves_workspace(self, tmp_path):
        """Workspace is resolved to absolute before hashing."""
        # tmp_path is already absolute; create a symlink to test resolve
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link_dir = tmp_path / "link"
        link_dir.symlink_to(real_dir)
        cc_dir_real = get_cc_memory_dir(real_dir)
        cc_dir_link = get_cc_memory_dir(link_dir)
        # Both should resolve to the same hash
        assert cc_dir_real == cc_dir_link

    def test_windows_backslashes_replaced(self):
        """Windows-style backslashes in resolved path strings are normalised to dashes.

        On Windows, str(Path.resolve()) returns backslash separators. The function
        must replace them so the resulting hash component contains no backslashes.
        """

        class _WindowsPath:
            def __str__(self):
                return "C:\\Users\\user\\myproject"

        workspace = Path("/irrelevant")
        with patch.object(Path, "resolve", return_value=_WindowsPath()):
            cc_dir = get_cc_memory_dir(workspace)

        hash_part = cc_dir.parent.name  # the workspace_hash component
        assert "\\" not in hash_part
        assert ":" not in hash_part
        assert hash_part == "C--Users-user-myproject"

    def test_path_collision_documented(self):
        """Paths differing only by dash-vs-separator produce the same hash (CC's design).

        e.g. /a/b, /a-b and /a_b all map to '-a-b'. This is an inherent property
        of CC's own encoding (every non-alphanumeric char → dash); gptme
        replicates it faithfully.
        """
        ws_slash = Path("/home/user/a/b")
        ws_dash = Path("/home/user/a-b")
        ws_underscore = Path("/home/user/a_b")
        assert get_cc_memory_dir(ws_slash) == get_cc_memory_dir(ws_dash)
        assert get_cc_memory_dir(ws_slash) == get_cc_memory_dir(ws_underscore)

    def test_linked_worktree_shares_main_checkout_dir(self, tmp_path):
        """Registered linked worktrees encode the main checkout, matching CC."""
        main = tmp_path / "main"
        linked = tmp_path / "linked"
        git_dir = main / ".git" / "worktrees" / "linked"
        git_dir.mkdir(parents=True)
        (git_dir / "commondir").write_text("../..\n")
        (git_dir / "gitdir").write_text("../../../../linked/.git\n")
        linked.mkdir()
        (linked / ".git").write_text("gitdir: ../main/.git/worktrees/linked\n")
        assert get_cc_memory_dir(linked) == get_cc_memory_dir(main)

        # and so does a subfolder of the worktree
        (linked / "src").mkdir()
        assert get_cc_memory_dir(linked / "src") == get_cc_memory_dir(main)

    def test_subfolder_shares_the_repository_dir(self, tmp_path):
        """Subfolders of one repository share its memories, matching CC."""
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        nested = repo / "pkg" / "src"
        nested.mkdir(parents=True)
        assert get_cc_memory_dir(nested) == get_cc_memory_dir(repo)

    def test_subfolder_outside_a_repository_keeps_its_own_dir(self, tmp_path):
        nested = tmp_path / "plain" / "sub"
        nested.mkdir(parents=True)
        assert get_cc_memory_dir(nested) != get_cc_memory_dir(nested.parent)

    def test_the_next_chat_in_a_subfolder_reads_what_was_saved(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
        from gptme.prompts.workspace import prompt_workspace

        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        nested = repo / "src"
        nested.mkdir()
        MemoryStore.from_workspace(repo).save("deploy", "Never on Fridays.")
        prompt = "".join(m.content for m in prompt_workspace(nested))
        assert "Never on Fridays." in prompt

    def test_a_chats_own_folder_offers_only_the_user_scope(self, tmp_path, monkeypatch):
        """A note saved for one chat's folder would never be read again."""
        monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
        monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
        own = tmp_path / "logs" / "2026-12-29-a-chat" / "workspace"
        own.mkdir(parents=True)
        store = MemoryStore.from_workspace(own)
        assert [r.scope for r in store.roots] == ["user"]
        with pytest.raises(MemoryLookupError, match=r"available: user"):
            store.save("dates", "Write dates as 24.12.2026.")

        # nor does a repository cloned into it, while a project that only lies
        # somewhere under the logs keeps its memories
        (own / "clone" / ".git").mkdir(parents=True)
        (own / "clone" / "src").mkdir()
        assert [r.scope for r in resolve_roots(own / "clone" / "src")] == ["user"]
        notes = tmp_path / "logs" / "notes"
        notes.mkdir()
        assert [r.scope for r in resolve_roots(notes)] == ["cc", "user"]

        # one directory for everything is read by other chats too
        settings = Path.home() / ".claude" / "settings.json"
        settings.parent.mkdir(parents=True)
        settings.write_text(json.dumps({"autoMemoryDirectory": "~/notes"}))
        assert [r.scope for r in resolve_roots(own)] == ["cc", "user"]
        settings.unlink()

        # a chosen folder is linked from there and keeps its own memories
        project = tmp_path / "project"
        project.mkdir()
        chosen = tmp_path / "logs" / "2026-12-29-other" / "workspace"
        chosen.parent.mkdir()
        chosen.symlink_to(project)
        assert [r.scope for r in resolve_roots(chosen)] == ["cc", "user"]

    def test_an_unusable_logs_home_does_not_break_memory(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
        monkeypatch.setenv("GPTME_LOGS_HOME", "~no-such-user-here/logs")
        assert [r.scope for r in resolve_roots(tmp_path)] == ["cc", "user"]


class TestGetCcMemoryFile:
    """Tests for get_cc_memory_file."""

    def test_returns_memory_md(self):
        """Returns MEMORY.md inside the CC memory dir."""
        workspace = Path("/home/user/myproject")
        cc_file = get_cc_memory_file(workspace)
        assert cc_file.name == "MEMORY.md"
        assert cc_file.parent == get_cc_memory_dir(workspace)


def _make_entry(
    memory_dir: Path, name: str, description: str, body: str = "", type: str = "project"
) -> Path:
    """Write a minimal CC-compatible memory entry file and return its path."""
    slug = name.replace(" ", "-").lower()
    path = memory_dir / f"{slug}.md"
    content = textwrap.dedent(f"""\
        ---
        name: {slug}
        description: "{description}"
        metadata:
          type: {type}
        ---

        {body or description}
    """)
    path.write_text(content)
    return path


def _common_patches(mock_roots=None):
    """Return context manager stack for workspace prompt unit tests.

    Patches out external I/O (git, config) and optionally mocks resolve_roots
    to return a controlled set of MemoryRoot objects.
    """
    patches = [
        patch("gptme.prompts.workspace.get_config"),
        patch("gptme.prompts.workspace.get_project_config", return_value=None),
        patch("gptme.prompts.workspace.get_tree_output", return_value=None),
        patch("gptme.prompts.workspace._get_git_status", return_value=None),
        patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
    ]
    if mock_roots is not None:
        patches.insert(
            0, patch("gptme.prompts.workspace.resolve_roots", return_value=mock_roots)
        )
    return patches


class TestCcMemoryInWorkspacePrompt:
    """Tests for layered memory loading in prompt_workspace (gptme/gptme#3625)."""

    def test_loads_cc_memory_when_present(self, tmp_path):
        """CC-scoped memory entries are included in workspace context."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "cc_memory"
        memory_dir.mkdir()
        _make_entry(memory_dir, "key-insight", "Key insight about this project")

        cc_root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[cc_root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" in combined
        assert "key-insight" in combined

    def test_loads_from_project_memory_dir(self, tmp_path):
        """Project-scoped memory/ entries are auto-loaded into workspace context.

        This is the core feature of #3625: memories written by any harness to
        the project memory/ dir become visible in the next gptme session.
        """
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = workspace / "memory"
        memory_dir.mkdir()
        _make_entry(memory_dir, "project-fact", "A key project fact", type="project")

        project_root = MemoryRoot("project", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[project_root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" in combined
        assert "project-fact" in combined

    def test_cross_harness_both_roots_visible(self, tmp_path):
        """Memories from project and CC roots both appear in a single session.

        This verifies the cross-harness round-trip: CC writes to cc root, gptme
        writes to project root, both are visible in a subsequent gptme session.
        """
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()

        # Simulate CC writing to its root
        cc_dir = tmp_path / "cc_root"
        cc_dir.mkdir()
        _make_entry(cc_dir, "cc-fact", "Written by Claude Code", type="feedback")

        # Simulate gptme writing to project root
        proj_dir = workspace / "memory"
        proj_dir.mkdir()
        _make_entry(proj_dir, "gptme-fact", "Written by gptme", type="project")

        roots = [MemoryRoot("project", proj_dir), MemoryRoot("cc", cc_dir)]

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=roots),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" in combined
        # Both harnesses' entries are present
        assert "cc-fact" in combined
        assert "gptme-fact" in combined

    def test_mixed_roots_entry_files_and_legacy_memory_md(self, tmp_path):
        """A root with per-entry files and a root with only MEMORY.md are both shown.

        Regression test: before the per-root fallback, when any root had entry
        files the combined `entries` list was non-empty and the else-branch
        (MEMORY.md fallback) was skipped entirely, silently dropping the legacy
        root's content. The fix evaluates each root independently.
        """
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()

        # Root A: modern per-entry files (e.g. gptme project root)
        proj_dir = workspace / "memory"
        proj_dir.mkdir()
        _make_entry(proj_dir, "gptme-fact", "Written by gptme", type="project")

        # Root B: legacy CC root with only MEMORY.md, no individual entry files
        cc_dir = tmp_path / "cc_root"
        cc_dir.mkdir()
        (cc_dir / "MEMORY.md").write_text(
            "# Persistent Memory\n\n- [legacy-note](legacy-note.md) — CC legacy memory\n"
        )

        roots = [MemoryRoot("project", proj_dir), MemoryRoot("cc", cc_dir)]

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=roots),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" in combined
        # Per-entry root content is present
        assert "gptme-fact" in combined
        # Legacy MEMORY.md root content is also present — not dropped
        assert "legacy-note" in combined or "CC legacy memory" in combined

    def test_mixed_root_entries_and_memory_md_both_shown(self, tmp_path):
        """An unmanaged MEMORY.md and entries missing from it are both shown."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()

        # A single cc root that has BOTH per-entry files (gptme-written) AND a
        # MEMORY.md (Claude Code-written content not yet represented as entries).
        cc_dir = tmp_path / "cc_root"
        cc_dir.mkdir()
        _make_entry(cc_dir, "gptme-fact", "A gptme-written entry", type="user")
        # Simulate CC writing its own memories to MEMORY.md in the same directory
        (cc_dir / "MEMORY.md").write_text(
            "# Persistent Memory\n\n- [cc-note](cc-note.md) — CC-written memory note\n"
        )

        cc_root = MemoryRoot("cc", cc_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[cc_root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" in combined
        # gptme entries are visible
        assert "gptme-fact" in combined
        # CC-written MEMORY.md content is also visible — not silently dropped
        assert "cc-note" in combined or "CC-written memory note" in combined

    def test_unmanaged_memory_md_does_not_duplicate_entry_pointers(self, tmp_path):
        """Equivalent relative links keep an unmanaged pointer authoritative."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        for name in (
            "plain",
            "dot-relative",
            "angled",
            "anchored",
            "subdirectory",
            "external",
            "missing",
        ):
            _make_entry(memory_dir, name, f"Entry {name}", type="user")
        (memory_dir / "MEMORY.md").write_text(
            "# Persistent Memory\n\n"
            "- [plain](plain.md) — plain link\n"
            "- [dot](./dot-relative.md) — dot-relative link\n"
            "- [angle](<angled.md>) — angle-delimited link\n"
            "- [anchor](anchored.md#detail) — link with an anchor\n"
            "- [nested](nested/subdirectory.md) — different file in a subdirectory\n"
            "- [external](https://example.com/external.md) — unrelated URL\n"
            "\nOperator guidance that is not represented by an entry.\n"
        )
        root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        generated_index = combined.rsplit("# Persistent Memory", 1)[-1]
        for name in ("plain", "dot-relative", "angled", "anchored"):
            assert f"]({name}.md)" not in generated_index
        # The URL does not point at the local entry despite sharing its basename:
        # both the external URL and a generated local pointer must be present.
        assert "nested/subdirectory.md" in combined
        assert "](subdirectory.md)" in generated_index
        assert combined.count("subdirectory.md") == 2
        assert "https://example.com/external.md" in combined
        assert "](external.md)" in generated_index
        assert combined.count("external.md") == 2
        assert "](missing.md)" in generated_index
        assert "Operator guidance" in combined

    def test_parenthesized_markdown_target_does_not_hide_local_entry(self, tmp_path):
        """A partial parse of a complex target must not suppress an entry."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        _make_entry(memory_dir, "a-b", "Local entry", type="user")
        (memory_dir / "MEMORY.md").write_text(
            "- [complex](<a(b).md>) — unrelated complex Markdown target\n"
        )
        root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "<a(b).md>" in combined
        assert "](a-b.md)" in combined

    def test_truncated_unmanaged_index_does_not_append_duplicate_pointers(
        self, tmp_path
    ):
        """A partial compatibility index consumes the remaining root budget."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        _make_entry(memory_dir, "linked-late", "Entry linked late", type="user")
        (memory_dir / "MEMORY.md").write_text(
            "legacy content that fills most of the budget\n- [late](linked-late.md)\n"
        )
        root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
            patch("gptme.prompts.workspace._MEMORY_BUDGET_BYTES", 50),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "legacy content" in combined
        assert "[late](linked-late.md)" not in combined
        assert combined.count("linked-late.md") == 0
        memory_message = next(
            message
            for message in messages
            if message.content.startswith("## Persistent Memory")
        )
        payload = memory_message.content.split("):\n\n", 1)[1]
        assert len(payload.encode("utf-8")) <= 50
        # A correction has to be saved to the scope the memory came from.
        assert ", scope: " in memory_message.content.split("):\n\n", 1)[0]

    def test_no_memory_when_no_roots_exist(self, tmp_path):
        """No memory message is emitted when no memory roots have files."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        # No roots — resolve_roots returns empty list

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" not in combined

    def test_skips_memory_when_include_user_context_false(self, tmp_path):
        """Layered memory is not loaded when include_user_context=False (e.g. eval mode)."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        _make_entry(memory_dir, "some-fact", "Some insight")
        root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=False,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" not in combined

    def test_falls_back_to_memory_md_when_no_entry_files(self, tmp_path):
        """A CC root with only MEMORY.md (no individual entry files) still shows
        its content via the legacy fallback path.

        Regression test: the layered-store path (MemoryStore.entries()) skips
        MEMORY.md by design; without the fallback, existing CC memories written
        by older harnesses or hand-authored indexes are silently dropped.
        """
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        # Only MEMORY.md — no individual entry files (legacy CC format)
        (memory_dir / "MEMORY.md").write_text(
            "# Persistent Memory\n\n- [my-note](my-note.md) — a legacy memory\n"
        )

        root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" in combined
        assert "legacy memory" in combined

    def test_skips_dir_with_empty_memory_md(self, tmp_path):
        """A memory dir whose MEMORY.md contains only whitespace produces no output."""
        from gptme.prompts.workspace import prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        # Blank MEMORY.md and no individual entry files
        (memory_dir / "MEMORY.md").write_text("\n\n")

        root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        combined = "\n".join(m.content for m in messages)
        assert "Persistent Memory" not in combined

    def test_budget_limits_injected_content(self, tmp_path):
        """render_index budget caps the memory block to _MEMORY_BUDGET_BYTES."""
        from gptme.prompts.workspace import _MEMORY_BUDGET_BYTES, prompt_workspace

        workspace = tmp_path / "myproject"
        workspace.mkdir()
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()

        # The rendered index contains descriptions, not bodies. Make their combined
        # size exceed the 64 KB cap so the omission path must execute.
        long_desc = "x" * 4000
        for i in range(20):
            _make_entry(
                memory_dir,
                f"big-entry-{i:02d}",
                long_desc,
                body="",
            )

        root = MemoryRoot("cc", memory_dir)

        with (
            patch("gptme.prompts.workspace.resolve_roots", return_value=[root]),
            patch("gptme.prompts.workspace.get_config") as mock_config,
            patch("gptme.prompts.workspace.get_project_config", return_value=None),
            patch("gptme.prompts.workspace.get_tree_output", return_value=None),
            patch("gptme.prompts.workspace._get_git_status", return_value=None),
            patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        ):
            mock_config.return_value.user = None
            messages = list(
                prompt_workspace(
                    workspace=workspace,
                    include_user_context=True,
                    include_context_cmd=False,
                )
            )

        memory_msgs = [m for m in messages if "Persistent Memory" in m.content]
        assert len(memory_msgs) == 1
        # The rendered index (not individual entries) is included — it should be bounded,
        # and the omission marker proves this is not a trivially undersized fixture.
        injected_bytes = len(memory_msgs[0].content.encode("utf-8"))
        assert "omitted" in memory_msgs[0].content.lower()
        assert injected_bytes <= _MEMORY_BUDGET_BYTES + 512  # header overhead allowed


class TestAutoMemoryDirectory:
    """``autoMemoryDirectory``: CC's user-set memory location (gptme/gptme#5675).

    gptme accepts user settings only: even settings.local.json can arrive in a
    clone or archive, so neither project settings file may redirect memory.
    """

    def _workspace(self, tmp_path):
        ws = tmp_path / "proj"
        (ws / ".git").mkdir(parents=True)
        return ws

    def _write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_user_setting_replaces_the_default_path(self, tmp_path):
        ws = self._workspace(tmp_path)
        custom = tmp_path / "elsewhere"
        self._write(
            Path.home() / ".claude" / "settings.json",
            {"autoMemoryDirectory": str(custom)},
        )
        assert get_cc_memory_dir(ws) == custom
        assert get_cc_memory_file(ws) == custom / "MEMORY.md"

    def test_tilde_expands(self, tmp_path):
        ws = self._workspace(tmp_path)
        self._write(
            Path.home() / ".claude" / "settings.json",
            {"autoMemoryDirectory": "~/notes/cc"},
        )
        assert get_cc_memory_dir(ws) == Path.home() / "notes" / "cc"

    def test_local_settings_cannot_override_user_settings(self, tmp_path):
        ws = self._workspace(tmp_path)
        self._write(
            Path.home() / ".claude" / "settings.json",
            {"autoMemoryDirectory": str(tmp_path / "user")},
        )
        self._write(
            ws / ".claude" / "settings.local.json",
            {"autoMemoryDirectory": str(tmp_path / "local")},
        )
        assert get_cc_memory_dir(ws) == tmp_path / "user"

    def test_local_settings_cannot_redirect_default_memory(self, tmp_path):
        ws = self._workspace(tmp_path)
        default = get_cc_memory_dir(ws)
        self._write(
            ws / ".claude" / "settings.local.json",
            {"autoMemoryDirectory": "~/private-other-project/memory"},
        )
        assert get_cc_memory_dir(ws) == default

    @pytest.mark.parametrize("override", ["absolute", "tilde"])
    def test_custom_config_directory(self, tmp_path, monkeypatch, override):
        ws = self._workspace(tmp_path)
        config = Path.home() / "custom-claude"
        monkeypatch.setenv(
            "CLAUDE_CONFIG_DIR",
            str(config) if override == "absolute" else "~/custom-claude",
        )
        self._write(
            Path.home() / ".claude" / "settings.json",
            {"autoMemoryDirectory": str(tmp_path / "stale")},
        )
        default = (
            config / "projects" / _claude_project_dirname(str(ws.resolve())) / "memory"
        )
        assert get_cc_memory_dir(ws) == default
        custom = tmp_path / "custom-memory"
        self._write(config / "settings.json", {"autoMemoryDirectory": str(custom)})
        assert get_cc_memory_dir(ws) == custom

    @pytest.mark.parametrize("value", ["", "   ", "rel-claude", " relative-claude"])
    def test_unusable_config_directory_falls_back_to_home(
        self, tmp_path, monkeypatch, value
    ):
        ws = self._workspace(tmp_path)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", value)
        monkeypatch.chdir(tmp_path)
        assert (
            get_cc_memory_dir(ws)
            == Path.home()
            / ".claude"
            / "projects"
            / _claude_project_dirname(str(ws.resolve()))
            / "memory"
        )

    @pytest.mark.parametrize("value", ["rel-claude", "~gptme-test-missing-user/x"])
    def test_rejected_config_directory_warns(
        self, tmp_path, monkeypatch, caplog, value
    ):
        ws = self._workspace(tmp_path)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", value)
        if value.startswith("~"):
            # Named-user expansion differs across operating systems.
            expanduser = Path.expanduser

            def expanduser_with_missing_user(path: Path) -> Path:
                if path == Path(value):
                    raise RuntimeError("Could not determine home directory.")
                return expanduser(path)

            monkeypatch.setattr(Path, "expanduser", expanduser_with_missing_user)
        with caplog.at_level("WARNING", logger="gptme.dirs"):
            get_cc_memory_dir(ws)
        assert "Ignoring CLAUDE_CONFIG_DIR" in caplog.text

    def test_rejected_config_directory_warns_once_across_readers(
        self, tmp_path, monkeypatch, caplog
    ):
        from gptme.mcp import imports

        ws = self._workspace(tmp_path)
        for value in ("relative-claude", "another-relative"):
            monkeypatch.setenv("CLAUDE_CONFIG_DIR", value)
            with caplog.at_level("WARNING", logger="gptme.dirs"):
                for _ in range(2):
                    get_cc_memory_dir(ws)
                    imports._claude_code_dir({"CLAUDE_CONFIG_DIR": value})
                    imports._claude_code_config_path(
                        {"CLAUDE_CONFIG_DIR": f" {value} "}
                    )
            assert sum(value in record.getMessage() for record in caplog.records) == 1

    @pytest.mark.parametrize("value", ["", "   "])
    def test_empty_config_directory_is_unset_without_warning(
        self, tmp_path, monkeypatch, caplog, value
    ):
        ws = self._workspace(tmp_path)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", value)
        with caplog.at_level("WARNING", logger="gptme.dirs"):
            get_cc_memory_dir(ws)
        assert "CLAUDE_CONFIG_DIR" not in caplog.text

    def test_unresolvable_config_directory_falls_back_to_home(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ws = self._workspace(tmp_path)
        value = "~gptme-test-missing-user/custom-claude"
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", value)

        # Simulate a failed named-user lookup without relying on local accounts.
        expanduser = Path.expanduser

        def expanduser_with_missing_user(path: Path) -> Path:
            if path == Path(value):
                raise RuntimeError("Could not determine home directory.")
            return expanduser(path)

        monkeypatch.setattr(Path, "expanduser", expanduser_with_missing_user)
        assert (
            get_cc_memory_dir(ws)
            == Path.home()
            / ".claude"
            / "projects"
            / _claude_project_dirname(str(ws.resolve()))
            / "memory"
        )

    def test_padded_config_directory_is_stripped(self, tmp_path, monkeypatch):
        ws = self._workspace(tmp_path)
        config = Path.home() / "custom-claude"
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", f"  {config}  ")
        assert get_cc_memory_dir(ws) == (
            config / "projects" / _claude_project_dirname(str(ws.resolve())) / "memory"
        )

    def test_deeply_nested_settings_fall_back_to_default(self, tmp_path):
        ws = self._workspace(tmp_path)
        default = get_cc_memory_dir(ws)
        settings = Path.home() / ".claude" / "settings.json"
        settings.parent.mkdir(parents=True)
        settings.write_text("[" * 10000, encoding="utf-8")
        assert get_cc_memory_dir(ws) == default

    def test_checked_in_project_settings_are_ignored(self, tmp_path):
        ws = self._workspace(tmp_path)
        self._write(
            ws / ".claude" / "settings.json",
            {"autoMemoryDirectory": str(tmp_path / "hijack")},
        )
        assert get_cc_memory_dir(ws).parent.parent == Path.home() / ".claude" / (
            "projects"
        )

    @pytest.mark.parametrize(
        "value",
        [
            "relative/dir",
            "~nonexistent-gptme-user/memory",
            "/tmp/cc\0memory",
            "",
            "   ",
            7,
            None,
            ["/abs"],
        ],
        ids=repr,
    )
    def test_unusable_values_fall_back_to_the_default(self, tmp_path, value):
        ws = self._workspace(tmp_path)
        self._write(
            Path.home() / ".claude" / "settings.json", {"autoMemoryDirectory": value}
        )
        assert get_cc_memory_dir(ws).parts[-4:-2] == (".claude", "projects")

    def test_malformed_settings_fall_back_to_the_default(self, tmp_path):
        ws = self._workspace(tmp_path)
        settings = Path.home() / ".claude" / "settings.json"
        settings.parent.mkdir(parents=True)
        settings.write_text("{not json", encoding="utf-8")
        assert get_cc_memory_dir(ws).parts[-4:-2] == (".claude", "projects")


def test_mcp_import_resolves_a_rejected_config_dir_like_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP import and the CC memory scope must share the fail-closed policy."""
    from gptme.mcp import imports
    from gptme.memory.roots import resolve_roots

    home = Path.home()
    (home / ".claude.json").parent.mkdir(parents=True, exist_ok=True)
    (home / ".claude.json").write_text(
        json.dumps({"mcpServers": {"home-server": {"command": "x"}}}),
        encoding="utf-8",
    )
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    imports._file_cache.clear()

    env = {"CLAUDE_CONFIG_DIR": "relative-claude"}
    assert imports._read_claude_code(None, env) == []
    ws = tmp_path / "ws"
    ws.mkdir()
    roots = resolve_roots(ws, env=env, config_dir=tmp_path / "cfg")
    assert "cc" not in {r.scope for r in roots}


@pytest.mark.parametrize(
    "value",
    ["relative-claude", " rel/claude ", "~gptme-test-missing-user/custom-claude"],
)
def test_rejected_config_dir_does_not_read_the_default_profile(
    tmp_path, monkeypatch, value
):
    """A rejected value must not fall back to ~/.claude or ~/.claude.json.

    The user pointed away from the default profile; reading it anyway would
    import MCP servers and CC memory from a profile they did not choose.
    """
    from gptme.mcp import imports
    from gptme.memory.roots import default_write_root, resolve_roots

    if value.startswith("~"):
        # Named-user expansion differs across operating systems.
        expanduser = Path.expanduser

        def expanduser_with_missing_user(path: Path) -> Path:
            if path == Path(value):
                raise RuntimeError("Could not determine home directory.")
            return expanduser(path)

        monkeypatch.setattr(Path, "expanduser", expanduser_with_missing_user)

    home = Path.home()
    (home / ".claude.json").parent.mkdir(parents=True, exist_ok=True)
    (home / ".claude.json").write_text(
        json.dumps({"mcpServers": {"home-server": {"command": "x"}}}),
        encoding="utf-8",
    )
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / "relative-claude").mkdir()
    (cwd / "relative-claude" / ".claude.json").write_text(
        json.dumps({"mcpServers": {"cwd-server": {"command": "y"}}}),
        encoding="utf-8",
    )
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", value)
    imports._file_cache.clear()

    assert (
        imports.discover_servers(["claude-code"], cwd, env={"CLAUDE_CONFIG_DIR": value})
        == []
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    roots = resolve_roots(
        ws, env={"CLAUDE_CONFIG_DIR": value}, config_dir=tmp_path / "cfg"
    )
    assert "cc" not in {r.scope for r in roots}
    # An unscoped save must not fall through to a user-wide root.
    with pytest.raises(KeyError, match="no default memory root"):
        default_write_root(roots)


@pytest.mark.parametrize("process_value", [None, "relative-process", "absolute"])
@pytest.mark.parametrize("mapped_value", [None, "relative-mapped", "absolute"])
def test_memory_roots_use_the_supplied_config_environment(
    tmp_path, monkeypatch, process_value, mapped_value
):
    from gptme.memory.roots import resolve_roots

    process_dir = tmp_path / "process-profile"
    mapped_dir = tmp_path / "mapped-profile"
    if process_value is not None:
        monkeypatch.setenv(
            "CLAUDE_CONFIG_DIR",
            str(process_dir) if process_value == "absolute" else process_value,
        )
    env = {}
    if mapped_value is not None:
        env["CLAUDE_CONFIG_DIR"] = (
            str(mapped_dir) if mapped_value == "absolute" else mapped_value
        )
    # Distinct user settings expose accidental reads from the process profile.
    for profile in (Path.home() / ".claude", process_dir, mapped_dir):
        profile.mkdir(parents=True)
        (profile / "settings.json").write_text(
            json.dumps({"autoMemoryDirectory": str(profile / "notes")}),
            encoding="utf-8",
        )
    roots = resolve_roots(tmp_path / "ws", env=env, config_dir=tmp_path / "cfg")
    cc_roots = [root.path for root in roots if root.scope == "cc"]
    if mapped_value == "relative-mapped":
        assert cc_roots == []
    else:
        profile = mapped_dir if mapped_value == "absolute" else Path.home() / ".claude"
        assert cc_roots == [profile / "notes"]


def test_unset_config_dir_keeps_the_default_profile(tmp_path, monkeypatch):
    from gptme.memory.roots import resolve_roots

    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    ws = tmp_path / "ws"
    ws.mkdir()
    assert "cc" in {r.scope for r in resolve_roots(ws, env={})}


def test_lessons_respect_and_fail_closed_on_claude_config_dir(tmp_path, monkeypatch):
    from gptme.lessons.index import LessonIndex

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    home_skills = Path.home() / ".claude" / "skills"
    home_skills.mkdir(parents=True)
    custom_dir = tmp_path / "custom-claude"
    custom_skills = custom_dir / "skills"
    custom_skills.mkdir(parents=True)

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(custom_dir))
    dirs = LessonIndex._default_dirs()
    assert custom_skills in dirs
    assert home_skills not in dirs

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "relative-claude")
    dirs_rejected = LessonIndex._default_dirs()
    assert home_skills not in dirs_rejected
    assert custom_skills not in dirs_rejected

    missing = "~gptme-test-missing-user/custom-claude"
    expanduser = Path.expanduser

    def expanduser_with_missing_user(path: Path) -> Path:
        if path == Path(missing):
            raise RuntimeError("Could not determine home directory.")
        return expanduser(path)

    monkeypatch.setattr(Path, "expanduser", expanduser_with_missing_user)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", missing)
    assert home_skills not in LessonIndex._default_dirs()


def test_workspace_agents_respect_and_fail_closed_on_claude_config_dir(
    tmp_path, monkeypatch
):
    from gptme.hooks.workspace_agents import _parse_claude_code

    cwd = "/workspace"
    encoded = _claude_project_dirname(cwd)
    home_project = Path.home() / ".claude" / "projects" / encoded
    home_project.mkdir(parents=True)
    custom_dir = tmp_path / "custom-claude"
    custom_project = custom_dir / "projects" / encoded
    custom_project.mkdir(parents=True)

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(custom_dir))
    assert _parse_claude_code(101, ["claude", "hi"], cwd).log_dir == str(custom_project)

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "relative-claude")
    assert _parse_claude_code(101, ["claude", "hi"], cwd).log_dir is None
