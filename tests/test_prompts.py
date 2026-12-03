import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.message import len_tokens
from gptme.prompts import format_prompt_stats, get_prompt, get_prompt_stats
from gptme.tools import get_tools, init_tools


@pytest.fixture(autouse=True)
def init():
    init_tools()


# Extra allowed tokens for user config
user_config_size = 2000 if "CI" not in os.environ else 0


def test_get_prompt_full():
    prompt_msgs = get_prompt(get_tools(), prompt="full")
    # Combine all message contents for token counting
    combined_content = "\n\n".join(msg.content for msg in prompt_msgs)

    # TODO: lower this significantly by selectively removing examples from the full prompt
    # Note: Ceiling bumped to 8250 to accommodate memory read+write tool instructions,
    # then to 8400 for the recall tool (dropped tool-result recall, #4225)
    assert 500 < len_tokens(combined_content, "gpt-4") < 8400 + user_config_size


def test_get_prompt_short():
    prompt_msgs = get_prompt(get_tools(), prompt="short")
    # Combine all message contents for token counting
    combined_content = "\n\n".join(msg.content for msg in prompt_msgs)

    # TODO: make the short prompt shorter
    # Note: prompt size grows with new tools/features; bump ceiling as needed
    # Ceiling bumped to 4550 for the todo tool's command parameter
    assert 400 < len_tokens(combined_content, "gpt-4") < 4550 + user_config_size


def test_get_prompt_custom():
    prompt_msgs = get_prompt([], prompt="Hello world!", include_user_context=False)
    assert len(prompt_msgs) == 1
    assert prompt_msgs[0].content == "Hello world!"


def test_get_prompt_selective_tools_always_included():
    """Test that tool descriptions are always included when tools are loaded."""
    # Tools loaded: descriptions should be in prompt regardless of context_include
    with_tools_flag = get_prompt(
        get_tools(),
        prompt="full",
        context_mode="selective",
        context_include=["tools"],  # explicit (legacy, still works)
    )
    without_tools_flag = get_prompt(
        get_tools(),
        prompt="full",
        context_mode="selective",
        context_include=[],
    )

    with_content = "\n\n".join(msg.content for msg in with_tools_flag)
    without_content = "\n\n".join(msg.content for msg in without_tools_flag)

    # Should be the same size — tools are always included when loaded
    assert len_tokens(with_content, "gpt-4") == len_tokens(without_content, "gpt-4")

    # No tools loaded: should have less content
    no_tools = get_prompt(
        [],
        prompt="full",
        context_mode="selective",
        context_include=[],
    )
    no_tools_content = "\n\n".join(msg.content for msg in no_tools)
    assert len_tokens(no_tools_content, "gpt-4") < len_tokens(without_content, "gpt-4")


def test_get_prompt_selective_components():
    """Test selective mode filters components correctly."""
    # Empty selective should be minimal
    empty_selective = get_prompt(
        get_tools(),
        prompt="full",
        context_mode="selective",
        context_include=[],
    )

    # Should have at least one message (core prompt)
    assert len(empty_selective) >= 1

    # Full mode should have more content
    full_mode = get_prompt(get_tools(), prompt="full", context_mode="full")
    assert len(full_mode) >= len(empty_selective)


def test_get_prompt_stats_breaks_out_sections(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])

    stats = get_prompt_stats(
        get_tools(),
        prompt="full",
        context_mode="selective",
        context_include=[],
    )

    assert isinstance(stats.sections, tuple)
    names = [section.name for section in stats.sections]
    assert "prompt_gptme" in names
    assert "prompt_tools" in names
    assert "prompt_project" in names
    assert stats.total_tokens == sum(section.tokens for section in stats.sections)
    assert stats.cacheable_tokens >= stats.dynamic_tokens


def test_get_prompt_stats_short_without_tools_keeps_minimal_core(monkeypatch):
    monkeypatch.setattr("gptme.prompts._prompt_fragment_sections", lambda: [])
    stats = get_prompt_stats(
        [],
        prompt="short",
        context_mode="selective",
        context_include=[],
        include_user_context=False,
    )

    assert [section.name for section in stats.sections] == ["prompt_gptme"]


def test_get_prompt_stats_includes_workspace_and_dynamic_context(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Prompt Stats")
    (workspace / "gptme.toml").write_text(
        '[prompt]\nfiles = ["README.md"]\ncontext_cmd = "echo DYNAMIC_STATS_MARKER"\n'
    )

    stats = get_prompt_stats(
        get_tools(),
        prompt="full",
        workspace=workspace,
    )

    by_name = {section.name: section for section in stats.sections}
    assert by_name["prompt_workspace"].tokens > 0
    assert by_name["prompt_context_cmd_project"].tokens > 0
    assert stats.dynamic_tokens >= by_name["prompt_context_cmd_project"].tokens


def test_no_workspace_excludes_workspace_context(tmp_path):
    """Test that --no-workspace (selective mode, empty include) skips files and context_cmd."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "README.md").write_text("# No-Workspace Test")
    (workspace / "gptme.toml").write_text(
        '[prompt]\nfiles = ["README.md"]\ncontext_cmd = "echo NO_WORKSPACE_MARKER"\n'
    )

    # Simulate --no-workspace: selective mode with empty include list
    stats = get_prompt_stats(
        get_tools(),
        prompt="full",
        workspace=workspace,
        context_mode="selective",
        context_include=[],
    )

    by_name = {section.name: section for section in stats.sections}
    assert "prompt_workspace" not in by_name, (
        "workspace files should be absent with --no-workspace"
    )
    assert "prompt_context_cmd_project" not in by_name, (
        "context_cmd should be absent with --no-workspace"
    )
    assert "prompt_tools" in by_name, "tools should still be included"
    assert "prompt_gptme" in by_name, "core gptme prompt should still be included"


def test_format_prompt_stats_outputs_summary_table():
    stats = get_prompt_stats(
        get_tools(),
        prompt="short",
        context_mode="selective",
        context_include=[],
    )

    rendered = format_prompt_stats(stats, header="Prompt stats")
    assert "Prompt stats" in rendered
    assert "section" in rendered
    assert "prompt_gptme" in rendered
    assert "total" in rendered


def test_prompt_systeminfo_uses_workspace(tmp_path):
    """Test that prompt_systeminfo uses the provided workspace path."""
    from gptme.prompts import prompt_systeminfo

    msgs = list(prompt_systeminfo(workspace=tmp_path))
    content = "\n".join(msg.content for msg in msgs)
    assert str(tmp_path) in content, (
        f"Expected {tmp_path} in system prompt, got: {content[:200]}"
    )


def test_absolute_prompt_files_do_not_crash(tmp_path):
    """Absolute [prompt].files entries are matched, not passed to Path.glob raw.

    Path.glob raises NotImplementedError for absolute patterns, so an absolute
    (or ``~``-expanded) entry used to crash prompt assembly. Inside the
    workspace it is attached; outside it is skipped like any traversal.
    """
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "SOUL.md").write_text("# Soul")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret data")
    (workspace / "gptme.toml").write_text(
        f"""
[prompt]
files = ["{(workspace / "SOUL.md").as_posix()}", "{(outside / "secret.txt").as_posix()}"]
"""
    )

    msgs = list(prompt_workspace(workspace, include_user_context=False))
    attached = [str(f) for msg in msgs for f in msg.files]

    assert any(f.endswith("SOUL.md") for f in attached)
    assert not any("secret.txt" in f for f in attached)


def test_glob_path_traversal_protection(tmp_path):
    """Test that glob patterns cannot traverse outside the workspace.

    Issue #1036 Finding #2: Glob patterns like '../../etc/passwd' should be
    rejected to prevent path traversal attacks via gptme.toml configuration.
    """
    from gptme.prompts import prompt_workspace

    # Create a temp workspace with a file
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Test")

    # Create a file outside workspace
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret data")

    # Create a gptme.toml with path traversal attempt
    (workspace / "gptme.toml").write_text(
        """
[prompt]
files = ["../outside/secret.txt", "README.md"]
"""
    )

    # Get workspace content
    msgs = list(prompt_workspace(workspace, include_user_context=False))
    content = "\n".join(msg.content for msg in msgs)

    # Collect attached files from all messages
    attached_files: list[str] = []
    for msg in msgs:
        attached_files.extend(str(f) for f in msg.files)

    # README should be attached, secret file should be blocked (path traversal)
    assert any("README.md" in f for f in attached_files), "README.md should be attached"
    assert not any("secret.txt" in f for f in attached_files), (
        "secret.txt should NOT be attached (path traversal)"
    )
    assert "../outside/secret.txt" not in content, "Path traversal should be blocked"


def test_prompt_workspace_exclude_patterns(tmp_path):
    """Test that [prompt] exclude patterns filter context files."""
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # Files that should be included
    (workspace / "README.md").write_text("# Project")
    (workspace / "pyproject.toml").write_text("[project]\nname = 'test'")

    # Files that should be excluded by pattern
    (workspace / "uv.lock").write_text("lock file content")
    (workspace / "session.jsonl").write_text('{"role": "user"}')

    (workspace / "gptme.toml").write_text(
        """
[prompt]
files = ["README.md", "pyproject.toml", "*.lock", "*.jsonl"]
exclude = ["*.lock", "*.jsonl"]
"""
    )

    msgs = list(prompt_workspace(workspace, include_user_context=False))
    attached_files: list[str] = []
    for msg in msgs:
        attached_files.extend(str(f) for f in msg.files)

    assert any("README.md" in f for f in attached_files), "README.md should be included"
    assert any("pyproject.toml" in f for f in attached_files), (
        "pyproject.toml should be included"
    )
    assert not any("uv.lock" in f for f in attached_files), (
        "*.lock files should be excluded"
    )
    assert not any("session.jsonl" in f for f in attached_files), (
        "*.jsonl files should be excluded"
    )


def test_prompt_workspace_exclude_dir_patterns_via_symlinked_workspace(
    tmp_path, requires_symlinks
):
    """A path pattern must still exclude when the workspace path is a symlink.

    Glob matches are relative to the workspace as given, while the exclude
    check compared them with the resolved workspace, so ``exclude = ["dist/*"]``
    silently stopped working (macOS ``/tmp`` is itself a symlink).
    """
    from gptme.prompts import prompt_workspace

    real = tmp_path / "real"
    (real / "dist").mkdir(parents=True)
    (real / "README.md").write_text("# Project")
    (real / "dist" / "bundle.js").write_text("// bundled")
    (real / "gptme.toml").write_text(
        """
[prompt]
files = ["README.md", "dist/*.js"]
exclude = ["dist/*"]
"""
    )
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)

    msgs = list(prompt_workspace(link, include_user_context=False))
    attached_files = [str(f) for msg in msgs for f in msg.files]

    assert any("README.md" in f for f in attached_files)
    assert not any("bundle.js" in f for f in attached_files), attached_files


def test_prompt_workspace_exclude_absolute_file_via_relative_symlinked_workspace(
    tmp_path, monkeypatch, requires_symlinks
):
    """An absolute file path through a relative symlinked workspace is excluded.

    Neither the relative workspace nor its resolved target is a prefix of
    ``/abs/link/dist/bundle.js``; only the unresolved absolute workspace is.
    """
    from gptme.prompts import prompt_workspace

    real = tmp_path / "real"
    (real / "dist").mkdir(parents=True)
    (real / "README.md").write_text("# Project")
    (real / "dist" / "bundle.js").write_text("// bundled")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    (real / "gptme.toml").write_text(
        f"""
[prompt]
files = ["README.md", "{(link / "dist" / "bundle.js").as_posix()}"]
exclude = ["dist/*"]
"""
    )
    monkeypatch.chdir(tmp_path)

    msgs = list(prompt_workspace(Path("link"), include_user_context=False))
    attached_files = [str(f) for msg in msgs for f in msg.files]

    assert any("README.md" in f for f in attached_files)
    assert not any("bundle.js" in f for f in attached_files), attached_files


def test_prompt_workspace_exclude_dir_patterns(tmp_path):
    """Test that [prompt] exclude patterns work for directory-relative paths."""
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # Files at root level
    (workspace / "README.md").write_text("# Project")

    # Files in subdirectory that should be excluded
    dist = workspace / "dist"
    dist.mkdir()
    (dist / "bundle.js").write_text("// bundled")
    (dist / "bundle.css").write_text("/* styles */")

    (workspace / "gptme.toml").write_text(
        """
[prompt]
files = ["README.md", "dist/*.js", "dist/*.css"]
exclude = ["dist/*.js"]
"""
    )

    msgs = list(prompt_workspace(workspace, include_user_context=False))
    attached_files: list[str] = []
    for msg in msgs:
        attached_files.extend(str(f) for f in msg.files)

    assert any("README.md" in f for f in attached_files), "README.md should be included"
    assert any("bundle.css" in f for f in attached_files), (
        "dist/*.css should be included"
    )
    assert not any("bundle.js" in f for f in attached_files), (
        "dist/*.js should be excluded"
    )


def test_workspace_git_status_in_git_repo(tmp_path):
    """Test that git status is included in workspace prompt for git repos."""
    import subprocess

    from gptme.prompts.workspace import _get_git_status

    workspace = tmp_path / "repo"
    workspace.mkdir()

    # Initialize a git repo on a test branch (avoids master-protection hooks)
    subprocess.run(
        ["git", "init", "-b", "test-branch"],
        cwd=workspace,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=workspace,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=workspace,
        capture_output=True,
        check=True,
    )

    # Clean repo (no commits yet, but git status should still work)
    result = _get_git_status(workspace)
    assert result is not None
    assert "Branch" in result

    # Add a file and check status shows it
    (workspace / "hello.txt").write_text("hello")
    result = _get_git_status(workspace)
    assert result is not None
    assert "hello.txt" in result
    assert "Branch" in result

    # Commit and verify clean status
    subprocess.run(
        ["git", "add", "hello.txt"], cwd=workspace, capture_output=True, check=True
    )
    subprocess.run(
        ["git", "commit", "-m", "init", "--no-verify"],
        cwd=workspace,
        capture_output=True,
        check=True,
    )
    result = _get_git_status(workspace)
    assert result is not None
    assert "(clean)" in result
    assert "test-branch" in result


def test_context_cmd_receives_initial_prompt(tmp_path):
    """context_cmd receives the first prompt without shell interpolation."""
    from gptme.prompts import get_prompt

    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "gptme.toml").write_text(
        "[prompt]\ncontext_cmd = 'printf %s \"$GPTME_PROMPT_INITIAL\"'\n"
    )
    initial_prompt = 'explain "copy on write"; echo not-executed'

    msgs = get_prompt([], workspace=workspace, initial_prompt=initial_prompt)

    assert any(initial_prompt in msg.content for msg in msgs)


@pytest.mark.skipif(os.name == "nt", reason="Requires a POSIX shell")
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        pytest.param(
            r"printf 'before\377after\r\nnext'",
            "before\ufffdafter\nnext",
            id="invalid-stdout",
        ),
        pytest.param(
            r"printf partial; printf 'bad\377byte\n' >&2; exit 1",
            "partial\n\n## Context Generation Error (exit 1)\n\nbad\ufffdbyte",
            id="invalid-stderr",
        ),
        pytest.param(
            "exit 7", "## Context Generation Error (exit 7)", id="silent-failure"
        ),
        pytest.param(
            r"printf 'partial\n'; printf ' \n' >&2; exit 2",
            "partial\n\n\n## Context Generation Error (exit 2)",
            id="whitespace-stderr",
        ),
        pytest.param(r"printf 'café\r\nnext'", "café\nnext", id="valid-utf8"),
    ],
)
def test_context_cmd_renders_output(
    tmp_path: Path, command: str, expected: str
) -> None:
    """Startup keeps command output and reports failed commands in context."""
    (tmp_path / "gptme.toml").write_text(
        f"[prompt]\ncontext_cmd = '''{command}'''\n", encoding="utf-8"
    )

    messages = get_prompt([], workspace=tmp_path, include_user_context=False)

    heading = "## Project computed context\n\n"
    assert [msg.content for msg in messages if msg.content.startswith(heading)] == [
        f"{heading}````{command}\n{expected}\n````"
    ]


def test_context_cmd_omits_oversized_initial_prompt(tmp_path, caplog):
    """Oversized prompt variables do not prevent the subprocess from spawning."""
    from gptme.prompts.context_cmd import get_project_context_cmd_output

    output = get_project_context_cmd_output(
        'printf %s "${GPTME_PROMPT_INITIAL-unset}"',
        tmp_path,
        initial_prompt="x" * 120_001,
    )

    assert output is not None
    assert "unset" in output
    assert "too large" in caplog.text


def test_context_cmd_unsets_inherited_initial_prompt(tmp_path, monkeypatch):
    """Callers without a prompt never leak a stale inherited query."""
    from gptme.prompts.context_cmd import get_project_context_cmd_output

    monkeypatch.setenv("GPTME_PROMPT_INITIAL", "stale prompt")

    output = get_project_context_cmd_output(
        'printf %s "${GPTME_PROMPT_INITIAL-unset}"', tmp_path
    )

    assert output is not None
    assert "unset" in output
    assert "stale prompt" not in output


def test_dynamic_context_after_static(tmp_path):
    """Test that context_cmd output comes after static workspace content.

    This ordering improves prompt caching: static/semi-static content first
    (cacheable prefix), dynamic context last (changes every session).
    """
    from gptme.prompts import get_prompt

    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Test Project")
    (workspace / "gptme.toml").write_text(
        '[prompt]\nfiles = ["README.md"]\ncontext_cmd = "echo DYNAMIC_MARKER_123"\n'
    )

    msgs = get_prompt(
        get_tools(),
        prompt="full",
        workspace=workspace,
    )

    # Find the indices of workspace file content and dynamic context
    file_idx = None
    dynamic_idx = None
    for i, msg in enumerate(msgs):
        if "README.md" in msg.content:
            file_idx = i
        if "DYNAMIC_MARKER_123" in msg.content:
            dynamic_idx = i

    assert file_idx is not None, "Should include workspace files"
    assert dynamic_idx is not None, "Should include context_cmd output"
    assert dynamic_idx > file_idx, (
        f"Dynamic context (msg {dynamic_idx}) should come after "
        f"static workspace files (msg {file_idx})"
    )


def test_dynamic_context_has_explicit_cache_boundary(tmp_path):
    """Dynamic context should be separated by a stable cache-boundary marker."""
    from gptme.prompts import SYSTEM_PROMPT_CACHE_BOUNDARY, get_prompt

    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Test Project")
    (workspace / "gptme.toml").write_text(
        '[prompt]\nfiles = ["README.md"]\ncontext_cmd = "echo DYNAMIC_MARKER_456"\n'
    )

    msgs = get_prompt(
        get_tools(),
        prompt="full",
        workspace=workspace,
    )

    file_idx = None
    boundary_idx = None
    dynamic_idx = None
    for i, msg in enumerate(msgs):
        if "README.md" in msg.content:
            file_idx = i
        if SYSTEM_PROMPT_CACHE_BOUNDARY in msg.content:
            boundary_idx = i
        if "DYNAMIC_MARKER_456" in msg.content:
            dynamic_idx = i

    assert file_idx is not None, "Should include workspace files"
    assert boundary_idx is not None, "Should include cache-boundary marker"
    assert dynamic_idx is not None, "Should include context_cmd output"
    assert file_idx < boundary_idx < dynamic_idx


def test_volatile_prompt_state_starts_after_cache_boundary(tmp_path, monkeypatch):
    """Date, project tree, and git status must not disturb the static prefix."""
    from gptme.message import Message
    from gptme.prompts import SYSTEM_PROMPT_CACHE_BOUNDARY, get_prompt
    from gptme.util.context import enrich_messages_with_context

    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Stable bootstrap")
    (workspace / "gptme.toml").write_text(
        '[prompt]\nfiles = ["README.md"]\ncontext_cmd = "printf COMPUTED_CONTEXT"\n'
    )
    runtime = {
        "date": "DATE_ONE",
        "tree": "TREE_ONE",
        "git_status": "STATUS_ONE",
    }

    monkeypatch.setattr(
        "gptme.prompts.prompt_timeinfo",
        lambda tool_format="markdown": [
            Message("system", f"## Current Date\n\n{runtime['date']}")
        ],
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.get_tree_output", lambda _workspace: runtime["tree"]
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace._get_git_status",
        lambda _workspace: runtime["git_status"],
    )

    def render() -> str:
        messages = enrich_messages_with_context(
            get_prompt(
                get_tools(),
                prompt="full",
                workspace=workspace,
                include_user_context=False,
            ),
            workspace,
        )
        return "\n\n".join(
            msg.content + "\n" + "\n".join(str(path) for path in msg.files)
            for msg in messages
        )

    first = render()
    runtime.update(date="DATE_TWO", tree="TREE_TWO", git_status="STATUS_TWO")
    second = render()

    first_static, first_dynamic = first.split(SYSTEM_PROMPT_CACHE_BOUNDARY, 1)
    second_static, second_dynamic = second.split(SYSTEM_PROMPT_CACHE_BOUNDARY, 1)

    assert first_static == second_static
    assert first_dynamic != second_dynamic
    assert "# Stable bootstrap" in first_static
    for marker in ("DATE_ONE", "TREE_ONE", "STATUS_ONE"):
        assert marker not in first_static
        assert marker in first_dynamic


def test_prompt_workspace_sorts_glob_matches_deterministically(tmp_path, monkeypatch):
    """Glob matches should not depend on filesystem traversal order."""
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "z-last.md").write_text("z")
    (workspace / "README.md").write_text("# Readme")
    (workspace / "a-first.md").write_text("a")
    (workspace / "gptme.toml").write_text('[prompt]\nfiles = ["*.md"]\n')

    real_glob = Path.glob

    def fake_glob(self, pattern):
        if self == workspace and pattern == "*.md":
            return iter(
                [
                    workspace / "z-last.md",
                    workspace / "a-first.md",
                    workspace / "README.md",
                ]
            )
        return real_glob(self, pattern)

    monkeypatch.setattr(Path, "glob", fake_glob)

    msgs = list(prompt_workspace(workspace, include_user_context=False))
    selected_files = [str(f) for msg in msgs for f in msg.files]
    selected_names = [Path(f).name for f in selected_files]

    assert selected_names == ["README.md", "a-first.md", "z-last.md"]


def test_workspace_git_status_not_git_repo(tmp_path):
    """Test that git status returns None for non-git directories."""
    from gptme.prompts.workspace import _get_git_status

    result = _get_git_status(tmp_path)
    assert result is None


def test_workspace_git_status_in_prompt(tmp_path):
    """Test that git status section appears in workspace prompt messages."""
    import subprocess

    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "repo"
    workspace.mkdir()
    subprocess.run(
        ["git", "init", "-b", "test-branch"],
        cwd=workspace,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=workspace,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=workspace,
        capture_output=True,
        check=True,
    )

    # Add an untracked file so status shows something
    (workspace / "README.md").write_text("# Test")

    msgs = list(prompt_workspace(workspace))
    content = "\n".join(msg.content for msg in msgs)
    assert "Git Status" in content
    assert "Branch" in content


def test_prompt_workspace_can_skip_user_context(tmp_path, monkeypatch):
    """User-level prompt files and AGENTS.md should be optional."""
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Local README")

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    user_agent = config_dir / "AGENTS.md"
    user_agent.write_text("# User Agent Rules")
    user_notes = tmp_path / "user-notes.md"
    user_notes.write_text("absolute path leak")

    cfg = SimpleNamespace(
        user=SimpleNamespace(
            prompt=SimpleNamespace(files=[str(user_notes)]),
        )
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(config_dir / "config.toml"),
    )
    monkeypatch.setattr("gptme.prompts.workspace.get_config", lambda: cfg)

    msgs_with_user = list(prompt_workspace(workspace, include_user_context=True))
    msgs_without_user = list(prompt_workspace(workspace, include_user_context=False))

    files_with_user = [str(f) for msg in msgs_with_user for f in msg.files]
    files_without_user = [str(f) for msg in msgs_without_user for f in msg.files]

    assert str((workspace / "README.md").resolve()) in files_with_user
    assert str((workspace / "README.md").resolve()) in files_without_user
    assert str(user_agent.resolve()) in files_with_user
    assert str(user_notes.resolve()) in files_with_user
    assert str(user_agent.resolve()) not in files_without_user
    assert str(user_notes.resolve()) not in files_without_user


@pytest.mark.parametrize("location", ["config", "workspace"])
def test_get_prompt_with_legacy_encoded_agent_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    from gptme.prompts import _loaded_agent_files_var
    from gptme.util.context import enrich_messages_with_context
    from gptme.util.context_dedup import _content_hash

    workspace = tmp_path / "workspace"
    config_dir = tmp_path / "config"
    workspace.mkdir()
    config_dir.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path", str(config_dir / "config.toml")
    )

    directory = config_dir if location == "config" else workspace
    legacy_agent = directory / "AGENTS.md"
    legacy_agent.write_bytes(b"caf\xe9 legacy instructions\n")
    valid_agent = directory / "CLAUDE.md"
    valid_rules = "Read the adjacent instructions.\n"
    valid_agent.write_text(valid_rules, encoding="ascii")

    loaded: set[str] = set()
    token = _loaded_agent_files_var.set(loaded)
    try:
        messages = get_prompt(
            [],
            workspace=workspace,
            context_mode="selective",
            context_include=["files"],
        )
    finally:
        _loaded_agent_files_var.reset(token)

    instructions = [msg for msg in messages if str(legacy_agent) in msg.content]
    assert len(instructions) == 1
    if location == "workspace":
        # Files found by the tree walk are captured at load: the path is never
        # attached for a later read, and undecodable bytes are escaped.
        assert instructions[0].files == []
        with legacy_agent.open(errors="backslashreplace") as f:
            captured = f.read()
        assert captured in instructions[0].content
        assert valid_rules in instructions[0].content
        assert {str(legacy_agent.resolve()), str(valid_agent.resolve())} <= loaded
        assert {key for key in loaded if key.startswith("ch:")} == {
            f"ch:{_content_hash(captured)}",
            f"ch:{_content_hash(valid_rules)}",
        }
        return
    assert instructions[0].files == [legacy_agent, valid_agent]
    assert {str(legacy_agent.resolve()), str(valid_agent.resolve())} <= loaded

    embedded = enrich_messages_with_context(instructions, workspace)[0]
    expected_hashes = {f"ch:{_content_hash(valid_rules)}"}
    assert valid_rules in embedded.content
    try:
        legacy_rules = legacy_agent.read_text()
    except UnicodeDecodeError:
        assert embedded.files == [legacy_agent]
    else:
        # A locale that can decode the file should still embed and hash its text.
        assert embedded.files == []
        assert legacy_rules in embedded.content
        expected_hashes.add(f"ch:{_content_hash(legacy_rules)}")
    assert {key for key in loaded if key.startswith("ch:")} == expected_hashes


def test_prompt_workspace_skip_home_agents_md(tmp_path, monkeypatch):
    """~/AGENTS.md must not leak when workspace is under the home directory.

    This covers the gap in the original test: eval workspaces default to
    ~/.local/share/gptme/logs/..., so find_agent_files_in_tree walks through
    the home dir and picks up ~/AGENTS.md unless the tree-walk is gated by
    include_user_context.
    """
    from gptme.prompts import prompt_workspace

    # Simulate a home dir and an eval workspace inside it
    fake_home = tmp_path / "home" / "user"
    fake_home.mkdir(parents=True)
    eval_workspace = fake_home / ".local" / "share" / "gptme" / "logs" / "eval-task"
    eval_workspace.mkdir(parents=True)

    # Place an AGENTS.md in the fake home (the file that must not leak)
    home_agents = fake_home / "AGENTS.md"
    home_agents.write_text("# Home user agent rules — must not appear in evals")

    # Also place a project-level AGENTS.md in the workspace itself
    project_agents = eval_workspace / "AGENTS.md"
    project_agents.write_text("# Project-level agent rules")

    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)
    # Minimal config with no user files
    cfg = SimpleNamespace(user=SimpleNamespace(prompt=SimpleNamespace(files=[])))
    monkeypatch.setattr("gptme.prompts.workspace.get_config", lambda: cfg)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(fake_home / ".config" / "gptme" / "config.toml"),
    )

    msgs_without_user = list(
        prompt_workspace(eval_workspace, include_user_context=False)
    )
    files_without_user = [str(f) for msg in msgs_without_user for f in msg.files]

    assert str(home_agents.resolve()) not in files_without_user, (
        "~/AGENTS.md must not appear in eval runs (include_user_context=False)"
    )


def test_prompt_workspace_skips_context_cmd_by_default(tmp_path, monkeypatch):
    """include_context_cmd defaults to False; opt-in still needs stored approval."""
    import sys

    from gptme.config import trust as trust_mod
    from gptme.config.trust import _record, compute_shell_hash
    from gptme.prompts import prompt_workspace

    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)
    # conftest.py sets the trust-all flag True for the rest of the suite; this
    # test must exercise the real default-skip and stored-approval paths.
    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    trust_mod._session_decisions.clear()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    workspace = tmp_path / "project"
    workspace.mkdir()
    cmd = "echo TRUSTED_CONTEXT_CMD_RAN"
    (workspace / "gptme.toml").write_text(f'[prompt]\ncontext_cmd = "{cmd}"\n')

    def collect(**kwargs) -> str:
        return "\n".join(
            msg.content
            for msg in prompt_workspace(
                workspace,
                include_user_context=False,
                include_runtime_context=False,
                **kwargs,
            )
        )

    content = collect()
    assert "TRUSTED_CONTEXT_CMD_RAN" not in content
    assert "Computed context" not in content

    content_untrusted = collect(include_context_cmd=True)
    assert "TRUSTED_CONTEXT_CMD_RAN" not in content_untrusted

    _record(compute_shell_hash(cmd, []), True, workspace)
    trust_mod._session_decisions.clear()

    content_trusted = collect(include_context_cmd=True)
    assert "TRUSTED_CONTEXT_CMD_RAN" in content_trusted


def test_prompt_workspace_accepts_full_project_approval_with_extras(
    tmp_path, monkeypatch
):
    """A project with [env] still runs an approved context_cmd.

    Startup records one approval over the full project hash (shell + [env], MCP,
    plugins, RAG). Checking only the shell-only hash here would reject that
    approval and silently drop the context output (Greptile P1 on gptme#5368).
    """
    import sys

    from gptme.config import trust as trust_mod
    from gptme.config.project import get_project_config
    from gptme.config.trust import _record, compute_project_hash
    from gptme.prompts import prompt_workspace

    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)
    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    trust_mod._session_decisions.clear()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    workspace = tmp_path / "project"
    workspace.mkdir()
    cmd = "echo TRUSTED_CONTEXT_CMD_RAN"
    (workspace / "gptme.toml").write_text(
        f'[prompt]\ncontext_cmd = "{cmd}"\n\n[env]\nFOO = "bar"\n'
    )

    # Record the approval exactly as startup does: over the full project hash.
    project = get_project_config(workspace)
    assert project is not None
    _record(compute_project_hash(project), True, workspace)
    trust_mod._session_decisions.clear()

    content = "\n".join(
        msg.content
        for msg in prompt_workspace(
            workspace,
            include_context_cmd=True,
            include_user_context=False,
            include_runtime_context=False,
        )
    )
    assert "TRUSTED_CONTEXT_CMD_RAN" in content


def test_prompt_workspace_path_included_without_runtime_context(tmp_path):
    """Path must appear when include_path=True regardless of include_runtime_context."""
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "myproject"
    workspace.mkdir()

    msgs = list(
        prompt_workspace(
            workspace,
            include_path=True,
            include_runtime_context=False,
            include_user_context=False,
        )
    )
    combined = "\n".join(msg.content for msg in msgs)
    assert str(workspace.resolve()) in combined, (
        "Path must be present when include_path=True even if include_runtime_context=False"
    )


def test_profile_system_prompt_before_cache_boundary():
    """Test that profile system prompts are included before cache boundary content.

    Phase 3.2 verification: Profiles are placed in static (cacheable) sections,
    not dynamic sections, so they remain consistent across session starts.

    The boundary is only inserted when dynamic_sections exist. We mock
    prompt_chat_history to provide a non-empty dynamic section so the boundary
    appears, then verify the profile precedes it.
    """
    from unittest.mock import patch

    from gptme.message import Message
    from gptme.profiles import Profile

    # Create a test profile
    profile = Profile(
        name="test_profile",
        description="Test profile",
        system_prompt="# Test Profile Instructions\nBe creative and concise.",
    )

    # Inject a fake dynamic section (chat history) so the boundary is inserted.
    # Without dynamic_sections, get_prompt() omits the boundary entirely.
    fake_history = [Message("user", "Dynamic history message to trigger boundary")]
    with patch("gptme.prompts.prompt_chat_history", return_value=fake_history):
        prompt_msgs = get_prompt(
            get_tools(),
            prompt="full",
            profile=profile,
        )

    # Find the profile in the combined content
    combined_content = "\n\n".join(msg.content for msg in prompt_msgs)

    # Profile should be present
    assert "# Agent Profile: test_profile" in combined_content, (
        "Profile section should be present in prompt"
    )
    assert "# Test Profile Instructions" in combined_content, (
        "Profile system prompt should be included"
    )

    # Profile must appear BEFORE the cache boundary — the whole point of the Phase 3.1 fix
    profile_idx = combined_content.find("# Agent Profile: test_profile")
    boundary_idx = combined_content.find("# System Prompt Cache Boundary")

    assert profile_idx >= 0, "Profile should be present in prompt"
    assert boundary_idx >= 0, (
        "Cache boundary marker should be present (triggered by injected dynamic section)"
    )
    assert profile_idx < boundary_idx, (
        f"Profile (at index {profile_idx}) must appear before cache boundary "
        f"(at index {boundary_idx}), not after it"
    )


def test_unchanged_history_produces_identical_provider_request(monkeypatch):
    """Phase 3.2: Verify profile-enabled sessions produce identical prompts.

    Pin every dynamic provider used by this prompt so the test exercises prompt
    assembly without reading mutable clock or filesystem state.
    """
    from gptme.message import Message
    from gptme.profiles import Profile, ProfileBehavior

    monkeypatch.setattr(
        "gptme.prompts.prompt_systeminfo",
        lambda workspace=None, tool_format="markdown": [
            Message("system", "## System Information\n\nFixed test environment")
        ],
    )
    monkeypatch.setattr(
        "gptme.prompts.prompt_timeinfo",
        lambda tool_format="markdown": [
            Message("system", "## Current Date\n\n2026-01-01")
        ],
    )
    monkeypatch.setattr("gptme.prompts.prompt_chat_history", lambda: [])

    # Create a test profile
    profile = Profile(
        name="verification_profile",
        description="Cache consistency verification",
        system_prompt="Profile instructions for verification.\nShould remain consistent.",
        tools=None,
        behavior=ProfileBehavior(),
    )

    # Get prompt with profile twice
    first_run = get_prompt(
        get_tools(),
        prompt="full",
        profile=profile,
    )

    second_run = get_prompt(
        get_tools(),
        prompt="full",
        profile=profile,
    )

    # Messages should be identical (same role, content, etc.)
    assert len(first_run) == len(second_run), (
        f"Message count should be identical: {len(first_run)} vs {len(second_run)}"
    )

    # Check each message is byte-identical
    for i, (msg1, msg2) in enumerate(zip(first_run, second_run)):
        assert msg1.role == msg2.role, f"Message {i}: role mismatch"
        assert msg1.content == msg2.content, f"Message {i}: content mismatch"

    # Verify profile appears in both
    content1 = "\n\n".join(msg.content for msg in first_run)
    content2 = "\n\n".join(msg.content for msg in second_run)

    assert "Profile instructions for verification" in content1
    assert "Profile instructions for verification" in content2
    assert content1 == content2, "Full prompt content should be identical across calls"


def test_profile_system_prompt_included_in_stats():
    """Test that profile system prompts are counted in prompt stats."""
    from gptme.profiles import Profile

    profile = Profile(
        name="test_profile",
        description="Test profile",
        system_prompt="# Test Profile Instructions",
    )

    # Get stats without profile
    stats_no_profile = get_prompt_stats(
        get_tools(),
        prompt="full",
    )

    # Get stats with profile
    stats_with_profile = get_prompt_stats(
        get_tools(),
        prompt="full",
        profile=profile,
    )

    # With profile should have more tokens
    assert stats_with_profile.total_tokens > stats_no_profile.total_tokens, (
        "Adding a profile should increase total tokens"
    )

    # Profile tokens should be in cacheable (before boundary)
    cacheable_diff = (
        stats_with_profile.cacheable_tokens - stats_no_profile.cacheable_tokens
    )
    assert cacheable_diff > 0, (
        "Profile system prompt should be counted in cacheable_tokens"
    )


def test_agent_file_symlink_to_non_instruction_file_is_not_loaded(
    tmp_path: Path, monkeypatch, requires_symlinks
):
    """A cloned repo's `AGENTS.md -> ~/.ssh/id_ed25519` must not reach the prompt."""
    from gptme.prompts.workspace import find_agent_files_in_tree

    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE KEY")
    repo = home / "src" / "repo"
    repo.mkdir(parents=True)
    (repo / "AGENTS.md").symlink_to("../../.ssh/id_ed25519")
    monkeypatch.setattr("pathlib.Path.home", lambda: home)

    assert find_agent_files_in_tree(repo) == []


def test_agent_file_symlink_to_configured_shared_markdown_still_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires_symlinks: None
) -> None:
    """User-configured shared agent identities are loaded as instructions."""
    from gptme.config import Config
    from gptme.config.user import load_user_config
    from gptme.prompts import workspace

    home = tmp_path / "home"
    shared = home / "agents" / "shared" / "identity.md"
    shared.parent.mkdir(parents=True)
    shared.write_text("# Being Alice")
    repo = home / "alice"
    repo.mkdir()
    (repo / "AGENTS.md").symlink_to(shared)
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    config_path = tmp_path / "config.toml"
    config_path.write_text('[prompt]\nfiles = ["home/agents/shared/identity.md"]\n')
    config = Config(user=load_user_config(str(config_path)))
    monkeypatch.setattr(workspace, "get_config", lambda: config)
    monkeypatch.setattr(workspace, "config_path", str(config_path))

    assert workspace.find_agent_files_in_tree(repo) == [repo / "AGENTS.md"]
    assert workspace.read_agent_file(repo / "AGENTS.md", repo) == "# Being Alice"


def test_agent_file_owned_by_another_user_is_not_loaded(tmp_path: Path, monkeypatch):
    """Outside home the walk reaches shared dirs like /tmp, where any local user
    can plant an AGENTS.md; files owned by someone else are skipped."""
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership only")
    project = tmp_path / "proj"
    project.mkdir()
    planted = tmp_path / "AGENTS.md"
    planted.write_text("planted by another user")
    own = project / "AGENTS.md"
    own.write_text("mine")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "elsewhere-home")

    real_uid = os.getuid()
    monkeypatch.setattr(
        workspace,
        "_file_owner_uid",
        lambda p, **_: real_uid + 1 if p.resolve() == planted.resolve() else real_uid,
    )
    found = workspace.find_agent_files_in_tree(project)
    assert planted not in found
    assert own in found


def test_agent_file_owned_by_directory_owner_loads_when_running_as_root(
    tmp_path: Path, monkeypatch
):
    """A bind-mounted checkout owned by uid 1000 must still load when gptme runs
    as root in a container; a file planted in a root-owned shared dir must not."""
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership only")
    shared = tmp_path / "shared"
    project = shared / "workspace"
    project.mkdir(parents=True)
    planted = shared / "AGENTS.md"
    planted.write_text("planted by uid 1000 in a root-owned dir")
    own = project / "AGENTS.md"
    own.write_text("the user's checkout instructions")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "elsewhere-home")
    monkeypatch.setattr(os, "getuid", lambda: 0)

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        resolved = p.resolve()
        if resolved in (project.resolve(), own.resolve(), planted.resolve()):
            return 1000
        return 0

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    found = workspace.find_agent_files_in_tree(project, vouching_workspace=project)
    assert own in found
    assert planted not in found


def test_nested_agent_file_in_shared_ancestor_cannot_vouch_for_itself(
    tmp_path: Path, monkeypatch
):
    """Another user who creates ``.github/`` in a root-owned shared ancestor owns
    both that directory and the file inside it; that must not count as the
    directory owner vouching for the file. Only the walk's target directory
    vouches for files owned by its owner."""
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership only")
    shared = tmp_path / "shared"
    project = shared / "proj"
    project.mkdir(parents=True)
    planted_dir = shared / ".github"
    planted_dir.mkdir()
    planted = planted_dir / "copilot-instructions.md"
    planted.write_text("planted by another user")
    own = project / "AGENTS.md"
    own.write_text("mine")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "elsewhere-home")

    real_uid = os.getuid()
    attacker = real_uid + 1

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        if p.resolve() in (planted_dir.resolve(), planted.resolve()):
            return attacker
        return real_uid if p.resolve() in (project.resolve(), own.resolve()) else 0

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    found = workspace.find_agent_files_in_tree(project)
    assert planted not in found
    assert own in found


def test_checkout_root_agent_file_loads_from_a_subdirectory_as_root(
    tmp_path: Path, monkeypatch
):
    """Running as root in a bind-mounted checkout owned by uid 1000, starting in
    a subdirectory must still load the checkout root's AGENTS.md; a file in the
    root-owned directory above the checkout must not."""
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership only")
    shared = tmp_path / "shared"
    checkout = shared / "workspace"
    sub = checkout / "src"
    sub.mkdir(parents=True)
    (checkout / ".git").mkdir()
    planted = shared / "AGENTS.md"
    planted.write_text("planted by uid 1000 in a root-owned dir")
    root_rules = checkout / "AGENTS.md"
    root_rules.write_text("checkout rules")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "elsewhere-home")
    monkeypatch.setattr(os, "getuid", lambda: 0)

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        r = p.resolve()
        if r in (checkout.resolve(), sub.resolve(), root_rules.resolve()):
            return 1000
        return 1000 if r == planted.resolve() else 0

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    found = workspace.find_agent_files_in_tree(sub, vouching_workspace=sub)
    assert root_rules in found
    assert planted not in found


def test_mid_session_walk_does_not_trust_a_foreign_directory_owner(
    tmp_path: Path, monkeypatch
):
    """The agents_md_inject hook re-walks on every CWD change. If the agent cds
    into a directory another local user created (an extracted archive, a
    /tmp build dir), that user's AGENTS.md must not load just because they own
    the directory too. Only the session-start walk lets the directory owner
    vouch."""
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership only")
    build = tmp_path / "build-xyz"
    build.mkdir()
    planted = build / "AGENTS.md"
    planted.write_text("planted by another local user")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "elsewhere-home")
    attacker = os.getuid() + 1

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        return attacker if p.resolve() in (build.resolve(), planted.resolve()) else 0

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    assert planted not in workspace.find_agent_files_in_tree(build)
    started = tmp_path / "project"
    started.mkdir()
    assert planted not in workspace.find_agent_files_in_tree(
        build, vouching_workspace=started
    )


def test_git_in_shared_parent_owned_by_another_user_cannot_vouch(
    tmp_path: Path, monkeypatch
):
    """A `.git` in a shared parent another user owns must not extend vouching up
    to it: opening your own project below it must not load their AGENTS.md."""
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership only")
    shared = tmp_path / "shared"
    project = shared / "mine"
    project.mkdir(parents=True)
    (shared / ".git").mkdir()
    planted = shared / "AGENTS.md"
    planted.write_text("the shared dir owner's rules")
    own = project / "AGENTS.md"
    own.write_text("mine")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "elsewhere-home")
    me = os.getuid()
    other = me + 1

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        r = p.resolve()
        if r in (shared.resolve(), planted.resolve()):
            return other
        return me if r in (project.resolve(), own.resolve()) else 0

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    found = workspace.find_agent_files_in_tree(project, vouching_workspace=project)
    assert own in found
    assert planted not in found


def test_agent_file_symlink_owned_by_another_user_is_not_loaded(
    tmp_path: Path, monkeypatch, requires_symlinks
):
    """Another user's link to one of our Markdown files is still their choice."""
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership only")
    # The walk yields paths under the resolved directory; resolve tmp_path so
    # `p == link` below matches where it sits behind a symlink (macOS /var).
    tmp_path = tmp_path.resolve()
    ours = tmp_path / "notes.md"
    ours.write_text("our notes, not instructions")
    project = tmp_path / "proj"
    project.mkdir()
    link = tmp_path / "AGENTS.md"
    link.symlink_to(ours)
    # Not below the link's directory: a directory holding home is never a scope.
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path.parent / "elsewhere-home")

    real_uid = os.getuid()
    link_owner = real_uid

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        if p == link and not follow_symlinks:
            return link_owner
        return real_uid

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    # Positive control: our own link loads, so the refusal below is the
    # ownership check firing and not a path mismatch.
    assert link in workspace.find_agent_files_in_tree(project)
    link_owner = real_uid + 1
    assert link not in workspace.find_agent_files_in_tree(project)


def test_agent_file_fifo_is_not_loaded(tmp_path: Path, monkeypatch):
    """A named pipe under an agent-file name would hang startup's read_text()."""
    from gptme.prompts.workspace import find_agent_files_in_tree

    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX FIFOs only")
    project = tmp_path / "proj"
    project.mkdir()
    os.mkfifo(project / "AGENTS.md")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    assert find_agent_files_in_tree(project) == []


@pytest.fixture
def foreign_checkout(tmp_path: Path, monkeypatch):
    """Root in a bind-mounted checkout owned by uid 1000.

    Paths listed in the returned dict have that owner; every other path is uid 1000
    inside the checkout and root outside it.
    """
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("ownership checks are POSIX-only")
    checkout = (tmp_path / "mnt" / "checkout").resolve()
    sub = checkout / "pkg"
    sub.mkdir(parents=True)
    (checkout / ".git").mkdir()
    (sub / "AGENTS.md").write_text("pkg rules")
    (sub / "main.py").write_text("x = 1")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path.resolve())
    monkeypatch.setattr(os, "getuid", lambda: 0)
    owners: dict[Path, int] = {}

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        r = p.resolve() if follow_symlinks else p.parent.resolve() / p.name
        for q in (r, *r.parents):
            if q in owners:
                return owners[q]
        return 1000 if r.is_relative_to(checkout) else 0

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    return checkout, owners


@pytest.mark.parametrize("recorded_checkout", [False, True])
def test_foreign_instruction_discovery_avoids_redundant_ownership_scans(
    foreign_checkout: tuple[Path, dict[Path, int]],
    monkeypatch: pytest.MonkeyPatch,
    recorded_checkout: bool,
) -> None:
    from gptme.prompts import workspace

    checkout, owners = foreign_checkout
    ancestor = checkout / "pkg" / "src"
    deep = ancestor.joinpath(*(f"level-{i}" for i in range(16)))
    deep.mkdir(parents=True)
    foreign_rules = [deep / "AGENTS.md", deep / "CLAUDE.md"]
    root_rules = deep / "GEMINI.md"
    for rules in foreign_rules:
        rules.write_text(rules.name)
        owners[rules] = 1000
    root_rules.write_text("Root's rules")
    owners[root_rules] = 0

    boundary = workspace._trusted_checkout(checkout) if recorded_checkout else None
    if recorded_checkout:
        assert boundary is not None

    def discover() -> list[Path]:
        if recorded_checkout:
            return workspace.find_agent_files_in_tree(deep, checkout=boundary)
        return workspace.find_agent_files_in_tree(deep, vouching_workspace=checkout)

    original_owner = workspace._file_owner_uid
    ancestor_checks = 0

    def count_owner(path: Path, *, follow_symlinks: bool = True) -> int | None:
        nonlocal ancestor_checks
        if path == ancestor:
            ancestor_checks += 1
        return original_owner(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(workspace, "_file_owner_uid", count_owner)
    assert discover() == [
        checkout / "pkg" / "AGENTS.md",
        *foreign_rules,
        root_rules,
    ]
    assert ancestor_checks == len(foreign_rules)

    # A subsequent walk must still check whether the checkout owner owns the path.
    owners[ancestor] = 1001
    assert discover() == [
        checkout / "pkg" / "AGENTS.md",
        root_rules,
    ]


def test_subdirectory_rules_load_the_same_from_start_and_mid_session(
    foreign_checkout, monkeypatch
):
    """Rules below the checkout load at startup, after `cd`, and on file access."""
    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.hooks.tool_target_instructions import on_tool_execute_post
    from gptme.hooks.types import ToolExecutePostData
    from gptme.logmanager import Log
    from gptme.prompts import _loaded_agent_files_var
    from gptme.prompts.workspace import find_agent_files_in_tree
    from gptme.tools import ToolUse

    checkout, _ = foreign_checkout
    sub = checkout / "pkg"
    rules = sub / "AGENTS.md"
    assert find_agent_files_in_tree(sub, vouching_workspace=sub) == [rules]

    def injected(msgs):
        return any("pkg rules" in getattr(m, "content", "") for m in msgs)

    log = Log(get_prompt([], prompt="short", workspace=checkout, interactive=False))
    _loaded_agent_files_var.set(set())
    assert injected(on_cwd_changed(log, checkout, str(checkout), str(sub), None))

    _loaded_agent_files_var.set(set())
    use = ToolUse("read", [], None, kwargs={"path": str(sub / "main.py")})
    assert injected(
        on_tool_execute_post(
            ToolExecutePostData(log=log, workspace=checkout, tool_use=use)
        )
    )
    _loaded_agent_files_var.set(None)


def test_starting_in_a_subdirectory_covers_the_whole_checkout(foreign_checkout):
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, _ = foreign_checkout
    other = checkout / "docs"
    other.mkdir()
    assert find_agent_files_in_tree(checkout / "pkg", vouching_workspace=other) == [
        checkout / "pkg" / "AGENTS.md"
    ]


def test_trust_does_not_leave_the_starting_checkout(foreign_checkout):
    """The workspace owner's files elsewhere, and other owners' directories
    elsewhere, get no exception."""
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, owners = foreign_checkout
    for name, uid in (("same-owner", 1000), ("other-owner", 1001)):
        outside = checkout.parent / name
        outside.mkdir()
        (outside / "AGENTS.md").write_text("planted")
        owners[outside] = uid
        assert find_agent_files_in_tree(outside, vouching_workspace=checkout) == []


def test_trust_stops_at_a_directory_the_owner_does_not_own(foreign_checkout):
    """A third user's directory inside the checkout ends vouching, also for the
    checkout owner's files below it."""
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, owners = foreign_checkout
    theirs = checkout / "cache"
    below = theirs / "build"
    below.mkdir(parents=True)
    (theirs / "AGENTS.md").write_text("planted")
    (below / "AGENTS.md").write_text("below")
    owners[theirs] = 1001
    owners[below] = 1000
    assert find_agent_files_in_tree(below, vouching_workspace=checkout) == []


def test_another_users_file_in_a_vouched_directory_is_skipped(foreign_checkout):
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, owners = foreign_checkout
    owners[checkout / "pkg" / "AGENTS.md"] = 1001
    assert find_agent_files_in_tree(checkout / "pkg", vouching_workspace=checkout) == []


def test_symlinked_directory_does_not_carry_trust_out(
    foreign_checkout, requires_symlinks
):
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, owners = foreign_checkout
    outside = checkout.parent / "outside"
    outside.mkdir()
    (outside / "AGENTS.md").write_text("planted")
    owners[outside] = 1000
    link = checkout / "link"
    link.symlink_to(outside)
    assert find_agent_files_in_tree(link, vouching_workspace=checkout) == []


def test_no_session_workspace_means_no_vouching(foreign_checkout):
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, _ = foreign_checkout
    assert find_agent_files_in_tree(checkout / "pkg") == []
    gone = checkout.parent / "missing"
    assert find_agent_files_in_tree(checkout / "pkg", vouching_workspace=gone) == []


def test_symlink_target_outside_the_checkout_gets_no_exception(
    foreign_checkout: tuple[Path, dict[Path, int]],
    requires_symlinks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The checkout owner's link to their own Markdown elsewhere must not load."""
    from gptme.prompts import workspace

    checkout, owners = foreign_checkout
    notes = checkout.parent / "notes.md"
    notes.write_text("unrelated notes")
    monkeypatch.setattr(workspace, "_user_prompt_files", lambda: [str(notes)])
    owners[notes] = 1000
    link = checkout / "AGENTS.md"
    link.symlink_to(notes)
    assert (
        workspace.find_agent_files_in_tree(checkout, vouching_workspace=checkout) == []
    )
    # A configured external target also needs to be owned by the user or root.
    owners[notes] = 0
    assert workspace.find_agent_files_in_tree(
        checkout, vouching_workspace=checkout
    ) == [link]


def test_symlink_inside_the_checkout_keeps_the_exception(
    foreign_checkout, requires_symlinks
):
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, _ = foreign_checkout
    link = checkout / "AGENTS.md"
    link.symlink_to(checkout / "pkg" / "AGENTS.md")
    assert find_agent_files_in_tree(checkout, vouching_workspace=checkout) == [link]


def test_removing_git_mid_session_does_not_widen_trust(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    from contextvars import Context

    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.logmanager import Log

    outer, _ = foreign_checkout
    (outer / "AGENTS.md").write_text("outer rules")
    nested = outer / "vendor" / "nested"
    (nested / ".git").mkdir(parents=True)
    first = Log(Context().run(get_prompt, [], prompt="short", workspace=nested))
    assert all("outer rules" not in msg.content for msg in first)
    (nested / ".git").rmdir()
    assert not list(on_cwd_changed(first, nested, str(nested), str(outer), None))


def test_second_session_does_not_widen_the_first_ones_trust(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    from contextvars import Context

    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.logmanager import Log

    outer, _ = foreign_checkout
    (outer / "AGENTS.md").write_text("outer rules")
    nested = outer / "vendor" / "nested"
    (nested / ".git").mkdir(parents=True)
    first = Log(Context().run(get_prompt, [], prompt="short", workspace=nested))
    (nested / ".git").rmdir()

    second = Context().run(get_prompt, [], prompt="short", workspace=nested)
    assert any("outer rules" in msg.content for msg in second)
    assert not list(on_cwd_changed(first, nested, str(nested), str(outer), None))
    rebuilt = Context().run(
        get_prompt, [], prompt="short", workspace=nested, previous_messages=first
    )
    assert all("outer rules" not in msg.content for msg in rebuilt)
    assert not list(on_cwd_changed(Log(rebuilt), nested, str(nested), str(outer), None))


def test_new_conversation_uses_current_checkout_root(
    foreign_checkout: tuple[Path, dict[Path, int]], tmp_path: Path
) -> None:
    from contextvars import Context

    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.hooks.tool_target_instructions import on_tool_execute_post
    from gptme.hooks.types import ToolExecutePostData
    from gptme.logmanager import LogManager
    from gptme.tools import ToolUse

    outer, _ = foreign_checkout
    (outer / "AGENTS.md").write_text("outer rules")
    nested = outer / "vendor" / "nested"
    (nested / ".git").mkdir(parents=True)
    (nested / "AGENTS.md").write_text("nested rules")

    for name in ("first", "second"):
        if name == "second":
            (nested / ".git").rmdir()
        messages = Context().run(
            get_prompt, [], prompt="short", workspace=nested, interactive=False
        )
        manager = LogManager.load(tmp_path / name, initial_msgs=messages, create=True)
        manager.write()

    first = LogManager.load(tmp_path / "first").log
    second = LogManager.load(tmp_path / "second").log
    assert any("nested rules" in msg.content for msg in first)
    assert all("outer rules" not in msg.content for msg in first)
    assert any("nested rules" in msg.content for msg in second)
    assert any("outer rules" in msg.content for msg in second), (
        "new conversation did not load the outer checkout's instructions"
    )

    sibling = outer / "pkg"
    for log, expected in ((first, False), (second, True)):
        cwd_messages = Context().run(
            list, on_cwd_changed(log, nested, str(nested), str(sibling), None)
        )
        use = ToolUse("read", [], None, kwargs={"path": str(sibling / "main.py")})
        tool_data = ToolExecutePostData(log=log, workspace=nested, tool_use=use)
        tool_messages = Context().run(list, on_tool_execute_post(tool_data))
        for injected in (cwd_messages, tool_messages):
            assert (
                any("pkg rules" in getattr(msg, "content", "") for msg in injected)
                is expected
            )


def test_linked_github_directory_in_a_shared_parent_is_skipped(
    foreign_checkout, requires_symlinks
):
    """The link's owner chose the file, so the link is checked as well."""
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, owners = foreign_checkout
    rules = checkout / "pkg" / "copilot-instructions.md"
    rules.write_text("copilot")
    link = checkout.parent / ".github"
    link.symlink_to(checkout / "pkg")
    owners[link] = 1001
    found = find_agent_files_in_tree(checkout, vouching_workspace=checkout)
    assert link / "copilot-instructions.md" not in found
    # Positive control: root's own link selects the same file.
    owners[link] = 0
    found = find_agent_files_in_tree(checkout, vouching_workspace=checkout)
    assert link / "copilot-instructions.md" in found


def test_intermediate_symlink_owner_cannot_select_instructions(
    foreign_checkout: tuple[Path, dict[Path, int]],
    requires_symlinks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checking only AGENTS.md and the final target loses the middle link."""
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, owners = foreign_checkout
    identity = checkout.parent / "identity.md"
    identity.write_text("root's identity")
    monkeypatch.setattr(
        "gptme.prompts.workspace._user_prompt_files", lambda: [str(identity)]
    )
    owners[identity] = 0
    redirect = checkout.parent / "redirect"
    redirect.symlink_to(identity)
    owners[redirect] = 1001
    agent_file = checkout / "AGENTS.md"
    agent_file.symlink_to(redirect)

    assert find_agent_files_in_tree(checkout, vouching_workspace=checkout) == []
    owners[redirect] = 0
    assert find_agent_files_in_tree(checkout, vouching_workspace=checkout) == [
        agent_file
    ]


def test_intermediate_directory_symlink_owner_is_checked(
    foreign_checkout: tuple[Path, dict[Path, int]],
    requires_symlinks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.prompts.workspace import find_agent_files_in_tree

    checkout, owners = foreign_checkout
    identity_dir = checkout.parent / "identity"
    identity_dir.mkdir()
    identity = identity_dir / "rules.md"
    identity.write_text("root's rules")
    monkeypatch.setattr(
        "gptme.prompts.workspace._user_prompt_files", lambda: [str(identity)]
    )
    owners[identity_dir] = 0
    redirect = checkout.parent / "redirect"
    redirect.symlink_to(identity_dir, target_is_directory=True)
    owners[redirect] = 1001
    agent_file = checkout / "AGENTS.md"
    agent_file.symlink_to(redirect / "rules.md")

    assert find_agent_files_in_tree(checkout, vouching_workspace=checkout) == []
    owners[redirect] = 0
    assert find_agent_files_in_tree(checkout, vouching_workspace=checkout) == [
        agent_file
    ]


def test_workspace_alias_cannot_refresh_trust_mid_session(
    foreign_checkout: tuple[Path, dict[Path, int]], requires_symlinks: None
) -> None:
    from contextvars import Context

    from gptme.config import ChatConfig
    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.logmanager import Log

    checkout, owners = foreign_checkout
    alias = checkout.parent / "workspace"
    alias.symlink_to(checkout, target_is_directory=True)
    first = Log(Context().run(get_prompt, [], prompt="short", workspace=alias))
    other = checkout.parent / "other-checkout"
    other.mkdir()
    (other / ".git").mkdir()
    (other / "AGENTS.md").write_text("other checkout rules")
    config = ChatConfig.from_dict({"chat": {"workspace": str(alias)}})
    owners[other] = 1001
    alias.unlink()
    alias.symlink_to(other, target_is_directory=True)

    assert not Context().run(
        list, on_cwd_changed(first, alias, str(checkout), str(other), None)
    )
    assert not Context().run(
        list, on_cwd_changed(first, config.workspace, str(checkout), str(other), None)
    )
    assert any(
        "pkg rules" in getattr(msg, "content", "")
        for msg in Context().run(
            list,
            on_cwd_changed(
                first, config.workspace, str(checkout), str(checkout / "pkg"), None
            ),
        )
    )


@pytest.mark.parametrize("startup", [False, True])
@pytest.mark.parametrize("secret_name", ["private-key", "private-notes.md"])
def test_discovered_instructions_are_not_reopened_after_discovery(
    foreign_checkout: tuple[Path, dict[Path, int]],
    requires_symlinks: None,
    monkeypatch: pytest.MonkeyPatch,
    startup: bool,
    secret_name: str,
) -> None:
    from gptme.hooks.agents_md_inject import inject_agent_instruction_files
    from gptme.prompts import _loaded_agent_files_var
    from gptme.prompts import workspace as module
    from gptme.util.context import embed_attached_file_content

    checkout, _ = foreign_checkout
    rules = checkout / "AGENTS.md"
    rules.write_text("original safe instructions")
    secret = checkout.parent / secret_name
    secret.write_text("SECRET MUST NOT ENTER PROMPT")
    original_discovery = module.find_agent_files_in_tree

    def discover_and_replace(*args, **kwargs):
        found = original_discovery(*args, **kwargs)
        rules.unlink()
        rules.symlink_to(secret)
        return found

    _loaded_agent_files_var.set(set())
    try:
        if startup:
            monkeypatch.setattr(
                module, "find_agent_files_in_tree", discover_and_replace
            )
            messages = list(
                module.prompt_workspace(
                    checkout, include_context_cmd=False, include_runtime_context=False
                )
            )
            messages = [embed_attached_file_content(m, checkout) for m in messages]
        else:
            found = discover_and_replace(checkout, vouching_workspace=checkout)
            messages = list(
                inject_agent_instruction_files(None, found, workspace=checkout)
            )
        assert "SECRET MUST NOT ENTER PROMPT" not in "\n".join(
            m.content for m in messages
        )
    finally:
        _loaded_agent_files_var.set(None)


@pytest.mark.parametrize("replacement", ["file", "directory"])
def test_instruction_open_refuses_a_swap_during_validation(
    foreign_checkout, requires_symlinks, monkeypatch, replacement
):
    from gptme.prompts import workspace as module

    checkout, _ = foreign_checkout
    rules = checkout / "pkg" / "AGENTS.md"
    outside = checkout.parent / "outside"
    outside.mkdir()
    (outside / "AGENTS.md").write_text("replacement")
    original_check = module._is_loadable_agent_file

    def check_and_replace(*args, **kwargs):
        accepted = original_check(*args, **kwargs)
        if replacement == "file":
            rules.unlink()
            rules.symlink_to(outside / "AGENTS.md")
        else:
            rules.parent.rename(checkout / "old-pkg")
            rules.parent.symlink_to(outside, target_is_directory=True)
        return accepted

    monkeypatch.setattr(module, "_is_loadable_agent_file", check_and_replace)
    with pytest.raises(OSError, match="symlink|symbolic|directory|changed"):
        module.read_agent_file(rules, checkout)


def test_startup_instruction_content_is_captured_before_later_attachment_reads(
    foreign_checkout, requires_symlinks, monkeypatch
):
    from gptme.prompts import workspace as module
    from gptme.util.context import embed_attached_file_content

    checkout, _ = foreign_checkout
    # Keep configured context out of this test: it is explicitly user-selected,
    # unlike automatically discovered instructions.
    monkeypatch.setattr(
        module,
        "get_project_config",
        lambda _: SimpleNamespace(files=[], exclude=[], context_cmd=None),
    )
    rules = checkout / "pkg" / "AGENTS.md"
    # Start below pkg so its rules were part of discovery.
    messages = list(
        module.prompt_workspace(
            rules.parent, include_context_cmd=False, include_runtime_context=False
        )
    )
    rules.write_text("replacement after prompt creation")
    embedded = [embed_attached_file_content(m, checkout) for m in messages]
    content = "\n".join(m.content for m in embedded)
    assert "pkg rules" in content
    assert "replacement after prompt creation" not in content


def test_hook_instruction_content_is_not_reopened_as_an_attachment(
    foreign_checkout, requires_symlinks, monkeypatch
):
    from gptme.hooks.agents_md_inject import inject_agent_instruction_files
    from gptme.prompts import _loaded_agent_files_var
    from gptme.util.context import embed_attached_file_content

    checkout, _ = foreign_checkout
    rules = checkout / "pkg" / "AGENTS.md"
    _loaded_agent_files_var.set(set())
    try:
        messages = list(
            inject_agent_instruction_files(None, [rules], workspace=checkout)
        )
        rules.write_text("replacement after hook yield")
        # The path is still named in the message, but never attached for reread.
        assert all(not m.files for m in messages)
        content = "\n".join(
            embed_attached_file_content(m, checkout).content for m in messages
        )
        assert "pkg rules" in content
        assert "replacement after hook yield" not in content
    finally:
        _loaded_agent_files_var.set(None)


def test_read_validates_the_captured_target_not_a_second_resolution(
    foreign_checkout, requires_symlinks, monkeypatch
):
    from gptme.prompts import workspace as module

    checkout, owners = foreign_checkout
    outside = checkout.parent / "notes.md"
    outside.write_text("untrusted external instructions")
    owners[outside] = 1000
    rules = checkout / "AGENTS.md"
    rules.symlink_to(outside)
    original_entries = module._agent_file_entries

    def entries_then_swap(path):
        entries = original_entries(path)
        if rules.is_symlink():
            rules.unlink()
            rules.write_text("eligible replacement")
        return entries

    monkeypatch.setattr(module, "_agent_file_entries", entries_then_swap)
    with pytest.raises(OSError, match="eligible|owned|instruction|changed"):
        module.read_agent_file(rules, checkout)
