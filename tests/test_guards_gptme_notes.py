"""gptme's own memory, lessons and skills are notes, not logins, to the file tools."""

import shutil
from pathlib import Path

import pytest

from gptme.guards import check
from gptme.guards.secret_path import _is_secret_path, reads_secret
from gptme.hooks.guardrails import (
    _file_tool_secret_path_reason,
    _ipython_secret_path_reason,
    _patch_many_secret_path_reason,
    _rag_index_secret_path_reason,
    _read_secret_path_reason,
)
from gptme.tools.base import ToolUse

LOGINS = ("config.toml", "config.local.toml", "credentials.toml", "twitter.json")
LOGIN_DIRS = ("credentials", "auth", "oauth", "mcp-oauth")
HINT = "use the read, save, append and patch tools"


@pytest.fixture(params=["default", "xdg", "linked"])
def config_dir(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """gptme's config directory: the usual one, a moved one, and a link to dotfiles."""
    home = tmp_path / "home"
    work = home / "work"
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.chdir(work)
    config = home / ".config" / "gptme"
    if request.param == "xdg":
        monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
        config = home / "xdg" / "gptme"
    if request.param == "linked":
        (home / "dotfiles" / "agent").mkdir(parents=True)
        config.parent.mkdir()
        config.symlink_to(home / "dotfiles" / "agent")
    for name in ("memory", "lessons", "skills", *LOGIN_DIRS):
        (config / name).mkdir(parents=True)
        (config / name / "a.md").write_text("walnuts\n", encoding="utf-8")
    for name in LOGINS:
        (config / name).write_text('key = "sk-123"\n', encoding="utf-8")
    (config / "memory" / "link.md").symlink_to(config / "twitter.json")
    (config / "memory" / "up").symlink_to(config)
    return config


def _reasons(path: str) -> list[str | None]:
    """What each kind of file tool answers for ``path``."""
    patch = f"=== PATH: {path} ===\n<<<<<<< ORIGINAL\na\n=======\nb\n>>>>>>> UPDATED"
    return [
        *(
            _file_tool_secret_path_reason(ToolUse(tool, [path], "x"))
            for tool in ("save", "append", "patch", "morph")
        ),
        _read_secret_path_reason(ToolUse("read", [], path)),
        _patch_many_secret_path_reason(ToolUse("patch_many", [], patch)),
    ]


@pytest.mark.parametrize("folder", ["memory", "lessons", "skills"])
@pytest.mark.parametrize("name", ["a.md", "new.md", "deep/er/new.md", "tea [green].md"])
def test_file_tools_open_notes(config_dir: Path, folder: str, name: str) -> None:
    assert _reasons(f"{config_dir}/{folder}/{name}") == [None] * 6


def test_file_tools_open_notes_by_other_spellings(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_home = config_dir.relative_to(Path.home())
    assert _reasons(f"~/{in_home}/memory/a.md") == [None] * 6
    assert _reasons(f"../{in_home}/memory/a.md") == [None] * 6
    monkeypatch.chdir(config_dir / "memory")
    assert _reasons("a.md") == [None] * 6


@pytest.mark.parametrize(
    "path",
    [
        *LOGINS,
        *(f"{folder}/a.md" for folder in LOGIN_DIRS),
        "",
        "new-login",
        "memory.toml",
        "memory-old/a.md",
        "memory/../twitter.json",
        "memory/deep/../../twitter.json",
        "skills/../oauth/a.md",
        "memory/link.md",
        "memory/up/twitter.json",
        "memory/up/oauth/a.md",
        "skills/x/.env",
        "skills/x/server.pem",
    ],
)
def test_file_tools_open_nothing_else(config_dir: Path, path: str) -> None:
    assert all(_reasons(f"{config_dir}/{path}"))


def test_note_folder_that_is_a_link(config_dir: Path) -> None:
    """Judged by the real target: a link out of the config directory stays refused."""
    for folder, target in (("lessons", config_dir / "oauth"), ("skills", Path.cwd())):
        shutil.rmtree(config_dir / folder)
        (config_dir / folder).symlink_to(target)
        assert all(_reasons(f"{config_dir}/{folder}/a.md"))


def test_link_to_another_secret(config_dir: Path) -> None:
    (config_dir / "memory" / "ssh.md").symlink_to(Path.home() / ".ssh" / "config")
    assert all(_reasons(f"{config_dir}/memory/ssh.md"))


@pytest.mark.parametrize(
    "command",
    [
        "cat {memory}/a.md",
        "rm {memory}/a.md",
        "ls {memory}",
        "cat {memory}/*.md",
        "echo tea >> {memory}/a.md",
        "cd {memory} && cat ../twitter.json",
        "git -C {memory} log -p",
        "tr a b < {memory}/l*.md",
    ],
)
def test_shell_stays_closed_and_names_the_tools(config_dir: Path, command: str) -> None:
    memory = config_dir / "memory"
    decision = check(command.format(memory=memory), cwd=Path.cwd(), env={})
    assert (decision.action, decision.rule) == ("deny", "secret-path")
    assert HINT in decision.reason


@pytest.mark.parametrize("path", ["twitter.json", "memory/link.md", "memory/.env"])
def test_no_hint_for_logins(config_dir: Path, path: str) -> None:
    decision = check(f"cat {config_dir}/{path}", cwd=Path.cwd(), env={})
    assert decision.action == "deny"
    assert HINT not in decision.reason


@pytest.mark.parametrize("command", ["cat .e*", "cat key", "cat ~/.ssh/id_rsa"])
def test_no_hint_for_other_secrets(config_dir: Path, command: str) -> None:
    """A glob or a link is secret for what it leads to, not by its own name."""
    Path(".env").write_text("KEY=sk-123\n", encoding="utf-8")
    Path("key").symlink_to(Path.home() / ".ssh" / "id_rsa")
    decision = check(command, cwd=Path.cwd(), env={})
    assert decision.action == "deny"
    assert HINT not in decision.reason


def test_everything_else_stays_closed(config_dir: Path) -> None:
    """A check that doesn't ask for the notes doesn't get them, also after one that did."""
    memory = f"{config_dir}/memory"
    assert _reasons(f"{memory}/a.md") == [None] * 6
    assert _is_secret_path(f"{memory}/a.md")
    assert reads_secret(f"cat {memory}/a.md", Path.cwd())
    assert _ipython_secret_path_reason(f"open('{memory}/a.md').read()")
    code = f"rag_index('{memory}')"
    assert _rag_index_secret_path_reason(ToolUse("rag", [], code))
    assert _rag_index_secret_path_reason(ToolUse("rag.rag_index", [memory], None))
