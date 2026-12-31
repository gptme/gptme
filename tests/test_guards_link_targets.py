"""Where a link leads: one the command is about to make, and a linked config folder."""

import os
from pathlib import Path

import pytest

from gptme.guards import check
from gptme.guards.secret_path import _is_secret_path
from gptme.hooks.guardrails import (
    _file_tool_secret_path_reason,
    _ipython_secret_path_reason,
)
from gptme.tools.base import ToolUse

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX paths")


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    work = home / "work"
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(work)
    return work


def _action(command: str, cwd: Path) -> str:
    return check(command, cwd=cwd, env={}).action


@pytest.mark.parametrize(
    "command",
    [
        "mkdir a && ln -s ../../.config/gptme a/cfg && grep -R key a",
        "mkdir a\nln -s ../../.ssh a/k\ngrep -R key a",
        "mkdir a && ln -s ../../.ssh a",
        "ln -s ../../.ssh a/",
        "ln -sfn ../../.ssh a/k",
        "ln -s notes ../../.ssh a",
        "cd a && ln -s ../../.ssh k",
        "cd a && ln -s ../../../.ssh b/k",
        "ln -s -t a ../../.ssh",
        "ln -st a ../../.ssh",
        "ln -sta ../../.ssh",
        "ln --symbolic --target-directory=a ../../.ssh",
        "ln --sym --target a ../../.ssh",
        "ln -s -S .bak ../../.ssh a/k",
        "ln -s ../../../.ssh a/b/k --suf .bak",
        "ln -s -- ../../.ssh a/k",
        "ln ../../.ssh a/k -s",
        "ln -s ../../.ssh ~/work/a/k",
        "/bin/ln -s ../../.ssh a/k",
        "sudo ln -s ../../.ssh a/k",
        "bash -c 'ln -s ../../.ssh a/k'",
        "(ln -s ../../.ssh a/k)",
    ],
)
def test_target_is_read_from_the_folder_of_the_link(command: str, work: Path) -> None:
    assert _action(command, work) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "ln -s ../src/lib a/lib",
        "cd a && ln -s ../../src/lib b/lib",
        "ln -s ../../.venv a/.venv",
        "ln -sfn ../other/node_modules web/node_modules",
        "ln -s ~/work/lib a/lib",
        "ln -s lib",
        "ln -s",
        "ln -s -t",
        "ln notes a/b",
        "echo ln -s ../../.ssh a/k",
    ],
)
def test_ordinary_links_stay_allowed(command: str, work: Path) -> None:
    assert _action(command, work) == "allow"


@pytest.mark.parametrize("name", [".ssh", ".config/gptme"])
def test_linked_folder_is_secret_where_it_really_is(name: str, work: Path) -> None:
    real = work.parent / "dotfiles" / "folder"
    real.mkdir(parents=True)
    (real / "settings").write_text("key\n", encoding="utf-8")
    (real.parent / "vimrc").write_text("x\n", encoding="utf-8")
    link = work.parent / name
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(real)
    (work / "notes").symlink_to(real / "settings")
    (work / "folder").symlink_to("../dotfiles/folder")

    for path in ("notes", "folder/settings", "~/dotfiles/folder/settings"):
        assert _action(f"cat {path}", work) == "deny", path
        assert _file_tool_secret_path_reason(ToolUse("patch", [path], "x")), path
    assert _action("cat ~/dotfiles/vimrc", work) == "allow"
    assert not _file_tool_secret_path_reason(
        ToolUse("patch", ["~/dotfiles/vimrc"], "x")
    )


@pytest.mark.parametrize("target", [".", "/"])
def test_folder_linked_to_home_does_not_make_everything_secret(
    target: str, work: Path
) -> None:
    (work.parent / ".aws").symlink_to(target)
    (work / "notes").write_text("x\n", encoding="utf-8")
    assert _action("cat notes ~/work/notes", work) == "allow"


def test_login_file_linked_to_dev_null_does_not_make_it_secret(work: Path) -> None:
    (work.parent / ".pgpass").symlink_to("/dev/null")
    (work / "notes").write_text("x\n", encoding="utf-8")
    assert _action("cat notes 2>/dev/null >/dev/null", work) == "allow"
    assert _action("cat ~/.pgpass", work) == "deny"


def test_linked_folders_are_looked_up_once_per_check(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not per word: the strings of a Python cell can run into the thousands."""
    calls: list[str] = []
    real = os.path.realpath

    def counting(path, *args, **kwargs):
        calls.append(os.fspath(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", counting)
    words = [f"file{i}" for i in range(50)]
    checks = {
        "shell": lambda: _action(f"cat {' '.join(words)}", work),
        "python": lambda: _ipython_secret_path_reason(repr(words), work),
        "one path": lambda: _is_secret_path("a/../b", work),
    }
    for name, run in checks.items():
        calls.clear()
        run()
        assert calls.count(str(work.parent / ".ssh")) == 1, name


@pytest.mark.parametrize(
    ("folder", "path", "secret"),
    [
        ("gptme", "memory/note.md", False),
        ("gptme", "config.local.toml", True),
        ("ssh", "memory/note.md", True),
    ],
)
def test_only_gptmes_own_linked_folder_has_notes(
    folder: str, path: str, secret: bool, work: Path
) -> None:
    home = work.parent
    (home / ".config").mkdir()
    for name, link in (("gptme", ".config/gptme"), ("ssh", ".ssh")):
        real = home / "dotfiles" / name
        (real / "memory").mkdir(parents=True)
        (home / link).symlink_to(real)
    target = str(home / "dotfiles" / folder / path)
    tool = ToolUse("patch", [target], "x")
    assert (_file_tool_secret_path_reason(tool) is not None) is secret


def test_link_made_through_a_linked_folder(work: Path) -> None:
    """The target is read from the real folder behind ``deep``, not from its name."""
    (work.parent / ".ssh").mkdir()
    (work.parent / "x" / "y").mkdir(parents=True)
    (work / "deep").symlink_to(work.parent / "x" / "y")
    assert _action("ln -s ../../.ssh deep/k && grep -R key deep/k", work) == "deny"
    assert _action("ln -s ../../notes deep/k && grep -R key deep/k", work) == "allow"


def test_reader_is_judged_from_the_last_cd(work: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    assert _action(f"cd ~ && (cd {other} && cat .ssh/deploy)", work) == "allow"
    assert _action(f"cd {other} && (cd ~ && cat .ssh/deploy)", work) == "deny"
