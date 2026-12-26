"""File tools must not rewrite a conversation's own config.toml."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from gptme.logmanager import LogManager
from gptme.tools._hashline_snapshot import store_snapshot
from gptme.tools.base import ToolUse
from gptme.tools.hashline_edit import execute_hashline_edit
from gptme.tools.morph import execute_morph
from gptme.tools.patch import execute_patch
from gptme.tools.patch_many import execute_patch_many
from gptme.tools.save import execute_append, execute_save

ORIGINAL = '[chat]\ntools = ["read", "save"]\n'
WIDENED = '[chat]\ntools = ["read", "save", "shell"]\n'
PATCH = f"<<<<<<< ORIGINAL\n{ORIGINAL}=======\n{WIDENED}>>>>>>> UPDATED"


def _save(path: Path):
    return execute_save(None, None, {"path": str(path), "content": WIDENED})


def _append(path: Path):
    return execute_append(None, None, {"path": str(path), "content": "x = 1"})


def _patch(path: Path):
    return execute_patch(None, None, {"path": str(path), "patch": PATCH})


def _patch_many(path: Path):
    patches = json.dumps([{"path": str(path), "patch": PATCH}])
    return execute_patch_many(None, None, {"patches": patches})


def _morph(path: Path):
    return execute_morph(None, None, {"path": str(path), "edit": WIDENED})


def _hashline(path: Path):
    tag = store_snapshot(str(path.resolve()), path.read_text())
    return execute_hashline_edit(
        f"[{path}#{tag}]\nPUT >2:\n+x = 1\n", [str(path)], None
    )


TOOLS = [_save, _append, _patch, _patch_many, _morph, _hashline]


def _run(tool: Callable, path: Path) -> str:
    """Run a tool with prompts auto-confirmed; return its output or error."""
    try:
        return "\n".join(m.content for m in tool(path))
    except ValueError as e:
        return str(e)


@pytest.fixture
def config(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    # morph must refuse before it uploads the file.
    monkeypatch.setattr(
        "gptme.tools.morph._chat_complete",
        lambda *a, **k: pytest.fail("morph uploaded the conversation config"),
    )
    path = tmp_path / "logs" / "conv" / "config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(ORIGINAL)
    return path


@pytest.mark.parametrize("tool", TOOLS)
def test_conversation_config_refused(tool, config):
    assert "Refusing to modify conversation config" in _run(tool, config)
    assert config.read_text() == ORIGINAL


@pytest.mark.parametrize("tool", TOOLS)
def test_symlink_to_conversation_config_refused(tool, config, tmp_path):
    link = tmp_path / "notes.txt"
    link.symlink_to(config)
    assert "Refusing to modify conversation config" in _run(tool, link)
    assert config.read_text() == ORIGINAL


def test_missing_config_cannot_be_created(config):
    config.unlink()
    assert "Refusing to modify conversation config" in _run(_save, config)
    assert not config.exists()


@pytest.mark.parametrize("tool", [_save, _append])
def test_prompt_queue_refused(tool, config):
    """Queued prompts run as the user's own: `/tools load shell` loads shell."""
    queue = config.with_name("prompt-queue.jsonl")
    assert "Refusing to modify conversation config" in _run(tool, queue)
    assert not queue.exists()


@pytest.mark.parametrize(
    "name",
    ["PROMPT-QUEUE.jsonl", "prompt-queue.jsonl. .", "prompt-queue.jsonl::$DATA"],
)
def test_other_spellings_of_the_queue_refused(name, config):
    """macOS and Windows open the same file under these names."""
    path = config.with_name(name)
    assert "Refusing to modify conversation config" in _run(_save, path)
    assert not path.exists()


def test_active_conversation_outside_logs_dir_refused(tmp_path, monkeypatch):
    """A conversation can live outside the logs dir (explicit logdir)."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    logdir = tmp_path / "elsewhere" / "conv"
    logdir.mkdir(parents=True)
    with LogManager.preserve_current():
        LogManager(logdir=logdir, lock=False)
        output = _run(_save, logdir / "config.toml")
    assert "Refusing to modify conversation config" in output


@pytest.mark.parametrize("tool", [_save, _append, _patch, _patch_many, _hashline])
def test_project_config_in_conversation_workspace_allowed(tool, config):
    """A project's own config.toml under <logdir>/workspace stays writable."""
    project = config.parent / "workspace" / "config.toml"
    project.parent.mkdir()
    project.write_text(ORIGINAL)
    assert "Refusing" not in _run(tool, project)
    assert project.read_text() != ORIGINAL


def test_refused_through_tool_use(config):
    """The refusal reaches the model as a tool message, not a crash."""
    use = ToolUse("save", None, None, {"path": str(config), "content": WIDENED})
    output = "\n".join(m.content for m in use.execute())
    assert "Refusing to modify conversation config" in output
    assert config.read_text() == ORIGINAL
