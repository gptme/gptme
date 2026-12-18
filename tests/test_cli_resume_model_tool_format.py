"""Resuming with ``-m <other-model>`` must follow ``/model`` for the tool format.

A CLI resume used to keep the saved conversation's frozen ``tool_format`` even
when ``-m`` switched to a model with a different default, and it kept the
persisted system prompt written for the old model/format.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

from gptme.config import ChatConfig, setup_config_from_cli

ANTHROPIC = "anthropic/claude-sonnet-4-20250514"  # default_tool_format None -> markdown
OPENAI = "openai/gpt-4o"  # default_tool_format "tool"


@pytest.fixture(autouse=True)
def isolate(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local/share"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local/state"))
    for k in list(os.environ):
        if k.endswith("_API_KEY") or k in (
            "MODEL",
            "GPTME_MODEL",
            "TOOL_FORMAT",
            "GPTME_TOOL_FORMAT",
            "TOOL_ALLOWLIST",
            "GPTME_TOOL_ALLOWLIST",
        ):
            monkeypatch.delenv(k, raising=False)
    import gptme.config as config_module
    import gptme.config.user as user_module
    from gptme.config.core import _config_var

    cfg = home / ".config" / "gptme" / "config.toml"
    monkeypatch.setattr(user_module, "config_path", str(cfg))
    monkeypatch.setattr(config_module, "config_path", str(cfg))
    token = _config_var.set(None)
    cwd = os.getcwd()
    try:
        yield
    finally:
        _config_var.reset(token)
        os.chdir(cwd)


def _saved(logdir: Path) -> dict:
    return tomllib.loads((logdir / "config.toml").read_text()).get("chat", {})


def _start(tmp_path: Path, model: str, **kwargs) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    logdir = tmp_path / "logs" / "conv"
    logdir.mkdir(parents=True, exist_ok=True)
    setup_config_from_cli(workspace=ws, logdir=logdir, model=model, **kwargs)
    return ws, logdir


def test_resume_with_different_model_uses_new_model_default(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    assert _saved(logdir)["tool_format"] == "markdown"

    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None
    assert cfg.chat.model == OPENAI
    assert cfg.chat.tool_format == "tool"
    # Persisted like /model, so the next resume without -m keeps "tool".
    assert _saved(logdir)["tool_format"] == "tool"

    again = setup_config_from_cli(workspace=ws, logdir=logdir)
    assert again.chat is not None and again.chat.tool_format == "tool"


def test_resume_switching_to_model_without_default_keeps_saved_format(tmp_path):
    # /model: new_tool_format = default_tool_format or current_tool_format.
    ws, logdir = _start(tmp_path, OPENAI)
    assert _saved(logdir)["tool_format"] == "tool"
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=ANTHROPIC)
    assert cfg.chat is not None and cfg.chat.tool_format == "tool"


def test_resume_with_same_model_keeps_saved_format(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    # Saved format deliberately differs from the model's default.
    saved = ChatConfig.from_logdir(logdir)
    saved.tool_format = "xml"
    saved.save()
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=ANTHROPIC)
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"
    assert _saved(logdir)["tool_format"] == "xml"


def test_resume_without_model_flag_keeps_saved_format(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    saved = ChatConfig.from_logdir(logdir)
    saved.tool_format = "xml"
    saved.save()
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir)
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"
    assert cfg.chat.model == ANTHROPIC


def test_explicit_tool_format_wins_over_model_switch(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    cfg = setup_config_from_cli(
        workspace=ws, logdir=logdir, model=OPENAI, tool_format="xml"
    )
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"


def test_tool_format_env_wins_over_model_switch(tmp_path, monkeypatch):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    monkeypatch.setenv("TOOL_FORMAT", "xml")
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"


def test_tool_format_env_does_not_override_saved_format_without_model_switch(
    tmp_path, monkeypatch
):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    monkeypatch.setenv("TOOL_FORMAT", "xml")
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir)
    assert cfg.chat is not None and cfg.chat.tool_format == "markdown"


def test_new_conversation_is_not_flagged_as_model_switch(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    logdir = tmp_path / "logs" / "new"
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None and cfg.chat.tool_format == "tool"


# --- replacement system prompt on resume (end to end through the CLI) ---


def _run_cli(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
    }
    for k in ("MODEL", "GPTME_MODEL", "TOOL_FORMAT", "GPTME_TOOL_FORMAT"):
        env.pop(k, None)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "gptme",
            "-n",
            "-w",
            str(workspace),
            "--tools",
            "save,read",
            "--name",
            "resume-fmt",
            *args,
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _log_rows(tmp_path: Path) -> list[dict]:
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _generations(rows: list[dict]) -> list[str]:
    gens: list[str] = []
    for row in rows:
        gen = (row.get("metadata") or {}).get("prompt_generation")
        if gen and gen not in gens:
            gens.append(gen)
    return gens


def test_cli_resume_with_different_model_appends_replacement_prompt(tmp_path):
    # Offline mock models: both default to markdown, but the model differs, and
    # /model appends a replacement prompt on any model switch.
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    before = _log_rows(tmp_path)
    assert _generations(before) == []

    second = _run_cli(tmp_path, "-m", "mock/static", "hi again")
    assert second.returncode == 0, second.stderr
    rows = _log_rows(tmp_path)
    gens = _generations(rows)
    assert len(gens) == 1, second.stderr
    replacement = [
        r for r in rows if (r.get("metadata") or {}).get("prompt_generation") == gens[0]
    ]
    assert all(r["role"] == "system" for r in replacement)
    # The replacement is appended after the existing history, not prepended.
    assert rows.index(replacement[0]) >= len(before)
    # The replacement names the new model.
    text = "\n".join(r["content"] for r in replacement)
    assert "mock/static" in text

    # Resuming again with the same (now saved) model appends nothing new.
    third = _run_cli(tmp_path, "-m", "mock/static", "once more")
    assert third.returncode == 0, third.stderr
    assert _generations(_log_rows(tmp_path)) == gens


def test_cli_resume_with_unchanged_model_keeps_prompt(tmp_path):
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    before = _log_rows(tmp_path)

    for args in (["-m", "mock/echo"], []):
        res = _run_cli(tmp_path, *args, "again")
        assert res.returncode == 0, res.stderr
        rows = _log_rows(tmp_path)
        assert _generations(rows) == []
        assert [r for r in rows if r["role"] == "system"] == [
            r for r in before if r["role"] == "system"
        ]
