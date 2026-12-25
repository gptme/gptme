"""Tests for delegation mode (``--delegate``), gptme/gptme#6417."""

import os
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from gptme.cli.delegate_option import delegate_option
from gptme.util import delegate as d

GIB = 1024**3
REAL_AVAILABLE_MEMORY = d.available_memory

_ENV_KEYS = (d.DELEGATE_ENV, d.MAX_CONCURRENT_ENV, "GPTME_SUBAGENT_AGENT_ID")


_REAL_PROJECT_MAX_CONCURRENT = d._project_max_concurrent


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Start every test with the delegation env vars unset, and restore after.

    The CLI drops an invalid ``GPTME_DELEGATE`` from ``os.environ`` directly.
    Setting, then deleting, each key makes monkeypatch restore the original.
    """
    # Keep the developer's own `[subagent] max_concurrent` out of every test.
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: None)
    monkeypatch.setattr(d, "_cli_cap", None)
    monkeypatch.setattr(d, "available_memory", lambda: 64 * GIB)
    for k in _ENV_KEYS:
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)


def test_parse_delegate():
    assert d.parse_delegate(" 4 ") == 4
    for bad in ("0", "-1", "x", "", str(d.MAX_DELEGATE + 1)):
        with pytest.raises(ValueError, match="delegate cap"):
            d.parse_delegate(bad)


def test_clamp_to_memory():
    assert d.clamp_to_memory(4, None) == 4
    assert d.clamp_to_memory(4, 64 * GIB) == 4
    assert d.clamp_to_memory(4, 5 * GIB) == 2
    # Never below one: delegation still works, one agent at a time.
    assert d.clamp_to_memory(4, GIB // 2) == 1


def test_available_memory(tmp_path: Path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 100 kB\nMemAvailable:    2048 kB\n")
    assert REAL_AVAILABLE_MEMORY(meminfo) == 2048 * 1024
    assert REAL_AVAILABLE_MEMORY(tmp_path / "missing") is None


def _cgroup(tmp_path: Path, limit: str, used: int) -> Path:
    (tmp_path / "memory.max").write_text(limit + "\n")
    (tmp_path / "memory.current").write_text(f"{used}\n")
    return tmp_path


def test_available_memory_is_bounded_by_the_container_limit(tmp_path: Path):
    """A 4 GiB container on a host with 64 GiB free fits two agents, not sixteen."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {64 * GIB // 1024} kB\n")
    cg = _cgroup(tmp_path, str(4 * GIB), GIB)
    assert REAL_AVAILABLE_MEMORY(meminfo, cg) == 3 * GIB
    # No limit set: the host figure stands.
    cg = _cgroup(tmp_path, "max", 0)
    assert REAL_AVAILABLE_MEMORY(meminfo, cg) == 64 * GIB
    # No meminfo (non-Linux host view) but a limit: the limit.
    assert (
        REAL_AVAILABLE_MEMORY(tmp_path / "missing", _cgroup(tmp_path, str(GIB), 0))
        == GIB
    )


def test_apply_leaves_the_environment_alone(monkeypatch):
    """The flag is for this run: commands the agent runs must not inherit it.

    Nor may it write ``GPTME_SUBAGENT_MAX_CONCURRENT``, which would override a
    pinned ``[subagent] max_concurrent``.
    """
    assert d.apply_delegate(4, available=64 * GIB) == 4
    assert d.configured_delegate() == 4
    assert d.DELEGATE_ENV not in os.environ
    assert d.MAX_CONCURRENT_ENV not in os.environ

    monkeypatch.setenv(d.MAX_CONCURRENT_ENV, "1")
    assert d.apply_delegate(3, available=3 * GIB) == 1
    assert d.configured_delegate() == 1
    assert d.DELEGATE_ENV not in os.environ
    assert d.os.environ[d.MAX_CONCURRENT_ENV] == "1"


def test_prompt_off_without_config_or_tool(monkeypatch):
    assert d.delegation_prompt({"subagent", "shell"}) is None
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    assert d.delegation_prompt({"shell"}) is None


def test_prompt_on_names_cap_and_reviewer(monkeypatch):
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    text = d.delegation_prompt({"subagent"})
    assert text is not None
    assert "max_concurrent=3" in text
    assert "reviewer subagent with fresh context" in text


def test_prompt_does_not_recurse_into_subagents(monkeypatch):
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "worker-1")
    assert d.delegation_prompt({"subagent"}) is None


def test_env_value_is_clamped_to_memory(monkeypatch):
    """Outside the CLI (library, server) the env value gets the same scale guard."""
    monkeypatch.setenv(d.DELEGATE_ENV, "16")
    monkeypatch.setattr(d, "available_memory", lambda: 4 * GIB)
    assert d.configured_delegate() == 2


def test_invalid_env_is_ignored(monkeypatch):
    monkeypatch.setenv(d.DELEGATE_ENV, "lots")
    assert d.configured_delegate() is None


@pytest.mark.parametrize(
    ("args", "expected"),
    [([], None), (["--delegate", "2"], "2")],
)
def test_cli_option(monkeypatch, args, expected):
    monkeypatch.setattr(d, "available_memory", lambda: 64 * GIB)

    @click.command()
    @click.argument("prompts", nargs=-1)
    @delegate_option
    def cmd(prompts):
        click.echo(d.configured_delegate() or "unset")

    result = CliRunner().invoke(cmd, args)
    assert result.exit_code == 0, result.output
    assert result.output.strip() == (expected or "unset")


def test_cli_rejects_bad_value():
    @click.command()
    @delegate_option
    def cmd():
        pass

    result = CliRunner().invoke(cmd, ["--delegate", "0"])
    assert result.exit_code == 2
    assert "delegate cap" in result.output


def test_prompt_section_in_system_prompt(monkeypatch):
    from gptme.prompts import get_prompt
    from gptme.tools import get_tools, init_tools

    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    init_tools(["subagent"])
    msgs = get_prompt(get_tools(), prompt="short", interactive=False)
    # The section is joined into the core system prompt, not a separate message.
    assert any(
        d.DELEGATION_HEADER in m.content
        for m in msgs
        if isinstance(m.content, str) and m.role == "system"
    )
    prompt = d.delegation_prompt({"subagent"})
    assert prompt is not None
    assert any(isinstance(m.content, str) and prompt in m.content for m in msgs)


def test_project_config_wins_over_delegate(monkeypatch):
    """A pinned project limit must not be raised by --delegate."""
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: 1)
    assert d.apply_delegate(3, available=64 * GIB) == 3
    assert d.MAX_CONCURRENT_ENV not in os.environ
    assert d.effective_cap(3) == 1
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    assert "max_concurrent=1" in (d.delegation_prompt({"subagent"}) or "")


@pytest.mark.parametrize("bad", ["3", 1.5, True, 0, [2]])
def test_invalid_project_config_is_ignored(monkeypatch, bad):
    """A malformed project cap must not crash the prompt or be named in it.

    The limiter ignores it (with a warning) and enforces the delegation cap,
    so the prompt must name that cap too.
    """
    from unittest.mock import MagicMock, patch

    monkeypatch.delenv(d.MAX_CONCURRENT_ENV, raising=False)
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    # The autouse fixture stubs the reader out; restore the real one here.
    monkeypatch.setattr(d, "_project_max_concurrent", _REAL_PROJECT_MAX_CONCURRENT)
    config = MagicMock()
    config.project.subagent.max_concurrent = bad
    with patch("gptme.config.get_config", return_value=config):
        assert d._project_max_concurrent() is None
        assert d.effective_cap(3) == 3
        assert "max_concurrent=3" in (d.delegation_prompt({"subagent"}) or "")


@pytest.mark.parametrize("bad", ["0", "20", "yes"])
def test_invalid_env_does_not_abort_cli(monkeypatch, bad):
    """A stray GPTME_DELEGATE must not break every command (Bob review P2).

    The env path goes through click's ``envvar=``; a flag typo still errors.
    """
    monkeypatch.setenv(d.DELEGATE_ENV, bad)

    @click.command()
    @delegate_option
    def cmd():
        click.echo("ran")

    result = CliRunner().invoke(cmd, [])
    assert result.exit_code == 0, result.output
    assert "ran" in result.output
    assert CliRunner().invoke(cmd, ["--delegate", bad]).exit_code == 2


def test_ignored_env_value_is_not_honoured_by_the_limiter(monkeypatch):
    """GPTME_DELEGATE=64 is reported as ignored, so the limiter must not use 64."""
    from gptme.tools.subagent.concurrency import _max_concurrent

    monkeypatch.setenv(d.DELEGATE_ENV, "64")
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: None)

    @click.command()
    @delegate_option
    def cmd():
        pass

    assert CliRunner().invoke(cmd, []).exit_code == 0
    assert d.DELEGATE_ENV not in os.environ
    assert _max_concurrent() != 64


def test_project_cap_bounds_but_does_not_raise_delegate(monkeypatch):
    """`[subagent] max_concurrent = 4` with `--delegate 2` must give 2, not 4."""
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: 4)
    assert d.effective_cap(2) == 2
    assert d.effective_cap(6) == 4
    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    assert "max_concurrent=2" in (d.delegation_prompt({"subagent"}) or "")


@pytest.mark.parametrize(
    ("argv", "cap", "prompts"),
    [
        (["--delegate", "5", "fix the bug"], 5, ["fix the bug"]),
        (["--delegate=5", "fix the bug"], 5, ["fix the bug"]),
        (["fix the bug"], None, ["fix the bug"]),
    ],
)
def test_real_cli_argv(monkeypatch, argv, cap, prompts):
    from gptme.cli.main import main

    monkeypatch.setattr(d, "available_memory", lambda: 64 * GIB)
    ctx = main.make_context("gptme", list(argv))
    assert list(ctx.params["prompts"]) == prompts
    assert d.configured_delegate() == cap


def test_prompt_is_not_a_cap():
    """`--delegate "task"` fails loudly instead of eating the prompt."""
    from gptme.cli.main import main

    with pytest.raises(click.BadParameter, match="integer"):
        main.make_context("gptme", ["--delegate", "fix the bug"])
