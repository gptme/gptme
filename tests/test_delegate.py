"""Tests for delegation mode (``--delegate``), gptme/gptme#6417."""

from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from gptme.cli.delegate_option import delegate_option
from gptme.util import delegate as d

GIB = 1024**3


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(d.DELEGATE_ENV, raising=False)
    monkeypatch.delenv(d.MAX_CONCURRENT_ENV, raising=False)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)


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
    assert d.available_memory(meminfo) == 2048 * 1024
    assert d.available_memory(tmp_path / "missing") is None


def test_apply_sets_env_and_respects_explicit_concurrency(monkeypatch):
    assert d.apply_delegate(4, available=64 * GIB) == 4
    assert d.configured_delegate() == 4
    assert d.os.environ[d.MAX_CONCURRENT_ENV] == "4"

    monkeypatch.setenv(d.MAX_CONCURRENT_ENV, "1")
    assert d.apply_delegate(3, available=3 * GIB) == 1
    assert d.os.environ[d.DELEGATE_ENV] == "1"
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


def test_invalid_env_is_ignored(monkeypatch):
    monkeypatch.setenv(d.DELEGATE_ENV, "lots")
    assert d.configured_delegate() is None


@pytest.mark.parametrize(
    ("args", "expected"),
    [([], None), (["--delegate"], "3"), (["--delegate", "2"], "2")],
)
def test_cli_option(monkeypatch, args, expected):
    monkeypatch.setattr(d, "available_memory", lambda: 64 * GIB)

    @click.command()
    @click.argument("prompts", nargs=-1)
    @delegate_option
    def cmd(prompts):
        click.echo(d.os.environ.get(d.DELEGATE_ENV, "unset"))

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
    assert any("# Delegation mode" in m.content for m in msgs)
