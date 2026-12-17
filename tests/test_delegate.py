"""Tests for delegation mode (``--delegate``), gptme/gptme#6417."""

import os
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from gptme.cli.delegate_option import delegate_option
from gptme.message import Message
from gptme.util import delegate as d

GIB = 1024**3

_ENV_KEYS = (d.DELEGATE_ENV, d.MAX_CONCURRENT_ENV, "GPTME_SUBAGENT_AGENT_ID")


@pytest.fixture(autouse=True)
def _clean_env():
    """Save and restore the delegation env vars.

    ``apply_delegate`` writes ``os.environ`` directly, so a plain
    ``monkeypatch.delenv`` on an absent key records nothing and would leave
    the value set for every later test in the session.
    """
    saved = {k: os.environ.pop(k, None) for k in _ENV_KEYS}
    yield
    for k in _ENV_KEYS:
        os.environ.pop(k, None)
    for k, v in saved.items():
        if v is not None:
            os.environ[k] = v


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


def test_apply_sets_delegate_env_only(monkeypatch):
    """``apply_delegate`` must not write the concurrency env var.

    It runs during click parsing, before the target workspace's project config
    is loaded, so writing ``GPTME_SUBAGENT_MAX_CONCURRENT`` would let the flag
    override a pinned ``[subagent] max_concurrent``.
    """
    assert d.apply_delegate(4, available=64 * GIB) == 4
    assert d.configured_delegate() == 4
    assert d.os.environ[d.DELEGATE_ENV] == "4"
    assert d.MAX_CONCURRENT_ENV not in os.environ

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
    # The section is joined into the core system prompt, not a separate message.
    assert any(
        d.DELEGATION_HEADER in m.content
        for m in msgs
        if isinstance(m.content, str) and m.role == "system"
    )
    # The resume copy is byte-identical, so _hoist_resume_msgs recognises it as
    # embedded in the persisted startup prompt and does not send it twice.
    resume = d.delegation_resume_message({"subagent"})
    assert resume is not None
    assert any(isinstance(m.content, str) and resume.content in m.content for m in msgs)


def test_project_config_wins_over_delegate(monkeypatch):
    """A pinned project limit must not be raised by --delegate."""
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: 1)
    assert d.apply_delegate(3, available=64 * GIB) == 3
    assert d.MAX_CONCURRENT_ENV not in os.environ
    assert d.effective_cap(3) == 1
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    assert "max_concurrent=1" in (d.delegation_prompt({"subagent"}) or "")


def test_fork_drops_parent_delegation_section():
    parent = [
        Message("system", "You are gptme."),
        Message("system", d.DELEGATION_HEADER + "\n\nDelegation is on."),
        Message("user", "build it"),
    ]
    fork = d.strip_delegation_messages(parent)
    assert [m.content for m in fork] == ["You are gptme.", "build it"]
    # A user message that merely quotes the header is not the section.
    quote = Message("user", d.DELEGATION_HEADER + " please delegate")
    assert d.strip_delegation_messages([quote]) == [quote]


def test_fork_strips_embedded_section_from_joined_prompt(monkeypatch):
    """The real fork input: the section joined into the core prompt.

    ``get_prompt`` joins every core section into one system message, so the
    delegation block is embedded mid-content rather than being a standalone
    message. Dropping only standalone messages (or only a leading section)
    left the child instructed to fan work out again.
    """
    from gptme.prompts import get_prompt
    from gptme.tools import get_tools, init_tools

    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    init_tools(["subagent"])
    startup = get_prompt(get_tools(), prompt="short", interactive=False)
    parent = list(startup) + [Message("user", "build it")]
    assert any(
        isinstance(m.content, str) and d.DELEGATION_HEADER in m.content for m in parent
    )

    fork = d.strip_delegation_messages(parent)

    assert not any(
        isinstance(m.content, str) and d.DELEGATION_HEADER in m.content for m in fork
    )
    # The rest of the joined system prompt survives: only the section is cut.
    joined_before = max(
        (m.content for m in parent if isinstance(m.content, str)), key=len
    )
    joined_after = max((m.content for m in fork if isinstance(m.content, str)), key=len)
    assert joined_after != joined_before
    assert joined_after in joined_before
    assert joined_after.strip()
    assert [m.content for m in fork if m.role == "user"] == ["build it"]


def test_resume_does_not_duplicate_embedded_section(tmp_path, monkeypatch):
    """The real resume path: a startup prompt that already carries the
    section plus a re-applied copy must reach the provider once."""
    import importlib

    from gptme.logmanager import LogManager
    from gptme.logmanager.manager import _hoist_resume_msgs

    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    section = d.delegation_prompt({"subagent"})
    assert section is not None
    manager = LogManager(
        [Message("system", f"You are gptme.\n\n{section}"), Message("user", "go")],
        logdir=tmp_path / "conversation",
    )
    chat_module = importlib.import_module("gptme.chat")
    from gptme.cli.delegate_option import delegation_msgs

    chat_module._apply_resume_msgs(manager, delegation_msgs({"subagent"}))

    prepared = _hoist_resume_msgs(list(manager.log))
    copies = [
        m
        for m in prepared
        if isinstance(m.content, str) and d.DELEGATION_HEADER in m.content
    ]
    assert len(copies) == 1


def test_resume_with_changed_cap_replaces_embedded_section(tmp_path, monkeypatch):
    """Resuming with a different cap must not leave two contradictory sections.

    The persisted section was byte-identical to the re-applied one in the test
    above, so the generic embedded check hid this: with ``--delegate 3`` then
    ``--delegate 2`` (or a different memory clamp) the strings differ and the
    model saw both caps.
    """
    import importlib

    from gptme.logmanager import LogManager
    from gptme.logmanager.manager import _hoist_resume_msgs

    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    old_section = d.delegation_prompt({"subagent"})
    assert old_section is not None
    manager = LogManager(
        [Message("system", f"You are gptme.\n\n{old_section}"), Message("user", "go")],
        logdir=tmp_path / "conversation",
    )

    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    from gptme.cli.delegate_option import delegation_msgs

    chat_module = importlib.import_module("gptme.chat")
    chat_module._apply_resume_msgs(manager, delegation_msgs({"subagent"}))

    prepared = _hoist_resume_msgs(list(manager.log))
    copies = [
        m
        for m in prepared
        if isinstance(m.content, str) and d.DELEGATION_HEADER in m.content
    ]
    assert len(copies) == 1
    assert "up to 2 subagents" in copies[0].content
    assert "up to 3 subagents" not in copies[0].content
    # The rest of the startup prompt is preserved.
    assert any(
        isinstance(m.content, str) and "You are gptme." in m.content for m in prepared
    )


def test_resume_message_only_when_delegation_active(monkeypatch):
    assert d.delegation_resume_message({"subagent"}) is None
    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    assert d.delegation_resume_message({"shell"}) is None
    msg = d.delegation_resume_message({"subagent"})
    assert msg is not None and msg.metadata["resume_key"] == d.DELEGATION_RESUME_KEY
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "worker-1")
    assert d.delegation_resume_message({"subagent"}) is None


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


def test_fork_keeps_tool_result_that_prints_the_header():
    """A shell result containing the heading is data, not the prompt (Greptile P2)."""
    shell = Message(
        "system",
        f"Ran command: `cat NOTES.md`\n```\n\n{d.DELEGATION_HEADER}\nkeep me\n\n# Next\n```",
    )
    parent = [
        Message("system", "You are gptme."),
        Message("user", "show notes"),
        shell,
    ]
    assert d.strip_delegation_messages(parent)[-1] is shell


def _resume_chain(tmp_path, monkeypatch, *, embedded: bool):
    """Persist a conversation with delegation on, then resume with it off."""
    import importlib

    from gptme.cli.delegate_option import delegation_msgs
    from gptme.logmanager import LogManager
    from gptme.logmanager.manager import _hoist_resume_msgs

    chat_module = importlib.import_module("gptme.chat")
    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    section = d.delegation_prompt({"subagent"})
    assert section is not None
    startup = f"You are gptme.\n\n{section}" if embedded else "You are gptme."
    manager = LogManager(
        [Message("system", startup), Message("user", "go")],
        logdir=tmp_path / "conversation",
    )
    chat_module._apply_resume_msgs(manager, delegation_msgs({"subagent"}))

    monkeypatch.delenv(d.DELEGATE_ENV)
    for _ in range(2):  # a second flagless resume must not stack tombstones
        chat_module._apply_resume_msgs(manager, delegation_msgs({"subagent"}))
    return [
        m
        for m in _hoist_resume_msgs(list(manager.log))
        if isinstance(m.content, str) and d.DELEGATION_HEADER in m.content
    ], manager


@pytest.mark.parametrize("embedded", [False, True])
def test_resume_without_flag_turns_delegation_off(tmp_path, monkeypatch, embedded):
    """Dropping --delegate on a later resume must remove the persisted section
    (Bob review P2): both the pinned resume copy and one in the startup prompt."""
    copies, manager = _resume_chain(tmp_path, monkeypatch, embedded=embedded)
    assert copies == []
    tombstones = [m for m in manager.log if (m.metadata or {}).get("resume_off")]
    assert len(tombstones) <= 1


def test_flagless_resume_of_plain_conversation_adds_nothing(tmp_path):
    import importlib

    from gptme.cli.delegate_option import delegation_msgs
    from gptme.logmanager import LogManager

    manager = LogManager(
        [Message("system", "You are gptme."), Message("user", "go")],
        logdir=tmp_path / "conversation",
    )
    before = len(manager.log)
    importlib.import_module("gptme.chat")._apply_resume_msgs(
        manager, delegation_msgs({"subagent"})
    )
    assert len(manager.log) == before
