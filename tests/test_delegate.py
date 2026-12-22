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


_REAL_PROJECT_MAX_CONCURRENT = d._project_max_concurrent


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Start every test with the delegation env vars unset, and restore after.

    ``apply_delegate`` writes ``os.environ`` directly. Recording each key through
    ``monkeypatch`` (set, then delete) makes monkeypatch's own teardown restore
    the original state, in order with any ``setenv`` the test itself does. A
    hand-rolled restore here would run before that teardown and be undone by it.
    """
    # Keep the developer's own `[subagent] max_concurrent` out of every test.
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: None)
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
    ("spec", "expected"),
    [
        (None, None),  # plain `gptme --delegate`: setup_config_from_cli adds it
        ("+browser", "+browser,subagent"),  # `-t +browser`
        ("+subagent", "+subagent"),
        ("shell,read", "shell,read"),  # exact list: never widened
        ("read-only", "read-only"),  # a restrictive preset stays restrictive
        ("shell,subagent", "shell,subagent"),
        ("", ""),  # `-t none`: respected, warned
        ("-browser", "-browser"),  # exclusion mode: respected, warned
    ],
)
def test_delegate_loads_the_subagent_tool(monkeypatch, spec, expected):
    """`subagent` is disabled_by_default; --delegate alone must not be a no-op."""
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    assert d.delegate_tool_allowlist(spec) == expected


def test_ambient_tool_allowlist_is_not_widened(monkeypatch):
    """TOOL_ALLOWLIST=shell,read must not become the default set + subagent."""
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    monkeypatch.setenv("TOOL_ALLOWLIST", "shell,read")
    assert d.delegate_tool_allowlist(None) is None


def test_tool_allowlist_untouched_without_delegation_or_in_subagent(monkeypatch):
    assert d.delegate_tool_allowlist(None) is None
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "worker-1")
    assert d.delegate_tool_allowlist(None) is None


def test_fork_strips_delegation_from_regenerated_prompt():
    """``/model`` and ``/tools load`` re-append the prompt; the fork must strip it.

    The regenerated prompt lands later in the log with a ``prompt_generation``
    marker and carries the delegation section again, so a fork that only
    stripped the leading block would still tell the child to fan out.
    """
    parent = [
        Message("system", "You are gptme."),
        Message("user", "go"),
        Message("assistant", "ok"),
        Message(
            "system",
            f"# Other\n\nkeep\n\n{d.DELEGATION_HEADER}\n\nUse subagents.",
            metadata={"prompt_generation": "abc123"},
        ),
    ]

    fork = d.strip_delegation_messages(parent)

    assert not any(
        isinstance(m.content, str) and d.DELEGATION_HEADER in m.content for m in fork
    )
    assert fork[-1].content == "# Other\n\nkeep"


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


@pytest.mark.parametrize(
    ("argv", "cap", "prompts"),
    [
        (["--delegate", "fix the bug"], d.DEFAULT_DELEGATE, ["fix the bug"]),
        (["--delegate", "5", "fix the bug"], 5, ["fix the bug"]),
        (["--delegate=5", "fix the bug"], 5, ["fix the bug"]),
        (["fix the bug", "--delegate"], d.DEFAULT_DELEGATE, ["fix the bug"]),
        (["--delegate", "--name", "x", "fix"], d.DEFAULT_DELEGATE, ["fix"]),
        (["--", "--delegate", "fix"], None, ["--delegate", "fix"]),
        # Another option's value is never rewritten, even when it is spelled
        # ``--delegate``; the prompt after it stays a prompt.
        (["--system", "--delegate", "hello"], None, ["hello"]),
        (["-m", "--delegate", "hello"], None, ["hello"]),
    ],
)
def test_real_cli_argv_keeps_the_prompt(monkeypatch, argv, cap, prompts):
    """``gptme --delegate "<prompt>"`` must parse the prompt as a prompt.

    Click hands any non-dash next token to an optional-value option; the real
    ``gptme`` command parses these argv, not a toy command.
    """
    from gptme.cli.main import main

    monkeypatch.setattr(d, "available_memory", lambda: 64 * GIB)
    ctx = main.make_context("gptme", list(argv))
    assert list(ctx.params["prompts"]) == prompts
    assert d.configured_delegate() == cap


def test_fork_keeps_prompt_whose_heading_only_shares_the_prefix():
    """``# Delegation models`` is the user's own prompt, not our section (reviewer P2)."""
    custom = "# Delegation models\n\nPreserve these instructions."
    assert not d._has_delegation_section(custom)
    assert d.strip_delegation_section(custom) == custom
    parent = [Message("system", custom), Message("user", "go")]
    assert d.strip_delegation_messages(parent)[0].content == custom
    ours = f"# Other\n\nkeep\n\n{d.DELEGATION_HEADER}\n\nUse subagents."
    assert d.strip_delegation_section(ours) == "# Other\n\nkeep"


def test_other_options_value_is_not_rewritten(monkeypatch):
    """``--system --delegate`` is the literal system prompt, not a cap (reviewer P2)."""
    from gptme.cli.main import main

    monkeypatch.setattr(d, "available_memory", lambda: 64 * GIB)
    ctx = main.make_context("gptme", ["--system", "--delegate", "hello"])
    assert ctx.params["prompt_system"] == "--delegate"
    assert list(ctx.params["prompts"]) == ["hello"]
    assert d.configured_delegate() is None


@pytest.mark.parametrize(
    "argv",
    [
        ["tools", "--delegate", "bar"],
        ["foo", "--delegate", "bar"],
        ["--model", "x", "foo", "--delegate", "bar"],
    ],
)
def test_dispatch_target_args_are_forwarded_verbatim(monkeypatch, argv):
    """gptme-util subcommands and gptme-<cmd> plugins get the user's tokens."""
    import shutil

    from gptme.cli.delegate_option import normalize_delegate_args
    from gptme.cli.main import main

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name, *a, **k: "/bin/gptme-foo" if name == "gptme-foo" else None,
    )
    assert normalize_delegate_args(argv, main) == argv


def test_prompt_positional_still_normalized():
    from gptme.cli.delegate_option import normalize_delegate_args
    from gptme.cli.main import main

    assert normalize_delegate_args(["fix it", "--delegate", "more"], main) == [
        "fix it",
        f"--delegate={d.DEFAULT_DELEGATE}",
        "more",
    ]
