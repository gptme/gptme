"""Default read reaches explorer children without overriding explicit tool lists."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gptme.config import get_config, setup_config_from_cli
from gptme.message import Message
from gptme.tools import clear_tools, execute_msg, init_tools
from gptme.tools.base import get_tool_format, set_tool_format
from gptme.tools.subagent.execution import _resolve_profile_tools


@pytest.mark.parametrize("interactive", [True, False])
@pytest.mark.parametrize(
    ("allowlist", "expected"),
    [
        (None, True),
        ("+subagent", True),
        ("ipython,subagent,complete", False),
        ("-read", False),
    ],
)
def test_cli_read_default_and_explorer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interactive: bool,
    allowlist: str | None,
    expected: bool,
) -> None:
    from gptme.tools import python

    monkeypatch.setattr(
        python, "registered_functions", dict(python.registered_functions)
    )
    monkeypatch.delenv("TOOL_ALLOWLIST", raising=False)
    monkeypatch.delenv("GPTME_TOOL_ALLOWLIST", raising=False)
    previous = get_config().chat
    previous_format = get_tool_format()
    clear_tools()
    try:
        config = setup_config_from_cli(
            workspace=tmp_path,
            logdir=tmp_path / "logs",
            model=None,
            tool_allowlist=allowlist,
            tool_format="tool",
            stream=False,
            interactive=interactive,
            agent_path=None,
        )
        assert config.chat
        tools = init_tools(
            config.chat.tools, interactive=interactive, include_mcp=False
        )
        assert ("read" in {t.name for t in tools}) is expected
        explorer = _resolve_profile_tools(["read", "chats"], "explorer")
        assert ("read" in {t.name for t in explorer}) is expected
        target = tmp_path / "example.txt"
        target.write_text("explorer-file-content\n")
        set_tool_format("tool")
        results = list(
            execute_msg(
                Message("assistant", f'@read(call-read): {{"path": "{target}"}}')
            )
        )
        if expected:
            assert any("explorer-file-content" in result.content for result in results)
        else:
            assert all(
                "explorer-file-content" not in result.content for result in results
            )
            assert any(
                "not available for execution" in result.content for result in results
            )
    finally:
        clear_tools()
        get_config().chat = previous
        set_tool_format(previous_format)


@pytest.mark.slow
@pytest.mark.timeout(90)
@pytest.mark.parametrize("allowlist", ["+subagent", "ipython,subagent,complete"])
def test_cli_explorer_reads_file_only_when_allowed(
    tmp_path: Path, allowlist: str
) -> None:
    """Real CLI, child chat loop and read execution; only LLM replies are canned."""
    target = tmp_path / "fixture.txt"
    target.write_text("EXPLORER_READ_MARKER\n")
    child_prompt = (
        f"Read the fixture.\n```read {target}\n```\n```complete\nchild-done\n```"
    )
    prompt = (
        "Run this:\n```ipython\n"
        "from gptme.tools.subagent import subagent, subagent_wait\n"
        f'subagent("read-check", {child_prompt!r}, model="mock/echo", profile="explorer")\n'
        'print(subagent_wait("read-check", timeout=60))\n'
        "```\n```complete\nparent-done\n```"
    )
    env = dict(os.environ)
    for key in (
        "VIRTUAL_ENV",
        "TOOL_ALLOWLIST",
        "GPTME_TOOL_ALLOWLIST",
        "GPTME_READ_ROOT",
    ):
        env.pop(key, None)
    env.update(
        HOME=str(tmp_path / "home"),
        GPTME_LOGS_HOME=str(tmp_path / "logs"),
        GPTME_NO_EXAMPLES="1",
        GPTME_DISABLE_PATH_INCLUDE="1",
        OTEL_SDK_DISABLED="true",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gptme",
            "--non-interactive",
            "--no-stream",
            "--no-workspace",
            "--workspace",
            str(tmp_path),
            "--name",
            "parent",
            "-m",
            "mock/echo",
            "--tool-format",
            "markdown",
            "-t",
            allowlist,
            prompt,
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=75,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    children = list(
        (tmp_path / "logs").glob("subagent-read-check-*/conversation.jsonl")
    )
    # Two children: asked to compare what ran with the request, mock/echo repeats it.
    assert children, result.stdout + result.stderr
    messages = [json.loads(line) for line in children[0].read_text().splitlines()]
    outputs = [m["content"] for m in messages if m["role"] == "system"]
    expected = allowlist == "+subagent"
    overview = next(s for s in outputs if s.startswith("# Tools Overview"))
    assert ("## read\n" in overview) is expected
    assert any("1\tEXPLORER_READ_MARKER" in s for s in outputs) is expected
    if not expected:
        assert (
            "tools excluded by the session tool allowlist"
            in result.stdout + result.stderr
        )
