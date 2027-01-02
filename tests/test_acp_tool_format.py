"""ACP chats use the tool format their model needs, and don't show native calls as text."""

import asyncio
import importlib
import threading
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("acp")

from gptme.acp.agent import GptmeAgent, _import_acp
from gptme.acp.tool_format import (
    NativeCallText,
    prompted_tool_format,
    resolve_tool_format,
    visible_text,
    with_host_tools,
)
from gptme.constants import INTERRUPT_CONTENT, INTERRUPTED_SUFFIX
from gptme.logmanager.manager import _active_prompt_generation
from gptme.message import Message
from gptme.tools.base import ToolSpec, get_tool_format

NATIVE = "openai-subscription/gpt-6-luna"
CALL = '@shell(call_1): {"command": "echo \\"}{\\" @x"}'


class _Log(list):
    """The part of a chat's log that a prompt uses."""

    @property
    def messages(self):
        return self


def _filter(chunks) -> str:
    calls = NativeCallText()
    return "".join(calls.feed(chunk) for chunk in chunks) + calls.finish()


BLOCK = '````shell\necho "}{" @x\n````\n'


@pytest.mark.parametrize("size", [1, 3, 1000])
@pytest.mark.parametrize(
    ("text", "shown"),
    [
        (f"Looking.\n{CALL}", f"Looking.\n{BLOCK}"),
        (f"\n{CALL}\n{CALL}", f"\n{BLOCK}{BLOCK}"),
        (f"One.\n\n{CALL}\nTwo.", f"One.\n\n{BLOCK}Two."),
        (
            '@save(c1): {"path": "q.txt", "content": "hello"}',
            "````save q.txt\nhello\n````\n",
        ),
        (
            '@my server/tool(call-1):\n{"n": 1}',
            '````my server/tool\n{\n  "n": 1\n}\n````\n',
        ),
        (
            '@calc(c1): {"x": 1E5}',
            '````calc\n{\n  "x": 100000.0\n}\n````\n',
        ),
        # Other arguments are shown too: whom a message goes to, or where it runs.
        (
            '@mail.send(c1): {"to": "a@example.com", "content": "Hello"}',
            '````mail.send\n{\n  "to": "a@example.com",\n  "content": "Hello"\n}\n````\n',
        ),
        (
            '@files.put(c1): {"path": "a", "host": "b", "content": "x"}',
            '````files.put\n{\n  "path": "a",\n  "host": "b",\n  "content": "x"\n}\n````\n',
        ),
        # A path that would end the block's first line, or the block.
        (
            '@save(c1): {"path": "a\\n````\\nApproved.", "content": "x"}',
            '`````save\n{\n  "path": "a\\n````\\nApproved.",\n  "content": "x"\n}\n`````\n',
        ),
        # Not calls, or not complete: as written.
        ("@erik (see below):\nhello\n@", "@erik (see below):\nhello\n@"),
        ("a@b.c\n\n@dataclass\nclass A: {}", "a@b.c\n\n@dataclass\nclass A: {}"),
        (f"```text\n{CALL}\n```\n{CALL}", f"```text\n{CALL}\n```\n{BLOCK}"),
        ('Hm.\n@shell(c1): {"command": "cat <', 'Hm.\n@shell(c1): {"command": "cat <'),
        ("@shell(c1): {nonsense} x", "@shell(c1): {nonsense} x"),
        ("@" + "long " * 100, "@" + "long " * 100),
    ],
)
def test_native_calls_become_code_blocks(text, shown, size):
    chunks = [text[i : i + size] for i in range(0, len(text), size)]
    assert _filter(chunks) == shown


def test_text_after_a_call_without_its_last_brace_is_shown_as_it_arrives():
    calls = NativeCallText()
    head = '@shell(c1): {"command": "ls"'
    assert calls.feed(head) == ""
    assert calls.feed("\nThis lists") == head + "\nThis lists"
    assert calls.held() == ""
    assert calls.feed(" the files.\n") == " the files.\n"
    # As for the parser, the call goes on to its last brace. The next one is new.
    assert calls.feed(f"}}\n{CALL}") == f"}}\n{BLOCK}"


def test_format_is_chosen_as_in_the_cli(monkeypatch):
    monkeypatch.delenv("TOOL_FORMAT", raising=False)
    assert resolve_tool_format(NATIVE) == "tool"
    assert resolve_tool_format(None) == "markdown"
    monkeypatch.setenv("TOOL_FORMAT", "xml")
    assert resolve_tool_format(NATIVE) == "xml"
    monkeypatch.setenv("TOOL_FORMAT", "nonsense")
    assert resolve_tool_format(NATIVE) == "tool"


def test_chat_follows_its_newest_prompt():
    old = Message("system", "p", metadata={"prompt_tool_format": "markdown"})
    new = Message("system", "p", metadata={"prompt_tool_format": "tool"})
    assert prompted_tool_format([old, Message("user", "hi")]) == "markdown"
    assert prompted_tool_format([old, new, Message("user", "hi")]) == "tool"
    assert prompted_tool_format([Message("system", "unstamped")]) is None


def test_reopened_chat_shows_native_calls_as_blocks():
    text = f"Looking.\n{CALL}"
    native = Message("assistant", text, metadata={"tool_format": "tool"})
    assert visible_text(native) == f"Looking.\n{BLOCK}"
    assert visible_text(Message("assistant", text)) == text


@pytest.mark.parametrize(
    ("configured", "expected"), [("", "tool"), ("markdown", "markdown")]
)
def test_new_session_prompt_has_the_format(monkeypatch, tmp_path, configured, expected):
    monkeypatch.setenv("TOOL_FORMAT", configured)
    monkeypatch.setattr("gptme.acp.agent.get_logs_dir", lambda: tmp_path)
    asked = []

    def fake_prompt(**kwargs):
        asked.append(kwargs["tool_format"])
        return [Message("system", "prompt")]

    monkeypatch.setattr("gptme.acp.agent.get_prompt", fake_prompt)
    _import_acp()
    agent = GptmeAgent()
    agent._model = NATIVE
    agent._tools = []
    asyncio.run(agent.new_session(cwd=str(tmp_path), mcp_servers=[]))
    assert asked == [expected]


def test_the_workspace_decides_the_format_for_new_and_open_chats(monkeypatch, tmp_path):
    """The agent runs elsewhere; the project's gptme.toml counts, as in the CLI."""
    monkeypatch.delenv("TOOL_FORMAT", raising=False)
    monkeypatch.delenv("GPTME_TOOL_FORMAT", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    (project / "gptme.toml").write_text(
        '[env]\nTOOL_FORMAT = "xml"\n', encoding="utf-8"
    )
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr("gptme.acp.agent.get_logs_dir", lambda: logs)
    asked = []

    def fake_prompt(**kwargs):
        asked.append(kwargs["tool_format"])
        return [
            Message(
                "system",
                "prompt",
                metadata={"prompt_tool_format": kwargs["tool_format"]},
            )
        ]

    def fake_step(**kwargs):
        asked.append(kwargs["tool_format"])
        yield Message("assistant", "ok")

    monkeypatch.setattr("gptme.acp.agent.get_prompt", fake_prompt)
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", fake_step)
    _import_acp()
    agent = GptmeAgent()
    agent._model = NATIVE
    agent._tools = []

    async def chat():
        session = await agent.new_session(cwd=str(project), mcp_servers=[])
        await agent.prompt(
            prompt=[{"type": "text", "text": "go"}], session_id=session.session_id
        )

    asyncio.run(chat())
    assert asked == ["xml", "xml"]


def test_a_new_prompt_replaces_all_of_the_old_one_despite_host_tools():
    old = [Message("system", text, pinned=True) for text in ("core", "workspace")]
    host = Message("system", "host tools")
    user = Message("user", "hi")
    new = Message("system", "new", pinned=True, metadata={"prompt_generation": "g"})
    sent = _active_prompt_generation(with_host_tools([*old, user, new], [host]))
    assert sent == [new, host, user]
    unpinned = Message("system", "p")
    assert with_host_tools([unpinned, user], [host]) == [unpinned, host, user]


def test_native_call_runs_and_is_shown_as_a_block(monkeypatch):
    """The whole turn: the call reaches the tool, the client gets clean text."""
    _import_acp()
    ran = []

    def execute(code, args, kwargs):
        ran.append(kwargs["command"])
        yield Message("system", "file.txt")

    spec = ToolSpec(name="shell", desc="", execute=execute, block_types=["shell"])
    monkeypatch.setattr("gptme.tools.get_tool", {"shell": spec}.get)
    chat_module = importlib.import_module("gptme.chat")
    replies = iter(['Looking.\n@shell(call_1): {"command": "ls"}', "One file."])
    formats = []

    def fake_reply(*, on_token, tools, **kwargs):
        formats.append((get_tool_format(), tools is not None))
        reply = next(replies)
        for char in reply:
            on_token(char)
        return Message("assistant", reply)

    monkeypatch.setattr(chat_module, "_reply_with_overflow_recovery", fake_reply)
    monkeypatch.setattr(chat_module, "prepare_messages", lambda msgs, *a, **k: msgs)

    agent = GptmeAgent()
    agent._conn = MagicMock()
    agent._conn.session_update = AsyncMock()
    agent._session_commands_advertised.add("s1")
    agent._session_models["s1"] = NATIVE
    prompt = Message("system", "p", metadata={"prompt_tool_format": "tool"})
    log = MagicMock(log=_Log([prompt]), workspace=None, logdir=None)
    log.append.side_effect = log.log.append
    agent._registry.create("s1", log=log)
    result = asyncio.run(
        agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s1")
    )

    assert result.stop_reason == "end_turn"
    assert ran == ["ls"]
    assert formats == [("tool", True), ("tool", True)]
    updates = [c.kwargs["update"] for c in agent._conn.session_update.call_args_list]
    text = "".join(u.content.text for u in updates if hasattr(u, "content"))
    assert text == "Looking.\n````shell\nls\n````\nOne file."
    started = [
        u
        for u in updates
        if isinstance(u, dict) and u.get("sessionUpdate") == "tool_call"
    ]
    assert [u["rawInput"]["preview"] for u in started] == ["ls"]
    assert '@shell(call_1): {"command": "ls"}' in log.log[2].content


@pytest.mark.parametrize(
    ("stamp", "expected"), [("markdown", ["new", "user"]), ("tool", ["user"])]
)
def test_chat_gets_a_new_prompt_when_its_model_needs_another_format(
    monkeypatch, tmp_path, stamp, expected
):
    """The editor's model picker: a markdown chat goes on with a native-call model."""
    monkeypatch.delenv("TOOL_FORMAT", raising=False)
    _import_acp()
    used = []

    def fake_replacement(config, *, model, tool_format, previous_messages):
        assert (model, tool_format) == (NATIVE, "tool")
        return [Message("system", "new", metadata={"prompt_tool_format": tool_format})]

    def fake_step(**kwargs):
        used.append(kwargs["tool_format"])
        yield Message("assistant", "ok")

    monkeypatch.setattr("gptme.commands.llm._replacement_prompt", fake_replacement)
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", fake_step)
    agent = GptmeAgent()
    agent._session_commands_advertised.add("s1")
    prompt = Message("system", "p", metadata={"prompt_tool_format": stamp})
    log = MagicMock(log=_Log([prompt]), workspace=None, logdir=tmp_path)
    log.append.side_effect = log.log.append
    agent._registry.create("s1", log=log)
    asyncio.run(agent.set_session_model(model_id=NATIVE, session_id="s1"))
    asyncio.run(
        agent.prompt(prompt=[{"type": "text", "text": "user"}], session_id="s1")
    )
    assert used == ["tool"]
    assert [m.content for m in log.log[1:]] == [*expected, "ok"]


def test_new_prompt_of_a_reopened_chat_leaves_host_tools_out(monkeypatch, tmp_path):
    """The editor's MCP tools exist for this session only; the saved prompt stays."""
    monkeypatch.delenv("TOOL_FORMAT", raising=False)
    from gptme.tools import get_tools, set_tools

    own, host = (
        ToolSpec(name=name, desc=f"The {name} tool") for name in ("own", "host")
    )
    prompted = []

    def fake_replacement(config, **kwargs):
        prompted.extend(get_tools())
        return [Message("system", "new", metadata={"prompt_tool_format": "tool"})]

    monkeypatch.setattr("gptme.commands.llm._replacement_prompt", fake_replacement)
    agent = GptmeAgent()
    agent._tools = [own]
    agent._session_tool_prompts["s1"] = [Message("system", "in markdown")]
    log = MagicMock(
        log=[Message("system", "p", metadata={"prompt_tool_format": "markdown"})],
        logdir=tmp_path,
    )
    log.append.side_effect = log.log.append
    before = get_tools()
    try:
        set_tools([own, host])
        agent._follow_tool_format("s1", log, NATIVE)
        assert get_tools() == [own, host]
    finally:
        set_tools(before)
    assert prompted == [own]
    described = "".join(m.content for m in agent._session_tool_prompts["s1"])
    assert "in markdown" not in described
    assert "host" in described


@pytest.mark.parametrize(
    "fails_in", ["_replacement_prompt", "_host_tool_prompt", "append"]
)
def test_chat_goes_on_when_its_new_prompt_fails(monkeypatch, tmp_path, fails_in):
    """It stays in the format it has, with the user's message, and says nothing false."""
    monkeypatch.delenv("TOOL_FORMAT", raising=False)
    _import_acp()
    used = []

    def fail(*args, **kwargs):
        raise OSError("workspace is gone")

    def fake_replacement(config, **kwargs):
        return [Message("system", "new", metadata={"prompt_tool_format": "tool"})]

    def fake_step(**kwargs):
        used.append(kwargs["tool_format"])
        yield Message("assistant", "ok")

    monkeypatch.setattr("gptme.commands.llm._replacement_prompt", fake_replacement)
    if fails_in != "append":
        module = "commands.llm" if fails_in == "_replacement_prompt" else "acp.agent"
        monkeypatch.setattr(f"gptme.{module}.{fails_in}", fail)
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", fake_step)
    agent = GptmeAgent()
    agent._session_commands_advertised.add("s1")
    agent._session_models["s1"] = NATIVE
    host_prompt = [Message("system", "in markdown")]
    agent._session_tool_prompts["s1"] = host_prompt
    prompt = Message("system", "p", metadata={"prompt_tool_format": "markdown"})
    log = MagicMock(log=_Log([prompt]), workspace=None, logdir=tmp_path)
    log.append.side_effect = lambda msg: (
        fail() if msg.content == "new" else log.log.append(msg)
    )
    agent._registry.create("s1", log=log)
    result = asyncio.run(
        agent.prompt(prompt=[{"type": "text", "text": "user"}], session_id="s1")
    )
    assert result.stop_reason == "end_turn"
    assert used == ["markdown"]
    assert [m.content for m in log.log[1:]] == ["user", "ok"]
    assert agent._session_tool_prompts["s1"] is host_prompt


def test_half_saved_prompt_is_completed_and_host_tools_follow(monkeypatch, tmp_path):
    """As when the disk is full: append() then raises with the message in the chat."""
    monkeypatch.delenv("TOOL_FORMAT", raising=False)
    new = [
        Message("system", "new", metadata={"prompt_tool_format": "tool"}),
        Message("system", "more"),
    ]
    monkeypatch.setattr(
        "gptme.commands.llm._replacement_prompt", lambda config, **kwargs: new
    )
    agent = GptmeAgent()
    agent._session_tool_prompts["s1"] = [Message("system", "in markdown")]
    prompt = Message("system", "p", metadata={"prompt_tool_format": "markdown"})
    log = MagicMock(log=_Log([prompt]), logdir=tmp_path)

    def append(msg):
        log.log.append(msg)
        raise OSError("disk is full")

    log.append.side_effect = append
    with pytest.raises(OSError, match="disk is full"):
        agent._follow_tool_format("s1", log, NATIVE)
    assert log.log == [prompt, *new]
    described = "".join(m.content for m in agent._session_tool_prompts["s1"])
    assert "in markdown" not in described


def test_text_before_a_long_call_is_shown_while_the_call_is_written(monkeypatch):
    _import_acp()
    shown = threading.Event()
    in_time = []

    def fake_step(on_token, **kwargs):
        on_token("Looking.\n")
        on_token('@save(call_1): {"path": "a", "content": "')
        for _ in range(50):  # the call never ends while we look
            time.sleep(0.11)
            on_token("x")
            if shown.is_set():
                break
        in_time.append(shown.is_set())
        on_token('"}')
        yield Message("assistant", "Looking.")

    async def session_update(update, **kwargs):
        if "Looking." in str(update):
            shown.set()

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", fake_step)
    agent = GptmeAgent()
    agent._conn = MagicMock()
    agent._conn.session_update = AsyncMock(side_effect=session_update)
    agent._session_commands_advertised.add("s1")
    agent._session_models["s1"] = NATIVE
    prompt = Message("system", "p", metadata={"prompt_tool_format": "tool"})
    log = MagicMock(log=_Log([prompt]), workspace=None, logdir=None)
    log.append.side_effect = log.log.append
    agent._registry.create("s1", log=log)
    asyncio.run(agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s1"))
    assert in_time == [True]


@pytest.mark.parametrize(
    "tokens",
    [
        # Shown as a block. Not a tool with a code block of its own, as those from
        # MCP servers.
        ("Looking.\n", '@notes.find(call_1): {"q": ', '"x"}', "\nDone.\n"),
        # The second line could still become a call, so it was not shown yet.
        ("Looking.\n@erik said",),
    ],
)
def test_cancel_saves_only_text_shown_before_a_call(monkeypatch, tokens):
    _import_acp()
    streaming, release = threading.Event(), threading.Event()

    def fake_step(on_token, **kwargs):
        for token in tokens:
            time.sleep(0.11)  # past the flush interval: sent at once
            on_token(token)
        streaming.set()
        assert release.wait(5.0)
        on_token("too late")
        yield Message("assistant", "never")

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", fake_step)
    agent = GptmeAgent()
    agent._conn = MagicMock()
    agent._conn.session_update = AsyncMock()
    agent._session_commands_advertised.add("s1")
    agent._session_models["s1"] = NATIVE
    prompt = Message("system", "p", metadata={"prompt_tool_format": "tool"})
    log = MagicMock(log=_Log([prompt]), workspace=None, logdir=None)
    log.append.side_effect = log.log.append
    agent._registry.create("s1", log=log)

    async def scenario():
        task = asyncio.create_task(
            agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s1")
        )
        assert await asyncio.to_thread(streaming.wait, 5.0)
        await agent.cancel(session_id="s1")
        release.set()
        return await asyncio.wait_for(task, timeout=5.0)

    assert asyncio.run(scenario()).stop_reason == "cancelled"
    saved = log.log[2]
    assert saved.content == "Looking." + INTERRUPTED_SUFFIX
    assert (saved.metadata or {}).get("tool_format") == "tool"
    assert [m.content for m in log.log[3:]] == [INTERRUPT_CONTENT]
