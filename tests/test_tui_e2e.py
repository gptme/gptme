"""End-to-end tests for the TUI.

Two layers:

1. ``run_test``-based tests driving the real generation loop with the offline
   ``mock/echo`` model (streaming, tool confirmation, execution, queueing).
   ``mock/echo`` echoes the last user message, so a prompt containing a tool
   codeblock makes the "model" emit a real tool call.

2. tmux-based tests that spin up the actual ``gptme-tui`` binary in a real
   terminal, send keys, and assert on the captured pane. This is the layer
   that catches real-tty bugs: cooked-mode echo garbage, dead dialog keys,
   layout issues — which headless tests cannot see.
"""

import asyncio
import shutil
import subprocess
import sys
import time
import uuid
import warnings
from pathlib import Path

import pytest

pytest.importorskip("textual")

from gptme.init import init
from gptme.llm.models import set_default_model
from gptme.logmanager import LogManager
from gptme.message import Message, set_output_format
from gptme.tools import _copy_hook_registry, _restore_hook_registry, init_tools
from gptme.tools import python as python_tool
from gptme.tui.app import (
    AssistantMessage,
    ChatInput,
    ConfirmScreen,
    GptmeApp,
    SystemMessage,
)

GENERATION_TIMEOUT = 20.0


@pytest.fixture
def mock_app(tmp_path, monkeypatch):
    """A GptmeApp wired to the offline mock/echo model with the shell tool."""
    monkeypatch.setenv("GPTME_MAX_STEPS", "1")
    init(
        "mock/echo",
        interactive=True,
        tool_allowlist=["shell"],
        tool_format="markdown",
        no_confirm=False,
    )
    # init() is process-global and idempotent; explicitly (re)apply the state
    # this test needs in case another test initialized differently
    set_default_model("mock/echo")
    init_tools(["shell"])
    set_output_format("quiet")
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    # GptmeApp captures the chat context at construction: must happen after
    # the model/output-format contextvars are set
    return GptmeApp(manager, tool_format="markdown", workspace=tmp_path)


async def wait_for(pilot, condition, timeout=GENERATION_TIMEOUT, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        await asyncio.sleep(0.1)
        await pilot.pause()
        if condition():
            return
    app = pilot.app
    shown = [str(getattr(w, "content", w)) for w in app.query(SystemMessage)][-3:]
    log = [f"{m.role}: {m.content[:200]}" for m in app.manager.log[-3:]]
    raise AssertionError(
        f"Timed out waiting for {what}; state={app.state!r}, "
        f"generating={app.generating}, shown={shown}, log={log}"
    )


@pytest.mark.asyncio
async def test_e2e_generation_streams_and_renders(mock_app):
    """Submitting a prompt drives the real step loop to a rendered response."""
    app = mock_app
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        inp.text = "hello world"
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: not app.generating and app.query(AssistantMessage),
            what="assistant response",
        )
        assert app.state == "idle"
        (assistant,) = app.query(AssistantMessage)
        assert "Echo: hello world" in assistant.content
        # response persisted to the log
        assert any(
            m.role == "assistant" and "Echo: hello world" in m.content
            for m in app.manager.log
        )


@pytest.mark.slow
@pytest.mark.asyncio
async def test_e2e_tool_confirm_execute(mock_app, tmp_path):
    """A tool call raises the confirm dialog; confirming executes it."""
    app = mock_app
    marker = f"marker_{uuid.uuid4().hex[:8]}"
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        # mock/echo will echo this back, making the codeblock a real tool call;
        # `touch` is not on the shell tool's no-confirm allowlist (echo is)
        # leading text line keeps the fence at line-start after the "Echo: " prefix
        inp.text = f"run this:\n```shell\ntouch {tmp_path / marker}\n```"
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: isinstance(app.screen_stack[-1], ConfirmScreen),
            what="confirmation dialog",
        )
        await pilot.press("y")
        await wait_for(
            pilot,
            lambda: not app.generating and app.state == "idle",
            what="generation to finish",
        )
        assert (tmp_path / marker).exists(), "confirmed tool should have executed"
        assert app.query(SystemMessage), "tool output should be rendered"


@pytest.fixture
def watch_hooks():
    """The watch tool's hooks, as an earlier test that loaded it leaves them.

    They stay registered when other tools are loaded, so a ``sleep`` meets the
    watch tool's guard in any test order. Removed again for the tests after.
    """
    before = _copy_hook_registry()
    init_tools(["shell", "watch"])
    yield
    _restore_hook_registry(before)


@pytest.mark.slow
@pytest.mark.asyncio
async def test_ctrl_c_stops_shell_slash_command(watch_hooks, mock_app, tmp_path):
    mock_app.auto_confirm = True
    started = tmp_path / "slash-started"
    late = tmp_path / "slash-late"
    following = tmp_path / "slash-following"
    async with mock_app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = mock_app.query_one("#input", ChatInput)
        inp.text = f"/shell touch {started}; sleep 30; touch {late}"
        await pilot.press("enter")
        await wait_for(pilot, started.exists, what="slash command to start")
        await pilot.press("ctrl+c")
        await wait_for(
            pilot,
            lambda: not mock_app.generating,
            timeout=5,
            what="slash command to stop",
        )
        assert not late.exists()
        assert mock_app.state == "idle"
        inp.text = f"/shell touch {following}"
        await pilot.press("enter")
        await wait_for(pilot, following.exists, what="next slash command")
        await wait_for(pilot, lambda: not mock_app.generating)


@pytest.fixture
def mock_app_ipython(tmp_path, monkeypatch):
    """mock_app with the ipython tool too."""
    # These tests assert the in-process interrupt contract: Ctrl+C raises
    # KeyboardInterrupt into the TUI worker thread and the traceback is logged.
    # The kernel backend stops the cell too but reports an "Interrupted" turn
    # instead, so pin the backend here. Auto-detection would otherwise switch
    # CI (which runs `uv run`, so VIRTUAL_ENV / `.venv` are present) to the
    # kernel backend and make this in-process contract untestable.
    monkeypatch.setattr(python_tool, "_IPYTHON_BACKEND", "inprocess")
    monkeypatch.setenv("GPTME_MAX_STEPS", "1")
    init(
        "mock/echo",
        interactive=True,
        tool_allowlist=["shell", "ipython"],
        tool_format="markdown",
        no_confirm=False,
    )
    set_default_model("mock/echo")
    init_tools(["shell", "ipython"])
    set_output_format("quiet")
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    return GptmeApp(manager, tool_format="markdown", workspace=tmp_path)


def _sleepers(marker: str) -> list[str]:
    out = subprocess.run(
        ["pgrep", "-f", marker], capture_output=True, text=True, check=False
    )
    return out.stdout.split()


async def _run_and_interrupt(app, pilot, block: str) -> float:
    """Send a prompt whose echo runs ``block``, confirm it, press Ctrl+C once
    it runs; return how long the turn took to stop."""
    inp = app.query_one("#input", ChatInput)
    inp.text = f"run this:\n{block}"
    await pilot.press("enter")
    await wait_for(
        pilot,
        lambda: isinstance(app.screen_stack[-1], ConfirmScreen),
        what="confirmation dialog",
    )
    await pilot.press("y")
    await asyncio.sleep(1.0)  # let the tool start blocking
    await pilot.pause()
    assert app.generating
    start = time.monotonic()
    await pilot.press("ctrl+c")
    await wait_for(
        pilot,
        lambda: not app.generating and app.state == "idle",
        timeout=10,
        what="interrupted turn to end",
    )
    return time.monotonic() - start


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process handling")
@pytest.mark.asyncio
async def test_e2e_ctrl_c_stops_running_shell_command(mock_app):
    app = mock_app
    marker = f"sleep 3{uuid.uuid4().int % 1000:03d}"
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        took = await _run_and_interrupt(app, pilot, f"```shell\n{marker}\n```")
    assert took < 5
    assert not _sleepers(marker)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process handling")
@pytest.mark.parametrize(
    "code",
    [
        "import time\ntime.sleep({n})",
        "import subprocess\nsubprocess.run(['sleep', '{n}'])",
    ],
)
@pytest.mark.asyncio
async def test_e2e_ctrl_c_stops_running_ipython_cell(mock_app_ipython, code):
    """ipython runs in-process on the TUI worker thread: Ctrl+C must still
    stop a cell blocked in time.sleep or a subprocess."""
    app = mock_app_ipython
    n = 300 + uuid.uuid4().int % 600
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        took = await _run_and_interrupt(
            app, pilot, "```ipython\n" + code.format(n=n) + "\n```"
        )
    assert took < 5
    assert not _sleepers(f"sleep {n}")
    assert any("KeyboardInterrupt" in m.content for m in app.manager.log)


@pytest.mark.slow
@pytest.mark.asyncio
async def test_e2e_running_tool_is_shown(mock_app, tmp_path):
    """While a slow tool runs, its parsed call and a running line are shown
    instead of the raw stream preview and a bare "generating" status."""
    from gptme.tui.app import StreamingMessage, ToolPlaceholder

    app = mock_app
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        inp.text = "run this:\n```shell\nsleep 2 && echo slept-ok\n```"
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: isinstance(app.screen_stack[-1], ConfirmScreen),
            what="confirmation dialog",
        )
        await pilot.press("y")
        await wait_for(
            pilot,
            lambda: app.state == "running shell" and app.query(ToolPlaceholder),
            what="running tool line",
        )
        assert app.generating
        assert not app.query(StreamingMessage)
        assert len(app.query(AssistantMessage)) == 1
        (placeholder,) = app.query(ToolPlaceholder)
        assert "sleep 2 && echo slept-ok" in str(placeholder._body.render())
        await wait_for(
            pilot,
            lambda: not app.generating and app.state == "idle",
            what="generation to finish",
        )
        assert len(app.query(AssistantMessage)) == 1
        # the turn stopped after the tool (max steps): its line stays as a
        # record of what ran, rather than vanish and shrink the chat
        (placeholder,) = app.query(ToolPlaceholder)
        assert "Ran shell" in str(placeholder._body.render())
        assert any("slept-ok" in m.content for m in app.manager.log)


@pytest.mark.slow
@pytest.mark.asyncio
async def test_e2e_queued_prompt_steers_running_turn(mock_app, monkeypatch):
    """A prompt queued while a tool runs joins the turn at the next step,
    instead of waiting for the whole turn to finish."""
    monkeypatch.setenv("GPTME_MAX_STEPS", "3")
    app = mock_app
    generations: list[bool] = []
    real_start = app._start_generation

    def counting_start() -> None:
        generations.append(True)
        real_start()

    monkeypatch.setattr(app, "_start_generation", counting_start)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        # the tool runs until the test releases it, after queuing
        release = Path(app.workspace) / f"release-{uuid.uuid4().hex[:8]}"
        inp.text = (
            f"run this:\n```shell\nwhile [ ! -e {release} ]; do sleep 0.1; done\n```"
        )
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: isinstance(app.screen_stack[-1], ConfirmScreen),
            what="confirmation dialog",
        )
        await pilot.press("y")
        await pilot.pause()
        inp.text = "steer this way"
        await pilot.press("enter")
        inp.text = "and this too"
        await pilot.press("enter")
        await pilot.pause()
        assert app.prompt_queue == ["steer this way", "and this too"]
        release.touch()
        await wait_for(
            pilot,
            lambda: not app.generating and app.state == "idle",
            what="generation to finish",
        )
        roles = [(m.role, m.content) for m in app.manager.log if not m.hide]
        users = [c for r, c in roles if r == "user"]
        # both joined the same next step, in order
        assert users[-2:] == ["steer this way", "and this too"]
        # which answered them (mock/echo echoes the last one back)
        assert roles[-1][0] == "assistant" and "and this too" in roles[-1][1]
        assert app.prompt_queue == []
        assert len(generations) == 1  # one turn, not a second one after it


@pytest.mark.slow
@pytest.mark.asyncio
async def test_e2e_queued_url_prompt_confirms_at_queue_time(mock_app, monkeypatch):
    """Queuing a prompt with URLs asks about fetching right away; the prompt
    then steers the running turn like any other."""
    from gptme.tui.app import UrlConfirmScreen

    monkeypatch.setenv("GPTME_MAX_STEPS", "3")
    app = mock_app
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        # the tool runs until the test releases it, after queuing
        release = Path(app.workspace) / f"release-{uuid.uuid4().hex[:8]}"
        inp.text = (
            f"run this:\n```shell\nwhile [ ! -e {release} ]; do sleep 0.1; done\n```"
        )
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: isinstance(app.screen_stack[-1], ConfirmScreen),
            what="confirmation dialog",
        )
        await pilot.press("y")
        await pilot.pause()
        inp.text = "also see https://example.invalid/page"
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: isinstance(app.screen_stack[-1], UrlConfirmScreen),
            what="URL dialog at queue time",
        )
        assert app.generating
        await pilot.press("n")  # don't fetch
        await pilot.pause()
        assert len(app.prompt_queue) == 1
        release.touch()
        await wait_for(
            pilot,
            lambda: not app.generating and app.state == "idle",
            what="generation to finish",
        )
        users = [m.content for m in app.manager.log if m.role == "user"]
        assert users[-1] == "also see https://example.invalid/page"
        assert app.prompt_queue == []
        assert not isinstance(app.screen_stack[-1], UrlConfirmScreen)  # asked once


@pytest.mark.slow
@pytest.mark.asyncio
async def test_e2e_tool_skip(mock_app, tmp_path):
    """Declining the confirm dialog skips execution and returns to idle."""
    app = mock_app
    marker = f"marker_{uuid.uuid4().hex[:8]}"
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        # leading text line keeps the fence at line-start after the "Echo: " prefix
        inp.text = f"run this:\n```shell\ntouch {tmp_path / marker}\n```"
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: isinstance(app.screen_stack[-1], ConfirmScreen),
            what="confirmation dialog",
        )
        await pilot.press("n")
        await wait_for(
            pilot,
            lambda: not app.generating and app.state == "idle",
            what="generation to finish",
        )
        assert not (tmp_path / marker).exists(), "skipped tool must not execute"


@pytest.mark.slow
@pytest.mark.asyncio
async def test_e2e_ctrl_c_cancels_tool_confirm(mock_app, tmp_path):
    """Ctrl+C at the confirm dialog declines the tool and interrupts the turn."""
    app = mock_app
    marker = f"marker_{uuid.uuid4().hex[:8]}"
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        inp.text = f"run this:\n```shell\ntouch {tmp_path / marker}\n```"
        await pilot.press("enter")
        await wait_for(
            pilot,
            lambda: isinstance(app.screen_stack[-1], ConfirmScreen),
            what="confirmation dialog",
        )
        await pilot.press("ctrl+c")
        await wait_for(
            pilot,
            lambda: not app.generating and app.state == "idle",
            what="generation to finish",
        )
        assert not isinstance(app.screen_stack[-1], ConfirmScreen)
        assert not (tmp_path / marker).exists(), "cancelled tool must not execute"
        assert app.is_running, "Ctrl+C at a dialog must not quit the app"


@pytest.mark.slow
@pytest.mark.asyncio
async def test_e2e_queue_dispatches_after_turn(mock_app, monkeypatch):
    """Prompts queued while generating are submitted when the turn ends."""
    import threading

    import gptme.llm.llm_mock as llm_mock

    app = mock_app
    orig_stream = llm_mock.stream

    # Gate that holds the first stream open until after we verify the queue.
    # time.sleep()-based delays are unreliable: the Textual event loop can
    # process the worker-done message during await pilot.pause(), clearing the
    # queue before our assertion runs. A threading.Event is deterministic.
    first_turn_gate = threading.Event()
    call_count = 0

    def gated_stream(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        is_first = call_count == 1

        def gen():
            if is_first:
                first_turn_gate.wait()  # block until test releases
            yield from orig_stream(*args, **kwargs)

        return gen()

    monkeypatch.setattr(llm_mock, "stream", gated_stream)

    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#input", ChatInput)
        inp.text = "first message please"
        await pilot.press("enter")
        # generating is set synchronously on submit; the gate holds the first
        # stream open so we can safely queue the next prompt and assert
        assert app.generating
        inp.text = "second message please"
        await pilot.press("enter")
        await pilot.pause()
        assert app.prompt_queue == ["second message please"]
        # Release the gate: first stream completes, generation ends, queued
        # prompt is dispatched
        first_turn_gate.set()
        await wait_for(
            pilot,
            lambda: (
                not app.generating
                and not app.prompt_queue
                and sum(
                    1
                    for m in app.manager.log
                    if m.role == "assistant" and m.content.startswith("Echo:")
                )
                >= 2
            ),
            what="queued prompt to be processed",
        )
        assert any(
            "Echo: second message please" in m.content
            for m in app.manager.log
            if m.role == "assistant"
        )


@pytest.mark.slow
@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_e2e_tools_still_run_after_subagent(tmp_path, monkeypatch):
    """Regression: after the assistant spawns a thread-mode subagent from
    ipython, later tool calls in the session must still execute.

    The subagent's nested chat() used to reset the process-global tool format
    to "markdown", so the parent's native ``@tool(id): {...}`` calls were no
    longer parsed and silently never ran.
    """
    pytest.importorskip("IPython")
    import json

    monkeypatch.setenv("GPTME_MAX_STEPS", "1")
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    from gptme.config import ChatConfig, get_config
    from gptme.tools import clear_tools

    # This test checks tool-format isolation, not automatic continuation.
    # mock/echo repeats the spawning prompt on every completion wake, so
    # leaving autowake enabled would create an endless chain of children.
    monkeypatch.setattr(get_config(), "chat", ChatConfig(watch_autowake=False))

    tools = ["shell", "ipython", "subagent"]
    init("mock/echo", interactive=True, tool_allowlist=tools, tool_format="tool")
    set_default_model("mock/echo")
    # fresh load so ipython registers the subagent functions
    clear_tools()
    init_tools(tools)
    set_output_format("quiet")
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    app = GptmeApp(manager, tool_format="tool", workspace=tmp_path, auto_confirm=True)

    code = (
        'subagent("t1", "hi\\n```complete\\nSUB-DONE\\n```")\n'
        'print("STATUS", subagent_wait("t1", timeout=60)["status"])'
    )
    calls = [
        "@ipython(c1): " + json.dumps({"code": code}),
        "@shell(c2): " + json.dumps({"command": "echo after-subagent"}),
        "@ipython(c3): " + json.dumps({"code": "print(40 + 2)"}),
    ]

    def tool_results() -> list[str]:
        return [
            m.content
            for m in manager.log
            if m.role == "system"
            and ("Executed code block" in m.content or "echo" in m.content)
        ]

    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        for i, call in enumerate(calls):
            inp = app.query_one("#input", ChatInput)
            # leading line keeps the call at line-start after the "Echo: " prefix
            inp.text = f"step {i}\n{call}"
            await pilot.press("enter")
            await wait_for(
                pilot,
                lambda n=i + 1: not app.generating and len(tool_results()) >= n,
                timeout=90,
                what=f"tool result for step {i}",
            )

    results = tool_results()
    assert "STATUS success" in results[0]
    assert "after-subagent" in results[1]
    assert "42" in results[2]


# ---------------------------------------------------------------------------
# Real-TTY tests via tmux
# ---------------------------------------------------------------------------

TMUX = shutil.which("tmux")

# fragments of escape sequences that show up as literal text when the tty is
# in cooked/echo mode (SGR mouse reports, VREPRINT, CSI fragments)
ESCAPE_GARBAGE = ["[<3", "^R", "[?100", ";4M", ";3M"]


class TmuxTUI:
    """Drive a real gptme-tui process in a tmux pane."""

    def __init__(self, tmp_path: Path, extra_args: str = "", size=(100, 30)):
        self.session = f"tuie2e_{uuid.uuid4().hex[:8]}"
        self.tmp_path = tmp_path
        # hermetic env: fresh HOME so the user's real config (plugins, hooks,
        # TTS, …) can't leak into the test run
        home = tmp_path / "home"
        home.mkdir(exist_ok=True)
        env = (
            f"HOME={home} "
            f"XDG_CONFIG_HOME={home / '.config'} "
            f"XDG_DATA_HOME={home / '.local' / 'share'} "
            f"GPTME_LOGS_HOME={tmp_path / 'logs'} "
            f"GPTME_MAX_STEPS=1 "
            f"COLUMNS={size[0]} LINES={size[1]}"
        )
        # NOTE: do not redirect stderr — the Textual driver renders the UI
        # via sys.__stderr__
        cmd = (
            f"env {env} {sys.executable} -m gptme.tui.main "
            f"-m mock/echo -w {tmp_path} {extra_args}"
        )
        try:
            subprocess.run(
                [
                    "tmux",
                    "new-session",
                    "-d",
                    "-s",
                    self.session,
                    "-x",
                    str(size[0]),
                    "-y",
                    str(size[1]),
                    cmd,
                ],
                check=True,
                timeout=15,
            )
        except BaseException:
            # new-session can create the detached session before the client
            # returns. If we raise here the fixture never records us, so
            # kill best-effort before propagating.
            self.kill()
            raise

    def send(self, keys: str, literal: bool = True) -> None:
        args = ["tmux", "send-keys", "-t", self.session]
        if literal:
            args.append("-l")
        args.append(keys)
        subprocess.run(args, check=True, timeout=10)

    def send_key(self, key: str) -> None:
        """Send a named key (Enter, Escape, Tab, …)."""
        subprocess.run(
            ["tmux", "send-keys", "-t", self.session, key], check=True, timeout=10
        )

    def capture(self) -> str:
        # pytest-timeout cannot interrupt a blocked tmux subprocess
        # (gptme/gptme#4009 hung TestTmuxRealTerminal until the 6h job cap).
        # Bound the call so a wedged tmux fails this test instead of hanging
        # the job. Do not translate timeout into "" — negative assertions
        # (assert_no_escape_garbage) would then pass on an unread pane.
        result = subprocess.run(
            ["tmux", "capture-pane", "-t", self.session, "-p"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout

    def capture_scrollback(self, lines: int = 1000) -> str:
        """Capture pane content including scrollback history."""
        result = subprocess.run(
            ["tmux", "capture-pane", "-t", self.session, "-p", "-S", f"-{lines}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout

    def wait_for(self, needle: str, timeout: float = 30.0) -> str:
        deadline = time.monotonic() + timeout
        content = ""
        while time.monotonic() < deadline:
            content = self.capture()
            if needle in content:
                return content
            time.sleep(0.3)
        raise AssertionError(
            f"Timed out waiting for {needle!r} in tmux pane.\n--- pane ---\n{content}"
        )

    def wait_ready(self) -> None:
        """Wait until the app renders and settles enough to receive input.

        Right after first paint, Textual is still negotiating terminal
        protocols and can drop the first keypress.
        """
        self.wait_for("Ctrl+J newline")
        time.sleep(0.7)

    def resume(self, expect: str, timeout: float = 10.0) -> str:
        """Press Enter on the empty input to resume generation, with retries
        (a keypress sent during app startup can be dropped)."""
        for _attempt in range(3):
            self.send_key("Enter")
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                content = self.capture()
                if expect in content:
                    return content
                time.sleep(0.3)
        raise AssertionError(
            f"Resume did not produce {expect!r}.\n--- pane ---\n{self.capture()}"
        )

    def alive(self) -> bool:
        try:
            return (
                subprocess.run(
                    ["tmux", "has-session", "-t", self.session],
                    capture_output=True,
                    check=False,
                    timeout=5,
                ).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            return False

    def kill(self) -> None:
        # timeout_func_only leaves teardown unguarded; a wedged kill-session
        # previously held the xdist worker until GitHub cancelled the job.
        try:
            subprocess.run(
                ["tmux", "kill-session", "-t", self.session],
                check=False,
                timeout=5,
            )
        except subprocess.TimeoutExpired:
            warnings.warn(
                f"tmux kill-session timed out for {self.session}; session may leak",
                RuntimeWarning,
                stacklevel=2,
            )


def test_tmux_kill_returns_when_tmux_blocks(monkeypatch):
    """Regression: unbounded kill-session hung an xdist worker for 6h (#4009)."""

    def fake_run(*args, **kwargs):
        timeout = kwargs.get("timeout")
        if timeout is None:
            raise AssertionError("tmux kill-session must pass timeout=")
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    tui = TmuxTUI.__new__(TmuxTUI)
    tui.session = "tuie2e_fake"
    with pytest.warns(RuntimeWarning, match="kill-session timed out"):
        tui.kill()


def test_tmux_capture_timeout_is_not_empty_pane(monkeypatch):
    """Timed-out capture must not look like an empty pane (false-pass)."""

    def fake_run(*args, **kwargs):
        timeout = kwargs.get("timeout")
        if timeout is None:
            raise AssertionError("tmux capture-pane must pass timeout=")
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    tui = TmuxTUI.__new__(TmuxTUI)
    tui.session = "tuie2e_fake"
    with pytest.raises(subprocess.TimeoutExpired):
        tui.capture()


def test_tmux_init_kills_session_if_startup_times_out(tmp_path, monkeypatch):
    """If new-session times out after creating the session, kill it.

    Distinguishes the cleanup-success path from kill() itself timing out
    (covered by test_tmux_kill_returns_when_tmux_blocks). A fake that times
    out on every tmux call would only prove we *attempted* kill-session.
    """
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        timeout = kwargs.get("timeout")
        if timeout is None:
            raise AssertionError("tmux calls must pass timeout=")
        if list(args)[:2] == ["tmux", "new-session"]:
            raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(subprocess.TimeoutExpired):
            TmuxTUI(tmp_path)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)], (
        "kill-session succeeded; kill() must not warn"
    )
    assert any(c[:2] == ["tmux", "new-session"] for c in calls)
    assert any(c[:2] == ["tmux", "kill-session"] for c in calls)


@pytest.fixture
def tmux_tui(tmp_path):
    sessions: list[TmuxTUI] = []

    def start(extra_args: str = "-t shell") -> TmuxTUI:
        tui = TmuxTUI(tmp_path, extra_args=extra_args)
        sessions.append(tui)
        return tui

    yield start
    for tui in sessions:
        tui.kill()


def seed_conversation(tmp_path: Path, name: str, content: str) -> None:
    """Create a conversation whose last message is a user prompt.

    The single-line Input can't be used to type multiline codeblocks, so tool
    call prompts are seeded on disk; pressing Enter on the empty input then
    resumes generation from the pending user message.
    """
    from gptme.logmanager import Log

    logdir = tmp_path / "logs" / name
    logdir.mkdir(parents=True, exist_ok=True)
    Log([Message("user", content)]).write_jsonl(logdir / "conversation.jsonl")


def assert_no_escape_garbage(pane: str) -> None:
    for fragment in ESCAPE_GARBAGE:
        assert fragment not in pane, (
            f"escape-sequence garbage {fragment!r} visible in pane:\n{pane}"
        )


@pytest.mark.skipif(not TMUX, reason="tmux not available")
@pytest.mark.timeout(120)
class TestTmuxRealTerminal:
    @pytest.mark.slow
    def test_renders_and_responds(self, tmux_tui):
        """The TUI starts in a real terminal, accepts input, renders response."""
        tui = tmux_tui()
        tui.wait_ready()
        tui.send("hello from tmux")
        tui.send_key("Enter")
        pane = tui.wait_for("Echo: hello from tmux")
        assert_no_escape_garbage(pane)
        # status bar present with model + state
        assert "mock/echo" in pane
        assert "idle" in pane

    @pytest.mark.slow
    def test_confirm_dialog_keys_work(self, tmux_tui, tmp_path):
        """Type a multiline tool-call prompt live (Ctrl+J for newlines); the
        dialog answers with a single keypress (regression: cooked-mode tty
        line-buffers input, so y/n appeared dead)."""
        marker = tmp_path / "confirmed.txt"
        tui = tmux_tui(extra_args="-t shell")
        tui.wait_ready()
        # multiline input: Ctrl+J inserts newlines, Enter submits
        for i, line in enumerate(["run this:", "```shell", f"touch {marker}", "```"]):
            if i:
                tui.send_key("C-j")
            tui.send(line)
        tui.send_key("Enter")
        tui.wait_for("Execute shell?")
        tui.send("y")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.3)
        assert marker.exists(), "y keypress should confirm and execute the tool"
        assert_no_escape_garbage(tui.capture())

    @pytest.mark.slow
    def test_ipython_does_not_corrupt_tty(self, tmux_tui, tmp_path):
        """Regression: ipython init resets the tty to cooked/echo mode, which
        echoed typed chars and mouse reports as garbage and broke input."""
        seed_conversation(
            tmp_path, "ipython-test", "run this:\n```ipython\nprint('tty_marker')\n```"
        )
        tui = tmux_tui(extra_args="-t shell,ipython -n ipython-test")
        tui.wait_ready()
        # empty-submit resumes generation from the pending user message
        tui.resume("Execute ipython?")
        tui.send("y")
        # max-steps info message marks the end of the turn deterministically
        tui.wait_for("Reached max steps", timeout=30)
        # after ipython ran, typing must still work without cooked-mode echo
        time.sleep(1.5)  # give the tty watchdog a cycle
        tui.send("still typing fine")
        pane = tui.wait_for("still typing fine")
        assert_no_escape_garbage(pane)
        # simulate what a terminal sends on mouse-move with SGR tracking on;
        # in cooked/echo mode these bytes would be echoed into the pane
        tui.send("\x1b[<35;10;4M")
        time.sleep(0.5)
        assert_no_escape_garbage(tui.capture())
        assert tui.alive()


@pytest.mark.skipif(not TMUX, reason="tmux not available")
@pytest.mark.timeout(120)
class TestTmuxInlineMode:
    """--inline: native-scrollback rendering (no alternate screen)."""

    @pytest.mark.slow
    def test_inline_prints_to_scrollback(self, tmux_tui, tmp_path):
        tui = tmux_tui(extra_args="-t shell --inline")
        tui.wait_ready()
        tui.send("hello inline")
        tui.send_key("Enter")
        tui.wait_for("Echo: hello inline")
        # Wait for the input prompt to confirm rendering is complete.
        tui.wait_for("Ctrl+J newline")
        # In --inline mode the response is emitted to native scrollback (above
        # the live input region). tmux capture-pane without -S only shows the
        # current 30-line visible screen, so "Echo: hello inline" can scroll
        # above that window by the time the prompt re-appears, causing
        # ValueError from str.index(). Use a scrollback-aware capture so both
        # strings are always in the same snapshot.
        pane = tui.capture_scrollback()
        assert_no_escape_garbage(pane)
        # transcript lines are in scrollback (lower index) above the live
        # input region which contains the prompt (higher index). Use rindex so
        # we compare against the re-rendered prompt AFTER the echo, not the
        # initial startup prompt that appears earlier in the scrollback.
        assert pane.index("Echo: hello inline") < pane.rindex("Ctrl+J newline")

    @pytest.mark.slow
    def test_inline_approval_shows_whole_command(self, tmp_path):
        """On a full screen, neither the dialog nor the call above loses lines."""
        command = [f"touch file{i}" for i in range(1, 13)]
        tui = TmuxTUI(tmp_path, "-t shell --inline", size=(80, 24))
        try:
            tui.wait_ready()
            for i, line in enumerate(["run this:", "```shell", *command, "```"]):
                if i:
                    tui.send_key("C-j")
                tui.send(line)
            tui.send_key("Enter")
            tui.wait_for("Execute shell?")
            deadline = time.monotonic() + 10
            while True:  # until the dialog has settled
                pane = tui.capture_scrollback()
                above, dialog = pane.rsplit("Execute shell?", 1)
                # without its title, which names the first line, too
                call = above[above.rindex("shell: touch file1") :].split("\n", 1)[1]
                missing = [
                    line
                    for part in (call, dialog)
                    for line in command
                    if f"{line} " not in part
                ]
                if not missing or time.monotonic() > deadline:
                    break
                time.sleep(0.1)
        finally:
            tui.kill()
        assert missing == [], pane

    @pytest.mark.slow
    def test_inline_tool_flow(self, tmux_tui, tmp_path):
        marker = tmp_path / "inline_marker"
        tui = tmux_tui(extra_args="-t shell --inline")
        tui.wait_ready()
        for i, line in enumerate(["run this:", "```shell", f"touch {marker}", "```"]):
            if i:
                tui.send_key("C-j")
            tui.send(line)
        tui.send_key("Enter")
        tui.wait_for("Execute shell?")
        tui.send("y")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.3)
        assert marker.exists()
        # tool output printed as a collapsed summary line
        pane = tui.wait_for("Ran command")
        assert "▶" in pane
        assert_no_escape_garbage(pane)
