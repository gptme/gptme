"""End-to-end Ctrl-C tests for the interactive CLI (gptme/gptme#6350).

Each test runs the real ``gptme`` CLI in a pseudo-terminal with a scripted
stub model and presses Ctrl-C by writing ``\\x03`` to the terminal, so the
kernel's line discipline delivers SIGINT (or prompt_toolkit reads the key in
raw mode) exactly as for a user.

``PYTEST_CURRENT_TEST`` is removed from the child environment:
``handle_keyboard_interrupt`` raises unconditionally when it is set, which
would hide the interruptible-state bugs these tests exist to catch.
"""

import json
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import pytest

pexpect = pytest.importorskip("pexpect")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX pty"),
]

# A reply that streams until interrupted (~60s), then marks its own end.
STREAM_FOREVER = "<stream-forever>"
PROMPT_TIMEOUT = 30
INTERRUPT_TIMEOUT = 10

_DRIVER = textwrap.dedent(
    '''
    """Run the gptme CLI against scripted replies (see test_cli_interrupt_e2e)."""
    import json
    import os
    import sys
    import time

    from gptme import llm

    REPLIES = json.loads(os.environ["GPTME_TEST_REPLIES"])


    def _stream(messages, model, tools, **kwargs):
        n = sum(1 for m in messages if m.role == "assistant")
        reply = REPLIES[min(n, len(REPLIES) - 1)]

        def gen():
            if reply != "<stream-forever>":
                yield reply
                return {"model": model}
            yield "STREAM_START "
            for _ in range(1200):
                time.sleep(0.05)
                yield "."
            yield " STREAM_END"
            return {"model": model}

        return llm._StreamWithMetadata(gen(), model)


    def _chat_complete(messages, model, tools, **kwargs):
        # Conversation naming and other side calls: never reach the network.
        return "stub-name", {"model": model}


    llm._stream = _stream
    llm._chat_complete = _chat_complete

    from gptme.cli.main import main

    sys.argv = ["gptme", *sys.argv[1:]]
    main()
    '''
)


def _shell(cmd: str) -> str:
    return f"Running it.\n\n```shell\n{cmd}\n```\n"


@pytest.fixture
def spawn_cli(tmp_path: Path):
    """Start the CLI in a pty; yields a factory, and kills leftovers on exit."""
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    children = []

    def spawn(replies: list[str], *extra_args: str, prompt: str = "go"):
        # The host's shell-timeout settings would change which execution path
        # the shell tool takes (a short GPTME_SHELL_TIMEOUT disables foreground
        # promotion), so local runs would not match CI.
        dropped = {
            "PYTEST_CURRENT_TEST",
            "GPTME_SHELL_TIMEOUT",
            "GPTME_SHELL_FOREGROUND_TIMEOUT",
        }
        env = {k: v for k, v in os.environ.items() if k not in dropped}
        env.update(
            HOME=str(home),
            XDG_CONFIG_HOME=str(home / ".config"),
            XDG_DATA_HOME=str(home / ".local" / "share"),
            OPENAI_API_KEY="sk-test-not-used",
            GPTME_TEST_REPLIES=json.dumps(replies),
            PYTHONPATH=os.pathsep.join(
                [str(Path(__file__).parent.parent), env.get("PYTHONPATH", "")]
            ).rstrip(os.pathsep),
            TERM="xterm",
            GPTME_CHECK_UPDATE="false",
        )
        args = [
            str(driver),
            "--model",
            "openai/gpt-4o",
            "--tool-format",
            "markdown",
            "--tools",
            "shell",
            "--name",
            "interrupt-e2e",
            *extra_args,
        ]
        if prompt:
            args.append(prompt)
        child = pexpect.spawn(
            sys.executable,
            args,
            env=env,
            cwd=str(workspace),
            encoding="utf-8",
            codec_errors="replace",
            timeout=PROMPT_TIMEOUT,
            dimensions=(50, 200),
        )
        children.append(child)
        return child

    yield spawn

    for child in children:
        if child.isalive():
            child.terminate(force=True)


def _ctrl_c(child) -> None:
    # Let the interrupted step settle into its blocking call first.
    time.sleep(1.0)
    child.send("\x03")


def _submit(child, text: str) -> None:
    """Type a prompt at the idle `User:` prompt and press Enter.

    A typed first prompt goes through _get_user_input(), which clears the
    interruptible flag; a CLI-argument prompt inherits main()'s arming instead.
    """
    child.expect("User")
    child.send(text + "\r")  # Enter; "\n" is Ctrl-J, which inserts a newline


def _wait_for_tool_start(workspace: Path) -> None:
    """Block until the slow tool has started (its start marker file exists)."""
    deadline = time.monotonic() + PROMPT_TIMEOUT
    while not (workspace / STARTED_FILE).exists():
        assert time.monotonic() < deadline, "slow tool never started"
        time.sleep(0.1)


def _assert_tool_was_stopped(workspace: Path) -> None:
    """Wait past the tool's sleep and check its trailing command never ran."""
    time.sleep(TOOL_SLEEP + 1)
    assert not (workspace / FINISHED_FILE).exists(), (
        "slow tool kept running after Ctrl-C"
    )


def _assert_back_at_prompt_then_exit(child) -> str:
    """The session survived the interrupt: it is alive and exits on Ctrl-D.

    Returns the output printed after the last match, up to exit.
    """
    # Give the CLI time to (wrongly) exit or keep running before probing.
    time.sleep(1.0)
    assert child.isalive(), "CLI exited after Ctrl-C instead of returning to prompt"
    child.sendeof()
    child.expect(pexpect.EOF, timeout=PROMPT_TIMEOUT)
    child.close()
    assert child.exitstatus == 0, child.before
    return child.before


# The shell tool captures a foreground command's output (it is printed only
# when the command ends), so start and completion are observed as files: the
# test presses Ctrl-C once the start file exists, and if Ctrl-C does not stop
# the command, `touch` runs once the sleep elapses and the test sees the file.
TOOL_SLEEP = 4
STARTED_FILE = "tool_started.txt"
FINISHED_FILE = "tool_finished.txt"
SLOW_TOOL = _shell(
    f"touch {STARTED_FILE} && sleep {TOOL_SLEEP} && touch {FINISHED_FILE}"
)
FIRST_TOOL = _shell("touch first.txt && printf 'FIRST_%s\\n' DONE")


def test_ctrl_c_while_streaming_returns_to_prompt(spawn_cli):
    """Case 1: Ctrl-C during a streamed reply interrupts it and keeps the session.

    The text streamed so far stays in the conversation.
    """
    child = spawn_cli([STREAM_FOREVER, "unused"], "--stream", prompt="")
    _submit(child, "go")
    child.expect("STREAM_START")
    _ctrl_c(child)
    child.expect("Interrupted during response generation", timeout=INTERRUPT_TIMEOUT)
    assert "STREAM_END" not in child.before
    _assert_back_at_prompt_then_exit(child)
    (log,) = Path(os.environ["GPTME_LOGS_HOME"]).rglob("conversation.jsonl")
    messages = [json.loads(line) for line in log.read_text().splitlines()]
    (reply,) = [m["content"] for m in messages if m.get("role") == "assistant"]
    assert reply.startswith("STREAM_START .")
    assert reply.endswith(" [INTERRUPTED]")


def test_ctrl_c_while_tool_runs_interrupts_tool(spawn_cli, tmp_path):
    """Case 2: Ctrl-C during a slow shell command stops it and ends the turn."""
    child = spawn_cli([SLOW_TOOL, "unused"], "--no-confirm", prompt="")
    _submit(child, "go")
    _wait_for_tool_start(tmp_path / "workspace")
    _ctrl_c(child)
    child.expect("Interrupted", timeout=INTERRUPT_TIMEOUT)
    _assert_tool_was_stopped(tmp_path / "workspace")
    _assert_back_at_prompt_then_exit(child)


def test_ctrl_c_stops_a_command_the_user_typed(spawn_cli, tmp_path):
    """Case 2b: Ctrl-C stops `/shell ...` too, and the next command runs."""
    child = spawn_cli(["unused"], "--no-confirm", prompt="")
    _submit(
        child,
        f"/shell touch {STARTED_FILE} && sleep {TOOL_SLEEP} && touch {FINISHED_FILE}",
    )
    _wait_for_tool_start(tmp_path / "workspace")
    _ctrl_c(child)
    child.expect("Command interrupted", timeout=INTERRUPT_TIMEOUT)
    child.expect_exact("\x1b[?2004h")  # reading input again
    child.send("/shell printf 'NEXT_%s\\n' RAN\r")
    child.expect("NEXT_RAN", timeout=INTERRUPT_TIMEOUT)
    _assert_tool_was_stopped(tmp_path / "workspace")
    _assert_back_at_prompt_then_exit(child)


def test_ctrl_c_at_tool_confirmation_does_not_hang(spawn_cli, tmp_path):
    """Case 3a: Ctrl-C at the confirmation prompt declines instead of hanging."""
    # `touch` is not auto-allowlisted, so the CLI must ask before running it.
    child = spawn_cli([_shell("touch declined.txt"), "unused"])
    child.expect(r"Execute shell\?")
    _ctrl_c(child)
    child.expect("Interrupted", timeout=INTERRUPT_TIMEOUT)
    _assert_back_at_prompt_then_exit(child)
    assert not (tmp_path / "workspace" / "declined.txt").exists()


def test_ctrl_c_streaming_after_always_confirm(spawn_cli):
    """Case 3b: answering "a" (always confirm) must not disarm later Ctrl-C."""
    child = spawn_cli([FIRST_TOOL, STREAM_FOREVER, "unused"], "--stream")
    child.expect(r"Execute shell\?")
    child.send("a\r")
    child.expect("FIRST_DONE")
    child.expect("STREAM_START")
    _ctrl_c(child)
    child.expect("Interrupted during response generation", timeout=INTERRUPT_TIMEOUT)
    assert "STREAM_END" not in child.before
    _assert_back_at_prompt_then_exit(child)


def test_ctrl_c_tool_after_always_confirm(spawn_cli, tmp_path):
    """Case 3c: a tool auto-confirmed via "a" stays interruptible."""
    child = spawn_cli([FIRST_TOOL, SLOW_TOOL, "unused"])
    child.expect(r"Execute shell\?")
    child.send("a\r")
    child.expect("FIRST_DONE")
    _wait_for_tool_start(tmp_path / "workspace")
    _ctrl_c(child)
    child.expect("Interrupted", timeout=INTERRUPT_TIMEOUT)
    _assert_tool_was_stopped(tmp_path / "workspace")
    _assert_back_at_prompt_then_exit(child)


def test_ctrl_c_during_user_input_keeps_session(spawn_cli):
    """Cases 4/5: Ctrl-C at an idle prompt warns and does not exit."""
    child = spawn_cli(["unused"], prompt="")
    child.expect("User")
    _ctrl_c(child)
    child.expect("Press Ctrl-D to exit", timeout=INTERRUPT_TIMEOUT)
    _assert_back_at_prompt_then_exit(child)


def test_ctrl_c_holds_queued_prompts_and_keeps_session(spawn_cli):
    """Case 5: Ctrl-C with a chained prompt queued stops the chain, not the session.

    The queued prompt is delivered into the conversation (#6370) but must not
    start generating on its own after the interrupt; the user is back at the
    prompt instead.
    """
    child = spawn_cli(
        [STREAM_FOREVER, "QUEUED_PROMPT_ANSWERED", "unused"],
        "--stream",
        "go",
        "-",
        "queued",
        prompt="",
    )
    child.expect("STREAM_START")
    _ctrl_c(child)
    child.expect("Interrupted during response generation", timeout=INTERRUPT_TIMEOUT)
    out = _assert_back_at_prompt_then_exit(child)
    assert "QUEUED_PROMPT_ANSWERED" not in out, "queued prompt ran after Ctrl-C"
    assert "STREAM_START" not in out, "generation restarted after Ctrl-C"


def _resume(spawn_cli, replies: list[str], *extra_args: str):
    """Reopen the conversation in a new process, stopping at the idle prompt.

    The stub picks its reply by counting assistant messages in the saved log. An
    interrupted streamed reply is not saved, so it does not count.
    """
    child = spawn_cli(replies, "--resume", *extra_args, prompt="")
    # The replayed history also prints "User", which is what _submit() waits for.
    # prompt_toolkit turns on bracketed paste only once it reads input, so wait
    # for that first; keys typed earlier reach the tty in cooked mode, where
    # Enter arrives as a newline and does not submit.
    child.expect_exact("\x1b[?2004h")
    return child


# Appends instead of touching, so a replayed command shows up as a second line.
RECEIPT_FILE = "receipt.txt"
RECEIPT_TOOL = _shell(f"echo approved >> {RECEIPT_FILE} && printf 'RECEIPT_%s\\n' DONE")


def test_resume_after_interrupted_stream_keeps_effects_once(spawn_cli, tmp_path):
    """Approve an effect, interrupt the next reply, exit, resume in a new process.

    The approved command must not run again and the follow-up must be answered
    (gptme/gptme#6555).
    """
    receipt = tmp_path / "workspace" / RECEIPT_FILE

    child = spawn_cli([RECEIPT_TOOL, STREAM_FOREVER], "--stream")
    child.expect(r"Execute shell\?")
    child.send("y\r")
    child.expect("RECEIPT_DONE")
    child.expect("STREAM_START")
    _ctrl_c(child)
    child.expect("Interrupted during response generation", timeout=INTERRUPT_TIMEOUT)
    _assert_back_at_prompt_then_exit(child)
    assert receipt.read_text() == "approved\n"

    child = _resume(spawn_cli, [RECEIPT_TOOL, "FOLLOW_UP_ANSWERED"], "--stream")
    _submit(child, "carry on")
    child.expect("FOLLOW_UP_ANSWERED")
    _assert_back_at_prompt_then_exit(child)
    assert receipt.read_text() == "approved\n", "resume replayed an approved command"


def test_resume_after_interrupted_tool_does_not_rerun_it(spawn_cli, tmp_path):
    """A command stopped with Ctrl-C stays stopped after a resume.

    ``--no-confirm`` on both runs: nothing but the saved log stands between the
    resumed session and running the command again (gptme/gptme#6555).
    """
    replies = [SLOW_TOOL, "FOLLOW_UP_ANSWERED"]
    workspace = tmp_path / "workspace"

    child = spawn_cli(replies, "--no-confirm")
    _wait_for_tool_start(workspace)
    _ctrl_c(child)
    child.expect("Interrupted", timeout=INTERRUPT_TIMEOUT)
    _assert_back_at_prompt_then_exit(child)
    (workspace / STARTED_FILE).unlink()

    child = _resume(spawn_cli, replies, "--no-confirm")
    _submit(child, "carry on")
    child.expect("FOLLOW_UP_ANSWERED")
    _assert_back_at_prompt_then_exit(child)
    assert not (workspace / STARTED_FILE).exists(), "resume re-ran the stopped tool"
    assert not (workspace / FINISHED_FILE).exists()


def test_quitting_names_the_background_jobs_it_stops(spawn_cli):
    """Quitting stops an app that the user was told runs in the background."""
    start_app = (
        '@shell(call_1): {"command": "sleep 300 && echo app", "background": true}'
    )
    child = spawn_cli(
        [start_app, "The app is running."],
        "--no-confirm",
        "--tool-format",
        "tool",
        prompt="",
    )
    _submit(child, "start the app")
    child.expect("The app is running")
    child.expect("User")
    output = re.sub(
        r"\x1b\[[0-9;?]*[a-zA-Z]", "", _assert_back_at_prompt_then_exit(child)
    )
    assert output.count("#1: sleep 300 && echo app") == 1
    assert "start it in another terminal" in output


def test_quitting_without_background_jobs_says_nothing_about_them(spawn_cli):
    child = spawn_cli(["Hi there."], prompt="")
    _submit(child, "hello")
    child.expect("Hi there")
    child.expect("User")
    assert "background" not in _assert_back_at_prompt_then_exit(child)
