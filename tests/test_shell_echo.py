"""Long command output must not flood the user's terminal."""

import io
import re
import threading
import time
from pathlib import Path

import pytest

from gptme.tools.shell import ShellSession, execute_shell_impl
from gptme.tools.shell_background import complete_adopted_job
from gptme.tools.shell_echo import (
    MAX_ECHO_CHARS,
    MAX_ECHO_LINE_CHARS,
    TerminalEcho,
)


class Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _tty(monkeypatch: pytest.MonkeyPatch) -> Tty:
    # Not a fixture: pytest replaces sys.stdout again between setup and the test.
    stream = Tty()
    monkeypatch.setattr("sys.stdout", stream)
    return stream


def test_short_output_is_echoed_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    tty = _tty(monkeypatch)
    echo = TerminalEcho()
    text = "building\r 50%\r100%\r\nok\n" * 20 + "no newline"
    for i in range(0, len(text), 7):
        echo.write(text[i : i + 7], tty)
    echo.finish()
    assert tty.getvalue() == text


def test_long_output_stops_at_a_line_end_and_shows_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tty = _tty(monkeypatch)
    echo = TerminalEcho()
    text = "".join(f"line {i}\n" for i in range(100_000))
    for i in range(0, len(text), 65536):
        echo.write(text[i : i + 65536], tty)
    echo.finish()

    shown = tty.getvalue()
    head, _, end = shown.partition("\033[0m[gptme] Long output")
    assert text.startswith(head) and head.endswith("\n")
    assert MAX_ECHO_CHARS - 20 < len(head) <= MAX_ECHO_CHARS
    assert "line 99990\n" in end and "line 99999\n" in end
    assert "line 99989\n" not in end
    assert f"({len(text):,} characters in total)" in end
    assert shown.count("[gptme]") == 2


def test_one_very_long_line_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    tty = _tty(monkeypatch)
    echo = TerminalEcho()
    echo.write("x" * 5_000_000 + "\n", tty)
    echo.finish()
    assert len(tty.getvalue()) < MAX_ECHO_LINE_CHARS + 100


@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_a_line_that_just_fits_is_not_marked(end: str) -> None:
    text = "x" * MAX_ECHO_LINE_CHARS + end
    for chunks in ([text], [text[:-1], text[-1]]):
        tty = Tty()
        echo = TerminalEcho()
        for chunk in chunks:
            echo.write(chunk, tty)
        assert tty.getvalue() == text


def test_output_continues_after_a_long_line(monkeypatch: pytest.MonkeyPatch) -> None:
    tty = _tty(monkeypatch)
    echo = TerminalEcho()
    for chunk in ("a\n" + "x" * 8000, "x" * 8000, "x\ndone\n"):
        echo.write(chunk, tty)
    echo.finish()
    shown = tty.getvalue()
    assert shown.count("x") == MAX_ECHO_LINE_CHARS
    assert shown.count("rest of this long line not shown") == 1
    assert shown.endswith("\ndone\n")


def test_a_huge_line_does_not_hide_the_lines_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tty = _tty(monkeypatch)
    echo = TerminalEcho()
    text = "x" * 1_000_000 + "\n" + "".join(f"line {i}\n" for i in range(50))
    for i in range(0, len(text), 65536):
        echo.write(text[i : i + 65536], tty)
    echo.finish()
    shown = tty.getvalue()
    assert all(f"line {i}\n" in shown for i in range(50))
    assert "[gptme]" not in shown


def test_each_stream_has_its_own_lines_and_notices() -> None:
    out, err, piped = Tty(), Tty(), io.StringIO()
    echo = TerminalEcho()
    echo.write("x" * 20_000, out)
    echo.write("error\n", err)
    assert err.getvalue() == "error\n"

    echo = TerminalEcho()
    echo.write("result\n", piped)
    echo.write("warning\n" * 100_000, err)
    echo.finish()
    assert piped.getvalue() == "result\n"
    assert err.getvalue().count("[gptme]") == 2


def test_a_long_stdout_does_not_hide_a_short_stderr() -> None:
    out, err = Tty(), Tty()
    echo = TerminalEcho()
    echo.write("result\n" * 100_000, out)
    error = "".join(f"error {i}\n" for i in range(40))
    echo.write(error, err)
    echo.finish()
    assert err.getvalue() == error
    assert out.getvalue().count("[gptme]") == 2


@pytest.mark.parametrize("size", [1_000, 10_000_000])
def test_the_end_of_a_long_last_line_is_shown(size: int) -> None:
    """Whether the output comes in chunks or in one piece."""
    tty = Tty()
    echo = TerminalEcho()
    text = "line\n" * 100_000 + "x" * 20_000 + " THE END\n"
    for i in range(0, len(text), size):
        echo.write(text[i : i + size], tty)
    echo.finish()
    assert "x THE END\n\033[0m[gptme] End of long output" in tty.getvalue()


def test_an_unfinished_capture_is_not_called_full(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    held = []
    monkeypatch.setattr(
        "gptme.tools.shell.complete_adopted_job",
        lambda *args, **kwargs: held.append((args, kwargs)),
    )
    messages = list(execute_shell_impl("seq 1 20000", tmp_path))
    for args, kwargs in held:
        complete_adopted_job(*args, **kwargs)
    summary = messages[0].terminal_display_content
    assert isinstance(summary, str)
    assert "Partial output: `" in summary and "Full output" not in summary


def test_the_summary_names_the_saved_stderr(tmp_path: Path) -> None:
    messages = list(execute_shell_impl("seq 1 20000 >&2", tmp_path))
    summary = messages[0].terminal_display_content
    assert isinstance(summary, str)
    assert "Full output:" not in summary  # nothing was written to stdout
    saved = re.search(r"Full output \(stderr\): `(.+)`", summary)
    assert saved and Path(saved[1]).read_text(encoding="utf-8").split()[-1] == "20000"


def test_redirected_output_is_copied_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = io.StringIO()
    monkeypatch.setattr("sys.stdout", stream)
    echo = TerminalEcho()
    echo.write("x" * 1_000_000, stream)
    echo.finish()
    assert stream.getvalue() == "x" * 1_000_000


@pytest.mark.parametrize("foreground_timeout", ["0", "60"])
def test_shell_tool_limits_the_terminal_not_the_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, foreground_timeout: str
) -> None:
    """Both ways of running a command: echoed live, and printed when it is done."""
    tty = _tty(monkeypatch)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", foreground_timeout)
    messages = list(execute_shell_impl("seq 1 200000", tmp_path))
    shown = tty.getvalue()
    assert len(shown) < MAX_ECHO_CHARS + 3000
    assert "\n200000\n" in shown
    assert "200000" in messages[0].content
    summary = messages[0].terminal_display_content
    assert isinstance(summary, str)
    saved = re.search(r"Full output: `(.+)`", summary)
    assert saved and Path(saved[1]).read_text(encoding="utf-8").split()[-1] == "200000"


def test_run_returns_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    _tty(monkeypatch)
    shell = ShellSession()
    try:
        code, stdout, _ = shell.run("seq 1 200000")
    finally:
        shell.close()
    assert code == 0
    assert stdout.split() == [str(i) for i in range(1, 200001)]


def _run_in_thread(cmd: str, logdir: Path) -> tuple[threading.Thread, list]:
    messages: list = []
    thread = threading.Thread(
        target=lambda: messages.extend(execute_shell_impl(cmd, logdir)), daemon=True
    )
    thread.start()
    return thread, messages


def _wait_for(tty: Tty, text: str, thread: threading.Thread, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if text in tty.getvalue():
            return thread.is_alive()
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("foreground_timeout", ["0", "60"])
def test_lines_appear_while_the_command_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, foreground_timeout: str
) -> None:
    tty = _tty(monkeypatch)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", foreground_timeout)
    thread, messages = _run_in_thread("echo first; sleep 4; echo second", tmp_path)
    try:
        assert _wait_for(tty, "first\n", thread, 3), tty.getvalue()
        assert "second" not in tty.getvalue()
    finally:
        thread.join(15)
    assert tty.getvalue().count("first") == 1
    assert tty.getvalue().count("second") == 1
    assert "second" in messages[0].content


def test_a_promoted_command_stops_writing_into_the_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tty = _tty(monkeypatch)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "1")
    thread, messages = _run_in_thread("echo before; sleep 3; echo after", tmp_path)
    thread.join(15)
    assert "Promoted to background" in messages[0].content
    assert "before" in tty.getvalue()
    time.sleep(4)
    assert "after" not in tty.getvalue()
