"""A log line must not start in the middle of a streamed reply line."""

import re
import subprocess
import sys

import pytest

SCRIPT = """
import logging, sys
import gptme.llm as llm
from gptme.init import init_logging
from gptme.message import Message

init_logging(sys.argv[2] == "verbose", stderr=sys.argv[1] == "stderr")
log = logging.getLogger("gptme.test")

def gen():
    yield "first half"
    log.warning("mid-reply")
    yield " second half\\n"
    log.warning("between lines")
    yield "last line"
    log.warning("at the end")
    return {"model": "mock/echo"}

llm._stream = lambda messages, model, *a, **kw: llm._StreamWithMetadata(gen(), model)
llm._reply_stream([Message("user", "hi")], "mock/echo", None)
"""


def _run(stderr, *args: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", SCRIPT, *args],
        stdout=subprocess.PIPE,
        stderr=stderr,
        text=True,
        check=True,
        timeout=60,
    ).stdout


@pytest.mark.parametrize("log_to", ["stderr", "stdout"])
@pytest.mark.parametrize("mode", ["compact", "verbose"])
def test_log_lines_start_on_their_own_line(log_to: str, mode: str):
    lines = _run(subprocess.STDOUT, log_to, mode).splitlines()

    for message in ("mid-reply", "between lines", "at the end"):
        line = next(line for line in lines if message in line)
        # before the level there is only the marker, or the time in verbose mode
        assert not re.search("[a-z]", line.partition("WARNING")[0]), line
    # a line that was already finished gets no blank line after it
    assert "between lines" in lines[lines.index(" second half") + 1]


def test_redirected_log_leaves_the_reply_alone():
    out = _run(subprocess.DEVNULL, "stderr", "compact")

    assert "first half second half\nlast line" in out


def test_no_line_break_without_a_streamed_reply(capsys):
    from gptme.util.terminal import end_reply_line, reply_line_done, reply_wrote

    reply_line_done()
    end_reply_line(sys.stdout)
    reply_wrote("done\n")
    end_reply_line(sys.stdout)

    assert capsys.readouterr().out == ""


@pytest.mark.skipif(sys.platform == "win32", reason="needs pty")
def test_log_on_another_terminal_leaves_the_reply_alone(monkeypatch):
    import os

    from gptme.util.terminal import end_reply_line, reply_line_done, reply_wrote

    fds = [*os.openpty(), *os.openpty()]
    try:
        with (
            os.fdopen(os.dup(fds[1]), "w") as out,
            os.fdopen(os.dup(fds[1]), "w") as same,
            os.fdopen(os.dup(fds[3]), "w") as other,
        ):
            monkeypatch.setattr(sys, "stdout", out)
            reply_wrote("half")
            end_reply_line(other)
            out.write("|")
            end_reply_line(same)
            assert os.read(fds[0], 100) == b"|\r\n"
    finally:
        reply_line_done()
        for fd in fds:
            os.close(fd)
