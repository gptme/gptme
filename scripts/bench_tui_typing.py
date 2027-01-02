#!/usr/bin/env python3
"""Measure how long typed characters take to appear in a real ``gptme-tui``.

Starts the TUI in a pseudo-terminal on a long synthetic conversation and types from
outside its event loop, so a blocked loop can't delay the typing too. Every typed
character is one that appears nowhere else on the screen: the first time it is
seen in the output is when the user sees it. At the end the prompt is submitted, and
the saved message must be exactly what was typed. (gptme/gptme#7857)

Scenarios, each a fresh process with temporary state and no credentials:

    idle                no statusline command
    statusline-fast     a statusline command that answers at once
    statusline-slow     one that takes a second
    statusline-timeout  one that never answers
    busy                typing during tool output, then during a streamed answer
                        from a local stub
    scroll-*            externally paced wheel events in expanded tool-heavy
                        history, idle/streaming with statusline off/on

The delay includes the terminal round trip. ``--max-delay-ms`` fails a scenario only
when a second try is over the limit too, or a scroll can't be measured twice. ``--stall`` stops the TUI process while
typing goes on, to check that the benchmark sees a freeze.

    python scripts/bench_tui_typing.py --output tui-typing.json
"""

from __future__ import annotations

import argparse
import codecs
import fcntl
import json
import os
import platform
import pty
import random
import re
import select
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn

from gptme.logmanager import Log
from gptme.message import Message
from gptme.util.loopback_server import LoopbackHTTPServer
from gptme.util.tokens import get_tokenizer

# Letters that the TUI and the synthetic history never show.
FIRST_CHAR = 0x4E00
PACE = 0.1
STREAM_PACE = 0.02
LOAD_PROMPT = "start the load"
SAVE_TIMEOUT = 30.0
# The streamed answer takes far longer to show on a slow runner than to send.
ANSWER_TIMEOUT = 120.0
FRAME_MARKER = re.compile(rb"\x1b\]777;gptme-bench;(\d+);([0-9.]+);([0-9.]+);(\d+)\x07")
TOOL_TICK = "tool-tick"


@dataclass(frozen=True)
class Scenario:
    statusline: str | None = None
    busy: bool = False
    scroll: bool = False
    realistic: bool = False
    markdown_reply: bool = False


SCENARIOS = {
    "idle": Scenario(),
    "statusline-fast": Scenario("cat >/dev/null; echo ok"),
    "statusline-slow": Scenario("cat >/dev/null; sleep 1; echo ok"),
    "statusline-timeout": Scenario("sleep 600"),
    "busy": Scenario("cat >/dev/null; echo ok", busy=True),
    "busy-realistic": Scenario("cat >/dev/null; echo ok", busy=True, realistic=True),
    "busy-realistic-markdown": Scenario(
        "cat >/dev/null; echo ok", busy=True, realistic=True, markdown_reply=True
    ),
    "scroll-idle": Scenario(scroll=True),
    "scroll-statusline": Scenario("cat >/dev/null; echo ok", scroll=True),
    "scroll-busy": Scenario(busy=True, scroll=True),
    "scroll-busy-statusline": Scenario(
        "cat >/dev/null; echo ok", busy=True, scroll=True
    ),
}


def _realistic_generators(seed: int = 1):
    rng = random.Random(seed)
    words = [
        "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(2, 10)))
        for _ in range(4000)
    ]

    def prose(n: int) -> str:
        return " ".join(rng.choices(words, k=max(1, n // 7)))

    def code(n: int) -> str:
        out: list[str] = []
        while sum(len(x) for x in out) < n:
            out.append(
                f"def {rng.choice(words)}({rng.choice(words)}, {rng.choice(words)}=None):\n"
                f'    """{prose(60)}"""\n'
                f"    for {rng.choice(words)} in range({rng.randint(1, 99)}):\n"
                f"        if {rng.choice(words)} == '{rng.choice(words)}':\n"
                f"            return [{rng.choice(words)} for _ in {rng.choice(words)}]\n"
            )
        return "\n".join(out)

    def md(n: int) -> str:
        out: list[str] = []
        while sum(len(x) for x in out) < n:
            out.append(
                f"## {prose(30)}\n\n{prose(300)}\n\n"
                f"- **{rng.choice(words)}**: {prose(80)}\n"
                f"- `{rng.choice(words)}` {prose(80)}\n\n"
                f"| a | b |\n|---|---|\n"
                f"| {rng.choice(words)} | {rng.choice(words)} |\n"
            )
        return "\n".join(out)

    return words, prose, code, md


def _realistic_tool_loop(seconds: float) -> str:
    """A tool phase that finishes while a multi-character sample is still typed.

    The second stream starts only after this command exits, and ``run``
    requires that stream before such a sample ends. ``$SECONDS`` cannot name
    a phase shorter than one second, so a short ``--typed`` (10 is a 1s
    window) counts sleeps instead. A full run stays at 2s. ``--typed 1`` is
    not this function's problem: that character is sent before the first
    reply can return, and ``run`` does not call it a mixed load.
    """
    budget = seconds / 3
    if budget >= 1:
        bound = min(2, round(budget))
        return (
            f"SECONDS=0; while [ $SECONDS -lt {bound} ]; "
            f"do echo {TOOL_TICK}; sleep {STREAM_PACE}; done"
        )
    ticks = max(1, round(budget / STREAM_PACE))
    # The increment stays a plain string: an f-string would eat the braces.
    advance = "i=$((i + 1))"
    return (
        f"i=0; while [ $i -lt {ticks} ]; "
        f"do echo {TOOL_TICK}; sleep {STREAM_PACE}; {advance}; done"
    )


def seed_history(
    logdir: Path,
    messages: int,
    chars: int,
    *,
    tools: bool = False,
    realistic: bool = False,
) -> None:
    if realistic:
        words, prose, code, md = _realistic_generators(1)
        log: list[Message] = []
        for i in range(max(1, messages // 3)):
            log += [
                Message("user", prose(200)),
                Message("assistant", md(1500) + "\n```shell\n" + code(600) + "\n```"),
                Message(
                    "system",
                    "Ran command: `x`\n```stdout\n"
                    + (
                        json.dumps({w: prose(50) for w in words[:300]})
                        if i % 10 == 0
                        else code(5000)
                    )
                    + "\n```",
                ),
            ]
        logdir.mkdir(parents=True)
        Log(log).write_jsonl(logdir / "conversation.jsonl")
        return
    rng = random.Random(0)
    words = [
        "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(2, 10)))
        for _ in range(4000)
    ]
    # Text is about chars long, and no two messages are alike.
    log = [
        Message(
            "user" if i % 2 == 0 else "assistant",
            " ".join(rng.choices(words, k=chars // 7)),
        )
        for i in range(messages)
    ]
    if tools:
        # Under 1,000 messages, with long expanded tool results to scroll within.
        for i in range(2, len(log), 3):
            log[i] = Message("system", f"Output from shell: row {i}\n" + log[i].content)
    logdir.mkdir(parents=True)
    Log(log).write_jsonl(logdir / "conversation.jsonl")


class Stub(ThreadingMixIn, LoopbackHTTPServer):
    """OpenAI-compatible: a shell call, then a long streamed answer, then short ones."""

    daemon_threads = True

    def __init__(
        self,
        seconds: float,
        *,
        realistic: bool = False,
        markdown_reply: bool = False,
    ):
        super().__init__(("127.0.0.1", 0), StubHandler)
        self.seconds = seconds
        self.realistic = realistic
        self.markdown_reply = markdown_reply
        self.streams = 0
        self.lock = threading.Lock()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def reply(self) -> tuple[list[str], float]:
        """The next answer's chunks, and the pause between them."""
        with self.lock:
            self.streams += 1
            number = self.streams
        if self.realistic:
            if number == 1:
                loop = _realistic_tool_loop(self.seconds)
                return [f"```shell\n{loop}\n```"], 0
            if number == 2:
                _, prose, _, md = _realistic_generators(1)
                body = md(20_000) if self.markdown_reply else prose(20_000)
                body = "word1 \n\n" + body
                chunks = max(1, int(self.seconds * 0.8 / STREAM_PACE))
                step = max(1, len(body) // chunks)
                return [
                    body[i : i + step] for i in range(0, len(body), step)
                ], STREAM_PACE
            return ["done"], 0
        if number == 1:
            loop = (
                f"SECONDS=0; while [ $SECONDS -lt {round(self.seconds / 3)} ]; "
                f"do echo {TOOL_TICK}; sleep {STREAM_PACE}; done"
            )
            return [f"```shell\n{loop}\n```"], 0
        if number == 2:
            words = int(self.seconds / 2 / STREAM_PACE)
            return [f"word{i} " for i in range(words)], STREAM_PACE
        return ["done"], 0


class StubHandler(BaseHTTPRequestHandler):
    server: Stub

    def log_message(self, format, *args) -> None:
        pass

    def do_GET(self) -> None:
        self._json({"object": "list", "data": [{"id": "bench", "object": "model"}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not body.get("stream"):
            message = {"role": "assistant", "content": "ok"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            self._json({"id": "bench", "object": "chat.completion"} | _choices(choice))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        chunks, pause = self.server.reply()
        try:
            for text in chunks:
                self._event({"delta": {"content": text}, "finish_reason": None})
                time.sleep(pause)
            self._event({"delta": {}, "finish_reason": "stop"})
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass  # the TUI was closed

    def _event(self, choice: dict) -> None:
        chunk = {"id": "bench", "object": "chat.completion.chunk"}
        data = json.dumps(chunk | _choices({"index": 0} | choice))
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def _json(self, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _choices(choice: dict) -> dict:
    return {"created": 0, "model": "bench", "choices": [choice]}


class TerminalTUI:
    def __init__(
        self,
        root: Path,
        statusline: str | None,
        stub: Stub | None,
        *,
        scroll: bool = False,
    ):
        home = root / "home"
        config = home / ".config" / "gptme"
        config.mkdir(parents=True)
        if statusline:
            (config / "config.toml").write_text(
                f"[tui]\nstatusline = {json.dumps(statusline)}\n",
                encoding="utf-8",
            )
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_DATA_HOME": str(home / ".local" / "share"),
            "GPTME_LOGS_HOME": str(root / "logs"),
            "TIKTOKEN_CACHE_DIR": os.environ["TIKTOKEN_CACHE_DIR"],
            "TERM": "xterm-256color",
            "LANG": "C.UTF-8",
        }
        model = "mock/echo"
        if stub:
            model = "local/bench"
            env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{stub.server_port}/v1"
        self.log = root / "logs" / "bench" / "conversation.jsonl"
        self.trace = root / "timings.jsonl"
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("bench_tui_diagnostics.py")),
                "--trace",
                str(self.trace),
            ]
            + (["--scroll"] if scroll else [])
            + ["-m", model, "--no-confirm"]
            + ["-t", "shell", "--tool-format", "markdown"]
            + ["-w", str(root), "--name", "bench"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            cwd=root,
            start_new_session=True,
        )
        os.close(slave)
        self.output = b""
        self.frames: list[dict] = []
        self._marker_tail = b""
        self._resume_timer: threading.Timer | None = None

    def read_until(self, deadline: float) -> bool:
        """Collect output that is ready before the deadline; False when it passed."""
        ready, _, _ = select.select(
            [self.master], [], [], max(0.0, deadline - time.monotonic())
        )
        if ready:
            chunk = os.read(self.master, 1 << 16)
            self.output += chunk
            self._collect_frames(chunk)

        return bool(ready)

    def _collect_frames(self, chunk: bytes) -> None:
        data = self._marker_tail + chunk
        now = time.monotonic()
        end = 0
        for marker in FRAME_MARKER.finditer(data):
            self.frames.append(
                {
                    "event": "visible_frame",
                    "at": now,
                    "frame": int(marker[1]),
                    "scroll_y": float(marker[2]),
                    "max_scroll_y": float(marker[3]),
                    "scroll_inputs": int(marker[4]),
                }
            )
            end = marker.end()
        # Bounded carry for a marker split across PTY reads. Never scan an
        # already consumed marker twice, even if the last chunk was tiny.
        self._marker_tail = data[max(end, len(data) - 128) :]

    def wait_until_quiet(self, seconds: float, timeout: float) -> None:
        """Wait for a first frame, then for a pause in the output.

        Terminal setup codes come long before that frame. Loading a long history
        between the two is silent, so a pause alone does not mean it is ready.
        """
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if not self.frames:
                self.read_until(end)
            elif not self.read_until(time.monotonic() + seconds):
                return
        raise TimeoutError("the TUI never settled")

    def wait_for_message(self, role: str, text: str, timeout: float) -> str:
        """The first saved message with this role that contains the text."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.read_until(time.monotonic() + 0.2)
            # The end only: the synthetic history before it is megabytes long.
            with self.log.open("rb") as f:
                f.seek(max(0, self.log.stat().st_size - 200_000))
                lines = f.read().decode("utf-8", errors="ignore").splitlines()
            for line in lines:
                try:
                    message = json.loads(line)
                except ValueError:  # cut off, or being written
                    continue
                if message.get("role") == role and text in message["content"]:
                    return message["content"]
        raise AssertionError(f"no saved {role} message contains {text[:20]!r}")

    def stall_for(self, seconds: float) -> None:
        """Suspend the child, retaining ownership of its scheduled resume."""
        self.process.send_signal(signal.SIGSTOP)
        self._resume_timer = threading.Timer(
            seconds, self.process.send_signal, [signal.SIGCONT]
        )
        self._resume_timer.start()

    def close(self) -> tuple[float, float]:
        """Stop the TUI; its CPU seconds and peak memory in MB."""
        if self._resume_timer is not None:
            self._resume_timer.cancel()
            self._resume_timer.join()
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _, status, usage = os.wait4(self.process.pid, 0)
        self.process.returncode = os.waitstatus_to_exitcode(status)
        os.close(self.master)
        # KiB on Linux, bytes on macOS
        unit = 1024 * 1024 if sys.platform == "darwin" else 1024
        return usage.ru_utime + usage.ru_stime, usage.ru_maxrss / unit


def measure_typing(
    tui: TerminalTUI, chars: str, stall: float = 0, metrics: dict | None = None
) -> list[float]:
    """Type at a steady pace; seconds until each character was shown."""
    start = time.monotonic()
    sent: dict[str, float] = {}
    timeline: list[dict] = []
    shown: dict[str, float] = {}
    tui.output = b""
    # Look at new output only: searching all of it again and again would take
    # ever longer, and that time would count as the TUI's delay.
    decoder = codecs.getincrementaldecoder("utf-8")("ignore")
    pending_since: float | None = None
    longest_pending = 0.0
    give_up = start + len(chars) * PACE + 30
    while len(shown) < len(chars) and time.monotonic() < give_up:
        if len(sent) < len(chars):
            due = start + len(sent) * PACE
            if time.monotonic() >= due:
                char = chars[len(sent)]
                # When it was due: a late send must not hide waiting time.
                if pending_since is None:
                    pending_since = due
                sent[char] = due
                timeline.append(
                    {
                        "event": "input",
                        "at": due,
                        "sent_at": time.monotonic(),
                        "index": len(sent) - 1,
                    }
                )
                os.write(tui.master, char.encode())
                if stall and len(sent) == len(chars) // 2:
                    tui.stall_for(stall)
                continue
        else:
            due = give_up
        if tui.read_until(due):
            now = time.monotonic()
            text = decoder.decode(tui.output)
            tui.output = b""
            before = len(shown)
            for char in sent.keys() - shown.keys():
                if char in text:
                    shown[char] = now
                    timeline.append(
                        {"event": "visible", "at": now, "index": chars.index(char)}
                    )
            if pending_since is not None:
                longest_pending = max(longest_pending, now - pending_since)
                if len(shown) != before:
                    pending_since = now if sent.keys() - shown.keys() else None
    if metrics is not None:
        metrics["input_timeline"] = timeline
        metrics["pending_no_progress_ms_max"] = round(longest_pending * 1000, 1)
    if missing := [c for c in chars if c not in shown]:
        raise AssertionError(f"{len(missing)} of {len(chars)} characters never showed")
    return [shown[c] - sent[c] for c in chars]


def trace_events(tui: TerminalTUI) -> list[dict]:
    """The child is killed before final collection, but live tails may be partial."""
    if not tui.trace.exists():
        return []
    events = []
    for line in tui.trace.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def measure_scroll(tui: TerminalTUI, count: int, stall: float = 0) -> dict:
    """External wheel events; progress is a displayed frame applying those inputs.

    Alternating ten-event runs keep the viewport away from either boundary.
    Timing ends at a frame marker received through the PTY, not key dispatch or FPS.
    """
    frames = tui.frames
    assert frames and 40 < frames[-1]["scroll_y"] < frames[-1]["max_scroll_y"] - 40, (
        f"scroll viewport did not settle away from its boundaries: {frames[-3:]}"
    )
    baseline = frames[-1]["scroll_y"]
    start = time.monotonic()
    sent: list[float] = []
    # The driver drains PTY output as it sends. It never waits for the UI loop
    # to acknowledge an event before sending the next one.
    while time.monotonic() < start + count * PACE + 2:
        now = time.monotonic()
        if len(sent) < count and now >= start + len(sent) * PACE:
            sent.append(start + len(sent) * PACE)
            button = 64 if ((len(sent) - 1) // 10) % 2 == 0 else 65
            os.write(tui.master, f"\x1b[<{button};40;12M".encode())
            if stall and len(sent) == count // 2:
                tui.stall_for(stall)
            continue
        tui.read_until(
            min(
                start + len(sent) * PACE if len(sent) < count else now + 0.01,
                now + 0.01,
            )
        )
        tui.output = b""
    frames = [e for e in tui.frames if e["at"] >= start]
    moves = []
    for frame in frames:
        if frame["scroll_y"] != baseline:
            assert 0 < frame["scroll_y"] < frame["max_scroll_y"], (
                "scroll hit a boundary"
            )
            moves.append(frame["at"])
            baseline = frame["scroll_y"]
    pending: float | None = None
    longest = 0.0
    sent_count = visible_count = 0
    # The frame watermark acknowledges all wheel inputs rendered in that frame,
    # not just one per movement (Textual may coalesce them). A partial ack resets
    # the no-progress clock, but cannot clear later inputs still awaiting output.
    observations = [(t, False, i + 1) for i, t in enumerate(sent)] + [
        (frame["at"], True, frame["scroll_inputs"]) for frame in frames
    ]
    for at, is_frame, count_at in sorted(observations):
        if is_frame:
            if count_at > visible_count:
                visible_count = count_at
                if pending is not None:
                    longest = max(longest, at - pending)
                    pending = at if sent_count > visible_count else None
        else:
            sent_count = count_at
            if pending is None:
                pending = at
    if pending is not None:
        longest = max(longest, time.monotonic() - pending)
    return {
        "pending_no_progress_ms_max": round(longest * 1000, 1),
        "scroll_events": count,
        "viewport_moves": len(moves),
        "pending_at_end": pending is not None,
        "input_timeline": [
            {"event": "scroll_input", "at": t, "count": i + 1}
            for i, t in enumerate(sent)
        ],
    }


def run(scenario: Scenario, args: argparse.Namespace) -> dict:
    typed = "".join(chr(FIRST_CHAR + i) for i in range(args.typed))
    stub = (
        Stub(
            args.typed * PACE,
            realistic=scenario.realistic,
            markdown_reply=scenario.markdown_reply,
        )
        if scenario.busy
        else None
    )
    metrics: dict = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        if scenario.scroll:
            messages = min(args.messages, 600)
        elif scenario.realistic:
            # Full user/assistant/system rounds, at least one. Report this
            # count: --messages 4 otherwise seeds 3 and the JSON says 4.
            messages = 3 * max(1, min(args.messages, 1500) // 3)
        else:
            messages = args.messages
        seed_history(
            root / "logs" / "bench",
            messages,
            args.chars,
            tools=scenario.scroll,
            realistic=scenario.realistic,
        )
        tui = TerminalTUI(root, scenario.statusline, stub, scroll=scenario.scroll)
        started = time.monotonic()
        finished = started
        try:
            tui.wait_until_quiet(2, 60)
            if stub:
                os.write(tui.master, LOAD_PROMPT.encode())
                tui.wait_until_quiet(0.5, 10)
                os.write(tui.master, b"\r")
            started = time.monotonic()
            if scenario.scroll:
                metrics.update(measure_scroll(tui, args.typed, args.stall))
            else:
                delays = sorted(
                    1000 * d for d in measure_typing(tui, typed, args.stall, metrics)
                )
                metrics.update(
                    {
                        "delay_ms_median": round(statistics.median(delays), 1),
                        "delay_ms_p95": round(delays[int(0.95 * (len(delays) - 1))], 1),
                        "delay_ms_max": round(delays[-1], 1),
                        "over_250_ms": sum(d > 250 for d in delays),
                    }
                )
            finished = time.monotonic()
            # A one-character sample is sent as measurement starts, before the
            # first completion can return. Showing it is the sample ending,
            # not typing across the tool load and the answer.
            if (
                stub is not None
                and stub.streams != 2
                and (args.typed - 1) * PACE >= STREAM_PACE
            ):
                raise AssertionError("input occurred during another load")
            if not scenario.scroll:
                os.write(tui.master, b"\r")
            if stub:
                # First: the TUI saves the typed text only after this answer, and
                # a slow answer must not look like lost text.
                tui.wait_for_message("assistant", "word1 ", ANSWER_TIMEOUT)
                tui.wait_for_message("system", TOOL_TICK, SAVE_TIMEOUT)
            if not scenario.scroll:
                saved = tui.wait_for_message("user", typed[:5], SAVE_TIMEOUT)
                assert saved == typed, "the submitted text is not what was typed"
        except Exception as error:
            if not scenario.scroll:
                raise
            # Keep the trace of an unusable run; main() decides whether it fails.
            metrics["measurement_error"] = f"{type(error).__name__}: {error}"
            finished = time.monotonic()
        finally:
            cpu, rss = tui.close()
            if stub:
                stub.shutdown()
                stub.server_close()
        unavailable = "measurement_error" in metrics
        process_events = trace_events(tui)
        events = [
            e for e in process_events if unavailable or started <= e["at"] <= finished
        ]
        if not unavailable:
            # gap_ms ends at the heartbeat timestamp but may start in setup.
            # Bound both the summary and timeline to the measured part; keep
            # unavailable process traces untouched for diagnosing setup errors.
            events = [
                e | {"gap_ms": min(e["gap_ms"], (e["at"] - started) * 1000)}
                if e["event"] == "loop"
                else e
                for e in events
            ]
            last_loop = max(
                (
                    e["at"]
                    for e in process_events
                    if e["event"] == "loop" and e["at"] <= finished
                ),
                default=None,
            )
            # A suspended child may never emit the next heartbeat. Include
            # the overdue part at the observation deadline as a lower bound,
            # excluding the normal 50 ms interval and time before measurement.
            if last_loop is not None and finished - last_loop > 0.05:
                events.append(
                    {
                        "event": "loop_pending",
                        "at": finished,
                        "gap_ms": min(finished - last_loop - 0.05, finished - started)
                        * 1000,
                    }
                )
        loops = [e["gap_ms"] for e in events if e["event"] in {"loop", "loop_pending"}]
        # A short typing sample can finish between two 50 ms callbacks. Check
        # hook liveness over the process trace, but never report startup gaps as
        # measurement samples. An empty in-window aggregate stays null.
        if not any(e["event"] == "loop" for e in process_events):
            if not scenario.scroll:
                raise AssertionError("the event-loop timing hook did not run")
            metrics.setdefault(
                "measurement_error", "the event-loop timing hook did not run"
            )
            unavailable = True
            events = process_events
        if unavailable:
            for key in (
                "delay_ms_median",
                "delay_ms_p95",
                "delay_ms_max",
                "over_250_ms",
                "pending_no_progress_ms_max",
                "viewport_moves",
                "pending_at_end",
                "scroll_events",
            ):
                metrics.pop(key, None)
        metrics.update(
            {
                # Full startup traces remain useful when setup fails, but are
                # not measurements of scrolling. Leave their summary null.
                "loop_gap_ms_max": round(max(loops), 1)
                if loops and not unavailable
                else None,
                "redraws": sum(e["event"] == "redraw" for e in events)
                if not unavailable
                else None,
                "timeline_scope": "process" if unavailable else "measurement",
                "timeline": sorted(
                    events
                    + [
                        e
                        for e in tui.frames
                        if unavailable or started <= e["at"] <= finished
                    ]
                    + metrics.pop("input_timeline", []),
                    key=lambda e: e["at"],
                ),
            }
        )
    return metrics | {
        "cpu_s": round(cpu, 2),
        "peak_rss_mb": round(rss, 1),
        "messages": messages,
        "workload": "scroll" if scenario.scroll else "typing",
    }


COLUMNS = {
    "delay_ms_median": "median ms",
    "delay_ms_p95": "p95 ms",
    "delay_ms_max": "max ms",
    "over_250_ms": "over 250 ms",
    "pending_no_progress_ms_max": "pending/no progress ms",
    "loop_gap_ms_max": "loop gap ms",
    "viewport_moves": "viewport moves",
    "cpu_s": "CPU s",
    "peak_rss_mb": "peak MB",
}


def table(scenarios: dict[str, dict]) -> list[str]:
    lines = [
        "| scenario | " + " | ".join(COLUMNS.values()) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for name, result in scenarios.items():
        cells = [
            str(result[key]) if result.get(key) is not None else "–" for key in COLUMNS
        ]
        if result.get("measurement_error"):
            cells = ["unavailable"] + ["–"] * (len(COLUMNS) - 1)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def markdown(report: dict, earlier: dict | None) -> str:
    lines = [
        f"### Typing in gptme-tui ({report['platform']})",
        "",
        f"{report['typed']} paced inputs per scenario; typing uses "
        f"{report['messages']} messages, realistic busy scenarios use up to "
        "1500 messages with Markdown, code, and tool output plus 20k plain or "
        "Markdown streamed answers, and scrolling uses up to 600 messages "
        "with expanded tool results. Scroll progress is received viewport frames, "
        "not average FPS.",
        "",
        *table(report["scenarios"]),
    ]
    for name, result in report["scenarios"].items():
        if result.get("measurement_error"):
            lines += [
                "",
                f"**{name}: measurement unavailable:** {result['measurement_error']}",
            ]
        if result.get("pending_at_end"):
            lines += [
                "",
                f"{name}: pending input remained at the observation deadline; "
                "the no-progress duration is a lower bound.",
            ]
        if not result.get("measurement_error") and any(
            e["event"] == "loop_pending" for e in result.get("timeline", [])
        ):
            lines += [
                "",
                f"{name}: a heartbeat remained overdue at the observation deadline; "
                "the loop-gap maximum includes this unfinished interval's lower bound.",
            ]
    if earlier:
        lines += ["", f"Last master run ({str(earlier.get('commit'))[:10]}):", ""]
        lines += table(earlier["scenarios"])
    lines += ["", *(f"- **{failure}**" for failure in report["failures"])]
    return "\n".join(lines) + "\n"


def over_limit(result: dict, limit: float) -> str | None:
    """What a user would have waited for, or None when it stayed within the limit."""
    if error := result.get("measurement_error"):
        # A TUI that freezes for good leaves no measurement at all.
        return f"could not be measured ({error})"
    if (delay := result.get("delay_ms_max")) is not None:
        what = "typing took up to {:.0f} ms to show"
    else:
        delay = result["pending_no_progress_ms_max"]
        what = "scrolling stood still for up to {:.0f} ms"
    return what.format(delay) if delay > limit else None


def load_earlier(path: Path) -> dict | None:
    """An earlier report to print beside this one; an unusable one is no failure."""
    try:
        earlier = json.loads(path.read_text(encoding="utf-8"))
        if all(isinstance(r, dict) for r in earlier["scenarios"].values()):
            return earlier
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"no comparison with {path}: {e}", file=sys.stderr)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--messages", type=int, default=2400)
    parser.add_argument("--chars", type=int, default=4000, help="per message")
    parser.add_argument("--typed", type=int, default=150, help="characters to type")
    parser.add_argument(
        "--scenario", action="append", choices=SCENARIOS, help="default: all"
    )
    parser.add_argument("--max-delay-ms", type=float)
    parser.add_argument(
        "--stall", type=float, default=0, help="stop the TUI for this many seconds"
    )
    parser.add_argument("--compare-to", type=Path, help="JSON of an earlier run")
    parser.add_argument("--output", type=Path, help="write JSON here")
    parser.add_argument("--markdown", type=Path, help="append the tables to this file")
    args = parser.parse_args()

    failures: list[str] = []
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as cache:
        # Load the tokenizer once, or every scenario's TUI would download it.
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", cache)
        get_tokenizer("gpt-4")
        for name in args.scenario or SCENARIOS:
            limit = args.max_delay_ms
            result = run(SCENARIOS[name], args)
            if limit and over_limit(result, limit):
                first = result
                result = run(SCENARIOS[name], args)
                result["first_try"] = first
                if problem := over_limit(result, limit):
                    failures.append(
                        f"{name}: {problem}; both tries failed the limit of "
                        f"{limit:.0f} ms"
                    )
            results[name] = result
            print(
                name,
                json.dumps(
                    {
                        k: v
                        for k, v in result.items()
                        if k not in {"timeline", "first_try"}
                    }
                ),
                file=sys.stderr,
                flush=True,
            )

    report = {
        "commit": os.environ.get("GITHUB_SHA"),
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "messages": args.messages,
        "chars_per_message": args.chars,
        "typed": args.typed,
        "scenarios": results,
        "failures": failures,
    }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    earlier = load_earlier(args.compare_to) if args.compare_to else None
    if args.markdown:
        with args.markdown.open("a", encoding="utf-8") as f:
            f.write(markdown(report, earlier))
    else:
        print(markdown(report, earlier))
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
