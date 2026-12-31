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

The delay includes the terminal round trip. ``--max-delay-ms`` fails a scenario only
when a second try is over the limit too. ``--stall`` stops the TUI process while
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gptme.logmanager import Log
from gptme.message import Message
from gptme.util.tokens import get_tokenizer

# Letters that the TUI and the synthetic history never show.
FIRST_CHAR = 0x4E00
PACE = 0.1
STREAM_PACE = 0.02
LOAD_PROMPT = "start the load"
TOOL_TICK = "tool-tick"


@dataclass(frozen=True)
class Scenario:
    statusline: str | None = None
    busy: bool = False


SCENARIOS = {
    "idle": Scenario(),
    "statusline-fast": Scenario("cat >/dev/null; echo ok"),
    "statusline-slow": Scenario("cat >/dev/null; sleep 1; echo ok"),
    "statusline-timeout": Scenario("sleep 600"),
    "busy": Scenario("cat >/dev/null; echo ok", busy=True),
}


def seed_history(logdir: Path, messages: int, chars: int) -> None:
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
    logdir.mkdir(parents=True)
    Log(log).write_jsonl(logdir / "conversation.jsonl")


class Stub(ThreadingHTTPServer):
    """OpenAI-compatible: a shell call, then a long streamed answer, then short ones."""

    daemon_threads = True

    def __init__(self, seconds: float):
        super().__init__(("127.0.0.1", 0), StubHandler)
        self.seconds = seconds
        self.streams = 0
        self.lock = threading.Lock()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def reply(self) -> tuple[list[str], float]:
        """The next answer's chunks, and the pause between them."""
        with self.lock:
            self.streams += 1
            number = self.streams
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
    def __init__(self, root: Path, statusline: str | None, stub: Stub | None):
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
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
        self.process = subprocess.Popen(
            [sys.executable, "-m", "gptme.tui.main", "-m", model, "--no-confirm"]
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

    def read_until(self, deadline: float) -> bool:
        """Collect output that is ready before the deadline; False when it passed."""
        ready, _, _ = select.select(
            [self.master], [], [], max(0.0, deadline - time.monotonic())
        )
        if ready:
            self.output += os.read(self.master, 1 << 16)
        return bool(ready)

    def wait_until_quiet(self, seconds: float, timeout: float) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.output and not self.read_until(time.monotonic() + seconds):
                return
            if not self.output:
                self.read_until(end)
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

    def close(self) -> tuple[float, float]:
        """Stop the TUI; its CPU seconds and peak memory in MB."""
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


def measure_typing(tui: TerminalTUI, chars: str, stall: float = 0) -> list[float]:
    """Type at a steady pace; seconds until each character was shown."""
    start = time.monotonic()
    sent: dict[str, float] = {}
    shown: dict[str, float] = {}
    tui.output = b""
    # Look at new output only: searching all of it again and again would take
    # ever longer, and that time would count as the TUI's delay.
    decoder = codecs.getincrementaldecoder("utf-8")("ignore")
    give_up = start + len(chars) * PACE + 30
    while len(shown) < len(chars) and time.monotonic() < give_up:
        if len(sent) < len(chars):
            due = start + len(sent) * PACE
            if time.monotonic() >= due:
                char = chars[len(sent)]
                # When it was due: a late send must not hide waiting time.
                sent[char] = due
                os.write(tui.master, char.encode())
                if stall and len(sent) == len(chars) // 2:
                    tui.process.send_signal(signal.SIGSTOP)
                    threading.Timer(
                        stall, tui.process.send_signal, [signal.SIGCONT]
                    ).start()
                continue
        else:
            due = give_up
        if tui.read_until(due):
            now = time.monotonic()
            text = decoder.decode(tui.output)
            tui.output = b""
            for char in sent.keys() - shown.keys():
                if char in text:
                    shown[char] = now
    if missing := [c for c in chars if c not in shown]:
        raise AssertionError(f"{len(missing)} of {len(chars)} characters never showed")
    return [shown[c] - sent[c] for c in chars]


def run(scenario: Scenario, args: argparse.Namespace) -> dict:
    typed = "".join(chr(FIRST_CHAR + i) for i in range(args.typed))
    stub = Stub(args.typed * PACE) if scenario.busy else None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        seed_history(root / "logs" / "bench", args.messages, args.chars)
        tui = TerminalTUI(root, scenario.statusline, stub)
        try:
            # A statusline repaints every 10 seconds, so 2 quiet seconds do come.
            tui.wait_until_quiet(2, 60)
            if stub:
                os.write(tui.master, LOAD_PROMPT.encode())
                tui.wait_until_quiet(0.5, 10)
                os.write(tui.master, b"\r")
            delays = sorted(1000 * d for d in measure_typing(tui, typed, args.stall))
            # So the typing did go on into the streamed answer.
            assert stub is None or stub.streams == 2, "typed during another load"
            os.write(tui.master, b"\r")
            saved = tui.wait_for_message("user", typed[:5], 30)
            assert saved == typed, "the submitted text is not what was typed"
            if stub:
                tui.wait_for_message("system", TOOL_TICK, 30)
                tui.wait_for_message("assistant", "word1 ", 30)
        finally:
            cpu, rss = tui.close()
            if stub:
                stub.shutdown()
                stub.server_close()
    return {
        "delay_ms_median": round(statistics.median(delays), 1),
        "delay_ms_p95": round(delays[int(0.95 * (len(delays) - 1))], 1),
        "delay_ms_max": round(delays[-1], 1),
        "over_250_ms": sum(d > 250 for d in delays),
        "cpu_s": round(cpu, 2),
        "peak_rss_mb": round(rss, 1),
    }


COLUMNS = {
    "delay_ms_median": "median ms",
    "delay_ms_p95": "p95 ms",
    "delay_ms_max": "max ms",
    "over_250_ms": "over 250 ms",
    "cpu_s": "CPU s",
    "peak_rss_mb": "peak MB",
}


def table(scenarios: dict[str, dict]) -> list[str]:
    lines = [
        "| scenario | " + " | ".join(COLUMNS.values()) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for name, result in scenarios.items():
        cells = [str(result.get(key, "–")) for key in COLUMNS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def markdown(report: dict, earlier: dict | None) -> str:
    lines = [
        f"### Typing in gptme-tui ({report['platform']})",
        "",
        f"Time until a typed character shows: {report['typed']} characters, "
        f"{report['messages']} messages in the conversation.",
        "",
        *table(report["scenarios"]),
    ]
    if earlier:
        lines += ["", f"Last master run ({str(earlier.get('commit'))[:10]}):", ""]
        lines += table(earlier["scenarios"])
    lines += ["", *(f"- **{failure}**" for failure in report["failures"])]
    return "\n".join(lines) + "\n"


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
            if limit and result["delay_ms_max"] > limit:
                first = result
                result = run(SCENARIOS[name], args)
                result["first_try_delay_ms_max"] = first["delay_ms_max"]
                if result["delay_ms_max"] > limit:
                    failures.append(
                        f"{name}: typing took up to {result['delay_ms_max']:.0f} ms to "
                        f"show in both tries, over the limit of {limit:.0f} ms"
                    )
            results[name] = result
            print(name, json.dumps(result), file=sys.stderr, flush=True)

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
