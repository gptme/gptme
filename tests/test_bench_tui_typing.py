"""The typing benchmark must see a freeze, and must notice wrong text."""

import importlib.util
import json
import os
import re
import select
import subprocess
import sys
import threading
from pathlib import Path

import pytest

if sys.platform == "win32":
    pytest.skip("needs a pseudo-terminal", allow_module_level=True)
pytest.importorskip("textual")

_BENCH_PATH = Path(__file__).parent.parent / "scripts" / "bench_tui_typing.py"
_SPEC = importlib.util.spec_from_file_location("bench_tui_typing", _BENCH_PATH)
assert _SPEC and _SPEC.loader
bench = importlib.util.module_from_spec(_SPEC)
sys.modules["bench_tui_typing"] = bench
_SPEC.loader.exec_module(bench)


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_a_freeze_is_measured_and_fails_the_limit(tmp_path, monkeypatch):
    output, summary = tmp_path / "out.json", tmp_path / "summary.md"
    argv = ["bench", "--scenario", "idle", "--messages", "4", "--typed", "20"]
    argv += ["--stall", "1.5", "--max-delay-ms", "1000"]
    argv += ["--output", str(output), "--markdown", str(summary)]
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tokenizer"))

    def no_parent_tokenizer(*args, **kwargs):
        pytest.fail(
            "the benchmark must not modify the pytest process's tokenizer state"
        )

    monkeypatch.setattr(bench, "get_tokenizer", no_parent_tokenizer)
    # Run the real CLI: even a failed tokenizer download must not leave the
    # pytest process's shared tokenizer in its ten-minute retry cooldown.
    result = subprocess.run(
        [sys.executable, str(_BENCH_PATH), *argv[1:]],
        check=False,
        capture_output=True,
        text=True,
        timeout=110,
    )
    assert result.returncode == 1, result.stdout + result.stderr

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["scenarios"]["idle"]["delay_ms_max"] >= 1400
    scenario = report["scenarios"]["idle"]
    assert scenario["pending_no_progress_ms_max"] >= 1400
    assert scenario["loop_gap_ms_max"] >= 1200
    inputs = [e for e in scenario["timeline"] if e["event"] == "input"]
    visible = [e for e in scenario["timeline"] if e["event"] == "visible"]
    assert (
        {e["index"] for e in inputs} == {e["index"] for e in visible} == set(range(20))
    )
    assert all(set(e) == {"event", "at", "sent_at", "index"} for e in inputs)
    assert "both tries" in report["failures"][0]
    assert report["failures"][0] in summary.read_text(encoding="utf-8")


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_one_character_typing_run_reports_without_a_heartbeat_in_its_window(tmp_path):
    output = tmp_path / "short.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_BENCH_PATH),
            "--scenario",
            "idle",
            "--messages",
            "4",
            "--typed",
            "1",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    scenario = json.loads(output.read_text(encoding="utf-8"))["scenarios"]["idle"]
    assert "measurement_error" not in scenario
    assert scenario["delay_ms_max"] >= 0
    assert len([e for e in scenario["timeline"] if e["event"] == "visible"]) == 1
    assert scenario["timeline_scope"] == "measurement"


@pytest.mark.parametrize(
    "text", ["", "[]", '{"scenarios": [1]}', '{"scenarios": {"a": 1}}']
)
def test_an_unusable_earlier_report_is_no_comparison(tmp_path, text):
    path = tmp_path / "earlier.json"
    path.write_text(text, encoding="utf-8")
    assert bench.load_earlier(path) is None


class _FakeTUI:
    """Shows each typed character, cut in the middle, after a lot of other output."""

    def __init__(self) -> None:
        self.master, self._typed = os.pipe()[::-1]
        self.output = b""
        self.scanned: list[int] = []
        self._chunks: list[bytes] = []

    def read_until(self, deadline: float) -> bool:
        self.scanned.append(len(self.output))
        if not self._chunks:
            if not select.select([self._typed], [], [], 0)[0]:
                return False
            char = os.read(self._typed, 16)
            self._chunks = [b"x" * 1000 + char[:1], char[1:]]
        self.output += self._chunks.pop(0)
        return True


def test_only_new_output_is_searched(monkeypatch):
    monkeypatch.setattr(bench, "PACE", 0.001)
    tui = _FakeTUI()
    chars = "".join(chr(bench.FIRST_CHAR + i) for i in range(20))
    assert len(bench.measure_typing(tui, chars)) == 20
    assert max(tui.scanned) == 0


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_scroll_reports_a_freeze_with_a_loop_gap_and_flushed_frames(tmp_path):
    """The external wheel continues while the child cannot process any input."""
    output = tmp_path / "scroll.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_BENCH_PATH),
            "--scenario",
            "scroll-idle",
            "--messages",
            "200",
            "--chars",
            "400",
            "--typed",
            "50",
            "--stall",
            "1.5",
            "--max-delay-ms",
            "1000",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=110,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert "scrolling stood still for up to" in report["failures"][0]
    scroll = report["scenarios"]["scroll-idle"]
    assert scroll["pending_no_progress_ms_max"] >= 1400
    assert scroll["loop_gap_ms_max"] >= 1200
    assert scroll["viewport_moves"] > 0
    inputs = [e for e in scroll["timeline"] if e["event"] == "scroll_input"]
    assert len(inputs) == 50
    # No key or message text: only numeric metadata and known event names.
    assert all(
        set(e)
        <= {
            "event",
            "at",
            "gap_ms",
            "scroll_y",
            "max_scroll_y",
            "count",
            "frame",
            "scroll_inputs",
        }
        for e in scroll["timeline"]
    )
    frames = [e for e in scroll["timeline"] if e["event"] == "visible_frame"]
    assert all(0 < e["scroll_y"] < e["max_scroll_y"] for e in frames)
    assert frames[-1]["scroll_inputs"] == 50
    assert scroll["pending_at_end"] is False


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_scroll_reports_a_heartbeat_gap_still_pending_at_the_deadline(tmp_path):
    output, summary = tmp_path / "scroll.json", tmp_path / "summary.md"
    result = subprocess.run(
        [
            sys.executable,
            str(_BENCH_PATH),
            "--scenario",
            "scroll-idle",
            "--typed",
            "50",
            "--stall",
            "600",
            "--output",
            str(output),
            "--markdown",
            str(summary),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    scroll = json.loads(output.read_text(encoding="utf-8"))["scenarios"]["scroll-idle"]
    assert "measurement_error" not in scroll
    assert scroll["pending_at_end"] is True
    assert scroll["pending_no_progress_ms_max"] >= 3000
    assert scroll["loop_gap_ms_max"] >= 3000
    pending = [e for e in scroll["timeline"] if e["event"] == "loop_pending"]
    assert len(pending) == 1
    assert pending[0]["gap_ms"] >= 3000
    assert "heartbeat remained overdue" in summary.read_text(encoding="utf-8")


@pytest.mark.parametrize("frame_count", [0, 10])
def test_scroll_accepts_coalesced_frames_and_keeps_missing_frames_pending(
    monkeypatch, frame_count
):
    clock = [0.0]
    monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])
    written: list[bytes] = []

    def write(fd: int, data: bytes) -> int:
        written.append(data)
        return len(data)

    monkeypatch.setattr(bench.os, "write", write)
    tui = bench.TerminalTUI.__new__(bench.TerminalTUI)
    tui.master, tui.output, tui._marker_tail = 42, b"", b""
    tui.frames = [
        {
            "event": "visible_frame",
            "at": -1,
            "frame": 0,
            "scroll_y": 100,
            "max_scroll_y": 500,
            "scroll_inputs": 0,
        }
    ]
    pending = [
        (
            (i * 5 - 1) * bench.PACE + 0.02,
            (
                f"\x1b]777;gptme-bench;{i};"
                f"{100 - 15 * (1, 2, 1, 0)[(i - 1) % 4]};500;{i * 5}\x07"
            ).encode(),
        )
        for i in range(1, frame_count + 1)
    ]

    def read_until(deadline: float) -> bool:
        clock[0] = deadline
        while pending and pending[0][0] <= deadline:
            _, marker = pending.pop(0)
            tui._collect_frames(marker)
        return True

    monkeypatch.setattr(tui, "read_until", read_until)
    result = bench.measure_scroll(tui, 50)
    assert written == [
        f"\x1b[<{64 if (i // 10) % 2 == 0 else 65};40;12M".encode() for i in range(50)
    ]
    assert result["viewport_moves"] == frame_count
    assert result["pending_at_end"] is (frame_count == 0)
    if frame_count == 0:
        assert result["pending_no_progress_ms_max"] >= 6900
    else:
        assert result["pending_no_progress_ms_max"] < 500


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_slow_statusline_has_worker_and_callback_timings(tmp_path):
    output = tmp_path / "statusline.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_BENCH_PATH),
            "--scenario",
            "statusline-slow",
            "--messages",
            "4",
            "--typed",
            "120",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=110,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    scenario = json.loads(output.read_text(encoding="utf-8"))["scenarios"][
        "statusline-slow"
    ]
    events = scenario["timeline"]
    by_event: dict[str, list[float]] = {}
    for event in events:
        by_event.setdefault(event["event"], []).append(event["at"])
    started = by_event["statusline_command:start"][0]
    ended = next(t for t in by_event["statusline_command:end"] if t > started)
    assert ended - started >= 0.9
    assert by_event["_update_status:start"]
    assert by_event["_request_statusline:start"]
    assert by_event["_show_statusline:end"]
    assert any(started < t < ended for t in by_event["visible"])
    assert any(started < t < ended for t in by_event["redraw"])


def test_frame_markers_survive_split_reads_without_counting_twice(monkeypatch):
    tui = bench.TerminalTUI.__new__(bench.TerminalTUI)
    tui.frames, tui._marker_tail = [], b""
    monkeypatch.setattr(bench.time, "monotonic", lambda: 5.0)
    marker = b"\x1b]777;gptme-bench;7;100.5;500;3\x07"
    for byte in marker:
        tui._collect_frames(bytes([byte]))
    tui._collect_frames(b"unrelated output")
    assert tui.frames == [
        {
            "event": "visible_frame",
            "at": 5.0,
            "frame": 7,
            "scroll_y": 100.5,
            "max_scroll_y": 500.0,
            "scroll_inputs": 3,
        }
    ]


@pytest.mark.parametrize("withhold_tail", [False, True])
def test_scroll_waits_for_pty_receipt_even_when_child_redraws_are_healthy(
    tmp_path, monkeypatch, withhold_tail
):
    """A blocked writer must not look healthy just because layout keeps running."""
    clock = [0.0]
    monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bench.os, "write", lambda fd, data: len(data))
    tui = bench.TerminalTUI.__new__(bench.TerminalTUI)
    tui.master, tui.output, tui._marker_tail = 42, b"", b""
    tui.frames = [
        {
            "event": "visible_frame",
            "at": -1,
            "frame": 0,
            "scroll_y": 100,
            "max_scroll_y": 500,
            "scroll_inputs": 0,
        }
    ]
    tui.trace = tmp_path / "timings.jsonl"
    # Child redraws continue on schedule, but their delivery is delayed.
    tui.trace.write_text(
        "\n".join(
            json.dumps(
                {
                    "event": "redraw",
                    "at": i / 10,
                    "scroll_y": 101 + i,
                    "max_scroll_y": 500,
                }
            )
            for i in range(50)
        ),
        encoding="utf-8",
    )
    pending = [
        (
            max(i / 10 + 0.02, 2.0) if 5 <= i <= 19 else i / 10 + 0.02,
            f"\x1b]777;gptme-bench;{i + 1};{101 + i};500;{i + 1}\x07".encode(),
        )
        for i in range(50)
    ]

    if withhold_tail:
        pending = pending[:30]

    def read_until(deadline):
        clock[0] = deadline
        while pending and pending[0][0] <= deadline:
            _, marker = pending.pop(0)
            tui._collect_frames(marker)
        return True

    monkeypatch.setattr(tui, "read_until", read_until)
    result = bench.measure_scroll(tui, 50)
    assert result["pending_at_end"] is withhold_tail
    if withhold_tail:
        assert 3990 <= result["pending_no_progress_ms_max"] <= 4020
        assert result["viewport_moves"] == 30
    else:
        assert 1490 <= result["pending_no_progress_ms_max"] <= 1520
        assert result["viewport_moves"] == 50


@pytest.mark.parametrize("rendered_inputs", [1, 3])
def test_scroll_keeps_unrendered_inputs_pending_after_a_batched_move(
    monkeypatch, rendered_inputs
):
    """One visible frame may contain one wheel input or the whole batch."""
    clock = [0.0]
    monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])
    written: list[bytes] = []

    def write(fd: int, data: bytes) -> int:
        written.append(data)
        return len(data)

    monkeypatch.setattr(bench.os, "write", write)
    tui = bench.TerminalTUI.__new__(bench.TerminalTUI)
    tui.master, tui.output, tui._marker_tail = 42, b"", b""
    tui.frames = [
        {
            "event": "visible_frame",
            "at": -1,
            "frame": 0,
            "scroll_y": 100,
            "max_scroll_y": 500,
            "scroll_inputs": 0,
        }
    ]

    def read_until(deadline):
        clock[0] = deadline
        if len(tui.frames) == 1 and deadline >= 0.25:
            # Inputs at 0, .1, .2; frame at .25, then no output until 2.3.
            tui.frames.append(
                {
                    "event": "visible_frame",
                    "at": 0.25,
                    "frame": 1,
                    "scroll_y": 100 - 3 * rendered_inputs,
                    "max_scroll_y": 500,
                    "scroll_inputs": rendered_inputs,
                }
            )
        return True

    monkeypatch.setattr(tui, "read_until", read_until)
    result = bench.measure_scroll(tui, 3)
    assert written == [b"\x1b[<64;40;12M"] * 3
    assert result["viewport_moves"] == 1
    assert result["pending_at_end"] is (rendered_inputs < 3)
    expected = 2050 if rendered_inputs < 3 else 250
    assert result["pending_no_progress_ms_max"] == pytest.approx(expected, abs=20)


@pytest.mark.parametrize(
    ("scenario", "first", "second", "failure"),
    [
        ("idle", {"delay_ms_max": 3000}, {"delay_ms_max": 20}, None),
        ("idle", {"delay_ms_max": 3000}, {"delay_ms_max": 2500}, "typing took"),
        (
            "scroll-idle",
            {"pending_no_progress_ms_max": 3000},
            {"pending_no_progress_ms_max": 20},
            None,
        ),
        (
            "scroll-idle",
            {"pending_no_progress_ms_max": 3000},
            {"pending_no_progress_ms_max": 2500},
            "scrolling stood still",
        ),
        (
            "scroll-busy",
            {"measurement_error": "no answer"},
            {"pending_no_progress_ms_max": 20},
            None,
        ),
        (
            "scroll-busy",
            {"measurement_error": "no answer"},
            {"measurement_error": "no answer"},
            "could not be measured (no answer)",
        ),
    ],
)
def test_only_a_repeated_freeze_fails_and_the_first_trace_is_kept(
    tmp_path, monkeypatch, scenario, first, second, failure
):
    output = tmp_path / "report.json"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tokenizer"))
    attempts = iter(
        [
            first | {"timeline": [{"event": "loop", "gap_ms": 2990}]},
            second | {"timeline": [{"event": "loop", "gap_ms": 10}]},
        ]
    )
    monkeypatch.setattr(bench, "run", lambda *args: next(attempts))
    monkeypatch.setattr(bench, "get_tokenizer", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--scenario",
            scenario,
            "--max-delay-ms",
            "2000",
            "--output",
            str(output),
        ],
    )
    assert bench.main() == bool(failure)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [failure in f for f in report["failures"]] == ([True] if failure else [])
    result = report["scenarios"][scenario]
    assert result["first_try"]["timeline"][0]["gap_ms"] == 2990
    assert result["timeline"][0]["gap_ms"] == 10


@pytest.mark.parametrize("heartbeat", [False, True])
def test_heartbeat_liveness_is_separate_from_measurement_samples(
    monkeypatch, heartbeat
):
    import argparse

    clock = [10.0]
    monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])

    class ShortTUI:
        def __init__(self, root, *args, **kwargs):
            self.master, self.frames = 42, []
            self.trace = root / "timings.jsonl"
            self.trace.write_text(
                json.dumps(
                    {
                        "event": "loop" if heartbeat else "redraw",
                        "gap_ms": 9999,
                        "at": 9.99,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

        def wait_until_quiet(self, *args):
            pass

        def wait_for_message(self, role, text, timeout):
            return text

        def close(self):
            return 0, 0

    monkeypatch.setattr(bench, "TerminalTUI", ShortTUI)
    monkeypatch.setattr(bench, "seed_history", lambda *args, **kwargs: None)

    def measure(*args):
        clock[0] = 10.01
        return [0.001]

    monkeypatch.setattr(bench, "measure_typing", measure)
    monkeypatch.setattr(bench.os, "write", lambda fd, data: len(data))
    args = argparse.Namespace(typed=1, messages=4, chars=400, stall=0)
    if not heartbeat:
        with pytest.raises(AssertionError, match="timing hook did not run"):
            bench.run(bench.SCENARIOS["idle"], args)
        return
    result = bench.run(bench.SCENARIOS["idle"], args)
    assert result["delay_ms_max"] == 1
    assert result["loop_gap_ms_max"] is None
    assert result["timeline_scope"] == "measurement"
    assert result["timeline"] == []
    assert "measurement_error" not in result


@pytest.mark.parametrize("scenario", ["idle", "scroll-idle"])
@pytest.mark.parametrize(
    ("at", "gap_ms", "expected"),
    [(10.01, 960, 10), (10.01, 5, 5), (10.0, 960, 0), (9.0, 960, 20)],
)
def test_heartbeat_gap_excludes_time_before_measurement(
    tmp_path, monkeypatch, scenario, at, gap_ms, expected
):
    import argparse

    clock = [9.9]
    monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])
    trace = tmp_path / "timings.jsonl"
    records = [
        {"event": "loop", "at": 9.0, "gap_ms": 9999},
        {"event": "loop", "at": at, "gap_ms": gap_ms},
        {"event": "loop", "at": 10.03, "gap_ms": 9999},
    ]
    trace.write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")

    class ShortTUI:
        def __init__(self, *args, **kwargs):
            self.master, self.frames, self.trace = 42, [], trace

        def wait_until_quiet(self, *args):
            clock[0] = 10.0

        def wait_for_message(self, role, text, timeout):
            return text

        def close(self):
            return 0, 0

    def measure(*args):
        clock[0] = 10.02
        return {} if scenario == "scroll-idle" else [0.001]

    monkeypatch.setattr(bench, "TerminalTUI", ShortTUI)
    monkeypatch.setattr(bench, "seed_history", lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, "measure_typing", measure)
    monkeypatch.setattr(bench, "measure_scroll", measure)
    monkeypatch.setattr(bench.os, "write", lambda fd, data: len(data))
    args = argparse.Namespace(typed=1, messages=4, chars=400, stall=0)
    result = bench.run(bench.SCENARIOS[scenario], args)
    assert result["loop_gap_ms_max"] == expected
    assert result["timeline_scope"] == "measurement"
    assert len(result["timeline"]) == 1
    assert result["timeline"][0]["gap_ms"] == pytest.approx(expected)
    # The source trace remains raw; only the measurement view is bounded.
    assert bench.trace_events(ShortTUI()) == records


@pytest.mark.parametrize("error_type", [AssertionError, OSError, KeyError, None])
def test_invalid_scroll_workload_reports_the_error_and_keeps_its_trace(
    monkeypatch, error_type
):
    import argparse

    class UncentredTUI:
        def __init__(self, root, *args, **kwargs):
            self.trace = root / "timings.jsonl"
            self.frames = []

        def wait_until_quiet(self, *args):
            self.trace.write_text(
                json.dumps(
                    {
                        "event": "loop" if error_type else "redraw",
                        "gap_ms": 10,
                        "at": bench.time.monotonic(),
                    }
                )
                + "\n",
                encoding="utf-8",
            )

        def close(self):
            return 0, 0

    monkeypatch.setattr(bench, "TerminalTUI", UncentredTUI)
    monkeypatch.setattr(bench, "seed_history", lambda *args, **kwargs: None)

    def failed_measurement(*args):
        if error_type:
            raise error_type("unavailable scroll workload")
        return {
            "pending_no_progress_ms_max": 10,
            "viewport_moves": 50,
            "pending_at_end": True,
            "scroll_events": 50,
        }

    monkeypatch.setattr(bench, "measure_scroll", failed_measurement)
    args = argparse.Namespace(typed=50, messages=200, chars=400, stall=0)
    result = bench.run(bench.SCENARIOS["scroll-idle"], args)
    assert "measurement_error" in result
    assert result["loop_gap_ms_max"] is None
    assert result["redraws"] is None
    assert result["timeline_scope"] == "process"
    assert result["timeline"][0]["gap_ms"] == 10
    assert "pending_no_progress_ms_max" not in result
    assert "viewport_moves" not in result
    assert "pending_at_end" not in result
    assert "scroll_events" not in result
    if error_type:
        assert result["measurement_error"].startswith(error_type.__name__)
    else:
        assert "timing hook did not run" in result["measurement_error"]
    report = {
        "platform": "test",
        "typed": 50,
        "messages": 200,
        "scenarios": {"scroll-idle": result},
        "failures": [],
    }
    summary = bench.markdown(report, None)
    assert "measurement unavailable" in summary
    assert "| scroll-idle | unavailable |" in summary
    assert "lower bound" not in summary


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_a_slow_answer_is_not_reported_as_lost_text(tmp_path, monkeypatch):
    """The typed text is saved only after the answer, however long that takes."""
    import argparse

    reply = bench.Stub.reply

    def slow_reply(self):
        chunks, pause = reply(self)
        return chunks, 0.08 if pause else 0  # 125 chunks, about 10 seconds

    monkeypatch.setattr(bench.Stub, "reply", slow_reply)
    monkeypatch.setattr(bench, "SAVE_TIMEOUT", 3)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tokenizer"))
    args = argparse.Namespace(typed=50, messages=4, chars=400, stall=0)
    result = bench.run(bench.SCENARIOS["busy"], args)
    assert result["workload"] == "typing"


def test_realistic_history_and_stub_replies_are_separately_attributable(tmp_path):
    """Realistic scenarios separate plain prose (GC) from Markdown streaming."""
    assert bench.SCENARIOS["busy-realistic"].realistic is True
    assert bench.SCENARIOS["busy-realistic"].markdown_reply is False
    assert bench.SCENARIOS["busy-realistic-markdown"].realistic is True
    assert bench.SCENARIOS["busy-realistic-markdown"].markdown_reply is True

    logdir = tmp_path / "logs"
    bench.seed_history(logdir, 9, 4000, realistic=True)
    lines = (logdir / "conversation.jsonl").read_text(encoding="utf-8").splitlines()
    messages = [json.loads(line) for line in lines]
    assert len(messages) == 9
    assert [m["role"] for m in messages[:3]] == ["user", "assistant", "system"]
    assert "```shell" in messages[1]["content"]
    assert "```stdout" in messages[2]["content"]

    plain_stub = bench.Stub(15.0, realistic=True, markdown_reply=False)
    md_stub = bench.Stub(15.0, realistic=True, markdown_reply=True)
    try:
        plain_tool, _ = plain_stub.reply()
        plain_chunks, plain_pause = plain_stub.reply()
        md_tool, _ = md_stub.reply()
        md_chunks, md_pause = md_stub.reply()
    finally:
        plain_stub.shutdown()
        plain_stub.server_close()
        md_stub.shutdown()
        md_stub.server_close()

    assert bench.TOOL_TICK in plain_tool[0]
    assert bench.TOOL_TICK in md_tool[0]
    plain_text = "".join(plain_chunks)
    md_text = "".join(md_chunks)
    assert plain_text.startswith("word1 \n\n")
    assert md_text.startswith("word1 \n\n")
    assert len(plain_text) >= 15_000
    assert len(md_text) >= 15_000
    assert "## " not in plain_text
    assert "## " in md_text
    assert plain_pause == bench.STREAM_PACE
    assert md_pause == bench.STREAM_PACE


def _tool_phase_seconds(command: str) -> float:
    """How long the first tool command runs, from the shell text the TUI is given."""
    seconds = re.search(r"\$SECONDS -lt (\d+)", command)
    if seconds:
        return float(seconds.group(1))
    counted = re.search(r"while \[ \$i -lt (\d+) \]", command)
    if counted:
        return int(counted.group(1)) * bench.STREAM_PACE
    raise AssertionError(f"no tool-phase bound in {command}")


def _run_without_a_terminal(
    monkeypatch,
    scenario_name,
    *,
    typed,
    messages,
    on_first_reply,
    request_streams=True,
):
    """``run()`` with the real stub and history, and no pseudo-terminal.

    ``chars`` stays at the CLI default. Realistic seeding does not use it.
    """
    import argparse

    written: dict[str, int] = {}
    seed = bench.seed_history

    def spy(logdir, count, chars, *, tools=False, realistic=False):
        seed(logdir, count, chars, tools=tools, realistic=realistic)
        text = (logdir / "conversation.jsonl").read_text(encoding="utf-8")
        written["n"] = len(text.splitlines())

    expected = "".join(chr(bench.FIRST_CHAR + i) for i in range(typed))

    class QuietTUI:
        def __init__(self, root, statusline, stub, *, scroll=False):
            self.stub = stub
            self.master, self.frames = 0, []
            self.trace = root / "timings.jsonl"
            self.trace.write_text(
                json.dumps(
                    {"event": "loop", "gap_ms": 10, "at": bench.time.monotonic()}
                )
                + "\n",
                encoding="utf-8",
            )

        def wait_until_quiet(self, *args):
            pass

        def wait_for_message(self, role, text, timeout):
            # run() checks the saved user message against every typed character.
            return expected if role == "user" else text

        def close(self):
            return 0, 0

    def measure(tui, chars, stall, metrics):
        # run() constructs Stub(args.typed * PACE). The TUI asks for the answer
        # stream after the tool exits. A fast one-character render may return
        # before that request exists; request_streams=False is that render.
        if request_streams:
            chunks, pause = tui.stub.reply()
            on_first_reply(chunks, pause, len(chars) * bench.PACE)
            tui.stub.reply()
        return [0.001] * len(chars)

    monkeypatch.setattr(bench, "seed_history", spy)
    monkeypatch.setattr(bench, "TerminalTUI", QuietTUI)
    monkeypatch.setattr(bench, "measure_typing", measure)
    monkeypatch.setattr(bench.os, "write", lambda fd, data: len(data))
    args = argparse.Namespace(typed=typed, messages=messages, chars=4000, stall=0)
    result = bench.run(bench.SCENARIOS[scenario_name], args)
    return result, written["n"]


@pytest.mark.parametrize("scenario_name", ["busy-realistic", "busy-realistic-markdown"])
@pytest.mark.parametrize(("messages", "expected"), [(1, 3), (4, 3), (6, 6)])
def test_short_realistic_run_reports_the_seeded_history_and_ends_its_tool(
    monkeypatch, scenario_name, messages, expected
):
    """``--typed 10`` is a 1s window; ``--messages 1`` and ``4`` are not multiples of 3.

    ``run`` passes ``args.typed * PACE`` to the stub and then requires
    ``streams == 2``. A fixed 2s tool loop is still running, so the scenario
    crashes. Those same runs write full 3-message rounds and report the flag.
    """

    def on_first_reply(chunks, pause, window):
        assert pause == 0
        assert bench.TOOL_TICK in chunks[0]
        # A zero bound never echoes the tick, so the later system-message wait fails.
        duration = _tool_phase_seconds(chunks[0])
        assert 0 < duration < window, chunks[0]

    result, written = _run_without_a_terminal(
        monkeypatch,
        scenario_name,
        typed=10,
        messages=messages,
        on_first_reply=on_first_reply,
    )
    assert result["messages"] == written == expected


def test_default_realistic_workload_stays_capped_with_a_two_second_tool(monkeypatch):
    """CLI defaults (``--typed 150``, ``--messages 2400``) keep the measured workload."""

    def on_first_reply(chunks, pause, window):
        assert pause == 0
        assert "$SECONDS -lt 2" in chunks[0]
        assert _tool_phase_seconds(chunks[0]) < window

    for scenario_name in ("busy-realistic", "busy-realistic-markdown"):
        result, written = _run_without_a_terminal(
            monkeypatch,
            scenario_name,
            typed=150,
            messages=2400,
            on_first_reply=on_first_reply,
        )
        assert result["messages"] == written == 1500


@pytest.mark.parametrize(
    "scenario_name", ["busy", "busy-realistic", "busy-realistic-markdown"]
)
def test_one_character_sample_shown_before_any_reply_is_not_a_mixed_load(
    monkeypatch, scenario_name
):
    """``--typed 1`` is sent before the first completion can return.

    ``run`` writes the submit and starts ``measure_typing`` immediately. A
    fast render returns with ``streams`` still 0. That is not typing across
    the tool load and the answer, so it must not abort the scenario.
    """
    result, written = _run_without_a_terminal(
        monkeypatch,
        scenario_name,
        typed=1,
        messages=3,
        on_first_reply=lambda *args: None,
        request_streams=False,
    )
    assert result["messages"] == written == 3


def test_ten_characters_without_the_answer_stream_still_fail(monkeypatch):
    """``--typed 10`` still requires the answer stream. A 2s tool loop is that bug."""
    with pytest.raises(AssertionError, match="another load"):
        _run_without_a_terminal(
            monkeypatch,
            "busy-realistic",
            typed=10,
            messages=3,
            on_first_reply=lambda *args: None,
            request_streams=False,
        )


def test_plain_busy_still_reports_a_non_multiple_message_count(monkeypatch):
    """Only the realistic history is stored in rounds of three."""
    result, written = _run_without_a_terminal(
        monkeypatch,
        "busy",
        typed=10,
        messages=4,
        on_first_reply=lambda *args: None,
    )
    assert result["messages"] == written == 4


def test_waits_for_a_first_frame_before_calling_the_tui_ready():
    """A long history loads silently between terminal setup and the first frame."""
    reader, writer = os.pipe()
    tui = bench.TerminalTUI.__new__(bench.TerminalTUI)
    tui.master, tui.output, tui.frames, tui._marker_tail = reader, b"", [], b""
    os.write(writer, b"\x1b[?1049h")  # setup codes, then silence
    frame = b"screen\x1b]777;gptme-bench;1;0;0;0\x07"
    timer = threading.Timer(0.5, os.write, (writer, frame))
    timer.start()
    try:
        tui.wait_until_quiet(0.05, 10)
        assert [f["frame"] for f in tui.frames] == [1]
    finally:
        timer.join()
        os.close(reader)
        os.close(writer)
