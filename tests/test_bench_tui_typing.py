"""The typing benchmark must see a freeze, and must notice wrong text."""

import importlib.util
import json
import os
import select
import subprocess
import sys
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
    assert "in both tries" in report["failures"][0]
    assert report["failures"][0] in summary.read_text(encoding="utf-8")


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
