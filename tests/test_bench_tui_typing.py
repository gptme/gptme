"""The typing benchmark must see a freeze, and must notice wrong text."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

if sys.platform == "win32":
    pytest.skip("needs a pseudo-terminal", allow_module_level=True)
pytest.importorskip("textual")

_SPEC = importlib.util.spec_from_file_location(
    "bench_tui_typing",
    Path(__file__).parent.parent / "scripts" / "bench_tui_typing.py",
)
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
    monkeypatch.setattr(sys, "argv", argv)
    # main() sets it when it isn't set; later tests must not inherit that.
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tokenizer"))

    assert bench.main() == 1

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
