"""openai reads ``sys.modules["httpx2"]`` without waiting for an in-flight import.

If another thread is still importing httpx2, the SDK sees a partially
initialized module and fails with ``has no attribute 'Client'``. gptme settles
the import before handing control to the SDK.
"""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("httpx2")

ROOT = Path(__file__).resolve().parent.parent

RACE = """
import sys, threading
import openai._httpx2 as h
from gptme.llm.llm_openai import settle_httpx2_import
assert "httpx2" not in sys.modules
done = threading.Event()
def importer():
    import httpx2
    done.set()
threading.Thread(target=importer).start()
{settle}
while not done.is_set():
    h.is_httpx2_sync_client(object())
"""


def _run(settle: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", RACE.format(settle=settle)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


def test_unsettled_read_hits_partial_module() -> None:
    """Control: without settling, the SDK read races the import and fails."""
    proc = _run("pass")
    assert proc.returncode != 0
    assert "partially initialized module 'httpx2'" in proc.stderr


def test_settled_httpx2_import_is_complete() -> None:
    for _ in range(5):
        proc = _run("settle_httpx2_import()")
        assert proc.returncode == 0, proc.stderr[-800:]
