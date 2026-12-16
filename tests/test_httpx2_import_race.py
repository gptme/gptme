"""openai reads ``sys.modules["httpx2"]`` without waiting for an in-flight import.

If another thread is still importing httpx2, the SDK sees a partially
initialized module and fails with ``has no attribute 'Client'``. gptme settles
the import before handing control to the SDK.

The scripts below hold the httpx2 import open mid-body with a meta-path hook,
so the race window is forced rather than left to thread scheduling.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

HELD_IMPORT = """
import importlib.util, sys, threading
import openai._httpx2 as h
from gptme.llm.llm_openai import settle_httpx2_import
assert "httpx2" not in sys.modules
entered, release = threading.Event(), threading.Event()

class HoldHttpx2:
    def find_spec(self, name, path=None, target=None):
        if name != "httpx2":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("httpx2")
        run = spec.loader.exec_module
        def held(module):
            entered.set()
            release.wait()
            run(module)
        spec.loader.exec_module = held
        return spec

sys.meta_path.insert(0, HoldHttpx2())
importer = threading.Thread(target=lambda: __import__("httpx2"))
importer.start()
entered.wait()
assert "httpx2" in sys.modules  # inserted, body not yet run
"""


def _run(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", HELD_IMPORT + body],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
        timeout=60,
    )


def test_unsettled_read_hits_partial_module() -> None:
    """Control: an SDK read during the held import sees the partial module."""
    pytest.importorskip("httpx2")
    proc = _run(
        "try:\n"
        "    h.is_httpx2_sync_client(object())\n"
        "finally:\n"
        "    release.set()\n"
        "    importer.join()\n"
    )
    assert proc.returncode != 0
    assert "partially initialized module 'httpx2'" in proc.stderr


def test_settled_httpx2_import_is_complete() -> None:
    pytest.importorskip("httpx2")
    proc = _run(
        "threading.Timer(0.2, release.set).start()\n"
        "settle_httpx2_import()\n"
        "assert not h.is_httpx2_sync_client(object())\n"
        "importer.join()\n"
    )
    assert proc.returncode == 0, proc.stderr[-800:]


@pytest.mark.parametrize("installed", [True, False])
def test_settle_httpx2_optional_dependency(monkeypatch, installed: bool) -> None:
    """Settling imports the dependency when present and tolerates its absence."""
    from types import ModuleType
    from unittest.mock import patch

    from gptme.llm.llm_openai import settle_httpx2_import

    # None makes Python raise ModuleNotFoundError even in all-extras installs.
    monkeypatch.setitem(
        sys.modules, "httpx2", ModuleType("httpx2") if installed else None
    )
    with patch("builtins.__import__", wraps=__import__) as imports:
        settle_httpx2_import()
    assert [call.args[0] for call in imports.call_args_list] == ["httpx2"]


def test_openai_entry_points_settle_httpx2_first(monkeypatch) -> None:
    from unittest.mock import Mock

    import openai

    from gptme.llm import llm_openai, recovery
    from gptme.llm.request_limits import bounded_client

    settle = Mock()
    monkeypatch.setattr(llm_openai, "settle_httpx2_import", settle)

    def construct_after_settle(**kwargs: object) -> Mock:
        settle.assert_called_once_with()
        return Mock()

    monkeypatch.setattr(openai, "OpenAI", construct_after_settle)
    llm_openai._LazyClient("OpenAI", {"api_key": "sk-test"})._materialize()
    settle.assert_called_once_with()
    settle.reset_mock()

    monkeypatch.setattr(recovery, "recovery_active", lambda: True)
    monkeypatch.setattr(recovery, "recovery_remaining_seconds", lambda: None)
    monkeypatch.setattr(openai, "DefaultHttpxClient", construct_after_settle)
    client = Mock()
    client._client.follow_redirects = True
    with bounded_client(client, "openai"):
        pass
    settle.assert_called_once_with()
