"""Import-boundary tests for gptme.util.reduce, gptme.logmanager, and gptme.llm."""

from __future__ import annotations

import subprocess
import sys

import pytest


def _run_python(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


@pytest.mark.parametrize(
    ("stmt", "forbidden"),
    [
        ("import gptme.util.reduce", ("gptme.llm", "gptme.llm.models", "httpx")),
        (
            "from gptme.logmanager import LogManager",
            ("gptme.llm", "gptme.llm.models", "httpx"),
        ),
        ("import gptme.llm", ("httpx",)),
        ("import gptme.llm.models", ("httpx",)),
        # chat.py needs EmptyStreamError, whose module must not add requests.
        ("import gptme.chat", ("requests",)),
        (
            (
                "import io\n"
                "from contextlib import redirect_stdout\n"
                "from gptme.cli.util import main\n"
                "with redirect_stdout(io.StringIO()):\n"
                "    main(['tools', 'list'], standalone_mode=False)"
            ),
            ("httpx",),
        ),
    ],
)
def test_import_boundary_avoids_heavy_modules(
    stmt: str, forbidden: tuple[str, ...]
) -> None:
    code = (
        "import sys\n"
        f"{stmt}\n"
        f"loaded = [m for m in {forbidden!r} if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    loaded = _run_python(code)
    assert loaded == "", f"{stmt!r} unexpectedly loaded: {loaded}"


def test_empty_stream_error_lazy_reexport_preserves_identity_and_base() -> None:
    import httpx

    import gptme.llm as llm
    from gptme.llm import EmptyStreamError
    from gptme.llm.recovery import EmptyStreamError as DirectEmptyStreamError

    assert EmptyStreamError is DirectEmptyStreamError
    assert llm.EmptyStreamError is DirectEmptyStreamError
    assert issubclass(EmptyStreamError, httpx.RemoteProtocolError)

    err = EmptyStreamError("openai/gpt-4o", None)
    assert isinstance(err, httpx.RemoteProtocolError)
    assert err.normal_finish is True


def test_reduce_log_and_limit_log_resolve_default_model_dynamically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.llm.models import ModelMeta, get_model
    from gptme.message import Message
    from gptme.util.reduce import limit_log, reduce_log

    model = get_model("openai/gpt-4o")
    calls: list[ModelMeta] = []

    def fake_default_model() -> ModelMeta:
        calls.append(model)
        return model

    monkeypatch.setattr("gptme.llm.models.get_default_model", fake_default_model)
    msgs = [Message("system", "sys"), Message("user", "hello")]

    assert list(reduce_log(msgs)) == msgs
    assert calls, "reduce_log did not use the patched default model"
    calls.clear()
    assert limit_log(msgs) == msgs
    assert calls, "limit_log did not use the patched default model"
