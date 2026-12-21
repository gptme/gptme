"""Import-boundary tests for gptme.util.reduce, gptme.logmanager, and gptme.llm."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
_TOOLS_LIST = (
    "import io\n"
    "from contextlib import redirect_stdout\n"
    "from gptme.cli.util import main\n"
    "with redirect_stdout(io.StringIO()):\n"
    "    main(['tools', 'list'], standalone_mode=False)"
)


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["XDG_DATA_HOME"] = str(tmp_path / "data")
    env["XDG_STATE_HOME"] = str(tmp_path / "state")
    env["GPTME_LOGS_HOME"] = str(tmp_path / "logs")
    env["GPTME_MCP_IMPORT"] = "0"
    env["PYTHONPATH"] = _REPO_ROOT
    return env


def _run_python(code: str, tmp_path: Path) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=_isolated_env(tmp_path),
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
        (_TOOLS_LIST, ("httpx",)),
    ],
)
def test_import_boundary_avoids_heavy_modules(
    stmt: str, forbidden: tuple[str, ...], tmp_path: Path
) -> None:
    code = (
        "import sys\n"
        f"{stmt}\n"
        f"loaded = [m for m in {forbidden!r} if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    loaded = _run_python(code, tmp_path)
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


def test_tools_list_ignores_developer_mcp_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tools list must not import httpx just because HOME has an MCP server.

    create_mcp_tools() imports gptme.mcp.client (and httpx) when [mcp] is
    enabled with servers. isolate_user_config only patches the parent, so
    the child needs its own empty XDG dirs. This is the config tools_list
    actually reads.
    """
    home = tmp_path / "developer-home"
    cfg = home / ".config" / "gptme"
    cfg.mkdir(parents=True)
    (cfg / "config.toml").write_text(
        "[mcp]\nenabled = true\nauto_start = true\n"
        "[[mcp.servers]]\nname = 'leak'\nenabled = true\ncommand = 'true'\n"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    code = (
        "import sys\n"
        f"{_TOOLS_LIST}\n"
        "loaded = [m for m in ('httpx',) if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    loaded = _run_python(code, tmp_path / "isolated")
    assert loaded == "", f"tools list loaded {loaded} from developer MCP config"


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
