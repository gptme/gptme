"""Offline subagent round trips through a real gptme-acp process."""

import os
import sys
from pathlib import Path

import pytest

from gptme.tools.subagent import subagent, subagent_continue, subagent_wait
from gptme.tools.subagent.api import _ACP_SUBAGENT_ENV

pytest.importorskip("acp")
pytestmark = [pytest.mark.slow, pytest.mark.timeout(60)]


@pytest.fixture(autouse=True)
def acp_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    # conftest.isolate_logs_home already isolates the parent registry.
    # The SDK filters the child environment. Keep both launches in the same
    # empty home and give the real agent a deterministic, offline provider.
    for key, value in {
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "APPDATA": str(tmp_path),
        "LOCALAPPDATA": str(tmp_path),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
        "MODEL": "mock/echo",
        "TOOL_ALLOWLIST": "save",
        "GPTME_MAX_STEPS": "2",
    }.items():
        monkeypatch.setitem(_ACP_SUBAGENT_ENV, key, value)


def test_acp_returns_only_current_reply(tmp_path: Path) -> None:
    subagent("echo", "first turn", use_acp=True, isolated=False, workdir=tmp_path)
    first = subagent_wait("echo", timeout=20)
    assert first["status"] == "success", first
    assert first["result"] == "Echo: first turn"

    subagent_continue("echo", "next turn")
    second = subagent_wait("echo", timeout=20)
    assert second["status"] == "success", second
    assert second["result"] == "Echo: next turn"


def test_acp_declines_tool_requests_on_launch_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Limit the echo model to one save attempt per turn.
    monkeypatch.setitem(_ACP_SUBAGENT_ENV, "GPTME_MAX_STEPS", "1")
    for index, name in enumerate(("first.txt", "next.txt"), start=1):
        message = f"Write this:\n```save {name}\nhello\n```"
        if index == 1:
            subagent("writer", message, use_acp=True, isolated=False, workdir=tmp_path)
        else:
            message += "\n```clarify\nCan you save it instead?\n```"
            subagent_continue("writer", message)
        result = subagent_wait("writer", timeout=20)
        assert not (tmp_path / name).exists()
        assert "ACP permission denied" in result["result"], result
        if index == 1:
            assert result["status"] == "failure", result
        else:
            assert result["status"] == "clarification_needed", result
            assert result["result"].endswith("Can you save it instead?")
