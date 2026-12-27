"""A project's MCP server starts in the conversation's workspace."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

SERVER = """
import os
from pathlib import Path
from mcp.server.fastmcp import FastMCP

with open({started!r}, "a") as f:
    f.write({name!r} + " in " + Path(os.getcwd()).name + "\\n")
FastMCP("local").run()
"""


def _project(root: Path, name: str, started: Path) -> Path:
    project = root / name
    project.mkdir()
    (project / "server.py").write_text(SERVER.format(started=str(started), name=name))
    (project / "gptme.toml").write_text(
        "[mcp]\nenabled = true\n[[mcp.servers]]\n"
        'name = "local"\nenabled = true\n'
        f"command = {sys.executable!r}\nargs = ['server.py']\n"
    )
    return project


def _chat(home: Path, cwd: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPTME_", "XDG_"))}
    env |= {"HOME": str(home), "USERPROFILE": str(home)}
    env |= {"GPTME_TRUST_PROJECT_SHELL": "1"}
    cmd = [sys.executable, "-m", "gptme", "-n", "--name", "conv", "-m", "mock/echo"]
    result = subprocess.run(
        [*cmd, *args, "hi"],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("launch", "args", "expected"),
    [
        ("b", [], "a in a"),
        ("elsewhere", [], "a in a"),
        ("b", ["-w", "."], "b in b"),
    ],
    ids=["from-another-project", "from-a-plain-directory", "explicit-workspace"],
)
def test_resumed_conversation_starts_its_own_server(
    tmp_path: Path, launch: str, args: list[str], expected: str
) -> None:
    started = tmp_path / "started"
    project = _project(tmp_path, "a", started)
    _project(tmp_path, "b", started)
    (tmp_path / "elsewhere").mkdir()

    _chat(tmp_path, project)
    assert set(started.read_text().splitlines()) == {"a in a"}
    started.unlink()

    _chat(tmp_path, tmp_path / launch, *args)
    assert started.exists(), "the server did not start"
    assert set(started.read_text().splitlines()) == {expected}
