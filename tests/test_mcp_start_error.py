"""What a user reads when a stdio MCP server's command cannot be run."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from gptme.config import Config, MCPConfig, MCPServerConfig
from gptme.mcp.client import MCPClient
from gptme.mcp.failure import describe_start_error


def _connect_error(command: str, **kwargs) -> str:
    server = MCPServerConfig(name="srv", command=command, **kwargs)
    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=[server])
    client = MCPClient(config=config)
    try:
        with pytest.raises(RuntimeError) as caught:
            client.connect("srv")
    finally:
        client.close()
    # A printed traceback must not bring the raw command back either.
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    return str(caught.value)


def test_missing_launcher_names_what_to_install(tmp_path: Path):
    # An empty PATH for the server, so npx is missing on every machine.
    message = _connect_error("npx", args=["-y", "x"], env={"PATH": str(tmp_path)})
    assert message == (
        "npx was not found: install Node.js, or put its full path in `command`"
    )


def test_unknown_program_is_named():
    message = _connect_error("no-such-mcp-server")
    assert message.startswith("no-such-mcp-server was not found: install it")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows splits commands itself")
def test_arguments_inside_command_are_explained_but_not_quoted():
    message = _connect_error(f"{sys.executable} server.py --token s3cret")
    assert "move the rest to `args`" in message
    assert sys.executable in message
    assert "s3cret" not in message


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX execute bits and shebangs")
def test_script_that_cannot_run(tmp_path: Path):
    script = tmp_path / "server"
    script.write_text("#!/no/such/interpreter\n")
    script.chmod(0o644)
    assert "marked as executable" in _connect_error(str(script))
    script.chmod(0o755)
    assert "the program that should run it was not found" in _connect_error(str(script))
    assert "is a folder" in _connect_error(str(tmp_path))


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(2, "No such file or directory", "npx -y x --token s3cret"),
        PermissionError(13, "Permission denied", "npx -y x --token s3cret"),
        OSError(36, "File name too long", "npx -y x --token s3cret"),
    ],
)
def test_arguments_are_never_quoted(error: OSError):
    # npx is missing as well, so the first word doesn't resolve either.
    message = describe_start_error(error, "npx -y x --token s3cret", {"PATH": ""})
    assert "npx" in message
    assert "s3cret" not in message


def test_missing_launcher_with_arguments_in_command(tmp_path: Path):
    message = _connect_error("npx -y x --token s3cret", env={"PATH": str(tmp_path)})
    assert "install Node.js" in message
    assert "move any arguments to `args`" in message
    assert "s3cret" not in message


def test_other_errors_keep_their_reason():
    error = OSError(7, "Argument list too long", "x")
    assert describe_start_error(error, "x") == (
        "x could not be started: Argument list too long"
    )


def test_folder_named_like_the_program_is_not_blamed(tmp_path: Path, monkeypatch):
    (tmp_path / "docker").mkdir()
    monkeypatch.chdir(tmp_path)
    error = FileNotFoundError(2, "No such file or directory")
    message = describe_start_error(error, "docker", {"PATH": ""})
    assert message.startswith("docker was not found: install Docker")


def test_failure_is_left_to_the_caller_to_report(caplog):
    """An error line here as well showed every failure twice in `mcp test`."""
    _connect_error("no-such-mcp-server")
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == []
