"""The CLIs report a logs directory they cannot create as one error line."""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gptme.dirs import LogsDirError, create_logs_dir, get_logs_dir

MAIN = ["-m", "gptme", "-n", "-m", "mock/echo", "hi"]
UTIL = ["-m", "gptme.cli.util", "chats", "list"]
RESUME = ["-c", "from gptme.cli.cmd_resume import resume; resume()", "--list"]
STATS = ["-c", "from gptme.cli.cmd_stats import stats; stats()"]
SERVER = ["-m", "gptme.server", "serve", "--port", "0"]
TUI = ["-c", "from gptme.tui.main import main; main()", "hi"]


def _run(args: list[str], cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("XDG_", "GPTME_", "OTEL_", "OTLP_"))
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        env=base | env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def _assert_one_error_line(
    result: subprocess.CompletedProcess[str], path: Path
) -> None:
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "Traceback" not in output
    errors = [line for line in output.splitlines() if line.startswith("Error: ")]
    assert len(errors) == 1, output
    assert str(path) in errors[0]
    assert "GPTME_LOGS_HOME" in errors[0]


@pytest.mark.skipif(os.name != "posix", reason="HOME decides the location on POSIX")
@pytest.mark.parametrize(
    ("args", "extra"),
    [
        pytest.param(MAIN, None, id="gptme"),
        pytest.param(UTIL, None, id="gptme-util"),
        pytest.param(RESUME, None, id="gptme-resume"),
        pytest.param(STATS, None, id="gptme-stats"),
        pytest.param(SERVER, "flask", id="gptme-server"),
        pytest.param(TUI, "textual", id="gptme-tui"),
    ],
)
def test_home_that_cannot_be_written(
    tmp_path: Path, args: list[str], extra: str | None
):
    if extra:
        pytest.importorskip(extra)
    # A file in place of HOME fails for every user, root included.
    home = tmp_path / "home"
    home.touch()
    result = _run(args, tmp_path, HOME=str(home))
    _assert_one_error_line(result, home)
    assert "XDG_DATA_HOME" in result.stdout + result.stderr


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="needs POSIX permissions enforced for the current user",
)
@pytest.mark.parametrize("extra", [[], ["--name", "x", "--new"]], ids=["random", "new"])
def test_existing_logs_dir_that_is_read_only(tmp_path: Path, extra: list[str]):
    logs = tmp_path / "logs"
    logs.mkdir()
    logs.chmod(0o555)
    try:
        result = _run(
            [*MAIN, *extra], tmp_path, HOME=str(tmp_path), GPTME_LOGS_HOME=str(logs)
        )
    finally:
        logs.chmod(0o755)
    _assert_one_error_line(result, logs)
    # It would have no effect while GPTME_LOGS_HOME is set.
    assert "XDG_DATA_HOME" not in result.stdout + result.stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX ~user expansion")
@pytest.mark.parametrize("args", [MAIN, RESUME, UTIL], ids=["gptme", "resume", "util"])
def test_logs_home_of_an_unknown_user(tmp_path: Path, args: list[str]):
    logs_home = "~gptme-no-such-user/logs"
    result = _run(args, tmp_path, HOME=str(tmp_path), GPTME_LOGS_HOME=logs_home)
    _assert_one_error_line(result, Path(logs_home))


def test_logs_home_below_an_unknown_home(monkeypatch: pytest.MonkeyPatch):
    """A container user without HOME or a passwd entry did not misspell a name."""

    def no_home(self: Path) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "expanduser", no_home)
    monkeypatch.setenv("GPTME_LOGS_HOME", "~/logs")
    with pytest.raises(LogsDirError, match="your home directory is unknown"):
        get_logs_dir()


def test_file_in_place_of_a_conversation(tmp_path: Path):
    """The logs directory is fine, so the error must not suggest moving it."""
    (tmp_path / "x").touch()
    result = _run(
        [*MAIN, "--name", "x"],
        tmp_path,
        HOME=str(tmp_path / "home"),
        GPTME_LOGS_HOME=str(tmp_path),
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "Traceback" not in output
    assert f"File exists ({tmp_path / 'x'})" in "".join(output.splitlines())
    assert "GPTME_LOGS_HOME" not in output


def test_full_disk_says_to_free_space_not_to_move_the_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def full(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "mkdir", full)
    with pytest.raises(LogsDirError) as exc:
        create_logs_dir(tmp_path / "logs")
    message = str(exc.value)
    assert message.endswith(
        "No space left on device. Free some disk space and try again."
    )
    assert "(None)" not in message
    assert "GPTME_LOGS_HOME" not in message
