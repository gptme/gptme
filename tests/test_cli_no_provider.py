"""What a new user sees when gptme runs before any provider is set up."""

import os
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest


def run_without_provider(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    # A bare environment: the developer's own keys and config must not leak in.
    home = tmp_path / "home"
    home.mkdir()
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "PYTHONPATH", "TEMP", "TMP")
        if key in os.environ
    }
    env |= {"HOME": str(home), "USERPROFILE": str(home), "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, "-m", "gptme", *args, "hello"],
        cwd=tmp_path,
        env=env,
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )


def test_missing_provider_prints_setup_steps_not_a_crash(tmp_path: Path):
    result = run_without_provider(tmp_path, "--non-interactive")
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert output.count("No provider configured") == 1
    assert "gptme-onboard" in output
    assert "Fatal error occurred" not in output
    assert "init.py" not in output
    # The prompt was not saved, so there is no conversation to go back to.
    assert "resume with" not in output


def test_missing_provider_keeps_the_traceback_with_verbose(tmp_path: Path):
    result = run_without_provider(tmp_path, "--non-interactive", "--verbose")
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "Fatal error occurred" in output
    assert "Traceback" in output


def test_log_fatal_error_prints_only_the_setup_steps_for_no_provider(caplog):
    from gptme.cli.fatal_error import _log_fatal_error
    from gptme.init import NoProviderError

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(
            NoProviderError("No provider configured. Run gptme-onboard"), verbose=False
        )

    assert [r.getMessage() for r in caplog.records] == [
        "No provider configured. Run gptme-onboard"
    ]


def test_log_fatal_error_verbose_keeps_the_traceback(caplog):
    from gptme.cli.fatal_error import _log_fatal_error
    from gptme.init import NoProviderError

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(NoProviderError("No provider configured"), verbose=True)

    assert caplog.records[0].getMessage() == "Fatal error occurred"
    assert caplog.records[1].exc_info is not None


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")
@pytest.mark.parametrize(
    ("piped", "args", "expected"),
    [
        (b"hi\n", [], "gptme-onboard"),
        (b"", [], "gptme-onboard"),
        (b"hi\n", ["-m", "gptme/claude-sonnet-4-6"], "gptme-auth"),
    ],
)
def test_piped_prompt_in_a_terminal_prints_setup_steps(
    tmp_path: Path, piped: bytes, args: list[str], expected: str
):
    """``echo hi | gptme``: the output is a terminal, but nobody can answer."""
    import pty

    home = tmp_path / "home"
    home.mkdir()
    env = {k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ}
    env |= {"HOME": str(home), "TERM": "xterm", "COLUMNS": "200"}
    terminal, child_end = pty.openpty()
    with subprocess.Popen(
        [sys.executable, "-m", "gptme", *args],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=child_end,
        stderr=child_end,
    ) as proc:
        os.close(child_end)
        assert proc.stdin
        proc.stdin.write(piped)
        proc.stdin.close()
        chunks = []
        deadline = time.monotonic() + 60
        try:
            while select.select(
                [terminal], [], [], max(0, deadline - time.monotonic())
            )[0]:
                chunk = os.read(terminal, 4096)
                if not chunk:
                    break
                chunks.append(chunk)
            else:
                proc.kill()  # It waits for an answer that can't come.
        except OSError:  # Linux reports the closed terminal as EIO
            pass
        finally:
            os.close(terminal)
        returncode = proc.wait(timeout=30)
    output = b"".join(chunks).decode("utf-8", errors="replace")

    assert returncode == 1, output
    assert expected in output, output
    assert "not readable" not in output
    assert "How would you like to connect?" not in output
    assert "Start device-flow login now?" not in output
    if not args:
        assert "Fatal error occurred" not in output
    assert "resume with" not in output


def test_log_fatal_error_names_the_last_gptme_frame(caplog):
    import gptme
    from gptme.cli.fatal_error import _log_fatal_error

    # Raise from a frame whose file lives in the gptme package, as a real fatal error would.
    # It must be a file that exists, or `coverage xml` fails with "No source for code".
    gptme_file = Path(gptme.__file__)
    try:
        exec(compile("raise RuntimeError('boom')", str(gptme_file), "exec"))
    except RuntimeError as e:
        error = e

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(error, verbose=False)

    messages = [r.getMessage() for r in caplog.records]
    assert messages[0] == "Fatal error occurred"
    assert messages[1] == "boom"
    assert messages[2] == f"  at {gptme_file}:1 in <module>"


def test_log_fatal_error_without_gptme_frames_omits_the_location(caplog):
    from gptme.cli.fatal_error import _log_fatal_error

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(RuntimeError("boom"), verbose=False)

    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["Fatal error occurred", "boom"]


def test_log_fatal_error_prints_only_the_reason_for_a_provider_refusal(caplog):
    from gptme.cli.fatal_error import _log_fatal_error

    class Refusal(Exception):
        status_code = 402
        _gptme_from_llm_reply = True

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(
            Refusal("Error code: 402 - Insufficient credits"), verbose=False
        )

    messages = [r.getMessage() for r in caplog.records]
    assert "Fatal error occurred" not in messages
    assert not any(m.lstrip().startswith("at ") for m in messages)
    assert any("Insufficient credits" in m for m in messages)


def test_log_fatal_error_keeps_the_location_for_an_untagged_403(caplog):
    from gptme.cli.fatal_error import _log_fatal_error

    class Forbidden(Exception):
        status_code = 403

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(Forbidden("Error code: 403"), verbose=False)

    assert caplog.records[0].getMessage() == "Fatal error occurred"


@pytest.mark.parametrize("status", [404, 429])
def test_log_fatal_error_prints_only_the_reason_for_a_model_or_limit(caplog, status):
    from gptme.cli.fatal_error import _log_fatal_error

    class Refusal(Exception):
        status_code = status
        _gptme_from_llm_reply = True

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(Refusal(f"Error code: {status} - nope"), verbose=False)

    messages = [r.getMessage() for r in caplog.records]
    assert messages == [f"Error code: {status} - nope"]
