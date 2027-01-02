"""What a new user sees when gptme runs before any provider is set up."""

import os
import select
import subprocess
import sys
import time
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

import gptme.chat  # noqa: F401  # loaded so tests can patch it
from gptme.cli.main import main
from gptme.util.terminal import set_env_hint


def run_without_provider(
    tmp_path: Path, *args: str, module: str = "gptme"
) -> subprocess.CompletedProcess:
    # A bare environment: the developer's own keys and config must not leak in.
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "PYTHONPATH", "TEMP", "TMP")
        if key in os.environ
    }
    env |= {"HOME": str(home), "USERPROFILE": str(home), "PYTHONUTF8": "1"}
    env["GPTME_LOGS_HOME"] = str(home / "logs")
    return subprocess.run(
        [sys.executable, "-m", module, *args, "hello"],
        cwd=tmp_path,
        env=env,
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )


def conversation_dirs(logs: Path) -> list[Path]:
    return [path for path in logs.iterdir() if not path.name.startswith(".")]


def conversations(tmp_path: Path) -> list[Path]:
    return conversation_dirs(tmp_path / "home" / "logs")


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
    assert conversations(tmp_path) == []


def test_missing_provider_keeps_a_named_conversation(tmp_path: Path):
    """A caller that chose the name can read the error from its log."""
    run_without_provider(tmp_path, "--non-interactive", "--name", "mine")

    assert [path.name for path in conversations(tmp_path)] == ["mine"]
    assert "error: " in (conversations(tmp_path)[0] / "conversation.jsonl").read_text()


def test_missing_provider_keeps_the_traceback_with_verbose(tmp_path: Path):
    result = run_without_provider(tmp_path, "--non-interactive", "--verbose")
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "Fatal error occurred" in output
    assert "Traceback" in output


@pytest.mark.parametrize(
    ("model", "env_var", "key_page"),
    [
        ("anthropic/claude-haiku-5-5", "ANTHROPIC_API_KEY", "console.anthropic.com"),
        ("openai/gpt-4o-mini", "OPENAI_API_KEY", "platform.openai.com"),
        ("mine/some-model", "MY_KEY", None),
    ],
)
def test_missing_key_says_what_to_set_not_a_crash(
    tmp_path: Path, model: str, env_var: str, key_page: str | None
):
    """``gptme -m anthropic/...`` without the key, as typed from a tutorial."""
    config = tmp_path / "home" / ".config" / "gptme" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "[[providers]]\n"
        'name = "mine"\nbase_url = "http://127.0.0.1:9/v1"\napi_key_env = "MY_KEY"\n'
    )
    result = run_without_provider(tmp_path, "--non-interactive", "-m", model)
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert f"{env_var} not set" in output
    assert set_env_hint(env_var, "...") in output
    assert "gptme-onboard" in output
    if key_page:
        assert key_page in output
    assert "Fatal error occurred" not in output
    assert ".py:" not in output
    assert "resume with" not in output
    assert conversations(tmp_path) == []


@pytest.mark.parametrize(
    ("model", "command", "code"),
    [
        ("gptme/claude-sonnet-4-6", "gptme-auth login", 76),
        ("openai-subscription/gpt-6.1-sol", "gptme auth openai-subscription", 1),
        ("grok-subscription/grok-4.6", "gptme auth grok-subscription", 1),
    ],
)
def test_missing_sign_in_says_how_to_sign_in_not_a_crash(
    tmp_path: Path, model: str, command: str, code: int
):
    result = run_without_provider(tmp_path, "--non-interactive", "-m", model)
    output = result.stdout + result.stderr

    assert result.returncode == code, output
    assert command in output
    assert "Fatal error occurred" not in output
    assert ".py:" not in output
    # ChatGPT finds out at the first request, when the prompt is saved already.
    assert ("resume with" in output) == bool(conversations(tmp_path))


@pytest.mark.parametrize(
    ("model", "advice"),
    [
        ("openai/gpt-4o-mini", "OPENAI_API_KEY not set"),
        ("gptme/claude-sonnet-4-6", "gptme-auth login"),
    ],
)
def test_llm_generate_without_a_key_prints_advice_not_a_traceback(
    tmp_path: Path, model: str, advice: str
):
    result = run_without_provider(
        tmp_path, "llm", "generate", "-m", model, module="gptme.cli.util"
    )

    assert result.returncode == 2, result.stderr
    assert advice in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == ""


def test_missing_key_in_a_saved_chat_keeps_it_and_says_how_to_resume(tmp_path: Path):
    chat = tmp_path / "home" / "logs" / "old"
    chat.mkdir(parents=True)
    log = chat / "conversation.jsonl"
    log.write_text(
        '{"role": "user", "content": "hi", "timestamp": "2026-01-01T00:00:00"}\n'
    )
    result = run_without_provider(
        tmp_path, "--non-interactive", "--name", "old", "-m", "openai/gpt-4o-mini"
    )

    assert "Fatal error occurred" not in result.stdout + result.stderr
    assert "resume with: gptme --name old" in result.stdout
    assert log.read_text().startswith('{"role": "user", "content": "hi"')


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


@pytest.mark.parametrize(
    ("reason", "is_users_to_fix"),
    [
        ("registry.ollama.ai/library/m does not support tools", True),
        ('"auto" tool choice requires --enable-auto-tool-choice', True),
        ("This model's maximum context length is 4096 tokens.", True),
        ("Invalid value for 'messages[1].role'", False),  # gptme's own mistake
    ],
)
def test_log_fatal_error_for_a_refused_request(caplog, reason, is_users_to_fix):
    import httpx2
    from openai import BadRequestError

    from gptme.cli.fatal_error import _log_fatal_error
    from gptme.llm import mark_llm_reply_origin

    text = f"Error code: 400 - {reason}"
    response = httpx2.Response(400, request=httpx2.Request("POST", "http://x"))
    error = BadRequestError(text, response=response, body={"message": reason})
    mark_llm_reply_origin(error)
    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(error, verbose=False)

    messages = [r.getMessage() for r in caplog.records]
    assert messages == ([text] if is_users_to_fix else ["Fatal error occurred", text])


def test_ctrl_d_at_setup_is_a_missing_provider(monkeypatch):
    from gptme import init

    def ask_for_api_key():
        raise EOFError

    monkeypatch.setattr(init, "ask_for_api_key", ask_for_api_key)
    monkeypatch.setattr(init, "resolve_model_source", lambda *a, **kw: None)
    monkeypatch.setattr(init, "guess_provider_from_config", lambda: None)

    with pytest.raises(init.NoProviderError):
        init.init_model(interactive=True)


@pytest.fixture
def interrupted_setup(tmp_path, monkeypatch) -> list[Path]:
    """Make setup end with Ctrl-C. Returns the logdirs it was started with."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.chdir(tmp_path)
    logdirs: list[Path] = []

    def chat(prompt_msgs, initial_msgs, logdir, *args, **kwargs):
        logdirs.append(logdir)
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.modules["gptme.chat"], "chat", chat)
    return logdirs


def test_interrupted_setup_leaves_no_conversation(interrupted_setup):
    """Ctrl-C at the provider prompt, before anything was saved."""
    result = CliRunner().invoke(main, ["--non-interactive", "hello"])

    assert result.exit_code == 1
    assert interrupted_setup, result.output
    assert not interrupted_setup[0].exists()


def test_ctrl_c_during_startup_leaves_no_conversation(
    interrupted_setup, tmp_path, monkeypatch
):
    """A slow context_cmd is a likely place for it, well before the chat starts."""

    def get_prompt(*args, **kwargs):
        assert conversation_dirs(tmp_path / "logs"), "nothing to clean up"
        raise KeyboardInterrupt

    monkeypatch.setattr("gptme.prompts.get_prompt", get_prompt)

    result = CliRunner().invoke(main, ["--non-interactive", "hello"])

    assert result.exit_code == 1
    assert interrupted_setup == [], "startup went on after Ctrl-C"
    assert conversation_dirs(tmp_path / "logs") == []


@pytest.mark.parametrize("picked_existing", [True, False])
def test_interrupted_setup_keeps_a_picked_conversation(
    interrupted_setup, tmp_path, monkeypatch, picked_existing
):
    """The menu also lists conversations whose file is empty. They are not ours to delete."""
    picked = tmp_path / "logs" / "old"
    picked.mkdir(parents=True)
    (picked / "notes.txt").write_text("keep me")
    if picked_existing:
        (picked / "conversation.jsonl").touch()
    monkeypatch.setattr("gptme.cli.main.pick_log_or_question", lambda: (picked, ""))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the menu off

    with pytest.raises(click.Abort):
        main.main(args=[], standalone_mode=False)

    assert interrupted_setup == [picked]
    assert picked.exists() is picked_existing
