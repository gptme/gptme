import contextlib
import importlib
import inspect
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import click
import pytest
from click.testing import CliRunner

import gptme.cli.main as cli
import gptme.constants
import gptme.tools.browser
from gptme.__version__ import __version__
from gptme.cli import piped_input
from gptme.cli.cmd_capabilities import capabilities
from gptme.message import Message
from gptme.tools import ToolUse

project_root = Path(__file__).parent.parent
logo = project_root / "media" / "logo.png"


@pytest.fixture(scope="session", autouse=True)
def tmp_data_dir():
    with TemporaryDirectory() as tmpdir:
        # set the environment variable
        print(f"setting XDG_DATA_HOME to {tmpdir}")
        os.environ["XDG_DATA_HOME"] = tmpdir
        yield tmpdir


@pytest.fixture(scope="session")
def runid():
    return random.randint(0, 100000)


runid_retries: dict[str, int] = {}


@pytest.fixture
def name(runid, request):
    attempt = runid_retries.get(request.node.nodeid, 0)
    runid_retries[request.node.nodeid] = attempt + 1
    return f"test-{runid}-{request.node.name}" + (
        f"-retry-{attempt}" if attempt else ""
    )


@pytest.fixture
def args(name: str) -> list[str]:
    return [
        "--name",
        name,
    ]


@pytest.fixture
def runner():
    runner = CliRunner()
    with runner.isolated_filesystem():
        yield runner


def _write_conversation(
    conv_id: str, content: str = "hello", workspace: Path | None = None
) -> Path:
    conv_dir = cli.get_logs_dir() / conv_id
    conv_dir.mkdir(parents=True, exist_ok=True)
    (conv_dir / "conversation.jsonl").write_text(
        f'{{"role":"user","content":"{content}"}}\n'
    )
    if workspace is not None:
        workspace = workspace.resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        (conv_dir / "config.toml").write_text(f'[chat]\nworkspace = "{workspace}"\n')
    return conv_dir


def test_help_examples_attach_what_they_name(runner: CliRunner):
    """A bare path, or a URL without a scheme, reaches the model as plain text."""
    result = runner.invoke(cli.main, ["--help"], terminal_width=200)
    assert result.exit_code == 0
    examples = re.findall(
        r'^ +gptme .*"[^"]+" (\S*[./]\S*)', result.output, re.MULTILINE
    )
    assert len(examples) >= 3, result.output
    assert all(e.startswith(("@", "https://")) for e in examples), examples


def test_help(runner: CliRunner):
    result = runner.invoke(cli.main, ["--help"])
    assert result.exit_code == 0
    assert "--context-budget" in result.output
    assert "gptme skills list" in result.output
    assert "gptme skills show NAME" in result.output
    assert "Available tools:" in result.output
    # plugin loading during help rendering should not leak status lines
    assert "Using plugins" not in result.output


def test_context_budget_rejects_invalid_value_before_chat(runner: CliRunner):
    result = runner.invoke(
        cli.main, ["--context-budget", "1.5", "--non-interactive", "hi"]
    )
    assert result.exit_code == 2
    assert "--context-budget must be a fraction" in result.output


def test_discover_gptme_plugins_finds_external_binaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """External gptme-* binaries in PATH appear in the discovery list."""
    # Create a fake gptme-sessions executable
    fake_bin = tmp_path / "gptme-sessions"
    fake_bin.write_text("#!/bin/sh\necho sessions\n")
    fake_bin.chmod(0o755)

    monkeypatch.setenv("PATH", str(tmp_path))

    from gptme.cli.main import _discover_gptme_plugins

    plugins = _discover_gptme_plugins()
    assert "gptme-sessions" in plugins


def test_discover_gptme_plugins_excludes_core_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Core gptme-* scripts are not included in discovered plugins."""
    # Create fake versions of core scripts
    for name in ("gptme-util", "gptme-server", "gptme-eval"):
        p = tmp_path / name
        p.write_text("#!/bin/sh\n")
        p.chmod(0o755)

    monkeypatch.setenv("PATH", str(tmp_path))

    from gptme.cli.main import _discover_gptme_plugins

    plugins = _discover_gptme_plugins()
    assert "gptme-util" not in plugins
    assert "gptme-server" not in plugins
    assert "gptme-eval" not in plugins


def test_help_shows_discovered_external_subcommands(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """gptme --help lists gptme-* binaries discovered in PATH."""
    fake_bin = tmp_path / "gptme-sessions"
    fake_bin.write_text("#!/bin/sh\necho sessions\n")
    fake_bin.chmod(0o755)

    monkeypatch.setenv("PATH", str(tmp_path))

    result = runner.invoke(cli.main, ["--help"])
    assert result.exit_code == 0
    assert "Installed external subcommands" in result.output
    assert "gptme sessions" in result.output
    assert "gptme-sessions" in result.output


def test_help_no_external_subcommands_section_when_none_installed(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
):
    """gptme --help omits the external-subcommands section when PATH has none."""
    monkeypatch.setenv("PATH", "")

    result = runner.invoke(cli.main, ["--help"])
    assert result.exit_code == 0
    assert "Installed external subcommands" not in result.output


def test_capabilities_output_missing_parent_exits_cleanly(tmp_path: Path):
    """A bad --output path should print a clean CLI error, not a traceback."""
    runner = CliRunner()
    out = tmp_path / "missing" / "capabilities.txt"

    result = runner.invoke(capabilities, ["--output", str(out)])

    assert result.exit_code != 0
    combined_output = result.output + (result.stderr or "")
    assert "Unable to write capabilities output" in combined_output
    assert "Traceback" not in combined_output
    assert "FileNotFoundError" not in combined_output


def test_version(runner: CliRunner):
    result = runner.invoke(cli.main, ["--version"])
    assert result.exit_code == 0
    # --version outputs just the bare version string, usable in scripts
    assert result.output == f"{__version__}\n"


def test_version_verbose(runner: CliRunner):
    result = runner.invoke(cli.main, ["--version", "--verbose"])
    assert result.exit_code == 0
    # --version --verbose shows the full human-readable info block
    assert "gptme" in result.output
    assert __version__ in result.output


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="cannot remove an active cwd")
@pytest.mark.parametrize("extra_args", [(), ("--profile",)], ids=["plain", "profile"])
def test_cli_reports_removed_cwd_with_explicit_workspace(
    tmp_path: Path, extra_args: tuple[str, ...]
) -> None:
    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path

        from gptme.cli.main import main

        root = Path(sys.argv[1]).resolve()
        cwd = root / "gone"
        cwd.mkdir()
        os.chdir(cwd)
        cwd.rmdir()
        main([
            "-n", "-m", "mock/echo", "-w", str(root), "--name", "removed-cwd",
            "--tools", "complete", *sys.argv[2:], "hi",
        ])
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), *extra_args],
        env={**os.environ, "HOME": str(tmp_path)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2, result.stderr
    assert "Current working directory no longer exists" in result.stderr
    assert "Traceback" not in result.stderr
    assert "Profiling enabled" not in result.stdout


def test_show_prompt_stats_exits_before_chat(monkeypatch, tmp_path: Path, runner):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    fake_config = SimpleNamespace(
        chat=SimpleNamespace(
            agent_config=None,
            tools=["shell", "read"],
            interactive=False,
            tool_format="markdown",
            model="local/test",
            workspace=tmp_path,
            stream=False,
            agent=None,
            gear=None,
        ),
        project=None,
    )
    seen: dict[str, Any] = {}

    monkeypatch.setattr("gptme.config.setup_config_from_cli", lambda **_: fake_config)
    monkeypatch.setattr("gptme.tools.init_tools", lambda _: [])
    monkeypatch.setattr(
        "gptme.prompts.get_prompt_stats",
        lambda **kwargs: (
            seen.update(kwargs=kwargs)
            or SimpleNamespace(
                sections=[],
                total_messages=0,
                total_chars=0,
                total_tokens=0,
                cacheable_tokens=0,
                dynamic_tokens=0,
            )
        ),
    )
    monkeypatch.setattr(
        "gptme.prompts.format_prompt_stats",
        lambda stats, header=None, extra_sections=None: "prompt-stats-output",
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"),
        "chat",
        lambda *args, **kwargs: pytest.fail("chat ran"),
    )
    monkeypatch.setattr(
        "gptme.telemetry.init_telemetry",
        lambda **kwargs: pytest.fail("telemetry should not start for prompt stats"),
    )

    result = runner.invoke(
        cli.main, ["--show-prompt-stats", "query-dependent stats"], input=""
    )

    assert result.exit_code == 0
    assert "prompt-stats-output" in result.output
    assert seen["kwargs"]["workspace"] is not None
    assert seen["kwargs"]["model"] == "local/test"
    assert seen["kwargs"]["initial_prompt"] == "query-dependent stats"


def test_no_workspace_flag_wires_correctly(monkeypatch, tmp_path: Path, runner):
    """--no-workspace should pass context_mode=selective, context_include=[] to get_prompt_stats."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    fake_config = SimpleNamespace(
        chat=SimpleNamespace(
            agent_config=None,
            tools=["shell", "read"],
            interactive=False,
            tool_format="markdown",
            model="local/test",
            workspace=tmp_path,
            stream=False,
            agent=None,
            gear=None,
        ),
        project=None,
    )
    seen: dict[str, Any] = {}

    monkeypatch.setattr("gptme.config.setup_config_from_cli", lambda **_: fake_config)
    monkeypatch.setattr("gptme.tools.init_tools", lambda _: [])
    monkeypatch.setattr(
        "gptme.prompts.get_prompt_stats",
        lambda **kwargs: (
            seen.update(kwargs=kwargs)
            or SimpleNamespace(
                sections=[],
                total_messages=0,
                total_chars=0,
                total_tokens=0,
                cacheable_tokens=0,
                dynamic_tokens=0,
            )
        ),
    )
    monkeypatch.setattr(
        "gptme.prompts.format_prompt_stats",
        lambda stats, header=None, extra_sections=None: "prompt-stats-output",
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"),
        "chat",
        lambda *args, **kwargs: pytest.fail("chat ran"),
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main, ["--no-workspace", "--show-prompt-stats"], input=""
    )

    assert result.exit_code == 0, result.output
    assert seen["kwargs"]["context_mode"] == "selective"
    assert seen["kwargs"]["context_include"] == []


def test_no_workspace_and_context_mutually_exclusive(runner):
    """--no-workspace and --context together should produce a UsageError."""
    result = runner.invoke(cli.main, ["--no-workspace", "--context", "files", "hello"])
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="SIGALRM-based pipe guard is POSIX-only")
def test_read_stdin_open_pipe_without_data_returns_empty(monkeypatch):
    """An idle pipe should not block forever waiting for stdin bytes."""
    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    def _timeout(_signum, _frame):
        raise TimeoutError("stdin read blocked on an idle pipe")

    previous_handler = signal.signal(signal.SIGALRM, _timeout)
    signal.setitimer(signal.ITIMER_REAL, 1.5)
    try:
        assert piped_input.read_stdin() == ""
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        read_file.close()
        os.close(write_fd)


@pytest.mark.skipif(os.name == "nt", reason="select() on a pipe is POSIX-only")
@pytest.mark.parametrize("writer_ended", [False, True])
def test_read_stdin_says_when_it_gives_up_on_a_pipe(monkeypatch, capsys, writer_ended):
    """A pipe that starts too late is not dropped silently; an ended one is just empty."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.05)
    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)
    if writer_ended:
        os.close(write_fd)

    try:
        assert piped_input.read_stdin() == ""
        out, err = capsys.readouterr()
        assert out == ""
        assert ("not waiting for it" in err) is not writer_ended
    finally:
        read_file.close()
        if not writer_ended:
            os.close(write_fd)


def test_read_stdin_pipe_with_data_reads_all(monkeypatch):
    """Actual piped stdin should still be consumed fully."""
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"hello from pipe")
    os.close(write_fd)
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    try:
        assert piped_input.read_stdin() == "hello from pipe"
    finally:
        read_file.close()


def test_read_stdin_waits_briefly_for_slow_pipe_writer(monkeypatch):
    """A slightly slow producer should still count as piped stdin."""
    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    def _writer():
        time.sleep(0.2)
        os.write(write_fd, b"hello after delay")
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        assert piped_input.read_stdin() == "hello after delay"
    finally:
        writer.join()
        read_file.close()


def test_read_stdin_does_not_truncate_chunks_separated_by_subtimeout(monkeypatch):
    """Multiple chunks arriving with inter-chunk gaps > 50ms must not be truncated.

    Regression test for the Greptile-flagged concern: the previous 50ms inner
    sub-timeout could silently drop chunks from pipelines that write in bursts
    with inter-chunk gaps slightly above 50ms. `read_stdin` now reads until
    EOF, so producer gaps of any length are bridged.
    """
    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    chunks = [b"first ", b"second ", b"third"]

    def _writer():
        for chunk in chunks:
            time.sleep(0.08)  # > old 50ms, < new 100ms sub-timeout
            os.write(write_fd, chunk)
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        assert piped_input.read_stdin() == "first second third"
    finally:
        writer.join()
        read_file.close()


def test_read_stdin_preserves_multibyte_across_chunk_boundary(monkeypatch):
    """Multibyte UTF-8 characters straddling 4096-byte read boundaries must not corrupt."""
    # Place a 4-byte emoji at byte 4095 (split 1+3 across the first 4096-byte boundary)
    # and a 3-byte CJK character at byte 8190 (split 2+1 across the second boundary).
    first_segment = "a" * 4095 + "🚀"
    assert len(first_segment.encode("utf-8")) == 4099
    second_segment = "b" * (8190 - 4099) + "中" + "tail"
    payload = first_segment + second_segment
    payload_bytes = payload.encode("utf-8")

    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    def _writer():
        view = memoryview(payload_bytes)
        offset = 0
        while offset < len(view):
            offset += os.write(write_fd, view[offset:])
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        result = piped_input.read_stdin()
        assert result == payload
        assert "\ufffd" not in result
    finally:
        writer.join()
        read_file.close()


def test_read_stdin_reads_until_eof_across_long_pause(monkeypatch):
    """A producer pausing longer than 100ms (or grace period) must not lose later input."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.2)
    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    os.write(write_fd, b"part1\n")

    def _writer():
        time.sleep(0.3)
        os.write(write_fd, b"part2\n")
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        assert piped_input.read_stdin() == "part1\npart2\n"
    finally:
        writer.join()
        read_file.close()


def test_read_stdin_waits_for_a_command_that_is_quiet_at_first(monkeypatch, capsys):
    """`make test | gptme 'fix it'`: the first line may take minutes."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.05)
    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    def _writer():
        time.sleep(0.3)
        os.write(write_fd, b"1 failed\n")
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        assert piped_input.read_stdin(wait=True) == "1 failed\n"
        assert "not waiting" not in capsys.readouterr().err
    finally:
        writer.join()
        read_file.close()


@pytest.mark.skipif(os.name == "nt", reason="needs a pseudo-terminal")
@pytest.mark.parametrize(
    ("stdin", "stdout", "expected"),
    [
        ("pipe", "terminal", True),
        ("pipe", "pipe", False),  # a script or a CI job
        ("null", "terminal", False),
    ],
)
def test_piped_at_a_terminal(monkeypatch, stdin, stdout, expected):
    read_fd, write_fd = os.pipe()
    controller, terminal = os.openpty()
    null = os.open(os.devnull, os.O_RDONLY)
    fds = {"pipe": read_fd, "null": null}
    outs = {"pipe": write_fd, "terminal": terminal}
    try:
        with (
            os.fdopen(fds[stdin], closefd=False) as in_file,
            os.fdopen(outs[stdout], "w", closefd=False) as out_file,
        ):
            monkeypatch.setattr(piped_input.sys, "stdin", in_file)
            monkeypatch.setattr(piped_input.sys, "stdout", out_file)
            assert piped_input.piped_at_a_terminal() is expected
            monkeypatch.undo()
    finally:
        for fd in (read_fd, write_fd, controller, terminal, null):
            os.close(fd)


@pytest.mark.skipif(os.name == "nt", reason="needs a pseudo-terminal")
@pytest.mark.parametrize(
    ("stdin", "stdout", "options", "told"),
    [
        ("terminal", "file", [], True),
        ("terminal", "file", ["-n"], False),
        ("terminal", "terminal", [], False),
        ("terminal", "pipe", [], False),  # `| tee out.txt` shows the questions
        ("null", "file", [], False),  # runs without asking
    ],
)
def test_says_when_questions_go_into_a_file(tmp_path, stdin, stdout, options, told):
    """`gptme '...' > out.txt` used to wait for an answer without a word."""
    controller, terminal = os.openpty()
    read_fd, write_fd = os.pipe()
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "PYTEST_CURRENT_TEST" and not k.startswith("GPTME_")
    }
    # Ends right after the notice, before gptme needs a provider.
    args = [*options, "--new", "--resume", "hello"]
    try:
        with (
            open(os.devnull, "rb") as null,
            open(tmp_path / "out.txt", "wb") as out_file,
        ):
            fds = {"terminal": terminal, "null": null.fileno()}
            outs = {"terminal": terminal, "pipe": write_fd, "file": out_file.fileno()}
            result = subprocess.run(
                [sys.executable, "-m", "gptme", *args],
                stdin=fds[stdin],
                stdout=outs[stdout],
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                timeout=60,
                check=False,
            )
    finally:
        for fd in (controller, terminal, read_fd, write_fd):
            os.close(fd)
    assert "cannot be combined" in result.stderr
    assert ("so do its questions" in result.stderr) is told


@pytest.mark.parametrize(
    ("at_a_terminal", "options", "typed"),
    [
        (True, [], True),
        (True, ["--output-format", "json"], False),
        (True, ["--stop-on-answer"], False),
        (False, [], False),
    ],
)
@pytest.mark.parametrize("piped_text", ["", "context\n"])
def test_empty_pipe_keeps_asking_somebody_at_a_terminal(
    monkeypatch, runner, at_a_terminal, options, typed, piped_text
):
    """Nonempty piped context retains confirmations even without a terminal."""
    seen: dict[str, Any] = {}

    def fake_chat(*args, **kwargs):
        seen.update(inspect.signature(real_chat).bind(*args, **kwargs).arguments)

    chat_module = importlib.import_module("gptme.chat")
    real_chat = chat_module.chat
    monkeypatch.setattr(chat_module, "chat", fake_chat)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # makes gptme non-interactive
    monkeypatch.setattr("gptme.cli.main.piped_at_a_terminal", lambda: at_a_terminal)
    monkeypatch.setattr(
        "gptme.cli.main.read_stdin",
        lambda wait=False: seen.update(wait=wait) or piped_text,
    )

    result = runner.invoke(
        cli.main,
        [
            "--no-workspace",
            "--name",
            "empty-pipe",
            "-m",
            "local/test",
            *options,
            "summarize this",
        ],
        env={"OPENAI_BASE_URL": "http://127.0.0.1:9/v1"},
    )

    if piped_text and options:
        if "--stop-on-answer" in options:
            assert result.exit_code == 2, result.output
            assert "--stop-on-answer requires --non-interactive" in result.output
        else:
            assert result.exit_code == 1, result.output
            assert "json is only allowed with --non-interactive" in result.output
        assert "interactive" not in seen  # chat was not started
        return

    assert result.exit_code == 0, result.output
    assert seen["wait"] is typed
    interactive = typed or bool(piped_text)
    assert seen["interactive"] is interactive
    assert seen["no_confirm"] is not interactive
    assert ("wrote nothing into the pipe" in result.output) is (
        typed and not bool(piped_text)
    )
    # the log may wrap the line
    said = "tools run without asking first" in " ".join(result.output.split())
    assert said is not interactive


def test_piped_text_without_a_terminal_declines_instead_of_waiting(monkeypatch, runner):
    """`cat log | gptme 'fix it' | tee out` showed a question and then read its own output."""
    seen: dict[str, Any] = {}

    def fake_chat(*args, **kwargs):
        seen.update(stdin=getattr(sys.stdin, "name", None), answer=sys.stdin.read())

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # makes gptme non-interactive
    monkeypatch.setattr("gptme.cli.main.read_stdin", lambda wait=False: "a log\n")

    result = runner.invoke(
        cli.main,
        ["--no-workspace", "--name", "piped-text", "-m", "local/test", "fix it"],
        env={"OPENAI_BASE_URL": "http://127.0.0.1:9/v1"},
    )

    assert result.exit_code == 0, result.output
    assert seen == {"stdin": os.devnull, "answer": ""}


@pytest.mark.skipif(
    not hasattr(os, "set_blocking"), reason="os.set_blocking is POSIX-only"
)
def test_read_stdin_nonblocking_pipe_preserves_delayed_chunks(monkeypatch):
    """Non-blocking stdin hitting EAGAIN between chunks must wait and keep decoder state."""
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    emoji_bytes = "🚀".encode()
    os.write(write_fd, b"part1\n" + emoji_bytes[:2])

    def _writer():
        time.sleep(0.04)
        os.write(write_fd, emoji_bytes[2:] + b"part2\n")
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        result = piped_input.read_stdin()
        assert result == "part1\n🚀part2\n"
        assert "\ufffd" not in result
    finally:
        writer.join()
        read_file.close()


def test_read_stdin_select_fallback_idle_pipe_returns_empty(monkeypatch, capsys):
    """When select() is unsupported on pipes (e.g. Windows), an idle pipe must still time out."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.05)

    def _unsupported_select(*_args, **_kwargs):
        raise OSError("select on pipe not supported")

    monkeypatch.setattr(piped_input.select, "select", _unsupported_select)

    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    watchdog_fired = False
    write_closed = False
    close_lock = threading.Lock()

    def _close_write_end():
        nonlocal write_closed
        with close_lock:
            if not write_closed:
                write_closed = True
                os.close(write_fd)

    def _watchdog():
        nonlocal watchdog_fired
        watchdog_fired = True
        _close_write_end()

    timer = threading.Timer(0.5, _watchdog)
    timer.start()
    start = time.monotonic()
    try:
        result = piped_input.read_stdin()
        elapsed = time.monotonic() - start
        assert not watchdog_fired, "stdin read blocked past watchdog on idle pipe"
        assert result == ""
        assert elapsed < 0.4
        assert "not waiting for it" in capsys.readouterr().err
    finally:
        timer.cancel()
        _close_write_end()
        read_file.close()


def test_read_stdin_select_fallback_reads_piped_data(monkeypatch):
    """When select() is unsupported on pipes, real piped input is still read until EOF."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.2)

    def _unsupported_select(*_args, **_kwargs):
        raise OSError("select on pipe not supported")

    monkeypatch.setattr(piped_input.select, "select", _unsupported_select)

    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    emoji_bytes = "🚀".encode()
    os.write(write_fd, b"hello " + emoji_bytes[:2])

    def _writer():
        time.sleep(0.03)
        os.write(write_fd, emoji_bytes[2:] + b" world\n")
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        result = piped_input.read_stdin()
        assert result == "hello 🚀 world\n"
        assert "\ufffd" not in result
    finally:
        writer.join()
        read_file.close()


def test_read_stdin_select_fallback_timeout_does_not_swallow_late_input(monkeypatch):
    """After a select-fallback timeout on an idle pipe, late bytes must stay readable."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.05)

    def _unsupported_select(*_args, **_kwargs):
        raise OSError("select on pipe not supported")

    monkeypatch.setattr(piped_input.select, "select", _unsupported_select)

    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    write_closed = False
    try:
        assert piped_input.read_stdin() == ""
        if hasattr(os, "get_blocking"):
            assert os.get_blocking(read_fd) is True

        os.write(write_fd, b"late input\n")
        os.close(write_fd)
        write_closed = True

        # Give any lingering reader thread a chance to consume the late bytes.
        time.sleep(0.02)
        assert piped_input.sys.stdin.read() == "late input\n"
    finally:
        if not write_closed:
            os.close(write_fd)
        read_file.close()


@pytest.mark.skipif(
    not hasattr(os, "set_blocking"), reason="os.set_blocking is POSIX-only"
)
def test_read_stdin_select_fallback_nonblocking_pipe_preserves_chunks(monkeypatch):
    """Select fallback on an already non-blocking pipe preserves mode and decoder state."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.2)

    def _unsupported_select(*_args, **_kwargs):
        raise OSError("select on pipe not supported")

    monkeypatch.setattr(piped_input.select, "select", _unsupported_select)

    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    emoji_bytes = "🚀".encode()

    def _writer():
        time.sleep(0.02)
        os.write(write_fd, b"hello " + emoji_bytes[:2])
        time.sleep(0.03)
        os.write(write_fd, emoji_bytes[2:] + b" world\n")
        os.close(write_fd)

    writer = threading.Thread(target=_writer)
    writer.start()
    try:
        result = piped_input.read_stdin()
        assert result == "hello 🚀 world\n"
        assert "\ufffd" not in result
        assert os.get_blocking(read_fd) is False
    finally:
        writer.join()
        read_file.close()


@pytest.mark.skipif(
    not hasattr(os, "set_blocking"), reason="os.set_blocking is POSIX-only"
)
def test_read_stdin_nonblocking_spurious_select_readability_respects_grace_period(
    monkeypatch, capsys
):
    """Spurious select readiness on an idle non-blocking pipe must still time out."""
    monkeypatch.setattr(piped_input, "_STDIN_PIPE_GRACE_PERIOD", 0.05)

    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    calls = 0

    def _spurious_select(rlist, _wlist, _xlist, _timeout=None):
        nonlocal calls
        calls += 1
        return (rlist, [], []) if calls == 1 else ([], [], [])

    monkeypatch.setattr(piped_input.select, "select", _spurious_select)

    try:
        assert piped_input.read_stdin() == ""
        assert calls >= 2
        assert "not waiting for it" in capsys.readouterr().err

        # If data arrives during the remaining grace period after a spurious wakeup,
        # _wait_for_fd_readable returns True and the loop retries to read it.
        calls = 0

        def _spurious_then_ready_select(rlist, _wlist, _xlist, _timeout=None):
            nonlocal calls
            calls += 1
            if calls == 2:
                os.write(write_fd, b"arrived\n")
                os.close(write_fd)
            return (rlist, [], [])

        monkeypatch.setattr(piped_input.select, "select", _spurious_then_ready_select)
        assert piped_input.read_stdin() == "arrived\n"
    finally:
        with contextlib.suppress(OSError):
            os.close(write_fd)
        read_file.close()


def test_read_stdin_error_and_timeout_propagation(monkeypatch):
    """OSErrors return cleanly while TimeoutError (e.g. SIGALRM) propagates."""
    read_fd, write_fd = os.pipe()
    read_file = os.fdopen(read_fd)
    monkeypatch.setattr(piped_input.sys, "stdin", read_file)

    try:
        # 1. TimeoutError from select() in read_stdin and _wait_for_fd_readable propagates
        def _timeout_select(*_args, **_kwargs):
            raise TimeoutError("alarm")

        monkeypatch.setattr(piped_input.select, "select", _timeout_select)
        with pytest.raises(TimeoutError):
            piped_input.read_stdin()
        with pytest.raises(TimeoutError):
            piped_input._wait_for_fd_readable(read_fd, 0.05)

        # 2. TimeoutError during select-fallback read propagates
        def _unsupported_select(*_args, **_kwargs):
            raise OSError("select unsupported")

        def _timeout_read(*_args, **_kwargs):
            raise TimeoutError("alarm")

        monkeypatch.setattr(piped_input.select, "select", _unsupported_select)
        monkeypatch.setattr(piped_input.os, "read", _timeout_read)
        with pytest.raises(TimeoutError):
            piped_input.read_stdin()

        # 3. OSError during select-fallback probe returns empty cleanly
        def _failing_read(*_args, **_kwargs):
            raise OSError("bad read")

        monkeypatch.setattr(piped_input.os, "read", _failing_read)
        assert piped_input.read_stdin() == ""

        # 4. Mid-stream OSError returns decoded prefix; mid-stream TimeoutError propagates
        monkeypatch.setattr(
            piped_input.select, "select", lambda rlist, _w, _x, _t=None: (rlist, [], [])
        )
        chunks_or_errors: list[bytes | Exception] = [b"partial ", OSError("read error")]

        def _seq_read(*_args, **_kwargs):
            item = chunks_or_errors.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(piped_input.os, "read", _seq_read)
        assert piped_input.read_stdin() == "partial "

        chunks_or_errors[:] = [b"partial ", TimeoutError("alarm")]
        with pytest.raises(TimeoutError):
            piped_input.read_stdin()
    finally:
        os.close(write_fd)
        read_file.close()


def test_read_stdin_says_when_it_keeps_waiting(monkeypatch, capsys):
    """A writer that pauses for long is waited for, visibly; a quick one is silent."""
    monkeypatch.setattr(piped_input, "_NOTICE_AFTER", 0.05)

    def read(pause: float) -> tuple[str, str]:
        read_fd, write_fd = os.pipe()
        os.write(write_fd, b"part1\n")

        def _writer():
            time.sleep(pause)
            os.write(write_fd, b"part2\n")
            os.close(write_fd)

        writer = threading.Thread(target=_writer)
        with os.fdopen(read_fd) as read_file:
            monkeypatch.setattr(piped_input.sys, "stdin", read_file)
            writer.start()
            try:
                return piped_input.read_stdin(), capsys.readouterr().err
            finally:
                writer.join()

    text, err = read(pause=0.3)
    assert text == "part1\npart2\n"
    assert err.count("Still reading piped input") == 1

    text, err = read(pause=0)
    assert text == "part1\npart2\n"
    assert err == ""


@pytest.mark.parametrize("bad_name", ["../bad-name", ".", "..", "foo/bar", "foo\\bar"])
def test_name_rejects_path_traversal(bad_name: str, runner: CliRunner):
    result = runner.invoke(
        cli.main,
        ["--name", bad_name, "--non-interactive", "hello"],
    )
    assert result.exit_code == 2
    assert "conversation name must be a single path component" in result.output


@pytest.mark.parametrize("bad_name", ["", " ", "   ", "\t"])
def test_name_defaults_to_random_for_empty_or_whitespace(
    monkeypatch, tmp_path: Path, bad_name: str, runner: CliRunner
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    logdir = tmp_path / "existing-conversation"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')

    selected_names: list[str] = []
    selected_logdirs: list[Path] = []

    def fake_get_logdir(name: str) -> Path:
        selected_names.append(name)
        return logdir

    def fake_chat(prompt_msgs, initial_msgs, chat_logdir, *args, **kwargs):
        selected_logdirs.append(chat_logdir)

    monkeypatch.setattr(cli, "get_logdir", fake_get_logdir)
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)

    result = runner.invoke(
        cli.main,
        ["--name", bad_name, "--non-interactive", "hello"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert "Traceback" not in result.output
    assert selected_names == ["random"]
    assert selected_logdirs == [logdir]


def test_name_empty_before_output_format(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """Regression: --name "" with later flags must still normalize to random."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    logdir = tmp_path / "existing-conversation"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')

    selected_names: list[str] = []
    selected_logdirs: list[Path] = []

    def fake_get_logdir(name: str) -> Path:
        selected_names.append(name)
        return logdir

    def fake_chat(prompt_msgs, initial_msgs, chat_logdir, *args, **kwargs):
        selected_logdirs.append(chat_logdir)

    monkeypatch.setattr(cli, "get_logdir", fake_get_logdir)
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)

    result = runner.invoke(
        cli.main,
        ["--name", "", "--output-format", "json", "--non-interactive", "hello"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert "Traceback" not in result.output
    assert selected_names == ["random"]
    assert selected_logdirs == [logdir]


@pytest.mark.parametrize("bad_model", ["openai/", "/gpt-4o", "/", "openrouter//gpt-4o"])
def test_model_rejects_empty_path_components(bad_model: str, runner: CliRunner):
    result = runner.invoke(cli.main, ["--model", bad_model, "--version"])

    assert result.exit_code == 2
    assert "Model path components cannot be empty" in result.output
    assert "Traceback" not in result.output


def test_model_allows_provider_owned_nested_model_path(runner: CliRunner):
    result = runner.invoke(
        cli.main,
        ["--model", "openrouter/anthropic/claude-sonnet-4-6", "--version"],
    )

    assert result.exit_code == 0, result.output
    assert __version__ in result.output


def test_model_allows_nested_path_through_validation_block(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """A valid nested-path model should pass the early validation block.

    Unlike test_model_allows_provider_owned_nested_model_path which uses
    --version and exits before the validation block runs, this test
    actually exercises the early validation code path.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    # Track that get_prompt was called (means validation passed)
    called: dict[str, bool] = {"get_prompt": False}

    def _fake_get_prompt(**kwargs):
        called["get_prompt"] = True
        return []

    monkeypatch.setattr("gptme.prompts.get_prompt", _fake_get_prompt)
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "chat", lambda *args, **kwargs: None
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main,
        [
            "--model",
            "openrouter/anthropic/claude-sonnet-4-6",
            "--non-interactive",
            "hello",
        ],
    )

    assert result.exit_code == 0, result.output
    assert called["get_prompt"], "execution should reach get_prompt (validation passed)"


def test_model_rejects_unknown_provider_before_context_cmd(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """--model with an unknown provider prefix should fail fast before running context_cmd."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(
        "gptme.prompts.get_prompt",
        lambda **kwargs: pytest.fail("get_prompt was called before model validation"),
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"),
        "chat",
        lambda *args, **kwargs: pytest.fail("chat ran"),
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main,
        ["--model", "badprovider/some-model", "--non-interactive", "hello"],
    )

    assert result.exit_code == 2, result.output
    assert "Unknown provider: badprovider" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("provider", ["local", "azure"])
def test_provider_without_default_model_asks_for_one(
    monkeypatch, tmp_path: Path, runner: CliRunner, provider: str
):
    """A bare provider name that has no default model ended in a traceback."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(
        "gptme.prompts.get_prompt",
        lambda **kwargs: pytest.fail("get_prompt was called before model validation"),
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(cli.main, ["-m", provider, "--non-interactive", "hello"])

    assert result.exit_code == 2, result.output
    assert f"gptme -m {provider}/your-model-name" in " ".join(result.output.split())


def test_model_rejects_unknown_bare_name_before_context_cmd(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """--model with an unresolvable bare name should fail fast before get_prompt().

    Regression: the early check only ran for slash-prefixed provider/model
    strings, so `gptme --model nosuch` paid the full workspace context_cmd
    cost (often looking like a hang) before init_model() rejected it.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr("gptme.llm.is_custom_provider", lambda name: False)
    monkeypatch.setattr(
        "gptme.prompts.get_prompt",
        lambda **kwargs: pytest.fail("get_prompt was called before model validation"),
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"),
        "chat",
        lambda *args, **kwargs: pytest.fail("chat ran"),
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main,
        ["--model", "definitely-not-a-model-7f83", "--non-interactive", "hello"],
    )

    assert result.exit_code == 2, result.output
    assert "Unknown model 'definitely-not-a-model-7f83'" in result.output
    assert "Traceback" not in result.output


def test_model_allows_bare_alias_through_validation_block(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """A resolvable bare alias should still reach get_prompt()."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr("gptme.llm.is_custom_provider", lambda name: False)
    monkeypatch.setattr(
        "gptme.llm.models.get_model",
        lambda model: SimpleNamespace(provider="openai", model=model),
    )

    called: dict[str, bool] = {"get_prompt": False}

    def _fake_get_prompt(**kwargs):
        called["get_prompt"] = True
        return []

    monkeypatch.setattr("gptme.prompts.get_prompt", _fake_get_prompt)
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "chat", lambda *args, **kwargs: None
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main,
        ["--model", "known-alias", "--non-interactive", "hello"],
    )

    assert result.exit_code == 0, result.output
    assert called["get_prompt"], "resolvable aliases must still reach get_prompt"


def test_model_validation_preserves_existing_conversation_alias(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """A saved alias may outlive the registry and must not block resuming."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    logdir = tmp_path / "existing-conversation"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')
    (logdir / "config.toml").write_text(
        f'[chat]\nmodel = "retired-alias"\ntool_format = "markdown"\n'
        f'workspace = "{tmp_path}"\n'
    )

    monkeypatch.setattr(cli, "get_logdir", lambda name: logdir)
    monkeypatch.setattr("gptme.llm.is_custom_provider", lambda name: False)
    monkeypatch.setattr(
        "gptme.llm.models.get_model",
        lambda model: pytest.fail("saved aliases must not be prevalidated on resume"),
    )
    monkeypatch.setattr(
        "gptme.prompts.get_prompt",
        lambda **kwargs: pytest.fail("get_prompt ran for an existing conversation"),
    )

    seen_models: list[str | None] = []

    def _fake_chat(*args, **kwargs):
        seen_models.append(args[4])

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", _fake_chat)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main,
        ["--name", "existing-conversation", "--non-interactive", "hello"],
        env={"GPTME_MODEL": ""},
    )

    assert result.exit_code == 0, result.output
    assert seen_models == ["retired-alias"]


def test_model_rejects_explicit_unknown_provider_on_existing_conversation(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """Resuming with an explicit slash-prefixed --model must still fail fast.

    The existing-conversation skip only protects saved aliases; passing
    `--model badprovider/x` on the command line used to (and must still)
    raise UsageError before chat()/init_model().
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    logdir = tmp_path / "existing-conversation"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')
    (logdir / "config.toml").write_text(
        f'[chat]\nmodel = "retired-alias"\ntool_format = "markdown"\n'
        f'workspace = "{tmp_path}"\n'
    )

    monkeypatch.setattr(cli, "get_logdir", lambda name: logdir)
    monkeypatch.setattr(
        "gptme.prompts.get_prompt",
        lambda **kwargs: pytest.fail("get_prompt was called before model validation"),
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"),
        "chat",
        lambda *args, **kwargs: pytest.fail("chat ran"),
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main,
        [
            "--name",
            "existing-conversation",
            "--model",
            "badprovider/some-model",
            "--non-interactive",
            "hello",
        ],
    )

    assert result.exit_code == 2, result.output
    assert "Unknown provider: badprovider" in result.output
    assert "Traceback" not in result.output


def test_model_rejects_explicit_unknown_bare_name_on_existing_conversation(
    monkeypatch, tmp_path: Path, runner: CliRunner
):
    """Resuming with an explicit unknown bare --model must still fail fast."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    logdir = tmp_path / "existing-conversation"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')
    (logdir / "config.toml").write_text(
        f'[chat]\nmodel = "retired-alias"\ntool_format = "markdown"\n'
        f'workspace = "{tmp_path}"\n'
    )

    monkeypatch.setattr(cli, "get_logdir", lambda name: logdir)
    monkeypatch.setattr("gptme.llm.is_custom_provider", lambda name: False)
    monkeypatch.setattr(
        "gptme.prompts.get_prompt",
        lambda **kwargs: pytest.fail("get_prompt was called before model validation"),
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"),
        "chat",
        lambda *args, **kwargs: pytest.fail("chat ran"),
    )
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(
        cli.main,
        [
            "--name",
            "existing-conversation",
            "--model",
            "definitely-not-a-model-7f83",
            "--non-interactive",
            "hello",
        ],
    )

    assert result.exit_code == 2, result.output
    assert "Unknown model 'definitely-not-a-model-7f83'" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("bad_name", "expected_message"),
    [
        (" leading", "conversation name cannot start or end with whitespace"),
        ("trailing ", "conversation name cannot start or end with whitespace"),
        (" leading-trailing ", "conversation name cannot start or end with whitespace"),
        ("foo\tbar", "conversation name cannot contain control characters"),
        ("foo\nbar", "conversation name cannot contain control characters"),
    ],
)
def test_name_rejects_control_characters_and_edge_whitespace(
    bad_name: str, expected_message: str, runner: CliRunner
):
    result = runner.invoke(
        cli.main,
        ["--name", bad_name, "--non-interactive", "hello"],
    )
    assert result.exit_code == 2
    assert expected_message in result.output


def test_command_fork_rejects_path_traversal(runner: CliRunner, runid: int, name: str):
    escape_name = f"../escape-{runid}"
    escape_path = cli.get_logs_dir().parent / f"escape-{runid}"

    result = runner.invoke(
        cli.main,
        ["--name", name, "--non-interactive", f"/fork {escape_name}"],
    )

    assert result.exit_code == 0
    assert "conversation name must be a single path component" in result.output
    assert not escape_path.exists()


def test_get_logdir_resume_named_conversation_prefers_explicit_name(runid: int):
    target_dir = _write_conversation(f"resume-target-{runid}", content="target")
    recent_dir = _write_conversation(f"resume-recent-{runid}", content="recent")
    os.utime(target_dir / "conversation.jsonl", (1, 1))
    os.utime(recent_dir / "conversation.jsonl", (2, 2))

    assert cli.get_logdir_resume(f"resume-target-{runid}") == target_dir


def test_resume_named_missing_conversation_does_not_fallback_to_latest(
    runner: CliRunner, runid: int
):
    _write_conversation(f"resume-recent-{runid}", content="recent")
    missing = f"resume-missing-{runid}"

    result = runner.invoke(
        cli.main,
        ["--resume", "--name", missing, "--non-interactive"],
    )

    assert result.exit_code == 2
    assert f"No conversation named '{missing}' to resume" in result.output


def test_get_logdir_resume_named_conversation_skips_conversation_scan(
    monkeypatch, runid: int
):
    conv_id = f"resume-fast-{runid}"
    conv_dir = _write_conversation(conv_id, content="fast")

    def fail_get_user_conversations(*args, **kwargs):
        raise AssertionError("named resume should not scan conversation metadata")

    monkeypatch.setattr(
        "gptme.logmanager.get_user_conversations", fail_get_user_conversations
    )

    assert cli.get_logdir_resume(conv_id) == conv_dir


@pytest.mark.parametrize(
    "prefix",
    [b"not json\n", b"\xff\n", b"[]\n", b'{"role":"system"}\n'],
)
def test_resume_turn_scan_skips_invalid_or_non_turn_rows(
    tmp_path: Path, prefix: bytes
) -> None:
    log_file = tmp_path / "conversation.jsonl"
    content = prefix + b'{"role":"user","content":"hello"}\n'
    log_file.write_bytes(content)

    assert cli._has_conversation_turn(log_file)
    assert log_file.read_bytes() == content


@pytest.mark.parametrize("path_kind", ["missing", "directory"])
def test_resume_turn_scan_handles_unreadable_log(
    tmp_path: Path, path_kind: str
) -> None:
    log_file = tmp_path / "conversation.jsonl"
    if path_kind == "directory":
        log_file.mkdir()

    assert not cli._has_conversation_turn(log_file)
    assert log_file.is_dir() if path_kind == "directory" else not log_file.exists()


@pytest.mark.parametrize("workspace_scoped", [False, True])
def test_get_logdir_resume_skips_startup_stubs(
    tmp_path: Path, runid: int, workspace_scoped: bool
) -> None:
    workspace = tmp_path / "workspace"
    real = _write_conversation(f"resume-real-{runid}", workspace=workspace)
    stub = _write_conversation(f"resume-stub-{runid}", workspace=workspace)
    stub_file = stub / "conversation.jsonl"
    stub_file.write_text(
        json.dumps({"role": "system", "content": "You are an assistant."})
        + "\n"
        + json.dumps({"role": "system", "content": "error: missing API key"})
        + "\n"
    )
    os.utime(real / "conversation.jsonl", (1, 1))
    os.utime(stub_file, (2, 2))
    before = stub_file.read_bytes()

    assert (
        cli.get_logdir_resume(workspace=workspace if workspace_scoped else None) == real
    )
    # Keep diagnostic evidence and explicit recovery of failed startups.
    assert cli.get_logdir_resume(stub.name) == stub
    assert stub_file.read_bytes() == before


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_get_logdir_resume_keeps_turn_before_large_system_message(
    runid: int, role: str
) -> None:
    real = _write_conversation(f"resume-large-{runid}")
    log_file = real / "conversation.jsonl"
    log_file.write_text(
        json.dumps({"role": role, "content": ""})
        + "\n"
        + json.dumps({"role": "system", "content": "context " * 2000})
        + "\n"
    )

    assert cli.get_logdir_resume() == real


@pytest.mark.parametrize("workspace_scoped", [False, True])
def test_get_logdir_resume_only_startup_stubs_errors(
    tmp_path: Path, runid: int, workspace_scoped: bool
) -> None:
    workspace = tmp_path / "workspace"
    stub = _write_conversation(f"resume-only-stub-{runid}", workspace=workspace)
    (stub / "conversation.jsonl").write_text(
        json.dumps({"role": "system", "content": 'Quoted roles: "user", "assistant"'})
        + "\n"
    )

    with pytest.raises(ValueError, match="No previous conversations to resume"):
        cli.get_logdir_resume(workspace=workspace if workspace_scoped else None)
    assert cli.get_logdir_resume(stub.name) == stub


def test_get_logdir_resume_random_filters_by_workspace(tmp_path: Path, runid: int):
    workspace_a = tmp_path / "workspace-a"
    workspace_b = tmp_path / "workspace-b"

    older_match = _write_conversation(
        f"resume-a-older-{runid}", content="older", workspace=workspace_a
    )
    newest_other = _write_conversation(
        f"resume-b-newest-{runid}", content="other", workspace=workspace_b
    )
    newest_match = _write_conversation(
        f"resume-a-newest-{runid}", content="newest", workspace=workspace_a
    )

    os.utime(older_match / "conversation.jsonl", (1, 1))
    os.utime(newest_match / "conversation.jsonl", (2, 2))
    os.utime(newest_other / "conversation.jsonl", (3, 3))

    assert cli.get_logdir_resume(workspace=workspace_a) == newest_match


def test_get_logdir_resume_random_workspace_without_match_errors(
    tmp_path: Path, runid: int
):
    workspace_a = tmp_path / "workspace-a"
    workspace_b = tmp_path / "workspace-b"

    _write_conversation(
        f"resume-b-only-{runid}", content="other", workspace=workspace_b
    )

    with pytest.raises(
        ValueError,
        match=f"No previous conversations to resume for workspace '{workspace_a.resolve()}'",
    ):
        cli.get_logdir_resume(workspace=workspace_a)


def test_resume_with_workspace_uses_matching_conversation(
    monkeypatch, runner: CliRunner, tmp_path: Path, runid: int
):
    workspace_a = tmp_path / "workspace-a"
    workspace_b = tmp_path / "workspace-b"

    target = _write_conversation(
        f"resume-workspace-target-{runid}", content="target", workspace=workspace_a
    )
    newer_other = _write_conversation(
        f"resume-workspace-other-{runid}", content="other", workspace=workspace_b
    )
    os.utime(target / "conversation.jsonl", (1, 1))
    os.utime(newer_other / "conversation.jsonl", (2, 2))

    selected_logdirs: list[Path] = []

    def fake_chat(prompt_msgs, initial_msgs, logdir, *args, **kwargs):
        selected_logdirs.append(logdir)

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)

    result = runner.invoke(
        cli.main,
        ["--resume", "--workspace", str(workspace_a), "--non-interactive"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert selected_logdirs == [target]


def test_resume_without_explicit_workspace_uses_cwd(
    monkeypatch, runner: CliRunner, tmp_path: Path, runid: int
):
    workspace_a = tmp_path / "workspace-a"
    workspace_b = tmp_path / "workspace-b"

    target = _write_conversation(
        f"resume-cwd-target-{runid}", content="target", workspace=workspace_a
    )
    newer_other = _write_conversation(
        f"resume-cwd-other-{runid}", content="other", workspace=workspace_b
    )
    os.utime(target / "conversation.jsonl", (1, 1))
    os.utime(newer_other / "conversation.jsonl", (2, 2))

    selected_logdirs: list[Path] = []

    def fake_chat(prompt_msgs, initial_msgs, logdir, *args, **kwargs):
        selected_logdirs.append(logdir)

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr(cli.Path, "cwd", classmethod(lambda cls: workspace_a))

    result = runner.invoke(
        cli.main,
        ["--resume", "--non-interactive"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert selected_logdirs == [target]


def test_resume_with_log_workspace_uses_global_latest(
    monkeypatch, runner: CliRunner, tmp_path: Path, runid: int
):
    workspace_a = tmp_path / "workspace-a"
    workspace_b = tmp_path / "workspace-b"

    older_target = _write_conversation(
        f"resume-log-target-{runid}", content="target", workspace=workspace_a
    )
    newest_other = _write_conversation(
        f"resume-log-other-{runid}", content="other", workspace=workspace_b
    )
    now = time.time()
    os.utime(older_target / "conversation.jsonl", (now, now))
    os.utime(newest_other / "conversation.jsonl", (now + 1, now + 1))

    selected_logdirs: list[Path] = []

    def fake_chat(prompt_msgs, initial_msgs, logdir, *args, **kwargs):
        selected_logdirs.append(logdir)

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr(cli.Path, "cwd", classmethod(lambda cls: workspace_a))

    result = runner.invoke(
        cli.main,
        ["--resume", "--workspace", "@log", "--non-interactive"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert selected_logdirs == [newest_other]


def test_workspace_tilde_path_is_expanded(monkeypatch, tmp_path: Path):
    home = tmp_path / "home"
    workspace = home / "workspace"
    workspace.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(home))

    result = cli.WorkspacePath().convert("~/workspace", None, None)

    assert result == str(workspace.resolve())


def test_missing_custom_tool_path_is_reported_as_usage_error(
    runner: CliRunner, tmp_path: Path
):
    missing_tool = tmp_path / "missing_tool.py"

    result = runner.invoke(
        cli.main,
        [
            "--non-interactive",
            "--name",
            "missing-custom-tool",
            "-t",
            str(missing_tool),
            "hello",
        ],
    )

    assert result.exit_code == 2
    assert "Tool" in result.output
    assert str(missing_tool) in result.output
    assert "Traceback" not in result.output


def test_missing_explicit_path_prompt_is_reported_as_usage_error(
    runner: CliRunner, tmp_path: Path
):
    missing_path = tmp_path / "missing-prompt.txt"
    result = runner.invoke(
        cli.main,
        [
            "--non-interactive",
            "--name",
            "missing-explicit-path-prompt",
            str(missing_path),
        ],
    )

    assert result.exit_code == 2
    assert "explicit local path" in result.output
    assert str(missing_path) in result.output
    assert "Traceback" not in result.output


def test_malformed_output_schema_is_reported_as_usage_error(runner: CliRunner):
    result = runner.invoke(
        cli.main,
        [
            "--non-interactive",
            "--name",
            "malformed-output-schema",
            "--output-schema",
            "notamodule",  # missing ':ClassName'
            "hello",
        ],
    )

    assert result.exit_code == 2
    assert "--output-schema" in result.output
    assert "notamodule" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "schema",
    [
        "gptme.message:NoSuchClass",  # real module, missing class
        ":ClassName",  # empty module name
        "invalid/path:ClassName",  # invalid module name
    ],
)
def test_unloadable_output_schema_is_reported_as_usage_error(
    runner: CliRunner, schema: str
):
    result = runner.invoke(
        cli.main,
        [
            "--non-interactive",
            "--name",
            "unloadable-output-schema",
            "--output-schema",
            schema,
            "hello",
        ],
    )

    assert result.exit_code == 2
    assert "--output-schema" in result.output
    assert schema in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "prompts",
    [
        ["MISSING_PATH", "hello"],
        ["hello", "MISSING_PATH"],
    ],
)
def test_missing_explicit_path_prompt_with_other_prompt_is_usage_error(
    runner: CliRunner, tmp_path: Path, prompts: list[str]
):
    missing_path = tmp_path / "missing-prompt.txt"
    argv = [
        "--non-interactive",
        "--name",
        "missing-explicit-path-plus-prompt",
    ]
    argv.extend(
        str(missing_path) if prompt == "MISSING_PATH" else prompt for prompt in prompts
    )

    result = runner.invoke(cli.main, argv)

    assert result.exit_code == 2
    assert "explicit local path" in result.output
    assert str(missing_path) in result.output
    assert "Traceback" not in result.output


def test_empty_model_is_usage_error(runner: CliRunner, runid: int):
    # --model "" should be caught at parse time by the click callback,
    # producing a clean BadParameter error (not a late ValueError).
    result = runner.invoke(
        cli.main,
        [
            "--non-interactive",
            "--name",
            f"test-empty-model-{runid}",
            "--model",
            "",
            "hello",
        ],
    )

    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "empty" in result.output.lower()


def test_whitespace_model_is_usage_error(runner: CliRunner, runid: int):
    # --model "  " should also be caught at parse time, same as empty string.
    result = runner.invoke(
        cli.main,
        [
            "--non-interactive",
            "--name",
            f"test-whitespace-model-{runid}",
            "--model",
            "   ",
            "hello",
        ],
    )

    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "empty" in result.output.lower()


def test_unknown_agent_profile_stays_off_stdout_in_json_mode():
    # Click < 8.2 defaults to mix_stderr=True; Click 8.2 removed that kwarg
    # and separates streams by default. Use try/except to handle both.
    try:
        runner = CliRunner(mix_stderr=False)  # type: ignore[call-arg]
    except TypeError:
        runner = CliRunner()
    result = runner.invoke(
        cli.main,
        [
            "--non-interactive",
            "--output-format",
            "json",
            "--agent-profile",
            "definitely-missing-profile",
            "hello",
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert (
        result.stdout == ""
    )  # stdout clean — no profile error leaking into JSON stream
    assert "Invalid value for '--agent-profile'" in result.stderr
    assert "gptme-util profile list" in result.stderr


def test_noninteractive_missing_prompt_does_not_leave_orphan_logdir(
    monkeypatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    runner = CliRunner()

    named = runner.invoke(
        cli.main,
        ["--non-interactive", "--name", "missing-prompt"],
        input="",
    )
    assert named.exit_code != 0
    assert not (cli.get_logs_dir() / "missing-prompt").exists()

    random = runner.invoke(cli.main, ["--non-interactive"], input="")
    assert random.exit_code != 0
    logs_dir = cli.get_logs_dir()
    assert not logs_dir.exists() or not any(logs_dir.iterdir())


def test_noninteractive_whitespace_only_prompt_rejected(monkeypatch, tmp_path: Path):
    """Whitespace-only prompts should be treated as missing, not sent to the LLM."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    runner = CliRunner()

    for whitespace_prompt in ["   ", "\t", "\n", "  \t  "]:
        result = runner.invoke(
            cli.main,
            ["--non-interactive", "--name", "ws-prompt", whitespace_prompt],
            input="",
        )
        assert result.exit_code != 0, (
            f"Expected non-zero exit for whitespace prompt {whitespace_prompt!r}"
        )
        assert not (cli.get_logs_dir() / "ws-prompt").exists(), (
            f"Orphan logdir created for whitespace prompt {whitespace_prompt!r}"
        )


def test_should_print_resume_hint_requires_nonempty_conversation_log(tmp_path: Path):
    logdir = tmp_path / "resume-hint"
    logdir.mkdir()

    assert not cli._should_print_resume_hint(logdir, "text")

    log_file = logdir / "conversation.jsonl"
    log_file.write_text("")
    assert not cli._should_print_resume_hint(logdir, "text")

    log_file.write_text('{"role":"user","content":"hello"}\n')
    assert cli._should_print_resume_hint(logdir, "text")


def test_should_print_resume_hint_is_disabled_for_json_output(tmp_path: Path):
    logdir = tmp_path / "json-output"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')

    assert not cli._should_print_resume_hint(logdir, "json")


def test_format_resume_hint_shell_quotes_space_containing_name():
    assert cli._format_resume_hint("foo bar") == "gptme --name 'foo bar'"


def test_format_fatal_error_drops_keyerror_quotes():
    msg = "Environment variable ANTHROPIC_API_KEY not set"
    assert str(KeyError(msg)) != msg  # the quoting being worked around
    assert cli._format_fatal_error(KeyError(msg)) == msg
    assert cli._format_fatal_error(RuntimeError(msg)) == msg
    assert cli._format_fatal_error(KeyError(1, 2)) == str(KeyError(1, 2))


def test_fatal_keyerror_output_strips_repr_quotes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runner: CliRunner
) -> None:
    """KeyError from chat() must reach the user without repr-style single quotes."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    # GPTME_LOGS_HOME takes precedence over XDG_DATA_HOME, so an inherited value
    # would send the conversation log outside tmp_path and fail the lookup below
    # even when quote stripping works.
    monkeypatch.delenv("GPTME_LOGS_HOME", raising=False)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    msg = "Environment variable ANTHROPIC_API_KEY not set"
    calls: list[tuple[Any, ...]] = []

    def _raise_keyerror(*args: Any, **kwargs: Any):
        calls.append(args)
        raise KeyError(msg)

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", _raise_keyerror)

    result = runner.invoke(cli.main, ["--non-interactive", "hello"])

    # The stub must actually be reached; otherwise an unrelated early KeyError
    # carrying the same message would satisfy every assertion below vacuously.
    assert calls, "stubbed gptme.chat.chat was never called"
    assert result.exit_code != 0
    # The plain message must appear; repr-style quotes must not (stdout path)
    assert msg in result.output
    assert f"'{msg}'" not in result.output

    # The conversation.jsonl error event must also strip repr-style quotes
    jsonl_files = list((tmp_path / "data").glob("**/conversation.jsonl"))
    assert jsonl_files, "conversation.jsonl not written by non-interactive error path"
    events = [
        json.loads(line)
        for line in jsonl_files[0].read_text().splitlines()
        if line.strip()
    ]
    error_events = [e for e in events if e.get("metadata", {}).get("error")]
    assert error_events, "No error event written to conversation.jsonl"
    assert msg in error_events[0]["content"]
    assert f"'{msg}'" not in error_events[0]["content"]


def test_command_exit(args: list[str], runner: CliRunner):
    args.append("/exit")
    result = runner.invoke(cli.main, args)
    assert "/exit" in result.output
    assert "Missing dependency" not in result.output
    assert result.exit_code == 0


def test_command_help(args: list[str], runner: CliRunner):
    args.append("/help")
    result = runner.invoke(cli.main, args)
    assert "/help" in result.output
    assert result.exit_code == 0


def test_command_tokens(args: list[str], runner: CliRunner):
    args.append("/tokens")
    result = runner.invoke(cli.main, args)
    assert "/tokens" in result.output
    # When no LLM calls have been made, shows "No cost data available"
    # When data exists, shows "Tokens:" - either is valid
    assert "Tokens:" in result.output or "No cost data available" in result.output
    assert result.exit_code == 0


def test_command_context(args: list[str], runner: CliRunner):
    args.append("/context")
    result = runner.invoke(cli.main, args)
    assert "/context" in result.output
    assert "Token Usage by Role:" in result.output
    assert "Retained log estimate:" in result.output
    assert result.exit_code == 0


@pytest.mark.slow
def test_command_log(args: list[str], runner: CliRunner):
    args.append("/log")
    result = runner.invoke(cli.main, args)
    assert "/log" in result.output
    assert result.exit_code == 0


def test_command_tools(args: list[str], runner: CliRunner):
    args.append("/tools")
    result = runner.invoke(cli.main, args)
    assert "/tools" in result.output
    assert result.exit_code == 0


def test_command_doctor(args: list[str], runner: CliRunner):
    args.append("/doctor")
    result = runner.invoke(cli.main, args)
    # The /doctor command runs diagnostics and outputs results
    # Check for expected output elements from the doctor command
    # Note: Exit code may be non-zero if there are warnings/errors in diagnostics
    output_lower = result.output.lower()
    assert any(
        term in output_lower
        for term in ["config", "api key", "tool", "doctor", "diagnostics"]
    ), f"Expected diagnostic output, got: {result.output[:500]}"


@pytest.mark.slow
@pytest.mark.requires_api
def test_command_summarize(args: list[str], runner: CliRunner, monkeypatch):
    # tests the /summarize command, with the model in MODEL
    monkeypatch.setenv("LLM_API_TIMEOUT", "300")
    args.append("/summarize")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0


def test_command_fork(args: list[str], runner: CliRunner, name: str):
    # tests the /fork command
    name += "-fork"
    args.append(f"/fork {name}")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0


def test_command_rename(args: list[str], runner: CliRunner, name: str):
    # tests the /rename command
    name += "-rename"
    args.append(f"/rename {name}")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0


@pytest.mark.requires_api
def test_command_rename_auto(args: list[str], runner: CliRunner, name: str):
    # test with "auto" name
    args.append("/rename auto")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0, (result.output, result.exception)


@pytest.mark.slow
def test_fileblock(args: list[str], runner: CliRunner):
    args_orig = args.copy()

    # tests saving with a ```filename.txt block
    tooluse = ToolUse("save", ["hello.py"], "print('hello')")
    args.append(f"/impersonate {tooluse.to_output()}")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0

    # read the file
    with open("hello.py", encoding="utf-8") as f:
        content = f.read()
    assert content == "print('hello')\n"

    # test append
    args = args_orig.copy()
    tooluse = ToolUse("append", ["hello.py"], "print('world')")
    args.append(f"/impersonate {tooluse.to_output()}")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0

    # read the file
    with open("hello.py", encoding="utf-8") as f:
        content = f.read()
    assert content == "print('hello')\nprint('world')\n"

    # test write file to directory that doesn't exist
    tooluse = ToolUse("save", ["hello/hello.py"], 'print("hello")')
    args = args_orig.copy()
    args.append(f"/impersonate {tooluse.to_output()}")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0

    # test patch on file in directory
    patch = '<<<<<<< ORIGINAL\nprint("hello")\n=======\nprint("hello world")\n>>>>>>> UPDATED'
    tooluse = ToolUse("patch", ["hello/hello.py"], patch)
    args = args_orig.copy()
    args.append(f"/impersonate {tooluse.to_output()}")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0

    # read the file
    with open("hello/hello.py", encoding="utf-8") as f:
        content = f.read()
    assert content == 'print("hello world")\n'


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_shell(args: list[str], runner: CliRunner):
    args.append("/shell echo 'yes'")
    result = runner.invoke(cli.main, args)
    output = result.output.split("System")[-1]
    # Only the echoed command (`echo 'yes'`) remains after the last "System"
    # split; the streamed stdout is no longer replayed in the final message.
    assert output.count("yes") == 1, result.output
    assert result.exit_code == 0


def test_shell_file(args: list[str], runner: CliRunner):
    # test running the shell tool with a filename
    # make sure we don't accidentally expand the filename and include it in the shell command
    # create new file with contents
    tmp_path = tempfile.mktemp()
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write("yes")
    args.append(f"/shell cat {tmp_path}")
    result = runner.invoke(cli.main, args)
    assert result.exit_code == 0
    # "yes" should appear in output (from cat stdout)
    assert "yes" in result.output, f"Expected 'yes' in output: {result.output}"
    # Captured shell output is rendered once. A second occurrence means the final
    # tool-result message replayed output that was already streamed.
    yes_count = result.output.count("yes")
    assert yes_count == 1, (
        f"Expected one 'yes' occurrence from stdout, got {yes_count}: {result.output}"
    )


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _strip_ansi(text: str) -> str:
    """Drop ANSI escape sequences so substring assertions see the rendered text."""
    return _ANSI_RE.sub("", text)


@pytest.mark.slow
def test_python(args: list[str], runner: CliRunner):
    args.append("/py print('yes')")
    result = runner.invoke(cli.main, args)
    assert "yes\n" in result.output
    assert result.exit_code == 0


@pytest.mark.slow
def test_python_error(args: list[str], runner: CliRunner):
    args.append("/py raise Exception('yes')")
    result = runner.invoke(cli.main, args)
    # IPython streams its own traceback during run_cell, so the failure reaches
    # the user as a colored `Exception: yes` line. Strip ANSI before asserting:
    # the escape codes sit between the class name and the message, so a raw
    # substring check would fail on output the user can plainly read.
    assert "Exception: yes" in _strip_ansi(result.output)
    assert result.exit_code == 0


_block_sh = """function test() {
    echo "start"  # start

    echo "after empty line"
}
"""
_block_py = """def test():
    print("start")  # start

    print("after empty line")
"""
blocks = {"ipython": _block_py, "sh": _block_sh}


@pytest.mark.slow
@pytest.mark.parametrize("lang", blocks.keys())
def test_block(args: list[str], lang: str, runner: CliRunner):
    # tests that shell codeblocks are formatted correctly such that whitespace and newlines are preserved
    code = blocks[lang]
    code = f"""```{lang}
{code.strip()}
```"""
    assert "'" not in code

    args.append(f"/impersonate {code}")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    output = result.output
    print(f"output: {output}\nEND")
    # check everything after the second '# start'
    # (get not the user impersonation command, but the assistant message and everything after)
    output = output.split("# start", 2)[-1]
    printcmd = "print" if lang == "ipython" else "echo"
    assert f"\n\n    {printcmd}" in output
    assert result.exit_code == 0


@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.skipif(
    os.environ.get("MODEL") == "openai/gpt-4o-mini", reason="unreliable for gpt-4o-mini"
)
def test_generate_primes(args: list[str], runner: CliRunner):
    args.append("compute the first 10 prime numbers using ipython")
    result = runner.invoke(cli.main, args)
    # check that the 9th and 10th prime is present
    assert "23" in result.output
    assert "29" in result.output
    assert result.exit_code == 0


def test_stdin(args: list[str], runner: CliRunner):
    args.append("/exit")
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args, input="hello")
    assert "```stdin\nhello\n```" in result.output
    assert result.exit_code == 0


def test_group_prompt_args_preserves_markdown_list() -> None:
    prompt = "Investigate this item:\n\n- **Repo**: gptme/gptme\n- **PR**: #123"

    assert cli._group_prompt_args((prompt,)) == [prompt]


def test_group_prompt_args_splits_standalone_separator() -> None:
    assert cli._group_prompt_args(("first", "-", "second")) == ["first", "second"]


def test_group_prompt_args_preserves_lone_separator() -> None:
    assert cli._group_prompt_args(("-",)) == ["-"]


def test_cli_preserves_lone_separator_prompt(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    received_prompts: list[Message] = []

    def fake_chat(prompt_msgs, *args, **kwargs):
        received_prompts.extend(prompt_msgs)

    monkeypatch.setattr("gptme.prompts.get_prompt", lambda **kwargs: [])
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(cli.main, ["--non-interactive", "-"])

    assert result.exit_code == 0, result.output
    assert received_prompts == [Message("user", "-")]


def test_cli_lone_separator_prepends_to_piped_stdin(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    """A lone `-` stays the first prompt when stdin is also piped.

    This is the pre-#3502 behaviour, restored deliberately: `-` is documented
    only as the chained-prompt separator, never as a read-stdin marker, so a
    sole `-` has always been passed through as a literal prompt and stdin
    appended to it. Pinned here because the piped path is where the difference
    is observable at all.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    received_prompts: list[Message] = []

    def fake_chat(prompt_msgs, *args, **kwargs):
        received_prompts.extend(prompt_msgs)

    monkeypatch.setattr("gptme.prompts.get_prompt", lambda **kwargs: [])
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    result = runner.invoke(cli.main, ["--non-interactive", "-"], input="hello\n")

    assert result.exit_code == 0, result.output
    assert len(received_prompts) == 1
    content = received_prompts[0].content
    assert content.startswith("-\n\n")
    assert "hello" in content


@pytest.mark.parametrize("name", ["Screenshot 2026-12-25 at 10.11.12.png", "my dir"])
def test_attached_name_with_spaces_stays_whole(tmp_path, monkeypatch, name) -> None:
    """The shell passes such a name as one argument; it must still be attached."""
    from gptme.util.context import _find_potential_paths

    monkeypatch.chdir(tmp_path)
    path = tmp_path / name
    path.mkdir() if name == "my dir" else path.write_bytes(b"x")

    for arg in (f"@{name}", f"@{path}"):
        [prompt] = cli._group_prompt_args(("what is this?", arg))
        assert _find_potential_paths(prompt, auto_include=False) == [arg[1:]]


@pytest.mark.parametrize(
    "arg",
    ["@notes.txt", "@bob look at this", "`@my notes.txt`", "my notes.txt", "@~x y"],
)
def test_other_arguments_are_not_quoted(tmp_path, monkeypatch, arg) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("notes.txt", "my notes.txt"):
        (tmp_path / name).write_text("x")

    assert cli._group_prompt_args((arg,)) == [arg]


def test_attached_name_with_spaces_is_looked_up_in_the_workspace(
    tmp_path, monkeypatch, runner: CliRunner
) -> None:
    """With -w, the name is relative to the workspace, not to where gptme started."""
    workspace = tmp_path / "proj"
    workspace.mkdir()
    (workspace / "my notes.txt").write_text("x")
    Path("only here.txt").write_text(
        "x", encoding="utf-8"
    )  # the runner starts in its own directory
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    prompts: list[str] = []

    def fake_chat(prompt_msgs, *args, **kwargs):
        prompts.extend(msg.content for msg in prompt_msgs)

    monkeypatch.setattr("gptme.prompts.get_prompt", lambda **kwargs: [])
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)
    args = ["--non-interactive", "-w", str(workspace), "hi"]
    result = runner.invoke(cli.main, [*args, "@my notes.txt", "@only here.txt"])

    assert result.exit_code == 0, result.output
    assert prompts == ["hi\n\n`@my notes.txt`\n\n@only here.txt"]


def test_attached_name_with_spaces_uses_the_saved_workspace_on_resume(
    tmp_path, monkeypatch, runner: CliRunner
) -> None:
    """Continuing a named conversation from another folder looks in its workspace.

    The runner starts in its own directory, which is not the workspace.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "my notes.txt").write_text("x")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("GPTME_LOGS_HOME", raising=False)
    prompts: list[str] = []

    def fake_chat(prompt_msgs, *args, **kwargs):
        prompts.extend(msg.content for msg in prompt_msgs)

    monkeypatch.setattr("gptme.prompts.get_prompt", lambda **kwargs: [])
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)
    args = ["--non-interactive", "--name", "reop"]
    first = runner.invoke(cli.main, [*args, "-w", str(workspace), "hi"])
    assert first.exit_code == 0, first.output
    prompts.clear()
    result = runner.invoke(cli.main, [*args, "@my notes.txt"])

    assert result.exit_code == 0, result.output
    assert prompts == ["`@my notes.txt`"]


def test_group_prompt_args_joins_non_separator_arguments() -> None:
    assert cli._group_prompt_args(("first", "second")) == ["first\n\nsecond"]


# Flaky, seems to not always get "User:" outputted?
@pytest.mark.xfail(strict=False)
@pytest.mark.slow
@pytest.mark.requires_api
def test_chain(args: list[str], runner: CliRunner):
    """tests that the "-" argument works to chain commands, executing after the agent has exhausted the previous command"""
    # first command needs to be something requiring two tools, so we can check both are ran before the next chained command
    args.append(
        "we are testing, follow instructions carefully without extra steps. write a test.txt file with the save tool"
    )
    args.append("-")
    args.append("patch it to contain emojis")
    args.append("-")
    args.append("read the contents")
    args.extend(["--tool-format", "markdown"])
    args.extend(["--tools", "save,patch,shell"])
    result = runner.invoke(cli.main, args)
    print(result.output)
    # check that outputs came in expected order
    user1_loc = result.output.index("User:")
    user2_loc = result.output.index("User:", user1_loc + 1)
    user3_loc = result.output.index("User:", user2_loc + 1)
    save_loc = result.output.index("```save")
    patch_loc = result.output.index("```patch")
    print_loc = result.output.rindex("cat test.txt")
    print(
        f"{user1_loc=} {save_loc=} {user2_loc=} {patch_loc=} {user3_loc=} {print_loc=}"
    )
    assert user1_loc < save_loc
    assert save_loc < user2_loc
    assert user2_loc < patch_loc
    assert patch_loc < user3_loc
    assert user3_loc < print_loc
    assert result.exit_code == 0


# TODO: move elsewhere
@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.xdist_group("tmux_new_session")
def test_tmux(args: list[str], runner: CliRunner, cleanup_tmux_sessions):
    """
    $ gptme '/impersonate lets find out the current load
    ```tmux
    new-session top
    ```'
    """
    args.append(
        "/impersonate lets find out the current load\n```tmux\nnew-session top\n```"
    )
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    assert "%CPU" in result.output
    assert result.exit_code == 0


# TODO: move elsewhere
@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.flaky(retries=2, delay=5)
@pytest.mark.skipif(
    os.environ.get("MODEL") in ["openai/gpt-4o-mini", "anthropic/claude-haiku-4-5"],
    reason="unreliable/slow for gpt-4o-mini and claude-haiku-4-5",
)
def test_subagent(args: list[str], runner: CliRunner):
    # f14: 377
    # f15: 610
    # f16: 987
    args.extend(["--tools", "ipython,subagent"])
    args.extend(
        [
            "We are in a test. Use the subagent tool to compute `fib(15)`, where `fib(1) = 1` and `fib(2) = 1`.",
            "-",
            "Answer with the value.",
        ]
    )
    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)
    print(result.output)

    # apparently this is not obviously 610
    accepteds = ["377", "610"]
    assert any(accepted in result.output for accepted in accepteds), (
        f"Accepteds '{accepteds}' not in output: {result.output}"
    )
    assert any(
        accepted in "```".join(result.output.split("```")) for accepted in accepteds
    ), "more complex case, not sure if needed"


@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.skipif(
    gptme.tools.browser.browser is None,
    reason="no browser tool available",
)
def test_url(args: list[str], runner: CliRunner):
    args.append("Who is the CEO of https://superuserlabs.org?")
    result = runner.invoke(cli.main, args)
    assert "Erik Bjäreholt" in result.output
    assert result.exit_code == 0


@pytest.mark.slow
@pytest.mark.requires_api
def test_vision(args: list[str], runner: CliRunner):
    args.append(f"can you see the image at {logo}? answer with yes or no")
    result = runner.invoke(cli.main, args)
    if result.exception:
        raise result.exception
    assert result.exit_code == 0
    assert "yes" in result.output


@pytest.mark.slow
def test_nested_gptme_calls(args: list[str], runner: CliRunner):
    """Test that gptme can call itself recursively, even without --non-interactive flag."""
    # Run a nested gptme instance that echoes a message
    args.append('/shell gptme "/shell echo we are testing nested gptme"')

    print(f"running: gptme {' '.join(args)}")
    result = runner.invoke(cli.main, args)

    # Check that the nested echo output is present
    assert "we are testing nested gptme" in result.output
    # Check that both gptme instances exited successfully
    assert result.exit_code == 0


def test_comma_separated_choice_minus_prefix():
    """Test that CommaSeparatedChoice accepts '-' prefixed tools."""
    from gptme.cli.main import CommaSeparatedChoice

    csc = CommaSeparatedChoice(
        ["shell", "browser", "save", "read"], allow_prefixes=["+", "-"]
    )
    # Should accept '-browser'
    result = csc.convert("-browser", None, None)
    assert result == "-browser"

    # Should accept '-browser,-save'
    result = csc.convert("-browser,-save", None, None)
    assert result == "-browser,-save"

    # Should still accept '+shell'
    result = csc.convert("+shell", None, None)
    assert result == "+shell"

    # Should accept bare tool names
    result = csc.convert("shell,save", None, None)
    assert result == "shell,save"

    # Should reject invalid tool name even with '-' prefix
    with pytest.raises(click.exceptions.BadParameter):
        csc.convert("-nonexistent", None, None)


def test_comma_separated_choice_lenient_prefixes_allow_plugin_tools():
    """Only '+'-prefixed unknown names pass (plugin tools); '-' stays strict.

    Plugin tools aren't known when the CLI is built, so '+tool' must pass
    parse-time validation (resolved against the loaded toolset later). '-tool'
    exclusions stay strict so typos are caught early.
    """
    from gptme.cli.main import CommaSeparatedChoice

    csc = CommaSeparatedChoice(
        ["shell", "save", "read"],
        allow_prefixes=["+", "-"],
        extra_choices_for_prefix={"-": ["browser"]},
        lenient_prefixes=["+"],
    )

    # Unknown plugin tool with '+' passes
    assert csc.convert("+tts", None, None) == "+tts"
    # Known tools still pass with either prefix
    assert csc.convert("+shell", None, None) == "+shell"
    assert csc.convert("-browser", None, None) == "-browser"

    # Unknown '-' exclusion is rejected (typo protection retained)
    with pytest.raises(click.exceptions.BadParameter):
        csc.convert("-tts", None, None)

    # Bare (unprefixed) unknown names are still rejected
    with pytest.raises(click.exceptions.BadParameter):
        csc.convert("tts", None, None)


def test_comma_separated_choice_strips_short_option_equals_prefix():
    """Accept Click's `-x=value` short-option form for comma-separated choices."""
    from gptme.cli.main import CommaSeparatedChoice

    csc = CommaSeparatedChoice(
        ["shell", "browser", "save", "read"], allow_prefixes=["+", "-"]
    )

    assert csc.convert("=browser", None, None) == "browser"
    assert csc.convert("=-browser,-save", None, None) == "-browser,-save"

    with pytest.raises(click.exceptions.BadParameter):
        csc.convert("=", None, None)


def test_comma_separated_choice_allows_excluding_unavailable_tools():
    """Allow `-tool` exclusions even when that tool is unavailable locally."""
    from gptme.cli.main import CommaSeparatedChoice

    csc = CommaSeparatedChoice(
        ["shell", "save", "read"],
        allow_prefixes=["+", "-"],
        extra_choices_for_prefix={"-": ["browser"]},
    )

    assert csc.convert("-browser", None, None) == "-browser"

    with pytest.raises(click.exceptions.BadParameter):
        csc.convert("browser", None, None)

    with pytest.raises(click.exceptions.BadParameter):
        csc.convert("+browser", None, None)


def test_tool_exclusion_mixed_bare_and_minus_raises():
    """Test that mixing bare tool names with '-' exclusion syntax raises UsageError."""
    from click.testing import CliRunner

    runner = CliRunner()
    # Passing 'shell,-tmux' should raise a UsageError because 'shell' is bare
    # Note: use a valid tool name so CommaSeparatedChoice passes before the mixing guard
    result = runner.invoke(cli.main, ["--tools", "shell,-tmux", "test prompt"])
    assert result.exit_code != 0
    # Check output directly; if it's empty, the error may be in result.exception
    error_text = result.output or (str(result.exception) if result.exception else "")
    assert "Cannot mix bare tool names" in error_text, (
        f"Expected 'Cannot mix bare tool names' in output, got: {error_text!r}"
    )


def test_tools_short_option_equals_syntax_works(runner: CliRunner):
    """The documented `-t=-browser` short form should parse successfully."""
    result = runner.invoke(cli.main, ["-t=-browser", "--version"])
    assert result.exit_code == 0, result.output
    assert __version__ in result.output


def test_tools_read_only_preset_is_valid_cli_choice(runner: CliRunner):
    result = runner.invoke(cli.main, ["-t", "read-only", "--version"])

    assert result.exit_code == 0, result.output
    assert __version__ in result.output


def test_tools_hint_prefix_is_valid_cli_choice(runner: CliRunner):
    result = runner.invoke(cli.main, ["-t", "hint:read-only", "--version"])

    assert result.exit_code == 0, result.output
    assert __version__ in result.output


def test_tools_hint_destructive_is_valid_cli_choice(runner: CliRunner):
    """hint:destructive must be accepted — it is a real hint used by shell, patch, save, etc."""
    result = runner.invoke(cli.main, ["-t", "hint:destructive", "--version"])

    assert result.exit_code == 0, result.output
    assert __version__ in result.output


def test_tools_unknown_hint_fails_cli_validation(runner: CliRunner):
    result = runner.invoke(cli.main, ["-t", "hint:red-only", "--version"])

    assert result.exit_code != 0
    assert "invalid choice: hint:red-only" in result.output


@pytest.mark.parametrize("pattern", ["p*", "?ead", "[ps]ave"])
def test_tools_glob_matching_a_tool_is_valid_cli_choice(
    runner: CliRunner, pattern: str
):
    """Documented fnmatch globs in --tools pass like TOOL_ALLOWLIST (#5192)."""
    result = runner.invoke(cli.main, ["-t", pattern, "--version"])

    assert result.exit_code == 0, result.output
    assert __version__ in result.output


@pytest.mark.parametrize("pattern", ["zz*", "n*", "read-*"])
def test_tools_glob_matching_no_tool_fails_cli_validation(
    runner: CliRunner, pattern: str
):
    """A glob that matches no tool, or only `none`/a preset, is still a typo."""
    result = runner.invoke(cli.main, ["-t", pattern, "--version"])

    assert result.exit_code != 0
    assert f"invalid choice: {pattern}" in result.output


@pytest.mark.parametrize(
    ("tool_args", "tool_env", "expected"),
    [
        pytest.param(
            ["--tools", "read,hashline_edit"],
            None,
            ["read", "hashline_edit"],
            id="explicit",
        ),
        pytest.param(
            ["--tools", "+hashline_edit,read"],
            None,
            # `read` is a default tool, so the additive entry is already present.
            ["hashline_edit"],
            id="additive",
        ),
        pytest.param(
            [],
            "hashline_edit,read",
            ["hashline_edit", "read"],
            id="environment",
        ),
        pytest.param(
            [],
            "hashline_*,read,hashline_edit",
            ["hashline_edit", "read"],
            id="environment-glob",
        ),
        pytest.param(
            ["--tools", "hashline_*,read"],
            None,
            ["hashline_edit", "read"],
            id="cli-glob",
        ),
        pytest.param(["--tools", "hashline_edit"], None, None, id="missing-companion"),
        pytest.param(["--tools", "read"], None, ["read"], id="read-alone"),
    ],
)
def test_startup_allowlist_with_tool_companions(
    runner: CliRunner,
    args: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tool_args: list[str],
    tool_env: str | None,
    expected: list[str] | None,
) -> None:
    from gptme.config.chat import ChatConfig
    from gptme.tools import clear_tools, get_tools

    monkeypatch.delenv("GPTME_TOOL_ALLOWLIST", raising=False)
    if tool_env is None:
        monkeypatch.delenv("TOOL_ALLOWLIST", raising=False)
    else:
        monkeypatch.setenv("TOOL_ALLOWLIST", tool_env)

    loaded: set[str] = set()

    def capture_tools(*_: object, **__: object) -> None:
        loaded.update(tool.name for tool in get_tools())

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", capture_tools)
    # The autouse fixture initializes the default tools. Start with a fresh CLI registry.
    clear_tools()
    result = runner.invoke(
        cli.main,
        [
            *args,
            "-n",
            "--model",
            "local/test",
            "--system",
            "short",
            *tool_args,
            "hello",
        ],
    )

    if expected is None:
        assert result.exit_code == 2, result.output
        assert (
            "Tool 'hashline_edit' requires 'read', which is not permitted by the tool allowlist"
            in result.output
        )
        assert not loaded
        return

    assert result.exit_code == 0, result.output
    saved = ChatConfig.from_logdir(cli.get_logs_dir() / args[-1]).tools
    assert saved is not None
    # Non-interactive completion is loaded for this run but not persisted.
    assert "complete" not in saved
    if tool_args and tool_args[-1].startswith("+"):
        assert saved == [tool_args[-1]]
        assert "shell" in loaded
        assert loaded >= {*expected, "complete"}
    else:
        assert saved == expected
        assert loaded == {*saved, "complete"}


def test_startup_additive_entrypoint_tool(
    runner: CliRunner, args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry
    from gptme.tools import clear_tools, get_tools
    from gptme.tools.base import ToolSpec

    plugin = GptmePlugin(
        name="startup_plugin",
        tools=[ToolSpec(name="startup_entrypoint_tool", desc="works")],
    )
    entrypoint = SimpleNamespace(
        name=plugin.name, module=plugin.name, load=lambda: plugin
    )
    loaded: set[str] = set()

    def capture_tools(*_: object, **__: object) -> None:
        loaded.update(tool.name for tool in get_tools())

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", capture_tools)
    monkeypatch.setattr(
        "gptme.plugins.entrypoints.entry_points", lambda **_: [entrypoint]
    )
    clear_registry()
    clear_tools()
    try:
        result = runner.invoke(
            cli.main,
            [
                *args,
                "-n",
                "--model",
                "local/test",
                "--system",
                "short",
                "--tools",
                "+startup_entrypoint_tool",
                "hello",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "startup_entrypoint_tool" in loaded
        assert "shell" in loaded
    finally:
        clear_registry()
        clear_tools()


def test_missing_environment_tool_file_precedes_named_tool_discovery(
    runner: CliRunner, args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.config import cli_setup

    tool_file = "./definitely-missing-custom-tool.py"
    monkeypatch.delenv("GPTME_TOOL_ALLOWLIST", raising=False)
    monkeypatch.setenv("TOOL_ALLOWLIST", f"{tool_file},unknown_tool_name")

    def unexpected_discovery(*_: object, **__: object) -> None:
        pytest.fail("Named tool discovery ran before file validation")

    monkeypatch.setattr(cli_setup, "get_toolchain", unexpected_discovery)
    monkeypatch.setattr(cli_setup, "get_available_tools", unexpected_discovery)
    result = runner.invoke(
        cli.main, [*args, "-n", "--model", "local/test", "--system", "short", "hello"]
    )

    assert result.exit_code == 2, result.output
    assert f"Tool file does not exist: {tool_file}" in result.output


@pytest.mark.parametrize(
    "tool_spec",
    [
        "./definitely-missing-custom-tool.py",
        "+./definitely-missing-custom-tool.py",
        "-./definitely-missing-custom-tool.py",
    ],
)
def test_missing_custom_tool_path_fails_before_config_init(
    runner: CliRunner, tool_spec: str
):
    result = runner.invoke(cli.main, ["-n", "--tools", tool_spec, "hi"])

    assert result.exit_code != 0
    assert (
        "Tool file does not exist: ./definitely-missing-custom-tool.py" in result.output
    )
    assert "Skipping all confirmation prompts." not in result.output
    assert "stdin is not a TTY and prompts provided" not in result.output
    assert "Using project configuration" not in result.output
    assert "Using local configuration" not in result.output


@pytest.mark.parametrize(
    "tool_spec",
    [
        "./definitely-missing-custom-tool.bash",
        "+./definitely-missing-custom-tool.bash",
        "-./definitely-missing-custom-tool.bash",
    ],
)
def test_non_python_custom_tool_path_reports_suffix_before_existence(
    runner: CliRunner, tool_spec: str
):
    result = runner.invoke(cli.main, ["-n", "--tools", tool_spec, "hi"])

    assert result.exit_code != 0
    assert (
        "Tool file must be a .py file: ./definitely-missing-custom-tool.bash"
        in result.output
    )
    assert "Tool file does not exist" not in result.output
    assert "Skipping all confirmation prompts." not in result.output
    assert "stdin is not a TTY and prompts provided" not in result.output
    assert "Using project configuration" not in result.output
    assert "Using local configuration" not in result.output


def test_click_exception_inside_chat_exits_2(
    tmp_path: Path, monkeypatch, runner: CliRunner
):
    """ClickException raised inside chat() must propagate as exit code 2, not 1.

    Regression guard for the except clause ordering fix: before the fix,
    `except (RuntimeError, Exception)` swallowed ClickException and always
    exited 1; after the fix `except click.ClickException: raise` runs first.
    """
    # Use a pre-existing conversation so get_prompt() is skipped (no LLM call)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    logdir = tmp_path / "test-conv-exit2"
    logdir.mkdir(parents=True)
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')

    monkeypatch.setattr(cli, "get_logdir", lambda name: logdir)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    def _raise_usage_error(*args, **kwargs):
        raise click.UsageError("simulated usage error from inside chat")

    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "chat", _raise_usage_error
    )

    result = runner.invoke(
        cli.main, ["--name", "test-conv-exit2", "--non-interactive", "hello"]
    )

    assert result.exit_code == 2, result.output
    assert "Fatal error occurred" not in result.output


@pytest.mark.parametrize("sibling_exists", [True, False])
def test_util_mirror_prefers_same_env_gptme_util(
    runner, monkeypatch, tmp_path, sibling_exists
):
    """`gptme chats ...` runs the gptme-util beside this interpreter.

    Regression: a PATH lookup picked ``~/.local/bin/gptme-util`` from an older
    install ahead of the venv's own, so ``gptme chats peers`` reported
    "No such command" from the venv's gptme.
    """
    bindir = tmp_path / "venv-bin"
    bindir.mkdir()
    sibling = bindir / "gptme-util"
    if sibling_exists:
        sibling.write_text("#!/bin/sh\n")
        sibling.chmod(0o755)
    on_path = str(tmp_path / "other" / "gptme-util")
    monkeypatch.setattr("gptme.cli.main._env_bin_dir", lambda: bindir)
    monkeypatch.setattr(
        "gptme.cli.main.shutil.which",
        lambda x: on_path if x == "gptme-util" else None,
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "gptme.cli.main.subprocess.call",
        lambda args, **kwargs: _record_subprocess_call(args, calls),
    )

    result = runner.invoke(cli.main, ["chats", "peers"])

    assert result.exit_code == 0, result.output
    expected = str(sibling) if sibling_exists else on_path
    assert calls == [[expected, "chats", "peers"]]


@pytest.mark.parametrize("script", ["gptme-init", "gptme-init.exe"])
def test_plugin_command_runs_from_the_same_env(runner, monkeypatch, tmp_path, script):
    """`venv/bin/gptme init --name x` works without the venv on PATH."""
    sibling = tmp_path / script
    sibling.write_text("#!/bin/sh\n")
    sibling.chmod(0o755)
    monkeypatch.setattr("gptme.cli.main._env_bin_dir", lambda: tmp_path)
    monkeypatch.setattr("gptme.cli.main.shutil.which", lambda _: None)
    # Without the dispatch, "init" is a prompt: don't let it reach a model.
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "chat", lambda *a, **k: None
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "gptme.cli.main.subprocess.call",
        lambda args, **kwargs: _record_subprocess_call(args, calls),
    )

    result = runner.invoke(cli.main, ["init", "--name", "x"])

    assert result.exit_code == 0, result.output
    assert calls == [[str(sibling), "--name", "x"]]


def test_a_long_prompt_is_not_looked_up_as_a_command():
    assert cli._same_env_executable("gptme-" + "word " * 2000) is None


@pytest.mark.slow
class TestPluginDiscovery:
    """Tests for gptme-<cmd> PATH-based plugin dispatch."""

    @pytest.fixture(autouse=True)
    def _nothing_beside_the_interpreter(self, monkeypatch, tmp_path):
        """Don't find the gptme-<cmd> scripts that this environment really has."""
        monkeypatch.setattr("gptme.cli.main._env_bin_dir", lambda: tmp_path / "none")

    def test_dispatches_to_external_binary(self, runner, monkeypatch, tmp_path):
        """gptme <cmd> delegates to gptme-<cmd> when found in PATH."""
        fake_bin = str(tmp_path / "gptme-sessions")

        subprocess_calls: list[list[str]] = []
        monkeypatch.setattr(
            "gptme.cli.main.shutil.which",
            lambda x: fake_bin if x == "gptme-sessions" else None,
        )
        monkeypatch.setattr(
            "gptme.cli.main.subprocess.call",
            lambda args: _record_subprocess_call(args, subprocess_calls),
        )

        result = runner.invoke(cli.main, ["sessions", "list"])

        assert result.exit_code == 0
        assert subprocess_calls == [[fake_bin, "list"]]

    def test_plugin_args_are_opaque_to_main_options(
        self, runner, monkeypatch, tmp_path
    ):
        """Options after `gptme <cmd>` reach gptme-<cmd>, even ones main() knows.

        Regression: `gptme service init --name ada --model m` had --name and
        --model consumed by gptme's own options, so gptme-service saw only
        `init` and failed with "Missing option '--name'".
        """
        fake_bin = str(tmp_path / "gptme-service")

        subprocess_calls: list[list[str]] = []
        monkeypatch.setattr(
            "gptme.cli.main.shutil.which",
            lambda x: fake_bin if x == "gptme-service" else None,
        )
        monkeypatch.setattr(
            "gptme.cli.main.subprocess.call",
            lambda args: _record_subprocess_call(args, subprocess_calls),
        )

        result = runner.invoke(
            cli.main,
            ["service", "init", "--name", "ada", "--model", "m", "--help"],
        )

        assert result.exit_code == 0
        assert subprocess_calls == [
            [fake_bin, "init", "--name", "ada", "--model", "m", "--help"]
        ]

    def test_no_dispatch_when_binary_missing(self, runner, monkeypatch, tmp_path):
        """gptme <cmd> falls through to chat when gptme-<cmd> is not in PATH."""
        subprocess_calls: list = []
        monkeypatch.setattr("gptme.cli.main.shutil.which", lambda x: None)
        monkeypatch.setattr(
            "gptme.cli.main.subprocess.call",
            lambda args: _record_subprocess_call(args, subprocess_calls),
        )

        # Short-circuit before any LLM/network setup to keep the test fast.
        # The point is only to verify subprocess was NOT called; we don't need a
        # full session run.
        def _early_exit(*args, **kwargs):
            raise SystemExit(1)

        monkeypatch.setattr("gptme.config.setup_config_from_cli", _early_exit)

        runner.invoke(cli.main, ["sessions"])

        assert subprocess_calls == []

    @pytest.mark.parametrize("plugin_installed", [False, True])
    def test_search_help_keeps_top_level_option_semantics(
        self, runner, monkeypatch, plugin_installed
    ):
        """Installing gptme-search must not turn --help into a search query."""
        search_calls: list = []
        monkeypatch.setattr(
            "gptme.cli.main.shutil.which",
            lambda x: (
                "/fake/gptme-search"
                if plugin_installed and x == "gptme-search"
                else None
            ),
        )
        monkeypatch.setattr(
            "gptme.tools.chats.search_chats",
            lambda *args, **kwargs: search_calls.append((args, kwargs)),
        )

        result = runner.invoke(cli.main, ["search", "--help"])

        assert result.exit_code == 0
        assert "Usage:" in result.output
        assert search_calls == []

    def test_search_alias_takes_precedence(self, runner, monkeypatch):
        """Built-in `search` alias is not intercepted by plugin dispatch."""
        subprocess_calls: list = []
        # Even if gptme-search existed in PATH, the built-in alias must run first.
        monkeypatch.setattr(
            "gptme.cli.main.shutil.which",
            lambda x: "/fake/gptme-search" if x == "gptme-search" else None,
        )
        monkeypatch.setattr(
            "gptme.cli.main.subprocess.call",
            lambda args: _record_subprocess_call(args, subprocess_calls),
        )

        # UsageError fires before search_chats is called (no query given),
        # so the built-in alias exits early — plugin dispatch must never run.
        result = runner.invoke(cli.main, ["search"])

        assert subprocess_calls == [], (
            "Plugin dispatch ran before built-in search alias"
        )
        assert result.exit_code != 0  # UsageError (no query given)


def _record_subprocess_call(args, calls: list[list[str]]) -> int:
    calls.append(list(args))
    return 0


@pytest.mark.parametrize("extra_prompts", [[], ["continue"]])
def test_resume_rejects_positional_conversation_id_before_setup(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, extra_prompts: list[str]
) -> None:
    """A session ID must not silently become a prompt in the latest session."""
    target = _write_conversation("resume-positional-target", workspace=Path.cwd())
    _write_conversation("resume-positional-newer", workspace=Path.cwd())
    before = (target / "conversation.jsonl").read_bytes()
    monkeypatch.setattr(
        "gptme.telemetry.init_telemetry",
        lambda **kwargs: pytest.fail("ambiguous resume reached setup"),
    )
    result = runner.invoke(
        cli.main, ["--resume", target.name, *extra_prompts, "--non-interactive"]
    )
    assert result.exit_code == 2, result.output
    assert "--resume does not take a conversation ID" in result.output
    assert f"--resume --name {target.name}" in result.output
    assert (target / "conversation.jsonl").read_bytes() == before


def test_resume_rejects_missing_generated_positional_id(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "gptme.telemetry.init_telemetry",
        lambda **kwargs: pytest.fail("ambiguous resume reached setup"),
    )
    result = runner.invoke(
        cli.main, ["--resume", "2026-01-02-running-blue-cat", "--non-interactive"]
    )
    assert result.exit_code == 2, result.output
    assert "--resume --name 2026-01-02-running-blue-cat" in result.output


@pytest.mark.parametrize(
    "mode", ["named", "named-latest", "named-prompt", "prompt", "literal"]
)
def test_resume_selection_loads_complete_history(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    """Selection + real loader preserve late messages, not just the first turn."""
    from gptme.logmanager import Log, LogManager

    workspace = tmp_path / "workspace"
    older = _write_conversation("resume-full-older", workspace=workspace)
    latest = _write_conversation("resume-full-latest", workspace=workspace)
    histories = {}
    for logdir, count in [(older, 4), (latest, 270)]:
        messages = [
            Message("user" if i % 2 == 0 else "assistant", f"{logdir.name}: {i}")
            for i in range(count)
        ]
        Log(messages).write_jsonl(logdir / "conversation.jsonl")
        histories[logdir] = [m.content for m in messages]
    os.utime(older / "conversation.jsonl", (1, 1))
    os.utime(latest / "conversation.jsonl", (2, 2))
    snapshots = {p: (p / "conversation.jsonl").read_bytes() for p in [older, latest]}
    seen = []
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    def fake_chat(
        prompt_msgs: list[Message],
        initial_msgs: list[Message],
        logdir: Path,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # Exercise actual disk loading, while stopping before any LLM request.
        manager = LogManager.load(logdir, initial_msgs=initial_msgs, lock=False)
        seen.append(
            (logdir, [m.content for m in manager.log], [m.content for m in prompt_msgs])
        )

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    expected_prompts: list[str]
    if mode == "named":
        # Explicit --name always wins, even with a newer session in the same cwd.
        args = ["--name", older.name]
        expected_dir, expected_prompts = older, []
    elif mode == "named-latest":
        args = ["--name", latest.name]
        expected_dir, expected_prompts = latest, []
    elif mode == "named-prompt":
        args = ["--name", older.name, latest.name]
        expected_dir, expected_prompts = older, [latest.name]
    elif mode == "literal":
        args = ["--", older.name]
        expected_dir, expected_prompts = latest, [older.name]
    else:
        args = ["continue"]
        expected_dir, expected_prompts = latest, ["continue"]
    result = runner.invoke(
        cli.main,
        ["--resume", "--workspace", str(workspace), "--non-interactive", *args],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert seen == [(expected_dir, histories[expected_dir], expected_prompts)]
    for path, before in snapshots.items():
        assert (path / "conversation.jsonl").read_bytes() == before


def test_noninteractive_does_not_seed_prompt_history(monkeypatch, tmp_path: Path):
    """--non-interactive must not create a prompt_toolkit session (it warns on non-TTY)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    calls: list[str] = []
    monkeypatch.setattr("gptme.util.prompt.add_history", calls.append)
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "chat", lambda *a, **k: None
    )

    result = CliRunner().invoke(
        cli.main, ["--non-interactive", "--name", "no-history", "hello"]
    )
    assert result.exit_code == 0, result.output
    assert calls == [], result.output


# ── resume profile resolution ───────────────────────────────────────────


def test_resolve_resume_profile_returns_none_without_persisted_name():
    assert cli._resolve_resume_profile(None) is None
    assert cli._resolve_resume_profile("") is None


def test_resolve_resume_profile_resolves_known_profile():
    profile = cli._resolve_resume_profile("explorer")
    assert profile is not None
    assert profile.name == "explorer"


def test_resolve_resume_profile_unknown_name_resumes_without_profile(caplog):
    """A removed/renamed profile must not block the resume."""
    with caplog.at_level("WARNING"):
        assert cli._resolve_resume_profile("definitely-missing-profile") is None
    assert "no longer available" in caplog.text


def _chats_functions_seen_by_chat(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> set[str]:
    from gptme.tools import get_tools

    seen: dict[str, set[str]] = {}
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    def fake_chat(*a: Any, **k: Any) -> None:
        chats = next(t for t in get_tools() if t.name == "chats")
        seen["functions"] = {f.fn.__name__ for f in chats.functions or []}

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    result = runner.invoke(cli.main, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return seen["functions"]


def test_read_only_agent_profile_cannot_message_peers(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--agent-profile explorer must not expose send_peer_message to the model."""
    functions = _chats_functions_seen_by_chat(
        runner,
        monkeypatch,
        [
            "--name",
            "readonly-profile-peers",
            "--workspace",
            str(tmp_path),
            "--agent-profile",
            "explorer",
            "--non-interactive",
            "hello",
        ],
    )
    assert "send_peer_message" not in functions
    assert "list_peers" in functions


@pytest.mark.parametrize(
    ("profile_tools", "args", "expected"),
    [
        ([], [], set()),
        ([], ["--tools", "+read"], {"read"}),
        (["read"], [], {"read"}),
        (["read"], ["--tools", "+chats"], {"read", "chats"}),
        (["read", "chats"], ["--tools=-chats"], {"read"}),
        (["read"], ["--tools=-read"], set()),
        (["read"], ["--tools", "chats"], {"chats"}),
        (["read"], ["--tools", "none"], set()),
        (["read-only"], ["--tools", "+todo"], {"read", "todo"}),
        (["none"], ["--tools", "+chats"], {"chats"}),
        (["none"], ["--tools", "+"], set()),
    ],
)
def test_agent_profile_tools_are_the_base_for_tools_option(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile_tools: list[str],
    args: list[str],
    expected: set[str],
) -> None:
    """An empty profile list means no tools, and +x/-x change the profile's list."""
    from gptme.config import get_config
    from gptme.profiles import Profile

    profile = Profile(name="custom", description="d", tools=profile_tools)
    monkeypatch.setattr("gptme.profiles.get_profile", lambda name: profile)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)
    seen: list[list[str] | None] = []

    def fake_chat(*args: Any, **kwargs: Any) -> None:
        chat_config = get_config().chat
        assert chat_config is not None
        seen.append(chat_config.tools)

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    result = runner.invoke(
        cli.main,
        ["--workspace", str(tmp_path), "--agent-profile", "custom"]
        + [*args, "--non-interactive", "hello"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    # Non-interactive runs get `complete` to end the turn
    assert len(seen) == 1
    assert seen[0] is not None
    assert set(seen[0]) - {"complete"} == expected


@pytest.mark.parametrize(
    ("profile_tools", "spec", "expected"),
    [
        (["-shell"], "+watch", "-shell,+watch"),
        (["-shell"], "+shell", "+shell"),
        (["-shell"], "-read", "-shell,read"),
        (["+watch"], "+todo", "+watch,todo"),
        (["+watch"], "-shell", "-shell,+watch"),
        (["+watch"], "-watch", "-watch"),
        (["-shell"], None, "-shell"),
        (["read", "ch*"], "-read", "ch*"),
        (["read", "r*"], "-r*", "read"),
    ],
)
def test_tools_option_combines_with_a_profile_relative_to_the_defaults(
    profile_tools: list[str], spec: str | None, expected: str
) -> None:
    """``tools = ["-shell"]`` with ``--tools +x`` adds x instead of removing it."""
    from gptme.tools._allowlist import apply_spec_to_profile_tools

    assert apply_spec_to_profile_tools(spec, profile_tools) == expected


@pytest.mark.parametrize(
    ("profile_tools", "spec"),
    [
        (["read", "hint:read-only"], "-read"),
        (["read", "./custom.py"], "-read"),
        (["+read", "+hint:read-only"], "-read"),
        (["-read"], "+hint:read-only"),
    ],
)
def test_profile_exclusions_reject_selectors_requiring_discovery(
    profile_tools: list[str], spec: str
) -> None:
    from gptme.tools._allowlist import apply_spec_to_profile_tools

    with pytest.raises(ValueError, match="Cannot exclude read: selector"):
        apply_spec_to_profile_tools(spec, profile_tools)


def test_tools_option_with_a_contradictory_profile_is_a_usage_error(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.profiles import Profile

    profile = Profile(name="custom", description="d", tools=["read-only", "chats"])
    monkeypatch.setattr("gptme.profiles.get_profile", lambda name: profile)
    result = runner.invoke(
        cli.main, ["--agent-profile", "custom", "--tools", "+todo", "hello"]
    )
    assert result.exit_code == 2
    assert "read-only cannot be combined with other tools" in result.output


def test_excluding_a_tool_the_profile_does_not_name_is_an_error(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The profile's pattern would keep the tool, so don't start without saying so."""
    from gptme.profiles import Profile

    profile = Profile(name="custom", description="d", tools=["p*"])
    monkeypatch.setattr("gptme.profiles.get_profile", lambda name: profile)
    result = runner.invoke(
        cli.main, ["--agent-profile", "custom", "--tools=-patch", "hello"]
    )
    assert result.exit_code == 2
    assert "Cannot exclude patch: not in the profile's tools (p*)" in result.output


def test_resumed_read_only_profile_cannot_message_peers(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A persisted read-only profile restricts tools on resume without the flag."""
    workspace = tmp_path / "workspace"
    conv = _write_conversation("resume-readonly-peers", workspace=workspace)
    with (conv / "config.toml").open("a") as f:
        f.write('agent_profile = "explorer"\n')
    functions = _chats_functions_seen_by_chat(
        runner,
        monkeypatch,
        [
            "--resume",
            "--name",
            conv.name,
            "--workspace",
            str(workspace),
            "--non-interactive",
        ],
    )
    assert "send_peer_message" not in functions


def test_resume_reapplies_agent_profile(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resuming with an explicit profile must re-apply it, not just persist the name.

    ``initial_msgs`` is discarded for a non-empty log, so the profile message has
    to reach chat() through the resume-only channel to change the effective prompt.
    """
    workspace = tmp_path / "workspace"
    conv = _write_conversation("resume-profile-target", workspace=workspace)
    seen: dict[str, Any] = {}
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)

    def fake_chat(
        prompt_msgs: list[Message],
        initial_msgs: list[Message],
        logdir: Path,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        seen["initial_msgs"] = list(initial_msgs)
        seen["resume_msgs"] = kwargs.get("resume_msgs")

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    result = runner.invoke(
        cli.main,
        [
            "--resume",
            "--name",
            conv.name,
            "--workspace",
            str(workspace),
            "--agent-profile",
            "explorer",
            "--non-interactive",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert seen["initial_msgs"] == []
    assert seen["resume_msgs"] is not None
    assert seen["resume_msgs"][0].content.startswith("# Agent Profile: explorer")


def test_stop_on_answer_requires_non_interactive(runner: CliRunner) -> None:
    result = runner.invoke(
        cli.main,
        ["--stop-on-answer", "hello"],
        input="context",
        env={"PYTEST_CURRENT_TEST": None},
    )
    assert result.exit_code == 2
    assert "--stop-on-answer requires --non-interactive" in result.output


def test_stop_on_answer_env_allows_version(runner: CliRunner) -> None:
    result = runner.invoke(cli.main, ["--version"], env={"GPTME_STOP_ON_ANSWER": "1"})
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("explicit", [False, True])
def test_stop_on_answer_auto_noninteractive(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    seen = []

    def fake_chat(*args: Any, **kwargs: Any) -> None:
        seen.append(kwargs["stop_on_answer"])

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)
    result = runner.invoke(
        cli.main,
        [*(["--stop-on-answer"] if explicit else []), "hello"],
        env={"PYTEST_CURRENT_TEST": None, "GPTME_STOP_ON_ANSWER": "1"},
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert seen == [explicit]


LONG_COMPONENTS = [
    pytest.param("a" * 256, id="ascii-256"),
    pytest.param("é" * 128, id="utf8-256-bytes"),
]


@pytest.mark.parametrize("component", LONG_COMPONENTS)
def test_workspace_over_long_component_is_usage_error(tmp_path: Path, component: str):
    """A >255-byte path component must fail like any missing directory (exit 2,
    no OSError traceback from Path.exists)."""
    result = CliRunner().invoke(
        cli.main, ["-n", "-w", str(tmp_path / component), "hi"], catch_exceptions=True
    )
    assert result.exit_code == 2, result.output
    assert not isinstance(result.exception, OSError)
    assert "does not exist" in result.output


@pytest.mark.parametrize("component", LONG_COMPONENTS)
def test_capabilities_workspace_missing_or_over_long_is_usage_error(
    tmp_path: Path, component: str
):
    for ws in (tmp_path / component, tmp_path / "missing"):
        result = CliRunner().invoke(capabilities, ["--workspace", str(ws)])
        assert result.exit_code == 2, result.output
        assert not isinstance(result.exception, OSError)
        assert "does not exist" in result.output
