"""Tests for workspace_agents hook (process-based parallel agent detection)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from gptme.hooks.workspace_agents import (
    AGENT_BINARIES,
    AgentInfo,
    _configure_windows_kernel32_process_functions,
    _extract_flag,
    _format_agent_line,
    _format_duration,
    _get_all_cmdlines,
    _get_all_pids,
    _get_process_cmdline,
    _get_process_cwd,
    _get_process_memory_mb,
    _get_process_timing,
    _has_flag,
    _init_tracking,
    _parse_etime,
    _parse_gptme,
    _split_windows_cmdline,
    assess_staleness,
    detect_runtime,
    scan_agents,
    session_start_agents,
    step_pre_agents,
)
from gptme.message import Message

# ---------------------------------------------------------------------------
#  Runtime detection
# ---------------------------------------------------------------------------


class TestDetectRuntime:
    """Tests for detect_runtime — identifying agent runtimes from cmdline."""

    def test_gptme_direct(self) -> None:
        assert detect_runtime(["/usr/bin/gptme", "--model", "opus"]) == "gptme"

    def test_gptme_python_wrapped(self) -> None:
        assert (
            detect_runtime(["python3", "/home/bob/.local/bin/gptme", "-n"]) == "gptme"
        )

    @pytest.mark.parametrize("name", ["tui", "server", "acp", "eval"])
    def test_gptme_agent_entry_points(self, name: str) -> None:
        cmd = ["/x/venv/bin/python", f"/home/bob/.local/bin/gptme-{name}"]
        assert detect_runtime(cmd) == "gptme"

    @pytest.mark.parametrize("name", ["codegraph-mcp", "wisdom-mcp", "util", "rag"])
    def test_gptme_helpers_are_not_agents(self, name: str) -> None:
        """A helper such as an MCP server gptme started is not a parallel agent."""
        cmd = ["/x/venv/bin/python", f"/home/bob/.local/bin/gptme-{name}"]
        assert detect_runtime(cmd) is None

    @pytest.mark.parametrize(
        "cmd",
        [
            ["tail", "-f", "/home/bob/gptme"],
            ["/usr/bin/vim", "/home/bob/src/claude"],
            ["less", "/home/bob/.local/bin/claude"],
            ["python3", "-I", "walk.py", "/home/bob/.local/bin/gptme"],
            ["python3", "-c", "run('/home/bob/.local/bin/claude')"],
            ["bash", "-lc", "/home/bob/.local/bin/claude -p hi"],
        ],
    )
    def test_path_argument_is_not_an_agent(self, cmd: list[str]) -> None:
        """Only the program that runs counts, not a file or folder it was given."""
        assert detect_runtime(cmd) is None

    @pytest.mark.parametrize(
        ("cmd", "runtime"),
        [
            (["node", "--no-warnings", "/usr/bin/claude", "-p", "x"], "claude-code"),
            (["node", "-r", "/x/hook.js", "/x/codex/bin/codex.js"], "codex"),
            (["python3", "-X", "utf8", "/home/bob/.local/bin/gptme"], "gptme"),
            (["/usr/bin/env", "python3", "/home/bob/.local/bin/gptme"], "gptme"),
            (["bash", "/home/bob/.local/bin/claude"], "claude-code"),
            (["/usr/bin/python3", "-m", "gptme", "hello"], "gptme"),
            (["/usr/bin/python3", "-P", "-m", "gptme", "-n"], "gptme"),
            (["/usr/bin/python3", "-m", "pytest", "/x/gptme"], None),
            (["/usr/bin/python3", "-mpytest", "/x/gptme"], None),
            (["/usr/bin/python3", "-Impytest", "/x/gptme"], None),
            (["/usr/bin/python3", "-mgptme", "hello"], "gptme"),
            (["/usr/bin/python3", "-cimport gptme", "/x/gptme"], None),
            (["env", "A=1", "claude", "-p", "x"], "claude-code"),
            (["/bin/bash", "-e", "/x/bin/claude", "-p", "x"], "claude-code"),
            (["/bin/bash", "-xc", "/x/bin/claude"], None),
            (
                ["/bin/bash", "-o", "pipefail", "/x/bin/claude", "-p", "x"],
                "claude-code",
            ),
            (["/bin/bash", "-euo", "pipefail", "/x/bin/claude"], "claude-code"),
            (["/bin/bash", "-r", "/x/bin/claude"], "claude-code"),
            (["/bin/bash", "-O", "extglob", "/x/bin/claude"], "claude-code"),
            (["/bin/bash", "--rcfile", "/x/rc", "/x/bin/claude"], "claude-code"),
            (
                ["python3", "--check-hash-based-pycs", "always", "/x/bin/gptme"],
                "gptme",
            ),
            (["/bin/bash", "-o", "pipefail", "/x/bin/tail"], None),
            (["env", "tail", "-f", "/x/gptme"], None),
            # The program comes from stdin; what follows is data.
            (["python3", "-", "/x/bin/gptme"], None),
            (["node", "-", "/x/bin/claude"], None),
            (["bash", "-s", "/x/bin/claude"], None),
            (["bash", "-es", "--", "/x/bin/claude"], None),
            # node -p / --print evaluate their argument as code.
            (["node", "-p", "require('/x/bin/claude')"], None),
            (["node", "--print", "require('/x/bin/claude')"], None),
            (["bun", "--print", "require('/x/bin/claude')"], None),
            # For a shell, a lone "-" only ends the options.
            (["bash", "-", "/x/bin/claude"], "claude-code"),
            (["grep", "-r", "node", "/x/claude"], None),
            (["rg", "python", "/x/gptme"], None),
            (["/F/Python.app/Contents/MacOS/Python", "/x/bin/gptme"], "gptme"),
        ],
    )
    def test_interpreter_script_is_an_agent(
        self, cmd: list[str], runtime: str | None
    ) -> None:
        assert detect_runtime(cmd) == runtime

    @pytest.mark.parametrize("shell", ["/bin/bash", "/bin/sh", "/bin/dash", "/bin/zsh"])
    @pytest.mark.parametrize("flags", ["-ce", "-cx", "-ecx", "-xc"])
    def test_shell_inline_code_is_not_an_agent(self, shell: str, flags: str) -> None:
        assert detect_runtime([shell, flags, "/x/bin/claude -p hi"]) is None

    @pytest.mark.parametrize("flag", ["-Wignore", "-Xdev"])
    def test_python_attached_option_keeps_script(self, flag: str) -> None:
        assert detect_runtime(["python3", flag, "/x/bin/gptme", "-n"]) == "gptme"

    def test_module_text_in_prompt_keeps_metadata(self) -> None:
        cmd = ["gptme", "--model", "opus", "--name", "run", "-n", "--", "-m", "gptme"]
        info = _parse_gptme(1, cmd, "/x")
        assert info.model == "opus"
        assert info.conversation_id == "run"
        assert info.mode == "autonomous"

    @pytest.mark.parametrize("flag", ["--model", "-m"])
    def test_model_of_gptme_started_as_a_module(self, flag: str) -> None:
        cmd = ["/usr/bin/python3", "-m", "gptme", flag, "opus", "-n"]
        assert _parse_gptme(1, cmd, "/x").model == "opus"
        assert _parse_gptme(1, cmd[:3], "/x").model is None
        attached = ["/usr/bin/python3", "-mgptme", *cmd[3:]]
        assert _parse_gptme(1, attached, "/x").model == "opus"

    def test_macos_program_path_with_a_space(self) -> None:
        """`ps` prints no quotes; Claude's desktop app runs from such a path."""
        program = "/Users/x/Library/Application Support/Claude/claude"
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Darwin"
            ),
            patch(
                "gptme.hooks.workspace_agents.subprocess.check_output",
                return_value=f"  12 {program} -p hi\n  13 tail -f {program}\n",
            ),
            patch(
                "gptme.hooks.workspace_agents.os.path.isfile",
                side_effect=lambda path: path == program,
            ),
        ):
            cmdlines = _get_all_cmdlines()
        assert cmdlines is not None
        assert cmdlines[12] == [program, "-p", "hi"]
        assert detect_runtime(cmdlines[12]) == "claude-code"
        assert detect_runtime(cmdlines[13]) is None

    def test_macos_interpreter_script_with_a_space(self) -> None:
        program = "/Users/Jane Doe/.local/bin/gptme"
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Darwin"
            ),
            patch(
                "gptme.hooks.workspace_agents.subprocess.check_output",
                return_value=f"  12 /usr/bin/python3 {program} -n\n",
            ),
            patch(
                "gptme.hooks.workspace_agents.os.path.isfile",
                side_effect=lambda path: path in {"/usr/bin/python3", program},
            ),
        ):
            cmdlines = _get_all_cmdlines()
        assert cmdlines is not None
        assert cmdlines[12] == ["/usr/bin/python3", program, "-n"]
        assert detect_runtime(cmdlines[12]) == "gptme"

    def test_claude_code(self) -> None:
        assert detect_runtime(["claude", "-p", "do stuff"]) == "claude-code"

    def test_codex(self) -> None:
        assert detect_runtime(["codex", "--model", "o3"]) == "codex"

    def test_aider(self) -> None:
        assert detect_runtime(["aider", "--model", "sonnet"]) == "aider"

    def test_unrelated_process(self) -> None:
        assert detect_runtime(["vim", "file.py"]) is None

    def test_shell_wrapper_excluded(self) -> None:
        assert detect_runtime(["bash", "-c", "claude -p 'hello'"]) is None

    def test_cc_snapshot_excluded(self) -> None:
        assert (
            detect_runtime(
                ["/bin/bash", "--rcfile", "/home/x/.claude/shell-snapshots/foo.sh"]
            )
            is None
        )

    def test_server_py_excluded(self) -> None:
        assert detect_runtime(["python3", "server.py", "--host", "0.0.0.0"]) is None

    def test_timeout_wrapper_excluded(self) -> None:
        assert detect_runtime(["/usr/bin/timeout", "600", "claude", "-p", "x"]) is None

    def test_binary_exe_suffix(self) -> None:
        """Windows .exe suffix should be stripped."""
        assert detect_runtime(["claude.exe", "-p", "hello"]) == "claude-code"

    def test_all_known_binaries_detected(self) -> None:
        """Every entry in AGENT_BINARIES should be detected."""
        for binary, runtime in AGENT_BINARIES.items():
            assert detect_runtime([binary]) == runtime, f"Failed for {binary}"


# ---------------------------------------------------------------------------
#  Flag extraction
# ---------------------------------------------------------------------------


class TestExtractFlag:
    def test_space_separated(self) -> None:
        assert _extract_flag(["cmd", "--model", "opus"], "--model") == "opus"

    def test_equals_syntax(self) -> None:
        assert _extract_flag(["cmd", "--model=opus"], "--model") == "opus"

    def test_missing(self) -> None:
        assert _extract_flag(["cmd", "--verbose"], "--model") is None

    def test_short_flag(self) -> None:
        assert _extract_flag(["cmd", "-m", "sonnet"], "-m") == "sonnet"

    def test_multiple_flags(self) -> None:
        assert _extract_flag(["cmd", "-v"], "--model", "-m") is None
        assert _extract_flag(["cmd", "-m", "opus"], "--model", "-m") == "opus"


class TestHasFlag:
    def test_present(self) -> None:
        assert _has_flag(["cmd", "-p", "text"], "-p", "--print") is True

    def test_absent(self) -> None:
        assert _has_flag(["cmd", "text"], "-p", "--print") is False


# ---------------------------------------------------------------------------
#  Runtime parsers
# ---------------------------------------------------------------------------


class TestRuntimeParsers:
    def test_claude_parser_extracts_interactive_prompt_summary(self) -> None:
        from gptme.hooks.workspace_agents import _parse_claude_code

        info = _parse_claude_code(
            100,
            [
                "claude",
                "--dangerously-skip-permissions",
                "hello",
                "bob,",
                "bootstrap",
                "please",
            ],
            "/workspace",
        )
        assert info.runtime == "claude-code"
        assert info.mode == "interactive"
        assert info.cmdline_summary == "hello bob, bootstrap please"

    def test_claude_parser_finds_project_dir_via_cc_encoding(
        self, tmp_path: Path
    ) -> None:
        """``log_dir`` must be located with Claude Code's real cwd→project-dir
        encoding (every non-alphanumeric char → "-"), not a naive "/"→"-"
        replace that leaves "_", ".", ":" untouched and is a no-op on Windows
        paths like ``C:\\Users\\me\\proj``.
        """
        from gptme.hooks.workspace_agents import _parse_claude_code

        cwd = "/home/user/my_project.v2"
        encoded = "-home-user-my-project-v2"
        project_dir = tmp_path / ".claude" / "projects" / encoded
        project_dir.mkdir(parents=True)

        with patch("gptme.hooks.workspace_agents.Path.home", return_value=tmp_path):
            info = _parse_claude_code(101, ["claude", "hi"], cwd)

        assert info.log_dir == str(project_dir)

    def test_codex_exec_is_autonomous(self) -> None:
        from gptme.hooks.workspace_agents import _parse_codex

        info = _parse_codex(
            100,
            ["codex", "exec", "--model", "gpt-5", "Fix flaky tests"],
            "/workspace",
        )
        assert info.runtime == "codex"
        assert info.mode == "autonomous"
        assert info.model == "gpt-5"
        assert info.cmdline_summary == "Fix flaky tests"

    def test_codex_wrapped_exec_is_autonomous(self) -> None:
        from gptme.hooks.workspace_agents import _parse_codex

        info = _parse_codex(
            100,
            ["node", "/usr/bin/codex", "exec", "--model", "gpt-5", "Run tests"],
            "/workspace",
        )
        assert info.mode == "autonomous"
        assert info.cmdline_summary == "Run tests"

    def test_codex_prompt_defaults_to_interactive(self) -> None:
        from gptme.hooks.workspace_agents import _parse_codex

        info = _parse_codex(
            100,
            ["codex", "--model", "gpt-5", "Investigate flaky tests"],
            "/workspace",
        )
        assert info.mode == "interactive"
        assert info.cmdline_summary == "Investigate flaky tests"

    def test_codex_server_modes(self) -> None:
        from gptme.hooks.workspace_agents import _parse_codex

        info = _parse_codex(100, ["codex", "mcp-server"], "/workspace")
        assert info.mode == "server"


# ---------------------------------------------------------------------------
#  Time parsing & formatting
# ---------------------------------------------------------------------------


class TestParseEtime:
    def test_minutes_seconds(self) -> None:
        assert _parse_etime("05:30") == 330

    def test_hours_minutes_seconds(self) -> None:
        assert _parse_etime("01:05:30") == 3930

    def test_days_hours_minutes_seconds(self) -> None:
        assert _parse_etime("2-01:05:30") == 2 * 86400 + 3930

    def test_fractional_seconds(self) -> None:
        assert _parse_etime("00:03.42") == 3

    def test_empty(self) -> None:
        assert _parse_etime("") is None

    def test_invalid(self) -> None:
        assert _parse_etime("abc") is None


class TestGetProcessMemoryMb:
    """Tests for _get_process_memory_mb — resident memory lookup."""

    def test_current_process(self) -> None:
        # Our own process has a real VmRSS; value should be a positive float.
        mem = _get_process_memory_mb(os.getpid())
        assert mem is not None
        assert mem > 0.0

    def test_missing_pid_returns_none(self) -> None:
        # PID 2**31 - 1 is effectively guaranteed not to exist.
        assert _get_process_memory_mb(2**31 - 1) is None


class TestWindowsProcessIntrospection:
    def test_configure_windows_kernel32_process_functions(self) -> None:
        import ctypes
        from ctypes import wintypes

        class FakeFunction:
            def __init__(self) -> None:
                self.argtypes = None
                self.restype = None

        class FakeKernel32:
            def __init__(self) -> None:
                self.OpenProcess = FakeFunction()
                self.CloseHandle = FakeFunction()

        kernel32 = FakeKernel32()

        _configure_windows_kernel32_process_functions(kernel32, ctypes, wintypes)

        assert kernel32.OpenProcess.argtypes == [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        assert kernel32.OpenProcess.restype == wintypes.HANDLE
        assert kernel32.CloseHandle.argtypes == [wintypes.HANDLE]
        assert kernel32.CloseHandle.restype == wintypes.BOOL

    def test_split_windows_cmdline_direct(self) -> None:
        import ctypes

        raw_cmdline = 'codex exec --model "gpt-5" "Run tests"'
        expected = ["codex", "exec", "--model", "gpt-5", "Run tests"]
        local_free_calls: list[object] = []

        class FakeCommandLineToArgvW:
            def __init__(self) -> None:
                self.restype = None
                self.argtypes = None
                self.calls: list[str] = []

            def __call__(self, cmdline: str, argc_ref: object) -> list[str]:
                argc_ref._obj.value = len(expected)  # type: ignore[attr-defined]
                self.calls.append(cmdline)
                return expected

        class FakeShell32:
            def __init__(self, parser: FakeCommandLineToArgvW) -> None:
                self.CommandLineToArgvW = parser

        class FakeKernel32:
            def LocalFree(self, ptr: object) -> None:
                local_free_calls.append(ptr)

        parser = FakeCommandLineToArgvW()

        def fake_windll(
            name: str, *args: object, **kwargs: object
        ) -> FakeShell32 | FakeKernel32:
            if name == "shell32":
                return FakeShell32(parser)
            if name == "kernel32":
                return FakeKernel32()
            raise AssertionError(f"Unexpected DLL: {name}")

        with patch.object(ctypes, "WinDLL", side_effect=fake_windll, create=True):
            assert _split_windows_cmdline(raw_cmdline) == expected

        assert parser.calls == [raw_cmdline]
        assert parser.restype == ctypes.POINTER(ctypes.c_wchar_p)
        assert parser.argtypes == [
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        assert local_free_calls == [expected]

    def test_split_windows_cmdline_falls_back_on_typeerror(self) -> None:
        import ctypes

        raw_cmdline = 'codex exec --model "gpt-5" "Run tests"'
        local_free_calls: list[object] = []

        class FakeCommandLineToArgvW:
            def __init__(self) -> None:
                self.restype = None
                self.argtypes = None

            def __call__(self, cmdline: str, argc_ref: object) -> int:
                argc_ref._obj.value = 1  # type: ignore[attr-defined]
                return 123

        class FakeShell32:
            def __init__(self, parser: FakeCommandLineToArgvW) -> None:
                self.CommandLineToArgvW = parser

        class FakeKernel32:
            def LocalFree(self, ptr: object) -> None:
                local_free_calls.append(ptr)

        parser = FakeCommandLineToArgvW()

        def fake_windll(
            name: str, *args: object, **kwargs: object
        ) -> FakeShell32 | FakeKernel32:
            if name == "shell32":
                return FakeShell32(parser)
            if name == "kernel32":
                return FakeKernel32()
            raise AssertionError(f"Unexpected DLL: {name}")

        with patch.object(ctypes, "WinDLL", side_effect=fake_windll, create=True):
            assert _split_windows_cmdline(raw_cmdline) == [
                "codex",
                "exec",
                "--model",
                "gpt-5",
                "Run tests",
            ]

        assert local_free_calls == [123]

    def test_get_process_cwd_windows_dispatch(self) -> None:
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_strings",
                return_value=(r"C:\\workspace", "codex exec"),
            ),
        ):
            assert _get_process_cwd(123) == r"C:\\workspace"

    @pytest.mark.parametrize(
        "error",
        [
            OSError("boom"),
            AttributeError("boom"),
            TypeError("boom"),
            ValueError("boom"),
        ],
    )
    def test_get_process_cwd_windows_dispatch_handles_lookup_error(
        self, error: Exception
    ) -> None:
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_strings",
                side_effect=error,
            ),
        ):
            assert _get_process_cwd(123) is None

    def test_get_process_cmdline_windows_dispatch(self) -> None:
        raw_cmdline = 'codex exec --model "gpt-5" "Run tests"'
        expected = ["codex", "exec", "--model", "gpt-5", "Run tests"]
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_strings",
                return_value=(r"C:\\workspace", raw_cmdline),
            ),
            patch(
                "gptme.hooks.workspace_agents._split_windows_cmdline",
                return_value=expected,
            ) as mock_split,
        ):
            assert _get_process_cmdline(123) == expected
        mock_split.assert_called_once_with(raw_cmdline)

    @pytest.mark.parametrize(
        "error",
        [
            OSError("boom"),
            AttributeError("boom"),
            TypeError("boom"),
            ValueError("boom"),
        ],
    )
    def test_get_process_cmdline_windows_dispatch_handles_lookup_error(
        self, error: Exception
    ) -> None:
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_strings",
                side_effect=error,
            ),
        ):
            assert _get_process_cmdline(123) == []

    def test_get_all_pids_windows_dispatch(self) -> None:
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_pids",
                return_value=[101, 202],
            ),
        ):
            assert _get_all_pids() == [101, 202]

    def test_get_process_timing_windows_dispatch(self) -> None:
        expected = (120, 4.5, None)
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_timing",
                return_value=expected,
            ),
        ):
            assert _get_process_timing(123) == expected

    @pytest.mark.parametrize(
        "error",
        [
            OSError("boom"),
            AttributeError("boom"),
            TypeError("boom"),
            ValueError("boom"),
        ],
    )
    def test_get_process_timing_windows_dispatch_handles_lookup_error(
        self, error: Exception
    ) -> None:
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_timing",
                side_effect=error,
            ),
        ):
            assert _get_process_timing(123) == (None, None, None)

    def test_get_process_memory_windows_dispatch(self) -> None:
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_memory_mb",
                return_value=64.0,
            ),
        ):
            assert _get_process_memory_mb(123) == 64.0

    @pytest.mark.parametrize(
        "error",
        [
            OSError("boom"),
            AttributeError("boom"),
            TypeError("boom"),
            ValueError("boom"),
        ],
    )
    def test_get_process_memory_windows_dispatch_handles_lookup_error(
        self, error: Exception
    ) -> None:
        with (
            patch(
                "gptme.hooks.workspace_agents.platform.system", return_value="Windows"
            ),
            patch(
                "gptme.hooks.workspace_agents._get_windows_process_memory_mb",
                side_effect=error,
            ),
        ):
            assert _get_process_memory_mb(123) is None


class TestFormatAgentLineMemory:
    """Tests for memory formatting in _format_agent_line."""

    def test_memory_rendered_when_present(self) -> None:
        agent = AgentInfo(
            pid=123,
            runtime="gptme",
            cwd="/tmp",
            mode="interactive",
            uptime_seconds=60,
            memory_mb=42.0,
        )
        line = _format_agent_line(agent)
        assert "mem=42MB" in line

    def test_memory_omitted_when_missing(self) -> None:
        agent = AgentInfo(
            pid=123,
            runtime="gptme",
            cwd="/tmp",
            mode="interactive",
            uptime_seconds=60,
            memory_mb=None,
        )
        line = _format_agent_line(agent)
        assert "mem=" not in line


class TestFormatDuration:
    def test_seconds(self) -> None:
        assert _format_duration(45) == "45s"

    def test_minutes(self) -> None:
        assert _format_duration(300) == "5m"

    def test_hours(self) -> None:
        assert _format_duration(7200) == "2h00m"

    def test_days(self) -> None:
        assert _format_duration(90000) == "1d1h"


# ---------------------------------------------------------------------------
#  Staleness assessment
# ---------------------------------------------------------------------------


class TestStaleness:
    def test_fresh_process_not_stale(self) -> None:
        agent = AgentInfo(
            pid=1,
            runtime="gptme",
            cwd="/tmp",
            mode="autonomous",
            uptime_seconds=60,
            cpu_seconds=5.0,
        )
        assess_staleness(agent)
        assert agent.stale is False

    def test_zombie_always_stale(self) -> None:
        agent = AgentInfo(
            pid=1,
            runtime="gptme",
            cwd="/tmp",
            mode="interactive",
            uptime_seconds=10,
            process_state="Z",
        )
        assess_staleness(agent)
        assert agent.stale is True
        assert "zombie" in (agent.stale_reason or "")

    def test_stopped_always_stale(self) -> None:
        agent = AgentInfo(
            pid=1,
            runtime="gptme",
            cwd="/tmp",
            mode="interactive",
            uptime_seconds=10,
            process_state="T",
        )
        assess_staleness(agent)
        assert agent.stale is True
        assert "stopped" in (agent.stale_reason or "")

    def test_old_low_cpu_stale(self) -> None:
        agent = AgentInfo(
            pid=1,
            runtime="claude-code",
            cwd="/tmp",
            mode="autonomous",
            uptime_seconds=10000,
            cpu_seconds=0.5,
        )
        assess_staleness(agent)
        assert agent.stale is True
        assert "utilization" in (agent.stale_reason or "")

    def test_old_high_cpu_not_stale(self) -> None:
        agent = AgentInfo(
            pid=1,
            runtime="claude-code",
            cwd="/tmp",
            mode="autonomous",
            uptime_seconds=10000,
            cpu_seconds=500.0,
        )
        assess_staleness(agent)
        assert agent.stale is False

    def test_server_never_stale(self) -> None:
        agent = AgentInfo(
            pid=1,
            runtime="gptme",
            cwd="/tmp",
            mode="server",
            uptime_seconds=999999,
            cpu_seconds=1.0,
        )
        assess_staleness(agent)
        assert agent.stale is False

    def test_no_uptime_no_assessment(self) -> None:
        agent = AgentInfo(pid=1, runtime="gptme", cwd="/tmp")
        assess_staleness(agent)
        assert agent.stale is False

    def test_extremely_old_stale_regardless_of_cpu(self) -> None:
        """3x beyond threshold → stale even with some CPU activity."""
        agent = AgentInfo(
            pid=1,
            runtime="gptme",
            cwd="/tmp",
            mode="autonomous",
            uptime_seconds=25000,
            cpu_seconds=100.0,
        )
        assess_staleness(agent)
        assert agent.stale is True
        assert "3x beyond" in (agent.stale_reason or "")


# ---------------------------------------------------------------------------
#  Scan agents (with mocking)
# ---------------------------------------------------------------------------


class TestScanAgents:
    @staticmethod
    def _write_claude_session(
        project_dir: Path,
        session_id: str,
        timestamp: float,
        prompt: str,
    ) -> None:
        ts = datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(
            timespec="milliseconds"
        )
        records = [
            {
                "type": "permission-mode",
                "permissionMode": "default",
                "sessionId": session_id,
            },
            {
                "type": "user",
                "timestamp": ts.replace("+00:00", "Z"),
                "sessionId": session_id,
                "message": {"role": "user", "content": prompt},
            },
        ]
        session_path = project_dir / f"{session_id}.jsonl"
        session_path.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )

    def test_empty_when_no_agents(self) -> None:
        with patch("gptme.hooks.workspace_agents._get_all_cmdlines", return_value={}):
            assert scan_agents() == []

    def test_skips_own_pid(self) -> None:
        my_pid = os.getpid()
        with patch(
            "gptme.hooks.workspace_agents._get_all_cmdlines",
            return_value={my_pid: ["gptme"]},
        ):
            assert scan_agents() == []

    def test_detects_gptme_in_workspace(self) -> None:
        fake_pid = 99990
        workspace = "/home/bob/project"

        with (
            patch(
                "gptme.hooks.workspace_agents._get_all_cmdlines",
                return_value={fake_pid: ["gptme", "--model", "opus", "-n"]},
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_cwd", return_value=workspace
            ),
            patch("gptme.hooks.workspace_agents._get_git_branch", return_value="main"),
            patch(
                "gptme.hooks.workspace_agents._get_process_timing",
                return_value=(120, 5.0, "S"),
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_memory_mb",
                return_value=None,
            ),
            patch("os.path.realpath", side_effect=lambda p: p),
        ):
            agents = scan_agents(workspace=workspace)
            assert len(agents) == 1
            assert agents[0].runtime == "gptme"
            assert agents[0].model == "opus"
            assert agents[0].mode == "autonomous"
            assert agents[0].branch == "main"

    def test_filters_by_workspace(self) -> None:
        fake_pid = 99991

        with (
            patch(
                "gptme.hooks.workspace_agents._get_all_cmdlines",
                return_value={fake_pid: ["claude", "-p", "hello"]},
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_cwd",
                return_value="/other/project",
            ),
            patch("os.path.realpath", side_effect=lambda p: p),
        ):
            agents = scan_agents(workspace="/home/bob/project")
            assert len(agents) == 0

    def test_claude_uses_matched_session_not_newest_workspace_jsonl(
        self, tmp_path: Path
    ) -> None:
        import gptme.hooks.workspace_agents as mod

        fake_pid = 99992
        fixed_now = 1_760_000_000.0
        workspace = "/workspace"
        project_dir = tmp_path / ".claude" / "projects" / "-workspace"
        project_dir.mkdir(parents=True)

        prompt = "hello bob bootstrap investigate session mapping"
        self._write_claude_session(
            project_dir,
            "matched-session",
            fixed_now - 1005,
            prompt,
        )
        self._write_claude_session(
            project_dir,
            "closer-but-wrong",
            fixed_now - 1002,
            "some unrelated command",
        )
        self._write_claude_session(
            project_dir,
            "newest-but-wrong",
            fixed_now - 15,
            "fresh session that should not be reused",
        )

        mod._CLAUDE_SESSION_INDEX.clear()
        with (
            patch(
                "gptme.hooks.workspace_agents._get_all_cmdlines",
                return_value={
                    fake_pid: [
                        "claude",
                        "--dangerously-skip-permissions",
                        "hello",
                        "bob",
                        "bootstrap",
                        "investigate",
                        "session",
                        "mapping",
                    ]
                },
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_cwd",
                return_value=workspace,
            ),
            patch("gptme.hooks.workspace_agents._get_git_branch", return_value="main"),
            patch(
                "gptme.hooks.workspace_agents._get_process_timing",
                return_value=(1000, 5.0, "S"),
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_memory_mb",
                return_value=None,
            ),
            patch("gptme.hooks.workspace_agents.time.time", return_value=fixed_now),
            patch("gptme.hooks.workspace_agents.Path.home", return_value=tmp_path),
            patch("os.path.realpath", side_effect=lambda p: p),
        ):
            agents = scan_agents(workspace=workspace)

        assert len(agents) == 1
        assert agents[0].conversation_id == "matched-session"

    def test_claude_returns_none_when_time_only_match_is_ambiguous(
        self, tmp_path: Path
    ) -> None:
        import gptme.hooks.workspace_agents as mod

        fixed_now = 1_760_000_000.0
        project_dir = tmp_path / ".claude" / "projects" / "-workspace"
        project_dir.mkdir(parents=True)

        self._write_claude_session(project_dir, "session-a", fixed_now - 604, "tiny")
        self._write_claude_session(project_dir, "session-b", fixed_now - 596, "tiny")

        mod._CLAUDE_SESSION_INDEX.clear()
        with (
            patch("gptme.hooks.workspace_agents.time.time", return_value=fixed_now),
            patch("gptme.hooks.workspace_agents.Path.home", return_value=tmp_path),
        ):
            resolved = mod._resolve_claude_conversation_id(project_dir, "", 600)

        assert resolved is None

    def test_claude_reads_list_format_content_blocks(self, tmp_path: Path) -> None:
        """_read_claude_session_metadata handles list-of-content-blocks format."""
        import gptme.hooks.workspace_agents as mod

        fixed_now = 1_760_000_000.0
        project_dir = tmp_path / ".claude" / "projects" / "-workspace"
        project_dir.mkdir(parents=True)

        prompt = "investigate list content block format handling in session reader"
        ts = datetime.fromtimestamp(fixed_now - 500, tz=timezone.utc).isoformat(
            timespec="milliseconds"
        )
        records = [
            {"type": "permission-mode", "permissionMode": "default", "sessionId": "ls"},
            {
                "type": "user",
                "timestamp": ts.replace("+00:00", "Z"),
                "sessionId": "ls",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                },
            },
        ]
        session_path = project_dir / "ls.jsonl"
        session_path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
        )

        mod._CLAUDE_SESSION_INDEX.clear()
        with (
            patch("gptme.hooks.workspace_agents.time.time", return_value=fixed_now),
            patch("gptme.hooks.workspace_agents.Path.home", return_value=tmp_path),
        ):
            resolved = mod._resolve_claude_conversation_id(project_dir, prompt, 500)

        assert resolved == "ls"

    def test_claude_session_lookup_caps_recent_file_scan(self, tmp_path: Path) -> None:
        import gptme.hooks.workspace_agents as mod

        fixed_now = 1_760_000_000.0
        project_dir = tmp_path / ".claude" / "projects" / "-workspace"
        project_dir.mkdir(parents=True)

        for i in range(6):
            session_id = f"session-{i}"
            prompt = f"recent prompt {i} for bounded scan"
            timestamp = fixed_now - (300 - i)
            self._write_claude_session(project_dir, session_id, timestamp, prompt)
            session_path = project_dir / f"{session_id}.jsonl"
            os.utime(session_path, (timestamp, timestamp))

        read_count = 0
        original = mod._read_claude_session_metadata

        def counting_reader(session_file: Path) -> tuple[float | None, str | None]:
            nonlocal read_count
            read_count += 1
            return original(session_file)

        mod._CLAUDE_SESSION_INDEX.clear()
        with (
            patch("gptme.hooks.workspace_agents._CLAUDE_SESSION_SCAN_LIMIT", 3),
            patch(
                "gptme.hooks.workspace_agents._read_claude_session_metadata",
                side_effect=counting_reader,
            ),
            patch("gptme.hooks.workspace_agents.time.time", return_value=fixed_now),
        ):
            resolved = mod._resolve_claude_conversation_id(
                project_dir,
                "recent prompt 5 for bounded scan",
                295,
            )

        assert resolved == "session-5"
        assert read_count == 3

    def test_skips_claude_session_lookup_for_stale_process(
        self, tmp_path: Path
    ) -> None:
        fake_pid = 99993
        workspace = "/workspace"
        project_dir = tmp_path / ".claude" / "projects" / "-workspace"
        project_dir.mkdir(parents=True)

        self._write_claude_session(
            project_dir,
            "stale-session",
            1_760_000_000.0 - 600,
            "stale session should not trigger lookup",
        )

        with (
            patch(
                "gptme.hooks.workspace_agents._get_all_cmdlines",
                return_value={fake_pid: ["claude", "-p", "hello"]},
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_cwd",
                return_value=workspace,
            ),
            patch("gptme.hooks.workspace_agents._get_git_branch", return_value="main"),
            patch(
                "gptme.hooks.workspace_agents._get_process_timing",
                return_value=(400_000, 700.0, "S"),
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_memory_mb",
                return_value=None,
            ),
            patch("gptme.hooks.workspace_agents.Path.home", return_value=tmp_path),
            patch(
                "gptme.hooks.workspace_agents._resolve_claude_conversation_id"
            ) as mock_resolve,
            patch("os.path.realpath", side_effect=lambda p: p),
        ):
            agents = scan_agents(workspace=workspace)

        assert len(agents) == 1
        assert agents[0].stale is True
        assert agents[0].conversation_id is None
        mock_resolve.assert_not_called()

    def test_keeps_codex_interactive_and_autonomous_rows_separate(self) -> None:
        cmdlines = {
            99991: ["codex", "--model", "gpt-5", "Inspect status"],
            99992: ["codex", "exec", "--model", "gpt-5", "Run tests"],
        }

        with (
            patch(
                "gptme.hooks.workspace_agents._get_all_cmdlines",
                return_value=cmdlines,
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_cwd",
                return_value="/home/bob/project",
            ),
            patch("gptme.hooks.workspace_agents._get_git_branch", return_value="main"),
            patch(
                "gptme.hooks.workspace_agents._get_process_timing",
                return_value=(120, 5.0, "S"),
            ),
            patch(
                "gptme.hooks.workspace_agents._get_process_memory_mb",
                return_value=None,
            ),
            patch("os.path.realpath", side_effect=lambda p: p),
        ):
            agents = scan_agents(workspace="/home/bob/project")

        assert [agent.mode for agent in agents] == ["interactive", "autonomous"]


# ---------------------------------------------------------------------------
#  Session start hook
# ---------------------------------------------------------------------------


class TestSessionStartHook:
    def test_no_workspace(self) -> None:
        msgs = list(session_start_agents(Path("/tmp/log"), None, []))
        assert len(msgs) == 0

    def test_no_agents_found(self) -> None:
        with patch("gptme.hooks.workspace_agents.scan_agents", return_value=[]):
            msgs = list(session_start_agents(Path("/tmp/log"), Path("/workspace"), []))
            assert len(msgs) == 0

    def test_warns_on_active_agents(self) -> None:
        fake_agent = AgentInfo(
            pid=12345,
            runtime="claude-code",
            cwd="/workspace",
            model="opus",
            mode="autonomous",
            branch="main",
        )
        with patch(
            "gptme.hooks.workspace_agents.scan_agents", return_value=[fake_agent]
        ):
            msgs = list(session_start_agents(Path("/tmp/log"), Path("/workspace"), []))
            assert len(msgs) == 1
            assert isinstance(msgs[0], Message)
            assert "agent(s) detected" in msgs[0].content
            assert "claude-code" in msgs[0].content
            assert "worktree" in msgs[0].content

    def test_stale_agents_noted_separately(self) -> None:
        stale_agent = AgentInfo(
            pid=11111,
            runtime="gptme",
            cwd="/workspace",
            mode="autonomous",
            stale=True,
            stale_reason="zombie",
        )
        with patch(
            "gptme.hooks.workspace_agents.scan_agents", return_value=[stale_agent]
        ):
            msgs = list(session_start_agents(Path("/tmp/log"), Path("/workspace"), []))
            assert len(msgs) == 1
            assert isinstance(msgs[0], Message)
            assert "stale" in msgs[0].content.lower()

    def test_scan_failure_handled_gracefully(self) -> None:
        with patch(
            "gptme.hooks.workspace_agents.scan_agents",
            side_effect=PermissionError("no /proc access"),
        ):
            msgs = list(session_start_agents(Path("/tmp/log"), Path("/workspace"), []))
            assert len(msgs) == 0


# ---------------------------------------------------------------------------
#  Periodic monitoring (step_pre hook)
# ---------------------------------------------------------------------------


class TestStepPreAgents:
    """Tests for step_pre_agents — periodic arrival/departure detection."""

    @pytest.fixture(autouse=True)
    def reset_tracking(self) -> None:
        """Reset module-level tracking state between tests."""
        import gptme.hooks.workspace_agents as mod

        mod._known_agents = {}
        mod._workspace_path = None
        mod._last_scan_time = 0.0
        return

    def _make_manager(self) -> Any:
        """Create a minimal mock LogManager."""
        from types import SimpleNamespace

        return SimpleNamespace(workspace=Path("/workspace"))

    def test_no_workspace_no_scan(self) -> None:
        """If workspace was never set (e.g. no session_start), no scan happens."""
        msgs = list(step_pre_agents(self._make_manager()))
        assert len(msgs) == 0

    def test_throttled_no_repeat(self) -> None:
        """Scans are throttled — won't rescan within _SCAN_INTERVAL."""
        import time

        _init_tracking("/workspace", [])

        import gptme.hooks.workspace_agents as mod

        mod._last_scan_time = time.time()  # Just scanned

        with patch("gptme.hooks.workspace_agents.scan_agents") as mock_scan:
            msgs = list(step_pre_agents(self._make_manager()))
            mock_scan.assert_not_called()
            assert len(msgs) == 0

    def test_detects_new_arrival(self) -> None:
        """A new agent appearing triggers an arrival message."""
        _init_tracking("/workspace", [])

        import gptme.hooks.workspace_agents as mod

        mod._last_scan_time = 0.0  # Force rescan

        new_agent = AgentInfo(
            pid=55555,
            runtime="claude-code",
            cwd="/workspace",
            model="opus",
            mode="autonomous",
        )
        with patch(
            "gptme.hooks.workspace_agents.scan_agents", return_value=[new_agent]
        ):
            msgs = list(step_pre_agents(self._make_manager()))
            assert len(msgs) == 1
            assert isinstance(msgs[0], Message)
            assert "arrived" in msgs[0].content.lower()
            assert "claude-code" in msgs[0].content

    def test_detects_departure(self) -> None:
        """An agent disappearing triggers a departure message."""
        existing = AgentInfo(
            pid=44444,
            runtime="gptme",
            cwd="/workspace",
            mode="interactive",
        )
        _init_tracking("/workspace", [existing])

        import gptme.hooks.workspace_agents as mod

        mod._last_scan_time = 0.0  # Force rescan

        with patch("gptme.hooks.workspace_agents.scan_agents", return_value=[]):
            msgs = list(step_pre_agents(self._make_manager()))
            assert len(msgs) == 1
            assert isinstance(msgs[0], Message)
            assert "departed" in msgs[0].content.lower()
            assert "gptme" in msgs[0].content

    def test_stale_arrival_suppressed(self) -> None:
        """Stale agents arriving don't produce messages."""
        _init_tracking("/workspace", [])

        import gptme.hooks.workspace_agents as mod

        mod._last_scan_time = 0.0

        stale = AgentInfo(
            pid=66666,
            runtime="aider",
            cwd="/workspace",
            stale=True,
            stale_reason="zombie",
        )
        with patch("gptme.hooks.workspace_agents.scan_agents", return_value=[stale]):
            msgs = list(step_pre_agents(self._make_manager()))
            # Stale arrivals are tracked but don't produce messages
            assert len(msgs) == 0

    def test_scan_failure_in_periodic(self) -> None:
        """Periodic scan failures are handled gracefully."""
        _init_tracking("/workspace", [])

        import gptme.hooks.workspace_agents as mod

        mod._last_scan_time = 0.0

        with patch(
            "gptme.hooks.workspace_agents.scan_agents",
            side_effect=OSError("permission denied"),
        ):
            msgs = list(step_pre_agents(self._make_manager()))
            assert len(msgs) == 0
