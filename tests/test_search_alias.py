"""Tests for `gptme search` alias and gptme-* plugin dispatch."""

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import ANY, patch

import click
import pytest
from click.testing import CliRunner

from gptme.cli.main import main
from gptme.tui.main import main as tui


@pytest.fixture(autouse=True)
def _no_same_env_gptme_util(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the mocked PATH lookup the only gptme-util source in this module.

    Otherwise the real gptme-util beside the test interpreter wins.
    """
    monkeypatch.setattr("gptme.cli.main._env_bin_dir", lambda: tmp_path)


_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner():
    return CliRunner()


class TestSearchAlias:
    def test_search_calls_search_chats(self, runner: CliRunner):
        """gptme search QUERY delegates to search_chats."""
        with patch("gptme.tools.chats.search_chats") as mock_search:
            result = runner.invoke(main, ["search", "flask migration"])
        assert result.exit_code == 0
        mock_search.assert_called_once_with(
            "flask migration", max_results=20, context_lines=1, max_matches=1
        )

    def test_search_multiword_query_joined(self, runner: CliRunner):
        """gptme search word1 word2 joins terms into a single query."""
        with patch("gptme.tools.chats.search_chats") as mock_search:
            result = runner.invoke(main, ["search", "flask", "migration"])
        assert result.exit_code == 0
        mock_search.assert_called_once_with(
            "flask migration", max_results=20, context_lines=1, max_matches=1
        )

    def test_search_empty_query_errors(self, runner: CliRunner):
        """gptme search with no query prints an error."""
        result = runner.invoke(main, ["search"])
        assert result.exit_code != 0
        assert "Usage:" in result.output or "query" in result.output.lower()

    def test_search_does_not_intercept_non_search_prompts(self, runner: CliRunner):
        """gptme 'search for recipes' is not intercepted by the search alias.

        prompts[0] == "search for recipes" (one string), not "search".
        """
        with (
            patch("gptme.tools.chats.search_chats") as mock_search,
            patch.object(
                importlib.import_module("gptme.chat"), "chat", return_value=False
            ),
        ):
            runner.invoke(
                main,
                ["--non-interactive", "--no-confirm", "search for recipes"],
            )
        # search_chats must NOT be called — this is a regular chat prompt
        mock_search.assert_not_called()

    def test_help_mentions_search(self, runner: CliRunner):
        """gptme --help mentions the search shortcut."""
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "search" in result.output.lower()

    def test_search_does_not_swallow_version(self, runner: CliRunner):
        """gptme --version search QUERY shows version, not search results."""
        with patch("gptme.tools.chats.search_chats") as mock_search:
            result = runner.invoke(main, ["--version", "search", "anything"])
        assert result.exit_code == 0
        mock_search.assert_not_called()
        assert re.search(r"\d+\.\d+\.\d+", result.output), (
            f"Expected version output (X.Y.Z), got: {result.output!r}"
        )

    def test_search_does_not_swallow_version_json(self, runner: CliRunner):
        """gptme --version-json search QUERY shows version JSON, not search results."""
        with patch("gptme.tools.chats.search_chats") as mock_search:
            result = runner.invoke(main, ["--version-json", "search", "anything"])
        assert result.exit_code == 0
        mock_search.assert_not_called()
        assert "{" in result.output or "version" in result.output.lower()

    def test_search_suppressed_after_double_dash(self, runner: CliRunner):
        """gptme -- search treats search as a prompt, not the search alias."""
        with (
            patch("gptme.tools.chats.search_chats") as mock_search,
            patch("gptme.cli.main.shutil.which", return_value=None),
            patch.object(
                importlib.import_module("gptme.chat"), "chat", return_value=False
            ) as mock_chat,
        ):
            result = runner.invoke(main, ["--", "search"])
        assert result.exit_code == 0
        mock_search.assert_not_called()
        prompt_msgs = mock_chat.call_args.args[0]
        assert [msg.content for msg in prompt_msgs] == ["search"]


class TestPluginDispatch:
    def test_plugin_found_in_path_is_executed(self, runner: CliRunner):
        """gptme sessions delegates to gptme-sessions if found in PATH."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-sessions",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            # Use only positional args — gptme CLI rejects unknown --flags before dispatch
            result = runner.invoke(main, ["sessions"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(["/usr/local/bin/gptme-sessions"])

    def test_plugin_options_are_forwarded(self, runner: CliRunner):
        """gptme sessions --format json forwards option-like plugin arguments."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-sessions",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["sessions", "--format", "json"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-sessions", "--format", "json"]
        )

    def test_plugin_not_found_falls_through(self, runner: CliRunner):
        """gptme unknowncmd with no gptme-unknowncmd in PATH falls through to normal CLI."""
        with (
            patch("gptme.cli.main.shutil.which", return_value=None),
            patch.object(
                importlib.import_module("gptme.chat"), "chat", return_value=False
            ),
        ):
            # Normal CLI starts a chat session; shutil.which returning None means no dispatch
            runner.invoke(main, ["unknowncmd"])

    def test_plugin_dispatch_skipped_for_version_flag(self, runner: CliRunner):
        """gptme --version sessions does not trigger plugin dispatch."""
        with (
            patch("gptme.cli.main.subprocess.call") as mock_call,
        ):
            result = runner.invoke(main, ["--version", "sessions"])
        assert result.exit_code == 0
        # --version may run git to find the version, so look at what was called.
        commands = [Path(c.args[0][0]).stem for c in mock_call.call_args_list]
        assert not [c for c in commands if c.startswith("gptme")]

    def test_plugin_dispatch_suppressed_after_double_dash(self, runner: CliRunner):
        """gptme -- sessions treats sessions as a prompt, not a plugin."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-sessions",
            ),
            patch("gptme.cli.main.subprocess.call") as mock_call,
            patch.object(
                importlib.import_module("gptme.chat"), "chat", return_value=False
            ),
        ):
            result = runner.invoke(main, ["--", "sessions"])
        assert result.exit_code == 0
        mock_call.assert_not_called()

    def test_help_mentions_plugin_dispatch(self, runner: CliRunner):
        """gptme --help mentions the plugin dispatch mechanism."""
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "gptme-" in result.output


class TestUtilSubcommandMirroring:
    def test_util_subcmd_delegates_to_gptme_util(self, runner: CliRunner):
        """gptme chats [args] delegates to gptme-util chats [args]."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["chats"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-util", "chats"], env=ANY
        )

    def test_util_subcmd_passes_all_args(self, runner: CliRunner):
        """gptme chats list passes 'chats list' to gptme-util."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["chats", "list"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-util", "chats", "list"], env=ANY
        )

    def test_util_subcmd_forwards_nested_help(self, runner: CliRunner):
        """gptme chats list --help shows the mirrored command's help."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["chats", "list", "--help"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-util", "chats", "list", "--help"], env=ANY
        )

    def test_util_subcmd_forwards_nested_help_with_leading_flag(
        self, runner: CliRunner
    ):
        """gptme --verbose chats list --help forwards --help to gptme-util."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["--verbose", "chats", "list", "--help"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-util", "chats", "list", "--help"], env=ANY
        )

    def test_util_subcmd_forwards_nested_help_with_leading_value_option(
        self, runner: CliRunner
    ):
        """gptme --model gpt-4 chats list --help forwards --help to gptme-util.

        The option value 'gpt-4' must not be mistaken for the first positional.
        """
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(
                main, ["--model", "gpt-4", "chats", "list", "--help"]
            )
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-util", "chats", "list", "--help"], env=ANY
        )

    def test_util_subcmd_forwards_nested_help_with_grouped_short_option(
        self, runner: CliRunner
    ):
        """gptme -vm gpt-4 chats list --help forwards --help to gptme-util.

        '-v' is a flag and '-m' is a value option; the grouped token '-vm' must
        cause the scanner to skip the next token ('gpt-4') so that 'chats' is
        found as the first positional.
        """
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["-vm", "gpt-4", "chats", "list", "--help"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-util", "chats", "list", "--help"], env=ANY
        )

    def test_util_subcmd_forwards_nested_help_with_inline_value_short_option(
        self, runner: CliRunner
    ):
        """gptme -mgpt-4 chats list --help forwards --help to gptme-util.

        '-mgpt-4' is a short option with the value attached inline (no space).
        The scanner must not skip the next token ('chats') — the value is already
        embedded in the token, so 'chats' is the first true positional.
        """
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["-mgpt-4", "chats", "list", "--help"])
        assert result.exit_code == 0
        mock_call.assert_called_once_with(
            ["/usr/local/bin/gptme-util", "chats", "list", "--help"], env=ANY
        )

    def test_util_subcmd_after_double_dash_suppresses_dispatch(self):
        """The '--' sentinel suppresses utility dispatch.

        We test parse_args via make_context (which runs parse_args but not the
        main() body) to avoid triggering LLM initialisation in the test.
        """
        with patch("gptme.cli.main.shutil.which", return_value=None):
            ctx = main.make_context("gptme", ["--", "chats", "list"])
        assert ctx.meta.get("shortcut_dispatch_suppressed", False)

    def test_util_subcmd_after_unknown_option_does_not_dispatch(
        self, runner: CliRunner
    ):
        """Unknown leading long options fail without utility dispatch."""
        with (
            patch("gptme.cli.main.shutil.which", return_value=None),
            patch("gptme.cli.main.subprocess.call") as mock_call,
        ):
            result = runner.invoke(main, ["--bogus", "chats", "list", "--help"])
        assert "No such option" in result.output
        assert "--bogus" in result.output
        assert result.exit_code == 2
        mock_call.assert_not_called()

    def test_util_subcmd_after_unknown_short_option_does_not_dispatch(
        self, runner: CliRunner
    ):
        """Unknown leading short options fail without utility dispatch."""
        with (
            patch("gptme.cli.main.shutil.which", return_value=None),
            patch("gptme.cli.main.subprocess.call") as mock_call,
        ):
            result = runner.invoke(main, ["-x", "chats", "list", "--help"])
        assert "No such option" in result.output
        assert "-x" in result.output
        assert result.exit_code == 2
        mock_call.assert_not_called()

    def test_util_subcmd_skipped_for_version_flag(self, runner: CliRunner):
        """gptme --version chats does not trigger gptme-util dispatch."""
        with patch("gptme.cli.main.subprocess.call") as mock_call:
            result = runner.invoke(main, ["--version", "chats"])
        assert result.exit_code == 0
        # --version may run git to find the version, so look at what was called.
        commands = [Path(c.args[0][0]).stem for c in mock_call.call_args_list]
        assert not [c for c in commands if c.startswith("gptme")]

    def test_util_subcommands_all_known(self):
        """UTIL_SUBCOMMANDS contains expected gptme-util subcommands."""
        from gptme.cli.util import UTIL_SUBCOMMANDS

        for expected in ("chats", "tools", "skills", "models", "context"):
            assert expected in UTIL_SUBCOMMANDS

    def test_util_subcmd_takes_priority_over_path_dispatch(self, runner: CliRunner):
        """gptme chats delegates to gptme-util, not a hypothetical gptme-chats binary."""
        calls: list = []

        def fake_which(cmd: str) -> str | None:
            if cmd == "gptme-util":
                return "/usr/local/bin/gptme-util"
            if cmd == "gptme-chats":
                return "/usr/local/bin/gptme-chats"
            return None

        def fake_call(args: list, **kwargs) -> int:
            calls.append(args)
            return 0

        with (
            patch("gptme.cli.main.shutil.which", side_effect=fake_which),
            patch("gptme.cli.main.subprocess.call", side_effect=fake_call),
        ):
            runner.invoke(main, ["chats"])

        assert calls == [["/usr/local/bin/gptme-util", "chats"]]

    def test_help_mentions_util_subcommand_shortcut(self, runner: CliRunner):
        """gptme --help describes the gptme-util subcommand shortcut."""
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        # Help text should describe that gptme-util subcommands work directly
        assert "chats" in result.output

    def test_util_subcmd_errors_when_gptme_util_not_installed(self, runner: CliRunner):
        """gptme chats exits with code 1 and an actionable error when gptme-util is absent."""
        with patch("gptme.cli.main.shutil.which", return_value=None):
            result = runner.invoke(main, ["chats"])
        assert result.exit_code == 1
        assert "gptme-util" in result.output

    def test_util_subcmd_propagates_parent_prog_env(self, runner: CliRunner):
        """Forwarded gptme-util subprocesses receive GPTME_PARENT_PROG=gptme."""
        with (
            patch(
                "gptme.cli.main.shutil.which",
                return_value="/usr/local/bin/gptme-util",
            ),
            patch("gptme.cli.main.subprocess.call", return_value=0) as mock_call,
        ):
            result = runner.invoke(main, ["chats"])
        assert result.exit_code == 0
        mock_call.assert_called_once()
        _args, kwargs = mock_call.call_args
        assert kwargs["env"]["GPTME_PARENT_PROG"] == "gptme"


def _util_stats_days_zero_output(*, parent_prog: str | None) -> str:
    """Invoke gptme-util stats --days 0 in a fresh interpreter.

    GPTME_PARENT_PROG is applied at import time, so this cannot use CliRunner
    in the already-imported test process.
    """
    env = os.environ.copy()
    if parent_prog is None:
        env.pop("GPTME_PARENT_PROG", None)
    else:
        env["GPTME_PARENT_PROG"] = parent_prog
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(_REPO_ROOT) if not existing else f"{_REPO_ROOT}{os.pathsep}{existing}"
    )
    code = (
        "import sys\n"
        "sys.argv[0] = 'gptme-util'\n"
        "from gptme.cli.util import main\n"
        "raise SystemExit(main())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, "stats", "--days", "0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return (result.stderr or "") + (result.stdout or "")


class TestUtilParentProgName:
    def test_forwarded_validation_error_uses_gptme_program_name(self):
        """gptme stats --days 0 must not leak the gptme-util implementation name."""
        output = _util_stats_days_zero_output(parent_prog="gptme")
        assert "Usage: gptme stats" in output
        assert "Try 'gptme stats --help'" in output
        assert "gptme-util" not in output

    def test_direct_validation_error_keeps_gptme_util_program_name(self):
        """Direct gptme-util invocation is unchanged when the parent marker is absent."""
        output = _util_stats_days_zero_output(parent_prog=None)
        assert "Usage: gptme-util stats" in output
        assert "Try 'gptme-util stats --help'" in output


@pytest.mark.parametrize(
    ("args", "unknown"),
    [
        (["--modle", "gpt-4o", "fix the bug"], "--modle"),
        (["--modle=gpt-4o", "fix the bug"], "--modle"),
        (["-c", "fix the bug"], "-c"),
        (["-nx", "fix the bug"], "-x"),
        (["--workspace", ".", "--modle", "fix the bug"], "--modle"),
    ],
)
def test_unknown_leading_option_never_starts_session(
    runner: CliRunner, args: list[str], unknown: str
) -> None:
    with patch.object(main, "callback") as session:
        result = runner.invoke(main, args)
    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
    assert unknown in result.output
    if unknown == "--modle":
        assert "Did you mean" in result.output
        assert "--model" in result.output
    session.assert_not_called()


@pytest.mark.parametrize("args", [["--", "--modle"], ["hello", "--modle"]])
def test_option_like_prompt_text_is_preserved(args: list[str]) -> None:
    with main.make_context("gptme", args) as ctx:
        assert ctx.params["prompts"][-1] == "--modle"


@pytest.mark.parametrize(
    "args",
    [
        ["hello", "-", "- item"],
        ["- item"],
        ["-  item", "-m", "mock/echo"],
        ["hello", "-", "- item", "--model", "mock/echo"],
    ],
)
@pytest.mark.parametrize("command", [main, tui], ids=["gptme", "gptme-tui"])
def test_markdown_list_item_prompt_is_not_an_option(
    command: click.Command, args: list[str]
) -> None:
    # Click used to split "- item" as a short-option cluster: "-t em".
    with command.make_context("gptme", args[:]) as ctx:
        item = next(a for a in args if a[:1] == "-" and a[1:2].isspace())
        assert item in ctx.params["prompts"]
        assert not ctx.params.get("tool_allowlist")
        assert "\ue000" not in "".join(ctx.params["prompts"])
        if "mock/echo" in args:
            assert ctx.params["model"] == "mock/echo"


@pytest.mark.parametrize("command", [main, tui], ids=["gptme", "gptme-tui"])
@pytest.mark.parametrize("option", ["-w", "-vw", "-vvw", "-vw- workspace"])
def test_dash_text_workspace_option_value_is_kept(
    command: click.Command,
    option: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "- workspace"
    workspace.mkdir()
    args = [option]
    if option != "-vw- workspace":
        args.append("- workspace")
    with command.make_context("gptme", [*args, "- item"]) as ctx:
        assert Path(ctx.params["workspace"]).resolve() == workspace
        assert ctx.params["prompts"] == ("- item",)


@pytest.mark.parametrize(
    ("args", "resume", "prompts"),
    [
        (["-r", "- item"], "", ("- item",)),
        (["--resume", "- item"], "", ("- item",)),
        (["-vr", "- item"], "", ("- item",)),
        (["-r", "- item", "-m", "mock/echo"], "", ("- item",)),
        (["hello", "-r", "- item"], "", ("hello", "- item")),
        (["-r", "my-conv", "- item"], "my-conv", ("- item",)),
        (["--resume=my-conv", "- item"], "my-conv", ("- item",)),
        (["-rmy-conv", "- item"], "my-conv", ("- item",)),
        (["-r", "-", "- item"], "-", ("- item",)),
        (["-r", "--", "- item"], "", ("- item",)),
        (["-r", "-m", "mock/echo", "- item"], "", ("- item",)),
    ],
)
def test_tui_optional_resume_value_keeps_dash_text_prompt(
    args: list[str], resume: str, prompts: tuple[str, ...]
) -> None:
    with tui.make_context("gptme-tui", args[:]) as ctx:
        assert ctx.params["resume"] == resume
        assert ctx.params["prompts"] == prompts
        assert not ctx.params.get("tool_allowlist")
        assert ctx.params["model"] == ("mock/echo" if "mock/echo" in args else None)


@pytest.mark.parametrize("command", [main, tui], ids=["gptme", "gptme-tui"])
@pytest.mark.parametrize(
    "literal",
    [
        "\ue000gptme-dash-text-0",
        "\ue000gptme-dash-text-1",
        "\ue000gptme-dash-text-0\ue000",
        "x\ue000gptme-dash-text-",
    ],
)
def test_placeholder_shaped_argument_is_kept_literally(
    command: click.Command, literal: str
) -> None:
    with command.make_context("gptme", ["- item", literal, "-  other"]) as ctx:
        assert ctx.params["prompts"] == ("- item", literal, "-  other")


def test_option_value_that_names_an_option_does_not_consume_prompt() -> None:
    with main.make_context("gptme", ["--system", "--model", "- item"]) as ctx:
        assert ctx.params["prompt_system"] == "--model"
        assert ctx.params["prompts"] == ("- item",)
        assert not ctx.params["tool_allowlist"]


def test_markdown_list_item_as_option_value_is_kept() -> None:
    with main.make_context("gptme", ["--system", "- be terse", "hello"]) as ctx:
        assert ctx.params["prompt_system"] == "- be terse"
        assert ctx.params["prompts"] == ("hello",)


@pytest.mark.parametrize(
    ("option", "name"),
    [("--no-stream", "stream"), ("--no-prune-tool-output", "prune_tool_output")],
)
def test_negative_boolean_options_remain_valid(option: str, name: str) -> None:
    with main.make_context("gptme", [option, "hello"]) as ctx:
        assert ctx.params[name] is False


def test_option_like_value_is_not_rejected() -> None:
    with main.make_context("gptme", ["--system", "--modle", "hello"]) as ctx:
        assert ctx.params["prompt_system"] == "--modle"


def test_utility_shortcut_keeps_unknown_options(runner: CliRunner) -> None:
    with (
        patch("gptme.cli.main.shutil.which", return_value="/usr/local/bin/gptme-util"),
        patch("gptme.cli.main.subprocess.call", return_value=0) as forward,
    ):
        result = runner.invoke(main, ["chats", "list", "--flag"])
    assert result.exit_code == 0, result.output
    forward.assert_called_once_with(
        ["/usr/local/bin/gptme-util", "chats", "list", "--flag"], env=ANY
    )
