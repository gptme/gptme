"""Tests for the command registry, dispatcher, and command handlers.

Tests the core command infrastructure in gptme/commands/base.py:
- Command decorator and registration
- Dynamic command registration/unregistration
- Command dispatch (handle_cmd)
- execute_cmd for user messages
- Command descriptions and listing
- Auto-undo behavior
"""

import errno
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.commands.base import (
    CommandContext,
    _command_completers,
    _command_owners,
    _command_registry,
    command,
    execute_cmd,
    get_command_completer,
    get_commands_with_descriptions,
    get_registered_commands,
    get_user_commands,
    handle_cmd,
    register_command,
    unregister_command,
)
from gptme.logmanager import Log, LogManager
from gptme.message import Message


@pytest.fixture()
def clean_registry():
    """Save and restore the command registry around each test.

    This allows tests to register/unregister commands without affecting
    other tests or the global state.
    """
    saved_registry = dict(_command_registry)
    saved_completers = dict(_command_completers)
    saved_owners = dict(_command_owners)
    yield
    _command_registry.clear()
    _command_registry.update(saved_registry)
    _command_completers.clear()
    _command_completers.update(saved_completers)
    _command_owners.clear()
    _command_owners.update(saved_owners)


@pytest.fixture()
def mock_manager():
    """Create a mock LogManager for command context."""
    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = []
    manager.logdir = Path("/tmp/test-conversation")
    manager.logfile = Path("/tmp/test-conversation/conversation.jsonl")
    manager.name = "test-conversation"
    manager.workspace = Path("/tmp/test-workspace")
    return manager


# ── CommandContext ──


class TestCommandContext:
    def test_basic_creation(self, mock_manager):
        ctx = CommandContext(
            args=["arg1", "arg2"], full_args="arg1 arg2", manager=mock_manager
        )
        assert ctx.args == ["arg1", "arg2"]
        assert ctx.full_args == "arg1 arg2"
        assert ctx.manager is mock_manager

    def test_empty_args(self, mock_manager):
        ctx = CommandContext(args=[], full_args="", manager=mock_manager)
        assert ctx.args == []
        assert ctx.full_args == ""


# ── Command Decorator ──


class TestCommandDecorator:
    def test_registers_command(self, clean_registry):
        @command("testcmd")
        def cmd_test(ctx: CommandContext) -> None:
            pass

        assert "testcmd" in _command_registry

    def test_registers_aliases(self, clean_registry):
        @command("testcmd", aliases=["tc", "t"])
        def cmd_test(ctx: CommandContext) -> None:
            pass

        assert "testcmd" in _command_registry
        assert "tc" in _command_registry
        assert "t" in _command_registry
        # All point to the same wrapper
        assert _command_registry["tc"] is _command_registry["testcmd"]

    def test_registers_completer(self, clean_registry):
        def my_completer(partial, prev):
            return [("opt1", "desc1")]

        @command("testcmd", completer=my_completer)
        def cmd_test(ctx: CommandContext) -> None:
            pass

        assert "testcmd" in _command_completers
        assert _command_completers["testcmd"] is my_completer

    def test_registers_completer_for_aliases(self, clean_registry):
        def my_completer(partial, prev):
            return []

        @command("testcmd", aliases=["tc"], completer=my_completer)
        def cmd_test(ctx: CommandContext) -> None:
            pass

        assert "tc" in _command_completers
        assert _command_completers["tc"] is my_completer

    def test_auto_undo_true(self, clean_registry, mock_manager):
        """auto_undo=True (default) calls manager.undo before handler."""
        called = []

        @command("testcmd")
        def cmd_test(ctx: CommandContext) -> None:
            called.append("handler")

        ctx = CommandContext(args=[], full_args="", manager=mock_manager)
        list(_command_registry["testcmd"](ctx))  # consume generator

        mock_manager.undo.assert_called_once_with(1, quiet=True)
        mock_manager.write.assert_called_once()
        assert "handler" in called

    def test_auto_undo_false(self, clean_registry, mock_manager):
        """auto_undo=False skips undo before handler."""

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> None:
            pass

        ctx = CommandContext(args=[], full_args="", manager=mock_manager)
        list(_command_registry["testcmd"](ctx))

        mock_manager.undo.assert_not_called()

    def test_generator_handler(self, clean_registry, mock_manager):
        """Handlers that yield Messages work correctly."""

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> Generator[Message, None, None]:
            yield Message("system", "test output")

        ctx = CommandContext(args=[], full_args="", manager=mock_manager)
        results = list(_command_registry["testcmd"](ctx))

        assert len(results) == 1
        assert results[0].role == "system"
        assert results[0].content == "test output"

    def test_returns_original_function(self, clean_registry):
        """The decorator returns the original function (not the wrapper)."""

        @command("testcmd")
        def cmd_test(ctx: CommandContext) -> None:
            pass

        # The returned function is the original, not the wrapper
        assert cmd_test.__name__ == "cmd_test"


# ── Dynamic Registration ──


class TestDynamicRegistration:
    def test_register_command(self, clean_registry):
        def handler(ctx):
            yield Message("system", "dynamic")

        register_command("dyncmd", handler)
        assert "dyncmd" in _command_registry
        assert _command_registry["dyncmd"] is handler

    def test_register_with_aliases(self, clean_registry):
        def handler(ctx):
            yield Message("system", "dynamic")

        register_command("dyncmd", handler, aliases=["dc"])
        assert "dc" in _command_registry
        assert _command_registry["dc"] is handler

    def test_register_with_completer(self, clean_registry):
        def handler(ctx):
            pass

        def completer(partial, prev):
            return []

        register_command("dyncmd", handler, completer=completer)
        assert _command_completers["dyncmd"] is completer

    def test_register_completer_for_aliases(self, clean_registry):
        def handler(ctx):
            pass

        def completer(partial, prev):
            return []

        register_command("dyncmd", handler, aliases=["dc"], completer=completer)
        assert _command_completers["dc"] is completer

    def test_unregister_command(self, clean_registry):
        def handler(ctx):
            pass

        register_command("dyncmd", handler)
        assert "dyncmd" in _command_registry

        unregister_command("dyncmd")
        assert "dyncmd" not in _command_registry

    def test_unregister_removes_completer(self, clean_registry):
        def handler(ctx):
            pass

        def completer(partial, prev):
            return []

        register_command("dyncmd", handler, completer=completer)
        unregister_command("dyncmd")
        assert "dyncmd" not in _command_completers

    def test_unregister_nonexistent_is_safe(self, clean_registry):
        """Unregistering a command that doesn't exist should not raise."""
        unregister_command("nonexistent_command_xyz")

    def test_register_records_owner_tool(self, clean_registry):
        def handler(ctx):
            yield Message("system", "owned")

        register_command("ownedcmd", handler, owner_tool="side_effect_tool")
        assert _command_owners["ownedcmd"] == "side_effect_tool"

    def test_unregister_drops_owner_tool(self, clean_registry):
        def handler(ctx):
            pass

        register_command("ownedcmd", handler, owner_tool="side_effect_tool")
        unregister_command("ownedcmd")
        assert "ownedcmd" not in _command_owners

    def test_reregister_without_owner_clears_stale_owner(self, clean_registry):
        """An unowned re-register must not keep gating on a previous owner.

        Skills and plugins call register_command without owner_tool. If a tool
        previously owned the same name, a leftover _command_owners entry would
        make the new unowned command fail-closed whenever that tool is unloaded.
        """
        from gptme.commands.base import _command_enabled_in_session

        def handler(ctx):
            pass

        register_command("ownedcmd", handler, owner_tool="side_effect_tool")
        register_command("ownedcmd", handler)
        assert "ownedcmd" not in _command_owners
        with patch("gptme.tools.has_tool", return_value=False):
            assert _command_enabled_in_session("ownedcmd") is True


# ── Query Functions ──


class TestQueryFunctions:
    def test_get_registered_commands(self):
        """Should return all registered command names."""
        commands = get_registered_commands()
        assert isinstance(commands, list)
        # Built-in commands should be registered
        assert "help" in commands
        assert "exit" in commands
        assert "log" in commands
        assert "undo" in commands

    def test_get_command_completer_exists(self):
        """Should return completer for commands that have one."""
        completer = get_command_completer("model")
        assert completer is not None
        assert callable(completer)

    def test_get_command_completer_none(self):
        """Should return None for commands without completer."""
        completer = get_command_completer("exit")
        assert completer is None

    def test_get_user_commands(self):
        """Should return /-prefixed command list."""
        commands = get_user_commands()
        assert all(cmd.startswith("/") for cmd in commands)
        assert "/help" in commands
        assert "/exit" in commands

    def test_get_commands_with_descriptions(self):
        """Should return sorted (name, description) tuples."""
        commands = get_commands_with_descriptions()
        assert isinstance(commands, list)
        assert len(commands) > 0
        # Check structure
        for name, desc in commands:
            assert isinstance(name, str)
            assert isinstance(desc, str)
            assert len(desc) > 0
        # Check sorted
        names = [n for n, _ in commands]
        assert names == sorted(names)

    def test_descriptions_use_action_descriptions(self):
        """Built-in commands should use action_descriptions."""
        commands = dict(get_commands_with_descriptions())
        assert "exit" in commands
        assert commands["exit"] == "Exit the program"

    def test_descriptions_dedup_aliases(self):
        """Aliases should not appear as separate entries."""
        commands = get_commands_with_descriptions()
        names = [n for n, _ in commands]
        # 'rm' is an alias for 'delete' — only one should appear
        assert not ("rm" in names and "delete" in names)


# ── handle_cmd ──


class TestHandleCmd:
    def test_dispatches_registered_command(self, clean_registry, mock_manager):
        called_with = []

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> None:
            called_with.append(ctx.full_args)

        list(handle_cmd("/testcmd hello world", mock_manager))
        assert called_with == ["hello world"]

    def test_parses_args(self, clean_registry, mock_manager):
        captured_args = []

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> None:
            captured_args.extend(ctx.args)

        list(handle_cmd("/testcmd arg1 arg2 arg3", mock_manager))
        assert captured_args == ["arg1", "arg2", "arg3"]

    def test_parses_args_consecutive_whitespace(self, clean_registry, mock_manager):
        """Consecutive whitespace should not produce empty args."""
        captured_args = []

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> None:
            captured_args.extend(ctx.args)

        list(handle_cmd("/testcmd  arg1  arg2", mock_manager))
        assert captured_args == ["arg1", "arg2"]

    def test_strips_leading_slash(self, clean_registry, mock_manager):
        called = []

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> None:
            called.append(True)

        list(handle_cmd("/testcmd", mock_manager))
        assert called == [True]

    def test_empty_args(self, clean_registry, mock_manager):
        captured: dict[str, object] = {}

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> None:
            captured["args"] = list(ctx.args)
            captured["full_args"] = ctx.full_args

        list(handle_cmd("/testcmd", mock_manager))
        assert captured["full_args"] == ""

    def test_yields_messages_from_handler(self, clean_registry, mock_manager):
        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> Generator[Message, None, None]:
            yield Message("system", "msg1")
            yield Message("system", "msg2")

        results = list(handle_cmd("/testcmd", mock_manager))
        assert len(results) == 2
        assert results[0].content == "msg1"
        assert results[1].content == "msg2"

    def test_unknown_command_falls_back_to_tool(self, clean_registry, mock_manager):
        """Unknown commands should try tool execution."""
        with patch("gptme.tools.ToolUse") as MockToolUse:
            mock_tooluse = MagicMock()
            mock_tooluse.is_runnable = False
            MockToolUse.return_value = mock_tooluse

            list(handle_cmd("/nonexistent_xyz", mock_manager))

            MockToolUse.assert_called_once_with(
                "nonexistent_xyz", [], "", _human_approved=False
            )
            # When not runnable, undo and print error
            mock_manager.undo.assert_called_once_with(1, quiet=True)

    def test_unknown_command_runs_tool_if_runnable(self, clean_registry, mock_manager):
        """Unknown commands should execute as tool if runnable."""
        with patch("gptme.tools.ToolUse") as MockToolUse:
            mock_tooluse = MagicMock()
            mock_tooluse.is_runnable = True
            mock_tooluse.execute.return_value = iter([Message("system", "tool output")])
            MockToolUse.return_value = mock_tooluse

            results = list(handle_cmd("/sometool arg1", mock_manager))

            mock_tooluse.execute.assert_called_once()
            assert len(results) == 1
            assert results[0].content == "tool output"

    @pytest.mark.parametrize("content", ["/", "/ ", "/\t"])
    def test_slash_only_message_is_unknown_command(
        self, clean_registry, mock_manager, content: str
    ):
        """Slash-only input has no command name; it must be consumed as an
        unknown command instead of crashing on argument unpacking."""
        with patch("gptme.tools.ToolUse") as MockToolUse:
            mock_tooluse = MagicMock()
            mock_tooluse.is_runnable = False
            MockToolUse.return_value = mock_tooluse

            list(handle_cmd(content, mock_manager))

            # When not runnable, undo and print error (same as unknown commands)
            mock_manager.undo.assert_called_once_with(1, quiet=True)

    def test_execute_cmd_slash_only_message_returns_true(
        self, clean_registry, mock_manager
    ):
        """execute_cmd must consume slash-only input without raising."""
        with patch("gptme.tools.ToolUse") as MockToolUse:
            mock_tooluse = MagicMock()
            mock_tooluse.is_runnable = False
            MockToolUse.return_value = mock_tooluse

            assert execute_cmd(Message("user", "/"), mock_manager) is True

    def test_newline_in_command_splits_args(self, clean_registry, mock_manager):
        """Arguments separated by newlines should be split correctly."""
        captured = {}

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> None:
            captured["args"] = list(ctx.args)

        list(handle_cmd("/testcmd arg1\narg2", mock_manager))
        assert "arg1" in captured["args"]
        assert "arg2" in captured["args"]

    def test_tool_owned_command_runs_when_owner_loaded(
        self, clean_registry, mock_manager
    ):
        called = []

        def handler(ctx):
            called.append(True)
            return
            yield  # pragma: no cover — CommandHandler is a generator type

        register_command("ownedcmd", handler, owner_tool="side_effect_tool")
        with patch("gptme.tools.has_tool", return_value=True):
            list(handle_cmd("/ownedcmd", mock_manager))
        assert called == [True]

    def test_tool_owned_command_blocked_when_owner_unloaded(
        self, clean_registry, mock_manager
    ):
        called = []

        def handler(ctx):
            called.append(True)
            return
            yield  # pragma: no cover — CommandHandler is a generator type

        register_command("ownedcmd", handler, owner_tool="side_effect_tool")
        with patch("gptme.tools.has_tool", return_value=False):
            list(handle_cmd("/ownedcmd", mock_manager))
            assert "/ownedcmd" not in get_user_commands()
        assert called == []
        mock_manager.undo.assert_called_once_with(1, quiet=True)
        assert "ownedcmd" in get_registered_commands()


# ── execute_cmd ──


class TestExecuteCmd:
    def test_command_message_returns_true(self, mock_manager):
        """Messages starting with / (command) should return True."""
        msg = Message("user", "/help")
        result = execute_cmd(msg, mock_manager)
        assert result is True

    def test_non_command_returns_false(self, mock_manager):
        """Non-command messages should return False."""
        msg = Message("user", "Hello, how are you?")
        result = execute_cmd(msg, mock_manager)
        assert result is False

    def test_absolute_path_not_command(self, mock_manager):
        """Absolute paths (like /home/user) should not be treated as commands."""
        msg = Message("user", "/home/user/file.txt")
        result = execute_cmd(msg, mock_manager)
        assert result is False

    def test_command_appends_responses(self, clean_registry, mock_manager):
        """Command responses should be appended to the log."""

        @command("testcmd", auto_undo=False)
        def cmd_test(ctx: CommandContext) -> Generator[Message, None, None]:
            yield Message("system", "response")

        msg = Message("user", "/testcmd")
        execute_cmd(msg, mock_manager)
        mock_manager.append.assert_called()

    def test_failed_command_does_not_end_an_interactive_chat(
        self, clean_registry, mock_manager, capsys
    ):
        @command("testfail")
        def cmd_fail(ctx: CommandContext) -> None:
            raise RuntimeError("no network")

        msg = Message("user", "/testfail out.html")
        with pytest.raises(RuntimeError):
            execute_cmd(msg, mock_manager)
        assert execute_cmd(msg, mock_manager, from_user=True, report_errors=True)
        assert "/testfail failed: no network" in capsys.readouterr().out

    def test_failed_command_line_is_not_sent_to_the_model(
        self, clean_registry, tmp_path, capsys
    ):
        @command("testfail", auto_undo=False)
        def cmd_fail(ctx: CommandContext) -> None:
            raise RuntimeError

        msg = Message("user", "/testfail")
        manager = LogManager([Message("user", "hello")], logdir=tmp_path, lock=False)
        manager.append(msg)
        assert execute_cmd(msg, manager, report_errors=True)
        assert [m.content for m in manager.log] == ["hello"]
        assert "/testfail failed: (RuntimeError)" in capsys.readouterr().out

    @pytest.mark.parametrize("auto_undo", [True, False])
    def test_partial_output_of_a_failed_command_is_not_sent_to_the_model(
        self, clean_registry, tmp_path, auto_undo
    ):
        @command("testfail", auto_undo=auto_undo)
        def cmd_fail(ctx: CommandContext) -> Generator[Message, None, None]:
            yield Message("system", "half of it")
            raise RuntimeError("no network")

        msg = Message("user", "/testfail")
        manager = LogManager([Message("user", "hello")], logdir=tmp_path, lock=False)
        manager.append(msg)
        assert execute_cmd(msg, manager, report_errors=True)
        assert [m.content for m in manager.log] == ["hello"]

    @pytest.mark.parametrize("line", ["/rename", "/fork", "/replay", "/impersonate"])
    def test_ctrl_d_at_a_commands_own_question_cancels_only_the_command(
        self, tmp_path, capsys, line
    ):
        msg = Message("user", line)
        manager = LogManager([Message("user", "hello")], logdir=tmp_path, lock=False)
        manager.append(msg)
        with patch("builtins.input", side_effect=EOFError):
            assert execute_cmd(msg, manager, from_user=True, report_errors=True)
        assert [m.content for m in manager.log] == ["hello"]
        out = capsys.readouterr().out
        assert f"{line} cancelled." in out
        assert "failed" not in out

    def test_a_file_cut_short_is_a_failure_not_a_cancelled_command(
        self, clean_registry, mock_manager, capsys
    ):
        @command("testfail")
        def cmd_fail(ctx: CommandContext) -> None:
            raise EOFError("Compressed file ended early")

        msg = Message("user", "/testfail")
        assert execute_cmd(msg, mock_manager, report_errors=True)
        assert (
            "/testfail failed: Compressed file ended early" in capsys.readouterr().out
        )

    def test_end_of_input_still_reaches_callers_that_cannot_ask(self, tmp_path):
        """A scripted run exits non-zero, and the TUI says to pass arguments."""
        msg = Message("user", "/rename")
        manager = LogManager([msg], logdir=tmp_path, lock=False)
        with patch("builtins.input", side_effect=EOFError), pytest.raises(EOFError):
            execute_cmd(msg, manager)

    def test_rename_keeps_every_word_on_one_line(self, mock_manager):
        with patch("gptme.commands.session._rename") as rename:
            execute_cmd(Message("user", "/rename my long\nday"), mock_manager)
        rename.assert_called_once_with(mock_manager, "my long day")


@pytest.mark.parametrize(
    ("provider", "context", "room"),
    [("openai", 128_000, 128_000), ("openai", 2_000, 2_000)]
    # OpenRouter is asked for an answer of up to 16,000 tokens.
    + [("openrouter", 20_000, 4_000)],
)
def test_summarize_reads_the_whole_conversation(
    tmp_path, capsys, monkeypatch, provider, context, room
):
    """It read the first and last 400 words, and said nothing about the rest."""
    from gptme.llm.models import ModelMeta
    from gptme.util.tokens import len_tokens

    monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
    turns = [
        Message(role, f"{role}{i} " + "a few more words " * 20)
        for i in range(60)
        for role in ("user", "assistant")
    ]
    command = Message("user", "/summarize")
    manager = LogManager([*turns, command], logdir=tmp_path, lock=False)
    model = ModelMeta(provider, "gpt-4o-mini", context=context)
    with (
        patch("gptme.llm.get_default_model_summary", return_value=model),
        patch("gptme.llm._chat_complete", return_value=("- done", None)) as complete,
    ):
        execute_cmd(command, manager)
    asked = complete.call_args.args[0][-1].content
    assert "user0 " in asked
    assert "assistant59 " in asked
    whole = context == 128_000
    assert all(f"user{i} " in asked for i in range(60)) == whole
    assert len_tokens(asked, model.model) < room
    assert ("Only the start and the end were read" in capsys.readouterr().out) != whole


def test_summarize_asks_for_a_shorter_answer_when_the_default_leaves_no_room(
    tmp_path, monkeypatch
):
    """A 16,384 token OpenRouter model is asked for 16,000 tokens of answer by default."""
    from gptme.llm.models import ModelMeta
    from gptme.util.tokens import len_tokens

    monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
    turns = [
        Message("user", f"user{i} " + "a few more words " * 20) for i in range(300)
    ]
    command = Message("user", "/summarize")
    manager = LogManager([*turns, command], logdir=tmp_path, lock=False)
    model = ModelMeta("openrouter", "vendor/model", context=16_384)
    with (
        patch("gptme.llm.get_default_model_summary", return_value=model),
        patch("gptme.llm._openrouter_default_max_tokens", return_value=16_000),
        patch("gptme.llm._chat_complete", return_value=("- done", None)) as complete,
    ):
        execute_cmd(command, manager)
    asked = complete.call_args.args[0]
    answer = complete.call_args.kwargs["max_tokens"]
    assert len_tokens(asked, model.model) + answer < model.context


@pytest.mark.parametrize("context", [0, 30, 100, 400])
def test_summarize_ends_for_a_tiny_context(context):
    """Shortening stopped making progress once the marker was most of the text."""
    from gptme.llm import _summarize_whole
    from gptme.llm.models import ModelMeta

    model = ModelMeta("openai", "gpt-4o-mini", context=context)
    with (
        patch("gptme.llm.get_default_model_summary", return_value=model),
        patch("gptme.llm._summarize_str", side_effect=lambda s, max_tokens=None: s),
    ):
        for text in ("🙂" * 200, "日本語" * 100, "word " * 200):
            assert "[...]" in _summarize_whole(text)


# ── Built-in Commands Smoke Tests ──


class TestBuiltinCommands:
    """Smoke tests for built-in command handlers to verify they're registered and callable."""

    def test_builtin_commands_registered(self):
        """All expected built-in commands should be registered."""
        expected = [
            "checkpoint",
            "help",
            "exit",
            "log",
            "undo",
            "edit",
            "rename",
            "fork",
            "delete",
            "clear",
            "model",
            "models",
            "context",
            "tokens",
            "tools",
            "replay",
            "export",
            "summarize",
            "plugin",
            "impersonate",
            "setup",
            "doctor",
            "restart",
            "compact",
        ]
        registered = get_registered_commands()
        for cmd in expected:
            assert cmd in registered, f"Expected command '{cmd}' not registered"

    def test_aliases_registered(self):
        """Command aliases should also be registered."""
        registered = get_registered_commands()
        assert "rm" in registered  # alias for delete
        assert "cls" in registered  # alias for clear
        assert "cost" in registered  # alias for tokens

    def test_log_command(self, mock_manager):
        """The /log command should call log.print."""
        list(handle_cmd("/log", mock_manager))
        mock_manager.log.print.assert_called()

    def test_log_command_hidden_flag(self, mock_manager):
        """The /log --hidden command should pass show_hidden=True."""
        list(handle_cmd("/log --hidden", mock_manager))
        mock_manager.log.print.assert_called_with(show_hidden=True)

    def test_rename_command_keeps_every_word(self, tmp_path):
        """`/rename spring budget` must not become "spring"."""
        from gptme.config import ChatConfig
        from gptme.logmanager import LogManager

        manager = LogManager(
            [Message("user", "/rename spring budget")],
            logdir=tmp_path / "log",
            lock=False,
        )
        list(handle_cmd("/rename spring budget", manager))
        assert ChatConfig.from_logdir(manager.logdir).name == "spring budget"

    def test_undo_command_default(self, mock_manager):
        """The /undo command should undo 1 message (plus auto-undo of itself)."""
        list(handle_cmd("/undo", mock_manager))
        # auto_undo removes the /undo message first, then handler calls undo(1)
        assert mock_manager.undo.call_count == 2
        mock_manager.undo.assert_any_call(1, quiet=True)  # auto-undo
        mock_manager.undo.assert_any_call(1)  # handler

    def test_undo_command_with_count(self, mock_manager):
        """The /undo 3 command should undo 3 messages."""
        list(handle_cmd("/undo 3", mock_manager))
        mock_manager.undo.assert_any_call(3)

    @pytest.mark.parametrize("arg", ["\u00b2", "\u0969", "two", "-1", "2 3", "1.5"])
    def test_undo_command_refuses_what_is_no_count(self, mock_manager, capsys, arg):
        """A count gptme can't read must not remove a message anyway."""
        list(handle_cmd(f"/undo {arg}", mock_manager))
        # Only the /undo line itself goes
        mock_manager.undo.assert_called_once_with(1, quiet=True)
        assert "Nothing undone" in capsys.readouterr().out

    def test_fork_command_keeps_every_word(self, mock_manager, tmp_path):
        """`/fork my idea` must not become "my"."""
        mock_manager.logdir = tmp_path
        list(handle_cmd("/fork my idea", mock_manager))
        mock_manager.fork.assert_called_once_with("my idea")

    def test_models_command_lists_the_named_provider(self, mock_manager):
        with patch("gptme.llm.models.list_models") as mock_list:
            list(handle_cmd("/models anthropic", mock_manager))
            list(handle_cmd("/models", mock_manager))
        assert [c.kwargs["provider_filter"] for c in mock_list.call_args_list] == [
            "anthropic",
            None,
        ]

    def test_clear_command(self, mock_manager, capsys):
        """The /clear command should print ANSI clear sequence."""
        list(handle_cmd("/clear", mock_manager))
        captured = capsys.readouterr()
        assert "\033[2J" in captured.out

    def test_fork_command(self, mock_manager, capsys):
        """The /fork command should call manager.fork."""
        list(handle_cmd("/fork test-fork-name", mock_manager))
        mock_manager.fork.assert_called_once_with("test-fork-name")

    def test_fork_command_rejects_path_traversal(self, mock_manager, capsys):
        """The /fork command should reject unsafe conversation names."""
        mock_manager.fork.side_effect = ValueError(
            "conversation name must be a single path component (no '.', '/', '\\\\', or '..')."
        )

        list(handle_cmd("/fork ../escape", mock_manager))

        captured = capsys.readouterr()
        assert "conversation name must be a single path component" in captured.out

    def test_delete_trailing_flags_only_delete_exact_id_after_confirmation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gptme.logmanager import LogManager

        monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
        literal_id = "draft -f --force"
        for conv_id in ("draft", "draft -f", literal_id):
            LogManager.load(tmp_path / conv_id, create=True).write()

        manager = LogManager.load(tmp_path / "current", create=True)
        msg = Message("user", f"/delete {literal_id}")
        manager.append(msg)
        with patch("builtins.input", return_value="yes") as confirm:
            assert execute_cmd(msg, manager)

        assert (tmp_path / "draft").is_dir(), (
            "Deleted 'draft' instead of the literal ID"
        )
        assert (tmp_path / "draft -f").is_dir()
        assert not (tmp_path / literal_id).exists()
        confirm.assert_called_once_with(
            f"Delete conversation '{literal_id}'? This cannot be undone. [y/N] "
        )

    def test_delete_accepts_separator_whitespace_with_log_manager(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gptme.logmanager import LogManager

        monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
        selected = tmp_path / "draft notes"
        neighbor = tmp_path / "draft"
        for logdir in (selected, neighbor):
            LogManager.load(logdir, create=True).write()

        manager = LogManager.load(tmp_path / "current", create=True)
        msg = Message("user", "/delete --   draft notes  ")
        manager.append(msg)
        with patch("builtins.input", return_value="yes") as confirm:
            assert execute_cmd(msg, manager)
        assert not selected.exists()
        assert neighbor.is_dir()
        confirm.assert_called_once_with(
            "Delete conversation 'draft notes'? This cannot be undone. [y/N] "
        )

    @pytest.mark.parametrize(
        ("command_text", "conv_id", "force"),
        [
            ("/delete notes", "notes", False),
            ("/delete --force notes", "notes", True),
            ("/rm -f\tdraft  notes", "draft  notes", True),
            ("/delete --force -f notes", "-f notes", True),
            ("/delete --force -- notes", "-- notes", True),
            ("/delete -- --force", "--force", False),
            ("/delete --force-chat", "--force-chat", False),
            ("/delete old --force notes", "old --force notes", False),
            ("/delete  notes ", "notes", False),
            ("/delete --force  draft ", "draft", True),
        ],
    )
    def test_delete_parses_only_a_leading_flag(
        self, mock_manager: MagicMock, command_text: str, conv_id: str, force: bool
    ) -> None:
        with (
            patch("gptme.logmanager.delete_conversation", return_value=True) as delete,
            patch("builtins.input", return_value=" Y ") as confirm,
        ):
            assert execute_cmd(Message("user", command_text), mock_manager)

        delete.assert_called_once_with(conv_id)
        if force:
            confirm.assert_not_called()
        else:
            confirm.assert_called_once_with(
                f"Delete conversation '{conv_id}'? This cannot be undone. [y/N] "
            )

    @pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
    def test_delete_cancels_when_confirmation_is_interrupted(
        self,
        mock_manager: MagicMock,
        capsys: pytest.CaptureFixture[str],
        error: type[BaseException],
    ) -> None:
        with (
            patch("gptme.logmanager.delete_conversation") as delete,
            patch("builtins.input", side_effect=error),
        ):
            assert execute_cmd(Message("user", "/delete notes"), mock_manager)

        delete.assert_not_called()
        assert "Cancelled." in capsys.readouterr().out

    def test_delete_refuses_current_conversation(self, mock_manager: MagicMock) -> None:
        with patch("gptme.logmanager.delete_conversation") as delete:
            assert execute_cmd(
                Message("user", "/delete --force test-conversation"), mock_manager
            )

        delete.assert_not_called()

    def test_delete_refuses_path_like_ids(
        self, mock_manager: MagicMock, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch("gptme.logmanager.delete_conversation") as delete:
            assert execute_cmd(
                Message("user", "/delete --force test-conversation/."), mock_manager
            )

        delete.assert_not_called()
        assert "single path component" in capsys.readouterr().out

    def test_export_command(self, mock_manager):
        """The /export command should call export_chat_to_html."""
        with patch("gptme.util.export.export_chat_to_html") as mock_export:
            list(handle_cmd("/export output.html", mock_manager))
            mock_export.assert_called_once()
            # First arg is conversation name, third arg is output path
            args = mock_export.call_args
            assert args[0][2] == Path("output.html")

    @pytest.mark.parametrize(
        ("arg", "expected"),
        [("~/chat.html", "chat.html"), ("~/my chat.html", "my chat.html")],
    )
    def test_export_command_writes_to_home_path(
        self,
        mock_manager: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        arg: str,
        expected: str,
    ) -> None:
        """/export expands ~ and keeps spaces in the path."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        with patch("gptme.util.export.export_chat_to_html") as mock_export:
            list(handle_cmd(f"/export {arg}", mock_manager))
        assert mock_export.call_args.args[2] == tmp_path / expected

    def test_models_command_names_an_unknown_provider(self, mock_manager, capsys):
        list(handle_cmd("/models nope", mock_manager))
        out = capsys.readouterr().out
        assert "no provider is called 'nope'" in out
        assert "anthropic" in out

    @pytest.mark.parametrize(
        ("answer", "overwritten"), [("y", True), ("", False), (EOFError, False)]
    )
    def test_export_command_asks_before_overwriting(
        self, mock_manager, tmp_path, capsys, answer, overwritten
    ):
        """`/export README.md` must not silently replace the project's README."""
        readme = tmp_path / "README.md"
        readme.write_text("# My project\n")
        mock_manager.log = mock_manager.full_log = Log([Message("user", "hello")])
        mock_manager.name = "chat"
        reply = (
            {"side_effect": answer} if answer is EOFError else {"return_value": answer}
        )
        with patch("builtins.input", **reply):
            list(handle_cmd(f"/export {readme}", mock_manager))

        assert (readme.read_text() != "# My project\n") is overwritten
        assert ("Nothing exported" in capsys.readouterr().out) is not overwritten

    @pytest.mark.parametrize(
        ("name", "content"),
        [
            ("README.md", "Example:\n<title>chat - gptme</title>\n"),
            ("notes.jsonl", "Example:\n<title>chat - gptme</title>\n"),
            ("page.html", "Example:\n<title>chat - gptme</title>\n"),
            (
                "quoted.html",
                "<!doctype html><html><!-- <title>chat - gptme</title> -->"
                "<body>Keep me</body></html>",
            ),
            (
                "commented.html",
                "<!doctype html><html><!-- <title>chat - gptme</title> "
                "<script>window.CHAT_DATA = {}</script> --><body>Keep me</body></html>",
            ),
        ],
    )
    def test_export_command_keeps_a_file_that_only_quotes_the_title(
        self, mock_manager, tmp_path, name, content
    ):
        """Only a real HTML export is replaced without asking: a README that shows
        an export's <title> as an example, or a page that merely quotes it, is not."""
        target = tmp_path / name
        target.write_text(content)
        mock_manager.log = mock_manager.full_log = Log([Message("user", "hello")])
        mock_manager.name = "chat"
        with patch("builtins.input", side_effect=EOFError):
            list(handle_cmd(f"/export {target}", mock_manager))
        assert target.read_text() == content

    def test_plain_export_keeps_a_file_of_the_same_name(
        self, mock_manager, tmp_path, monkeypatch
    ):
        """In a chat called "index", /export must not replace index.html."""
        monkeypatch.chdir(tmp_path)
        mock_manager.logfile = tmp_path / "logs" / "index" / "conversation.jsonl"
        page = tmp_path / "index.html"
        page.write_text("<title>My site</title>")
        with patch("builtins.input", side_effect=EOFError):
            list(handle_cmd("/export", mock_manager))
        assert page.read_text() == "<title>My site</title>"

    def test_export_command_repeats_its_own_export(
        self, mock_manager, tmp_path, monkeypatch
    ):
        """A second export to the same HTML file doesn't ask."""
        monkeypatch.setattr("gptme.util.export._embed_cdn_resources", lambda html: html)
        mock_manager.log = mock_manager.full_log = Log([Message("user", "first")])
        mock_manager.name = "chat"
        output = tmp_path / "chat.html"
        list(handle_cmd(f"/export {output}", mock_manager))
        mock_manager.full_log = Log([Message("user", "second")])
        with patch("builtins.input", side_effect=AssertionError("asked")):
            list(handle_cmd(f"/export {output}", mock_manager))
        assert "second" in output.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        ("name", "start"), [("chat.md", "# chat"), ("chat.jsonl", '{"role": "user"')]
    )
    def test_export_command_format_follows_the_name(
        self, mock_manager, tmp_path, name, start
    ):
        mock_manager.log = mock_manager.full_log = Log([Message("user", "hello")])
        mock_manager.name = "chat"
        list(handle_cmd(f"/export {tmp_path / name}", mock_manager))
        assert (tmp_path / name).read_text(encoding="utf-8").startswith(start)

    @pytest.mark.parametrize(
        "args", ["out.json --format json", "--format pdf", "chat.pdf"]
    )
    def test_export_command_refuses_what_it_cannot_write(
        self, mock_manager, tmp_path, monkeypatch, capsys, args
    ):
        """Options and unknown formats must not become an HTML file of that name."""
        monkeypatch.chdir(tmp_path)
        list(handle_cmd(f"/export {args}", mock_manager))
        assert "Usage: /export" in capsys.readouterr().out
        assert not list(tmp_path.iterdir())

    def test_export_command_reports_unwritable_path(
        self,
        mock_manager: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A path that cannot be written is reported instead of raised."""
        # Leave the CDN assets out: only the write is under test
        monkeypatch.setattr("gptme.util.export._embed_cdn_resources", lambda html: html)
        mock_manager.log = Log([Message("user", "hello")])
        output = tmp_path / "missing" / "chat.html"

        list(handle_cmd(f"/export {output}", mock_manager))

        out = capsys.readouterr().out
        assert "Export failed" in out
        assert str(output) in out
        assert "Exported conversation" not in out

    def test_export_command_reports_unknown_home(
        self,
        mock_manager: MagicMock,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A ~user that does not exist is reported instead of raised."""
        with (
            patch.object(Path, "expanduser", side_effect=RuntimeError("no home")),
            patch("gptme.util.export.export_chat_to_html") as mock_export,
        ):
            list(handle_cmd("/export ~nosuchuser/chat.html", mock_manager))

        mock_export.assert_not_called()
        assert "Export failed: no home" in capsys.readouterr().out

    def test_checkpoint_create_command(self, mock_manager, capsys):
        """The /checkpoint create command should call create_checkpoint."""

        @dataclass
        class Record:
            head_sha: str
            session_id: str

        with patch("gptme.commands.checkpoint.create_checkpoint") as mock_create:
            mock_create.return_value = (Record("abcdef1234567890", "sess-123"), None)
            list(handle_cmd("/checkpoint create --session-id sess-123", mock_manager))

        mock_create.assert_called_once_with(
            Path("/tmp/test-workspace"),
            session_id="sess-123",
            include_dirty=False,
        )
        captured = capsys.readouterr()
        assert "Checkpoint created: abcdef123456" in captured.out
        assert "session=sess-123" in captured.out

    def test_checkpoint_list_command(self, mock_manager, capsys):
        """The /checkpoint list command should print checkpoint rows."""

        @dataclass
        class Decision:
            repo_root: Path | None
            reason: str
            head_sha: str | None

        @dataclass
        class Record:
            session_id: str
            timestamp: str
            head_sha: str
            workspace: str

        with (
            patch("gptme.commands.checkpoint.classify") as mock_classify,
            patch("gptme.commands.checkpoint.list_checkpoints") as mock_list,
        ):
            mock_classify.return_value = Decision(
                repo_root=Path("/tmp/test-workspace"),
                reason="",
                head_sha="abcdef1234567890",
            )
            mock_list.return_value = [
                Record(
                    session_id="sess-123",
                    timestamp="2026-05-10T12:34:56+00:00",
                    head_sha="abcdef1234567890",
                    workspace="/tmp/test-workspace",
                )
            ]
            list(handle_cmd("/checkpoint list", mock_manager))

        captured = capsys.readouterr()
        assert "Session" in captured.out
        assert "sess-123" in captured.out
        assert "abcdef123456" in captured.out

    def test_checkpoint_list_command_handles_oserror(self, mock_manager, capsys):
        """The /checkpoint list command should print OSError failures."""

        @dataclass
        class Decision:
            repo_root: Path | None
            reason: str
            head_sha: str | None

        with (
            patch("gptme.commands.checkpoint.classify") as mock_classify,
            patch(
                "gptme.commands.checkpoint.list_checkpoints",
                side_effect=OSError("permission denied"),
            ),
        ):
            mock_classify.return_value = Decision(
                repo_root=Path("/tmp/test-workspace"),
                reason="",
                head_sha="abcdef1234567890",
            )
            list(handle_cmd("/checkpoint list", mock_manager))

        captured = capsys.readouterr()
        assert "checkpoint: permission denied" in captured.out

    def test_checkpoint_restore_command(self, mock_manager, capsys):
        """The /checkpoint restore command should call restore_checkpoint."""
        with patch("gptme.commands.checkpoint.restore_checkpoint") as mock_restore:
            mock_restore.return_value = "Restored to checkpoint abcdef123456."
            list(handle_cmd("/checkpoint restore 1 --include-dirty", mock_manager))

        mock_restore.assert_called_once_with(
            Path("/tmp/test-workspace"),
            "1",
            include_dirty=True,
        )
        captured = capsys.readouterr()
        assert "Restored to checkpoint abcdef123456." in captured.out

    def test_checkpoint_restore_command_handles_oserror(self, mock_manager, capsys):
        """The /checkpoint restore command should print OSError failures."""
        with patch(
            "gptme.commands.checkpoint.restore_checkpoint",
            side_effect=OSError("permission denied"),
        ):
            list(handle_cmd("/checkpoint restore 1", mock_manager))

        captured = capsys.readouterr()
        assert "checkpoint: permission denied" in captured.out

    def test_checkpoint_diff_command(self, mock_manager, capsys):
        """The /checkpoint diff command should call diff_checkpoint and print output."""
        with patch("gptme.commands.checkpoint.diff_checkpoint") as mock_diff:
            mock_diff.return_value = (
                "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n"
            )
            list(handle_cmd("/checkpoint diff 1", mock_manager))

        mock_diff.assert_called_once_with(Path("/tmp/test-workspace"), "1")
        captured = capsys.readouterr()
        assert "diff --git" in captured.out

    def test_checkpoint_diff_command_handles_oserror(self, mock_manager, capsys):
        """The /checkpoint diff command should print OSError failures."""
        with patch(
            "gptme.commands.checkpoint.diff_checkpoint",
            side_effect=OSError("permission denied"),
        ):
            list(handle_cmd("/checkpoint diff 1", mock_manager))

        captured = capsys.readouterr()
        assert "checkpoint: permission denied" in captured.out


class TestEditRecovery:
    @pytest.mark.parametrize("response", ["n", EOFError(), KeyboardInterrupt()])
    def test_parse_failure_can_be_discarded(self, mock_manager, capsys, response):
        from gptme.commands.session import _edit

        original = [Message("user", "Keep this conversation")]
        mock_manager.log = original
        with (
            patch(
                "gptme.util.useredit.edit_text_with_editor",
                side_effect=["# deleted messages", RuntimeError("Editor reopened")],
            ) as editor,
            patch("gptme.util.prompt.prompt_alert") as prompt,
        ):
            if isinstance(response, BaseException):
                prompt.side_effect = response
            else:
                prompt.return_value = response
            _edit(mock_manager)

        editor.assert_called_once()
        prompt.assert_called_once_with("Retry edit? [Y/n]")
        mock_manager.edit.assert_not_called()
        assert mock_manager.log == original
        output = capsys.readouterr().out
        assert "Edit discarded; conversation unchanged." in output
        assert "TOML document has no [[messages]] table" in output

    @pytest.mark.parametrize("invalid", ["", "# no messages", "title = 'example'"])
    def test_missing_messages_table_has_reason(self, invalid):
        from gptme.message import toml_to_msgs

        with pytest.raises(ValueError, match=r"no \[\[messages\]\] table"):
            toml_to_msgs(invalid)

    @pytest.mark.parametrize("retry", ["", "y", "yes"])
    def test_retry_keeps_invalid_text_and_applies_fixed_messages(
        self, mock_manager, retry
    ):
        from gptme.commands.session import _edit
        from gptme.message import msgs_to_toml

        original = [Message("user", "first"), Message("assistant", "second")]
        edited = [Message("user", "changed"), Message("assistant", "fixed")]
        mock_manager.log = original
        invalid = "role = ["
        valid = msgs_to_toml(reversed(edited))
        with (
            patch(
                "gptme.util.useredit.edit_text_with_editor",
                side_effect=[invalid, valid],
            ) as editor,
            patch("gptme.util.prompt.prompt_alert", return_value=retry) as prompt,
        ):
            _edit(mock_manager)

        assert editor.call_count == 2
        assert editor.call_args_list[1].args == (invalid, "toml")
        prompt.assert_called_once_with("Retry edit? [Y/n]")
        applied = mock_manager.edit.call_args.args[0]
        assert [(m.role, m.content) for m in applied] == [
            (m.role, m.content) for m in edited
        ]

    def test_valid_edit_needs_no_retry_prompt(self, mock_manager):
        from gptme.commands.session import _edit
        from gptme.message import msgs_to_toml

        mock_manager.log = [Message("user", "before")]
        valid = msgs_to_toml([Message("user", "after")])
        with (
            patch("gptme.util.useredit.edit_text_with_editor", return_value=valid),
            patch("gptme.util.prompt.prompt_alert") as prompt,
        ):
            _edit(mock_manager)

        prompt.assert_not_called()
        assert mock_manager.edit.call_args.args[0][0].content == "after"

    @pytest.mark.parametrize("interrupt", [EOFError, KeyboardInterrupt])
    def test_editor_cancellation_returns_without_applying(self, interrupt):
        from gptme.commands.session import _edit_until_valid

        with (
            patch("gptme.util.useredit.edit_text_with_editor", side_effect=interrupt),
            patch("gptme.util.prompt.prompt_alert") as prompt,
        ):
            assert _edit_until_valid("# original") is None
        prompt.assert_not_called()

    def test_wrong_messages_shape_has_reason(self):
        from gptme.message import toml_to_msgs

        with pytest.raises(ValueError, match="must be an array"):
            toml_to_msgs('[messages]\nrole = "user"')

    @pytest.mark.parametrize("response", ["n", EOFError(), KeyboardInterrupt()])
    def test_abort_preserves_persisted_conversation(self, tmp_path, capsys, response):
        from gptme.chat import _should_prompt_for_input
        from gptme.logmanager import LogManager

        original = [
            Message("user", "persisted conversation"),
            Message("assistant", "completed reply"),
        ]
        manager = LogManager(original, logdir=tmp_path / "conversation", lock=False)
        manager.write()
        before = manager.logfile.read_bytes()
        assert _should_prompt_for_input(manager.log)
        # The CLI appends a user command before dispatch; /edit auto-undoes it.
        cmd = Message("user", "/edit")
        manager.append(cmd)
        with (
            patch("gptme.util.useredit.edit_text_with_editor", return_value="role = ["),
            patch("gptme.util.prompt.prompt_alert") as prompt,
        ):
            if isinstance(response, BaseException):
                prompt.side_effect = response
            else:
                prompt.return_value = response
            assert execute_cmd(cmd, manager)

        assert _should_prompt_for_input(manager.log)
        assert manager.log.messages == original
        manager.write()
        assert manager.logfile.read_bytes() == before
        assert "Edit discarded; conversation unchanged." in capsys.readouterr().out


def test_help_lists_commands_outside_curated_list():
    """/help must list every registered command, e.g. /snapshot and /account (#5179)."""
    from gptme.commands import _gen_help

    lines = list(_gen_help(incl_langtags=False))
    listed = {line.split()[0] for line in lines if line.startswith("  /")}
    for cmd in ("/snapshot", "/account", "/tokens", "/help"):
        assert cmd in listed
    snapshot = next(line for line in lines if line.startswith("  /snapshot"))
    # The handler docstring is used, not a placeholder.
    assert "/snapshot command" not in snapshot


def _noop_handler(ctx: CommandContext) -> Generator[Message, None, None]:
    yield from ()


def test_session_help_omits_commands_of_unloaded_tools(monkeypatch):
    """In-chat /help lists only commands the session can run; a curated
    tool-owned entry like /commit is hidden when its tool is not loaded, while
    the session-less `gptme --help` keeps the full curated list."""
    from gptme.commands import _gen_help

    def listed(**kwargs) -> set[str]:
        lines = _gen_help(incl_langtags=False, **kwargs)
        return {line.split()[0] for line in lines if line.startswith("  /")}

    monkeypatch.setitem(_command_registry, "commit", _noop_handler)
    monkeypatch.setitem(_command_owners, "commit", "autocommit")
    monkeypatch.setattr("gptme.tools.has_tool", lambda name: False)
    # /compact is not registered at all (autocompact tool never initialized).
    monkeypatch.delitem(_command_registry, "compact", raising=False)
    monkeypatch.delitem(_command_owners, "compact", raising=False)

    session = listed(session=True)
    assert "/commit" not in session
    assert "/compact" not in session
    assert {"/help", "/undo", "/tokens", "/snapshot", "/account"} <= session
    assert {"/commit", "/compact"} <= listed()

    monkeypatch.setattr("gptme.tools.has_tool", lambda name: name == "autocommit")
    assert "/commit" in listed(session=True)


def test_command_listing_tolerates_concurrent_registration(monkeypatch):
    """Listing commands must not raise if another thread registers a command
    mid-iteration (e.g. a server conversation loading a tool during /help)."""
    from gptme.commands import base

    real_enabled = base._command_enabled_in_session
    key = "_concurrently_registered_cmd"

    def enabled_and_register(name: str) -> bool:
        if key not in _command_registry:
            _command_registry[key] = _noop_handler
        return real_enabled(name)

    monkeypatch.setattr(base, "_command_enabled_in_session", enabled_and_register)
    try:
        get_commands_with_descriptions()
        _command_registry.pop(key, None)
        get_user_commands()
    finally:
        _command_registry.pop(key, None)


@pytest.mark.parametrize(
    ("editor", "reason"),
    [
        (
            "nosuch-editor",
            "Can't edit: [Errno 2] No such file or directory: 'nosuch-editor'",
        ),
        ("false", "Editor exited with non-zero exit code: 1"),
    ],
)
def test_edit_command_survives_failing_editor(
    editor: str,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """/edit reports an editor that is missing or fails, and changes nothing."""
    monkeypatch.setenv("EDITOR", editor)
    manager = MagicMock()
    manager.log = Log([Message("user", "hello")])

    list(handle_cmd("/edit", manager))

    out = capsys.readouterr().out
    assert reason in out
    assert "Edit discarded; conversation unchanged." in out
    manager.edit.assert_not_called()


def test_edit_command_does_not_blame_the_editor_for_a_full_disk(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An OSError from the temp file is reported as is, not as a bad $EDITOR."""

    def full_disk(text: str, ext: str) -> str:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("gptme.util.useredit.edit_text_with_editor", full_disk)
    manager = MagicMock()
    manager.log = Log([Message("user", "hello")])

    list(handle_cmd("/edit", manager))

    out = capsys.readouterr().out
    assert "Can't edit: [Errno 28] No space left on device" in out
    assert "$EDITOR" not in out
    manager.edit.assert_not_called()


def test_help_examples_run(mock_manager, tmp_path, capsys):
    """The examples /help prints must be runnable commands, e.g. not /sh."""
    from gptme.commands import _gen_help
    from gptme.tools import ToolUse, init_tools

    init_tools(["shell", "ipython"])
    lines = list(_gen_help())
    start = lines.index("Example:") + 1
    examples = lines[start : lines.index("", start)]
    assert len(examples) == 2
    for example in examples:
        name, _, code = example.strip().removeprefix("/").partition(" ")
        assert ToolUse(name, [], code).is_runnable, example
