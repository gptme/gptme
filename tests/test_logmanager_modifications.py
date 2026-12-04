"""check_for_modifications: which edits end-of-turn pre-commit/autocommit see."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.logmanager import Log, check_for_modifications
from gptme.message import Message
from gptme.tools import init_tools


@pytest.fixture(autouse=True)
def _init_tools():
    """Tool uses are only parsed for loaded tools."""
    init_tools(allowlist=["save", "patch", "append"])


def test_check_for_modifications_sees_edit_before_final_message():
    """The CLI runs TURN_POST after a final, tool-less message (#5192 item 5).

    The edit is in an earlier step of the turn, so autocommit and pre-commit
    must still see it.
    """
    log = Log(
        messages=[
            Message("user", "Create a file"),
            Message(
                "assistant",
                "Here it is.\n```save test.py\nprint('hello')\n```",
            ),
            Message("system", "Saved to test.py"),
            Message("assistant", "Done, the file is saved."),
        ]
    )
    assert check_for_modifications(log) is True


def test_check_for_modifications_prevents_precommit_rerun_loop(tmp_path: Path):
    """Edits already checked by pre-commit must not re-trigger it.

    When the agent answers a pre-commit failure with text alone, the original
    save is still in the turn, but the hook's own output marks it as checked.
    The marker survives a write and re-read of the log.
    """
    from gptme.tools import precommit

    log = Log(
        messages=[
            Message("user", "Create a file"),
            Message(
                "assistant",
                "Here it is.\n```save test.py\nprint('hello')\n```",
            ),
            Message("system", "Saved to test.py"),
            Message("assistant", "Done."),
        ]
    )
    manager = MagicMock()
    manager.log = log
    with (
        patch.object(precommit, "use_checks", return_value=True),
        patch.object(
            precommit,
            "run_precommit_checks",
            return_value=(False, "Pre-commit failed: E501 line too long"),
        ),
    ):
        outputs = list(precommit.run_full_precommit_checks(manager))
    failure = next(m for m in outputs if isinstance(m, Message))
    log = log.append(failure)
    log = log.append(Message("assistant", "I see the issue, but it is fine as is."))
    assert check_for_modifications(log) is False

    log.write_jsonl(tmp_path / "conversation.jsonl")
    assert (
        check_for_modifications(Log.read_jsonl(tmp_path / "conversation.jsonl"))
        is False
    )

    # A new edit after the failure is unchecked again.
    log = log.append(
        Message(
            "assistant",
            "```patch test.py\n<<<<<<< ORIGINAL\n=======\n>>>>>>> UPDATED\n```",
        )
    )
    log = log.append(Message("assistant", "Fixed."))
    assert check_for_modifications(log) is True


@pytest.mark.parametrize("autocommit_enabled", [True, False])
@pytest.mark.parametrize("checks_pass", [True, False])
def test_turn_post_precommit_then_autocommit(
    tmp_path: Path, checks_pass: bool, autocommit_enabled: bool
) -> None:
    """Append each hook output before resuming the registry, as CLI/server do."""
    from gptme.hooks import HookRegistry, HookType
    from gptme.tools import autocommit, precommit

    registry = HookRegistry()
    for tool in (precommit.tool, autocommit.tool):
        hook_name = "precommit_full" if tool is precommit.tool else "autocommit"
        event, func, priority = tool.hooks[hook_name]
        registry.register(hook_name, HookType(event), func, priority)

    manager = MagicMock()
    manager.log = Log(
        messages=[
            Message("user", "Create a file"),
            Message("assistant", "```save test.py\nprint('hello')\n```"),
            Message("system", "Saved to test.py"),
            Message("assistant", "Done."),
        ]
    )

    def run_turn_post() -> list[Message]:
        messages = []
        for message in registry.trigger(HookType.TURN_POST, manager):
            manager.log = manager.log.append(message)
            messages.append(message)
        return messages

    with (
        patch.object(precommit, "use_checks", return_value=True),
        patch.object(
            precommit,
            "run_precommit_checks",
            return_value=(checks_pass, None if checks_pass else "Checks failed"),
        ) as checks,
        patch.object(autocommit, "get_config") as config,
        patch.object(
            autocommit, "autocommit", return_value=Message("system", "Commit prompt")
        ) as commit,
    ):
        config.return_value.get_env_bool.return_value = autocommit_enabled
        expected_commits = int(checks_pass and autocommit_enabled)
        messages = run_turn_post()
        expected = ["Pre-commit checks passed" if checks_pass else "Checks failed"]
        if expected_commits:
            expected.append("Commit prompt")
        assert [m.content for m in messages] == expected
        assert commit.call_count == expected_commits
        checks.assert_called_once_with(all_files=False)

        # A text-only answer must not re-run either hook, even after reload.
        manager.log = manager.log.append(Message("assistant", "Acknowledged."))
        manager.log.write_jsonl(tmp_path / "conversation.jsonl")
        manager.log = Log.read_jsonl(tmp_path / "conversation.jsonl")
        assert run_turn_post() == []
        assert checks.call_count == 1
        assert commit.call_count == expected_commits

        # A new edit makes both hooks eligible again (unless checks fail).
        manager.log = manager.log.append(
            Message("assistant", "```append test.py\nprint('more')\n```"),
        )
        assert run_turn_post() == messages
        assert checks.call_count == 2
        assert commit.call_count == 2 * expected_commits
