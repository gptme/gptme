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
