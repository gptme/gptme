"""What covers the whole conversation must not shrink to the compacted view."""

from unittest.mock import patch

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message, MessageMetadata


@pytest.fixture
def manager(tmp_path):
    early: MessageMetadata = {
        "cost": 1.0,
        "usage": {"input_tokens": 100, "output_tokens": 5},
        "artifacts": [{"source_type": "attachment", "path": "attachments/plot.png"}],
        "panel_hints": [
            {
                "id": "app",
                "kind": "live_app",
                "title": "App",
                "url": "/instances/example/preview/5173/",
                "status": "running",
            }
        ],
    }
    late: MessageMetadata = {
        "cost": 0.5,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    m = LogManager(logdir=tmp_path / "log", lock=False)
    m.append(Message("user", "go"))
    save = f"```save {m.workspace / 'report.md'}\nhi\n```"
    m.append(Message("assistant", save, metadata=early))
    m.create_view("compacted-001", [Message("system", "Summary so far.")])
    m.switch_view("compacted-001")
    m.append(Message("assistant", "done", metadata=late))
    return m


def test_cost_counts_the_requests_before_the_compaction(manager):
    from gptme.commands.base import CommandContext
    from gptme.commands.llm import cmd_tokens

    with patch("gptme.util.cost_display.display_costs") as shown:
        cmd_tokens(CommandContext(args=[], full_args="", manager=manager))
    conversation = shown.call_args.args[1]
    assert conversation.total.cost == 1.5
    assert conversation.total.request_count == 2
    assert len(shown.call_args.kwargs["per_step"]) == 2


def test_files_and_apps_stay_listed(manager):
    pytest.importorskip("flask")
    from gptme.server.artifacts_api import derive_artifacts
    from gptme.server.panels_api import panels_from_messages

    assert [a.title for a in derive_artifacts(manager)] == ["plot.png", "report.md"]
    assert [p.id for p in panels_from_messages(manager)] == ["app"]
