"""Non-editable destination metadata in the native Textual approval surface."""

import pytest

pytest.importorskip("textual")

from textual.widgets import Static

from gptme.logmanager import LogManager
from gptme.tools.base import ToolUse
from gptme.tui.app import ConfirmScreen, GptmeApp


@pytest.mark.asyncio
async def test_tui_confirmation_header_is_literal_and_separate(tmp_path) -> None:
    header = "Scope: user\nDestination: /memory/[red]literal[/bold].md"
    content = "Preference body"
    screen = ConfirmScreen(
        ToolUse("memory", [], content, confirmation_header=header), content
    )
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await app.push_screen(screen)
        displayed = screen.query_one("#confirm-header", Static)
        assert str(displayed.render()) == header
        assert screen.preview_content == content
        preview = screen.query_one("#confirm-preview")
        for _ in range(500):  # until both have their place
            if displayed.region.height and preview.region.height:
                break
            await pilot.pause(0.02)
        assert displayed.region.height == 2
        assert preview.region.height > 0
        assert displayed.region.bottom <= preview.region.y
        ids = [child.id for child in screen.query_one("#confirm-dialog").children]
        assert ids.index("confirm-header") < ids.index("confirm-preview")


@pytest.mark.asyncio
@pytest.mark.parametrize("offered", [True, False])
async def test_tui_p_remembers_only_what_is_offered(
    offered: bool, tmp_path, monkeypatch
) -> None:
    from gptme.hooks import project_permissions as pp
    from gptme.tui import app as tui

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    root = tmp_path / "project"
    root.mkdir()
    # The dialog runs outside the conversation's context: after a ``cd`` there,
    # this would be another folder.
    monkeypatch.setattr(tui, "session_root", lambda: tmp_path)
    offer = pp.Offer("`pytest`", rules=(("pytest",),)) if offered else None
    screen = ConfirmScreen(
        ToolUse("shell", [], "pytest"), "pytest", offer=offer, root=root
    )
    answers: list = []
    app: App[None] = App()
    async with app.run_test() as pilot:
        await app.push_screen(screen, answers.append)
        await pilot.pause()
        hint = str(screen.query_one("#confirm-help", Static).render())
        assert ("don't ask again for `pytest`" in hint) is offered
        await pilot.press("p")
        await pilot.pause()
    assert bool(answers) is offered
    assert pp.load(root).rules == ({("pytest",)} if offered else set())
