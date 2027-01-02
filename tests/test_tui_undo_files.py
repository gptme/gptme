"""`/undo` in the TUI asks in a dialog whether to take the turn's files back."""

from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.widgets import Static

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.save import execute_save
from gptme.tui.app import ElicitScreen, GptmeApp, InfoMessage


async def _until(pilot, condition) -> None:
    for _ in range(300):
        if condition():
            return
        await pilot.pause(0.02)
    raise AssertionError("timed out")


async def _question(app: GptmeApp, pilot, after: object = None) -> str:
    """Wait until a dialog other than ``after`` is drawn; what its preview says."""

    def drawn() -> bool:
        # The screen is there before its widgets are.
        return (
            isinstance(app.screen, ElicitScreen)
            and app.screen is not after
            and any(w.region.height for w in app.screen.query("#elicit-preview Static"))
        )

    await _until(pilot, drawn)
    return str(app.screen.query_one("#elicit-preview Static", Static).render())


def _write(path: Path, text: str) -> None:
    for _ in execute_save(text, [str(path)], None):
        pass


@pytest.fixture
def app(tmp_path: Path) -> GptmeApp:
    manager = LogManager(
        [Message("system", "sys")], logdir=tmp_path / "chat", lock=False
    )
    (tmp_path / "old.txt").write_text("before\n")
    manager.append(Message("user", "change the files"))
    _write(tmp_path / "old.txt", "after [bold]x[/bold]\n")
    _write(tmp_path / "new.txt", "made\n")
    manager.append(Message("assistant", "Done."))
    return GptmeApp(manager, workspace=tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "taken_back"),
    [("y", True), ("n", False), ("enter", False), ("escape", False), ("ctrl+c", False)],
)
async def test_undo_offers_the_files(
    app: GptmeApp, tmp_path: Path, key: str, taken_back: bool
) -> None:
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._handle_command("/undo 2", from_user=True)
        shown = await _question(app, pilot)
        # The files, and what taking them back would lose, before answering.
        assert "changed" in shown and "created" in shown
        assert "-before" in shown and "+after [bold]x[/bold]" in shown

        await pilot.press(key)
        await _until(pilot, lambda: not app.generating)
        await pilot.pause()

        assert not isinstance(app.screen, ElicitScreen)
        info = "\n".join(str(w.render()) for w in app.query(InfoMessage))
        assert ("Took back 2 file(s)." in info) is taken_back
        assert ("The files stay as they are." in info) is not taken_back
        assert "no terminal" not in info
    assert ((tmp_path / "old.txt").read_text() == "before\n") is taken_back
    assert (tmp_path / "new.txt").exists() is not taken_back
    assert not [m for m in app.manager.log if m.role in ("user", "assistant")]


@pytest.mark.asyncio
@pytest.mark.parametrize("overwrite", [True, False])
async def test_a_file_changed_since_needs_a_second_yes(
    app: GptmeApp, tmp_path: Path, overwrite: bool
) -> None:
    (tmp_path / "old.txt").write_text("edited by hand\n")
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._handle_command("/undo 2", from_user=True)
        await _question(app, pilot)
        first = app.screen
        await pilot.press("y")
        assert "old.txt" in await _question(app, pilot, after=first)
        await pilot.press("y" if overwrite else "n")
        await _until(pilot, lambda: not app.generating)
    expected = "before\n" if overwrite else "edited by hand\n"
    assert (tmp_path / "old.txt").read_text() == expected
    assert not (tmp_path / "new.txt").exists()
