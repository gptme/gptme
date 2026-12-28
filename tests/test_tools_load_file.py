"""`/tools load` and tools that come from the user's own Python file."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.commands.base import _command_registry
from gptme.commands.llm import cmd_tools
from gptme.config import ChatConfig, get_config
from gptme.tools import clear_tools, get_tools, init_tools

TOOL = """
from gptme.tools.base import ToolSpec

def greet(name: str) -> str:
    "Say hello"
    return "hello " + name

{specs}
"""


def _write_tool(path: Path, *names: str, extra: str = "") -> Path:
    specs = "\n".join(
        f'{name} = ToolSpec(name="{name}", desc="x", functions=[greet]{extra})'
        for name in names
    )
    path.write_text(TOOL.format(specs=specs), encoding="utf-8")
    return path


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A conversation in tmp_path; `start(tools)` loads its saved tools."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("gptme.commands.llm._replacement_prompt", lambda *a, **k: [])
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model", lambda: SimpleNamespace(full="mock/echo")
    )
    logdir = tmp_path / "chat"
    logdir.mkdir()

    def start(tools: list[str] | None = None) -> set[str]:
        config = ChatConfig.from_logdir(logdir)
        if tools is not None:
            config._logdir = logdir
            config.tools = tools
            config.save()
            config = ChatConfig.from_logdir(logdir)
        get_config().chat = config
        clear_tools()
        init_tools(config.tools)
        return {t.name for t in get_tools()}

    def load(name: str) -> None:
        manager = SimpleNamespace(logdir=logdir, log=[])
        list(cmd_tools(SimpleNamespace(args=["load", name], manager=manager)) or [])

    yield SimpleNamespace(
        start=start, load=load, saved=lambda: ChatConfig.from_logdir(logdir).tools
    )
    clear_tools()
    get_config().chat = None


def test_loading_a_tool_keeps_the_one_from_a_file(chat, tmp_path):
    """It was saved by name, which nothing finds: gone after a resume."""
    path = _write_tool(tmp_path / "mine.py", "mine_tool")
    assert "mine_tool" in chat.start([str(path), "read"])

    chat.load("todo")
    assert chat.saved()[0] == str(path)
    assert "mine_tool" not in chat.saved()
    assert {"mine_tool", "read", "todo"} <= chat.start()


def test_load_a_file(chat, tmp_path, capsys):
    _write_tool(tmp_path / "two.py", "first_tool", "second_tool")
    chat.start(["read"])

    chat.load("./two.py")
    out = capsys.readouterr().out
    assert "Tool 'first_tool' loaded successfully." in out
    assert "Tool 'second_tool' loaded successfully." in out
    # Without ipython, a function is only callable through its own handler.
    assert all(t.execute for t in get_tools() if t.name == "first_tool")
    assert str(tmp_path / "two.py") in chat.saved()
    assert {"first_tool", "second_tool", "read"} <= chat.start()

    chat.load("./two.py")
    assert "already loaded" in capsys.readouterr().out


def test_a_file_brings_the_tools_it_requires(chat, tmp_path):
    _write_tool(tmp_path / "needs.py", "needy", extra=', requires_tools=["todo"]')
    chat.start(["read"])
    chat.load("needs.py")
    assert {"needy", "todo", "read"} == {t.name for t in get_tools()}
    assert {"needy", "todo", "read"} == chat.start()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "does not exist"),
        ("x = 1\n", "No tools found"),
        ("import nosuch_pkg\n", "No module named 'nosuch_pkg'"),
    ],
)
def test_a_file_that_cannot_be_loaded(chat, tmp_path, capsys, content, message):
    chat.start(["read"])
    if content is not None:
        (tmp_path / "bad.py").write_text(content, encoding="utf-8")
    chat.load("./bad.py")
    assert message in capsys.readouterr().out
    assert chat.saved() == ["read"]
    assert {t.name for t in get_tools()} == {"read"}


def test_a_bug_in_init_does_not_end_the_chat(chat, tmp_path, capsys):
    """The tool before it is taken back too, with the command it registered."""
    _write_tool(tmp_path / "bug.py", "fine", extra=', commands={"fine": print}')
    with (tmp_path / "bug.py").open("a", encoding="utf-8") as f:
        f.write(
            "def init():\n    raise KeyError('API_KEY')\n"
            "broken = ToolSpec(name='broken', desc='x', init=init)\n"
        )
    chat.start(["read"])
    chat.load("./bug.py")
    assert "KeyError: 'API_KEY'" in capsys.readouterr().out
    assert {t.name for t in get_tools()} == {"read"}
    assert "fine" not in _command_registry
    assert chat.saved() == ["read"]
