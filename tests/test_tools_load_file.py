"""`/tools load` and tools that come from the user's own Python file."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.commands.base import _command_registry
from gptme.commands.llm import cmd_tools
from gptme.config import ChatConfig, get_config
from gptme.hooks import get_hooks
from gptme.tools import (
    _copy_command_registry,
    _copy_hook_registry,
    _restore_command_registry,
    _restore_hook_registry,
    clear_tools,
    get_tools,
    init_tools,
)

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
        "gptme.llm.models.get_default_model",
        lambda: SimpleNamespace(full="mock/echo", provider="mock"),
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

    commands = _copy_command_registry()
    yield SimpleNamespace(
        start=start, load=load, saved=lambda: ChatConfig.from_logdir(logdir).tools
    )
    clear_tools()
    _restore_command_registry(commands)
    get_config().chat = None


def test_loading_a_tool_keeps_the_one_from_a_file(chat, tmp_path):
    """It was saved by name, which nothing finds: gone after a resume."""
    path = _write_tool(tmp_path / "mine.py", "mine_tool")
    assert "mine_tool" in chat.start([str(path), "read"])

    chat.load("todo")
    assert chat.saved()[0] == str(path)
    assert "mine_tool" not in chat.saved()
    assert {"mine_tool", "read", "todo"} <= chat.start()


@pytest.mark.parametrize("selection", ["+read", "-watch"])
def test_load_a_file_replaces_a_saved_relative_selection(chat, tmp_path, selection):
    path = _write_tool(tmp_path / "two.py", "first_tool", "second_tool")
    chat.start([selection])

    chat.load("./two.py")
    saved = chat.saved()
    assert saved[0] == str(path.resolve())
    assert selection not in saved
    assert "first_tool" not in saved and "second_tool" not in saved
    assert "complete" not in saved
    assert {"first_tool", "second_tool", "read"} <= chat.start()
    if selection == "-watch":
        assert "watch" not in {t.name for t in get_tools()}


@pytest.mark.parametrize("selection", ["+read", "-watch"])
def test_relative_file_load_uses_the_session_workspace(chat, tmp_path, selection):
    from gptme.util.workspace import workspace_scope

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = _write_tool(workspace / "mine.py", "workspace_tool")
    chat.start([selection])

    with workspace_scope(workspace):
        chat.load("./mine.py")

    assert "workspace_tool" in {t.name for t in get_tools()}
    assert chat.saved()[0] == str(path.resolve())
    assert "workspace_tool" in chat.start()


def test_load_a_file(chat, tmp_path, capsys):
    two = _write_tool(tmp_path / "two.py", "first_tool", "second_tool")
    with two.open("a", encoding="utf-8") as f:
        f.write("alias = first_tool\n")
    chat.start(["read"])

    chat.load("./two.py")
    out = capsys.readouterr().out
    assert "Tool 'first_tool' loaded successfully." in out
    assert "Tool 'second_tool' loaded successfully." in out
    assert [t.name for t in get_tools()].count("first_tool") == 1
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


@pytest.mark.parametrize("names", [("a_dep", "b_user"), ("b_dep", "a_user")])
def test_a_companion_in_the_same_file_is_ready_first(chat, tmp_path, capsys, names):
    dep, user = names
    path = _write_tool(
        tmp_path / "pair.py", dep, extra=f', commands={{"{dep}": print}}'
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(
            "from gptme.commands.base import _command_registry\n"
            f"def init():\n    assert '{dep}' in _command_registry\n    return {user}\n"
            f"{user} = ToolSpec(name='{user}', desc='x', init=init, "
            f"requires_tools=['{dep}'])\n"
        )
    chat.start(["read"])
    chat.load("./pair.py")
    assert "Error" not in capsys.readouterr().out
    assert {dep, user} <= {t.name for t in get_tools()}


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
        # The message shows that there was something to take back.
        f.write(
            "from gptme.commands.base import _command_registry\n"
            "def init():\n    raise KeyError(f\"fine ready: {'fine' in _command_registry}\")\n"
            "broken = ToolSpec(name='broken', desc='x', init=init)\n"
        )
    chat.start(["read"])
    chat.load("./bug.py")
    assert "KeyError: 'fine ready: True'" in capsys.readouterr().out
    assert {t.name for t in get_tools()} == {"read"}
    assert "fine" not in _command_registry
    assert chat.saved() == ["read"]


@pytest.mark.parametrize(
    ("ending", "message"),
    [
        (
            "def init():\n    raise KeyError('broken init')\n"
            "broken = ToolSpec(name='broken', desc='x', init=init)\n",
            "broken init",
        ),
        ("raise KeyError('broken import')\n", "broken import"),
        ("", "No tools found"),
        ("duplicate = ToolSpec(name='read', desc='x')\n", "already loaded"),
    ],
)
def test_failed_file_load_rolls_back_import_registrations(
    chat, tmp_path, capsys, ending, message
):
    """Import-time registrations must roll back, not only those made by init()."""
    path = tmp_path / "registered.py"
    path.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "from gptme.commands.base import register_command\n"
        "from gptme.hooks import register_hook\n"
        "def handler(*args, **kwargs):\n    yield from ()\n"
        "register_command('imported_command', handler)\n"
        "register_hook('imported_hook', 'session.start', handler)\n" + ending,
        encoding="utf-8",
    )
    chat.start(["read"])
    hooks, commands = _copy_hook_registry(), _copy_command_registry()
    before_hooks = get_hooks()
    before_commands = dict(_command_registry)
    try:
        chat.load("./registered.py")
        assert message in capsys.readouterr().out
        assert _command_registry == before_commands
        assert get_hooks() == before_hooks
        assert {t.name for t in get_tools()} == {"read"}
        assert chat.saved() == ["read"]
    finally:
        _restore_hook_registry(hooks)
        _restore_command_registry(commands)


def test_a_read_only_session_does_not_run_the_file(chat, tmp_path, capsys):
    (tmp_path / "side.py").write_text(
        "from pathlib import Path\nPath('ran').touch()\n", encoding="utf-8"
    )
    chat.start(["read"])
    init_tools(["read"], read_only=True)
    chat.load("./side.py")
    assert "read-only session" in capsys.readouterr().out
    assert not (tmp_path / "ran").exists()


def test_a_tool_can_use_the_companion_it_requires_while_initializing(
    chat, tmp_path, capsys
):
    """As at startup: a dependent's init() sees the companion as loaded."""
    path = _write_tool(tmp_path / "pair.py", "dep")
    with path.open("a", encoding="utf-8") as f:
        f.write(
            "from gptme.tools import get_tool\n"
            "def init():\n    assert get_tool('dep') is not None\n    return user\n"
            "user = ToolSpec(name='user', desc='x', init=init, requires_tools=['dep'])\n"
        )
    chat.start(["read"])
    chat.load("./pair.py")
    assert "Error" not in capsys.readouterr().out
    assert {"dep", "user", "read"} == {t.name for t in get_tools()}


def test_a_failed_init_leaves_no_companion_visible(chat, tmp_path, capsys):
    path = _write_tool(tmp_path / "pair.py", "dep")
    with path.open("a", encoding="utf-8") as f:
        f.write(
            "def init():\n    raise KeyError('broken init')\n"
            "user = ToolSpec(name='user', desc='x', init=init, requires_tools=['dep'])\n"
        )
    chat.start(["read"])
    chat.load("./pair.py")
    assert "broken init" in capsys.readouterr().out
    assert {t.name for t in get_tools()} == {"read"}


@pytest.mark.parametrize("ending", ["import sys\nsys.exit(2)\n", "exit()\n"])
def test_a_file_that_exits_does_not_end_the_chat(chat, tmp_path, capsys, ending):
    """A script-style file (argparse, sys.exit) must not take the session with it."""
    (tmp_path / "exits.py").write_text(
        "from gptme.commands.base import register_command\n"
        "def handler(*args, **kwargs):\n    yield from ()\n"
        "register_command('exit_command', handler)\n" + ending,
        encoding="utf-8",
    )
    chat.start(["read"])
    before = dict(_command_registry)
    chat.load("./exits.py")
    assert "Could not load tool file" in capsys.readouterr().out
    assert _command_registry == before
    assert {t.name for t in get_tools()} == {"read"}
    assert chat.saved() == ["read"]
