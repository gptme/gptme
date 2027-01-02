"""Tests for the todo tools."""

import json

import pytest

from gptme.tools.todo import TodoItem, _get_todos, _todoread, _todowrite


@pytest.fixture(autouse=True)
def clear_todos(tmp_path):
    """Bind an isolated conversation and release its state after each test."""
    from gptme.logmanager import LogManager
    from gptme.tools.todo import clear_todo_state

    manager = LogManager(logdir=tmp_path / "conversation", lock=False)
    yield
    list(clear_todo_state(manager))


def replay_todos(messages):
    from gptme.logmanager import LogManager

    manager = LogManager.get_current_log()
    assert manager is not None
    from gptme.tools.todo import replay_todo_on_session_start

    return replay_todo_on_session_start(manager.logdir, None, messages)


def test_todo_item():
    """Test TodoItem class."""
    item = TodoItem("1", "Test todo", "pending")
    assert item.id == "1"
    assert item.text == "Test todo"
    assert item.state == "pending"

    # Test serialization
    data = item.to_dict()
    assert data["id"] == "1"
    assert data["text"] == "Test todo"
    assert data["state"] == "pending"
    assert "created" in data
    assert "updated" in data

    # Test deserialization
    item2 = TodoItem.from_dict(data)
    assert item2.id == item.id
    assert item2.text == item.text
    assert item2.state == item.state


def test_todoread_empty():
    """Test reading empty todo list."""
    result = _todoread()
    assert "📝 Todo list is empty" in result


def test_todowrite_add():
    """Test adding todos."""
    # Add a todo
    result = _todowrite("add", "Test", "todo")
    assert "Added todo 1: Test todo" in result
    assert "1" in _get_todos()
    assert _get_todos()["1"]["text"] == "Test todo"
    assert _get_todos()["1"]["state"] == "pending"

    # Add another todo
    result = _todowrite("add", "Second", "task")
    assert "Added todo 2: Second task" in result
    assert "2" in _get_todos()


@pytest.mark.parametrize(
    ("written", "state"),
    [
        ("done", "completed"),
        ("complete", "completed"),
        ("Completed", "completed"),
        ("in-progress", "in_progress"),
        ("in progress", "in_progress"),
    ],
)
def test_update_accepts_common_state_spellings(written, state):
    """A state in another spelling must not replace the todo's text."""
    from gptme.tools.todo import execute_todo, has_incomplete_todos

    list(execute_todo('add "Write tests"', ["write"], None))
    msgs = list(execute_todo(f"update 1 {written}", ["write"], None))

    assert msgs[0].content == f"Updated todo 1 state to: {state}"
    assert _get_todos()["1"]["text"] == "Write tests"
    assert _get_todos()["1"]["state"] == state
    assert has_incomplete_todos() is (state != "completed")


def test_update_text_that_contains_a_state_word():
    """Only a value that is nothing but a state changes the state."""
    from gptme.tools.todo import execute_todo

    list(execute_todo('add "Write tests"', ["write"], None))
    list(execute_todo('update 1 "Get the login page done"', ["write"], None))

    assert _get_todos()["1"]["text"] == "Get the login page done"
    assert _get_todos()["1"]["state"] == "pending"


def test_todowrite_add_with_quotes():
    """Syntax quotes are removed once, by tokenization in the real handler."""
    from gptme.tools.todo import execute_todo

    list(execute_todo('add "Complete the project"', ["write"], None))
    assert _get_todos()["1"]["text"] == "Complete the project"


def test_todowrite_add_keeps_literal_boundary_quotes():
    """Quote characters that are data (not syntax) are stored verbatim."""
    from gptme.tools.todo import execute_todo

    list(execute_todo('add "check users\'"', ["write"], None))
    list(execute_todo("add 'say \"quoted label\"'", ["write"], None))
    list(execute_todo('add "check user\'s account"', ["write"], None))
    todos = _get_todos()
    assert todos["1"]["text"] == "check users'"
    assert todos["2"]["text"] == 'say "quoted label"'
    assert todos["3"]["text"] == "check user's account"


def test_todowrite_update_text_keeps_literal_boundary_quotes():
    from gptme.tools.todo import execute_todo

    list(execute_todo("add original", ["write"], None))
    list(execute_todo('update 1 "check users\'"', ["write"], None))
    assert _get_todos()["1"]["text"] == "check users'"


def test_todowrite_update_state():
    """Test updating todo state."""
    # Add a todo first
    _todowrite("add", "Test", "todo")

    # Update state to in_progress
    result = _todowrite("update", "1", "in_progress")
    assert "Updated todo 1 state to: in_progress" in result
    assert _get_todos()["1"]["state"] == "in_progress"

    # Update state to completed
    result = _todowrite("update", "1", "completed")
    assert "Updated todo 1 state to: completed" in result
    assert _get_todos()["1"]["state"] == "completed"


def test_todowrite_update_paused():
    """Test updating todo state to paused."""
    _todowrite("add", "Test", "todo")

    # Update state to paused
    result = _todowrite("update", "1", "paused")
    assert "Updated todo 1 state to: paused" in result
    assert _get_todos()["1"]["state"] == "paused"

    # Verify paused shows correct emoji in list
    result = _todoread()
    assert "⏸️" in result

    # Verify paused counts as incomplete
    from gptme.tools.todo import get_incomplete_todos_summary, has_incomplete_todos

    assert has_incomplete_todos()
    summary = get_incomplete_todos_summary()
    assert "Test todo" in summary


def test_todowrite_update_text():
    """Test updating todo text."""
    # Add a todo first
    _todowrite("add", "Original", "text")

    # Update text
    result = _todowrite("update", "1", "New", "text")
    assert "Updated todo 1 text to: New text" in result
    assert _get_todos()["1"]["text"] == "New text"


def test_todowrite_remove():
    """Test removing todos."""
    # Add todos
    _todowrite("add", "First", "todo")
    _todowrite("add", "Second", "todo")

    # Remove first todo
    result = _todowrite("remove", "1")
    assert "Removed todo 1: First todo" in result
    assert "1" not in _get_todos()
    assert "2" in _get_todos()


def test_todowrite_clear_all():
    """Test clearing all todos."""
    # Add todos
    _todowrite("add", "First", "todo")
    _todowrite("add", "Second", "todo")

    # Clear all
    result = _todowrite("clear")
    assert "Cleared 2 todos" in result
    assert len(_get_todos()) == 0


@pytest.mark.parametrize("word", ["done", "Completed", "complete"])
def test_todowrite_clear_reads_the_word_like_update(word):
    for name in ("alpha", "beta"):
        _todowrite("add", name)
    _todowrite("update", "1", word)

    assert _todowrite("clear", word) == "Cleared 1 completed todos"
    assert [t["text"] for t in _get_todos().values()] == ["beta"]


@pytest.mark.parametrize("words", [("finished",), ("all", "done"), ("2",)])
def test_todowrite_clear_refuses_an_unknown_word(words):
    _todowrite("add", "alpha")

    assert "nothing was cleared" in _todowrite("clear", *words)
    assert len(_get_todos()) == 1
    assert _todowrite("clear", "all") == "Cleared 1 todos"


@pytest.mark.parametrize(
    ("output", "left"),
    [
        # Older versions cleared everything for a word they did not know
        ("Cleared 2 todos", ["gamma"]),
        ("Cleared 1 completed todos", ["beta", "gamma"]),
    ],
)
def test_replay_clear_done_follows_what_it_did(output, left):
    from gptme.message import Message

    def call(body: str) -> Message:
        return Message("assistant", f"```todo write\n{body}\n```")

    log = [
        Message("user", "hi"),
        call('add "alpha"\nadd "beta"\nupdate 1 done'),
        Message("system", "Added todo 1: alpha\nAdded todo 2: beta"),
        call("clear done"),
        Message("system", output),
        call('add "gamma"'),
    ]
    list(replay_todos(log))
    assert [t["text"] for t in _get_todos().values()] == left


@pytest.mark.parametrize(
    "refused", [['write add "gamma"'], ["write clear", 'write add "gamma"']]
)
def test_replay_old_clear_done_before_a_refused_write(refused):
    from gptme.message import Message

    def call(body: str) -> Message:
        return Message("assistant", f"```todo write\n{body}\n```")

    error = "Error: Unknown operation 'write'. Use: add, update, remove, clear"
    log = [
        Message("user", "hi"),
        call('add "alpha"\nadd "beta"\nupdate 1 done'),
        Message("system", "Added todo 1: alpha\nAdded todo 2: beta"),
        call("\n".join(["clear done", *refused])),
        Message("system", "\n".join(["Cleared 2 todos", *[error] * len(refused)])),
        call('add "delta"'),
    ]
    list(replay_todos(log))
    assert {k: t["text"] for k, t in _get_todos().items()} == {"1": "delta"}


def test_replay_old_clear_done_before_a_line_it_could_not_read():
    from gptme.message import Message

    def call(body: str) -> Message:
        return Message("assistant", f"```todo write\n{body}\n```")

    log = [
        Message("user", "hi"),
        call('add "alpha"\nadd "beta"\nupdate 1 done'),
        Message("system", "Added todo 1: alpha\nAdded todo 2: beta"),
        call("clear done\nadd Fix the user's login"),
        # Older versions gave only the error, not what the lines before it did
        Message("system", "Error executing tool 'todo': No closing quotation"),
        call('add "delta"'),
    ]
    list(replay_todos(log))
    assert {k: t["text"] for k, t in _get_todos().items()} == {"1": "delta"}


def test_todowrite_clear_completed():
    """Test clearing only completed todos."""
    # Add todos
    _todowrite("add", "First", "todo")
    _todowrite("add", "Second", "todo")
    _todowrite("add", "Third", "todo")

    # Mark some as completed
    _todowrite("update", "1", "completed")
    _todowrite("update", "2", "in_progress")

    # Clear completed
    result = _todowrite("clear", "completed")
    assert "Cleared 1 completed todos" in result
    assert "1" not in _get_todos()
    assert "2" in _get_todos()
    assert "3" in _get_todos()


def test_todoread_with_todos():
    """Test reading todo list with content."""
    # Add todos in different states
    _todowrite("add", "Pending", "task")
    _todowrite("add", "Active", "task")
    _todowrite("add", "Done", "task")

    _todowrite("update", "2", "in_progress")
    _todowrite("update", "3", "completed")

    # Read the list
    result = _todoread()

    assert "Todo List:" in result
    assert "1. 🔲 Pending task" in result
    assert "2. 🔄 Active task" in result
    assert "3. ✅ Done task" in result
    # Check summary exists (order may vary due to Counter)
    assert "Summary: 3 total" in result
    assert "pending: 1" in result
    assert "in_progress: 1" in result
    assert "completed: 1" in result


def test_todowrite_errors():
    """Test error handling."""
    # No operation args
    result = _todowrite("add")
    assert "Error: add requires todo text" in result

    # Update non-existent todo
    result = _todowrite("update", "999", "completed")
    assert "Error: Todo 999 not found" in result

    # Update without parameters
    result = _todowrite("update", "1")
    assert "Error: update requires ID and state/text" in result

    # Remove non-existent todo
    result = _todowrite("remove", "999")
    assert "Error: Todo 999 not found" in result

    # Remove without ID
    result = _todowrite("remove")
    assert "Error: remove requires ID" in result

    # Unknown operation
    result = _todowrite("unknown")
    assert "Error: Unknown operation 'unknown'" in result


def test_todo_id_generation():
    """Test that todo IDs are generated correctly."""
    # Add todos and check IDs
    _todowrite("add", "First")
    assert "1" in _get_todos()

    _todowrite("add", "Second")
    assert "2" in _get_todos()

    # Remove middle todo
    _todowrite("remove", "1")

    # Next todo should get next available ID
    _todowrite("add", "Third")
    assert "3" in _get_todos()


def test_conversation_scoped_storage():
    """Test that todos are stored in conversation scope."""
    # Add a todo
    _todowrite("add", "Test", "todo")
    assert len(_get_todos()) == 1

    # Clear the global storage (simulating new conversation)
    _get_todos().clear()

    # Should be empty
    result = _todoread()
    assert "📝 Todo list is empty" in result


def test_execute_todo_read():
    """Test execute_todo with read subcommand."""
    from gptme.tools.todo import execute_todo

    # Test read on empty list
    msgs = list(execute_todo(None, ["read"], None))
    assert len(msgs) == 1
    assert "📝 Todo list is empty" in msgs[0].content

    # Add some todos
    _todowrite("add", "Task one")
    _todowrite("add", "Task two")

    # Test read with content
    msgs = list(execute_todo(None, ["read"], None))
    assert len(msgs) == 1
    assert "Todo List:" in msgs[0].content
    assert "Task one" in msgs[0].content
    assert "Task two" in msgs[0].content


def test_execute_todo_write():
    """Test execute_todo with write subcommand."""
    from gptme.tools.todo import execute_todo

    # Test write with add operations
    content = 'add "First task"\nadd "Second task"'
    msgs = list(execute_todo(content, ["write"], None))
    assert len(msgs) == 1
    assert "Added todo 1" in msgs[0].content
    assert "Added todo 2" in msgs[0].content

    # Verify todos were added
    assert "1" in _get_todos()
    assert "2" in _get_todos()

    # Test write with update
    msgs = list(execute_todo("update 1 in_progress", ["write"], None))
    assert "Updated todo 1 state to: in_progress" in msgs[0].content
    assert _get_todos()["1"]["state"] == "in_progress"


def test_execute_todo_write_reports_saved_lines_before_an_unreadable_one():
    """The caller must know which lines ran, or it repeats them as duplicates."""
    from gptme.tools.todo import execute_todo

    body = 'add "Set up the project"\nadd Fix the user\'s login\nadd "Write tests"'
    (result,) = execute_todo(body, ["write"], None)

    assert "Added todo 1: Set up the project" in result.content
    assert "line 2 of 3: add Fix the user's login" in result.content
    assert "results above are saved" in result.content
    assert (result.metadata or {}).get("tool_status") == "failed"
    assert [todo["text"] for todo in _get_todos().values()] == ["Set up the project"]


def test_execute_todo_write_says_when_an_unreadable_line_saved_nothing():
    from gptme.tools.todo import execute_todo

    (result,) = execute_todo("add Fix the user's login", ["write"], None)

    assert "Nothing was saved" in result.content
    assert not _get_todos()


def test_execute_todo_default_read():
    """Test execute_todo defaults to read when no subcommand given."""
    from gptme.tools.todo import execute_todo

    # No args should default to read
    msgs = list(execute_todo(None, None, None))
    assert len(msgs) == 1
    assert "📝 Todo list is empty" in msgs[0].content


def test_execute_todo_invalid_subcommand():
    """Test execute_todo with invalid subcommand."""
    from gptme.tools.todo import execute_todo

    msgs = list(execute_todo(None, ["invalid"], None))
    assert len(msgs) == 1
    assert "Error: Unknown subcommand" in msgs[0].content


def test_todo_helper_for_replay():
    """Test _todo helper function used by replay mechanism."""
    from gptme.tools.todo import _todo

    # Test routing to write operations
    result = _todo("add", "Replay task")
    assert "Added todo 1" in result

    # Test routing to read
    result = _todo("read")
    assert "Todo List:" in result
    assert "Replay task" in result

    # Test other write operations
    result = _todo("update", "1", "completed")
    assert "Updated todo 1 state to: completed" in result

    result = _todo("clear")
    assert "Cleared" in result


@pytest.fixture
def xml_format():
    from gptme.tools.base import get_tool_format, set_tool_format

    prev = get_tool_format()
    set_tool_format("xml")
    yield
    set_tool_format(prev)


def test_replay_ignores_system_prompt_examples(xml_format):
    """Tool examples rendered in the (xml) system prompt must not restore phantom todos.

    Build the example with the real ToolUse XML serializer so the test pins the
    exact format the code parses: if system-message filtering were removed, the
    example would parse as a genuine todo write and this assertion would fail.
    """
    from gptme.message import Message
    from gptme.tools.base import ToolUse

    example = ToolUse(
        "todo", ["write"], 'add "Implement core functionality"'
    ).to_output("xml")
    msgs = [Message("system", example), Message("user", "hi")]
    assert list(replay_todos(msgs)) == []
    assert not _get_todos()


def test_replay_restores_assistant_todos(xml_format):
    from gptme.message import Message

    call = '<tool-use>\n<todo args="write">\nadd "Real task"\n</todo>\n</tool-use>'
    out = list(replay_todos([Message("user", "hi"), Message("assistant", call)]))
    assert out and "Restored todo state" in out[0].content
    assert _get_todos()["1"]["text"] == "Real task"


def _execute(code=None, args=None, kwargs=None):
    """Run execute_todo and return the message contents."""
    from gptme.tools.todo import execute_todo

    return [msg.content for msg in execute_todo(code, args, kwargs)]


def test_execute_todo_command_kwarg_add():
    """Native tool calls pass the whole command as a single 'command' kwarg."""
    result = _execute(kwargs={"command": 'write add "Implement core functionality"'})
    assert result == ["Added todo 1: Implement core functionality"]
    assert _get_todos()["1"]["text"] == "Implement core functionality"


def test_execute_todo_command_kwarg_read():
    """A 'read' command lists the todos instead of silently doing nothing."""
    _todowrite("add", "Existing", "task")
    result = _execute(kwargs={"command": "read"})
    assert "Existing" in result[0]


def test_execute_todo_command_kwarg_multiple_operations():
    """Multiple write operations can be separated by newlines."""
    result = _execute(kwargs={"command": 'write\nadd "First"\nadd "Second"'})
    assert result == ["Added todo 1: First\nAdded todo 2: Second"]
    assert _get_todos()["1"]["text"] == "First"
    assert _get_todos()["2"]["text"] == "Second"


def test_execute_todo_write_repeated_on_every_line():
    """Repeating 'write' on each line adds every todo, not only the first."""
    command = 'write add "First"\nwrite add "Second"\nwrite update 1 in_progress'
    result = _execute(kwargs={"command": command})
    assert "Error" not in result[0]
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == [
        ("First", "in_progress"),
        ("Second", "pending"),
    ]


@pytest.mark.parametrize("line", ["write write", '"write"', "write write bogus"])
def test_a_repeated_write_never_reads_as_a_refusal_by_an_old_version(line):
    """Replay takes "Unknown operation 'write'" as the mark of an old log."""
    result = _execute(kwargs={"command": f'write add "One"\n{line}'})
    assert "Error" in result[0]
    assert "Unknown operation 'write'" not in result[0]


def test_execute_todo_command_kwarg_write_operation_without_subcommand():
    """A write operation sent without the 'write' subcommand still works."""
    result = _execute(kwargs={"command": 'add "Bare operation"'})
    assert result == ["Added todo 1: Bare operation"]


def test_execute_todo_markdown_block_without_subcommand_writes():
    """A ```todo block holding write operations adds them instead of reading."""
    result = _execute(code='add "write report"\nadd "open PR"', args=[])
    assert result == ["Added todo 1: write report\nAdded todo 2: open PR"]


@pytest.mark.parametrize(
    "body",
    [
        'write add "First"\nadd "Second"',
        'write\nadd "First"\nadd "Second"',
        'write add "First"\nwrite add "Second"',
        'WRITE add "First"\nadd "Second"',
    ],
)
def test_execute_todo_markdown_block_with_write_in_body(body):
    """A bare ```todo block whose body starts with 'write' stores the items."""
    result = _execute(code=body, args=[])
    assert result == ["Added todo 1: First\nAdded todo 2: Second"]
    assert [todo["text"] for todo in _get_todos().values()] == ["First", "Second"]


def test_execute_todo_markdown_block_with_read_in_body():
    _todowrite("add", "Existing")
    result = _execute(code="read", args=[])
    assert "Existing" in result[0]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ('save "x"', "Error: Unknown todo command 'save'"),
        ("list", "Error: Unknown todo command 'list'"),
        ('writeadd "x"', "Error: Unknown todo command 'writeadd'"),
        ('read add "x"', "Error: todo read takes no operations"),
        ('read\nadd "x"', "Error: todo read takes no operations"),
    ],
)
def test_execute_todo_markdown_block_with_unknown_command_errors(body, error):
    """Other text gets an error, not the list, which reads like a success."""
    _todowrite("add", "Existing")
    result = _execute(code=body, args=[])
    assert len(result) == 1
    assert result[0].startswith(error)
    assert "Existing" not in result[0]
    assert [todo["text"] for todo in _get_todos().values()] == ["Existing"]


@pytest.mark.parametrize(
    ("body", "restored"),
    [
        ('add "write report"\nadd "open PR"', ["write report", "open PR"]),
        ("read", []),
        ('write add "write report"\nadd "open PR"', ["write report", "open PR"]),
        ('write\nadd "write report"\nadd "open PR"', ["write report", "open PR"]),
        ('write add "a"\nwrite add "b"', ["a", "b"]),
        ('save "x"', []),
        ('read add "x"', []),
    ],
)
def test_replay_matches_a_markdown_block_without_subcommand(body, restored):
    """Resuming a conversation restores what the bare ```todo block did."""
    from gptme.message import Message

    call = Message("assistant", f"```todo\n{body}\n```")
    list(replay_todos([Message("user", "hi"), call]))
    assert [todo["text"] for todo in _get_todos().values()] == restored


def test_replay_skips_a_bare_write_block_that_an_old_version_read():
    """Before #7671 a bare 'write add' block only listed the todos."""
    from gptme.message import Message

    msgs = [
        Message("user", "hi"),
        Message("assistant", '```todo\nwrite add "x"\n```'),
        Message("system", "📝 Todo list is empty"),
        Message("assistant", '```todo write\nadd "x"\n```'),
        Message("system", "Added todo 1: x"),
        Message("assistant", "```todo write\nupdate 1 completed\n```"),
        Message("system", "Updated todo 1 state to: completed"),
    ]
    list(replay_todos(msgs))
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == [
        ("x", "completed")
    ]


def test_replay_keeps_a_bare_write_block_beside_a_read_of_another_call():
    """A list printed by another call in the same turn is not this call's."""
    from gptme.message import Message

    msgs = [
        Message("user", "hi"),
        Message("assistant", '```todo\nwrite add "x"\n```\n\n```todo read\n```'),
        Message("system", "Added todo 1: x", metadata={"tool_call": 0}),
        Message("system", "Todo List:\n1. 🔲 x", metadata={"tool_call": 1}),
    ]
    list(replay_todos(msgs))
    assert [t["text"] for t in _get_todos().values()] == ["x"]


@pytest.mark.parametrize("read_first", [False, True])
@pytest.mark.parametrize("provenance", [False, True])
def test_replay_preserves_bare_write_with_read_after_serialization(
    read_first, provenance
):
    """Resume the actual mixed-call results, including old logs without metadata."""
    from gptme.message import Message, msgs_to_toml, toml_to_msgs
    from gptme.tools import init_tools
    from gptme.tools.base import ToolUse

    init_tools(["todo"])
    write = '```todo\nwrite add "x"\n```'
    read = "```todo read\n```"
    content = "\n\n".join([read, write] if read_first else [write, read])
    assistant = Message("assistant", content, metadata={"tool_format": "markdown"})
    calls = list(ToolUse.iter_from_content(content, tool_format_override="markdown"))
    results = [
        result
        for index, call in enumerate(calls)
        for result in call.execute(call_index=index)
    ]
    assert [t["text"] for t in _get_todos().values()] == ["x"]
    if not provenance:
        results = [result.replace(metadata=None) for result in results]
    log = [Message("user", "hi"), assistant, *results]
    log.append(Message("assistant", "```todo write\nupdate 1 completed\n```"))
    _get_todos().clear()
    list(replay_todos(toml_to_msgs(msgs_to_toml(log))))
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == [
        ("x", "completed")
    ]


@pytest.mark.parametrize("read_first", [False, True])
@pytest.mark.parametrize("provenance", [False, True])
def test_replay_skips_old_bare_read_beside_another_read(read_first, provenance):
    """Old bare writes still add nothing when another read shares the turn."""
    from gptme.message import Message

    write = '```todo\nwrite add "x"\n```'
    read = "```todo read\n```"
    log = [
        Message("user", "hi"),
        Message(
            "assistant", "\n\n".join([read, write] if read_first else [write, read])
        ),
        *[
            Message(
                "system",
                "📝 Todo list is empty",
                metadata={"tool_call": index} if provenance else None,
            )
            for index in range(2)
        ],
        Message("assistant", '```todo write\nadd "x"\n```'),
        Message("system", "Added todo 1: x"),
        Message("assistant", "```todo write\nupdate 1 completed\n```"),
    ]
    list(replay_todos(log))
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == [
        ("x", "completed")
    ]


@pytest.mark.parametrize("shell_first", [False, True])
@pytest.mark.parametrize("extra_shell_result", [False, True])
@pytest.mark.parametrize("bare_wrote", [False, True])
def test_replay_attributes_legacy_bare_result_in_mixed_tool_turn(
    shell_first, extra_shell_result, bare_wrote
):
    from gptme.message import Message

    bare = '```todo\nwrite add "x"\n```'
    shell = "```shell\nprintf hello\n```"
    todo_results = [
        Message("system", "Added todo 1: x" if bare_wrote else "📝 Todo list is empty")
    ]
    shell_results = [Message("system", "Ran command: `printf hello`\n\nhello")]
    if extra_shell_result:
        shell_results.append(Message("system", "Process exited with code 0"))
    log = [
        Message("user", "hi"),
        Message(
            "assistant", "\n\n".join([shell, bare] if shell_first else [bare, shell])
        ),
        *(
            shell_results + todo_results
            if shell_first
            else todo_results + shell_results
        ),
        Message("assistant", '```todo write\nadd "y"\n```'),
        Message("system", f"Added todo {2 if bare_wrote else 1}: y"),
        Message("assistant", "```todo write\nupdate 1 completed\n```"),
    ]
    list(replay_todos(log))
    expected = (
        [("x", "completed"), ("y", "pending")] if bare_wrote else [("y", "completed")]
    )
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == expected


@pytest.mark.parametrize("missing_id", ["999", "missing", "missing id"])
def test_replay_matches_legacy_missing_id_errors_beside_a_bare_read(missing_id):
    from gptme.message import Message

    log = [
        Message("user", "hi"),
        Message(
            "assistant",
            '```todo\nwrite add "x"\n```\n\n'
            f'```todo write\nupdate "{missing_id}" completed\n```',
        ),
        Message("system", "📝 Todo list is empty"),
        Message("system", f"Error: Todo {missing_id} not found"),
        Message("assistant", '```todo write\nadd "y"\n```'),
        Message("system", "Added todo 1: y"),
        Message("assistant", "```todo write\nupdate 1 completed\n```"),
    ]
    list(replay_todos(log))
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == [
        ("y", "completed")
    ]


def test_execute_todo_positional_args_still_work():
    """Markdown-style calls set args positionally and keep working."""
    result = _execute(code='add "Legacy call"', args=["write"])
    assert result == ["Added todo 1: Legacy call"]


def test_execute_todo_no_args_reads():
    """Without a subcommand the list is read (not silently written)."""
    result = _execute()
    assert "📝 Todo list is empty" in result[0]
    assert not _get_todos()


@pytest.fixture
def native_tool_format():
    """Use the native ("tool") format, where calls carry a JSON argument object."""
    from gptme.tools.base import get_tool_format, set_tool_format

    prev = get_tool_format()
    set_tool_format("tool")
    yield
    set_tool_format(prev)


def test_replay_restores_native_todo_writes(native_tool_format):
    """Native tool calls carry the command in a kwarg; they must replay too."""
    from gptme.message import Message

    call = '@todo(call_1): {"command": "write add \\"Native task\\""}'
    out = list(replay_todos([Message("user", "hi"), Message("assistant", call)]))
    assert out and "Restored todo state" in out[0].content
    assert _get_todos()["1"]["text"] == "Native task"


def test_replay_restores_write_repeated_on_every_line(native_tool_format):
    """Resuming restores the same todos that the repeated 'write' added."""
    from gptme.message import Message

    call = '@todo(call_1): {"command": "write add \\"One\\"\\nwrite add \\"Two\\""}'
    list(replay_todos([Message("user", "hi"), Message("assistant", call)]))
    assert [t["text"] for t in _get_todos().values()] == ["One", "Two"]


def test_replay_keeps_ids_of_a_log_that_refused_a_repeated_write(native_tool_format):
    """Older versions refused the later lines; restoring them would shift IDs."""
    from gptme.message import Message

    def call(command: str) -> Message:
        return Message(
            "assistant", f"@todo(call_1): {json.dumps({'command': command})}"
        )

    refused = "Error: Unknown operation 'write'. Use: add, update, remove, clear"
    log = [
        Message("user", "hi"),
        call('write add "One"\nwrite add "Two"'),
        Message("system", f"Added todo 1: One\n{refused}", call_id="call_1"),
        call('write add "Two"'),
        Message("system", "Added todo 2: Two"),
        call("write update 2 completed"),
    ]
    list(replay_todos(log))
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == [
        ("One", "pending"),
        ("Two", "completed"),
    ]


def test_replay_ignores_the_refusal_quoted_by_another_call(native_tool_format):
    """A shell call in the same message can print the error from an old log."""
    from gptme.message import Message

    todo_call = json.dumps({"command": 'write add "One"\nwrite add "Two"'})
    log = [
        Message("user", "hi"),
        Message("assistant", f"@todo(call_1): {todo_call}"),
        Message("system", "Added todo 1: One\nAdded todo 2: Two", call_id="call_1"),
        Message("system", "Error: Unknown operation 'write'.", call_id="call_2"),
    ]
    list(replay_todos(log))
    assert [t["text"] for t in _get_todos().values()] == ["One", "Two"]


@pytest.mark.slow
@pytest.mark.parametrize("tool_format", ["markdown", "xml"])
@pytest.mark.parametrize("shell_first", [False, True])
def test_replay_matches_results_to_the_call(tool_format, shell_first):
    """A different tool's quoted refusal must not undo a successful todo write."""
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.base import ToolUse

    init_tools(["todo", "shell"])
    todo = ToolUse("todo", ["write"], 'add "One"\nwrite add "Two"')
    shell = ToolUse("shell", [], "printf \"Error: Unknown operation 'write'.\\n\"")
    calls = [shell, todo] if shell_first else [todo, shell]
    content = "\n".join(call.to_output(tool_format) for call in calls)
    assistant = Message("assistant", content, metadata={"tool_format": tool_format})
    parsed = list(ToolUse.iter_from_content(content, tool_format_override=tool_format))
    results = [
        result
        for index, call in enumerate(parsed)
        for result in call.execute(call_index=index)
    ]
    assert [t["text"] for t in _get_todos().values()] == ["One", "Two"]
    log = [Message("user", "hi"), assistant, *results]
    # Resume from serialized messages, not the execution-time store.
    _get_todos().clear()
    from gptme.message import msgs_to_toml, toml_to_msgs

    list(replay_todos(toml_to_msgs(msgs_to_toml(log))))
    assert [t["text"] for t in _get_todos().values()] == ["One", "Two"]


@pytest.mark.parametrize("tool_format", ["markdown", "xml"])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("provenance", [False, True])
def test_replay_preserves_actual_ids(tool_format, legacy, provenance):
    """Use result identity when present, or the whole old result when absent."""
    from gptme.message import Message
    from gptme.tools.base import ToolUse

    todo = ToolUse("todo", ["write"], 'add "One"\nwrite add "Two"')
    shell = ToolUse("shell", [], "grep Error old.log")
    refused = "Error: Unknown operation 'write'. Use: add, update, remove, clear"
    log = [
        Message("user", "hi"),
        Message(
            "assistant",
            "\n".join(call.to_output(tool_format) for call in [todo, shell]),
            metadata={"tool_format": tool_format},
        ),
        Message(
            "system",
            f"Added todo 1: One\n{refused if legacy else 'Added todo 2: Two'}",
            metadata={"tool_call": 0} if provenance else None,
        ),
        Message(
            "system",
            # With identity, even an exact copy of the old todo result is ignored.
            f"{'Added todo 1: One' if provenance else 'Ran command: grep Error old.log'}\n{refused}",
            metadata={"tool_call": 1} if provenance else None,
        ),
    ]
    if legacy:
        log.append(
            Message(
                "assistant",
                ToolUse("todo", ["write"], 'add "Two"').to_output(tool_format),
                metadata={"tool_format": tool_format},
            )
        )
    log.append(
        Message(
            "assistant",
            ToolUse("todo", ["write"], "update 2 completed").to_output(tool_format),
            metadata={"tool_format": tool_format},
        )
    )
    list(replay_todos(log))
    assert [(t["text"], t["state"]) for t in _get_todos().values()] == [
        ("One", "pending"),
        ("Two", "completed"),
    ]


def test_replay_restores_native_bare_write_operation(native_tool_format):
    """A native write operation without the 'write' subcommand replays too."""
    from gptme.message import Message

    call = '@todo(call_1): {"command": "add \\"Bare task\\""}'
    out = list(replay_todos([Message("user", "hi"), Message("assistant", call)]))
    assert out and "Restored todo state" in out[0].content
    assert _get_todos()["1"]["text"] == "Bare task"


def test_replay_skips_malformed_native_call(native_tool_format):
    """A malformed native call is skipped, not fatal to the replay."""
    from gptme.message import Message

    bad = '@todo(call_1): {"command": null}'
    good = '@todo(call_2): {"command": "write add \\"Survived\\""}'
    out = list(
        replay_todos(
            [
                Message("user", "hi"),
                Message("assistant", bad),
                Message("assistant", good),
            ],
        )
    )
    assert out and "Restored todo state" in out[0].content
    assert _get_todos()["1"]["text"] == "Survived"


def test_replay_tool_runs_the_calls_of_other_tools(tmp_path, monkeypatch, capsys):
    """/replay shell said that it had replayed the calls, and ran none of them."""
    from gptme.commands.export import _replay_tool
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools import init_tools

    monkeypatch.chdir(tmp_path)
    init_tools(["save", "append"])
    log = Log(
        messages=[
            Message("user", "```append x.txt\nnot this one\n```"),
            Message("assistant", "```append x.txt\none\n```\n```save y.txt\nno\n```"),
            Message("assistant", "```append x.txt\ntwo\n```"),
        ]
    )
    (tmp_path / "x.txt").write_text("zero\n")
    # append lives in save.py, a module of another name.
    _replay_tool(log, "append")
    assert (tmp_path / "x.txt").read_text() == "zero\none\ntwo\n"
    assert not (tmp_path / "y.txt").exists()
    assert "Went through 2 'append' operations" in capsys.readouterr().out


def test_replay_tool_ignores_system_prompt_examples(capsys):
    """/replay todo must not restore the tool examples shipped in the system prompt (#5179)."""
    from gptme.commands.export import _replay_tool
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(["todo"])
    example = Message("system", '```todo write\nadd "Set up project structure"\n```')
    _replay_tool(Log(messages=[example, Message("user", "hi")]), "todo")
    assert _get_todos() == {}
    assert "No 'todo' operations found" in capsys.readouterr().out

    real = Message("assistant", '```todo write\nadd "Real task"\n```')
    _replay_tool(Log(messages=[example, Message("user", "hi"), real]), "todo")
    assert [t["text"] for t in _get_todos().values()] == ["Real task"]
