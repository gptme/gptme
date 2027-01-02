"""What a slash command prints must reach the web client, and never the model."""

from __future__ import annotations

import sys
import threading
import uuid

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.commands.base import command, unregister_command
from gptme.logmanager import LogManager, prepare_messages
from gptme.server.command_output import capture_printed, printed_note


@pytest.fixture
def conversation(client) -> str:
    url = f"/api/v2/conversations/output-{uuid.uuid4().hex[:8]}"
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    assert client.put(url, json={"messages": messages}).status_code == 200
    return url


def _send(client, url: str, line: str) -> list[dict]:
    response = client.post(url, json={"role": "user", "content": line})
    assert response.status_code == 200
    assert response.get_json()["awaiting_reply"] is False
    return client.get(url).get_json()["log"]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("/tools", "shell"),
        ("/tokens", "oken"),
        ("/context", "oken"),
        ("/rename my-name", "my-name"),
        ("/nosuch", "Unknown command"),
    ],
)
def test_the_page_gets_what_a_command_prints(client, conversation, line, expected):
    *_, before, note = _send(client, conversation, line)
    assert before["content"] == "hi"
    name = line.split()[0]
    assert note["content"].startswith(f"Output of `{name}`:")
    assert expected in note["content"].split("\n", 1)[1]
    assert "\x1b" not in note["content"]


@pytest.mark.parametrize("line", ["/tools", "/tokens", "/nosuch", "/rename new-name"])
def test_printed_output_is_counted_in_the_post_response(client, conversation, line):
    response = client.post(conversation, json={"role": "user", "content": line})
    assert response.status_code == 200
    assert response.get_json()["responses"] == 1
    assert response.get_json()["awaiting_reply"] is False


def test_the_model_does_not_get_it(client, conversation):
    _send(client, conversation, "/tools")
    log = LogManager.load(conversation.rsplit("/", 1)[1], lock=False).log
    assert "Output of `/tools`" in log.messages[-1].content
    sent = prepare_messages(log.messages)
    assert not any("Output of `/tools`" in m.content for m in sent)


def test_undo_takes_back_a_turn_not_the_output(client, conversation):
    _send(client, conversation, "/tools")
    client.post(conversation, json={"role": "user", "content": "/undo"})
    log = client.get(conversation).get_json()["log"]
    contents = [m["content"] for m in log]
    assert "hi" not in contents
    assert not any(c.startswith("Output of `/tools`") for c in contents)


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 20])
@pytest.mark.parametrize("trailing_note", [False, True])
def test_undo_counts_real_messages_past_interior_output(
    client, conversation, count, trailing_note
):
    before = client.get(conversation).get_json()["log"]
    prompt = [m for m in before if m["role"] == "system"]
    _send(client, conversation, "/tokens")
    _send(client, conversation, "/tools")
    for role, content in [("user", "second question"), ("assistant", "second answer")]:
        response = client.post(conversation, json={"role": role, "content": content})
        assert response.status_code == 200
    if trailing_note:
        _send(client, conversation, "/tools")
    response = client.post(
        conversation, json={"role": "user", "content": f"/undo {count}"}
    )
    assert response.status_code == 200
    log = client.get(conversation).get_json()["log"]
    assert log[: len(prompt)] == prompt
    remaining = [m["content"] for m in log if m["role"] in {"user", "assistant"}]
    assert (
        remaining
        == ["hello", "hi", "second question", "second answer"][: max(0, 4 - count)]
    )


def test_a_fork_does_not_get_the_note(client, conversation):
    name = f"fork-{uuid.uuid4().hex[:8]}"
    *_, note = _send(client, conversation, f"/fork {name}")
    assert name in note["content"]
    fork = client.get(f"/api/v2/conversations/{name}").get_json()["log"]
    assert fork[-1]["content"] == "hi"


def test_a_command_that_answers_with_messages_adds_no_note(client, conversation):
    from gptme.message import Message

    @command("testboth")
    def cmd_both(ctx):
        print("working")
        yield Message("system", "the answer")

    try:
        client.post(conversation, json={"role": "user", "content": "/testboth"})
    finally:
        unregister_command("testboth")
    log = client.get(conversation).get_json()["log"]
    assert [m["content"] for m in log[-2:]] == ["hi", "the answer"]


def test_two_threads_do_not_mix_their_output(capsys):
    stdout = sys.stdout
    both_capture = threading.Barrier(3)
    printed: dict[str, str] = {}

    def run(name: str) -> None:
        with capture_printed() as buffer:
            both_capture.wait(10)
            for _ in range(200):
                print(name)
            both_capture.wait(10)
        printed[name] = buffer.getvalue()

    threads = [threading.Thread(target=run, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    both_capture.wait(10)
    print("other")  # a thread that captures nothing
    both_capture.wait(10)
    for thread in threads:
        thread.join(10)
    assert printed == {"a": "a\n" * 200, "b": "b\n" * 200}
    assert capsys.readouterr().out == "other\n"
    assert sys.stdout is stdout


def test_without_a_stdout_other_threads_still_print_nothing(monkeypatch):
    """A desktop app has no console: `sys.stdout` is None and print() does nothing."""
    monkeypatch.setattr(sys, "stdout", None)
    errors: list[Exception] = []

    def other() -> None:
        try:
            print("other", flush=True)
        except Exception as e:
            errors.append(e)

    with capture_printed() as buffer:
        print("mine")
        thread = threading.Thread(target=other)
        thread.start()
        thread.join(10)
    assert errors == []
    assert buffer.getvalue() == "mine\n"
    assert sys.stdout is None


def test_a_note_has_no_colour_codes_and_a_limit():
    note = printed_note("x", "\x1b[1mbold\x1b[0m   \n" + "y" * 30_000)
    assert note is not None
    assert "\x1b" not in note.content
    assert "bold\n" in note.content
    assert "more characters]" in note.content
    assert len(note.content) < 21_000
    assert printed_note("x", " \n\n") is None
