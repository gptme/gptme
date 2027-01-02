"""Compaction on small windows, and what /compact sends and puts back (#8301-#8304)."""

import dataclasses
import os
from types import SimpleNamespace

import pytest

from gptme import llm
from gptme.llm.models import (
    _default_model_var,
    get_default_model,
    get_model,
    set_default_model,
)
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.autocompact import handlers, hook, resume
from gptme.util.context_budget import get_context_budget, get_request_input_limit

SUMMARY = "## Objective\nx\n\n## Open Items\n1. y\n"


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.delenv("GPTME_CONTEXT_BUDGET", raising=False)
    token = _default_model_var.set(get_default_model())
    yield
    _default_model_var.reset(token)


def _small_model(context: int):
    return dataclasses.replace(get_model("openai/gpt-4"), context=context)


@pytest.mark.parametrize("window", [8192, 16384, 32768])
def test_budget_reserves_no_more_than_the_request_limit(window):
    budget = get_context_budget(window, model_id="openai/gpt-4")
    assert budget == get_request_input_limit(_small_model(window))


def _chat(tmp_path, monkeypatch, turns: int) -> tuple[list[str | None], LogManager]:
    """Short turns on 10k tokens of instructions, through the real hook.

    That is the size of gptme's default ones. The size is fixed because theirs
    depends on which optional tools the machine has.
    """
    init_tools(["shell", "save"])
    logdir = tmp_path / "log"
    logdir.mkdir()
    manager = LogManager.load(logdir, create=True, lock=False)
    manager.append(Message("system", "You are gptme." + " word" * 10_000))
    monkeypatch.setattr(llm, "reply", lambda *a, **kw: Message("assistant", SUMMARY))
    views = []
    for turn in range(turns):
        manager.append(Message("user", f"and {turn}+1?"))
        manager.append(Message("assistant", str(turn + 1)))
        for _ in range(3):  # the hook, then the model's checkpoint answer
            for out in hook.autocompact_hook(manager):
                if isinstance(out, Message):
                    manager.append(out)
            last = manager.log.messages[-1]
            if "compaction_checkpoint_view" not in (last.metadata or {}):
                break
            manager.append(Message("assistant", SUMMARY))
        views.append(manager.current_view)
    return views, manager


@pytest.mark.parametrize(("window", "declared"), [(8192, 4096), (16384, 8192)])
def test_budget_keeps_a_declared_output(window, declared):
    budget = get_context_budget(window, max_output=declared, model_id="openai/gpt-4")
    assert budget == window - declared - 1000


def test_short_chat_on_a_16k_window_is_not_summarized(tmp_path, monkeypatch):
    set_default_model(_small_model(16384))
    views, _ = _chat(tmp_path, monkeypatch, 4)
    assert views == [None] * 4


def test_summary_that_stays_over_budget_is_not_repeated(tmp_path, monkeypatch):
    set_default_model(_small_model(32768))
    monkeypatch.setenv("GPTME_CONTEXT_BUDGET", "5000")
    views, manager = _chat(tmp_path, monkeypatch, 4)
    assert views[0] is not None
    assert len(set(views)) == 1
    notices = [m for m in manager.log if "still over its context budget" in m.content]
    assert len(notices) == 1
    assert notices[0].ui_only


def _compact(tmp_path, monkeypatch, files=(), args="", size=1, rounds=4):
    """Run the real /compact with a stubbed model."""
    init_tools(["shell", "save"])
    set_default_model("mock/echo")
    workspace, logdir = tmp_path / "ws", tmp_path / "log"
    workspace.mkdir()
    logdir.mkdir()
    (workspace / "gptme.toml").write_text("[context]\nkeep_recent_tokens = 60\n")
    summary = SUMMARY
    if files:
        summary += "\n## Context Files\n"
    for name, content in files:
        (workspace / name).write_bytes(content)
        summary += f"- `{name}` - needed\n"
    os.symlink(workspace, logdir / "workspace")
    manager = LogManager.load(logdir, create=True, lock=False)
    manager.append(Message("system", "You are gptme."))
    for i in range(rounds):
        manager.append(Message("user", f"request {i} " + "lorem ipsum " * size))
        manager.append(Message("assistant", f"done {i}"))
    sent = []

    def reply(msgs, model=None, **kwargs):
        sent.append(msgs)
        return Message("assistant", summary)

    monkeypatch.setattr(llm, "reply", reply)
    manager.append(Message("user", "/compact " + args))
    ctx = SimpleNamespace(manager=manager, args=args.split())
    status = "\n".join(m.content for m in handlers.cmd_compact_handler(ctx))
    return manager.log.messages, sent, status


@pytest.mark.parametrize("before", [b"", b"// license\n"])
def test_overlong_line_is_cut_not_dropped(tmp_path, monkeypatch, before):
    content = before + b'{"first_key": ' + b'"abc def",' * 5000 + b'"z": 1}'
    log, _, _ = _compact(tmp_path, monkeypatch, [("data.json", content)])
    text = next(m.content for m in log if m.content.startswith("Context file `data"))
    assert "first_key" in text
    assert "truncated" in text
    assert 1500 < resume.len_tokens(text, "gpt-4") < 2100


def test_binary_file_is_left_out(tmp_path, monkeypatch):
    picture = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(range(256)) * 100
    files = [("plot.png", picture), ("notes.txt", "blåbär\n".encode())]
    log, _, status = _compact(tmp_path, monkeypatch, files)
    assert not any("\ufffd" in m.content for m in log)
    assert any("blåbär" in m.content for m in log)
    assert "Context files loaded: 1" in status


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
def test_utf16_and_utf32_files_are_read_as_text(tmp_path, monkeypatch, codec):
    files = [("export.csv", "\ufeffname;blåbär\n".encode(codec))]
    log, _, status = _compact(tmp_path, monkeypatch, files)
    assert any("name;blåbär" in m.content for m in log)
    assert not any("\0" in m.content for m in log)
    assert "Context files loaded: 1" in status


def test_only_binary_files_are_not_called_missing(tmp_path, monkeypatch):
    _, _, status = _compact(tmp_path, monkeypatch, [("a.bin", b"\x00\x01" * 50)])
    assert "Suggested files not loaded (missing, binary or not allowed): 1" in status


def test_instructions_reach_every_summary_request(tmp_path, monkeypatch):
    set_default_model("mock/echo")
    default = get_default_model()
    assert default is not None
    small = dataclasses.replace(default, context=20000)
    monkeypatch.setattr(resume, "get_default_model", lambda: small)
    _, sent, _ = _compact(
        tmp_path,
        monkeypatch,
        args="summarize KEEP-ERROR-CODES",
        size=400,
        rounds=30,
    )
    assert len(sent) > 1
    for request in sent:
        assert any("KEEP-ERROR-CODES" in m.content for m in request)
