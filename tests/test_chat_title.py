"""Title origin, pinning and conditional renames (#7858)."""

import json
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_chats import chats_rename
from gptme.config import ChatConfig
from gptme.config.chat import chat_config_lock
from gptme.config.title import ChatTitle, TitleConflictError
from gptme.logmanager.conversations import (
    get_conversation_title,
    rename_conversation,
    update_conversation_title,
)
from gptme.message import Message
from gptme.util import auto_naming

MESSAGES = [Message("user", "fix the titles"), Message("assistant", "Done.")]


@pytest.fixture
def logs(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    return tmp_path


def _chat(logs: Path, conv_id: str = "chat-one", config: str | None = None) -> Path:
    logdir = logs / conv_id
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text(
        json.dumps(
            {"role": "user", "content": "hi", "timestamp": "2026-01-01T00:00:00+00:00"}
        )
        + "\n"
    )
    if config is not None:
        (logdir / "config.toml").write_text(config)
    return logdir


def _title(logdir: Path) -> ChatTitle:
    return ChatConfig.from_logdir(logdir, create_workspace=False).title


def _auto_name(logdir: Path, monkeypatch, meanwhile=lambda: None) -> str | None:
    """Run the auto-namer; *meanwhile* happens while the model is working."""

    def generate(messages, model):
        meanwhile()
        return "Generated"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    return auto_naming.try_auto_name(
        ChatConfig.from_logdir(logdir), MESSAGES, "test/model"
    )


def test_unnamed_and_legacy_names(logs):
    unnamed = _title(_chat(logs))
    assert (unnamed.name, unnamed.pinned) == (None, False)
    legacy = _title(_chat(logs, "legacy", '[chat]\nname = "Old"\n'))
    assert (legacy.name, legacy.origin, legacy.pinned) == ("Old", "unknown", True)


def test_rename_pins_also_with_the_same_words(logs, monkeypatch):
    logdir = _chat(logs)
    assert _auto_name(logdir, monkeypatch) == "Generated"
    auto = _title(logdir)
    assert (auto.origin, auto.pinned) == ("auto", False)

    assert rename_conversation(logdir.name, "Generated")
    same = _title(logdir)
    assert (same.name, same.origin, same.pinned) == ("Generated", "manual", True)
    assert same.revision != auto.revision


def test_pinning_keeps_the_origin_and_can_be_undone(logs, monkeypatch):
    logdir = _chat(logs)
    _auto_name(logdir, monkeypatch)
    pinned = update_conversation_title(logdir.name, pinned=True)
    assert pinned is not None
    assert (pinned.name, pinned.origin, pinned.pinned) == ("Generated", "auto", True)
    assert _title(logdir) == pinned
    update_conversation_title(logdir.name, pinned=False)
    assert (_title(logdir).origin, _title(logdir).pinned) == ("auto", False)


def test_settings_save_is_not_a_rename(logs):
    logdir = _chat(logs)
    rename_conversation(logdir.name, "Mine")
    before = _title(logdir)
    config = ChatConfig.from_logdir(logdir)
    config.model = "openai/gpt-4o"
    config.save()
    assert _title(logdir) == before


def test_settings_save_from_an_older_copy_keeps_a_newer_rename(logs):
    logdir = _chat(logs, config='[chat]\nname = "Old"\n')
    stale = ChatConfig.from_logdir(logdir)
    rename_conversation(logdir.name, "Newer")
    stale.model = "openai/gpt-4o"
    stale.save()
    saved = ChatConfig.from_logdir(logdir)
    assert (saved.name, saved.model) == ("Newer", "openai/gpt-4o")
    assert saved.title.origin == "manual"
    assert stale.name == "Newer"


def test_rename_keeps_a_concurrent_settings_change(logs):
    logdir = _chat(logs, config='[chat]\nmodel = "a/b"\n\n[env]\nX = "1"\n')
    rename_conversation(logdir.name, "Mine")
    saved = ChatConfig.from_logdir(logdir)
    assert (saved.model, saved.env) == ("a/b", {"X": "1"})


def test_plain_name_assignment_is_of_unknown_origin(logs, monkeypatch):
    logdir = _chat(logs)
    _auto_name(logdir, monkeypatch)
    before = _title(logdir)
    for name in ("Other", "Generated"):
        config = ChatConfig.from_logdir(logdir)
        config.name = name
        config.save()
    after = _title(logdir)
    assert (after.name, after.origin, after.pinned) == ("Generated", "unknown", True)
    assert after.revision != before.revision


def test_name_written_by_an_older_release_is_protected(logs, monkeypatch):
    """It changes [chat] name and keeps the [title] table it doesn't know."""
    logdir = _chat(logs)
    _auto_name(logdir, monkeypatch)
    before = _title(logdir)
    path = logdir / "config.toml"
    text = path.read_text()
    path.write_text(text.replace('"Generated"', '"By hand"', 1))
    after = _title(logdir)
    assert (after.name, after.origin, after.pinned) == ("By hand", "unknown", True)
    with pytest.raises(TitleConflictError):
        after.require(before.revision)


@pytest.mark.parametrize("change", ["rename", "pin", "undo"])
def test_stale_generation_is_ignored(logs, monkeypatch, change):
    logdir = _chat(logs)

    def meanwhile():
        if change == "pin":
            update_conversation_title(logdir.name, pinned=True)
            return
        rename_conversation(logdir.name, "Mine")
        if change == "undo":  # away and back to unnamed
            config = ChatConfig.from_logdir(logdir)
            config.set_title(None, origin="manual", pinned=False)
            config.save()

    assert _auto_name(logdir, monkeypatch, meanwhile) is None
    assert _title(logdir).name == ("Mine" if change == "rename" else None)


def test_generation_survives_a_settings_change(logs, monkeypatch):
    logdir = _chat(logs)

    def meanwhile():
        config = ChatConfig.from_logdir(logdir)
        config.model = "a/b"
        config.save()

    assert _auto_name(logdir, monkeypatch, meanwhile) == "Generated"
    saved = ChatConfig.from_logdir(logdir)
    assert (saved.name, saved.model) == ("Generated", "a/b")


def test_fork_while_generating_is_not_named(logs, monkeypatch):
    from gptme.logmanager import LogManager

    logdir = _chat(logs, config="[chat]\n")
    manager = LogManager.load(logdir, lock=False)
    assert _auto_name(logdir, monkeypatch, lambda: manager.fork("forked"))
    assert _title(logdir).name == "Generated"
    assert _title(logs / "forked").name is None


def test_conditional_rename_after_change_and_back(logs):
    logdir = _chat(logs)
    rename_conversation(logdir.name, "A")
    seen = _title(logdir).revision
    rename_conversation(logdir.name, "B")
    rename_conversation(logdir.name, "A")
    before = (logdir / "config.toml").read_bytes()
    with pytest.raises(TitleConflictError):
        rename_conversation(logdir.name, "Sidebar", if_revision=seen)
    assert (logdir / "config.toml").read_bytes() == before


def test_copy_with_another_logdir_keeps_its_name(logs):
    source = _chat(logs, config='[chat]\nname = "Source"\n')
    copy = logs / "copy"
    copy.mkdir()
    replace(
        ChatConfig.from_logdir(source), _logdir=copy, workspace=copy / "workspace"
    ).save()
    assert _title(copy).name == "Source"


def test_lock_is_reentrant_only_for_its_thread(logs):
    logdir = _chat(logs)
    entered = threading.Event()

    def other():
        with chat_config_lock(logdir):
            entered.set()

    thread = threading.Thread(target=other)
    with chat_config_lock(logdir):
        with chat_config_lock(logdir):
            pass
        thread.start()
        assert not entered.wait(0.2)  # still held after the inner exit
    assert entered.wait(5)
    thread.join()


def test_cli_reads_and_renames_conditionally(logs):
    one, two = _chat(logs), _chat(logs, "chat-two")
    for logdir in (one, two):
        rename_conversation(logdir.name, "Same title")
    other = (two / "config.toml").read_bytes()
    run = CliRunner().invoke

    seen = json.loads(run(chats_rename, [one.name, "--json"]).output)
    assert (seen["id"], seen["name"], seen["origin"]) == (
        one.name,
        "Same title",
        "manual",
    )
    result = run(chats_rename, [one.name, "New", "--if-revision", seen["revision"]])
    assert result.exit_code == 0, result.output
    result = run(chats_rename, [one.name, "Late", "--if-revision", seen["revision"]])
    assert result.exit_code == 3
    title = get_conversation_title(one.name)
    assert title is not None
    assert title.name == "New"
    assert (two / "config.toml").read_bytes() == other

    assert run(chats_rename, [one.name, "--unpin"]).exit_code == 0
    assert _title(one).pinned is False
    assert run(chats_rename, [one.name]).exit_code == 2
    assert run(chats_rename, ["Same title", "x"]).exit_code == 1  # IDs only


def test_slash_rename_records_who_chose_the_name(logs, monkeypatch):
    from gptme.commands.session import _rename
    from gptme.logmanager import LogManager

    logdir = _chat(logs, config="[chat]\n")
    manager = LogManager.load(logdir, lock=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr(auto_naming, "generate_llm_name", lambda msgs: "generated")
    _rename(manager, "auto")
    assert (_title(logdir).origin, _title(logdir).pinned) == ("auto", True)
    _rename(manager, "mine")
    assert (_title(logdir).origin, _title(logdir).pinned) == ("manual", True)

    def slow(msgs):
        rename_conversation(logdir.name, "from the sidebar")
        return "generated"

    monkeypatch.setattr(auto_naming, "generate_llm_name", slow)
    _rename(manager, "auto")
    assert _title(logdir).name == "from the sidebar"


def test_pinned_without_a_name_is_not_named(logs, monkeypatch):
    logdir = _chat(logs)
    update_conversation_title(logdir.name, pinned=True)
    assert _auto_name(logdir, monkeypatch) is None
    assert (_title(logdir).name, _title(logdir).pinned) == (None, True)
    update_conversation_title(logdir.name, pinned=False)
    assert _auto_name(logdir, monkeypatch) == "Generated"


def test_settings_save_keeps_the_title_when_tomlkit_cannot_parse(logs, monkeypatch):
    import tomlkit

    from gptme.config import chat as chat_module

    logdir = _chat(logs)
    rename_conversation(logdir.name, "Mine")
    before = _title(logdir)
    config = ChatConfig.from_logdir(logdir)
    config.model = "a/b"

    def refuse(text):
        raise chat_module.TOMLKitError("unparseable for tomlkit")

    with monkeypatch.context() as m:
        m.setattr(tomlkit, "loads", refuse)
        config.save()
    saved = ChatConfig.from_logdir(logdir)
    assert (saved.name, saved.model) == ("Mine", "a/b")
    if chat_module.tomllib is not None:  # else nothing could read the table
        assert saved.title == before


def test_cli_reads_a_title_that_tomlkit_cannot_parse(logs, monkeypatch):
    import tomlkit

    from gptme.config import chat as chat_module

    if chat_module.tomllib is None:
        pytest.skip("no other parser on this Python")
    logdir = _chat(logs)
    rename_conversation(logdir.name, "Mine")
    before = _title(logdir)

    def refuse(text):
        raise chat_module.TOMLKitError("unparseable for tomlkit")

    with monkeypatch.context() as m:
        m.setattr(tomlkit, "loads", refuse)
        result = CliRunner().invoke(chats_rename, [logdir.name, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["revision"] == before.revision

    (logdir / "config.toml").write_text("[chat\n")
    result = CliRunner().invoke(chats_rename, [logdir.name, "--json"])
    assert result.exit_code == 1
    assert "not valid TOML" in result.output


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("named", [False, True])
def test_cli_repeated_pin_choice_keeps_revision(logs, pinned, named):
    logdir = _chat(logs, config="[chat]\n")
    if named:
        rename_conversation(logdir.name, "Mine")
    update_conversation_title(logdir.name, pinned=pinned)
    before = _title(logdir)
    config_bytes = (logdir / "config.toml").read_bytes()
    run = CliRunner().invoke
    result = run(
        chats_rename,
        [logdir.name, "--pin" if pinned else "--unpin", "--json"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["revision"] == before.revision
    assert (logdir / "config.toml").read_bytes() == config_bytes
    renamed = run(
        chats_rename,
        [logdir.name, "From the sidebar", "--if-revision", before.revision],
    )
    assert renamed.exit_code == 0, renamed.output


def test_generation_survives_redundant_cli_unpin(logs, monkeypatch):
    logdir = _chat(logs)

    def meanwhile():
        result = CliRunner().invoke(chats_rename, [logdir.name, "--unpin"])
        assert result.exit_code == 0, result.output

    assert _auto_name(logdir, monkeypatch, meanwhile) == "Generated"


@pytest.mark.parametrize("name", ["B", None])
def test_direct_name_assignment_keeps_a_newer_rename(logs, name):
    logdir = _chat(logs)
    rename_conversation(logdir.name, "A")
    config = ChatConfig.from_logdir(logdir)
    config.name = name
    config.model = "test/settings"
    rename_conversation(logdir.name, "C")
    before = _title(logdir)
    config.save()
    saved = ChatConfig.from_logdir(logdir)
    assert saved.title == before
    assert config.name == "C"
    assert saved.model == "test/settings"


@pytest.mark.parametrize("pin_during_generation", [False, True])
def test_auto_naming_without_a_snapshot_keeps_a_pin(
    logs, monkeypatch, pin_during_generation
):
    logdir = _chat(logs)
    if not pin_during_generation:
        update_conversation_title(logdir.name, pinned=True)

    def generate(messages, model):
        if pin_during_generation:
            update_conversation_title(logdir.name, pinned=True)
        return "Generated"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    config = ChatConfig(_logdir=logdir)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert (_title(logdir).name, _title(logdir).pinned) == (None, True)


def test_auto_naming_without_a_snapshot_keeps_a_newer_choice(logs, monkeypatch):
    """A config built from just the logdir has no title to compare with: the one
    on disk before generating is the baseline, also when the chat is unnamed
    again by the time the name is saved."""
    logdir = _chat(logs)

    def generate(messages, model):
        rename_conversation(logdir.name, "Mine")
        config = ChatConfig.from_logdir(logdir)
        config.set_title(None, origin="manual", pinned=False)  # away and back
        config.save()
        return "Generated"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    config = ChatConfig(_logdir=logdir)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert _title(logdir).name is None


@pytest.mark.parametrize("named", [False, True])
def test_copy_with_another_logdir_keeps_the_pin_and_origin(logs, named):
    source = _chat(logs)
    if named:
        rename_conversation(source.name, "Source")
        config = ChatConfig.from_logdir(source)
        config.set_title("Source", origin="auto", pinned=False)
        config.save()
    else:
        update_conversation_title(source.name, pinned=True)
    before = _title(source)
    copy = logs / "copy"
    copy.mkdir()
    replace(
        ChatConfig.from_logdir(source), _logdir=copy, workspace=copy / "workspace"
    ).save()
    after = _title(copy)
    assert (after.name, after.origin, after.pinned) == (
        before.name,
        before.origin,
        before.pinned,
    )


@pytest.mark.parametrize("change", ["pin-unpin", "rename-clear", "rename", "pin"])
def test_auto_naming_reuses_config_after_discarding_a_stale_result(
    logs, monkeypatch, change
):
    logdir = _chat(logs)
    config = ChatConfig.from_logdir(logdir)
    calls = []
    run = CliRunner().invoke

    def generate(messages, model):
        calls.append(model)
        if len(calls) == 1:
            if change in ("pin-unpin", "pin"):
                args = [[logdir.name, "--pin"]]
                if change == "pin-unpin":
                    args.append([logdir.name, "--unpin"])
                for argv in args:
                    result = run(chats_rename, argv)
                    assert result.exit_code == 0, result.output
            else:
                result = run(chats_rename, [logdir.name, "Mine"])
                assert result.exit_code == 0, result.output
                if change == "rename-clear":
                    current = ChatConfig.from_logdir(logdir)
                    current.set_title(None, origin="manual", pinned=False)
                    current.save()
        return "Generated"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    saved = _title(logdir)
    # The discarded result must not poison later attempts with the same config.
    if change in ("pin-unpin", "rename-clear"):
        assert auto_naming.try_auto_name(config, MESSAGES, "test/model") == "Generated"
        assert len(calls) == 2
        assert _title(logdir).origin == "auto"
    else:
        assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
        assert len(calls) == 1
        assert _title(logdir) == saved
    assert config.name == _title(logdir).name
    assert config.title == _title(logdir)


def test_auto_naming_reuses_config_after_a_later_clear(logs, monkeypatch):
    logdir = _chat(logs)
    config = ChatConfig.from_logdir(logdir)
    calls = []

    def generate(messages, model):
        calls.append(model)
        if len(calls) == 1:
            result = CliRunner().invoke(chats_rename, [logdir.name, "Mine"])
            assert result.exit_code == 0, result.output
        return "Generated"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert config.name == "Mine"
    # The saved name still blocks generation until another caller clears it.
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert len(calls) == 1
    current = ChatConfig.from_logdir(logdir)
    current.set_title(None, origin="manual", pinned=False)
    current.save()
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") == "Generated"
    assert len(calls) == 2
    assert config.name == "Generated"
    assert config.title == _title(logdir)
    assert config.title.origin == "auto"


@pytest.mark.parametrize("requests", [1, 5])
def test_auto_naming_refreshes_unnamed_snapshot_before_generation(
    logs, monkeypatch, requests
):
    logdir = _chat(logs)
    config = ChatConfig.from_logdir(logdir)
    result = CliRunner().invoke(chats_rename, [logdir.name, "Mine"])
    assert result.exit_code == 0, result.output
    current = ChatConfig.from_logdir(logdir)
    current.set_title(None, origin="manual", pinned=False)
    current.save()
    messages = [
        message
        for _ in range(requests)
        for message in (
            Message("user", "Please fix the conversation naming behavior"),
            Message("assistant", "Working on the requested change."),
        )
    ]
    assert auto_naming.in_naming_window(messages)
    monkeypatch.setattr(
        auto_naming, "auto_generate_display_name", lambda *_: "Generated"
    )
    assert auto_naming.try_auto_name(config, messages, "test/model") == "Generated"
    assert config.title == _title(logdir)
    assert config.name == "Generated"
    if requests == 5:
        assert not auto_naming.in_naming_window(
            [*messages, Message("assistant", "The next step.")]
        )


@pytest.mark.parametrize("choice", ["pin", "clear", "assigned-clear"])
def test_auto_naming_keeps_unsaved_unnamed_choice(logs, monkeypatch, choice):
    logdir = _chat(logs)
    if choice != "pin":
        assert rename_conversation(logdir.name, "Mine")
    config = ChatConfig.from_logdir(logdir)
    if choice == "assigned-clear":
        config.name = None
    else:
        config.set_title(None, origin="manual", pinned=choice == "pin")
    saved_title = _title(logdir)
    snapshot = config.title
    pending = config._title_change

    def generate(*_):
        pytest.fail("An unsaved title choice must not trigger generation")

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert config.name is None
    assert config.title == snapshot
    assert config._title_change == pending
    assert _title(logdir) == saved_title


def test_auto_naming_names_a_chat_saved_with_an_empty_name(logs, monkeypatch):
    logdir = _chat(logs)
    (logdir / "config.toml").write_text('[chat]\nname = ""\n')
    config = ChatConfig.from_logdir(logdir)
    monkeypatch.setattr(
        auto_naming, "auto_generate_display_name", lambda *_: "Generated"
    )
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") == "Generated"
    assert config.name == "Generated"
    assert _title(logdir).name == "Generated"


@pytest.mark.parametrize("outside_rename", [False, True])
@pytest.mark.parametrize("choice", ["rename", "pin", "assigned"])
def test_auto_naming_keeps_a_choice_made_on_its_config_meanwhile(
    logs, monkeypatch, choice, outside_rename
):
    logdir = _chat(logs)
    config = ChatConfig.from_logdir(logdir)

    def generate(*_):
        if outside_rename:
            assert rename_conversation(logdir.name, "Outside")
        if choice == "assigned":
            config.name = "Mine"
        else:
            name = "Mine" if choice == "rename" else None
            config.set_title(name, origin="manual", pinned=True)
        return "Generated"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert config.name == (None if choice == "pin" else "Mine")
    assert config._title_change == (None if choice == "assigned" else ("manual", True))
    assert _title(logdir).name == ("Outside" if outside_rename else None)


def test_auto_naming_keeps_a_choice_made_while_waiting_to_save(logs, monkeypatch):
    logdir = _chat(logs)
    config = ChatConfig.from_logdir(logdir)

    @contextmanager
    def busy_lock():
        config.set_title("Mine", origin="manual", pinned=True)
        yield

    monkeypatch.setattr(
        auto_naming, "auto_generate_display_name", lambda *_: "Generated"
    )
    named = auto_naming.try_auto_name(
        config, MESSAGES, "test/model", save_lock=busy_lock()
    )
    assert named is None
    assert config.name == "Mine"
    assert _title(logdir).name is None


@pytest.mark.parametrize("origin", ["auto", "manual", "unknown"])
def test_auto_naming_observes_clear_of_a_loaded_name(logs, monkeypatch, origin):
    logdir = _chat(logs)
    config = ChatConfig.from_logdir(logdir)
    config.set_title("Saved", origin=origin, pinned=origin != "auto")
    config.save()
    config = ChatConfig.from_logdir(logdir)
    current = ChatConfig.from_logdir(logdir)
    current.set_title(None, origin="manual", pinned=False)
    current.save()
    monkeypatch.setattr(
        auto_naming, "auto_generate_display_name", lambda *_: "Generated"
    )
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") == "Generated"
    assert config.name == "Generated"
    assert config.title == _title(logdir)


@pytest.mark.parametrize("choice", ["constructed", "assigned", "set-title"])
def test_auto_naming_keeps_unsaved_name_after_external_clear(logs, monkeypatch, choice):
    logdir = _chat(logs)
    assert rename_conversation(logdir.name, "Mine")
    config = ChatConfig.from_logdir(logdir)
    if choice == "constructed":
        config = ChatConfig(_logdir=logdir, name="Unsaved")
    elif choice == "assigned":
        config.name = "Unsaved"
    else:
        # Even choosing the same words again is an intentional unsaved choice.
        config.set_title("Mine", origin="manual", pinned=True)
    name = config.name
    current = ChatConfig.from_logdir(logdir)
    current.set_title(None, origin="manual", pinned=False)
    current.save()

    def generate(*_):
        pytest.fail("An unsaved name must not trigger generation")

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert config.name == name
    assert _title(logdir).name is None


def test_auto_naming_reuses_config_after_a_later_unpin(logs, monkeypatch):
    logdir = _chat(logs)
    config = ChatConfig.from_logdir(logdir)
    calls = []

    def generate(messages, model):
        calls.append(model)
        if len(calls) == 1:
            result = CliRunner().invoke(chats_rename, [logdir.name, "--pin"])
            assert result.exit_code == 0, result.output
        return "Generated"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", generate)
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert config.title.pinned
    # A still-pinned title must not spend another model call.
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") is None
    assert len(calls) == 1
    result = CliRunner().invoke(chats_rename, [logdir.name, "--unpin"])
    assert result.exit_code == 0, result.output
    assert auto_naming.try_auto_name(config, MESSAGES, "test/model") == "Generated"
    assert len(calls) == 2
    assert config.title == _title(logdir)
    assert not config.title.pinned
