"""Cleanup must not discard owned histories or pending user work."""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_chats import chats_clean
from gptme.logmanager import LogManager, fork
from gptme.prompt_queue import get_prompt_queue_path, queue_prompt
from gptme.tools.chats import find_empty_conversations


@pytest.fixture
def histories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: tmp_path)
    monkeypatch.setattr("gptme.cli.cmd_chats._ensure_tools", lambda: None)
    return tmp_path


def make_history(root: Path, name: str = "abandoned") -> Path:
    directory = root / name
    directory.mkdir()
    # Persist config so metadata discovery does not initialise a legacy workspace.
    (directory / "config.toml").write_text('[chat]\nname = "fixture"\n')
    (directory / "conversation.jsonl").write_text(
        json.dumps({"role": "system", "content": "Synthetic cleanup fixture"}) + "\n"
    )
    return directory


def clean(*args: str) -> dict:
    result = CliRunner().invoke(chats_clean, ["--include-test", "--json", *args])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return json.loads(result.output)


@pytest.mark.parametrize("steer", [False, True])
def test_pending_queue_is_preserved(histories: Path, steer: bool) -> None:
    directory = make_history(histories)
    queue_prompt(directory, "Unsent user work", steer=steer)
    before = get_prompt_queue_path(directory).read_bytes()
    result = clean("--delete")
    assert result["deleted"] == 0
    assert get_prompt_queue_path(directory).read_bytes() == before


@pytest.mark.parametrize("delete", [False, True])
def test_live_other_process_is_preserved(histories: Path, delete: bool) -> None:
    directory = make_history(histories)
    code = """
import sys
from pathlib import Path
from gptme.logmanager import LogManager
with LogManager.load(Path(sys.argv[1]), lock=True):
    print('locked', flush=True)
    sys.stdin.readline()
"""
    env = os.environ.copy()
    env.pop("PYTEST_CURRENT_TEST", None)
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(directory)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        before = (directory / "conversation.jsonl").read_bytes()
        result = clean(*(["--delete"] if delete else []))
        assert result["found"] == 0 and result["deleted"] == 0
        assert (directory / "conversation.jsonl").read_bytes() == before
        assert child.poll() is None
    finally:
        child.communicate("\n", timeout=15)
    assert child.returncode == 0


def test_same_process_owner_is_not_reused_for_cleanup(
    histories: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = make_history(histories)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with LogManager.load(directory, lock=True):
        assert clean("--delete")["deleted"] == 0
        assert directory.exists()


@pytest.mark.parametrize("lock_contents", [None, "999999999", "current-pid"])
def test_abandoned_and_stale_lock_controls(
    histories: Path, lock_contents: str | None
) -> None:
    directory = make_history(histories)
    if lock_contents is not None:
        contents = str(os.getpid()) if lock_contents == "current-pid" else lock_contents
        (directory / ".lock").write_text(contents)
    before = {
        p.relative_to(histories): p.read_bytes() if p.is_file() else None
        for p in histories.rglob("*")
    }
    dry = clean()
    assert dry["found"] == 1 and dry["deleted"] == 0
    assert {
        p.relative_to(histories): p.read_bytes() if p.is_file() else None
        for p in histories.rglob("*")
    } == before
    actual = clean("--delete")
    assert actual["deleted"] == 1
    assert actual["freed_bytes"] == dry["total_bytes"]
    assert not directory.exists()


@pytest.mark.parametrize("mutation", ["queue", "messages", "branch"])
def test_scan_to_delete_revalidates(histories: Path, mutation: str) -> None:
    directory = make_history(histories)

    def scan(**kwargs: object) -> list[dict]:
        results = find_empty_conversations(include_test=True)
        assert len(results) == 1
        if mutation == "queue":
            queue_prompt(directory, "Work queued after scan")
        elif mutation == "messages":
            with (directory / "conversation.jsonl").open("a") as file:
                file.write(json.dumps({"role": "user", "content": "New work"}) + "\n")
        else:
            (directory / "branches").mkdir()
            (directory / "branches" / "saved.jsonl").write_text(
                json.dumps({"role": "user", "content": "Saved work"}) + "\n"
            )
        return results

    with patch("gptme.cli.cmd_chats.find_empty_conversations", side_effect=scan):
        result = clean("--delete")
    assert result["deleted"] == 0
    assert directory.exists()


def test_saved_branch_protected_at_scan(histories: Path) -> None:
    directory = make_history(histories)
    (directory / "branches").mkdir()
    (directory / "branches" / "saved.jsonl").write_text(
        json.dumps({"role": "user", "content": "Saved work"}) + "\n"
    )
    assert clean("--delete")["deleted"] == 0
    assert directory.exists()


def test_queue_cannot_recreate_deleted_history(histories: Path) -> None:
    directory = make_history(histories)
    assert clean("--delete")["deleted"] == 1
    with pytest.raises(FileNotFoundError):
        queue_prompt(directory, "Must not acknowledge an orphaned prompt")
    assert not directory.exists()


@pytest.mark.parametrize("payload", ['{"content":', "[]\n", "{}\n"])
def test_damaged_history_is_not_empty(histories: Path, payload: str) -> None:
    directory = make_history(histories)
    (directory / "conversation.jsonl").write_text(payload)
    # Direct deletion admission must be conservative even if discovery tolerated
    # or skipped the damaged record.
    from gptme.logmanager.cleanup import delete_empty_conversation

    assert not delete_empty_conversation(directory.name)
    assert (directory / "conversation.jsonl").read_text() == payload


@pytest.mark.parametrize("role", [None, 42, [], {}])
@pytest.mark.parametrize(
    "history", ["conversation.jsonl", "lossless.jsonl", "views/compacted.jsonl"]
)
def test_invalid_message_role_is_preserved(
    histories: Path, role: object, history: str
) -> None:
    from gptme.logmanager.cleanup import delete_empty_conversation

    directory = make_history(histories)
    target = directory / history
    target.parent.mkdir(exist_ok=True)
    record: dict[str, object] = {"content": "Recoverable user work"}
    if role is not None:
        record["role"] = role
    payload = (json.dumps(record) + "\n").encode()
    target.write_bytes(payload)
    assert clean("--delete")["deleted"] == 0
    assert not delete_empty_conversation(directory.name)
    assert target.read_bytes() == payload


@pytest.mark.parametrize("history", ["lossless.jsonl", "views/compacted.jsonl"])
def test_deeply_nested_history_is_preserved_and_cleanup_continues(
    histories: Path, history: str
) -> None:
    from gptme.logmanager.cleanup import delete_empty_conversation

    directory = make_history(histories, "damaged")
    target = directory / history
    target.parent.mkdir(exist_ok=True)
    # Truncated JSON stays damaged even on decoders that support deeper nesting.
    payload = (
        '{"role":"system","content":"Recoverable work","extra":' + "[" * 10000 + "0\n"
    ).encode()
    target.write_bytes(payload)
    before = {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }
    abandoned = make_history(histories, "abandoned")

    assert not delete_empty_conversation(directory.name)
    assert clean()["found"] == 1
    result = clean("--delete")
    assert result["deleted"] == 1
    assert not abandoned.exists()
    assert {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    } == before


@pytest.mark.parametrize("extra", ["lossless.jsonl", "views/compacted.jsonl"])
def test_alternate_history_is_preserved(histories: Path, extra: str) -> None:
    directory = make_history(histories)
    target = directory / extra
    target.parent.mkdir(exist_ok=True)
    target.write_text(
        json.dumps({"role": "user", "content": "Saved work"})
        + "\n"
        + json.dumps({"role": "assistant", "content": "Reply"})
        + "\n"
    )
    assert clean("--delete")["deleted"] == 0
    assert target.exists()


def test_queue_publication_wins_cleanup_race(
    histories: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from contextlib import contextmanager

    import gptme.prompt_queue as queue_module

    directory = make_history(histories)
    entered = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []
    original = queue_module._prompt_queue_lock

    @contextmanager
    def paused_queue_lock(logdir: Path):
        with original(logdir):
            entered.set()
            assert release.wait(10)
            yield

    monkeypatch.setattr(queue_module, "_prompt_queue_lock", paused_queue_lock)

    def publish() -> None:
        try:
            queue_prompt(directory, "Publication in flight")
        except BaseException as exc:
            errors.append(exc)

    writer = threading.Thread(target=publish)
    writer.start()
    try:
        assert entered.wait(10)
        assert clean("--delete")["deleted"] == 0
    finally:
        release.set()
        writer.join(10)
    assert not writer.is_alive()
    assert not errors
    assert "Publication in flight" in get_prompt_queue_path(directory).read_text()
    assert clean("--delete")["deleted"] == 0


def test_cleanup_wins_queue_publication_race(
    histories: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import gptme.logmanager.cleanup as cleanup_module
    from gptme.logmanager.conversations import get_conversation_by_id

    directory = make_history(histories)
    conv = get_conversation_by_id(directory.name)
    assert conv is not None
    entered = threading.Event()
    attempted = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []
    deleted: list[bool] = []
    original = cleanup_module._eligible

    def paused_eligible(logdir: Path, max_messages: int) -> bool:
        eligible = original(logdir, max_messages)
        entered.set()
        assert release.wait(10)
        return eligible

    monkeypatch.setattr(cleanup_module, "_eligible", paused_eligible)

    def remove() -> None:
        deleted.append(
            cleanup_module.cleanup_conversation(conv, max_messages=1, delete=True)
        )

    def publish() -> None:
        attempted.set()
        try:
            queue_prompt(directory, "Arriving during deletion")
        except BaseException as exc:
            errors.append(exc)

    cleaner = threading.Thread(target=remove)
    writer = threading.Thread(target=publish)
    cleaner.start()
    try:
        assert entered.wait(10)
        writer.start()
        assert attempted.wait(10)
    finally:
        release.set()
        cleaner.join(10)
        if writer.ident is not None:
            writer.join(10)
    assert not cleaner.is_alive() and not writer.is_alive()
    assert deleted == [True]
    assert len(errors) == 1 and isinstance(errors[0], FileNotFoundError)
    assert not directory.exists()


@pytest.mark.parametrize("json_output", [False, True])
def test_one_failed_deletion_does_not_stop_the_rest(
    histories: Path, json_output: bool
) -> None:
    from gptme.logmanager.cleanup import remove_conversation_dir

    stuck = make_history(histories, "stuck")
    others = [make_history(histories, "a"), make_history(histories, "z")]

    def remove(logdir: Path) -> None:
        if logdir.name == "stuck":
            raise OSError(errno.EBUSY, "Device or resource busy")
        remove_conversation_dir(logdir)

    args = ["--include-test", "--delete", *(["--json"] if json_output else [])]
    with patch("gptme.logmanager.cleanup.remove_conversation_dir", side_effect=remove):
        result = CliRunner().invoke(chats_clean, args)
    assert result.exit_code == 0, result.output
    assert "could not delete stuck" in result.output
    assert stuck.exists()
    assert not any(other.exists() for other in others)


def test_listed_chat_with_dots_in_its_name_is_deleted(histories: Path) -> None:
    dotted = make_history(histories, "draft..notes")
    assert clean("--delete")["deleted"] == 1
    assert not dotted.exists()


def test_deletion_permission_failure_is_observable(histories: Path) -> None:
    directory = make_history(histories)
    with patch(
        "gptme.logmanager.conversations.shutil.rmtree",
        side_effect=PermissionError("Synthetic deletion failure"),
    ):
        result = CliRunner().invoke(chats_clean, ["--include-test", "--delete"])
    assert result.exit_code == 0, result.output
    assert "Synthetic deletion failure" in result.output
    assert "Deleted 0 conversation(s)" in result.output
    assert directory.exists()


def test_text_cleanup_counts_only_abandoned(histories: Path) -> None:
    abandoned = make_history(histories, "abandoned")
    pending = make_history(histories, "pending")
    queue_prompt(pending, "Unsent")
    result = CliRunner().invoke(chats_clean, ["--include-test", "--delete"])
    assert result.exit_code == 0, result.output
    assert "Found 1 conversation(s)" in result.output
    assert "Deleted 1 conversation(s)" in result.output
    assert not abandoned.exists() and pending.exists()


def test_startup_wins_cleanup_race(
    histories: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    directory = make_history(histories)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    entered = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []
    original = LogManager._acquire_lock

    def paused_acquire(manager: LogManager) -> None:
        entered.set()
        assert release.wait(10)
        original(manager)

    monkeypatch.setattr(LogManager, "_acquire_lock", paused_acquire)
    managers: list[LogManager] = []

    def start() -> None:
        try:
            managers.append(LogManager.load(directory))
        except BaseException as exc:
            errors.append(exc)

    starter = threading.Thread(target=start)
    starter.start()
    try:
        assert entered.wait(10)
        assert clean("--delete")["deleted"] == 0
    finally:
        release.set()
        starter.join(10)
    try:
        assert not starter.is_alive() and not errors
        assert len(managers) == 1
        assert clean("--delete")["deleted"] == 0
    finally:
        for manager in managers:
            manager._release_lock()
    assert clean("--delete")["deleted"] == 1


@pytest.mark.parametrize("release_first", [0, 1])
def test_reused_managers_protect_until_last_release(
    histories: Path, monkeypatch: pytest.MonkeyPatch, release_first: int
) -> None:
    directory = make_history(histories)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    managers = [LogManager.load(directory), LogManager.load(directory)]
    try:
        managers[release_first]._release_lock()
        assert clean("--delete")["deleted"] == 0
    finally:
        for manager in managers:
            manager._release_lock()
    assert clean("--delete")["deleted"] == 1


def test_load_cannot_resurrect_history_deleted_before_ownership(
    histories: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    import gptme.logmanager.locking as locking
    from gptme.logmanager.cleanup import delete_empty_conversation

    directory = make_history(histories)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    original = locking.conversation_lifecycle_lock
    deleted: list[bool] = []

    @contextmanager
    def delete_before_startup(logdir: Path, *, blocking: bool = True):
        if blocking and not deleted:
            deleted.append(delete_empty_conversation(directory.name))
        with original(logdir, blocking=blocking):
            yield

    monkeypatch.setattr(locking, "conversation_lifecycle_lock", delete_before_startup)
    with pytest.raises(FileNotFoundError), LogManager.load(directory, create=False):
        pass
    assert deleted == [True]
    assert not directory.exists()


def test_first_use_lifecycle_gate_cross_process(histories: Path) -> None:
    """Exercise native POSIX/Windows contention on a new, empty gate file."""
    from gptme.logmanager.locking import conversation_lifecycle_lock

    directory = make_history(histories)
    code = """
import sys
from pathlib import Path
from gptme.logmanager.locking import conversation_lifecycle_lock
with conversation_lifecycle_lock(Path(sys.argv[1])):
    print('locked', flush=True)
    sys.stdin.readline()
"""
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(directory)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        with (
            pytest.raises(OSError, match=".*"),
            conversation_lifecycle_lock(directory, blocking=False),
        ):
            pytest.fail("Acquired an owned lifecycle gate")
    finally:
        child.communicate("\n", timeout=15)
    assert child.returncode == 0
    with conversation_lifecycle_lock(directory):
        assert directory.exists()
    # Locks beyond EOF require no first-use write racing another owner's lock.
    assert all(
        p.stat().st_size == 0 for p in (histories / ".conversation-locks").iterdir()
    )


@pytest.mark.parametrize("name", ["example", "example.jsonl"])
@pytest.mark.parametrize("lock", [False, True])
def test_load_normalizes_history_file_once(
    histories: Path, monkeypatch: pytest.MonkeyPatch, name: str, lock: bool
) -> None:
    directory = make_history(histories, name)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with LogManager.load(directory / "conversation.jsonl", lock=lock) as manager:
        assert manager.logdir == directory
        assert manager.log.messages[0].content == "Synthetic cleanup fixture"
        if lock:
            assert clean("--delete")["deleted"] == 0
    assert clean("--delete")["deleted"] == 1


def test_read_and_search_jsonl_named_chat(
    histories: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from gptme.tools.chats import read_chat, search_chats

    directory = make_history(histories, "example.jsonl")
    with (directory / "conversation.jsonl").open("a") as file:
        file.write(json.dumps({"role": "user", "content": "searchable fixture"}) + "\n")
    read_chat(directory.name)
    assert "searchable fixture" in capsys.readouterr().out
    search_chats("searchable fixture")
    assert "searchable fixture" in capsys.readouterr().out


@pytest.fixture
def symlinked_history(histories: Path, tmp_path_factory: pytest.TempPathFactory):
    """A conversation directory that is a link into storage kept elsewhere."""
    target = make_history(tmp_path_factory.mktemp("elsewhere"), "abandoned")
    link = histories / "linked"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    return link, target


def test_clean_delete_removes_symlinked_history_link_only(
    symlinked_history: tuple[Path, Path],
) -> None:
    """``shutil.rmtree`` raised OSError on a symlinked conversation directory
    and aborted the whole ``chats clean --delete`` batch."""
    link, target = symlinked_history
    assert clean("--delete")["deleted"] == 1
    assert not link.is_symlink()
    assert (target / "conversation.jsonl").exists()


def test_delete_conversation_removes_symlinked_history_link_only(
    symlinked_history: tuple[Path, Path],
) -> None:
    from gptme.logmanager import delete_conversation

    link, target = symlinked_history
    assert delete_conversation(link.name)
    assert not link.is_symlink()
    assert (target / "conversation.jsonl").exists()


def test_clean_reads_the_workspace_links_once_for_all_deletions(
    histories: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(5):
        make_history(histories, f"empty-{i}")
    scans: list[Path] = []
    real_iterdir = Path.iterdir

    def counting_iterdir(self: Path):
        if self == histories:
            scans.append(self)
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", counting_iterdir)
    # find_empty_conversations lists the folder too; count only after discovery.
    results = find_empty_conversations(max_messages=1, include_test=True)
    assert len(results) == 5
    scans.clear()
    assert clean("--delete")["deleted"] == 5
    # One scan to find the chats, one to find the links; not one per deleted chat.
    assert len(scans) <= 3


def test_clean_resolves_each_workspace_link_once_for_all_deletions(
    histories: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path_factory.mktemp("project")
    linked = 12
    for i in range(linked):
        d = make_history(histories, f"linked-{i}")
        (d / "workspace").symlink_to(project, target_is_directory=True)
        with (d / "conversation.jsonl").open("a") as f:
            f.write(json.dumps({"role": "user", "content": "hi"}) + "\n")
    for i in range(3):
        make_history(histories, f"empty-{i}")
    resolved: list[Path] = []
    real = fork.resolve_path

    def counting(path):
        if Path(path).name == "workspace":
            resolved.append(Path(path))
        return real(path)

    monkeypatch.setattr(fork, "resolve_path", counting)
    assert clean("--delete")["deleted"] == 3
    # Each link is resolved once while reading them; three deletions don't repeat it.
    assert len(resolved) <= linked + 3


def test_a_link_moved_to_another_folder_of_the_same_chat_is_followed(
    histories: Path,
) -> None:
    """A kept link is resolved again at the deletion, not compared with the scan."""
    from gptme.logmanager.fork import detach_linked_forks, read_workspace_links_once

    source = make_history(histories, "empty-source")
    for name in ("first", "second"):
        (source / name).mkdir()
        (source / name / "report.txt").write_text(name)
    other = make_history(histories, "empty-other")
    fork = make_history(histories, "fork-of-it")
    link = fork / "workspace"
    link.symlink_to(source / "first", target_is_directory=True)
    with read_workspace_links_once():
        detach_linked_forks(other)  # reads the links; this chat has no fork
        link.unlink()
        link.symlink_to(source / "second", target_is_directory=True)
        detach_linked_forks(source)
    assert link.is_dir() and not link.is_symlink()
    assert (link / "report.txt").read_text() == "second"


def test_clean_still_keeps_the_files_of_an_old_fork_of_a_deleted_chat(
    histories: Path,
) -> None:
    source = make_history(histories, "empty-source")
    (source / "workspace").mkdir()
    (source / "workspace" / "report.txt").write_text("work")
    fork = make_history(histories, "fork-of-it")
    (fork / "workspace").symlink_to(source / "workspace", target_is_directory=True)
    for i in range(3):
        make_history(histories, f"empty-{i}")
    # The fork has a message more than the limit, so only the others are empty.
    with (fork / "conversation.jsonl").open("a") as f:
        f.write(json.dumps({"role": "user", "content": "hi"}) + "\n")
    assert clean("--delete")["deleted"] == 4
    assert not source.exists()
    assert (fork / "workspace").is_dir() and not (fork / "workspace").is_symlink()
    assert (fork / "workspace" / "report.txt").read_text() == "work"


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("config_kind", ["wrong-type", "malformed"])
def test_clean_keeps_source_when_legacy_fork_config_cannot_be_updated(
    histories: Path, json_output: bool, config_kind: str
) -> None:
    from gptme.config import ChatConfig

    source = make_history(histories, "empty-source")
    workspace = source / "workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_text("work")
    fork = make_history(histories, "fork-of-it")
    (fork / "workspace").symlink_to(workspace, target_is_directory=True)
    with (fork / "conversation.jsonl").open("a") as file:
        file.write(json.dumps({"role": "user", "content": "Keep this fork"}) + "\n")
    valid_config = f'[chat]\nname = "fork"\nworkspace = "{workspace.as_posix()}"\n'
    broken_config = (
        valid_config + "system_prompt = 42\n"
        if config_kind == "wrong-type"
        else valid_config + "unfinished = [\n"
    )
    (fork / "config.toml").write_text(broken_config)
    abandoned = make_history(histories, "unrelated-empty")

    result = CliRunner().invoke(
        chats_clean,
        ["--include-test", "--delete", *(["--json"] if json_output else [])],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert source.exists(), result.output
    assert not abandoned.exists()
    assert "could not delete empty-source" in result.output
    assert (fork / "config.toml").read_text() == broken_config
    assert (fork / "workspace").is_symlink()
    assert not list(fork.glob(".workspace-*"))
    # Repairing just the invalid field must still reach the original files.
    (fork / "config.toml").write_text(valid_config)
    loaded = ChatConfig.from_logdir(fork, create_workspace=False)
    assert (loaded.workspace / "report.txt").read_text() == "work"
