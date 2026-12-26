"""DELETE removes, and PUT creates, sessions under the conversation lock.

Regression for gptme/gptme#5913: the removal ran after the lock was released, so
a PUT recreating the same id in that gap got a session that the DELETE then
removed (``/step`` with it returned 404).
"""

import random
import threading
import unittest.mock

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from flask.testing import FlaskClient

from gptme.server.api_v2_sessions import SessionManager


def _held_by_another_thread(lock) -> bool:
    """Whether ``lock`` is held by this thread, probed from another thread.

    An RLock can only be released by its owner, so a successful probe releases
    in the probing thread; releasing from the caller would raise instead of
    failing the assertion.
    """
    got: list[bool] = []

    def probe() -> None:
        acquired = lock.acquire(False)
        if acquired:
            lock.release()
        got.append(acquired)

    other = threading.Thread(target=probe)
    other.start()
    other.join()
    return not got[0]


def _create(client: FlaskClient) -> tuple[str, str]:
    conversation_id = f"test-delete-lock-{random.randint(0, 10**9)}"
    resp = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert resp.status_code == 200, resp.get_json()
    return conversation_id, resp.get_json()["session_id"]


def test_delete_removes_sessions_under_conversation_lock(client: FlaskClient):
    conversation_id, session_id = _create(client)
    lock = SessionManager.conversation_lock(conversation_id)
    original = SessionManager.remove_all_sessions_for_conversation
    held: list[bool] = []

    def probe_lock(conv_id: str) -> None:
        # A recreating PUT runs on another thread; it must not get the lock here.
        held.append(_held_by_another_thread(lock))
        original(conv_id)

    with unittest.mock.patch.object(
        SessionManager, "remove_all_sessions_for_conversation", probe_lock
    ):
        resp = client.delete(f"/api/v2/conversations/{conversation_id}")

    assert resp.status_code == 200, resp.get_json()
    assert held == [True]
    assert SessionManager.get_session(session_id) is None


def test_put_creates_session_under_conversation_lock(client: FlaskClient):
    # DELETE evicts sessions under the lock, but that only excludes a PUT that
    # takes the same lock. Without it, a PUT recreating the id after DELETE
    # removed the directory gets a session DELETE's eviction then removes.
    conversation_id = f"test-put-lock-{random.randint(0, 10**9)}"
    lock = SessionManager.conversation_lock(conversation_id)
    original = SessionManager.create_session
    held: list[bool] = []

    def probe_lock(conv_id: str, *args, **kwargs):
        held.append(_held_by_another_thread(lock))
        return original(conv_id, *args, **kwargs)

    with unittest.mock.patch.object(SessionManager, "create_session", probe_lock):
        resp = client.put(
            f"/api/v2/conversations/{conversation_id}",
            json={"prompt": "You are an AI assistant for testing."},
        )

    assert resp.status_code == 200, resp.get_json()
    assert held == [True]


@pytest.mark.parametrize(
    "body",
    [
        {"auto_confirm": "false"},
        {"messages": "not-a-list"},
        {"messages": [{"role": "bogus", "content": "x"}]},
        {"config": []},
        {"prompt": 5},
    ],
)
def test_put_rejects_invalid_body_without_allocating_lock(
    client: FlaskClient, body: dict
):
    # conversation_lock allocates a persistent per-id entry, so a rejected PUT
    # must not reach it (a loop over random ids would grow the table unbounded).
    conversation_id = f"test-put-invalid-{random.randint(0, 10**9)}"
    resp = client.put(f"/api/v2/conversations/{conversation_id}", json=body)

    assert resp.status_code == 400, resp.get_json()
    assert conversation_id not in SessionManager._conversation_locks


def test_put_rejects_unknown_tool_without_allocating_lock(client: FlaskClient):
    # An unknown tool name is a 400 that never creates anything, so it must be
    # rejected before the lock for the same reason as the checks above.
    conversation_id = f"test-put-unknown-tool-{random.randint(0, 10**9)}"
    resp = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"config": {"chat": {"tools": ["shell", "nosuch"]}}},
    )

    assert resp.status_code == 400, resp.get_json()
    assert "'nosuch' not found" in resp.get_json()["error"]
    assert conversation_id not in SessionManager._conversation_locks


@pytest.mark.parametrize(
    ("files", "explicit_workspace"),
    [
        (["/etc/passwd"], False),
        (["file:///etc/passwd"], False),
        (["../outside.txt"], False),
        (["sub/../../outside.txt"], False),
        (["../outside.txt"], True),
    ],
)
def test_put_rejects_file_reference_without_allocating_lock(
    client: FlaskClient, tmp_path, files: list[str], explicit_workspace: bool
):
    # gptme/gptme#6806: these were rejected after the lock, which left its entry.
    from gptme.dirs import get_logs_dir

    conversation_id = f"test-put-files-{random.randint(0, 10**9)}"
    body: dict = {"messages": [{"role": "user", "content": "x", "files": files}]}
    if explicit_workspace:
        body["config"] = {"chat": {"workspace": str(tmp_path)}}
    resp = client.put(f"/api/v2/conversations/{conversation_id}", json=body)

    assert resp.status_code == 400, resp.get_json()
    assert conversation_id not in SessionManager._conversation_locks
    assert not (get_logs_dir() / conversation_id).exists()


def test_put_accepts_file_reference_that_stays_in_log_workspace(
    client: FlaskClient,
):
    # The pre-lock "@log" check is lexical; ".." that stays inside is fine.
    conversation_id = f"test-put-files-ok-{random.randint(0, 10**9)}"
    resp = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={
            "messages": [
                {"role": "user", "content": "x", "files": ["sub/../notes.txt"]}
            ]
        },
    )

    assert resp.status_code == 200, resp.get_json()


def test_put_resolves_log_workspace_after_old_logdir_is_removed(
    client: FlaskClient, tmp_path
):
    # A PUT queued behind a DELETE parses its body while the old logdir still
    # exists. If that logdir's ``workspace`` links to an external project,
    # resolving "@log" at parse time captures the external path and the new
    # conversation would run its tools in the old project.
    import shutil

    from gptme.config import ChatConfig
    from gptme.dirs import get_logs_dir

    conversation_id = f"test-put-log-ws-{random.randint(0, 10**9)}"
    old_logdir = get_logs_dir() / conversation_id
    external = tmp_path / "external-project"
    external.mkdir()
    old_logdir.mkdir(parents=True)
    try:
        (old_logdir / "workspace").symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable (e.g. Windows without Developer Mode)")

    real_lock = SessionManager.conversation_lock(conversation_id)

    class DeleteFinishesFirst:
        # The DELETE holding the lock removes the logdir before releasing it.
        def __enter__(self):
            real_lock.acquire()
            shutil.rmtree(old_logdir)

        def __exit__(self, *exc):
            real_lock.release()

    with unittest.mock.patch.object(
        SessionManager, "conversation_lock", lambda cid: DeleteFinishesFirst()
    ):
        resp = client.put(
            f"/api/v2/conversations/{conversation_id}",
            json={"prompt": "You are an AI assistant for testing."},
        )

    assert resp.status_code == 200, resp.get_json()
    saved = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    assert saved.workspace == (get_logs_dir() / conversation_id / "workspace").resolve()
    assert saved.workspace != external.resolve()


def test_put_validates_log_workspace_request_without_the_old_project_config(
    client: FlaskClient, tmp_path
):
    # The same race as above: a queued PUT validates its body while the old
    # logdir's ``workspace`` still links to an external project. The new
    # conversation gets a fresh workspace, so that project's MCP servers must
    # not make the PUT fail with a 400.
    import shutil

    from gptme.dirs import get_logs_dir

    conversation_id = f"test-put-log-ws-mcp-{random.randint(0, 10**9)}"
    old_logdir = get_logs_dir() / conversation_id
    external = tmp_path / "external-project"
    external.mkdir()
    (external / "gptme.toml").write_text(
        '[[mcp.servers]]\nname = "search"\ncommand = "uvx"\nargs = ["mcp-search"]\n'
    )
    old_logdir.mkdir(parents=True)
    try:
        (old_logdir / "workspace").symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable (e.g. Windows without Developer Mode)")

    real_lock = SessionManager.conversation_lock(conversation_id)

    class DeleteFinishesFirst:
        def __enter__(self):
            real_lock.acquire()
            shutil.rmtree(old_logdir)

        def __exit__(self, *exc):
            real_lock.release()

    body = {
        "prompt": "You are an AI assistant for testing.",
        "config": {
            "mcp": {
                "enabled": True,
                "auto_start": False,
                "servers": [
                    {
                        "name": "search",
                        "enabled": True,
                        "command": "uvx",
                        "args": ["mcp-search"],
                        "env": {"SEARCH_API_KEY": "conv-key"},
                    }
                ],
            }
        },
    }
    with unittest.mock.patch.object(
        SessionManager, "conversation_lock", lambda cid: DeleteFinishesFirst()
    ):
        resp = client.put(f"/api/v2/conversations/{conversation_id}", json=body)

    assert resp.status_code == 200, resp.get_json()


def test_put_validates_log_workspace_effort_without_the_old_project_model(
    client: FlaskClient, monkeypatch, tmp_path
):
    # The effort half of the race above: with no default model, a queued PUT
    # must not check its effort against the old project's MODEL.
    import shutil

    from gptme.dirs import get_logs_dir

    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    monkeypatch.setattr("gptme.server.api_v2.get_default_model", lambda: None)

    conversation_id = f"test-put-log-ws-effort-{random.randint(0, 10**9)}"
    old_logdir = get_logs_dir() / conversation_id
    external = tmp_path / "external-project"
    external.mkdir()
    # gpt-4o has no reasoning effort, so validating against it would be a 400.
    (external / "gptme.toml").write_text('[env]\nMODEL = "openai/gpt-4o"\n')
    old_logdir.mkdir(parents=True)
    try:
        (old_logdir / "workspace").symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable (e.g. Windows without Developer Mode)")

    real_lock = SessionManager.conversation_lock(conversation_id)

    class DeleteFinishesFirst:
        def __enter__(self):
            real_lock.acquire()
            shutil.rmtree(old_logdir)

        def __exit__(self, *exc):
            real_lock.release()

    body = {"prompt": "test", "config": {"chat": {"reasoning_effort": "high"}}}
    with unittest.mock.patch.object(
        SessionManager, "conversation_lock", lambda cid: DeleteFinishesFirst()
    ):
        resp = client.put(f"/api/v2/conversations/{conversation_id}", json=body)

    assert resp.status_code == 200, resp.get_json()
