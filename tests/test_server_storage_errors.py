"""A write that fails for lack of space or access says so (not "server overloaded")."""

import errno

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.logmanager import manager  # fmt: skip


def _create(client, conversation_id="storage-error"):
    return client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )


def test_full_disk_is_named_and_the_same_id_works_afterwards(
    client, monkeypatch, tmp_path
):
    """On a full disk, the first write that fails is the PID in the lock file."""
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))

    class FullDisk(manager.FileIO):
        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as full:
        full.setattr(manager, "FileIO", FullDisk)
        full.delenv("PYTEST_CURRENT_TEST")  # its presence turns locking off
        response = _create(client)
    assert response.status_code == 507
    assert response.json["error"] == (
        "The disk is full. Free some space and try again. "
        f"gptme saves chats in {logs}; files go to the project folder."
    )

    assert _create(client).status_code == 200


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (OSError(errno.EROFS, "ro", "/x/logs"), "Cannot write to /x/logs: it is read-only."),
        (OSError(errno.EROFS, "ro"), "Cannot write to the disk: it is read-only."),
        (PermissionError(errno.EACCES, "no", "/x/logs"), "No permission to access /x/logs."),
    ],
)  # fmt: skip
def test_unwritable_folder_is_named(client, monkeypatch, error, message):
    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr("gptme.server.api_v2._create_conversation", fail)
    response = _create(client)
    assert response.status_code == 500
    assert response.json["error"] == message


def test_full_disk_names_the_file_when_the_error_does(client, monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "full", "/x/project/a.txt")

    monkeypatch.setattr("gptme.server.api_v2._create_conversation", fail)
    response = _create(client)
    assert response.status_code == 507
    assert "Free some space for /x/project/a.txt" in response.json["error"]


def test_other_os_errors_stay_generic(client, monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError(errno.EIO, "secret detail", "/x/logs")

    monkeypatch.setattr("gptme.server.api_v2._create_conversation", fail)
    client.application.config["PROPAGATE_EXCEPTIONS"] = False
    response = _create(client)
    assert response.status_code == 500
    assert "/x/logs" not in response.json["error"]
