"""The file panel opens every text file and folder that it lists."""

import gzip

import pytest

pytest.importorskip("flask", reason="flask not installed, install server extras")

from gptme.logmanager import LogManager
from gptme.message import Message

BASE = "/api/v2/conversations/conv/workspace"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    manager = LogManager([Message("user", "hi")], logdir=tmp_path / "logs" / "conv")
    manager.write()
    manager.workspace.mkdir(parents=True, exist_ok=True)
    return manager.workspace


@pytest.mark.parametrize("name", ["app.log", "main.go", "App.tsx", "data.jsonl"])
@pytest.mark.parametrize("pad", [1021, 1022, 1023, 1024])
def test_a_character_across_the_sampled_bytes_is_text(client, workspace, name, pad):
    text = "x" * pad + "日本語\n"
    (workspace / name).write_text(text, encoding="utf-8")
    preview = client.get(f"{BASE}/{name}/preview").get_json()
    assert preview == {"type": "text", "content": text}


@pytest.mark.parametrize(
    "data",
    [
        b"abc\xe6\x97",
        b"x" * 1000 + b"\xff" + b"x" * 1000,
        b"x" * 1022 + b"\xe6a",
        b"x" * 1022 + b"\xe6\x97",
    ],
)
def test_broken_utf8_is_still_binary(client, workspace, data):
    (workspace / "app.log").write_bytes(data)
    preview = client.get(f"{BASE}/app.log/preview").get_json()
    assert preview["type"] == "binary"


def test_a_shortened_preview_ends_with_a_whole_character(client, workspace):
    (workspace / "a.txt").write_text("日本語", encoding="utf-8")
    preview = client.get(f"{BASE}/a.txt/preview?max_bytes=4").get_json()
    assert preview == {
        "type": "text",
        "content": "日",
        "truncated": True,
        "total_size": 9,
    }


@pytest.mark.parametrize("name", ["data.csv.gz", "notes.txt.gz", "control.log.gz"])
def test_a_compressed_text_file_is_not_shown_as_text(client, workspace, name):
    (workspace / name).write_bytes(gzip.compress(b"id,name\n1,anna\n" * 50))
    preview = client.get(f"{BASE}/{name}/preview").get_json()
    assert preview["type"] == "binary"
    assert preview["metadata"]["mime_type"] == "application/gzip"
    download = client.get(f"{BASE}/{name}/download")
    assert download.content_type == "application/gzip"
    assert gzip.decompress(download.data).startswith(b"id,name")


@pytest.mark.parametrize("name", ["components", "preview", "download"])
def test_a_folder_opens_whatever_its_name(client, workspace, name):
    folder = workspace / "src" / name
    (folder / name).mkdir(parents=True)
    (folder / "a.txt").write_text("hello")

    def names(path: str) -> list[str]:
        response = client.get(f"{BASE}/{path}")
        assert response.status_code == 200, response.get_json()
        return [entry["name"] for entry in response.get_json()]

    assert names("src") == [name]
    assert sorted(names(f"src/{name}")) == ["a.txt", name]
    assert names(f"src/{name}/{name}") == []
    opened = client.get(f"{BASE}/src/{name}/a.txt/preview").get_json()
    assert opened["content"] == "hello"
    assert client.get(f"{BASE}/src/{name}/a.txt/download").data == b"hello"


@pytest.mark.parametrize("name", ["preview", "download"])
def test_a_file_with_a_route_name_opens(client, workspace, name):
    (workspace / "bin").mkdir()
    (workspace / "bin" / name).write_text("echo hi\n")
    metadata = client.get(f"{BASE}/bin/{name}").get_json()
    assert metadata["path"] == f"bin/{name}"
    assert client.get(f"{BASE}/bin/{name}/preview").get_json()["content"] == "echo hi\n"


@pytest.mark.parametrize("name", ["preview", "download"])
def test_a_folder_without_such_an_entry_is_not_found(client, workspace, name):
    (workspace / "src").mkdir()
    assert client.get(f"{BASE}/src/{name}").status_code == 404
