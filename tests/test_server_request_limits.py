"""Request-body limits: a JSON byte cap and an attachment-reference count cap."""

import io
import json
import uuid

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from gptme.dirs import get_logs_dir

JSON_CAP = 2000


@pytest.fixture
def client(monkeypatch):
    from gptme.server.app import create_app

    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    monkeypatch.setenv("GPTME_SERVER_MAX_JSON_BYTES", str(JSON_CAP))
    monkeypatch.setenv("GPTME_SERVER_MAX_ATTACHMENTS", "3")
    with create_app().test_client() as c:
        yield c


def _put(client, cid, messages):
    return client.put(f"/api/v2/conversations/{cid}", json={"messages": messages})


def _body_of_size(size: int, filler: str = "x") -> bytes:
    """A JSON object exactly ``size`` UTF-8 bytes long."""
    base = json.dumps({"pad": ""}).encode()
    n, rest = divmod(size - len(base), len(filler.encode()))
    pad = filler * n + "x" * rest
    body = json.dumps({"pad": pad}, ensure_ascii=False).encode()
    assert len(body) == size, (len(body), size)
    return body


@pytest.mark.parametrize("filler", ["x", "é"])  # 1- and 2-byte UTF-8
def test_json_body_cap_counts_utf8_bytes(client, filler):
    url = f"/api/v2/conversations/{uuid.uuid4().hex}"
    at = client.put(
        url, data=_body_of_size(JSON_CAP, filler), content_type="application/json"
    )
    assert at.status_code != 413
    cid = uuid.uuid4().hex
    over = client.put(
        f"/api/v2/conversations/{cid}",
        data=_body_of_size(JSON_CAP + 2, filler),
        content_type="application/json",
    )
    assert over.status_code == 413
    assert not (get_logs_dir() / cid).exists()


def test_json_body_cap_without_content_length(client):
    """A chunked body has no Content-Length; the stream is still cut at the cap."""
    cid = uuid.uuid4().hex
    body = _body_of_size(JSON_CAP * 4)
    resp = client.put(
        f"/api/v2/conversations/{cid}",
        input_stream=io.BytesIO(body),
        content_type="application/json",
        environ_overrides={"wsgi.input_terminated": True},
    )
    assert resp.status_code == 413
    assert not (get_logs_dir() / cid).exists()


def test_uploads_keep_the_larger_request_limit(client):
    """Multipart is not JSON: a file far over the JSON cap still uploads."""
    cid = uuid.uuid4().hex
    assert _put(client, cid, [{"role": "user", "content": "hi"}]).status_code == 200
    resp = client.post(
        f"/api/v2/conversations/{cid}/workspace/upload",
        data={"file": (io.BytesIO(b"x" * (JSON_CAP * 10)), "big.bin")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200, resp.get_json()


def test_put_counts_attachments_across_messages(client):
    ok = uuid.uuid4().hex
    msgs = [
        {"role": "user", "content": "a", "files": ["f.txt", "f.txt"]},
        {"role": "user", "content": "b", "files": ["g.txt"]},
    ]
    assert _put(client, ok, msgs).status_code == 200

    over = uuid.uuid4().hex
    msgs[1] = {**msgs[1], "files": ["g.txt", "f.txt"]}  # duplicates count: 4 > 3
    resp = _put(client, over, msgs)
    assert resp.status_code == 413
    assert "limit 3" in resp.get_json()["error"]
    assert not (get_logs_dir() / over).exists()


def test_post_and_patch_reject_too_many_attachments(client):
    cid = uuid.uuid4().hex
    assert _put(client, cid, [{"role": "user", "content": "hi"}]).status_code == 200
    log = (get_logs_dir() / cid / "conversation.jsonl").read_bytes()

    resp = client.post(
        f"/api/v2/conversations/{cid}",
        json={"role": "user", "content": "x", "files": ["a"] * 4},
    )
    assert resp.status_code == 413
    resp = client.patch(
        f"/api/v2/conversations/{cid}/messages/0", json={"files": ["a"] * 4}
    )
    assert resp.status_code == 413
    assert (get_logs_dir() / cid / "conversation.jsonl").read_bytes() == log


def test_invalid_overrides_fall_back_to_defaults(monkeypatch):
    from gptme.server import api_v2, app

    for bad in ("lots", "0", "-5"):
        monkeypatch.setenv("GPTME_SERVER_MAX_JSON_BYTES", bad)
        monkeypatch.setenv("GPTME_SERVER_MAX_ATTACHMENTS", bad)
        assert app.max_json_request_bytes() == app.DEFAULT_MAX_JSON_BYTES
        assert api_v2._max_attachments() == api_v2._DEFAULT_MAX_ATTACHMENTS
    monkeypatch.setenv("GPTME_SERVER_MAX_JSON_BYTES", str(10**12))
    assert app.max_json_request_bytes() == app.MAX_REQUEST_BYTES
