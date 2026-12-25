"""Request-body limits: a JSON byte cap and an attachment-reference count cap."""

import io
import json
import uuid

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

import flask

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


@pytest.mark.parametrize("content_type", ["text/plain", None])
def test_json_cap_does_not_trust_content_type(client, content_type):
    """A JSON route reached without a JSON Content-Type is still capped.

    ``is_json`` is client-controlled, and the conversation routes fall back to
    ``get_data`` for a malformed-JSON 400, which would buffer the full
    MAX_REQUEST_BYTES instead of the JSON cap.
    """
    cid = uuid.uuid4().hex
    over = _body_of_size(JSON_CAP * 2)
    kwargs = {} if content_type is None else {"content_type": content_type}
    resp = client.put(f"/api/v2/conversations/{cid}", data=over, **kwargs)
    assert resp.status_code == 413
    assert not (get_logs_dir() / cid).exists()


@pytest.mark.parametrize(
    "content_type",
    ["multipart/form-data; boundary=x", "application/x-www-form-urlencoded"],
)
def test_json_cap_is_not_bypassed_by_a_multipart_header(client, content_type):
    """The upload exemption is keyed on the route, not on ``Content-Type``.

    A client that labels a conversation PUT as multipart would otherwise keep
    the 256 MiB limit while the handler's ``get_data`` fallback buffers the
    whole stream.
    """
    cid = uuid.uuid4().hex
    over = _body_of_size(JSON_CAP * 2)
    resp = client.put(
        f"/api/v2/conversations/{cid}", data=over, content_type=content_type
    )
    assert resp.status_code == 413
    assert not (get_logs_dir() / cid).exists()


def test_multipart_endpoints_are_exempt_by_route():
    """Every endpoint the hook exempts must be a real multipart route."""
    from gptme.server.app import MULTIPART_ENDPOINTS, create_app

    with create_app().test_request_context("/"):
        endpoints = {rule.endpoint for rule in flask.current_app.url_map.iter_rules()}
    expected = {
        "v2_api.api_audio_transcriptions",
        "workspace_api.upload_files",
    }
    assert expected == MULTIPART_ENDPOINTS
    assert expected <= endpoints


def _user_message_index(client, cid: str) -> int:
    """Index of the user message; the server may prepend system messages."""
    msgs = client.get(f"/api/v2/conversations/{cid}?branch=main").get_json()["log"]
    return next(i for i, m in enumerate(msgs) if m["role"] == "user")


def test_edit_keeps_echoing_an_over_limit_message_editable(client, monkeypatch):
    """Editing text must not re-check a message's pre-existing file count."""
    cid = uuid.uuid4().hex
    monkeypatch.setenv("GPTME_SERVER_MAX_ATTACHMENTS", "10")
    files = ["f.txt"] * 5
    assert (
        _put(
            client, cid, [{"role": "user", "content": "hi", "files": files}]
        ).status_code
        == 200
    )
    idx = _user_message_index(client, cid)

    # Operator lowers the limit below what the stored message already holds.
    monkeypatch.setenv("GPTME_SERVER_MAX_ATTACHMENTS", "3")

    echoed = client.patch(
        f"/api/v2/conversations/{cid}/messages/{idx}",
        json={"content": "edited", "files": files},
    )
    assert echoed.status_code == 200, echoed.get_json()

    # Growth past the message's own allowance is still refused.
    changed = client.patch(
        f"/api/v2/conversations/{cid}/messages/{idx}", json={"files": ["g.txt"] * 6}
    )
    assert changed.status_code == 413
    assert "Too many file attachments" in changed.get_json()["error"]


def test_post_rejects_attachments_before_init_tools(client, monkeypatch):
    """An over-limit POST must not re-initialise process-wide tool state."""
    from gptme.server import api_v2

    cid = uuid.uuid4().hex
    assert _put(client, cid, [{"role": "user", "content": "hi"}]).status_code == 200

    calls = []
    monkeypatch.setattr(api_v2, "init_tools", lambda *a, **kw: calls.append(a))
    resp = client.post(
        f"/api/v2/conversations/{cid}",
        json={"role": "user", "content": "x", "files": ["a"] * 4, "tools": ["shell"]},
    )
    assert resp.status_code == 413
    assert calls == []


def test_invalid_overrides_fall_back_to_defaults(monkeypatch):
    from gptme.server import api_v2, app

    for bad in ("lots", "0", "-5"):
        monkeypatch.setenv("GPTME_SERVER_MAX_JSON_BYTES", bad)
        monkeypatch.setenv("GPTME_SERVER_MAX_ATTACHMENTS", bad)
        assert app.max_json_request_bytes() == app.DEFAULT_MAX_JSON_BYTES
        assert api_v2._max_attachments() == api_v2._DEFAULT_MAX_ATTACHMENTS
    monkeypatch.setenv("GPTME_SERVER_MAX_JSON_BYTES", str(10**12))
    assert app.max_json_request_bytes() == app.MAX_REQUEST_BYTES
