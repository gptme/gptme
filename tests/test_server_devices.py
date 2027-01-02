"""Paired devices: a phone is connected once and keeps working after a restart."""

import json
import os
import stat

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask import Flask

from gptme.server import devices


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(devices, "_cache", None)
    monkeypatch.setattr(devices, "_lockout_until", 0.0)
    return tmp_path


@pytest.fixture
def client(data_dir, monkeypatch):
    import gptme.server.auth as auth

    monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "the-server-token")
    monkeypatch.setattr(auth, "_server_token", None)
    monkeypatch.setattr(auth, "_auth_enabled", True)
    app = Flask(__name__)
    app.register_blueprint(auth.auth_api)

    @app.route("/api/ping")
    @auth.require_auth
    def ping():
        return {"ok": True}

    return app.test_client()


def _pair(client, name="Phone"):
    code = client.post(
        "/api/v2/auth/pairing-code",
        headers={"Authorization": "Bearer the-server-token"},
    ).get_json()["code"]
    response = client.post("/api/v2/auth/pair", json={"code": code, "name": name})
    return code, response


def test_paired_key_works_and_survives_a_restart(client, monkeypatch):
    import gptme.server.auth as auth

    _, response = _pair(client)
    assert response.status_code == 200
    key = response.get_json()["key"]

    # "Restart": a new process has a new server token and an empty cache.
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "a-brand-new-token")
    monkeypatch.setattr(auth, "_server_token", None)
    monkeypatch.setattr(devices, "_cache", None)

    assert (
        client.get("/api/ping", headers={"Authorization": f"Bearer {key}"}).status_code
        == 200
    )
    assert [d["name"] for d in devices.list_devices()] == ["Phone"]


def test_removed_device_is_refused_with_a_sentence_that_says_so(client):
    _, response = _pair(client)
    paired = response.get_json()
    server = {"Authorization": "Bearer the-server-token"}

    assert (
        client.delete(
            f"/api/v2/auth/devices/{paired['device_id']}", headers=server
        ).status_code
        == 200
    )

    refused = client.get(
        "/api/v2/auth/devices", headers={"Authorization": f"Bearer {paired['key']}"}
    )
    assert refused.status_code == 401
    assert "removed" in refused.get_json()["error"]
    # A key that never existed does not get that sentence.
    never = client.get(
        "/api/v2/auth/devices", headers={"Authorization": "Bearer nonsense"}
    )
    assert never.status_code == 401
    assert "removed" not in never.get_json()["error"]


def test_code_is_single_use(client):
    code, first = _pair(client)
    assert first.status_code == 200
    again = client.post("/api/v2/auth/pair", json={"code": code})
    assert again.status_code == 401


def test_code_expires(client, monkeypatch):
    code, _ = devices.create_pairing_code()
    real = devices.time.time()
    monkeypatch.setattr(
        devices.time, "time", lambda: real + devices.PAIRING_CODE_TTL + 1
    )
    assert devices.redeem_pairing_code(code) is None


def test_five_wrong_codes_void_every_pending_code(data_dir):
    code, _ = devices.create_pairing_code()
    for _ in range(devices.MAX_WRONG_TRIES):
        assert devices.redeem_pairing_code("WRONGCODE") is None
    assert devices.redeem_pairing_code(code) is None


def test_wrong_tries_below_the_limit_leave_the_code_usable(data_dir):
    code, _ = devices.create_pairing_code()
    for _ in range(devices.MAX_WRONG_TRIES - 1):
        assert devices.redeem_pairing_code("WRONGCODE") is None
    assert devices.redeem_pairing_code(code) is not None


def test_code_is_accepted_as_typed(data_dir):
    code, _ = devices.create_pairing_code()
    typed = devices.format_code(code).lower().replace("-", " ")
    assert devices.redeem_pairing_code(typed) is not None


def test_nothing_secret_is_stored_in_clear(data_dir):
    code, _ = devices.create_pairing_code()
    _, key = devices.redeem_pairing_code(code) or ("", "")
    path = devices.get_devices_file()
    assert code not in path.read_text() and key not in path.read_text()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_cookie_of_a_device_ends_when_the_device_is_removed(client):
    _, response = _pair(client)
    paired = response.get_json()
    key = {"Authorization": f"Bearer {paired['key']}"}

    assert client.post("/api/v2/auth/cookie", headers=key).status_code == 200
    # The test client now carries the cookie and no header.
    assert client.get("/api/ping").status_code == 200

    devices.remove_device(paired["device_id"])
    refused = client.get("/api/ping")
    assert refused.status_code == 401
    # The cookie alone (an EventSource, a preview iframe) is told why.
    assert refused.get_json()["code"] == "device_removed"


def test_a_valid_cookie_after_a_removed_devices_cookie_still_works(client):
    _, first = _pair(client)
    removed = first.get_json()
    client.post(
        "/api/v2/auth/cookie",
        headers={"Authorization": f"Bearer {removed['key']}"},
    )
    stale = client.get_cookie("gptme_auth", path="/api/").value
    devices.remove_device(removed["device_id"])
    _, second = _pair(client, "Laptop")
    client.delete_cookie("gptme_auth", path="/api/")
    client.post(
        "/api/v2/auth/cookie",
        headers={"Authorization": f"Bearer {second.get_json()['key']}"},
    )
    fresh = client.get_cookie("gptme_auth", path="/api/").value
    client.delete_cookie("gptme_auth", path="/api/")

    # Two cookies of one name: the test client's jar can hold only one.
    raw = client.application.test_client(use_cookies=False)

    def ping(*values):
        cookie = "; ".join(f"gptme_auth={v}" for v in values)
        return raw.get("/api/ping", headers={"Cookie": cookie})

    assert ping(stale, fresh).status_code == 200
    only_stale = ping(stale)
    assert only_stale.get_json()["code"] == "device_removed"


def test_a_device_cannot_manage_devices_with_its_key_or_its_cookie(client):
    _, response = _pair(client)
    paired = response.get_json()
    key = {"Authorization": f"Bearer {paired['key']}"}
    other = devices.redeem_pairing_code(devices.create_pairing_code()[0], "Laptop")
    assert other is not None

    for headers in (key, None):
        if headers is None:  # the cookie that the key just bought
            client.post("/api/v2/auth/cookie", headers=key)
        kw = {"headers": headers} if headers else {}
        assert client.post("/api/v2/auth/pairing-code", **kw).status_code == 403
        assert client.get("/api/v2/auth/devices", **kw).status_code == 403
        assert (
            client.delete(f"/api/v2/auth/devices/{other[0]}", **kw).status_code == 403
        )
    assert len(devices.list_devices()) == 2


def test_cookie_cannot_be_forged_from_the_stored_hash(client):
    import hmac

    _, response = _pair(client)
    device = devices.get_device(response.get_json()["device_id"])
    assert device is not None
    expires = "99999999999"
    message = f"gptme-auth-cookie:/api/:{expires}".encode()
    sig = hmac.new(device["key_hash"].encode(), message, "sha256").hexdigest()
    forged = f"{device['id']}:{expires}.{sig}"

    client.set_cookie("gptme_auth", forged, path="/api/")
    assert client.get("/api/ping").status_code == 401


def test_cookie_of_an_open_tab_survives_a_server_restart(client, monkeypatch):
    import gptme.server.auth as auth

    _, response = _pair(client)
    key = {"Authorization": f"Bearer {response.get_json()['key']}"}
    assert client.post("/api/v2/auth/cookie", headers=key).status_code == 200
    assert client.get("/api/ping").status_code == 200

    # A restart makes a new server token; the cookie of the open tab must still work.
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "the-new-server-token")
    monkeypatch.setattr(auth, "_server_token", None)
    assert client.get("/api/ping").status_code == 200


def test_a_stale_copy_does_not_undo_a_removal(client):
    _, response = _pair(client)
    device_id = response.get_json()["device_id"]
    stale = json.loads(json.dumps(devices._load()))  # what a long-running server holds
    for d in stale["devices"]:
        d["last_seen"] = 0  # so that touching it writes the file
    devices.remove_device(device_id)
    # Another process removed it; this one still holds the old picture.
    devices._cache = (
        (
            devices.get_devices_file().stat().st_mtime_ns,
            devices.get_devices_file().stat().st_size,
        ),
        stale,
    )
    devices.touch_device(device_id)
    assert devices.get_device(device_id) is None


def test_environment_token_still_works(client):
    server = {"Authorization": "Bearer the-server-token"}
    assert client.get("/api/ping", headers=server).status_code == 200
    assert client.get("/api/v2/auth/devices", headers=server).status_code == 200


def test_removed_device_loses_the_stream_it_holds_open(
    monkeypatch, server_state_home, data_dir
):
    import gptme.server.auth as auth
    from gptme.server.app import create_app
    from gptme.server.session_models import SessionManager

    monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "the-server-token")
    monkeypatch.setattr(devices, "_cache", None)
    monkeypatch.setattr(auth, "_server_token", None)
    app = create_app()
    client = app.test_client()

    code, _ = devices.create_pairing_code()
    device_id, key = devices.redeem_pairing_code(code) or ("", "")
    headers = {"Authorization": f"Bearer {key}"}
    created = client.put(
        "/api/v2/conversations/paired-stream", json={"prompt": "Test"}, headers=headers
    )
    assert created.status_code == 200, created.get_json()

    response = client.get(
        f"/api/v2/conversations/paired-stream/events?session_id={(created.get_json() or {})['session_id']}",
        headers=headers,
        buffered=False,
    )
    stream = response.iter_encoded()
    assert json.loads(next(stream).decode().removeprefix("data: "))["type"]

    devices.remove_device(device_id)
    for session in SessionManager.get_sessions_for_conversation("paired-stream"):
        session.event_flag.set()
    # The stream ends instead of waiting for more events.
    assert b"".join(stream) is not None
    response.close()


def test_pair_command_shows_a_code_that_pairs(data_dir):
    from click.testing import CliRunner

    from gptme.server.cli import main

    result = CliRunner().invoke(main, ["pair", "--host", "192.168.1.20"])

    assert result.exit_code == 0, result.output
    link = next(line for line in result.output.splitlines() if "#pair=" in line)
    assert "http://192.168.1.20:5700/#pair=" in link
    code = link.split("#pair=")[1]
    assert devices.redeem_pairing_code(code, "Phone") is not None
    listed = CliRunner().invoke(main, ["devices"])
    assert "Phone" in listed.output


def test_pair_command_prints_a_link_for_this_machine_but_not_for_a_wildcard(data_dir):
    from click.testing import CliRunner

    from gptme.server.cli import main

    local = CliRunner().invoke(main, ["pair"])
    assert local.exit_code == 0, local.output
    assert "Pairing code:" in local.output
    assert "http://127.0.0.1:5700/#pair=" in local.output

    # 0.0.0.0 and :: are bind addresses, not something a browser can open.
    for wildcard in ("0.0.0.0", "::"):
        result = CliRunner().invoke(main, ["pair", "--host", wildcard])
        assert result.exit_code == 0, result.output
        assert "Pairing code:" in result.output
        assert "#pair=" not in result.output


def test_name_loses_control_characters(data_dir):
    code, _ = devices.create_pairing_code()
    devices.redeem_pairing_code(code, "Pho\x1b[31mne\n")
    assert [d["name"] for d in devices.list_devices()] == ["Pho[31mne"]


def test_cookie_is_refused_when_the_device_vanished_mid_request(client, monkeypatch):
    _, response = _pair(client)
    key = {"Authorization": f"Bearer {response.get_json()['key']}"}
    monkeypatch.setattr(devices, "get_device", lambda _id: None)
    assert client.post("/api/v2/auth/cookie", headers=key).status_code == 401


def test_preview_tunnel_ends_when_its_device_is_removed(data_dir):
    import socket
    import threading

    from gptme.server.preview_proxy_api import _pump_bidirectional

    code, _ = devices.create_pairing_code()
    device_id, _key = devices.redeem_pairing_code(code) or ("", "")
    client_a, client_b = socket.socketpair()
    target_a, target_b = socket.socketpair()
    with client_a, client_b, target_a, target_b:
        done = threading.Event()

        def run():
            _pump_bidirectional(client_b, target_a, device_id)
            done.set()

        threading.Thread(target=run, daemon=True).start()
        client_a.sendall(b"hello")
        assert target_b.recv(5) == b"hello"
        assert not done.wait(0.3)  # open while the device is paired

        devices.remove_device(device_id)
        assert done.wait(5)


def test_nothing_is_paired_while_auth_is_off(client, monkeypatch):
    import gptme.server.auth as auth

    monkeypatch.setattr(auth, "_auth_enabled", False)
    assert client.post("/api/v2/auth/pairing-code").status_code == 403
    code, _ = devices.create_pairing_code()
    assert client.post("/api/v2/auth/pair", json={"code": code}).status_code == 403
    assert devices.list_devices() == []


def test_failed_save_leaves_no_phantom_change(data_dir, monkeypatch):
    code, _ = devices.create_pairing_code()
    device_id, key = devices.redeem_pairing_code(code) or ("", "")
    real_replace = os.replace

    def refuse(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr(devices.os, "replace", refuse)
    with pytest.raises(OSError, match="Could not save"):
        devices.remove_device(device_id)
    monkeypatch.setattr(devices.os, "replace", real_replace)
    device, removed = devices.find_device(key)
    assert device is not None and not removed


def test_an_unreadable_file_is_set_aside_not_overwritten(data_dir):
    code, _ = devices.create_pairing_code()
    device_id, _key = devices.redeem_pairing_code(code) or ("", "")
    path = devices.get_devices_file()
    path.write_text("{ not json", encoding="utf-8")
    devices._cache = None
    devices.create_pairing_code()  # a write that would have erased the file
    kept = list(path.parent.glob(f"{path.name}.unreadable-*"))
    assert [p.read_text(encoding="utf-8") for p in kept] == ["{ not json"]
    assert json.loads(path.read_text(encoding="utf-8"))["devices"] == []
    assert device_id


def test_a_readable_file_is_not_set_aside(data_dir):
    code, _ = devices.create_pairing_code()
    devices.redeem_pairing_code(code)
    devices.create_pairing_code()
    path = devices.get_devices_file()
    assert not list(path.parent.glob(f"{path.name}.unreadable-*"))
    assert len(devices.list_devices()) == 1


def test_a_removal_that_cannot_be_saved_is_an_error_not_not_found(client, monkeypatch):
    code, _ = devices.create_pairing_code()
    device_id, _key = devices.redeem_pairing_code(code) or ("", "")

    def refuse(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr(devices.os, "replace", refuse)
    r = client.delete(
        f"/api/v2/auth/devices/{device_id}",
        headers={"Authorization": "Bearer the-server-token"},
    )
    assert r.status_code == 500


def test_wrong_tries_that_cannot_be_saved_still_lock_out_codes(data_dir, monkeypatch):
    code, _ = devices.create_pairing_code()
    real_replace = os.replace

    def refuse(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr(devices.os, "replace", refuse)
    for _ in range(devices.MAX_WRONG_TRIES + 1):
        assert devices.redeem_pairing_code("WRONGWRONG") is None
    monkeypatch.setattr(devices.os, "replace", real_replace)
    # The right code is refused too: the count could not be kept, so no guesses.
    assert devices.redeem_pairing_code(code) is None


def test_an_empty_secret_file_is_replaced_not_used(data_dir):
    """A write that failed once must not leave a secret of '' that anyone can sign with."""
    path = devices.get_devices_file().with_name("devices.secret")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    secret = devices.cookie_secret()
    assert len(secret) >= 32
    assert path.read_text() == secret
    assert devices.cookie_secret() == secret
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 or os.name == "nt"


def test_preview_http_response_stops_when_its_device_is_removed(data_dir):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import flask

    from gptme.server import preview_proxy_api as proxy

    code, _ = devices.create_pairing_code()
    device_id, _key = devices.redeem_pairing_code(code) or ("", "")
    removed = threading.Event()

    class App(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: one\n\n")
            removed.wait(10)
            self.wfile.write(b"data: two\n\n")

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), App)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        app = flask.Flask(__name__)
        with app.test_request_context("/preview/1234/"):
            flask.g.device_id = device_id
            body = iter(proxy._http_stream_proxy(server.server_port, "").response)
            assert next(body) == b"data: one\n\n"
            devices.remove_device(device_id)
            removed.set()
            assert list(body) == []
    finally:
        removed.set()
        server.shutdown()
        server.server_close()


def test_a_device_seen_a_moment_ago_is_not_looked_up_under_the_lock(
    data_dir, monkeypatch
):
    code, _ = devices.create_pairing_code()
    device_id, _key = devices.redeem_pairing_code(code) or ("", "")
    devices.get_device(device_id)  # fill the cache

    def no_lock():
        raise AssertionError("took the lock")

    monkeypatch.setattr(devices, "_locked", no_lock)
    devices.touch_device(device_id)


def test_a_lock_that_cannot_be_taken_stops_the_change(data_dir, monkeypatch):
    """Windows gives up on a held lock; writing anyway could restore a removed device."""
    code, _ = devices.create_pairing_code()
    device_id, _key = devices.redeem_pairing_code(code) or ("", "")
    before = devices.get_devices_file().read_text()

    def refused(handle):
        raise OSError("locked by another process")

    monkeypatch.setattr(devices, "_acquire", refused)
    with pytest.raises(OSError, match="locked"):
        devices.remove_device(device_id)
    assert devices.get_devices_file().read_text() == before


def test_a_code_that_expires_while_the_lock_is_awaited_is_refused(
    data_dir, monkeypatch
):
    code, _ = devices.create_pairing_code()
    clock = [devices.time.time()]
    monkeypatch.setattr(devices.time, "time", lambda: clock[0])

    def slow_lock(handle):
        clock[0] += devices.PAIRING_CODE_TTL + 1  # another process held it

    monkeypatch.setattr(devices, "_acquire", slow_lock)
    assert devices.redeem_pairing_code(code) is None


def test_a_device_still_authenticates_when_last_seen_cannot_be_written(
    data_dir, monkeypatch
):
    code, _ = devices.create_pairing_code()
    device_id, _key = devices.redeem_pairing_code(code) or ("", "")
    now = devices.time.time()
    monkeypatch.setattr(devices.time, "time", lambda: now + 3600)  # a write is due

    def refused(handle):
        raise OSError("locked")

    monkeypatch.setattr(devices, "_acquire", refused)
    devices.touch_device(device_id)  # does not raise
