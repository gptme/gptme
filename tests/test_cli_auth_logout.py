"""`gptme-auth logout` ends the sign-in on the server too (gptme/gptme#8337)."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.cli.auth import main
from gptme.llm import llm_gptme

TOKEN = "gptme_pat_test"
DAY = 86400


@pytest.fixture(autouse=True)
def token_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_gptme, "_TOKEN_DIR", tmp_path)
    return tmp_path


class AuthServer(HTTPServer):
    seen: list[tuple[str, str | None]]
    answer: tuple[int, bytes]
    url: str


@pytest.fixture
def server():
    """A device-auth server; set ``answer`` to change what /revoke says."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            httpd.seen.append((self.path, self.headers.get("Authorization")))
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, body = httpd.answer
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = AuthServer(("127.0.0.1", 0), Handler)
    httpd.seen = []
    httpd.answer = (200, b'{"revoked": true}')
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/device-auth"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _store(url=llm_gptme.DEFAULT_SERVICE_URL, **fields):
    path = llm_gptme._get_token_path(url)
    entry = {"access_token": TOKEN, "expires_at": time.time() + 90 * DAY, **fields}
    path.write_text(json.dumps(entry))
    return path


def _logout(*args):
    result = CliRunner().invoke(main, ["logout", *args])
    # Rich wraps at the terminal width.
    return result, " ".join(result.output.split())


def test_logout_ends_the_sign_in_on_the_server(server):
    path = _store(auth_url=server.url)
    result, out = _logout()
    assert result.exit_code == 0, out
    assert server.seen == [("/device-auth/revoke", f"Bearer {TOKEN}")]
    assert "Logged out from https://auth.gptme.ai" in out
    assert "may still work" not in out
    assert not path.exists()


@pytest.mark.parametrize(
    "answer",
    [
        (404, b'{"error": "Route not found"}'),  # a server without /revoke
        (400, b'{"error": "unsupported_token_type"}'),
        (500, b"oops"),
        (200, b"<html>a proxy's page</html>"),
        (200, b"[]"),
        (302, b""),
    ],
)
def test_logout_says_when_the_server_did_not_end_it(server, answer):
    server.answer = answer
    path = _store(auth_url=server.url, expires_at=4102444800)
    result, out = _logout()
    assert result.exit_code == 0, out
    assert "Logged out" not in out
    assert f"HTTP {answer[0]}" in out
    assert "may still work until 2100-01-01 00:00 UTC" in out
    assert "https://gptme.ai/account/settings" in out
    assert TOKEN not in out
    assert not path.exists()


def test_logout_without_a_connection_says_so(server):
    server.shutdown()
    server.server_close()
    path = _store(auth_url=server.url)
    result, out = _logout()
    assert result.exit_code == 0, out
    assert "could not be reached" in out
    assert "may still work until" in out
    assert "Logged out" not in out
    assert not path.exists()


@pytest.mark.parametrize("url", llm_gptme._LEGACY_SERVICE_URLS)
def test_logout_ends_a_sign_in_saved_under_an_old_address(url):
    path = _store(url)
    with patch("requests.post") as post:
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"revoked": True}
        _, out = _logout()
    assert post.call_args.args == (f"{llm_gptme.DEFAULT_DEVICE_AUTH_URL}/revoke",)
    assert f"Logged out from {url}" in out
    assert not path.exists()


def test_a_custom_service_s_token_is_not_sent_to_gptme_ai():
    # Saved before `login` noted where the token came from.
    url = "https://custom.example"
    path = _store(url)
    with patch("requests.post") as post:
        _, out = _logout("--url", url)
    post.assert_not_called()
    assert "doesn't know where" in out
    assert "gptme.ai/account" not in out
    assert not path.exists()


@pytest.mark.parametrize("content", ["not json", "[]", "{}", '{"access_token": 1}'])
def test_logout_removes_an_unusable_file_without_a_request(content):
    path = llm_gptme._get_token_path()
    path.write_text(content)
    with patch("requests.post") as post:
        result, out = _logout()
    post.assert_not_called()
    assert result.exit_code == 0, out
    assert "Logged out" in out
    assert not path.exists()


def test_an_expired_sign_in_needs_no_request():
    path = _store(expires_at=time.time() - 1)
    with patch("requests.post") as post:
        _, out = _logout()
    post.assert_not_called()
    assert "Logged out" in out
    assert not path.exists()


def test_ctrl_c_while_the_server_is_slow_still_removes_the_file():
    path = _store()
    with patch("requests.post", side_effect=KeyboardInterrupt):
        result, out = _logout()
    assert result.exit_code != 0
    assert "Logged out" not in out
    assert not path.exists()


def test_login_notes_where_logout_has_to_go():
    def answer(url, **_):
        body: dict = (
            {"device_code": "d", "user_code": "u", "verification_uri": "https://x.test"}
            if url.endswith("/authorize")
            else {"access_token": TOKEN, "expires_in": 90 * DAY}
        )
        if url.endswith("/revoke"):
            body = {"revoked": True}
        return type(
            "R",
            (),
            {
                "status_code": 200,
                "json": lambda self: body,
                "raise_for_status": lambda self: None,
            },
        )()

    where = ["--url", "https://custom.example"]
    with (
        patch("requests.post", side_effect=answer) as post,
        patch("gptme.cli.auth.time.sleep"),
    ):
        login = CliRunner().invoke(
            main,
            ["login", *where, "--auth-url", "https://auth.example/da/", "--no-browser"],
        )
        assert login.exit_code == 0, login.output
        _, out = _logout(*where)
    assert post.call_args.args == ("https://auth.example/da/revoke",)
    assert "Logged out from https://custom.example" in out
