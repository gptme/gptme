"""The app preview behaves like opening the app directly."""

import gzip
import threading
import time
from functools import partial
from http.server import (
    BaseHTTPRequestHandler,
    SimpleHTTPRequestHandler,
    ThreadingHTTPServer,
)
from urllib.parse import quote

import pytest
from urllib3.response import HTTPResponse

pytest.importorskip("flask", reason="flask not installed, install server extras")


@pytest.fixture
def serve():
    servers = []

    def start(handler) -> int:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        servers.append(server)
        return server.server_port

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


class _Quiet(BaseHTTPRequestHandler):
    def log_message(self, *args): ...


class _Echo(_Quiet):
    """Answers with the request line's path."""

    def do_GET(self):
        body = self.path.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _events(wait, chunked: bool):
    """An event stream that calls ``wait`` between its two events."""

    class Handler(_Quiet):
        protocol_version = "HTTP/1.1" if chunked else "HTTP/1.0"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for event in (b"data: one\n\n", b"data: two\n\n", b""):
                if event == b"data: two\n\n":
                    wait()
                if chunked:
                    event = b"%x\r\n%s\r\n" % (len(event), event)
                try:
                    self.wfile.write(event)
                    self.wfile.flush()
                except OSError:
                    return
            self.close_connection = True

    return Handler


@pytest.mark.parametrize(
    "name", ["plain.txt", "my notes.txt", "C# notes.txt", "what?.txt", "100%25.txt"]
)
def test_files_open_whatever_their_name(client, serve, tmp_path, name):
    class Files(SimpleHTTPRequestHandler):
        def log_message(self, *args): ...

    (tmp_path / name).write_text("hello")
    port = serve(partial(Files, directory=str(tmp_path)))
    response = client.get(f"/preview/{port}/{quote(name)}")
    assert (response.status_code, response.data) == (200, b"hello")


def test_usual_paths_reach_the_app_unchanged(client, serve):
    port = serve(_Echo)
    for path in ("/@vite/client?v=1", "/a/b;c=1,2/(x)!$&'*+~", "/%E6%97%A5?q=%23"):
        assert client.get(f"/preview/{port}{path}").data.decode() == path


@pytest.mark.parametrize("variable", ["http_proxy", "HTTP_PROXY", "ALL_PROXY"])
def test_a_proxy_is_not_used_for_the_app(client, serve, monkeypatch, variable):
    for name in ("no_proxy", "http_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv(variable, "http://127.0.0.1:9")
    response = client.get(f"/preview/{serve(_Echo)}/x")
    assert (response.status_code, response.data) == (200, b"/x")


@pytest.mark.parametrize("chunked", [True, False])
def test_a_quiet_stream_is_not_cut(client, serve, monkeypatch, chunked):
    monkeypatch.setattr("gptme.server.preview_proxy_api._ANSWER_TIMEOUT", 0.5)
    port = serve(_events(lambda: time.sleep(1.5), chunked))
    assert client.get(f"/preview/{port}/").data == b"data: one\n\ndata: two\n\n"


def test_an_app_that_does_not_answer_is_still_given_up(client, serve, monkeypatch):
    monkeypatch.setattr("gptme.server.preview_proxy_api._ANSWER_TIMEOUT", 0.3)
    release = threading.Event()

    class Hangs(_Quiet):
        def do_GET(self):
            release.wait(10)

    try:
        assert client.get(f"/preview/{serve(Hangs)}/").status_code == 504
    finally:
        release.set()


def test_a_body_that_stays_silent_ends(client, serve, monkeypatch):
    monkeypatch.setattr("gptme.server.preview_proxy_api._BODY_IDLE_TIMEOUT", 0.3)
    release = threading.Event()
    port = serve(_events(lambda: release.wait(10), chunked=True))
    began = time.monotonic()
    try:
        with pytest.raises(Exception, match="timed out"):
            _ = client.get(f"/preview/{port}/").data
    finally:
        release.set()
    assert time.monotonic() - began < 5


@pytest.mark.parametrize("chunked", [True, False])
def test_an_event_is_passed_on_when_it_arrives(client, serve, chunked):
    if not chunked and not hasattr(HTTPResponse, "read1"):
        pytest.skip("needs urllib3 2.3")
    seen = threading.Event()
    waited = []
    port = serve(_events(lambda: waited.append(seen.wait(5)), chunked))
    response = client.get(f"/preview/{port}/", buffered=False)
    body = iter(response.response)
    assert next(body) == b"data: one\n\n"
    seen.set()
    assert b"".join(body) == b"data: two\n\n"
    assert waited == [True], "the first event came only after the second"


def test_a_compressed_body_without_chunks_is_unpacked(client, serve):
    text = b"line of text\n" * 20_000
    packed = gzip.compress(text)

    class Gzip(_Quiet):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(packed)))
            self.end_headers()
            self.wfile.write(packed)

    response = client.get(f"/preview/{serve(Gzip)}/")
    assert response.data == text
    assert "Content-Encoding" not in response.headers


@pytest.mark.parametrize("status", [200, 204, 304])
@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_an_empty_answer_that_closes_the_connection(client, serve, status, method):
    class Empty(_Quiet):
        def do_GET(self):
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        do_HEAD = do_GET

    response = client.open(f"/preview/{serve(Empty)}/", method=method)
    assert (response.status_code, response.data) == (status, b"")


def test_a_plain_answer_with_an_older_urllib3(client, serve, monkeypatch):
    for cls in HTTPResponse.__mro__:
        if "read1" in vars(cls):
            monkeypatch.delattr(cls, "read1")
    assert client.get(f"/preview/{serve(_Echo)}/x").data == b"/x"
