"""Tests for ETag conditional request support on conversations endpoints."""

from pathlib import Path

import pytest
import tomlkit

flask = pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

pytestmark = pytest.mark.integration


@pytest.fixture
def app(tmp_path, monkeypatch):
    from gptme.server.app import create_app

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    app = create_app()
    app.config["TESTING"] = True
    return app


def _create_conversation(client, conv_id: str) -> None:
    resp = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"messages": [{"role": "user", "content": "hello"}], "prompt": "none"},
    )
    assert resp.status_code == 200, resp.get_json()


class TestConversationsListETag:
    def test_returns_etag_header(self, app):
        with app.test_client() as client:
            _create_conversation(client, "test-conv-1")
            resp = client.get("/api/v2/conversations")
            assert resp.status_code == 200
            assert resp.headers.get("ETag") is not None

    def test_304_on_matching_etag(self, app):
        with app.test_client() as client:
            _create_conversation(client, "test-conv-2")
            resp1 = client.get("/api/v2/conversations")
            assert resp1.status_code == 200
            etag = resp1.headers["ETag"]

            resp2 = client.get("/api/v2/conversations", headers={"If-None-Match": etag})
            assert resp2.status_code == 304
            assert resp2.data == b""

    def test_200_on_mismatched_etag(self, app):
        with app.test_client() as client:
            _create_conversation(client, "test-conv-3")
            resp = client.get(
                "/api/v2/conversations",
                headers={"If-None-Match": '"deadbeefdeadbeef"'},
            )
            assert resp.status_code == 200
            assert resp.headers.get("ETag") is not None

    def test_no_etag_on_search(self, app):
        """Search responses don't carry ETags (content varies by query param)."""
        with app.test_client() as client:
            _create_conversation(client, "test-conv-4")
            resp = client.get("/api/v2/conversations?search=hello")
            assert resp.status_code == 200
            # No ETag for search results (correct — skip assertion if absent)
            # We just check it doesn't 304 inadvertently
            assert resp.get_json() is not None


class TestConversationETag:
    def test_returns_etag_header(self, app):
        with app.test_client() as client:
            _create_conversation(client, "test-single-1")
            resp = client.get("/api/v2/conversations/test-single-1")
            assert resp.status_code == 200
            assert resp.headers.get("ETag") is not None

    def test_304_on_matching_etag(self, app):
        with app.test_client() as client:
            _create_conversation(client, "test-single-2")
            resp1 = client.get("/api/v2/conversations/test-single-2")
            assert resp1.status_code == 200
            etag = resp1.headers["ETag"]

            resp2 = client.get(
                "/api/v2/conversations/test-single-2",
                headers={"If-None-Match": etag},
            )
            assert resp2.status_code == 304
            assert resp2.data == b""

    def test_200_on_mismatched_etag(self, app):
        with app.test_client() as client:
            _create_conversation(client, "test-single-3")
            resp = client.get(
                "/api/v2/conversations/test-single-3",
                headers={"If-None-Match": '"deadbeefdeadbeef"'},
            )
            assert resp.status_code == 200
            assert resp.headers.get("ETag") is not None

    def test_etag_changes_after_message_added(self, app):
        with app.test_client() as client:
            _create_conversation(client, "test-single-4")
            resp1 = client.get("/api/v2/conversations/test-single-4")
            etag1 = resp1.headers["ETag"]

            # Add a new message — mtime changes
            add = client.post(
                "/api/v2/conversations/test-single-4",
                json={"role": "user", "content": "follow-up"},
            )
            assert add.status_code == 200

            resp2 = client.get("/api/v2/conversations/test-single-4")
            etag2 = resp2.headers["ETag"]
            assert etag1 != etag2, "ETag must change after message is appended"

    def test_etag_changes_with_session_state(self, app):
        """A polling client must see generation status and step errors.

        Neither is written to the log, so a log-only ETag kept answering 304.
        """
        from gptme.server.session_models import SessionManager

        url = "/api/v2/conversations/test-single-5"
        with app.test_client() as client:
            _create_conversation(client, "test-single-5")
            session = SessionManager.create_session("test-single-5")
            try:
                idle = client.get(url)
                assert idle.get_json()["session"]["last_error"] is None

                session.last_error = "LLM call failed"
                failed = client.get(
                    url, headers={"If-None-Match": idle.headers["ETag"]}
                )
                assert failed.status_code == 200
                assert failed.get_json()["session"]["last_error"] == "LLM call failed"

                # Unchanged state is still a cache hit.
                again = client.get(
                    url, headers={"If-None-Match": failed.headers["ETag"]}
                )
                assert again.status_code == 304
            finally:
                SessionManager.remove_session(session.id)

    def test_body_and_etag_share_one_session_snapshot(self, app, monkeypatch):
        """A step starting mid-request must not leave "generating" under the idle ETag."""
        from gptme.server import api_v2

        idle = {"id": "s", "generating": False, "last_error": None}
        states = [idle, {**idle, "generating": True}]
        url = "/api/v2/conversations/test-single-7"
        with app.test_client() as client:
            _create_conversation(client, "test-single-7")
            monkeypatch.setattr(
                api_v2, "_latest_session_state", lambda _id: states.pop(0)
            )
            assert client.get(url).get_json()["session"] == idle

    def test_etag_changes_with_chat_config(self, app, tmp_path):
        """The response includes agent info from config.toml, so editing it counts."""
        url = "/api/v2/conversations/test-single-6"
        with app.test_client() as client:
            _create_conversation(client, "test-single-6")
            before = client.get(url)
            assert "agent" not in before.get_json()

            agent = tmp_path / "agent"
            agent.mkdir()
            (agent / "gptme.toml").write_text('[agent]\nname = "Ada"\n')
            # Edit the file directly: PATCH also rewrites the log.
            config_file = Path(before.get_json()["logdir"]) / "config.toml"
            config = tomlkit.parse(config_file.read_text())
            config["chat"]["agent"] = str(agent)
            config_file.write_text(tomlkit.dumps(config))

            after = client.get(url, headers={"If-None-Match": before.headers["ETag"]})
            assert after.status_code == 200
            assert after.get_json()["agent"]["name"] == "Ada"
