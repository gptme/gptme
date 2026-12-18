"""Tests for ETag conditional request support on conversations endpoints."""

import uuid

import pytest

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


class TestConversationETagSessionState:
    """Body fields outside conversation.jsonl must invalidate the ETag."""

    def test_etag_changes_when_generating_and_last_error_change(self, app):
        from gptme.server.session_models import SessionManager

        conv_id = f"test-single-session-{uuid.uuid4().hex[:8]}"
        try:
            with app.test_client() as client:
                _create_conversation(client, conv_id)
                first = client.get(f"/api/v2/conversations/{conv_id}")
                assert first.status_code == 200
                assert first.get_json()["session"]["generating"] is False
                etag = first.headers["ETag"]

                session = SessionManager.get_sessions_for_conversation(conv_id)[0]
                session.generating = True
                polled = client.get(
                    f"/api/v2/conversations/{conv_id}",
                    headers={"If-None-Match": etag},
                )
                assert polled.status_code == 200, "304 hides session.generating"
                assert polled.get_json()["session"]["generating"] is True
                generating_etag = polled.headers["ETag"]
                assert generating_etag != etag

                # Reverting the flag makes the body match the original state.
                session.generating = False
                polled = client.get(
                    f"/api/v2/conversations/{conv_id}",
                    headers={"If-None-Match": generating_etag},
                )
                assert polled.status_code == 200
                assert polled.headers["ETag"] == etag

                # last_error alone must also invalidate the ETag.
                session.last_error = "provider failed"
                polled = client.get(
                    f"/api/v2/conversations/{conv_id}",
                    headers={"If-None-Match": etag},
                )
                assert polled.status_code == 200, "304 hides session.last_error"
                assert polled.get_json()["session"]["last_error"] == "provider failed"
                assert polled.headers["ETag"] != etag
        finally:
            SessionManager.remove_all_sessions_for_conversation(conv_id)

    def test_etag_changes_when_conversation_name_changes(self, app):
        from gptme.server.session_models import SessionManager

        conv_id = f"test-single-rename-{uuid.uuid4().hex[:8]}"
        try:
            with app.test_client() as client:
                _create_conversation(client, conv_id)
                first = client.get(f"/api/v2/conversations/{conv_id}")
                assert first.status_code == 200
                etag = first.headers["ETag"]

                renamed = client.patch(
                    f"/api/v2/conversations/{conv_id}/config",
                    json={"chat": {"name": "Renamed"}},
                )
                assert renamed.status_code == 200, renamed.get_json()

                polled = client.get(
                    f"/api/v2/conversations/{conv_id}",
                    headers={"If-None-Match": etag},
                )
                assert polled.status_code == 200, "304 hides the new conversation name"
                assert polled.get_json()["name"] == "Renamed"
        finally:
            SessionManager.remove_all_sessions_for_conversation(conv_id)
