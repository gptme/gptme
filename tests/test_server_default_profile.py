"""Tests for the --default-profile server option (issue #216).

Verifies that gptme-server injects a profile's system_prompt into new
conversations when the client doesn't supply one — the mechanism that lets the
computer-use Docker container start every session with the structured-first
backend-selection policy.
"""

import random
from contextvars import ContextVar
from pathlib import Path

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

# ---------------------------------------------------------------------------
# Auth disable (all tests in this module use raw create_app() helpers)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _disable_auth(monkeypatch):
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_client(default_profile: str | None = None) -> FlaskClient:
    from gptme.server.app import create_app  # fmt: skip

    app = create_app(default_profile=default_profile)
    app.config["TESTING"] = True
    return app.test_client()


def _put_conversation(
    client: FlaskClient,
    system_prompt: str | None = None,
) -> tuple[int, dict]:
    """PUT a new conversation and return (status_code, response_json)."""
    conv_id = f"test-default-profile-{random.randint(0, 10_000_000)}"
    body: dict = {}
    if system_prompt is not None:
        body["config"] = {"chat": {"system_prompt": system_prompt}}

    resp = client.put(f"/api/v2/conversations/{conv_id}", json=body)
    data = resp.get_json() or {}
    return resp.status_code, data


def _get_messages(client: FlaskClient, conv_id: str) -> list[dict]:
    resp = client.get(f"/api/v2/conversations/{conv_id}")
    assert resp.status_code == 200
    return resp.get_json()["log"]


# ---------------------------------------------------------------------------
# create_app integration
# ---------------------------------------------------------------------------


class TestCreateAppDefaultProfile:
    def test_no_default_profile_sets_no_config_key(self):
        from gptme.server.app import create_app  # fmt: skip

        app = create_app()
        assert "SERVER_DEFAULT_PROFILE" not in app.config

    def test_default_profile_stored_in_config(self):
        from gptme.server.app import create_app  # fmt: skip

        app = create_app(default_profile="computer-use")
        assert app.config["SERVER_DEFAULT_PROFILE"] == "computer-use"

    def test_none_default_profile_not_stored(self):
        from gptme.server.app import create_app  # fmt: skip

        app = create_app(default_profile=None)
        assert "SERVER_DEFAULT_PROFILE" not in app.config


# ---------------------------------------------------------------------------
# Conversation creation — system prompt injection
# ---------------------------------------------------------------------------


class TestDefaultProfileInjectedOnConversationCreate:
    def test_computer_use_profile_system_prompt_injected(self):
        """Server with --default-profile computer-use injects the profile's system
        prompt into new conversations that don't supply one."""
        client = _make_client(default_profile="computer-use")
        conv_id = f"test-cu-profile-{random.randint(0, 10_000_000)}"

        resp = client.put(f"/api/v2/conversations/{conv_id}", json={})
        assert resp.status_code == 200

        messages = _get_messages(client, conv_id)
        system_msgs = [m for m in messages if m.get("role") == "system"]

        # At least one system message should contain the computer-use profile content
        from gptme.profiles import get_profile  # fmt: skip

        profile = get_profile("computer-use")
        assert profile is not None
        assert profile.system_prompt

        found = any(profile.system_prompt in m.get("content", "") for m in system_msgs)
        assert found, (
            "computer-use profile system prompt not found in conversation messages. "
            f"System messages: {[m.get('content', '')[:100] for m in system_msgs]}"
        )

    def test_explicit_system_prompt_takes_precedence(self):
        """When the client supplies a system_prompt, the server default is NOT added."""
        client = _make_client(default_profile="computer-use")
        conv_id = f"test-explicit-sp-{random.randint(0, 10_000_000)}"

        explicit_prompt = "You are a specialized test assistant."
        resp = client.put(
            f"/api/v2/conversations/{conv_id}",
            json={"config": {"chat": {"system_prompt": explicit_prompt}}},
        )
        assert resp.status_code == 200

        messages = _get_messages(client, conv_id)
        system_msgs = [m for m in messages if m.get("role") == "system"]

        from gptme.profiles import get_profile  # fmt: skip

        profile = get_profile("computer-use")
        assert profile and profile.system_prompt

        # The profile's system prompt must NOT appear (explicit prompt took precedence)
        assert not any(
            profile.system_prompt in m.get("content", "") for m in system_msgs
        ), "Profile system prompt should not be injected when client supplies one"

        # The explicit prompt must appear
        assert any(explicit_prompt in m.get("content", "") for m in system_msgs), (
            "Explicit system prompt should be present in conversation messages"
        )

    def test_no_default_profile_injects_nothing_extra(self):
        """Without --default-profile, conversation creation behaves as before."""
        client = _make_client(default_profile=None)
        conv_id = f"test-no-default-{random.randint(0, 10_000_000)}"

        resp = client.put(f"/api/v2/conversations/{conv_id}", json={})
        assert resp.status_code == 200

        messages = _get_messages(client, conv_id)
        from gptme.profiles import get_profile  # fmt: skip

        profile = get_profile("computer-use")
        assert profile and profile.system_prompt

        # The computer-use profile's system prompt must NOT appear
        assert not any(profile.system_prompt in m.get("content", "") for m in messages)

    def test_unknown_profile_name_silently_skipped(self):
        """An unrecognised profile name in --default-profile is skipped gracefully
        rather than causing a 500 on conversation creation."""
        client = _make_client(default_profile="nonexistent-profile-xyz")
        conv_id = f"test-unknown-profile-{random.randint(0, 10_000_000)}"

        resp = client.put(f"/api/v2/conversations/{conv_id}", json={})
        # Must not 500 — unknown profile is silently ignored
        assert resp.status_code == 200

    def test_profile_system_prompt_survives_config_patch(self):
        """Config PATCH must not drop the server default profile's system prompt."""
        client = _make_client(default_profile="computer-use")
        conv_id = f"test-profile-patch-{random.randint(0, 10_000_000)}"

        resp = client.put(f"/api/v2/conversations/{conv_id}", json={})
        assert resp.status_code == 200

        from gptme.profiles import get_profile  # fmt: skip

        profile = get_profile("computer-use")
        assert profile and profile.system_prompt

        patch_resp = client.patch(
            f"/api/v2/conversations/{conv_id}/config",
            json={"chat": {"model": "openai/gpt-4o-mini"}},
        )
        assert patch_resp.status_code == 200

        messages = _get_messages(client, conv_id)
        system_messages = [
            m.get("content", "") for m in messages if m.get("role") == "system"
        ]
        assert system_messages.count(profile.system_prompt) == 1

    def test_profile_system_prompt_durable_across_server_restart(self):
        """System prompt injected from --default-profile must survive a simulated
        server restart (new app instance without --default-profile) followed by a
        PATCH call — i.e., it must be persisted to config.toml on PUT, not only
        held in the live server config."""
        import os  # fmt: skip
        import tempfile  # fmt: skip
        from unittest.mock import patch  # fmt: skip

        from gptme.profiles import get_profile  # fmt: skip
        from gptme.server.app import create_app  # fmt: skip

        profile = get_profile("computer-use")
        assert profile and profile.system_prompt

        conv_id = f"test-restart-durability-{random.randint(0, 10_000_000)}"

        with tempfile.TemporaryDirectory() as tmpdir:
            env_override = {"GPTME_LOGS_HOME": tmpdir}

            # Phase 1 — server WITH --default-profile creates conversation
            with patch.dict(os.environ, env_override):
                app1 = create_app(default_profile="computer-use")
                app1.config["TESTING"] = True
                with app1.test_client() as client1:
                    resp = client1.put(f"/api/v2/conversations/{conv_id}", json={})
                    assert resp.status_code == 200

            # Phase 2 — server WITHOUT --default-profile (simulates restart)
            with patch.dict(os.environ, env_override):
                app2 = create_app(default_profile=None)
                app2.config["TESTING"] = True
                with app2.test_client() as client2:
                    patch_resp = client2.patch(
                        f"/api/v2/conversations/{conv_id}/config",
                        json={"chat": {"model": "openai/gpt-4o-mini"}},
                    )
                    assert patch_resp.status_code == 200

                    messages = _get_messages(client2, conv_id)
                    system_messages = [
                        m.get("content", "")
                        for m in messages
                        if m.get("role") == "system"
                    ]
                    assert system_messages.count(profile.system_prompt) == 1, (
                        "Profile system prompt must survive a server restart without "
                        "--default-profile when it was persisted to config.toml on PUT."
                    )


@pytest.mark.parametrize("system_prompt", [None, "User conversation instructions."])
def test_runtime_fragments_survive_patch_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system_prompt: str | None
) -> None:
    from gptme.config import ChatConfig
    from gptme.profiles import get_profile
    from gptme.util import path_with_tilde

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    main = config_dir / "config.toml"
    main.write_text('[prompt.fragments]\nuser = "User global instructions."\n')
    runtime = config_dir / "config.runtime.toml"
    runtime.write_text(
        '[prompt.fragments]\npreview = "Initial preview instructions."\n'
    )
    original_main = main.read_bytes()
    monkeypatch.setattr("gptme.config.user.config_path", str(main))
    monkeypatch.setattr("gptme.prompts.workspace.config_path", str(main))
    monkeypatch.setattr(
        "gptme.config.core._config_var", ContextVar("test_config", default=None)
    )
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")

    client = _make_client(default_profile="computer-use")
    conv_id = "test-runtime-fragments"
    body: dict = {"prompt": "Custom base instructions."}
    if system_prompt:
        body["config"] = {"chat": {"system_prompt": system_prompt}}
    response = client.put(f"/api/v2/conversations/{conv_id}", json=body)
    assert response.status_code == 200
    profile = get_profile("computer-use")
    assert profile is not None
    conversation_prompt = system_prompt or profile.system_prompt

    def system_content() -> str:
        return "\n\n".join(
            m["content"]
            for m in _get_messages(client, conv_id)
            if m["role"] == "system"
        )

    assert "Custom base instructions." in system_content()
    for _ in range(2):
        content = system_content()
        assert content.count("Initial preview instructions.") == 1
        assert content.count("User global instructions.") == 1
        assert content.count(conversation_prompt) == 1
        response = client.patch(
            f"/api/v2/conversations/{conv_id}/config", json={"chat": {}}
        )
        assert response.status_code == 200

    chat_config = ChatConfig.from_logdir(tmp_path / "logs" / conv_id)
    assert chat_config.system_prompt == conversation_prompt
    assert "preview instructions" not in chat_config.system_prompt

    # A new app plus config regeneration picks up the operator's current file;
    # it does not persist deployment text into the conversation's custom prompt.
    runtime.write_text(
        '[prompt.fragments]\npreview = "Updated preview instructions."\n'
    )
    client = _make_client()
    response = client.patch(
        f"/api/v2/conversations/{conv_id}/config", json={"chat": {}}
    )
    assert response.status_code == 200
    content = system_content()
    assert "Initial preview instructions." not in content
    assert content.count("Updated preview instructions.") == 1
    assert content.count(conversation_prompt) == 1
    assert main.read_bytes() == original_main

    response = client.get("/api/v2/user/config-file")
    assert response.status_code == 200
    data = response.get_json()
    assert data["runtime_config_exists"] is True
    assert data["runtime_is_defaults"] is True
    assert data["runtime_config_path"] == str(path_with_tilde(runtime))
    assert data["write_target"] == str(path_with_tilde(main))
    assert "Updated preview instructions." not in data["content"]


# ---------------------------------------------------------------------------
# entrypoint.sh uses --default-profile computer-use
# ---------------------------------------------------------------------------


class TestDockerEntrypointUsesDefaultProfile:
    def test_entrypoint_passes_default_profile_computer_use(self):
        """entrypoint.sh must pass --default-profile computer-use to the server
        so that Docker computer-use sessions get the structured-first policy."""
        from pathlib import Path

        entrypoint = (
            Path(__file__).parent.parent / "scripts" / "computer_home" / "entrypoint.sh"
        )
        text = entrypoint.read_text()
        assert "--default-profile" in text, (
            "entrypoint.sh must pass --default-profile to gptme-server so the "
            "computer-use Docker container applies the structured-first policy "
            "without requiring the client to set --agent-profile."
        )
        assert "computer-use" in text


# ---------------------------------------------------------------------------
# --default-workspace (gptme/gptme#6133)
# ---------------------------------------------------------------------------


def _workspace_client(default_workspace: Path | None) -> FlaskClient:
    from gptme.server.app import create_app  # fmt: skip

    app = create_app(default_workspace=default_workspace)
    app.config["TESTING"] = True
    return app.test_client()


def _created_workspace(client: FlaskClient, chat: dict | None = None) -> str:
    conv_id = f"test-default-workspace-{random.randint(0, 10_000_000)}"
    body: dict = {"config": {"chat": chat}} if chat is not None else {}
    resp = client.put(f"/api/v2/conversations/{conv_id}", json=body)
    assert resp.status_code == 200, resp.get_json()
    resp = client.get(f"/api/v2/conversations/{conv_id}/config")
    assert resp.status_code == 200, resp.get_json()
    return resp.get_json()["chat"]["workspace"]


class TestDefaultWorkspace:
    def test_no_opt_in_keeps_isolated_log_workspace(self):
        client = _workspace_client(None)
        workspace = _created_workspace(client)
        assert workspace.endswith("/workspace")
        assert client.get("/api/v2").get_json()["default_workspace"] is None

    def test_opt_in_default_applies_when_client_names_none(self, tmp_path):
        (tmp_path / "gptme.toml").write_text('[agent]\nname = "Bob"\n')
        client = _workspace_client(tmp_path)
        assert _created_workspace(client) == str(tmp_path.resolve())
        assert client.get("/api/v2").get_json()["default_workspace"] == {
            "path": str(tmp_path.resolve()),
            "agent_name": "Bob",
        }

    def test_explicit_client_workspace_wins(self, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        default = tmp_path / "default"
        default.mkdir()
        client = _workspace_client(default)
        assert _created_workspace(client, {"workspace": str(other)}) == str(other)
        log_workspace = _created_workspace(client, {"workspace": "@log"})
        assert log_workspace != str(default.resolve())
        assert log_workspace.endswith("/workspace")

    def test_rejects_missing_directory(self, tmp_path):
        with pytest.raises(ValueError, match="not a directory"):
            _workspace_client(tmp_path / "missing")

    def test_invalid_workspace_config_keeps_api_root_alive(self, tmp_path):
        # An operator editing the agent workspace's gptme.toml into invalid
        # TOML while the server runs must not turn /api/v2 into a 500: clients
        # treat that as an unreachable server and lose the whole connection.
        (tmp_path / "gptme.toml").write_text("[agent\nname = 'Bob'\n")
        client = _workspace_client(tmp_path)
        resp = client.get("/api/v2")
        assert resp.status_code == 200, resp.get_data(as_text=True)
        assert resp.get_json()["default_workspace"] == {
            "path": str(tmp_path.resolve()),
            "agent_name": None,
        }


class TestDefaultWorkspaceOnlyAdvertisedToAuthenticatedCallers:
    """/api/v2 answers unauthenticated probes, but the workspace path is not public.

    The WebUI probes /api/v2 before it has a token, so the route cannot require
    auth; the absolute path of the deployment's workspace (and the agent name
    read from its gptme.toml) is still deployment detail, and the WebUI's
    server-info query is authenticated.
    """

    TOKEN = "test-default-workspace-token"

    @pytest.fixture
    def client(self, monkeypatch, tmp_path):
        from gptme.server import auth as auth_mod  # fmt: skip

        monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)
        monkeypatch.setenv("GPTME_SERVER_TOKEN", self.TOKEN)
        monkeypatch.setattr(auth_mod, "_auth_enabled", True)
        monkeypatch.setattr(auth_mod, "_server_token", None)
        (tmp_path / "gptme.toml").write_text('[agent]\nname = "Bob"\n')
        return _workspace_client(tmp_path)

    def test_anonymous_caller_does_not_learn_the_path(self, client):
        resp = client.get("/api/v2")
        assert resp.status_code == 200, resp.get_data(as_text=True)
        body = resp.get_json()
        assert body["default_workspace"] is None
        # Discovery data clients need before authenticating still works.
        version = client.get("/api/v2/version").get_json()
        assert body["api_version"] == version["api_version"]
        assert body["contract_revision"] == version["contract_revision"]

    @pytest.mark.parametrize(
        "headers",
        [
            {},  # the WebUI's probeConnection sends no credentials
            {"Authorization": "Basic dXNlcjpwYXNz"},  # reverse-proxy basic auth
            {"Authorization": "malformed"},
        ],
    )
    def test_anonymous_probe_does_not_log_an_auth_failure(
        self, client, caplog, headers
    ):
        """An expected anonymous probe must not look like a brute-force attempt."""
        with caplog.at_level("WARNING", logger="gptme.server.auth"):
            resp = client.get("/api/v2", headers=headers)
        assert resp.status_code == 200
        assert resp.get_json()["default_workspace"] is None
        assert [r.getMessage() for r in caplog.records] == []

    @pytest.mark.parametrize("headers", [{}, {"Authorization": "Basic dXNlcjpwYXNz"}])
    def test_stale_cookie_probe_is_quiet_but_protected_route_warns(
        self, client, caplog, headers
    ):
        """Browsers retain cookies across a restart that rotates the server token."""
        from gptme.server.auth import AUTH_COOKIE_NAME  # fmt: skip

        client.set_cookie(AUTH_COOKIE_NAME, "previous-server-token", path="/api/")
        with caplog.at_level("WARNING", logger="gptme.server.auth"):
            resp = client.get("/api/v2", headers=headers)
        assert resp.status_code == 200
        assert resp.get_json()["default_workspace"] is None
        assert [r.getMessage() for r in caplog.records] == []

        with caplog.at_level("WARNING", logger="gptme.server.auth"):
            resp = client.get("/api/v2/conversations", headers=headers)
        assert resp.status_code == 401
        assert "Invalid or expired token" in caplog.text

    def test_wrong_token_on_a_probe_still_logs_a_failure(self, client, caplog):
        """Token guessing against /api/v2 must stay visible to log monitoring."""
        with caplog.at_level("WARNING", logger="gptme.server.auth"):
            resp = client.get("/api/v2", headers={"Authorization": "Bearer guess"})
        assert resp.status_code == 200
        assert resp.get_json()["default_workspace"] is None
        assert "Invalid or expired token" in caplog.text

    def test_protected_route_still_logs_a_rejection(self, client, caplog):
        """The quiet probe must not leak into the real decorator."""
        with caplog.at_level("WARNING", logger="gptme.server.auth"):
            assert client.get("/api/v2/conversations").status_code == 401
        assert "Missing authentication credentials" in caplog.text

    def test_authenticated_caller_sees_the_path(self, client, tmp_path):
        resp = client.get("/api/v2", headers={"Authorization": f"Bearer {self.TOKEN}"})
        assert resp.status_code == 200, resp.get_data(as_text=True)
        assert resp.get_json()["default_workspace"] == {
            "path": str(tmp_path.resolve()),
            "agent_name": "Bob",
        }
