"""A server token taken from the environment must not reach logs or piped output."""

import logging

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from click.testing import CliRunner

import gptme.server.auth
from gptme.server import cli as server_cli

SECRET = "env-token-4f1c9a7e"


@pytest.fixture(autouse=True)
def fresh_auth_state(monkeypatch):
    monkeypatch.setattr(gptme.server.auth, "_auth_enabled", False)
    monkeypatch.setattr(gptme.server.auth, "_server_token", None)
    monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)


def _serve_output(monkeypatch) -> str:
    class _App:
        def run(self, **kwargs: object) -> None:
            pass

    monkeypatch.setattr(server_cli, "init", lambda *a, **k: None)
    monkeypatch.setattr(server_cli, "init_telemetry", lambda **k: None)
    monkeypatch.setattr(server_cli, "shutdown_telemetry", lambda: None)
    monkeypatch.setattr(server_cli, "load_user_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(server_cli, "init_logging", lambda *a, **k: None)
    monkeypatch.setattr(server_cli, "_install_sigterm_handler", lambda: None)
    monkeypatch.setattr(server_cli, "set_config_from_workspace", lambda *a, **k: None)
    monkeypatch.setattr(server_cli, "write_token_file", lambda *a, **k: None)
    monkeypatch.setattr(server_cli, "remove_token_file", lambda *a, **k: None)
    monkeypatch.setattr("gptme.server.app.create_app", lambda **k: _App())

    result = CliRunner().invoke(server_cli.serve, ["--port", "0", "--tools", "none"])

    assert result.exit_code == 0, result.output
    return result.output


def test_environment_token_is_not_logged_or_printed(monkeypatch, caplog):
    monkeypatch.setenv("GPTME_SERVER_TOKEN", SECRET)
    caplog.set_level(logging.DEBUG)

    output = _serve_output(monkeypatch)

    assert "Authentication is ENABLED (token from environment)" in caplog.text
    assert "Open the UI: http://127.0.0.1:0/" in output
    assert SECRET not in caplog.text
    assert SECRET not in output


def test_generated_token_is_still_shown(monkeypatch, caplog):
    monkeypatch.delenv("GPTME_SERVER_TOKEN", raising=False)
    caplog.set_level(logging.DEBUG)

    output = _serve_output(monkeypatch)

    token = gptme.server.auth.get_server_token()
    assert token
    assert f"Token: {token}" in caplog.text
    assert f"#userToken={token}" in output
