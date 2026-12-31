"""A model that gptme reports as the new default is the one the next start uses."""

from pathlib import Path

import pytest

import gptme.config.user as user_mod
from gptme.config import (
    Config,
    load_user_config,
    reload_config,
    resolve_model_source,
)


def _by_account_setup(_monkeypatch: pytest.MonkeyPatch) -> str:
    from gptme.commands.account import _set_default_model
    from gptme.llm import PROVIDER_DEFAULT_MODELS

    _set_default_model("openrouter")
    return PROVIDER_DEFAULT_MODELS["openrouter"]


def _by_sign_in(monkeypatch: pytest.MonkeyPatch) -> str:
    from gptme.cli.setup import _setup_openai_subscription
    from gptme.llm.models import get_recommended_model

    monkeypatch.setattr("gptme.cli.auth.openai_subscription_login", lambda: None)
    _setup_openai_subscription()
    return f"openai-subscription/{get_recommended_model('openai-subscription')}"


def _by_doctor(monkeypatch: pytest.MonkeyPatch) -> str:
    from click.testing import CliRunner

    from gptme.cli import doctor
    from gptme.llm.models import get_recommended_model

    broken = doctor.CheckResult(
        "Model: Default", doctor.CheckStatus.ERROR, "Provider is not configured"
    )
    summary = {"total": 1, "ok": 0, "warning": 0, "error": 1, "skipped": 0}
    monkeypatch.setattr(
        doctor, "run_diagnostics", lambda *_a, **_k: ([broken], summary)
    )
    monkeypatch.setattr(doctor, "_is_interactive_terminal", lambda: True)
    monkeypatch.setattr(doctor, "_validate_oauth_for_repair", lambda *_a: None)
    monkeypatch.setattr(
        doctor,
        "_subscription_default_candidate",
        lambda _results: "openai-subscription",
    )
    result = CliRunner().invoke(doctor.main, ["--fix"], input="y\n")
    assert "cannot replace" not in result.output
    return f"openai-subscription/{get_recommended_model('openai-subscription')}"


def _by_server(monkeypatch: pytest.MonkeyPatch) -> str:
    pytest.importorskip("flask")
    from gptme.server.api_v2 import _persist_default_model

    monkeypatch.setattr("gptme.server.api_v2._apply_default_model", lambda _model: True)
    _persist_default_model("openai/gpt-5")
    return "openai/gpt-5"


def _by_local_model(monkeypatch: pytest.MonkeyPatch) -> str:
    from gptme.cli import setup
    from gptme.llm.local_discovery import DiscoveryResult, LocalProviderCandidate

    monkeypatch.setattr(setup, "context_window_problem", lambda *_a: None)
    server = LocalProviderCandidate(
        name="ollama",
        display_name="Ollama",
        base_url="http://127.0.0.1:11434/v1",
        hint="ollama serve",
    )
    assert setup._setup_local_provider(
        DiscoveryResult(candidate=server, status="up", reason="ok", models=("m",))
    )
    return "ollama/m"


OLD_DEFAULT = '[models]\ndefault = "anthropic/claude-old"\n'
OLD_ENV = '[env]\nMODEL = "anthropic/claude-old"\n'


@pytest.mark.parametrize(
    "save",
    [_by_account_setup, _by_sign_in, _by_doctor, _by_server, _by_local_model],
)
@pytest.mark.parametrize(
    ("main", "local"),
    [
        ("", None),
        (OLD_DEFAULT, None),
        (OLD_ENV, None),
        ("", OLD_DEFAULT),
        (OLD_DEFAULT, OLD_DEFAULT),
        ("", OLD_ENV),
        (OLD_DEFAULT, OLD_ENV),
    ],
    ids=[
        "empty",
        "main-default",
        "main-env",
        "local-default",
        "both-default",
        "local-env",
        "main-default-local-env",
    ],
)
def test_reported_default_is_used_by_the_next_start(
    monkeypatch, save, main: str, local: str | None
):
    for var in ("MODEL", "GPTME_MODEL"):
        monkeypatch.delenv(var, raising=False)
    main_path = Path(user_mod.config_path)
    main_path.parent.mkdir(parents=True, exist_ok=True)
    main_path.write_text(main, encoding="utf-8")
    local_path = main_path.with_name("config.local.toml")
    if local is not None:
        local_path.write_text(local, encoding="utf-8")

    reload_config()  # start with these files, as a new process does

    model = save(monkeypatch)

    config = Config(user=load_user_config())
    resolved = resolve_model_source(config, None, None)
    assert resolved is not None
    assert resolved[0] == model
    # Nobody gets a second config file they did not have.
    assert local_path.exists() == (local is not None)
