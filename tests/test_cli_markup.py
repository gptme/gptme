"""Tests that CLI output escapes dynamic text before passing it to Rich markup."""

from __future__ import annotations

import io
import sys
from typing import TYPE_CHECKING

import pytest
from rich.console import Console

import gptme.cli.conversation_picker as picker_mod
import gptme.cli.onboard as onboard_mod
import gptme.cli.setup as setup_mod

if TYPE_CHECKING:
    from pathlib import Path


def _recording_console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, force_terminal=False, width=200), buf


def test_conversation_picker_fallback_preserves_brackets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    logs = tmp_path / "logs"
    logs.mkdir()
    conv_name = "fix-[/usr]-[bold]tag"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    monkeypatch.setitem(sys.modules, "pick", None)
    monkeypatch.setattr("builtins.input", lambda _: "0")
    monkeypatch.setattr(
        "gptme.logmanager.get_user_conversations",
        lambda: [SimpleNamespace(id="c1", name=conv_name, modified=0.0, messages=1)],
    )

    console, buf = _recording_console()
    import gptme.util

    monkeypatch.setattr(gptme.util, "console", console)

    picker_mod.pick_log()

    output = buf.getvalue()
    assert conv_name in output


def test_onboard_backup_and_refuse_escape_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(onboard_mod, "console", console)

    bad_dir = tmp_path / "cfg[/usr]"
    bad_dir.mkdir(parents=True)
    corrupt = bad_dir / "config.toml"
    corrupt.write_text("not = [valid toml", encoding="utf-8")

    onboard_mod._back_up_corrupt_configs([corrupt])
    onboard_mod._refuse_non_table_models(corrupt, shadows_main=False)

    output = buf.getvalue()
    assert "cfg[/usr]" in output
    assert "Moved corrupt config to:" in output
    assert "sets `models` to a value that is not a table." in output


def test_onboard_create_config_escapes_model_and_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(onboard_mod, "console", console)

    conf_dir = tmp_path / "dir[/cfg]"
    conf_dir.mkdir(parents=True)
    conf_path = conf_dir / "config.toml"

    monkeypatch.setattr(onboard_mod, "config_path", str(conf_path))
    monkeypatch.setattr(
        onboard_mod,
        "get_user_config_paths",
        lambda: (conf_path, conf_dir / "local.toml"),
    )
    monkeypatch.setattr(
        onboard_mod, "_current_default_model", lambda: ("openai/model[/old]", False)
    )
    monkeypatch.setattr(onboard_mod, "_config_sets_non_table_models", lambda _p: False)
    monkeypatch.setattr(onboard_mod.Confirm, "get_input", lambda *_a, **_kw: "y")
    monkeypatch.setattr(onboard_mod, "set_config_value", lambda *_a, **_kw: None)

    result = onboard_mod._create_config("openai", "openai/model[/new]")

    assert result == conf_path
    output = buf.getvalue()
    assert "openai/model[/old]" in output
    assert str(conf_path) in output


@pytest.mark.parametrize("is_valid", [True, False])
def test_onboard_wizard_escapes_provider_error(
    monkeypatch: pytest.MonkeyPatch, is_valid: bool
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(onboard_mod, "console", console)
    monkeypatch.setattr(
        onboard_mod, "_detect_providers", lambda: {"openai": (True, "env")}
    )
    monkeypatch.setattr(onboard_mod, "_show_provider_status", lambda _p: None)
    monkeypatch.setattr(onboard_mod, "_select_provider", lambda _p: "openai")
    monkeypatch.setattr(
        onboard_mod, "_test_provider", lambda _p: (is_valid, "bad [/err] detail")
    )
    monkeypatch.setattr(onboard_mod.Confirm, "ask", lambda *_a, **_kw: False)
    monkeypatch.setattr(onboard_mod, "_get_default_model", lambda _p: "openai/gpt-4o")
    monkeypatch.setattr(onboard_mod.Prompt, "ask", lambda *_a, **_kw: "openai/gpt-4o")
    monkeypatch.setattr(onboard_mod, "_create_config", lambda *_a, **_kw: None)

    rc = onboard_mod._run_wizard(check_only=False)

    assert rc == 1
    assert "bad [/err] detail" in buf.getvalue()


def test_setup_show_user_config_status_escapes_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    monkeypatch.setattr(
        setup_mod,
        "get_default_model",
        lambda: (_ for _ in ()).throw(RuntimeError("model [/err]")),
    )
    monkeypatch.setattr(setup_mod, "list_available_providers", lambda: [])
    monkeypatch.setattr(
        setup_mod,
        "ask_for_api_key",
        lambda: (_ for _ in ()).throw(RuntimeError("apikey [/err]")),
    )
    # First Confirm.ask ("set up an API key") -> True, second ("extra features") -> False
    answers = iter([True, False])
    monkeypatch.setattr(setup_mod.Confirm, "ask", lambda *_a, **_kw: next(answers))

    setup_mod._show_user_config_status()

    output = buf.getvalue()
    assert "model [/err]" in output
    assert "apikey [/err]" in output


def test_setup_project_escapes_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)

    proj = tmp_path / "proj[/dir]"
    proj.mkdir(parents=True)
    monkeypatch.chdir(proj)
    monkeypatch.setattr(setup_mod.Confirm, "ask", lambda *_a, **_kw: True)

    setup_mod._setup_project()

    output = buf.getvalue()
    assert str(proj / "gptme.toml") in output


def test_setup_prompt_api_key_escapes_validation_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    monkeypatch.setattr(setup_mod.Prompt, "ask", lambda *_a, **_kw: "sk-test")
    monkeypatch.setattr(
        setup_mod,
        "get_model_from_api_key",
        lambda _k: ("sk-test", "openai", "OPENAI_API_KEY"),
    )
    results = iter(
        [
            (False, "invalid [/key] error"),
            (True, "warn [/key] detail"),
        ]
    )
    monkeypatch.setattr(
        "gptme.llm.validate.validate_api_key", lambda *_a, **_kw: next(results)
    )

    result = setup_mod._prompt_api_key()

    assert result == ("sk-test", "openai", "OPENAI_API_KEY")
    output = buf.getvalue()
    assert "invalid [/key] error" in output
    assert "warn [/key] detail" in output


def test_setup_openrouter_oauth_escapes_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    monkeypatch.setattr("gptme.util.headless.is_headless", lambda: True)
    monkeypatch.setattr(
        "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
        lambda: (_ for _ in ()).throw(RuntimeError("oauth [/err]")),
    )

    with pytest.raises(RuntimeError, match="oauth"):
        setup_mod._setup_openrouter_oauth()

    assert "oauth [/err]" in buf.getvalue()


def test_setup_show_user_config_status_escapes_provider_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    monkeypatch.setattr(
        setup_mod,
        "get_default_model",
        lambda: SimpleNamespace(
            full="prov[/x]/model[/y]",
            provider="prov[/x]",
            context=8192,
            supports_streaming=True,
            supports_vision=False,
        ),
    )
    monkeypatch.setattr(setup_mod, "list_available_providers", lambda: [])
    monkeypatch.setattr(
        setup_mod, "ask_for_api_key", lambda: ("custom[/prov]", "sk-123")
    )
    answers = iter([True, False])
    monkeypatch.setattr(setup_mod.Confirm, "ask", lambda *_a, **_kw: next(answers))

    setup_mod._show_user_config_status()

    output = buf.getvalue()
    assert "prov[/x]" in output
    assert "custom[/prov]" in output


def test_setup_configure_extra_features_escapes_config_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    bad_path = tmp_path / "cfg[/dir]" / "config.toml"
    monkeypatch.setattr(setup_mod, "config_path", str(bad_path))
    monkeypatch.setattr(
        setup_mod,
        "get_config",
        lambda: SimpleNamespace(get_env_bool=lambda _k, _d=False: False),
    )
    monkeypatch.setattr(setup_mod.Confirm, "ask", lambda *_a, **_kw: True)
    monkeypatch.setattr(setup_mod, "set_config_value", lambda *_a, **_kw: None)

    setup_mod._configure_extra_features({"GPTME_DING": "Bell sound"})

    assert str(bad_path) in buf.getvalue()


def test_setup_custom_provider_escapes_name_and_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    local_path = tmp_path / "local[/dir]" / "config.local.toml"
    monkeypatch.setattr(
        setup_mod,
        "get_user_config_paths",
        lambda: (tmp_path / "config.toml", local_path),
    )
    monkeypatch.setattr(
        setup_mod,
        "get_config",
        lambda: SimpleNamespace(user=SimpleNamespace(providers=[])),
    )
    # Keep markup in the name without '/', which separates provider/model.
    prompts = iter(["my[bold]prov", "https://example.com/v1", "sk-secret", "m1"])
    monkeypatch.setattr(setup_mod.Prompt, "ask", lambda *_a, **_kw: next(prompts))
    monkeypatch.setattr(setup_mod, "save_provider_config", lambda *_a, **_kw: None)

    name, key = setup_mod._setup_custom_provider()

    assert (name, key) == ("my[bold]prov", "sk-secret")
    output = buf.getvalue()
    assert "my[bold]prov" in output
    assert str(local_path) in output


def test_setup_ask_for_api_key_escapes_provider_and_local_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    local_path = tmp_path / "local[/dir]" / "config.local.toml"
    monkeypatch.setattr(setup_mod, "running_local_servers", lambda _: [])
    monkeypatch.setattr(setup_mod, "_choose_first_run_auth", lambda _: "5")
    monkeypatch.setattr(setup_mod, "_show_api_key_sources", lambda: None)
    monkeypatch.setattr(
        setup_mod,
        "_prompt_api_key",
        lambda: ("sk-key", "prov[/z]", "OPENAI_API_KEY"),
    )
    monkeypatch.setattr(setup_mod, "set_config_value", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        setup_mod,
        "get_user_config_paths",
        lambda: (tmp_path / "config.toml", local_path),
    )

    provider, key = setup_mod.ask_for_api_key()

    assert (provider, key) == ("prov[/z]", "sk-key")
    output = buf.getvalue()
    assert "prov[/z]" in output
    assert str(local_path) in output


def test_setup_local_provider_escapes_model_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.llm.local_discovery import DiscoveryResult, LocalProviderCandidate

    console, buf = _recording_console()
    monkeypatch.setattr(setup_mod, "console", console)
    monkeypatch.setattr(setup_mod, "save_default_model", lambda _: None)
    monkeypatch.setattr(
        setup_mod, "save_discovered_provider", lambda _, model: f"lmstudio/{model}"
    )
    monkeypatch.setattr(
        setup_mod, "context_window_problem", lambda _, model: f"{model} is too small"
    )
    candidate = LocalProviderCandidate("lmstudio", "LM Studio", "http://x/v1", "")
    found = DiscoveryResult(candidate, "up", "", models=("a[/q4]", "b[bold]"))

    monkeypatch.setattr(setup_mod.Prompt, "ask", lambda *_a, **_kw: "1")
    setup_mod._choose_first_run_auth([found])
    assert "LM Studio (local) — a[/q4], b[bold] (running" in buf.getvalue()

    answers = iter(["1", "anyway"])
    monkeypatch.setattr(setup_mod.Prompt, "ask", lambda *_a, **_kw: next(answers))
    assert setup_mod._setup_local_provider(found) == ("lmstudio", "")
    output = buf.getvalue()
    assert "1. a[/q4]\n  2. b[bold]\n" in output
    assert "a[/q4] is too small" in output
    assert "connected (lmstudio/a[/q4])" in output


def test_start_shows_a_custom_model_name_with_brackets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from gptme import init as init_mod

    console, buf = _recording_console()
    monkeypatch.setattr(init_mod, "console", console)
    monkeypatch.setattr(init_mod, "is_custom_provider", lambda name: name == "lmstudio")
    monkeypatch.setattr(init_mod, "init_llm", lambda _: None)
    monkeypatch.setattr(
        init_mod, "get_model", lambda name: SimpleNamespace(model=name, provider="x")
    )
    monkeypatch.setattr(init_mod, "_record_selection_trace", lambda *_: None)
    monkeypatch.setattr(init_mod, "set_default_model", lambda _: None)
    monkeypatch.delenv("GPTME_CONTEXT_LENGTH", raising=False)

    init_mod.init_model("lmstudio/a[/q4]")

    assert "Using model: lmstudio/a[/q4]" in buf.getvalue()


def test_onboard_provider_status_and_select_escape_provider_and_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(onboard_mod, "console", console)
    providers: dict[str, tuple[bool, str | None]] = {
        "custom[/p]": (True, "key[/preview]")
    }

    onboard_mod._show_provider_status(providers)
    monkeypatch.setattr(onboard_mod.Prompt, "ask", lambda *_a, **_kw: "1")
    selected = onboard_mod._select_provider(providers)

    assert selected == "custom[/p]"
    output = buf.getvalue()
    assert "custom[/p]" in output
    assert "key[/preview]" in output


def test_onboard_wizard_escapes_selected_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, buf = _recording_console()
    monkeypatch.setattr(onboard_mod, "console", console)
    provider = "custom[bold]"
    monkeypatch.setattr(
        onboard_mod, "_detect_providers", lambda: {provider: (True, "env")}
    )
    monkeypatch.setattr(onboard_mod, "_show_provider_status", lambda _p: None)
    monkeypatch.setattr(onboard_mod, "_select_provider", lambda _p: provider)
    monkeypatch.setattr(onboard_mod, "_test_provider", lambda _p: (True, ""))
    monkeypatch.setattr(onboard_mod, "_get_default_model", lambda _p: "")
    # First invalid model triggers the error message with selected; second succeeds
    models = iter(["wrong/model", f"{provider}/m1"])
    monkeypatch.setattr(onboard_mod.Prompt, "ask", lambda *_a, **_kw: next(models))
    monkeypatch.setattr(
        onboard_mod, "_create_config", lambda *_a, **_kw: tmp_path / "config.toml"
    )

    rc = onboard_mod._run_wizard(check_only=False)

    assert rc == 0
    output = buf.getvalue()
    assert f"Selected: {provider}" in output
    assert f"Testing {provider} connectivity" in output
    assert f"Successfully connected to {provider}" in output
    assert f"Model must start with {provider}/" in output
