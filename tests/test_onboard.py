"""Tests for gptme onboard module."""

import os
from unittest.mock import MagicMock, patch

import pytest

from gptme.cli.onboard import (
    _detect_providers,
    _get_default_model,
    _select_provider,
    _show_provider_status,
    _test_provider,
)


def _mock_empty_config():
    """Return a mock config with no API keys or model configured."""
    mock_config = MagicMock()
    mock_config.get_env.return_value = None
    mock_config.chat = None
    return mock_config


class TestDetectProviders:
    """Test provider detection."""

    def test_detect_no_keys(self):
        """Test detection with no API keys set (env or config)."""
        # Clear relevant env vars
        env_vars = [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
        ]
        with patch.dict(os.environ, dict.fromkeys(env_vars, ""), clear=False):
            # Explicitly delete the keys
            for k in env_vars:
                os.environ.pop(k, None)

            # Mock config to return no keys either
            with patch("gptme.config.get_config", return_value=_mock_empty_config()):
                providers = _detect_providers()
                # All should be not configured
                for provider, (has_key, _) in providers.items():
                    if provider in ["openai", "anthropic", "openrouter", "gemini"]:
                        assert not has_key, f"{provider} should not be detected"

    def test_detect_with_env_keys(self):
        """Test detection with API keys set in environment."""
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-test1234567890abcdef"},
            clear=False,
        ):
            providers = _detect_providers()
            has_key, preview = providers.get("openai", (False, None))
            assert has_key, "OpenAI should be detected"
            assert preview is not None
            assert "sk-t" in preview  # First 4 chars
            assert "cdef" in preview  # Last 4 chars

    def test_detect_with_config_keys(self):
        """Test detection finds API keys in config file."""
        env_vars = ["ANTHROPIC_API_KEY"]
        with patch.dict(os.environ, dict.fromkeys(env_vars, ""), clear=False):
            for k in env_vars:
                os.environ.pop(k, None)

            # Mock config to return an API key
            mock_config = _mock_empty_config()
            mock_config.get_env.side_effect = lambda key: (
                "sk-ant-test1234567890" if key == "ANTHROPIC_API_KEY" else None
            )
            with patch("gptme.config.get_config", return_value=mock_config):
                providers = _detect_providers()
                has_key, preview = providers.get("anthropic", (False, None))
                assert has_key, "Anthropic should be detected from config"
                assert preview is not None
                assert "(config)" in preview

    @patch("gptme.llm.list_available_providers", return_value=[])
    def test_detect_ignores_model_without_credentials(self, _mock_providers):
        """Setting chat.model or MODEL without credentials does not configure a provider."""
        env_vars = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
        with patch.dict(os.environ, dict.fromkeys(env_vars, ""), clear=False):
            for k in env_vars:
                os.environ.pop(k, None)

            # Mock config with chat.model set but no API key
            mock_config = _mock_empty_config()
            mock_config.get_env.return_value = None
            mock_chat = MagicMock()
            mock_chat.model = "openai/gpt-4o"
            mock_config.chat = mock_chat
            with patch("gptme.config.get_config", return_value=mock_config):
                providers = _detect_providers()
                has_key, preview = providers.get("openai", (False, None))
                assert not has_key, (
                    "OpenAI should not be detected from chat.model alone"
                )
                assert preview is None

            # Mock config with MODEL env var set but no API key
            mock_config = _mock_empty_config()
            mock_config.get_env.side_effect = lambda key: (
                "anthropic/claude-sonnet-4-6" if key == "MODEL" else None
            )
            with patch("gptme.config.get_config", return_value=mock_config):
                providers = _detect_providers()
                has_key, preview = providers.get("anthropic", (False, None))
                assert not has_key, "Anthropic should not be detected from MODEL alone"
                assert preview is None

    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai-subscription", "oauth")],
    )
    def test_detect_with_oauth(self, _mock_providers):
        """Test detection finds subscription providers with OAuth credentials."""
        with patch("gptme.config.get_config", return_value=_mock_empty_config()):
            providers = _detect_providers()

        assert providers["openai-subscription"] == (True, "oauth")

    @patch(
        "gptme.llm.list_available_providers",
        side_effect=ValueError("malformed credentials"),
    )
    def test_detect_preserves_env_fallback_when_oauth_lookup_fails(
        self, _mock_providers
    ):
        """Credential lookup failures do not discard environment detection."""
        with (
            patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "sk-test1234567890abcdef"},
                clear=True,
            ),
            patch("gptme.config.get_config", return_value=_mock_empty_config()),
        ):
            providers = _detect_providers()

        assert providers["openai"][0]

    @patch(
        "gptme.llm.list_available_providers",
        side_effect=OSError("permission denied"),
    )
    def test_oauth_lookup_failure_logs_warning(self, _mock_providers, caplog):
        """OAuth credential lookup failures emit a warning rather than silently passing."""
        import logging

        with (
            caplog.at_level(logging.WARNING, logger="gptme.cli.onboard"),
            patch("gptme.config.get_config", return_value=_mock_empty_config()),
        ):
            _detect_providers()

        messages = " ".join(r.message for r in caplog.records)
        assert "OAuth credential check failed" in messages
        assert "gptme auth" in messages

    @patch(
        "gptme.llm.list_available_providers",
        side_effect=RuntimeError("token file corrupted"),
    )
    def test_unexpected_oauth_lookup_error_propagates(self, _mock_providers):
        """Programming errors in credential enumeration are not swallowed."""
        with (
            patch("gptme.config.get_config", return_value=_mock_empty_config()),
            pytest.raises(RuntimeError, match="token file corrupted"),
        ):
            _detect_providers()


class TestTestProvider:
    """Test provider connectivity testing."""

    def test_unknown_provider(self):
        """Test with unknown provider."""
        is_valid, error = _test_provider("unknown_provider")
        assert not is_valid
        assert "Unknown provider" in error

    def test_missing_key(self):
        """Test with missing API key (env and config)."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            # Mock config to also have no key
            with patch("gptme.config.get_config", return_value=_mock_empty_config()):
                is_valid, error = _test_provider("openai")
                assert not is_valid
                assert "No API key found" in error

    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai-subscription", "oauth")],
    )
    def test_oauth_credentials_found(self, _mock_providers):
        """Subscription credentials are accepted without an API-key validation call."""
        is_valid, message = _test_provider("openai-subscription")

        assert is_valid
        assert "OAuth credentials found" in message

    @patch("gptme.llm.list_available_providers", return_value=[])
    def test_oauth_credentials_missing(self, _mock_providers):
        """Missing subscription credentials give the provider-specific auth command."""
        is_valid, message = _test_provider("openai-subscription")

        assert not is_valid
        assert message == "Not authenticated (run gptme auth openai-subscription)"

    @patch(
        "gptme.llm.list_available_providers",
        side_effect=ValueError("malformed credentials"),
    )
    def test_oauth_lookup_failure_in_test_provider(self, _mock_providers, caplog):
        """Lookup failure is distinct from missing credentials and is logged."""
        import logging

        with caplog.at_level(logging.WARNING, logger="gptme.cli.onboard"):
            is_valid, message = _test_provider("openai-subscription")

        assert not is_valid
        assert "Could not read OAuth credentials" in message
        assert "malformed credentials" in message
        assert "Not authenticated" not in message
        messages = " ".join(r.message for r in caplog.records)
        assert "OAuth credential check failed" in messages
        assert "gptme auth openai-subscription" in messages

    @patch(
        "gptme.llm.list_available_providers",
        side_effect=RuntimeError("token file corrupted"),
    )
    def test_unexpected_oauth_error_in_test_provider_propagates(self, _mock_providers):
        """Programming errors in _test_provider OAuth lookup are not swallowed."""
        with pytest.raises(RuntimeError, match="token file corrupted"):
            _test_provider("openai-subscription")


class TestShowProviderStatus:
    """Test the provider status table."""

    def test_shows_configured_oauth_provider_not_in_builtins(self, capsys):
        """An OAuth provider detected as configured is shown, even though it's
        not in the builtin PROVIDERS list (regression: it was previously
        omitted, so --check could report "1 provider(s) configured" while the
        visible table showed everything as not configured)."""
        providers: dict[str, tuple[bool, str | None]] = {
            "openai-subscription": (True, "oauth")
        }

        _show_provider_status(providers)

        out = capsys.readouterr().out
        assert "openai-subscription" in out
        assert "Configured" in out

    def test_hides_the_offline_mock_provider(self, capsys):
        """`mock` needs no setup, so "Not configured" would mislead."""
        _show_provider_status({})

        out = capsys.readouterr().out
        assert "anthropic" in out
        assert "mock" not in out


class TestGetDefaultModel:
    """Test _get_default_model returns a valid full model string."""

    def test_known_provider_returns_recommended(self):
        """Providers with a builtin recommendation return provider/model."""
        result = _get_default_model("openai")
        assert result.startswith("openai/"), result
        assert "/" in result

    def test_grok_subscription_returns_valid_model(self):
        """grok-subscription has no builtin recommended model; must fall back to
        the first model in the static MODELS dict (e.g. grok-4.6) rather than
        returning the bare provider name, which fails at startup."""
        result = _get_default_model("grok-subscription")
        assert result.startswith("grok-subscription/"), result
        assert result != "grok-subscription", (
            "_get_default_model must never return the bare provider name"
        )

    def test_openai_subscription_returns_valid_model(self):
        """openai-subscription should similarly return a qualified default."""
        result = _get_default_model("openai-subscription")
        assert result.startswith("openai-subscription/"), result
        assert result != "openai-subscription"

    def test_unknown_provider_returns_empty_not_bare_name(self):
        """A provider with no entry in MODELS must return '' not the bare name.

        The bare provider name is not a valid model string (runtime requires
        ``provider/model``).  The caller is responsible for prompting the user.
        """
        result = _get_default_model("unknown-future-provider")
        assert result == "", (
            "_get_default_model must return '' for unknown providers, "
            f"not the bare name; got {result!r}"
        )


class TestModelValidation:
    """Test model string validation used in the wizard input loop."""

    def _is_valid_model(self, model: str, selected: str = "openai") -> bool:
        """Replicate the wizard's partition-based validation predicate."""
        provider, separator, model_name = model.partition("/")
        return bool(
            separator
            and provider == selected
            and model_name
            and not model_name.endswith("/")
        )

    def test_trailing_slash_rejected(self):
        """'openai/' must be rejected — empty model segment after the slash."""
        assert not self._is_valid_model("openai/"), (
            "trailing slash with no model name must not pass validation"
        )

    def test_nested_trailing_slash_rejected(self):
        """'openrouter/deepseek/' must be rejected — empty final component."""
        assert not self._is_valid_model(
            "openrouter/deepseek/", selected="openrouter"
        ), "nested trailing slash must be rejected — empty final component"

    def test_valid_model_accepted(self):
        """'openai/gpt-4o' and similar well-formed strings must pass."""
        assert self._is_valid_model("openai/gpt-4o")
        assert self._is_valid_model("openai/gpt-3.5-turbo")

    def test_nested_model_accepted(self):
        """Nested slash identifiers like openrouter/deepseek/deepseek-v4-pro must pass."""
        assert self._is_valid_model(
            "openrouter/deepseek/deepseek-v4-pro", selected="openrouter"
        ), "OpenRouter nested model identifiers must be accepted"
        assert self._is_valid_model(
            "requesty/openai/gpt-4o-mini", selected="requesty"
        ), "Requesty nested model identifiers must be accepted"

    def test_bare_provider_rejected(self):
        """Bare provider name without a slash must be rejected."""
        assert not self._is_valid_model("openai")

    def test_wrong_provider_rejected(self):
        """A valid model string for the *wrong* provider must be rejected."""
        assert not self._is_valid_model("anthropic/claude-3", selected="openai")

    def test_leading_slash_rejected(self):
        """/gpt-4o (no provider) must be rejected."""
        assert not self._is_valid_model("/gpt-4o")


class TestSelectProvider:
    """Test _select_provider's prompt handling and recommended-model display."""

    def test_no_available_providers_returns_none(self):
        """Nothing has a key: no prompt, no selection."""
        assert _select_provider({}) is None

    def test_number_choice_returns_provider(self, capsys):
        """A numeric answer maps back to the listed provider name."""
        with patch("gptme.cli.onboard.Prompt.ask", return_value="1"):
            result = _select_provider({"openai": (True, "OPENAI_API_KEY")})

        assert result == "openai"
        out = capsys.readouterr().out
        assert "recommended:" in out


class TestServersWithoutKey:
    """A local server and [[providers]] entries are ready by their address."""

    @pytest.fixture
    def config(self, monkeypatch, tmp_path):
        from gptme.config import Config
        from gptme.config.models import ProviderConfig, UserConfig

        for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "MY_KEY"):
            monkeypatch.delenv(name, raising=False)
        config = Config(
            user=UserConfig(
                env={"OPENAI_BASE_URL": "http://127.0.0.1:11434/v1"},
                providers=[
                    ProviderConfig(
                        name="vllm",
                        base_url="http://127.0.0.1:8000/v1",
                        default_model="my-model",
                    ),
                    ProviderConfig(
                        name="nokey",
                        base_url="http://127.0.0.1:8001/v1",
                        api_key_env="MY_KEY",
                    ),
                ],
            )
        )
        monkeypatch.setattr("gptme.config.get_config", lambda: config)
        monkeypatch.setattr("gptme.cli.onboard.get_config", lambda: config)
        monkeypatch.setattr("gptme.llm.list_available_providers", lambda *_: [])
        return config

    def test_detected(self, config):
        providers = _detect_providers()
        assert providers["local"][0]
        assert providers["vllm"][0]
        assert "nokey" not in providers

    def test_accepted_with_its_default_model(self, config):
        assert _test_provider("vllm")[0]
        assert _test_provider("local")[0]
        assert not _test_provider("nokey")[0]
        assert _get_default_model("vllm") == "vllm/my-model"


def test_broken_config_does_not_stop_a_provider_with_a_key(monkeypatch):
    """Setup must get as far as offering to replace the broken file."""

    def broken():
        raise ValueError("invalid TOML")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test1234567890abcdef")
    monkeypatch.setattr("gptme.config.get_config", broken)
    monkeypatch.setattr("gptme.cli.onboard.get_config", broken)
    with patch("gptme.llm.validate.validate_api_key_status") as validate:
        from gptme.llm.validate import ApiKeyValidationStatus

        validate.return_value = (ApiKeyValidationStatus.UNSUPPORTED, "")
        assert _test_provider("openai")[0]
    assert _get_default_model("openai").startswith("openai/")


def test_check_counts_a_key_kept_only_in_home_dotenv(monkeypatch, tmp_path):
    """gptme reads ~/.env, so --check must too (gptme/gptme#7672)."""
    from click.testing import CliRunner

    from gptme.cli.onboard import PROVIDER_ENV_VARS, main
    from gptme.util import env_file

    # Keep the real loader, but exclude the developer's checkout .env and
    # restore all loaded variables, including ones we do not know to clear.
    original_env = os.environ
    original_values = dict(original_env)
    monkeypatch.setattr(os, "environ", original_values.copy())
    monkeypatch.delenv("GPTME_DOTENV_TEST_EXTRA", raising=False)
    monkeypatch.setattr(
        env_file, "__file__", str(tmp_path / "install/gptme/util/env_file.py")
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # Would turn the load into a no-op and the test into a false pass.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    for env_var in PROVIDER_ENV_VARS.values():
        # delenv records the unset state, so teardown also removes the
        # variable the command loads from the file.
        monkeypatch.delenv(env_var, raising=False)
        monkeypatch.delenv(f"GPTME_{env_var}", raising=False)
    # The test session points a local server at OPENAI_BASE_URL, which would
    # count as a configured provider of its own.
    for env_var in ("MODEL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(env_var, raising=False)
        monkeypatch.delenv(f"GPTME_{env_var}", raising=False)
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-made-up\nGPTME_DOTENV_TEST_EXTRA=from-home-test\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(main, ["--check"])

    assert "No provider configured" not in result.output
    assert "1 provider(s) configured" in result.output
    assert result.exit_code == 0
    assert os.environ["GPTME_DOTENV_TEST_EXTRA"] == "from-home-test"
    assert dict(original_env) == original_values


class TestNoProvider:
    """Without a provider, the wizard connects one instead of only saying so."""

    @pytest.fixture
    def run(self, monkeypatch):
        from gptme.cli import onboard

        monkeypatch.setattr(
            onboard, "_detect_providers", lambda: {"openai": (False, None)}
        )

        def _run(ask, *, tty: bool = True, check: bool = False) -> int:
            monkeypatch.setattr(
                "gptme.cli.setup.ask_for_api_key", lambda **_kwargs: ask()
            )
            monkeypatch.setattr("sys.stdin", MagicMock(isatty=lambda: tty))
            return onboard._run_wizard(check_only=check)

        return _run

    @pytest.mark.parametrize(
        ("current", "answer", "saves"),
        [
            (None, None, True),
            ("openrouter/some/model", None, False),
            ("mine/model", True, True),
            ("mine/model", False, False),
            ("mine/model", EOFError(), False),
        ],
    )
    def test_connects_and_saves_a_default_the_next_start_finds(
        self, run, capsys, monkeypatch, current, answer, saves
    ):
        """Without a default model, the next start would not find a custom provider."""
        saved: list[str] = []
        monkeypatch.setattr(
            "gptme.cli.onboard._current_default_model", lambda: (current, False)
        )
        monkeypatch.setattr("gptme.config.save_default_model", saved.append)
        confirm = MagicMock(side_effect=[answer])
        monkeypatch.setattr("gptme.cli.onboard.Confirm.ask", confirm)
        assert run(lambda: ("openrouter", "key")) == 0
        out = capsys.readouterr().out
        assert "Connected to openrouter" in out
        assert "Could not save" not in out
        assert "Option 1" not in out
        # Asked only when another provider's default would be replaced.
        assert confirm.called == (answer is not None)
        assert len(saved) == saves
        assert all(m.startswith("openrouter/") for m in saved)
        # Keeping another provider's default: say how to use the new one.
        assert ("gptme -m openrouter/" in out) == (confirm.called and not saves)

    @pytest.mark.parametrize(
        ("error", "failure"),
        [(EOFError(), None), (RuntimeError("no [luck]"), "Setup failed: no [luck]")],
    )
    def test_leaving_or_failing_shows_the_manual_steps(
        self, run, capsys, error, failure
    ):
        assert run(MagicMock(side_effect=error)) == 1
        out = capsys.readouterr().out
        assert "Option 1" in out
        if failure:
            assert failure in out
        else:
            assert "Setup failed" not in out

    def test_unsaved_default_does_not_ask_to_sign_in_again(
        self, run, capsys, monkeypatch
    ):
        monkeypatch.setattr(
            "gptme.cli.onboard._current_default_model", lambda: (None, False)
        )
        monkeypatch.setattr(
            "gptme.config.save_default_model",
            MagicMock(side_effect=OSError("disk full")),
        )
        assert run(lambda: ("openrouter", "key")) == 0
        out = capsys.readouterr().out
        assert "Connected to openrouter" in out
        assert "disk full" in out
        assert "Option 1" not in out

    @pytest.mark.parametrize("kwargs", [{"tty": False}, {"check": True}])
    def test_never_asks_when_checking_or_piped(self, run, capsys, kwargs):
        ask = MagicMock()
        assert run(ask, **kwargs) == 1
        ask.assert_not_called()
        assert "Option 1" in capsys.readouterr().out
