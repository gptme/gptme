"""Tests for the models-related gptme-util CLI commands."""

import json
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.config import ProviderConfig
from gptme.llm import PROVIDER_DEFAULT_MODELS, llm_openai
from gptme.llm.models import ModelMeta, ProviderPlugin
from gptme.llm.models.recommended import RECOMMENDED_MODELS


class TestModelsTest:
    """Tests for 'models test' command."""

    def test_help(self):
        """Test that help text is shown."""
        runner = CliRunner()
        result = runner.invoke(main, ["models", "test", "--help"])
        assert result.exit_code == 0
        assert "Test connectivity to a model" in result.output
        assert "MODEL_NAME" in result.output

    def test_unknown_model(self):
        """Test error on unrecognized model/provider."""
        with patch(
            "gptme.llm.get_provider_from_model",
            side_effect=ValueError("Unknown provider: fake"),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["models", "test", "fake/model"])
        assert result.exit_code == 1
        assert "Unknown model or provider" in result.output
        assert "gptme-util models list" in result.output

    def test_missing_api_key(self):
        """Test error when API key is not configured."""
        mock_config = Mock()
        mock_config.get_env.return_value = None
        with (
            patch("gptme.llm.get_provider_from_model", return_value="anthropic"),
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch("gptme.credentials.get_stored_api_key", return_value=None),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main, ["models", "test", "anthropic/claude-haiku-4-5"]
            )
        assert result.exit_code == 1
        assert "ANTHROPIC_API_KEY" in result.output
        assert "not set" in result.output or "not configured" in result.output

    def test_missing_api_key_json(self):
        """Test --json output when API key is missing."""
        mock_config = Mock()
        mock_config.get_env.return_value = None
        with (
            patch("gptme.llm.get_provider_from_model", return_value="anthropic"),
            patch("gptme.cli.util.get_config", return_value=mock_config),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main, ["models", "test", "anthropic/claude-haiku-4-5", "--json"]
            )
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert data["success"] is False
        assert "ANTHROPIC_API_KEY" in data["error"]

    def test_successful_call(self):
        """Test successful model test call."""
        mock_config = Mock()
        mock_config.get_env.return_value = "sk-ant-test-key"
        with (
            patch("gptme.llm.get_provider_from_model", return_value="anthropic"),
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch("gptme.llm.init_llm"),
            patch(
                "gptme.llm._chat_complete",
                return_value=("OK", {"model": "claude-haiku-4-5"}),
            ) as mock_complete,
        ):
            runner = CliRunner()
            result = runner.invoke(
                main, ["models", "test", "anthropic/claude-haiku-4-5"]
            )

        assert result.exit_code == 0, result.output
        assert "✅" in result.output
        assert "working correctly" in result.output
        call_args = mock_complete.call_args
        messages = call_args[0][0]
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        # Room for a model that thinks before it answers
        assert call_args[1]["max_tokens"] >= 1024

    def test_successful_call_json(self):
        """Test --json output on successful call."""
        mock_config = Mock()
        mock_config.get_env.return_value = "sk-ant-test-key"
        with (
            patch("gptme.llm.get_provider_from_model", return_value="anthropic"),
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch("gptme.llm.init_llm"),
            patch("gptme.llm._chat_complete", return_value=("OK", {})),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main, ["models", "test", "anthropic/claude-haiku-4-5", "--json"]
            )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["success"] is True
        assert data["model"] == "anthropic/claude-haiku-4-5"
        assert data["provider"] == "anthropic"
        assert "latency_ms" in data
        assert data["response"] == "OK"

    def test_api_failure(self):
        """Test error output when API call fails."""
        mock_config = Mock()
        mock_config.get_env.return_value = "sk-ant-expired"
        with (
            patch("gptme.llm.get_provider_from_model", return_value="anthropic"),
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch("gptme.llm.init_llm"),
            patch(
                "gptme.llm._chat_complete",
                side_effect=Exception("Error code: 401 - Unauthorized"),
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                main, ["models", "test", "anthropic/claude-haiku-4-5"]
            )
        assert result.exit_code == 1
        assert "Request failed" in result.output
        assert "Common causes" in result.output

    def test_bare_provider_resolves_default(self):
        """Test that a bare provider name resolves to a default model."""
        mock_config = Mock()
        mock_config.get_env.side_effect = lambda k: (
            "sk-test" if k == "ANTHROPIC_API_KEY" else None
        )
        with (
            patch("gptme.llm.get_provider_from_model", return_value="anthropic"),
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch("gptme.llm.init_llm"),
            patch("gptme.llm._chat_complete", return_value=("OK", {})),
        ):
            runner = CliRunner()
            result = runner.invoke(main, ["models", "test", "anthropic"])
        assert result.exit_code == 0, result.output
        assert "Using default model for anthropic" in result.output
        assert PROVIDER_DEFAULT_MODELS["anthropic"] in result.output

    def test_no_model_uses_the_anthropic_default(self):
        """Without a model or MODEL, the shared Anthropic default is tested."""
        mock_config = Mock()
        mock_config.get_env.side_effect = lambda k: (
            "sk-test" if k == "ANTHROPIC_API_KEY" else None
        )
        mock_config.user.models.default = None
        with (
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch(
                "gptme.llm.list_available_providers",
                return_value=[("anthropic", "ANTHROPIC_API_KEY")],
            ),
            patch("gptme.llm.init_llm"),
            patch("gptme.llm._chat_complete", return_value=("OK", {})) as complete,
        ):
            result = CliRunner().invoke(main, ["models", "test"])
        assert result.exit_code == 0, result.output
        default = PROVIDER_DEFAULT_MODELS["anthropic"]
        assert f"No model specified, using: {default}" in result.output
        assert complete.call_args[0][1] == default

    @pytest.mark.parametrize(
        ("saved", "available", "expected"),
        [
            # Only an OpenRouter key is set: not a test of Anthropic.
            (None, "openrouter", PROVIDER_DEFAULT_MODELS["openrouter"]),
            # A sign-in has no entry in PROVIDER_DEFAULT_MODELS.
            (
                None,
                "openai-subscription",
                f"openai-subscription/{RECOMMENDED_MODELS['openai-subscription']}",
            ),
            # [models].default is what a chat uses, whichever key comes first.
            ("groq/some-model", "openrouter", "groq/some-model"),
        ],
    )
    def test_no_model_tests_what_is_set_up(self, saved, available, expected):
        mock_config = Mock()
        mock_config.get_env.side_effect = lambda k: (
            "sk-test" if k.endswith("_API_KEY") else None
        )
        mock_config.user.models.default = saved
        with (
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch(
                "gptme.llm.list_available_providers",
                return_value=[(available, "test")],
            ),
            patch("gptme.llm.init_llm"),
            patch("gptme.llm._chat_complete", return_value=("OK", {})) as complete,
        ):
            result = CliRunner().invoke(main, ["models", "test"])
        assert result.exit_code == 0, result.output
        assert f"No model specified, using: {expected}" in result.output
        assert complete.call_args[0][1] == expected

    @pytest.mark.parametrize("args", [[], ["openrouter"]])
    def test_a_saved_key_counts(self, args):
        """`/account setup` saves the key in credentials.toml, not in a variable."""
        mock_config = Mock()
        mock_config.get_env.return_value = None
        mock_config.user.models.default = None
        mock_config.user.providers = []
        with (
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch(
                "gptme.credentials.get_stored_api_key",
                side_effect={"openrouter": "sk-or-test"}.get,
            ),
            patch(
                "gptme.credentials.list_stored_credentials",
                return_value=[("openrouter", "sk-or-test")],
            ),
            patch("gptme.llm.init_llm"),
            patch("gptme.llm._chat_complete", return_value=("OK", {})) as complete,
        ):
            result = CliRunner().invoke(main, ["models", "test", *args])
        assert result.exit_code == 0, result.output
        assert complete.call_args[0][1] == PROVIDER_DEFAULT_MODELS["openrouter"]
        assert "$OPENROUTER_API_KEY" not in result.output

    @pytest.mark.parametrize("args", [[], ["acme"]])
    def test_a_plugin_provider_is_tested_with_its_first_model(self, args):
        """Whether it is named, or is the only provider with a key."""
        plugin = ProviderPlugin(
            name="acme",
            base_url="https://acme.invalid/v1",
            api_key_env="ACME_API_KEY",
            models=[
                ModelMeta(provider="unknown", model="acme/one", context=1000),
                ModelMeta(provider="unknown", model="acme/two", context=1000),
            ],
        )
        mock_config = Mock()
        mock_config.get_env.return_value = None
        mock_config.user.models.default = None
        mock_config.user.providers = []
        with (
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch(
                "gptme.llm.provider_plugins.discover_provider_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.llm.list_available_providers",
                return_value=[("acme", "ACME_API_KEY")],
            ),
            patch("gptme.llm.init_llm"),
            patch("gptme.llm._chat_complete", return_value=("OK", {})) as complete,
        ):
            result = CliRunner().invoke(main, ["models", "test", *args])
        assert result.exit_code == 0, result.output
        assert complete.call_args[0][1] == "acme/one"

    def test_bare_custom_provider_uses_its_default_model(self):
        mock_config = Mock()
        mock_config.user.providers = [
            ProviderConfig(name="mine", base_url="http://x/v1", default_model="m1")
        ]
        with (
            patch("gptme.cli.util.get_config", return_value=mock_config),
            patch("gptme.llm.get_provider_from_model", return_value="mine"),
            patch("gptme.llm.init_llm"),
            patch("gptme.llm._chat_complete", return_value=("OK", {})) as complete,
        ):
            result = CliRunner().invoke(main, ["models", "test", "mine"])
        assert result.exit_code == 0, result.output
        assert complete.call_args[0][1] == "mine/m1"

    def test_does_not_wait_out_an_outage(self, monkeypatch):
        """A server that was down kept the test retrying for five minutes."""
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(self.path)
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        for name in ("GPTME_TEST_MAX_RETRIES", "GPTME_LLM_MAX_RETRIES"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        # A proxy in the environment must not answer for the server.
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        # Only the waiting is faked: the request and the retry loop are real.
        monkeypatch.setattr(llm_openai, "backoff_wait", lambda *a, **kw: False)
        monkeypatch.setattr(llm_openai, "clients", {})
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            monkeypatch.setenv(
                "OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1"
            )
            result = CliRunner().invoke(main, ["models", "test", "local/m"])
            server.shutdown()

        assert result.exit_code == 1, result.output
        assert "Request failed" in result.output
        assert len(requests) == 2

    @pytest.mark.parametrize("path", ["", "/v1"])
    def test_web_page_is_named(self, monkeypatch, path):
        """A base URL that serves a web page said "'str' object has no attribute"."""
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(self.path)
                body = b"<!doctype html><html><body>Welcome</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        monkeypatch.setattr(llm_openai, "backoff_wait", lambda *a, **kw: False)
        monkeypatch.setattr(llm_openai, "clients", {})
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            monkeypatch.setenv(
                "OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}{path}"
            )
            result = CliRunner().invoke(main, ["models", "test", "local/m"])
            server.shutdown()

        assert result.exit_code == 1, result.output
        assert "with a web page, not a chat reply" in result.output
        assert ("usually ends in /v1" in result.output) == (path == "")
        assert "has no attribute" not in result.output
        # The generic causes (a bad key, a rate limit) would point elsewhere.
        assert "Common causes" not in result.output
        assert len(requests) == 1

    def test_bare_provider_no_default(self):
        """Test that providers without a default model (e.g. azure) give a clear error."""
        runner = CliRunner()
        result = runner.invoke(main, ["models", "test", "azure"])
        assert result.exit_code == 1
        assert "No default model for 'azure'" in result.output
        assert (
            "azure/my-deployment" in result.output or "full model name" in result.output
        )


class TestModelsInfo:
    """Tests for 'models info' command."""

    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["models", "info", "--help"])
        assert result.exit_code == 0
        assert "detailed information about a specific model" in result.output

    @staticmethod
    def _run_models_info(*args: str):
        """Invoke 'gptme-util models info' via CliRunner for separate stdout/stderr capture.

        Uses r.stdout and r.stderr (available since click 8.2) so stdout and stderr are
        independently accessible without spawning a subprocess (which is slow on CI and
        can hit pytest timeouts).
        """
        runner = CliRunner()
        r = runner.invoke(main, ["models", "info", *args])
        result = types.SimpleNamespace(
            returncode=r.exit_code,
            stdout=r.stdout,
            stderr=r.stderr or "",
        )
        return result

    def test_known_model_no_warning(self):
        """A recognized provider/model shows info with no fallback warning."""
        result = self._run_models_info("anthropic/claude-opus-4-7")
        assert result.returncode == 0, result.stderr
        assert "Provider: anthropic" in result.stdout
        assert "Unrecognized provider" not in result.stderr

    def test_unknown_provider_exits_1(self):
        """An unrecognized provider prefix (unknown provider) exits 1.

        The ⚠️ warning goes to stderr and stdout is empty — callers must not
        script on fabricated fallback values from an unknown provider.
        """
        result = self._run_models_info("bogus/model")
        assert result.returncode == 1, result.stdout
        # Warning lands on stderr.
        assert "Unrecognized provider" in result.stderr
        # No model data written to stdout (we exit before printing).
        assert "Model:" not in result.stdout

    def test_unknown_bare_model_exits_1(self):
        """A bare model name not in the registry exits 1 with a clear error."""
        result = self._run_models_info("nonexistent-model-xyz")
        assert result.returncode == 1, result.stdout
        assert "Unknown model" in result.stderr
        assert "nonexistent-model-xyz" in result.stderr
        assert "Model:" not in result.stdout

    def test_unknown_provider_json_exits_1(self):
        """With --json and an unknown provider, exit 1 and no JSON on stdout."""
        result = self._run_models_info("bogus/model", "--json")
        assert result.returncode == 1, result.stdout
        # Warning still on stderr.
        assert "Unrecognized provider" in result.stderr
        # stdout is empty — no fabricated JSON.
        assert result.stdout.strip() == ""

    def test_unknown_provider_json_stays_clean_after_stdout_logging(self):
        """A prior interactive logging setup must not contaminate stderr or stdout."""
        from gptme.init import init_logging
        from gptme.llm.models.resolution import _logged_warnings

        init_logging(verbose=False, stderr=False)
        _logged_warnings.clear()

        result = self._run_models_info("bogus/model", "--json")

        assert result.returncode == 1, result.stdout
        assert "Unrecognized provider" in result.stderr
        assert result.stdout.strip() == ""

    def test_known_provider_unknown_model_id_exits_0(self):
        """A known provider with an unrecognized model ID uses closest-match
        metadata and exits 0 — supports newly-released models not yet in registry."""
        result = self._run_models_info("anthropic/brand-new-model-xyz")
        assert result.returncode == 0, result.stderr
        assert "Provider: anthropic" in result.stdout

    def test_custom_provider_model_exits_0(self):
        """A configured custom provider resolves to provider='unknown' internally
        but is valid — must exit 0 and print model data, not exit 1.

        Stubs both `get_model` (to return a provider='unknown' model object,
        mimicking the internal custom-provider routing value) and
        `get_provider_from_model` (to succeed with a CustomProvider, i.e. the
        provider IS recognized), so the exit-0 path is exercised
        deterministically regardless of environment-level custom config.
        """
        from gptme.llm import CustomProvider
        from gptme.llm.models import get_model as _get_model

        unknown_provider_model = _get_model("nonexistent-xyz")  # provider="unknown"
        with (
            patch(
                "gptme.llm.models.get_model",
                return_value=unknown_provider_model,
            ),
            patch(
                "gptme.llm.get_provider_from_model",
                return_value=CustomProvider("my-custom"),
            ),
        ):
            result = self._run_models_info("my-custom/my-model")
        assert result.returncode == 0, result.stderr
        assert "Unrecognized provider" not in result.stderr
        assert "Provider: unknown" in result.stdout

    def test_bare_custom_provider_name_exits_0(self):
        """A bare model name that IS a configured custom provider (with a
        default_model) resolves to provider='unknown' internally but is valid —
        must exit 0, not be rejected as an unknown bare name."""
        from gptme.llm.models import get_model as _get_model

        unknown_provider_model = _get_model("nonexistent-xyz")  # provider="unknown"
        with (
            patch(
                "gptme.llm.models.get_model",
                return_value=unknown_provider_model,
            ),
            patch("gptme.llm.is_custom_provider", return_value=True),
        ):
            result = self._run_models_info("my-custom")
        assert result.returncode == 0, result.stderr
        assert "Unknown model" not in result.stderr


class TestModelsRecommended:
    """Tests for 'models recommended' (rendered into docs/evals.rst at build time)."""

    def test_table_lists_every_recommended_provider(self):
        from gptme.llm.models import RECOMMENDED_MODELS

        runner = CliRunner()
        result = runner.invoke(main, ["models", "recommended"])
        assert result.exit_code == 0, result.output
        for provider, model in RECOMMENDED_MODELS.items():
            assert f"{provider}/{model}" in result.output

    def test_rst_is_a_grid_table_with_literals(self):
        runner = CliRunner()
        result = runner.invoke(main, ["models", "recommended", "--format", "rst"])
        assert result.exit_code == 0, result.output
        lines = result.output.strip().splitlines()
        assert lines[0].startswith("+-") and lines[2].startswith("+=")
        assert "``anthropic/claude-sonnet-5-5``" in result.output
        # every row has the same width, or Sphinx rejects the table
        assert len({len(line) for line in lines}) == 1

    def test_json(self):
        from gptme.llm.models import RECOMMENDED_MODELS

        runner = CliRunner()
        result = runner.invoke(main, ["models", "recommended", "--format", "json"])
        assert result.exit_code == 0, result.output
        rows = json.loads(result.output)
        assert {row["provider"] for row in rows} == set(RECOMMENDED_MODELS)
        assert all({"provider", "model", "summary_model"} <= set(r) for r in rows)

    def test_markdown(self):
        runner = CliRunner()
        result = runner.invoke(main, ["models", "recommended", "--format", "markdown"])
        assert result.exit_code == 0, result.output
        assert result.output.startswith("| Provider | Recommended model |")
