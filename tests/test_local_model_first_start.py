"""Tests for first-start local model discovery, saved keyless providers, and Ollama context errors."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
import tomlkit

from gptme.cli.setup import (
    _choose_first_run_auth,
    _setup_local_provider,
    ask_for_api_key,
    set_up_first_provider,
)
from gptme.config import ChatConfig, Config, UserConfig
from gptme.config.models import ProviderConfig
from gptme.config.user import _add_provider_to_doc
from gptme.llm import (
    _waiting_status_message,
    guess_provider_from_config,
    is_context_length_error,
    list_available_providers,
    mark_llm_reply_origin,
)
from gptme.llm.local_discovery import (
    DiscoveryResult,
    LocalProviderCandidate,
    context_window_problem,
    discover_local_providers,
    save_discovered_provider,
)
from gptme.llm.models import ModelMeta, get_model
from gptme.message import Message


@pytest.fixture(autouse=True)
def no_window_check():
    """Setup asks the local server for its window; tests must not reach a real one."""
    with patch("gptme.cli.setup.context_window_problem", return_value=None):
        yield


def _ollama_result(models: tuple[str, ...] = ("qwen3.5:4b",)) -> DiscoveryResult:
    return DiscoveryResult(
        candidate=LocalProviderCandidate(
            name="ollama",
            display_name="Ollama",
            base_url="http://127.0.0.1:11434/v1",
            hint="ollama serve",
        ),
        status="up",
        reason="ok",
        models=models,
    )


def test_choose_first_run_auth_offers_local_first():
    printed: list[str] = []
    with (
        patch(
            "gptme.cli.setup.console.print",
            side_effect=lambda msg, *a, **kw: printed.append(str(msg)),
        ),
        patch("gptme.cli.setup.Prompt.ask", return_value="1") as mock_ask,
    ):
        choice = _choose_first_run_auth([_ollama_result(("qwen3.5:9b", "llama3.1:8b"))])

    assert choice == "1"
    mock_ask.assert_called_once_with(
        "Connection", choices=["1", "2", "3", "4", "5", "6", "7"], default="1"
    )
    menu = "\n".join(printed)
    assert "1. Ollama (local) — qwen3.5:9b, llama3.1:8b" in menu
    assert "2. ChatGPT Plus/Pro subscription" in menu
    assert "7. Custom OpenAI-compatible provider" in menu


def test_choose_first_run_auth_without_local_unchanged():
    with (
        patch("gptme.cli.setup.console.print"),
        patch("gptme.cli.setup.Prompt.ask", return_value="1") as mock_ask,
    ):
        choice = _choose_first_run_auth([])

    assert choice == "1"
    mock_ask.assert_called_once_with(
        "Connection", choices=["1", "2", "3", "4", "5", "6"], default="1"
    )


def test_setup_local_provider_single_model_persists_without_extra_prompt():
    saved_providers: list[ProviderConfig] = []
    saved_models: list[str] = []
    cfg = Config(user=UserConfig())

    with (
        patch("gptme.config.get_config", return_value=cfg),
        patch(
            "gptme.config.save_provider_config",
            side_effect=lambda p, local=False: saved_providers.append(p),
        ),
        patch(
            "gptme.cli.setup.save_default_model",
            side_effect=saved_models.append,
        ),
        patch("gptme.cli.setup.console.print"),
    ):
        done = _setup_local_provider(_ollama_result(("qwen3.5:4b",)))
        assert done is not None
        selected, key = done

    assert selected == "ollama"
    assert key == ""
    assert len(saved_providers) == 1
    assert saved_providers[0].name == "ollama"
    assert saved_providers[0].base_url == "http://127.0.0.1:11434/v1"
    assert saved_providers[0].default_model == "qwen3.5:4b"
    assert saved_models == ["ollama/qwen3.5:4b"]


def test_setup_local_provider_multiple_models_prompts():
    saved_models: list[str] = []
    cfg = Config(user=UserConfig())

    with (
        patch("gptme.config.get_config", return_value=cfg),
        patch("gptme.config.save_provider_config"),
        patch(
            "gptme.cli.setup.save_default_model",
            side_effect=saved_models.append,
        ),
        patch("gptme.cli.setup.Prompt.ask", return_value="2"),
        patch("gptme.cli.setup.console.print"),
    ):
        done = _setup_local_provider(_ollama_result(("qwen3.5:4b", "llama3.1:8b")))
    assert done is not None
    selected, key = done

    assert selected == "ollama"
    assert key == ""
    assert saved_models == ["ollama/llama3.1:8b"]


def test_ask_for_api_key_dispatches_to_local_provider():
    cfg = Config(user=UserConfig())
    with (
        patch("gptme.cli.setup.get_config", return_value=cfg),
        patch("gptme.cli.setup.running_local_servers", return_value=[_ollama_result()]),
        patch("gptme.cli.setup._choose_first_run_auth", return_value="1"),
        patch(
            "gptme.cli.setup._setup_local_provider",
            return_value=("ollama", ""),
        ) as mock_local,
        patch("gptme.cli.setup.console.print"),
    ):
        result = ask_for_api_key()

    assert result == ("ollama", "")
    mock_local.assert_called_once()


def test_list_and_guess_include_saved_keyless_custom_provider(tmp_path):
    cfg = Config(
        user=UserConfig(
            providers=[
                ProviderConfig(
                    name="ollama",
                    base_url="http://127.0.0.1:11434/v1",
                    default_model="qwen3.5:4b",
                )
            ]
        )
    )
    with (
        patch("gptme.llm.get_config", return_value=cfg),
        patch.object(cfg, "get_env", return_value=None),
        patch("gptme.credentials.list_stored_credentials", return_value=[]),
        patch("gptme.credentials.get_credentials_dir", return_value=tmp_path),
        patch("gptme.llm.Path.home", return_value=tmp_path),
        patch("gptme.llm.get_plugin_api_keys", return_value={}),
        patch("gptme.llm.is_output_json", return_value=True),
    ):
        available = list_available_providers(cfg)
        guessed = guess_provider_from_config()

    assert ("ollama", "config") in available
    assert guessed == "ollama"


@pytest.mark.parametrize(
    ("extra", "env", "listed"),
    [
        ({"api_key_env": "MYGATEWAY_API_KEY"}, {}, False),
        ({"api_key_env": "MYGATEWAY_API_KEY"}, {"MYGATEWAY_API_KEY": "k"}, True),
        ({"api_key": "k", "api_key_env": "MYGATEWAY_API_KEY"}, {}, True),
        ({"default_model": None}, {}, False),
    ],
)
def test_custom_provider_that_cannot_start_is_not_listed(tmp_path, extra, env, listed):
    entry = {
        "name": "mygateway",
        "base_url": "https://gateway.example/v1",
        "default_model": "m",
        **extra,
    }
    cfg = Config(user=UserConfig(providers=[ProviderConfig(**entry)]))
    with (
        patch.object(cfg, "get_env", side_effect=env.get),
        patch("gptme.credentials.list_stored_credentials", return_value=[]),
        patch("gptme.credentials.get_credentials_dir", return_value=tmp_path),
        patch("gptme.llm.Path.home", return_value=tmp_path),
        patch("gptme.llm.get_plugin_api_keys", return_value={}),
    ):
        available = list_available_providers(cfg)

    assert available == ([("mygateway", "config")] if listed else [])


def test_is_context_length_error_recognizes_ollama_400():
    import httpx2
    import openai

    resp = httpx2.Response(
        400,
        request=httpx2.Request("POST", "http://127.0.0.1:11434/v1/chat/completions"),
    )
    err = openai.BadRequestError(
        "Error code: 400 - the prompt is longer than the context length currently available to the model",
        response=resp,
        body={
            "error": {
                "message": "the prompt is longer than the context length currently available to the model"
            }
        },
    )
    mark_llm_reply_origin(err)
    assert is_context_length_error(err) is True


def test_waiting_status_message_for_local_first_turn(monkeypatch):
    user_only = [Message("system", "sys"), Message("user", "hi")]
    with_reply = [*user_only, Message("assistant", "hello"), Message("user", "next")]

    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    assert (
        _waiting_status_message("local/qwen3.5:4b", user_only)
        == "The model is reading gptme's instructions, this happens once..."
    )
    assert _waiting_status_message("local/qwen3.5:4b", with_reply) == "Thinking..."
    assert _waiting_status_message("openai/gpt-4o", user_only) == "Thinking..."
    # The same provider also reaches a server on another machine.
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gpu.example/v1")
    assert _waiting_status_message("local/qwen3.5:4b", user_only) == "Thinking..."


def test_first_start_does_not_ask_which_conversation_to_load(tmp_path, monkeypatch):
    from gptme.cli.main import pick_log

    monkeypatch.setattr("gptme.cli.main.get_logs_dir", lambda: tmp_path)
    monkeypatch.setattr("gptme.logmanager.get_user_conversations", lambda: iter(()))
    # pick is optional, so take the way without it; that one asks with input()
    monkeypatch.setitem(sys.modules, "pick", None)
    with patch("builtins.input", side_effect=AssertionError("asked")):
        assert pick_log().parent == tmp_path


@pytest.mark.parametrize(
    ("base_url", "saved_as", "saved_url", "key"),
    [
        (
            "https://gpu.example/v1",
            "ollama-local-local",
            "http://127.0.0.1:11434/v1",
            None,
        ),
        (
            "http://localhost:11434/v1",
            "ollama",
            "http://localhost:11434/v1",
            "secret",
        ),
    ],
)
def test_saving_a_local_server_keeps_a_key_only_for_the_same_address(
    base_url, saved_as, saved_url, key, monkeypatch
):
    monkeypatch.delenv("GPTME_NO_LOCAL_DISCOVERY", raising=False)
    others = [
        ProviderConfig(name="ollama", base_url=base_url, api_key="secret"),
        ProviderConfig(name="ollama-local", base_url="https://b.example/v1"),
    ]
    cfg = Config(user=UserConfig(providers=others))
    (result,) = discover_local_providers(
        candidates=[_ollama_result().candidate],
        configured=cfg.user.providers,
        fetch=lambda url, timeout: (200, b'{"data": [{"id": "m"}]}'),
    )
    with (
        patch("gptme.config.get_config", return_value=cfg),
        patch("gptme.config.save_provider_config") as save,
    ):
        assert save_discovered_provider(result, "m") == f"{saved_as}/m"

    saved = save.call_args.args[0]
    assert (saved.name, saved.api_key) == (saved_as, key)
    assert saved.base_url == saved_url


@pytest.fixture
def ollama_server():
    """A server that answers /api/show like Ollama; yields (port, answers by model)."""
    answers: dict[str, tuple[int, bytes]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers["Content-Length"])
            model = json.loads(self.rfile.read(size))["model"]
            status, body = answers[model]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port, answers
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, b'{"capabilities": ["completion", "tools"]}', "tool"),
        (200, b'{"capabilities": ["completion"]}', "markdown"),
        (200, b"{}", "markdown"),
        (200, b"not json", "markdown"),
        (404, b'{"error": "model not found"}', "markdown"),
    ],
)
def test_saving_an_ollama_model_records_native_tool_calls(
    ollama_server, status, body, expected
):
    port, answers = ollama_server
    answers["m"] = (status, body)
    result = _ollama_result(("m",))
    result = replace(
        result,
        candidate=replace(result.candidate, base_url=f"http://127.0.0.1:{port}/v1"),
    )
    with (
        patch("gptme.config.get_config", return_value=Config(user=UserConfig())),
        patch("gptme.config.save_provider_config") as save,
    ):
        save_discovered_provider(result, "m")
    assert save.call_args.args[0].tool_format == expected


@pytest.mark.parametrize(
    ("chosen", "saved"), [("xml", "xml"), ("tool", "markdown"), (None, "markdown")]
)
def test_saving_a_local_server_keeps_the_users_xml_format(chosen, saved):
    candidate = replace(_ollama_result().candidate, name="lmstudio")
    result = replace(
        _ollama_result(), candidate=candidate, configured_as="mine", models=("m",)
    )
    mine = ProviderConfig(name="mine", base_url=candidate.base_url, tool_format=chosen)
    with (
        patch(
            "gptme.config.get_config",
            return_value=Config(user=UserConfig(providers=[mine])),
        ),
        patch("gptme.config.save_provider_config") as save,
    ):
        save_discovered_provider(result, "m")
    assert save.call_args.args[0].tool_format == saved


def test_switching_local_models_overrides_the_main_configs_tool_format(
    ollama_server, isolate_user_config
):
    from gptme.config import get_config

    port, answers = ollama_server
    answers["with-tools"] = (200, b'{"capabilities": ["completion", "tools"]}')
    answers["without-tools"] = (200, b'{"capabilities": ["completion"]}')
    result = _ollama_result(("with-tools", "without-tools"))
    result = replace(
        result,
        candidate=replace(result.candidate, base_url=f"http://127.0.0.1:{port}/v1"),
    )

    save_discovered_provider(result, "with-tools")
    assert get_config().user.providers[0].tool_format == "tool"
    save_discovered_provider(replace(result, configured_as="ollama"), "without-tools")

    assert isolate_user_config.with_name("config.local.toml").exists()
    provider = get_config().user.providers[0]
    assert provider.default_model == "without-tools"
    assert provider.tool_format == "markdown"
    assert get_model("ollama/without-tools").default_tool_format == "markdown"


def test_local_setup_uses_the_provider_wide_tool_format_override():
    entry = ProviderConfig(
        name="ollama",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen3.5:4b",
        tool_format="tool",
    )
    with patch(
        "gptme.llm.models.resolution._get_custom_provider_config",
        side_effect=lambda name: entry if name == "ollama" else None,
    ):
        assert get_model("ollama").default_tool_format == "tool"
        assert get_model("ollama/qwen3.5:4b").default_tool_format == "tool"
        assert get_model("ollama/gemma2:2b").default_tool_format == "tool"


def test_provider_tool_format_is_checked_and_saved():
    invalid = ProviderConfig(name="a", base_url="http://b", tool_format="native")
    assert invalid.tool_format is None
    doc = tomlkit.document()
    _add_provider_to_doc(
        doc, ProviderConfig(name="a", base_url="http://b", tool_format="tool")
    )
    assert tomlkit.dumps(doc).count('tool_format = "tool"') == 1


@pytest.mark.parametrize(
    ("explicit", "expected"), [(None, "tool"), ("markdown", "markdown")]
)
def test_first_start_picks_the_format_of_the_chosen_model(tmp_path, explicit, expected):
    chat = ChatConfig(_logdir=tmp_path, tool_format="markdown")
    chat.save()
    config = Config(user=UserConfig(), chat=chat)
    chosen = ModelMeta(
        "unknown", "ollama/m", context=128_000, default_tool_format="tool"
    )
    with (
        patch("gptme.cli.setup.list_available_providers", return_value=[]),
        patch("gptme.cli.setup.ask_for_api_key", return_value=("ollama", "")) as ask,
        patch("gptme.cli.setup.get_config", return_value=config),
        patch("gptme.cli.setup.get_model", return_value=chosen),
    ):
        set_up_first_provider(config, explicit)
        set_up_first_provider(config, explicit)  # has a model now: asks no more

    ask.assert_called_once_with(require_default_model=True)
    saved = ChatConfig.from_logdir(tmp_path)
    for c in (chat, saved):
        assert (c.model, c.tool_format) == ("ollama/m", expected)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (RuntimeError("ChatGPT sign-in did not finish"), "sign-in did not finish"),
        (EOFError(), "Aborted!"),  # Ctrl+D
        (KeyboardInterrupt(), "Aborted!"),
    ],
)
@pytest.mark.parametrize("picked_old_one", [False, True])
def test_failed_first_setup_leaves_no_empty_conversation(
    tmp_path, monkeypatch, capsys, error, message, picked_old_one
):
    """Runs the real command: a started conversation stays, a new one goes."""
    from gptme.cli import main as cli_main

    monkeypatch.chdir(tmp_path)
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    if picked_old_one:
        (logdir / "conversation.jsonl").write_text("{}\n")
    monkeypatch.setattr(cli_main, "pick_log", lambda: logdir)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the interactive mode off
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdin.readable", lambda: True, raising=False)
    with (
        patch("gptme.cli.setup.set_up_first_provider", side_effect=error) as set_up,
        pytest.raises(SystemExit) as exited,
    ):
        cli_main.main(args=[], prog_name="gptme")
    set_up.assert_called_once()
    assert exited.value.code == 1
    shown = "".join(capsys.readouterr())
    assert message in shown
    assert "Traceback" not in shown
    assert ("Fatal error" in shown) is isinstance(error, RuntimeError)
    assert logdir.exists() is picked_old_one


def test_window_advice_names_the_setting_of_ollama():
    from gptme.tools.autocompact.recovery import _still_too_long, overflow_advice

    error = RuntimeError("longer than the context length currently available")
    with patch("gptme.tools.autocompact.recovery._is_own_server", return_value=True):
        advice = overflow_advice(_still_too_long(error, "local/qwen3.5:4b"))
    assert advice and "OLLAMA_CONTEXT_LENGTH=32768" in advice


@pytest.fixture
def native_server():
    """A server with the native APIs of Ollama and LM Studio; yields (port, GET answers, requests)."""
    answers: dict[str, object] = {}
    requests: list[tuple[str, str, dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, body: dict | None = None):
            requests.append((self.command, self.path, body or {}))
            if self.path not in answers:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answers[self.path]).encode())

        def do_GET(self):
            self._answer()

        def do_POST(self):
            size = int(self.headers["Content-Length"])
            self._answer(json.loads(self.rfile.read(size)))

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port, answers, requests
    server.shutdown()
    server.server_close()


def _local_result(name: str, port: int, model: str) -> DiscoveryResult:
    result = _ollama_result((model,))
    return replace(
        result,
        candidate=replace(
            result.candidate,
            name=name,
            display_name="Ollama" if name == "ollama" else "LM Studio",
            base_url=f"http://127.0.0.1:{port}/v1",
        ),
    )


@pytest.mark.parametrize(
    ("window", "problem"),
    [(4096, "4,096"), (8192, "8,192"), (32768, None)],
)
def test_ollama_window_is_read_from_the_loaded_model(native_server, window, problem):
    port, answers, requests = native_server
    answers["/api/generate"] = {"done": True}
    answers["/api/ps"] = {"models": [{"model": "m", "context_length": window}]}

    found = context_window_problem(_local_result("ollama", port, "m"), "m")

    if problem is None:
        assert found is None
    else:
        assert found and problem in found
        assert "OLLAMA_CONTEXT_LENGTH=32768" in found
    # The one-token request loads the model so /api/ps has a window to show.
    method, path, body = requests[0]
    assert (method, path, body["model"], body["options"]) == (
        "POST",
        "/api/generate",
        "m",
        {"num_predict": 1},
    )


def test_lmstudio_window_is_read_from_the_loaded_model(native_server):
    port, answers, _ = native_server
    answers["/api/v0/models"] = {
        "data": [
            {"id": "other", "loaded_context_length": 32768},
            {"id": "m", "loaded_context_length": 4096},
        ]
    }
    found = context_window_problem(_local_result("lmstudio", port, "m"), "m")
    assert found and "4,096" in found and "LM Studio" in found


@pytest.mark.parametrize(
    "answer",
    [
        {"models": []},
        {"models": [{"model": "other", "context_length": 2048}]},
        {"models": [{"model": "m"}]},
        {"models": "nonsense"},
    ],
)
def test_unknown_window_does_not_block_setup(native_server, answer):
    port, answers, _ = native_server
    answers["/api/ps"] = answer
    assert context_window_problem(_local_result("ollama", port, "m"), "m") is None


def test_unreachable_server_does_not_block_setup():
    assert context_window_problem(_local_result("ollama", 1, "m"), "m") is None


@pytest.mark.parametrize(
    ("answers", "saved", "returned"),
    [
        (["again"], True, ("ollama", "")),
        (["anyway"], True, ("ollama", "")),
        (["other"], False, None),
    ],
)
def test_setup_stops_on_a_window_that_is_too_small(answers, saved, returned):
    problem = "Ollama gives m a window of 4,096 tokens"
    # "again" is answered by a fixed window the second time round.
    problems = iter([problem, None])
    with (
        patch(
            "gptme.cli.setup.context_window_problem",
            side_effect=lambda *a: next(problems) if answers == ["again"] else problem,
        ),
        patch("gptme.cli.setup.Prompt.ask", side_effect=answers),
        patch("gptme.cli.setup.save_discovered_provider", return_value="ollama/m"),
        patch("gptme.cli.setup.save_default_model") as save_model,
        patch("gptme.cli.setup.console.print") as printed,
    ):
        assert _setup_local_provider(_ollama_result(("m",))) == returned

    assert save_model.called is saved
    assert any(problem in str(c.args[0]) for c in printed.call_args_list)


def test_going_another_way_returns_to_the_connection_menu():
    with (
        patch("gptme.cli.setup.get_config", return_value=Config(user=UserConfig())),
        patch("gptme.cli.setup.running_local_servers", return_value=[_ollama_result()]),
        patch("gptme.cli.setup._choose_first_run_auth", side_effect=["1", "2"]) as menu,
        patch("gptme.cli.setup._setup_local_provider", return_value=None),
        patch(
            "gptme.cli.setup._setup_openai_subscription", return_value=("openai", "")
        ),
        patch("gptme.cli.setup.console.print"),
    ):
        assert ask_for_api_key() == ("openai", "")
    assert menu.call_count == 2
