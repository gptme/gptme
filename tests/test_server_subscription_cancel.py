"""Cancelling a subscription sign-in: DELETE /api/v2/user/subscription-connect/<id>.

The provider flows run for real, with their callback listener on a free port;
only the browser and the provider's token endpoint are replaced.
"""

import socket
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest
import requests

pytest.importorskip("flask", reason="flask not installed")

from test_server_subscription_connect import auth_headers, client  # noqa: F401

from gptme.llm import (
    llm_grok_subscription,
    llm_openai_subscription,
    llm_openrouter_subscription,
)
from gptme.server import api_v2

URL = "/api/v2/user/subscription-connect"
FLOWS = {
    "openai-subscription": (llm_openai_subscription, "oauth_authenticate"),
    "grok-subscription": (llm_grok_subscription, "oauth_authenticate"),
    "openrouter": (llm_openrouter_subscription, "oauth_get_api_key"),
}
# Before the `client` fixture replaces them with harmless ones.
REAL_FLOWS = {name: getattr(mod, func) for name, (mod, func) in FLOWS.items()}


def _replace_post(monkeypatch, mod, post) -> None:
    """Replace ``requests.post`` for *mod* only, not for every thread's requests."""
    scoped = SimpleNamespace(**{**vars(requests), "post": post})
    monkeypatch.setattr(mod, "requests", scoped)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_until(condition, timeout: float = 8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := condition():
            return value
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


@pytest.fixture(params=sorted(FLOWS))
def flow(request, client, monkeypatch, tmp_path):  # noqa: F811
    """One provider's real flow behind the server, and what it stored."""
    provider = request.param
    mod, func = FLOWS[provider]
    port = _free_port()
    monkeypatch.setattr(mod, func, REAL_FLOWS[provider])
    monkeypatch.setattr(mod, "OAUTH_CALLBACK_PORT", port)
    monkeypatch.setattr(api_v2, "_is_headless_server", lambda: True)
    monkeypatch.setattr(llm_grok_subscription, "_load_grok_cli_tokens", lambda: None)
    monkeypatch.setattr(
        llm_openai_subscription, "_extract_account_id", lambda token: "account"
    )
    # setenv first, so that the key the openrouter flow writes is undone afterwards.
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.delenv("OPENROUTER_API_KEY")

    stored: list[str] = []
    for m in (llm_openai_subscription, llm_grok_subscription):
        monkeypatch.setattr(m, "_save_tokens", lambda auth: stored.append("tokens"))
    monkeypatch.setattr(
        api_v2, "set_config_value", lambda key, *a, **kw: stored.append(key)
    )
    monkeypatch.setattr(
        api_v2,
        "_persist_subscription_default_model",
        lambda *args: stored.append("model"),
    )

    exchanging, exchange = threading.Event(), threading.Event()
    exchange.set()

    def post(*args, **kwargs):
        exchanging.set()
        assert exchange.wait(10)
        body = {"access_token": "a", "refresh_token": "r", "key": "sk-or-v1-x"}
        return SimpleNamespace(
            status_code=200, json=lambda: body, raise_for_status=lambda: None
        )

    _replace_post(monkeypatch, mod, post)

    def start() -> str:
        resp = client.post(URL, json={"provider": provider}, headers=auth_headers())
        assert resp.status_code == 202
        return resp.get_json()["task_id"]

    def status(task_id: str) -> dict:
        return client.get(f"{URL}/{task_id}", headers=auth_headers()).get_json()

    def cancel(task_id: str):
        return client.delete(f"{URL}/{task_id}", headers=auth_headers())

    def finish_in_browser(task_id: str) -> None:
        url = _wait_until(lambda: status(task_id)["oauth_url"])
        state = parse_qs(urlparse(url).query).get("state", [""])[0]
        # The URL is published just before the callback port opens.
        _wait_until(lambda: not port_is_free())
        requests.get(
            f"http://127.0.0.1:{port}{mod.OAUTH_CALLBACK_PATH}",
            params={"code": "c", "state": state},
            timeout=5,
        )

    def port_is_free() -> bool:
        # The URL may be published before the server binds. A bind probe
        # can take the port away from the very server we're waiting for.
        with socket.socket() as s:
            s.settimeout(1)
            return s.connect_ex(("127.0.0.1", port)) != 0

    yield SimpleNamespace(**locals())
    # Lets the workers go before the `client` fixture joins them.
    exchange.set()
    with api_v2._subscription_tasks_lock:
        for task in api_v2._subscription_tasks.values():
            task["cancel"].set()


def test_sign_in_still_stores_credentials_and_model(flow):
    task_id = flow.start()
    flow.finish_in_browser(task_id)
    _wait_until(lambda: flow.status(task_id)["status"] == "connected")
    assert len(flow.stored) == 2
    assert flow.stored[-1] == "model"

    resp = flow.cancel(task_id)
    assert resp.status_code == 409
    assert flow.status(task_id)["status"] == "connected"


def test_cancel_frees_the_port_and_another_sign_in_works(flow):
    first = flow.start()
    _wait_until(lambda: flow.status(first)["oauth_url"])
    _wait_until(lambda: not flow.port_is_free())

    resp = flow.cancel(first)
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    assert resp.get_json()["oauth_url"] is None
    assert flow.cancel(first).get_json()["status"] == "cancelled"

    # At once, while the first one may still hold the port.
    second = flow.start()
    assert second != first
    flow.finish_in_browser(second)
    _wait_until(lambda: flow.status(second)["status"] == "connected")
    assert flow.status(first)["status"] == "cancelled"
    assert len(flow.stored) == 2


def test_cancel_during_the_token_exchange_stores_nothing(flow):
    flow.exchange.clear()
    task_id = flow.start()
    flow.finish_in_browser(task_id)
    assert flow.exchanging.wait(5)

    assert flow.cancel(task_id).status_code == 200
    with api_v2._subscription_tasks_lock:
        finished = api_v2._subscription_tasks[task_id]["finished"]
    flow.exchange.set()
    assert finished.wait(5)
    assert flow.stored == []
    assert flow.status(task_id)["status"] == "cancelled"


def test_cancel_gets_past_a_silent_connection(flow):
    """Browsers open spare connections to the callback port and say nothing."""
    task_id = flow.start()
    _wait_until(lambda: flow.status(task_id)["oauth_url"])
    _wait_until(lambda: not flow.port_is_free())
    with socket.create_connection(("127.0.0.1", flow.port)):
        time.sleep(0.2)
        assert flow.cancel(task_id).status_code == 200
        _wait_until(flow.port_is_free, timeout=5)


def test_too_late_to_cancel_while_storing(client, monkeypatch):  # noqa: F811
    storing, release = threading.Event(), threading.Event()

    def store(provider, app):
        storing.set()
        assert release.wait(5)

    monkeypatch.setattr(api_v2, "_persist_subscription_default_model", store)
    task_id = client.post(
        URL, json={"provider": "openai-subscription"}, headers=auth_headers()
    ).get_json()["task_id"]
    assert storing.wait(5)
    threading.Timer(0.3, release.set).start()
    # The cancel waits for the storing to end, then reports the outcome.
    resp = client.delete(f"{URL}/{task_id}", headers=auth_headers())
    assert resp.status_code == 409
    status = client.get(f"{URL}/{task_id}", headers=auth_headers()).get_json()
    assert status["status"] == "connected"


def test_a_cancel_during_a_failing_save_gets_the_error_not_409(client, monkeypatch):  # noqa: F811
    storing, release = threading.Event(), threading.Event()

    def oauth(*, defer_save, **kwargs):
        def save():
            storing.set()
            assert release.wait(5)
            raise OSError("read-only")

        defer_save(save)

    monkeypatch.setattr(llm_openai_subscription, "oauth_authenticate", oauth)
    task_id = client.post(
        URL, json={"provider": "openai-subscription"}, headers=auth_headers()
    ).get_json()["task_id"]
    assert storing.wait(5)
    threading.Timer(0.3, release.set).start()
    resp = client.delete(f"{URL}/{task_id}", headers=auth_headers())
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "error"


def test_a_failed_save_is_not_reported_as_gone_through(client, monkeypatch):  # noqa: F811
    def oauth(*, defer_save, **kwargs):
        def save():
            raise OSError("read-only")

        defer_save(save)

    monkeypatch.setattr(llm_openai_subscription, "oauth_authenticate", oauth)
    task_id, _ = api_v2._reuse_or_create_subscription_task("openai-subscription")
    api_v2._run_subscription_oauth(task_id, "openai-subscription", client.application)
    resp = client.delete(f"{URL}/{task_id}", headers=auth_headers())
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "error"
    assert "read-only" in resp.get_json()["error"]


def test_a_result_stored_just_after_the_look_is_not_a_503(client):  # noqa: F811
    task_id = "just-stored"

    class StoredBetween(threading.Event):
        """The worker finishes as soon as the cancel request lets go of the lock."""

        def _finish(self):
            if api_v2._subscription_tasks_lock.acquire(blocking=False):
                api_v2._subscription_tasks[task_id]["status"] = "connected"
                api_v2._subscription_tasks_lock.release()
                self.set()

        def is_set(self):
            self._finish()
            return super().is_set()

        def wait(self, timeout=None):
            self._finish()
            return super().wait(timeout)

    api_v2._subscription_tasks[task_id] = {
        "status": "pending",
        "committing": True,
        "created_at": time.monotonic(),
        "cancel": threading.Event(),
        "finished": StoredBetween(),
    }
    try:
        resp = client.delete(f"{URL}/{task_id}", headers=auth_headers())
    finally:
        api_v2._subscription_tasks.pop(task_id, None)
    assert resp.status_code == 409


def test_cancel_before_the_worker_runs(client, monkeypatch):  # noqa: F811
    called = []
    monkeypatch.setattr(
        llm_openai_subscription, "oauth_authenticate", lambda **kw: called.append(1)
    )
    task_id, _ = api_v2._reuse_or_create_subscription_task("openai-subscription")
    assert client.delete(f"{URL}/{task_id}", headers=auth_headers()).status_code == 200
    api_v2._run_subscription_oauth(task_id, "openai-subscription", client.application)
    assert called == []
    status = client.get(f"{URL}/{task_id}", headers=auth_headers()).get_json()
    assert status["status"] == "cancelled"


def test_cancel_needs_auth_and_a_known_task(client):  # noqa: F811
    task_id, _ = api_v2._reuse_or_create_subscription_task("openai-subscription")
    assert client.delete(f"{URL}/{task_id}").status_code == 401
    assert client.delete(f"{URL}/nope", headers=auth_headers()).status_code == 404
    with api_v2._subscription_tasks_lock:
        assert api_v2._subscription_tasks[task_id]["status"] == "pending"


@pytest.mark.parametrize("provider", sorted(REAL_FLOWS))
def test_terminal_sign_in_without_cancel_is_unchanged(provider, monkeypatch):
    """The CLI passes no cancel event: tokens are stored by the flow itself."""
    mod, _ = FLOWS[provider]
    port = _free_port()
    monkeypatch.setattr(mod, "OAUTH_CALLBACK_PORT", port)
    monkeypatch.setattr(llm_grok_subscription, "_load_grok_cli_tokens", lambda: None)
    monkeypatch.setattr(
        llm_openai_subscription, "_extract_account_id", lambda token: "account"
    )
    stored: list[str] = []
    if provider != "openrouter":
        monkeypatch.setattr(mod, "_save_tokens", lambda auth: stored.append("tokens"))
    body = {"access_token": "a", "refresh_token": "r", "key": "sk-or-v1-x"}
    _replace_post(
        monkeypatch,
        mod,
        lambda *a, **kw: SimpleNamespace(
            status_code=200, json=lambda: body, raise_for_status=lambda: None
        ),
    )

    visits: list[threading.Thread] = []

    def browser(url: str) -> bool:
        state = parse_qs(urlparse(url).query).get("state", [""])[0]

        def visit():
            time.sleep(0.3)
            requests.get(
                f"http://127.0.0.1:{port}{mod.OAUTH_CALLBACK_PATH}",
                params={"code": "c", "state": state},
                timeout=5,
            )

        visits.append(threading.Thread(target=visit, daemon=True))
        visits[-1].start()
        return False

    result = REAL_FLOWS[provider](timeout=8, on_url_ready=browser)
    for thread in visits:
        thread.join(timeout=5)
    if provider == "openrouter":
        assert result == "sk-or-v1-x"
    else:
        assert stored == ["tokens"]
