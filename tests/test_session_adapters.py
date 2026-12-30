"""Harness adapter registry behind chats peers/read/send and the external steer route."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from click.testing import CliRunner

from gptme import session_adapters
from gptme.hooks.workspace_agents import AgentInfo

if TYPE_CHECKING:
    from flask.testing import FlaskClient


class FakeAdapter:
    harness = "fakeh"

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str | None]] = []

    def list_peers(self, agents: list[Any]) -> list[dict[str, Any]]:
        # Per the contract, liveness comes from the harness itself, not `agents`.
        return [
            {
                "conversation_id": "fakeh:s1",
                "runtime": "fakeh",
                "pid": 4242,
                "cwd": "/work",
                "status": "busy",
                "addressable": True,
            }
        ]

    def send(
        self, session_id: str, message: str, *, sender: str | None
    ) -> dict[str, Any]:
        self.sent.append((session_id, message, sender))
        return {"status": "queued", "message_id": f"m-{len(self.sent)}"}

    def read(self, session_id: str, limit: int) -> list[dict[str, Any]]:
        return [
            {
                "role": "assistant",
                "content": f"hello from {session_id}\nsecond line",
                "timestamp": "t1",
            }
        ][:limit]

    def session_for_transcript(self, path: str) -> str | None:
        return "s1" if path == "/tmp/fake-session.jsonl" else None


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> FakeAdapter:
    fake = FakeAdapter()
    monkeypatch.setattr(session_adapters, "get_adapters", lambda: {"fakeh": fake})
    # The sender defaults to the current conversation (see the test below); pin
    # "none" so a conversation another test left current cannot leak in.
    monkeypatch.setattr(
        "gptme.logmanager.LogManager.get_current_log", lambda *args, **kwargs: None
    )
    # The fake session lives in /work; agent sends need it in the sender's workspace.
    monkeypatch.setattr("gptme.dirs.get_workspace", lambda: Path("/work"))
    return fake


def _agent(pid: int, runtime: str) -> AgentInfo:
    return AgentInfo(pid=pid, runtime=runtime, cwd="/work")


def test_list_peers_adds_adapter_sessions(adapter, monkeypatch):
    from gptme.peers import list_peers

    agents = [_agent(4242, "fakeh"), _agent(99, "other")]
    monkeypatch.setattr("gptme.hooks.workspace_agents.scan_agents", lambda **kw: agents)
    peers = list_peers()
    by_pid = {(p["runtime"], p["pid"]): p for p in peers}
    assert by_pid[("fakeh", 4242)]["conversation_id"] == "fakeh:s1"
    assert by_pid[("fakeh", 4242)]["addressable"] is True
    assert by_pid[("other", 99)]["addressable"] is False
    assert len(peers) == 2  # the adapter's session replaces the bare process entry


def test_send_peer_message_dispatches_namespaced_ids(adapter):
    from gptme.peers import send_peer_message

    assert send_peer_message("fakeh:s1", "please rerun the tests") == "m-1"
    assert adapter.sent == [("s1", "please rerun the tests", None)]
    with pytest.raises(ValueError, match="empty"):
        send_peer_message("fakeh:s1", "  ")


def test_sender_defaults_to_current_conversation(adapter, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gptme.peers import send_peer_message

    current = SimpleNamespace(logdir=tmp_path / "my-conversation")
    monkeypatch.setattr(
        "gptme.logmanager.LogManager.get_current_log", lambda *args, **kwargs: current
    )
    send_peer_message("fakeh:s1", "hi")
    (tmp_path / "explicit").mkdir()
    send_peer_message("fakeh:s1", "hi again", sender_logdir=tmp_path / "explicit")
    assert [sender for _, _, sender in adapter.sent] == ["my-conversation", "explicit"]


def test_unknown_harness_prefix_is_not_external(adapter):
    assert session_adapters.resolve("nope:s1") is None
    assert session_adapters.resolve("plain-conversation") is None
    assert session_adapters.resolve("fakeh:") is None


def test_chats_cli_send_and_read(adapter):
    from gptme.cli.cmd_chats import chats

    runner = CliRunner()
    result = runner.invoke(chats, ["send", "fakeh:s1", "hello", "there"])
    assert result.exit_code == 0, result.output
    assert adapter.sent == [("s1", "hello there", None)]
    result = runner.invoke(chats, ["read", "fakeh:s1"])
    assert result.exit_code == 0, result.output
    assert "hello from s1" in result.output and "second line" not in result.output


def test_adapter_capabilities():
    from gptme.server.external_sessions import _with_adapter_capabilities

    assert _with_adapter_capabilities(["view_transcript"], "/tmp/other.jsonl") == [
        "view_transcript"
    ]
    # A native steer_inject claim without a live adapter session is not advertised.
    assert _with_adapter_capabilities(
        ["view_transcript", "steer_inject"], "/tmp/other.jsonl"
    ) == ["view_transcript"]


def test_adapter_capabilities_live(adapter):
    from gptme.server.external_sessions import _with_adapter_capabilities

    assert _with_adapter_capabilities([], "/tmp/fake-session.jsonl") == ["steer_inject"]


def test_steer_route_uses_adapter(adapter, client: FlaskClient, monkeypatch):
    class Provider:
        def get_session(
            self, external_id: str, days: int = 30
        ) -> dict[str, Any] | None:
            return {
                "id": external_id,
                "transcript": {
                    "session_id": "s1",
                    "harness": "fakeh",
                    "capabilities": ["view_transcript"],
                    "trajectory_path": "/tmp/fake-session.jsonl",
                },
            }

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: Provider()
    )
    response = client.post(
        "/api/v2/external-sessions/abc/steer", json={"message": "from the webui"}
    )
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}
    assert adapter.sent == [("s1", "from the webui", None)]


def test_get_adapters_loads_entry_points(monkeypatch):
    class EP:
        def __init__(self, name: str, obj: Any) -> None:
            self.name, self._obj = name, obj

        def load(self) -> Any:
            if isinstance(self._obj, Exception):
                raise self._obj
            return self._obj

    class GptmeImpostor:
        harness = "gptme"

    eps = [
        EP("fake", FakeAdapter),
        EP("broken", ImportError("missing dep")),
        EP("gptme", GptmeImpostor()),
    ]
    monkeypatch.setattr(session_adapters, "entry_points", lambda group: eps)
    session_adapters.get_adapters.cache_clear()
    try:
        adapters = session_adapters.get_adapters()
        assert list(adapters) == ["fakeh"] and isinstance(
            adapters["fakeh"], FakeAdapter
        )
    finally:
        session_adapters.get_adapters.cache_clear()


def test_catalog_liveness_from_adapters(adapter, monkeypatch):
    pytest.importorskip("flask", reason="flask not installed; install -E server")
    from gptme.server.api_v2 import _adapter_live_states

    monkeypatch.setattr(
        adapter,
        "list_peers",
        lambda agents: [
            {"conversation_id": "fakeh:a", "status": "busy"},
            {"conversation_id": "fakeh:b", "status": "idle"},
            {"conversation_id": "fakeh:c", "status": "waiting"},
        ],
    )
    assert _adapter_live_states() == {
        "fakeh:a": "running",
        "fakeh:b": "idle",
        "fakeh:c": "unknown",
    }


def test_local_conversation_with_same_name_wins(adapter, tmp_path, monkeypatch):
    """Installing an adapter must not redirect an existing local conversation."""
    from gptme.peers import send_peer_message

    logs = tmp_path / "logs"
    (logs / "fakeh:s1").mkdir(parents=True)
    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: logs)
    assert session_adapters.resolve("fakeh:s1") is None
    assert session_adapters.resolve("fakeh:s2") is not None  # no local one
    # The local path is taken (it needs a sender), never the adapter.
    with pytest.raises(ValueError, match="sender"):
        send_peer_message("fakeh:s1", "for the local conversation")
    assert adapter.sent == []
    monkeypatch.setattr(adapter, "cross_workspace_send", True, raising=False)
    send_peer_message("fakeh:s2", "for the external session")
    assert adapter.sent == [("s2", "for the external session", None)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_message": 2},
        {"context_messages": 1},
        {"content_offset": 5},
        {"incl_system": True},
    ],
)
def test_external_read_rejects_unsupported_options(adapter, kwargs):
    from gptme.tools.chats import read_chat

    with pytest.raises(ValueError, match=next(iter(kwargs))):
        read_chat("fakeh:s1", **kwargs)


def test_external_read_cli_reports_unsupported_option(adapter):
    from gptme.cli.cmd_chats import chats

    result = CliRunner().invoke(chats, ["read", "fakeh:s1", "--start", "2", "--system"])
    assert result.exit_code == 2
    assert "--start, --system not supported" in result.output
    assert "use --limit, --full and --max-chars" in " ".join(result.output.split())


def test_catalog_liveness_without_agent_scan(adapter):
    """The catalog asks adapters without a process scan; contract-following
    adapters still report their live sessions."""
    pytest.importorskip("flask", reason="flask not installed; install -E server")
    from gptme.server.api_v2 import _adapter_live_states

    assert _adapter_live_states() == {"fakeh:s1": "running"}


def test_steer_route_with_shadowing_local_name(adapter, client, monkeypatch, tmp_path):
    """The route resolves by transcript, once: a local conversation that happens
    to share the peer id does not turn a steer into an error."""
    logs = tmp_path / "logs"
    (logs / "fakeh:s1").mkdir(parents=True)
    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: logs)

    class Provider:
        def get_session(self, external_id: str, days: int = 30):
            return {
                "id": external_id,
                "transcript": {"trajectory_path": "/tmp/fake-session.jsonl"},
            }

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: Provider()
    )
    response = client.post(
        "/api/v2/external-sessions/abc/steer", json={"message": "hi"}
    )
    assert response.status_code == 200
    assert adapter.sent == [("s1", "hi", None)]


# ---------------------------------- same checks as the native path, everywhere


def test_external_peers_filtered_by_workspace(adapter, monkeypatch):
    from gptme.peers import list_peers

    monkeypatch.setattr("gptme.hooks.workspace_agents.scan_agents", lambda **kw: [])
    monkeypatch.setattr(
        adapter,
        "list_peers",
        lambda agents: [
            {
                "conversation_id": "fakeh:in",
                "runtime": "fakeh",
                "pid": 1,
                "cwd": "/work/proj/sub",
                "addressable": True,
            },
            {
                "conversation_id": "fakeh:out",
                "runtime": "fakeh",
                "pid": 2,
                "cwd": "/work/other",
                "addressable": True,
            },
            {
                "conversation_id": "fakeh:nocwd",
                "runtime": "fakeh",
                "pid": 3,
                "addressable": True,
            },
        ],
    )
    assert [p["conversation_id"] for p in list_peers("/work/proj")] == ["fakeh:in"]
    assert len(list_peers()) == 3


def test_external_send_has_native_checks(adapter, monkeypatch, tmp_path):
    from gptme.peers import MAX_PEER_MESSAGE_BYTES, send_peer_message

    with pytest.raises(ValueError, match="16 KiB"):
        send_peer_message("fakeh:s1", "x" * (MAX_PEER_MESSAGE_BYTES + 1))
    with pytest.raises(ValueError, match="branches"):
        send_peer_message("fakeh:s1", "hi", branch="experiment")
    with pytest.raises(ValueError, match="steer=False"):
        send_peer_message("fakeh:s1", "hi", steer=False)
    with pytest.raises(FileNotFoundError):
        send_peer_message(
            "fakeh:s1", "hi", sender_logdir=tmp_path / "no-such-conversation"
        )
    monkeypatch.setattr("gptme.tools.is_read_only_session", lambda: True)
    with pytest.raises(PermissionError):
        send_peer_message("fakeh:s1", "hi")
    assert adapter.sent == []


def _steer_provider(monkeypatch):
    class Provider:
        def get_session(self, external_id: str, days: int = 30):
            return {
                "id": external_id,
                "transcript": {"trajectory_path": "/tmp/fake-session.jsonl"},
            }

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: Provider()
    )


def test_steer_route_rejects_oversized_like_cli(adapter, client, monkeypatch):
    from click.testing import CliRunner

    from gptme.cli.cmd_chats import chats
    from gptme.peers import MAX_PEER_MESSAGE_BYTES

    _steer_provider(monkeypatch)
    big = "x" * (MAX_PEER_MESSAGE_BYTES + 1)
    response = client.post("/api/v2/external-sessions/abc/steer", json={"message": big})
    assert response.status_code == 413
    cli = CliRunner().invoke(chats, ["send", "fakeh:s1", big])
    assert cli.exit_code != 0
    assert response.get_json()["error"] in cli.output
    assert adapter.sent == []


def test_steer_route_refused_under_read_only_profile(adapter, client, monkeypatch):
    _steer_provider(monkeypatch)
    monkeypatch.setattr("gptme.tools.is_read_only_session", lambda: True)
    response = client.post(
        "/api/v2/external-sessions/abc/steer", json={"message": "hi"}
    )
    assert response.status_code == 403
    assert "read-only" in response.get_json()["error"]
    assert adapter.sent == []


@pytest.mark.parametrize("max_results", [0, -1])
def test_external_read_validates_max_results(adapter, max_results):
    from gptme.tools.chats import read_chat

    with pytest.raises(ValueError, match="max_results must be positive"):
        read_chat("fakeh:s1", max_results=max_results)


def test_external_read_rejects_citation(adapter):
    from gptme.tools.chats import read_chat

    with pytest.raises(ValueError, match="citation"):
        read_chat("fakeh:s1", citation="abc:1")


# ------------------------------------------------------------------ hardening


@pytest.mark.parametrize("bad", ["../../x", "a/b", "a\\b", "a..b", "x\x00y", "a\nb"])
def test_resolve_rejects_unsafe_session_ids(adapter, bad):
    with pytest.raises(ValueError, match="Invalid session id"):
        session_adapters.resolve(f"fakeh:{bad}")
    # An unknown harness is still just "not external"; nothing is dispatched.
    assert session_adapters.resolve(f"nope:{bad}") is None
    assert adapter.sent == []


def test_send_peer_message_rejects_traversal_id(adapter):
    from gptme.peers import send_peer_message

    with pytest.raises(ValueError, match="Invalid session id"):
        send_peer_message("fakeh:../../x", "hi")
    assert adapter.sent == []


def test_peer_for_transcript_drops_unsafe_adapter_id(adapter, monkeypatch):
    monkeypatch.setattr(adapter, "session_for_transcript", lambda path: "../evil")
    assert session_adapters.peer_for_transcript("/tmp/x.jsonl") is None


@pytest.fixture
def fast_timeout(monkeypatch):
    monkeypatch.setattr(session_adapters, "ADAPTER_CALL_TIMEOUT", 0.05)
    monkeypatch.setattr(session_adapters, "ADAPTER_COOLDOWN", 60.0)
    session_adapters._tripped_until.clear()
    session_adapters._inflight.clear()
    yield
    # Tests release their hung workers first; wait for them to give back their
    # slots so a late decrement cannot hit the next test's counters.
    deadline = time.monotonic() + 2
    while any(session_adapters._inflight.values()) and time.monotonic() < deadline:
        time.sleep(0.01)
    session_adapters._tripped_until.clear()
    session_adapters._inflight.clear()


def test_hung_adapter_times_out_and_cools_down(adapter, monkeypatch, fast_timeout):
    import threading
    import time

    release = threading.Event()
    calls = []

    def hang(path):
        calls.append(path)
        release.wait(5)
        return "s1"

    monkeypatch.setattr(adapter, "session_for_transcript", hang)
    try:
        start = time.monotonic()
        assert session_adapters.peer_for_transcript("/tmp/a.jsonl") is None
        # The adapter is skipped while cooling down: no thread per scanned path.
        for i in range(50):
            assert session_adapters.peer_for_transcript(f"/tmp/{i}.jsonl") is None
        assert time.monotonic() - start < 2
        assert calls == ["/tmp/a.jsonl"]
    finally:
        release.set()


def test_hung_send_and_read_raise_timeout(adapter, monkeypatch, fast_timeout):
    import threading

    release = threading.Event()
    monkeypatch.setattr(adapter, "read", lambda s, n: release.wait(5))
    try:
        peer = session_adapters.resolve("fakeh:s1")
        assert peer is not None
        with pytest.raises(TimeoutError, match="timed out"):
            peer.read(3)
        with pytest.raises(TimeoutError, match="timed out recently"):
            peer.send("hi", sender=None)
    finally:
        release.set()


def test_adapter_errors_still_propagate(adapter, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("adapter exploded")

    monkeypatch.setattr(adapter, "send", boom)
    peer = session_adapters.resolve("fakeh:s1")
    assert peer is not None
    with pytest.raises(RuntimeError, match="adapter exploded"):
        peer.send("hi", sender=None)


def test_send_refused_outside_sender_workspace(adapter, monkeypatch):
    from gptme.peers import send_peer_message

    monkeypatch.setattr("gptme.dirs.get_workspace", lambda: Path("/elsewhere"))
    with pytest.raises(PermissionError, match="not a live session in this workspace"):
        send_peer_message("fakeh:s1", "steer another project")
    assert adapter.sent == []


def test_send_refused_for_session_not_listed_live(adapter):
    from gptme.peers import send_peer_message

    with pytest.raises(PermissionError, match="not a live session"):
        send_peer_message("fakeh:ghost", "hello?")
    assert adapter.sent == []


def test_cross_workspace_send_adapter_opt_in(adapter, monkeypatch):
    from gptme.peers import send_peer_message

    monkeypatch.setattr("gptme.dirs.get_workspace", lambda: Path("/elsewhere"))
    monkeypatch.setattr(adapter, "cross_workspace_send", True, raising=False)
    assert send_peer_message("fakeh:ghost", "ok") == "m-1"


def test_server_steer_route_is_not_workspace_gated(adapter, client, monkeypatch):
    """The steer route acts for a human, who picked the session in the WebUI."""
    monkeypatch.setattr("gptme.dirs.get_workspace", lambda: Path("/elsewhere"))

    class Provider:
        def get_session(self, external_id: str, days: int = 30):
            return {
                "id": external_id,
                "transcript": {"trajectory_path": "/tmp/fake-session.jsonl"},
            }

    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: Provider()
    )
    response = client.post(
        "/api/v2/external-sessions/abc/steer", json={"message": "hi"}
    )
    assert response.status_code == 200


def test_stuck_calls_are_bounded_after_cooldown_expires(
    adapter, monkeypatch, fast_timeout
):
    """A call that never returns must not add a thread per cooldown window."""
    import threading

    monkeypatch.setattr(session_adapters, "ADAPTER_COOLDOWN", 0.0)
    release = threading.Event()
    calls = []

    def hang(path):
        calls.append(path)
        release.wait(5)

    monkeypatch.setattr(adapter, "session_for_transcript", hang)
    try:
        for i in range(session_adapters.ADAPTER_MAX_INFLIGHT * 3):
            assert session_adapters.peer_for_transcript(f"/tmp/{i}.jsonl") is None
        assert len(calls) == session_adapters.ADAPTER_MAX_INFLIGHT
    finally:
        release.set()


def test_finished_calls_free_their_inflight_slot(adapter, fast_timeout):
    for _ in range(session_adapters.ADAPTER_MAX_INFLIGHT * 3):
        assert session_adapters.peer_for_transcript("/tmp/fake-session.jsonl")
    assert session_adapters._inflight["fakeh"] == 0


def test_agent_send_checks_the_conversations_workspace_not_the_servers(
    adapter, monkeypatch
):
    """A server worker serves a conversation whose workspace differs from the
    server process's: the fixed session workspace decides, not get_workspace()."""
    import contextvars

    from gptme.peers import send_peer_message
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setattr("gptme.dirs.get_workspace", lambda: Path("/server-project"))

    def send_as(workspace: str) -> str:
        start_workspace_context(Path(workspace), Path(workspace))
        return send_peer_message("fakeh:s1", "hi")

    # The fake session lives in /work: an agent whose workspace is /work may send...
    assert contextvars.copy_context().run(send_as, "/work") == "m-1"
    # ...even though the server process runs elsewhere, and one in /other may not,
    # even if the server process itself were in /work.
    monkeypatch.setattr("gptme.dirs.get_workspace", lambda: Path("/work"))
    with pytest.raises(PermissionError, match="not a live session"):
        contextvars.copy_context().run(send_as, "/other")
    assert len(adapter.sent) == 1


def test_failing_live_listing_refuses_the_send_cleanly(adapter, monkeypatch):
    """A flaky list_peers must surface as PermissionError (a CLI error), not a
    traceback, and the send must not be attempted."""
    from gptme.cli.cmd_chats import chats
    from gptme.peers import send_peer_message

    def flaky(agents):
        raise RuntimeError("registry unreadable")

    monkeypatch.setattr(adapter, "list_peers", flaky)
    with pytest.raises(PermissionError, match="registry unreadable"):
        send_peer_message("fakeh:s1", "hi")
    result = CliRunner().invoke(chats, ["send", "fakeh:s1", "hi"])
    assert result.exit_code == 1
    assert "registry unreadable" in result.output
    assert not isinstance(result.exception, RuntimeError)
    assert adapter.sent == []


def test_chats_read_hung_adapter_is_a_cli_error(adapter, monkeypatch, fast_timeout):
    import threading

    from gptme.cli.cmd_chats import chats

    release = threading.Event()
    monkeypatch.setattr(adapter, "read", lambda s, n: release.wait(5))
    try:
        result = CliRunner().invoke(chats, ["read", "fakeh:s1"])
    finally:
        release.set()
    assert result.exit_code == 1
    assert "timed out" in result.output
    assert not isinstance(result.exception, TimeoutError)


def test_adapter_calls_see_the_callers_workspace_context(adapter, monkeypatch):
    """The timeout thread must run in the caller's contextvars, as adapters did
    before: a server worker's workspace is a context variable."""
    import contextvars

    from gptme.util.workspace import get_workspace_cwd, start_workspace_context

    seen: list[str | None] = []

    def listing(agents):
        seen.append(get_workspace_cwd())
        return []

    monkeypatch.setattr(adapter, "list_peers", listing)

    def call() -> None:
        start_workspace_context(Path("/work"), Path("/work"))
        session_adapters.external_peers([])

    contextvars.copy_context().run(call)
    assert seen == ["/work"]
