import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REDIRECTS_PATH = ROOT / "webui" / "public" / "_redirects"
VERIFY_SCRIPT_PATH = ROOT / "scripts" / "verify_cloudflare_pages_deep_links.py"

_VERIFY_SPEC = importlib.util.spec_from_file_location(
    "verify_cloudflare_pages_deep_links", VERIFY_SCRIPT_PATH
)
assert _VERIFY_SPEC and _VERIFY_SPEC.loader
verify_cloudflare_pages_deep_links = importlib.util.module_from_spec(_VERIFY_SPEC)
_VERIFY_SPEC.loader.exec_module(verify_cloudflare_pages_deep_links)


def _load_redirect_rules() -> set[tuple[str, str, str]]:
    rules: set[tuple[str, str, str]] = set()
    for raw_line in REDIRECTS_PATH.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        source, destination, status = line.split()
        rules.add((source, destination, status))
    return rules


def test_webui_cloudflare_pages_redirects_cover_spa_deep_links():
    assert REDIRECTS_PATH.exists(), (
        "webui/public/_redirects is required for hosted deep links"
    )

    rules = _load_redirect_rules()
    expected_rules = {
        ("/chat", "/", "200"),
        ("/chat/*", "/", "200"),
        ("/tasks", "/", "200"),
        ("/tasks/*", "/", "200"),
        ("/agents", "/", "200"),
        ("/workspaces", "/", "200"),
        ("/history", "/", "200"),
        ("/external-sessions", "/", "200"),
        ("/admin", "/", "200"),
        ("/health", "/", "200"),
        ("/workspace/*", "/", "200"),
    }
    missing = expected_rules - rules
    assert not missing, (
        f"missing Cloudflare Pages deep-link redirects: {sorted(missing)}"
    )


def test_webui_redirects_do_not_swallow_unknown_api_paths():
    rules = _load_redirect_rules()
    assert ("/*", "/index.html", "200") not in rules
    assert ("/*", "/", "200") not in rules
    assert all(not source.startswith("/api") for source, _, _ in rules), (
        "API routes should fall through to the hosted 404 page"
    )


def test_probe_path_for_redirect_source_generates_concrete_deep_links():
    assert (
        verify_cloudflare_pages_deep_links.probe_path_for_redirect_source("/chat/*")
        == "/chat/deep-link-smoke"
    )
    assert (
        verify_cloudflare_pages_deep_links.probe_path_for_redirect_source(
            "/workspace/*"
        )
        == "/workspace/deep-link-smoke"
    )
    assert (
        verify_cloudflare_pages_deep_links.probe_path_for_redirect_source("/admin")
        == "/admin"
    )


class _FakeResponse:
    headers = {"Content-Type": "text/html; charset=utf-8"}

    def getcode(self) -> int:
        return 200

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def _http_error(url: str, code: int):
    from urllib.error import HTTPError

    return HTTPError(url, code, "error", {}, None)  # type: ignore[arg-type]


def _verify_with_statuses(tmp_path, monkeypatch, statuses: list):
    redirects = tmp_path / "_redirects"
    redirects.write_text("/admin / 200\n")
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        status = statuses[min(len(calls), len(statuses)) - 1]
        if isinstance(status, BaseException):
            raise status
        if status != 200:
            raise _http_error(request.full_url, status)
        return _FakeResponse()

    monkeypatch.setattr(verify_cloudflare_pages_deep_links, "urlopen", fake_urlopen)
    failures = verify_cloudflare_pages_deep_links.verify_deep_links(
        "https://chat.example",
        redirects,
        timeout=1.0,
        attempts=3,
        retry_delay=2.0,
        sleep=sleeps.append,
    )
    return failures, calls, sleeps


def test_verify_deep_links_retries_transient_5xx_after_deploy(tmp_path, monkeypatch):
    # Pages served 500 on the first probe 0.1s after `pages deploy` finished.
    failures, calls, sleeps = _verify_with_statuses(tmp_path, monkeypatch, [500, 200])
    assert failures == []
    assert len(calls) == 2
    assert sleeps == [2.0]


def test_verify_deep_links_fails_persistent_5xx_after_all_attempts(
    tmp_path, monkeypatch
):
    failures, calls, sleeps = _verify_with_statuses(tmp_path, monkeypatch, [500])
    assert failures == ["/admin: HTTP 500 (after 3 attempts)"]
    assert len(calls) == 3
    assert sleeps == [2.0, 4.0]


def test_verify_deep_links_does_not_retry_missing_route(tmp_path, monkeypatch):
    failures, calls, sleeps = _verify_with_statuses(tmp_path, monkeypatch, [404])
    assert failures == ["/admin: HTTP 404"]
    assert len(calls) == 1
    assert sleeps == []


def test_verify_deep_links_retries_header_timeout_and_dropped_connection(
    tmp_path, monkeypatch
):
    # urlopen does not wrap errors from getresponse() in URLError, so a stalled
    # or reset connection arrives as a bare TimeoutError / RemoteDisconnected.
    from http.client import RemoteDisconnected

    failures, calls, sleeps = _verify_with_statuses(
        tmp_path,
        monkeypatch,
        [TimeoutError("timed out"), RemoteDisconnected("closed"), 200],
    )
    assert failures == []
    assert len(calls) == 3
    assert sleeps == [2.0, 4.0]


def test_verify_deep_links_reports_persistent_timeout(tmp_path, monkeypatch):
    failures, calls, _ = _verify_with_statuses(
        tmp_path, monkeypatch, [TimeoutError("timed out")]
    )
    assert failures == ["/admin: TimeoutError: timed out (after 3 attempts)"]
    assert len(calls) == 3


def test_verify_deep_links_rejects_zero_attempts(tmp_path):
    import pytest

    redirects = tmp_path / "_redirects"
    redirects.write_text("/admin / 200\n")
    with pytest.raises(ValueError, match="attempts"):
        verify_cloudflare_pages_deep_links.verify_deep_links(
            "https://chat.example", redirects, timeout=1.0, attempts=0
        )


def test_cli_rejects_zero_attempts(tmp_path, monkeypatch):
    import pytest

    redirects = tmp_path / "_redirects"
    redirects.write_text("/admin / 200\n")
    monkeypatch.setattr(
        "sys.argv",
        ["verify", "--redirects-path", str(redirects), "--attempts", "0"],
    )
    with pytest.raises(SystemExit) as exc:
        verify_cloudflare_pages_deep_links.parse_args()
    assert exc.value.code == 2


def test_verify_deep_links_rejects_negative_retry_delay(tmp_path):
    import pytest

    redirects = tmp_path / "_redirects"
    redirects.write_text("/admin / 200\n")
    with pytest.raises(ValueError, match="retry_delay"):
        verify_cloudflare_pages_deep_links.verify_deep_links(
            "https://chat.example", redirects, timeout=1.0, retry_delay=-1.0
        )


def test_cli_rejects_negative_retry_delay(tmp_path, monkeypatch):
    import pytest

    redirects = tmp_path / "_redirects"
    redirects.write_text("/admin / 200\n")
    monkeypatch.setattr(
        "sys.argv",
        ["verify", "--redirects-path", str(redirects), "--retry-delay", "-1"],
    )
    with pytest.raises(SystemExit) as exc:
        verify_cloudflare_pages_deep_links.parse_args()
    assert exc.value.code == 2
