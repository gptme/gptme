"""Tests for the feedback tool (user-approved product feedback to the developers)."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from gptme.hooks import HookType, clear_hooks, register_hook
from gptme.hooks.confirm import (
    ConfirmationResult,
    reset_auto_confirm,
    set_auto_confirm,
)
from gptme.hooks.elicitation import ElicitationRequest, ElicitationResponse
from gptme.tools import feedback as fb
from gptme.tools.base import ToolUse

PHC_KEY = "phc_testProjectKey0123456789"

BLOCK = """category: bug
severity: high
title: patch fails on CRLF files

The patch tool failed three times on a file with CRLF line endings.

Repro:
1. Create a CRLF file
2. Patch one line
"""


class FakeResponse:
    def __init__(self, status: int = 200):
        self.status_code = status


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    for var in (
        "GPTME_FEEDBACK_POSTHOG_KEY",
        "GPTME_FEEDBACK_POSTHOG_HOST",
        "GPTME_FEEDBACK_ENVIRONMENT",
        "GPTME_INSTANCE_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(fb, "_conversation_id", lambda: "conv-1")
    fb._step_offered.clear()
    fb._offered.clear()
    clear_hooks(HookType.ELICIT)
    clear_hooks(HookType.TOOL_CONFIRM)
    reset_auto_confirm()
    yield
    fb._step_offered.clear()
    fb._offered.clear()
    clear_hooks(HookType.ELICIT)
    clear_hooks(HookType.TOOL_CONFIRM)
    reset_auto_confirm()


@pytest.fixture()
def posts(monkeypatch):
    """Capture HTTP posts instead of sending them."""
    import requests

    calls: list[dict] = []

    def fake_post(url, json=None, timeout=None, allow_redirects=True):
        calls.append(
            {
                "url": url,
                "json": json,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
            }
        )
        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    return calls


@pytest.fixture()
def posthog(monkeypatch):
    monkeypatch.setenv("GPTME_FEEDBACK_POSTHOG_KEY", PHC_KEY)


def answer_elicitation(value: str | None):
    """Register an elicitation hook that answers like a person would."""
    asked: list[ElicitationRequest] = []

    def hook(request: ElicitationRequest) -> ElicitationResponse:
        asked.append(request)
        if value is None:
            return ElicitationResponse.cancel()
        return ElicitationResponse.text(value)

    register_hook("test_elicit", HookType.ELICIT, hook, priority=100)
    return asked


def run(code: str | None = BLOCK, kwargs: dict | None = None) -> str:
    return "\n".join(m.content for m in fb.execute_feedback(code, None, kwargs))


def local_copies(tmp_path: Path) -> list[dict]:
    path = tmp_path / "gptme" / "feedback-reports.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


class TestDraft:
    def test_parse_block(self):
        fields = fb.parse_block(BLOCK)
        assert fields["category"] == "bug"
        assert fields["severity"] == "high"
        assert fields["title"] == "patch fails on CRLF files"
        assert fields["summary"].startswith("The patch tool failed")
        assert fields["repro"] == "1. Create a CRLF file\n2. Patch one line"

    @pytest.mark.parametrize(
        ("typed", "title", "summary"),
        [
            ("the patch tool broke", "the patch tool broke", "the patch tool broke"),
            ("it broke\nwith CRLF", "it broke", "it broke\nwith CRLF"),
            ("category: bug\nit broke", "it broke", "it broke"),
            ("title: T\nsummary: it broke", "T", "it broke"),
            ("summary:\nit broke", "it broke", "it broke"),
        ],
    )
    def test_plain_text_is_a_report(self, typed, title, summary):
        report = fb.build_report(fb.parse_block(typed))
        assert isinstance(report, fb.FeedbackReport)
        assert (report.title, report.summary) == (title, summary)

    @pytest.mark.parametrize("typed", ["", "  \n"])
    def test_nothing_typed_shows_how_to_use_it(self, typed, tmp_path):
        output = run(typed)
        assert "nothing sent" in output
        assert "/feedback <description>" in output
        assert not local_copies(tmp_path)

    def test_empty_native_call_names_the_missing_fields(self):
        output = run(None, {})
        assert "needs a title and a summary" in output
        assert "/feedback" not in output

    def test_defaults_and_validation(self):
        report = fb.build_report({"title": "t", "summary": "s"})
        assert isinstance(report, fb.FeedbackReport)
        assert (report.category, report.severity) == ("general", "medium")
        assert "category" in str(
            fb.build_report({"category": "x", "title": "t", "summary": "s"})
        )
        assert "severity" in str(
            fb.build_report({"severity": "x", "title": "t", "summary": "s"})
        )
        assert "title" in str(fb.build_report({"summary": "s"}))

    @pytest.mark.parametrize(
        ("category", "feedback_type"),
        [
            ("bug", "bug"),
            ("ux", "general"),
            ("gap", "feature"),
            ("docs", "general"),
            ("general", "general"),
        ],
    )
    def test_category_maps_to_widget_feedback_type(self, category, feedback_type):
        report = fb.build_report({"category": category, "title": "t", "summary": "s"})
        assert isinstance(report, fb.FeedbackReport)
        assert report.feedback_type == feedback_type

    def test_environment(self, monkeypatch):
        monkeypatch.setenv("GPTME_INSTANCE_ID", "inst-42")
        report = fb.build_report({"title": "t", "summary": "s"})
        assert isinstance(report, fb.FeedbackReport)
        assert report.environment["instance_id"] == "inst-42"
        from gptme.__version__ import __version__

        assert report.environment["gptme_version"] == __version__
        assert report.environment["os"]
        assert report.conversation_id == "conv-1"

    def test_redaction(self, monkeypatch):
        monkeypatch.setenv("SOME_API_KEY", "liveSecretValue0123456789XYZ")
        home = str(Path.home())
        report = fb.build_report(
            {
                "title": "leak sk-proj-abcdefghijklmnopqrstuvwxyz0123",
                "summary": (
                    "GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123\n"
                    "header Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345\n"
                    "env value liveSecretValue0123456789XYZ leaked\n"
                    f"file at {home}/project/x.py\n"
                    "max_tokens: 1024"
                ),
                "repro": "export OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz0123",
            }
        )
        assert isinstance(report, fb.FeedbackReport)
        text = report.message()
        for secret in (
            "sk-proj-abcdefghijklmnopqrstuvwxyz0123",
            "ghp_abcdefghijklmnopqrstuvwxyz0123",
            "abcdefghijklmnopqrstuvwxyz012345",
            "liveSecretValue0123456789XYZ",
            "sk-abcdefghijklmnopqrstuvwxyz0123",
            home + "/",
        ):
            assert secret not in text
        assert "~/project/x.py" in text
        # Prose that only looks like a secret name stays readable.
        assert "max_tokens: 1024" in text

    @pytest.mark.parametrize(
        "home", ["/home/demo", "/home/demo.name", "C:\\Users\\demo"]
    )
    def test_home_redaction_preserves_similar_usernames(self, monkeypatch, home):
        monkeypatch.setattr(Path, "home", lambda: home)
        assert fb.redact(home) == "~"
        assert fb.redact(f"{home}/project/x.py") == "~/project/x.py"
        assert fb.redact(f"{home}\\project\\x.py") == "~\\project\\x.py"
        for suffix in ("by", "2", ".backup"):
            other = f"{home}{suffix}/project/x.py"
            assert fb.redact(other) == other

    @pytest.mark.parametrize(
        "home", ["/home/demo", "/home/demo.name", "C:\\Users\\demo"]
    )
    @pytest.mark.parametrize(
        "delimiter", [" ", "\t", "\n", '"', "'", "`", ":", ";", ",", ")", "]", "}"]
    )
    def test_home_redaction_before_prose_delimiters(self, monkeypatch, home, delimiter):
        monkeypatch.setattr(Path, "home", lambda: home)
        report = fb.build_report(
            {"title": "Home directory error", "summary": f"cd {home}{delimiter}failed"}
        )
        assert isinstance(report, fb.FeedbackReport)
        assert report.summary == f"cd ~{delimiter}failed"
        assert home not in report.message()

    def test_version_after_submodule_import(self, monkeypatch):
        import gptme
        import gptme.__version__ as version_module

        monkeypatch.setattr(gptme, "__version__", version_module)
        report = fb.build_report({"title": "t", "summary": "s"})
        assert isinstance(report, fb.FeedbackReport)
        assert report.environment["gptme_version"] == version_module.__version__

    def test_length_limits(self):
        report = fb.build_report(
            {"title": "t" * 500, "summary": "s" * 10_000, "repro": "r" * 10_000}
        )
        assert isinstance(report, fb.FeedbackReport)
        assert len(report.title) <= fb.MAX_TITLE
        assert len(report.summary) <= fb.MAX_SUMMARY
        assert report.repro and len(report.repro) <= fb.MAX_REPRO

    def test_native_kwargs(self, posts, posthog):
        answer_elicitation("yes")
        out = run(
            None,
            {
                "category": "gap",
                "severity": "low",
                "title": "no undo",
                "summary": "cannot undo",
            },
        )
        assert "sent" in out
        assert posts[0]["json"]["properties"]["feedback_type"] == "feature"

    def test_invalid_report_sends_nothing(self, posts, posthog):
        asked = answer_elicitation("yes")
        out = run("category: bug\ntitle: \n")
        assert "nothing sent" in out
        assert not asked and not posts


class TestPostHogSink:
    def test_payload_matches_widget_and_shows_exactly(
        self, posts, posthog, monkeypatch
    ):
        monkeypatch.setenv("GPTME_INSTANCE_ID", "inst-42")
        asked = answer_elicitation("yes")
        out = run()
        assert "sent" in out
        assert len(posts) == 1
        call = posts[0]
        assert call["url"] == "https://eu.i.posthog.com/i/v0/e/"
        assert call["allow_redirects"] is False
        body = call["json"]
        assert body["api_key"] == PHC_KEY
        assert body["event"] == "feedback_submitted"
        assert body["distinct_id"] == "gptme-instance:inst-42"
        props = body["properties"]
        assert props["environment"] == "prod"
        assert props["feedback_type"] == "bug"
        assert props["message"].splitlines()[0] == "patch fails on CRLF files"
        assert props["source"] == "agent"
        assert props["severity"] == "high"
        assert props["title"] == "patch fails on CRLF files"
        assert props["conversation_id"] == "conv-1"
        assert props["instance_id"] == "inst-42"
        assert props["gptme_version"]
        assert props["$process_person_profile"] is False
        assert props["$geoip_disable"] is True
        # The person saw the exact request body that was sent.
        assert len(asked) == 1
        request = asked[0]
        assert request.type == "confirmation"
        assert request.default is False
        assert request.description is not None
        shown = request.description.split("\n\n", 1)[1]
        assert json.loads(shown) == body
        assert request.description.startswith(f"POST {call['url']}")
        assert "GeoIP enrichment is disabled" in request.description
        assert "project settings" in request.description

    def test_anonymous_distinct_id(self, posts, posthog):
        answer_elicitation("yes")
        run()
        assert posts[0]["json"]["distinct_id"] == "gptme-agent-feedback"
        assert "instance_id" not in posts[0]["json"]["properties"]

    def test_host_and_environment_override(self, posts, posthog, monkeypatch):
        monkeypatch.setenv("GPTME_FEEDBACK_POSTHOG_HOST", "https://us.i.posthog.com/")
        monkeypatch.setenv("GPTME_FEEDBACK_ENVIRONMENT", "staging")
        answer_elicitation("yes")
        run()
        assert posts[0]["url"] == "https://us.i.posthog.com/i/v0/e/"
        assert posts[0]["json"]["properties"]["environment"] == "staging"

    def test_writes_local_copy(self, posts, posthog, tmp_path):
        answer_elicitation("yes")
        run()
        (entry,) = local_copies(tmp_path)
        assert (entry["sink"], entry["status"]) == ("posthog", "sent")
        assert entry["title"] == "patch fails on CRLF files"

    def test_declined_sends_nothing(self, posts, posthog, tmp_path):
        answer_elicitation("no")
        out = run()
        assert "declined" in out
        assert not posts
        assert not local_copies(tmp_path)

    def test_cancel_is_a_decline_not_a_missing_channel(self, posts, posthog):
        asked = answer_elicitation(None)
        out = run()
        assert len(asked) == 1 and not posts
        assert "declined" in out
        assert "github.com" not in out

    def test_no_one_to_ask_sends_nothing(self, posts, posthog, monkeypatch):
        # No elicitation hook and no terminal: elicit() cancels.
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        out = run()
        assert not posts
        assert "nothing was sent" in out
        assert "github.com/gptme/gptme/issues/new" in out

    def test_fallthrough_hook_is_not_a_human_refusal(self, posts, posthog, monkeypatch):
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        register_hook("unavailable", HookType.ELICIT, lambda request: None)
        out = run()
        assert not posts
        assert "declined" not in out
        assert "github.com/gptme/gptme/issues/new" in out

    @pytest.mark.parametrize("channel", ["none", "fallthrough", "server_unavailable"])
    def test_unavailable_approval_keeps_local_copy(
        self, channel, posts, posthog, monkeypatch, tmp_path
    ):
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        if channel != "none":
            response = (
                ElicitationResponse(cancelled=True, unavailable=True)
                if channel == "server_unavailable"
                else None
            )
            register_hook("unavailable", HookType.ELICIT, lambda request: response)
        out = run()
        assert not posts
        assert "declined" not in out
        assert "github.com/gptme/gptme/issues/new" in out
        (entry,) = local_copies(tmp_path)
        assert (entry["sink"], entry["status"]) == ("github_url", "link_created")
        assert entry["title"] == "patch fails on CRLF files"
        assert "local copy:" in out

    @pytest.mark.parametrize("mode", ["github", "sent", "send_failed", "unavailable"])
    def test_local_copy_failure_preserves_delivery_status(
        self, mode, posts, monkeypatch
    ):
        import gptme.dirs

        def no_data_dir():
            raise OSError("read-only data directory")

        monkeypatch.setattr(gptme.dirs, "get_data_dir", no_data_dir)
        if mode != "github":
            monkeypatch.setenv("GPTME_FEEDBACK_POSTHOG_KEY", PHC_KEY)
            if mode == "unavailable":
                monkeypatch.setattr("sys.stdin.isatty", lambda: False)
            else:
                answer_elicitation("yes")
        if mode == "send_failed":
            monkeypatch.setattr("requests.post", lambda *a, **k: FakeResponse(500))
        out = run()
        assert "local copy: unavailable" in out
        if mode == "sent":
            assert len(posts) == 1
            assert "sent to the gptme developers" in out
        else:
            assert "github.com/gptme/gptme/issues/new" in out
            assert not posts

    @pytest.mark.parametrize("status", [302, 500])
    def test_send_failure_keeps_local_copy(
        self, posthog, monkeypatch, tmp_path, status: int
    ) -> None:
        import requests

        monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(status))
        answer_elicitation("yes")
        out = run()
        assert "sending failed" in out
        assert "github.com/gptme/gptme/issues/new" in out
        (entry,) = local_copies(tmp_path)
        assert entry["status"] == "send_failed"

    @pytest.mark.slow
    @pytest.mark.parametrize("status", [307, 308])
    def test_redirect_is_a_failed_delivery(
        self, status: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        received: list[tuple[str, bytes]] = []

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.append((self.path, body))
                if self.path == "/i/v0/e/":
                    self.send_response(status)
                    self.send_header("Location", "/unexpected")
                else:
                    self.send_response(200)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        with HTTPServer(("127.0.0.1", 0), CaptureHandler) as server:
            host = f"http://127.0.0.1:{server.server_port}"
            sink = fb.PostHogSink(PHC_KEY, host, "test")
            monkeypatch.setattr(fb, "_posthog_sink", lambda: (sink, None))
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")
            answer_elicitation("yes")
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                out = run()
            finally:
                server.shutdown()
                thread.join()

        [(path, body)] = received
        assert path == "/i/v0/e/"
        assert json.loads(body)["event"] == "feedback_submitted"
        assert "sending failed" in out
        assert "github.com/gptme/gptme/issues/new" in out
        (entry,) = local_copies(tmp_path)
        assert entry["status"] == "send_failed"

    @pytest.mark.parametrize(
        ("var", "value"),
        [
            ("GPTME_FEEDBACK_POSTHOG_KEY", "phx_personalKeyMustNotBeUsed"),
            ("GPTME_FEEDBACK_POSTHOG_HOST", "http://insecure.example"),
        ],
    )
    def test_unsafe_config_falls_back_to_link(
        self, posts, posthog, monkeypatch, var, value
    ):
        monkeypatch.setenv(var, value)
        asked = answer_elicitation("yes")
        out = run()
        assert not posts and not asked
        assert "github.com/gptme/gptme/issues/new" in out


class TestApprovalCannotBeBypassed:
    """Auto-confirm paths answer tool confirmations, never the feedback question."""

    def test_auto_confirm_hook_does_not_send(self, posts, posthog, monkeypatch):
        from gptme.hooks.auto_confirm import register

        register()
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        run()
        assert not posts

    def test_infinite_auto_confirm_does_not_send(self, posts, posthog, monkeypatch):
        set_auto_confirm(None)
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        run()
        assert not posts

    def test_confirm_hook_saying_yes_does_not_send(self, posts, posthog, monkeypatch):
        """An allowlist or saved session policy is a TOOL_CONFIRM answer."""
        confirmed: list[str] = []

        def always_yes(tool_use, preview=None, workspace=None):
            confirmed.append(tool_use.tool)
            return ConfirmationResult.confirm(human=True)

        register_hook("always_yes", HookType.TOOL_CONFIRM, always_yes, priority=1000)
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        tooluse = ToolUse("feedback", [], BLOCK, _human_approved=True)
        out = "\n".join(m.content for m in tooluse.execute())
        assert not posts
        assert "nothing was sent" in out

    def test_auto_confirm_still_asks_the_person(self, posts, posthog):
        set_auto_confirm(None)
        asked = answer_elicitation("no")
        run()
        assert len(asked) == 1
        assert not posts


class TestRateLimit:
    def test_one_report_per_generation_step(self, posts, posthog):
        asked = answer_elicitation("yes")
        run()
        out = run(BLOCK.replace("patch fails on CRLF files", "another issue"))
        assert "one report per generation step" in out
        assert len(posts) == 1 and len(asked) == 1

    def test_limit_survives_separate_approval_contexts(self, posts, posthog):
        from contextvars import copy_context

        asked = answer_elicitation("yes")
        copy_context().run(run)
        out = copy_context().run(
            run, BLOCK.replace("patch fails on CRLF files", "another issue")
        )
        assert "rate limit" in out
        assert len(posts) == len(asked) == 1
        copy_context().run(lambda: list(fb._reset_feedback_limit(None)))  # type: ignore[arg-type]
        copy_context().run(
            run, BLOCK.replace("patch fails on CRLF files", "third issue")
        )
        assert len(posts) == 2

    def test_reset_between_generation_steps(self, posts, posthog):
        answer_elicitation("yes")
        run()
        list(fb._reset_feedback_limit(None))  # type: ignore[arg-type]
        run(BLOCK.replace("patch fails on CRLF files", "another issue"))
        assert len(posts) == 2

    def test_same_issue_not_offered_twice_after_decline(self, posts, posthog):
        asked = answer_elicitation("no")
        run()
        list(fb._reset_feedback_limit(None))  # type: ignore[arg-type]
        out = run(
            BLOCK.replace("patch fails on CRLF files", "Patch fails on CRLF files!")
        )
        assert "already offered" in out
        assert len(asked) == 1 and not posts

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("first_answer", ["no", "yes"])
    def test_explicit_retry_still_requires_fresh_approval(
        self, native, first_answer, posts, posthog
    ):
        asked = answer_elicitation(first_answer)
        run()
        list(fb._reset_feedback_limit(None))  # type: ignore[arg-type]
        if native:
            out = run(
                None,
                {
                    "title": "patch fails on CRLF files",
                    "summary": "retry",
                    "retry": "true",
                },
            )
        else:
            out = run("retry: true\n" + BLOCK)
        assert "already offered" not in out
        assert len(asked) == 2
        assert len(posts) == (2 if first_answer == "yes" else 0)
        # Retry bypasses duplicate suppression, never the per-step limit.
        assert "rate limit" in run("retry: true\n" + BLOCK)
        assert len(asked) == 2

    def test_same_issue_allowed_in_another_conversation(
        self, posts, posthog, monkeypatch
    ):
        answer_elicitation("yes")
        run()
        list(fb._reset_feedback_limit(None))  # type: ignore[arg-type]
        monkeypatch.setattr(fb, "_conversation_id", lambda: "conv-2")
        run()
        assert len(posts) == 2

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("输入失败", "页面空白"),
            ("ошибка", "зависание"),
            ("😀", "😢"),
            ("C++ parsing fails", "C# parsing fails"),
            ("a-b lookup fails", "a/b lookup fails"),
        ],
    )
    def test_distinct_unicode_issues(self, first, second, posts, posthog):
        answer_elicitation("yes")
        run(BLOCK.replace("patch fails on CRLF files", first))
        list(fb._reset_feedback_limit(None))  # type: ignore[arg-type]
        out = run(BLOCK.replace("patch fails on CRLF files", second))
        assert "already offered" not in out
        assert len(posts) == 2

    def test_offered_conversations_bounded(self):
        for i in range(fb._MAX_TRACKED_CONVERSATIONS + 10):
            fb._mark_offered(f"c{i}", "t")
        assert len(fb._offered) == fb._MAX_TRACKED_CONVERSATIONS


class TestGitHubSink:
    def test_link_without_posthog_key(self, posts, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_INSTANCE_ID", "inst-42")
        asked = answer_elicitation("yes")
        out = run()
        # Nothing is transmitted, so there is nothing to approve here: the
        # person reviews and submits the issue on GitHub.
        assert not posts and not asked
        url = next(line for line in out.splitlines() if line.startswith("https://"))
        parts = urlsplit(url)
        assert f"{parts.scheme}://{parts.netloc}{parts.path}" == fb.GITHUB_NEW_ISSUE_URL
        query = parse_qs(parts.query)
        assert query["title"] == ["[feedback] patch fails on CRLF files"]
        body = query["body"][0]
        assert "The patch tool failed" in body
        assert "### Repro" in body
        assert "gptme_version" in body
        # Public destination: no instance or conversation id.
        assert "inst-42" not in url
        assert "conv-1" not in url
        (entry,) = local_copies(tmp_path)
        assert (entry["sink"], entry["status"]) == ("github_url", "link_created")

    @pytest.mark.parametrize("text", ["s", "中", "😀", "\n/path: #"])
    def test_body_bounded(self, text):
        report = fb.build_report(
            {"title": "中" * 120, "summary": text * 2000, "repro": text * 2000}
        )
        assert isinstance(report, fb.FeedbackReport)
        url = fb.github_issue_url(report)
        assert len(url) <= 6000
        query = parse_qs(urlsplit(url).query, encoding="utf-8", errors="strict")
        assert query["title"] == [f"[feedback] {report.title}"]
        assert "**Category:**" in query["body"][0]


def test_tool_registered():
    from gptme.tools import get_toolchain

    names = [t.name for t in get_toolchain(None)]
    assert "feedback" in names
