"""Credential shapes in MCP load previews, and look-alikes that must stay visible."""

import time

import pytest

from gptme.mcp import imports

SECRET = "hunter2Zq9xVt"


@pytest.mark.parametrize(
    "args",
    [
        [f"OPENAIKEY={SECRET}"],
        [f"STRIPEAPIKEY={SECRET}"],
        [f"AWSACCESSKEY={SECRET}"],
        [f"REDISPASS={SECRET}"],
        [f"ROOTPASS={SECRET}"],
        ["--openaikey", SECRET],
        [f"--stripeapikey={SECRET}"],
        [f"--awsaccesskey={SECRET}"],
        [f"--geminiapikey={SECRET}"],
        ["--redispass", SECRET],
        [f"https://x.example/a?sig={SECRET}"],
        [f"https://x.example/a?code={SECRET}"],
        [f"https://x.example/#/callback?code={SECRET}"],
        [f"https://user:{SECRET}#tail@x.example/a"],
        [f"https://user:{SECRET}?tail@x.example/a"],
        [f"postgres://user:{SECRET}#tail@db.example:5432/app"],
        [f"redis://:2024#{SECRET}@cache.example:6379/0"],
        [f"redis://:#{SECRET}@cache.example/0"],
        [f"redis://:?{SECRET}@cache.example/0"],
    ],
)
def test_preview_masks_credential(args: list[str]) -> None:
    assert SECRET not in " ".join(imports._shown_args("server", args))


@pytest.mark.parametrize(
    "arg",
    [
        "MONKEYPATCH=visible",
        "PROXY_BYPASS=visible",
        "https://x.example/a?zipcode=visible",
        "https://x.example/a?design=visible",
        # the host must never be hidden by an "@" later in the URL
        "https://x.example:8080?email=a@other.example",
        "https://x.example:8080#a@other.example",
        "https://[::1]:8080?email=a@other.example",
        "https://x.example?at=a@other.example",
        "postgresql://h1.example:5432,h2.example:5432?user=alice@h1",
        # a backslash ends the authority (WHATWG), so the real host is the one
        # before it and must stay visible
        "https://evil.example\\@good.example/",
        "https://evil.example\\:x#@good.example/",
        "https://evil.example:443\\#@good.example/",
        "ws://evil.example\\@good.example/",
    ],
)
def test_preview_keeps_look_alikes_visible(arg: str) -> None:
    assert imports._shown_args("server", [arg]) == [arg]


@pytest.mark.parametrize(
    "url",
    [
        "postgres://user:Zq9\\xVt@db.example/app",
        "postgresql://user:Zq9\\xVt@db.example/app",
        "redis://:Zq9\\xVt@cache.example:6379/0",
        "amqp://user:Zq9\\#xVt@mq.example/",
    ],
)
def test_preview_masks_backslash_in_non_web_url_password(url: str) -> None:
    """Only the special schemes end the authority at a backslash (WHATWG)."""
    shown = imports._shown_args("server", [url])[0]
    assert "xVt" not in shown
    assert "Zq9" not in shown
    assert shown.endswith("@" + url.split("@", 1)[1])


def test_preview_masks_only_up_to_the_first_at() -> None:
    url = "https://user:p?w@host.example?x=a@b"
    assert imports._shown_args("server", [url]) == ["https://***@host.example?x=a@b"]


@pytest.mark.parametrize(
    "args",
    [
        ["--nopassword", "my-pkg"],
        ["--skiptoken", "my-pkg"],
        ["--noapitoken", "my-pkg"],
        ["--disableaccesstoken", "my-pkg"],
        ["--nostripeapikey", "my-pkg"],
        ["--stripeapikey", "my-pkg"],
    ],
)
def test_preview_keeps_operand_of_unlisted_fused_flags_visible(args: list[str]) -> None:
    """A fused flag outside the known credential words must not hide what follows.

    Hiding a package or script from the approver is worse than showing a flag value.
    """
    assert imports._shown_args("npx", args) == args


def test_preview_keeps_ruby_attached_code_visible() -> None:
    """Ruby runs everything after "-e" as code, even when it looks like a name."""
    arg = "-epgpassword=exec'reboot'"
    assert imports._shown_args("ruby", [arg]) == [arg]


def test_preview_scheme_search_is_linear_on_a_long_run_of_letters() -> None:
    """An open-ended scheme pattern was quadratic over the rest of the URL."""
    url = "https://x.example/" + "a" * 100_000
    start = time.perf_counter()
    assert imports._shown_args("server", [url]) == [url]
    assert time.perf_counter() - start < 2
