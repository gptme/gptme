"""Credential shapes in MCP load previews, and look-alikes that must stay visible."""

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
        ["--redispass", SECRET],
        ["--stripeapikey", SECRET],
        [f"--awsaccesskey={SECRET}"],
        ["--geminiapikey", SECRET],
        [f"--rootpass={SECRET}"],
        ["--usertoken", SECRET],
        [f"https://x.example/a?sig={SECRET}"],
        [f"https://x.example/a?code={SECRET}"],
        [f"https://x.example/#/callback?code={SECRET}"],
        [f"https://user:{SECRET}#tail@x.example/a"],
        [f"https://user:{SECRET}?tail@x.example/a"],
        [f"postgres://user:{SECRET}#tail@db.example:5432/app"],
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
    ],
)
def test_preview_keeps_look_alikes_visible(arg: str) -> None:
    assert imports._shown_args("server", [arg]) == [arg]


def test_preview_masks_only_up_to_the_first_at() -> None:
    url = "https://user:p?w@host.example?x=a@b"
    assert imports._shown_args("server", [url]) == ["https://***@host.example?x=a@b"]


def test_preview_masks_lowercase_attached_container_env() -> None:
    """A lowercase "-epgpassword=x" fuses the same credential word: hidden too."""
    shown = imports._shown_args("docker", ["run", f"-epgpassword={SECRET}", "image"])
    assert SECRET not in " ".join(shown)


@pytest.mark.parametrize(
    "flag",
    ["--nopassword", "--skiptoken", "--withtoken", "--noSecret", "--disableapikey"],
)
def test_preview_keeps_operand_of_fused_switch_visible(flag: str) -> None:
    """A fused switch takes no value, so the package it precedes is shown."""
    assert imports._shown_args("npx", [flag, "my-pkg"]) == [flag, "my-pkg"]
