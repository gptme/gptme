"""An ``@file`` that matches no file must not pass in silence."""

import logging
from pathlib import Path

import pytest

from gptme.message import Message
from gptme.util.context import include_paths


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    (tmp_path / "notes.txt").write_text("the heating is broken")
    return tmp_path


def _warnings(prompt: str, caplog: pytest.LogCaptureFixture) -> tuple[Message, str]:
    with caplog.at_level(logging.WARNING, logger="gptme.util.context"):
        msg = include_paths(Message("user", prompt))
    return msg, "\n".join(r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "name", ["invioce.pdf", "photo.PNG", "bills/january.xlsx", "~/no-such-notes.md"]
)
def test_a_mistyped_file_is_named(name: str, caplog: pytest.LogCaptureFixture):
    msg, warnings = _warnings(f"compare @{name}, and @notes.txt.", caplog)

    assert warnings == f"Not attached, no such file: @{name}"
    assert "the heating is broken" in msg.content


def test_a_wildcard_says_what_to_do(caplog: pytest.LogCaptureFixture):
    _, warnings = _warnings("what do I pay? @*.pdf", caplog)

    assert warnings.startswith("Not attached, no such file: @*.pdf (wildcards")


@pytest.mark.parametrize(
    "prompt",
    [
        "ask @alice and @bob.smith",
        "mail me @example.com or @gptme.ai",
        "why does @app.route('/') need @functools.cache?",
        "install @types/node and @vue/compiler-sfc",
        "see @notes.txt",
        "invioce.pdf is a name I only mention",
        "```\n@invioce.pdf\n```",
    ],
)
def test_other_text_stays_quiet(prompt: str, caplog: pytest.LogCaptureFixture):
    assert _warnings(prompt, caplog)[1] == ""
