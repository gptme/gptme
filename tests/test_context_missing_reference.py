"""An ``@file`` that matches no file must not pass in silence."""

import errno
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

from gptme.message import Message
from gptme.util import context
from gptme.util.context import include_paths

_read = context._resource_to_codeblock


def _no_network(prompt: str, **kwargs):
    return None if "://" in prompt else _read(prompt, **kwargs)


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_AUTO_INCLUDE_PATHS", raising=False)
    # Not deleted: the variable also overrides the user's own config
    monkeypatch.setenv("GPTME_FRESH", "0")
    monkeypatch.setattr("gptme.util.context._resource_to_codeblock", _no_network)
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


@pytest.mark.parametrize(
    "ref", ["@notes.txt:10", "@notes.txt:10-20", "@notes.txt#L10", "@notes.txt#L10-L20"]
)
def test_unattached_line_reference_is_named(
    ref: str, caplog: pytest.LogCaptureFixture
) -> None:
    msg, warnings = _warnings(f"check {ref}, please", caplog)

    assert ref in warnings
    assert "the heating is broken" not in msg.content


def test_literal_file_with_line_suffix_wins(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (folder / "notes.txt#L10").write_text("literal name")
    msg, warnings = _warnings("read @notes.txt#L10", caplog)

    assert warnings == ""
    assert "literal name" in msg.content
    assert "the heating is broken" not in msg.content


@pytest.mark.parametrize("variable", ["GPTME_FRESH", "GPTME_AUTO_INCLUDE_PATHS"])
def test_every_context_mode_names_it(
    variable: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv(variable, "1")
    _, warnings = _warnings("compare @bills/typo.pdf and `@typo.pdf`", caplog)

    assert "@bills/typo.pdf" in warnings
    assert "@typo.pdf" in warnings


def test_an_unreadable_file_is_not_called_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(Path, "stat", Mock(side_effect=PermissionError))

    assert "no such file" not in _warnings("see @private/bill.pdf", caplog)[1]


def test_a_wildcard_says_what_to_do(caplog: pytest.LogCaptureFixture):
    _, warnings = _warnings("what do I pay? @*.pdf", caplog)

    assert warnings.startswith("Not attached, no such file: @*.pdf (wildcards")


def test_a_wildcard_says_what_to_do_on_windows(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    # What stat() raises there for a name with "*" in it (WinError 123)
    invalid_name = OSError(errno.EINVAL, "The filename syntax is incorrect")
    monkeypatch.setattr(Path, "stat", Mock(side_effect=invalid_name))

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
        "use `@pytest.fixture in conftest.py` with @next.js",
        "read @https://example.com/a.pdf later",
        "invioce.pdf is a name I only mention",
        "```\n@invioce.pdf\n```",
    ],
)
def test_other_text_stays_quiet(prompt: str, caplog: pytest.LogCaptureFixture):
    assert _warnings(prompt, caplog)[1] == ""
