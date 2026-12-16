"""LogManager.write retries once when a concurrent writer wins every re-read.

gptme/gptme#6364 item 1: ``Log._write_jsonl`` raises EAGAIN after its bounded
re-reads, and nothing caught it, so the CLI chat loop crashed and the server
POST returned 500 without saving the message.

The reply is appended *after* the race is injected, so it is still unsaved when
the first attempt loses. Asserting the transcript afterwards then proves the
retry wrote it; appending before the patch would leave both rows on disk and the
assertion would hold even if the retry dropped the reply.
"""

import errno
import json
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.message import Message


def _lost_race(
    monkeypatch: pytest.MonkeyPatch, losses: int, err: int = errno.EAGAIN
) -> list[Path]:
    real = Log._write_jsonl
    calls: list[Path] = []

    def flaky(self, output, *args, **kwargs):
        if Path(output).name == "conversation.jsonl":
            calls.append(Path(output))
            if len(calls) <= losses:
                raise BlockingIOError(err, "transcript changed during rewrite", output)
        return real(self, output, *args, **kwargs)

    monkeypatch.setattr(Log, "_write_jsonl", flaky)
    return calls


def _manager(tmp_path: Path) -> LogManager:
    """Persist the prompt only; the reply is appended once the race is armed."""
    manager = LogManager(
        [Message("user", "prompt")], logdir=tmp_path / "conv", lock=False
    )
    manager.write()
    return manager


def _contents(tmp_path: Path) -> list[str]:
    lines = (tmp_path / "conv" / "conversation.jsonl").read_text().splitlines()
    return [json.loads(line)["content"] for line in lines]


def test_write_retries_once_after_a_lost_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = _manager(tmp_path)
    assert _contents(tmp_path) == ["prompt"]
    calls = _lost_race(monkeypatch, losses=1)

    # The CLI chat loop and the server both append through this method.
    manager.append(Message("assistant", "reply"))

    assert len(calls) == 2
    assert _contents(tmp_path) == ["prompt", "reply"]


def test_write_raises_when_the_retry_also_loses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = _manager(tmp_path)
    calls = _lost_race(monkeypatch, losses=2)

    with pytest.raises(BlockingIOError) as exc:
        manager.append(Message("assistant", "reply"))

    assert exc.value.errno == errno.EAGAIN
    assert len(calls) == 2  # one retry, not a loop
    assert _contents(tmp_path) == ["prompt"]
    assert [message.content for message in manager.log] == ["prompt", "reply"]

    # The exhausted race must not discard the pending reply: a later save works.
    manager.write()
    assert len(calls) == 3
    assert _contents(tmp_path) == ["prompt", "reply"]


def test_write_propagates_other_errnos_without_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = _manager(tmp_path)
    calls = _lost_race(monkeypatch, losses=1, err=errno.EIO)

    with pytest.raises(BlockingIOError) as exc:
        manager.append(Message("assistant", "reply"))

    assert exc.value.errno == errno.EIO
    assert len(calls) == 1  # only EAGAIN is retried
    assert _contents(tmp_path) == ["prompt"]
    assert [message.content for message in manager.log] == ["prompt", "reply"]

    # Even a non-retryable error must leave the reply available for a later save.
    manager.write()
    assert len(calls) == 2
    assert _contents(tmp_path) == ["prompt", "reply"]
