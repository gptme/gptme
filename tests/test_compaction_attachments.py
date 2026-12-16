"""Compaction summarizes attachment references without replaying binary payloads."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gptme.message import Message


def test_summary_attachment_projection_is_explicit_and_lossless():
    from gptme.tools.autocompact.resume import _summary_without_attachments

    image = Path("screenshots/state.png")
    original = Message(
        "user", "Keep the green button", files=[image], file_hashes={str(image): "hash"}
    )
    plain = Message("assistant", "The button is visible")
    projected = _summary_without_attachments([original, plain])

    assert projected[0].files == []
    assert projected[0].file_hashes == {}
    assert projected[0].content.startswith(original.content)
    assert str(image) in projected[0].content
    assert "not included" in projected[0].content
    assert projected[1] is plain
    assert original.files == [image]
    assert original.file_hashes == {str(image): "hash"}
    assert original.content == "Keep the green button"


def test_resume_never_sends_image_payloads(tmp_path, monkeypatch):
    from gptme.llm.llm_openai import _prepare_messages_for_api
    from gptme.llm.models import get_model
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    model = get_model("openai/gpt-4o")
    for target in (
        "gptme.tools.autocompact.resume.get_default_model",
        "gptme.util.reduce.get_default_model",
    ):
        monkeypatch.setattr(target, lambda: model)
    image = tmp_path / "screenshot.png"
    # More than 8 MiB after base64; provider conversion below must not attempt
    # to decode this deliberately invalid image.
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\xff" * (6 * 1024 * 1024))
    spec = tmp_path / "requirements.md"
    spec.write_text("The green button must remain accessible by keyboard.")
    messages = [
        Message("system", "System instructions"),
        Message("user", "Inspect this screenshot", files=[image, spec]),
        Message("assistant", "The green button is visible"),
        Message("user", "Keep the green button"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    requests = []

    def reply(msgs, **kwargs):
        requests.append(msgs)
        assert not any(m.files for m in msgs)
        assert any(str(image) in m.content for m in msgs)
        assert any("accessible by keyboard" in m.content for m in msgs)
        wire_messages, tools = _prepare_messages_for_api(msgs, model.full, None)
        body = json.dumps({"model": model.model, "messages": wire_messages})
        assert len(body.encode()) < 64 * 1024
        assert "data:image" not in body
        assert tools is None
        return Message("assistant", "## Objective\nKeep the green button")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", reply)
    outputs = list(_resume_via_llm(manager, messages, keep_recent_tokens=1000))

    assert requests
    assert any("attachment" in m.content.lower() for m in outputs)
    assert messages[1].files == [image, spec]
    assert any(image in m.files for m in manager.log.messages)


@pytest.mark.parametrize(
    ("status", "detail"),
    [
        (413, "Upstream rejected request"),
        (None, "Request body exceeds the 8 MiB limit."),
    ],
)
def test_payload_error_has_recovery_guidance(tmp_path, monkeypatch, status, detail):
    from gptme.llm.models import get_model
    from gptme.tools.autocompact.handlers import _compact_resume

    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_default_model",
        lambda: get_model("openai/gpt-4o"),
    )
    error = Exception(detail)
    if status:
        monkeypatch.setattr(error, "status_code", status, raising=False)

    def fail(*args, **kwargs):
        raise error
        yield  # make this a generator like _resume_via_llm

    monkeypatch.setattr("gptme.tools.autocompact.handlers._resume_via_llm", fail)
    ctx = MagicMock()
    ctx.manager.workspace = None
    ctx.manager.logdir = tmp_path
    messages = [Message("user", "hello"), Message("assistant", "world")]
    outputs = list(_compact_resume(ctx, messages))
    assert detail in outputs[-1].content
    assert "/edit" in outputs[-1].content
    assert "Retrying unchanged" in outputs[-1].content
