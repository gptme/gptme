"""Text that is not valid UTF-8 reaches the model instead of ending the conversation."""

import base64
import json
import os

import pytest

from gptme import llm
from gptme.llm import llm_anthropic, llm_openai
from gptme.llm.models import get_model
from gptme.llm.utils import encodable_messages
from gptme.logmanager import LogManager
from gptme.message import Message

# How Python passes on `gptme "review $(git diff)"` when a file in the diff is Latin-1.
LATIN1 = os.fsdecode(b"caf\xe9 au lait")

pytestmark = pytest.mark.skipif(os.name == "nt", reason="arguments are not bytes")


@pytest.mark.parametrize("name", ["chat", "stream"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_every_request_can_be_encoded(monkeypatch, provider, name):
    sent = []

    def send(messages, *args, **kwargs):
        sent.extend(messages)
        return ("ok", None) if name == "chat" else iter(["ok"])

    monkeypatch.setattr(f"gptme.llm.llm_{provider}.{name}", send)
    call = llm._chat_complete if name == "chat" else llm._stream
    messages = [Message("system", f"Folder: {LATIN1}"), Message("user", LATIN1)]
    call(messages, f"{provider}/some-model", None)

    assert [m.content for m in sent] == [
        "Folder: caf\ufffd au lait",
        "caf\ufffd au lait",
    ]
    assert messages[1].content == LATIN1, "the caller's message was changed"


def test_a_saved_conversation_can_go_on(tmp_path):
    log = LogManager(logdir=tmp_path / "chat")
    log.append(Message("user", LATIN1))
    log.write()
    saved = LogManager.load(tmp_path / "chat", lock=False).log.messages

    assert saved[-1].content == LATIN1  # the log still has the exact file name
    assert encodable_messages(saved)[-1].content == "caf\ufffd au lait"


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAA"
    "AABJRU5ErkJggg=="
)


@pytest.mark.parametrize(
    "content",
    [PNG, b"not a picture", b"\0\0\0\x18ftypheic"],
    ids=["png", "broken", "broken-heic"],
)
@pytest.mark.parametrize("model", ["openai/gpt-4o", "openai/gpt-3.5-turbo", None])
def test_a_picture_with_such_a_name(tmp_path, model, content, caplog):
    picture = tmp_path / os.fsdecode(b"caf\xe9.png")
    try:
        picture.write_bytes(content)
    except OSError:
        pytest.skip("this file system only takes UTF-8 names")
    message = {"role": "user", "content": "look", "files": [str(picture)]}
    if model:
        out = llm_openai._process_file(message, get_model(model))
    else:
        out = llm_anthropic._process_file(message)

    sent = json.dumps(out, ensure_ascii=False).encode("utf-8")
    assert "caf\ufffd.png".encode() in sent
    # xdist also sends captured logs as UTF-8, even when the test passes.
    caplog.text.encode("utf-8")


def test_other_text_is_left_alone():
    plain = Message("user", "café 😀")
    assert encodable_messages([plain])[0] is plain
    # JSON can carry an emoji as two halves.
    halves = Message("user", "\ud83d\ude00 \ud83d")
    assert encodable_messages([halves])[0].content == "😀 \ufffd"
