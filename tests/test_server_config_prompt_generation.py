"""Config PATCH replaces runtime prompt generations as well as startup prompts."""

from uuid import uuid4

import pytest

pytest.importorskip("flask", reason="install server extras (-E server)")

from flask.testing import FlaskClient  # fmt: skip

from gptme.hooks.agents_md_inject import (
    _current_prompt_messages,
    _derive_loaded_files_from_log,
)
from gptme.logmanager import LogManager
from gptme.logmanager.manager import prepare_messages
from gptme.message import Message

pytestmark = [pytest.mark.timeout(15)]


@pytest.mark.parametrize("runtime_generations", [0, 1, 2])
def test_patch_replaces_all_prompt_generations(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch, runtime_generations: int
) -> None:
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")
    cid = f"test-patch-generation-{uuid4().hex}"
    created = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "config": {
                "chat": {"tools": [], "system_prompt": "Original startup prompt"}
            }
        },
    )
    assert created.status_code == 200

    with LogManager.load(cid, lock=True) as manager:
        workspace = manager.workspace
        assert workspace is not None
        (workspace / "AGENTS.md").write_text(
            "New workspace instructions", encoding="utf-8"
        )
        manager.append(Message("user", "Keep this question"))
        for i in range(runtime_generations):
            manager.append(
                Message(
                    "system",
                    f"Superseded runtime prompt {i}",
                    pinned=True,
                    hide=True,
                    metadata={"prompt_generation": f"runtime-{i}"},
                )
            )
        manager.append(Message("system", "Keep this unrelated notice"))
        manager.append(Message("assistant", "Keep this answer"))
        manager.write()

    patched = client.patch(
        f"/api/v2/conversations/{cid}/config",
        json={
            "chat": {
                "prompt": "Replacement base prompt",
                "system_prompt": "New PATCH prompt",
            }
        },
    )
    assert patched.status_code == 200

    # Reload from disk, as a later server request with fresh ContextVars would.
    with LogManager.load(cid, lock=True) as manager:
        prompt_messages = _current_prompt_messages(manager.log)
        prompt = "\n".join(m.content for m in prompt_messages)
        assert "Replacement base prompt" in prompt
        assert "New PATCH prompt" in prompt
        assert "Original startup prompt" not in prompt
        assert "Superseded runtime prompt" not in prompt
        assert str(workspace / "AGENTS.md") in _derive_loaded_files_from_log(
            manager.log
        )

        prepared = prepare_messages(
            manager.log.messages, workspace=workspace, limit=False
        )
        provider_prompt = "\n".join(m.content for m in prepared)
        assert "Replacement base prompt" in provider_prompt
        assert "New PATCH prompt" in provider_prompt
        assert "Original startup prompt" not in provider_prompt
        assert "Superseded runtime prompt" not in provider_prompt
        for content in (
            "Keep this question",
            "Keep this unrelated notice",
            "Keep this answer",
        ):
            assert content in provider_prompt
        assert [m.content for m in manager.log.messages if m.role == "user"] == [
            "Keep this question"
        ]
        assert [m.content for m in manager.log.messages if m.role == "assistant"] == [
            "Keep this answer"
        ]
