"""A conversation without a chosen model gets the prompt of the model that answers.

The web UI sends no model until the user picks one. The prompt was then written
for "no model": it showed tool calls as text and asked reasoning models for
``<thinking>`` tags. Gemini 3 Flash copied that text (``@save: {...}``) instead
of calling the tools, and made up the result in 16 of 20 first requests with
0.40.0.
"""

import re
import uuid

import pytest

from gptme.llm.models import get_model

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

pytestmark = [pytest.mark.timeout(30)]

DEFAULT_MODEL = "gemini/gemini-3-flash-preview"


@pytest.fixture
def server_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "gptme.server.api_v2.get_default_model", lambda: get_model(DEFAULT_MODEL)
    )


def _core_prompt(client: FlaskClient, cid: str) -> str:
    log = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    return next(m["content"] for m in log if "# Tools Overview" in m["content"])


def _create(client: FlaskClient, chat: dict) -> str:
    cid = f"default-model-{uuid.uuid4().hex[:10]}"
    response = client.put(
        f"/api/v2/conversations/{cid}", json={"config": {"chat": chat}}
    )
    assert response.status_code == 200, response.get_json()
    return cid


@pytest.mark.usefixtures("server_default")
def test_prompt_without_a_model_is_the_one_for_the_default_model(
    client: FlaskClient,
) -> None:
    unpicked = _create(client, {})
    picked = _create(client, {"model": DEFAULT_MODEL})

    assert _core_prompt(client, unpicked) == _core_prompt(client, picked)
    # The default stays a default: only the prompt knows it.
    chat = client.get(f"/api/v2/conversations/{unpicked}/config").get_json()["chat"]
    assert not chat.get("model")


@pytest.mark.usefixtures("server_default")
def test_rebuilt_prompt_is_for_the_default_model_too(client: FlaskClient) -> None:
    """A config change rebuilds the prompt; that is a separate call."""
    cid = _create(client, {})

    response = client.patch(
        f"/api/v2/conversations/{cid}/config", json={"chat": {"name": "Squares"}}
    )

    assert response.status_code == 200
    prompt = _core_prompt(client, cid)
    assert f"Currently using model: {DEFAULT_MODEL}" in prompt
    assert "<thinking>" not in prompt
    assert not re.findall(r"^@\w+: \{", prompt, re.MULTILINE)


@pytest.mark.usefixtures("server_default")
def test_task_prompt_is_for_the_default_model_too(client: FlaskClient) -> None:
    """The step calls this model's tools natively, so no code blocks are explained."""
    response = client.post("/api/v2/tasks", json={"content": "Count to three"})

    assert response.status_code == 201, response.get_json()
    prompt = _core_prompt(client, response.get_json()["conversation_ids"][-1])
    assert f"Currently using model: {DEFAULT_MODEL}" in prompt
    assert "```save" not in prompt
