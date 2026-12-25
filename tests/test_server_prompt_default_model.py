"""A conversation without a chosen model gets the prompt of the model that answers.

The web UI sends no model until the user picks one. The prompt was then written
for "no model": it showed tool calls as text without arguments (``@save: {}``)
and asked reasoning models for ``<thinking>`` tags. Gemini 3 Flash copied that
text instead of calling the tools and made up the result, in 9 of 10 first
requests with 0.40.0.
"""

import contextvars
import re
import uuid

import pytest

from gptme.llm.models import get_model
from gptme.prompts import prompt_tools
from gptme.tools import clear_tools, get_toolchain, get_tools, tools_initialized

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

pytestmark = [pytest.mark.timeout(30)]

DEFAULT_MODEL = "gemini/gemini-3-flash-preview"
EMPTY_CALL = re.compile(r"^@\w+: \{\}", re.MULTILINE)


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


def _tool_docs(model: str | None) -> str:
    """The tool docs as a server request writes them: no tools loaded yet."""

    def write() -> str:
        clear_tools()
        docs = "".join(
            m.content
            for m in prompt_tools(
                get_toolchain(["save", "shell"]), tool_format="tool", model=model
            )
        )
        assert not tools_initialized()
        assert get_tools() == []
        return docs

    return contextvars.copy_context().run(write)


def test_examples_have_their_arguments_before_tools_are_loaded() -> None:
    docs = _tool_docs("openai/gpt-4o-mini")

    assert not EMPTY_CALL.findall(docs)
    assert '"path": "hello.py"' in docs
    assert '"command": "ls"' in docs
