"""A local model that doesn't fit into memory: say so, and don't load it again."""

import httpx2
import openai
import pytest

from gptme.llm import llm_openai, mark_llm_reply_origin, recovery


def _server_error(message: str, status: int = 500) -> openai.InternalServerError:
    """What the SDK raises for an error body as Ollama's /v1 sends it."""
    client = openai.OpenAI(
        api_key="x",
        base_url="http://127.0.0.1:11434/v1",
        max_retries=0,
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(
                lambda _request: httpx2.Response(
                    status, json={"error": {"message": message, "type": "api_error"}}
                )
            )
        ),
    )
    with pytest.raises(openai.InternalServerError) as exc:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
    return exc.value


@pytest.mark.parametrize(
    "message",
    [
        "llama-server process has terminated: signal: killed",
        "llama runner process has terminated: signal: killed",
        "llama runner process has terminated: error loading model: "
        "unable to allocate CUDA0 buffer",
        "llama-server process has terminated: exit status 1: cudaMalloc failed",
        "model requires more system memory (9.4 GiB) than is available (5.1 GiB)",
    ],
)
def test_out_of_memory_is_explained_and_not_replayed(message: str) -> None:
    error = _server_error(message)
    mark_llm_reply_origin(error)
    mark_llm_reply_origin(error)  # nested calls mark it again
    assert message in str(error)
    assert str(error).count("not enough memory for this model") == 1
    assert not recovery.is_transient_provider_error(error)
    with pytest.raises(openai.InternalServerError):  # the adapter's own retry loop
        llm_openai._handle_openai_transient_error(error, 0, 5, 0)


@pytest.mark.parametrize(
    ("message", "status"),
    [
        ("llama-server process has terminated: exit status 2", 500),
        ("The server had an error processing your request", 500),
        # Somebody else's server: the next request may reach another machine.
        ("CUDA out of memory", 500),
        ("llama runner process has terminated: signal: killed", 503),
    ],
)
def test_other_server_errors_are_still_replayed(message: str, status: int) -> None:
    error = _server_error(message, status)
    mark_llm_reply_origin(error)
    assert "not enough memory" not in str(error)
    assert recovery.is_transient_provider_error(error)
