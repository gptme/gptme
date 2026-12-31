"""Summary completion with a bounded fallback for unavailable models."""

import logging

from ..message import Message

logger = logging.getLogger(__name__)


def complete_summary(messages: list[Message], main_model: str) -> str:
    """Retry once with the caller's main model if the summary model is refused.

    Only a model that is not found (404) or not paid for (402) warrants the
    fallback: credits can cover the main model and not the summary model, as
    the free ones on gptme.ai do. Authentication, rate limits, and network
    failures retain their original error and retry policy.
    No process-global negative cache: availability can differ by credentials.
    """
    from anthropic import APIStatusError as AnthropicStatusError
    from openai import APIStatusError
    from requests import HTTPError

    from ..llm import _chat_complete
    from ..llm.models.resolution import get_model, get_summary_model_for

    main_model = get_model(main_model).full
    summary_model = get_summary_model_for(main_model)

    def _complete(model: str) -> str:
        response, metadata = _chat_complete(messages, model, None)
        if metadata and metadata.get("incomplete"):
            raise RuntimeError(
                "Summary was cut off at the output token limit; retry with "
                "less content or a larger max_tokens"
            )
        return response

    try:
        response = _complete(summary_model)
    except (APIStatusError, AnthropicStatusError, HTTPError) as error:
        # requests may raise an HTTPError without a response
        status = error.response.status_code if error.response is not None else None
        if status not in (402, 404):
            raise
        if summary_model == main_model:
            if status == 404:
                logger.warning(
                    "Summary model %s is unavailable. Set [models].summary to an "
                    "accessible provider/model in your config.",
                    summary_model,
                )
            raise
        # A 402 comes back with every summary until somebody pays, and the
        # provider adapter has already logged it.
        logger.log(
            logging.INFO if status == 402 else logging.WARNING,
            "Summary model %s is %s; retrying once with %s. "
            "Set [models].summary to an accessible provider/model in your config.",
            summary_model,
            "not covered by your credits (402)"
            if status == 402
            else "unavailable (404)",
            main_model,
        )
        response = _complete(main_model)
    return response
