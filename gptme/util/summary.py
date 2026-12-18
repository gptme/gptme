"""Summary completion with a bounded fallback for unavailable models."""

import logging

from ..message import Message

logger = logging.getLogger(__name__)


def complete_summary(messages: list[Message], main_model: str) -> str:
    """Retry a missing summary model once with the caller's main model.

    Only a model-not-found response warrants fallback. Authentication, rate
    limits, and network failures retain their original error and retry policy.
    No process-global negative cache: availability can differ by credentials.
    """
    from anthropic import NotFoundError as AnthropicNotFoundError
    from openai import NotFoundError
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
    except (NotFoundError, AnthropicNotFoundError, HTTPError) as error:
        if isinstance(error, HTTPError) and (
            error.response is None or error.response.status_code != 404
        ):
            raise
        if summary_model == main_model:
            logger.warning(
                "Summary model %s is unavailable. Set [models].summary to an "
                "accessible provider/model in your config.",
                summary_model,
            )
            raise
        logger.warning(
            "Summary model %s is unavailable (404); retrying once with %s. "
            "Set [models].summary to an accessible provider/model in your config.",
            summary_model,
            main_model,
        )
        response = _complete(main_model)
    return response
