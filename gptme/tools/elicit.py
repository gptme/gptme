"""
Gives the assistant the ability to request structured input from the user.

Elicitation supports multiple input types:

- ``text``: Free-form text input
- ``choice``: Single selection from options
- ``multi_choice``: Multiple selections from options
- ``secret``: Hidden input (API keys, passwords) with UI redaction
- ``confirmation``: Yes/No question
- ``form``: Multiple fields collected at once

Secret values are handled specially: the value is hidden from the chat display
(``hide=True``) so it does not appear on screen, but it is passed to the LLM
in-context so the agent can act on it (e.g. set it as an env var). The value
is stored in the on-disk conversation log.
"""

import json
import logging
from collections.abc import Generator
from typing import cast

from ..hooks.elicitation import (
    ElicitationRequest,
    ElicitationType,
    FormField,
    elicit,
)
from ..message import Message
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
)

logger = logging.getLogger(__name__)

instructions = """
### When to use elicit

Use elicit when you need structured user input that a plain text reply cannot
cleanly provide:
- **secret** — API keys, passwords, tokens. The value is hidden from the chat
  display so it does not appear over someone's shoulder; the LLM still receives
  it in-context so it can act on it (e.g. export as an env var or pass to a
  command). The conversation log on disk will contain the value.
- **choice / multi_choice** — present a fixed set of options so the user
  selects rather than types a free-form answer that you then have to parse.
- **confirmation** — ask yes/no before a destructive or irreversible action.
- **form** — collect several related fields in one interaction instead of a
  back-and-forth sequence.

Do **not** use elicit for simple open-ended questions that read naturally in
chat — a plain assistant message is clearer and less disruptive in those cases.

### Input types

- text: Free-form text input
- choice: Single selection from a list (specify options)
- multi_choice: Multiple selections from a list (specify options)
- secret: Hidden from display; LLM receives the value in-context to act on it
- confirmation: Yes/No question
- form: Multiple fields at once (specify JSON field definitions); ask for secrets separately, not in a form
""".strip()

instructions_format = {
    "markdown": "Use a code block with the language tag: `elicit` followed by the elicitation spec as JSON.",
}


def examples(tool_format):
    return f"""
### Ask for a secret API key

> User: Set up the OpenAI integration
> Assistant: I need your OpenAI API key to proceed. It will be hidden from normal chat display.
{
        ToolUse(
            "elicit",
            [],
            json.dumps(
                {
                    "type": "secret",
                    "prompt": "Enter your OpenAI API key:",
                    "description": "Required for the OpenAI integration. Hidden from normal chat display.",
                },
                indent=2,
            ),
        ).to_output(tool_format)
    }
> System: Secret value provided by user: sk-...

### Ask user to choose an option

> User: Which database should we use?
> Assistant: Let me ask the user their preference.
{
        ToolUse(
            "elicit",
            [],
            json.dumps(
                {
                    "type": "choice",
                    "prompt": "Which database should we use?",
                    "options": ["PostgreSQL", "SQLite", "MySQL", "MongoDB"],
                },
                indent=2,
            ),
        ).to_output(tool_format)
    }
> System: User selected: PostgreSQL

### Collect project setup information via form

> User: Set up a new project
> Assistant: Let me gather some details about the project.
{
        ToolUse(
            "elicit",
            [],
            json.dumps(
                {
                    "type": "form",
                    "prompt": "New project setup:",
                    "fields": [
                        {"name": "name", "prompt": "Project name?", "type": "text"},
                        {
                            "name": "language",
                            "prompt": "Primary language?",
                            "type": "choice",
                            "options": ["python", "typescript", "rust"],
                        },
                        {
                            "name": "tests",
                            "prompt": "Include tests?",
                            "type": "boolean",
                        },
                    ],
                },
                indent=2,
            ),
        ).to_output(tool_format)
    }
> System: Form submitted: {{"name": "my-project", "language": "python", "tests": true}}
""".strip()


def parse_elicitation_spec(code: str) -> ElicitationRequest | None:
    """Parse an elicitation spec from JSON."""
    try:
        spec = json.loads(code)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse elicitation spec as JSON: {e}")
        return None

    if not isinstance(spec, dict):
        logger.error(
            f"Elicitation spec must be a JSON object, got {type(spec).__name__}"
        )
        return None

    elicit_type = spec.get("type", "text")
    valid_types = {"text", "choice", "multi_choice", "secret", "confirmation", "form"}
    if not isinstance(elicit_type, str) or elicit_type not in valid_types:
        logger.error(
            f"Invalid elicitation type '{elicit_type}', must be one of {sorted(valid_types)}"
        )
        return None

    prompt = spec.get("prompt", "")
    if not isinstance(prompt, str) or not prompt:
        logger.error("Elicitation spec missing 'prompt'")
        return None

    # Parse fields for form type
    fields: list[FormField] | None = None
    if elicit_type == "form" and "fields" in spec:
        raw_fields = spec["fields"]
        if not isinstance(raw_fields, list):
            logger.error(
                f"Elicitation form 'fields' must be a JSON array, got {type(raw_fields).__name__}"
            )
            return None
        fields = []
        for f in raw_fields:
            if not isinstance(f, dict):
                logger.warning(f"Skipping non-dict field entry in form spec: {f!r}")
                continue
            fields.append(
                FormField(
                    name=f.get("name", ""),
                    prompt=f.get("prompt", ""),
                    type=f.get("type", "text"),
                    options=f.get("options"),
                    required=f.get("required", True),
                    default=f.get("default"),
                )
            )

    return ElicitationRequest(
        type=cast(ElicitationType, elicit_type),
        prompt=prompt,
        options=spec.get("options"),
        fields=fields,
        default=spec.get("default"),
        description=spec.get("description"),
    )


def execute_elicit(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Execute elicitation and return user's response.

    For secret types, the value is returned to the agent with UI redaction.
    """
    if code is None and kwargs:
        # Native tool calls pass the spec as a kwarg; a model may send it as an
        # object rather than a JSON string.
        spec = kwargs.get("spec")
        code = spec if isinstance(spec, str) or spec is None else json.dumps(spec)
    if not code:
        yield Message("system", "No elicitation spec provided")
        return

    request = parse_elicitation_spec(code.strip())
    if request is None:
        yield Message(
            "system",
            "Invalid elicitation spec (expected JSON with 'type' and 'prompt')",
        )
        return

    # The terminal, the TUI and the web UI drop secrets from a form's answer.
    # Say so before the user types a password that nobody receives. A
    # "password" field is no known type and would be asked in plain sight.
    secret_fields = [
        str(f.name or f.prompt or "the secret")
        for f in request.fields or []
        if str(f.type).lower() in ("secret", "password")
    ]
    if request.type == "form" and secret_fields:
        yield Message(
            "system",
            "The user was not asked: a form does not pass secrets on to you. "
            f"Leave out {', '.join(secret_fields)} and ask for each one "
            "with an elicit call of its own, with type 'secret'.",
        )
        return

    # Perform the elicitation
    response = elicit(request)

    if response.cancelled:
        yield Message("system", "Elicitation cancelled by user")
        return

    # Handle secret type specially - value reaches agent but is not stored visibly
    if response.sensitive or request.type == "secret":
        if response.value is not None:
            # Yield the value to the agent so it can use it (e.g. set as env var).
            # The value is marked hide=True so the UI can suppress it from display,
            # but it IS part of the conversation so the LLM can act on it.
            # NOTE: This means the secret IS in the conversation log on disk.
            # For stronger isolation, a secure side-channel would be needed,
            # but that requires deeper Message API changes (future work).
            yield Message(
                "system",
                f"Secret value provided by user: {response.value}",
                hide=True,
            )
            logger.info("Secret value provided by user (not displayed in UI)")
        else:
            yield Message("system", "User provided secret value (not shown)")
        return

    # For multi-choice, format the list
    if response.values is not None:
        choices_str = (
            ", ".join(response.values) if response.values else "(none selected)"
        )
        yield Message("system", f"User selected: {choices_str}")
        return

    # For form (JSON), pretty-print
    if request.type == "form" and response.value:
        try:
            parsed = json.loads(response.value)
            formatted = json.dumps(parsed, indent=2)
            yield Message("system", f"Form submitted:\n```json\n{formatted}\n```")
        except json.JSONDecodeError:
            yield Message("system", f"Form submitted: {response.value}")
        return

    # For confirmation
    if request.type == "confirmation":
        yield Message("system", f"User confirmed: {response.value}")
        return

    # Default: return the value
    yield Message("system", f"User input: {response.value}")


tool_elicit = ToolSpec(
    name="elicit",
    desc="Request structured input from the user (text, choice, secret, form, etc.)",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_elicit,
    block_types=["elicit"],
    disabled_by_default=True,
    parameters=[
        Parameter(
            name="spec",
            type="string",
            description="JSON elicitation spec with 'type', 'prompt', and optional 'options'/'fields'",
            required=True,
        ),
    ],
)

__doc__ = tool_elicit.get_doc(__doc__)
