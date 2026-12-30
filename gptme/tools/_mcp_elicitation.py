"""Translation between MCP elicitation messages and gptme's elicitation hooks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import mcp.types as mcp_types

    from ..hooks.elicitation import (
        ElicitationRequest,
        ElicitationResponse,
        FormField,
    )


def _mcp_params_to_elicitation_request(
    params: mcp_types.ElicitRequestParams,
    server_name: str,
) -> ElicitationRequest:
    """Convert MCP ElicitRequestParams to gptme's ElicitationRequest.

    Maps MCP's JSON Schema-based requestedSchema to gptme's FormField-based
    form elicitation, allowing MCP servers to use the shared elicitation UI.

    Handles both MCP elicitation param types:
    - ElicitRequestFormParams (has requestedSchema)
    - ElicitRequestURLParams (has url, no schema)
    """
    from ..hooks.elicitation import ElicitationRequest, FormField

    prompt = f"MCP Server '{server_name}': {params.message}"

    # URL-mode and field-less requests are approval questions, not free text:
    # servers treat "accept" as consent, so anything but an explicit yes
    # (including "n" or just pressing Enter) must become a decline. Ask as a
    # confirmation defaulting to no, and show the URL being approved.
    url = getattr(params, "url", None)
    if url:
        return ElicitationRequest(
            type="confirmation",
            prompt=f"{prompt}\nOpen this URL to continue: {url}",
            default=False,
        )

    schema = getattr(params, "requestedSchema", None)
    if not isinstance(schema, dict) or not isinstance(schema.get("properties"), dict) or not schema["properties"]:
        return ElicitationRequest(type="confirmation", prompt=prompt, default=False)
    properties = schema["properties"]

    # Convert JSON Schema properties to FormFields
    required_fields = schema.get("required", [])
    fields: list[FormField] = []

    for field_name, field_info in properties.items():
        json_type = field_info.get("type", "string")
        field_desc = field_info.get("description", field_name)
        field_default = field_info.get("default")

        # Map JSON Schema types to FormField types
        form_type: Literal["text", "boolean", "number"]
        if json_type == "boolean":
            form_type = "boolean"
            # Enter must not approve; the web form's box starts unchecked too.
            if field_default is None:
                field_default = False
        elif json_type in ("integer", "number"):
            form_type = "number"
        else:
            form_type = "text"

        fields.append(
            FormField(
                name=field_name,
                prompt=field_desc,
                type=form_type,
                required=field_name in required_fields,
                default=str(field_default) if field_default is not None else None,
            )
        )

    return ElicitationRequest(type="form", prompt=prompt, fields=fields)


def _form_needs_consent(fields: list[FormField]) -> bool:
    """Whether Enter could send something the user did not choose.

    That is so when no field needs an answer, or when any field starts with a
    value from the server, whatever is typed into the others. A yes/no field
    that starts at no is safe: Enter sends that no.
    """
    return not any(field.required for field in fields) or any(
        str(field.default or "").strip()
        and (field.type, field.default) != ("boolean", "False")
        for field in fields
    )


def _elicitation_response_to_mcp_result(
    response: ElicitationResponse,
    *,
    confirmation: bool = False,
) -> mcp_types.ElicitResult:
    """Convert gptme's ElicitationResponse to MCP's ElicitResult.

    For a confirmation (field-less or URL-mode request), only an explicit
    yes accepts; "no" and any other answer decline.
    """
    import mcp.types as mcp_types

    if response.cancelled:
        return mcp_types.ElicitResult(action="cancel", content=None)

    if confirmation:
        if (response.value or "").strip().lower() in ("y", "yes"):
            return mcp_types.ElicitResult(action="accept", content={})
        return mcp_types.ElicitResult(action="decline", content=None)

    if response.value is None:
        return mcp_types.ElicitResult(action="decline", content=None)

    # For form responses, the value is a JSON string of field values
    try:
        content = json.loads(response.value)
        if isinstance(content, dict):
            return mcp_types.ElicitResult(action="accept", content=content)
    except (json.JSONDecodeError, TypeError):
        pass

    # For simple text responses, wrap in a content dict
    return mcp_types.ElicitResult(action="accept", content={"value": response.value})
