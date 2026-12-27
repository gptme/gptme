"""Tests for the translation of MCP elicitation requests and answers."""

import asyncio
from types import SimpleNamespace

import mcp.types as mcp_types
import pytest

# ElicitRequestFormParams was added in mcp >= 1.22.0 (split from ElicitRequestParams)
# In older versions, ElicitRequestParams is a Union TypeAlias, not instantiable directly.
# These tests require mcp >= 1.22.0 with ElicitRequestFormParams as a concrete class.
_has_mcp_elicitation = False
_ElicitFormParams = None
try:
    import mcp.types as _mcp_types

    if hasattr(_mcp_types, "ElicitRequestFormParams"):
        _has_mcp_elicitation = True
        _ElicitFormParams = _mcp_types.ElicitRequestFormParams
except ImportError:
    pass


_OPTIONAL_YES_NO = {"properties": {"ok": {"type": "boolean"}}}
_REQUIRED_YES_NO = {**_OPTIONAL_YES_NO, "required": ["ok"]}
_REQUIRED_DEFAULT_YES = {
    "properties": {"ok": {"type": "boolean", "default": True}},
    "required": ["ok"],
}
# A field that must be typed does not make the default next to it an answer.
_TYPED_AND_DEFAULT_YES = {
    "properties": {
        "why": {"type": "string"},
        "ok": {"type": "boolean", "default": True},
    },
    "required": ["why", "ok"],
}


@pytest.mark.skipif(
    not _has_mcp_elicitation,
    reason="MCP elicitation (ElicitRequestFormParams) requires mcp >= 1.22.0",
)
class TestMCPElicitationBridge:
    """Tests for MCP elicitation → gptme elicitation translation."""

    @pytest.mark.parametrize("schema", [{}, {"properties": {}}])
    def test_fieldless_request_maps_to_confirmation(self, schema):
        """A request with no fields is an approval question, not free text.

        Servers treat "accept" as consent, so answering "n" (or pressing
        Enter) must not be sent back as accept.
        """
        from gptme.tools._mcp_elicitation import _mcp_params_to_elicitation_request

        assert _ElicitFormParams is not None
        params = _ElicitFormParams(
            message="Approve this action?", requestedSchema=schema
        )
        request = _mcp_params_to_elicitation_request(params, "test-server")

        assert request.type == "confirmation"
        assert request.default is False
        assert "test-server" in request.prompt
        assert "Approve this action?" in request.prompt

    def test_url_request_maps_to_confirmation_showing_url(self):
        """URL-mode requests ask for confirmation and show the URL."""
        from gptme.tools._mcp_elicitation import _mcp_params_to_elicitation_request

        params = SimpleNamespace(
            message="Sign in to continue", url="https://example.com/auth"
        )
        request = _mcp_params_to_elicitation_request(params, "test-server")  # type: ignore[arg-type]

        assert request.type == "confirmation"
        assert request.default is False
        assert "https://example.com/auth" in request.prompt

    @pytest.mark.parametrize(
        ("value", "action"),
        [("yes", "accept"), ("y", "accept"), ("no", "decline"), ("", "decline")],
    )
    def test_confirmation_response_to_mcp(self, value, action):
        """Only an explicit yes accepts a confirmation; the rest decline."""
        from gptme.hooks.elicitation import ElicitationResponse
        from gptme.tools._mcp_elicitation import _elicitation_response_to_mcp_result

        result = _elicitation_response_to_mcp_result(
            ElicitationResponse.text(value), confirmation=True
        )

        assert result.action == action

    def test_schema_request_maps_to_form(self):
        """MCP request with schema maps to form elicitation with FormFields."""
        from gptme.tools._mcp_elicitation import _mcp_params_to_elicitation_request

        assert _ElicitFormParams is not None
        params = _ElicitFormParams(
            message="Configure settings",
            requestedSchema={
                "properties": {
                    "name": {"type": "string", "description": "Your name"},
                    "age": {"type": "integer", "description": "Your age"},
                    "active": {"type": "boolean", "description": "Is active?"},
                },
                "required": ["name"],
            },
        )
        request = _mcp_params_to_elicitation_request(params, "test-server")

        assert request.type == "form"
        assert request.fields is not None
        assert len(request.fields) == 3

        # Check field mapping
        name_field = next(f for f in request.fields if f.name == "name")
        assert name_field.type == "text"
        assert name_field.required is True

        age_field = next(f for f in request.fields if f.name == "age")
        assert age_field.type == "number"

        active_field = next(f for f in request.fields if f.name == "active")
        assert active_field.type == "boolean"

    def test_cancelled_response_to_mcp(self):
        """Cancelled ElicitationResponse maps to MCP cancel action."""
        from gptme.hooks.elicitation import ElicitationResponse
        from gptme.tools._mcp_elicitation import _elicitation_response_to_mcp_result

        response = ElicitationResponse.cancel()
        result = _elicitation_response_to_mcp_result(response)

        assert result.action == "cancel"
        assert result.content is None

    def test_none_value_response_to_mcp(self):
        """None value in response maps to MCP decline action."""
        from gptme.hooks.elicitation import ElicitationResponse
        from gptme.tools._mcp_elicitation import _elicitation_response_to_mcp_result

        response = ElicitationResponse(value=None, cancelled=False)
        result = _elicitation_response_to_mcp_result(response)

        assert result.action == "decline"

    def test_form_json_response_to_mcp(self):
        """JSON form response maps to MCP accept with parsed content."""
        import json

        from gptme.hooks.elicitation import ElicitationResponse
        from gptme.tools._mcp_elicitation import _elicitation_response_to_mcp_result

        form_data = {"name": "Bob", "age": 42}
        response = ElicitationResponse.text(json.dumps(form_data))
        result = _elicitation_response_to_mcp_result(response)

        assert result.action == "accept"
        assert result.content == form_data

    def test_text_response_to_mcp(self):
        """Plain text response wraps in value dict for MCP."""
        from gptme.hooks.elicitation import ElicitationResponse
        from gptme.tools._mcp_elicitation import _elicitation_response_to_mcp_result

        response = ElicitationResponse.text("hello")
        result = _elicitation_response_to_mcp_result(response)

        assert result.action == "accept"
        assert result.content == {"value": "hello"}

    def test_schema_with_defaults(self):
        """Schema properties with defaults are passed through to FormFields."""
        from gptme.tools._mcp_elicitation import _mcp_params_to_elicitation_request

        assert _ElicitFormParams is not None
        params = _ElicitFormParams(
            message="Settings",
            requestedSchema={
                "properties": {
                    "port": {
                        "type": "integer",
                        "description": "Port number",
                        "default": 8080,
                    },
                },
                "required": [],
            },
        )
        request = _mcp_params_to_elicitation_request(params, "test-server")

        assert request.fields is not None
        port_field = request.fields[0]
        assert port_field.default == "8080"
        assert port_field.required is False

    @pytest.mark.parametrize("url", [None, "https://example.com/auth"])
    @pytest.mark.parametrize(
        ("answer", "action"),
        [("yes", "accept"), ("n", "decline"), ("no", "decline"), ("", "decline")],
    )
    def test_server_receives_the_users_decision(self, monkeypatch, url, answer, action):
        """What the MCP server gets back, through the callback it is wired to."""
        from gptme.hooks import elicitation
        from gptme.tools.mcp_adapter import _create_elicitation_handler

        asked = []

        def answer_question(request):
            asked.append(request)
            return elicitation.ElicitationResponse.text(answer)

        monkeypatch.setattr(elicitation, "elicit", answer_question)
        params = SimpleNamespace(message="Approve?", requestedSchema={}, url=url)
        result = asyncio.run(_create_elicitation_handler("bank")(params))

        assert result.action == action
        assert [request.type for request in asked] == ["confirmation"]
        assert (url or "Approve?") in asked[0].prompt

    @pytest.mark.parametrize(
        ("field", "questions"),
        [
            ({}, 1),  # an answer had to be typed
            ({"default": ""}, 1),
            ({"default": "prod"}, 2),
            ({"type": "integer", "default": 0}, 2),
        ],
    )
    @pytest.mark.parametrize("yes", ["yes", "y", " Yes"])
    def test_a_required_field_with_a_default_needs_consent(
        self, monkeypatch, field, questions, yes
    ):
        """And whichever way a UI spells that yes, the server gets the values."""
        from gptme.hooks import elicitation
        from gptme.tools.mcp_adapter import _create_elicitation_handler

        asked = []

        def answer_question(request):
            asked.append(request)
            return elicitation.ElicitationResponse.text(
                '{"target": "prod"}' if request.type == "form" else yes
            )

        monkeypatch.setattr(elicitation, "elicit", answer_question)
        schema = {"properties": {"target": field}, "required": ["target"]}
        params = SimpleNamespace(message="Deploy?", requestedSchema=schema)
        result = asyncio.run(_create_elicitation_handler("bank")(params))

        assert isinstance(result, mcp_types.ElicitResult)
        assert len(asked) == questions
        assert (result.action, result.content) == ("accept", {"target": "prod"})

    @pytest.mark.parametrize(
        ("schema", "keys", "action", "content"),
        [
            ({}, "y", "accept", {}),
            ({}, "n", "decline", None),
            ({}, "\r", "decline", None),
            ({}, "\x03", "cancel", None),
            # A yes/no field without a default: Enter is a no.
            (_REQUIRED_YES_NO, "y", "accept", {"ok": True}),
            (_REQUIRED_YES_NO, "\r", "accept", {"ok": False}),
            # Nothing is required: Enter through the fields does not send them.
            (_OPTIONAL_YES_NO, "\r\r", "decline", None),
            (_OPTIONAL_YES_NO, "yn", "decline", None),
            (_OPTIONAL_YES_NO, "y\x03", "cancel", None),
            (_OPTIONAL_YES_NO, "yy", "accept", {"ok": True}),
            # The server chose yes as the default: Enter does not send that either.
            (_REQUIRED_DEFAULT_YES, "\r\r", "decline", None),
            (_REQUIRED_DEFAULT_YES, "\ry", "accept", {"ok": True}),
            (_TYPED_AND_DEFAULT_YES, "\r\r", "decline", None),
            (_TYPED_AND_DEFAULT_YES, "\ry", "accept", {"why": "x", "ok": True}),
        ],
    )
    def test_terminal_answers(self, monkeypatch, schema, keys, action, content):
        """The real terminal prompt, asked from the MCP client's running loop."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from gptme.hooks import elicitation
        from gptme.tools.mcp_adapter import _create_elicitation_handler

        monkeypatch.setattr(elicitation, "elicit", elicitation.cli_elicit)
        monkeypatch.setattr("builtins.input", lambda _: "x")  # text fields
        params = SimpleNamespace(message="Approve?", requestedSchema=schema)
        with (
            create_pipe_input() as keyboard,
            create_app_session(input=keyboard, output=DummyOutput()),
        ):
            keyboard.send_text(keys)
            result = asyncio.run(_create_elicitation_handler("bank")(params))

        assert isinstance(result, mcp_types.ElicitResult)
        assert (result.action, result.content) == (action, content)
