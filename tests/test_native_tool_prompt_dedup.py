"""Native schemas replace only the documentation they actually carry."""

import pytest

from gptme.llm.llm_anthropic import _spec2tool as anthropic_tool
from gptme.llm.llm_openai import _spec2tool as openai_tool
from gptme.llm.models import get_model
from gptme.llm.openai_responses import _tool_spec_to_responses_tool
from gptme.message import Message
from gptme.tools import ToolFormat, ToolSpec
from gptme.tools.base import MAX_TOOL_DESCRIPTION_LENGTH


def execute(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> Message:
    return Message("system", "Test tool result")


@pytest.mark.parametrize("provider", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("examples", [False, True])
def test_native_documentation_is_present_once(provider: str, examples: bool) -> None:
    tool = ToolSpec(
        name="audit_tool",
        desc="Unique short purpose.",
        instructions="Unique operational instructions.",
        execute=execute,
        examples="> User: demonstrate\n> Assistant: example marker",
    )
    if provider == "openai":
        schema_text = str(openai_tool(tool, get_model("openai/gpt-4o"))["function"])
    elif provider == "anthropic":
        schema_text = str(anthropic_tool(tool))
    else:
        schema_text = str(_tool_spec_to_responses_tool(tool))
    prompt = tool.get_tool_prompt(examples, "tool")
    payload = prompt + schema_text
    assert payload.count("Unique operational instructions.") == 1
    # Providers prefer instructions over desc; don't drop the unique purpose.
    assert payload.count("Unique short purpose.") == 1
    assert ("example marker" in prompt) == examples


def test_desc_only_native_tool_has_no_empty_prompt_section() -> None:
    tool = ToolSpec(name="audit_tool", desc="Schema-only purpose.", execute=execute)
    assert tool.get_tool_prompt(False, "tool") == ""


@pytest.mark.parametrize("tool_format", ["markdown", "xml"])
def test_text_formats_keep_all_documentation(tool_format: ToolFormat) -> None:
    tool = ToolSpec(
        name="audit_tool",
        desc="Unique purpose.",
        instructions="Unique operational instructions.",
        execute=execute,
    )
    prompt = tool.get_tool_prompt(False, tool_format)
    assert "Unique purpose." in prompt
    assert "Unique operational instructions." in prompt


@pytest.mark.parametrize("kind", ["hook", "function"])
def test_non_runnable_native_tools_keep_documentation(kind: str) -> None:
    def ping() -> None:
        """Function documentation."""

    tool = ToolSpec(
        name="audit_tool",
        desc="Unique purpose.",
        instructions="Unique operational instructions.",
        functions=[ping] if kind == "function" else [],
    )
    prompt = tool.get_tool_prompt(False, "tool")
    assert "Unique purpose." in prompt
    assert "Unique operational instructions." in prompt
    if kind == "function":
        assert "ping" in prompt


def test_native_override_keeps_base_instructions_missing_from_schema() -> None:
    tool = ToolSpec(
        name="audit_tool",
        desc="Unique purpose.",
        instructions="Base instructions absent from the compact schema.",
        instructions_format={"tool": "Compact schema instructions."},
        execute=execute,
    )
    assert "Base instructions absent" in tool.get_tool_prompt(False, "tool")


def test_native_truncation_keeps_instruction_tail() -> None:
    instructions = "x" * MAX_TOOL_DESCRIPTION_LENGTH + "Important tail instruction."
    tool = ToolSpec(
        name="audit_tool", desc="", instructions=instructions, execute=execute
    )
    assert "Important tail instruction." in tool.get_tool_prompt(False, "tool")


@pytest.mark.parametrize("examples", [False, True])
def test_native_tool_omits_purpose_already_in_instructions(examples: bool) -> None:
    tool = ToolSpec(
        name="audit_tool",
        desc="Unique purpose.",
        instructions="Unique purpose. Follow these instructions.",
        execute=execute,
        examples="> User: demonstrate\n> Assistant: example marker",
    )
    prompt = tool.get_tool_prompt(examples, "tool")
    assert "Unique purpose." not in prompt
    assert "Follow these instructions." not in prompt
    assert ("example marker" in prompt) == examples


@pytest.mark.parametrize("tool_format", ["markdown", "tool"])
def test_empty_hook_section_is_preserved(tool_format: ToolFormat) -> None:
    tool = ToolSpec(name="hook_only", desc="")
    assert tool.get_tool_prompt(False, tool_format) == "\n\n## hook_only"
