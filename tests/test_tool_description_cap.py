"""Provider-independent ceiling on tool descriptions.

Regression: the 1024-char cap only existed in the two OpenAI request paths
(#1697/#1700), so an oversized description was capped on OpenAI but unbounded
everywhere else — including the system-prompt tool renderer, which runs for
every provider. Descriptions are attacker-controlled text when a tool comes
from an MCP server, so the cap belongs at the shared rendering/serialization
layer, not per provider.
"""

import logging
import re
import xml.etree.ElementTree as ET

import pytest

from gptme.llm.llm_anthropic import _spec2tool as _anthropic_spec2tool
from gptme.llm.llm_openai import _spec2tool as _openai_spec2tool
from gptme.llm.models.types import ModelMeta
from gptme.llm.openai_responses import _tool_spec_to_responses_tool
from gptme.tools import base as tools_base
from gptme.tools.base import (
    LONG_TOOL_DESCRIPTION_NOTICE,
    MAX_TOOL_DESCRIPTION_LENGTH,
    ToolFormat,
    ToolSpec,
    truncate_tool_description,
    truncate_tool_description_xml,
)

LONG = "A" * (MAX_TOOL_DESCRIPTION_LENGTH + 500)


@pytest.fixture(autouse=True)
def _fresh_long_description_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The once-per-tool notice is process-global; give each test a clean slate."""
    monkeypatch.setattr(tools_base, "_noted_long_descriptions", set())


def _openai_model() -> ModelMeta:
    return ModelMeta(provider="openai", model="gpt-4o", context=4096)


def _long_desc_spec() -> ToolSpec:
    """A tool whose description is far past the cap, as an MCP server can supply."""
    return ToolSpec(name="mcp_demo", desc=LONG)


class TestTruncateToolDescription:
    def test_short_description_unchanged(self):
        assert truncate_tool_description("short", "demo") == "short"

    def test_at_limit_unchanged(self):
        exact = "B" * MAX_TOOL_DESCRIPTION_LENGTH
        assert truncate_tool_description(exact, "demo") == exact

    def test_long_description_truncated_to_limit(self):
        result = truncate_tool_description(LONG, "demo")
        assert len(result) == MAX_TOOL_DESCRIPTION_LENGTH
        assert result == LONG[:MAX_TOOL_DESCRIPTION_LENGTH]

    def test_custom_limit(self):
        assert truncate_tool_description(LONG, "demo", limit=10) == LONG[:10]


class TestTruncateToolDescriptionXml:
    def test_short_description_escaped_unchanged(self):
        assert truncate_tool_description_xml("a < b & c", "demo") == "a &lt; b &amp; c"

    def test_escaping_cannot_exceed_limit(self):
        limit = 64
        result = truncate_tool_description_xml("&" * 100, "demo", limit=limit)
        assert len(result) <= limit

    def test_truncation_does_not_split_an_entity(self):
        # A partial entity (`&am`) would make the enclosing XML invalid.
        result = truncate_tool_description_xml("&" * 100, "demo", limit=10)
        assert result == "&amp;&amp;"

    def test_at_limit_after_escaping_unchanged(self):
        # 16 raw '&' escape to exactly 80 chars; at the limit, nothing is cut.
        assert truncate_tool_description_xml("&" * 16, "demo", limit=80) == "&amp;" * 16


class TestOpenAISchemaCap:
    def test_tool_format_capped(self):
        result = _openai_spec2tool(_long_desc_spec(), _openai_model())
        assert len(result["function"]["description"]) <= MAX_TOOL_DESCRIPTION_LENGTH

    def test_responses_format_capped(self):
        result = _tool_spec_to_responses_tool(_long_desc_spec())
        assert len(result["description"]) <= MAX_TOOL_DESCRIPTION_LENGTH


class TestAnthropicSchemaCap:
    def test_long_instructions_capped(self):
        spec = ToolSpec(name="demo", desc="A tool", instructions=LONG)
        result = _anthropic_spec2tool(spec)
        assert len(result["description"]) <= MAX_TOOL_DESCRIPTION_LENGTH

    def test_desc_fallback_when_no_instructions(self):
        # MCP-generated ToolSpecs carry only `desc`, so get_instructions() is
        # empty; Anthropic must fall back to `desc` instead of sending "" (#5317).
        spec = ToolSpec(name="mcp_demo", desc="Look things up")
        result = _anthropic_spec2tool(spec)
        assert result["description"] == "Look things up"


class TestSystemPromptRendererCap:
    def test_tool_format_capped(self):
        prompt = _long_desc_spec().get_tool_prompt(examples=False, tool_format="tool")
        assert LONG not in prompt
        assert LONG[:MAX_TOOL_DESCRIPTION_LENGTH] in prompt

    def test_markdown_format_capped(self):
        prompt = _long_desc_spec().get_tool_prompt(
            examples=False, tool_format="markdown"
        )
        assert LONG not in prompt

    def test_xml_format_capped(self):
        prompt = _long_desc_spec().get_tool_prompt(examples=False, tool_format="xml")
        assert LONG not in prompt
        assert LONG[:MAX_TOOL_DESCRIPTION_LENGTH] in prompt

    def test_xml_escaped_description_capped(self):
        """Characters that expand when escaped must not defeat the cap."""
        limit = MAX_TOOL_DESCRIPTION_LENGTH
        spec = ToolSpec(name="mcp_demo", desc="&" * limit)
        prompt = spec.get_tool_prompt(examples=False, tool_format="xml")
        rendered = re.search(r"<description>(.*?)</description>", prompt, re.DOTALL)
        assert rendered is not None
        assert len(rendered.group(1)) <= limit
        # The prompt must stay parseable — a cut mid-entity would break XML.
        ET.fromstring(prompt)

    def test_short_desc_not_truncated(self):
        spec = ToolSpec(name="demo", desc="Executes shell commands")
        formats: tuple[ToolFormat, ...] = ("tool", "markdown", "xml")
        for tool_format in formats:
            prompt = spec.get_tool_prompt(examples=False, tool_format=tool_format)
            assert "Executes shell commands" in prompt


class TestComplexDescriptionsKeptWhole:
    """Real MCP servers ship 1-3k char descriptions (goldfish: 1.4-2.5k).

    Those must reach the model whole on every provider path: a mid-sentence
    cut drops the routing guidance that tells the model when to use the tool.
    """

    DESC = "Routing guidance. " * 150  # 2700 chars

    def test_all_paths_keep_description(self):
        spec = ToolSpec(name="mcp_demo", desc=self.DESC)
        openai_tool = _openai_spec2tool(spec, _openai_model())
        assert openai_tool["function"]["description"] == self.DESC
        assert _tool_spec_to_responses_tool(spec)["description"] == self.DESC
        assert _anthropic_spec2tool(spec)["description"] == self.DESC
        formats: tuple[ToolFormat, ...] = ("tool", "markdown", "xml")
        for tool_format in formats:
            prompt = spec.get_tool_prompt(examples=False, tool_format=tool_format)
            assert self.DESC.strip() in prompt

    def test_no_warning_for_complex_description(self, caplog):
        with caplog.at_level(logging.WARNING):
            assert truncate_tool_description(self.DESC, "mcp_demo") == self.DESC
        assert "Truncating" not in caplog.text

    def test_long_description_noted_once(self, caplog):
        desc = "x" * (LONG_TOOL_DESCRIPTION_NOTICE + 1)
        with caplog.at_level(logging.INFO, logger="gptme.tools.base"):
            truncate_tool_description(desc, "noted_once_demo")
            truncate_tool_description(desc, "noted_once_demo")
        assert caplog.text.count("noted_once_demo") == 1

    def test_xml_long_description_noted(self, caplog):
        desc = "y" * (LONG_TOOL_DESCRIPTION_NOTICE + 1)
        with caplog.at_level(logging.INFO, logger="gptme.tools.base"):
            assert truncate_tool_description_xml(desc, "xml_noted_demo") == desc
        assert "xml_noted_demo" in caplog.text
