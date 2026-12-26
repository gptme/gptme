"""Conditional tool docs ({% if tools: ... %}) and companion tools (requires_tools)."""

from dataclasses import replace
from unittest.mock import patch

import pytest

from gptme.tools import (
    clear_tools,
    get_toolchain,
    get_tools,
    init_tools,
    load_tool,
    set_session_allowlist,
    set_tools,
)
from gptme.tools.base import ToolSpec, render_tool_conditionals


def test_render_all_when_loaded_is_none():
    text = "a {% if tools: read %}b{% else %}c{% endif %} d"
    assert render_tool_conditionals(text, None) == "a b d"


def test_render_inline_if_else():
    text = "use {% if tools: read %}read{% else %}shell{% endif %} here"
    assert render_tool_conditionals(text, {"read"}) == "use read here"
    assert render_tool_conditionals(text, {"shell"}) == "use shell here"


def test_render_requires_all_listed_tools():
    text = "{% if tools: read, browser %}both{% elif tools: read %}read{% endif %}"
    assert render_tool_conditionals(text, {"read", "browser"}) == "both"
    assert render_tool_conditionals(text, {"read"}) == "read"
    assert render_tool_conditionals(text, {"browser"}) == ""


def test_render_whole_line_markers_take_their_line():
    text = "- one\n{% if tools: read %}\n- two\n{% endif %}\n- three\n"
    assert render_tool_conditionals(text, {"read"}) == "- one\n- two\n- three\n"
    assert render_tool_conditionals(text, set()) == "- one\n- three\n"


def test_render_indented_whole_line_markers_preserve_previous_line():
    text = "- one\n  {% if tools: read %}\n  - two\n  {% endif %}\n- three\n"
    assert render_tool_conditionals(text, {"read"}) == "- one\n  - two\n- three\n"
    assert render_tool_conditionals(text, set()) == "- one\n- three\n"


def test_render_text_without_markers_is_untouched():
    assert render_tool_conditionals("plain {text}", set()) == "plain {text}"


@pytest.mark.parametrize(
    "text",
    [
        "Use Jinja: {% if x %}yes{% endif %}",
        "Shell template: {% raw_variable %}",
    ],
)
def test_render_unrelated_template_syntax_is_untouched(text):
    assert render_tool_conditionals(text, set()) == text


@pytest.mark.parametrize(
    "text",
    [
        "{% if tools: a %}x",
        "{% if tools: a %}x{% endif %}{% endif %}",
        "{% if tools: a %}{% if tools: b %}{% endif %}{% endif %}",
        "{% if tools: %}x{% endif %}",
    ],
)
def test_render_rejects_malformed_blocks(text):
    with pytest.raises(ValueError, match="tools"):
        render_tool_conditionals(text, set())


def test_instructions_render_against_loaded_tools():
    spec = ToolSpec(
        name="probe",
        desc="probe",
        instructions="Fetch with {% if tools: read %}`read`{% else %}`shell`{% endif %}.",
    )
    clear_tools()  # init_tools() is additive and `read` is now a default tool
    init_tools(allowlist=["shell"])
    assert spec.get_instructions("markdown") == "Fetch with `shell`."
    init_tools(allowlist=["shell", "read"])
    assert spec.get_instructions("markdown") == "Fetch with `read`."


def test_vision_docs_do_not_name_read_when_read_is_off():
    clear_tools()
    init_tools(allowlist=["shell", "ipython", "vision"])
    from gptme.tools import get_tool

    vision = get_tool("vision")
    assert vision is not None
    instructions = vision.get_instructions("markdown")
    assert "`read`" not in instructions
    assert "`screenshot`" not in instructions


def test_instructions_render_against_an_initialized_empty_toolset():
    spec = ToolSpec(
        name="probe",
        desc="probe",
        instructions="{% if tools: read %}after read{% else %}no tools{% endif %}",
    )

    clear_tools()
    init_tools(allowlist=[])

    assert spec.get_instructions("markdown") == "no tools"


def test_instructions_render_against_restored_tools():
    spec = ToolSpec(
        name="probe",
        desc="probe",
        instructions="{% if tools: read %}after read{% else %}without read{% endif %}",
    )

    clear_tools()
    set_tools([ToolSpec(name="shell", desc="shell")])

    assert spec.get_instructions("markdown") == "without read"


def test_doc_rendering_assumes_every_tool_loaded():
    spec = ToolSpec(
        name="probe",
        desc="probe",
        instructions="{% if tools: read %}after read{% endif %}",
    )
    assert "after read" in spec.get_doc("")


def test_requires_tools_respects_explicit_allowlist():
    with pytest.raises(ValueError, match="hashline_edit.*requires.*read.*allowlist"):
        get_toolchain(["shell", "hashline_edit"])


def test_requires_tools_loads_explicitly_allowed_companion():
    tools = get_toolchain(["shell", "hashline_edit", "read"])
    names = {t.name for t in tools}
    assert "hashline_edit" in names
    assert "read" in names


def test_requires_tools_does_not_load_read_without_hashline():
    tools = get_toolchain(["shell"])
    assert "read" not in {t.name for t in tools}


def test_load_tool_loads_required_companions():
    companion = ToolSpec(name="companion", desc="companion", disabled_by_default=True)
    primary = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])

    clear_tools()
    set_session_allowlist(None)
    with patch("gptme.tools.get_available_tools", return_value=[primary, companion]):
        loaded = load_tool("primary")

    assert loaded.name == "primary"
    assert {tool.name for tool in get_tools()} == {"primary", "companion"}


def test_explicit_load_can_add_required_companion_outside_session_allowlist():
    companion = ToolSpec(name="companion", desc="companion", disabled_by_default=True)
    primary = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])

    clear_tools()
    set_session_allowlist(["primary"])
    with patch("gptme.tools.get_available_tools", return_value=[primary, companion]):
        loaded = load_tool("primary", allow_required=True)

    assert loaded.name == "primary"
    assert {tool.name for tool in get_tools()} == {"primary", "companion"}


def test_load_tool_rejects_required_companion_outside_allowlist():
    companion = ToolSpec(name="companion", desc="companion", disabled_by_default=True)
    primary = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])

    clear_tools()
    set_session_allowlist(["primary"])
    with (
        patch("gptme.tools.get_available_tools", return_value=[primary, companion]),
        pytest.raises(ValueError, match="primary.*requires.*companion.*allowlist"),
    ):
        load_tool("primary")

    assert get_tools() == []


def test_load_tool_accepts_required_companion_already_loaded():
    companion = ToolSpec(name="companion", desc="companion", disabled_by_default=True)
    primary = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])

    clear_tools()
    set_session_allowlist(["primary"])
    get_tools().append(companion)
    with patch("gptme.tools.get_available_tools", return_value=[primary, companion]):
        loaded = load_tool("primary")

    assert loaded.name == "primary"
    assert {tool.name for tool in get_tools()} == {"primary", "companion"}


def test_load_tool_traverses_requirements_of_already_loaded_companion():
    transitive = ToolSpec(name="transitive", desc="transitive")
    companion = ToolSpec(
        name="companion", desc="companion", requires_tools=["transitive"]
    )
    primary = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])

    clear_tools()
    set_session_allowlist(["primary", "transitive"])
    get_tools().append(companion)
    with patch(
        "gptme.tools.get_available_tools",
        return_value=[primary, companion, transitive],
    ):
        loaded = load_tool("primary")

    assert loaded.name == "primary"
    assert {tool.name for tool in get_tools()} == {
        "primary",
        "companion",
        "transitive",
    }


def test_required_companion_must_be_available():
    companion = ToolSpec(name="companion", desc="companion", available=False)
    primary = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])

    with (
        patch("gptme.tools.get_available_tools", return_value=[primary, companion]),
        pytest.raises(ValueError, match="primary.*requires.*companion.*not available"),
    ):
        get_toolchain(None)


def test_nonstrict_toolchain_skips_only_tool_with_broken_closure():
    independent = ToolSpec(name="independent", desc="independent")
    valid_companion = ToolSpec(
        name="valid_companion", desc="valid companion", disabled_by_default=True
    )
    valid = ToolSpec(name="valid", desc="valid", requires_tools=["valid_companion"])
    partial = ToolSpec(name="partial", desc="partial", disabled_by_default=True)
    unavailable = ToolSpec(name="unavailable", desc="unavailable", available=False)
    broken = ToolSpec(
        name="broken",
        desc="broken",
        requires_tools=["partial", "unavailable"],
    )

    with patch(
        "gptme.tools.get_available_tools",
        return_value=[
            independent,
            valid,
            valid_companion,
            broken,
            partial,
            unavailable,
        ],
    ):
        tools = get_toolchain(None, strict=False)

    assert [tool.name for tool in tools] == [
        "independent",
        "valid",
        "valid_companion",
    ]


def test_load_tool_returns_replacement_spec_from_init():
    companion = ToolSpec(name="companion", desc="companion")
    original = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])
    replacement = ToolSpec(name="initialized-primary", desc="initialized primary")
    original = replace(original, init=lambda: replacement)

    clear_tools()
    set_session_allowlist(None)
    with patch("gptme.tools.get_available_tools", return_value=[original, companion]):
        loaded = load_tool("primary")

    assert loaded is replacement
    assert get_tools() == [companion, replacement]


def test_load_tool_does_not_publish_partial_closure_on_init_failure():
    initialized: list[str] = []

    def init(name: str, *, fail: bool = False):
        def inner():
            initialized.append(name)
            if fail:
                raise RuntimeError("companion init failed")
            return specs[name]

        return inner

    primary = ToolSpec(name="primary", desc="primary", requires_tools=["companion"])
    companion = ToolSpec(name="companion", desc="companion")
    specs = {"primary": primary, "companion": companion}
    primary = replace(primary, init=init("primary"))
    companion = replace(companion, init=init("companion", fail=True))
    specs.update(primary=primary, companion=companion)

    clear_tools()
    set_session_allowlist(None)
    with (
        patch("gptme.tools.get_available_tools", return_value=[primary, companion]),
        pytest.raises(RuntimeError, match="companion init failed"),
    ):
        load_tool("primary")

    assert initialized == ["companion"]
    assert get_tools() == []


def test_file_tool_loads_required_companion(tmp_path):
    tool_file = tmp_path / "companion_tool.py"
    tool_file.write_text(
        "from gptme.tools import ToolSpec\n"
        "companion = ToolSpec(name='file_companion', desc='companion')\n"
        "primary = ToolSpec(name='file_primary', desc='primary', "
        "requires_tools=['file_companion'])\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(tool_file)])

    assert {tool.name for tool in tools} == {"file_primary", "file_companion"}


def test_file_tool_can_require_explicitly_allowed_builtin(tmp_path):
    tool_file = tmp_path / "read_consumer.py"
    tool_file.write_text(
        "from gptme.tools import ToolSpec\n"
        "tool = ToolSpec(name='read_consumer', desc='consumer', "
        "requires_tools=['read'])\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(tool_file), "read"], include_mcp=False)

    assert {tool.name for tool in tools} == {"read_consumer", "read"}


def test_file_tool_cannot_require_unlisted_builtin(tmp_path):
    tool_file = tmp_path / "read_consumer.py"
    tool_file.write_text(
        "from gptme.tools import ToolSpec\n"
        "tool = ToolSpec(name='read_consumer', desc='consumer', "
        "requires_tools=['read'])\n"
    )

    clear_tools()
    with pytest.raises(ValueError, match="read_consumer.*requires.*read.*allowlist"):
        init_tools(allowlist=[str(tool_file)], include_mcp=False)


@pytest.mark.parametrize(
    "loaded",
    [
        ["vision"],
        ["vision", "read"],
        ["vision", "browser"],
        ["vision", "screenshot"],
        ["vision", "read", "browser", "screenshot"],
    ],
)
def test_vision_instructions_have_no_dangling_heading(loaded):
    from gptme.tools.vision import tool as vision_tool

    rendered = render_tool_conditionals(vision_tool.instructions, loaded)
    assert "use vision for:" not in rendered
    # each "do not" rule is present only when the tool it points to is loaded
    # `read` takes local paths only, so it must never be named for a URL
    assert ("images at a URL" in rendered) == ("browser" in loaded)
    assert "with `read`" not in rendered
    assert ("new screenshot" in rendered) == ("screenshot" in loaded)
