"""Test XML tool format parsing for both gptme and Haiku formats."""

import pytest

import gptme.tools.base as _base
from gptme.tools import init_tools
from gptme.tools.base import ToolSpec, ToolUse


def test_gptme_xml_format():
    """Test original gptme XML format: <tool-use><toolname>...</toolname></tool-use>"""
    content = """
<tool-use>
<complete>
</complete>
</tool-use>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 1
    assert tools[0].tool == "complete"
    assert tools[0].content == ""


def test_haiku_xml_format():
    """Test Haiku 4.5 XML format: <function_calls><invoke name="toolname">...</invoke></function_calls>"""
    content = """
<function_calls>
<invoke name="complete">
</invoke>
</function_calls>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 1
    assert tools[0].tool == "complete"
    assert tools[0].content == ""


def test_both_xml_formats_coexist():
    """Test that both gptme and Haiku XML formats can coexist in same content."""
    content = """
<tool-use>
<shell>
echo "test1"
</shell>
</tool-use>

<function_calls>
<invoke name="complete">
</invoke>
</function_calls>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 2
    assert tools[0].tool == "shell"
    assert tools[0].content == 'echo "test1"'
    assert tools[1].tool == "complete"
    assert tools[1].content == ""


def test_haiku_format_with_content():
    """Test Haiku format with actual content."""
    content = """
<function_calls>
<invoke name="ipython">
print("Hello, world!")
</invoke>
</function_calls>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 1
    assert tools[0].tool == "ipython"
    assert tools[0].content == 'print("Hello, world!")'


def test_gptme_xml_format_with_angle_bracket_content():
    """Test that <toolname> content with angle-bracket tokens is not truncated.

    Regression test: etree.HTMLParser treats <filename> as a child element,
    so child.text only returns text before the first such tag. Using itertext()
    preserves the full content.
    """
    content = """
<tool-use>
<save args="/workspace/scrub.py">
#!/usr/bin/env python3
import sys

def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <filename>", file=sys.stderr)
        return 1
    print(sys.argv[1])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
</save>
</tool-use>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 1
    assert tools[0].tool == "save"
    # The <filename> token causes the HTML parser to create a child element,
    # but itertext() ensures text AFTER it (in tail) is still captured.
    # The tag name itself is consumed (acceptable), but the surrounding code is preserved.
    assert tools[0].content is not None
    assert "raise SystemExit(main())" in tools[0].content


def test_haiku_xml_format_with_angle_bracket_content():
    """Test Haiku format with angle-bracket tokens in content is not truncated."""
    content = """
<function_calls>
<invoke name="save" args="/workspace/script.py">
#!/usr/bin/env python3
import sys

def usage():
    print("Usage: script.py <input> <output>")

if __name__ == "__main__":
    usage()
</invoke>
</function_calls>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 1
    assert tools[0].tool == "save"
    # <input> and <output> are HTML void elements so they're consumed by the HTML parser,
    # but itertext() ensures code AFTER them is still captured (tail text preserved).
    assert tools[0].content is not None
    assert 'if __name__ == "__main__":' in tools[0].content


@pytest.fixture()
def elementtree_fallback(monkeypatch):
    """Simulate lxml being absent by patching _LXML_AVAILABLE to False."""
    monkeypatch.setattr(_base, "_LXML_AVAILABLE", False)
    return


def test_gptme_xml_format_elementtree_fallback(elementtree_fallback):
    """ElementTree fallback parses gptme XML format correctly."""
    content = """
<tool-use>
<bash>
echo hello
</bash>
</tool-use>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 1
    assert tools[0].tool == "bash"
    assert tools[0].content is not None
    assert "echo hello" in tools[0].content


def test_haiku_xml_format_elementtree_fallback(elementtree_fallback):
    """ElementTree fallback parses Haiku function_calls format correctly."""
    content = """
<function_calls>
<invoke name="bash">
echo world
</invoke>
</function_calls>
"""
    tools = list(ToolUse._iter_from_xml(content))
    assert len(tools) == 1
    assert tools[0].tool == "bash"
    assert tools[0].content is not None
    assert "echo world" in tools[0].content


def test_elementtree_fallback_no_tooluse(elementtree_fallback):
    """ElementTree fallback returns empty for content without tool calls."""
    tools = list(ToolUse._iter_from_xml("Just plain text"))
    assert tools == []


@pytest.mark.parametrize("parser", ["lxml", "etree"])
def test_parser_consistency(parser):
    """Both parsers yield consistent results for well-formed input."""
    from gptme.tools.base import _LXML_AVAILABLE

    if parser == "lxml" and not _LXML_AVAILABLE:
        pytest.skip("lxml not installed")

    content = """
<function_calls>
<invoke name="shell">
echo hello
</invoke>
</function_calls>
"""
    if parser == "lxml":
        tools = list(ToolUse._iter_from_xml_lxml(content))
    else:
        tools = list(ToolUse._iter_from_xml_etree(content))

    assert len(tools) == 1
    assert tools[0].tool == "shell"
    assert tools[0].content == "echo hello"


_PAGE = "<!DOCTYPE html>\n<h1>Tags</h1>\n<p>Use &lt;b&gt; &amp; &nbsp;</p>"


@pytest.mark.parametrize(
    ("body", "content"),
    [
        (_PAGE, _PAGE),
        ("cat <<EOF > f\n<b>x</b>\nEOF", "cat <<EOF > f\n<b>x</b>\nEOF"),
        ("curl 'x?a=1&copy=2&notify=3'", "curl 'x?a=1&copy=2&notify=3'"),
        ("ls <file> 2>&1 | sort", "ls <file> 2>&1 | sort"),
        ("make &amp;&amp; sort &lt; in", "make && sort < in"),
        ("echo &amp;lt; &#39;x&#39;", "echo &lt; 'x'"),
        ("echo '</shell>' done", "echo '</shell>' done"),
        ("<![CDATA[echo '<b>' &amp;]]>", "echo '<b>' &amp;"),
        ("<![CDATA[\necho '</shell>'\n]]>", "echo '</shell>'"),
        (
            "<![CDATA[echo '<tool-use><shell>x</shell></tool-use>']]>",
            "echo '<tool-use><shell>x</shell></tool-use>'",
        ),
    ],
)
def test_xml_call_content_is_kept_as_written(body, content):
    """Models rarely escape content, and an HTML parser would change it."""
    message = f"Is 1 < 2?\n<tool-use>\n<shell>\n{body}\n</shell>\n</tool-use>"
    [call] = ToolUse.iter_from_content(message, tool_format_override="xml")
    assert (call.tool, call.args, call.content) == ("shell", [], content)
    assert call.start == message.index("<shell>")


@pytest.mark.parametrize("lxml", [True, False])
def test_xml_calls_of_all_kinds_keep_their_order(monkeypatch, lxml):
    """The <function_calls> block is read by lxml, or by etree without it."""
    if lxml:
        pytest.importorskip("lxml")
    monkeypatch.setattr("gptme.tools.base._LXML_AVAILABLE", lxml)
    message = (
        "<!-- <tool-use><shell>no</shell></tool-use> -->\n"
        '<tool-use><save args="a&amp;b.html?x=1&copy=2"><i>1</i></save>'
        "<read>2</read></tool-use>\n"
        '<function_calls><invoke name="shell"><command>3</command></invoke>'
        "</function_calls>\n"
        "<tool-use><shell>4</shell></tool-use>"
    )
    calls = list(ToolUse.iter_from_content(message, tool_format_override="xml"))
    assert [(c.tool, c.args, c.content) for c in calls] == [
        ("save", ["a&b.html?x=1&copy=2"], "<i>1</i>"),
        ("read", [], "2"),
        ("shell", [], "3"),
        ("shell", [], "4"),
    ]


def test_malformed_xml_call_still_goes_to_the_lenient_parser():
    pytest.importorskip("lxml")
    message = "<tool-use>\n<shell>ls\n</tool-use>"
    [call] = ToolUse.iter_from_content(message, tool_format_override="xml")
    assert (call.tool, call.content) == ("shell", "ls")


def test_xml_tool_name_in_capitals(monkeypatch):
    """<Shell> is the shell tool, but a tool that is loaded with capitals keeps them."""
    loaded = {name: ToolSpec(name, "") for name in ("shell", "github.getIssue")}
    monkeypatch.setattr("gptme.tools.get_tool", loaded.get)
    message = (
        "<tool-use><Shell>ls</Shell><github.getIssue>{}</github.getIssue></tool-use>"
    )
    calls = ToolUse.iter_from_content(message, tool_format_override="xml")
    assert [c.tool for c in calls] == ["shell", "github.getIssue"]


@pytest.mark.parametrize("lxml", [True, False])
@pytest.mark.parametrize(
    "template",
    [
        "<tool-use>\n<append args='a.py'>{}</append>\n</tool-use>",
        "<tool-use>\n<append args='a.py'><![CDATA[{}]]></append>\n</tool-use>",
        # Not a row of closed tags, so the lenient parsers read it.
        "<tool-use>\nHere:\n<append args='a.py'>{}</append>\n</tool-use>",
        '<function_calls>\n<invoke name="append" args="a.py">{}</invoke>\n</function_calls>',
    ],
)
@pytest.mark.parametrize(
    ("body", "content"),
    [
        ("\n    def b(self):\n        pass\n", "    def b(self):\n        pass"),
        ("    def b(self):\n        pass\n", "    def b(self):\n        pass"),
        ("\n\tgo build\n", "\tgo build"),
        # Blank lines around the content and spaces in a one-line call are layout.
        ("\n  \n  a\n\n  b\n\n  ", "  a\n\n  b"),
        (" ls ", "ls"),
        (" import os\nprint(os.sep)\n", "import os\nprint(os.sep)"),
        (" \n ", ""),
    ],
)
def test_xml_call_keeps_the_indentation_of_its_first_line(
    monkeypatch, lxml, template, body, content
):
    if lxml:
        pytest.importorskip("lxml")
    monkeypatch.setattr("gptme.tools.base._LXML_AVAILABLE", lxml)
    message = template.format(body)
    [call] = ToolUse.iter_from_content(message, tool_format_override="xml")
    assert (call.tool, call.args, call.content) == ("append", ["a.py"], content)


def test_xml_append_keeps_a_method_in_its_class(tmp_path):
    """Without its indentation the method leaves the class, and the file still runs."""
    init_tools(["append"])
    path = tmp_path / "a.py"
    path.write_text("class A:\n    def a(self):\n        return 1\n\n")
    message = (
        f"<tool-use>\n<append args='{path}'>\n"
        "    def b(self):\n        return 2\n"
        "</append>\n</tool-use>"
    )
    [call] = ToolUse.iter_from_content(message, tool_format_override="xml")
    list(call.execute())
    namespace: dict = {}
    exec(path.read_text(), namespace)
    assert namespace["A"]().b() == 2
