"""The streaming tool-use pre-check must not change where generation breaks."""

import json
import random

import pytest

from gptme.llm import _tooluse_break_check_char
from gptme.llm._tool_break import ToolBreakGate
from gptme.tools import init_tools
from gptme.tools.base import ToolUse, get_tool_format, set_tool_format

F = chr(96) * 3


def _runnable(text: str) -> bool:
    return any(t.is_runnable for t in ToolUse.iter_from_content(text, streaming=True))


def _first_break(text: str, gated: bool) -> int | None:
    gate = ToolBreakGate()
    pos = 0
    while (nl := text.find("\n", pos)) >= 0:
        pos = nl + 1
        out = text[: nl + 1]
        if gated and not gate.may_complete(out, "\n"):
            continue
        if _runnable(out):
            return nl
    return None


def test_gate_skips_ordinary_lines_and_keeps_fence_and_blank_lines():
    assert not ToolBreakGate().may_complete("hello\nworld\n", "\n")
    assert not ToolBreakGate().may_complete(F + "shell\necho hi\n", "\n")
    assert ToolBreakGate().may_complete(F + "shell\necho hi\n" + F + "\n", "\n")
    assert ToolBreakGate().may_complete(F + "shell\necho hi\n" + F + "\n\n", "\n")
    assert not ToolBreakGate().may_complete("~~~\n", "\n")  # not a fence to the parser
    # A blank line only matters right after a fence line (past other blanks).
    assert not ToolBreakGate().may_complete(F + "shell\necho hi\n\n", "\n")
    assert not ToolBreakGate().may_complete("hello\n \n\n", "\n")
    assert not ToolBreakGate().may_complete("\n", "\n")
    assert ToolBreakGate().may_complete(F + "save a\nx\n" + F + "\n \n", "\n")
    assert ToolBreakGate().may_complete(F + "save a\nx\n" + F + "\n\n\n", "\n")
    # The parser reads a lone "\r" as a line end.
    assert ToolBreakGate().may_complete(F + "save a\nx\r" + F + "\n", "\n")
    assert ToolBreakGate().may_complete(F + "save a\nx\r" + F + "\n\n", "\n")
    assert ToolBreakGate().may_complete(F + "save a\nx\n" + F + "\rhello\n", "\n")
    assert ToolBreakGate().may_complete(F + "save a\nx\n" + F + "\n\rhello\n", "\n")
    assert not ToolBreakGate().may_complete(F + "save a\r\nx\r\n", "\n")


def test_gate_never_changes_the_break_position():
    init_tools(None)
    rng = random.Random(7)
    langs = ["shell", "python", "save", "append", "patch", "text", "json", "tmux", ""]
    lines = [
        "echo hi",
        "x = 1",
        "",
        "",
        " ",
        "hello",
        "<<EOF",
        "EOF",
        "$(date)",
        "'q",
        "  ind",
    ]
    newlines = ["\n"] * 8 + ["\r\n", "\r"]
    ran = 0
    for _ in range(1500):
        parts = []
        for _ in range(rng.randint(1, 14)):
            r = rng.random()
            if r < 0.35:
                parts.append(F + rng.choice(langs))
            elif r < 0.55:
                parts.append(F + rng.choice(["", " "]))
            elif r < 0.6:
                parts.append(rng.choice(["~~~", chr(96) * 4, F + F]))
            else:
                parts.append(rng.choice(lines))
        text = parts[0]
        for part in parts[1:]:
            text += rng.choice(newlines) + part
        text += rng.choice(["", "\n"])
        base = _first_break(text, gated=False)
        gated = _first_break(text, gated=True)
        assert base == gated, repr(text)
        ran += base is not None
    assert ran > 10  # the corpus does contain runnable calls


@pytest.fixture
def tool_format(request):
    before = get_tool_format()
    set_tool_format(request.param)
    yield request.param
    set_tool_format(before)


def _break_position(text: str, gated: bool) -> int | None:
    """Where generation stops, checking at the characters the reply loop checks."""
    gate = ToolBreakGate()
    for i, char in enumerate(text):
        if not _tooluse_break_check_char(char):
            continue
        out = text[: i + 1]
        if gated and not gate.may_complete(out, char):
            continue
        if _runnable(out):
            return i
    return None


_NATIVE_PARTS = [
    '@shell(c1): {"command": "ls"}',
    '@shell(c2): {"command": "a \\"}\\" {b"}',
    '@shell(c3): {"command": "x", "o": {"a": {}}}',
    '@nosuch(c4): {"a": {"b": "}"}}',
    '@shell(c5): {"command": "open',
    '@save(c6): {"path": "a", "content": "}{\\n@shell(c7): {}"',
    "@save(c8): {",
    "@shell(c9):",
    "@app.route(x): }",
    "@shell(a)(b): {",
    "@(a): {",
    "@((a): {",
    "@shell(ä_²): {",
    "@shell(c1): \n\t{",
    "@shell(c1): \n@shell(c2): {",
    '{"command": "ls"}',
    "function f() { return {}; }",
    "}",
    '"',
    '"}',
    "\\",
]
_XML_PARTS = [
    "<tool-use>",
    "</tool-use>",
    "</tool-use >",
    "</tool-use\t>",
    "</tool-use\n>",
    "</function_calls >",
    "</function_calls\t>",
    "</function_calls\n>",
    "<shell>ls",
    "</shell>",
    "<shell>ls</shell>",
    "<tool-use><shell>a > b</shell></tool-use>",
    "<tool-use><nosuch>a</nosuch></tool-use>",
    "<function_calls>",
    '<invoke name="shell">ls</invoke>',
    "</function_calls>",
    "<!--",
    "-->",
    "<![CDATA[",
    "]]>",
    "a => b",
    "<h1>x</h1>",
]


@pytest.mark.parametrize("tool_format", ["tool", "xml"], indirect=True)
def test_gate_never_changes_the_break_position_in_other_formats(tool_format):
    init_tools(None)
    set_tool_format(tool_format)
    rng = random.Random(11)
    own = _NATIVE_PARTS if tool_format == "tool" else _XML_PARTS
    lines = [*own, *own, F, F, F + "shell", F + "js", F + "`", "ls", "", " ", "text"]
    ran = later = 0
    for _ in range(4000):
        text = "".join(
            rng.choice(lines) + rng.choice(["\n", "\n", "\n", "", " ", "\r\n", "\r"])
            for _ in range(rng.randint(1, 9))
        )
        base = _break_position(text, gated=False)
        assert base == _break_position(text, gated=True), repr(text)
        ran += base is not None
        later += base is not None and any(c in "}>" for c in text[:base])
    assert ran > 400  # the corpus does contain runnable calls
    assert later > 200  # also after characters that the gate turned down


@pytest.mark.parametrize("tool_format", ["tool", "xml"], indirect=True)
def test_large_call_is_parsed_once(tool_format):
    code = "function f(a) { if (a > 1) { return {k: a}; } }\n" * 500
    if tool_format == "tool":
        args = json.dumps({"path": "big.js", "content": code})
        text = f"@save(c1): {args}"
    else:
        text = f'<tool-use>\n<save args="big.js">\n{code}</save>\n</tool-use>'
    gate = ToolBreakGate()
    checks = [
        i
        for i, char in enumerate(text)
        if _tooluse_break_check_char(char) and gate.may_complete(text[: i + 1], char)
    ]
    assert checks == [len(text) - 1]


@pytest.mark.parametrize("wrapper", ["tool-use", "function_calls"])
@pytest.mark.parametrize("space", ["", " ", "\t", "\r", "\n", " \n\t"])
@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
@pytest.mark.parametrize("break_on_tooluse", [False, True])
def test_reply_stream_xml_closing_tag_matches_parser(
    monkeypatch, wrapper, space, chunk_size, break_on_tooluse
):
    """Use the real reply loop and parser, including the review's spaced end tags."""
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message

    init_tools(["shell"], include_mcp=False)
    before = get_tool_format()
    set_tool_format("xml")
    body = (
        "<shell>ls</shell>"
        if wrapper == "tool-use"
        else '<invoke name="shell">ls</invoke>'
    )
    call = f"<{wrapper}>{body}</{wrapper}{space}>"
    raw = call + "\nThis must not follow a runnable call."
    # The outer block extractor, unlike lxml alone, requires an exact end tag.
    assert _runnable(call) is (not space)
    expected = call if break_on_tooluse and not space else raw

    def chunks():
        for i in range(0, len(raw), chunk_size):
            yield raw[i : i + chunk_size]

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(chunks(), "mock/echo"),
    )
    monkeypatch.setattr("gptme.llm.rprint", lambda *args, **kwargs: None)
    try:
        result = _reply_stream(
            [Message("user", "hi")],
            "mock/echo",
            None,
            break_on_tooluse=break_on_tooluse,
        )
        assert result.content == expected
    finally:
        set_tool_format(before)


@pytest.mark.parametrize("tool_format", ["tool"], indirect=True)
@pytest.mark.parametrize("chunk_size", [1, 17, 100000])
@pytest.mark.parametrize("break_on_tooluse", [False, True])
def test_reply_stream_native_call(
    monkeypatch, tool_format, chunk_size, break_on_tooluse
):
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message

    init_tools(["save"], include_mcp=False)
    call = "@save(c1): " + json.dumps({"path": "a", "content": "a } b > c " * 100})
    raw = call + "\nThis must not follow a runnable call."
    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(
            (raw[i : i + chunk_size] for i in range(0, len(raw), chunk_size)),
            "mock/echo",
        ),
    )
    monkeypatch.setattr("gptme.llm.rprint", lambda *args, **kwargs: None)
    result = _reply_stream(
        [Message("user", "hi")],
        "mock/echo",
        None,
        break_on_tooluse=break_on_tooluse,
    )
    assert result.content == (call if break_on_tooluse else raw)


@pytest.mark.parametrize("tool_format", ["tool"], indirect=True)
def test_native_header_matches_parser(tool_format):
    from gptme.tools.base import toolcall_re

    rng = random.Random(8044)
    parts = [
        "@",
        "a",
        "(",
        ")",
        ":",
        "{",
        " ",
        "\n",
        "\r",
        "\t",
        "_",
        ".",
        "-",
        "ä",
        "²",
        "中",
        "a(b):",
        "@shell(c1):",
        "@(a):",
        "@((a):",
    ]
    for _ in range(4000):
        text = "".join(rng.choices(parts, k=rng.randint(0, 20))) + "{"
        gate = ToolBreakGate()
        for i, char in enumerate(text):
            if char in "\n}":
                gate._find_call(text[: i + 1])
        assert gate._find_call(text) == bool(toolcall_re.search(text)), repr(text)


@pytest.mark.parametrize("tool_format", ["tool"], indirect=True)
@pytest.mark.parametrize("prefix", ["", "@malformed ", "@name(" + "x" * 1000])
@pytest.mark.parametrize("native", [False, True])
def test_gate_does_not_rescan_long_lines(tool_format, native, prefix):
    """Count characters offered to searches, rather than asserting wall-clock timing."""

    class CountedText(str):
        scanned = 0

        def __getitem__(self, key):
            result = super().__getitem__(key)
            type(self).scanned += 1 if isinstance(key, int) else len(result)
            return result

        def find(self, sub, start=0, end=None):
            type(self).scanned += (len(self) if end is None else end) - start
            return super().find(sub, start, len(self) if end is None else end)

        def rfind(self, sub, start=0, end=None):
            type(self).scanned += (len(self) if end is None else end) - start
            return super().rfind(sub, start, len(self) if end is None else end)

    source = prefix + "a } b > c " * 1000
    text = (
        "@save(c1): " + json.dumps({"path": "a", "content": source})
        if native
        else source
    )
    gate = ToolBreakGate()
    for i, char in enumerate(text):
        if _tooluse_break_check_char(char):
            gate.may_complete(CountedText(text[: i + 1]), char)
    assert CountedText.scanned < 10 * len(text)


@pytest.mark.parametrize(
    "block",
    [
        "<tool-use>\n<!-- list files -->\n<shell>ls</shell>\n</tool-use>",
        "<tool-use><shell>ls</shell><!-- done --></tool-use>",
    ],
)
def test_comment_in_an_xml_block_does_not_crash_the_parser(block):
    init_tools(None)
    uses = ToolUse.iter_from_content(block, tool_format_override="xml")
    assert [(use.tool, use.content) for use in uses] == [("shell", "ls")]
