"""Lesson ``tools:`` matching sees tool-format (function-calling) calls.

With ``--tool-format tool`` an assistant turn stores its calls as
``@tool(call_id): {json}`` lines, not code blocks. ``_extract_recent_tools``
read code blocks only, so ``MatchContext.tools_used`` was always empty and a
lesson's ``tools:`` match (+2.0 score) never fired; a lesson matched by tools
alone was never included.
"""

from pathlib import Path

from gptme.lessons.matcher import LessonMatcher, MatchContext
from gptme.lessons.parser import Lesson, LessonMetadata
from gptme.message import Message
from gptme.tools.lessons import _extract_message_content, _extract_recent_tools

MD = "On it.\n```ipython\nimport numpy as np\n```"
TF = 'On it.\n@ipython(call_1): {"code": "import numpy as np"}'
TF_MULTI = (
    '@shell(call_1): {"command": "ls"}\n@patch(call_2): {"path": "a.py", "patch": "x"}'
)


def _log(text: str) -> list[Message]:
    return [Message("user", "fix the build"), Message("assistant", text)]


def test_markdown_and_tool_format_report_the_same_tool():
    assert _extract_recent_tools(_log(MD)) == ["ipython"]
    assert _extract_recent_tools(_log(TF)) == ["ipython"]


def test_tool_format_multiple_calls():
    assert _extract_recent_tools(_log(TF_MULTI)) == ["shell", "patch"]


def test_tool_format_call_inside_code_fence_is_not_a_call():
    text = 'Example:\n```text\n@shell(call_1): {"command": "ls"}\n```'
    assert _extract_recent_tools(_log(text)) == []


def test_tools_only_lesson_matches_in_tool_format():
    lesson = Lesson(
        path=Path("/tmp/ipython-tools-only.md"),
        metadata=LessonMetadata(tools=["ipython"]),
        title="ipython tips",
        description="",
        category="tools",
        body="",
    )
    for text in (MD, TF):
        log = _log(text)
        ctx = MatchContext(
            message=_extract_message_content(log),
            tools_used=_extract_recent_tools(log),
        )
        matches = LessonMatcher().match([lesson], ctx)
        assert [m.matched_by for m in matches] == [["tool:ipython"]], text
