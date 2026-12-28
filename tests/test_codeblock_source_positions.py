"""Optional source positions must not change extracted code-block payloads."""

import pytest

from gptme.codeblock import Codeblock


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_source_positions_survive_removed_reasoning(newline: str) -> None:
    source = newline.join(
        ["<think>", "a", "b", "c", "</think>", "```complete", "answer", "```"]
    )
    default = Codeblock.iter_from_markdown(source)
    positioned = Codeblock.iter_from_markdown(source, preserve_positions=True)
    assert default == positioned
    assert positioned[0].start == 5
    assert positioned[0].end == 7
    assert default[0].start != positioned[0].start


def test_source_end_covers_nested_same_width_fences() -> None:
    source = (
        "```clarify\nWhich?\n```python\nx = 1\n```\nUse this?\n"
        "```complete\nDone\n```\nOr not?\n```"
    )
    default = Codeblock.iter_from_markdown(source)
    positioned = Codeblock.iter_from_markdown(source, preserve_positions=True)
    assert default == positioned
    assert len(positioned) == 1
    assert positioned[0].start == 0
    assert positioned[0].end == 10
    assert "```complete\nDone\n```" in positioned[0].content
