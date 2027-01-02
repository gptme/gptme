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


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        "<think>x</think>```complete\nDone\n```",
        "<think>\nx\n</think>```complete\nDone\n```",
        "```clarify\nWhich?\n``````complete\nDone\n```",
        "```clarify\nWhich?\n``````complete\nDone\n```\n",
        "```clarify\nWhich?\n``````````complete\nDone\n```````",
        "```complete\nFirst\n```\n<think>more</think>```complete\nSecond\n```",
        "<think>first</think>\n<think>second</think>```complete\nDone\n```",
        "```thinking>\nreason</thinking>```complete\nDone\n```",
        "reason</think>```complete\nDone\n```",
        "```complete\nFirst\n```<think>reason</think>\n```complete\nSecond\n```",
    ],
)
def test_position_tracking_keeps_default_payloads(
    source: str, newline: str, streaming: bool
) -> None:
    source = (source + "\n\n").replace("\n", newline)
    default = Codeblock.iter_from_markdown(source, streaming=streaming)
    positioned = Codeblock.iter_from_markdown(
        source, streaming=streaming, preserve_positions=True
    )
    assert default == positioned
    if not streaming:
        assert default


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_joined_fence_character_spans_are_disjoint(newline: str) -> None:
    first = "```clarify\nWhich?\n```".replace("\n", newline)
    second = "```complete\nDone\n```".replace("\n", newline)
    source = "<think>reason</think>" + first + second
    blocks = Codeblock.iter_from_markdown(source, preserve_positions=True)
    assert len(blocks) == 2
    assert source[blocks[0].source_start : blocks[0].source_end] == first
    assert source[blocks[1].source_start : blocks[1].source_end] == second
    assert blocks[0].source_end == blocks[1].source_start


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
