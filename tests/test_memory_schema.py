"""Reading memory frontmatter that is not valid YAML."""

import pytest

from gptme.memory.schema import MemoryEntry, entry_from_text


def _entry(block: str, description: str) -> MemoryEntry:
    return entry_from_text(
        f"---\nname: odd\ndescription: {description}\n"
        f"metadata:\n  type: project\n{block}status: living\n---\nbody\n"
    )


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ('keywords:\n  - "raise money"\n  - seed\n', ["raise money", "seed"]),
        ("keywords:\n- fundraising\n\n- seed # round\n", ["fundraising", "seed"]),
        ('keywords: ["raise money", seed]\n', ["raise money", "seed"]),
        ("keywords: [\n  a,\n  b\n  ]\n", ["a", "b"]),
        ("keywords: [\na,\nb\n]\n", ["a", "b"]),
        ("keywords:\n# topics\n- a\n# old\n- b\n", ["a", "b"]),
        ("keywords:\r\n- a\r\n\r\n- b\r\n", ["a", "b"]),
        ("keywords: seed\n", ["seed"]),
        ("keywords:\n", []),
    ],
)
def test_keywords_read_as_in_a_valid_file(block, expected):
    """A colon in the description must not turn the keywords into "{}"."""
    broken = _entry(block, "note: a colon")
    assert broken.keywords == _entry(block, "no colon").keywords == expected
    assert broken.type == "project"
    assert broken.status == "living"


@pytest.mark.parametrize(
    "value", [" [a, b", "[a, b]", "\n  - a: b: c", " " + "[" * 5000]
)
def test_invalid_keywords_are_dropped(value):
    """Not even a damaged list may stop a listing of the whole store."""
    entry = _entry(f"keywords:{value}\n", "note: a colon")
    assert entry.keywords == []
    assert entry.name == "odd"
