"""Reading memory frontmatter that is not valid YAML."""

import pytest

from gptme.memory.schema import entry_from_text


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (
            'keywords:\n  - "raise money"\n  - seed round\n',
            ["raise money", "seed round"],
        ),
        ("keywords:\n- fundraising\n", ["fundraising"]),
        ('keywords: ["raise money", seed]\n', ["raise money", "seed"]),
        ("keywords:\n", []),
    ],
)
def test_keywords_survive_invalid_yaml(block, expected):
    """A colon in the description must not turn the keywords into "{}"."""
    entry = entry_from_text(
        "---\nname: odd\ndescription: note: a colon\n"
        f"metadata:\n  type: project\n{block}status: living\n---\nbody\n"
    )
    assert entry.keywords == expected
    assert entry.type == "project"
    assert entry.status == "living"
