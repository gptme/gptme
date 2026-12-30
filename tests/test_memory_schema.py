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
        ("keywords: [no, null, 42]\n", ["no", "null", "42"]),
        ("keywords: [python, error: timeout]\n", ["python", "error: timeout"]),
        ("keywords:\n  - python\n  - error: timeout\n", ["python", "error: timeout"]),
        (
            'keywords:\n  - python  # language\n  - "raise money" # funding\n',
            ["python", "raise money"],
        ),
        ("keywords:\n  - error: at: once\n", ["error: at: once"]),
        ("keywords:\n  -  \n  - # later\n  - python\n", ["python"]),
        (
            "keywords:\n  - error: [a, b]\n  - error:\n  - at: once # why\n",
            ["error: [a, b]", "error:", "at: once"],
        ),
        (
            "keywords: [error: [a, b], [c], {}, d]\n",
            ["error: [a, b]", "[c]", "{}", "d"],
        ),
        ("keywords: [{c: d}, e]\n", ["{c: d}", "e"]),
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


def test_bracketed_text_stays_text():
    """Only list fields are read as lists; a bracketed name keeps its brackets."""
    entry = entry_from_text(
        "---\nname: [draft]\ntitle: [WIP]\ndescription: note: a colon\n---\nbody\n"
    )
    assert entry.name == "[draft]"
    assert entry.title == "[WIP]"


def test_deep_nesting_does_not_raise():
    """One damaged file must not stop a listing of the whole store."""
    entry = entry_from_text(
        f"---\nname: odd\ndescription: note: x\nkeywords: {'[' * 5000}\n---\nbody\n"
    )
    assert entry.name == "odd"
