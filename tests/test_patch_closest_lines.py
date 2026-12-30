"""A patch that does not match says what the file has instead."""

import pytest

from gptme.tools.patch import apply


@pytest.fixture(autouse=True)
def no_recovery_mode(monkeypatch):
    monkeypatch.delenv("GPTME_PATCH_RECOVERY", raising=False)


def error(original: str, content: str) -> str:
    patch = f"<<<<<<< ORIGINAL\n{original}\n=======\nnew\n>>>>>>> UPDATED"
    with pytest.raises(ValueError, match="original chunk not found") as e:
        apply(patch, content)
    return str(e.value)


@pytest.mark.parametrize(
    ("original", "actual"),
    [
        ("## total\n`total()` adds.", "## total\n\n`total()` adds."),
        ("a = 1\n\nb = 2", "a = 1\n\n\nb = 2"),
        ("a = 1\n\nb = 2", "a = 1\nb = 2"),
    ],
)
def test_only_blank_lines_differ(original, actual):
    message = error(original, f"first line\n{actual}\nlast line\n")
    stop = 2 + actual.count("\n")
    assert (
        f"lines 2-{stop}, where only the blank lines (or spaces on them) differ:"
        in message
    )
    assert f"original\n{actual}\n```" in message
    assert "first line" not in message
    assert "last line" not in message


def test_wrong_indentation_shows_the_real_one():
    message = error("if x:\n  go()", "def f():\n    if x:\n        go()\n")
    assert "only the blank lines" not in message
    assert "lines 1-3:" in message
    assert "    if x:\n        go()\n```" in message


def test_best_stretch_wins_over_an_earlier_single_line():
    content = "import os\n" + "filler\n" * 20 + "import os\nrun(1)\nstop()\n"
    message = error("import os\nrun(2)\nstop()", content)
    assert "lines 20-24:" in message
    assert "import os\nrun(1)\nstop()" in message


@pytest.mark.parametrize("original", ["nothing like it", "}\n}"])
def test_no_hint_without_a_known_line(original):
    message = error(original, "def f():\n}\n")
    assert message == "original chunk not found in file"


def test_long_match_names_the_lines_only():
    long = "x" * 3000
    message = error(f"start\n{long}", f"start\n\n{long}\n")
    assert (
        "lines 1-3, where only the blank lines (or spaces on them) differ." in message
    )
    assert long not in message


def test_recovery_mode_still_shows_the_whole_file(monkeypatch):
    monkeypatch.setenv("GPTME_PATCH_RECOVERY", "1")
    message = error("a\nb", "top\na\n\nb\n")
    assert "Here are the actual file contents" in message
    assert "closest" not in message


def test_later_hunk_gets_no_hint_from_half_patched_text():
    block = (
        "<<<<<<< ORIGINAL\nimport os\n=======\nimport os\nnew 1\nnew 2\n>>>>>>> UPDATED\n"
        "<<<<<<< ORIGINAL\nrun(2)\nstop()\n=======\nrun(3)\n>>>>>>> UPDATED\n"
    )
    with pytest.raises(ValueError, match="Hunk 2/2 failed") as exc:
        apply(block, "import os\nrun(1)\nstop()\n")
    assert "closest match" not in str(exc.value)
    assert "new 1" not in str(exc.value)
