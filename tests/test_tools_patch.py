import json
import os
import time
from pathlib import Path

import pytest

from gptme.tools import ToolUse, init_tools
from gptme.tools.patch import Patch, apply, execute_patch

example_patch = """
<<<<<<< ORIGINAL
original lines
=======
modified lines
>>>>>>> UPDATED
"""


def test_execute_patch(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("original lines")
    result = next(execute_patch(example_patch, [str(target)], None)).content

    assert "successfully" in result
    assert target.read_text() == "modified lines"


def test_apply_simple():
    codeblock = example_patch
    content = """original lines"""
    result = apply(codeblock, content)
    assert result == """modified lines"""


def test_apply_function():
    content = """
def hello():
    print("hello")

if __name__ == "__main__":
    hello()
"""

    codeblock = """
<<<<<<< ORIGINAL
def hello():
    print("hello")
=======
def hello(name="world"):
    print(f"hello {name}")
>>>>>>> UPDATED
"""

    result = apply(codeblock, content)
    assert result.startswith(
        """
def hello(name="world"):
    print(f"hello {name}")
"""
    )


def test_apply_clear_file():
    content = "test"
    codeblock = """
<<<<<<< ORIGINAL
test
=======
>>>>>>> UPDATED
    """
    result = apply(codeblock, content)
    assert result == ""


def test_apply_rm_function():
    # only remove code in patch
    content = """
def hello():
    print("hello")

if __name__ == "__main__":
    hello()
"""

    codeblock = """
<<<<<<< ORIGINAL
def hello():
    print("hello")
=======
>>>>>>> UPDATED
"""
    result = apply(codeblock, content)
    assert result.count("\n") == content.count("\n") - 1


def test_apply_empty_lines():
    # a test where it replaces a empty line with 3 empty lines
    # checks that whitespace is preserved
    content = """
def hello():
    print("hello")

if __name__ == "__main__":
    hello()
"""
    codeblock = """
<<<<<<< ORIGINAL



=======




>>>>>>> UPDATED
"""
    result = apply(codeblock, content)
    assert "\n\n\n" in result


def test_apply_multiple():
    # tests multiple patches in a single codeblock, with placeholders in patches
    # checks that whitespace is preserved
    content = """
def hello():
    print("hello")

if __name__ == "__main__":
    hello()
"""
    codeblock = """
<<<<<<< ORIGINAL
def hello():
=======
def hello_world():
>>>>>>> UPDATED

<<<<<<< ORIGINAL
    hello()
=======
    hello_world()
>>>>>>> UPDATED
"""
    result = apply(codeblock, content)
    assert "    hello_world()" in result


def test_apply_with_placeholders_rejected():
    # Omitted source is not literal ORIGINAL context; use separate hunks instead.
    content = """
def hello():
    print("hello")
"""
    codeblock = """
<<<<<<< ORIGINAL
def hello():
    # ...
=======
def hello_world():
    # ...
>>>>>>> UPDATED
"""
    with pytest.raises(ValueError, match="not found"):
        apply(codeblock, content)


def test_patch_minimal():
    p = Patch(
        """1
2
3
""",
        """1
0
3
""",
    )
    assert (
        p.diff_minimal()
        == """ 1
-2
+0
 3"""
    )
    assert p.diff_minimal(strip_context=True) == "-2\n+0"


def test_apply_with_extra_divider_fails():
    """Test that extra ======= markers before >>>>>>> UPDATED cause a clear error."""
    # This is the problematic case where Claude adds an extra =======
    codeblock = """
<<<<<<< ORIGINAL
    print("Hello world")
=======
    name = input("What is your name? ")
    print(f"Hello {name}")
=======
>>>>>>> UPDATED
"""

    # Should raise a clear error about the extra divider
    try:
        list(Patch.from_codeblock(codeblock.strip()))
        raise AssertionError("Expected ValueError for extra ======= marker")
    except ValueError as e:
        assert "extra ======= marker found" in str(e)
        assert "Use only one =======" in str(e)


example_patch_with_nested_codeblock = '''
<<<<<<< ORIGINAL
        return_prompt = """Thank you for doing the task, please reply with a JSON codeblock on the format:

```json
{
    result: 'A description of the task result/outcome',
    status: 'success' | 'failure',
}
```"""
=======
        return_prompt = """Thank you for doing the task, please reply with a JSON codeblock on the format:

```json
{
    "result": "A description of the task result/outcome",
    "status": "success"
}
```"""
>>>>>>> UPDATED
```
'''


def test_apply_with_nested_codeblock():
    """Test that patches containing nested codeblocks (like ```json) work correctly."""
    # Parse the example patch to extract original and expected content
    patches = list(Patch.from_codeblock(example_patch_with_nested_codeblock.strip()))
    patch = patches[0]

    content = patch.original
    expected = patch.updated

    result = apply(example_patch_with_nested_codeblock.strip(), content)
    assert result == expected


spaces = "    "  # 4 spaces

content = f"""
def hello():
    print('hello')
{spaces}
    print('world')
""".strip()

content_without_spaces = """
def hello():
    print('hello')

    print('world')
""".strip()


def test_apply_with_differing_whitespace():
    """Test that patches work correctly even if there are lines with only whitespace that differ."""

    # first lets try to patch content with spaces using ORIGINAL without spaces
    codeblock = f"""
<<<<<<< ORIGINAL
{content_without_spaces}
=======
def hello():
    print('hello')
{spaces}
    print('world2')
>>>>>>> UPDATED
"""

    # this should successfully match the case with spaces even if they differ, returning the case without
    result = apply(codeblock, content)
    assert result == content.replace("world", "world2")


def test_apply_with_differing_whitespace_reverse():
    # now try the reverse, patching content without spaces using ORIGINAL with spaces
    codeblock = f"""
<<<<<<< ORIGINAL
{content}
=======
{content_without_spaces.replace("world", "world3")}
>>>>>>> UPDATED
"""
    result2 = apply(codeblock, content_without_spaces)
    assert result2 == content_without_spaces.replace("world", "world3")


def test_relaxed_match_edits_the_matched_lines_not_an_earlier_substring():
    """The relaxed match must be applied where it matched.

    ``    return 1\\n\\n`` only matches g() under relaxed whitespace (its blank
    line holds spaces). The same text also occurs earlier as the tail of f()'s
    more-indented line, which a plain ``str.replace`` would hit instead.
    """
    content = (
        "def f():\n"
        "    if c:\n"
        "        return 1\n"
        "    \n"
        "def g():\n"
        "    return 1\n"
        "    \n"
        "h()\n"
    )
    result = Patch("    return 1\n\n", "    return 2\n\n").apply(content)
    assert result == (
        "def f():\n    if c:\n        return 1\n    \ndef g():\n    return 2\n\nh()\n"
    )


@pytest.mark.parametrize(
    ("content", "original", "expected"),
    [
        # Text follows the match: the line end after the match stays.
        ("a\n  \nb\nc\n", "a\n\nb", "X\nc\n"),
        ("a\n  \nb\n", "a\n\nb", "X\n"),
        # The other way round: the spaces are in ORIGINAL.
        ("a\n\nb\nc\n", "a\n  \nb", "X\nc\n"),
        # The match ends the file, without a final newline.
        ("a\n  \nb", "a\n\nb", "X"),
        # ORIGINAL ends in a whitespace-only line.
        ("a\n\nc\n", "a\n  ", "X\nc\n"),
    ],
)
def test_relaxed_match_keeps_the_text_after_it(content, original, expected):
    """ORIGINAL's last line has no line end, but the file's line usually does."""
    assert Patch(original, "X").apply(content) == expected


@pytest.mark.parametrize("content", ["a\n  \nbc\n", "a\n  \n  b\n"])
def test_relaxed_match_needs_the_whole_last_line(content):
    with pytest.raises(ValueError, match="original chunk not found"):
        Patch("a\n\nb", "X").apply(content)


def test_relaxed_match_in_two_places_is_refused_when_text_follows():
    with pytest.raises(ValueError, match="2 matches with relaxed whitespace"):
        Patch("a\n\nb", "X").apply("a\n  \nb\nc\na\n\t\nb\nd\n")


def test_relaxed_ambiguous_match_does_not_rescan_character_offsets(monkeypatch):
    """Count offset work rather than relying on a machine-dependent time limit."""
    import gptme.tools.patch as patch_module

    measured_characters = 0

    def counted_len(value):
        nonlocal measured_characters
        if isinstance(value, str):
            measured_characters += len(value)
        return len(value)

    monkeypatch.setattr(patch_module, "len", counted_len, raising=False)
    content = "    \n" * 1000
    with pytest.raises(ValueError, match="999 matches with relaxed whitespace"):
        Patch("\n\n", "replacement\n").apply(content)

    # Computing offsets at most once is linear; per-match prefix sums are not.
    assert measured_characters <= len(content)


def test_patch_path_traversal_relative(tmp_path):
    """Test that path traversal via relative paths is blocked for patch."""
    import os

    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        # Create a file outside the working directory
        parent_file = tmp_path / "outside.txt"
        parent_file.write_text("original lines")

        subdir = tmp_path / "work"
        subdir.mkdir()
        os.chdir(subdir)

        patch_content = """
<<<<<<< ORIGINAL
original lines
=======
modified lines
>>>>>>> UPDATED
"""

        messages = list(execute_patch(patch_content, ["../outside.txt"], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Path traversal detected" in messages[0].content
    finally:
        os.chdir(original_cwd)


def test_patch_path_traversal_symlink(tmp_path, requires_symlinks):
    """Test that symlink-based path traversal is blocked for patch."""
    import os

    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        # Create a directory and file outside the cwd
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        target_file = outside_dir / "target.txt"
        target_file.write_text("original lines")

        # Create work directory
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        os.chdir(work_dir)

        # Create a symlink in work_dir pointing to outside_dir
        symlink = work_dir / "escape_link"
        symlink.symlink_to(outside_dir)

        patch_content = """
<<<<<<< ORIGINAL
original lines
=======
modified lines
>>>>>>> UPDATED
"""

        messages = list(execute_patch(patch_content, ["escape_link/target.txt"], None))
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Path traversal detected" in messages[0].content
    finally:
        os.chdir(original_cwd)


def test_apply_rst_heading_underlines():
    """Test that RST heading underlines (===================) don't trigger separator detection.

    Regression test for https://github.com/gptme/gptme/issues/1201
    """
    content = """System Dependencies
===================

Some gptme features require additional dependencies.
"""

    codeblock = """
<<<<<<< ORIGINAL
Some gptme features require additional dependencies.
=======
Some gptme features require system packages.
>>>>>>> UPDATED
"""
    result = apply(codeblock, content)
    assert "system packages" in result
    assert "===================" in result  # RST underline preserved


@pytest.mark.parametrize(
    "invocation", ["patch", "patch_many", "patch_many_headers", "patch_many_kwargs"]
)
def test_patch_original_ending_in_a_seven_character_underline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invocation: str
) -> None:
    """A seven-character underline in ORIGINAL must not leave dividers in the file.

    Regression test for https://github.com/gptme/gptme/issues/7964
    """
    monkeypatch.chdir(tmp_path)
    init_tools(["patch", "patch_many"])
    f = tmp_path / "README.rst"
    before = "Install\n=======\n\nRun pip.\n"
    f.write_text(before)
    patch = (
        "<<<<<<< ORIGINAL\nInstall\n=======\n=======\n"
        "Installation\n============\n>>>>>>> UPDATED"
    )
    if invocation == "patch_many_headers":
        call = ToolUse("patch_many", [], f"=== PATH: README.rst ===\n{patch}")
    elif invocation == "patch_many_kwargs":
        call = ToolUse(
            "patch_many",
            None,
            None,
            kwargs={"patches": json.dumps([{"path": "README.rst", "patch": patch}])},
        )
    else:
        call = ToolUse(invocation, ["README.rst"], patch)
    messages = list(call.execute())
    assert any("extra ======= marker found" in msg.content for msg in messages)
    assert any("literal ======= line" in msg.content for msg in messages)
    assert any("use `save`" in msg.content for msg in messages)
    assert all("successfully" not in msg.content for msg in messages)
    assert f.read_text() == before


@pytest.mark.parametrize("updated", ["======= status", "heading\n======= status"])
def test_apply_seven_equals_followed_by_text(updated: str) -> None:
    """Seven equals signs followed by text are not a divider line."""
    codeblock = f"<<<<<<< ORIGINAL\nold\n=======\n{updated}\n>>>>>>> UPDATED"
    assert apply(codeblock, "old\n") == updated + "\n"


def test_apply_rst_heading_in_updated_content():
    """Test that adding RST headings in updated content works.

    Regression test for https://github.com/gptme/gptme/issues/1201
    """
    content = """Some text here.
"""

    # Patch that adds an RST heading
    codeblock = """
<<<<<<< ORIGINAL
Some text here.
=======
System Dependencies
===================

Some text here.
>>>>>>> UPDATED
"""
    result = apply(codeblock, content)
    assert "System Dependencies" in result
    assert "===================" in result


def test_apply_multiple_hunks_error_message():
    """Test that multi-hunk failures show which hunk failed."""
    from gptme.tools.patch import apply

    original = """def foo():
    pass

def bar():
    pass
"""
    # First hunk will succeed, second will fail
    patch = """<<<<<<< ORIGINAL
def foo():
    pass
=======
def foo():
    return 1
>>>>>>> UPDATED
<<<<<<< ORIGINAL
def nonexistent():
    pass
=======
def nonexistent():
    return 2
>>>>>>> UPDATED
"""
    try:
        apply(patch, original)
        raise AssertionError("Should have raised ValueError")
    except ValueError as e:
        error_msg = str(e)
        # Should indicate which hunk failed and how many succeeded
        assert "2/2" in error_msg or "Hunk 2" in error_msg
        assert (
            "1 hunk" in error_msg.lower() or "applied successfully" in error_msg.lower()
        )


def test_execute_patch_size_warning(tmp_path):
    """Test that a warning fires when the patch is large (>1000 chars) and bigger than the result.

    Regression test: old condition was `1000 < full_file_len < patch_len`, which missed the case
    where the patch removes lots of content leaving a tiny result (<1000 chars). The fix checks
    `1000 < patch_len > full_file_len` so that it's the PATCH size, not the result size, that
    determines whether the warning fires.
    """
    # Build a large (>1000 char) patch that replaces many lines with a single short line
    long_original = "\n".join(
        f"line {i}: some content to make this patch big enough" for i in range(25)
    )
    patch = f"""<<<<<<< ORIGINAL
{long_original}
=======
short
>>>>>>> UPDATED"""

    assert len(patch) > 1000, (
        f"patch must be >1000 chars for test validity, got {len(patch)}"
    )
    result_len = len("short\n")
    assert result_len < 1000, (
        "result must be <1000 chars to exercise the fixed condition"
    )

    target = tmp_path / "target.txt"
    target.write_text(long_original)
    result = next(execute_patch(patch, [str(target)], None)).content

    assert "Note: The patch was big" in result
    assert target.read_text() == "short"


def test_execute_patch_non_utf8_file_mentions_encoding(tmp_path):
    f = tmp_path / "latin1.txt"
    f.write_bytes(b"caf\xe9\noriginal lines\n")

    msg = next(execute_patch(example_patch, [str(f)], None)).content

    assert "not valid UTF-8" in msg
    assert "0xe9" in msg
    assert f.read_bytes() == b"caf\xe9\noriginal lines\n"


def test_execute_patch_multi_hunk_failure_says_nothing_written(tmp_path):
    f = tmp_path / "two.txt"
    f.write_text("first\nsecond\n")
    two_hunks = """
<<<<<<< ORIGINAL
first
=======
FIRST
>>>>>>> UPDATED
<<<<<<< ORIGINAL
missing
=======
MISSING
>>>>>>> UPDATED
"""

    msg = next(execute_patch(two_hunks, [str(f)], None)).content

    assert "Hunk 2/2 failed" in msg
    assert "applied successfully" not in msg
    assert "no changes were written" in msg
    assert f.read_text() == "first\nsecond\n"


def test_execute_patch_preserves_crlf(tmp_path):
    f = tmp_path / "crlf.txt"
    f.write_bytes(b"first\r\noriginal lines\r\nlast\r\n")

    result = next(execute_patch(example_patch, [str(f)], None)).content

    assert "successfully" in result
    assert f.read_bytes() == b"first\r\nmodified lines\r\nlast\r\n"


def test_execute_patch_keeps_lf(tmp_path):
    f = tmp_path / "lf.txt"
    f.write_bytes(b"first\noriginal lines\nlast\n")

    next(execute_patch(example_patch, [str(f)], None))

    assert f.read_bytes() == b"first\nmodified lines\nlast\n"


def test_execute_patch_crlf_in_updated_block_not_doubled(tmp_path):
    f = tmp_path / "crlf.txt"
    f.write_bytes(b"first\r\noriginal lines\r\nlast\r\n")
    crlf_patch = "<<<<<<< ORIGINAL\noriginal lines\n=======\nnew one\r\nnew two\n>>>>>>> UPDATED\n"

    next(execute_patch(crlf_patch, [str(f)], None))

    assert f.read_bytes() == b"first\r\nnew one\r\nnew two\r\nlast\r\n"


def test_execute_patch_crlf_in_updated_block_normalized_for_lf(tmp_path):
    """CRLF in UPDATED block is normalized for an LF file (no mixed endings)."""
    f = tmp_path / "lf.txt"
    f.write_bytes(b"first\noriginal lines\nlast\n")
    crlf_patch = "<<<<<<< ORIGINAL\noriginal lines\n=======\nnew one\r\nnew two\n>>>>>>> UPDATED\n"

    next(execute_patch(crlf_patch, [str(f)], None))

    assert f.read_bytes() == b"first\nnew one\nnew two\nlast\n"


@pytest.mark.timeout(10)
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs not supported on Windows")
def test_patch_refuse_fifo(tmp_path):
    """Patching a FIFO blocks forever at open(); the tool must refuse it."""
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    messages = list(execute_patch(example_patch, [str(fifo)], None))
    assert any("non-regular file" in m.content for m in messages)
    assert all("successfully" not in m.content for m in messages)


def test_execute_patch_keeps_lone_carriage_return(tmp_path):
    """Patching one line must not turn a lone CR elsewhere into a newline."""
    f = tmp_path / "progress.py"
    f.write_bytes(b'one\nbar = "a\rb"\ntwo\n')
    patch = "<<<<<<< ORIGINAL\ntwo\n=======\nTWO\n>>>>>>> UPDATED\n"

    result = next(execute_patch(patch, [str(f)], None)).content

    assert "successfully" in result
    assert f.read_bytes() == b'one\nbar = "a\rb"\nTWO\n'


@pytest.mark.parametrize(
    "include_context", [False, True], ids=["outside-hunk", "in-hunk"]
)
def test_execute_patch_preserves_trailing_content_cr(
    tmp_path: Path, include_context: bool
) -> None:
    target = tmp_path / "target.txt"
    target.write_bytes(b"first\r\r\noriginal lines\r\nlast\r\n")
    context = "first\r\n" if include_context else ""
    patch = (
        f"<<<<<<< ORIGINAL\n{context}original lines\n"
        f"=======\n{context}modified lines\n>>>>>>> UPDATED\n"
    )

    result = next(execute_patch(patch, [str(target)], None)).content

    assert "successfully" in result
    assert target.read_bytes() == b"first\r\r\nmodified lines\r\nlast\r\n"


@pytest.mark.parametrize("ending", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_execute_patch_drops_cr_from_closing_marker(
    tmp_path: Path, ending: bytes
) -> None:
    target = tmp_path / "target.txt"
    target.write_bytes(b"old" + ending + b"untouched" + ending)
    patch = "<<<<<<< ORIGINAL\nold\n=======\nnew\r\n>>>>>>> UPDATED\n"

    messages = list(execute_patch(patch, [str(target)], None))

    assert any("successfully" in msg.content for msg in messages)
    assert target.read_bytes() == b"new" + ending + b"untouched" + ending


def test_execute_patch_single_line_typo_shows_closest_lines(tmp_path: Path) -> None:
    target = tmp_path / "target.py"
    target.write_text(
        "def alpha():\n    return 1\n\ndef compute_total(items):\n    return sum(items)\n",
        encoding="utf-8",
    )
    patch = (
        "<<<<<<< ORIGINAL\n"
        "def compute_totals(items):\n"
        "=======\n"
        "def compute_total(items, tax=0):\n"
        ">>>>>>> UPDATED\n"
    )

    messages = list(execute_patch(patch, [str(target)], None))
    assert any("The closest match is lines" in msg.content for msg in messages)
    assert any("def compute_total(items):" in msg.content for msg in messages)


@pytest.mark.parametrize(("lines", "wanted", "width"), [(30_000, 40, 1), (500, 40, 60)])
def test_similar_line_search_does_not_make_a_failed_patch_wait(lines, wanted, width):
    from gptme.tools.patch import _closest_lines

    pad = "x" * width
    content = "\n".join(f"value_{i} = compute({i}, {pad})" for i in range(lines))
    original = "\n".join(f"valve_{i} := compute[{i}, {pad}]" for i in range(wanted))
    start = time.monotonic()
    assert _closest_lines(content, original) == ""
    assert time.monotonic() - start < 5
