"""An edit in a file that mixes CRLF and LF leaves the other lines alone."""

import random
from pathlib import Path

import pytest

from gptme.tools.patch import execute_patch
from gptme.tools.patch_many import execute_patch_many
from gptme.util.file_write import restore_line_endings

PATCH = "<<<<<<< ORIGINAL\nb\n=======\nB1\nB2\n>>>>>>> UPDATED\n"


@pytest.mark.parametrize("tool", ["patch", "patch_many"])
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (b"a\r\nb\nc\r\nd\n", b"a\r\nB1\nB2\nc\r\nd\n"),
        (b"a\nb\r\nc\nd\n", b"a\nB1\r\nB2\r\nc\nd\n"),
        (b"a\r\nb\r\nc\r\nd\n\ne", b"a\r\nB1\r\nB2\r\nc\r\nd\n\ne"),
        (b"a\nb\nc\r\r\nd", b"a\nB1\nB2\nc\r\r\nd"),
    ],
)
def test_only_the_patched_line_changes(
    tmp_path: Path, tool: str, before: bytes, after: bytes
):
    target = tmp_path / "target.txt"
    target.write_bytes(before)
    if tool == "patch":
        list(execute_patch(PATCH, [str(target)], None))
    else:
        list(execute_patch_many(PATCH, [str(target)], None))
    assert target.read_bytes() == after


@pytest.mark.parametrize(
    ("original", "text", "expected"),
    [
        (b"a\r\nb\n", "", ""),
        (b"a\r\nb\n", "new\na\nb\n", "new\r\na\r\nb\n"),
        (b"a\nb\r\nc", "a\nb\nc\nd\n", "a\nb\r\nc\r\nd\r\n"),
        (b"a\r\nb\nc\r\n", "a\nc\n", "a\r\nc\r\n"),
        (b"a\r\nb\r\n", "a\nx\nb\n", "a\r\nx\r\nb\r\n"),
        (b"a\nb\n", "a\nx\nb\n", "a\nx\nb\n"),
        # A CSV record with a line break in a cell becomes shorter, then longer.
        (b'h\r\n1,"x\ny"\r\n2,z\r\n', "h\n1,w\n2,z\n", "h\r\n1,w\r\n2,z\r\n"),
        (
            b'h\r\n1,"x\ny"\r\n2,z\r\n',
            'h\n1,"p\nq\nr"\n2,z\n',
            'h\r\n1,"p\nq\nr"\r\n2,z\r\n',
        ),
    ],
)
def test_restore_line_endings(original: bytes, text: str, expected: str):
    assert restore_line_endings(original, text) == expected


def test_random_edits_keep_the_text_and_every_other_line():
    rng = random.Random(4)
    for _ in range(300):
        # Distinct lines, so which line is which is never in doubt.
        lines = [f"line {i}" for i in range(rng.randint(1, 30))]
        original = [line + rng.choice(["\n", "\r\n"]) for line in lines]
        edited = [line for line in lines if rng.random() > 0.2]
        for i in range(rng.randint(0, 4)):
            edited.insert(rng.randint(0, len(edited)), f"new {i}")
        text = "".join(f"{line}\n" for line in edited)

        result = restore_line_endings("".join(original).encode(), text)

        assert result.replace("\r\n", "\n") == text
        kept = {line for line in result.splitlines(True) if line.startswith("line")}
        assert kept <= set(original)


def test_edits_far_apart_in_a_repetitive_file():
    rng = random.Random(4)
    lines = [rng.choice(["", "}", f"{rng.randint(0, 5)}"]) for _ in range(1500)]
    endings = ["\n" if i % 7 else "\r\n" for i in range(1500)]
    original = "".join(map("".join, zip(lines, endings, strict=True)))
    edited = ["first", *lines[1:750], "added", *lines[750:-1], "last"]

    result = restore_line_endings(original.encode(), "\n".join(edited) + "\n")

    expected = original.splitlines(True)
    got = result.splitlines(True)
    assert got[1:750] == expected[1:750]
    assert got[751:-1] == expected[750:-1]
