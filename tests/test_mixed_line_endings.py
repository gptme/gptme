"""An edit in a file that mixes CRLF and LF leaves the other lines alone."""

import json
import random
import subprocess
import time
from pathlib import Path

import pytest

from gptme.tools.patch import Patch, execute_patch
from gptme.tools.patch_many import execute_patch_many


def _patch(original: str, updated: str) -> str:
    return f"<<<<<<< ORIGINAL\n{original}\n=======\n{updated}\n>>>>>>> UPDATED\n"


def _execute(tool: str, target: Path, code: str) -> None:
    if tool == "patch":
        messages = list(execute_patch(code, [str(target)], None))
    elif tool == "patch_many":
        payload = f"=== PATH: {target} ===\n{code}"
        messages = list(execute_patch_many(payload, [], None))
    else:
        payload = json.dumps([{"path": str(target), "patch": code}])
        messages = list(execute_patch_many(None, None, {"patches": payload}))
    assert any(
        "successfully" in msg.content.lower() or "atomically" in msg.content.lower()
        for msg in messages
    ), messages


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
@pytest.mark.parametrize("separate_calls", [False, True])
def test_repeated_line_keeps_its_own_ending(
    tmp_path: Path, tool: str, separate_calls: bool
):
    target = tmp_path / "target.txt"
    target.write_bytes(b"start\nx\nx\r\nend\n")
    first = _patch("start\nx", "START")
    last = _patch("end", "END")
    for code in [first, last] if separate_calls else [first + last]:
        _execute(tool, target, code)
    assert target.read_bytes() == b"START\nx\r\nEND\n"


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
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
    _execute(tool, target, _patch("b", "B1\nB2"))
    assert target.read_bytes() == after


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
@pytest.mark.parametrize("replacement", ["1,w", '1,"p\nq\nr"'])
def test_multiline_csv_keeps_record_terminator(
    tmp_path: Path, tool: str, replacement: str
):
    target = tmp_path / "target.csv"
    target.write_bytes(b'h\r\n1,"x\ny"\r\n2,z\r\n')
    _execute(tool, target, _patch('1,"x\ny"', replacement))
    assert target.read_bytes() == ("h\r\n" + replacement + "\r\n2,z\r\n").encode()


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
@pytest.mark.parametrize(
    "before",
    [b"head\nold\rX\r\nend\n", b"head\r\nold\rX\r\nend\r\n", b"head\nold\rX\nend\n"],
)
@pytest.mark.parametrize("replacement", ["new\r\nline", "old\r\nline"])
def test_literal_cr_replacement_does_not_double_its_crlf(
    tmp_path: Path, tool: str, before: bytes, replacement: str
):
    target = tmp_path / "target.txt"
    target.write_bytes(before)
    _execute(tool, target, _patch("old\r", replacement))
    assert target.read_bytes() == before.replace(b"old\r", replacement.encode())


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
def test_changed_literal_cr_lines_keep_content_cr(tmp_path: Path, tool: str):
    target = tmp_path / "target.txt"
    target.write_bytes(b"first\r\r\noriginal lines\r\nlast\r\n")
    _execute(tool, target, _patch("first\r\noriginal lines", "FIRST\r\nMODIFIED lines"))
    assert target.read_bytes() == b"FIRST\r\r\nMODIFIED lines\r\nlast\r\n"


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
def test_relaxed_match_uses_its_actual_span(tmp_path: Path, tool: str):
    target = tmp_path / "target.txt"
    target.write_bytes(b"start\r\n \nx\r\nx\nend\r\n")
    _execute(tool, target, _patch("start\n\nx", "START"))
    assert target.read_bytes() == b"START\r\nx\nend\r\n"


def test_patch_many_repeated_path_uses_each_hunks_span(tmp_path: Path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"start\nx\nx\r\nend\n")
    payload = json.dumps(
        [
            {"path": str(target), "patch": _patch("start\nx", "START")},
            {"path": str(target), "patch": _patch("end", "END")},
        ]
    )
    messages = list(execute_patch_many(None, None, {"patches": payload}))
    assert any("atomically" in msg.content.lower() for msg in messages), messages
    assert target.read_bytes() == b"START\nx\r\nEND\n"


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
def test_diff_file_still_applies_to_crlf_source(tmp_path: Path, tool: str):
    target = tmp_path / "edit.patch"
    target.write_bytes(b"--- a/source.txt\n+++ b/source.txt\n@@ -1 +1 @@\n-a\r\n+b\r\n")
    (tmp_path / "source.txt").write_bytes(b"a\r\n")
    _execute(tool, target, _patch("+b", "+B"))
    subprocess.run(["git", "apply", str(target)], cwd=tmp_path, check=True)
    assert (tmp_path / "source.txt").read_bytes() == b"B\r\n"


@pytest.mark.parametrize(
    ("original", "start", "end", "replacement", "expected"),
    [
        ("a\r\nb\n", 0, 4, "", ""),
        ("a\r\nb\n", 0, 0, "new\n", "new\r\na\r\nb\n"),
        ("a\nb\r\nc", 4, 5, "c\nd\n", "a\nb\r\nc\r\nd\r\n"),
        ("a\r\nb\nc\r\n", 2, 4, "", "a\r\nc\r\n"),
        ("a\r\nb\r\n", 2, 2, "x\n", "a\r\nx\r\nb\r\n"),
        ("a\nb\n", 2, 2, "x\n", "a\nx\nb\n"),
        ("a\r\nb\nc\r\n", 0, 6, "A\nB\nC\n", "A\r\nB\nC\r\n"),
        ("a\r\nb\nc\r\n", 0, 6, "a\nb\nnew\nc\n", "a\r\nb\nnew\r\nc\r\n"),
        ("a\nb\r\r\nc\n", 0, 7, "A\nnew\nb\r\nC\n", "A\nnew\nb\r\r\nC\n"),
        ("a\r\nb\nc\r\n", 2, 3, "B\r\nC", "a\r\nB\r\nC\nc\r\n"),
        ("head\nold\nX\r\nend\n", 5, 10, "new\r\nX", "head\nnew\r\nX\r\nend\n"),
        # Shared context retains whole lines, never separating a literal CR
        # from its ending, nor shifting a kept line onto another's ending.
        ("y\r\nx\r\r\n", 0, 5, "N\nx\r\nx\n", "N\r\nx\r\r\nx\r\n"),
        ("x\r\nz\r\r\n\n", 0, 6, "M\nx\n", "M\r\nx\r\n"),
    ],
)
def test_splice_line_endings(
    original: str, start: int, end: int, replacement: str, expected: str
):
    from gptme.util.file_write import splice_line_endings

    assert splice_line_endings(original, start, end, replacement) == expected


@pytest.mark.parametrize("replacement", ["new\ntext\n", "new\n", "x\nnew\n}\n"])
def test_random_edits_keep_every_byte_outside_the_matched_span(replacement: str):
    from gptme.util.file_write import splice_line_endings

    rng = random.Random(4)
    for _ in range(300):
        # Repeated content is deliberate: the matched offsets, not a second
        # diff's best guess, identify exactly which copy of a line was edited.
        lines = [rng.choice(["x", "}", "", "é"]) for _ in range(30)]
        raw = [line + rng.choice(["\n", "\r\n"]) for line in lines]
        normalized = [line + "\n" for line in lines]
        first = rng.randrange(30)
        last = rng.randrange(first + 1, 31)
        start = sum(map(len, normalized[:first]))
        end = sum(map(len, normalized[:last]))
        try:
            result = splice_line_endings("".join(raw), start, end, replacement)
        except ValueError:
            # Only refused when the ending to reuse really is in doubt: the
            # replaced lines, or the line new ones go before, differ in it.
            assert len({line[-2:] == "\r\n" for line in raw[first : last + 1]}) == 2
            continue
        assert result.startswith("".join(raw[:first]))
        assert result.endswith("".join(raw[last:]))
        assert result.replace("\r\n", "\n") == (
            "".join(normalized[:first]) + replacement + "".join(normalized[last:])
        )


def test_edits_far_apart_in_a_repetitive_file():
    lines = ["first\r\n", *["x\r\n" if i % 7 else "x\n" for i in range(5000)], "last\n"]
    original = "".join(lines)
    result = Patch("first", "FIRST").apply(original, preserve_line_endings=True)
    result = Patch("last", "LAST").apply(result, preserve_line_endings=True)
    assert result == "FIRST\r\n" + "".join(lines[1:-1]) + "LAST\n"


def _execute_refused(tool: str, target: Path, code: str) -> str:
    if tool == "patch":
        messages = list(execute_patch(code, [str(target)], None))
    elif tool == "patch_many":
        payload = f"=== PATH: {target} ===\n{code}"
        messages = list(execute_patch_many(payload, [], None))
    else:
        payload = json.dumps([{"path": str(target), "patch": code}])
        messages = list(execute_patch_many(None, None, {"patches": payload}))
    text = "\n".join(msg.content for msg in messages)
    assert "cannot tell which line ending" in text, messages
    return text


@pytest.mark.parametrize("tool", ["patch", "patch_many", "patch_many_json"])
@pytest.mark.parametrize(
    ("before", "original", "updated", "after"),
    [
        # gptme/gptme#8371: an inserted line shifts a line with a literal CR.
        (b"a\nb\r\r\nc\n", "a\nb\r\nc", "A\nnew\nb\r\nC", b"A\nnew\nb\r\r\nC\n"),
        (
            b"a\r\nb\r\r\nc\r\n",
            "a\nb\r\nc",
            "A\nnew\nb\r\nC",
            b"A\r\nnew\r\nb\r\r\nC\r\n",
        ),
        # A deleted line before it.
        (b"a\nx\nb\r\r\nc\n", "a\nx\nb\r\nc", "A\nb\r\nC", b"A\nb\r\r\nC\n"),
        (b"a\r\nx\nb\r\r\nc\n", "a\nx\nb\r\nc", "A\nb\r\nC", None),
        # Changed CR-bearing content, one literal CR before and after.
        (
            b"a\r\nb\r\r\nc\r\n",
            "a\nb\r\nc",
            "A\nnew\nB\r\nC",
            b"A\r\nnew\r\nB\r\r\nC\r\n",
        ),
        (
            b"a\r\nb\r\r\nc\r\n",
            "a\nb\r\nc",
            "a\nnew\nB\r\nc",
            b"a\r\nnew\r\nB\r\r\nc\r\n",
        ),
        # Unchanged mixed-ending lines keep theirs when others move around them.
        (
            b"a\r\nb\nc\r\nd\n",
            "a\nb\nc\nd",
            "A\nb\nnew\nc\nD",
            b"A\r\nb\nnew\r\nc\r\nD\n",
        ),
        # Ambiguous: which new line took over the LF, or the literal CR?
        (b"a\nb\r\r\nc\n", "a\nb\r\nc", "A\nnew\nB\r\nC", None),
        (b"a\r\r\nb\r\r\nc\r\n", "a\r\nb\r\nc", "A\r\nx\r\nB\r\nC", None),
        # Ambiguous: which copy of the repeated line was deleted?
        (b"a\nx\nx\r\nb\n", "a\nx\nx\nb", "A\nx\nB", None),
        (b"a\nx\nx\nb\n", "a\nx\nx\nb", "A\nx\nB", b"A\nx\nB\n"),
        # Shared prefix/suffix lines must not hide a duplicate's ambiguity.
        (b"x\nx\r\nb\n", "x\nx\nb", "x\nb", None),
        (b"a\nx\nx\r\nb\n", "a\nx\nx\nb", "A\nx\nb", None),
        (b"x\r\ny\n", "x\n", "x\nx\n", None),
        (b"a\nx\r\ny\n", "a\nx\ny", "A\nx\nx\ny", None),
        # Mixed-ending count changes remain conservatively refused even when
        # the replacement spells CRLF explicitly (not an ending-conversion API).
        (b"a\nb\r\n", "a\nb\n", "A\r\nB\r\nC\r\n", None),
        # Equal first/last endings do not rule out a different middle copy.
        (b"x\nx\r\nx\n", "x\nx\nx\n", "x\n", None),
        (b"a\nx\nx\r\nx\nb\n", "a\nx\nx\nx\nb", "A\nx\nB", None),
        # Keeping every duplicate in order preserves even their mixed endings.
        (b"x\nx\r\nx\nb\n", "x\nx\nx\nb", "x\nx\nx\nB", b"x\nx\r\nx\nB\n"),
        # A moved line is a deletion plus an insertion: the inserted copy must
        # not inherit the next line's ending and silently change the original's.
        (b"a\r\nb\r\nc\r\nd\n", "a\nb\nc\nd", "b\nc\na\nd", None),
        (b"a\r\nb\n", "a\nb\n", "b\na\n", None),
        # The unterminated last line of the match moves too.
        (b"a\r\nb\n", "a\nb", "b\na", None),
        (b"a\nb\r\nc\r\n", "a\nb\nc", "c\na\nb", None),
        # ...also when the moved tail carries a literal CR.
        (b"a\r\nb\r\r\n", "a\nb\r", "b\r\na", None),
        (b"a\r\r\nb\nc\n", "a\r\nb\nc", "b\nc\na\r", None),
        # A tail that ends inside a longer line is a fragment, not a moved line.
        (b"a\r\nbeta\n", "a\nb", "A\na", b"A\r\naeta\n"),
        # ...and is safe when the moved line has the ending it lands in front of.
        (b"a\r\nb\r\nc\r\n", "a\nb\nc", "b\nc\na", b"b\r\nc\r\na\r\n"),
        # The same repeated-line edits are safe when both readings agree.
        (b"x\nx\nb\n", "x\nx\nb", "x\nb", b"x\nb\n"),
        (b"x\ny\n", "x\n", "x\nx\n", b"x\nx\ny\n"),
    ],
)
def test_lines_keep_their_own_ending_when_the_replacement_shifts_them(
    tmp_path: Path,
    tool: str,
    before: bytes,
    original: str,
    updated: str,
    after: bytes | None,
):
    target = tmp_path / "target.txt"
    target.write_bytes(before)
    code = _patch(original, updated)
    if after is None:
        _execute_refused(tool, target, code)
        assert target.read_bytes() == before
    else:
        _execute(tool, target, code)
        assert target.read_bytes() == after


def test_long_repeated_context_is_not_quadratic():
    from gptme.util.file_write import splice_line_endings

    # 6000 identical lines followed by one changed line took 4 s when every
    # context line went through the matcher (ErikBjare/bob review of #8376).
    lines = ["x\r\n"] * 6000
    content = "".join(lines) + "last\r\n"
    normalized = content.replace("\r\n", "\n")
    start = time.monotonic()
    result = splice_line_endings(content, 0, len(normalized), "x\n" * 6000 + "LAST\n")
    assert time.monotonic() - start < 1.0
    assert result == "".join(lines) + "LAST\r\n"


def test_inserting_into_a_long_run_of_identical_lines_is_not_quadratic():
    from gptme.util.file_write import splice_line_endings

    content = "x\r\n" * 60000
    start = time.monotonic()
    result = splice_line_endings(content, 0, 2 * 60000, "x\n" * 60001)
    assert time.monotonic() - start < 2.0
    assert result == "x\r\n" * 60001


def test_literal_cr_context_does_not_make_repeats_quadratic():
    from gptme.util.file_write import splice_line_endings

    content = "x\r\n" * 6000 + "last\r\r\n"
    start = time.monotonic()
    result = splice_line_endings(
        content, 0, len(content.replace("\r\n", "\n")), "x\n" * 6001 + "last\r\n"
    )
    assert time.monotonic() - start < 1.0
    assert result == "x\r\n" * 6001 + "last\r\r\n"
