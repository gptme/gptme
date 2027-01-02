"""A patch_many payload written with CRLF line endings must apply like LF.

A model on Windows emits the whole patch block with CRLF. The confirmation
payload parser splits on "\\n" and compares the raw lines with the LF marker
constants, so a CRLF payload was rejected as malformed for the kwargs and
``=== PATH: ... ===`` forms, and the simple form failed to parse its markers.
Only ``\\r\\n`` is collapsed: a lone ``\\r`` is content and stays untouched.
"""

import json
from pathlib import Path

import pytest

from gptme.tools.patch import DIVIDER, ORIGINAL, UPDATED
from gptme.tools.patch_many import (
    _parse_confirmation_payload,
    _parse_patches_from_content,
    _serialize_confirmation_payload,
    execute_patch_many,
)


def as_crlf(text: str) -> str:
    return text.replace("\n", "\r\n")


def _patch(original: str, updated: str) -> str:
    return f"{ORIGINAL}{original}{DIVIDER}{updated}{UPDATED}"


PATCH = _patch("old", "new")


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_a_crlf_kwargs_payload_applies(tmp_path, newline):
    target = tmp_path / "target.txt"
    target.write_bytes(newline.join([b"a", b"old", b"z", b""]))

    kwargs = {
        "patches": json.dumps(
            [{"path": str(target), "patch": as_crlf(_patch("old", "new")) + "\r\n"}]
        )
    }
    messages = list(execute_patch_many(None, None, kwargs))

    assert "atomically" in messages[0].content.lower(), messages
    assert target.read_bytes() == newline.join([b"a", b"new", b"z", b""])


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_a_crlf_section_payload_applies(tmp_path, newline):
    target = tmp_path / "target.txt"
    target.write_bytes(newline.join([b"first", b"second", b"z", b""]))
    two_hunks = _patch("first", "FIRST") + "\n\n" + _patch("second", "SECOND")
    code = f"=== PATH: {target} ===\n" + as_crlf(two_hunks) + "\r\n"

    messages = list(execute_patch_many(code, None, None))

    assert "atomically" in messages[0].content.lower(), messages
    assert target.read_bytes() == newline.join([b"FIRST", b"SECOND", b"z", b""])


def test_a_whole_crlf_section_payload_applies(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"a\nold\nz\n")
    code = as_crlf(f"=== PATH: {target} ===\n{_patch('old', 'new')}\n")

    messages = list(execute_patch_many(code, None, None))

    assert "atomically" in messages[0].content.lower(), messages
    assert target.read_bytes() == b"a\nnew\nz\n"


def test_a_crlf_simple_payload_applies(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"a\nold\nz\n")
    code = as_crlf(_patch("old", "new") + "\n")

    messages = list(execute_patch_many(code, [str(target)], None))

    assert "atomically" in messages[0].content.lower(), messages
    assert target.read_bytes() == b"a\nnew\nz\n"


def test_a_crlf_payload_keeps_a_lone_cr_as_content(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"alpha\rbeta\ngamma\n")
    code = as_crlf(_patch("alpha\rbeta\ngamma", "done") + "\n")

    messages = list(execute_patch_many(code, [str(target)], None))

    assert "atomically" in messages[0].content.lower(), messages
    assert target.read_bytes() == b"done\n"


def _execute_form(target, patch, form):
    if form == "kwargs":
        kwargs = {"patches": json.dumps([{"path": str(target), "patch": patch}])}
        return list(execute_patch_many(None, None, kwargs))
    if form == "sections":
        return list(execute_patch_many(f"=== PATH: {target} ===\n{patch}", None, None))
    return list(execute_patch_many(patch, [str(target)], None))


@pytest.mark.parametrize("form", ["kwargs", "sections", "simple"])
def test_an_lf_framed_patch_keeps_a_trailing_content_cr(tmp_path, form):
    # LF markers with ORIGINAL "old\r" give the bytes "old\r\n=======".
    # Collapsing CRLF blindly turns that content CR into a line ending and
    # would patch "old" instead, leaving the CR in place.
    target = tmp_path / "target.txt"
    target.write_bytes(b"old\rTAIL\n")
    patch = "<<<<<<< ORIGINAL\nold\r\n=======\nnew\n>>>>>>> UPDATED\n"

    messages = _execute_form(target, patch, form)

    assert "atomically" in messages[0].content.lower(), messages
    assert target.read_bytes() == b"newTAIL\n"


def test_a_mixed_lf_and_crlf_batch_preserves_each_section(tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_bytes(b"old\rTAIL\n")
    second.write_bytes(b"old\n")
    lf_patch = "<<<<<<< ORIGINAL\nold\r\n=======\nnew\n>>>>>>> UPDATED"
    kwargs = {
        "patches": json.dumps(
            [
                {"path": str(first), "patch": lf_patch},
                {"path": str(second), "patch": as_crlf(_patch("old", "new"))},
            ]
        )
    }

    messages = list(execute_patch_many(None, None, kwargs))

    assert "atomically" in messages[0].content.lower(), messages
    assert first.read_bytes() == b"newTAIL\n"
    assert second.read_bytes() == b"new\n"


def test_a_mixed_lf_and_crlf_simple_payload_preserves_each_block(tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_bytes(b"old\rTAIL\n")
    second.write_bytes(b"old\n")
    lf_block = "<<<<<<< ORIGINAL\nold\r\n=======\nnew\n>>>>>>> UPDATED"
    code = lf_block + "\n\n" + as_crlf(_patch("old", "new")) + "\n"

    messages = list(execute_patch_many(code, [str(first), str(second)], None))

    assert "atomically" in messages[0].content.lower(), messages
    assert first.read_bytes() == b"newTAIL\n"
    assert second.read_bytes() == b"new\n"


def test_a_crlf_opener_line_inside_an_lf_updated_body_stays_literal(tmp_path):
    # LF-framed hunks keep a trailing CR as content, so a line spelling
    # "<<<<<<< ORIGINAL\r" inside UPDATED is not the start of a new block.
    target = tmp_path / "fixture.txt"
    target.write_bytes(b"old\n")
    patch = (
        "<<<<<<< ORIGINAL\nold\n=======\n"
        "first\n<<<<<<< ORIGINAL\r\nsecond\n>>>>>>> UPDATED\n"
    )

    messages = list(execute_patch_many(patch, [str(target)], None))

    assert "atomically" in messages[0].content.lower(), messages
    assert target.read_bytes() == b"first\n<<<<<<< ORIGINAL\nsecond\n"


def test_an_lf_framed_original_keeps_crlf_conflict_marker_lines():
    # In an LF-framed hunk, trailing CRs are content. Lines that look like
    # "=======\r" and ">>>>>>> UPDATED\r" inside ORIGINAL must not end the block.
    patch = (
        "<<<<<<< ORIGINAL\n"
        "old\n"
        "=======\r\n"
        ">>>>>>> UPDATED\r\n"
        "=======\n"
        "new\n"
        ">>>>>>> UPDATED\n"
    )

    parsed = _parse_patches_from_content(patch, [Path("target.txt")])

    assert parsed == [(Path("target.txt"), patch.strip())]


@pytest.mark.parametrize("patch_text", [PATCH, as_crlf(PATCH)])
def test_a_crlf_filename_survives_confirmation_parsing(patch_text):
    # POSIX filenames may contain CRLF. Serialized confirmation headers keep
    # the path as-is, so normalizing patch text must not rewrite the path.
    target = Path("first\r\nsecond.txt")
    payload = _serialize_confirmation_payload([(target, patch_text)])

    parsed = _parse_confirmation_payload(payload, resolve_symlinks=False)

    assert parsed[0][0].name == "first\r\nsecond.txt"
    assert parsed[0][1] == PATCH


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_text_between_and_after_blocks_is_ignored(newline):
    block = f"{ORIGINAL}old{DIVIDER}new{UPDATED}"
    content = f"{block}\nnow the second file:\n{block}\ndone".replace("\n", newline)

    patches = _parse_patches_from_content(content, [Path("a"), Path("b")])

    assert [patch for _, patch in patches] == [block, block]
