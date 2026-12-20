"""A patch_many payload written with CRLF line endings must apply like LF.

A model on Windows emits the whole patch block with CRLF. The confirmation
payload parser splits on "\\n" and compares the raw lines with the LF marker
constants, so a CRLF payload was rejected as malformed for the kwargs and
``=== PATH: ... ===`` forms, and the simple form failed to parse its markers.
Only ``\\r\\n`` is collapsed: a lone ``\\r`` is content and stays untouched.
"""

import json

import pytest

from gptme.tools.patch import DIVIDER, ORIGINAL, UPDATED
from gptme.tools.patch_many import execute_patch_many


def as_crlf(text: str) -> str:
    return text.replace("\n", "\r\n")


def _patch(original: str, updated: str) -> str:
    return f"{ORIGINAL}{original}{DIVIDER}{updated}{UPDATED}"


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
