"""A following hunk must not be silently dropped after ``>>>>>>> UPDATED``.

Hunks are split on the LF ``<<<<<<< ORIGINAL\\n`` marker, so a later hunk
whose markers use CRLF was never split out: the first hunk applied, everything
after its closing marker was discarded, and the patch reported success. Such a
hunk is parsed and applied now instead of silently losing the edit.
"""

import pytest

from gptme.tools.patch import apply, execute_patch

FILE = 'def hello():\n    print("Hello world")\n\nx = 1\n'

LF_HUNK = (
    "<<<<<<< ORIGINAL\n"
    '    print("Hello world")\n'
    "=======\n"
    '    print("hi")\n'
    ">>>>>>> UPDATED\n"
)

LATER_LF_HUNK = "<<<<<<< ORIGINAL\nx = 1\n=======\nx = 2\n>>>>>>> UPDATED\n"

CRLF_HUNK = LATER_LF_HUNK.replace("\n", "\r\n")

UNPARSED_ERROR = "a hunk after `>>>>>>> UPDATED` could not be parsed"


def test_an_lf_hunk_followed_by_a_crlf_hunk_applies_both():
    # Without the trailing-hunk handling this reported success with only the
    # first hunk applied: x = 2 was dropped and the file never mentioned it.
    assert apply(LF_HUNK + CRLF_HUNK, FILE) == (
        'def hello():\n    print("hi")\n\nx = 2\n'
    )


def test_text_between_an_lf_hunk_and_a_crlf_hunk_is_ignored():
    # Text between two LF hunks is ignored as trailing text; text before a
    # CRLF opener must not become a bogus prefix block that fails parsing.
    assert apply(LF_HUNK + "then:\n" + CRLF_HUNK, FILE) == (
        'def hello():\n    print("hi")\n\nx = 2\n'
    )


def test_an_empty_updated_hunk_followed_by_a_crlf_hunk_applies_both():
    # Same drop through the special case for an empty UPDATED block.
    empty_updated = (
        '<<<<<<< ORIGINAL\n    print("Hello world")\n=======\n>>>>>>> UPDATED\n'
    )
    content = 'def hello():\n    print("Hello world")\n\nx = 1\n'

    assert apply(empty_updated + CRLF_HUNK, content) == ("def hello():\n\n\nx = 2\n")


def test_a_crlf_hunk_between_lf_hunks_is_applied_in_order():
    content = 'def hello():\n    print("Hello world")\n\nx = 1\ny = 1\n'
    middle = "<<<<<<< ORIGINAL\r\nx = 1\r\n=======\r\nx = 2\r\n>>>>>>> UPDATED\r\n"
    last = "<<<<<<< ORIGINAL\ny = 1\n=======\ny = 2\n>>>>>>> UPDATED\n"

    assert apply(LF_HUNK + middle + last, content) == (
        'def hello():\n    print("hi")\n\nx = 2\ny = 2\n'
    )


@pytest.mark.parametrize(
    "opener",
    [
        "<<<<<<< ORIGINAL ",
        "<<<<<<< original",
        "<<<<<<<  ORIGINAL",
        "<<<<<<<ORIGINAL",
    ],
    ids=["trailing-space", "lowercase", "double-space", "no-space"],
)
def test_a_following_hunk_with_a_near_miss_lf_marker_is_rejected(opener):
    # Any opening marker that is not exactly ``<<<<<<< ORIGINAL\n`` is not a
    # hunk marker; it must not be dropped in silence. The leftover divider and
    # closing markers in the remainder are what catch openers spelled
    # differently (case or spacing), not only the exact ORIGINAL substring.
    near_miss = LATER_LF_HUNK.replace("<<<<<<< ORIGINAL", opener)

    with pytest.raises(ValueError, match=UNPARSED_ERROR):
        apply(LF_HUNK + near_miss, FILE)


def test_a_crlf_following_hunk_with_a_near_miss_opener_is_rejected():
    near_miss = CRLF_HUNK.replace("<<<<<<< ORIGINAL", "<<<<<<<  ORIGINAL")

    with pytest.raises(ValueError, match=UNPARSED_ERROR):
        apply(LF_HUNK + near_miss, FILE)


@pytest.mark.parametrize(
    "opener",
    [
        "<<<<<<< ORIGINAL ",
        "<<<<<<< original",
        "<<<<<<<  ORIGINAL",
        "<<<<<<<ORIGINAL",
    ],
    ids=["trailing-space", "lowercase", "double-space", "no-space"],
)
def test_a_near_miss_hunk_before_a_valid_crlf_hunk_is_rejected(opener):
    # The valid CRLF opener is found after the near-miss hunk, so the parser
    # used to skip everything before it: the near-miss hunk was dropped in
    # silence while the patch reported success.
    near_miss = LATER_LF_HUNK.replace("<<<<<<< ORIGINAL", opener)

    with pytest.raises(ValueError, match=UNPARSED_ERROR):
        apply(LF_HUNK + near_miss + CRLF_HUNK, FILE)


def test_a_rejected_trailing_hunk_writes_nothing(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b'def hello():\n    print("Hello world")\n\nx = 1\n')
    near_miss = LATER_LF_HUNK.replace("<<<<<<< ORIGINAL\n", "<<<<<<< ORIGINAL \n")

    messages = list(execute_patch(LF_HUNK + near_miss, [str(target)], None))

    assert any(UNPARSED_ERROR in m.content for m in messages)
    assert target.read_bytes() == b'def hello():\n    print("Hello world")\n\nx = 1\n'


def test_lf_hunks_still_apply_when_separated_by_a_blank_line():
    assert apply(LF_HUNK + "\n" + LATER_LF_HUNK, FILE) == (
        'def hello():\n    print("hi")\n\nx = 2\n'
    )


def test_lf_hunks_still_apply_with_trailing_whitespace():
    assert apply(LF_HUNK + LATER_LF_HUNK + "\n\n", FILE) == (
        'def hello():\n    print("hi")\n\nx = 2\n'
    )


def test_a_crlf_opener_before_an_lf_divider_keeps_a_content_cr():
    # The trailing hunk opens with CRLF but its divider is LF, so the last CR
    # of "x\r\n=======\n" is content in ORIGINAL. Normalizing the whole
    # remainder to LF first used to turn ORIGINAL "x\r" into "x" and leave the
    # CR behind instead of deleting it.
    content = "a\nx\ry\n"
    first = "<<<<<<< ORIGINAL\na\n=======\nb\n>>>>>>> UPDATED\n"
    second = "<<<<<<< ORIGINAL\r\nx\r\n=======\nz\n>>>>>>> UPDATED\n"

    assert apply(first + second, content) == "b\nzy\n"
