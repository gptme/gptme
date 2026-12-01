"""A patch written with CRLF line endings must parse like the same patch in LF.

The markers are matched with LF endings (`"<<<<<<< ORIGINAL\\n"`), so a patch
whose every line ends with CRLF never matched one and was rejected with
"invalid patch, no `<<<<<<< ORIGINAL`" — while the marker sat in the error
message, followed by a CR. The same patch in LF applied fine, so the reader had
no way to act on the error.
"""

import pytest

from gptme.tools.patch import apply

FILE = 'def hello():\n    print("Hello world")\n'

LF_PATCH = (
    "<<<<<<< ORIGINAL\n"
    '    print("Hello world")\n'
    "=======\n"
    '    print("hi")\n'
    ">>>>>>> UPDATED\n"
)


def as_crlf(text: str) -> str:
    return text.replace("\n", "\r\n")


def test_the_lf_patch_still_applies():
    assert apply(LF_PATCH, FILE) == 'def hello():\n    print("hi")\n'


def test_the_same_patch_in_crlf_applies_too():
    assert apply(as_crlf(LF_PATCH), FILE) == 'def hello():\n    print("hi")\n'


def test_a_crlf_patch_with_several_hunks_applies():
    second = "if __name__ == '__main__':\n    hello()\n"
    content = 'def hello():\n    print("Hello world")\n\n' + second
    two_hunks = LF_PATCH + (
        "<<<<<<< ORIGINAL\n"
        "if __name__ == '__main__':\n"
        "    hello()\n"
        "=======\n"
        "if __name__ == '__main__':\n"
        "    hello()  # entry\n"
        ">>>>>>> UPDATED\n"
    )

    assert apply(as_crlf(two_hunks), content) == (
        'def hello():\n    print("hi")\n\n'
        "if __name__ == '__main__':\n"
        "    hello()  # entry\n"
    )


def test_a_broken_crlf_patch_reports_the_real_problem():
    # Missing the ======= divider. The old message claimed the ORIGINAL marker
    # was absent, which was never true.
    broken = as_crlf("<<<<<<< ORIGINAL\nbody\n>>>>>>> UPDATED\n")

    with pytest.raises(ValueError, match="====") as raised:
        apply(broken, FILE)

    assert "no `<<<<<<< ORIGINAL`" not in str(raised.value)
    assert "=======" in str(raised.value)


def test_an_original_chunk_that_is_not_in_the_file_still_fails():
    patch = as_crlf(
        "<<<<<<< ORIGINAL\n"
        '    print("nothing like this")\n'
        "=======\n"
        '    print("hi")\n'
        ">>>>>>> UPDATED\n"
    )

    with pytest.raises(ValueError, match="original chunk not found"):
        apply(patch, FILE)


def test_a_crlf_patch_keeps_a_lone_carriage_return_as_content():
    # A "\r" that is not part of a line ending is content: read_text_lf hands
    # it over unchanged, so the chunk has to keep matching it. Collapsing it
    # into a line break made this patch replace the newline-separated copy
    # further down the file instead of the leading one it names.
    content = "alpha\rbeta\nalpha\nbeta\n"
    patch = as_crlf("<<<<<<< ORIGINAL\nalpha\rbeta\n=======\ngamma\n>>>>>>> UPDATED\n")

    assert apply(patch, content) == "gamma\nalpha\nbeta\n"


def test_a_patch_whose_lines_end_in_a_lone_carriage_return_is_rejected():
    # Only "\r\n" is read as a line ending. A patch that uses a bare "\r" for
    # its line endings cannot be told apart from one that means the CR
    # literally, so it keeps failing instead of being guessed at.
    patch = LF_PATCH.replace("\n", "\r")

    with pytest.raises(ValueError, match="no `<<<<<<< ORIGINAL`"):
        apply(patch, FILE)
