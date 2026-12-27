"""A patch written with CRLF line endings must parse like the same patch in LF.

The markers are matched with LF endings (`"<<<<<<< ORIGINAL\\n"`), so a patch
whose every line ends with CRLF never matched one and was rejected with
"invalid patch, no `<<<<<<< ORIGINAL`" — while the marker sat in the error
message, followed by a CR. The same patch in LF applied fine, so the reader had
no way to act on the error.
"""

import pytest

from gptme.tools.patch import apply, execute_patch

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


def test_a_patch_with_lf_markers_and_crlf_content_applies():
    # A model that writes the markers itself but pastes content copied from a
    # Windows file leaves one CR before each marker. read_text_lf() removes
    # CRLF from the file, so the chunk can only match once that CR is gone —
    # otherwise this is the same "the text looks identical" dead end.
    mixed = (
        "<<<<<<< ORIGINAL\n"
        '    print("Hello world")\r\n'
        "=======\n"
        '    print("hi")\r\n'
        ">>>>>>> UPDATED\n"
    )

    assert apply(mixed, FILE) == 'def hello():\n    print("hi")\n'


def test_a_chunk_that_really_ends_in_a_carriage_return_still_matches_it():
    # The CR before the divider is content when the file actually has it
    # there, so the literal reading has to win before the CR is dropped.
    content = "alpha\r\nbeta\n"
    patch = "<<<<<<< ORIGINAL\nalpha\r\n=======\ngamma\n>>>>>>> UPDATED\n"

    assert apply(patch, content) == "gamma\nbeta\n"


def test_a_chunk_that_is_only_a_carriage_return_does_not_splice_at_the_start():
    # Dropping the divider's CR from a chunk that is nothing but that CR would
    # leave an empty string, which matches everywhere and would insert the
    # update at offset 0 instead of reporting that nothing matched.
    patch = "<<<<<<< ORIGINAL\n\r\n=======\ngamma\n>>>>>>> UPDATED\n"

    with pytest.raises(ValueError, match="original chunk not found"):
        apply(patch, "alpha\nbeta\n")


def test_a_two_line_replacement_keeps_a_crlf_file_crlf(tmp_path):
    # The CR on ORIGINAL is the divider's, not content, so only the retry sees
    # this patch. Stripping that one CR is enough to find the line, but it left
    # the CRLF inside a two-line UPDATED intact; writing the result to a CRLF
    # file then turned each of those \n into \r\n again, and the first new line
    # landed on disk as \r\r\n.
    target = tmp_path / "target.txt"
    target.write_bytes(b"a\r\nold\r\nz\r\n")
    patch = "<<<<<<< ORIGINAL\nold\r\n=======\nnew1\r\nnew2\r\n>>>>>>> UPDATED\n"

    next(execute_patch(patch, [str(target)], None))

    assert target.read_bytes() == b"a\r\nnew1\r\nnew2\r\nz\r\n"


def test_a_multi_line_original_written_in_crlf_matches_an_lf_file(tmp_path):
    # Dropping the divider's CR left "a\r\nold" behind: one CRLF still in the
    # chunk, and the file has none at all (read_text_lf removes them), so this
    # reported "original chunk not found" for text the reader could see.
    target = tmp_path / "target.txt"
    target.write_bytes(b"a\nold\nz\n")
    patch = "<<<<<<< ORIGINAL\na\r\nold\r\n=======\na\r\nnew\r\n>>>>>>> UPDATED\n"

    next(execute_patch(patch, [str(target)], None))

    assert target.read_bytes() == b"a\nnew\nz\n"


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_a_mixed_ending_original_normalizes_updated_crlf(tmp_path, newline):
    # ORIGINAL that mixes LF and CRLF (markers typed on LF, content pasted from
    # a Windows file) used to skip the normalization: UPDATED kept its inner
    # CRLFs, landing on a CRLF file as "new1\r\r\nnew2" and on an LF file with
    # a stray CR.
    target = tmp_path / "target.txt"
    target.write_bytes(newline.join([b"a", b"old", b"z", b""]))
    patch = "<<<<<<< ORIGINAL\na\nold\r\n=======\na\nnew1\r\nnew2\r\n>>>>>>> UPDATED\n"

    next(execute_patch(patch, [str(target)], None))

    assert target.read_bytes() == newline.join([b"a", b"new1", b"new2", b"z", b""])


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_an_original_with_inner_crlf_but_an_lf_before_the_divider(tmp_path, newline):
    # Pasting a multi-line Windows selection without its final line break and
    # then typing an LF divider leaves CRLF inside ORIGINAL, but the chunk does
    # not end in CR. The retry used to check only the chunk's last character,
    # so the patch failed with "original chunk not found in file" even though
    # the text looked identical.
    target = tmp_path / "target.txt"
    target.write_bytes(newline.join([b"a", b"old", b"z", b""]))
    patch = "<<<<<<< ORIGINAL\na\r\nold\n=======\na\r\nnew\n>>>>>>> UPDATED\n"

    next(execute_patch(patch, [str(target)], None))

    assert target.read_bytes() == newline.join([b"a", b"new", b"z", b""])


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_an_inner_crlf_original_with_a_trailing_crlf_updated(tmp_path, newline):
    # Same paste on the UPDATED side: a CRLF right before the LF closing
    # marker leaves a trailing CR on updated. With an ORIGINAL that has inner
    # CRLF but no trailing CR, that CR must be dropped along with the CRLFs.
    target = tmp_path / "target.txt"
    target.write_bytes(newline.join([b"a", b"old", b"z", b""]))
    patch = (
        "<<<<<<< ORIGINAL\na\r\nold\n=======\na\r\nnew1\r\nnew2\r\n>>>>>>> UPDATED\n"
    )

    next(execute_patch(patch, [str(target)], None))

    assert target.read_bytes() == newline.join([b"a", b"new1", b"new2", b"z", b""])


def test_the_inner_crlf_retry_keeps_a_lone_cr_as_content():
    # Only CRLF is a line ending in the retry; a bare CR inside ORIGINAL is
    # content and must still match the file's lone CR.
    content = "alpha\rbeta\ngamma\n"
    patch = "<<<<<<< ORIGINAL\nalpha\rbeta\r\ngamma\n=======\ndone\n>>>>>>> UPDATED\n"

    assert apply(patch, content) == "done\n"


def test_a_crlf_original_with_a_whitespace_line_matches_relaxed():
    # The exact retry normalizes ORIGINAL, but the relaxed whitespace fallback
    # used to compare self.original raw, so every CRLF line mismatched. An LF
    # ORIGINAL of a\n\nb matches the whitespace-only line; the same text
    # pasted with CRLF before an LF divider must match it too.
    content = "a\n    \nb"
    lf_patch = "<<<<<<< ORIGINAL\na\n\nb\n=======\nnew\n>>>>>>> UPDATED\n"
    crlf_patch = "<<<<<<< ORIGINAL\na\r\n\r\nb\r\n=======\nnew\n>>>>>>> UPDATED\n"

    assert apply(lf_patch, content) == "new"
    assert apply(crlf_patch, content) == "new"


def test_a_cr_only_original_does_not_match_a_blank_line_relaxed():
    # The retry guard keeps an ORIGINAL of just "\r" from becoming an empty
    # string, but relaxed matching still treated it as a whitespace-only line:
    # it matched a blank line and spliced raw CRLF UPDATED text into the file.
    content = "a\n\nb\n"
    patch = "<<<<<<< ORIGINAL\n\r\n=======\nnew1\r\nnew2\r\n>>>>>>> UPDATED\n"

    with pytest.raises(ValueError, match="original chunk not found"):
        apply(patch, content)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_the_retry_normalizes_a_lone_cr_in_updated(tmp_path, newline):
    # ORIGINAL ending in a content CR takes the retry path, where UPDATED must
    # be normalized the same way as the ordinary path so a lone CR becomes LF.
    target = tmp_path / "target.txt"
    target.write_bytes(newline.join([b"old", b"z", b""]))
    patch = "<<<<<<< ORIGINAL\nold\r\n=======\nnew1\rnew2\n>>>>>>> UPDATED\n"

    next(execute_patch(patch, [str(target)], None))

    assert target.read_bytes() == newline.join([b"new1", b"new2", b"z", b""])
