from pathlib import Path

import pytest

from gptme._codeblock_fences import strip_hallucinated_tool_results
from gptme.codeblock import (
    Codeblock,
    UnterminatedHeredoc,
    _extract_codeblocks,
    find_unterminated_heredocs,
)

EXAMPLES_DIR = Path(__file__).parent / "data"


def test_extract_codeblocks_basic():
    markdown = """
Some text

```python
def hello():
    print("Hello, World!")
```

More text
"""
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("python", 'def hello():\n    print("Hello, World!")')
    ]


def test_extract_codeblocks_multiple():
    markdown = """
```java
public class Main {
    public static void main(String[] args) {
        System.out.println("Hello, Java!");
    }
}
```

Some text

```python
def greet(name):
    return f"Hello, {name}!"
```
"""
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock(
            "java",
            'public class Main {\n    public static void main(String[] args) {\n        System.out.println("Hello, Java!");\n    }\n}',
        ),
        Codeblock("python", 'def greet(name):\n    return f"Hello, {name}!"'),
    ]


def test_extract_codeblocks_nested():
    markdown = """
```python
def print_readme():
    print('''Usage:

```javascript
callme()
```

''')
```

"""
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock(
            "python",
            "def print_readme():\n    print('''Usage:\n\n```javascript\ncallme()\n```\n\n''')",
        )
    ]


def test_extract_codeblocks_unfinished_nested():
    markdown = """
```python
def print_readme():
    print('''Usage:
```javascript

"""
    assert Codeblock.iter_from_markdown(markdown) == []


def test_extract_codeblocks_empty():
    assert Codeblock.iter_from_markdown("") == []


def test_extract_codeblocks_text_only():
    assert (
        Codeblock.iter_from_markdown("Just some regular text\nwithout any code blocks.")
        == []
    )


def test_extract_codeblocks_no_language():
    markdown = """
```
def hello():
    print("Hello, World!")
```
"""
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("", 'def hello():\n    print("Hello, World!")')
    ]


def test_extract_codeblocks_markdown_with_nested_no_langtag():
    """
    Test that markdown blocks containing nested codeblocks without language tags
    are parsed correctly. This addresses the issue where ``` followed by content
    was mistaken for a closing tag instead of an opening tag.
    """
    markdown = """
```markdown
# README

Installation:

```
npm install
```

Usage:

```
node app.js
```

Done!
```
"""
    # Should parse as single markdown block, not get cut off at first ```
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1
    assert blocks[0].lang == "markdown"

    # Should contain all the nested content
    content = blocks[0].content
    assert "npm install" in content
    assert "node app.js" in content
    assert "Done!" in content


def test_extract_codeblocks_consecutive():
    """Test that consecutive codeblocks are both extracted."""
    markdown = """```python
print("first")
```
```bash
echo "second"
```"""
    codeblocks = list(_extract_codeblocks(markdown))
    assert len(codeblocks) == 2
    assert codeblocks[0].lang == "python"
    assert codeblocks[0].content == 'print("first")'
    assert codeblocks[0].start == 0
    assert codeblocks[1].lang == "bash"
    assert codeblocks[1].content == 'echo "second"'
    assert codeblocks[1].start == 3


def test_extract_codeblocks_tooluse_then_output_block():
    """Tooluse + prose + output fence must not swallow into one command.

    Regression for gptme/gptme#3697: at depth 1 the nested-fence lookahead
    treated the shell closer as a nested opener because a later bare fence
    had non-blank content after it. The shell tool then received the prose
    and inner fences as part of the command.
    """
    markdown = """```shell
echo hello
```
The exact output is:

```
hello
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 2, f"expected 2 blocks, got {len(blocks)}: {blocks!r}"
    assert blocks[0] == Codeblock("shell", "echo hello")
    assert blocks[1] == Codeblock("", "hello")


def test_extract_codeblocks_ipython_then_output_block():
    """Same swallow hazard for the ipython tool (also executed)."""
    markdown = """```ipython
1 + 1
```
The exact output is:

```
2
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 2, f"expected 2 blocks, got {len(blocks)}: {blocks!r}"
    assert blocks[0] == Codeblock("ipython", "1 + 1")
    assert blocks[1] == Codeblock("", "2")


def test_extract_codeblocks_shell_heredoc_with_embedded_fence():
    """Shell block containing a heredoc whose body has literal fence lines must
    not be truncated at the embedded fence.

    Regression for gptme/gptme#3703: the EXEC_LANGS bare-fence-is-always-a-closer
    fix broke any shell command that writes a markdown file via heredoc, because the
    parser terminated the shell block at the first ``` inside the heredoc body.
    """
    markdown = """```shell
cat << 'EOF' > file.md
```
some markdown
```
EOF
echo done
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1, f"expected 1 block, got {len(blocks)}: {blocks!r}"
    assert blocks[0] == Codeblock(
        "shell", "cat << 'EOF' > file.md\n```\nsome markdown\n```\nEOF\necho done"
    )


def test_extract_codeblocks_shell_heredoc_unquoted_terminator():
    """Same heredoc case with an unquoted terminator (<<EOF vs <<'EOF')."""
    markdown = """```shell
cat <<EOF > readme.md
```
content
```
EOF
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1, f"expected 1 block, got {len(blocks)}: {blocks!r}"
    expected_content = "cat <<EOF > readme.md\n```\ncontent\n```\nEOF"
    assert blocks[0] == Codeblock("shell", expected_content)


def test_extract_codeblocks_shell_heredoc_punctuated_terminator():
    """Heredoc terminator words aren't restricted to \\w (bash allows any
    unquoted word without whitespace, e.g. hyphens). Regression for the
    Greptile P1 on gptme/gptme#3703: ``\\w+`` failed to match ``END-TAG``,
    so the embedded fence closed the block early.
    """
    markdown = """```shell
cat << 'END-TAG' > file.md
```
some markdown
```
END-TAG
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1, f"expected 1 block, got {len(blocks)}: {blocks!r}"
    assert blocks[0] == Codeblock(
        "shell", "cat << 'END-TAG' > file.md\n```\nsome markdown\n```\nEND-TAG"
    )


def test_extract_codeblocks_shell_comment_with_lt_lt_not_a_heredoc():
    """A ``<<`` inside a ``#`` comment must not be treated as a heredoc
    operator. Regression for the Greptile P1 on gptme/gptme#3703: the
    heredoc scanner didn't know about comments, so inert ``<<`` text in a
    comment falsely opened heredoc state, re-enabling the depth-1
    look-ahead and absorbing the following prose/output blocks into the
    command.
    """
    markdown = """```shell
# see the << operator docs
echo hi
```
prose after

```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", "# see the << operator docs\necho hi"),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_shell_escaped_quote_not_a_heredoc():
    """A backslash-escaped quote inside a double-quoted string must not
    desync the quote tracker. Regression for the Greptile P1 on
    gptme/gptme#3703: the scanner treated ``\\"`` as closing the string,
    so a later unquoted-looking ``<<`` inside the (still-open) string
    falsely opened heredoc state and absorbed the following prose/output
    blocks into the command.
    """
    markdown = """```shell
echo "value \\" << not-a-heredoc"
```
prose after

```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", 'echo "value \\" << not-a-heredoc"'),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_shell_herestring_is_not_a_heredoc():
    """A ``<<<`` here-string takes one inline value and never opens a
    multi-line body. Regression for the Greptile P1 on gptme/gptme#3703:
    the terminator regex matched the third ``<`` as a bogus terminator
    (e.g. ``"<"``), so heredoc state never closed and the real closing
    fence was absorbed as a nested opener.
    """
    markdown = """```shell
cat <<< "hello"
```
prose after

```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", 'cat <<< "hello"'),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_shell_heredoc_backslash_escaped_terminator():
    """``<<\\EOF`` (backslash-escaped, unquoted) uses the plain word ``EOF``
    as its terminator, same as ``<<EOF`` and ``<<'EOF'``. Regression for the
    Greptile P1 on gptme/gptme#3703: the terminator regex captured the
    backslash as part of the word (``"\\\\EOF"``), which never matched the
    real closing line ``EOF``, so heredoc state persisted forever and
    swallowed the rest of the message into the command.
    """
    markdown = """```shell
cat <<\\EOF > file.md
```
some markdown
```
EOF
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1, f"expected 1 block, got {len(blocks)}: {blocks!r}"
    assert blocks[0] == Codeblock(
        "shell", "cat <<\\EOF > file.md\n```\nsome markdown\n```\nEOF"
    )


def test_extract_codeblocks_ipython_arithmetic_shift_is_not_a_heredoc():
    """An unquoted ``<<`` that's actually an arithmetic left-shift (e.g.
    ipython ``x << 2``) must not permanently wedge heredoc state open.

    Regression for the bob-ai-review P2 on gptme/gptme#3703: a phantom
    terminator (``"2"``) that never appears alone on a later line used to
    stay "open" for the rest of the message, so the real closing fence was
    absorbed as a nested opener and the following prose/output blocks were
    swallowed into the ipython command.
    """
    markdown = """```ipython
x = 1 << 2
```
prose after

```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("ipython", "x = 1 << 2"),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_ipython_nonnumeric_shift_is_not_a_heredoc():
    """An ipython ``<<`` with a nonnumeric operand (e.g. ``x << marker``) must
    not activate heredoc state even when ``marker`` appears alone on a later line.

    IPython/Python has no heredoc syntax — ``<<`` is always bitwise left-shift.
    Regression for gptme/gptme#3703 (Greptile P1 "Nonnumeric shifts mimic heredocs"):
    before the _SHELL_LANGS fix, the heredoc scanner ran on ipython blocks and
    returned ``"marker"`` as a candidate terminator; when ``marker`` appeared
    standalone in the prose, heredoc state opened and the actual closing fence
    was treated as a nested opener, swallowing the output block.
    """
    markdown = """```ipython
x << marker
result = x
```
prose after

marker
```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("ipython", "x << marker\nresult = x"),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_ipython_triple_double_quote_contains_fence():
    """A bare fence inside an IPython triple-double-quoted string is literal content.

    Regression for gptme/gptme#3704: before this fix the closing ``` of the
    triple-quoted string was treated as the block closer, so the ipython command
    was truncated and the trailing print + closing fence were lost.
    """
    markdown = '''```ipython
text = """
```
some markdown
```
"""
print(text)
```
'''
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock(
            "ipython",
            'text = """\n```\nsome markdown\n```\n"""\nprint(text)',
        )
    ]


def test_extract_codeblocks_ipython_triple_single_quote_contains_fence():
    """A bare fence inside an IPython triple-single-quoted string is literal content."""
    markdown = """```ipython
text = '''
```
markdown here
```
'''
result = text
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock(
            "ipython",
            "text = '''\n```\nmarkdown here\n```\n'''\nresult = text",
        )
    ]


def test_extract_codeblocks_ipython_triple_quote_single_line_does_not_keep_open():
    """A triple-quoted string that opens and closes on the same line leaves state clean.

    After ``x = \"\"\"hello\"\"\"`` the parser must NOT treat subsequent bare fences
    as inside a triple-quoted string — the string closed on the same line.
    """
    markdown = '''```ipython
x = """hello"""
```
output
```
'''
    blocks = Codeblock.iter_from_markdown(markdown)
    # The ipython block closes at the first bare ```, then "output" is prose and
    # the trailing ``` opens a block with no closing fence → only the ipython
    # block is emitted.
    assert blocks == [
        Codeblock("ipython", 'x = """hello"""'),
    ]


def test_scan_ipython_ordinary_string_hides_triple_quotes():
    """Ordinary quoted strings must not be mistaken for triple-quote openers."""
    from gptme.codeblock import _scan_ipython_triple_quote

    assert _scan_ipython_triple_quote('value = \'"""\'', False, False) == (
        False,
        False,
        False,
        False,
    )
    assert _scan_ipython_triple_quote('prefix = "#"; text = """', False, False) == (
        True,
        False,
        False,
        False,
    )
    assert _scan_ipython_triple_quote('x = """hello"""', False, False) == (
        False,
        False,
        False,
        False,
    )
    assert _scan_ipython_triple_quote("value = \"'''\"", False, False) == (
        False,
        False,
        False,
        False,
    )


def test_scan_ipython_backslash_continued_ordinary_string_hides_triple():
    """A backslash-continued ordinary string must not open triple-quote state.

    Regression for gptme/gptme#3773 (Greptile P1): after ``s = 'abc \\`` the
    next line's ``\"\"\"`` is still ordinary-string content.
    """
    from gptme.codeblock import _scan_ipython_triple_quote

    # Trailing unescaped backslash keeps ordinary-single state.
    assert _scan_ipython_triple_quote("s = 'abc \\", False, False) == (
        False,
        False,
        True,
        False,
    )
    # Carried ordinary-single makes ``"""`` literal; no closer → reset after line.
    assert _scan_ipython_triple_quote('"""', False, False, True, False) == (
        False,
        False,
        False,
        False,
    )
    # Same, but the continuation line closes the ordinary string.
    assert _scan_ipython_triple_quote('"""\'', False, False, True, False) == (
        False,
        False,
        False,
        False,
    )
    # Unterminated ordinary string WITHOUT continuation must not persist.
    assert _scan_ipython_triple_quote("s = 'hello", False, False) == (
        False,
        False,
        False,
        False,
    )
    # Even number of trailing backslashes is a literal backslash, not continuation.
    assert _scan_ipython_triple_quote("s = 'abc \\\\", False, False) == (
        False,
        False,
        False,
        False,
    )


def test_scan_ipython_escaped_quote_in_ordinary_string_does_not_desync():
    """A backslash-escaped quote inside an ordinary string must not close it.

    Consensus-gate finding on gptme/gptme#3773 claimed ``\"`` would close
    ordinary-double state prematurely. The scanner already skips the escaped
    character; this pins that so a later ``\"\"\"`` still opens triple-double.
    """
    from gptme.codeblock import _scan_ipython_triple_quote

    # ``"a\""`` is a complete ordinary string containing ``a"``. Then ``"""``
    # opens triple-double.
    assert _scan_ipython_triple_quote(r'x = "a\""; y = """', False, False) == (
        True,
        False,
        False,
        False,
    )
    assert _scan_ipython_triple_quote(r"x = 'a\''; y = '''", False, False) == (
        False,
        True,
        False,
        False,
    )
    # Escaped quote with more content before the real closer.
    assert _scan_ipython_triple_quote(r'x = "hello \" world"', False, False) == (
        False,
        False,
        False,
        False,
    )


def test_extract_codeblocks_ipython_ordinary_string_does_not_open_triple():
    """Ordinary quoted strings must not be mistaken for triple-quote openers.

    Regression for gptme/gptme#3773 (Greptile P1): ``value = '\"\"\"'`` used
    to open triple-double state, so the real block closer was retained as
    source and later Markdown was swallowed.
    """
    markdown = '''```ipython
value = '"""'
print(value)
```

```output
"""
```
'''
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("ipython", 'value = \'"""\'\nprint(value)'),
        Codeblock("output", '"""'),
    ]


def test_extract_codeblocks_ipython_hash_in_string_does_not_hide_triple_opener():
    """A ``#`` inside an ordinary string must not stop the triple-quote scan.

    Regression for gptme/gptme#3773 (Greptile P1): ``prefix = "#"; text = \"\"\"``
    used to treat ``#`` as a comment, never see the real opener, then close
    the IPython block at the first fence inside that string.
    """
    markdown = '''```ipython
prefix = "#"; text = """
```
inside
```
"""
print(text)
```
'''
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock(
            "ipython",
            'prefix = "#"; text = """\n```\ninside\n```\n"""\nprint(text)',
        ),
    ]


def test_extract_codeblocks_ipython_continued_ordinary_string_hides_triple():
    """A backslash-continued ordinary string must not open triple-quote state.

    Regression for gptme/gptme#3773 (Greptile P1): after ``s = 'abc \\`` the
    next line's ``\"\"\"`` is still ordinary-string content. Treating it as a
    triple-double opener used to retain the real closer as source (the IPython
    block was never emitted) and swallow later Markdown.
    """
    markdown = (
        '```ipython\ns = \'abc \\\n"""\'\nprint(s)\n```\n\n```output\nlater\n```\n'
    )
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("ipython", 's = \'abc \\\n"""\'\nprint(s)'),
        Codeblock("output", "later"),
    ]


def test_extract_codeblocks_ipython_escaped_quote_in_ordinary_string():
    """An escaped quote inside an ordinary string must not desync fence matching.

    If ``\"`` closed ordinary-double state, the trailing ``"`` of ``"a\\""``
    would open a new string and a later triple-quoted fence would be treated
    as a real closer (or the block would never be emitted).
    """
    markdown = '''```ipython
x = "a\\""
y = """
```
inside
```
"""
print(y)
```
'''
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock(
            "ipython",
            'x = "a\\""\ny = """\n```\ninside\n```\n"""\nprint(y)',
        ),
    ]


def test_extract_codeblocks_ipython_tagged_fence_inside_triple_quote_is_literal():
    """A language-tagged fence inside a triple-quoted string is literal content.

    Regression for gptme/gptme#3773 (Greptile P1): `` ```python `` inside
    ``\"\"\"...\"\"\"`` incremented nesting_depth, but the matching bare
    closer was treated as literal, so the IPython block was never emitted.
    """
    markdown = '''```ipython
text = """
```python
print("hi")
```
"""
print(text)
```
'''
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock(
            "ipython",
            'text = """\n```python\nprint("hi")\n```\n"""\nprint(text)',
        ),
    ]


def test_extract_codeblocks_ipython_fence_outside_triple_quote_still_closes():
    """A bare fence that is NOT inside a triple-quoted string still closes the block."""
    markdown = """```ipython
x = 1 + 1
```
prose after
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    # The ipython block closes correctly at the bare ```.  "prose after" is
    # prose; the trailing ``` opens a block with no closing fence so it is not
    # emitted.
    assert blocks == [
        Codeblock("ipython", "x = 1 + 1"),
    ]


def test_extract_codeblocks_shift_operand_alone_is_not_a_heredoc():
    """A standalone shift operand in later prose must not swallow the fence."""
    markdown = """```shell
((x << 2))
echo "result"
```
prose after

2
```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", '((x << 2))\necho "result"'),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_arithmetic_expansion_shift_is_not_a_heredoc():
    """A ``<<`` inside ``$((...))`` arithmetic expansion is a bit-shift, not a
    heredoc, even when its operand appears alone on a later line.

    Regression for gptme/gptme#3703: ``$((1 << 3))`` used to mint ``"3))"`` as
    a phantom terminator, and a standalone ``3`` in following content confirmed
    it, swallowing the closing fence.
    """
    markdown = """```shell
result=$((1 << 3))
echo "done"
```
prose

3
```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", 'result=$((1 << 3))\necho "done"'),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_parameter_expansion_pattern_is_not_a_heredoc():
    """A ``<<`` inside ``${...}`` parameter expansion is a pattern character,
    not a heredoc operator, even when its text later appears alone on a line.

    ``${v/<<X/}`` used to mint ``"X/}"`` as a phantom terminator; a prose line
    matching it confirmed the bogus heredoc and swallowed the closing fence, so
    the following prose was absorbed into the shell block.
    """
    markdown = """```shell
echo ${v/<<X/}
```
prose

X/}

more prose
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [Codeblock("shell", "echo ${v/<<X/}")]


def test_extract_codeblocks_legacy_arithmetic_shift_is_not_a_heredoc():
    """A ``<<`` inside legacy ``$[...]`` arithmetic is a bit-shift, not a
    heredoc, even when its operand appears alone on a later line.

    ``$[1<<2]`` used to mint ``"2]"`` as a phantom terminator, and a standalone
    ``2]`` in following content confirmed it, swallowing the closing fence.
    """
    markdown = """```shell
echo $[1<<2]
```
prose

2]
```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", "echo $[1<<2]"),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_quoted_brace_in_expansion_keeps_block():
    """A quoted ``}`` inside ``${...}`` must not close the expansion early.

    ``echo ${v:-"}"}`` is valid shell; the skip must honour the quote so the
    real closer is found.  Otherwise the trailing ``"`` desyncs the outer quote
    tracker and the whole block is dropped.
    """
    markdown = """```shell
echo ${v:-"}"}
```
prose
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [Codeblock("shell", 'echo ${v:-"}"}')]


def test_extract_codeblocks_multiline_expansion_default_keeps_fence():
    """A multiline quoted default in ``${...}`` keeps an inner fence literal."""
    markdown = """```shell
value=${v:-'first
```
last'}
```
prose
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [Codeblock("shell", "value=${v:-'first\n```\nlast'}")]


def test_extract_codeblocks_heredoc_inside_expansion_command_substitution():
    """A real heredoc inside ``$(...)`` nested in ``${...}`` is still detected.

    ``result=${v:-$(cat <<'EOF' ...)}`` opens a genuine heredoc; the body
    (including a bare fence) must be preserved, not cut at the fence.
    """
    markdown = """```shell
result=${v:-$(cat <<'EOF'
```
EOF
)}
```
prose
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", "result=${v:-$(cat <<'EOF'\n```\nEOF\n)}"),
    ]


@pytest.mark.parametrize(
    "body",
    [
        "Fix layout handling",
        'Support 27" monitors in the layout',
        "Don't crash on empty input",
        'Escape \\" in output',
    ],
)
def test_extract_codeblocks_heredoc_in_double_quoted_command_substitution(body: str):
    """A heredoc inside ``"$(...)"`` is real even when its body contains ``"``.

    ``git commit -m "$(cat <<'EOF' ... EOF)"`` is valid bash. The quote scan
    ran before ``<<`` and did not treat ``$(`` as a substitution, so one ``"``
    in the body closed the outer string. The heredoc was never opened, the
    closing fence was swallowed, and the next block disappeared.
    ``find_unterminated_heredocs`` stayed empty too, because nothing had
    registered the operator. Regression for gptme/gptme#6021.
    """
    fence = "```"
    cmd = f"git commit -m \"$(cat <<'EOF'\n{body}\nEOF\n)\""
    markdown = (
        f"Committing:\n{fence}shell\n{cmd}\n{fence}\n\n"
        f"Then:\n{fence}shell\ngit log -1\n{fence}\n"
    )
    blocks = Codeblock.iter_from_markdown(markdown)
    assert [block.content for block in blocks] == [cmd, "git log -1"]
    assert find_unterminated_heredocs(markdown) == []


def test_extract_codeblocks_fence_and_quote_inside_quoted_command_substitution():
    """A bare fence and a ``"`` inside the heredoc body stay in the block."""
    shell = 'git commit -m "$(cat <<\'EOF\'\n```\nSupport 27" monitors\nEOF\n)"'
    markdown = f"```shell\n{shell}\n```\nprose\n"
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", shell)]
    assert find_unterminated_heredocs(markdown) == []


def test_extract_codeblocks_quoted_command_substitution_nested_and_parens():
    """Nested ``"$(...)"`` and a subshell inside it still close at the fence."""
    shells = [
        """echo "$(echo "$(cat <<'EOF'
Support 27" monitors in the layout
EOF
)")\"""",
        """echo "$( ( cat <<'EOF'
Support 27" monitors in the layout
EOF
) )\"""",
        """echo "${v:-$(cat <<'EOF'
Support 27" monitors in the layout
EOF
)}\"""",
    ]
    for shell in shells:
        markdown = f"```shell\n{shell}\n```\n\n```python\nprint(1)\n```\n"
        assert Codeblock.iter_from_markdown(markdown) == [
            Codeblock("shell", shell),
            Codeblock("python", "print(1)"),
        ]


def test_extract_codeblocks_unterminated_heredoc_in_quoted_command_substitution():
    """An open heredoc inside ``"$(...)"`` is reported, not dropped silently."""
    fence = "```"
    markdown = (
        f"{fence}shell\n"
        "git commit -m \"$(cat <<'EOF'\n"
        'Support 27" monitors\n'
        f"{fence}\n\n"
        f"{fence}shell\ngit log -1\n{fence}\n"
    )
    assert Codeblock.iter_from_markdown(markdown) == []
    assert find_unterminated_heredocs(markdown) == [
        UnterminatedHeredoc(lang="shell", line=1, delimiter="EOF")
    ]


def test_extract_codeblocks_arithmetic_and_quoted_shift_inside_double_quotes():
    """``<<`` in ``"$((...))"`` or after a finished ``"$(...)"`` is not a heredoc."""
    shells = [
        'echo "$((1 << 2))"',
        'echo "$(echo $((1 << 2)))"',
        'echo "$(echo hi) << not"',
        'echo "$(echo "a << b")"',
    ]
    for shell in shells:
        markdown = (
            f"```shell\n{shell}\n```\n\nnot\n\n2\n\nb\n\n```python\nprint(1)\n```\n"
        )
        assert Codeblock.iter_from_markdown(markdown) == [
            Codeblock("shell", shell),
            Codeblock("python", "print(1)"),
        ]


def test_extract_codeblocks_hash_glued_to_quoted_command_substitution():
    """``#`` glued to ``"$(...)"`` stays in the word, so a later heredoc is real.

    The closing ``)`` of the substitution cleared ``in_word`` while the scanner
    was still inside that double-quoted word. The matching ``"`` does not set
    ``in_word``, so ``#`` ended the line and ``<<`` was never registered. A bare
    fence in the heredoc then closed the block early. In bash,
    ``echo "$(date)"#tag <<'EOF'`` is one word plus a heredoc. Regression from
    the review on gptme/gptme#6045.
    """
    shell = "echo \"$(date)\"#tag <<'EOF'\n```\ninside\nEOF"
    markdown = f"```shell\n{shell}\n```\nprose\n"
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", shell)]
    assert find_unterminated_heredocs(markdown) == []


def test_extract_codeblocks_comment_after_quoted_command_substitution():
    """A ``#`` after whitespace is still a comment, so its ``<<`` stays inert."""
    markdown = """```shell
echo "$(date)" # note <<'EOF'
```
prose

```python
print(1)
```
"""
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("shell", "echo \"$(date)\" # note <<'EOF'"),
        Codeblock("python", "print(1)"),
    ]


def test_extract_codeblocks_hash_glued_to_nested_command_substitution():
    """``#`` glued to a nested ``$(...)`` stays in the word; a grouping ``)`` does not.

    ``echo "$(echo $(date)#tag <<'EOF' ...)"`` is one word plus a heredoc, same
    as bash (``$(date)#tag`` prints the tag). ``(echo hi)#note`` starts a
    comment, so ``<<`` on that line is inert and the next fence closes the block.
    """
    shell = "echo \"$(echo $(date)#tag <<'EOF'\n```\ninside\nEOF\n)\""
    markdown = f"```shell\n{shell}\n```\nprose\n"
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", shell)]
    assert find_unterminated_heredocs(markdown) == []

    commented = """```shell
echo "$( (echo hi)#note <<'EOF'
```
prose

```python
print(1)
```
"""
    assert Codeblock.iter_from_markdown(commented) == [
        Codeblock("shell", "echo \"$( (echo hi)#note <<'EOF'"),
        Codeblock("python", "print(1)"),
    ]


def test_extract_codeblocks_multiline_expansion_shift_is_not_a_heredoc():
    """``<<`` inside a ``${...}`` that spans lines is literal, not a heredoc.

    Bash prints ``<<MARK`` for ``value=${v:-<<MARK`` / ``}``. Reading it as a
    heredoc opener let a later bare ``MARK`` line confirm it, so the closing
    fence and the prose after it were swallowed (gptme/gptme#5435 review).
    """
    markdown = """```shell
value=${v:-<<MARK
}
echo "$value"
```

Some prose here.

MARK

```python
print(1)
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", 'value=${v:-<<MARK\n}\necho "$value"'),
        Codeblock("python", "print(1)"),
    ]


@pytest.mark.parametrize(
    "default",
    [
        '<<MARK "a\nb"',
        "<<MARK $(printf x)\n",
        "<<MARK `printf x`\n",
        '\n<<MARK "a\nb"',
        '"hello `printf x`"',
    ],
)
def test_extract_codeblocks_expansion_bailout_keeps_literal_prefix(default: str):
    """Falling back at a quote/substitution must not rescan literal ``<<``."""
    shell = f'value=${{v:-{default}}}\necho "$value"'
    markdown = f"```shell\n{shell}\n```\nprose\n\nMARK\n\n```python\nprint(1)\n```\n"
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("shell", shell),
        Codeblock("python", "print(1)"),
    ]


@pytest.mark.parametrize("default", ["{", "${other:-{", r"\${literal"])
def test_extract_codeblocks_literal_brace_in_expansion_then_heredoc(default: str):
    """Only nested ``${`` opens another parameter expansion, not literal ``{``."""
    close = "}}" if default.startswith("${") else "}"
    shell = f"value=${{v:-{default}\n{close}\ncat <<'EOF'\n```\nafter fence\nEOF"
    markdown = f"```shell\n{shell}\n```\nprose\n"
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", shell)]


def test_extract_codeblocks_pending_heredoc_waits_for_expansion():
    """A pending heredoc body starts after the multiline expansion closes."""
    shell = ": <<FIRST ${v:-a\nb}\nfirst body\nFIRST\ncat <<'SECOND'\n```\nafter fence\nSECOND"
    markdown = f"```shell\n{shell}\n```\nprose\n"
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", shell)]


def test_extract_codeblocks_multiline_expansion_then_real_heredoc():
    """After a multiline ``${...}`` closes, a real heredoc still opens."""
    markdown = """```shell
value=${v:-a
b}; cat <<EOF
```
EOF
```
prose
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", "value=${v:-a\nb}; cat <<EOF\n```\nEOF"),
    ]


def test_extract_codeblocks_concatenated_adjacent_fences():
    """Recover when a closing fence and the next opening fence are concatenated."""
    markdown = """```shell
pwd && ls -la
``````shell
find /tmp/x -maxdepth 2 -type f | sort
```"""
    codeblocks = Codeblock.iter_from_markdown(markdown)
    assert len(codeblocks) == 2
    assert codeblocks[0] == Codeblock("shell", "pwd && ls -la")
    assert codeblocks[1] == Codeblock("shell", "find /tmp/x -maxdepth 2 -type f | sort")


def test_extract_codeblocks_streaming_interrupted():
    """
    Test case based on real interruption during streaming.

    Reproduces issue where bare ``` after descriptive text was incorrectly
    treated as closing delimiter instead of opening a nested code block.
    """
    content = (EXAMPLES_DIR / "example-interrupted.txt").read_text(encoding="utf-8")

    # Extract just the markdown part (after "create a journal entry")
    # This should parse as a single append block with nested code blocks inside
    start_marker = "```append journal/2025-10-01.md"
    start_idx = content.find(start_marker)
    assert start_idx != -1, "Could not find append block in example"

    markdown = content[start_idx:]

    # Should extract one append block
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1, f"Expected 1 block, got {len(blocks)}"
    assert blocks[0].lang == "append journal/2025-10-01.md"

    # The content should include all the nested parts
    content_text = blocks[0].content
    assert "**Output Format:**" in content_text
    assert "Journal Entry" in content_text


def test_extract_codeblocks_nested_without_lang():
    """
    Test that nested code blocks without language tags are handled correctly.

    This reproduces the streaming interruption issue where ``` after descriptive
    text should open a nested block, not close the outer block.
    """
    # Build the test case programmatically to avoid triggering the bug
    fence = "```"

    # This is what should be parsed correctly:
    # An append block containing text followed by a nested code block example
    markdown = f"""{fence}append journal/entry.md
# Journal Entry

**Output Format:**
{fence}
key: value
{fence}

Done!
{fence}"""

    blocks = list(_extract_codeblocks(markdown))

    # Should extract one append block
    assert len(blocks) == 1, f"Expected 1 block, got {len(blocks)}"
    assert blocks[0].lang == "append journal/entry.md"

    # The content should include ALL parts including the nested block and "Done!"
    content = blocks[0].content
    assert "**Output Format:**" in content
    assert "key: value" in content
    assert "Done!" in content, (
        "Content was cut off prematurely - nested block was treated as closing delimiter"
    )


def test_extract_codeblocks_incomplete_streaming():
    """
    Test parsing incomplete content as would happen during streaming.

    When content ends with ``` after descriptive text, but more content
    is expected, the parser should not extract an incomplete block.
    """
    fence = "```"

    # Simulate streaming: content stops mid-block after a bare ```
    incomplete_markdown = f"""{fence}append journal/entry.md
# Journal Entry

**Output Format:**
{fence}"""

    # During streaming, this appears incomplete - we shouldn't extract it yet
    # With streaming=True, requires blank line after ``` to confirm closure
    blocks = list(_extract_codeblocks(incomplete_markdown, streaming=True))

    # Should not extract incomplete blocks during streaming
    assert len(blocks) == 0, "Should not extract incomplete block during streaming"

    # But without streaming flag (completed message), should extract
    blocks_complete = list(_extract_codeblocks(incomplete_markdown, streaming=False))
    assert len(blocks_complete) == 1, "Should extract when message is complete"


def test_streaming_parameter_comprehensive():
    """
    Comprehensive test for streaming parameter behavior.

    Exec langs (shell, bash, python, …) have no triple-backtick syntax of
    their own, so a bare ``` at depth 1 is *always* a closer — no blank-line
    confirmation is required even in streaming mode.

    Non-exec langs (markdown, text, …) still require a blank line to confirm
    closure in streaming mode because a bare ``` could be the opening of an
    inner nested block that isn't finished yet.

    Tests:
    - Exec lang, streaming=True, WITH blank line → extract
    - Exec lang, streaming=True, WITHOUT blank line → extract (no confirmation needed)
    - Exec lang, streaming=False → always extract
    - Non-exec lang, streaming=True, WITH blank line → extract
    - Non-exec lang, streaming=True, WITHOUT blank line → do NOT extract
    """
    fence = "```"

    # ── Exec lang (shell) ──────────────────────────────────────────────────

    markdown_exec_with_blank = f"""{fence}shell
echo "hello"
{fence}

"""
    markdown_exec_no_blank = f"""{fence}shell
echo "hello"
{fence}"""

    # Case 1: Exec lang, streaming=True, WITH blank line → extract
    blocks = list(_extract_codeblocks(markdown_exec_with_blank, streaming=True))
    assert len(blocks) == 1, "Exec: should extract with blank line in streaming mode"
    assert blocks[0].lang == "shell"
    assert blocks[0].content == 'echo "hello"'

    # Case 2: Exec lang, streaming=True, WITHOUT blank line → extract
    # Shell has no nested ``` syntax; a bare fence at depth 1 is always a closer.
    blocks = list(_extract_codeblocks(markdown_exec_no_blank, streaming=True))
    assert len(blocks) == 1, (
        "Exec: should extract without blank line in streaming mode "
        "(bare fence is unambiguously a closer for exec langs)"
    )
    assert blocks[0].lang == "shell"
    assert blocks[0].content == 'echo "hello"'

    # Case 3: Exec lang, streaming=False → always extract
    blocks = list(_extract_codeblocks(markdown_exec_no_blank, streaming=False))
    assert len(blocks) == 1, "Exec: should extract in non-streaming mode"
    assert blocks[0].lang == "shell"
    assert blocks[0].content == 'echo "hello"'

    # ── Non-exec lang (text) ───────────────────────────────────────────────

    markdown_text_with_blank = f"""{fence}text
hello
{fence}

"""
    markdown_text_no_blank = f"""{fence}text
hello
{fence}"""

    # Case 4: Non-exec lang, streaming=True, WITH blank line → extract
    blocks = list(_extract_codeblocks(markdown_text_with_blank, streaming=True))
    assert len(blocks) == 1, (
        "Non-exec: should extract with blank line in streaming mode"
    )
    assert blocks[0].content == "hello"

    # Case 5: Non-exec lang, streaming=True, WITHOUT blank line → do NOT extract
    # A bare ``` could still be a nested opener whose body hasn't arrived yet.
    blocks = list(_extract_codeblocks(markdown_text_no_blank, streaming=True))
    assert len(blocks) == 0, (
        "Non-exec: should NOT extract without blank line in streaming mode"
    )


def test_streaming_nested_blocks():
    """
    Test streaming behavior with nested code blocks.

    Ensures that nested blocks don't cause premature extraction during streaming.
    """
    fence = "```"

    # Case 1: Nested block without blank line during streaming
    # Should NOT extract because the outer block isn't confirmed complete
    nested_markdown = f"""{fence}save example.md
# Example

Usage:
{fence}
npm install
{fence}

Done!
{fence}"""

    # During streaming: should NOT extract without blank line
    blocks = list(_extract_codeblocks(nested_markdown, streaming=True))
    assert len(blocks) == 0, (
        "Should NOT extract nested block during streaming without blank line"
    )

    # After completion: should extract
    blocks = list(_extract_codeblocks(nested_markdown, streaming=False))
    assert len(blocks) == 1, "Should extract nested block when complete"
    assert "npm install" in blocks[0].content
    assert "Done!" in blocks[0].content

    # Case 2: Nested block WITH blank line during streaming
    # Should extract because blank line confirms completion
    nested_with_blank = f"""{fence}save example.md
# Example

Usage:
{fence}
npm install
{fence}

Done!
{fence}

"""

    blocks = list(_extract_codeblocks(nested_with_blank, streaming=True))
    assert len(blocks) == 1, (
        "Should extract nested block with blank line during streaming"
    )
    assert "npm install" in blocks[0].content
    assert "Done!" in blocks[0].content


def test_extract_patch_codeblock_with_nested_backticks():
    """
    Test extraction of patch codeblocks containing nested triple backticks.

    This reproduces an issue where patch blocks with code examples
    inside them (using ```) were incorrectly parsed during streaming.
    """
    content = (EXAMPLES_DIR / "example-patch-codeblock.txt").read_text(encoding="utf-8")

    # Add a blank line after the closing ``` to confirm block closure in streaming mode.
    # (end-of-file-fixer strips trailing blank lines from the file, so we add it here)
    content_with_blank = content + "\n"
    blocks = list(_extract_codeblocks(content_with_blank, streaming=True))
    assert len(blocks) == 1, (
        f"Expected 1 patch block in streaming mode, got {len(blocks)}"
    )

    block = blocks[0]
    assert block.lang.startswith("patch "), (
        f"Expected patch block, got lang='{block.lang}'"
    )

    # The content should include all the patch markers and nested code blocks
    assert "<<<<<<< ORIGINAL" in block.content
    assert "=======" in block.content
    assert ">>>>>>> UPDATED" in block.content
    assert "```text" in block.content, "Should preserve nested code block markers"
    assert block.content.count("```text") == 2, "Should have both text blocks"
    assert "git grep" in block.content

    # Test without blank line - should NOT extract in streaming mode
    content_no_blank = content.rstrip()  # Remove trailing whitespace
    blocks = list(_extract_codeblocks(content_no_blank, streaming=True))
    assert len(blocks) == 0, (
        f"Should not extract during streaming without blank line, got {len(blocks)} blocks"
    )

    # But should extract in non-streaming mode
    blocks = list(_extract_codeblocks(content_no_blank, streaming=False))
    assert len(blocks) == 1, (
        f"Expected 1 patch block in non-streaming mode, got {len(blocks)}"
    )


def test_multiple_sequential_nested_blocks():
    """
    Test that multiple nested blocks with language tags are handled correctly.

    When we close a nested block and return to depth 1, we should be able to
    open a new nested block immediately after.
    """
    fence = "```"
    markdown = f"""{fence}outer
First content
{fence}inner1
nested content 1
{fence}
Between blocks
{fence}inner2
nested content 2
{fence}
Final content
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1, f"Expected 1 outer block, got {len(blocks)}"

    content = blocks[0].content
    # Should contain both nested blocks with their markers
    assert "```inner1" in content
    assert "nested content 1" in content
    assert "```inner2" in content
    assert "nested content 2" in content
    assert "Between blocks" in content
    assert "Final content" in content


def test_nested_block_followed_by_content():
    """
    Test that content after a nested block is included in the outer block.

    This is the key case that the depth > 1 heuristic fixes.
    """
    fence = "```"
    markdown = f"""{fence}outer
Before nested
{fence}inner
nested content
{fence}
After nested - this should be included!
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1

    content = blocks[0].content
    assert "Before nested" in content
    assert "```inner" in content
    assert "nested content" in content
    assert "After nested - this should be included!" in content


def test_bare_backticks_open_nested_at_depth_1():
    """
    Test that bare backticks CAN open nested blocks when at depth 1.

    This documents the behavior where bare ``` followed by content
    opens a nested block only when we're at the top level.
    """
    fence = "```"
    markdown = f"""{fence}outer
Some content
{fence}
This starts a nested block (bare backticks at depth 1)
{fence}
More content
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1

    content = blocks[0].content
    assert "Some content" in content
    assert "This starts a nested block" in content
    assert "More content" in content


def test_mixed_nested_blocks():
    """
    Test mixing language-tagged and bare-backtick nested blocks.
    """
    fence = "```"
    markdown = f"""{fence}outer
{fence}python
print("hello")
{fence}
Between
{fence}
Bare nested block
{fence}
After
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1

    content = blocks[0].content
    assert "```python" in content
    assert 'print("hello")' in content
    assert "Between" in content
    assert "Bare nested block" in content
    assert "After" in content


def test_triple_nesting_preserved_as_content():
    """
    Test that triple nesting is preserved as content within the outer block.

    When we have multiple levels of nesting, the parser correctly preserves
    all nested blocks as content within the outermost block. The nested
    blocks keep their markers (```lang) so they can be parsed separately
    if needed.
    """
    fence = "```"
    markdown = f"""{fence}level1
{fence}level2
{fence}level3
innermost content
{fence}
level2 content
{fence}
level1 content
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1

    # All nested levels are preserved as content with their markers
    content = blocks[0].content
    assert "```level2" in content
    assert "```level3" in content
    assert "innermost content" in content
    assert "level2 content" in content
    assert "level1 content" in content


def test_consecutive_bare_nested_blocks():
    """
    Test that consecutive bare ``` nested blocks are preserved as content.

    Multiple bare ``` blocks within an outer block are correctly preserved
    as nested content, maintaining their structure for potential nested parsing.
    """
    fence = "```"
    markdown = f"""{fence}outer
{fence}
First nested (bare)
{fence}
Second nested (bare)
{fence}
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1

    # All bare backtick nested blocks are preserved in the content
    content = blocks[0].content
    assert "First nested (bare)" in content
    assert "Second nested (bare)" in content


def test_ambiguous_bare_backticks():
    """
    Documents behavior with ambiguous bare backticks and blank lines.

    When bare ``` is followed by blank lines and another ```, the parser
    treats the first ``` as closing the outer block. This creates two
    separate blocks rather than nested content.

    Users should use language tags to disambiguate if they want nested blocks.
    """
    fence = "```"
    markdown = f"""{fence}outer
Content before

{fence}

{fence}

Content after
{fence}"""

    blocks = list(_extract_codeblocks(markdown))

    # The parser treats the middle ``` as closing, creating 2 blocks
    assert len(blocks) == 2

    # First block contains content before the first bare ```
    assert blocks[0].lang == "outer"
    assert "Content before" in blocks[0].content
    assert "Content after" not in blocks[0].content

    # Second block (bare) contains content after the second bare ```
    assert blocks[1].lang == ""
    assert "Content after" in blocks[1].content
    assert "Content before" not in blocks[1].content


def test_opening_tag_has_content_after():
    """
    Opening tags (```lang) should have content on the next line.
    This helps distinguish opening from closing tags.
    """
    fence = "```"
    markdown = f"""{fence}python
print("hello")
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang == "python"
    assert 'print("hello")' in blocks[0].content


def test_closing_tag_has_empty_line_after():
    """
    Closing tags (bare ```) should have empty line after or EOF.
    This helps distinguish closing from opening tags.
    """
    fence = "```"
    markdown = f"""{fence}outer
Some content
{fence}

More text after blank line
"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang == "outer"
    assert "Some content" in blocks[0].content
    assert "More text after blank line" not in blocks[0].content


def test_bare_backticks_followed_by_content_opens_nested():
    """
    When bare ``` is followed by content (no blank line), it opens a nested block.
    This is the key heuristic Erik suggests.
    """
    fence = "```"
    markdown = f"""{fence}outer
Before nested
{fence}
This is nested content (no blank line before)
{fence}
After nested
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    content = blocks[0].content
    assert "Before nested" in content
    assert "This is nested content" in content
    assert "After nested" in content


def test_bare_backticks_followed_by_blank_line_closes():
    """
    When bare ``` is followed by blank line, it closes the outer block.
    This disambiguates from opening nested blocks.
    """
    fence = "```"
    markdown = f"""{fence}outer
Content
{fence}

This is outside the block
"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert "Content" in blocks[0].content
    assert "This is outside the block" not in blocks[0].content


def test_eof_after_closing_tag():
    """
    EOF after closing tag (```<EOF>) is valid.
    No blank line needed at end of document.
    """
    fence = "```"
    markdown = f"""{fence}python
print("hello")
{fence}"""  # EOF immediately after closing tag

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang == "python"


def test_streaming_case_incomplete_closing():
    """
    During streaming, incomplete closing might appear as bare ``` with EOF.
    This should be treated as incomplete, not opening nested.
    """
    fence = "```"
    markdown = f"""{fence}python
print("incomplete")
{fence}"""  # Streaming incomplete - no newline after closing

    blocks = list(_extract_codeblocks(markdown))
    # Should recognize as complete block, not incomplete nested
    assert len(blocks) == 1
    assert 'print("incomplete")' in blocks[0].content


def test_nested_with_same_language_tag():
    """
    Nested blocks with the same language tag as outer block.
    This can confuse parsers that track by language.
    """
    fence = "```"
    markdown = f"""{fence}python
def outer():
    code = '''{fence}python
def inner():
    pass
{fence}'''
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang == "python"
    assert "def outer()" in blocks[0].content
    assert "def inner()" in blocks[0].content


def test_bare_backticks_in_string_literals():
    """
    Triple backticks inside string literals shouldn't be treated as code block markers.
    """
    fence = "```"
    markdown = f"""{fence}python
text = '''
{fence}
This is just a string, not a code block
{fence}
'''
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert "This is just a string" in blocks[0].content


def test_incomplete_opening_tag_streaming():
    """
    During streaming, opening tag might be incomplete: ```py (no newline yet).
    Should not treat as complete block.
    """
    fence = "```"
    markdown = f"""{fence}py"""  # Incomplete - no newline, no content

    blocks = list(_extract_codeblocks(markdown))
    # Should not extract incomplete opening tag
    assert len(blocks) == 0


def test_indented_code_blocks():
    """
    Indented code blocks (4 spaces) vs fenced blocks.
    Should only extract fenced blocks.
    """
    fence = "```"
    markdown = f"""Regular text

    # This is indented (4 spaces)
    def foo():
        pass

{fence}python
# This is fenced
def bar():
    pass
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1  # Only fenced block
    assert "def bar()" in blocks[0].content
    assert "def foo()" not in blocks[0].content


def test_backticks_in_inline_code():
    """
    Single backtick inline code shouldn't interfere with triple backticks.
    """
    fence = "```"
    markdown = f"""Use `code` inline.

{fence}python
x = `backtick`
{fence}

More `inline code`.
"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert "x = `backtick`" in blocks[0].content


def test_save_with_structure_header_and_bare_backticks():
    """
    Common failure from autonomous run logs: save/append with content containing
    headers like "**Structure:**" followed by bare backticks, which causes parser
    to think tool is closing prematurely.

    This represents a real failure pattern observed in production. The save would
    succeed if the inner block used a langtag like ```text instead of bare ```.
    """
    fence = "```"
    markdown = f"""{fence}save file.txt
This is a long file with multiple sections.

Here's some initial content that works fine.

**Structure:**
{fence}
More content that should be included but gets cut off.

## Another Section
Even more content here.
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    # Tool should include ALL content until the final closing fence
    content = blocks[0].content
    assert "This is a long file" in content
    assert "Structure:" in content
    assert "More content that should be included" in content
    assert "Another Section" in content
    assert "Even more content here" in content


def test_save_with_structure_header_and_bare_backticks_streaming():
    """
    Streaming mode variant of test_save_with_structure_header_and_bare_backticks.

    During streaming, the parser receives content incrementally and might see:
    - "**Structure:**"
    - "```"
    And prematurely think "this closes the save block!" when it's actually
    opening a nested example block.

    In streaming mode, a blank line after the closing fence confirms completion.
    This test verifies the parser correctly handles this pattern in streaming.
    """
    fence = "```"
    markdown = f"""{fence}save file.txt
This is a long file with multiple sections.

Here's some initial content that works fine.

**Structure:**
{fence}
More content that should be included but gets cut off.

## Another Section
Even more content here.
{fence}

"""  # Blank line after closing fence confirms completion in streaming mode

    blocks = list(_extract_codeblocks(markdown, streaming=True))
    # No complete blocks should be extracted because the opening save fence is never closed
    # (the fence after "Structure:" opens a new block, and the final fence closes that block)
    assert len(blocks) == 0, "Should not extract incomplete block in streaming mode"


def test_append_with_markdown_header_and_bare_backticks():
    """
    Another common failure from autonomous runs: append with markdown headers
    (## Subtitle) followed by bare backticks, causing early tool termination.

    The content after the bare backticks is lost because parser treats it as
    the closing fence.
    """
    fence = "```"
    markdown = f"""{fence}append journal.md
# Journal Entry

Some initial content here.

## Subtitle
{fence}
This content after the bare backticks should be included but isn't.

## Another Section
More content that gets lost.
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    content = blocks[0].content
    assert "Journal Entry" in content
    assert "Subtitle" in content
    assert "This content after the bare backticks" in content
    assert "Another Section" in content
    assert "More content that gets lost" in content


def test_append_with_markdown_header_and_bare_backticks_streaming():
    """
    Streaming mode variant of test_append_with_markdown_header_and_bare_backticks.

    In streaming mode, markdown headers (## Subtitle) followed by bare backticks
    can cause the parser to incorrectly detect block closure, cutting off content.

    This test verifies the parser correctly handles this pattern during streaming,
    waiting for blank line confirmation before treating the closing fence as final.
    """
    fence = "```"
    markdown = f"""{fence}append journal.md
# Journal Entry

Some initial content here.

## Subtitle
{fence}
This content after the bare backticks should be included but isn't.

## Another Section
More content that gets lost.
{fence}

"""  # Blank line confirms completion in streaming mode

    blocks = list(_extract_codeblocks(markdown, streaming=True))
    # No complete blocks should be extracted because the opening markdown fence is never closed
    # (the fence after "Subtitle" opens a new block, and the final fence closes that block)
    assert len(blocks) == 0, "Should not extract incomplete block in streaming mode"


def test_save_with_bold_text_and_bare_backticks():
    """
    Variation on the common failure: any header-like structure (bold text, markdown
    headers) followed by bare backticks causes premature closure.
    """
    fence = "```"
    markdown = f"""{fence}save notes.md
# Main Title

Some content here.

**Important Note:**
{fence}
Additional content that gets cut off.

**Another Bold Header:**
{fence}python
# This code block also gets lost
def example():
    pass
{fence}

Final content.
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    content = blocks[0].content
    assert "Main Title" in content
    assert "Important Note:" in content
    assert "Additional content" in content
    assert "Another Bold Header:" in content
    assert "def example():" in content
    assert "Final content" in content


def test_save_with_bold_text_and_bare_backticks_streaming():
    """
    Streaming mode variant of test_save_with_bold_text_and_bare_backticks.

    Tests that bold text headers (**Important Note:**) followed by bare backticks
    don't cause premature block closure during streaming.

    This pattern is common in documentation and frequently appeared in production
    autonomous runs, causing content truncation. The blank line after closing
    fence confirms completion in streaming mode.
    """
    fence = "```"
    markdown = f"""{fence}save notes.md
# Main Title

Some content here.

**Important Note:**
{fence}
Additional content that gets cut off.

**Another Bold Header:**
{fence}python
# This code block also gets lost
def example():
    pass
{fence}

Final content.
{fence}

"""  # Blank line confirms completion in streaming mode

    blocks = list(_extract_codeblocks(markdown, streaming=True))
    # No complete blocks should be extracted because the opening save fence is never closed
    # Per Erik's review: 1. save (open), 2. no langtag (open), 3. python (open),
    # 4. no langtag (closes 3), 5. no langtag (closes 2), but no 6th fence to close 1
    assert len(blocks) == 0, "Should not extract incomplete block in streaming mode"


def test_save_with_nested_bare_backtick_block():
    """
    Test from PR #1429 review: a save block containing a bare backtick block
    (like a tree listing or ascii diagram) nested inside it.

    The parser should treat the bare backtick fences as a nested block,
    keeping the outer save block open until the final closing fence.

    Fence structure:
    1. ```save filename.txt   (opens outer block, depth=1)
    2. ```                     (opens nested block, depth=2)
    3. ```                     (closes nested, depth=1)
    4. ```                     (closes outer, depth=0)
    """
    fence = "```"
    markdown = f"""\
Let's call save:

{fence}save filename.txt
# Title

Blah

## Structure

{fence}
[tree-like listing or ascii-diagram - typical non-langtag block]
{fence}

## Last section
That's all
{fence}"""

    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    content = blocks[0].content
    assert blocks[0].lang == "save filename.txt"
    assert "# Title" in content
    assert "Blah" in content
    assert "## Structure" in content
    assert "tree-like listing" in content
    assert "## Last section" in content
    assert "That's all" in content


def test_save_with_nested_bare_backtick_block_streaming():
    """
    Streaming mode variant of test_save_with_nested_bare_backtick_block.

    Tests that the streaming parser correctly handles a save block containing
    a bare backtick block (tree listing, ascii diagram) inside it, with
    content continuing after the nested block closes.

    With blank line after final fence, streaming should extract the block.
    Without blank line, it should remain open (incomplete).
    """
    fence = "```"

    # Complete version (blank line after final fence confirms completion)
    markdown_complete = f"""\
Let's call save:

{fence}save filename.txt
# Title

Blah

## Structure

{fence}
[tree-like listing or ascii-diagram - typical non-langtag block]
{fence}

## Last section
That's all
{fence}

"""

    blocks = list(_extract_codeblocks(markdown_complete, streaming=True))
    assert len(blocks) == 1
    content = blocks[0].content
    assert blocks[0].lang == "save filename.txt"
    assert "# Title" in content
    assert "tree-like listing" in content
    assert "## Last section" in content
    assert "That's all" in content

    # Incomplete version (no blank line - block still streaming)
    markdown_incomplete = f"""\
Let's call save:

{fence}save filename.txt
# Title

Blah

## Structure

{fence}
[tree-like listing or ascii-diagram - typical non-langtag block]
{fence}

## Last section
That's all
{fence}"""

    blocks = list(_extract_codeblocks(markdown_incomplete, streaming=True))
    assert len(blocks) == 0, "Should not extract block without trailing blank line"


def test_save_with_bare_backticks_incremental_streaming():
    """
    Simulates real LLM streaming where content arrives line-by-line.

    The parser is called repeatedly with accumulated content as new lines arrive.
    At certain intermediate states — specifically when a bare ``` fence is the
    last line received — the parser may prematurely extract the block because
    ``split("\\n")`` on ``"```\\n"`` produces ``["```", ""]``, and the empty
    trailing element is indistinguishable from a real blank line that confirms
    block closure in streaming mode.

    This test verifies that NO premature block extraction happens at any
    intermediate step. The block should only be extractable after the true
    closing fence AND its confirming blank line have both arrived.
    """
    fence = "```"

    # Full content that should parse correctly when complete
    lines = [
        "Let's call save:\n",
        "\n",
        f"{fence}save filename.txt\n",
        "# Title\n",
        "\n",
        "Blah\n",
        "\n",
        "## Structure\n",
        "\n",
        f"{fence}\n",  # bare fence - opens nested block
        "tree-like listing\n",
        f"{fence}\n",  # bare fence - closes nested block
        "\n",
        "## Last section\n",
        "That's all\n",
        f"{fence}\n",  # closes outer save block
        "\n",  # blank line confirming closure
    ]

    # Simulate incremental streaming: feed content line-by-line
    # (as the real llm/__init__.py streaming loop does)
    content_so_far = ""
    premature_extractions = []
    for step, line in enumerate(lines):
        content_so_far += line
        blocks = list(_extract_codeblocks(content_so_far, streaming=True))
        if blocks and step < len(lines) - 1:
            # Block extracted before all content arrived — premature!
            premature_extractions.append(
                (step, line.rstrip(), len(blocks), blocks[0].lang)
            )

    # No premature extraction should happen at intermediate steps
    assert not premature_extractions, (
        f"Premature block extraction at steps: {premature_extractions}. "
        f"The parser should not extract blocks until all content has arrived."
    )

    # Final state should have exactly 1 complete block
    final_blocks = list(_extract_codeblocks(content_so_far, streaming=True))
    assert len(final_blocks) == 1
    assert final_blocks[0].lang == "save filename.txt"
    assert "tree-like listing" in final_blocks[0].content
    assert "Last section" in final_blocks[0].content


# Tests for quad+ backtick support (Issue #1005)
def test_quad_backticks_contain_triple():
    """Quad backticks should allow triple backticks inside without closing."""
    markdown = (
        "````save /path/to/file.md\n"
        "# Example Doc\n"
        "\n"
        "```python\n"
        "print('hello')\n"
        "```\n"
        "````"
    )
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1
    assert blocks[0].lang == "save /path/to/file.md"
    assert "```python" in blocks[0].content
    assert "print('hello')" in blocks[0].content


def test_quintuple_backticks_contain_quad():
    """Quintuple backticks should allow quad backticks inside."""
    markdown = (
        "`````markdown\n"
        "Example using quad backticks:\n"
        "\n"
        "````python\n"
        "code here\n"
        "````\n"
        "`````"
    )
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1
    assert blocks[0].lang == "markdown"
    assert "````python" in blocks[0].content


def test_quad_backticks_not_closed_by_triple():
    """Quad backticks should not be closed by triple backticks."""
    markdown = "````text\nline 1\n```\nline 2\n````"
    blocks = Codeblock.iter_from_markdown(markdown)
    assert len(blocks) == 1
    assert blocks[0].lang == "text"
    assert "line 1" in blocks[0].content
    assert "```" in blocks[0].content
    assert "line 2" in blocks[0].content


def test_mismatched_fence_lengths():
    """Mismatched fence lengths should not be parsed as complete blocks.

    Per CommonMark spec, opening and closing fences must have the same length.
    E.g., ````text\nline 1\n``` should not parse as a valid block because
    the opening fence (4 backticks) doesn't match the closing fence (3 backticks).
    """
    # Quad opening, triple closing - should NOT be extracted as complete block
    markdown = "````text\nline 1\n```"
    blocks = Codeblock.iter_from_markdown(markdown)
    # No complete block should be extracted since closing fence doesn't match
    assert len(blocks) == 0

    # Quintuple opening, quad closing - should NOT be extracted
    markdown2 = "`````text\nline 1\n````"
    blocks2 = Codeblock.iter_from_markdown(markdown2)
    assert len(blocks2) == 0

    # Triple opening, quad closing - should NOT be extracted
    markdown3 = "```text\nline 1\n````"
    blocks3 = Codeblock.iter_from_markdown(markdown3)
    assert len(blocks3) == 0


def test_thinking_block_with_closing_thinking_tag():
    """
    Gemini uses </thinking> (not </think>) to close thinking blocks.
    _extract_codeblocks should handle both tags so that save/execute blocks
    after the thinking block are not swallowed by an unclosed nesting level.

    Regression test for: autoresearch practical5 plateau where gemini-2.0-flash-001
    wraps reasoning in ```thinking>...</thinking> and the save block after it was
    never executed because </thinking> was not stripped.
    """
    markdown = "```thinking>\nsome model reasoning here\n</thinking>\n```save pipeline.py\nprint('hello')\n```"
    blocks = list(_extract_codeblocks(markdown))
    # The save block after </thinking> should be extracted
    assert len(blocks) == 1
    assert blocks[0].lang.startswith("save")
    assert "print('hello')" in blocks[0].content


def test_thinking_tag_concatenated_to_closing_fence():
    """A closing fence concatenated with <think> should not swallow later tool blocks."""
    markdown = "```shell\npwd\n```<think>\nbrief reasoning\n</think>\n```save pipeline.py\nprint('hello')\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 2
    assert blocks[0].lang == "shell"
    assert blocks[0].content == "pwd"
    assert blocks[1].lang.startswith("save")
    assert "print('hello')" in blocks[1].content


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("width", [4, 5, 6, 7])
def test_six_backtick_markdown_with_nested_example(width: int, streaming: bool) -> None:
    fence = "`" * width
    content = "# Heading\n```text\nexample\n```"
    first_block = f"{fence}markdown\n{content}\n{fence}"
    second_block = "```text\nfollowing block\n```"
    blocks = Codeblock.iter_from_markdown(
        f"{first_block}\n\n{second_block}\n\n", streaming=streaming
    )
    assert [(block.lang, block.content, block.fence) for block in blocks] == [
        ("markdown", content, fence),
        ("text", "following block", "```"),
    ]
    assert [block.to_markdown() for block in blocks] == [first_block, second_block]


def test_six_backtick_markdown_streaming_prefix() -> None:
    content = "# Heading\n```\n\nMore text"
    before_closer = f"``````markdown\n{content}\n"
    markdown = before_closer + "``````\n\n"
    for end in range(1, len(markdown)):
        assert Codeblock.iter_from_markdown(markdown[:end], streaming=True) == [], end
    blocks = Codeblock.iter_from_markdown(markdown, streaming=True)
    assert [(block.lang, block.content, block.fence) for block in blocks] == [
        ("markdown", content, "``````"),
    ]


@pytest.mark.parametrize("streaming", [False, True])
def test_wide_markdown_after_blank_line_preserves_literal_thinking(
    streaming: bool,
) -> None:
    prefix = "```text\nprevious block\n```\n\n"
    content = "# Heading\n```\n\n<think>\nLiteral text"
    markdown = f"{prefix}``````markdown\n{content}\n``````\n\n"
    blocks = Codeblock.iter_from_markdown(markdown, streaming=streaming)
    assert [(block.content, block.fence) for block in blocks] == [
        ("previous block", "```"),
        (content, "``````"),
    ]


def test_save_blocks_round_trip_across_fence_widths() -> None:
    """Changing the fence widths or intervening prose must not change file contents."""
    from itertools import product

    gaps = ["\n", "\n\n", "\nA note.\n", "\nSee `</think>`.\n", "\n" + "Text.\n" * 30]
    tails = ["", "\nA note.", "\n<think>\nPlanning.\n</think>", "\nSee `</think>`."]
    for first, second, gap, tail in product(range(3, 7), range(3, 7), gaps, tails):
        a = Codeblock("save a.md", "a", fence="`" * first)
        b = Codeblock("append b.md", "b", fence="`" * second)
        markdown = a.to_markdown() + gap + b.to_markdown() + tail
        actual = Codeblock.iter_from_markdown(markdown)
        assert [x.to_markdown() for x in actual] == [
            a.to_markdown(),
            b.to_markdown(),
        ], markdown


@pytest.mark.parametrize("gap", ["\n", "\nA note.\n"])
@pytest.mark.parametrize(
    "content",
    [
        "```text\nexample\n```\n<think>\nliteral\n</think>",
        "x\n```\ny",
        "x\n```\ny\n```\nz",
        "x\n````\ny\n`````\nz",
        "x\n```\n```text\nexample\n```\n```\nz",
    ],
)
def test_wide_save_after_triple_preserves_inner_fences(gap: str, content: str) -> None:
    a = Codeblock("save a.md", "a")
    b = Codeblock("save b.md", content, fence="``````")
    markdown = a.to_markdown() + gap + b.to_markdown()
    assert Codeblock.iter_from_markdown(markdown) == [a, b]


@pytest.mark.parametrize("gap", ["\n", "\n\nOutput:\n"])
@pytest.mark.parametrize("wide", [False, True])
def test_triple_followed_by_unrelated_wide_output(gap: str, wide: bool) -> None:
    a = Codeblock("save a.md", "x")
    output = Codeblock("", "z", fence="``````")
    if wide:
        b = Codeblock("save b.md", "y\n```\n\ntail", fence="``````")
        middle = b.to_markdown()
    else:
        b = Codeblock("save b.md", "y")
        middle = "```" + b.to_markdown()  # duplicated closer
    markdown = a.to_markdown() + "\n" + middle + gap + output.to_markdown()
    assert Codeblock.iter_from_markdown(markdown) == [a, b, output]


@pytest.mark.parametrize("width", range(3, 7))
@pytest.mark.parametrize("output", ["", "\n\nOutput:\n``````\nz\n``````"])
@pytest.mark.parametrize("wide", [False, True])
def test_later_exec_closer_cannot_change_earlier_saves(
    width: int, output: str, wide: bool
) -> None:
    a = Codeblock("save a.md", "x")
    b = Codeblock("save b.md", "y\n```\n\ntail", fence="``````")
    if not wide:
        b = Codeblock("save b.md", "y")
    middle = b.to_markdown() if wide else "```" + b.to_markdown()
    prefix = a.to_markdown() + "\n" + middle + output
    expected = [a, b]
    if output:
        expected.append(Codeblock("", "z", fence="``````"))
    markdown = prefix + "\n\n```py\n1\n" + "`" * width + "\n"
    assert Codeblock.iter_from_markdown(markdown) == [*expected, Codeblock("py", "1")]


@pytest.mark.parametrize("body", ["y", "<think>\nliteral\n</think>"])
def test_missing_closer_before_wide_save(body: str) -> None:
    a = Codeblock("save a.md", "x")
    b = Codeblock("save b.md", body, fence="``````")
    markdown = a.to_markdown().removesuffix("```") + b.to_markdown()
    assert [x.to_markdown() for x in Codeblock.iter_from_markdown(markdown)] == [
        a.to_markdown(),
        b.to_markdown(),
    ]


@pytest.mark.parametrize("separator", ["\n", ""])
@pytest.mark.parametrize(
    "tag", ["save b.md", "append b.md", "patch b.md", "patch_many"]
)
def test_streaming_wide_file_never_yields_truncated_body(
    separator: str, tag: str
) -> None:
    # An exec block can close without a blank line in streaming mode.
    first = Codeblock("py", "1")
    second = Codeblock(tag, "y\n```\n\ntail", fence="``````")
    prefix = first.to_markdown() + separator
    if not separator:
        prefix = prefix.removesuffix("```")
    markdown = prefix + second.to_markdown() + "\n\n"
    for end in range(len(prefix), len(markdown)):
        blocks = Codeblock.iter_from_markdown(markdown[:end], streaming=True)
        assert not any(block.lang == tag for block in blocks), end
    assert Codeblock.iter_from_markdown(markdown, streaming=True) == [first, second]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("duplicate_closer", [False, True])
def test_adjacent_fences_preserve_triple_width(
    streaming: bool, duplicate_closer: bool
) -> None:
    closer = "```\n" if duplicate_closer else ""
    markdown = f"```shell\necho example\n{closer}``````text\noutput\n```\n\n"
    blocks = Codeblock.iter_from_markdown(markdown, streaming=streaming)
    assert [(block.lang, block.content, block.fence) for block in blocks] == [
        ("shell", "echo example", "```"),
        ("text", "output", "```"),
    ]


def test_adjacent_outer_fences_split_tool_blocks():
    """Inner-loop recovery: 6-backtick line inside an open block yields both blocks.

    This exercises the pre-existing inner-loop guard (nesting_depth==1 path),
    NOT the new outer-loop guard added in this commit. The ``````lang line appears
    before block 1's closing fence, so the inner loop rewrites it and reprocesses.
    """
    # Inner-loop case: 6-backtick line appears inside block 1 (no closing fence before it)
    markdown = (
        "```patch /tmp/file1.py\n"
        "<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED\n"
        "``````patch /tmp/file2.py\n"
        "<<<<<<< ORIGINAL\nold2\n=======\nnew2\n>>>>>>> UPDATED\n"
        "```"
    )
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 2
    assert blocks[0].lang == "patch /tmp/file1.py"
    assert blocks[1].lang == "patch /tmp/file2.py"
    assert "old2" in blocks[1].content


def test_adjacent_outer_fences_outer_level():
    """Outer-loop case: 6-backtick line at outer level (after a properly-closed block)."""
    # Block 1 is properly closed with ```, then "``````patch" appears at the outer loop level.
    # Without the fix, fence_len=6 would cause the inner loop to search for a 6-backtick
    # closing fence, never find one, and silently drop block 2.
    markdown = (
        "```patch /tmp/file1.py\n"
        "<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED\n"
        "```\n"
        "``````patch /tmp/file2.py\n"
        "<<<<<<< ORIGINAL\nold2\n=======\nnew2\n>>>>>>> UPDATED\n"
        "```"
    )
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 2
    assert blocks[0].lang == "patch /tmp/file1.py"
    assert "old" in blocks[0].content
    assert blocks[1].lang == "patch /tmp/file2.py"
    assert "old2" in blocks[1].content


def test_thinking_tag_concatenated_then_standalone_closed():
    """Concatenated <think> followed by a standalone closed <think> block should yield all tool blocks."""
    # Edge case: first block closes with ```<think> (concatenated, handled by inner-loop),
    # followed by a properly-closed standalone <think>...</think>, then another tool block.
    # The for-else early-exit must NOT fire here — standalone <think> is closed.
    markdown = "```shell\npwd\n```<think>\nbrief reasoning\n</think>\n<think>\nmore thinking\n</think>\n```save pipeline.py\nprint('hello')\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 2
    assert blocks[0].lang == "shell"
    assert blocks[0].content == "pwd"
    assert blocks[1].lang.startswith("save")
    assert "print('hello')" in blocks[1].content


def test_thinking_block_with_closing_think_tag():
    """Existing </think> tag variant still works after refactor."""
    markdown = "<think>\nsome thinking\n</think>\n```save result.py\nx = 1\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang.startswith("save")
    assert "x = 1" in blocks[0].content


def test_thinking_block_unclosed_thinking_tag_early_exit():
    """Unclosed <thinking> tag (no </thinking>) should cause early exit — no blocks extracted."""
    markdown = "<thinking>\nmodel is still reasoning...\n```save pipeline.py\nprint('hello')\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 0


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("tag", ["<think>", "<thinking>"])
def test_unclosed_thinking_tag_early_exit_any_line_ending(newline, tag):
    """An unclosed standalone thinking tag must hide its code blocks for LF, CRLF and CR.

    The tag-boundary check matched only on "\n", so a CR-delimited tag escaped the
    early exit and later line-ending normalization exposed the hidden fence.
    """
    markdown = newline.join(["intro", tag, "```shell", "echo hidden", "```", ""])
    assert list(_extract_codeblocks(markdown)) == []
    assert Codeblock.iter_from_markdown(markdown) == []


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_closed_thinking_block_stripped_any_line_ending(newline):
    """A closed thinking block is stripped and the following block extracted for every line ending."""
    markdown = newline.join(
        [
            "<think>",
            "```shell",
            "echo hidden",
            "```",
            "</think>",
            "```shell",
            "pwd",
            "```",
        ]
    )
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", "pwd")]


def test_thinking_tag_concatenated_then_unclosed_standalone():
    """Concatenated <think> followed by a genuinely unclosed standalone <think> should early-exit."""
    # After the concatenated closing (```<think>...</think>), a new standalone <think>
    # block is opened but never closed — no tool blocks should be extracted.
    markdown = "```shell\npwd\n```<think>\nbrief reasoning\n</think>\n<think>\nstill thinking...\n```save pipeline.py\nprint('hello')\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 0


def test_thinking_tags_inside_save_block_executed():
    """
    Regression test for gptme#4490: <thinking>...</thinking> tags appearing as literal
    file content inside a save block must NOT be mistaken for a model thinking section.

    The fence-aware _has_standalone check must skip occurrences inside code fences so the
    save block is extracted and executed normally.
    """
    # Reproduces the exact template from the issue report
    markdown = (
        "```save /workspace/prompt_template.xml\n"
        "<system>\nAssume you are a careful math tutor.\n</system>\n"
        "<thinking>\nWork through the problem step by step here.\n</thinking>\n"
        "<answer>\nFinal numeric answer here.\n</answer>\n"
        "```"
    )
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1, f"expected 1 block, got {len(blocks)}"
    assert blocks[0].lang.startswith("save")
    assert "<thinking>" in blocks[0].content
    assert "</thinking>" in blocks[0].content
    assert "<answer>" in blocks[0].content


def test_thinking_tags_inside_save_block_with_real_thinking_before():
    """
    Real thinking section BEFORE a save block that contains <thinking> tags:
    the genuine thinking section should be stripped, and the save block executed.
    """
    markdown = (
        "<thinking>\nLet me plan this out...\n</thinking>\n"
        "```save /workspace/prompt_template.xml\n"
        "<thinking>\nWork through the problem step by step here.\n</thinking>\n"
        "<answer>\nFinal numeric answer here.\n</answer>\n"
        "```"
    )
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1, f"expected 1 block, got {len(blocks)}"
    assert blocks[0].lang.startswith("save")
    assert "<thinking>" in blocks[0].content


def test_thinking_tag_only_inside_fence_no_close_tag_does_not_early_exit():
    """
    If <thinking> appears only inside a code fence and there is no </thinking> anywhere,
    the parser must NOT early-exit — the save block should still be extracted.
    """
    markdown = "```save /workspace/template.xml\n<thinking>\nno closing tag here\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang.startswith("save")
    assert "<thinking>" in blocks[0].content


def test_adjacent_fences_then_unfinished_thinking_does_not_extract_inner_shell():
    """Adjacent-fence recovery must not hide a later genuine unfinished thinking tag.

    Regression for gptme/gptme#4491 Greptile P1: the naive fence helper treated
    ` ``````shell` as a closer, so `<thinking>` looked in-fence and the shell
    command inside unfinished thinking was extracted.
    """
    markdown = (
        "```shell\necho first\n"
        "``````shell\necho second\n```\n\n"
        "<thinking>\nConsidering:\n"
        "```shell\necho should-not-run\n```\n\n"
    )
    blocks = list(_extract_codeblocks(markdown))
    assert blocks == []


def test_literal_closing_thinking_tag_only_inside_save_is_extracted():
    """A save/patch whose content is only a literal closing tag must still extract.

    Regression for gptme/gptme#4491 Greptile P1: `not _has_any` stripped the
    block header because the prefix contained no opening tag.
    """
    markdown = "```save template.xml\n</thinking>\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang.startswith("save")
    assert blocks[0].content == "</thinking>"


def test_repeated_literal_thinking_tags_inside_save_are_extracted():
    """Repeated literal thinking tags inside a save must not trip the concat path.

    Regression for gptme/gptme#4491 Greptile P1: the first pair was skipped, but
    `_after_concat` treated the second opening tag as unfinished thinking.
    """
    markdown = "```save template.xml\n<thinking>one</thinking>\n<thinking>two\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang.startswith("save")
    assert "<thinking>one</thinking>" in blocks[0].content
    assert "<thinking>two" in blocks[0].content


def test_literal_thinking_tags_reuse_fence_scan():
    """Literal closers must not trigger a full fence scan for every tag.

    Streaming reparses growing messages, so per-tag scans make a template's
    cumulative parsing cost cubic. Count scans rather than timing the machine.
    """
    from unittest.mock import patch

    from gptme.codeblock import _line_fence_states

    for count in (10, 100):
        content = "<thinking>literal</thinking>\n<think>literal</think>\n" * count
        markdown = f"```save template.xml\n{content}```\n\n"
        for streaming in (False, True):
            with patch(
                "gptme.codeblock._line_fence_states", wraps=_line_fence_states
            ) as scan:
                blocks = list(_extract_codeblocks(markdown, streaming=streaming))
            assert blocks == [Codeblock("save template.xml", content.rstrip("\n"))]
            # One shared closer scan plus at most one standalone-opener scan
            # for each supported tag variant, independent of the tag count.
            assert scan.call_count <= 3


def test_nested_thinking_examples_use_linear_tagged_fence_scan():
    """Repeated literal examples must not rescan every remaining fence."""
    from unittest.mock import patch

    from gptme import codeblock

    for tag in ("think", "thinking"):
        for count in (10, 100):
            content = f"```\n<{tag}>x</{tag}>\n```\nDone\n" * count
            markdown = f"```save a.md\n{content}```\n\n"
            for streaming in (False, True):
                with patch(
                    "gptme.codeblock.re.match", wraps=codeblock.re.match
                ) as match:
                    blocks = list(_extract_codeblocks(markdown, streaming=streaming))
                assert blocks == [Codeblock("save a.md", content.rstrip("\n"))]
                # Count work instead of wall time: suffix rescans exceed this
                # linear bound at 100 examples, even with shared fence walks.
                assert match.call_count < 50 * len(markdown.split("\n"))


def test_repeated_opener_after_concatenated_thinking_does_not_extract_draft():
    """A later standalone opener must not override the earlier concat opener."""
    for tag in ("think", "thinking"):
        markdown = (
            "```shell\necho first\n"
            f"```<{tag}>\n```shell\necho draft\n```\n\n"
            f"<{tag}>\nmore\n</{tag}>\n"
            "```shell\necho final\n```\n\n"
        )
        for streaming in (False, True):
            assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                Codeblock("shell", "echo first"),
                Codeblock("shell", "echo final"),
            ]


def test_unclosed_literal_thinking_examples_use_linear_closer_search():
    """Count substring checks too: regex-only bounds miss quadratic suffix scans."""
    from gptme.codeblock import _line_fence_states

    class CountedLine(str):
        checks = 0

        def __contains__(self, item):
            if item in ("</think>", "</thinking>"):
                CountedLine.checks += 1
            return super().__contains__(item)

    class CountedText(str):
        def split(self, sep=None, maxsplit=-1):
            return [CountedLine(line) for line in super().split(sep, maxsplit)]

    for tag in ("think", "thinking"):
        for count in (10, 100):
            content = f"```\n<{tag}>\nexample\n```\nDone\n" * count
            markdown = f"```save a.md\n{content}```\n\n"
            for streaming in (False, True):
                CountedLine.checks = 0
                states = _line_fence_states(CountedText(markdown), streaming=streaming)
                assert len(states) == len(markdown.split("\n"))
                assert CountedLine.checks <= 4 * len(states)
                assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                    Codeblock("save a.md", content.rstrip("\n"))
                ]


def test_bare_fences_without_thinking_tags_skip_fence_state_walker():
    """Standalone-tag checks must not walk fence state when no thinking tags exist.

    Regression for gptme/gptme#4491 AI-review P2: `_line_fence_states` scanned
    the remaining suffix at every nested closer, and the two standalone-tag
    checks invoked that walker even for messages with no thinking tags.
    `("```\\nx\\n```\\nprose\\n") * 2000` took ~5s per extraction on 6281ce98.
    """
    from unittest.mock import patch

    from gptme.codeblock import _line_fence_states

    markdown = ("```\nx\n```\nprose\n") * 200
    for streaming in (False, True):
        with patch(
            "gptme.codeblock._line_fence_states", wraps=_line_fence_states
        ) as scan:
            blocks = list(_extract_codeblocks(markdown, streaming=streaming))
        assert blocks == []
        assert scan.call_count == 0


def test_nested_language_fence_with_think_tags_inside_save_is_extracted():
    """A language-tagged nested fence must not close the outer save for thinking checks.

    Regression for gptme/gptme#4491 AI-review P1: ` ```xml` was treated as closing
    the save, so literal `<think>` looked standalone and the save was stripped.
    """
    markdown = "```save a.md\n```xml\n<think>\nx\n</think>\n```\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang.startswith("save")
    assert "<think>" in blocks[0].content
    assert "</think>" in blocks[0].content
    assert "```xml" in blocks[0].content


def test_unclosed_shell_inside_think_still_yields_later_tool_block():
    """An unclosed fence inside reasoning must not swallow the thinking closer.

    Regression for gptme/gptme#4491 in-band P1: `_closer_inside_nonthinking_fence`
    treated `</think>` as shell content because the model left a ```shell fence
    open inside `<think>`, then the standalone-opener check dropped the later
    tool block.
    """
    markdown = "<think>\n```shell\necho draft\n</think>\n```shell\necho final\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang == "shell"
    assert blocks[0].content == "echo final"


def test_mixed_thinking_tags_do_not_extract_reasoning_commands():
    """Stripping one thinking-tag variant must not bypass the other variant."""
    for first, second in (("thinking", "think"), ("think", "thinking")):
        for close_second in (False, True):
            markdown = (
                f"<{first}>plan</{first}>\n<{second}>\n```shell\necho draft\n```\n"
            )
            expected = []
            if close_second:
                markdown += f"</{second}>\n```shell\necho final\n```\n\n"
                expected = [Codeblock("shell", "echo final")]
            for streaming in (False, True):
                assert (
                    list(_extract_codeblocks(markdown, streaming=streaming)) == expected
                )


def test_tool_blocks_between_thinking_sections_are_preserved():
    """Removing a later reasoning section must not discard earlier tool calls."""
    for first_tag in ("think", "thinking"):
        for second_tag in ("think", "thinking"):
            markdown = (
                f"<{first_tag}>a</{first_tag}>\n"
                "```shell\necho first\n```\n"
                f"<{second_tag}>b</{second_tag}>\n"
                "```shell\necho second\n```\n\n"
            )
            for streaming in (False, True):
                assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                    Codeblock("shell", "echo first"),
                    Codeblock("shell", "echo second"),
                ]


def test_inline_thinking_before_literal_other_variant_closer_preserves_save():
    """An inline opener and closer must leave the next save outside reasoning."""
    for tag, literal_tag in (("think", "thinking"), ("thinking", "think")):
        markdown = f"<{tag}>plan</{tag}>\n```save a.xml\n</{literal_tag}>\n```\n\n"
        for streaming in (False, True):
            assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                Codeblock("save a.xml", f"</{literal_tag}>")
            ]


def test_thinking_directly_after_save_preserves_following_command():
    """A save closer followed by reasoning must not swallow a later shell call."""
    for tag in ("think", "thinking"):
        markdown = (
            "```save a.txt\nhello\n```\n"
            f"<{tag}>\nplan\n</{tag}>\n"
            "```shell\necho final\n```\n\n"
        )
        for streaming in (False, True):
            assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                Codeblock("save a.txt", "hello"),
                Codeblock("shell", "echo final"),
            ]


def test_unfinished_thinking_after_save_with_nested_fences_does_not_extract_shell():
    """Unclosed reasoning after a completed save must not yield inner commands.

    Regression for gptme/gptme#4491 AI-review P1: nested-fence lookahead treated
    the save closer as a nested opener because a later bare fence existed inside
    unfinished `<think>`, so `echo should-not-run` was extracted.
    """
    markdown = (
        "```save a.txt\nhello\n```\n"
        "<think>\n```\ndraft\n```\n\n"
        "```shell\necho should-not-run\n```\n\n"
    )
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


def test_unfinished_thinking_blank_lines_before_shell_does_not_extract_command():
    """Blank lines after a nested closer must not hide a later tagged shell.

    Regression for gptme/gptme#4491 Greptile P1 on 217c5beb65a3: the tagged-fence
    search after the nested closer used a 4-line window, so five blank lines
    made `nested_example_continues` true and extracted `echo should-not-run`.
    """
    markdown = (
        "```save a.txt\nhello\n```\n"
        "<think>\n```\ndraft\n```\n"
        "\n\n\n\n\n"
        "```shell\necho should-not-run\n```\n\n"
    )
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


def test_repeated_thinking_openers_are_one_span():
    """Repeated openers must strip from the first, not leave an unfinished tag.

    Regression for gptme/gptme#4491 Greptile P1: the second `<think>` overwrote
    `_standalone_start`, so the first opener survived and suppressed the shell.
    """
    markdown = (
        "<think>\nplan\n<think>\nmore plan\n</think>\n\n```shell\necho final\n```\n"
    )
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
            Codeblock("shell", "echo final")
        ]


def test_literal_thinking_opener_does_not_disable_gemini_recovery():
    """A literal `<thinking>` in a prior save must not block Gemini stripping.

    Regression for gptme/gptme#4491 AI-review P1: `_has_any` counted the file
    content tag, classified `</thinking>` as concatenated, and dropped the
    following shell command.
    """
    markdown = (
        "```save a.xml\n<thinking>\n```\n\n"
        "```thinking>\nplan\n</thinking>\n"
        "```shell\necho final\n```"
    )
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
            Codeblock("save a.xml", "<thinking>"),
            Codeblock("shell", "echo final"),
        ]


def test_unlabelled_nested_thinking_example_preserves_save():
    """Bare nested fences must use the extractor's lookahead, not close the save."""
    content = "```\n<think>\nx\n</think>\n```\nDone"
    markdown = f"```save a.md\n{content}\n```\n\n"
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
            Codeblock("save a.md", content)
        ]


def test_unlabelled_nested_unclosed_thinking_example_preserves_save():
    """Unclosed <think> as the first nested-example line must not drop the save.

    Regression for gptme/gptme#4491 AI-review P1 on 76a93bfc717a: fence-state
    recovery treated the save closer as complete because thinking was unclosed,
    even though lookahead confirmed a nested example. Extraction then
    early-exited with no blocks. Closed-tag nested examples already pass above;
    a following tagged shell after the nested closer still early-exits
    (`test_unfinished_thinking_after_save_with_nested_fences_does_not_extract_shell`).
    """
    for tag in ("think", "thinking"):
        content = f"intro\n```\n<{tag}>\nexample\n```\nDone"
        markdown = f"```save a.md\n{content}\n```\n\n"
        for streaming in (False, True):
            assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                Codeblock("save a.md", content)
            ]


def test_nested_unclosed_think_save_later_command_fail_closed():
    """A later tagged command after nested unclosed-think is fail-closed.

    That shape is indistinguishable from unfinished reasoning that leaks a
    shell (`test_unfinished_thinking_prose_before_nested_fence_does_not_extract_shell`).
    Nested unclosed-think saves still extract when no later tagged command
    follows (`test_unlabelled_nested_unclosed_thinking_example_preserves_save`).
    """
    for tag in ("think", "thinking"):
        content = f"intro\n```\n<{tag}>\nexample\n```\nDone"
        markdown = f"```save a.md\n{content}\n```\n\n```shell\necho final\n```\n\n"
        for streaming in (False, True):
            assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


def test_unfinished_thinking_prose_before_nested_fence_does_not_extract_shell():
    """Reasoning prose before a nested fence must not yield later commands.

    Regression for gptme/gptme#4491 AI-review P1 f6df6a24b601: `Considering:`
    made `nested_example_continues` true, so unfinished `<think>` was treated
    as save content and `echo should-not-run` extracted.
    """
    markdown = (
        "```save a.txt\nhello\n```\n"
        "<think>\nConsidering:\n```\ndraft\n```\n\n"
        "```shell\necho should-not-run\n```\n\n"
    )
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


def test_closed_thinking_with_bare_example_after_save_preserves_commands() -> None:
    """Closed reasoning with a fenced draft is not nested save content."""
    for tag in ("think", "thinking"):
        markdown = (
            "```save a.txt\nhello\n```\n"
            f"<{tag}>\n```\ndraft\n```\n</{tag}>\n"
            "```shell\necho final\n```\n\n"
        )
        for streaming in (False, True):
            assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                Codeblock("save a.txt", "hello"),
                Codeblock("shell", "echo final"),
            ]


def test_concatenated_thinking_inner_shell_is_not_extracted() -> None:
    """Closed concatenated reasoning must not yield its inner commands.

    Regression for gptme/gptme#4491 AI-review P1 925bab0b1373: preserving
    markdown[:_start] left ```<think> ... echo draft ... </think> in place,
    fence recovery split the closer, and extraction executed the draft.
    """
    for first, second in (("think", "thinking"), ("thinking", "think")):
        for with_later in (False, True):
            markdown = (
                f"```shell\necho first\n```<{first}>\n"
                f"```shell\necho draft\n```\n"
                f"</{first}>\n"
            )
            if with_later:
                markdown += f"<{second}>plan</{second}>\n"
            markdown += "```shell\necho final\n```\n"
            expected = [
                Codeblock("shell", "echo first"),
                Codeblock("shell", "echo final"),
            ]
            for streaming in (False, True):
                assert (
                    list(_extract_codeblocks(markdown, streaming=streaming)) == expected
                )


def test_concatenated_thinking_unclosed_inner_shell_then_unfinished_reasoning() -> None:
    """An unclosed fence inside concatenated reasoning must not hide a new opener."""
    for first_tag in ("think", "thinking"):
        for second_tag in ("think", "thinking"):
            markdown = (
                f"```shell\necho first\n```<{first_tag}>\n"
                f"```shell\necho draft\n</{first_tag}>\n"
                f"<{second_tag}>\n```\n\n"
                "```shell\necho should-not-run\n```\n\n"
            )
            for streaming in (False, True):
                assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


def test_same_line_closer_then_opener_does_not_extract_shell():
    """A `<think>` after `</think>` on the same line is a new unclosed section.

    Regression for gptme/gptme#4491 AI-review P1 e8d692a6c72c: `_has_any`
    searched the whole closer line, counted the second opener as preceding
    `</think>`, took concatenated recovery, and extracted `echo draft`.
    """
    markdown = "plan</think><think>\n```shell\necho draft\n```\n"
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


def test_streaming_nested_thinking_example_waits_for_outer_closer() -> None:
    """Closed literal tags do not confirm an unfinished nested save's closure."""
    for tag in ("think", "thinking"):
        prefix = f"```save a.md\nintro\n```\n<{tag}>x</{tag}>\n\n"
        assert list(_extract_codeblocks(prefix, streaming=True)) == []
        content = f"intro\n```\n<{tag}>x</{tag}>\n\n```\nDone"
        completed = f"```save a.md\n{content}\n```\n\n"
        for end in range(1, len(completed)):
            assert list(_extract_codeblocks(completed[:end], streaming=True)) == []
        assert list(_extract_codeblocks(completed, streaming=True)) == [
            Codeblock("save a.md", content)
        ]


def test_thinking_span_followed_by_prose_preserves_tool_boundaries() -> None:
    """Removing reasoning leaves a separator before inline trailing prose."""
    for tag in ("think", "thinking"):
        markdown = (
            "```save a.txt\nhello\n```\n"
            f"<{tag}>plan</{tag}>Now running it.\n"
            "```shell\necho final\n```\n\n"
        )
        for streaming in (False, True):
            assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                Codeblock("save a.txt", "hello"),
                Codeblock("shell", "echo final"),
            ]


def test_shell_heredoc_thinking_tags_remain_literal():
    """Thinking recovery must not close a shell fence inside its heredoc body."""
    for lang in ("shell", "bash", "sh"):
        for terminator in ("EOF", "'EOF'", '"EOF"'):
            for tag in ("think", "thinking"):
                content = f"cat <<{terminator} > a.md\n```\n<{tag}>\nexample\nEOF"
                markdown = f"```{lang}\n{content}\n```\n\n"
                assert list(_extract_codeblocks(markdown)) == [Codeblock(lang, content)]

                # With a balanced nested example, both extraction modes can
                # confirm completion; later unfinished reasoning still blocks it.
                content = content.replace("example\nEOF", "example\n```\nEOF")
                markdown = f"```{lang}\n{content}\n```\n\n"
                for streaming in (False, True):
                    assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
                        Codeblock(lang, content)
                    ]
                    unfinished = markdown + "<think>\n```shell\necho draft\n```\n\n"
                    assert (
                        list(_extract_codeblocks(unfinished, streaming=streaming)) == []
                    )


def test_shell_quoted_fence_does_not_hide_later_unfinished_thinking():
    """A quoted fence must not hide the genuine unfinished reasoning after shell."""
    for lang in ("shell", "bash", "sh"):
        for assignment in ("s='\n```\n'", 's="\n```\n"', "s=$'\n```\n'"):
            markdown = (
                f"```{lang}\n{assignment}\necho done\n```\n\n"
                "<think>\n```shell\necho draft\n```"
            )
            for streaming in (False, True):
                assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


def test_ipython_quoted_fence_does_not_hide_later_unfinished_thinking():
    """A bare fence inside an IPython triple-quoted string is not a block closer.

    Regression for gptme/gptme#4491 in-band P1: the fence walker closed the
    ipython block at the string's ```, so a later unfinished <think> looked
    in-fence and a shell command inside reasoning was extracted.
    """
    markdown = (
        '```ipython\ns = """\n```\n"""\n```\n\n<think>\n```shell\necho draft\n```'
    )
    blocks = list(_extract_codeblocks(markdown))
    assert blocks == []


def test_adjacent_fences_bare_multifence_content_line():
    """A content line of bare 6 backticks inside a block must NOT trigger adjacent-fence recovery."""
    # "``````" (6 backticks) is a valid content line, not a pair of adjacent fences.
    # With fence_len=3, the adjacent-fence guard must require a non-backtick char after
    # the fence prefix; otherwise it incorrectly splits the block.
    markdown = "```shell\nsome code\n``````\nmore code\n```"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang == "shell"
    assert "``````" in blocks[0].content
    assert "more code" in blocks[0].content


@pytest.mark.parametrize("closer_length", [4, 5])
@pytest.mark.parametrize("lang", ["shell", "bash", "ipython", "py"])
def test_exec_lang_accepts_closer_longer_than_opener(
    lang: str, closer_length: int
) -> None:
    """An exec-lang block closes on a bare fence at least as long as its opener.

    CommonMark lets a closing fence be longer than the opening one. For exec
    langs a bare fence at depth 1 is never a nested opener (shell/ipython have
    no triple-backtick syntax), so a longer closer must still close the block
    (gptme/gptme#5199 defect 7). A longer fence followed by content stays literal
    content — see test_adjacent_fences_bare_multifence_content_line.
    """
    markdown = f"```{lang}\nls -la\n" + "`" * closer_length + "\n"
    assert [
        (block.lang, block.content) for block in Codeblock.iter_from_markdown(markdown)
    ] == [(lang, "ls -la")]


def test_nonexec_block_rejects_closer_longer_than_opener() -> None:
    """A save block keeps the exact-width rule: a longer bare fence is not a closer."""
    markdown = "```save a.md\nhello\n````\n"
    assert list(Codeblock.iter_from_markdown(markdown)) == []


def test_streaming_longer_exec_fence_with_content_stays_open() -> None:
    """A longer exec fence is not a closer until the next line is known.

    During streaming the line after the fence has not arrived yet; yielding a
    block there drops the streamed tail when the fence turns out to be literal
    content (gptme/gptme#5386 Greptile P1).
    """
    prefix = "```shell\nsome code\n``````"
    assert list(_extract_codeblocks(prefix, streaming=True)) == []
    full = prefix + "\nmore code\n```\n"
    blocks = list(_extract_codeblocks(full, streaming=True))
    assert [(block.lang, block.content) for block in blocks] == [
        ("shell", "some code\n``````\nmore code")
    ]


@pytest.mark.parametrize("closer_length", [4, 6])
def test_exec_lang_longer_closer_followed_by_fence_closes(closer_length: int) -> None:
    """A longer bare fence followed by another fence closes the exec-lang block.

    "Nothing follows" includes the next fence starting a fresh block, so the
    longer fence is a closer here (not literal content). Anchors the
    fence-follows shape alongside the content-follows case above.
    """
    markdown = "```shell\necho a\n" + "`" * closer_length + "\n```text\nx\n```\n"
    assert [
        (block.lang, block.content) for block in Codeblock.iter_from_markdown(markdown)
    ] == [("shell", "echo a"), ("text", "x")]


def test_exec_lang_longer_fence_inside_nested_level_closes_nested() -> None:
    """A longer bare fence at depth > 1 closes the nested level, not the block.

    The exec-lang widening only applies at depth 1. Inside a nested tagged block
    a longer bare fence still decrements the nesting level (pre-existing rule),
    so the outer shell block is yielded (gptme/gptme#5386 AI-review P1).
    """
    markdown = "```shell\necho a\n```python\nx\n````\necho b\n```\n"
    blocks = list(Codeblock.iter_from_markdown(markdown))
    assert [(block.lang, block.content) for block in blocks] == [
        ("shell", "echo a\n```python\nx\n````\necho b")
    ]


def test_line_fence_states_mirrors_longer_exec_fence_content_rule() -> None:
    """Both fence walkers agree a longer bare fence followed by content is literal.

    Extraction keeps the longer fence as content; `_line_fence_states` must not
    treat it as a delimiter either, or the two walkers diverge and the block is
    destroyed (gptme/gptme#5386 AI-review P1, security).
    """
    from gptme.codeblock import _line_fence_states

    markdown = "```shell\necho x\n``````\necho ' ```'\n```\n"
    # Extraction preserves the legitimate shell block.
    assert [
        (block.lang, block.content) for block in Codeblock.iter_from_markdown(markdown)
    ] == [("shell", "echo x\n``````\necho ' ```'")]
    # The longer fence is literal content, not a closing delimiter.
    states = _line_fence_states(markdown)
    longer_fence_line = 2
    depth, is_delim, _ = states[longer_fence_line]
    assert depth == 1
    assert is_delim is False


def test_fence_preserved_in_extraction():
    """Codeblock.fence should reflect the original fence length (3+)."""
    # Triple backticks (default)
    blocks = list(_extract_codeblocks("```python\ncode\n```"))
    assert len(blocks) == 1
    assert blocks[0].fence == "```"

    # Quadruple backticks (used by md_codeblock() to wrap content with triple fences)
    blocks = list(_extract_codeblocks("````python\ncode\n````"))
    assert len(blocks) == 1
    assert blocks[0].fence == "````"

    # Quintuple backticks
    blocks = list(_extract_codeblocks("`````txt\ncode\n`````"))
    assert len(blocks) == 1
    assert blocks[0].fence == "`````"

    # to_markdown() should use the original fence
    assert blocks[0].to_markdown().startswith("`````txt")


# --- XML round-trip and edge-case tests ---


def test_from_xml_basic():
    """from_xml should parse a well-formed codeblock element."""
    xml = '<codeblock lang="python">print("hello")</codeblock>'
    cb = Codeblock.from_xml(xml)
    assert cb.lang == "python"
    assert cb.content == 'print("hello")'
    assert cb.path is None


def test_from_xml_with_path():
    """from_xml should parse optional path attribute."""
    xml = '<codeblock lang="python" path="main.py">code</codeblock>'
    cb = Codeblock.from_xml(xml)
    assert cb.lang == "python"
    assert cb.content == "code"
    assert cb.path == "main.py"


def test_from_xml_missing_lang():
    """from_xml should not crash when lang attribute is missing."""
    xml = "<codeblock>some content</codeblock>"
    cb = Codeblock.from_xml(xml)
    assert cb.lang == ""
    assert cb.content == "some content"


def test_from_xml_empty_content():
    """from_xml should handle empty content gracefully."""
    xml = '<codeblock lang="txt"></codeblock>'
    cb = Codeblock.from_xml(xml)
    assert cb.lang == "txt"
    assert cb.content == ""


def test_xml_roundtrip():
    """to_xml -> from_xml should preserve content."""
    original = Codeblock("python", "x = 1 + 2\nprint(x)", "test.py")
    xml = original.to_xml()
    restored = Codeblock.from_xml(xml)
    assert restored.lang == original.lang
    assert restored.content == original.content
    assert restored.path == original.path


def test_xml_roundtrip_special_chars():
    """XML round-trip should handle special characters."""
    original = Codeblock("python", 'if x < 10 & y > 5:\n    print("ok")')
    xml = original.to_xml()
    restored = Codeblock.from_xml(xml)
    assert restored.content == original.content


def test_xml_roundtrip_preserves_leading_trailing_newlines():
    """XML round-trip must preserve content's own leading/trailing newlines."""
    for content in ("print(1)\n", "\nprint(1)\n", "\n\nleading\n\n", "\n", ""):
        original = Codeblock("python", content)
        restored = Codeblock.from_xml(original.to_xml())
        assert restored.content == content, (
            f"content {content!r} round-tripped to {restored.content!r}"
        )


def test_from_markdown_normalizes_crlf():
    """CRLF input must produce the same content as LF input (no carriage returns)."""
    crlf = Codeblock.from_markdown("```python\r\nprint(1)\r\n```")
    lf = Codeblock.from_markdown("```python\nprint(1)\n```")
    assert crlf.content == lf.content
    assert "\r" not in crlf.content


def test_iter_from_markdown_normalizes_crlf():
    """CRLF input to iter_from_markdown must not leave \\r in content."""
    blocks = Codeblock.iter_from_markdown("```python\r\nprint(1)\r\n```")
    assert blocks == [Codeblock("python", "print(1)")]


def test_from_markdown_normalizes_standalone_cr():
    """Standalone \\r (old-Mac) line endings must also be normalized."""
    cr = Codeblock.from_markdown("```python\rprint(1)\r```")
    lf = Codeblock.from_markdown("```python\nprint(1)\n```")
    assert cr.content == lf.content
    assert "\r" not in cr.content


def test_iter_from_markdown_normalizes_standalone_cr():
    """Standalone \\r (old-Mac) line endings must also be normalized."""
    blocks = Codeblock.iter_from_markdown("```python\rprint(1)\r```")
    assert blocks == [Codeblock("python", "print(1)")]


def test_from_markdown_leading_whitespace_after_fence():
    """Leading whitespace between the opening fence and the lang must not leak
    lang characters into the content.

    Regression test: the body was sliced on ``len(lang)`` (the *stripped* lang),
    which ignored any whitespace between the fence and the lang. For an opening
    like ```` ``` python ```` the slice was one short, so the tail of the lang
    word leaked into the content — e.g. content became ``"n\\nprint(1)"``.
    """
    # single space between fence and lang
    cb = Codeblock.from_markdown("``` python\nprint(1)\n```")
    assert cb.lang == "python"
    assert cb.content == "print(1)"

    # multiple spaces between fence and lang
    cb = Codeblock.from_markdown("```  python\nprint(1)\n```")
    assert cb.lang == "python"
    assert cb.content == "print(1)"

    # trailing space on the lang line is consumed, not leaked into content
    cb = Codeblock.from_markdown("``` python \nprint(1)\n```")
    assert cb.lang == "python"
    assert cb.content == "print(1)"

    # path-like lang with leading whitespace (common in save blocks)
    cb = Codeblock.from_markdown("``` save path/to/file.py\nprint(1)\n```")
    assert cb.lang == "save path/to/file.py"
    assert cb.content == "print(1)"


def test_from_markdown_no_lang_tag():
    """A fence immediately followed by a newline has no language tag; the first
    line is content, not a language.

    Regression test: from_markdown consumed the first content line as the lang,
    so an empty-lang codeblock lost its entire content on a round-trip.
    """
    cb = Codeblock.from_markdown("```\nprint(1)\n```")
    assert cb.lang == ""
    assert cb.content == "print(1)"

    # empty-lang round-trip preserves the content
    original = Codeblock("", "print(1)")
    restored = Codeblock.from_markdown(original.to_markdown())
    assert restored.lang == ""
    assert restored.content == "print(1)"


def test_from_markdown_drops_trailing_separator_newline():
    """to_markdown() writes "{fence}{lang}\n{content}\n{fence}"; the newline
    before the closing fence is a separator, not content. from_markdown must
    drop exactly that one newline so a round-trip is lossless and agrees with
    iter_from_markdown.

    Regression test: from_markdown kept the separator newline, so a round-trip
    appended a stray trailing newline (two when the content already ended in
    one), diverging from iter_from_markdown which never keeps it.
    """
    # Plain content: round-trip must not add a trailing newline.
    cb = Codeblock("python", "print(1)")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb
    assert Codeblock.iter_from_markdown(cb.to_markdown()) == [cb]

    # Multi-line content.
    cb = Codeblock("python", "print(1)\nprint(2)")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb

    # Content already ending in a newline: keep it, drop only the separator.
    cb = Codeblock("python", "print(1)\n")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb

    # Content with a trailing space is preserved.
    cb = Codeblock("python", "print(1) ")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb

    # Empty content.
    cb = Codeblock("", "")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb


def test_from_markdown_preserves_leading_whitespace():
    """Body indentation and leading blank lines must survive a round-trip.

    The closing-fence cleanup used to strip() the whole body, so a code block
    whose first content line was indented (or whose body began with a blank
    line) lost that leading whitespace on a round-trip.
    """
    # Indented first line, with and without a lang tag.
    cb = Codeblock("python", "    print(1)")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb
    cb = Codeblock("", "    print(1)")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb

    # A leading blank line is part of the body.
    cb = Codeblock("python", "\nprint(1)")
    assert Codeblock.from_markdown(cb.to_markdown()) == cb


def test_from_markdown_whitespace_only_fence_has_no_lang():
    """An opening fence followed only by whitespace before the newline has no
    language tag; the first content line must not be consumed as the lang."""
    cb = Codeblock.from_markdown("``` \nprint(1)\n```")
    assert cb.lang == ""
    assert cb.content == "print(1)"

    cb = Codeblock.from_markdown("```\t\nprint(1)\n```")
    assert cb.lang == ""
    assert cb.content == "print(1)"


def test_extract_codeblocks_shell_quoted_non_heredoc_lt():
    """A ``<<`` inside a quoted string is not a heredoc operator.

    Regression for the Greptile P1 on gptme/gptme#3703: ``echo "a << b"``
    recorded ``b`` as a heredoc terminator, re-enabling the depth-1
    look-ahead so the real closer was treated as a nested opener and
    subsequent prose/output blocks were absorbed into the command.
    """
    markdown = """```shell
echo "a << b"
```
prose after

```
output here
```
"""
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", 'echo "a << b"'),
        Codeblock("", "output here"),
    ]


def test_extract_codeblocks_shell_multiline_quoted_string_no_phantom_heredoc():
    """A ``<<`` inside a multi-line single-quoted string must not be treated
    as a heredoc opener.

    Regression for the quote-state-across-lines bug: ``_ShellFenceState``
    used to start each line with ``in_single=False``, so the ``<< EOF`` on the
    continuation line of ``s='\\n<< EOF\\n'`` was misidentified as a heredoc
    opener.  That phantom terminator matched the standalone ``EOF`` in subsequent
    prose, causing the parser to absorb the real closing fence, the prose, and
    the output block into an oversized shell block.
    """
    markdown = "```shell\ns='\n<< EOF\n'\necho \"$s\"\n```\nThis is documentation.\n\nEOF\n```\noutput\n```\n"
    blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [
        Codeblock("shell", "s='\n<< EOF\n'\necho \"$s\""),
        Codeblock("", "output"),
    ], (
        "The << EOF inside the single-quoted string must not open heredoc state; "
        "the shell block must close at its own ``` fence"
    )


def test_extract_codeblocks_shell_streaming_exec_lang_closes_without_blank_line():
    """Exec-lang blocks in streaming mode must close at the bare fence
    regardless of whether a blank confirmation line follows.

    Regression for the trailing-blank-line sensitivity: previously, streaming
    mode required a blank line after ``` to confirm closure.  For exec langs
    (shell, bash, python, …) this was wrong — these langs have no triple-backtick
    syntax of their own, so a bare fence at depth 1 is always a closer.

    The practical consequence was asymmetric stop-detection: a complete reply
    ending in ``...```\\n`` yielded no blocks, while the same reply with an extra
    trailing newline yielded one oversized block absorbing prose and output.
    Both variants must now yield just the shell block (the output block may not
    be extractable in streaming mode when no confirmation newline follows it).
    """
    from gptme.codeblock import _extract_codeblocks

    # A complete LLM reply: shell command + prose + output block.
    message = "```shell\necho hello\n```\nThe exact output is:\n\n```\nhello\n```\n"

    # Non-streaming: both blocks extracted.
    blocks_default = list(_extract_codeblocks(message, streaming=False))
    assert blocks_default == [
        Codeblock("shell", "echo hello"),
        Codeblock("", "hello"),
    ], "Non-streaming should extract both blocks"

    # Streaming + single trailing newline: shell block extracted.
    # (The output block has no blank confirmation line in this variant.)
    blocks_stream_single = list(_extract_codeblocks(message, streaming=True))
    assert blocks_stream_single == [Codeblock("shell", "echo hello")], (
        "Streaming + single trailing newline must yield the shell block "
        "(exec langs close without blank-line confirmation)"
    )

    # Streaming + extra trailing newline: both blocks extracted.
    # The extra newline provides the blank confirmation needed for the
    # non-exec output block.
    blocks_stream_double = list(_extract_codeblocks(message + "\n", streaming=True))
    assert blocks_stream_double == [
        Codeblock("shell", "echo hello"),
        Codeblock("", "hello"),
    ], (
        "Streaming + extra trailing newline must yield both blocks; "
        "must NOT yield an oversized block absorbing prose and output"
    )

    # Verify stop-detection semantics: the streaming parser must signal
    # 'at least one complete block found' for a finished exec-lang reply,
    # regardless of the trailing newline count.
    assert len(blocks_stream_single) > 0, (
        "Stop-detection: streaming must find at least one complete block "
        "in a finished exec-lang reply"
    )


def test_extract_codeblocks_shell_quoted_bare_fence_is_literal():
    """A bare fence inside an open multiline quoted string is literal content.

    Regression for gptme/gptme#3730 Greptile P1: the exec-lang streaming
    fast-path treated every bare fence as a closer even when the quote
    scanner reported an open multiline string.  Closing at the data fence
    truncated the runnable block (and stopped generation).  Guarding the
    fast-path against quote state is necessary but not sufficient — the
    streaming fallback then treated the same fence as a nested opener,
    so the real closer only un-nested to depth 1 and the block was never
    yielded.  Quoted fences must be literal content in both modes.
    """
    from gptme.codeblock import _extract_codeblocks

    message = "```shell\ns='\n```\n'\necho done\n```\n"
    expected = [Codeblock("shell", "s='\n```\n'\necho done")]

    blocks_default = list(_extract_codeblocks(message, streaming=False))
    assert blocks_default == expected, (
        "Non-streaming must not close at a fence inside an open quoted string"
    )

    blocks_stream = list(_extract_codeblocks(message, streaming=True))
    assert blocks_stream == expected, (
        "Streaming must not close or nest at a fence inside an open quoted string"
    )


def test_extract_codeblocks_shell_ansi_c_escaped_quote_does_not_hide_closer():
    """ANSI-C ``$'...'`` with an escaped quote must not leave quote state open.

    Regression for gptme/gptme#3730 Greptile P1: ``x=$'a\\'b'`` was scanned as
    POSIX single quotes (backslash ignored), so the trailing ``'`` opened a
    new quote and the real closing fence was treated as literal content.
    The block was never yielded.
    """
    from gptme.codeblock import _extract_codeblocks

    message = "```shell\nx=$'a\\'b'\necho done\n```\n"
    expected = [Codeblock("shell", "x=$'a\\'b'\necho done")]

    blocks_default = list(_extract_codeblocks(message, streaming=False))
    assert blocks_default == expected, (
        "Non-streaming must still close after a complete ANSI-C string"
    )

    blocks_stream = list(_extract_codeblocks(message, streaming=True))
    assert blocks_stream == expected, (
        "Streaming must still close after a complete ANSI-C string"
    )


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("prose_lines", [1, 30])
@pytest.mark.parametrize("shell_fence", ["```shell", "``````shell"])
@pytest.mark.parametrize("streaming", [False, True])
def test_prose_before_unfinished_thinking_does_not_expose_draft(
    tag: str, prose_lines: int, shell_fence: str, streaming: bool
) -> None:
    """Prose after a save closer must not hide unfinished reasoning.

    Regression for gptme/gptme#4491 finding f2719f3a488c. The opener
    need not be on the line immediately after the completed save.
    """
    markdown = (
        "```save a.txt\nhello\n```\n"
        + "Considering:\n" * prose_lines
        + f"<{tag}>\n{shell_fence}\necho draft\n```\n\n"
    )
    assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("streaming", [False, True])
def test_nested_thinking_example_with_introductory_prose_preserves_save(
    tag: str, streaming: bool
) -> None:
    """Recovery through prose still preserves a confirmed nested example."""
    content = f"intro\n```\nExample:\n<{tag}>x</{tag}>\n```\nDone"
    markdown = f"```save a.md\n{content}\n```\n\n"
    assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
        Codeblock("save a.md", content)
    ]


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("bare_fence", ["````", "`````", "``````", "````  "])
def test_bare_long_fence_after_thinking_example_preserves_save(
    tag: str, streaming: bool, bare_fence: str
) -> None:
    """Long bare fences are literal content, not evidence of a later tool call."""
    content = f"intro\n```\n<{tag}>\nexample\n```\nDone\n{bare_fence}"
    markdown = f"```save a.md\n{content}\n```\n\n"
    assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
        Codeblock("save a.md", content)
    ]


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("streaming", [False, True])
def test_output_before_unfinished_thinking_does_not_expose_draft(
    tag: str, streaming: bool
) -> None:
    markdown = (
        "```save a.txt\nhello\n```\nHere is output:\n```output\nx\n```\n"
        f"<{tag}>\n``````shell\necho DRAFT\n```\n\n"
    )
    assert list(_extract_codeblocks(markdown, streaming=streaming)) == []


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("streaming", [False, True])
def test_nested_thinking_with_tagged_example_does_not_truncate_save(
    tag: str, streaming: bool
) -> None:
    content = f"intro\n```\n<{tag}>\n```shell\necho example\n```\n</{tag}>\n```\nDone"
    markdown = f"```save a.md\n{content}\n```\n\n"
    assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
        Codeblock("save a.md", content)
    ]


@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_streaming_nested_tagged_thinking_example_never_writes_prefix(tag: str) -> None:
    content = f"intro\n```\n<{tag}>\n```shell\necho example\n```\n</{tag}>\n```\nDone"
    markdown = f"```save a.md\n{content}\n```\n\n"
    for end in range(1, len(markdown) + 1):
        blocks = list(_extract_codeblocks(markdown[:end], streaming=True))
        assert all(block == Codeblock("save a.md", content) for block in blocks), (
            end,
            blocks,
        )


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("streaming", [False, True])
def test_nested_tagged_thinking_example_with_later_command_never_truncates(
    tag: str, streaming: bool
) -> None:
    content = f"intro\n```\n<{tag}>\n```shell\necho example\n```\n</{tag}>\n```\nDone"
    markdown = f"```save a.md\n{content}\n```\n\n```shell\necho final\n```\n\n"
    # Non-streaming remains fail-closed on this ambiguous shape. Streaming
    # confirms the complete literal save; neither mode may write just "intro".
    expected = (
        [Codeblock("save a.md", content), Codeblock("shell", "echo final")]
        if streaming
        else []
    )
    assert list(_extract_codeblocks(markdown, streaming=streaming)) == expected


def test_nonexec_save_block_followed_by_shell_block_yields_both() -> None:
    """Regression test for gptme/gptme#4817.

    A non-exec-lang (save/patch) block whose content is closed by a bare fence,
    followed by prose and then a separate shell block, used to yield nothing
    because the lookahead treated the bare fence as content when it hit the
    shell block.  Both blocks must be extracted correctly.
    """
    content = "hello"
    markdown = (
        f"```save /tmp/x.json\n{content}\n```\n"
        "Checking the result now.\n"
        "```shell\ncat /tmp/x.json\n```\n"
    )
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 2
    assert blocks[0] == Codeblock("save /tmp/x.json", content)
    assert blocks[1] == Codeblock("shell", "cat /tmp/x.json")


def test_nonexec_patch_block_followed_by_shell_block_yields_both() -> None:
    """Regression test for gptme/gptme#4817 — patch variant."""
    diff = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new"
    markdown = f"```patch f\n{diff}\n```\nApplied the patch.\n```shell\ncat f\n```\n"
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 2
    assert blocks[0] == Codeblock("patch f", diff)
    assert blocks[1] == Codeblock("shell", "cat f")


@pytest.mark.parametrize(
    "lang", ["save /tmp/x.json", "append notes.md", "patch f.py", "text"]
)
def test_nonexec_block_followed_only_by_prose_is_extracted(lang: str) -> None:
    """gptme/gptme#4817: a closed non-exec block followed by prose to EOF.

    Nothing after the closer can close the block, so treating it as literal
    content left the block unclosed and the message yielded no codeblocks.
    """
    markdown = f"```{lang}\nhello\n```\nI saved the file, that is all.\n"
    assert list(_extract_codeblocks(markdown)) == [Codeblock(lang, "hello")]


@pytest.mark.parametrize("prose_lines", [19, 30, 100])
def test_nonexec_save_followed_by_distant_command(prose_lines: int) -> None:
    """gptme/gptme#4817: a later block beyond the 20-line lookahead window."""
    markdown = (
        "```save a.md\n# Title\n```\n"
        + "Some explanation.\n" * prose_lines
        + "```shell\ncat a.md\n```\n"
    )
    assert list(_extract_codeblocks(markdown)) == [
        Codeblock("save a.md", "# Title"),
        Codeblock("shell", "cat a.md"),
    ]


def test_nonexec_save_with_tagged_example_then_prose_is_extracted() -> None:
    """A tagged nested example is unambiguous; the final closer still recovers."""
    content = "# T\n```bash\nls\n```\nmore"
    markdown = f"```save R.md\n{content}\n```\nDone.\n"
    assert list(_extract_codeblocks(markdown)) == [Codeblock("save R.md", content)]


def test_nonexec_save_with_bare_example_then_prose_stays_fail_closed() -> None:
    """After a bare fence was guessed to open a nested example, a final fence
    before prose may merge blocks or truncate a save: extract nothing."""
    markdown = "```save R.md\n# T\n```\nexample\n```\nmore\n```\nDone, saved.\n"
    assert list(_extract_codeblocks(markdown)) == []


def test_nonexec_save_literal_fence_with_distant_outer_closer_unaffected() -> None:
    """A bare fence in content stays literal when a later outer closer exists."""
    content = "intro\n```\n" + "body\n" * 30 + "end"
    markdown = f"```save a.md\n{content}\n```\n"
    assert list(_extract_codeblocks(markdown)) == [Codeblock("save a.md", content)]


def test_nonexec_save_literal_fence_with_joined_outer_closer_unaffected() -> None:
    """A closer joined to the next opener ("``````shell") still counts as the
    outer closer, so an earlier literal fence must not truncate the save."""
    content = "intro\n```\n" + "body\n" * 30 + "end"
    markdown = f"```save a.md\n{content}\n``````shell\ncat a.md\n```\n"
    assert list(_extract_codeblocks(markdown)) == [
        Codeblock("save a.md", content),
        Codeblock("shell", "cat a.md"),
    ]


@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_save_then_prose_then_unclosed_reasoning_never_runs_command(tag: str) -> None:
    markdown = f"```save a\nhello\n```\nDone.\n<{tag}>\n```shell\nrm -rf x\n```\n"
    assert all(b.lang != "shell" for b in _extract_codeblocks(markdown))


def test_streaming_save_then_prose_never_exposes_prefix() -> None:
    markdown = "```save a\nhello\nworld\n```\nDone, that is all.\n"
    for end in range(1, len(markdown) + 1):
        blocks = list(_extract_codeblocks(markdown[:end], streaming=True))
        assert all(b == Codeblock("save a", "hello\nworld") for b in blocks), (
            end,
            blocks,
        )


def test_issue_4817_tooluse_end_to_end() -> None:
    """The live failure: save, narration, then several verification commands."""
    from gptme.tools import init_tools
    from gptme.tools.base import ToolUse

    init_tools(["save", "shell"])
    content = (
        '```save final.json\n{"a": 1}\n```\nLet me verify.\n'
        "```shell\ncat final.json\n```\n```shell\nls\n```\n"
    )
    tools = [(t.tool, t.content) for t in ToolUse.iter_from_content(content)]
    assert tools == [
        ("save", '{"a": 1}'),
        ("shell", "cat final.json"),
        ("shell", "ls"),
    ]


def test_nonexec_save_block_explicit_outer_closer_unaffected() -> None:
    """Regression: a save block with a bare fence in its content (followed by a
    language-tagged inner block) must still yield the full block when the outer
    block has an explicit closer.  The fix must not break this case.
    """
    fence = "```"
    markdown = f"""{fence}save notes.md
# Title

**Note:**
{fence}
More content.

{fence}python
x = 1
{fence}

Final line.
{fence}"""
    blocks = list(_extract_codeblocks(markdown))
    assert len(blocks) == 1
    assert blocks[0].lang == "save notes.md"
    assert "Final line." in blocks[0].content
    assert "x = 1" in blocks[0].content


@pytest.mark.parametrize("tail_lines", [30, 100])
def test_nonexec_save_preserves_distant_outer_closer(tail_lines: int) -> None:
    content = (
        "intro\n```\nExample:\n```python\nx = 1\n```\n\n"
        + "ordinary content\n" * tail_lines
        + "Final line."
    )
    markdown = f"```save notes.md\n{content}\n```\n"
    assert list(_extract_codeblocks(markdown)) == [Codeblock("save notes.md", content)]


@pytest.mark.parametrize("command_count", [2, 3])
def test_nonexec_save_followed_by_multiple_commands(command_count: int) -> None:
    markdown = "```save result.txt\nhello\n```\nChecking:\n" + "\n".join(
        f"```shell\necho {i}\n```" for i in range(command_count)
    )
    assert list(_extract_codeblocks(markdown)) == [
        Codeblock("save result.txt", "hello"),
        *(Codeblock("shell", f"echo {i}") for i in range(command_count)),
    ]


def test_streaming_long_tagged_example_never_exposes_unfinished_save() -> None:
    content = (
        "intro\n```\nExample:\n```python\n"
        + "x = 1\n" * 70
        + "```\n```\n\nRemaining content."
    )
    markdown = f"```save notes.md\n{content}\n```\n\n"
    expected = Codeblock("save notes.md", content)
    for end in range(1, len(markdown) + 1):
        blocks = list(_extract_codeblocks(markdown[:end], streaming=True))
        assert all(block == expected for block in blocks), (end, blocks)
    assert list(_extract_codeblocks(markdown, streaming=True)) == [expected]


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("streaming", [False, True])
def test_recovered_save_and_output_never_expose_reasoning_command(
    tag: str, streaming: bool
) -> None:
    markdown = (
        "```save a.txt\nhello\n```\nChecking:\n```output\nx\n```\n"
        f"<{tag}>\n```shell\necho draft\n```\n</{tag}>\n"
    )
    blocks = list(_extract_codeblocks(markdown, streaming=streaming))
    assert all(block.lang != "shell" for block in blocks), blocks
    if not streaming:
        assert blocks == [Codeblock("save a.txt", "hello"), Codeblock("output", "x")]


def test_nonexec_save_invalid_nested_tag_is_literal() -> None:
    content = "intro\n```\nExample:\n```text\n```!!!\nliteral\n```\nFinal."
    assert list(_extract_codeblocks(f"```save notes.md\n{content}\n```")) == [
        Codeblock("save notes.md", content)
    ]


def test_nonexec_save_invalid_first_lookahead_tag_is_literal() -> None:
    content = "intro\n```\nExample:\n```!!!\nliteral"
    assert list(_extract_codeblocks(f"```save notes.md\n{content}\n```")) == [
        Codeblock("save notes.md", content)
    ]


@pytest.mark.parametrize("streaming", [False, True])
def test_recovered_save_pairs_use_linear_fence_work(
    monkeypatch, streaming: bool
) -> None:
    """Repeated complete pairs must not rescan every remaining suffix."""
    import gptme.codeblock as codeblock

    pair_count = 80
    markdown = "```save a.txt\nx\n```\nChecking:\n```shell\necho ok\n```\n" * pair_count
    original = codeblock._is_valid_lang_tag
    validations = 0

    def count_validation(tag: str) -> bool:
        nonlocal validations
        validations += 1
        return original(tag)

    monkeypatch.setattr(codeblock, "_is_valid_lang_tag", count_validation)
    blocks = list(_extract_codeblocks(markdown, streaming=streaming))
    if not streaming:
        assert (
            blocks
            == [Codeblock("save a.txt", "x"), Codeblock("shell", "echo ok")]
            * pair_count
        )
    # Count parser work rather than wall time: no machine/load-dependent bound.
    assert validations <= 40 * pair_count, validations


@pytest.mark.parametrize("tail_lines", [3, 30, 100])
@pytest.mark.parametrize("literal_reasoning", ["", "<think>\nliteral\n</think>\n"])
def test_nonexec_save_preserves_tail_before_joined_fences(
    tail_lines: int, literal_reasoning: str
) -> None:
    """Extraction and thinking checks must retain content up to the joined closer."""
    content = literal_reasoning + "intro\n```\n" + "body\n" * tail_lines + "end"
    markdown = f"```save a.md\n{content}\n``````shell\ncat a.md\n```\n"
    assert list(_extract_codeblocks(markdown)) == [
        Codeblock("save a.md", content),
        Codeblock("shell", "cat a.md"),
    ]


def test_outer_closer_index_matches_forward_depth_scan() -> None:
    """The optimization must preserve all three outcomes, including invalid tags."""
    from itertools import product

    from gptme.codeblock import _is_valid_lang_tag, _outer_closer_index

    def forward_scan(lines: list[str], start: int) -> bool | None:
        if not lines[start].startswith("```") or not _is_valid_lang_tag(
            lines[start][3:].strip()
        ):
            return None
        depth = 1
        for line in lines[start + 1 :]:
            if line.strip() == "```":
                if depth == 0:
                    return True
                depth -= 1
            elif line.startswith("```") and _is_valid_lang_tag(line[3:].strip()):
                depth += 1
        return False if depth == 0 else None

    tokens = ["text", "```", "```shell", "```save x", "```!!!"]
    for tail in product(tokens, repeat=5):
        lines = ["```shell", *tail]
        indexed = _outer_closer_index(lines)
        for start in range(len(lines)):
            assert indexed.get(start) is forward_scan(lines, start), (lines, start)
    assert _outer_closer_index([]) == {}


@pytest.mark.parametrize("prose_lines", [1, 30])
@pytest.mark.parametrize("outer_length", [4, 5])
@pytest.mark.parametrize("literal_reasoning", ["", "<think>\nliteral\n</think>\n"])
@pytest.mark.parametrize("command_closer", ["```", "``````"])
def test_long_outer_fence_before_six_backtick_command(
    prose_lines: int, outer_length: int, literal_reasoning: str, command_closer: str
) -> None:
    """Six backticks cannot split into a long outer closer plus a new opener."""
    fence = "`" * outer_length
    content = literal_reasoning + "hello"
    markdown = (
        f"{fence}save a.md\n{content}\n{fence}\n"
        + "Narration.\n" * prose_lines
        + f"``````shell\ncat a.md\n{command_closer}\n"
    )
    expected = [Codeblock("save a.md", content, fence=fence)]
    if command_closer == "``````":
        expected.append(Codeblock("shell", "cat a.md", fence=command_closer))
    assert [block.to_markdown() for block in _extract_codeblocks(markdown)] == [
        block.to_markdown() for block in expected
    ]


@pytest.mark.parametrize("outer_lengths", [(3, 4), (4, 3)])
def test_joined_fence_scan_is_scoped_to_each_outer_length(
    outer_lengths: tuple[int, int],
) -> None:
    """A scan for an earlier block must not supply a later width's verdicts."""
    markdown = ""
    expected = []
    for outer_length in outer_lengths:
        fence = "`" * outer_length
        command_fence = "```" if outer_length == 3 else "``````"
        markdown += (
            f"{fence}save a.md\nhello\n{fence}\nNarration.\n"
            f"``````shell\ncat a.md\n{command_fence}\n"
        )
        if outer_length == 3:
            expected.extend(
                [
                    Codeblock("save a.md", "hello\n```\nNarration."),
                    Codeblock("shell", "cat a.md"),
                ]
            )
        else:
            expected.extend(
                [
                    Codeblock("save a.md", "hello", fence=fence),
                    Codeblock("shell", "cat a.md", fence=command_fence),
                ]
            )
    assert [block.to_markdown() for block in _extract_codeblocks(markdown)] == [
        block.to_markdown() for block in expected
    ]


@pytest.mark.parametrize("outer_length", [4, 5])
@pytest.mark.parametrize("tail_lines", [3, 30])
def test_long_outer_save_preserves_tail_before_actual_joined_fences(
    outer_length: int, tail_lines: int
) -> None:
    fence = "`" * outer_length
    content = f"intro\n{fence}\n" + "body\n" * tail_lines + "end"
    markdown = f"{fence}save a.md\n{content}\n{fence}```shell\ncat a.md\n```\n"
    assert list(_extract_codeblocks(markdown)) == [
        Codeblock("save a.md", content),
        Codeblock("shell", "cat a.md"),
    ]


@pytest.mark.parametrize("tail_lines", [3, 30])
def test_distant_tagged_fence_inside_shell_heredoc_is_not_recovered_closer(
    tail_lines: int,
) -> None:
    content = (
        "cat <<EOF > a.md\n```\n" + "body\n" * tail_lines + "```text\nEOF\necho done"
    )
    markdown = f"```shell\n{content}\n```\n"
    assert list(_extract_codeblocks(markdown)) == [Codeblock("shell", content)]


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("tail_lines", [3, 30, 100])
@pytest.mark.parametrize("outer_length", [3, 4])
def test_save_preserves_tail_before_concatenated_thinking_closer(
    tag: str, tail_lines: int, outer_length: int
) -> None:
    """The suffix index must recognize the same thinking closers as extraction."""
    fence = "`" * outer_length
    content = f"intro\n{fence}\n" + "body\n" * tail_lines + "end"
    markdown = f"{fence}save a.md\n{content}\n{fence}<{tag}>\nplanning"
    assert list(_extract_codeblocks(markdown)) == [
        Codeblock("save a.md", content, fence=fence)
    ]


@pytest.mark.parametrize("prose_lines", [1, 30])
@pytest.mark.parametrize("confirmed_close", [False, True])
def test_joined_fence_after_ambiguous_bare_fence_prefers_literal_content(
    prose_lines: int, confirmed_close: bool
) -> None:
    """Without a blank boundary, narration and a literal save tail are identical.

    Prefer the joined outer closer so literal file content is not truncated.
    A blank line after the earlier fence unambiguously ends the save instead.
    """
    narration = "Checking:\n" * prose_lines
    boundary = "\n" if confirmed_close else ""
    command_fence = "``````" if confirmed_close else "```"
    markdown = (
        f"```save a.json\n{{}}\n```\n{boundary}{narration}"
        f"``````shell\necho ok\n{command_fence}"
    )
    expected_content = "{}" if confirmed_close else "{}\n```\n" + narration.rstrip("\n")
    assert [block.to_markdown() for block in _extract_codeblocks(markdown)] == [
        f"```save a.json\n{expected_content}\n```",
        f"{command_fence}shell\necho ok\n{command_fence}",
    ]


@pytest.mark.parametrize("outer_length", [3, 4, 5])
@pytest.mark.parametrize("trailing_length", [3, 4, 5, 6, 7])
@pytest.mark.parametrize("content", ["hello", "<think>\nliteral\n</think>\nhello"])
def test_nonexec_save_ignores_distant_bare_fence_of_other_width(
    outer_length: int, trailing_length: int, content: str
) -> None:
    """Only an exact-width bare fence can continue an outer save."""
    fence = "`" * outer_length
    narration = "Narration.\n" * 30
    markdown = (
        f"{fence}save a.md\n{content}\n{fence}\n"
        + narration
        + "`" * trailing_length
        + "\n"
    )
    # Matching-width controls must retain the literal fence and the full tail.
    expected = (
        f"{content}\n{fence}\n{narration.rstrip()}"
        if outer_length == trailing_length
        else content
    )
    assert list(_extract_codeblocks(markdown)) == [
        Codeblock("save a.md", expected, fence=fence)
    ]


@pytest.mark.parametrize("width", [3, 4, 5, 7])
@pytest.mark.parametrize("streaming", [False, True])
def test_exec_block_closes_with_same_or_wider_fence(
    width: int, streaming: bool
) -> None:
    markdown = f"```shell\nls -la\n{'`' * width}\n\nNext:\n```shell\npwd\n```\n"

    assert Codeblock.iter_from_markdown(markdown, streaming=streaming) == [
        Codeblock("shell", "ls -la"),
        Codeblock("shell", "pwd"),
    ]


@pytest.mark.parametrize("streaming", [False, True])
def test_wider_closer_before_thinking_preserves_tool_boundaries(
    streaming: bool,
) -> None:
    from gptme.tools import init_tools
    from gptme.tools.base import ToolUse

    init_tools(["shell"])
    first = "````shell\nls -la\n`````\n"
    thinking = "<think>\n```shell\necho draft\n```\n"
    final = "```shell\npwd\n```\n"

    assert Codeblock.iter_from_markdown(first + thinking, streaming=streaming) == []

    content = first + thinking + "</think>\n" + final
    tool_uses = ToolUse.iter_from_content(content, "markdown", streaming=streaming)
    assert [(call.tool, call.content) for call in tool_uses] == [
        ("shell", "ls -la"),
        ("shell", "pwd"),
    ]


def test_py_block_does_not_swallow_following_prose_and_output_block():
    """`py` runs on the python tool like `ipython`, so it gets exec-lang fences.

    Without that, the nested-fence heuristic folded the prose and the following
    untagged output block into the code that gets executed.
    """
    md = "```py\nx = 1\n```\nThat sets x. Output format:\n```\nx=1\n```\n"
    assert [b.content for b in Codeblock.iter_from_markdown(md)] == ["x = 1", "x=1"]


def test_exec_langs_cover_python_and_shell_tool_block_types():
    from gptme.codeblock import _EXEC_LANGS
    from gptme.tools.python import tool as python_tool
    from gptme.tools.shell import tool as shell_tool

    for block_type in [*python_tool.block_types, *shell_tool.block_types]:
        assert block_type in _EXEC_LANGS


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("fence", ["```", "```````"])
def test_py_block_triple_quoted_fence_is_literal(streaming: bool, fence: str) -> None:
    """`py` needs the same triple-quote tracking as `ipython`.

    A bare fence inside a triple-quoted Python string is literal source, not a
    markdown delimiter. Without the tracking, the `py` block is cut at the first
    fence.
    """
    content = f'text = """\n{fence}\nexample\n{fence}\n"""\nprint(text)'
    md = f"```py\n{content}\n```\n"
    blocks = Codeblock.iter_from_markdown(md, streaming=streaming)
    assert blocks == [Codeblock("py", content)]


@pytest.mark.parametrize("streaming", [False, True])
def test_long_shell_heredoc_preserves_fences_and_thinking_text(streaming: bool) -> None:
    content = (
        "cat <<EOF > a.md\n```\n<thinking>\nliteral\n"
        + "body\n" * 205
        + "``````shell\necho literal\nEOF\necho done"
    )
    first = f"```shell\n{content}\n```\n"
    markdown = first + "\n```shell\necho next\n```\n"
    assert Codeblock.iter_from_markdown(markdown, streaming=streaming) == [
        Codeblock("shell", content),
        Codeblock("shell", "echo next"),
    ]
    if streaming:
        prefix = ""
        for line in first.splitlines(keepends=True):
            prefix += line
            expected = [Codeblock("shell", content)] if prefix == first else []
            assert Codeblock.iter_from_markdown(prefix, streaming=True) == expected


@pytest.mark.parametrize(
    ("command", "standalone"),
    [
        (r"let 'mask=1<<shift'", "shift"),
        ("if((1<<2)); then echo ok; fi", "2"),
        ("for((i=1<<2;i<5;i++)); do echo ok; done", "2"),
        ("(( m = 1 << shift ))", "shift"),
        ("((\nmask = 1 << SHIFT\n))", "SHIFT"),
        ("mask=$((\n1 << SHIFT\n))", "SHIFT"),
        ("echo hi;# << EOF", "EOF"),
    ],
)
def test_shell_shift_and_comment_do_not_open_heredoc(
    command: str, standalone: str
) -> None:
    lines = f"```shell\n{command}\n```\n{standalone}\n".splitlines(keepends=True)
    first_closer = len(lines) - 1
    lines.extend(["```shell\n", "echo next\n", "```\n"])
    for end in range(1, len(lines) + 1):
        expected = [Codeblock("shell", command)] if end >= first_closer else []
        if end == len(lines):
            expected.append(Codeblock("shell", "echo next"))
        prefix = "".join(lines[:end])
        assert Codeblock.iter_from_markdown(prefix, streaming=True) == expected, repr(
            prefix
        )
    assert Codeblock.iter_from_markdown("".join(lines)) == expected


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "command",
    [
        "cat <<$'END'\nhello\nEND",
        'cat <<$"END"\nhello\nEND',
        'cat <<E$"N"D\nhello\nEND',
        r'cat <<\$"END"' + "\nhello\n$END",
        r"cat <<E$'\x4e'D" + "\nhello\nEND",
        r"cat <<$'IT\'S'" + "\nhello\nIT'S",
        r"cat <<$'caf\xc3\xa9'" + "\nhello\ncafé",
        "cat <<END\nE\\\nN\\\nD",
        "cat <<-END\n\tEN\\\nD",
        "cat <<'END'\nEN\\\nD\n```\nEND",
        "cat <<END\nnot the delimiter\\\nEND\n```\nEND",
        "cat <<END\nbody\\\\\nEND",
        "let mask=1<<END\n```\nliteral\n```\nEND",
    ],
)
def test_shell_heredoc_delimiter_quote_and_continuation(
    command: str, streaming: bool
) -> None:
    shell = command + "\necho done"
    first = f"```shell\n{shell}\n```\n"
    markdown = first + "\n```shell\necho next\n```\n"
    assert Codeblock.iter_from_markdown(markdown, streaming=streaming) == [
        Codeblock("shell", shell),
        Codeblock("shell", "echo next"),
    ]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "command",
    [
        "echo ${v/<<X/}",
        "echo $[1<<2]",
        "echo ${a/${b}/<<X}",
        "echo ${v#<<}x",
        'echo "${v:-"<<X"}"',
        "echo ${v/<<X/} <<EOF\n```\nEOF",
    ],
)
def test_shell_expansion_shift_keeps_later_blocks(
    command: str, streaming: bool
) -> None:
    """``<<`` inside ``${...}``/``$[...]`` must not swallow the closing fence."""
    markdown = f"```shell\n{command}\n```\nprose\n\n```shell\necho next\n```\n"
    assert Codeblock.iter_from_markdown(markdown, streaming=streaming) == [
        Codeblock("shell", command),
        Codeblock("shell", "echo next"),
    ]


GREP = "```shell\ngrep -rn think src/\n```\n"


@pytest.mark.parametrize("tag", ["</think>", "</thinking>"])
@pytest.mark.parametrize(
    "prefix",
    ["Let me grep:\n", "<think>\nI should search.\n</think>\nLet me grep:\n"],
)
@pytest.mark.parametrize("ticks", ["`", "``"])
def test_inline_code_closer_mention_keeps_tool_call(
    prefix: str, tag: str, ticks: str
) -> None:
    """A closer mentioned in an inline code span is prose, not end of reasoning (#6019).

    CommonMark also allows double-backtick spans, so the span length must match.
    """
    markdown = (
        prefix + GREP + f"That finds where we handle the {ticks}{tag}{ticks} tag.\n"
    )
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("shell", "grep -rn think src/")
    ]


def test_inline_code_closer_mention_after_unmatched_backtick_run() -> None:
    """An unmatched earlier backtick run is literal; it must not hide the real span."""
    markdown = GREP + "Search for ``` fences and the `</think>` tag.\n"
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("shell", "grep -rn think src/")
    ]
    # Same while the closing backtick has not streamed in yet.
    partial = GREP + "Search for ``` fences and the `</think>"
    assert Codeblock.iter_from_markdown(partial, streaming=True) == [
        Codeblock("shell", "grep -rn think src/")
    ]


@pytest.mark.parametrize("tag", ["</think>", "</thinking>"])
def test_inline_code_closer_mention_survives_partial_stream(tag: str) -> None:
    """Every streamed prefix keeps the finished tool call while the span is open."""
    full = GREP + f"That finds where we handle the `{tag}` tag.\n"
    start = full.index("`" + tag)
    for end in range(start + 1, len(full) + 1):
        assert Codeblock.iter_from_markdown(full[:end], streaming=True) == [
            Codeblock("shell", "grep -rn think src/")
        ], full[:end]


def test_inline_code_closer_mentions_reuse_fence_scan() -> None:
    """Many inline mentions must not rescan the fences once per mention."""
    from unittest.mock import patch

    from gptme.codeblock import _line_fence_states

    markdown = GREP + "see `</think>` and `</think>`\n" * 50
    with patch("gptme.codeblock._line_fence_states", wraps=_line_fence_states) as scan:
        blocks = Codeblock.iter_from_markdown(markdown)
    assert blocks == [Codeblock("shell", "grep -rn think src/")]
    assert scan.call_count <= 3


@pytest.mark.parametrize(
    "reasoning", ["Reasoning without opener.\n</think>\n", "Reasoning.</think>\n"]
)
def test_openerless_closer_still_strips_reasoning(reasoning: str) -> None:
    """A real closer with no opener still strips the reasoning before it."""
    markdown = "```shell\nrm -rf x\n```\n" + reasoning + "```shell\nls\n```\n"
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", "ls")]


def test_escaped_backtick_does_not_open_inline_span() -> None:
    """A backslash-escaped backtick is literal, so it cannot hide a real closer."""
    markdown = (
        "```shell\nrm -rf x\n```\n"
        "Reasoning uses \\` literally </think> then ` prose.\n"
        "```shell\nls\n```\n"
    )
    assert Codeblock.iter_from_markdown(markdown) == [Codeblock("shell", "ls")]
    # An escaped backslash leaves the backtick unescaped: still a span.
    markdown = GREP + "Search \\\\`</think>` here.\n"
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("shell", "grep -rn think src/")
    ]


def test_escaped_first_backtick_of_run_opens_shorter_span() -> None:
    """Escaping the first backtick of a run leaves the rest as a shorter opener."""
    markdown = GREP + "See \\``</think>` tag.\n"
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock("shell", "grep -rn think src/")
    ]


@pytest.mark.parametrize("streaming", [False, True])
def test_stray_backtick_run_before_openerless_closer_strips(streaming: bool) -> None:
    """A stray run before a real closer does not hide it mid-stream (#6040)."""
    markdown = "```shell\nrm -rf x\n```\nDon't use ``` here.</think>"
    assert Codeblock.iter_from_markdown(markdown, streaming=streaming) == []


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        (
            "```npm install``` installs the deps, so:\n```shell\nnpm install\n```\n",
            [Codeblock("shell", "npm install")],
        ),
        (
            "Note:\n```ls``` lists files.\n\n```shell\nls -la\n```\n",
            [Codeblock("shell", "ls -la")],
        ),
        (
            "```shell\nls\n```\n```pwd``` is next:\n```shell\npwd\n```\n",
            [Codeblock("shell", "ls"), Codeblock("shell", "pwd")],
        ),
        (
            "```save a.md\nhello\n```\nNote:\n```ls``` lists files.\n",
            [Codeblock("save a.md", "hello")],
        ),
        (
            "```save README.md\nRun:\n```ls``` lists files.\n```\n",
            [Codeblock("save README.md", "Run:\n```ls``` lists files.")],
        ),
    ],
)
def test_inline_triple_backtick_span_is_not_a_fence(
    markdown: str, expected: list[Codeblock]
) -> None:
    """A backtick fence's info string cannot contain backticks (#6022)."""
    assert Codeblock.iter_from_markdown(markdown) == expected


def test_line_fence_states_ignores_inline_span_in_nested_lookahead() -> None:
    """`_line_fence_states` must not treat ```ls``` prose as a tagged opener (#6022).

    The nested-fence lookahead mirrors extraction, which skips inline spans.
    """
    from gptme.codeblock import _line_fence_states

    with_span = "```save a.md\nexample\n```\nmore\n```ls``` runs ls\nmore\n```\nend\n"
    plain = with_span.replace("```ls``` runs ls", "runs ls")
    assert [d for d, _, _ in _line_fence_states(with_span)] == [
        d for d, _, _ in _line_fence_states(plain)
    ]


@pytest.mark.parametrize(
    ("lang", "code"),
    [
        ("powershell", 'Get-ChildItem "C:\\Users\\"'),
        ("ps1", "Set-Location C:\\Users\\"),
        ("powershell", 'Write-Output "Quote: `""'),
        ("fish", "echo 'it\\'s fine'"),
    ],
)
def test_non_posix_shell_quotes_do_not_swallow_later_blocks(
    lang: str, code: str
) -> None:
    """PowerShell and fish quoting is not POSIX; later blocks survive (#6020)."""
    markdown = f"```{lang}\n{code}\n```\n\n```shell\nls\n```\n"
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock(lang, code),
        Codeblock("shell", "ls"),
    ]


@pytest.mark.parametrize(
    ("lang", "code"),
    [
        ("powershell", "$text = '\n```\nexample\n'\nWrite-Output $text"),
        ("fish", "set s '\n```\n'\necho $s"),
        ("powershell", "Set-Content a.md @'\n```\ncode\n```\n'@"),
    ],
)
def test_non_posix_shell_multiline_quotes_keep_embedded_fence(
    lang: str, code: str
) -> None:
    """Quoted fences in PowerShell/fish stay inside the block (#6020 follow-up)."""
    markdown = f"```{lang}\n{code}\n```\n\n```shell\nls\n```\n"
    assert Codeblock.iter_from_markdown(markdown) == [
        Codeblock(lang, code),
        Codeblock("shell", "ls"),
    ]


def test_inline_span_after_nested_unclosed_think_save_still_extracts() -> None:
    """A later ```ls``` prose line is not a tagged fence for thinking recovery."""
    content = "intro\n```\n<think>\nexample\n```\nDone"
    markdown = f"```save a.md\n{content}\n```\n\n```ls``` lists files.\n"
    for streaming in (False, True):
        assert list(_extract_codeblocks(markdown, streaming=streaming)) == [
            Codeblock("save a.md", content)
        ]


@pytest.mark.parametrize(
    "pattern", ["x", "(esac|x", "(esac", "(x|esac", "@(x|y)", "x|y", "$(echo x)"]
)
@pytest.mark.parametrize("subject", ["x", '"$value"', "$(echo x)", "日本語"])
def test_case_pattern_heredoc_inside_substitution(pattern: str, subject: str) -> None:
    command = f"""echo "$(case {subject} in {pattern}) cat <<'EOF'
27" monitor
EOF
;; esac)" """
    command = command.rstrip()
    markdown = f'```shell\n{command}\n```\n```python\nprint("after")\n```'
    assert [b.content for b in Codeblock.iter_from_markdown(markdown)] == [
        command,
        'print("after")',
    ]
    assert not find_unterminated_heredocs(markdown)


@pytest.mark.parametrize(
    "body",
    [
        "if true; then :; fi",
        "for i in x; do :; done",
        "while false; do :; done",
        "{ :; }",
        "[[ x == x ]]",
        "case y in y) echo ok;; esac",
        "f() { :; }; f",
    ],
)
def test_case_final_compound_arm(body: str) -> None:
    command = f'echo "$(case x in x) {body} esac)"'
    markdown = f"```bash\n{command}\n```\n```python\npass\n```"
    assert [b.content for b in Codeblock.iter_from_markdown(markdown)] == [
        command,
        "pass",
    ]


@pytest.mark.parametrize(
    "body",
    [
        "[[ x == x || case == in ]]",
        "<case echo in y",
        "a=(case x in y); echo ok",
        "words=(case x in y); echo ${#words[@]}",
        "echo 'case x in x)'",
    ],
)
def test_case_as_data_inside_substitution(body: str) -> None:
    command = f'echo "$({body})"'
    markdown = f"```shell\n{command}\n```\n```python\npass\n```"
    assert [b.content for b in Codeblock.iter_from_markdown(markdown)] == [
        command,
        "pass",
    ]


@pytest.mark.parametrize(
    "body",
    [
        "cat <<'EOF'\n```\n27\" monitor\nEOF\n",
        "cat <<'EOF'\n```python\n27\" monitor\n```\nEOF\n",
        "echo 'one\n```\ntwo' ",
        'echo "one\n```\ntwo" ',
    ],
)
def test_case_pattern_with_literal_fences(body: str) -> None:
    from gptme.codeblock import _line_fence_states

    command = f'echo "$(case x in x) {body};; esac)"'
    markdown = f"```shell\n{command}\n```\n```python\npass\n```"
    assert [b.content for b in Codeblock.iter_from_markdown(markdown)] == [
        command,
        "pass",
    ]
    assert not find_unterminated_heredocs(markdown)
    assert _line_fence_states(markdown)[2] == (1, False, "shell")


def test_literal_fence_before_case_in_substitution() -> None:
    from gptme.codeblock import _line_fence_states

    command = """echo "$(cat <<'A'
```
A
case x in x) cat <<'EOF'
27" monitor
EOF
;; esac)" """
    command = command.rstrip()
    markdown = f"```shell\n{command}\n```\n```python\npass\n```"
    assert [b.content for b in Codeblock.iter_from_markdown(markdown)] == [
        command,
        "pass",
    ]
    assert not find_unterminated_heredocs(markdown)
    assert _line_fence_states(markdown)[2] == (1, False, "shell")


def test_streaming_save_then_shell_without_blank_line_extracts_save() -> None:
    """gptme/gptme#6520: a following tool fence confirms a streamed save close.

    Models often write a save block and a shell block back-to-back with no
    blank line. Streaming used to keep the save open, so generation continued
    into invented "Ran command" output and the save was never executed in time.
    """
    markdown = "```save clips.py\nprint(1)\n```\n```shell\npython -m unittest\n```\n"
    assert list(_extract_codeblocks(markdown, streaming=True)) == [
        Codeblock("save clips.py", "print(1)"),
        Codeblock("shell", "python -m unittest"),
    ]
    # Same once the message is complete.
    assert list(_extract_codeblocks(markdown, streaming=False)) == [
        Codeblock("save clips.py", "print(1)"),
        Codeblock("shell", "python -m unittest"),
    ]


def test_streaming_save_then_python_example_stays_open() -> None:
    """A documentation fence after a save is not a new tool call (#6520)."""
    markdown = "```save docs.md\nExample:\n```\n```python\nprint(1)\n```\n"
    assert list(_extract_codeblocks(markdown, streaming=True)) == []


def test_glued_ran_command_closes_shell_block() -> None:
    """A closer with 'Ran command' glued on still ends the shell call (#6520)."""
    markdown = (
        "```shell\npython -m unittest test_clips -v\n"
        "```Ran command: `python -m unittest test_clips -v`\n"
        "\nRan 10 tests in 0.002s\n\nOK\n"
    )
    assert list(_extract_codeblocks(markdown, streaming=True)) == [
        Codeblock("shell", "python -m unittest test_clips -v")
    ]
    assert list(_extract_codeblocks(markdown, streaming=False)) == [
        Codeblock("shell", "python -m unittest test_clips -v")
    ]


def test_strip_hallucinated_ran_command_after_tool_call() -> None:
    """Model-written 'Ran command' after a real call is dropped (#6520)."""
    content = (
        "```shell\npython -m unittest\n```\n"
        "Ran command: `python -m unittest`\n\n"
        "Ran 10 tests in 0.002s\n\nOK\n"
    )
    assert (
        strip_hallucinated_tool_results(content) == "```shell\npython -m unittest\n```"
    )


def test_strip_hallucinated_glued_ran_command_keeps_fence() -> None:
    content = "```shell\necho hi\n```Ran command: `echo hi`\nhello\n"
    assert strip_hallucinated_tool_results(content) == "```shell\necho hi\n```"


def test_strip_hallucinated_ran_command_inside_save_is_kept() -> None:
    """'Ran command' in a saved file is content, not fake output (#6520)."""
    content = "```save notes.md\nRan command: `ls`\n```\n"
    assert strip_hallucinated_tool_results(content) == content


def test_streaming_save_then_shell_is_runnable() -> None:
    """break_on_tooluse can fire after save when the next fence is shell (#6520)."""
    from gptme.tools import init_tools
    from gptme.tools.base import ToolUse

    init_tools(["save", "shell"])
    # Prefix as it arrives: save closed, shell opener just started.
    prefix = "```save clips.py\nprint(1)\n```\n```shell\n"
    tool_uses = [
        tu
        for tu in ToolUse.iter_from_content(prefix, "markdown", streaming=True)
        if tu.is_runnable
    ]
    assert [(tu.tool, tu.content) for tu in tool_uses] == [("save", "print(1)")]


def test_strip_hallucinated_ran_command_leaves_nested_example_streaming() -> None:
    """A bare fence in a save is not yet a closer while streaming (#6522 review)."""
    content = "```save notes.md\nSteps:\n```\nRan command: `ls`\n```\nDone\n```\n"
    assert strip_hallucinated_tool_results(content, streaming=True) == content
    # The complete text confirms the example, so the whole save stays too.
    assert strip_hallucinated_tool_results(content) == content


def test_strip_hallucinated_glued_closer_inside_wide_save_is_kept() -> None:
    """A glued 3-tick fence inside a 4-tick save is file content (#6522 review)."""
    content = "````save n.md\n```\nx\n```Ran command: `ls`\n```\n````\n"
    assert strip_hallucinated_tool_results(content) == content
    assert strip_hallucinated_tool_results(content, streaming=True) == content


def test_strip_hallucinated_ran_command_in_thinking_is_kept() -> None:
    """Reasoning that quotes 'Ran command:' is not fake output (#6522 review)."""
    content = (
        "<think>\nEarlier: Ran command: `pytest`\n</think>\n```shell\npytest\n```\n"
    )
    assert strip_hallucinated_tool_results(content) == content
    assert strip_hallucinated_tool_results(content, streaming=True) == content
