"""Where a ``PUT N*`` block ends in Rust, JavaScript and shell code."""

from pathlib import Path

import pytest

from gptme.tools._hashline_blocks import resolve_block_end
from gptme.tools._hashline_snapshot import store_snapshot
from gptme.tools.hashline_edit import execute_hashline_edit


@pytest.mark.parametrize(
    ("block", "after"),
    [
        pytest.param(
            "fn first<'a>(\n    x: &'a str,\n) -> &'a str {\n    x\n}",
            "fn main() {}",
            id="rust lifetime, header over several lines",
        ),
        pytest.param(
            "impl<'a, T> Parser<'a, T>\nwhere\n    T: Read + 'a,\n{\n"
            "    fn next(&mut self) -> char {\n        '{'\n    }\n}",
            "fn main() {}",
            id="rust where clause",
        ),
        pytest.param(
            "fn first() {\n    quote!(#a { #b })\n}",
            "#[allow(\n    dead_code,\n)]\nfn main() {}",
            id="rust attribute over several lines after the block",
        ),
        pytest.param(
            'fn first() {\n    panic!(\n        "want {{ \\\n         got {}", 1\n    )\n}',
            "fn main() {}",
            id="rust string over several lines",
        ),
        pytest.param(
            "fn first() {\n    /* } */\n    g();\n    /* old:\n    }\n    */\n    h();\n}",
            "fn main() {}",
            id="rust brace in a block comment",
        ),
        pytest.param(
            "fn first<'a>(\n    x: &'a str,\n) -> &'a str {\n    x\n}",
            "#![allow(dead_code)]",
            id="rust file with an inner attribute",
        ),
        pytest.param(
            "fn next<'a>(&'a self) -> Option<&'a str>;",
            "fn main() {}",
            id="rust signature without a body",
        ),
        pytest.param(
            "function first() {\n    // done }\nreturn 1;\n}",
            "function second() {}",
            id="brace in a comment, body not indented",
        ),
        pytest.param(
            "if (a) {\n  // don't stop {\n  b();\n} else {\n  // else\n  c();\n}",
            "after();",
            id="apostrophe and brace in a comment",
        ),
        # `//` is not a comment here; these passed before and must keep passing.
        pytest.param(
            "get() {\n  jq '[.[] | (.a // {}\n    | .b)]' <<< \"$1\"\n}",
            "# next\nput() {",
            id="jq alternative operator in a shell function",
        ),
        pytest.param(
            "url() {\n  { echo ${1//a/b}; }\n}",
            "put() {",
            id="shell substitution",
        ),
        pytest.param("x = {\n    'a': 7 // 2, }", "y = 1", id="python dict"),
        pytest.param(
            "x = a if b else {\n    'v': [n // 2 for n in xs]}",
            "y = 1",
            id="python dict after else",
        ),
        pytest.param(
            "yield from {\n    'v': [n // 2 for n in xs]}",
            "y = 1",
            id="python dict after yield from",
        ),
        pytest.param(
            "else {\n    // done }\nreturn 1;\n}", "after();", id="c else block"
        ),
        # `trait X {` is also PHP and Scala, where single quotes are strings.
        pytest.param(
            "trait Loggable {\n"
            "    function log() { $this->write('Saving user', ['id' => 1]); }\n"
            "    function tail() { return $x = 'a b' . ')'; }\n"
            "}",
            "class Next {}",
            id="php trait with single-quoted strings",
        ),
        pytest.param(
            "trait Named {\n    // done }\n    def name: Char = 'a'\n}",
            "object Next",
            id="scala trait with a brace in a comment",
        ),
        # A loop label after `break`/`continue` is a lifetime, not a string.
        pytest.param(
            "fn find(xs: &[u8]) {\n'outer: for x in xs {\n"
            "if *x > 3 { break 'outer; }\n}\n}",
            "fn main() {}",
            id="rust break with a loop label",
        ),
        pytest.param(
            "fn find(xs: &[u8]) {\n'outer: for x in xs {\n"
            "if *x > 3 { continue 'outer; }\n}\n}",
            "fn main() {}",
            id="rust continue with a loop label",
        ),
        # Rust raw strings: no escapes, quotes stay inside.
        pytest.param(
            'fn first() {\n    let sep = r"\\";\n    g();\n}',
            "fn main() {}",
            id="rust raw string holding a backslash",
        ),
        pytest.param(
            'fn first() {\n    let s = r#"say "hi" and }"#;\n    g();\n}',
            "fn main() {}",
            id="rust hashed raw string holding a quote and a brace",
        ),
        pytest.param(
            "impl Foo\n{\n    fn a(&'a self) -> &'a str { 'x' }\n}",
            "fn main() {}",
            id="rust impl with the body brace on its own line",
        ),
        # Rust has no `//` operator, so the comment starts right after the name.
        pytest.param(
            "fn first() {\n    let x = a// { not code\n    g();\n}",
            "fn main() {}",
            id="rust comment with no space before it",
        ),
        # A balanced brace in a const-generic expression does not open the body.
        pytest.param(
            "fn first<const N: usize>() -> [u8; {N}] {\n    [0; N]\n}",
            "fn main() {}",
            id="rust const-generic brace in the signature",
        ),
        pytest.param(
            "fn first<const N: usize>() -> [u8; {N}]\n{\n    [0; N]\n}",
            "fn main() {}",
            id="rust const-generic brace, body brace on its own line",
        ),
        pytest.param(
            "function first() {\n    if (a) { g(); }// done }\n}",
            "after();",
            id="c comment straight after the closing brace",
        ),
    ],
)
def test_quotes_and_comments_of_brace_languages(block: str, after: str):
    lines = f"{block}\n\n{after}\n".splitlines()
    assert resolve_block_end(lines, 1) == len(block.splitlines())


@pytest.mark.parametrize(
    "shebang",
    ["#!/usr/bin/env node", "#!/usr/bin/env -S node --experimental-strip-types"],
)
def test_shebang_of_a_c_style_language_is_not_a_hash_comment(shebang: str) -> None:
    """A Node script reads `//` as a comment even though it has a shebang."""
    block = "function first() {\n    // done }\nreturn 1;\n}"
    lines = f"{shebang}\n{block}\n\nfunction second() {{}}\n".splitlines()
    assert resolve_block_end(lines, 2) == len(block.splitlines()) + 1


def test_shell_shebang_still_marks_hash_comments() -> None:
    """A shell shebang keeps `//` as code, so a jq object does not end the block."""
    block = "#!/bin/bash\nget() {\n  jq '[.[] | (.a // {}\n    | .b)]' <<< \"$1\"\n}"
    lines = f"{block}\n\nput() {{\n".splitlines()
    assert resolve_block_end(lines, 2) == len(block.splitlines())


def test_rust_item_header_wins_over_a_hash_comment_line() -> None:
    """A `# ` line inside a Rust raw string does not turn off the Rust scanner."""
    block = 'fn first() {\n    let doc = r##"\n# heading }\n"##;\n    g();\n}'
    lines = f"{block}\n\nfn second() {{}}\n".splitlines()
    assert resolve_block_end(lines, 1) == len(block.splitlines())


@pytest.mark.parametrize(
    "item",
    [
        "fn main() {}",
        "fn f() -> u32 { 1 }",
        "impl Default for X {}",
        "fn first() {} /* outer /* inner */ tail */",
        "fn first() {} /* outer\n /* inner */ tail\n */",
    ],
)
@pytest.mark.parametrize("after", ["", "\nfn g() {\n    work();\n}\n"])
def test_put_one_line_rust_item_preserves_following_item(
    tmp_path: Path, item: str, after: str
) -> None:
    path = tmp_path / "one_line.rs"
    original = item + "\n" + after
    path.write_text(original)
    tag = store_snapshot(str(path.resolve()), original)
    edit = f"[{path.resolve()}#{tag}]\nPUT 1*:\n+fn replacement() {{}}\n"
    messages = [m.content for m in execute_hashline_edit(edit, [str(path)], None)]
    assert any("applied" in m for m in messages), messages
    assert path.read_text() == "fn replacement() {}\n" + after


@pytest.mark.parametrize("brace", ["{", "}"])
@pytest.mark.parametrize("multiline", [False, True])
def test_put_rust_item_with_nested_block_comment(
    tmp_path: Path, brace: str, multiline: bool
) -> None:
    comment = (
        f"/*\n    let x = 1; /* note */\n    if y {brace}\n*/"
        if multiline
        else f"/* outer /* note */ if y {brace} */"
    )
    item = f"fn first() {{\n    {comment}\n    work();\n}}\n"
    after = "\nfn second() {\n    keep();\n}\n"
    path = tmp_path / "nested.rs"
    original = item + after
    path.write_text(original)
    tag = store_snapshot(str(path.resolve()), original)
    edit = f"[{path.resolve()}#{tag}]\nPUT 1*:\n+fn replacement() {{}}\n"
    messages = [m.content for m in execute_hashline_edit(edit, [str(path)], None)]
    assert any("applied" in m for m in messages), messages
    assert path.read_text() == "fn replacement() {}\n" + after


@pytest.mark.parametrize("space", [" ", "  ", "\t"])
def test_put_python_conditional_dict_with_floor_division(
    tmp_path: Path, space: str
) -> None:
    original = f"x = a if b{space}else {{\n    'v': 7 // 2, }}\ny = 1\n"
    compile(original, "conditional.py", "exec")
    path = tmp_path / "conditional.py"
    path.write_text(original)
    tag = store_snapshot(str(path.resolve()), original)
    edit = f"[{path.resolve()}#{tag}]\nPUT 1*:\n+x = 0\n"
    messages = [m.content for m in execute_hashline_edit(edit, [str(path)], None)]
    assert any("applied" in m for m in messages), messages
    assert path.read_text() == "x = 0\ny = 1\n"


@pytest.mark.parametrize(
    "item",
    [
        "fn first() -> [u8;\n    4]\n    {\n        [0; 4]\n    }\n",
        "fn first() -> [u8; {\n    4\n}]\n{\n    [0; 4]\n}\n",
        "fn first() -> [u8; {\n    4\n}\n]\n{\n    [0; 4]\n}\n",
        "fn first() -> Wrapper<{\n    4\n}>\n{\n    Wrapper\n}\n",
        "fn first() -> bool { 1 < 2 }\n",
        "fn first() -> bool { 1 < 2 && 3 > 2 }\n",
        "fn first() -> Wrapper<{ 4 }> {\n    Wrapper\n}\n",
        "fn first<'a>(x: &'a str) -> Wrapper<{\n    4\n}>\nwhere\n    'a: 'a,\n{\n    Wrapper\n}\n",
        "fn first() {\n    let n = { 'outer: loop {\n        break 'outer 1;\n    } };\n    println!(\"{n}\");\n}\n",
        "fn first() {\n    let n = match true { _ => 'outer: loop {\n        break 'outer 1;\n    } };\n    println!(\"{n}\");\n}\n",
    ],
)
def test_put_rust_item_with_array_signature_or_inline_loop_label(
    tmp_path: Path, item: str
) -> None:
    after = "\nfn second() {}\n"
    original = item + after
    path = tmp_path / "item.rs"
    path.write_text(original)
    tag = store_snapshot(str(path.resolve()), original)
    edit = f"[{path.resolve()}#{tag}]\nPUT 1*:\n+fn replacement() {{}}\n"
    messages = [m.content for m in execute_hashline_edit(edit, [str(path)], None)]
    assert any("applied" in m for m in messages), messages
    assert path.read_text() == "fn replacement() {}\n" + after


def test_rust_signature_without_end_is_rejected():
    with pytest.raises(ValueError, match="unterminated"):
        resolve_block_end(["fn first<'a>(x: &'a str)", "where", "    T: 'a,"], 1)
