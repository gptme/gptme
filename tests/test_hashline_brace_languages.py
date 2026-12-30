"""Where a ``PUT N*`` block ends in Rust, JavaScript and shell code."""

import pytest

from gptme.tools.hashline_edit import _resolve_block_end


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
    ],
)
def test_quotes_and_comments_of_brace_languages(block: str, after: str):
    lines = f"{block}\n\n{after}\n".splitlines()
    assert _resolve_block_end(lines, 1) == len(block.splitlines())


def test_rust_signature_without_end_is_rejected():
    with pytest.raises(ValueError, match="unterminated"):
        _resolve_block_end(["fn first<'a>(x: &'a str)", "where", "    T: 'a,"], 1)
