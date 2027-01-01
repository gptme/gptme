"""Brace-delimited block resolution when the Python-oriented header scan miscounts (gptme#6160)."""

from __future__ import annotations

import pytest

from gptme.tools._hashline_blocks import resolve_block_end


@pytest.mark.parametrize(
    ("content", "end"),
    [
        # gptme#6160: lifetime apostrophes miscount the header's brackets.
        (
            "fn first<'a>(x: &'a str) -> &'a str {\n    let y = x;\n    y\n}\n\nfn main() {}\n",
            4,
        ),
        # gptme#6160: a `}` inside a `//` comment closes the count early.
        ("function f() {\n    // done }\n    return 1;\n}\nafter();\n", 4),
        # The fallback also follows `} else {` into the next clause.
        (
            "fn f<'a>(x: &'a str) {\n    a();\n} else {\n    b();\n}\nafter();\n",
            5,
        ),
        # ... including one with a trailing comment, whose body must not stay behind.
        (
            "if (ready) {\n    // done }\n    a();\n} else { // fallback\n    b();\n}\nafter();\n",
            6,
        ),
        # ... and a multi-line `} else if (` header.
        (
            "if (ready) {\n    // done }\n    a();\n} else if (\n    other\n) {\n    b();\n}\nafter();\n",
            8,
        ),
        # The header's own `}` was found by the scan: a same-indent `}` after it
        # closes an enclosing scope (unindented C++ namespace / extern "C").
        ("void f() {\n  x();\n}\n}\n", 3),
        # ... also when the closing brace follows a statement on its line.
        ("void f() {\n  work(); }\n}\n", 2),
        # ... or is followed by punctuation (`};`).
        ("struct S {\n  int x;\n};\n}\n", 3),
        # A `//` comment on the closing line must not open a phantom bracket.
        ("fn f<'a>(x: &'a str) {\n    use_x(x);\n} // (\nfn main() {}\n", 3),
        # A `}` inside a `/* */` comment is not the header's own closing brace.
        ("function f() {\n    /* } */\n    return 1;\n}\nafter();\n", 4),
        # `//` inside a string in a continuation header must not cut the line.
        (
            'if (ready) {\n    // done }\n    a();\n} else if (url.startsWith("https://")) {\n    b();\n}\nafter();\n',
            6,
        ),
        # A balanced `{ ... }` on a body line that the scan miscounts
        # (`'a>(&'` reads as a string) is not the header's closing brace.
        (
            "impl Foo {\n    fn get<'a>(&'a self) -> &'a str { self.s }\n    fn other() {}\n}\nafter();\n",
            4,
        ),
        # A `)` inside a single-quoted JS string in the `else if` header
        # must not close the clause early (greptile on gptme#6764).
        (
            "if (ready) {\n    // done }\n    a();\n} else if (s === 'done)') {\n    b();\n}\nafter();\n",
            6,
        ),
        # Paired lifetimes on a balanced one-line method (greptile on gptme#6764):
        # stripping `'a>(&'` would keep the `)` and read the line as the impl's end.
        (
            "impl Foo {\n    fn pair<'a>(&'a self) -> Pair<'a, 'a> { Pair(self.s, self.s) }\n    fn other() {}\n}\nafter();\n",
            4,
        ),
        # An inner block's closing line with a commented `}` is not the header's
        # own brace: the same-indent `}` below it must still be absorbed.
        (
            "void f() {\n  if (x) {\n    y();\n  } // done }\n  z();\n}\nafter();\n",
            6,
        ),
        # A trailing `//` comment on the header must not hide its `{`.
        ("fn f<'a>(x: &'a str) { // entry\n    use_x(x);\n}\nfn main() {}\n", 3),
        # `//` inside a single-quoted string in the header must not hide its `{`.
        (
            "if (url.startsWith('https://')) {\n  // done }\n  a();\n}\nafter();\n",
            4,
        ),
        # A bare `)` line from a Rust multi-line header lowers the count to 0 but
        # closes no brace: the `impl`'s own `}` is still part of the block.
        (
            "impl Foo {\n    fn get<'a>(\n        &'a self,\n    ) -> &'a str\n    {\n        self.s\n    }\n}\nafter();\n",
            8,
        ),
        # A `'{'` char literal is not a brace: the stray `}` below is not the header's.
        ("void f() {\n  char c = '{';\n}\n}\nafter();\n", 3),
        # gptme#6882: the first clause's `}` must not block the rescue in `else`.
        (
            "if (ready) {\n  a();\n}\nelse {\n  // done }\n  b();\n}\nafter();\n",
            7,
        ),
        # ... but a brace-less `else` opens nothing: the `}` below is the namespace's.
        ("if (ready) {\n  a();\n}\nelse\n  b();\n}\nafter();\n", 5),
        # gptme#6882: a `}` in a multi-line block comment is not counted.
        (
            "function f() {\n  /*\n   * returns }\n   */\n  return 1;\n}\nafter();\n",
            6,
        ),
        # A brace-less clause with a multi-line condition also opens nothing.
        ("if (ready) {\n  a();\n}\nelse if (\n  other\n)\n  b();\n}\nafter();\n", 7),
        # ... but one whose `{` follows the condition does.
        (
            "if (ready) {\n  a();\n}\nelse if (\n  other\n) {\n  // done }\n  b();\n}\nafter();\n",
            9,
        ),
        # A comment may open right after an operator.
        ("void f() {\n  int x =/*\n   * }\n   */ 1;\n}\nafter();\n", 5),
        # `/*` inside a string opens no comment, so the braces after it still count.
        ("function f() {\n  const s = 'a /*';\n}\n}\nafter();\n", 3),
        ("function f() {\n  const s = `a /*`;\n}\n}\nafter();\n", 3),
        # Nor does a shell glob.
        ("clean() {\n  rm -f build/*\n}\n}\n", 3),
        ("clean() {\n  rm -f ${dir}/*\n}\n}\n", 3),
        ("clean() {\n  rm -f /*\n}\n}\n", 3),
        # ... even when a later `*/` glob could close it (unindented, so the
        # indentation fallback cannot hide the miscount).
        ("list_root() {\nprintf '%s\\n' /*\n}\n}\nprintf '%s\\n' */\n", 3),
        # ... including a word ending in `}`, `~` or a digit (review of #6924).
        ("list_root() {\nrm -f ${dir}/*\n}\n}\nprintf '%s\\n' */\n", 3),
        ("list_root() {\nrm -f ~/*\n}\n}\nprintf '%s\\n' */\n", 3),
        ("list_root() {\nrm -f tmp1/*\n}\n}\nprintf '%s\\n' */\n", 3),
        # A multi-line comment after code still opens after `;` and spaces.
        ("void f() {\n  work(); /*\n   * }\n   */\n}\nafter();\n", 5),
        # ... and after an operator or a number, with spaces (review of #6924).
        ("void f() {\n  x = a + /*\n   * }\n   */ b;\n}\n}\n", 5),
        ("void f() {\n  int x = 1 /*\n   * }\n   */;\n}\nafter();\n", 5),
        ("void f() {\n  return /*\n   * }\n   */ 0;\n}\nafter();\n", 5),
        # A `//` comment ends at its own line, so the braces after it count.
        ("void f() {\n  work(); // done\n}\n}\n", 3),
        ("void f() {\n  work()/*\n   * }\n   */;\n}\nafter();\n", 5),
        # A bare rescued `}` does not end the statement before its `else`.
        ("if (ready) {\n  // done }\n  a();\n}\nelse {\n  b();\n}\nafter();\n", 7),
        # Code commented out at the header's indent does not end the block.
        (
            "void f() {\n/*\nif (x) {\n}\n}\n*/\n  g();\n}\nafter();\n",
            8,
        ),
        # ... but a doc comment after the closing `}` belongs to what follows.
        ("void f() {\n  g();\n}\n/*\n * doc\n */\nvoid h() {\n}\n", 3),
        ("fn f<'a>(x: &'a str) {\n  g();\n}\n/*\n * doc\n */\nfn h() {\n}\n", 3),
        # ... also when a brace in a quoted string upsets the brace count.
        (
            "function f() {\n  log('{ start');\n}\n/**\n * doc\n */\nfunction g() {\n}\n",
            3,
        ),
        # ... or when the header's `}` sits on a body line (`work(); }`).
        ("void f() {\n  work(); }\n/*\n * doc\n */\nvoid h() {\n}\n", 2),
    ],
)
def test_brace_block_survives_miscounted_header(content: str, end: int):
    assert resolve_block_end(content.splitlines(), 1) == end
