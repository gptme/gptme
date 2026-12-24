"""Server-derived fixtures for native tool-call JSON repair.

The server parses native ``@tool(call_id): {...}`` arguments with
``json_repair``; the webui parses them with strict ``JSON.parse``. Before any
client-side repair is attempted (gptme/gptme#6616, follow-up to #6580/#6604),
both sides need a shared, reproducible expectation of what the server actually
does with malformed arguments.

``tests/fixtures/native_json_repair.json`` is that expectation. It is consumed by
``webui/src/utils/__tests__/nativeJsonRepair.test.ts`` and regenerated from the
real parser with::

    uv run python tests/test_native_json_repair_fixtures.py --write

The test below fails if the committed file drifts from the server's output (for
example after a ``json_repair`` upgrade), so the webui never asserts against
stale values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from gptme.tools.base import ToolUse

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "native_json_repair.json"

# category:
#   valid      - strict JSON; the client must decode exactly what the server does.
#   repairable - malformed, and the server's result is the single obvious reading.
#   ambiguous  - malformed with several plausible readings (or no server call at
#                all); a client must preserve the raw text rather than guess.
#
# `json` is the exact argument text after the `(call_id):` header.
CASES: list[dict[str, str]] = [
    # --- valid -------------------------------------------------------------
    {"id": "valid_simple", "category": "valid", "json": '{"command":"ls"}'},
    {"id": "valid_empty_object", "category": "valid", "json": "{}"},
    {
        "id": "valid_nested",
        "category": "valid",
        "json": '{"a":{"b":[1,2,{"c":"d"}]},"e":[]}',
    },
    {
        "id": "valid_escapes",
        "category": "valid",
        "json": r'{"text":"say \"hi\" \\ back\nline"}',
    },
    {
        "id": "valid_escaped_quotes_backslashes",
        "category": "valid",
        "json": r'{"p":"C:\\dir\\\"q\""}',
    },
    # --- missing commas ----------------------------------------------------
    {
        "id": "missing_comma_spaced",
        "category": "repairable",
        "json": '{"a":"x" "b":"y"}',
    },
    {
        "id": "missing_comma_unspaced",
        "category": "repairable",
        "json": '{"a":"x""b":"y"}',
    },
    {
        "id": "missing_comma_newline",
        "category": "repairable",
        "json": '{"a":"x"\n"b":"y"}',
    },
    {
        "id": "missing_comma_after_number",
        "category": "repairable",
        "json": '{"a":1 "b":2}',
    },
    {
        "id": "missing_comma_nested_object",
        "category": "repairable",
        "json": '{"o":{"a":"x" "b":"y"},"z":1}',
    },
    {
        "id": "missing_comma_array_of_objects",
        "category": "repairable",
        "json": '{"items":[{"a":1} {"b":2}]}',
    },
    {
        "id": "missing_comma_array_spaced",
        "category": "repairable",
        "json": '{"items":["a" "b"]}',
    },
    {
        "id": "missing_comma_array_unspaced",
        "category": "repairable",
        "json": '{"items":["a""b"]}',
    },
    {
        "id": "missing_comma_nested_arrays",
        "category": "repairable",
        "json": '{"items":[["a" "b"],["c"]]}',
    },
    # --- trailing / stray commas ------------------------------------------
    {
        "id": "trailing_comma_object",
        "category": "repairable",
        "json": '{"a":"x","b":"y",}',
    },
    {
        "id": "trailing_comma_array",
        "category": "repairable",
        "json": '{"items":[1,2,]}',
    },
    {"id": "empty_array_comma", "category": "repairable", "json": '{"items":[,]}'},
    # --- control characters ------------------------------------------------
    {
        "id": "raw_newline_in_string",
        "category": "repairable",
        "json": '{"text":"line1\nline2"}',
    },
    {
        "id": "raw_tab_in_string",
        "category": "repairable",
        "json": '{"text":"a\tb"}',
    },
    {
        "id": "backslash_newline",
        "category": "repairable",
        "json": '{"text":"line1\\\nline2"}',
    },
    # --- non-JSON syntax the server tolerates ------------------------------
    {"id": "single_quotes", "category": "repairable", "json": "{'a':'x'}"},
    {"id": "unquoted_key", "category": "repairable", "json": '{a:"x"}'},
    {"id": "block_comment", "category": "repairable", "json": '{"a":1 /* c */}'},
    # --- ambiguous ---------------------------------------------------------
    {
        "id": "inner_quotes_unescaped",
        "category": "ambiguous",
        "json": '{"summary":"said "nearly exhausted" here"}',
    },
    {
        "id": "inner_quotes_in_array",
        "category": "ambiguous",
        "json": '{"items":["a "b" c","d"]}',
    },
    {
        "id": "inner_quotes_then_key",
        "category": "ambiguous",
        "json": '{"a":"he said "x", "b": "y"}',
    },
    {
        "id": "unterminated_string_before_key",
        "category": "ambiguous",
        "json": '{"a":"x, "b":"y"}',
    },
]

# Appended after every case so fixtures also prove the malformed call's extent
# does not swallow or corrupt the next call.
PREFIX = "Running it.\n"
SUFFIX = '\n@shell(call_2): {"command":"after"}'
TOOL = "shell"
CALL_ID = "call_1"


def message_text(case_json: str) -> str:
    return f"{PREFIX}@{TOOL}({CALL_ID}): {case_json}{SUFFIX}"


def server_calls(text: str) -> list[dict[str, object]]:
    """What the server actually executes for ``text`` (native tool format)."""
    return [
        {"tool": call.tool, "call_id": call.call_id, "kwargs": call.kwargs}
        for call in ToolUse.iter_from_content(text, tool_format_override="tool")
    ]


def build_fixture() -> dict[str, object]:
    cases = []
    for case in CASES:
        text = message_text(case["json"])
        cases.append({**case, "text": text, "server_calls": server_calls(text)})
    return {
        "_comment": "Generated by tests/test_native_json_repair_fixtures.py --write. "
        "server_calls is the real ToolUse.iter_from_content output.",
        "cases": cases,
    }


def render(fixture: dict[str, object]) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def test_fixture_matches_server_output():
    """The committed fixture is exactly what the server parser produces today."""
    assert FIXTURE_PATH.read_text() == render(build_fixture()), (
        "Server output drifted from tests/fixtures/native_json_repair.json; "
        "regenerate with `uv run python tests/test_native_json_repair_fixtures.py --write` "
        "and review the diff (the webui test consumes this file)."
    )


def test_case_ids_unique():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))


def test_categories_are_consistent_with_server_behavior():
    """valid cases round-trip through strict JSON; the rest never do."""
    for case in CASES:
        try:
            json.loads(case["json"])
            strict_ok = True
        except json.JSONDecodeError:
            strict_ok = False
        assert strict_ok == (case["category"] == "valid"), case["id"]


# An odd number of unescaped quotes leaves find_json_end() inside a string at the
# end of the message, so the server treats the call as still streaming and yields
# nothing (not even the call after it). The webui's brace scanner has the same
# quote-toggling rule and must report these as incomplete too.
SERVER_TREATS_AS_INCOMPLETE = {
    "inner_quotes_then_key",
    "unterminated_string_before_key",
}


def test_trailing_call_survives_unless_server_sees_incomplete_json():
    """A malformed first call must not hide the well-formed call after it."""
    for case in CASES:
        calls = server_calls(message_text(case["json"]))
        if case["id"] in SERVER_TREATS_AS_INCOMPLETE:
            assert calls == [], case["id"]
            continue
        assert [c["call_id"] for c in calls] == ["call_1", "call_2"], case["id"]
        assert calls[-1]["kwargs"] == {"command": "after"}, case["id"]


if __name__ == "__main__":
    if "--write" in sys.argv:
        FIXTURE_PATH.write_text(render(build_fixture()))
        print(f"wrote {FIXTURE_PATH}")
    else:
        print(__doc__)
