"""Equivalence and regression tests for shell output redaction and shortening."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from gptme.tools.shell import _shorten_stdout
from gptme.util.redact import redact_secret_values_from_output

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("secret_line", "expected_present"),
    [
        (
            "GITHUB_TOKEN=ghp_1234567890abcdef1234567890abcdef",
            "GITHUB_TOKEN=[REDACTED]",
        ),
        ("  api_key: sk-proj-abcdefghijklmnopqrstuvwxyz1234", "api_key: [REDACTED]"),
        ("  password: 'mySuperSecretPassword123456'", "password: [REDACTED]"),
        ("  passwd: 'mySuperSecretPassword123456'", "passwd: [REDACTED]"),
        ("  credential: 'mySuperSecretPassword123456'", "credential: [REDACTED]"),
        (
            "curl -H 'X-Api-Key: sk-ant-abcdefghijklmnopqrstuv1234' https://example.com",
            "[REDACTED]",
        ),
        (
            "connecting to postgres://admin:s3cr3tPass99@db.internal:5432/app",
            "postgres://admin:[REDACTED]@db.internal:5432/app",
        ),
        ("leaked ghp_1234567890abcdef1234567890abcdef here", "[REDACTED]"),
        ("leaked gho_1234567890abcdef1234567890abcdef here", "[REDACTED]"),
        ("leaked github_pat_1234567890abcdef1234567890 here", "[REDACTED]"),
        ("leaked sk-1234567890abcdef1234567890 here", "[REDACTED]"),
        ("leaked xoxb-1234567890-abcdef here", "[REDACTED]"),
        ("leaked AKIAIOSFODNN7EXAMPLE here", "[REDACTED]"),
        ("leaked ASIAIOSFODNN7EXAMPLE here", "[REDACTED]"),
        ("leaked glpat-1234567890abcdef1234 here", "[REDACTED]"),
        ("leaked AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe here", "[REDACTED]"),
        ("leaked ya29.a0AfH6SMBx1234567890abcdef here", "[REDACTED]"),
        ("leaked npm_1234567890abcdef1234567890abcdef here", "[REDACTED]"),
        ("leaked dckr_pat_1234567890abcdef1234 here", "[REDACTED]"),
        ("leaked sk_live_1234567890abcdef1234 here", "[REDACTED]"),
        ("leaked rk_test_1234567890abcdef1234 here", "[REDACTED]"),
        ("leaked pplx-1234567890abcdef1234 here", "[REDACTED]"),
        (
            "leaked eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U here",
            "[REDACTED]",
        ),
    ],
)
def test_redact_output_prescan_catches_all_secret_shapes(
    secret_line: str, expected_present: str
) -> None:
    """Every secret shape is still redacted when embedded in clean log lines."""
    content = f"normal line 1\n{secret_line}\nnormal line 2\n"
    redacted, count = redact_secret_values_from_output(content, live_literals=[])
    assert count == 1
    assert expected_present in redacted
    assert "normal line 1\n" in redacted
    assert "\nnormal line 2\n" in redacted


def test_redact_output_clean_fast_path() -> None:
    content = "tests/test_a.py::test_1 PASSED\ntests/test_b.py::test_2 PASSED\n"
    redacted, count = redact_secret_values_from_output(content, live_literals=[])
    assert count == 0
    assert redacted == content


def test_shorten_stdout_skips_tokenizer_for_small_output(tmp_path: Path) -> None:
    """Small outputs that cannot exceed pre_tokens + post_tokens skip tiktoken."""
    small = "hello world\n" * 5
    with patch("gptme.tools.shell.get_tokenizer") as mock_get_tok:
        out = _shorten_stdout(
            small, pre_tokens=2000, post_tokens=2000, logdir=tmp_path, cmd="echo hi"
        )
    assert out == small
    mock_get_tok.assert_not_called()


def test_shorten_stdout_encodes_large_output_once(tmp_path: Path) -> None:
    """Large output truncation reuses len(tokens) instead of re-tokenizing stdout."""
    large = "\n".join(f"line {i}: some realistic shell output text" for i in range(600))
    recorded: list[dict[str, object]] = []

    def fake_record(**kwargs: object) -> None:
        recorded.append(kwargs)

    from gptme.util.tokens import get_tokenizer

    real_tok = get_tokenizer("gpt-4")
    assert real_tok is not None
    expected_orig_tokens = len(real_tok.encode(large, disallowed_special=[]))

    with (
        patch("gptme.tools.shell.record_context_savings", side_effect=fake_record),
        patch(
            "gptme.tools.shell.len_tokens",
            wraps=__import__("gptme.util.tokens", fromlist=["len_tokens"]).len_tokens,
        ) as mock_len_tokens,
    ):
        result = _shorten_stdout(
            large, pre_tokens=100, post_tokens=100, logdir=tmp_path, cmd="pytest"
        )

    assert "output truncated" in result
    assert len(recorded) == 1
    assert recorded[0]["original_tokens"] == expected_orig_tokens
    # len_tokens should only be called for the shortened `result`, not `large`
    called_texts = [call.args[0] for call in mock_len_tokens.call_args_list]
    assert large not in called_texts
    assert result in called_texts
