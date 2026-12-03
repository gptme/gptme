"""Check the analyzer's internal classification without running shell code."""

import pytest

from gptme.hooks import _credential_output as policy


@pytest.mark.parametrize(
    ("statement", "incoming", "expected"),
    [
        ("shift", frozenset({"2"}), True),
        ("builtin shift 2", frozenset({"2"}), True),
        ("if true; then shift; fi", frozenset({"2"}), True),
        ("set -- item", frozenset({"2"}), True),
        ("command set item", frozenset({"2"}), True),
        ("set -o nounset item", frozenset({"2"}), True),
        ("shift", frozenset({"0"}), False),
        ("shift", frozenset(), False),
        ("set -e", frozenset({"2"}), False),
        ("set -o nounset", frozenset({"2"}), False),
        ("command -v shift", frozenset({"2"}), False),
        ("env shift", frozenset({"2"}), False),
        (": 'shift; set -- item'", frozenset({"2"}), False),
    ],
)
def test_positional_mutation_conservatively_classifies_argv(
    monkeypatch: pytest.MonkeyPatch,
    statement: str,
    incoming: frozenset[str],
    expected: bool,
) -> None:
    original = policy._command_reason
    observed: list[bool] = []

    def observe(
        words: list[str], depth: int, shell: str, piped: bool = False
    ) -> str | None:
        if words and words[0] == "observe":
            observed.extend(isinstance(word, policy._SecretWord) for word in words[1:])
        return original(words, depth, shell, piped)

    monkeypatch.setattr(policy, "_command_reason", observe)
    assert (
        policy.credential_output_reason(
            f'{statement}; observe "$1" "${{17}}" "$0" "${{#1}}" "${{1:+present}}"',
            _secret_positionals=incoming,
        )
        is None
    )
    assert observed == [expected, expected, "0" in incoming, False, False]
