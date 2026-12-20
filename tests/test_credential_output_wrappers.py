"""Wrapper and ANSI-C word handling in the credential-output guard."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "cmd",
    [
        # `VAR=value` operands after sudo/doas set the environment, not the
        # command, so the real command must still be inspected.
        "sudo FOO=1 printenv",
        "sudo FOO=1 bash -x script.sh",
        "echo env | sudo FOO=1 bash",
        # `$'...'` must be decoded before the words are inspected.
        "bash -c $'printenv'",
        "bash -c $'cd /tmp\\nprintenv'",
    ],
)
def test_wrapper_assignment_and_ansi_c_bypasses_are_denied(cmd: str) -> None:
    assert credential_output_reason(cmd)


def test_ansi_c_string_with_quote_stays_allowed() -> None:
    assert credential_output_reason("echo $'it\\'s fine'") is None
