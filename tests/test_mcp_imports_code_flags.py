"""The sticky code operand of a load prompt belongs to a shell's ``-c`` alone."""

import pytest

from gptme.mcp.imports import _shown_args


@pytest.mark.parametrize(
    ("command", "args", "shown"),
    [
        # a code flag on another command covers only the argument behind it
        (
            "server",
            ["-c", "config.toml", "API_KEY=supersekrit"],
            ["-c", "config.toml", "API_KEY=***"],
        ),
        (
            "node",
            ["-r", "dotenv/config", "index.js", "PASSWORD=supersekrit"],
            ["-r", "dotenv/config", "index.js", "PASSWORD=***"],
        ),
        # a shell takes its own options before the operand of "-c"
        (
            "bash",
            ["-lc", "-x", "API_KEY=1 ./run.sh"],
            ["-lc", "-x", "API_KEY=1 ./run.sh"],
        ),
    ],
)
def test_sticky_code_operand_only_for_shell_c(
    command: str, args: list[str], shown: list[str]
):
    assert _shown_args(command, args) == shown
