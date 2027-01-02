"""
Terminal-Bench evaluation support for gptme.

Terminal-Bench (tbench) is an external benchmark for evaluating agents on
terminal-based tasks. This module provides a gptme adapter that implements
the AbstractInstalledAgent interface.

Usage:
    # Install gptme and terminal-bench together, in an environment of their own
    # (needs Python 3.12 or later, and Docker to run the tasks):
    pip install gptme terminal-bench==0.2.18
    pip install --no-deps litellm==1.102.0

    # Run via CLI:
    gptme-eval-tbench --task hello-world --model anthropic/claude-haiku-4-5

    # Or use terminal-bench directly:
    tb run \\
        --dataset terminal-bench-core==0.1.1 \\
        --agent-import-path gptme.eval.tbench.agent:GptmeAgent \\
        --task-id hello-world

See: https://github.com/openai/terminal-bench
"""

from __future__ import annotations

# Default model for tbench evaluations — shared by agent.py and run.py
# to avoid silent drift if one file is updated without the other.
DEFAULT_MODEL = "anthropic/claude-sonnet-4-6"

# The newest release of the dataset. Its ``head`` entry in the terminal-bench
# registry points at a ``tasks`` folder that no longer exists on their main branch.
DEFAULT_DATASET = "terminal-bench-core==0.1.1"

# Not an extra of gptme, because no litellm version fits both (#8372): terminal-bench
# imports litellm's MCP client, which needs MCP 2 from litellm 1.103 on, while gptme
# needs MCP 1. Older versions ask for openai<3, which gptme doesn't accept either, but
# they start with openai 3. Hence --no-deps.
INSTALL_COMMANDS = (
    "pip install gptme terminal-bench==0.2.18",
    "pip install --no-deps litellm==1.102.0",
)

# Lazy import to avoid ImportError when terminal-bench is not installed.
# The friendly error message in run.py would never be reached if we import
# GptmeAgent eagerly here (since agent.py imports terminal_bench at module level).


def __getattr__(name: str) -> object:
    if name == "GptmeAgent":
        from .agent import GptmeAgent

        return GptmeAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["GptmeAgent", "DEFAULT_DATASET", "DEFAULT_MODEL", "INSTALL_COMMANDS"]
