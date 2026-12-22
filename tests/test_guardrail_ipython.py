"""The ``ipython`` tool gets the same literal secret-path rules as ``shell``/``read``.

Nothing here executes code; the cells are only passed to the guardrail hooks.
"""

from pathlib import Path

import pytest

from gptme.hooks.guardrails import guardrail_hook
from gptme.tools.base import ToolUse


@pytest.fixture(autouse=True)
def _enforce(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")


@pytest.mark.parametrize(
    "code",
    [
        # gptme/gptme#6732 PoC
        'import os; print(open(os.path.expanduser("~/.ssh/id_rsa")).read())',
        "from pathlib import Path\nPath('~/.aws/credentials').expanduser().read_text()",
        "open('.env').read()",
        "!cat ~/.ssh/id_rsa",
        "x = 1\n  !cat .env",
    ],
)
def test_ipython_secret_path_is_blocked(code: str, tmp_path: Path) -> None:
    result = guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path)
    assert result is not None
    assert "guardrail" in (result.message or "").lower()


@pytest.mark.parametrize(
    "code",
    [
        "print('hello')",
        "open('README.md').read()",
        "%timeit sum(range(10))",
        "!ls -la",
        "print('see the .env.example template')",
        "def broken(:",  # SyntaxError: the cell cannot run
        "s = '''multi\nline ~/.ssh/id_rsa mention'''",
    ],
)
def test_ipython_ordinary_cells_are_allowed(code: str, tmp_path: Path) -> None:
    assert guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path) is None


def test_ipython_shadow_mode_does_not_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "shadow")
    code = "open('/home/user/.ssh/id_rsa').read()"
    assert guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path) is None
