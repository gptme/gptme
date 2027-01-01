from collections.abc import Generator
from pathlib import Path

import pytest

from gptme.tools import shell as shell_module
from gptme.tools.shell import ShellSession

pytestmark = pytest.mark.slow


@pytest.fixture
def shell(tmp_path: Path) -> Generator[ShellSession, None, None]:
    session = ShellSession(cwd=str(tmp_path))
    session._skip_os_chdir = True
    yield session
    session.close()


@pytest.mark.parametrize("separator", ["\n", "; "])
@pytest.mark.parametrize(
    "check",
    [
        "[ ${PIPESTATUS[0]} -eq 0 ] && echo passed || echo failed",
        "if [[ ${PIPESTATUS[0]} -ne 0 ]]; then echo failed; fi",
        "rc=${PIPESTATUS[0]}; [ $rc -eq 1 ] && echo failed",
        "rc=${PIPESTATUS[0]}\n[ $rc -eq 1 ] && echo failed",
        "((PIPESTATUS[0])) && echo failed",
    ],
)
def test_a_check_of_pipestatus_sees_the_failure(
    shell: ShellSession, separator: str, check: str
) -> None:
    """gptme's DEBUG trap runs before these commands, unlike before ``echo``."""
    result = shell.run(f"(echo 1 error; exit 1) | tail -5{separator}{check}")
    assert result == (0, "1 error\nfailed", "")


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("! (exit 3)", "0 3"),
        ("if (exit 3); then :; fi", "0 3"),
        ("set -o pipefail\n! (exit 3) | true | true", "0 3 0 0"),
    ],
)
def test_a_success_keeps_the_failed_pipestatus(
    shell: ShellSession, statement: str, expected: str
) -> None:
    result = shell.run(f'{statement}\necho "$? ${{PIPESTATUS[*]}}"')
    assert result == (0, expected, "")


def test_a_failure_keeps_the_successful_pipestatus(shell: ShellSession) -> None:
    # A failed statement ends the call, so only the next one can look at it.
    assert shell.run("! true")[0] == 1
    assert shell.run('echo "$? ${PIPESTATUS[*]}"') == (0, "1 0", "")


def test_a_function_named_exit_does_not_change_pipestatus(shell: ShellSession) -> None:
    script = 'exit() { echo mine; }\nfalse | true\necho "${PIPESTATUS[*]}"'
    assert shell.run(script) == (0, "1 0", "")


def test_no_debug_trap_where_it_would_lose_pipestatus(
    shell: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shell_module, "_BASH_KEEPS_PIPESTATUS_IN_TRAPS", 9999)
    assert shell.run("trap -p DEBUG\n: ${PIPESTATUS[0]}") == (0, "", "")
    # Other calls keep it: it saves the state of a command that times out.
    assert "__gptme_trap_arg" in shell.run("trap -p DEBUG")[1]
