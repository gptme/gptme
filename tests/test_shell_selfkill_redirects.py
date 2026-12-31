"""The self-kill check reads the words after a redirect in mid-command."""

import pytest

from gptme.tools.shell_selfkill import find_self_kill


@pytest.fixture(autouse=True)
def fixed_protected_pids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gptme.tools.shell_selfkill.protected_pids", lambda: {1, 2})


@pytest.mark.parametrize(
    "redirect", ["2>/dev/null", "2>&1", "<&-", "2>&-", "2>&1<&-", ">log"]
)
@pytest.mark.parametrize(
    "command",
    [
        "kill {r} 1",
        "kill {r} -9 1",
        "kill -9 {r} 999999 1",
        "timeout {r} -k 1 5 kill 1",
        "true && kill {r} 1",
        "echo $(kill {r} 1)",
        "kill {r} {999999,1}",
        "echo `{r} kill 1`",
    ],
)
def test_pid_after_a_redirect_is_seen(command: str, redirect: str) -> None:
    assert find_self_kill(command.replace("{r}", redirect)) is not None


@pytest.mark.parametrize(
    "command",
    [
        "kill 999999 2>&1",
        "kill 2>&1 999999",
        "kill 2>/dev/null 999999",
        "kill 2>&- 999999",
        "kill -0 2>/dev/null 1",
        "echo 2>/dev/null kill 1",
        "kill 999999 2>/dev/null; echo 1",
        "kill 999999 2>/dev/null || echo 2>/dev/null 1",
    ],
)
def test_a_redirect_adds_no_target(command: str) -> None:
    assert find_self_kill(command) is None
