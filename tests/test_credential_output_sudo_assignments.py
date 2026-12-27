"""``sudo VAR=value cmd`` must be judged by ``cmd`` (gptme/gptme#6571)."""

import shlex

import pytest

from gptme.guards._credential_output import (
    _BUDGET_REASON,
    _REASON,
    _UNKNOWN_OPTION,
    _wrapper_command_index,
    credential_output_reason,
)
from gptme.guards._credential_sudo import without_sudo_assignments
from gptme.tools.shell import _parse_bash


def _nested_sudo_shell(depth: int, inner: str = "make") -> str:
    """``depth`` nested ``sudo A=1 sh -c`` wrappers around ``inner``."""
    command = inner
    for _ in range(depth):
        command = "sudo A=1 sh -c " + shlex.quote(command)
    return command


@pytest.mark.parametrize(
    "command",
    [
        "sudo FOO=1 printenv",
        "sudo FOO=1 env",
        "sudo FOO=1 bash -x -c 'true $API_KEY'",
        "sudo -u root FOO=1 BAR=2 env",
        # sudo resumes option parsing after an assignment.
        "sudo FOO=1 -u root env",
        "echo env | sudo FOO=1 -s",
        "echo env | sudo FOO=1 bash",
        # sudo accepts any word with a `=`, not only shell identifiers.
        "sudo a-b=1 env",
        "sudo $'FOO=1' env",
        "sudo FOO=1 sudo BAR=1 env",
        "sudo FOO=1 nohup env",
        # An option's value can be `--`; it does not end sudo's options there.
        "sudo -p -- FOO=1 printenv",
        "sudo --prompt -- FOO=1 env",
        "sudo FOO=1 -p -- BAR=1 env",
        # Several assignments before options and a command must all be scanned.
        "sudo A=1 B=2 C=3 printenv",
        "sudo A=1 B=2 -u root C=3 env",
        "sudo A=1 B=2 --prompt -- C=3 printenv",
        "sudo A=1 B=2 $HOME/x=y/printenv API_KEY",
        # An option value and an expanded path stay in the reading they came from.
        "sudo -p 'Password=' FOO=1 printenv",
        "sudo FOO=1 $HOME/a=b/printenv API_KEY",
        # Empty quoted prefixes do not quote the expansion that follows them.
        "sudo FOO=1 ''$HOME/a=b/printenv API_KEY",
        'sudo FOO=1 ""$HOME/a=b/printenv API_KEY',
        "sudo FOO=1 ''${HOME}/a=b/printenv API_KEY",
        "sudo FOO=1 ''\"$HOME\"/a=b/printenv API_KEY",
        # doas takes no assignments, and neither does sudo after `--`: there a
        # word with a `=` is the command itself.
        "doas a=b/printenv",
        "doas ./a=b/env",
        "doas -u root a=b/env -0",
        "doas x=y/bash -x -c 'true $API_KEY'",
        "echo env | doas a=b/sh",
        "sudo -- a=b/printenv",
        "sudo FOO=1 -- a=b/printenv",
        # A quoted or escaped tilde stays literal, so sudo reads the word as an
        # assignment and runs the next word (`sudo '~/x=1' printenv`).
        "sudo '~/x=1' printenv",
        'sudo "~/x=1" printenv',
        "sudo \\~/x=1 printenv",
        "sudo '~/x=1' env",
        "sudo '$D/a=1' printenv",
        'sudo "\\$D/a=1" printenv',
        "sudo \\$D/a=1 printenv",
        # The shell expands these to absolute paths before sudo sees them.
        "sudo ~/a=b/printenv",
        "sudo $HOME/a=b/printenv",
        "sudo $DIR=b/printenv",
        "sudo {/tmp/a,x}=b/printenv",
        # A `/` in the value does not make the word a path.
        "sudo $'FOO=/x' env",
        "sudo ${UNSET}FOO=/x printenv",
        "sudo ./a=1 printenv",
        "sudo FOO=1 $HOME/a=b/printenv",
        "sudo FOO=1 $'BAR=/x' BAZ=1 env",
        "sudo </dev/null FOO=1 env",
        "sudo {fd}<&0 FOO=1 printenv",
        "sudo 0</dev/null FOO=1 env",
        "find . -exec sudo FOO=1 env \\;",
    ],
)
def test_command_behind_sudo_assignments_is_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # BSD auth type and login class take the next word as their value.
        "sudo -a passwd printenv",
        "sudo -c staff printenv",
        "sudo -Ec staff env",
        "sudo -c staff FOO=1 env",
        "echo env | sudo -a passwd -s",
        "doas -a passwd printenv",
        # Attached value: the next word is still the command.
        "sudo -apasswd printenv",
        "sudo -cstaff printenv",
        "doas -apasswd printenv",
    ],
)
def test_command_behind_auth_type_and_login_class_is_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "sudo FOO=1",
        "sudo FOO=1 -l",
        "sudo FOO=1 make install",
        "sudo FOO=1 env BAR=1 make",
        "sudo A=1 B=2 C=3 make install",
        "sudo A=1 B=2 -u root C=3 make install",
        "sudo A=1 B=2 C=3 env D=4 make",
        "sudo A=1 B=2 C=3 -l",
        # A standalone `--` ends sudo's options, even after several assignments:
        # `FOO=3` is then the command name, not another assignment.
        "sudo A=1 B=2 -- FOO=3 printenv",
        "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y jq",
        "sudo -E FOO=1 systemctl restart nginx",
        "sudo /opt/a=b/run --check",
        "sudo ~/a=b/run --check",
        "sudo FOO=1 ''$HOME/a=b/run build",
        'sudo FOO=1 ""$HOME/a=b/run build',
        "echo hi | sudo FOO=1 tee /tmp/x",
    ],
)
def test_harmless_command_behind_sudo_assignments_is_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # Stripping a `VAR=value` operand is an alternative reading of the same
        # command, not an extra nesting level: five `sudo A=1 sh -c` levels must
        # not exhaust the depth budget the way five plain `sh -c` levels do.
        _nested_sudo_shell(5),
        _nested_sudo_shell(7),
        # The depth cap allows eight nested shells; a sudo assignment at every
        # level costs one extra reading per level, not a doubling.
        _nested_sudo_shell(8),
        # Many sibling nested shells next to one sudo assignment must not trip
        # the reading budget (2 * N + 2 readings for N siblings).
        "sudo X=1 true; " + "; ".join("bash -c true" for _ in range(300)),
        # Each shell-expanded word after sudo is dropped one at a time, and that
        # recursion must not consume the budget either.
        "sudo " + " ".join(f"$D/{c}=1" for c in "abcdefghij") + " make",
    ],
)
def test_deep_sudo_assignment_chains_stay_within_the_depth_budget(
    command: str,
) -> None:
    assert credential_output_reason(command) is None


def test_depth_budget_still_refuses_deep_plain_nesting() -> None:
    command = "make"
    for _ in range(10):
        command = "sh -c " + shlex.quote(command)
    assert credential_output_reason(command) == _REASON


def test_ambiguous_expanded_operands_cannot_multiply_the_readings() -> None:
    """A crafted command must not make the guard read the same source forever.

    ``sh -c '<inner>'; sudo $D/a=1 ... true`` nests a K-way ambiguous sudo
    reading inside a shell at every level, so the readings multiply per level
    (30,744 readings / ~5s at K=10, levels=4 before the budget). The per-call
    budget refuses the pathological shape instead of stalling the guard.
    """
    command = "make"
    for _ in range(4):
        operands = " ".join(f"$D/a{i}=1" for i in range(10))
        command = "sh -c " + shlex.quote(command) + "; sudo " + operands + " true"
    assert credential_output_reason(command) == _BUDGET_REASON


@pytest.mark.parametrize(
    ("name", "args", "start", "expected"),
    [
        ("sudo", ["sudo", "A=1", "B=1", "-u", "root", "C=1", "env"], 1, 1),
        ("sudo", ["sudo", "A=1", "B=1", "-u", "root", "C=1", "env"], 3, 5),
        ("sudo", ["sudo", "A=1", "--", "env"], 2, 3),
        ("bwrap", ["bwrap", "--bind", "src", "dst", "--", "env"], 1, 5),
        ("sudo", ["sudo", "env"], -1, 0),
        ("bwrap", ["bwrap", "--unshare-all", "env"], 99, 3),
        ("sudo", ["sudo", "-l", "env"], 1, None),
        ("sudo", ["sudo", "--bogus", "env"], 1, _UNKNOWN_OPTION),
    ],
)
def test_command_index_can_start_at_a_word(
    name: str, args: list[str], start: int, expected: int | None
) -> None:
    assert _wrapper_command_index(name, args, start) == expected


def test_sudo_assignment_scan_reuses_the_word_list() -> None:
    """Many assignments must not copy the remaining words on every scan."""
    source = b"sudo A=1 B=1 -u root C=1 env"
    seen: list[tuple[list[str], int]] = []

    def command_index(name: str, args: list[str], start: int = 0) -> int | None:
        seen.append((args, start))
        return _wrapper_command_index(name, args, start)

    plain = without_sudo_assignments(_parse_bash(source), source, command_index)

    assert plain == b"sudo   -u root  env"
    assert [start for _, start in seen] == [1, 2, 3, 6]
    assert all(args is seen[0][0] for args, _ in seen)
