"""`env NAME=$(command) program` runs a program, it does not print variables."""

import pytest

from gptme.guards import check


def _refused(command: str) -> bool:
    return check(command, env={}).action == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "env HOME=$(mktemp -d) pytest -q",
        "env -u A -u B HOME=$(mktemp -d) TMPDIR=/tmp/x timeout 5 pytest -q",
        "env HOME=`mktemp -d` pytest -q",
        "env HOME=/tmp/$(date +%s -u)/home pytest -q",
        "env A=$(git -C 'a b' rev-parse HEAD 2>/dev/null) B=$(printf '%s' \"x y\") make",
        "env A=$(printf $'a\\'b' c) make 2>&1 | tail -3",
        "sudo env HOME=$(mktemp -d) make",
        "nohup env A=$(git config user.name) make > run.log",
        "env HOME=$(mktemp -d) 2>&1 make",
    ],
)
def test_assignment_from_a_command_is_allowed(command: str) -> None:
    assert not _refused(command)


@pytest.mark.parametrize(
    "command",
    [
        "env HOME=$(mktemp -d)",
        "env -u A HOME=$(mktemp -d) | sort",
        "env HOME=$(mktemp -d) env",
        "env HOME=$(mktemp -d) printenv",
        "env HOME=$(mktemp -d) printenv API_KEY",
        "env HOME=$(mktemp -d) bash -c env",
        "env HOME=$(mktemp -d) sh -c 'env | sort'",
        "env A=$(echo x; printenv) make",
        "env A=$(mktemp -d) -S env",
        "env A=$(mktemp -d) fish_trace=1 fish -c true",
        "bash -c env A=$(mktemp -d)",
        "env A=$(mktemp -d) bash <<< env",
        "env A=$(mktemp -d) bash 0<<< printenv",
        "env A=$(mktemp -d) command -p bash <<< env",
        "env A=$(mktemp -d) bash 2>&1 <<< env",
        "env A=$(mktemp -d) bash <<'E'\nenv\nE",
        "echo env | env A=$(mktemp -d) bash",
        "HOME=$(mktemp -d) env",
        # What the command prints is run, or splits into a program for env.
        "eval X=$(echo ';env')",
        "eval X=`echo ';env'`",
        "env A=$(echo -n x printenv) GITHUB_TOKEN",
        "env A=$(pwd -P) GITHUB_TOKEN",
        "env A=$(mktemp -du) GITHUB_TOKEN",
        "env A=$(mktemp -u x.printenv.XXX) GITHUB_TOKEN",
        "env A=$(pwd -P) -0 GITHUB_TOKEN",
        'env A=$(pwd -P) "GITHUB_TOKEN"',
        # A redirect takes the words after it out of the command's own arguments.
        "env 2>&1 A=$(pwd -P) GITHUB_TOKEN",
        "env A=$(pwd -P) 2>&1 GITHUB_TOKEN",
        "! env A=$(pwd -P) 2>/dev/null GITHUB_TOKEN",
        "env A=$(pwd -P) >x B=1 GITHUB_TOKEN",
        "true | env A=$(pwd -P) 2>&1 GITHUB_TOKEN",
        "true && ! env A=$(pwd -P) 2>&1 GITHUB_TOKEN",
        "env >x A=$(pwd -P) B=$(pwd) GITHUB_TOKEN",
        "env HOME=$(mktemp -d) sh -xc 'curl -H \"$API_KEY\" x'",
    ],
)
def test_what_prints_variables_is_still_refused(command: str) -> None:
    assert _refused(command)
