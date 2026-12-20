"""``sudo VAR=value cmd`` must be judged by ``cmd`` (gptme/gptme#6571)."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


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
        # doas takes no assignments, and neither does sudo after `--`: there a
        # word with a `=` is the command itself.
        "doas a=b/printenv",
        "doas ./a=b/env",
        "doas -u root a=b/env -0",
        "doas x=y/bash -x -c 'true $API_KEY'",
        "echo env | doas a=b/sh",
        "sudo -- a=b/printenv",
        "sudo FOO=1 -- a=b/printenv",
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
        "sudo FOO=1",
        "sudo FOO=1 -l",
        "sudo FOO=1 make install",
        "sudo FOO=1 env BAR=1 make",
        "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y jq",
        "sudo -E FOO=1 systemctl restart nginx",
        "sudo /opt/a=b/run --check",
        "sudo ~/a=b/run --check",
        "echo hi | sudo FOO=1 tee /tmp/x",
    ],
)
def test_harmless_command_behind_sudo_assignments_is_allowed(command: str) -> None:
    assert credential_output_reason(command) is None
