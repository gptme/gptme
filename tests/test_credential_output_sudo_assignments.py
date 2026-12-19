"""``sudo VAR=value cmd`` must be judged by ``cmd`` (gptme/gptme#6571)."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "command",
    [
        "sudo FOO=1 printenv",
        "sudo FOO=1 env",
        "sudo FOO=1 bash -x -c 'true $API_KEY'",
        "doas FOO=1 printenv",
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
        "echo hi | sudo FOO=1 tee /tmp/x",
    ],
)
def test_harmless_command_behind_sudo_assignments_is_allowed(command: str) -> None:
    assert credential_output_reason(command) is None
