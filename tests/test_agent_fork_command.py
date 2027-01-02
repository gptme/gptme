"""Tests for allowlisted agent fork-script execution.

PUT /api/v2/agents and gptme-agent create must not execute a caller-supplied
command string. Only a relative ./scripts/*.sh from the cloned template is
run, as argv [script, dest_path, agent_name].
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.agent import workspace
from gptme.agent.workspace import (
    DEFAULT_FORK_SCRIPT,
    DestinationExistsError,
    PartialCreateError,
    WorkspaceError,
    create_workspace_from_template,
    detect_workspaces,
    parse_fork_script,
)

# Agent creation commits for real; the developer's signing settings must not
# decide whether those commits work.
pytestmark = pytest.mark.usefixtures("git_signing_off")


@pytest.mark.parametrize(
    "command",
    [
        DEFAULT_FORK_SCRIPT,
        "./scripts/fork.sh {path} {name}",
        "./scripts/fork.sh {name} {path}",
        "scripts/fork.sh",
        "./scripts/custom-setup.sh",
    ],
)
def test_parse_fork_script_allows_template_scripts(command: str):
    script = parse_fork_script(command)
    assert script.endswith(".sh")
    assert "scripts/" in script.replace("\\", "/")


@pytest.mark.parametrize(
    "command",
    [
        "bash -c 'touch pwned'",
        "echo fork",
        "/bin/bash",
        "./scripts/../evil.sh",
        "python3 -c 'print(1)'",
        "scripts/fork.sh; id",
        "",
        "   ",
    ],
)
def test_parse_fork_script_rejects_arbitrary_commands(command: str):
    with pytest.raises(WorkspaceError, match="fork_command must be a relative script"):
        parse_fork_script(command)


@pytest.mark.parametrize(
    "command",
    [
        "./scripts/custom.sh --flag value",
        "./scripts/fork.sh /tmp/agent bob",
        "./scripts/fork.sh {path}",
        "./scripts/fork.sh {path} {name} --force",
        "./scripts/fork.sh {path} {name} {path}",
        "./scripts/fork.sh {path} {path}",
    ],
)
def test_parse_fork_script_rejects_unsupported_extra_tokens(command: str):
    with pytest.raises(WorkspaceError, match="extra arguments are not supported"):
        parse_fork_script(command)


def test_create_workspace_rejects_bash_c_before_clone(tmp_path: Path):
    dest = tmp_path / "new-agent"
    with (
        patch("gptme.agent.workspace.subprocess.run") as mock_run,
        pytest.raises(WorkspaceError, match="fork_command must be a relative script"),
    ):
        create_workspace_from_template(
            dest,
            "test-agent",
            fork_command="bash -c 'touch pwned'",
        )
    mock_run.assert_not_called()
    assert not dest.exists()


def test_create_workspace_runs_default_fork_script_as_argv(tmp_path: Path):
    dest = tmp_path / "new-agent"
    recorded: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        recorded.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "clone":
            clone_dir = Path(cmd[-1])
            script = clone_dir / "scripts" / "fork.sh"
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text("#!/bin/sh\n")
            script.chmod(0o755)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    with (
        patch("gptme.agent.workspace.subprocess.run", side_effect=fake_run),
        patch("gptme.agent.workspace._merge_project_config"),
    ):
        create_workspace_from_template(
            dest,
            "test-agent",
            fork_command="./scripts/fork.sh {path} {name}",
        )

    fork_calls = [cmd for cmd in recorded if str(cmd[0]).endswith("/scripts/fork.sh")]
    assert len(fork_calls) == 1
    argv = fork_calls[0]
    assert argv[1] == str(dest)
    assert argv[2] == "test-agent"
    # not in the system's temp folder, where a noexec mount would refuse to run it
    assert Path(argv[0]).parents[3] == dest.parent


def test_a_create_in_progress_is_not_listed_as_an_agent(tmp_path: Path):
    """Nor is the clone of one that was killed: both look the same on disk."""
    listed: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        if cmd[1] == "clone":
            (Path(cmd[-1]) / "gptme.toml").write_text('[agent]\nname = "template"\n')
            listed.append([w.name for w in detect_workspaces([tmp_path])])
        return subprocess.CompletedProcess(cmd, int(cmd[1] != "clone"), b"", b"")

    with (
        patch("gptme.agent.workspace.subprocess.run", side_effect=fake_run),
        pytest.raises(WorkspaceError, match="submodules"),
    ):
        create_workspace_from_template(tmp_path / "new-agent", "test-agent")
    assert listed == [[]]


@pytest.mark.parametrize("fork_command", [DEFAULT_FORK_SCRIPT, None])
def test_create_workspace_keeps_a_destination_made_during_the_clone(
    tmp_path: Path, fork_command: str | None
):
    """Another create for the same path can finish while this one still clones."""
    dest = tmp_path / "new-agent"

    def fake_run(cmd, **kwargs):
        if cmd[1] == "clone":
            script = Path(cmd[-1]) / "scripts" / "fork.sh"
            script.parent.mkdir(parents=True)
            script.touch()
            dest.mkdir()
            (dest / "NAME").write_text("theirs")
        failed = str(cmd[0]).endswith("fork.sh")
        return subprocess.CompletedProcess(cmd, int(failed), b"", b"")

    with (
        patch("gptme.agent.workspace.subprocess.run", side_effect=fake_run),
        pytest.raises(WorkspaceError, match="Destination path already exists"),
    ):
        create_workspace_from_template(dest, "test-agent", fork_command=fork_command)

    assert [p.name for p in dest.iterdir()] == ["NAME"]
    assert (dest / "NAME").read_text() == "theirs"


@pytest.mark.parametrize("fork_command", [DEFAULT_FORK_SCRIPT, None])
def test_create_workspace_claims_the_destination_before_writing(
    tmp_path: Path, fork_command: str | None
):
    """Of two creates that finish cloning together, only one gets the path."""
    dest = tmp_path / "parent" / "new-agent"
    second_error: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd[1] == "clone":
            script = Path(cmd[-1]) / "scripts" / "fork.sh"
            script.parent.mkdir(parents=True)
            script.touch()
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    def second_create(*args, **kwargs):
        # The first create is past its check and has not written anything yet.
        if not second_error:
            second_error.append("")
            with pytest.raises(WorkspaceError) as exc_info:
                create_workspace_from_template(dest, "second", fork_command=None)
            second_error[0] = str(exc_info.value)

    def fake_argv(*args):
        second_create()
        return ["./scripts/fork.sh", str(dest)]

    real_move = workspace._move_clone_to

    def fake_move(src, dst):
        second_create()
        return real_move(src, dst)

    with (
        patch("gptme.agent.workspace.subprocess.run", side_effect=fake_run),
        patch("gptme.agent.workspace._fork_script_argv", side_effect=fake_argv),
        patch("gptme.agent.workspace._move_clone_to", side_effect=fake_move),
        patch("gptme.agent.workspace._replace_template_strings"),
        patch("gptme.agent.workspace._reset_git_history"),
        patch("gptme.agent.workspace._merge_project_config"),
    ):
        create_workspace_from_template(dest, "first", fork_command=fork_command)

    assert "Another create" in second_error[0]
    if fork_command is None:
        assert [p.name for p in dest.iterdir()] == ["scripts"]
        assert [p.name for p in dest.parent.iterdir()] == ["new-agent"]
    else:  # the script is faked, so nothing is made, and no claim stays behind
        assert list(dest.parent.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="runs a #!/bin/sh script")
@pytest.mark.parametrize("exit_code", [0, 1])
def test_create_workspace_leaves_no_clone_behind(tmp_path: Path, exit_code: int):
    """The temporary clone goes away, whether the fork script works or not."""
    template = tmp_path / "template"
    script = template / "scripts" / "fork.sh"
    script.parent.mkdir(parents=True)
    script.write_text(
        # a script may refuse a destination that exists
        f'#!/bin/sh\n[ -e "$1" ] && exit 3\nmkdir "$1" && echo "$2" > "$1/NAME"\nexit {exit_code}\n'
    )
    script.chmod(0o755)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    git += ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"]
    for args in (
        ["init", "-q"],
        ["checkout", "-q", "-B", "master"],
        ["add", "."],
        ["commit", "-qm", "t"],
    ):
        subprocess.run([*git, *args], cwd=template, check=True)

    dest = tmp_path / "new-agent"

    def create():
        return create_workspace_from_template(
            dest,
            "test-agent",
            template_repo=str(template),
            template_branch="master",
            fork_command=DEFAULT_FORK_SCRIPT,
        )

    if exit_code:
        with pytest.raises(WorkspaceError, match="Fork command failed"):
            create()
        assert not dest.exists(), "a retry would fail on the half-made workspace"
    else:
        assert create() == dest
        assert (dest / "NAME").read_text() == "test-agent\n"
    assert not list(tmp_path.glob(".*")), "the clone or the claim is still there"


def _git_version() -> tuple[int, ...]:
    out = subprocess.run(
        ["git", "--version"], check=True, capture_output=True, text=True
    ).stdout
    match = re.search(r"(\d+)\.(\d+)", out)
    return tuple(int(n) for n in match.groups()) if match else (0,)


# GIT_CONFIG_COUNT came in git 2.31, GIT_CONFIG_GLOBAL in 2.32.
@pytest.mark.skipif(_git_version() < (2, 32), reason="needs git 2.32")
def test_create_without_fork_script_ignores_the_developers_signing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A developer with ``commit.gpgsign=true`` and no working signer."""
    gitconfig = tmp_path / "gitconfig"
    gitconfig.write_text(
        "[commit]\n\tgpgsign = true\n[tag]\n\tgpgsign = true\n"
        # forward slashes: a Windows backslash would start a config escape
        f"[gpg]\n\tprogram = {(tmp_path / 'no-such-gpg').as_posix()}\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    git += ["-c", "core.hooksPath=/dev/null"]

    template = tmp_path / "template"
    template.mkdir()
    (template / "README.md").write_text("template\n")
    for args in (["init", "-q"], ["checkout", "-q", "-B", "master"], ["add", "."]):
        subprocess.run([*git, *args], cwd=template, check=True)

    # Control: without the fixture's override this config stops a plain commit.
    unfixed = {k: v for k, v in os.environ.items() if not k.startswith("GIT_CONFIG_")}
    unfixed |= {"GIT_CONFIG_GLOBAL": str(gitconfig), "GIT_CONFIG_NOSYSTEM": "1"}
    control = subprocess.run(
        [*git, "commit", "-qm", "t"],
        check=False,
        cwd=template,
        env=unfixed,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert control.returncode != 0, "the signing config would not bite"
    assert "gpg" in control.stderr

    subprocess.run(
        [*git, "commit", "-qm", "t"], cwd=template, check=True, stdin=subprocess.DEVNULL
    )
    dest = tmp_path / "new-agent"
    assert (
        create_workspace_from_template(
            dest,
            "test-agent",
            template_repo=str(template),
            template_branch="master",
            fork_command=None,
        )
        == dest
    )

    log = subprocess.run(
        ["git", "log", "--format=%s"],
        cwd=dest,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert log == ["feat: initialize test-agent agent workspace"]
    head = subprocess.run(
        ["git", "cat-file", "commit", "HEAD"],
        cwd=dest,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "gpgsig" not in head
    assert (dest / "README.md").read_text() == "template\n"


@pytest.fixture
def template(tmp_path: Path) -> Path:
    """A template whose fork script accepts an empty destination, as the real one."""
    template = tmp_path / "template"
    script = template / "scripts" / "fork.sh"
    script.parent.mkdir(parents=True)
    script.write_text(
        '#!/bin/sh\n[ -n "$(ls -A "$1" 2>/dev/null)" ] && exit 3\n'
        'mkdir -p "$1/sub" && echo "$2" > "$1/NAME" && ln -s sub "$1/link"\n'
        "[ ! -e fail ]\n"
    )
    script.chmod(0o755)
    return template


def _create_in(dest: Path, template: Path, fork_command: str | None) -> Path:
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    git += ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"]
    for args in (
        ["init", "-q"],
        ["checkout", "-q", "-B", "master"],
        ["add", "."],
        ["commit", "-qm", "t"],
    ):
        subprocess.run([*git, *args], cwd=template, check=True)
    return create_workspace_from_template(
        dest,
        "test-agent",
        template_repo=str(template),
        template_branch="master",
        fork_command=fork_command,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="runs a #!/bin/sh script")
def test_create_workspace_fills_an_empty_directory(tmp_path: Path, template: Path):
    """``mkdir my-agent && cd my-agent && gptme-agent create .``"""
    dest = tmp_path / "new-agent"
    dest.mkdir()
    inode = dest.stat().st_ino

    assert _create_in(dest, template, DEFAULT_FORK_SCRIPT) == dest

    assert dest.stat().st_ino == inode, "a shell in the directory would lose it"
    assert (dest / "NAME").read_text() == "test-agent\n"
    assert not list(tmp_path.glob(".*")), "the clone or the claim is still there"


def test_without_a_fork_script_an_empty_directory_is_refused_before_cloning(
    tmp_path: Path,
):
    """Filling it without a fork script could overwrite files saved meanwhile."""
    dest = tmp_path / "new-agent"
    dest.mkdir()
    with (
        patch("gptme.agent.workspace.subprocess.run") as run,
        pytest.raises(DestinationExistsError, match="use a path that doesn't exist"),
    ):
        create_workspace_from_template(dest, "test-agent", fork_command=None)
    run.assert_not_called()
    assert list(dest.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="runs a #!/bin/sh script")
def test_a_failed_create_deletes_nothing_in_the_users_directory(
    tmp_path: Path, template: Path
):
    dest = tmp_path / "new-agent"
    dest.mkdir()
    (template / "fail").touch()
    script = template / "scripts" / "fork.sh"
    # the user saves a file while the script runs
    script.write_text(
        script.read_text().replace("[ ! -e fail ]", 'echo mine > "$1/notes"; exit 1')
    )

    with pytest.raises(PartialCreateError, match="Fork command failed") as exc:
        _create_in(dest, template, DEFAULT_FORK_SCRIPT)

    assert (dest / "notes").read_text() == "mine\n"
    # the caller gets the guidance, not only the server log
    assert exc.value.path == dest
    assert f"{dest} still has files" in str(exc.value)
    assert "Empty it, then try again" in str(exc.value)
    with pytest.raises(WorkspaceError, match="not an empty directory") as retry:
        create_workspace_from_template(
            dest,
            "test-agent",
            template_repo=str(template),
            fork_command=DEFAULT_FORK_SCRIPT,
        )
    assert "empty it, then try again" in str(retry.value)
    assert (dest / "notes").read_text() == "mine\n"
    assert not list(tmp_path.glob(".*")), "the claim would block every retry"


def test_a_failed_clone_leaves_an_empty_directory_ready_for_a_retry(
    tmp_path: Path, caplog
):
    dest = tmp_path / "new-agent"
    dest.mkdir()
    with pytest.raises(WorkspaceError, match="Failed to clone") as exc:
        create_workspace_from_template(
            dest,
            "test-agent",
            template_repo=str(tmp_path / "missing"),
            fork_command=DEFAULT_FORK_SCRIPT,
        )
    assert list(dest.iterdir()) == []
    assert not isinstance(exc.value, PartialCreateError)
    assert "try again" not in str(exc.value)
    assert "try again" not in caplog.text


def test_create_workspace_refuses_a_directory_it_cannot_list(tmp_path: Path):
    dest = tmp_path / "new-agent"
    dest.mkdir()
    with (
        patch.object(Path, "iterdir", side_effect=PermissionError("denied")),
        pytest.raises(WorkspaceError, match="already exists"),
    ):
        create_workspace_from_template(
            dest, "test-agent", fork_command=DEFAULT_FORK_SCRIPT
        )


@pytest.mark.parametrize("fork_command", [DEFAULT_FORK_SCRIPT, None])
def test_create_workspace_refuses_a_file_or_a_filled_directory(
    tmp_path: Path, fork_command: str | None
):
    filled = tmp_path / "filled"
    filled.mkdir()
    (filled / "notes.txt").write_text("mine")

    with patch("gptme.agent.workspace.subprocess.run") as run:
        for dest in (filled, filled / "notes.txt"):
            with pytest.raises(WorkspaceError, match="already exists"):
                create_workspace_from_template(
                    dest, "test-agent", fork_command=fork_command
                )
    run.assert_not_called()
    assert (filled / "notes.txt").read_text() == "mine"


@pytest.mark.parametrize(
    "saved", ["gptme.toml", "scripts/fork.sh", "notes.txt", "file at the path"]
)
def test_without_a_fork_script_a_destination_made_after_the_check_is_kept(
    tmp_path: Path, template: Path, saved: str
):
    """gptme/gptme#8187: the user makes the directory after the last check that
    the path is free, and saves a file in it, just before the clone is moved
    there. A file or directory named like a template entry must not be
    overwritten or nested, nothing of the template may get in, and the failure
    cleanup must not delete what the user made."""
    dest = tmp_path / "new-agent"
    real_move = workspace._move_clone_to

    def move(src, dst):
        if saved == "file at the path":
            dest.write_text("mine\n")
        else:
            (dest / saved).parent.mkdir(parents=True)
            (dest / saved).write_text("mine\n")
        return real_move(src, dst)

    with (
        patch("gptme.agent.workspace._move_clone_to", side_effect=move),
        pytest.raises(DestinationExistsError, match="use a path that doesn't exist"),
    ):
        _create_in(dest, template, None)

    if saved == "file at the path":
        assert dest.read_text() == "mine\n"
    else:
        files = [p.relative_to(dest).as_posix() for p in dest.rglob("*")]
        assert [f for f in files if (dest / f).is_file()] == [saved]
        assert (dest / saved).read_text() == "mine\n"
    assert not list(tmp_path.glob(".*")), "the clone or the claim is still there"
