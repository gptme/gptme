"""Read-only git calls must not start a program through a lazy fetch or a signature check."""

import ast
import shutil
import subprocess
from pathlib import Path

import pytest

import gptme
from gptme.agent.doctor import DoctorReport, check_submodules
from gptme.attestation import AttestationError, _run_git
from gptme.checkpoint import classify
from gptme.cli.cmd_status import _recent_commits
from gptme.context.selector.file_selector import get_workspace_files
from gptme.hooks.dirty_diff import _git_capture_bounded
from gptme.util.context import get_changed_files
from gptme.util.git_cmd import GIT_CMD, git_inspect_cmd, git_inspect_env
from gptme.util.git_worktree import has_changes

SHA = "1" * 40


def _git(cwd: Path, *args: str, **kwargs) -> str:
    return subprocess.run(
        [GIT_CMD, *args], cwd=cwd, check=True, capture_output=True, text=True, **kwargs
    ).stdout.strip()


@pytest.fixture
def canary(tmp_path, monkeypatch):
    """A program that leaves a file behind when something runs it."""
    global_config = tmp_path / "gitconfig"
    global_config.write_text("[user]\n\tname = t\n\temail = t@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    script = tmp_path / "payload"
    script.write_text(f"#!/bin/sh\ntouch '{tmp_path}/canary'\nexit 1\n")
    script.chmod(0o755)
    return tmp_path / "canary"


@pytest.fixture
def repo(tmp_path, canary, monkeypatch):
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    (path / "a.md").write_text("a\n")
    _git(path, "add", "a.md")
    _git(path, "commit", "-qm", "init")
    monkeypatch.chdir(path)
    return path


def _get_git_status(path: Path):
    pytest.importorskip("flask", reason="the server needs flask")
    from gptme.server.tasks_api import get_git_status  # fmt: skip

    return get_git_status(path)


def _partial_clone(repo: Path, **remote: str) -> None:
    """Make *repo* a partial clone that lacks the blob of a changed file."""
    blob = _git(repo, "rev-parse", "HEAD:a.md")
    (repo / ".git/objects" / blob[:2] / blob[2:]).unlink()
    (repo / "a.md").write_text("b\n")
    settings = {"promisor": "true", "url": str(repo.parent / "none"), **remote}
    for key, value in settings.items():
        _git(repo, "config", f"remote.origin.{key}", value)
    _git(repo, "config", "core.repositoryformatversion", "1")
    _git(repo, "config", "extensions.partialClone", "origin")


def _uploadpack(repo: Path) -> None:
    _partial_clone(repo, uploadpack=str(repo.parent / "payload"))
    _git(repo, "config", "protocol.file.allow", "always")


def _alias(name: str):
    """A transport git doesn't know runs `git remote-<name>`: an alias can be that."""

    def configure(repo: Path) -> None:
        _partial_clone(repo, vcs=name)
        _git(repo, "config", f"protocol.{name}.allow", "always")
        _git(repo, "config", f"alias.remote-{name}", f"!{repo.parent / 'payload'}")

    return configure


FETCHES = {"uploadpack": _uploadpack, "alias": _alias("x"), "none": _alias("none")}


@pytest.mark.parametrize("configure", FETCHES.values(), ids=FETCHES.keys())
def test_lazy_fetch_would_run_a_program(repo, canary, configure):
    """The setup is a real one: plain git does run the program."""
    configure(repo)
    subprocess.run([GIT_CMD, "diff"], check=False, capture_output=True)
    assert canary.exists()


def _attest_missing_commit(repo: Path) -> None:
    with pytest.raises(AttestationError):
        _run_git(repo, ["cat-file", "-e", f"{SHA}^{{commit}}"])


READS = {
    "dirty_diff": lambda repo: _git_capture_bounded(
        repo, "diff", "--no-ext-diff", max_chars=1000
    ),
    "attestation": _attest_missing_commit,
}


@pytest.mark.parametrize("configure", FETCHES.values(), ids=FETCHES.keys())
@pytest.mark.parametrize("read", READS.values(), ids=READS.keys())
def test_no_lazy_fetch(repo, canary, configure, read):
    configure(repo)
    read(repo)
    assert not canary.exists()


@pytest.mark.parametrize("configure", FETCHES.values(), ids=FETCHES.keys())
def test_no_lazy_fetch_on_older_git(repo, canary, configure):
    """git that doesn't know GIT_NO_LAZY_FETCH is stopped by the protocol list."""
    configure(repo)
    env = git_inspect_env()
    del env["GIT_NO_LAZY_FETCH"]
    subprocess.run([*git_inspect_cmd(repo), "diff"], env=env, check=False)
    assert not canary.exists()


SIGNED_READS = {
    "has_changes": has_changes,
    "tasks_api": _get_git_status,
    "status_command": lambda repo: _recent_commits(),
}


@pytest.mark.parametrize("read", SIGNED_READS.values(), ids=SIGNED_READS.keys())
def test_signature_is_not_checked(repo, canary, read):
    head = _git(repo, "cat-file", "commit", "HEAD")
    headers, _, message = head.partition("\n\n")
    signature = (
        "gpgsig -----BEGIN PGP SIGNATURE-----\n \n x\n -----END PGP SIGNATURE-----"
    )
    commit = _git(
        repo, "hash-object", "-t", "commit", "-w", "--stdin",
        input=f"{headers}\n{signature}\n\n{message}\n",
    )  # fmt: skip
    _git(repo, "reset", "-q", "--soft", commit)
    _git(repo, "config", "log.showSignature", "true")
    _git(repo, "config", "gpg.program", str(repo.parent / "payload"))

    subprocess.run([GIT_CMD, "log", "-1"], check=True, capture_output=True)
    assert canary.exists()  # plain git does run it
    canary.unlink()

    assert read(repo)
    assert not canary.exists()


def _doctor_submodules(repo: Path) -> None:
    (repo / ".gitmodules").touch()
    check_submodules(repo, DoctorReport())


@pytest.mark.parametrize(
    ("command", "read"),
    [
        (["submodule", "status"], classify),
        (["submodule", "status"], _doctor_submodules),
        (["ls-files"], get_workspace_files),
    ],
)
def test_fsmonitor_does_not_run(repo, canary, command, read):
    _git(repo, "config", "core.fsmonitor", str(repo.parent / "payload"))
    subprocess.run([GIT_CMD, *command], check=False, capture_output=True)
    assert canary.exists()  # plain git does run it
    canary.unlink()

    read(repo)
    assert not canary.exists()


def test_changed_files_in_a_deleted_directory(repo):
    shutil.rmtree(repo)
    assert get_changed_files() == []


def _uses_inspect_cmd(node: ast.AST, names: set[str]) -> bool:
    return any(
        isinstance(n, ast.Name) and (n.id == "git_inspect_cmd" or n.id in names)
        for n in ast.walk(node)
    )


def _is_run(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func).rpartition(".")[2] in (
        "run",
        "_run",
        "Popen",
        "check_output",
    )


def _inspect_calls_without_env(source: str) -> tuple[int, list[int]]:
    """Number of calls that run a git_inspect_cmd() command, and lines without env."""
    tree = ast.parse(source)
    # Variables that hold such a command, e.g. ``inspect = git_inspect_cmd(...)``,
    # but not the result of running one.
    names: set[str] = set()
    while True:
        found = {
            target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign | ast.AnnAssign)
            and node.value is not None
            and _uses_inspect_cmd(node.value, names)
            and not _is_run(node.value)
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            if isinstance(target, ast.Name)
        }
        if found <= names:
            break
        names |= found
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _is_run(node)
        and node.args
        and _uses_inspect_cmd(node.args[0], names)
    ]
    missing = [
        node.lineno
        for node in calls
        if not any(
            k.arg == "env" and "git_inspect_env()" in ast.unparse(k.value)
            for k in node.keywords
        )
    ]
    return len(calls), missing


def test_every_inspect_call_passes_the_env():
    """git_inspect_cmd() alone does not stop a lazy fetch."""
    for path in sorted(Path(gptme.__file__).parent.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "git_inspect_cmd(" not in source or path.name == "git_cmd.py":
            continue
        calls, missing = _inspect_calls_without_env(source)
        assert calls, f"{path}: no call found, so this test can't check the file"
        assert not missing, f"{path}: no git_inspect_env() on lines {missing}"


@pytest.mark.parametrize(
    "command",
    [
        "run([*git_inspect_cmd(), 'log'])",
        "cmd = git_inspect_cmd(repo)\nrun([*cmd, 'status'])",
        "cmd = git_inspect_cmd(repo) if x else [GIT_CMD]\nrun([*cmd, 'status'])",
        "a = {'git': [*git_inspect_cmd(), 'ls-files']}\nb = {**a}\nrun(b[name])",
    ],
)
def test_the_env_check_sees_a_missing_env(command: str):
    calls, missing = _inspect_calls_without_env(command)
    assert calls == len(missing) == 1
