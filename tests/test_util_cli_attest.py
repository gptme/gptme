"""Tests for the gptme-util attest commands."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

import gptme.attestation as attestation_module
from gptme.attestation import (
    AttestationError,
    _attestation_id,
    create_file_attestation,
    create_text_attestation,
    verify_attestation,
)
from gptme.cli.util import main


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Bob",
            "GIT_AUTHOR_EMAIL": "bob@superuserlabs.org",
            "GIT_COMMITTER_NAME": "Bob",
            "GIT_COMMITTER_EMAIL": "bob@superuserlabs.org",
        }
    )
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
        text=True,
    )
    return result.stdout.strip()


def _init_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "feat/test-attest")
    _git(repo, "config", "user.name", "Bob")
    _git(repo, "config", "user.email", "bob@superuserlabs.org")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("hello\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")


def test_attest_sign_and_verify_file_roundtrip(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    output_file = repo / "output.txt"
    output_file.write_text("signed content\n")

    monkeypatch.setenv("GPTME_AGENT_NAME", "bob")
    monkeypatch.delenv("AGENT_SESSION_ID", raising=False)
    monkeypatch.setenv("BOB_SESSION_ID", "84b9")
    monkeypatch.setenv("CC_MODEL", "gpt-5.4")

    runner = CliRunner()

    sign = runner.invoke(
        main, ["attest", "sign", str(output_file)], catch_exceptions=False
    )
    assert sign.exit_code == 0

    attestation_path = Path(sign.output.strip())
    assert attestation_path.exists()

    payload = json.loads(attestation_path.read_text(encoding="utf-8"))
    assert payload["agent"]["session_id"] == "84b9"
    assert payload["output"]["path"] == "output.txt"
    assert payload["output"]["sha256"].startswith("sha256:")

    verify = runner.invoke(
        main,
        ["attest", "verify", str(attestation_path), "--workspace", str(repo)],
        catch_exceptions=False,
    )
    assert verify.exit_code == 0
    assert "verified gai_" in verify.output


def test_attest_verify_rejects_missing_workspace_commit(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    output_file = repo / "output.txt"
    output_file.write_text("signed content\n")

    monkeypatch.setenv("GPTME_AGENT_NAME", "bob")
    monkeypatch.delenv("AGENT_SESSION_ID", raising=False)
    monkeypatch.setenv("BOB_SESSION_ID", "84b9")
    monkeypatch.setenv("CC_MODEL", "gpt-5.4")

    runner = CliRunner()
    sign = runner.invoke(
        main, ["attest", "sign", str(output_file)], catch_exceptions=False
    )
    attestation_path = Path(sign.output.strip().split("\n")[-1])

    payload = json.loads(attestation_path.read_text(encoding="utf-8"))
    payload["agent"]["workspace_commit"] = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
    payload["id"] = _attestation_id({k: v for k, v in payload.items() if k != "id"})
    attestation_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    verify = runner.invoke(
        main,
        ["attest", "verify", str(attestation_path), "--workspace", str(repo)],
        catch_exceptions=False,
    )
    assert verify.exit_code != 0
    assert (
        "Not a valid object name" in verify.output
        or "git command failed" in verify.output
    )


def test_attest_sign_requires_git_repo(tmp_path, monkeypatch):
    target = tmp_path / "output.txt"
    target.write_text("signed content\n")
    monkeypatch.setattr("gptme.attestation.get_git_root", lambda path=None: None)

    runner = CliRunner()
    result = runner.invoke(
        main, ["attest", "sign", str(target)], catch_exceptions=False
    )
    assert result.exit_code != 0
    assert "git repository" in result.output


def test_attest_sign_text_uses_unknown_session_without_env(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    for key in (
        "GPTME_SESSION_ID",
        "AGENT_SESSION_ID",
        "BOB_SESSION_ID",
        "SESSION_ID",
        "GIT_COMMITTER_SESSION_ID",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    runner = CliRunner()
    sign = runner.invoke(
        main,
        ["attest", "sign", "--text", "hello world", "--workspace", str(repo)],
        catch_exceptions=False,
    )
    assert sign.exit_code == 0

    payload = json.loads(
        Path(sign.output.strip().split("\n")[-1]).read_text(encoding="utf-8")
    )
    assert payload["agent"]["session_id"] == "unknown"
    assert payload["output"]["type"] == "text"


def test_attest_verify_rejects_embedded_path_outside_workspace(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    output_file = repo / "output.txt"
    output_file.write_text("signed content\n")
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("top secret\n")

    monkeypatch.setenv("GPTME_AGENT_NAME", "bob")
    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    runner = CliRunner()
    sign = runner.invoke(
        main, ["attest", "sign", str(output_file)], catch_exceptions=False
    )
    assert sign.exit_code == 0

    attestation_path = Path(sign.output.strip().split("\n")[-1])
    payload = json.loads(attestation_path.read_text(encoding="utf-8"))
    payload["output"]["path"] = "../secret.txt"
    payload["output"]["sha256"] = (
        f"sha256:{hashlib.sha256(secret_file.read_bytes()).hexdigest()}"
    )
    payload["id"] = _attestation_id({k: v for k, v in payload.items() if k != "id"})
    attestation_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    verify = runner.invoke(
        main,
        ["attest", "verify", str(attestation_path), "--workspace", str(repo)],
        catch_exceptions=False,
    )
    assert verify.exit_code != 0
    assert "escapes workspace" in verify.output


def test_verify_attestation_rejects_content_path_and_text_together(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    output_file = repo / "output.txt"
    output_file.write_text("signed content\n")

    monkeypatch.setenv("GPTME_AGENT_NAME", "bob")
    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    runner = CliRunner()
    sign = runner.invoke(
        main, ["attest", "sign", str(output_file)], catch_exceptions=False
    )
    assert sign.exit_code == 0

    with pytest.raises(AttestationError, match="either content_path or text"):
        verify_attestation(
            Path(sign.output.strip().split("\n")[-1]),
            workspace=repo,
            content_path=output_file,
            text="signed content\n",
        )


def test_attest_verify_rejects_explicit_content_path_outside_workspace(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    output_file = repo / "output.txt"
    output_file.write_text("signed content\n")
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("signed content\n")

    monkeypatch.setenv("GPTME_AGENT_NAME", "bob")
    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    runner = CliRunner()
    sign = runner.invoke(
        main, ["attest", "sign", str(output_file)], catch_exceptions=False
    )
    assert sign.exit_code == 0

    verify = runner.invoke(
        main,
        [
            "attest",
            "verify",
            str(Path(sign.output.strip().split("\n")[-1])),
            "--workspace",
            str(repo),
            "--content-file",
            str(secret_file),
        ],
        catch_exceptions=False,
    )
    assert verify.exit_code != 0
    assert "Content path escapes workspace" in verify.output


def test_attestation_id_is_fixed_width_when_digest_has_leading_zeros(monkeypatch):
    monkeypatch.setattr(
        attestation_module,
        "_sha256_bytes",
        lambda data: bytes.fromhex("00" + "11" * 31),
    )

    attestation_id = _attestation_id({"gptme_id": "v1"})

    assert attestation_id.startswith("gai_")
    assert len(attestation_id.removeprefix("gai_")) == 43


def test_create_file_attestation_resolves_symlinked_workspace_root(
    tmp_path, monkeypatch, requires_symlinks
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    output_file = repo / "output.txt"
    output_file.write_text("signed content\n")
    symlink_root = tmp_path / "repo-link"
    symlink_root.symlink_to(repo, target_is_directory=True)

    monkeypatch.setenv("GPTME_AGENT_NAME", "bob")
    monkeypatch.setenv("CC_MODEL", "gpt-5.4")

    attestation, workspace_root = create_file_attestation(
        symlink_root / "output.txt",
        workspace=symlink_root,
    )

    assert workspace_root == repo.resolve()
    assert attestation["output"]["path"] == "output.txt"


def test_create_text_attestation_resolves_symlinked_workspace_root(
    tmp_path, monkeypatch, requires_symlinks
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    symlink_root = tmp_path / "repo-link"
    symlink_root.symlink_to(repo, target_is_directory=True)

    monkeypatch.setenv("GPTME_AGENT_NAME", "bob")
    monkeypatch.setenv("CC_MODEL", "gpt-5.4")

    _, workspace_root = create_text_attestation(
        "signed content\n",
        workspace=symlink_root,
    )

    assert workspace_root == repo.resolve()


def test_get_agent_id_falls_back_to_uid_when_username_lookup_fails(monkeypatch):
    monkeypatch.delenv("GPTME_AGENT_NAME", raising=False)
    monkeypatch.setattr(
        attestation_module.getpass,
        "getuser",
        lambda: (_ for _ in ()).throw(KeyError("USER")),
    )

    agent_id = attestation_module.get_agent_id()

    getuid = getattr(os, "getuid", None)
    expected_user = f"uid{getuid()}" if callable(getuid) else "unknown"
    assert agent_id == f"{expected_user}@{socket.gethostname()}"


def test_attest_sign_out_parent_is_file_emits_clean_error(tmp_path, monkeypatch):
    """Writing --out under a regular-file parent must be a ClickException,
    not a raw FileExistsError traceback."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    blocker = tmp_path / "blocker"
    blocker.write_text("regular file contents\n")
    out_path = blocker / "att.json"

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "attest",
            "sign",
            "--text",
            "hello",
            "--workspace",
            str(repo),
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Traceback (most recent call last)" not in result.output
    assert result.output.startswith(
        f"Error: Failed to write attestation to {out_path}:"
    )
    assert not out_path.exists()


def test_attest_sign_out_unwritable_parent_emits_clean_error(tmp_path, monkeypatch):
    """An OSError while creating --out's parent must be a ClickException,
    not a raw PermissionError traceback."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    out_path = tmp_path / "nested" / "att.json"
    real_mkdir = Path.mkdir

    def boom(self, *args, **kwargs):
        if self == out_path.parent:
            raise PermissionError(13, "Permission denied")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", boom)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "attest",
            "sign",
            "--text",
            "hello",
            "--workspace",
            str(repo),
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Traceback (most recent call last)" not in result.output
    assert result.output.startswith(
        f"Error: Failed to write attestation to {out_path}:"
    )
    assert not out_path.exists()


def test_attest_sign_out_creates_missing_parent_dirs(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    out_path = tmp_path / "new" / "subdir" / "att.json"

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "attest",
            "sign",
            "--text",
            "hello",
            "--workspace",
            str(repo),
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert out_path.is_file()
    assert Path(result.output.strip()) == out_path


def test_attest_sign_out_is_directory_emits_clean_error(tmp_path, monkeypatch):
    """An OSError while writing --out contents must be a ClickException, not a
    raw IsADirectoryError/OSError traceback."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    monkeypatch.setenv("CC_MODEL", "gpt-5.4")
    out_path = tmp_path / "att.json"
    real_write_text = Path.write_text

    def boom(self, *args, **kwargs):
        if self == out_path:
            raise IsADirectoryError(21, "Is a directory")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", boom)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "attest",
            "sign",
            "--text",
            "hello",
            "--workspace",
            str(repo),
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Traceback (most recent call last)" not in result.output
    assert result.output.startswith(
        f"Error: Failed to write attestation to {out_path}:"
    )


def test_attest_sign_names_the_folder_outside_git(tmp_path, monkeypatch):
    """The repository is looked up from the target, not from the current directory."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    monkeypatch.chdir(repo)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.txt").write_text("x\n")

    result = CliRunner().invoke(main, ["attest", "sign", str(outside / "f.txt")])

    assert result.exit_code == 1
    assert (
        f"Error: {outside.resolve()} is not inside a git repository." in result.output
    )


def test_attest_sign_says_that_a_commit_is_missing(tmp_path, monkeypatch):
    _git(tmp_path, "init")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(main, ["attest", "sign", "--text", "hi"])

    assert result.exit_code == 1
    assert "In a new repository, make a commit first." in result.output
    assert "fatal:" not in result.output


def test_attest_sign_keeps_the_reason_of_another_git_error(tmp_path, monkeypatch):
    _init_repo(tmp_path)

    def fail(*args):
        raise AttestationError("git command timed out")

    monkeypatch.setattr(attestation_module, "_run_git", fail)
    with pytest.raises(AttestationError, match="timed out"):
        attestation_module.get_workspace_commit(tmp_path)
