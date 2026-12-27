"""Tests for `gptme-init` target validation."""

import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_init import main


@pytest.fixture(autouse=True)
def _isolate_gptme_env(monkeypatch):
    """`gptme-init` maps GPTME_* env vars onto its options (auto_envvar_prefix)."""
    for key in list(os.environ.keys()):
        if key.startswith("GPTME_"):
            monkeypatch.delenv(key, raising=False)


def _assert_clean_error(result, expected: str) -> None:
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert not isinstance(result.exception, OSError), repr(result.exception)
    assert expected in result.output


def test_init_target_is_a_file(tmp_path):
    target = tmp_path / "afile"
    target.write_text("x")
    result = CliRunner().invoke(main, [str(target)])
    _assert_clean_error(result, "not a directory")
    assert target.read_text() == "x"


def test_init_parent_is_a_file(tmp_path):
    parent = tmp_path / "afile"
    parent.write_text("x")
    result = CliRunner().invoke(main, [str(parent / "sub")])
    _assert_clean_error(result, "Cannot create")


@pytest.mark.parametrize("operation", ["exists", "iterdir"])
def test_init_unreadable_target(tmp_path, monkeypatch, operation):
    target = tmp_path / "unreadable"
    target.mkdir()
    original = getattr(Path, operation)

    def deny_target_access(path):
        if path == target:
            raise PermissionError("not readable")
        return original(path)

    monkeypatch.setattr(Path, operation, deny_target_access)
    result = CliRunner().invoke(main, [str(target)])
    _assert_clean_error(result, "Cannot inspect")


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="permission bits are not enforced for root / on Windows",
)
def test_init_unwritable_parent(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        result = CliRunner().invoke(main, [str(ro / "sub")])
    finally:
        ro.chmod(0o755)
    _assert_clean_error(result, "Cannot create")


def test_init_creates_project_in_new_directory(tmp_path):
    target = tmp_path / "proj"
    result = CliRunner().invoke(main, [str(target)])
    assert result.exit_code == 0, result.output
    assert (target / "gptme.toml").exists()


@pytest.mark.parametrize("flag", ["--ci", "--makefile", "--lessons", "--skills"])
def test_init_template_refuses_extras_it_would_drop(tmp_path, flag):
    target = tmp_path / "p"
    result = CliRunner().invoke(main, [str(target), "--template", "me/tpl", flag])
    assert result.exit_code == 2, result.output
    assert f"{flag} cannot be combined with --template" in result.output
    assert not target.exists()


@pytest.mark.parametrize("extra", ["ci", "makefile", "lessons", "skills"])
@pytest.mark.parametrize("template", [False, True])
def test_init_env_extras_with_and_without_template(
    tmp_path, monkeypatch, extra, template
):
    monkeypatch.setenv(f"GPTME_{extra.upper()}", "1")
    target = tmp_path / "p"

    def clone_template(args, **kwargs):
        clone_dir = Path(args[-1])
        clone_dir.mkdir()
        (clone_dir / "README.md").write_text("# Template\n")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    if template:
        monkeypatch.setattr("gptme.cli.cmd_init.subprocess.run", clone_template)
    args = [str(target)] + (["-t", "gptme/gptme-agent-template"] if template else [])
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    outputs = {
        "ci": ".github/workflows/test.yml",
        "makefile": "Makefile",
        "lessons": "lessons",
        "skills": "skills",
    }
    assert (target / outputs[extra]).exists() is not template
    if template:
        assert (target / "README.md").read_text() == "# p\n"


def test_init_template_interactive_does_not_ask_for_extras(tmp_path, monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr("gptme.cli.cmd_init._prompt_name", lambda **kw: "p")
    monkeypatch.setattr("gptme.cli.cmd_init._prompt_description", lambda d="": d)

    def confirm(message: str, default: bool = True) -> bool:
        asked.append(message)
        return False

    monkeypatch.setattr("gptme.cli.cmd_init._confirm", confirm)
    monkeypatch.setattr(
        "gptme.cli.cmd_init._scaffold_project", lambda *a, **k: tmp_path
    )
    result = CliRunner().invoke(
        main, [str(tmp_path / "p"), "-i", "--template", "me/tpl"]
    )
    assert result.exit_code == 0, result.output
    assert asked == []
