"""Tests for `gptme-init` target validation."""

import os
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
def test_init_template_rejects_ignored_options(tmp_path, flag):
    target = tmp_path / "p"
    result = CliRunner().invoke(main, [str(target), "--template", "me/tpl", flag])
    assert result.exit_code == 2
    assert flag in result.output
    assert not target.exists()


def _tree(target: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(target)): p.read_bytes()
        for p in target.rglob("*")
        if p.is_file() and not p.is_symlink()
    }


def test_init_adds_to_an_existing_project_and_keeps_its_files(tmp_path):
    (tmp_path / "tasks").mkdir()
    own = {
        "README.md": b"# Mine\r\n",
        "CLAUDE.md": b"my rules\n",
        "Makefile": b"all:\n",
        "main.py": b"print()\n",
        "tasks/README.md": b"my tasks\n",
    }
    for name, content in own.items():
        (tmp_path / name).write_bytes(content)

    result = CliRunner().invoke(main, [str(tmp_path), "--makefile"])

    assert result.exit_code == 0, result.output
    after = _tree(tmp_path)
    assert {name: after[name] for name in own} == own
    assert {"gptme.toml", "AGENTS.md"} <= after.keys()
    assert "Kept README.md" in result.output
    assert "Created README.md" not in result.output


def test_init_twice_changes_nothing(tmp_path):
    target = tmp_path / "proj"
    assert CliRunner().invoke(main, [str(target), "--name", "first"]).exit_code == 0
    before = _tree(target)
    result = CliRunner().invoke(main, [str(target), "--name", "second"])
    assert result.exit_code == 0, result.output
    assert _tree(target) == before


@pytest.mark.parametrize("name", ["README.md", "Readme.md"])
def test_init_force_still_overwrites(tmp_path, name):
    (tmp_path / name).write_text("# Mine\n")
    result = CliRunner().invoke(main, [str(tmp_path), "--force", "--name", "new"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / name).read_text().startswith("# new\n")
    readmes = [p.name for p in tmp_path.iterdir() if p.stem.lower() == "readme"]
    assert readmes == [name]


@pytest.mark.parametrize("flags", [[], ["--force"]])
@pytest.mark.parametrize(
    "suffix", ["", ".rst", ".txt", ".markdown", ".adoc", ".org", ".RST"]
)
def test_init_uses_a_readme_in_another_format(tmp_path, flags, suffix):
    name = f"README{suffix}"
    (tmp_path / name).write_text("Mine\n====\n")
    result = CliRunner().invoke(main, [str(tmp_path), *flags])
    assert result.exit_code == 0, result.output
    assert (tmp_path / name).read_text() == "Mine\n====\n"
    assert not (tmp_path / "README.md").exists()
    assert f'"{name}"' in (tmp_path / "gptme.toml").read_text()


@pytest.mark.parametrize("flags", [[], ["--force"]])
@pytest.mark.parametrize("name", ["README.pdf", "README.html", "readme.py"])
def test_init_does_not_use_an_unsupported_readme_as_prompt(tmp_path, flags, name):
    content = b"%PDF-1.7\n" if name.endswith(".pdf") else b"not project documentation\n"
    (tmp_path / name).write_bytes(content)

    result = CliRunner().invoke(main, [str(tmp_path), *flags])

    assert result.exit_code == 0, result.output
    assert (tmp_path / name).read_bytes() == content
    assert (tmp_path / "README.md").is_file()
    config = (tmp_path / "gptme.toml").read_text()
    assert '"README.md"' in config
    assert f'"{name}"' not in config


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
@pytest.mark.parametrize("name", ["README.md", "CLAUDE.md"])
def test_init_keeps_a_dangling_symlink(tmp_path, name):
    outside = tmp_path / "outside.md"
    target = tmp_path / "proj"
    target.mkdir()
    (target / name).symlink_to(outside)
    result = CliRunner().invoke(main, [str(target)])
    assert result.exit_code == 0, result.output
    assert (target / name).is_symlink()
    assert not outside.exists()
    if name == "CLAUDE.md":
        assert "Kept CLAUDE.md (dangling symlink)" in result.output


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
@pytest.mark.parametrize(
    "name",
    [
        "gptme.toml",
        "AGENTS.md",
        "README.md",
        "tasks/README.md",
        "Makefile",
        ".github/workflows/test.yml",
    ],
)
@pytest.mark.parametrize("has_content", [False, True])
def test_init_preserves_linked_project_files(tmp_path, name, has_content):
    target = tmp_path / "proj"
    target.mkdir()
    shared = tmp_path / "shared.txt"
    content = b"existing project content\r\n"
    if has_content:
        shared.write_bytes(content)
    link = target / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(shared)

    result = CliRunner().invoke(main, [str(target), "--ci", "--makefile"])

    assert result.exit_code == 0, result.output
    assert link.is_symlink()
    assert link.readlink() == shared
    assert shared.exists() == has_content
    if has_content:
        assert shared.read_bytes() == content
    assert f"Kept {Path(name)} (already exists)" in result.output


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
@pytest.mark.parametrize("use_home_alias", [False, True])
def test_init_refuses_a_linked_home_directory(tmp_path, monkeypatch, use_home_alias):
    home = tmp_path / "home"
    home.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(home, target_is_directory=True)
    monkeypatch.setenv("HOME", str(alias if use_home_alias else home))
    target = home if use_home_alias else alias

    result = CliRunner().invoke(main, [str(target)])

    _assert_clean_error(result, "home directory")
    assert list(home.iterdir()) == []


def test_init_template_works_after_git_init_but_not_over_files(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "gptme.cli.cmd_init._scaffold_project",
        lambda target, **kw: calls.append(kw["template_repo"]),
    )
    (tmp_path / ".git").mkdir()
    args = [str(tmp_path), "--template", "me/tpl"]
    assert CliRunner().invoke(main, args).exit_code == 0
    assert calls == ["me/tpl"]

    (tmp_path / "main.py").write_text("")
    _assert_clean_error(CliRunner().invoke(main, args), "--force")
    assert calls == ["me/tpl"]


@pytest.mark.parametrize("existing", [None, ".git", ".profile"])
def test_init_refuses_the_home_directory(tmp_path, monkeypatch, existing):
    if existing:
        (tmp_path / existing).write_text("")
    before = _tree(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    _assert_clean_error(CliRunner().invoke(main, [str(tmp_path)]), "home directory")
    assert _tree(tmp_path) == before


def test_init_works_for_a_user_without_a_home_directory(tmp_path, monkeypatch):
    (tmp_path / "main.py").write_text("")

    for key in ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH"):
        monkeypatch.delenv(key, raising=False)
    if os.name != "nt":
        import pwd

        def no_passwd_entry(uid):
            raise KeyError(uid)

        monkeypatch.setattr(pwd, "getpwuid", no_passwd_entry)
    assert os.path.expanduser("~") == "~"
    result = CliRunner().invoke(main, [str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "gptme.toml").is_file()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
@pytest.mark.parametrize("has_readme", [True, False])
@pytest.mark.parametrize("link", ["tasks", ".github"])
def test_init_leaves_a_linked_directory_alone(tmp_path, link, has_readme):
    shared = tmp_path / "shared"
    shared.mkdir()
    if has_readme:
        (shared / "README.md").write_text("mine")
    before = _tree(shared)
    target = tmp_path / "proj"
    target.mkdir()
    (target / link).symlink_to(shared, target_is_directory=True)
    result = CliRunner().invoke(main, [str(target), "--ci"])
    assert result.exit_code == 0, result.output
    assert (target / "gptme.toml").is_file()
    assert (target / link).is_symlink()
    assert _tree(shared) == before
    assert list(shared.iterdir()) == [shared / "README.md"] * has_readme


@pytest.mark.parametrize("name", ["tasks", "journal", "skills", ".github"])
def test_init_keeps_a_file_named_like_a_scaffold_folder(tmp_path, name):
    (tmp_path / name).write_text("my notes")
    result = CliRunner().invoke(main, [str(tmp_path), "--ci", "--skills"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / name).read_text() == "my notes"
    assert (tmp_path / "gptme.toml").is_file()


def test_init_prefers_the_markdown_readme_in_any_case(tmp_path):
    (tmp_path / "README.rst").write_text("rst")
    (tmp_path / "readme.md").write_text("md")
    result = CliRunner().invoke(main, [str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert '"readme.md"' in (tmp_path / "gptme.toml").read_text()
    assert (tmp_path / "readme.md").read_text() == "md"
