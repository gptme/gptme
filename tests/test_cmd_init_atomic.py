"""`gptme init --force` must not truncate files before new content is durable."""

import os
from pathlib import Path

import pytest

import gptme.cli.cmd_init as cmd_init


class _InterruptingFile:
    """A file wrapper that writes part of the payload and then gets interrupted."""

    def __init__(self, fh):
        self._fh = fh

    def write(self, data):
        self._fh.write(data[:-1] if data else data)
        self._fh.flush()
        raise KeyboardInterrupt

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._fh.close()
        return False

    def __getattr__(self, name):
        return getattr(self._fh, name)


def _interrupt_staged_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    real_fdopen = os.fdopen

    def open_with_interrupt(fd, *args, **kwargs):
        return _InterruptingFile(real_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(os, "fdopen", open_with_interrupt)


def test_create_file_interrupt_preserves_existing_file(tmp_path, monkeypatch):
    target = tmp_path / "proj"
    target.mkdir()
    config = target / "gptme.toml"
    original = "USER ORIGINAL CONTENT THAT SHOULD SURVIVE"
    config.write_text(original)

    _interrupt_staged_writes(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        cmd_init._create_file(config, "replacement content", target=target)

    assert config.read_text() == original
    assert [p.name for p in target.iterdir()] == ["gptme.toml"]


@pytest.mark.parametrize(
    ("filename", "template_content"),
    [
        ("gptme.toml", '[agent]\nname = "template"\n'),
        ("README.md", "# Template\n\nbody\n"),
        ("AGENTS.md", "# Template Agents\n\nbody\n"),
    ],
)
def test_template_personalization_interrupt_preserves_copied_content(
    tmp_path, monkeypatch, filename, template_content
):
    target = tmp_path / "proj"
    target.mkdir()
    config = target / filename
    config.write_text(template_content)

    class Result:
        returncode = 0
        stderr = ""

    def fake_clone(cmd, **kwargs):
        clone_dir = Path(cmd[-1])
        clone_dir.mkdir()
        (clone_dir / filename).write_text(template_content)
        return Result()

    monkeypatch.setattr(cmd_init.subprocess, "run", fake_clone)
    monkeypatch.setattr(cmd_init, "_copy_template_tree", lambda src, dst: None)
    _interrupt_staged_writes(monkeypatch)

    with pytest.raises(KeyboardInterrupt):
        cmd_init._scaffold_from_template(target, "New Name", "desc", "org/tpl")

    assert config.read_text() == template_content
    assert [p.name for p in target.iterdir()] == [filename]


def test_generated_scaffold_uses_native_newlines(tmp_path: Path) -> None:
    path = tmp_path / "README.md"
    cmd_init._create_file(path, "# Café\n", target=tmp_path)
    assert path.read_bytes() == f"# Café{os.linesep}".encode()


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_template_personalization_preserves_utf8_and_newlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, newline: str
) -> None:
    templates = {
        "gptme.toml": '[agent]\nname = "Template"\n[metadata]\nlabel = "Café"\n',
        "README.md": "# Template\n\nCafé\n",
        "AGENTS.md": "# Template\n\n日本語\n",
    }

    class Result:
        returncode = 0
        stderr = ""

    def fake_clone(cmd: list[str], **kwargs: object) -> Result:
        clone_dir = Path(cmd[-1])
        clone_dir.mkdir()
        for filename, content in templates.items():
            (clone_dir / filename).write_bytes(
                content.replace("\n", newline).encode("utf-8")
            )
        return Result()

    monkeypatch.setattr(cmd_init.subprocess, "run", fake_clone)
    target = tmp_path / "proj"
    cmd_init._scaffold_from_template(target, "Nouveau", "", "org/tpl")

    for filename, content in templates.items():
        expected = content.replace("Template", "Nouveau").replace("\n", newline)
        assert (target / filename).read_bytes() == expected.encode("utf-8")


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
@pytest.mark.parametrize("mode", [0o600, 0o755])
def test_atomic_write_stages_with_destination_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    path = tmp_path / "secret.toml"
    path.write_text("old")
    path.chmod(mode)
    staged_modes: list[int] = []
    real_fdopen = os.fdopen

    def record_mode(fd, *args, **kwargs):
        staged_modes.append(os.fstat(fd).st_mode & 0o777)
        return real_fdopen(fd, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", record_mode)
    os.umask(old_umask := os.umask(0o022))
    cmd_init._write_file_atomic(path, "new")

    assert path.read_text() == "new"
    assert path.stat().st_mode & 0o777 == mode
    assert staged_modes == [mode & ~old_umask]


@pytest.mark.skipif(os.name == "nt", reason="POSIX read-only replacement semantics")
@pytest.mark.parametrize("mode", [0o400, 0o444])
def test_atomic_write_replaces_read_only_file(tmp_path: Path, mode: int) -> None:
    path = tmp_path / "README.md"
    path.write_text("old")
    path.chmod(mode)

    cmd_init._create_file(path, "Café\n", target=tmp_path)

    assert path.read_text() == "Café\n"
    assert path.stat().st_mode & 0o777 == mode
    assert list(tmp_path.iterdir()) == [path]


def test_template_personalization_handles_cr_only_first_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b"# Template\r\rbody\r"

    class Result:
        returncode = 0
        stderr = ""

    def fake_clone(cmd: list[str], **kwargs: object) -> Result:
        clone_dir = Path(cmd[-1])
        clone_dir.mkdir()
        (clone_dir / "README.md").write_bytes(content)
        return Result()

    monkeypatch.setattr(cmd_init.subprocess, "run", fake_clone)
    target = tmp_path / "proj"
    cmd_init._scaffold_from_template(target, "Nouveau", "", "org/tpl")

    assert (target / "README.md").read_bytes() == b"# Nouveau\r\rbody\r"
