"""`gptme init --force` must not truncate files before new content is durable."""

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


def _interrupt_writes_to(monkeypatch, directory: Path) -> None:
    real_open = Path.open

    def open_with_interrupt(self, mode="r", *args, **kwargs):
        fh = real_open(self, mode, *args, **kwargs)
        if "w" in mode and self.parent == directory:
            return _InterruptingFile(fh)
        return fh

    monkeypatch.setattr(Path, "open", open_with_interrupt)


def test_create_file_interrupt_preserves_existing_file(tmp_path, monkeypatch):
    target = tmp_path / "proj"
    target.mkdir()
    config = target / "gptme.toml"
    original = "USER ORIGINAL CONTENT THAT SHOULD SURVIVE"
    config.write_text(original)

    _interrupt_writes_to(monkeypatch, target)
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
    _interrupt_writes_to(monkeypatch, target)

    with pytest.raises(KeyboardInterrupt):
        cmd_init._scaffold_from_template(target, "New Name", "desc", "org/tpl")

    assert config.read_text() == template_content
    assert [p.name for p in target.iterdir()] == [filename]
