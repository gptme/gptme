"""`--template --force` refuses predictable conflicts before replacing anything (#5667)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

import gptme.cli.cmd_init as cmd_init

_original_iterdir = Path.iterdir


@pytest.fixture(autouse=True)
def _readme_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Visit copyable files before the conflicting entry, deterministically.

    Without the preflight, this order replaces README.md and only then hits
    the refusal, leaving a partially applied template.
    """

    def ordered(self: Path):
        return iter(
            sorted(
                _original_iterdir(self),
                key=lambda p: (p.name != "README.md", p.name),
            )
        )

    monkeypatch.setattr(Path, "iterdir", ordered)


def _template(tmp_path: Path) -> Path:
    src = tmp_path / "template"
    src.mkdir()
    (src / "README.md").write_text("# template\n")
    return src


def _project(tmp_path: Path) -> Path:
    dst = tmp_path / "proj"
    dst.mkdir()
    (dst / "README.md").write_text("# original\n")
    return dst


def test_file_over_directory_refused_before_any_replacement(tmp_path: Path) -> None:
    src = _template(tmp_path)
    (src / "docs").write_text("template file\n")
    dst = _project(tmp_path)
    (dst / "docs").mkdir()
    (dst / "docs/notes.txt").write_text("user work\n")

    with pytest.raises(cmd_init.click.ClickException, match="existing directory"):
        cmd_init._copy_template_tree(src, dst)

    assert (dst / "README.md").read_text() == "# original\n"
    assert (dst / "docs/notes.txt").read_text() == "user work\n"


def test_nested_conflict_refused_before_any_replacement(tmp_path: Path) -> None:
    src = _template(tmp_path)
    (src / "nest").mkdir()
    (src / "nest/README.md").write_text("# nested template\n")
    (src / "nest/deep").write_text("template file\n")
    dst = _project(tmp_path)
    (dst / "nest/deep").mkdir(parents=True)
    (dst / "nest/README.md").write_text("# nested original\n")
    (dst / "nest/deep/keep.txt").write_text("user work\n")

    with pytest.raises(cmd_init.click.ClickException, match="existing directory"):
        cmd_init._copy_template_tree(src, dst)

    assert (dst / "README.md").read_text() == "# original\n"
    assert (dst / "nest/README.md").read_text() == "# nested original\n"
    assert (dst / "nest/deep/keep.txt").read_text() == "user work\n"


def test_junction_refused_before_any_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _template(tmp_path)
    (src / "tasks").mkdir()
    (src / "tasks/README.md").write_text("template\n")
    dst = _project(tmp_path)
    tasks = dst / "tasks"
    tasks.mkdir()
    (tasks / "README.md").write_text("preserve me\n")
    original_lstat = Path.lstat

    def junction_lstat(path, *args, **kwargs):
        result = original_lstat(path, *args, **kwargs)
        if path == tasks:
            return SimpleNamespace(st_mode=result.st_mode, st_reparse_tag=0xA0000003)
        return result

    monkeypatch.setattr(Path, "lstat", junction_lstat)

    with pytest.raises(cmd_init.click.ClickException, match="junction directory"):
        cmd_init._copy_template_tree(src, dst)

    assert (dst / "README.md").read_text() == "# original\n"
    assert (tasks / "README.md").read_text() == "preserve me\n"


def test_ordinary_force_merge_still_applies(tmp_path: Path) -> None:
    src = _template(tmp_path)
    (src / "docs").mkdir()
    (src / "docs/guide.md").write_text("template guide\n")
    (src / "notes").mkdir()
    (src / "notes/a.txt").write_text("template dir\n")
    (src / ".git").mkdir()
    (src / ".git/HEAD").write_text("template history\n")
    dst = _project(tmp_path)
    (dst / "docs").mkdir()
    (dst / "docs/mine.md").write_text("user doc\n")
    (dst / "notes").write_text("a file the template replaces with a directory\n")
    (dst / ".git").mkdir()
    (dst / ".git/HEAD").write_text("project history\n")

    cmd_init._copy_template_tree(src, dst)

    assert (dst / "README.md").read_text() == "# template\n"
    assert (dst / "docs/guide.md").read_text() == "template guide\n"
    assert (dst / "docs/mine.md").read_text() == "user doc\n"
    assert (dst / "notes/a.txt").read_text() == "template dir\n"
    assert (dst / ".git/HEAD").read_text() == "project history\n"
