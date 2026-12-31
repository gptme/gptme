"""A symlink loop must surface as each caller's documented error.

``Path.resolve()`` raises ``RuntimeError`` for a loop on Python < 3.13 and returns
the path on later versions, so an ``except OSError`` around it misses the former.
"""

import contextlib
import subprocess
from pathlib import Path

import pytest

from gptme.config.chat import ChatConfig
from gptme.config.cli_setup import _normalize_tool_allowlist
from gptme.config.user import set_config_value
from gptme.tools.base import ToolUse, load_from_file
from gptme.tools.memory import execute_memory, prepare_pending_memory
from gptme.tools.patch_many import execute_patch_many, get_patch_many_targets
from gptme.tools.read import _configured_read_root
from gptme.tools.screenshot import _validate_screenshot_path
from gptme.tools.vision import view_image

pytestmark = pytest.mark.usefixtures("requires_symlinks")

HUNK = "<<<<<<< ORIGINAL\na\n=======\nb\n>>>>>>> UPDATED"


def _loop(path: Path) -> Path:
    other = path.with_name(f"other-{path.name}")
    path.symlink_to(other)
    other.symlink_to(path)
    return path


@pytest.mark.parametrize("via_parent", [False, True])
def test_config_save_raises_oserror(tmp_path, monkeypatch, via_parent):
    config = tmp_path / "config.toml"
    if via_parent:
        config.symlink_to(_loop(tmp_path / "dir") / "config.toml")
    else:
        _loop(config)
    monkeypatch.setattr("gptme.config.user.config_path", str(config))

    with pytest.raises(OSError):  # noqa: PT011 - errno differs by Python version
        set_config_value("env.FOO", "bar")
    assert config.is_symlink()


def test_new_conversation_with_looping_workspace_loads_and_saves(tmp_path):
    workspace = _loop(tmp_path.resolve() / "workspace")
    # Through a symlinked parent, which must still be resolved.
    logdir = tmp_path / "alias"
    logdir.symlink_to(tmp_path, target_is_directory=True)

    config = ChatConfig.from_logdir(logdir)
    assert config.workspace == workspace

    config.save()
    assert (tmp_path / "config.toml").exists()

    # Resuming reads the saved [chat].workspace string; it must not be dropped.
    resumed = ChatConfig.from_logdir(logdir)
    assert resumed.workspace == workspace
    assert not resumed._degraded
    resumed.save()


def test_resuming_linked_workspace_with_looping_workspace_saves(tmp_path):
    logdir = tmp_path / "logs"
    logdir.mkdir()
    old = tmp_path / "old"
    old.mkdir()
    (logdir / "workspace").symlink_to(old, target_is_directory=True)
    config = ChatConfig(_logdir=logdir, workspace=_loop(tmp_path / "loop"))

    config.save()

    assert (logdir / "workspace").readlink() == tmp_path / "loop"


def test_chat_config_save_with_looping_config_raises_no_runtimeerror(tmp_path):
    logdir = tmp_path / "logs"
    logdir.mkdir()
    _loop(logdir / "config.toml")
    config = ChatConfig(_logdir=logdir, workspace=tmp_path)

    # 3.13+ replaces the link, earlier versions report OSError; never RuntimeError.
    with contextlib.suppress(OSError):
        config.save()


def test_tool_file_raises_valueerror(tmp_path):
    tool = _loop(tmp_path / "tool.py")
    with pytest.raises(ValueError, match="ool file"):
        _normalize_tool_allowlist([str(tool)])
    with pytest.raises(ValueError, match="ool file"):
        load_from_file(tool)


def test_read_root_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_READ_ROOT", str(_loop(tmp_path / "root")))
    root, error = _configured_read_root()
    assert root is None
    assert error is not None
    assert "Invalid GPTME_READ_ROOT" in error


def test_view_image_reports_error(tmp_path):
    msg = view_image(_loop(tmp_path / "img.png"))
    assert not msg.files
    assert "could not be resolved" in msg.content or "not found" in msg.content


def test_screenshot_path_raises_valueerror(tmp_path, monkeypatch):
    monkeypatch.setattr("gptme.tools.screenshot.OUTPUT_DIR", tmp_path / "out")
    with pytest.raises(ValueError, match="[Ss]creenshot path"):
        _validate_screenshot_path(_loop(tmp_path / "shot.png"))


def test_patch_many_rejects_call_without_writing(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("a\n")
    args = [str(good), str(_loop(tmp_path / "loop.txt"))]
    code = f"{HUNK}\n{HUNK}"

    # The policy-hook accessor must not raise either.
    get_patch_many_targets(ToolUse("patch_many", args, code))
    msgs = list(execute_patch_many(code, args, None))

    assert len(msgs) == 1
    assert "loop.txt" in msgs[0].content
    assert good.read_text() == "a\n"


def test_memory_root_reports_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(_loop(tmp_path / "memory")))
    call = ToolUse("memory", ["note"], "hello")
    prepare_pending_memory(call, workspace=tmp_path)  # must not raise

    msgs = list(execute_memory("hello", ["note"], None))
    assert msgs[-1].content.startswith("Error")


def test_saved_workspace_under_a_looping_ancestor_is_kept(tmp_path):
    workspace = _loop(tmp_path.resolve() / "loop") / "sub"
    config = ChatConfig.from_dict(
        {"chat": {"workspace": str(workspace)}}, create_workspace=False
    )
    assert config.workspace == workspace


def test_at_log_workspace_with_looping_link_loads(tmp_path):
    logdir = tmp_path.resolve()
    workspace = _loop(logdir / "workspace")
    config = ChatConfig.from_dict(
        {"_logdir": logdir, "chat": {"workspace": "@log"}}, create_workspace=False
    )
    assert config.workspace == workspace


def test_git_status_skips_looping_entry(tmp_path):
    from gptme.context.selector.file_selector import get_git_status_files

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _loop(tmp_path / "a")
    (tmp_path / "real.py").write_text("x = 1\n")

    status = get_git_status_files(tmp_path)

    assert status.get((tmp_path / "real.py").resolve()) == "untracked"


def test_artifact_path_with_loop_is_dropped(tmp_path):
    pytest.importorskip("flask")
    from gptme.server.artifacts_api import _normalize_workspace_path

    workspace = tmp_path.resolve()
    _loop(workspace / "a")

    # 3.13+ returns the looping path lexically; < 3.13 used to raise.
    assert _normalize_workspace_path("a", workspace) in (None, "a")
    assert _normalize_workspace_path("ok.txt", workspace) == "ok.txt"


def test_doctor_counts_looping_lesson_as_unreadable(tmp_path):
    from gptme.agent.doctor import DoctorReport, check_lessons

    lessons = tmp_path / "lessons"
    lessons.mkdir()
    _loop(lessons / "a.md")
    (lessons / "good.md").write_text("---\nmatch:\n  keywords: [x]\n---\n# Good\n")

    report = DoctorReport()
    check_lessons(tmp_path, report)

    assert any(
        "could not be read" in str(r) and "a.md" in str(r) for r in report.results
    )


def test_doctor_counts_looping_lesson_once_in_overlapping_dirs(tmp_path, monkeypatch):
    import gptme.agent.doctor as doctor
    from gptme.agent.doctor import DoctorReport, check_lessons

    real = doctor.resolve_path

    def eloop(path):  # what resolve_path raises for a loop on Python < 3.13
        if Path(path).suffix == ".md":
            raise OSError(40, "Too many levels of symbolic links", str(path))
        return real(path)

    monkeypatch.setattr(doctor, "resolve_path", eloop)

    tools = tmp_path / "lessons" / "tools"
    tools.mkdir(parents=True)
    _loop(tools / "a.md")
    (tmp_path / "alias").symlink_to(tools)
    (tmp_path / "gptme.toml").write_text(
        '[lessons]\ndirs = ["lessons/tools", "alias", "lessons/../lessons/tools"]\n'
    )

    report = DoctorReport()
    check_lessons(tmp_path, report)

    text = " ".join(str(r) for r in report.results)
    # _loop() creates two looping files: a.md and its partner other-a.md.
    # Both are counted once despite the three overlapping lesson dirs.
    text = " ".join(str(r) for r in report.results)
    assert "2 file(s) could not be read" in text, text
    assert "a.md, other-a.md" in text, text
    assert "frontmatter" not in text, text
