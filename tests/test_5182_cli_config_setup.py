"""Regressions for gptme/gptme#5182 rows 1-4 (config/CLI setup).

1. ``gptme init --template X --force`` failed on a non-empty directory because
   the template was cloned straight into it.
2. On resume, ``-w .`` was ignored: a workspace equal to the cwd looked like
   the default, so the saved workspace won.
3. ``tool_format`` was picked before ``init_model()`` auto-detected the
   provider, so key-only users got ``markdown`` while ``-m openai`` got
   ``tool`` for the same model.
4. The auto-detected model was not saved, so adding another provider's API key
   moved an existing conversation to that provider on resume.
"""

import importlib
import os
import stat
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import gptme.cli.cmd_init as cmd_init
from gptme.config import ChatConfig, setup_config_from_cli
from gptme.init import init_model


@pytest.fixture(autouse=True)
def isolate(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local/share"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local/state"))
    for k in list(os.environ):
        if k.endswith("_API_KEY") or k in (
            "MODEL",
            "GPTME_MODEL",
            "TOOL_FORMAT",
            "GPTME_TOOL_FORMAT",
            "TOOL_ALLOWLIST",
            "GPTME_TOOL_ALLOWLIST",
            "GPTME_CONTEXT_LENGTH",
        ):
            monkeypatch.delenv(k, raising=False)
    import gptme.config as config_module
    import gptme.config.user as user_module
    from gptme.config.core import _config_var

    cfg = home / ".config" / "gptme" / "config.toml"
    monkeypatch.setattr(user_module, "config_path", str(cfg))
    monkeypatch.setattr(config_module, "config_path", str(cfg))
    token = _config_var.set(None)
    cwd = os.getcwd()
    try:
        yield
    finally:
        _config_var.reset(token)
        os.chdir(cwd)


def _make_template_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "tmpl-src"
    repo.mkdir()
    (repo / "gptme.toml").write_text('[agent]\nname = "template"\n')
    (repo / "README.md").write_text("# template\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo)]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [*git, "-c", "commit.gpgsign=false", "commit", "-qm", "init"], check=True
    )
    return repo


def test_init_template_force_into_nonempty_dir(tmp_path, monkeypatch):
    src = _make_template_repo(tmp_path)
    real_run = subprocess.run

    def fake_run(cmd, *a, **kw):
        cmd = [str(src) if str(c).startswith("https://github.com/") else c for c in cmd]
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(cmd_init.shutil, "which", lambda name: None)  # no gh
    monkeypatch.setattr(cmd_init.subprocess, "run", fake_run)

    target = tmp_path / "proj"
    target.mkdir()
    (target / "notes.txt").write_text("existing user file\n")
    own_git = target / ".git"
    own_git.mkdir()
    (own_git / "HEAD").write_text("ref: refs/heads/master\n")

    r = CliRunner().invoke(cmd_init.main, [str(target), "--template", "org/tmpl"])
    assert r.exit_code == 1 and "Use --force" in r.output

    r = CliRunner().invoke(
        cmd_init.main, [str(target), "--template", "org/tmpl", "--force"]
    )
    assert r.exit_code == 0, r.output
    assert (target / "gptme.toml").exists()
    assert (target / "notes.txt").read_text() == "existing user file\n"
    # The target's own git repo survives; the template's history is not copied.
    assert (own_git / "HEAD").read_text() == "ref: refs/heads/master\n"


def test_init_template_replaces_symlink_instead_of_writing_through(
    tmp_path, monkeypatch
):
    src = _make_template_repo(tmp_path)
    real_run = subprocess.run

    def fake_run(cmd, *a, **kw):
        cmd = [str(src) if str(c).startswith("https://github.com/") else c for c in cmd]
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(cmd_init.shutil, "which", lambda name: None)
    monkeypatch.setattr(cmd_init.subprocess, "run", fake_run)

    outside = tmp_path / "elsewhere.md"
    outside.write_text("keep me\n")
    target = tmp_path / "proj"
    target.mkdir()
    try:
        (target / "README.md").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")

    r = CliRunner().invoke(
        cmd_init.main, [str(target), "--template", "org/tmpl", "--force"]
    )
    assert r.exit_code == 0, r.output
    assert outside.read_text() == "keep me\n"
    assert not (target / "README.md").is_symlink()


@pytest.mark.parametrize("filename", ["README.md", "AGENTS.md", "gptme.toml"])
@pytest.mark.parametrize("linked", [False, True])
def test_template_does_not_rewrite_files_it_did_not_supply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, linked: bool
) -> None:
    target = tmp_path / "proj"
    target.mkdir()
    content = (
        '[agent]\nname = "original"\n' if filename.endswith("toml") else "# original\n"
    )
    outside = tmp_path / filename
    outside.write_text(content)
    if linked:
        try:
            (target / filename).symlink_to(outside)
        except OSError as exc:
            pytest.skip(f"Symlinks unavailable: {exc}")
    else:
        (target / filename).write_text(content)

    def fake_clone(cmd, **kwargs):
        clone = Path(cmd[-1])
        clone.mkdir()
        (clone / "notes.txt").write_text("template content\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cmd_init.subprocess, "run", fake_clone)
    result = CliRunner().invoke(
        cmd_init.main, [str(target), "--template", "org/tmpl", "--force"]
    )
    assert result.exit_code == 0, result.output
    assert outside.read_text() == content
    assert (target / filename).read_text() == content


@pytest.mark.parametrize("filename", ["README.md", "AGENTS.md", "gptme.toml"])
def test_template_does_not_personalize_supplied_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    outside = tmp_path / filename
    content = (
        '[agent]\nname = "original"\n' if filename.endswith("toml") else "# original\n"
    )
    outside.write_text(content)

    def fake_clone(cmd, **kwargs):
        clone = Path(cmd[-1])
        clone.mkdir()
        try:
            (clone / filename).symlink_to(outside)
        except OSError as exc:
            pytest.skip(f"Symlinks unavailable: {exc}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cmd_init.subprocess, "run", fake_clone)
    target = tmp_path / "proj"
    result = CliRunner().invoke(cmd_init.main, [str(target), "--template", "org/tmpl"])
    assert result.exit_code == 0, result.output
    assert outside.read_text() == content
    assert (target / filename).is_symlink()


@pytest.mark.parametrize("linked_source", [False, True])
def test_template_refuses_to_replace_existing_directory(
    tmp_path: Path, linked_source: bool
) -> None:
    src, dst = tmp_path / "template", tmp_path / "proj"
    src.mkdir()
    docs = dst / "docs"
    docs.mkdir(parents=True)
    (docs / "notes.txt").write_text("preserve user work\n")
    if linked_source:
        shared = tmp_path / "shared"
        shared.mkdir()
        try:
            (src / "docs").symlink_to(shared, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"Symlinks unavailable: {exc}")
    else:
        (src / "docs").write_text("template file\n")

    with pytest.raises(cmd_init.click.ClickException, match="existing directory"):
        cmd_init._copy_template_tree(src, dst)
    assert not docs.is_symlink()
    assert (docs / "notes.txt").read_text() == "preserve user work\n"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO")
def test_template_replaces_fifo_without_opening_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = tmp_path / "template", tmp_path / "proj"
    src.mkdir()
    dst.mkdir()
    (src / "README.md").write_text("template\n")
    os.mkfifo(dst / "README.md")
    real_copy = cmd_init.shutil.copy2
    copied_to = []

    def checked_copy(source, destination, **kwargs):
        # Copying onto the FIFO would block; it must be replaced atomically.
        assert Path(destination) != dst / "README.md"
        copied_to.append(Path(destination))
        return real_copy(source, destination, **kwargs)

    monkeypatch.setattr(cmd_init.shutil, "copy2", checked_copy)
    cmd_init._copy_template_tree(src, dst)
    assert copied_to
    assert (dst / "README.md").read_text() == "template\n"
    assert not stat.S_ISFIFO((dst / "README.md").lstat().st_mode)


@pytest.mark.parametrize("existing", ["file", "symlink"])
def test_template_copy_failure_keeps_original(
    tmp_path, monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    src, dst = tmp_path / "template", tmp_path / "proj"
    src.mkdir()
    dst.mkdir()
    (src / "gptme.toml").write_text("template\n")
    victim = dst / "gptme.toml"
    original = "USER ORIGINAL\n"
    outside = tmp_path / "outside.toml"
    outside.write_text(original)
    if existing == "symlink":
        try:
            victim.symlink_to(outside)
        except OSError as exc:
            pytest.skip(f"Symlinks unavailable: {exc}")
    else:
        victim.write_text(original)

    def fail_copy(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cmd_init.shutil, "copy2", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        cmd_init._copy_template_tree(src, dst)

    assert victim.exists()
    assert victim.read_text() == original
    assert outside.read_text() == original
    # No partial temporary copies were left behind.
    assert sorted(p.name for p in dst.iterdir()) == ["gptme.toml"]


def test_template_dir_over_file_failure_keeps_original(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A template directory replacing a user file must not delete it first."""
    src, dst = tmp_path / "template", tmp_path / "proj"
    (src / "docs").mkdir(parents=True)
    (src / "docs" / "index.md").write_text("template\n")
    dst.mkdir()
    (dst / "docs").write_text("USER ORIGINAL\n")

    def fail_copy(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cmd_init.shutil, "copy2", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        cmd_init._copy_template_tree(src, dst)

    assert (dst / "docs").read_text() == "USER ORIGINAL\n"
    assert sorted(p.name for p in dst.iterdir()) == ["docs"]


def test_template_dir_replaces_file(tmp_path) -> None:
    src, dst = tmp_path / "template", tmp_path / "proj"
    (src / "docs").mkdir(parents=True)
    (src / "docs" / "index.md").write_text("template\n")
    dst.mkdir()
    (dst / "docs").write_text("USER ORIGINAL\n")

    cmd_init._copy_template_tree(src, dst)

    assert (dst / "docs" / "index.md").read_text() == "template\n"
    assert sorted(p.name for p in dst.iterdir()) == ["docs"]


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("rollback_fails", [False, True])
def test_template_dir_publish_failure_preserves_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    interrupted: bool,
    rollback_fails: bool,
) -> None:
    src, dst = tmp_path / "template", tmp_path / "proj"
    (src / "docs").mkdir(parents=True)
    (src / "docs" / "index.md").write_text("template\n")
    dst.mkdir()
    victim = dst / "docs"
    victim.write_text("USER ORIGINAL\n")
    real_replace = cmd_init.os.replace

    def fail_publish(source: Path, destination: Path) -> None:
        if source.name == "new":
            if interrupted:
                raise KeyboardInterrupt("interrupted publication")
            raise OSError("publication failed")
        if source.name == "old" and rollback_fails:
            raise OSError("rollback failed")
        real_replace(source, destination)

    monkeypatch.setattr(cmd_init.os, "replace", fail_publish)
    with pytest.raises((KeyboardInterrupt, OSError)):
        cmd_init._copy_template_tree(src, dst)

    if rollback_fails:
        backups = list(dst.glob(".gptme-init-copy-*/old"))
        assert len(backups) == 1
        assert backups[0].read_text() == "USER ORIGINAL\n"
        assert str(backups[0]) in capsys.readouterr().err
    else:
        assert victim.read_text() == "USER ORIGINAL\n"
        assert sorted(p.name for p in dst.iterdir()) == ["docs"]


def test_template_reports_original_left_by_an_interrupted_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A hard kill mid-swap leaves the original in a hidden folder: say where."""
    src, dst = tmp_path / "template", tmp_path / "proj"
    src.mkdir()
    (src / "README.md").write_text("template\n")
    leftover = dst / ".gptme-init-copy-abc123" / "old"
    leftover.parent.mkdir(parents=True)
    leftover.write_text("USER ORIGINAL\n")
    empty = dst / ".gptme-init-copy-def456"
    empty.mkdir()

    cmd_init._copy_template_tree(src, dst)

    err = capsys.readouterr().err
    assert str(leftover) in err
    assert str(empty) not in err
    # Never touched: the user decides what to do with it.
    assert leftover.read_text() == "USER ORIGINAL\n"


def test_template_fixture_ignores_global_commit_signing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_config = tmp_path / "gitconfig"
    global_config.write_text(
        "[commit]\n gpgsign = true\n[gpg]\n program = missing-gpg\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    assert (_make_template_repo(tmp_path) / "README.md").read_text() == "# template\n"


@pytest.mark.parametrize("directory_source", [False, True])
def test_template_rejects_destination_junction_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory_source: bool
) -> None:
    src = tmp_path / "template"
    src.mkdir()
    if directory_source:
        (src / "tasks").mkdir()
        (src / "tasks/README.md").write_text("template\n")
    else:
        (src / "tasks").write_text("template\n")
    dst = tmp_path / "proj"
    tasks = dst / "tasks"
    tasks.mkdir(parents=True)
    (tasks / "README.md").write_text("preserve me\n")
    original_lstat = Path.lstat

    def junction_lstat(path, *args, **kwargs):
        result = original_lstat(path, *args, **kwargs)
        if path == tasks:
            return SimpleNamespace(st_mode=result.st_mode, st_reparse_tag=0xA0000003)
        return result

    monkeypatch.setattr(Path, "lstat", junction_lstat)
    assert not tasks.is_symlink()
    with pytest.raises(cmd_init.click.ClickException, match="junction directory"):
        cmd_init._copy_template_tree(src, dst)
    assert (tasks / "README.md").read_text() == "preserve me\n"


@pytest.mark.parametrize("env_workspace", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_cli_resume_workspace_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
    env_workspace: bool,
) -> None:
    from gptme.cli.main import main

    ws_a, ws_b = tmp_path / "a", tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    os.chdir(ws_a)
    setup_config_from_cli(workspace=ws_a, logdir=logs / "conv", model="openai/gpt-4o")
    (logs / "conv/conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')
    os.chdir(ws_b)
    if env_workspace:
        monkeypatch.setenv("GPTME_WORKSPACE", str(ws_b))
    else:
        monkeypatch.delenv("GPTME_WORKSPACE", raising=False)
    seen = []

    def fake_chat(*args, **kwargs):
        seen.append(args[3])

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    monkeypatch.setattr("gptme.tools.init_tools", lambda *args, **kwargs: [])
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **kwargs: None)
    # Logging setup replaces process-wide handlers; workspace selection does
    # not need it, and leaving a stdout handler breaks later JSON CLI tests.
    monkeypatch.setattr("gptme.init.init_logging", lambda *args, **kwargs: None)
    result = CliRunner().invoke(
        main, ["--resume", "--name", "conv", *(["-w", "."] if explicit else [])]
    )
    assert result.exit_code == 0, result.output
    expected = (ws_b if explicit else ws_a).resolve()
    assert [Path(p).resolve() for p in seen] == [expected]
    from gptme.config.chat import ChatConfig

    assert ChatConfig.from_logdir(logs / "conv").workspace.resolve() == expected
    assert (logs / "conv/workspace").resolve() == expected


@pytest.mark.parametrize("explicit", [False, True])
def test_tui_resume_workspace_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    """`gptme-tui -r conv` runs in the saved workspace; `-w .` moves it."""
    pytest.importorskip("textual")
    from gptme.tui import main as tui_main
    from gptme.tui.app import GptmeApp

    ws_a, ws_b = tmp_path / "a", tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    os.chdir(ws_a)
    setup_config_from_cli(workspace=ws_a, logdir=logs / "conv", model="openai/gpt-4o")
    (logs / "conv/conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')
    os.chdir(ws_b)

    monkeypatch.setattr(tui_main, "init", lambda *args, **kwargs: None)
    monkeypatch.setattr(tui_main, "init_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(tui_main, "set_output_format", lambda *args: None)
    monkeypatch.setattr(tui_main, "_finish_session", lambda *args: None)
    # It replaces the process-wide SIGINT handler and would leave it to later tests.
    monkeypatch.setattr(tui_main, "_quiet_sigint_during_shutdown", nullcontext)
    ran_in: list[tuple[Path, Path]] = []
    monkeypatch.setattr(
        GptmeApp,
        "run",
        lambda self, **kwargs: ran_in.append((self.workspace.resolve(), Path.cwd())),
    )
    result = CliRunner().invoke(
        tui_main.main, ["--resume", "conv", *(["-w", "."] if explicit else [])]
    )
    assert result.exit_code == 0, result.output
    expected = (ws_b if explicit else ws_a).resolve()
    assert ran_in == [(expected, expected)]
    assert ChatConfig.from_logdir(logs / "conv").workspace.resolve() == expected


def test_tui_resume_missing_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deleted saved workspace is one clear error; a bad -w is never saved."""
    pytest.importorskip("textual")
    from gptme.tui import main as tui_main

    ws = tmp_path / "gone"
    ws.mkdir()
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    monkeypatch.setattr(tui_main, "init_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(tui_main, "set_output_format", lambda *args: None)
    setup_config_from_cli(workspace=ws, logdir=logs / "conv", model="openai/gpt-4o")
    (logs / "conv/conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')

    os.chdir(tmp_path)
    result = CliRunner().invoke(tui_main.main, ["-r", "conv", "-w", "typo"])
    assert result.exit_code == 2, result.output
    assert "Workspace is not a directory" in result.output
    assert ChatConfig.from_logdir(logs / "conv").workspace.resolve() == ws.resolve()

    # A new conversation with a bad -w leaves no empty directory behind.
    result = CliRunner().invoke(tui_main.main, ["-w", "typo"])
    assert result.exit_code == 2, result.output
    assert [p.name for p in logs.iterdir()] == ["conv"]

    ws.rmdir()
    result = CliRunner().invoke(tui_main.main, ["-r", "conv"])
    assert result.exit_code == 1, result.output
    assert "does not exist" in result.output
    assert "pass -w DIR" in result.output


def test_resume_honours_explicit_workspace_equal_to_cwd(tmp_path):
    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()
    logdir = tmp_path / "logs" / "conv"

    os.chdir(ws_a)
    setup_config_from_cli(workspace=ws_a, logdir=logdir, model="openai/gpt-4o")

    # cd b && gptme --resume --name conv -w .
    os.chdir(ws_b)
    cfg = setup_config_from_cli(
        workspace=ws_b.resolve(), logdir=logdir, workspace_explicit=True
    )
    assert cfg.chat is not None
    assert cfg.chat.workspace.resolve() == ws_b.resolve()


def test_resume_without_workspace_flag_keeps_saved_workspace(tmp_path):
    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()
    logdir = tmp_path / "logs" / "conv"

    os.chdir(ws_a)
    setup_config_from_cli(workspace=ws_a, logdir=logdir, model="openai/gpt-4o")

    # cd b && gptme --resume --name conv   (main passes cwd, not explicit)
    os.chdir(ws_b)
    cfg = setup_config_from_cli(workspace=ws_b.resolve(), logdir=logdir)
    assert cfg.chat is not None
    assert cfg.chat.workspace.resolve() == ws_a.resolve()


@pytest.mark.parametrize("explicit", [False, True])
def test_resume_loads_project_config_of_its_workspace(tmp_path, explicit):
    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    for ws in (ws_a, ws_b):
        ws.mkdir()
        (ws / "gptme.toml").write_text(f'[env]\nMARKER = "{ws.name}"\n')
    logdir = tmp_path / "logs" / "conv"

    os.chdir(ws_a)
    setup_config_from_cli(workspace=ws_a, logdir=logdir, model="openai/gpt-4o")

    # cd b && gptme --resume --name conv [-w .]
    os.chdir(ws_b)
    cfg = setup_config_from_cli(
        workspace=Path.cwd(), logdir=logdir, workspace_explicit=explicit
    )
    assert cfg.get_env("MARKER") == ("b" if explicit else "a")


def test_autodetected_provider_gets_its_default_tool_format(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    ws = tmp_path / "ws"
    ws.mkdir()

    explicit = setup_config_from_cli(
        workspace=ws, logdir=tmp_path / "logs" / "explicit", model="openai"
    )
    assert explicit.chat is not None
    assert explicit.chat.tool_format == "tool"

    auto = setup_config_from_cli(workspace=ws, logdir=tmp_path / "logs" / "auto")
    assert auto.chat is not None
    assert auto.chat.model is None  # still left for init_model() to choose
    assert auto.chat.tool_format == explicit.chat.tool_format


def test_autodetected_model_is_kept_on_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("gptme.init.init_llm", lambda provider: None)
    monkeypatch.setattr("gptme.init.set_default_model", lambda model: None)
    ws = tmp_path / "ws"
    ws.mkdir()
    logdir = tmp_path / "logs" / "conv"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    first = setup_config_from_cli(workspace=ws, logdir=logdir, interactive=False)
    assert first.chat is not None
    init_model(first.chat.model)
    assert first.chat.model is not None
    assert first.chat.model.startswith("anthropic/")

    # openai comes before anthropic in the detection order.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    resumed = setup_config_from_cli(workspace=ws, logdir=logdir, interactive=True)
    assert resumed.chat is not None
    assert resumed.chat.model == first.chat.model


def test_saving_autodetected_model_keeps_saved_run_modes(tmp_path, monkeypatch):
    """A conversation from before the model was saved, resumed in another mode."""
    monkeypatch.setattr("gptme.init.init_llm", lambda provider: None)
    monkeypatch.setattr("gptme.init.set_default_model", lambda model: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    ws = tmp_path / "ws"
    ws.mkdir()
    logdir = tmp_path / "logs" / "conv"

    setup_config_from_cli(workspace=ws, logdir=logdir, interactive=True)
    resumed = setup_config_from_cli(
        workspace=ws, logdir=logdir, interactive=False, no_confirm=True
    )
    assert resumed.chat is not None
    init_model(resumed.chat.model)

    saved = ChatConfig.from_logdir(logdir)
    assert saved.model == resumed.chat.model
    assert saved.model is not None
    assert saved.interactive
    assert not saved.no_confirm


def test_no_credentials_falls_back_to_markdown(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = setup_config_from_cli(workspace=ws, logdir=tmp_path / "logs" / "c")
    assert cfg.chat is not None
    assert cfg.chat.tool_format == "markdown"
