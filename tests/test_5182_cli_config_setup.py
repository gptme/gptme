"""Regressions for gptme/gptme#5182 rows 1-3 (config/CLI setup).

1. ``gptme init --template X --force`` failed on a non-empty directory because
   the template was cloned straight into it.
2. On resume, ``-w .`` was ignored: a workspace equal to the cwd looked like
   the default, so the saved workspace won.
3. ``tool_format`` was picked before ``init_model()`` auto-detected the
   provider, so key-only users got ``markdown`` while ``-m openai`` got
   ``tool`` for the same model.
"""

import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

import gptme.cli.cmd_init as cmd_init
from gptme.config import setup_config_from_cli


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
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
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
    (target / "README.md").symlink_to(outside)

    r = CliRunner().invoke(
        cmd_init.main, [str(target), "--template", "org/tmpl", "--force"]
    )
    assert r.exit_code == 0, r.output
    assert outside.read_text() == "keep me\n"
    assert not (target / "README.md").is_symlink()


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


def test_no_credentials_falls_back_to_markdown(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = setup_config_from_cli(workspace=ws, logdir=tmp_path / "logs" / "c")
    assert cfg.chat is not None
    assert cfg.chat.tool_format == "markdown"
