"""``gptme-util mcp strip-secrets``: opt-in cleanup of unopened conversation snapshots."""

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main

SECRET = "sk-live-0123456789"
OTHER_SECRET = "sk-other-9876543210"

USER_CONFIG = """\
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
command = "search-server"
args = ["--region", "eu"]
[mcp.servers.env]
API_KEY = "sk-live-0123456789"
LOG_LEVEL = "debug"

[[mcp.servers]]
name = "remote"
url = "https://mcp.example.com/mcp"
[mcp.servers.headers]
Authorization = "Bearer sk-live-0123456789"
"""


@pytest.fixture
def user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "config" / "config.toml"
    path.parent.mkdir()
    path.write_text(USER_CONFIG)
    monkeypatch.setattr("gptme.config.user.config_path", str(path))
    return path


def _conv(root: Path, name: str, body: str) -> Path:
    conv = root / name
    conv.mkdir(parents=True)
    path = conv / "config.toml"
    path.write_text(body)
    return path


def _run(*args: str):
    return CliRunner().invoke(main, ["mcp", "strip-secrets", *args])


INHERITED = f"""\
# my comment
[chat]
model = "openai/gpt-4o"

[mcp]
enabled = true

[[mcp.servers]]
name = "search"
command = "search-server"
args = ["--region", "eu"]
[mcp.servers.env]
API_KEY = "{SECRET}"
LOG_LEVEL = "debug"

[[mcp.servers]]
name = "remote"
url = "https://mcp.example.com/mcp"
[mcp.servers.headers]
Authorization = "Bearer {SECRET}"
"""


def test_preview_does_not_write_or_print_secrets(tmp_path, user_config):
    path = _conv(tmp_path / "logs", "a", INHERITED)
    before = path.read_bytes()

    result = _run(str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert path.read_bytes() == before
    assert SECRET not in result.output
    assert "env.API_KEY" in result.output
    assert "headers.Authorization" in result.output
    assert "Dry run" in result.output


def test_apply_removes_rows_that_repeat_global_and_is_idempotent(tmp_path, user_config):
    path = _conv(tmp_path / "logs", "a", INHERITED)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    text = path.read_text()
    assert SECRET not in text
    assert "# my comment" in text
    assert 'model = "openai/gpt-4o"' in text
    assert "search" not in text  # row repeated the global server: removed

    again = path.read_bytes()
    result = _run("--apply", str(tmp_path / "logs"))
    assert result.exit_code == 0, result.output
    assert path.read_bytes() == again
    assert "0 written" in result.output


def test_disabled_override_keeps_row_but_loses_secret(tmp_path, user_config):
    body = INHERITED.replace('name = "search"\n', 'name = "search"\nenabled = false\n')
    path = _conv(tmp_path / "logs", "a", body)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    text = path.read_text()
    assert SECRET not in text
    assert 'name = "search"' in text
    assert "enabled = false" in text
    assert 'LOG_LEVEL = "debug"' in text  # non-secret env kept


def test_conversation_only_and_changed_global_are_reported_and_kept(
    tmp_path, user_config
):
    body = f"""\
[mcp]
enabled = true

[[mcp.servers]]
name = "private"
command = "private-server"
[mcp.servers.env]
API_KEY = "{OTHER_SECRET}"

[[mcp.servers]]
name = "search"
command = "search-server@1"
args = ["--region", "eu"]
[mcp.servers.env]
API_KEY = "{SECRET}"
"""
    path = _conv(tmp_path / "logs", "a", body)
    before = path.read_bytes()

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert path.read_bytes() == before
    assert "kept: no current global server" in result.output
    assert "kept: global server differs" in result.output
    assert OTHER_SECRET not in result.output
    assert SECRET not in result.output


def test_mixed_file_cleans_inherited_and_keeps_conversation_only(tmp_path, user_config):
    body = (
        INHERITED
        + f"""
[[mcp.servers]]
name = "private"
command = "private-server"
[mcp.servers.env]
API_KEY = "{OTHER_SECRET}"
"""
    )
    path = _conv(tmp_path / "logs", "a", body)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    text = path.read_text()
    assert SECRET not in text
    assert OTHER_SECRET in text
    assert 'name = "private"' in text


def test_apply_skips_file_changed_after_planning(tmp_path, user_config, monkeypatch):
    path = _conv(tmp_path / "logs", "a", INHERITED)
    from gptme.mcp import snapshot_cleanup

    real_plan = snapshot_cleanup.plan_file

    def plan_then_edit(*args, **kwargs):
        report = real_plan(*args, **kwargs)
        path.write_text(path.read_text() + "\n# edited elsewhere\n")
        return report

    monkeypatch.setattr(snapshot_cleanup, "plan_file", plan_then_edit)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 1
    assert "changed-concurrently" in result.output
    assert "# edited elsewhere" in path.read_text()
    assert SECRET in path.read_text()  # not written over the concurrent edit


def test_symlinked_config_is_skipped(tmp_path, user_config):
    target = tmp_path / "elsewhere.toml"
    target.write_text(INHERITED)
    conv = tmp_path / "logs" / "a"
    conv.mkdir(parents=True)
    os.symlink(target, conv / "config.toml")

    result = _run("--apply", str(tmp_path / "logs"))

    assert "symlink" in result.output
    assert target.read_text() == INHERITED


def test_project_server_is_matched_through_conversation_workspace(
    tmp_path, user_config
):
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "gptme.toml").write_text(
        f"""\
[mcp]
enabled = true

[[mcp.servers]]
name = "proj"
command = "proj-server"
[mcp.servers.env]
API_KEY = "{OTHER_SECRET}"
"""
    )
    body = f"""\
[chat]
workspace = "{workspace}"

[mcp]
enabled = true

[[mcp.servers]]
name = "proj"
command = "proj-server"
[mcp.servers.env]
API_KEY = "{OTHER_SECRET}"
"""
    path = _conv(tmp_path / "logs", "a", body)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert OTHER_SECRET not in path.read_text()


def test_requires_explicit_root():
    result = CliRunner().invoke(main, ["mcp", "strip-secrets"])
    assert result.exit_code != 0


def test_missing_user_config_fails_without_creating_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    missing = tmp_path / "nowhere" / "config.toml"
    monkeypatch.setattr("gptme.config.user.config_path", str(missing))
    (tmp_path / "logs").mkdir()

    result = _run(str(tmp_path / "logs"))

    assert result.exit_code != 0
    assert not missing.exists()
