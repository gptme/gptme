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


def test_symlinked_child_directory_is_not_followed(tmp_path, user_config):
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "config.toml"
    target.write_text(INHERITED)
    logs = tmp_path / "logs"
    logs.mkdir()
    os.symlink(outside, logs / "link")

    result = _run("--apply", str(logs))

    assert result.exit_code == 0, result.output
    assert target.read_text() == INHERITED
    assert str(outside) not in result.output
    assert f"{logs / 'link'} [skipped]" in result.output
    assert "1 skipped" in result.output


def test_preview_does_not_strip_unknown_user_keys(
    tmp_path, user_config, monkeypatch: pytest.MonkeyPatch
):
    user_config.write_text(USER_CONFIG + "\n[unknown_section]\nfoo = 1\n")
    before = user_config.read_bytes()
    _conv(tmp_path / "logs", "a", INHERITED)

    result = _run(str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert user_config.read_bytes() == before


def test_log_workspace_uses_conversation_project(tmp_path, user_config):
    body = INHERITED.replace("[chat]", '[chat]\nworkspace = "@log"')
    path = _conv(tmp_path / "logs", "a", body)
    workspace = path.parent / "workspace"
    workspace.mkdir()
    # The project overrides "search": the saved row is not an inherited copy of
    # the user server, so it must be kept.
    (workspace / "gptme.toml").write_text(
        f"""\
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
command = "search-server@2"
args = ["--region", "eu"]
[mcp.servers.env]
API_KEY = "{SECRET}"
"""
    )
    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    text = path.read_text()
    # "search" is overridden by the project, so it is not an inherited copy and
    # its secret stays; "remote" still matches the user config and is removed.
    assert "kept: global server differs" in result.output
    assert 'command = "search-server"' in text
    assert SECRET in text
    assert "remote" not in text


def test_summary_counts_rows_left_in_place_in_mixed_file(tmp_path, user_config):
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
    _conv(tmp_path / "logs", "a", body)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert "1 secret-bearing row(s) left in place in 1 file(s)" in result.output


def test_summary_counts_files_with_kept_rows_not_kept_status(tmp_path, user_config):
    """A file can be APPLIED and still hold a row left in place."""
    kept = (
        INHERITED
        + f"""
[[mcp.servers]]
name = "private"
command = "private-server"
[mcp.servers.env]
API_KEY = "{OTHER_SECRET}"
"""
    )
    _conv(tmp_path / "logs", "a", kept)
    _conv(tmp_path / "logs", "b", INHERITED)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert "2 written" in result.output
    # The kept row lives in a file whose status is APPLIED, so counting
    # KEPT-status files would report 0.
    assert "1 secret-bearing row(s) left in place in 1 file(s)" in result.output


def test_apply_write_failure_exits_nonzero(tmp_path, user_config, monkeypatch):
    path = _conv(tmp_path / "logs", "a", INHERITED)

    def fail_replace(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("gptme.mcp.snapshot_cleanup.os.replace", fail_replace)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 1
    assert "write failed: OSError" in result.output
    assert SECRET in path.read_text()


def test_requires_explicit_root():
    result = CliRunner().invoke(main, ["mcp", "strip-secrets"])
    assert result.exit_code != 0


def test_missing_user_config_is_not_created_and_strips_nothing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    missing = tmp_path / "nowhere" / "config.toml"
    monkeypatch.setattr("gptme.config.user.config_path", str(missing))
    path = _conv(tmp_path / "logs", "a", INHERITED)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert "kept: no current global server" in result.output
    assert not missing.exists()
    assert SECRET in path.read_text()


def test_servers_in_the_local_layer_are_matched(tmp_path, user_config):
    """config.local.toml is merged into the user config, so its servers are
    globals for this command even when config.toml does not exist."""
    user_config.unlink()
    user_config.parent.joinpath("config.local.toml").write_text(USER_CONFIG)
    path = _conv(tmp_path / "logs", "a", INHERITED)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert SECRET not in path.read_text()


def _fake_group(fd: int, real_fstat, gid_offset: int = 1) -> os.stat_result:
    st = real_fstat(fd)
    return os.stat_result(
        (
            st.st_mode,
            st.st_ino,
            st.st_dev,
            st.st_nlink,
            st.st_uid,
            st.st_gid + gid_offset,
            st.st_size,
            st.st_atime,
            st.st_mtime,
            st.st_ctime,
        )
    )


def test_apply_restores_destination_group_before_keeping_group_bits(
    tmp_path, user_config, monkeypatch: pytest.MonkeyPatch
):
    """mkstemp creates the file in the directory's group, so a 0640 replacement
    must move it back to the destination's group before it is published."""
    path = _conv(tmp_path / "logs", "a", INHERITED)
    path.chmod(0o640)
    destination_gid = path.stat().st_gid

    calls: list[tuple[int, int]] = []
    real_fstat = os.fstat

    def fake_fstat(fd: int):
        return _fake_group(fd, real_fstat)

    def fake_fchown(fd: int, uid: int, gid: int) -> None:
        calls.append((uid, gid))

    monkeypatch.setattr("gptme.mcp.snapshot_cleanup.os.fstat", fake_fstat)
    monkeypatch.setattr("gptme.mcp.snapshot_cleanup.os.fchown", fake_fchown)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert calls == [(-1, destination_gid)]
    assert path.stat().st_mode & 0o777 == 0o640


def test_apply_does_not_move_group_when_mode_gives_group_nothing_extra(
    tmp_path, user_config, monkeypatch: pytest.MonkeyPatch
):
    path = _conv(tmp_path / "logs", "a", INHERITED)
    path.chmod(0o600)

    calls: list[tuple[int, int]] = []
    real_fstat = os.fstat

    def fake_fstat(fd: int):
        return _fake_group(fd, real_fstat)

    def fake_fchown(fd: int, uid: int, gid: int) -> None:
        calls.append((uid, gid))

    monkeypatch.setattr("gptme.mcp.snapshot_cleanup.os.fstat", fake_fstat)
    monkeypatch.setattr("gptme.mcp.snapshot_cleanup.os.fchown", fake_fchown)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert calls == []
    assert path.stat().st_mode & 0o777 == 0o600


def test_utf8_bom_is_accepted_and_kept(tmp_path, user_config):
    """Older editors add a BOM, which tomlkit rejects: it must be stripped to
    read the file and restored on write."""
    path = _conv(tmp_path / "logs", "a", INHERITED)
    path.write_bytes(b"\xef\xbb\xbf" + INHERITED.encode("utf-8"))

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    written = path.read_bytes()
    assert written.startswith(b"\xef\xbb\xbf")
    assert SECRET not in written.decode("utf-8")


def test_unreadable_config_is_unverified_and_exits_nonzero(tmp_path, user_config):
    """A file the command cannot decode may still hold credentials; it must not
    be reported as a successful skip."""
    path = _conv(tmp_path / "logs", "a", INHERITED)
    path.write_bytes(INHERITED.encode("latin-1") + b"\n# caf\xe9\n")

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 1
    assert "unverified" in result.output
    assert "unreadable: UnicodeDecodeError" in result.output
    assert SECRET in path.read_text(encoding="latin-1")


def test_unloadable_project_config_is_unverified_and_exits_nonzero(
    tmp_path, user_config
):
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "gptme.toml").write_text("[mcp\nbroken = \n")
    body = INHERITED.replace("[chat]", f'[chat]\nworkspace = "{workspace}"')
    path = _conv(tmp_path / "logs", "a", body)

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 1
    assert "unverified" in result.output
    assert "could not load project config" in result.output
    assert SECRET in path.read_text()


_NEEDS_MODES = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root ignores modes"
)


@_NEEDS_MODES
def test_unreadable_project_config_is_unverified_and_keeps_the_row(
    tmp_path, user_config
):
    """An unreadable gptme.toml is not an absent one: it may hold the project
    server that overrides the user's, which makes the saved row not inherited."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    project = workspace / "gptme.toml"
    project.write_text("[mcp]\nenabled = true\n")
    body = INHERITED.replace("[chat]", f'[chat]\nworkspace = "{workspace}"')
    path = _conv(tmp_path / "logs", "a", body)
    project.chmod(0)
    try:
        result = _run("--apply", str(tmp_path / "logs"))
    finally:
        project.chmod(0o600)

    assert result.exit_code == 1, result.output
    assert "1 unverified" in result.output
    assert "could not load project config: PermissionError" in result.output
    assert SECRET in path.read_text()


def test_unlistable_root_is_unverified_and_the_other_roots_are_cleaned(
    tmp_path, user_config, monkeypatch
):
    """A root that cannot be listed was never checked. The path argument already
    refuses an unreadable directory, so this is the race or ACL case where
    listing fails after that check."""
    locked = tmp_path / "locked"
    locked.mkdir()
    good = _conv(tmp_path / "logs", "b", INHERITED)
    real_iterdir = Path.iterdir

    def iterdir(self):
        if self == locked:
            raise PermissionError(13, "Permission denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)

    result = _run("--apply", str(locked), str(tmp_path / "logs"))

    assert result.exit_code == 1, result.output
    assert "1 unverified" in result.output
    assert "cannot list directory: PermissionError" in result.output
    assert "No conversations found" not in result.output
    assert SECRET not in good.read_text()


@pytest.mark.parametrize("through_link", [False, True])
def test_live_user_config_is_refused(tmp_path, user_config, through_link):
    """Every global server matches itself: cleaning the user config would delete
    the servers and the only copy of their credentials."""
    root = user_config.parent
    if through_link:  # dotfiles: ~/.config/gptme/config.toml links to the root
        root = tmp_path / "dotfiles"
        root.mkdir()
        user_config.rename(root / "config.toml")
        user_config.symlink_to(root / "config.toml")

    result = _run("--apply", str(root))

    assert result.exit_code == 1, result.output
    assert "this is your user config" in result.output
    assert user_config.read_text() == USER_CONFIG


@pytest.mark.parametrize("workspace", ["~nosuchuser-gptme/x", "/a\\u0000b", "LOOP"])
def test_bad_workspace_does_not_stop_the_run(tmp_path, user_config, workspace):
    if workspace == "LOOP":
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        workspace = str(loop)
    logs = tmp_path / "logs"
    model = 'model = "openai/gpt-4o"\n'
    bad = _conv(
        logs, "a", INHERITED.replace(model, f'{model}workspace = "{workspace}"\n')
    )
    before = bad.read_text()
    good = _conv(logs, "b", INHERITED)

    result = _run("--apply", str(logs))

    assert SECRET not in good.read_text()
    assert "1 written" in result.output
    if bad.read_text() == before:  # Python >= 3.13 resolves a symlink loop
        assert result.exit_code == 1
        assert "1 unverified" in result.output


@_NEEDS_MODES
def test_unreadable_conversation_directory_does_not_stop_the_run(tmp_path, user_config):
    logs = tmp_path / "logs"
    locked = _conv(logs, "a", INHERITED).parent
    good = _conv(logs, "b", INHERITED)
    locked.chmod(0)
    try:
        result = _run("--apply", str(logs))
    finally:
        locked.chmod(0o700)

    assert result.exit_code == 1, result.output
    assert "1 written" in result.output
    assert "1 unverified" in result.output
    assert SECRET not in good.read_text()


def test_layout_without_mcp_header_is_cleaned(tmp_path, user_config):
    path = _conv(
        tmp_path / "logs", "a", INHERITED.replace("[mcp]\nenabled = true\n", "")
    )

    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 0, result.output
    assert SECRET not in path.read_text()


def test_credentials_it_does_not_recognise_are_not_called_clean(tmp_path, user_config):
    _conv(
        tmp_path / "logs",
        "a",
        f'[mcp]\n[[mcp.servers]]\nname = "x"\ncommand = "x"\nargs = ["{SECRET}"]\n',
    )
    result = _run(str(tmp_path / "logs"))
    assert "1 with no recognised secret env/header keys" in result.output
    assert "without secrets" not in result.output


def test_apply_waits_for_the_conversation_config_lock(
    tmp_path, user_config, monkeypatch
):
    from contextlib import contextmanager

    path = _conv(tmp_path / "logs", "a", INHERITED)
    edited = INHERITED.replace("# my comment", "# edited by the lock holder")

    @contextmanager
    def lock(logdir):
        assert logdir == path.parent
        path.write_text(edited)  # what the previous holder wrote
        yield

    monkeypatch.setattr("gptme.mcp.snapshot_cleanup.chat_config_lock", lock)
    result = _run("--apply", str(tmp_path / "logs"))

    assert result.exit_code == 1, result.output
    assert "1 changed during run" in result.output
    assert path.read_text() == edited


def test_no_conversations_is_said(tmp_path, user_config):
    empty = tmp_path / "empty"
    empty.mkdir()
    result = _run(str(empty))
    assert result.exit_code == 0, result.output
    assert "No conversations found" in result.output


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
def test_fifo_conversation_config_is_unverified_not_hanging(tmp_path, user_config):
    conv = tmp_path / "logs" / "a"
    conv.mkdir(parents=True)
    os.mkfifo(conv / "config.toml")

    result = _run(str(tmp_path / "logs"))
    assert result.exit_code == 1, result.output
    assert "not a regular file" in result.output


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
def test_fifo_project_config_is_unverified_not_hanging(tmp_path, user_config):
    workspace = tmp_path / "project"
    workspace.mkdir()
    os.mkfifo(workspace / "gptme.toml")
    _conv(
        tmp_path / "logs",
        "a",
        INHERITED.replace("[chat]", f'[chat]\nworkspace = "{workspace.as_posix()}"', 1),
    )

    result = _run(str(tmp_path / "logs"))
    assert result.exit_code == 1, result.output
    assert "1 unverified" in result.output
