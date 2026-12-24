"""Information commands and doctor must survive a broken HOME/XDG layout."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).parent.parent)


def _run(
    code: str, env_extra: dict[str, str], home: Path
) -> subprocess.CompletedProcess[str]:
    # Do not inherit API keys, config overrides or the test runner's logs dir.
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "PYTHONPATH": _REPO_ROOT,
        "LANG": "C.UTF-8",
        **env_extra,
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        cwd=str(home.parent),
        timeout=120,
    )


def _cli(module: str, *argv: str) -> str:
    return (
        f"import sys; sys.argv={['prog', *argv]!r}\nfrom {module} import main\nmain()\n"
    )


@pytest.fixture
def readonly_home(tmp_path: Path) -> Iterator[Path]:
    if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("requires POSIX directory permissions and a non-root user")
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o555)
    try:
        yield home
    finally:
        home.chmod(0o755)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("module", "argv"),
    [
        ("gptme.cli.main", ("--version",)),
        ("gptme.cli.main", ("--help",)),
        ("gptme.cli.doctor", ("--help",)),
        ("gptme.server.cli", ("--help",)),
    ],
)
def test_info_commands_survive_readonly_home(
    readonly_home: Path, module: str, argv: tuple[str, ...]
) -> None:
    result = _run(_cli(module, *argv), {}, readonly_home)
    assert "Traceback" not in result.stderr, result.stderr
    assert result.returncode == 0, result.stderr


@pytest.mark.slow
@pytest.mark.parametrize("xdg_var", ["XDG_CONFIG_HOME", "XDG_DATA_HOME"])
def test_help_survives_xdg_home_that_is_a_file(tmp_path: Path, xdg_var: str) -> None:
    home = tmp_path / "home"
    home.mkdir()
    bad = tmp_path / "xdg-file"
    bad.write_text("x")
    result = _run(_cli("gptme.cli.main", "--help"), {xdg_var: str(bad)}, home)
    assert "Traceback" not in result.stderr, result.stderr
    assert result.returncode == 0, result.stderr


@pytest.mark.slow
def test_doctor_json_reports_logs_path_that_is_a_file(tmp_path: Path) -> None:
    home = tmp_path / "home"
    logs = home / ".local" / "share" / "gptme" / "logs"
    logs.parent.mkdir(parents=True)
    logs.write_text("x")
    result = _run(_cli("gptme.cli.doctor", "--json"), {}, home)
    assert "Traceback" not in result.stderr, result.stderr
    data = json.loads(result.stdout)
    perm = [c for c in data["results"] if c["name"] == "Permissions: Logs"]
    assert perm
    assert perm[0]["status"] == "error"
    assert "not a directory" in perm[0]["message"]


@pytest.mark.slow
def test_doctor_json_reports_uncreatable_logs_dir(readonly_home: Path) -> None:
    result = _run(_cli("gptme.cli.doctor", "--json"), {}, readonly_home)
    assert "Traceback" not in result.stderr, result.stderr
    data = json.loads(result.stdout)
    perm = [c for c in data["results"] if c["name"] == "Permissions: Logs"]
    assert perm
    assert perm[0]["status"] == "error"
    assert "cannot be created" in perm[0]["message"]


def test_credential_readers_do_not_create_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme import credentials

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert credentials.list_stored_credentials() == []
    assert credentials.get_stored_api_key("openai") is None
    assert not (tmp_path / "cfg").exists()


def test_credential_writers_still_reject_a_broken_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme import credentials

    bad = tmp_path / "xdg-file"
    bad.write_text("preserve me")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(bad))
    assert credentials.list_stored_credentials() == []
    with pytest.raises(OSError, match="[Nn]ot a directory"):
        credentials.set_stored_api_key("openai", "sk-test")
    assert bad.read_text() == "preserve me"


@pytest.mark.skipif(os.name == "nt", reason="requires unprivileged symlink creation")
@pytest.mark.parametrize("dangling_parent", [False, True])
def test_doctor_rejects_dangling_logs_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dangling_parent: bool
) -> None:
    from gptme.cli.doctor import CheckStatus, _check_permissions

    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "missing", target_is_directory=True)
    logs = link / "logs" if dangling_parent else link
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    result = next(r for r in _check_permissions() if r.name == "Permissions: Logs")
    assert result.status == CheckStatus.ERROR
    assert str(link) in (result.fix_hint or "")
    assert link.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_init_paths_continues_after_obstructed_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme import dirs

    obstruction = tmp_path / "file"
    obstruction.write_text("keep")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(obstruction))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("GPTME_LOGS_HOME", str(obstruction / "logs"))
    dirs._init_paths()
    assert dirs.get_data_dir().is_dir()
    assert obstruction.read_text() == "keep"


def test_credential_readers_ignore_directory_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme import credentials

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    store = credentials.get_credentials_dir() / "credentials.toml"
    store.mkdir(parents=True)
    assert credentials.list_stored_credentials() == []
    assert credentials.get_stored_api_key("openai") is None
    assert store.is_dir()


@pytest.mark.parametrize("obstructed", [False, True])
def test_doctor_checks_missing_logs_without_creating_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, obstructed: bool
) -> None:
    from gptme.cli.doctor import CheckStatus, _check_permissions

    parent = tmp_path / "parent"
    if obstructed:
        parent.write_text("keep")
    logs = parent / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    result = next(r for r in _check_permissions() if r.name == "Permissions: Logs")
    assert result.status == (CheckStatus.ERROR if obstructed else CheckStatus.OK)
    assert not logs.exists()
    if obstructed:
        assert parent.read_text() == "keep"
    else:
        assert not parent.exists()


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX directory permissions")
def test_existing_config_symlink_cannot_fall_back_to_defaults(tmp_path: Path) -> None:
    from gptme.config.user import InvalidConfigError, _load_config_doc

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    locked = tmp_path / "locked"
    locked.mkdir()
    target = locked / "config.toml"
    original = "[mcp]\nenabled = false\n"
    target.write_text(original)
    config = tmp_path / "config.toml"
    config.symlink_to(target)
    locked.chmod(0)
    try:
        with pytest.raises(InvalidConfigError, match="cannot read it") as excinfo:
            _load_config_doc(str(config))
    finally:
        locked.chmod(0o700)
    assert isinstance(excinfo.value.__cause__, PermissionError)
    assert config.is_symlink()
    assert target.read_text() == original


@pytest.mark.skipif(os.name == "nt", reason="requires unprivileged symlink creation")
def test_dangling_config_ancestor_cannot_fall_back_to_defaults(tmp_path: Path) -> None:
    from gptme.config.user import _load_config_doc

    link = tmp_path / "config"
    link.symlink_to(tmp_path / "missing-volume", target_is_directory=True)
    with pytest.raises(FileNotFoundError):
        _load_config_doc(str(link / "nested" / "config.toml"))
    assert link.is_symlink()
    assert not (tmp_path / "missing-volume").exists()
