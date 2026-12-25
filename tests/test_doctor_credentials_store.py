"""gptme-doctor must report a credentials.toml that readers silently ignore."""

import os
from pathlib import Path

import pytest
from pytest import MonkeyPatch

from gptme.config.validate import detect_config_problems

SECRET = "sk-super-secret-value"


def _names(root: Path) -> list[str]:
    return [p.name for p in detect_config_problems(config_root=root)]


def test_valid_store_is_clean(tmp_path: Path) -> None:
    (tmp_path / "credentials.toml").write_text(f'[providers]\nopenai = "{SECRET}"\n')
    assert _names(tmp_path) == []


def test_absent_store_is_clean(tmp_path: Path) -> None:
    assert _names(tmp_path) == []


def test_invalid_toml_reported_without_leaking_content(tmp_path: Path) -> None:
    (tmp_path / "credentials.toml").write_text(f'[providers\nopenai = "{SECRET}"\n')
    problems = detect_config_problems(config_root=tmp_path)
    assert [p.name for p in problems] == ["credentials-invalid"]
    assert SECRET not in problems[0].description + problems[0].repair_cmd


def test_deeply_nested_toml_is_reported(tmp_path: Path) -> None:
    (tmp_path / "credentials.toml").write_text(
        "[providers]\nopenai = " + "[" * 1100 + "0" + "]" * 1100
    )
    assert _names(tmp_path) == ["credentials-invalid"]


def test_non_string_provider_value_reported(tmp_path: Path) -> None:
    (tmp_path / "credentials.toml").write_text("[providers]\nopenai = 5\n")
    assert _names(tmp_path) == ["credentials-shape"]


def test_providers_not_a_table_reported(tmp_path: Path) -> None:
    (tmp_path / "credentials.toml").write_text('providers = "oops"\n')
    assert _names(tmp_path) == ["credentials-shape"]


def test_directory_reported(tmp_path: Path) -> None:
    (tmp_path / "credentials.toml").mkdir()
    problems = detect_config_problems(config_root=tmp_path)
    assert [p.name for p in problems] == ["credentials-unreadable"]
    assert "stored credentials file" in problems[0].description


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="requires POSIX permissions and a non-root user",
)
def test_unreadable_file_reported(tmp_path: Path) -> None:
    f = tmp_path / "credentials.toml"
    f.write_text(f'[providers]\nopenai = "{SECRET}"\n')
    f.chmod(0)
    try:
        problems = detect_config_problems(config_root=tmp_path)
    finally:
        f.chmod(0o600)
    assert [p.name for p in problems] == ["credentials-unreadable"]
    assert SECRET not in problems[0].description


def test_doctor_check_surfaces_it(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    from gptme.cli.doctor import CheckStatus, _check_config_corruption

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "gptme").mkdir()
    (tmp_path / "gptme" / "credentials.toml").write_text("[providers\n")
    results = _check_config_corruption()
    bad = [r for r in results if r.name == "Config: credentials-invalid"]
    assert bad
    assert bad[0].status is CheckStatus.ERROR


def test_invalid_encoding_is_reported_without_content(tmp_path: Path) -> None:
    path = tmp_path / "credentials.toml"
    original = SECRET.encode() + b"\xff"
    path.write_bytes(original)
    problems = detect_config_problems(config_root=tmp_path)
    assert [p.name for p in problems] == ["credentials-unreadable"]
    assert SECRET not in repr(problems)
    assert path.read_bytes() == original


def test_mixed_provider_values_do_not_expose_keys(tmp_path: Path) -> None:
    path = tmp_path / "credentials.toml"
    original = f'[providers]\nopenai = "{SECRET}"\ninvalid = [1, 2]\n'
    path.write_text(original)
    problems = detect_config_problems(config_root=tmp_path)
    assert [p.name for p in problems] == ["credentials-shape"]
    assert SECRET not in repr(problems)
    assert path.read_text() == original


def test_mcp_only_store_is_clean(tmp_path: Path) -> None:
    (tmp_path / "credentials.toml").write_text(
        f'[mcp_servers.example]\ndestination = "https://example.com"\n'
        f'[mcp_servers.example.headers]\nAuthorization = "{SECRET}"\n'
    )
    assert _names(tmp_path) == []


def test_absent_root_is_not_created(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    from gptme.config.validate import _detect_credentials_problems

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "missing"))
    assert _detect_credentials_problems(None) == []
    assert not (tmp_path / "missing").exists()


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="requires POSIX permissions and a non-root user",
)
def test_unsearchable_parent_is_reported(tmp_path: Path) -> None:
    parent = tmp_path / "private"
    parent.mkdir()
    root = parent / "gptme"
    root.mkdir()
    (root / "credentials.toml").write_text(f'[providers]\nopenai = "{SECRET}"\n')
    parent.chmod(0)
    try:
        problems = detect_config_problems(config_root=root)
    finally:
        parent.chmod(0o700)
    assert "credentials-unreadable" in [p.name for p in problems]
    assert SECRET not in repr(problems)
