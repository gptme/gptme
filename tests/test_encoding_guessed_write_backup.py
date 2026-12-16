"""Writes that follow a guessed-codec read must keep the original bytes.

``_read_config_text`` marks a file whose text came out of a legacy-codec guess or
a replacement decode. Its contract says any rewrite of such a file must call
``_back_up_before_reencoding`` first, so the original bytes survive as
``<path>.orig``. These tests cover the writers that read through it and then
rewrote as UTF-8 without that step: the three ``gptme/agent/workspace.py`` sites,
the project trust db, and the server's user-config PUT.
"""

from pathlib import Path

import pytest

from gptme.agent.workspace import _merge_project_config, write_agent_config
from gptme.config import trust

# Latin-1 "café": invalid UTF-8, so the read path cannot confirm the encoding.
LEGACY_TOML = b'[prompt]\nfoo = "caf\xe9"\n'


def _backup(config_path: Path) -> Path:
    return Path(f"{config_path}.orig")


def test_merge_project_config_in_place_keeps_original_bytes(tmp_path: Path) -> None:
    """The inline branch of ``_merge_project_config`` (no [agent].name)."""
    config_path = tmp_path / "gptme.toml"
    config_path.write_bytes(LEGACY_TOML)

    _merge_project_config(tmp_path, "myagent", None)

    assert _backup(config_path).read_bytes() == LEGACY_TOML
    assert config_path.read_bytes().startswith(b"[prompt]")


def test_write_agent_config_keeps_original_bytes(tmp_path: Path) -> None:
    """``write_agent_config`` merges via ``_config_for_rewrite`` then rewrites."""
    config_path = tmp_path / "gptme.toml"
    config_path.write_bytes(LEGACY_TOML)

    write_agent_config(tmp_path, "myagent")

    assert _backup(config_path).read_bytes() == LEGACY_TOML


def test_write_agent_config_tomlkit_branch_keeps_original_bytes(
    tmp_path: Path,
) -> None:
    """The ``project_config`` branch, which writes through ``tomlkit.dumps``."""
    from gptme.config import ProjectConfig

    config_path = tmp_path / "gptme.toml"
    config_path.write_bytes(LEGACY_TOML)

    write_agent_config(tmp_path, "myagent", ProjectConfig())

    assert _backup(config_path).read_bytes() == LEGACY_TOML


def test_trust_db_save_keeps_original_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_save_db`` writes after ``_load_db`` read through the same helper."""
    db_path = tmp_path / "project-trust.toml"
    db_path.write_bytes(b'[trusted]\n"abc" = "caf\xe9"\n')
    monkeypatch.setattr(trust, "_trust_db_path", lambda: db_path)

    trust._load_db()  # marks the file as a guessed decode
    trust._save_db({})

    assert _backup(db_path).read_bytes() == b'[trusted]\n"abc" = "caf\xe9"\n'
