"""A UTF-8 BOM in a TOML client config must not hide its MCP servers (#6007)."""

from pathlib import Path

import pytest

from gptme.mcp import imports


def test_codex_config_with_utf8_bom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv(imports.IMPORT_ENV_VAR, raising=False)
    monkeypatch.setattr(imports, "_file_cache", {})
    path = home / ".codex" / "config.toml"
    path.parent.mkdir(parents=True)
    # Windows editors (Notepad, PowerShell utf8) prefix the file with a BOM.
    path.write_bytes(
        b'\xef\xbb\xbf[mcp_servers.stdio]\ncommand = "npx"\nargs = ["-y", "s"]\n'
    )
    found = imports.discover_servers(["codex"], None, env={})
    assert [s.config.name for s in found] == ["stdio"]
