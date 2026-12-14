"""gptme-util prints a one-line error naming a broken config.toml, not a traceback."""

from pathlib import Path

import pytest
from click.testing import CliRunner

import gptme.config.core as core
import gptme.config.user as user
from gptme.cli.util import main


@pytest.mark.parametrize("runtime_defaults", [False, True])
@pytest.mark.parametrize("args", [["tools", "list"]])
def test_util_with_broken_user_config(
    tmp_path: Path, monkeypatch, args, runtime_defaults
):
    if runtime_defaults:
        (tmp_path / "config.runtime.toml").write_text("[env]\nRT = 'x'\n")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[env\nA=1")
    monkeypatch.setattr(user, "config_path", str(cfg))
    monkeypatch.setattr(core, "_config_var", core.ContextVar("config", default=None))
    res = CliRunner().invoke(main, args)
    assert res.exit_code == 1
    assert "Invalid config" in res.output and "config.toml" in res.output
    assert "Traceback" not in res.output
