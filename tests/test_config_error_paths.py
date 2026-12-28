"""Malformed config files must name the offending file and tolerate a UTF-8 BOM."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from gptme.config.project import get_project_config
from gptme.config.user import InvalidConfigError, _read_config_text, load_user_config


def test_read_config_text_strips_bom(tmp_path: Path):
    p = tmp_path / "config.toml"
    p.write_bytes(b"\xef\xbb\xbf[env]\nA = '1'\n")
    assert _read_config_text(p) == "[env]\nA = '1'\n"


def test_user_config_with_bom_loads(tmp_path: Path):
    p = tmp_path / "config.toml"
    p.write_bytes(b"\xef\xbb\xbf[env]\nFOO_BAR = 'baz'\n")
    assert load_user_config(str(p)).env["FOO_BAR"] == "baz"


@pytest.mark.parametrize(
    "text",
    ["[env\nA=1", "[env]\nA='1'\nA='2'\n", "[env]\nA = 'x\n"],
    ids=["unclosed-table", "dup-key", "unclosed-string"],
)
def test_user_config_parse_error_names_file(tmp_path: Path, text: str):
    p = tmp_path / "config.toml"
    p.write_text(text)
    with pytest.raises(ValueError, match=r"config\.toml"):
        load_user_config(str(p))


def test_project_config_with_bom_loads(tmp_path: Path):
    (tmp_path / "gptme.toml").write_bytes(b"\xef\xbb\xbffiles = ['a.txt']\n")
    cfg = get_project_config(tmp_path, quiet=True)
    assert cfg is not None and cfg.files == ["a.txt"]


@pytest.mark.parametrize(
    "text",
    ["[prompt\n", "env = 'oops'\n", "files = 'a.txt'\n"],
    ids=["syntax", "env-not-table", "files-not-list"],
)
def test_project_config_error_names_file(tmp_path: Path, text: str):
    (tmp_path / "gptme.toml").write_text(text)
    with pytest.raises(ValueError, match=r"gptme\.toml"):
        get_project_config(tmp_path, quiet=True)


def test_project_config_error_names_broken_local_file(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text("files = ['a.txt']\n")
    (tmp_path / "gptme.local.toml").write_text("[prompt\n")
    with pytest.raises(ValueError, match=r"gptme\.local\.toml: ") as exc_info:
        get_project_config(tmp_path, quiet=True)
    # The intact main file is not blamed for the local file's syntax error.
    assert f"{tmp_path / 'gptme.toml'}" not in str(exc_info.value)


def test_project_config_error_without_local_file_names_only_main(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text("files = 'a.txt'\n")
    with pytest.raises(ValueError, match=r"gptme\.toml: ") as exc_info:
        get_project_config(tmp_path, quiet=True)
    assert "gptme.local.toml" not in str(exc_info.value)


def test_runtime_config_with_bom_loads(tmp_path: Path):
    (tmp_path / "config.runtime.toml").write_bytes(b"\xef\xbb\xbf[env]\nRT = 'x'\n")
    p = tmp_path / "config.toml"
    p.write_text("[env]\nFOO_BAR = 'baz'\n")
    cfg = load_user_config(str(p))
    assert cfg.env["RT"] == "x" and cfg.env["FOO_BAR"] == "baz"


def test_broken_user_config_with_runtime_defaults_names_user_file(tmp_path: Path):
    (tmp_path / "config.runtime.toml").write_text("[env]\nRT = 'x'\n")
    p = tmp_path / "config.toml"
    p.write_text("[env\nA=1")
    with pytest.raises(
        InvalidConfigError, match=r"Invalid config .*config\.toml: "
    ) as exc_info:
        load_user_config(str(p))
    # The runtime defaults are intact and must not be blamed.
    assert "runtime" not in str(exc_info.value)


@pytest.mark.parametrize(
    "section_text",
    [
        'plugins = "oops"\n',
        "[hooks]\nscripts = 'oops'\n",
        "[hooks]\nscripts = ['oops']\n",
    ],
    ids=["plugins-not-table", "hooks-scripts-not-list", "hooks-entry-not-object"],
)
def test_user_config_validation_error_names_user_file(
    tmp_path: Path, section_text: str
):
    """Validation errors (not just parse errors) name the file at fault."""
    p = tmp_path / "config.toml"
    p.write_text(section_text)
    with pytest.raises(InvalidConfigError, match=r"Invalid config .*config\.toml: "):
        load_user_config(str(p))


def test_user_config_validation_error_blames_local_override(tmp_path: Path):
    p = tmp_path / "config.toml"
    p.write_text("[env]\nA = '1'\n")
    (tmp_path / "config.local.toml").write_text('plugins = "oops"\n')
    with pytest.raises(
        InvalidConfigError, match=r"Invalid config .*config\.local\.toml: "
    ) as exc_info:
        load_user_config(str(p))
    assert "config.toml: " not in str(exc_info.value)


def test_user_validation_error_with_runtime_defaults_not_blamed_on_runtime(
    tmp_path: Path,
):
    (tmp_path / "config.runtime.toml").write_text("[env]\nRT = 'x'\n")
    p = tmp_path / "config.toml"
    p.write_text('plugins = "oops"\n')
    with pytest.raises(
        InvalidConfigError, match=r"Invalid config .*config\.toml: "
    ) as exc_info:
        load_user_config(str(p))
    assert "runtime" not in str(exc_info.value)


def test_runtime_validation_error_still_names_runtime_file(tmp_path: Path):
    """A bad runtime section keeps being attributed to the runtime file."""
    (tmp_path / "config.runtime.toml").write_text("[hooks]\nscripts = 'oops'\n")
    p = tmp_path / "config.toml"
    p.write_text("[env]\nA = '1'\n")
    with pytest.raises(InvalidConfigError, match=r"config\.runtime\.toml"):
        load_user_config(str(p))


def test_user_config_invalid_context_budget_names_user_file(tmp_path: Path):
    (tmp_path / "config.runtime.toml").write_text("[env]\nRT = 'x'\n")
    p = tmp_path / "config.toml"
    p.write_text('[models."m".context_budget]\nvalue = 0\n')
    with pytest.raises(
        InvalidConfigError, match=r"Invalid config .*config\.toml: "
    ) as exc_info:
        load_user_config(str(p))
    assert "runtime" not in str(exc_info.value)


def test_project_config_merged_validation_names_full_local_path(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text("files = ['a.txt']\n")
    local = tmp_path / "gptme.local.toml"
    local.write_text("files = 'a.txt'\n")
    with pytest.raises(ValueError, match=r"gptme\.local\.toml") as exc_info:
        get_project_config(tmp_path, quiet=True)
    assert str(local) in str(exc_info.value)


def test_runtime_context_budget_error_names_runtime_file(tmp_path: Path):
    """A bad models.<id>.context_budget in the runtime defaults names the runtime
    file, not a user file that merely has a [models] table."""
    (tmp_path / "config.runtime.toml").write_text(
        '[models."m".context_budget]\nvalue = 0\n'
    )
    p = tmp_path / "config.toml"
    p.write_text('[models]\ndefault = "openai/gpt-4o"\n')
    with pytest.raises(InvalidConfigError, match="runtime defaults") as exc_info:
        load_user_config(str(p))
    # The intact user file is not blamed for the runtime layer's bad budget.
    assert "config.toml" not in str(exc_info.value)


def test_local_models_table_does_not_steal_context_budget_blame(tmp_path: Path):
    """A bad budget in config.toml is blamed on config.toml even when
    config.local.toml also defines a [models] table."""
    p = tmp_path / "config.toml"
    p.write_text('[models."m".context_budget]\nvalue = 0\n')
    (tmp_path / "config.local.toml").write_text('[models]\ndefault = "openai/gpt-4o"\n')
    with pytest.raises(InvalidConfigError, match=r"Invalid config .*config\.toml: "):
        load_user_config(str(p))


@pytest.mark.parametrize("module", ["gptme.cli.main", "gptme.tui.main"])
def test_starting_with_a_broken_config_is_one_line(tmp_path: Path, module: str):
    if module == "gptme.tui.main":
        pytest.importorskip("textual")
    # A real process: here the test session has already loaded a config, which
    # hides whatever the command does after it failed to load one.
    config = tmp_path / "config" / "gptme" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text("[env\n")
    env = os.environ | {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
    }
    result = subprocess.run(
        [sys.executable, "-c", f"from {module} import main; main()", "hi"],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode != 0
    assert f"Invalid config {config}: " in result.stderr
    assert "Traceback" not in result.stderr
