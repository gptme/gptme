"""Guard heavy imports from leaking into modules loaded on every startup."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

# repo root — ensures the subprocess imports the local checkout, not a stale
# installed copy, regardless of how pytest was invoked.
_REPO_ROOT = str(Path(__file__).parent.parent)


@pytest.mark.parametrize(
    ("module", "heavy"),
    [
        ("gptme.message", "prompt_toolkit"),
        ("gptme.commands", "requests"),
        ("gptme.chat", "prompt_toolkit"),
        # Library callers of get_config()/get_env() must not pay for CLI setup.
        ("gptme.config", "gptme.config.cli_setup"),
        ("gptme.config", "gptme.tools"),
        ("gptme.config", "gptme.message"),
        ("gptme.config", "rich"),
        ("gptme.config", "pygments"),
        ("gptme.config", "gptme.plugins"),
        # gptme-agent --help/status must not pay for prompts/llm/tools.
        ("gptme.agent.cli", "httpx"),
        ("gptme.agent.cli", "openai"),
        ("gptme.agent.cli", "gptme.llm"),
        ("gptme.agent.cli", "gptme.prompts"),
        ("gptme.agent.cli", "gptme.tools"),
        ("gptme.agent.cli", "gptme.logmanager"),
        # Listing conversations must not pull the Log/LogManager machinery.
        ("gptme.logmanager.conversations", "gptme.logmanager.manager"),
        ("gptme.logmanager.conversations", "gptme.message"),
        ("gptme.logmanager.conversations", "gptme.tools"),
        ("gptme.cli.cmd_stats", "gptme.logmanager.manager"),
        ("gptme.cli.cmd_stats", "gptme.tools"),
        # gptme-attest --help must not resolve a default model (gptme.llm).
        ("gptme.attestation", "gptme.llm"),
        ("gptme.cli.cmd_attest", "gptme.llm"),
        # Light MCP helpers must not load the registry or its HTTP dependency.
        ("gptme.mcp", "requests"),
        ("gptme.mcp", "tomlkit"),
        ("gptme.mcp.imports", "requests"),
        ("gptme.mcp.display", "gptme.mcp.registry"),
        ("gptme.mcp.pinning", "gptme.mcp.registry"),
        ("gptme.mcp.launch_code", "gptme.mcp.registry"),
    ],
)
def test_module_does_not_import(module: str, heavy: str):
    code = f"import sys, {module}; assert {heavy!r} not in sys.modules"
    env = {**os.environ, "PYTHONPATH": _REPO_ROOT}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.slow
def test_noninteractive_cli_does_not_import_prompt_toolkit(tmp_path: Path):
    code = """
import sys
from click.testing import CliRunner
from gptme.cli.main import main

result = CliRunner().invoke(
    main, ["--non-interactive", "--model", "openai/gpt-4o", "/exit"]
)
assert result.exit_code == 0, (result.output, result.exception)
assert "prompt_toolkit" not in sys.modules
"""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": _REPO_ROOT,
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
        "OPENAI_API_KEY": "test-unused",
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def _run_in_checkout(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": _REPO_ROOT}
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_mcp_registry_reexports_stay_available():
    result = _run_in_checkout(
        "import gptme.mcp as p;"
        "from gptme.mcp import (MCPRegistry, MCPServerInfo, "
        "format_server_details, format_server_list);"
        "from gptme.mcp import registry;"
        "names = ('MCPRegistry', 'MCPServerInfo', 'format_server_details', "
        "'format_server_list');"
        "assert all(getattr(p, n) is getattr(registry, n) for n in names);"
        "assert (MCPRegistry, MCPServerInfo, format_server_details, format_server_list) == "
        "tuple(getattr(registry, n) for n in names)"
    )
    assert result.returncode == 0, result.stderr


def test_mcp_registry_submodule_still_reachable_as_attribute():
    result = _run_in_checkout(
        "import gptme.mcp as p;"
        "m = p.registry;"
        "from gptme.mcp.registry import MCPRegistry;"
        "assert m.MCPRegistry is MCPRegistry;"
        "assert p.registry is m"
    )
    assert result.returncode == 0, result.stderr


def test_mcp_dir_lists_registry_exports_without_importing_registry():
    result = _run_in_checkout(
        "import sys, gptme.mcp as p;"
        "names = dir(p);"
        "assert all(n in names for n in ('MCPRegistry', 'MCPServerInfo', "
        "'format_server_details', 'format_server_list', 'registry'));"
        "assert 'gptme.mcp.registry' not in sys.modules"
    )
    assert result.returncode == 0, result.stderr


def test_unknown_mcp_attribute_still_raises():
    result = _run_in_checkout(
        "import gptme.mcp as p\n"
        "try:\n"
        "    p.no_such_thing\n"
        "except AttributeError as exc:\n"
        "    assert 'no_such_thing' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('missing AttributeError')\n"
    )
    assert result.returncode == 0, result.stderr


def test_setup_config_from_cli_still_importable_from_package():
    result = _run_in_checkout(
        "import sys, gptme.config as c;"
        "from gptme.config import setup_config_from_cli as f;"
        "from gptme.config.cli_setup import setup_config_from_cli as g;"
        "print(f is g, c.setup_config_from_cli is g, 'gptme.tools' in sys.modules)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "True", "True"]


def test_config_cli_setup_submodule_still_reachable_as_attribute():
    """Eager ``from .cli_setup import …`` bound ``gptme.config.cli_setup``.

    The lazy export must keep that package attribute, not only the
    ``from gptme.config import cli_setup`` fromlist fallback.
    """
    result = _run_in_checkout(
        "import sys, gptme.config as c;"
        "m = c.cli_setup;"
        "from gptme.config.cli_setup import setup_config_from_cli as g;"
        "print(m.setup_config_from_cli is g, c.cli_setup is m, 'gptme.tools' in sys.modules)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "True", "True"]


def test_unknown_config_attribute_still_raises():
    import gptme.config

    with pytest.raises(AttributeError, match="no_such_thing"):
        gptme.config.no_such_thing  # noqa: B018


def test_logmanager_lazy_exports_still_resolve():
    """Names re-exported from gptme.logmanager.manager keep resolving lazily."""
    result = _run_in_checkout(
        "import sys, gptme.logmanager as lm;"
        "before = 'gptme.logmanager.manager' in sys.modules;"
        "from gptme.logmanager import Log, LogManager, prepare_messages;"
        "import gptme.logmanager.manager as m;"
        "print(before, Log is m.Log, LogManager is m.LogManager, "
        "prepare_messages is m.prepare_messages, lm.Log is Log)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "True", "True", "True", "True"]


def test_logmanager_manager_submodule_still_reachable_as_attribute():
    """Eager ``from .manager import …`` bound ``gptme.logmanager.manager``.

    The lazy export must keep that package attribute, not only the
    ``from gptme.logmanager import manager`` fromlist fallback.
    """
    result = _run_in_checkout(
        "import gptme.logmanager as lm;"
        "m = lm.manager;"
        "from gptme.logmanager.manager import Log as g;"
        "print(m.Log is g, lm.manager is m)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "True"]


def test_unknown_logmanager_attribute_still_raises():
    import gptme.logmanager

    with pytest.raises(AttributeError, match="no_such_thing"):
        gptme.logmanager.no_such_thing  # noqa: B018


def test_logmanager_dir_lists_lazy_exports_without_importing_manager():
    """autodoc enumerates members via dir(); lazy names must stay visible."""
    result = _run_in_checkout(
        "import sys, gptme.logmanager as lm;"
        "names = dir(lm);"
        "print('Log' in names, 'LogManager' in names, "
        "'gptme.logmanager.manager' in sys.modules)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "True", "False"]
