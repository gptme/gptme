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
        # gptme-stats --help / --json must not load rich or the config stack.
        ("gptme.cli.cmd_stats", "rich"),
        ("gptme.cli.cmd_stats", "tomlkit"),
        ("gptme.cli.cmd_stats", "gptme.config"),
        # gptme-convert --help must not load the tool registry (gptme.tools package init).
        ("gptme.cli.cmd_convert", "gptme.tools"),
        ("gptme.cli.cmd_convert", "gptme.message"),
        ("gptme.cli.cmd_convert", "rich"),
        ("gptme.cli.cmd_convert", "tomlkit"),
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
        # gptme-auth/-onboard/-doctor --help must not pay for the provider layer
        # (gptme.llm) or requests; they import both inside the commands that use them.
        ("gptme.cli.auth", "gptme.llm"),
        ("gptme.cli.auth", "requests"),
        ("gptme.cli.onboard", "gptme.llm"),
        ("gptme.cli.onboard", "requests"),
        ("gptme.cli.doctor", "gptme.llm"),
        ("gptme.cli.doctor", "requests"),
        # The managed-service URL constants stay importable without gptme.llm.
        ("gptme.constants", "gptme.llm"),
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


@pytest.mark.parametrize(
    ("module", "heavy"),
    [
        # gptme-eval-trends / -tbench --help must not load the eval runner.
        ("gptme.eval.trends", "gptme.eval.main"),
        ("gptme.eval.trends", "gptme.eval.suites"),
        ("gptme.eval.trends", "gptme.llm"),
        ("gptme.eval.trends", "httpx"),
        ("gptme.eval.tbench.run", "gptme.eval.main"),
        ("gptme.eval.tbench.run", "gptme.llm"),
        ("gptme.eval.tbench.run", "httpx"),
        ("gptme.eval.leaderboard", "gptme.eval.suites"),
        ("gptme.eval.dspy", "gptme.eval.main"),
        ("gptme.eval.dspy", "gptme.llm"),
        ("gptme.eval", "gptme.eval.main"),
        ("gptme.eval", "gptme.eval.suites"),
        ("gptme.eval.main", "tabulate"),
        ("gptme.eval.main", "multiprocessing_logging"),
        # gptme-eval --help must not load the runner, model registry, config,
        # tools/message or the suites (stacked on the lazy gptme.eval exports).
        ("gptme.eval.main", "gptme.eval.run"),
        ("gptme.eval.main", "gptme.eval.suites"),
        ("gptme.eval.main", "gptme.llm"),
        ("gptme.eval.main", "gptme.config"),
        ("gptme.eval.main", "gptme.tools"),
        ("gptme.eval.main", "gptme.message"),
        ("gptme.eval.main", "httpx"),
        ("gptme.eval.types", "gptme.tools"),
        ("gptme.eval.types", "gptme.message"),
        # gptme-eval-swebench --help/--info must not load the agent/LLM stack.
        ("gptme.eval.swebench.main", "gptme.eval.swebench.evaluate"),
        ("gptme.eval.swebench.main", "gptme.eval.agents"),
        ("gptme.eval.swebench.main", "gptme.llm"),
        ("gptme.eval.swebench.main", "gptme.tools"),
        ("gptme.eval.swebench.main", "httpx"),
        ("gptme.eval.swebench", "gptme.eval.swebench.evaluate"),
    ],
)
def test_eval_module_does_not_import(module: str, heavy: str):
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


@pytest.mark.parametrize(
    "preload",
    [
        "",
        "import gptme.eval.main, gptme.eval.suites",
        "import importlib; importlib.import_module('gptme.eval.suites')",
    ],
)
def test_eval_package_reexports_survive_submodule_import(preload: str):
    """`from gptme.eval import main, suites, ...` keeps the objects (not submodules)."""
    code = f"""
{preload}
import click
from gptme.eval import execute, main, suites, tests
assert isinstance(main, click.Command), type(main)
assert isinstance(suites, dict) and suites, type(suites)
assert callable(execute) and tests
from importlib import import_module
assert main is import_module('gptme.eval.main').main
assert suites is import_module('gptme.eval.suites').suites
assert execute is import_module('gptme.eval.run').execute
assert tests is import_module('gptme.eval.suites').tests
from gptme.eval.leaderboard import BASIC_TESTS, PRACTICAL_TESTS
assert BASIC_TESTS and PRACTICAL_TESTS
"""
    env = {**os.environ, "PYTHONPATH": _REPO_ROOT}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def test_eval_leaderboard_wildcard_keeps_suite_constants():
    result = _run_in_checkout(
        "from gptme.eval.leaderboard import *; "
        "assert BASIC_TESTS and PRACTICAL_TESTS; "
        "assert callable(aggregate_results) and callable(parse_model_format)"
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("module", "names"),
    [
        ("gptme.eval", ["main", "execute", "suites", "tests"]),
        ("gptme.eval.leaderboard", ["BASIC_TESTS", "PRACTICAL_TESTS"]),
    ],
)
def test_eval_lazy_exports_are_discoverable(module: str, names: list[str]):
    result = _run_in_checkout(
        f"import importlib, sys; m = importlib.import_module({module!r}); "
        f"assert set({names!r}) <= set(dir(m)); "
        "assert 'gptme.eval.suites' not in sys.modules"
    )
    assert result.returncode == 0, result.stderr


def test_unknown_eval_attribute_still_raises():
    import gptme.eval

    with pytest.raises(AttributeError, match="no_such_thing"):
        gptme.eval.no_such_thing  # noqa: B018


def test_unknown_eval_leaderboard_attribute_still_raises():
    import gptme.eval.leaderboard as lb

    with pytest.raises(AttributeError, match="no_such_thing"):
        lb.no_such_thing  # noqa: B018


def test_eval_package_setattr_skips_submodule_shadow():
    """Same-named submodules must not replace the lazy Click/dict re-exports."""
    import types

    from gptme.eval import _EvalPackage

    pkg = types.ModuleType("gptme.eval._setattr_probe")
    pkg.__class__ = _EvalPackage
    sentinel = object()
    pkg.__setattr__("main", sentinel)
    pkg.__setattr__("suites", sentinel)
    assert pkg.__dict__["main"] is sentinel
    assert pkg.__dict__["suites"] is sentinel
    pkg.__setattr__("main", types.ModuleType("gptme.eval._setattr_probe.main"))
    pkg.__setattr__("suites", types.ModuleType("gptme.eval._setattr_probe.suites"))
    assert pkg.__dict__["main"] is sentinel
    assert pkg.__dict__["suites"] is sentinel
    pkg.__setattr__("execute", sentinel)
    assert pkg.__dict__["execute"] is sentinel


def test_eval_spec_notrequired_keys_stay_optional():
    """types.py must not use postponed annotations: TypedDict would lose NotRequired."""
    from gptme.eval.types import EvalSpec

    assert EvalSpec.__optional_keys__ == frozenset(
        {"check_log", "tools", "task_type", "restore_files"}
    )
    assert EvalSpec.__required_keys__ == frozenset(
        {"name", "files", "run", "prompt", "expect"}
    )


def test_eval_tool_formats_match_tool_format_literal():
    from typing import get_args

    from gptme.eval.types import TOOL_FORMATS
    from gptme.tools.base import ToolFormat

    assert set(TOOL_FORMATS) == set(get_args(ToolFormat))


def test_eval_main_lazy_wrappers_delegate(monkeypatch):
    """get_config/get_model/len_tokens/run_evals resolve their target at call time."""
    import importlib

    import gptme.config
    import gptme.eval.run
    import gptme.llm.models
    import gptme.message

    eval_main = importlib.import_module("gptme.eval.main")

    # Patching the source module after eval.main is imported must reach the
    # wrapper; an import-time binding would still call the original.
    targets = [
        (gptme.config, "get_config"),
        (gptme.llm.models, "get_model"),
        (gptme.message, "len_tokens"),
        (gptme.eval.run, "run_evals"),
    ]
    for module, name in targets:
        sentinel = object()
        calls: list[tuple[tuple, dict]] = []

        def fake(*args, _sentinel=sentinel, _calls=calls, **kwargs):
            _calls.append((args, kwargs))
            return _sentinel

        monkeypatch.setattr(module, name, fake)
        assert getattr(eval_main, name)("a", k=1) is sentinel, name
        assert calls == [(("a",), {"k": 1})], name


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


def test_swebench_package_lazily_exports_run_swebench_evaluation():
    result = _run_in_checkout("""
import sys
import gptme.eval.swebench as pkg

assert "run_swebench_evaluation" not in vars(pkg)
assert "run_swebench_evaluation" in dir(pkg)
assert "gptme.eval.swebench.evaluate" not in sys.modules

export = pkg.run_swebench_evaluation
from gptme.eval.swebench.evaluate import run_swebench_evaluation

assert export is run_swebench_evaluation
assert vars(pkg)["run_swebench_evaluation"] is export
""")
    assert result.returncode == 0, result.stderr


def test_bare_package_import_stays_light():
    """``import gptme`` runs in every process, including per-command guard hooks."""
    # -S: site-packages .pth files may import some of these modules themselves.
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys, gptme;"
            "heavy = {'gptme.lessons', 'subprocess', 'json', 'logging', 'tempfile',"
            " 'hashlib', 'selectors'};"
            "print(*sorted(heavy & set(sys.modules)))",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": _REPO_ROOT},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == []


def test_selector_env_is_snapshotted_by_bare_import():
    """A workspace .env loaded after ``import gptme`` must not change the selector."""
    result = _run_in_checkout(
        "import os;"
        "os.environ['GPTME_LESSONS_SELECTOR_COMMAND'] = 'trusted';"
        "import gptme;"
        "os.environ['GPTME_LESSONS_SELECTOR_COMMAND'] = 'from-dotenv';"
        "from gptme.lessons import selector;"
        "print(selector._selector_env('GPTME_LESSONS_SELECTOR_COMMAND'))"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["trusted"]


def test_service_url_constants_reexported_by_llm_gptme():
    """llm_gptme keeps re-exporting the URL helpers that moved to constants."""
    from gptme import constants
    from gptme.llm import llm_gptme

    assert llm_gptme.DEFAULT_SERVICE_URL == constants.DEFAULT_SERVICE_URL
    assert llm_gptme.is_supabase_service_url is constants.is_supabase_service_url
    assert llm_gptme._SUPABASE_SERVICE_URLS == constants.SUPABASE_SERVICE_URLS
    assert llm_gptme._LEGACY_SUPABASE_URL in constants.SUPABASE_SERVICE_URLS
    assert constants.is_supabase_service_url(constants.DEFAULT_SERVICE_URL + "/")
    assert constants.is_supabase_service_url(constants.LEGACY_SUPABASE_URL)
    assert not constants.is_supabase_service_url("https://example.com")
