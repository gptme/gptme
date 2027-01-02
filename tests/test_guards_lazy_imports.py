"""A selected guard hook must not pay for unrelated rule imports."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

RULE_MODULES = {
    "shell-denylist": "denylist",
    "credential-output": "_credential_output",
    "secret-path": "secret_path",
    "verify-pipe": "verify_pipe",
    "tmux-server": "tmux",
    "git-safety": "git",
    "gh-quoting": "gh",
    "wide-search": "wide_search",
}


def _modules(script: str) -> set[str]:
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    return set(json.loads(result.stdout))


def test_registry_import_does_not_load_rule_implementations():
    modules = _modules(
        "import json, sys\nimport gptme.guards\nprint(json.dumps(list(sys.modules)))"
    )
    assert not {f"gptme.guards.{name}" for name in RULE_MODULES.values()} & modules


@pytest.mark.parametrize("module", RULE_MODULES.values())
def test_package_rule_attributes_load_lazily(module: str):
    modules = _modules(
        "import importlib, json, sys\n"
        "from gptme import guards\n"
        f"rule = guards.{module}\n"
        f"assert rule is importlib.import_module('gptme.guards.{module}')\n"
        f"assert guards.{module} is rule\n"
        "try:\n"
        "    guards.no_such_rule\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('unknown attribute must raise AttributeError')\n"
        "print(json.dumps(list(sys.modules)))"
    )
    assert f"gptme.guards.{module}" in modules
    assert "gptme.guards.tmux" not in modules or module == "tmux"
    assert "gptme.guards.verify_pipe" not in modules or module == "verify_pipe"


@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("selected", RULE_MODULES)
def test_selected_cli_only_imports_its_rule(selected: str, rewrite: bool):
    # Exercise the actual CLI parser and --only validation in a new interpreter.
    # Installed plugins may import arbitrary modules; discovery has its own tests.
    args = ["--format", "claude", "--only", selected]
    if rewrite:
        args.append("--rewrite")
    command = "git status" if selected == "git-safety" else "true"
    modules = _modules(
        "import io, json, sys\n"
        "from gptme import guards\n"
        "guards._plugin_entry_points = lambda: ()\n"
        "from gptme.guards.adapters import main\n"
        'sys.stdin = io.StringIO(json.dumps({"tool_name": "Bash", '
        f'"tool_input": {{"command": {command!r}}}}}))\n'
        f"assert main({args!r}) == 0\n"
        "print(json.dumps(list(sys.modules)))"
    )
    loaded = {
        name for name in RULE_MODULES.values() if f"gptme.guards.{name}" in modules
    }
    expected = {RULE_MODULES[selected]}
    if selected == "secret-path":
        # Secret reach shares operand helpers with credential-output.
        expected.add("_credential_output")
    assert loaded == expected


def test_selected_rule_import_failure_denies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from gptme import guards\n"
            "guards._plugin_entry_points = lambda: ()\n"
            "class BrokenRule:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'gptme.guards.tmux':\n"
            "            raise ImportError('synthetic rule import failure')\n"
            "sys.meta_path.insert(0, BrokenRule())\n"
            "decision = guards.check('true', skip=set(guards.rule_names()) - {'tmux-server'})\n"
            "assert decision.action == 'deny', decision\n"
            "assert decision.rule == 'tmux-server', decision\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_rewrite_preserves_selected_rule_import_failure_denial():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import io, json, sys\n"
            "from gptme import guards\n"
            "from gptme.guards.adapters import main\n"
            "guards._plugin_entry_points = lambda: ()\n"
            "class BrokenRule:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'gptme.guards.verify_pipe':\n"
            "            raise ImportError('synthetic rule import failure')\n"
            "sys.meta_path.insert(0, BrokenRule())\n"
            'sys.stdin = io.StringIO(json.dumps({"tool_name": "Bash", '
            '"tool_input": {"command": "true"}}))\n'
            "assert main(['--format', 'claude', '--only', 'verify-pipe', '--rewrite']) == 0\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    assert "[rule: verify-pipe]" in output["permissionDecisionReason"]
