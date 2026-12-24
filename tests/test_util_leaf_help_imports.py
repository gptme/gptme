"""Model leaf help must not run the parent group's plugin discovery callback."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parent.parent
HEAVY = ("gptme.init", "gptme.llm", "gptme.tools", "gptme.config", "httpx", "tomlkit")
PROBE = """
import json, sys
from gptme.cli.util import main
try:
    main(args=sys.argv[1:], prog_name="gptme-util")
except SystemExit as exc:
    if exc.code not in (None, 0):
        raise
print("PROBE:" + json.dumps(sorted(sys.modules)))
"""


@pytest.mark.slow
@pytest.mark.parametrize("leaf", ["list", "info", "recommended", "test"])
def test_models_leaf_help_stays_light(leaf: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", PROBE, "models", leaf, "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Usage:" in proc.stdout
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE:")), "")
    assert line, proc.stdout
    loaded = set(json.loads(line[len("PROBE:") :]))
    heavy = [h for h in HEAVY if any(m == h or m.startswith(h + ".") for m in loaded)]
    assert not heavy, f"models {leaf} --help now loads {heavy}"


@pytest.mark.parametrize(
    ("args", "exit_code"),
    [
        (["list", "--json", "--provider", "anthropic"], 0),
        (["recommended", "--format", "json"], 0),
        (["info", "openai/gpt-4o", "--json"], 0),
        (["test", "nonexistent-help-test-provider/model", "--json"], 1),
    ],
)
def test_models_commands_initialize_plugins_once(
    monkeypatch: pytest.MonkeyPatch, args: list[str], exit_code: int
) -> None:
    from gptme.cli.util import main

    calls: list[None] = []
    monkeypatch.setattr("gptme.init._init_plugins", lambda: calls.append(None))
    result = CliRunner().invoke(main, ["models", *args])
    assert result.exit_code == exit_code, result.output
    json.loads(result.stdout)
    assert calls == [None]


@pytest.mark.parametrize("leaf", ["list", "info", "recommended", "test"])
def test_models_help_does_not_initialize_plugins(
    monkeypatch: pytest.MonkeyPatch, leaf: str
) -> None:
    from gptme.cli.util import main

    calls: list[None] = []
    monkeypatch.setattr("gptme.init._init_plugins", lambda: calls.append(None))
    result = CliRunner().invoke(main, ["models", leaf, "--help"])
    assert result.exit_code == 0, result.output
    assert calls == []
