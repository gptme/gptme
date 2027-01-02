"""Import-cost guards for every console script and for gptme-util's lazy help.

gptme-util --help and shell completion used to import every cmd_* module
(~0.6 s, pulling in the MCP SDK). The console-script test makes that class of
regression fail per script: each entry point in [project.scripts] is
loaded and run with --help in a fresh interpreter, and must not import the
provider SDKs or the MCP/server stack unless it is on the allowlist.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import click
import pytest
import tomllib

ROOT = Path(__file__).resolve().parent.parent

# Modules that no console script should import just to print --help.
FORBIDDEN = ("anthropic", "openai", "mcp", "pydantic_settings", "starlette", "uvicorn")

# script name -> modules it may import for --help (add a reason when extending).
ALLOW: dict[str, tuple[str, ...]] = {}

# Entry points that do not parse --help (they start a JSON-RPC loop): only the
# import cost of loading the entry point is checked.
IMPORT_ONLY = {"gptme-acp"}

# Without DSPy, this entry point intentionally exits with an installation hint
# before parsing --help. Still guard its imports; exercise --help when installed.
if importlib.util.find_spec("dspy") is None:
    IMPORT_ONLY.add("gptme-dspy")


def _scripts() -> dict[str, str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return data["project"]["scripts"]


# Heavier-than-the-CLI-needs modules, tracked per script with exact names (not just
# top-level packages): a script may load one only if it is in BUDGET below.
HEAVY_INTERNAL = (
    "gptme.llm",
    "gptme.tools",
    "gptme.config",
    "gptme.server",
    "gptme.prompts",
    "gptme.init",
)
HEAVY_THIRD_PARTY = (
    "requests",
    "httpx",
    "tomlkit",
    "yaml",
    "rich",
    "pygments",
    "anyio",
    "pydantic",
    "tiktoken",
)
# script -> heavy modules it may load for --help, measured on Python 3.11, 3.12
# (all extras) and 3.15.
# Ratchet: the test also fails when an entry is no longer loaded, so remove it.
BUDGET: dict[str, tuple[str, ...]] = {
    "gptme": (
        "gptme.llm",
        "gptme.tools",
        "gptme.config",
        "gptme.server",
        "tomlkit",
        "yaml",
        "rich",
        "pygments",
    ),
    "gptme-acp": (
        "gptme.llm",
        "gptme.tools",
        "gptme.config",
        "gptme.prompts",
        "gptme.init",
        "tomlkit",
        "yaml",
        "rich",
        "pygments",
    ),
    "gptme-agent": ("gptme.config", "tomlkit", "yaml"),
    "gptme-auth": ("rich",),
    "gptme-cloud": ("requests",),
    "gptme-convert": ("gptme.tools", "tomlkit", "rich", "pygments"),
    "gptme-doctor": ("gptme.config", "tomlkit", "rich"),
    "gptme-init": ("tomlkit",),
    "gptme-onboard": ("gptme.config", "tomlkit", "rich"),
    "gptme-server": (
        "gptme.llm",
        "gptme.tools",
        "gptme.config",
        "gptme.server",
        "gptme.init",
        "tomlkit",
        "yaml",
        "rich",
        "pygments",
    ),
    "gptme-tui": (
        "gptme.llm",
        "gptme.tools",
        "gptme.config",
        "gptme.prompts",
        "gptme.init",
        "tomlkit",
        "yaml",
        "rich",
        "pygments",
    ),
}
# With DSPy installed (CI's --all-extras job), gptme-dspy runs its real CLI for
# --help instead of exiting with an installation hint.
if "gptme-dspy" not in IMPORT_ONLY:
    BUDGET["gptme-dspy"] = (
        "gptme.llm",
        "gptme.tools",
        "gptme.config",
        "gptme.prompts",
        "gptme.init",
        "requests",
        "httpx",
        "tomlkit",
        "yaml",
        "rich",
        "pygments",
        "pydantic",
    )

PROBE = """
import importlib, json, sys
mod, attr = sys.argv[1].split(":")
fn = getattr(importlib.import_module(mod), attr)
sys.argv = [sys.argv[2], *sys.argv[3:]]
try:
    if "--import-only" not in sys.argv:
        fn()
except SystemExit as exc:
    if exc.code not in (None, 0):
        raise
print("PROBE:" + json.dumps(sorted(sys.modules)))
"""


def _run(entry: str, name: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", PROBE, entry, name, *args],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=ROOT,
        check=False,
    )


@pytest.mark.parametrize("name", sorted(_scripts()))
def test_console_script_help_imports(name: str) -> None:
    args = ("--import-only",) if name in IMPORT_ONLY else ("--help",)
    proc = _run(_scripts()[name], name, *args)
    line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE:")), None
    )
    assert proc.returncode == 0, f"probe failed for {name}: {proc.stderr}"
    if line is None:
        pytest.fail(f"probe failed for {name}: {proc.stderr}")
    loaded = set(json.loads(line[len("PROBE:") :]))
    tops = {m.split(".")[0] for m in loaded}
    heavy = {m for m in HEAVY_INTERNAL if m in loaded} | (set(HEAVY_THIRD_PARTY) & tops)
    over = sorted(heavy - set(BUDGET.get(name, ())))
    assert not over, (
        f"{name} --help now loads {over}; defer the import, or add it to BUDGET with a reason"
    )
    stale = sorted(set(BUDGET.get(name, ())) - heavy)
    assert not stale, (
        f"{name} no longer loads {stale}; drop it from BUDGET to keep the ratchet"
    )
    bad = sorted((set(FORBIDDEN) & tops) - set(ALLOW.get(name, ())))
    assert not bad, (
        f"{name} --help imports {bad}; defer them or add to ALLOW with a reason"
    )


@pytest.mark.parametrize("args", [("recall", "--backend", "overlap"), ("match",)])
def test_memory_hook_commands_import_only_yaml(
    args: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hooks run these on every prompt, so check a real run and not only --help."""
    from gptme.memory import MemoryEntry

    memories = tmp_path / "memory"
    memories.mkdir()
    entry = MemoryEntry(name="deploy", keywords=["staging server"], body="Restart it.")
    (memories / "deploy.md").write_text(entry.to_markdown())
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(memories))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    proc = _run(
        _scripts()["gptme-util"],
        "gptme-util",
        "memory",
        *args,
        "--prompt",
        "restart the staging server",
    )
    assert proc.returncode == 0, proc.stderr
    output, _, modules = proc.stdout.partition("PROBE:")
    assert "deploy" in output, "the command must find the entry, or it proves nothing"
    loaded = set(json.loads(modules))
    tops = {m.split(".")[0] for m in loaded}
    heavy = {m for m in HEAVY_INTERNAL if m in loaded}
    heavy |= {*HEAVY_THIRD_PARTY, *FORBIDDEN} & tops
    assert heavy <= {"yaml"}, f"memory {args[0]} now loads {sorted(heavy)}; defer it"


def test_util_completion_does_not_import_subcommands() -> None:
    """Tab completion lists commands; it must not import their modules."""
    code = (
        "import sys; from gptme.cli.util import main\n"
        "ctx = main.make_context('gptme-util', [], resilient_parsing=True)\n"
        "items = main.shell_complete(ctx, '')\n"
        "assert any(i.value == 'mcp' and i.help for i in items), items\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('gptme.cli.cmd_'))\n"
        "assert not loaded, loaded\n"
        "assert 'mcp' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def test_lazy_help_matches_real_commands() -> None:
    """_LAZY_HELP is a copy of each command's short help: fail when they drift."""
    from gptme.cli.util import _LAZY_COMMANDS, _LAZY_HELP, main

    assert set(_LAZY_HELP) == set(_LAZY_COMMANDS)
    ctx = click.Context(main)
    for name in sorted(_LAZY_COMMANDS):
        real = main.get_command(ctx, name)
        assert real is not None
        assert _LAZY_HELP[name] == real.get_short_help_str(limit=1000), (
            f"{name}: update _LAZY_HELP in gptme/cli/util.py"
        )


def test_sound_lazy_help_avoids_click_abbreviation() -> None:
    """The sound short help must not use a Click sentence abbreviation like "e.g.".

    Click before 8.5 ends short help at any word ending in ".", so ``e.g.``
    truncated the real ``sound`` help while the lazy stub kept the full text.
    """
    from gptme.cli.util import _LAZY_HELP, main

    help_text = _LAZY_HELP["sound"]
    internal_words = help_text.split()[:-1]
    assert not [word for word in internal_words if word.endswith(".")], help_text

    ctx = click.Context(main)
    real = main.get_command(ctx, "sound")
    assert real is not None
    assert help_text == real.get_short_help_str(limit=1000)


def test_help_output_unchanged_by_stubs() -> None:
    """--help text equals what fully-loaded commands would render."""
    from click.testing import CliRunner

    from gptme.cli.util import _LAZY_COMMANDS, main

    # Other tests may already have loaded lazy commands into ``main``; drop them
    # so the first render really uses the stubs, then restore.
    saved = dict(main.commands)
    for name in _LAZY_COMMANDS:
        main.commands.pop(name, None)
    try:
        stubbed = CliRunner().invoke(main, ["--help"])
        assert stubbed.exit_code == 0, stubbed.exception
        assert stubbed.exception is None
        ctx = click.Context(main)
        for name in _LAZY_COMMANDS:  # load for real, then render again
            main.get_command(ctx, name)
        loaded = CliRunner().invoke(main, ["--help"])
        assert loaded.exit_code == 0, loaded.exception
        assert loaded.exception is None
        assert stubbed.output == loaded.output
    finally:
        main.commands.clear()
        main.commands.update(saved)
