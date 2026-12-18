"""--help of memory/explain leaves must not import PyYAML (deferred to first parse)."""

import json
import subprocess
import sys

import pytest

PROBE = """
import json, sys
sys.argv = ["gptme-util", *sys.argv[1:]]
from gptme.cli.util import main
try:
    main()
except SystemExit:
    pass
print("PROBE:" + json.dumps(sorted(sys.modules)))
"""


def _modules(*args: str) -> set[str]:
    p = subprocess.run(
        [sys.executable, "-c", PROBE, *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("PROBE:"))
    assert "Usage:" in p.stdout
    return set(json.loads(line[6:]))


@pytest.mark.parametrize(
    "args",
    [["explain", "--help"], ["memory", "--help"], ["memory", "list", "--help"]],
)
def test_help_does_not_import_yaml(args):
    mods = _modules(*args)
    assert "yaml" not in mods, f"{' '.join(args)} imports yaml"


def test_yaml_still_used_when_parsing():
    from gptme.memory.schema import MemoryFrontmatterError, parse_frontmatter

    assert parse_frontmatter("name: x\ntags: [a, b]") == {
        "name": "x",
        "tags": ["a", "b"],
    }
    with pytest.raises(MemoryFrontmatterError, match="invalid YAML"):
        parse_frontmatter("a: [unclosed", strict=True)
