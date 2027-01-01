"""The names of gptme that the docs tell people to import must exist."""

import importlib
import importlib.util
import re
from pathlib import Path

import pytest

from gptme.hooks import HookType

ROOT = Path(__file__).parent.parent
DOCS = sorted(
    p
    for pattern in ("README.md", "docs/**/*.md", "docs/**/*.rst", "gptme/**/*.md")
    for p in ROOT.glob(pattern)
    # Designs describe code that may not exist yet
    if "design" not in p.relative_to(ROOT).parts
)
IMPORT = re.compile(
    r"^[ \t]*from (gptme(?:\.\w+)*) import (?:\(([^)]*)\)|([^\n(]+))", re.MULTILINE
)


def _exists(module: str, name: str) -> bool:
    try:
        if hasattr(importlib.import_module(module), name):
            return True
        return importlib.util.find_spec(f"{module}.{name}") is not None
    except ModuleNotFoundError as e:
        # An optional dependency that isn't installed says nothing about the docs
        return not (e.name or "").startswith("gptme")


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_documented_names_exist(doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    used = [
        (module, name)
        for module, in_parens, on_line in IMPORT.findall(text)
        for name in re.findall(
            r"(\w+)(?: as \w+)?", re.sub(r"#.*", "", in_parens or on_line)
        )
    ]
    wrong = [f"{module}.{name}" for module, name in used if not _exists(module, name)]
    # Not after a backtick: prose may name a hook type that was removed
    hook_types = re.findall(r"(?<!`)\bHookType\.([A-Z_]+)\b", text)
    wrong += [f"HookType.{t}" for t in hook_types if t not in HookType.__members__]
    assert not wrong, f"{doc.relative_to(ROOT)} uses names gptme doesn't have"
