"""The names of gptme that the docs tell people to import must exist."""

import ast
import importlib
import importlib.util
import re
import sys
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


def _defined_in_source(module: str, name: str) -> bool:
    """Whether ``module``'s source defines or imports ``name``, without running it."""
    spec = importlib.util.find_spec(module)
    assert spec and spec.origin
    defined: set[str] = set()
    todo: list[ast.AST] = list(
        ast.parse(Path(spec.origin).read_text(encoding="utf-8")).body
    )
    while todo:
        node = todo.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            defined.add(node.name)
            continue  # names inside are not module attributes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, ast.alias):
            defined.add((node.asname or node.name).split(".")[0])
        todo.extend(ast.iter_child_nodes(node))
    return name in defined


def _exists(module: str, name: str) -> bool:
    try:
        if hasattr(importlib.import_module(module), name):
            return True
        return importlib.util.find_spec(f"{module}.{name}") is not None
    except ModuleNotFoundError as e:
        if (e.name or "").startswith("gptme"):
            return False
        # The module needs an optional dependency that isn't installed
        return _defined_in_source(module, name)


def test_names_are_checked_without_optional_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = "gptme.eval.dspy.experiments"
    for loaded in [m for m in sys.modules if m.startswith("gptme.eval.dspy.")]:
        monkeypatch.delitem(sys.modules, loaded)
    monkeypatch.setitem(sys.modules, "dspy", None)  # import dspy now fails
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)
    assert _exists(module, "quick_prompt_test")
    assert not _exists(module, "does_not_exist")


def test_source_lookup_ignores_names_local_to_a_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "localmod.py").write_text(
        "import os.path\n\ndef f():\n    local = 1\n    import json\n\nTOP = 1\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert _defined_in_source("localmod", "f")
    assert _defined_in_source("localmod", "TOP")
    assert _defined_in_source("localmod", "os")
    assert not _defined_in_source("localmod", "local")
    assert not _defined_in_source("localmod", "json")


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
