"""Tests for gptme.hooks.tool_target_instructions."""

from pathlib import Path
from types import SimpleNamespace

from gptme.hooks.tool_target_instructions import _extract_paths


def test_extract_paths_list_and_tuple() -> None:
    use_list = SimpleNamespace(
        tool="read",
        kwargs={"paths": ["pkg/a.py", "pkg/b.py"]},
        args=[],
        content="",
    )
    assert _extract_paths(use_list) == [Path("pkg/a.py"), Path("pkg/b.py")]

    use_tuple = SimpleNamespace(
        tool="read",
        kwargs={"files": ("src/x.py", "src/y.py")},
        args=[],
        content="",
    )
    assert _extract_paths(use_tuple) == [Path("src/x.py"), Path("src/y.py")]


def test_extract_paths_strings_and_dedup() -> None:
    use_comma = SimpleNamespace(
        tool="read",
        kwargs={"paths": "pkg/a.py, pkg/b.py, pkg/a.py"},
        args=[],
        content="",
    )
    assert _extract_paths(use_comma) == [Path("pkg/a.py"), Path("pkg/b.py")]

    use_newline = SimpleNamespace(
        tool="read",
        kwargs={"paths": "pkg/a.py\npkg/b.py"},
        args=[],
        content="",
    )
    assert _extract_paths(use_newline) == [Path("pkg/a.py"), Path("pkg/b.py")]

    use_single = SimpleNamespace(
        tool="save",
        kwargs={"path": "pkg/a.py"},
        args=[],
        content="",
    )
    assert _extract_paths(use_single) == [Path("pkg/a.py")]


def test_extract_paths_empty_and_unknown_tool() -> None:
    use_empty_list = SimpleNamespace(
        tool="read",
        kwargs={"paths": []},
        args=[],
        content="",
    )
    assert _extract_paths(use_empty_list) == []

    use_shell = SimpleNamespace(
        tool="shell",
        kwargs={"paths": ["pkg/a.py"]},
        args=[],
        content="",
    )
    assert _extract_paths(use_shell) == []
