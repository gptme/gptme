"""Tests for gptme.hooks.tool_target_instructions."""

from pathlib import Path

from gptme.hooks.tool_target_instructions import _extract_paths
from gptme.tools.base import ToolUse


def test_extract_paths_list_and_tuple() -> None:
    use_list = ToolUse(
        tool="read",
        args=[],
        content="",
        kwargs={"paths": ["pkg/a.py", "pkg/b.py"]},  # type: ignore[dict-item]
    )
    assert _extract_paths(use_list) == [Path("pkg/a.py"), Path("pkg/b.py")]

    use_tuple = ToolUse(
        tool="read",
        args=[],
        content="",
        kwargs={"files": ("src/x.py", "src/y.py")},  # type: ignore[dict-item]
    )
    assert _extract_paths(use_tuple) == [Path("src/x.py"), Path("src/y.py")]


def test_extract_paths_strings_and_dedup() -> None:
    use_comma = ToolUse(
        tool="read",
        args=[],
        content="",
        kwargs={"paths": "pkg/a.py, pkg/b.py, pkg/a.py"},
    )
    assert _extract_paths(use_comma) == [Path("pkg/a.py"), Path("pkg/b.py")]

    use_newline = ToolUse(
        tool="read",
        args=[],
        content="",
        kwargs={"paths": "pkg/a.py\npkg/b.py"},
    )
    assert _extract_paths(use_newline) == [Path("pkg/a.py"), Path("pkg/b.py")]

    use_single = ToolUse(
        tool="save",
        args=[],
        content="",
        kwargs={"path": "pkg/a.py"},
    )
    assert _extract_paths(use_single) == [Path("pkg/a.py")]


def test_extract_paths_empty_and_unknown_tool() -> None:
    use_empty_list = ToolUse(
        tool="read",
        args=[],
        content="",
        kwargs={"paths": []},  # type: ignore[dict-item]
    )
    assert _extract_paths(use_empty_list) == []

    use_shell = ToolUse(
        tool="shell",
        args=[],
        content="",
        kwargs={"paths": ["pkg/a.py"]},  # type: ignore[dict-item]
    )
    assert _extract_paths(use_shell) == []
