"""Shell preview formatters must keep fenced output in a single code block.

The compact previews for ``git log``, ``gh ... list`` and query-pruned output
wrap command output with ``md_codeblock``, whose fence outgrows any backtick
run in the content. These tests parse the rendered message, so a regression to
a hard-coded triple-backtick fence (which output containing ``` would close
early) fails here.
"""

from types import SimpleNamespace

import pytest
from markdown_it import MarkdownIt

import gptme.tools.shell as shell

INNER = "```"


def _stdout_fences(msg: str) -> list:
    fences = [t for t in MarkdownIt("commonmark").parse(msg) if t.type == "fence"]
    return [f for f in fences if f.info == "stdout"]


def _assert_single_block_keeps(msg: str, line: str) -> None:
    fences = _stdout_fences(msg)
    assert len(fences) == 1, msg
    assert line in fences[0].content.splitlines()


@pytest.mark.parametrize(
    ("formatter", "cmd", "n_lines"),
    [
        (
            shell._format_git_log_preview,
            "git log --oneline",
            shell._GIT_LOG_PREVIEW_LINES + 5,
        ),
        (shell._format_gh_list_preview, "gh pr list", shell._GH_LIST_PREVIEW_LINES + 5),
    ],
)
def test_list_previews_keep_inner_fence_in_one_block(formatter, cmd, n_lines):
    # The backtick line sits inside the previewed head, so it is rendered.
    lines = [f"line {i}" for i in range(n_lines)]
    lines[1] = INNER
    msg = formatter(cmd, "\n".join(lines), None)
    assert msg is not None
    _assert_single_block_keeps(msg, INNER)


def test_query_pruned_output_keeps_inner_fence_in_one_block(monkeypatch):
    plan = SimpleNamespace(
        kept_lines=3,
        total_lines=3,
        apply=lambda lines: "\n".join(lines),
    )
    monkeypatch.setattr(shell, "plan_tool_output_prune", lambda *a, **k: plan)
    monkeypatch.setattr(shell, "get_path_fn", lambda *a, **k: None)

    msg = shell._format_query_pruned_output("cat notes.md", f"a\n{INNER}\nb", None)
    assert msg is not None
    _assert_single_block_keeps(msg, INNER)
