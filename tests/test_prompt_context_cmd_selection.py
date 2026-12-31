"""Which parts of the prompt ``--context`` selects when a project has a context_cmd."""

import pytest

from gptme.prompts import get_prompt
from gptme.tools import init_tools


@pytest.fixture(autouse=True)
def init():
    init_tools()


@pytest.mark.parametrize(
    ("include", "runs", "files"),
    [
        (["cmd"], 1, False),
        (["files"], 0, True),
        (["files", "cmd"], 1, True),
        ([], 0, False),
    ],
)
@pytest.mark.parametrize("same_as_agent", [False, True])
def test_context_cmd_runs_without_the_prompt_files(
    tmp_path, monkeypatch, include, runs, files, same_as_agent
):
    """``--context cmd`` runs the project's command once, also as an agent's workspace."""
    monkeypatch.setenv("GPTME_TRUST_PROJECT_SHELL", "1")
    (tmp_path / "gptme.toml").write_text('context_cmd = "echo CMD-MARKER"\n')
    (tmp_path / "AGENTS.md").write_text("FILE-MARKER\n")
    text = "\n".join(
        msg.content
        for msg in get_prompt(
            [],
            workspace=tmp_path,
            agent_path=tmp_path if same_as_agent else None,
            context_mode="selective",
            context_include=include,
        )
    )
    # Counts output lines: the section also shows the command itself
    assert text.count("\nCMD-MARKER") == runs
    # An agent's own files are always included
    assert ("FILE-MARKER" in text) == (files or same_as_agent)
