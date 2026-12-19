"""File listings must show non-ASCII names verbatim, not git's octal quoting."""

import subprocess

import pytest

from gptme.util.context import _dir_to_listing
from gptme.util.tree import get_tree_output

NAME = "señal_文档.py"


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "core.quotePath", "true"], cwd=tmp_path, check=True
    )
    (tmp_path / NAME).write_text("x")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    return tmp_path


def test_dir_listing_non_ascii(repo):
    assert NAME in _dir_to_listing(repo, "dir").splitlines()


def test_tree_output_non_ascii(repo, monkeypatch):
    monkeypatch.setenv("GPTME_CONTEXT_TREE", "1")
    output = get_tree_output(repo, method="git")
    assert output is not None
    assert NAME in output.splitlines()
