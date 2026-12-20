"""File listings must show non-ASCII names verbatim, not git's octal quoting."""

import subprocess

import pytest

from gptme.util.context import _dir_to_listing
from gptme.util.tree import _reduce_tree_output_by_depth, get_tree_output

NAME = "señal_文档.py"
SEP_NAME = "z\u2028a.py"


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
    assert NAME in _dir_to_listing(repo, "dir").split("\n")


def test_tree_output_non_ascii(repo, monkeypatch):
    monkeypatch.setenv("GPTME_CONTEXT_TREE", "1")
    output = get_tree_output(repo, method="git")
    assert output is not None
    assert NAME in output.split("\n")


def test_dir_listing_unicode_line_separator(repo):
    (repo / SEP_NAME).write_text("x")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    lines = _dir_to_listing(repo, "dir").split("\n")
    assert SEP_NAME in lines
    assert "z" not in lines
    assert "a.py" not in lines


def test_reduce_tree_output_unicode_line_separator():
    output = f"{SEP_NAME}\ndeep/nested/file.py\n"
    reduced = _reduce_tree_output_by_depth(output, budget=len(SEP_NAME) + 5)
    assert reduced == SEP_NAME


def test_reduce_tree_output_preserves_blank_lines():
    output = "./a:\nx\n\n./a/b:\ny\n"
    reduced = _reduce_tree_output_by_depth(output, budget=12)
    assert reduced == "./a:\nx\n\ny"
