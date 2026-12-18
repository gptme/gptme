"""Default test init must not load the gh tool."""

from gptme.tools import get_tool, get_tools, init_tools


def test_autouse_init_does_not_load_gh():
    """A pytest worker must not start with gh loaded.

    Autouse init_ loads tools before the CLI can pass --tools, and init()
    ignores a second call. requires_api CLI tests then start a live in-process
    agent; if gh is in that toolchain it can talk to GitHub from the worker.
    """
    assert all(t.name != "gh" for t in get_tools())
    assert get_tool("gh") is None


def test_tests_can_still_load_gh_explicitly():
    init_tools(["gh"])
    assert get_tool("gh") is not None
