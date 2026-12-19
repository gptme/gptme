"""Default test init must not load the gh tool."""

import shutil

import pytest

from gptme.tools import get_available_tools, get_tool, init_tools

requires_gh_cli = pytest.mark.skipif(
    shutil.which("gh") is None, reason="gh CLI not installed"
)


def test_autouse_init_does_not_load_gh():
    """A pytest worker must not start with gh loaded.

    Autouse init_ loads tools before the CLI can pass --tools, and init()
    ignores a second call. requires_api CLI tests then start a live in-process
    agent; if gh is in that toolchain it can talk to GitHub from the worker.
    """
    assert get_tool("gh") is None


def test_gh_spec_is_disabled_by_default():
    """The exclusion happens at discovery, not by trimming the loaded registry.

    get_toolchain() skips disabled-by-default specs unless an allowlist names
    them, so marking the gh spec disabled keeps it out of the default toolchain
    without mutating loaded tools after init() and without depending on test
    order.
    """
    gh_specs = [t for t in get_available_tools() if t.name == "gh"]
    assert gh_specs, "gh tool module was not discovered"
    assert all(spec.disabled_by_default for spec in gh_specs)


@requires_gh_cli
def test_tests_can_still_load_gh_explicitly():
    init_tools(["gh"])
    assert get_tool("gh") is not None
