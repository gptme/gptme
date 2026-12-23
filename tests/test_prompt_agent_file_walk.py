"""Agent-file descriptor walk on platforms without O_PATH (gptme/gptme#5538)."""

import errno
import os

import pytest


@pytest.fixture
def search_only_ancestor(tmp_path, monkeypatch, request):
    """A checkout beneath a directory we may search but not list.

    Mode 0111 stands in for another user's 0711 home: the owner bits apply to
    us, so 0711 would still grant read permission.

    ``no_o_path`` drops O_PATH so Linux takes the macOS/BSD descriptor walk;
    on macOS/BSD the fixture exercises the native path unchanged.
    """
    if not hasattr(os, "getuid") or os.getuid() == 0:
        pytest.skip("needs a non-root POSIX user: root ignores directory modes")
    if request.param == "no_o_path":
        monkeypatch.delattr(os, "O_PATH", raising=False)
    locked = tmp_path / "locked"
    repo = locked / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pkg").mkdir()
    (repo / "pkg" / "AGENTS.md").write_text("# Search-only rules")
    locked.chmod(0o111)
    try:
        yield repo
    finally:
        locked.chmod(0o755)


@pytest.mark.parametrize("search_only_ancestor", ["native", "no_o_path"], indirect=True)
def test_agent_file_loads_beneath_search_only_ancestor(search_only_ancestor):
    from gptme.prompts import workspace as module

    repo = search_only_ancestor
    rules = repo / "pkg" / "AGENTS.md"
    assert module.read_agent_file(rules, repo) == "# Search-only rules"


@pytest.mark.parametrize("search_only_ancestor", ["native", "no_o_path"], indirect=True)
def test_search_only_ancestor_still_refuses_a_directory_swap(
    search_only_ancestor, requires_symlinks, monkeypatch, request
):
    from gptme.prompts import workspace as module

    repo = search_only_ancestor
    rules = repo / "pkg" / "AGENTS.md"
    outside = repo.parent.parent / "outside"
    outside.mkdir()
    (outside / "AGENTS.md").write_text("replacement")
    original_check = module._is_loadable_agent_file

    def check_and_replace(*args, **kwargs):
        accepted = original_check(*args, **kwargs)
        rules.parent.rename(repo / "old-pkg")
        rules.parent.symlink_to(outside, target_is_directory=True)
        return accepted

    monkeypatch.setattr(module, "_is_loadable_agent_file", check_and_replace)
    # The swap must be refused by a validation check, not merely fail to open
    # the path. "No such file or directory" also contains "directory", so match
    # on errno and on the identity-check message instead of on substrings: a
    # regression that drops ``remainder`` and opens the wrong path raises
    # ENOENT, which no branch here is allowed to produce.
    try:
        content = module.read_agent_file(rules, repo)
    except OSError as err:
        if err.errno is None:
            assert "changed during validation" in str(err), (
                f"expected the identity check to reject the swap, got {err!r}"
            )
        else:
            assert err.errno in (errno.ELOOP, errno.ENOTDIR), (
                f"expected the swapped symlink to be refused, got {err!r}"
            )
        joined_open = request.node.callspec.params[
            "search_only_ancestor"
        ] == "no_o_path" and not hasattr(os, "O_NOFOLLOW_ANY")
        if joined_open:
            # The search-only ancestor forces the joined-remainder open, which
            # has no O_NOFOLLOW_ANY here, so it follows the swapped ``pkg``
            # symlink: the refusal must come from the identity check, not from
            # the kernel rejecting the symlink. Assert that, so a regression
            # that opened the wrong path (ENOENT) or accepted the replacement
            # cannot pass as "the swap was detected".
            assert err.errno is None and "changed during validation" in str(err), (
                f"expected the identity check to refuse the joined open, got {err!r}"
            )
    else:
        pytest.fail(f"read_agent_file returned {content!r} for a swapped directory")
