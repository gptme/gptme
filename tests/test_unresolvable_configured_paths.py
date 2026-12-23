"""Hostile path values in user config / env must be skipped with a warning, not abort startup.

Symlink loop -> RuntimeError (py<3.13), over-long component -> OSError ENAMETOOLONG,
NUL byte -> ValueError from Path.resolve()/exists().
"""

import os
from pathlib import Path

import pytest

from gptme.plugins import discover_plugins
from gptme.prompts.workspace import resolve_prompt_file_paths


@pytest.fixture
def bad_paths(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "a").symlink_to(tmp_path / "b")
    (tmp_path / "b").symlink_to(tmp_path / "a")
    return {
        "loop": str(tmp_path / "a"),
        "toolong": str(tmp_path / ("x" * 300)),
        "nul": str(tmp_path) + "/x\x00y",
    }


@pytest.mark.parametrize("kind", ["loop", "toolong", "nul"])
def test_discover_plugins_skips_unresolvable(bad_paths, kind):
    assert discover_plugins([Path(bad_paths[kind])]) == []


@pytest.mark.parametrize("kind", ["loop", "toolong", "nul"])
def test_prompt_files_skip_unresolvable(bad_paths, tmp_path, kind):
    assert resolve_prompt_file_paths([bad_paths[kind]], tmp_path) == []


@pytest.mark.parametrize("kind", ["loop", "toolong"])
def test_lessons_extra_dirs_env_skips_unresolvable(bad_paths, kind, monkeypatch):
    from gptme.lessons.index import LessonIndex

    monkeypatch.setenv("GPTME_LESSONS_EXTRA_DIRS", bad_paths[kind])
    LessonIndex._default_dirs()  # must not raise


def test_try_resolve_dir_nul_returns_none(bad_paths):
    from gptme.lessons.index import _try_resolve_dir

    assert _try_resolve_dir(bad_paths["nul"], "test") is None


@pytest.mark.parametrize("kind", ["loop", "nul"])
def test_plugin_lesson_dirs_skip_unresolvable_plugin_path(bad_paths, kind, monkeypatch):
    from gptme.config import get_config
    from gptme.lessons.index import LessonIndex

    cfg = get_config()
    monkeypatch.setattr(
        type(cfg),
        "get_plugin_config",
        lambda self: ([Path(bad_paths[kind])], None),
    )
    LessonIndex._default_dirs()  # must not raise


def test_plugin_config_keeps_dedup_after_unresolvable_entry(bad_paths, tmp_path):
    from gptme.config import Config, UserConfig

    good = tmp_path / "plugins"
    good.mkdir()
    user = UserConfig()
    user.plugins.paths = [bad_paths["loop"], bad_paths["nul"], str(good), str(good)]
    paths, _ = Config(user=user).get_plugin_config()
    assert paths.count(good) == 1
    assert len(paths) == 3


@pytest.mark.parametrize("kind", ["direct", "child"])
def test_discover_plugins_skips_unreadable_dir(tmp_path, kind):
    """A configured dir that stats fine but cannot be searched must not raise.

    ``[plugins] paths`` pointing at a mode-000 directory passes
    ``os.path.exists``/``isdir``; the follow-up stat of ``__init__.py`` (or
    ``iterdir()``) raises ``PermissionError`` on Python < 3.14.
    """
    import os

    if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("permission bits are not enforced here")

    if kind == "direct":
        blocked = tmp_path / "blocked"
        blocked.mkdir()
        (blocked / "__init__.py").write_text("")
        search_path = blocked
    else:
        search_path = tmp_path / "plugins"
        search_path.mkdir()
        blocked = search_path / "blocked"
        blocked.mkdir()
        (blocked / "__init__.py").write_text("")

    blocked.chmod(0)
    try:
        assert discover_plugins([search_path]) == []
    finally:
        blocked.chmod(0o700)


def _make_search_path_with_blocked_child(tmp_path: Path) -> tuple[Path, Path]:
    """A search path holding one valid plugin and one mode-000 child dir."""
    search_path = tmp_path / "plugins"
    search_path.mkdir()

    good = search_path / "good_plugin"
    good.mkdir()
    (good / "__init__.py").write_text("# Plugin init")
    (good / "tools").mkdir()
    (good / "tools" / "__init__.py").write_text("# Tools init")

    blocked = search_path / "blocked"
    blocked.mkdir()
    (blocked / "__init__.py").write_text("")
    return search_path, blocked


def test_discover_plugins_keeps_siblings_of_unreadable_child(tmp_path):
    """One unsearchable child must not discard its siblings in the same path.

    The path itself is searchable, so ``iterdir()`` succeeds; only the
    ``__init__.py`` stat inside ``blocked`` raises ``EACCES``. The good plugin
    next to it must still be discovered.
    """
    import os

    if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("permission bits are not enforced here")

    search_path, blocked = _make_search_path_with_blocked_child(tmp_path)

    blocked.chmod(0)
    try:
        try:
            (blocked / "__init__.py").exists()
        except OSError:
            pass
        else:
            pytest.skip("Path.exists() no longer raises on EACCES (Python >= 3.14)")
        names = [p.name for p in discover_plugins([search_path])]
    finally:
        blocked.chmod(0o700)

    assert names == ["good_plugin"]


def test_discover_plugins_skips_child_that_raises_oserror(tmp_path, monkeypatch):
    """Version-independent guard: a child probe that raises OSError skips that child only.

    ``Path.exists()`` returns False instead of raising on Python >= 3.14, so the
    permission-bit test above cannot exercise the per-child guard on every
    interpreter. Raise the same ``PermissionError`` a mode-000 child produces.
    """
    from gptme import plugins as plugins_mod

    search_path, blocked = _make_search_path_with_blocked_child(tmp_path)
    real_is_plugin_dir = plugins_mod._is_plugin_dir

    def fake_is_plugin_dir(path: Path) -> bool:
        if path == blocked:
            raise PermissionError(13, "Permission denied", str(path))
        return real_is_plugin_dir(path)

    monkeypatch.setattr(plugins_mod, "_is_plugin_dir", fake_is_plugin_dir)

    names = [p.name for p in discover_plugins([search_path])]
    assert names == ["good_plugin"]


@pytest.mark.parametrize("level", ["path", "child"])
def test_skipped_plugin_path_is_not_cached(tmp_path, monkeypatch, level):
    """A result built while a path or child was skipped must not be cached.

    Otherwise a briefly unreadable plugin directory hides its plugins until the
    process restarts (gptme/gptme#6873).
    """
    from gptme import plugins as plugins_mod

    monkeypatch.setattr(plugins_mod, "_plugin_cache", {})
    search_path, blocked = _make_search_path_with_blocked_child(tmp_path)
    (blocked / "tools").mkdir()
    (blocked / "tools" / "__init__.py").write_text("")
    target = search_path if level == "path" else blocked
    real_is_plugin_dir = plugins_mod._is_plugin_dir
    unreadable = True

    def flaky_is_plugin_dir(path: Path) -> bool:
        if unreadable and path == target:
            raise PermissionError(13, "Permission denied", str(path))
        return real_is_plugin_dir(path)

    monkeypatch.setattr(plugins_mod, "_is_plugin_dir", flaky_is_plugin_dir)

    first = sorted(p.name for p in discover_plugins([search_path]))
    assert first == ([] if level == "path" else ["good_plugin"])
    assert plugins_mod._plugin_cache == {}

    unreadable = False
    names = sorted(p.name for p in discover_plugins([search_path]))
    assert names == ["blocked", "good_plugin"]
    # A complete result is cached as before.
    assert len(plugins_mod._plugin_cache) == 1


def test_project_files_glob_skips_symlink_loop(tmp_path):
    """A glob matching a symlink loop must skip it, not raise from f.resolve()."""
    from gptme.prompts.workspace import prompt_workspace

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a").symlink_to(ws / "b")
    (ws / "b").symlink_to(ws / "a")
    (ws / "ok.md").write_text("hello")
    (ws / "gptme.toml").write_text('[prompt]\nfiles = ["*"]\n')
    msgs = list(prompt_workspace(ws, include_user_context=False))
    files = [Path(str(f)).name for m in msgs for f in m.files]
    assert "ok.md" in files
    assert "a" not in files


@pytest.fixture
def exists_swallows_eacces(monkeypatch):
    """Make ``Path.exists``/``is_dir`` behave as on Python >= 3.14.

    There they return False on ``EACCES`` instead of raising, so an unreadable
    entry looks missing. Patching them reproduces that on every interpreter.
    """
    from pathlib import Path as _Path

    monkeypatch.setattr(_Path, "exists", lambda self, **kw: os.path.exists(self))
    monkeypatch.setattr(_Path, "is_dir", lambda self, **kw: os.path.isdir(self))


def _skip_if_perms_unenforced():
    if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("permission bits are not enforced here")


@pytest.mark.parametrize("what", ["child", "hooks", "search_path_parent"])
def test_unreadable_entry_is_not_cached_when_exists_swallows_eacces(
    tmp_path, monkeypatch, exists_swallows_eacces, what
):
    """An unreadable entry that probes as "missing" must still not be cached.

    Uses real mode-000 directories (no stub raising ``PermissionError``): the
    path that matters on Python >= 3.14 is a probe that returns False, not one
    that raises (gptme/gptme#6873).
    """
    from gptme import plugins as plugins_mod

    _skip_if_perms_unenforced()
    monkeypatch.setattr(plugins_mod, "_plugin_cache", {})
    search_path, blocked = _make_search_path_with_blocked_child(tmp_path)
    (blocked / "hooks").mkdir()
    (blocked / "hooks" / "my_hook.py").write_text("")

    target = {
        "child": blocked,
        "hooks": blocked / "hooks",
        "search_path_parent": search_path.parent,
    }[what]
    configured = search_path

    target.chmod(0)
    try:
        discover_plugins([configured])
        assert plugins_mod._plugin_cache == {}
    finally:
        target.chmod(0o700)

    found = {p.name: p for p in discover_plugins([configured])}
    assert set(found) == {"blocked", "good_plugin"}
    assert found["blocked"].hook_modules == ["blocked.hooks.my_hook"]
    assert len(plugins_mod._plugin_cache) == 1


@pytest.mark.parametrize("nested", [False, True])
def test_unreadable_src_package_keeps_readable_siblings_and_is_not_cached(
    tmp_path, monkeypatch, exists_swallows_eacces, nested
):
    """One unreadable ``src/<pkg>/`` must not drop its readable sibling.

    ``nested`` is a configured path that is itself the src-layout project
    (strategy 2); otherwise the project is a child of the path (strategy 3,
    e.g. ``plugins/gptme-tts/``). Real mode-000 directories, as on Python >= 3.14
    where the probe returns False instead of raising (gptme/gptme#6873).
    """
    from gptme import plugins as plugins_mod

    _skip_if_perms_unenforced()
    monkeypatch.setattr(plugins_mod, "_plugin_cache", {})
    project = tmp_path / "plugins" / "proj"
    for pkg in ("good", "blocked"):
        (project / "src" / pkg).mkdir(parents=True)
        (project / "src" / pkg / "__init__.py").write_text("")
    (project / "pyproject.toml").write_text("")
    configured = project if nested else project.parent
    blocked = project / "src" / "blocked"

    blocked.chmod(0)
    try:
        first = discover_plugins([configured])
        assert [m for p in first for m in p.tool_modules] == ["good"]
        assert plugins_mod._plugin_cache == {}
    finally:
        blocked.chmod(0o700)

    again = discover_plugins([configured])
    assert sorted(m for p in again for m in p.tool_modules) == ["blocked", "good"]
    assert len(plugins_mod._plugin_cache) == 1


@pytest.mark.parametrize("layout", ["child", "src_nested", "src_child"])
def test_unreadable_component_dir_keeps_readable_plugins_and_is_not_cached(
    tmp_path, monkeypatch, exists_swallows_eacces, layout
):
    """An unreadable ``hooks/`` dir drops only that component.

    ``src/good/`` and the readable ``tools/`` of the plugin that owns the
    blocked ``hooks/`` must still load, and the result must not be cached
    (gptme/gptme#6873).
    """
    from gptme import plugins as plugins_mod

    _skip_if_perms_unenforced()
    monkeypatch.setattr(plugins_mod, "_plugin_cache", {})
    root = tmp_path / "plugins"
    if layout == "child":
        proj = root / "blocked"
        proj.mkdir(parents=True)
        (proj / "__init__.py").write_text("")
        configured, owner = root, proj
    else:
        proj = root / "proj"
        for pkg in ("good", "other"):
            (proj / "src" / pkg).mkdir(parents=True)
            (proj / "src" / pkg / "__init__.py").write_text("")
        (proj / "pyproject.toml").write_text("")
        configured = proj if layout == "src_nested" else root
        owner = proj / "src" / "other"
    (owner / "tools").mkdir()
    (owner / "tools" / "my_tool.py").write_text("")
    (owner / "hooks").mkdir()
    (owner / "hooks" / "my_hook.py").write_text("")

    (owner / "hooks").chmod(0)
    try:
        first = discover_plugins([configured])
        assert first, "readable plugins must survive an unreadable hooks/ dir"
        modules = {m for p in first for m in p.tool_modules}
        assert any(m.endswith("tools.my_tool") or m == "other" for m in modules)
        assert not any(p.hook_modules for p in first)
        if layout != "child":
            assert "good" in modules
        assert plugins_mod._plugin_cache == {}
    finally:
        (owner / "hooks").chmod(0o700)

    again = discover_plugins([configured])
    assert any(p.hook_modules for p in again)
    assert len(plugins_mod._plugin_cache) == 1


def test_doctor_imported_copy_tolerates_unreadable_src_package(
    tmp_path, exists_swallows_eacces
):
    """``/doctor`` must not fail the whole plugin report for one blocked package."""
    from gptme.cli.doctor import _is_imported_copy
    from gptme.plugins import Plugin

    _skip_if_perms_unenforced()
    project = tmp_path / "proj"
    for pkg in ("good", "blocked"):
        (project / "src" / pkg).mkdir(parents=True)
        (project / "src" / pkg / "__init__.py").write_text("")
    (project / "pyproject.toml").write_text("")
    blocked = project / "src" / "blocked"

    blocked.chmod(0)
    try:
        # Not imported from this copy, so False; the point is that it returns.
        assert _is_imported_copy(Plugin(name="proj", path=project)) is False
    finally:
        blocked.chmod(0o700)
