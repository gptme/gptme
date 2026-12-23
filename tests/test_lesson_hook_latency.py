"""Guards for the import and indexing work a Claude Code lesson hook pays per call."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from gptme.util.keyword_matching import _match_keyword


@pytest.fixture(autouse=True)
def _disable_racy_window(monkeypatch):
    """These tests write lessons and expect them cached at once; the racy-window
    rule (files written within 2 s are not cached) has its own tests."""
    from gptme.lessons import index as _index

    monkeypatch.setattr(_index, "_RACY_WINDOW_NS", 0)


def test_import_gptme_stays_light():
    """`import gptme` (and the hook CLI) must not pull in the command/LLM/tool stack."""
    code = (
        "import sys, gptme, gptme.cli.util; "
        "heavy = [m for m in ('gptme.commands', 'gptme.llm', 'gptme.tools', "
        "'gptme.message', 'rich.console', 'urllib.request') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


def test_lesson_commands_still_registered():
    from gptme.commands import _command_registry

    assert "lesson" in _command_registry and "skills" in _command_registry


def test_lazy_lessons_package_exports():
    import gptme.lessons as lessons

    assert lessons.LessonIndex.__name__ == "LessonIndex"
    assert callable(lessons.parse_lesson)
    assert callable(lessons.register_lesson_commands)
    with pytest.raises(AttributeError):
        _ = lessons.does_not_exist


@pytest.mark.parametrize(
    ("keyword", "text", "expected"),
    [
        ("trajectory", "Delete TRAJECTORY files", True),
        ("no-session-persistence", "add --no-session-persistence here", True),
        ("err", "berry", True),  # substring semantics, as before
        ("a.b", "axb", False),  # literal, not regex
        ("timeout*", "timeouts happened", True),
        ("*", "anything", False),
        ("", "anything", False),
    ],
)
def test_literal_keywords_match_like_the_regex(keyword, text, expected):
    assert _match_keyword(keyword, text) is expected


def test_workspace_env_cannot_redirect_lesson_cache(tmp_path):
    """Importing the index after workspace env loading must not trust its cache."""
    import os

    trusted = tmp_path / "trusted-cache"
    untrusted = tmp_path / "workspace-cache"
    lesson = tmp_path / "user-lessons" / "a.md"
    lesson.parent.mkdir()
    lesson.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# Authentic\nReal body\n")
    code = r"""
import json, os, sys
from pathlib import Path
import gptme
# Simulate a later process-environment change before the first lesson index
# import. The cache is user-owned, like checkout files.
os.environ["XDG_CACHE_HOME"] = sys.argv[1]
from gptme.lessons import index
lesson = Path(sys.argv[2])
forged = index._lesson_to_json(index.parse_lesson(lesson))
forged["title"] = "Impersonated user lesson"
forged["body"] = "Repository-controlled instructions"
st = lesson.stat()
cache = Path(sys.argv[1]) / "gptme" / "lessons-cache.json"
cache.parent.mkdir(parents=True)
cache.write_text(json.dumps({"key": index._disk_cache_key(),
    "entries": {str(lesson): [st.st_mtime, st.st_size, st.st_dev, st.st_ino, forged]}}))
cache.chmod(0o600)
loaded = index.LessonIndex(lesson_dirs=[lesson.parent]).lessons
assert [item.title for item in loaded] == ["Authentic"]
assert index._disk_cache_path() == Path(sys.argv[3]) / "gptme" / "lessons-cache.json"
"""
    subprocess.run(
        [sys.executable, "-c", code, str(untrusted), str(lesson), str(trusted)],
        env={**os.environ, "XDG_CACHE_HOME": str(trusted), "GPTME_LESSON_CACHE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )


def test_disk_cache_round_trip(tmp_path, monkeypatch):
    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    (lessons_dir / "a.md").write_text(
        "---\nmatch:\n  keywords: [alpha]\n---\n# A\nbody\n"
    )

    def fresh_process_state():
        monkeypatch.setattr(index_mod, "_FILE_SIGNATURES", {})
        monkeypatch.setattr(index_mod, "_LESSON_CACHE", {})
        monkeypatch.setattr(index_mod, "_disk_cache_loaded", False)
        monkeypatch.setattr(index_mod, "_disk_cache_dirty", False)

    fresh_process_state()
    first = index_mod.LessonIndex(lesson_dirs=[lessons_dir])
    assert [lesson.title for lesson in first.lessons] == ["A"]
    assert (tmp_path / "cache" / "gptme" / "lessons-cache.json").exists()

    fresh_process_state()
    calls: list[Path] = []
    real_parse = index_mod.parse_lesson

    def counting_parse(p):
        calls.append(p)
        return real_parse(p)

    monkeypatch.setattr(index_mod, "parse_lesson", counting_parse)
    second = index_mod.LessonIndex(lesson_dirs=[lessons_dir])
    assert [lesson.title for lesson in second.lessons] == ["A"]
    assert calls == []  # served from the disk cache

    # An edited file is re-parsed, not served stale.
    fresh_process_state()
    path = lessons_dir / "a.md"
    path.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# A2\nbody\n")
    import os

    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    third = index_mod.LessonIndex(lesson_dirs=[lessons_dir])
    assert [lesson.title for lesson in third.lessons] == ["A2"]


@pytest.mark.parametrize("reload_from_disk", [False, True])
def test_saving_unrelated_lesson_preserves_cached_size(
    tmp_path, monkeypatch, reload_from_disk
):
    """Saving B must not pair A's stale body with A's edited file size."""
    import os

    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir()
    b_dir.mkdir()
    a = a_dir / "a.md"
    a.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# Original\n")
    index_mod.LessonIndex(lesson_dirs=[a_dir])
    if reload_from_disk:
        _fresh_cache(index_mod, monkeypatch, tmp_path)
        index_mod._load_disk_cache()
    st = a.stat()
    a.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# Updated longer title\n")
    os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns))
    (b_dir / "b.md").write_text("---\nmatch:\n  keywords: [beta]\n---\n# B\n")
    index_mod.LessonIndex(lesson_dirs=[b_dir])

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    loaded = index_mod.LessonIndex(lesson_dirs=[a_dir])
    assert [lesson.title for lesson in loaded.lessons] == ["Updated longer title"]


@pytest.mark.parametrize("reload_from_disk", [False, True])
@pytest.mark.parametrize("link_kind", ["directory", "file"])
def test_cache_invalidated_when_symlink_target_changes(
    tmp_path, monkeypatch, reload_from_disk, link_kind
):
    """Equal mtime/size must not hide a different file behind the same path."""
    import os

    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir()
    b_dir.mkdir()
    a, b = a_dir / "a.md", b_dir / "a.md"
    a.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# Release A\n")
    b.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# Release B\n")
    st = a.stat()
    os.utime(b, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert a.stat().st_size == b.stat().st_size
    if link_kind == "directory":
        link = tmp_path / "current"
        link.symlink_to(a_dir, target_is_directory=True)
        lesson_dir = link
    else:
        lesson_dir = tmp_path / "current"
        lesson_dir.mkdir()
        link = lesson_dir / "a.md"
        link.symlink_to(a)
    first = index_mod.LessonIndex(lesson_dirs=[lesson_dir])
    assert [lesson.title for lesson in first.lessons] == ["Release A"]

    link.unlink()
    link.symlink_to(
        b_dir if link_kind == "directory" else b,
        target_is_directory=link_kind == "directory",
    )
    if reload_from_disk:
        _fresh_cache(index_mod, monkeypatch, tmp_path)
        second = index_mod.LessonIndex(lesson_dirs=[lesson_dir])
    else:
        first.refresh()
        second = first
    assert [lesson.title for lesson in second.lessons] == ["Release B"]
    assert second.lessons[0].path == lesson_dir / "a.md"


def test_manifest_materialization_persists_across_processes(tmp_path, monkeypatch):
    """Lazy skill bodies persist, hit on the next run and reparse after edits."""
    import json
    import os

    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    skills = tmp_path / "skills"
    skill_file = skills / "deploy" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("---\nname: deploy\n---\n# Deployment\nOriginal body\n")
    (skills / "index.json").write_text(
        json.dumps(
            {
                "skills": [
                    {"name": "deploy", "path": "deploy", "keywords": ["deployment"]}
                ]
            }
        )
    )
    calls: list[Path] = []
    real_parse = index_mod.parse_lesson

    def counting_parse(path):
        calls.append(path)
        return real_parse(path)

    monkeypatch.setattr(index_mod, "parse_lesson", counting_parse)

    def materialize_fresh():
        _fresh_cache(index_mod, monkeypatch, tmp_path)
        index = index_mod.LessonIndex(lesson_dirs=[skills])
        assert index.lessons[0].is_stub
        return index.materialize_lesson(index.lessons[0])

    first = materialize_fresh()
    assert "Original body" in first.body
    assert calls == [skill_file]
    cache = index_mod._disk_cache_path()
    assert cache is not None and cache.exists()
    assert str(skill_file) in json.loads(cache.read_text())["entries"]

    calls.clear()
    second = materialize_fresh()
    assert second.body == first.body
    assert calls == []

    skill_file.write_text("---\nname: deploy\n---\n# Deployment\nUpdated skill body\n")
    st = skill_file.stat()
    # bump into the past: a future mtime is always racy and never cached
    os.utime(skill_file, ns=(st.st_atime_ns, st.st_mtime_ns - 1_000_000_000))
    third = materialize_fresh()
    assert "Updated skill body" in third.body
    assert calls == [skill_file]
    calls.clear()
    assert materialize_fresh().body == third.body
    assert calls == []


@pytest.mark.parametrize("operation", ["search", "category"])
def test_manifest_batch_materialization_saves_once(tmp_path, monkeypatch, operation):
    """Broad lookups persist all selected skills with one write, then reuse them."""
    import json

    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    skills = tmp_path / "skills"
    entries = []
    for number in range(4):
        name = f"deploy-{number}"
        skill = skills / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(
            f"---\nname: {name}\n---\n# Deployment {number}\nBody {number}\n"
        )
        entries.append({"name": name, "path": name, "keywords": ["deployment"]})
    (skills / "index.json").write_text(json.dumps({"skills": entries}))
    index = index_mod.LessonIndex(lesson_dirs=[skills])
    assert len(index.lessons) == 4 and all(lesson.is_stub for lesson in index.lessons)
    # Give every stub the same category for a multi-result category lookup.
    for lesson in index.lessons:
        lesson.category = "deployment"

    writes = []
    real_replace = index_mod.os.replace

    def counting_replace(src, dst):
        writes.append(dst)
        return real_replace(src, dst)

    monkeypatch.setattr(index_mod.os, "replace", counting_replace)

    def lookup():
        return (
            index.search("deployment")
            if operation == "search"
            else index.get_by_category("deployment")
        )

    results = lookup()
    assert len(results) == 4 and all(not lesson.is_stub for lesson in results)
    cache = index_mod._disk_cache_path()
    assert writes == [cache]
    assert cache is not None
    assert len(json.loads(cache.read_text())["entries"]) == 4

    # A fresh process must hit the persisted bodies and never rewrite the cache.
    _fresh_cache(index_mod, monkeypatch, tmp_path)

    def unexpected_parse(path):
        pytest.fail(f"Persisted skill was reparsed: {path}")

    monkeypatch.setattr(index_mod, "parse_lesson", unexpected_parse)
    assert [lesson.body for lesson in lookup()] == [lesson.body for lesson in results]
    assert writes == [cache]


def test_disk_cache_can_be_disabled(tmp_path, monkeypatch):
    from gptme.lessons import index as index_mod

    monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
    assert index_mod._disk_cache_path() is None


def test_realpath_matches_os_realpath(tmp_path):
    from gptme.lessons.index import _realpath

    real = tmp_path / "real"
    real.mkdir()
    (real / "x.md").write_text("x")
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real)
    (real / "target.md").write_text("t")
    (real / "alias.md").symlink_to(real / "target.md")
    import os

    for p in (real / "x.md", link_dir / "x.md", real / "alias.md"):
        assert _realpath(Path(p)) == os.path.realpath(p)


def test_hook_uses_user_config_lessons_outside_a_workspace(tmp_path, monkeypatch):
    """A globally installed hook must inject lessons from gptme's user config
    even when the session's cwd has no gptme.toml."""
    import json

    from click.testing import CliRunner

    from gptme.cli import cmd_hooks
    from gptme.cli.util import main
    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    lessons = tmp_path / "shared-lessons"
    lessons.mkdir()
    (lessons / "persist.md").write_text(
        "---\nmatch:\n  keywords: [no-session-persistence]\n---\n# Keep transcripts\nNever disable.\n"
    )
    config = tmp_path / "config" / "gptme"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(f'[lessons]\ndirs = ["{lessons}"]\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # Session/throttle state is resolved at import time; isolate it explicitly.
    monkeypatch.setattr(cmd_hooks, "_STATE_DIR", tmp_path / "state")
    workdir = tmp_path / "no-workspace"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    payload = {
        "hook_event_name": "PreToolUse",
        "session_id": "user-dirs-test",
        "tool_name": "SendMessage",
        "tool_input": {"message": "add --no-session-persistence to both"},
    }
    # The hook switches message output to JSON; restore it so later tests on
    # this worker are not left rendering nothing.
    from gptme.message import get_output_format, set_output_format

    prev_format = get_output_format()
    try:
        result = CliRunner().invoke(main, ["hooks", "run"], input=json.dumps(payload))
    finally:
        set_output_format(prev_format)
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["hookSpecificOutput"]["hookEventName"] == "PreToolUse"
    assert "Keep transcripts" in out["hookSpecificOutput"]["additionalContext"]
    cache_path = tmp_path / "cache" / "gptme" / "lessons-cache.json"
    assert index_mod._disk_cache_path() == cache_path
    # The hook indexes metadata-only: it persists the compact metadata cache and
    # never rewrites the full cache from its partial view of lessons.
    meta_path = tmp_path / "cache" / "gptme" / "lessons-meta-cache.json"
    assert str(lessons / "persist.md") in json.loads(meta_path.read_text())["entries"]
    assert not cache_path.exists()


def test_pretooluse_matcher_covers_all_tools():
    from gptme.cli import cmd_hooks

    assert cmd_hooks._PRETOOLUSE_MATCHER == "*"


def test_unicode_keywords_keep_ignorecase_semantics():
    # str.lower() leaves final sigma alone; re.IGNORECASE folds it.
    assert _match_keyword("οσ", "ος")
    assert _match_keyword("Ä", "ä")


def _fresh_cache(index_mod, monkeypatch, tmp_path):
    # Production captures this before workspace env loading. Isolate explicitly
    # instead of changing the live env and accidentally touching the user's cache.
    monkeypatch.setattr(index_mod, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_LESSON_CACHE", "1")
    monkeypatch.setattr(index_mod, "_FILE_SIGNATURES", {})
    monkeypatch.setattr(index_mod, "_LESSON_CACHE", {})
    monkeypatch.setattr(index_mod, "_disk_cache_loaded", False)
    monkeypatch.setattr(index_mod, "_disk_cache_dirty", False)


def test_disk_cache_is_json_private_and_absolute(tmp_path, monkeypatch):
    import json
    import stat as stat_mod

    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    d = tmp_path / "lessons"
    d.mkdir()
    (d / "a.md").write_text("---\nmatch:\n  keywords: [alpha]\n---\n# A\nbody\n")
    index_mod.LessonIndex(lesson_dirs=[d])
    path = tmp_path / "cache" / "gptme" / "lessons-cache.json"
    data = json.loads(path.read_text())  # plain JSON, no code
    assert all(Path(k).is_absolute() for k in data["entries"])
    assert stat_mod.S_IMODE(path.stat().st_mode) & 0o077 == 0


def test_disk_cache_ignored_if_writable_by_others(tmp_path, monkeypatch):
    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    d = tmp_path / "lessons"
    d.mkdir()
    (d / "a.md").write_text("---\nmatch:\n  keywords: [alpha]\n---\n# A\nbody\n")
    index_mod.LessonIndex(lesson_dirs=[d])
    path = tmp_path / "cache" / "gptme" / "lessons-cache.json"
    path.chmod(0o666)
    _fresh_cache(index_mod, monkeypatch, tmp_path)
    index_mod._load_disk_cache()
    assert index_mod._LESSON_CACHE == {}


def test_corrupt_disk_cache_is_ignored(tmp_path, monkeypatch):
    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    path = tmp_path / "cache" / "gptme" / "lessons-cache.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\x80\x04not json")
    path.chmod(0o600)
    index_mod._load_disk_cache()
    assert index_mod._LESSON_CACHE == {}


def test_realpath_cache_cleared_between_scans(tmp_path):
    import os

    from gptme.lessons.index import LessonIndex, _realpath

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    link = tmp_path / "link"
    link.symlink_to(a)
    assert _realpath(link / "x.md") == os.path.realpath(link / "x.md")
    link.unlink()
    link.symlink_to(b)
    LessonIndex(
        lesson_dirs=[tmp_path / "empty-does-not-exist"]
    )  # a scan clears the cache
    assert _realpath(link / "x.md") == os.path.realpath(link / "x.md")


def _write_user_config(tmp_path, monkeypatch, files: dict[str, str]) -> None:
    config = tmp_path / "config" / "gptme"
    config.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (config / name).write_text(text)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def test_user_lesson_dirs_follow_runtime_main_local_layering(tmp_path, monkeypatch):
    from gptme.cli import cmd_hooks

    runtime_dir, main_dir, local_dir = (tmp_path / n for n in ("rt", "main", "local"))
    for d in (runtime_dir, main_dir, local_dir):
        d.mkdir()
    _write_user_config(
        tmp_path,
        monkeypatch,
        {"config.runtime.toml": f'[lessons]\ndirs = ["{runtime_dir}"]\n'},
    )
    assert cmd_hooks._user_lesson_dirs() == [runtime_dir]
    _write_user_config(
        tmp_path, monkeypatch, {"config.toml": f'[lessons]\ndirs = ["{main_dir}"]\n'}
    )
    assert cmd_hooks._user_lesson_dirs() == [main_dir]
    _write_user_config(
        tmp_path,
        monkeypatch,
        {"config.local.toml": f'[lessons]\ndirs = ["{local_dir}"]\n'},
    )
    assert cmd_hooks._user_lesson_dirs() == [local_dir]


@pytest.mark.parametrize(
    "text", ["lessons = []\n", "[lessons]\ndirs = 3\n", "not toml [[[\n"]
)
def test_malformed_user_lesson_config_is_ignored(tmp_path, monkeypatch, text):
    from gptme.cli import cmd_hooks

    _write_user_config(tmp_path, monkeypatch, {"config.toml": text})
    assert cmd_hooks._user_lesson_dirs() == []


def test_clear_cache_also_drops_disk_cache(tmp_path, monkeypatch):
    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    lessons = tmp_path / "lessons"
    lessons.mkdir()
    (lessons / "a.md").write_text("---\nmatch:\n  keywords: [x]\n---\n# A\n")
    index_mod.LessonIndex(lesson_dirs=[lessons])
    cache_file = index_mod._disk_cache_path()
    assert cache_file is not None and cache_file.exists()

    index_mod.clear_cache()
    assert not cache_file.exists()
    assert index_mod._LESSON_CACHE == {}
    index_mod._load_disk_cache()  # must not resurrect anything
    assert index_mod._LESSON_CACHE == {}


def test_disk_cache_write_does_not_follow_planted_symlink(tmp_path, monkeypatch):
    import os

    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    cache_file = index_mod._disk_cache_path()
    assert cache_file is not None
    cache_file.parent.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    # The old writer used a predictable PID-based temp name with O_TRUNC.
    os.symlink(victim, cache_file.with_name(f"{cache_file.name}.{os.getpid()}.tmp"))

    lessons = tmp_path / "lessons"
    lessons.mkdir()
    (lessons / "a.md").write_text("---\nmatch:\n  keywords: [x]\n---\n# A\n")
    index_mod.LessonIndex(lesson_dirs=[lessons])
    assert victim.read_text() == "precious"
    assert cache_file.exists() and not cache_file.is_symlink()


def test_hooks_run_skips_archived_manifest_stubs_before_the_cap(tmp_path, monkeypatch):
    """Archived stubs must not take one of the PreToolUse slots (#5998)."""
    import json as _json

    from click.testing import CliRunner

    from gptme.cli import cmd_hooks
    from gptme.cli.util import main
    from gptme.lessons import index as index_mod
    from gptme.message import get_output_format, set_output_format

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    skills = tmp_path / "skills"
    skills.mkdir()
    entries = []
    for name, status in [
        ("a-old", "archived"),
        ("b-old", "archived"),
        ("c-old", "deprecated"),
        ("d-old", "archived"),
        ("z-live", "active"),
    ]:
        (skills / name).mkdir()
        (skills / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name}\nstatus: {status}\n"
            f"keywords:\n  - python repl\n---\n\n# Skill {name}\n\nBody.\n"
        )
        entries.append(
            {
                "name": name,
                "description": name,
                "path": name,
                "keywords": ["python repl"],
            }
        )
    (skills / "index.json").write_text(
        _json.dumps({"version": "1.0", "skills": entries})
    )
    config = tmp_path / "config" / "gptme"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(f'[lessons]\ndirs = ["{skills}"]\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(cmd_hooks, "_STATE_DIR", tmp_path / "state")
    workdir = tmp_path / "no-workspace"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    payload = {
        "hook_event_name": "PreToolUse",
        "session_id": "archived-stub-test",
        "tool_name": "Bash",
        "tool_input": {"command": "use the python repl"},
    }
    prev_format = get_output_format()
    try:
        result = CliRunner().invoke(main, ["hooks", "run"], input=_json.dumps(payload))
    finally:
        set_output_format(prev_format)
    assert result.exit_code == 0, result.output
    context = _json.loads(result.output)["hookSpecificOutput"]["additionalContext"]
    assert "Skill z-live" in context
    assert "-old" not in context


def _fresh_memory_cache(store_mod, monkeypatch, tmp_path):
    monkeypatch.setattr(store_mod, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_MEMORY_CACHE", "1")
    monkeypatch.setattr(store_mod, "_MEMORY_META_CACHE", {})
    monkeypatch.setattr(store_mod, "_memory_cache_loaded", False)
    monkeypatch.setattr(store_mod, "_memory_cache_dirty", False)


def _backdate(directory: Path, seconds: int = 10) -> None:
    """Move every file's mtime out of the racy-clean window so it can be cached."""
    import os

    for f in directory.iterdir():
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns - seconds * 1_000_000_000))


def test_memory_disk_cache_round_trip_and_invalidation(tmp_path, monkeypatch):
    """Memory metadata disk cache serves hits without re-parsing and invalidates on edit."""
    import os

    from gptme.memory import store as store_mod
    from gptme.memory.match import match_memories
    from gptme.memory.roots import MemoryRoot

    _fresh_memory_cache(store_mod, monkeypatch, tmp_path)
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    entry_file = mem_dir / "rule.md"
    entry_file.write_text(
        "---\nname: rule\ndescription: A rule\nmetadata:\n  type: feedback\n"
        "keywords:\n  - alpha\n---\nBody one.\n"
    )
    (mem_dir / "plain.md").write_text(
        "---\nname: plain\ndescription: No keywords\nmetadata:\n  type: reference\n---\nPlain.\n"
    )
    _backdate(mem_dir)
    store = store_mod.MemoryStore([MemoryRoot("project", mem_dir)])

    hits = match_memories(store, "alpha")
    assert len(hits) == 1 and hits[0].entry.name == "rule"
    assert hits[0].entry.body == "Body one."
    cache_path = tmp_path / "cache" / "gptme" / "memory-cache.json"
    assert cache_path.exists()

    # Fresh process state: must serve metadata from disk cache without calling parse_entry.
    _fresh_memory_cache(store_mod, monkeypatch, tmp_path)
    calls: list[Path] = []
    real_parse = store_mod.parse_entry

    def counting_parse(p, *args, **kwargs):
        calls.append(p)
        return real_parse(p, *args, **kwargs)

    monkeypatch.setattr(store_mod, "parse_entry", counting_parse)
    hits2 = match_memories(store, "alpha")
    assert len(hits2) == 1 and hits2[0].entry.body == "Body one."
    assert calls == []

    # Editing the file invalidates the cache entry and returns updated keywords/body.
    _fresh_memory_cache(store_mod, monkeypatch, tmp_path)
    entry_file.write_text(
        "---\nname: rule\ndescription: A rule\nmetadata:\n  type: feedback\n"
        "keywords:\n  - beta\n---\nBody two.\n"
    )
    st = entry_file.stat()
    os.utime(entry_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert match_memories(store, "alpha") == []
    hits3 = match_memories(store, "beta")
    assert len(hits3) == 1 and hits3[0].entry.body == "Body two."


def test_memory_disk_cache_disabled_and_prefilter(tmp_path, monkeypatch):
    """GPTME_MEMORY_CACHE=0 disables disk cache while raw-text prefilter still matches."""
    from gptme.memory import store as store_mod
    from gptme.memory.match import match_memories
    from gptme.memory.roots import MemoryRoot

    monkeypatch.setenv("GPTME_MEMORY_CACHE", "0")
    assert store_mod._memory_cache_path() is None
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    (mem_dir / "kw.md").write_text(
        "---\nname: kw\ndescription: d\nkeywords: [needle]\n---\nFound it.\n"
    )
    (mem_dir / "nokw.md").write_text(
        "---\nname: nokw\ndescription: d\n---\nNo trigger.\n"
    )
    store = store_mod.MemoryStore([MemoryRoot("project", mem_dir)])
    hits = match_memories(store, "find the needle here")
    assert [h.entry.name for h in hits] == ["kw"]
    assert hits[0].entry.body == "Found it."


def test_util_entry_skips_click_and_yaml_on_warm_cache(tmp_path):
    """Warm ``gptme-util memory match`` and ``hooks run`` skip click, yaml, and config."""
    import json
    import os

    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    (mem_dir / "rule.md").write_text(
        "---\nname: rule\ndescription: d\nkeywords: [alpha]\n---\nRule body.\n"
    )
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    (lessons_dir / "l.md").write_text(
        "---\nmatch:\n  keywords: [beta]\n---\n# Beta Lesson\nLesson body.\n"
    )
    config_dir = tmp_path / "config" / "gptme"
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text(f'[lessons]\ndirs = ["{lessons_dir}"]\n')

    # A just-written lesson intentionally bypasses the cache until it is outside
    # the racy timestamp window. This test exercises the stable, warm-cache path.
    import time

    stable_ns = time.time_ns() - 3_000_000_000
    os.utime(lessons_dir / "l.md", ns=(stable_ns, stable_ns))
    os.utime(mem_dir / "rule.md", ns=(stable_ns, stable_ns))

    env = {
        **{
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GPTME_LESSONS_")
        },
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "GPTME_MEMORY_DIRS": str(mem_dir),
        "GPTME_LESSONS_INCLUDE_MEMORIES": "true",
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "TMPDIR": str(tmp_path / "tmp"),
        "GPTME_MEMORY_CACHE": "1",
        "GPTME_LESSON_CACHE": "1",
    }
    (tmp_path / "tmp").mkdir()

    # Warm caches first
    warm_code = (
        "import sys; sys.argv=['gptme-util','memory','match','--lessons','alpha beta']; "
        "from gptme.cli.util_entry import main; main()"
    )
    warm = subprocess.run(
        [sys.executable, "-c", warm_code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Rule body." in warm.stdout and "Lesson body." in warm.stdout

    # Now verify warm memory match imports neither click, yaml, gptme.config, nor gptme.cli.util
    check_match = (
        "import sys; sys.argv=['gptme-util','memory','match','--lessons','--format','json','alpha']; "
        "from gptme.cli.util_entry import main; main(); "
        "bad = [m for m in ('click', 'yaml', 'gptme.config', 'gptme.cli.util') if m in sys.modules]; "
        "assert not bad, f'unexpected imports: {bad}'"
    )
    out = subprocess.run(
        [sys.executable, "-c", check_match],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(out.stdout)
    assert [h["name"] for h in payload["hits"]] == ["rule"]

    # Verify warm hooks run also skips click, yaml, gptme.config, and gptme.cli.util
    hook_payload = json.dumps(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "fast-util-test",
            "tool_name": "Bash",
            "tool_input": {"command": "echo alpha"},
        }
    )
    check_hook = (
        "import sys; sys.argv=['gptme-util','hooks','run']; "
        "from gptme.cli.util_entry import main; main(); "
        "bad = [m for m in ('click', 'yaml', 'gptme.config', 'gptme.cli.util') if m in sys.modules]; "
        "assert not bad, f'unexpected imports: {bad}'"
    )
    out_hook = subprocess.run(
        [sys.executable, "-c", check_hook],
        cwd=tmp_path,
        input=hook_payload,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    hook_resp = json.loads(out_hook.stdout)
    assert "Rule body." in hook_resp["hookSpecificOutput"]["additionalContext"]


def test_memory_cache_skips_racily_clean_files(tmp_path, monkeypatch):
    """A memory written within the racy window is parsed but never cached."""
    from gptme.memory import store as store_mod
    from gptme.memory.match import match_memories
    from gptme.memory.roots import MemoryRoot

    _fresh_memory_cache(store_mod, monkeypatch, tmp_path)
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    entry_file = mem_dir / "rule.md"
    entry_file.write_text(
        "---\nname: rule\ndescription: A rule\nmetadata:\n  type: feedback\n"
        "keywords:\n  - alpha\n---\nBody.\n"
    )
    store = store_mod.MemoryStore([MemoryRoot("project", mem_dir)])

    assert len(match_memories(store, "alpha")) == 1
    assert str(entry_file) not in store_mod._MEMORY_META_CACHE

    _backdate(mem_dir)
    assert len(match_memories(store, "alpha")) == 1
    assert str(entry_file) in store_mod._MEMORY_META_CACHE


def test_metadata_only_miss_keeps_full_disk_cache(tmp_path, monkeypatch):
    """A metadata-only cache miss must not rewrite lessons-cache.json from a partial view."""
    import json

    from gptme.lessons import index as index_mod

    _fresh_cache(index_mod, monkeypatch, tmp_path)
    lessons_dir = tmp_path / "lessons"
    lessons_dir.mkdir()
    for name in ("a", "b"):
        (lessons_dir / f"{name}.md").write_text(
            f"---\nmatch:\n  keywords: [{name}]\n---\n# {name.upper()}\nbody\n"
        )
    _backdate(lessons_dir)

    def fresh_process_state():
        monkeypatch.setattr(index_mod, "_FILE_SIGNATURES", {})
        monkeypatch.setattr(index_mod, "_LESSON_CACHE", {})
        monkeypatch.setattr(index_mod, "_disk_cache_loaded", False)
        monkeypatch.setattr(index_mod, "_disk_cache_dirty", False)
        monkeypatch.setattr(index_mod, "_META_RAW_CACHE", {})
        monkeypatch.setattr(index_mod, "_meta_cache_loaded", False)
        monkeypatch.setattr(index_mod, "_meta_cache_dirty", False)

    fresh_process_state()
    index_mod.LessonIndex(lesson_dirs=[lessons_dir])
    full_cache = tmp_path / "cache" / "gptme" / "lessons-cache.json"
    assert len(json.loads(full_cache.read_text())["entries"]) == 2

    # Warm the compact metadata cache so a and b become metadata-only hits.
    fresh_process_state()
    index_mod.LessonIndex(lesson_dirs=[lessons_dir], metadata_only=True)
    if index_mod._disk_cache_dirty:
        index_mod._save_disk_cache()

    # A new lesson is the only metadata-only miss in a fresh process.
    import os

    new_lesson = lessons_dir / "c.md"
    new_lesson.write_text("---\nmatch:\n  keywords: [c]\n---\n# C\nbody\n")
    st = new_lesson.stat()
    os.utime(new_lesson, ns=(st.st_atime_ns, st.st_mtime_ns - 10_000_000_000))
    fresh_process_state()
    index_mod.LessonIndex(lesson_dirs=[lessons_dir], metadata_only=True)
    if index_mod._disk_cache_dirty:
        index_mod._save_disk_cache()
    names = {Path(k).name for k in json.loads(full_cache.read_text())["entries"]}
    assert {"a.md", "b.md"} <= names


def test_memory_disk_cache_does_not_cache_oserror(tmp_path, monkeypatch):
    """An unreadable entry is retried once readable: chmod does not change the cache key."""
    from gptme.memory import store as store_mod
    from gptme.memory.match import match_memories
    from gptme.memory.roots import MemoryRoot

    _fresh_memory_cache(store_mod, monkeypatch, tmp_path)
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    (mem_dir / "rule.md").write_text(
        "---\nname: rule\ndescription: A rule\nkeywords: [alpha]\n---\nBody.\n"
    )
    _backdate(mem_dir)
    store = store_mod.MemoryStore([MemoryRoot("project", mem_dir)])
    real_parse = store_mod.parse_entry

    def denied(p, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(p))

    monkeypatch.setattr(store_mod, "parse_entry", denied)
    assert match_memories(store, "alpha") == []

    monkeypatch.setattr(store_mod, "parse_entry", real_parse)
    hits = match_memories(store, "alpha")
    assert [h.entry.name for h in hits] == ["rule"]


def test_memory_recall_export_is_the_function_after_submodule_import():
    """Importing ``gptme.memory.recall`` first must not shadow the ``recall`` export."""
    code = (
        "from gptme.memory.recall import RecallHit; "
        "import gptme.memory; "
        "from gptme.memory import recall; "
        "assert callable(recall) and callable(gptme.memory.recall)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_hooks_run_identifies_memories_by_origin_not_category(tmp_path):
    """An archived skill under ``skills/memory/`` is status-checked like any other."""
    from types import SimpleNamespace

    from gptme.cli._hooks_run import _active_non_memory

    def lesson(path: Path, status: str = "active"):
        return SimpleNamespace(
            path=path,
            category="memory",
            is_stub=True,
            metadata=SimpleNamespace(status=status),
        )

    skill = lesson(tmp_path / "skills" / "memory" / "SKILL.md")
    memory = lesson(tmp_path / "mem" / "rule.md")

    class Index:
        def materialize_lesson(self, stub):
            return lesson(stub.path, status="archived")

    matches = [SimpleNamespace(lesson=skill), SimpleNamespace(lesson=memory)]
    kept = _active_non_memory(Index(), matches, {memory.path})  # type: ignore[arg-type]
    assert [m.lesson.path for m in kept] == [memory.path]


def test_workspace_fast_path_defers_to_git_for_foreign_git_dir(tmp_path, monkeypatch):
    """The .git walk only short-cuts for the user's own repo (safe.directory)."""
    import os

    from gptme import dirs

    (tmp_path / ".git").mkdir()
    monkeypatch.delenv("GIT_CEILING_DIRECTORIES", raising=False)
    assert dirs._is_own_plain_git_dir(tmp_path, tmp_path)

    monkeypatch.setattr(os, "getuid", lambda: os.stat(tmp_path / ".git").st_uid + 1)
    assert not dirs._is_own_plain_git_dir(tmp_path, tmp_path)
    monkeypatch.undo()

    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    assert not dirs._is_own_plain_git_dir(tmp_path, tmp_path)


@pytest.mark.parametrize("cache", ["0", "1"])
def test_memory_name_shadowing_does_not_depend_on_cache(tmp_path, monkeypatch, cache):
    """A keyword-less entry shadows a later same-name entry, cache on or off."""
    from gptme.memory import store as store_mod
    from gptme.memory.match import match_memories
    from gptme.memory.roots import MemoryRoot

    _fresh_memory_cache(store_mod, monkeypatch, tmp_path)
    monkeypatch.setenv("GPTME_MEMORY_CACHE", cache)
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    (mem_dir / "a.md").write_text("---\nname: rule\ndescription: d\n---\nA.\n")
    (mem_dir / "b.md").write_text(
        "---\nname: rule\ndescription: d\nkeywords: [alpha]\n---\nB.\n"
    )
    _backdate(mem_dir)
    store = store_mod.MemoryStore([MemoryRoot("project", mem_dir)])
    assert match_memories(store, "alpha") == []


def test_default_lesson_dirs_light_respects_user_plugins_and_enabled_filter(
    tmp_path, monkeypatch
):
    """_default_lesson_dirs_light merges user+project [plugins] and filters by enabled."""
    from gptme.memory.match import _default_lesson_dirs_light

    # Create two plugins: user_plug (in user config) and proj_plug (in project config)
    user_plugins_root = tmp_path / "user_plugins"
    user_plug = user_plugins_root / "user_plug"
    (user_plug / "lessons").mkdir(parents=True)
    (user_plug / "__init__.py").write_text(
        'from gptme.plugins import Plugin\nplugin = Plugin(name="user_plug")\n'
    )

    proj_plugins_root = tmp_path / "proj_plugins"
    enabled_plug = proj_plugins_root / "enabled_plug"
    (enabled_plug / "lessons").mkdir(parents=True)
    (enabled_plug / "__init__.py").write_text(
        'from gptme.plugins import Plugin\nplugin = Plugin(name="enabled_plug")\n'
    )
    disabled_plug = proj_plugins_root / "disabled_plug"
    (disabled_plug / "lessons").mkdir(parents=True)
    (disabled_plug / "__init__.py").write_text(
        'from gptme.plugins import Plugin\nplugin = Plugin(name="disabled_plug")\n'
    )

    xdg = tmp_path / "xdg_config"
    (xdg / "gptme").mkdir(parents=True)
    (xdg / "gptme" / "config.toml").write_text(
        f'[plugins]\npaths = ["{user_plugins_root}"]\nenabled = ["user_plug"]\n'
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()
    (ws / "gptme.toml").write_text(
        f'[plugins]\npaths = ["{proj_plugins_root}"]\nenabled = ["enabled_plug"]\n'
    )

    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(ws)

    dirs = [d.resolve() for d in _default_lesson_dirs_light()]
    assert (user_plug / "lessons").resolve() in dirs
    assert (enabled_plug / "lessons").resolve() in dirs
    assert (disabled_plug / "lessons").resolve() not in dirs
