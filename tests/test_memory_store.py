"""Tests for gptme.memory: schema round-trip, layered roots, store, index, CLI."""

import errno
import importlib
import multiprocessing
import os
import stat
import struct
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main as util_main
from gptme.memory import (
    MemoryEntry,
    MemoryParseError,
    MemoryRoot,
    MemoryStore,
    RecallBackendUnavailable,
    parse_entry,
    recall,
    render_recall,
    resolve_roots,
    slugify,
)
from gptme.memory.recall import RecallHit
from gptme.memory.roots import default_write_root
from gptme.memory.schema import entry_from_text
from gptme.memory.store import update_index_line

CC_FILE = """---
name: prefer-short-answers
description: "User prefers short, direct answers."
metadata:
  type: feedback
  originSessionId: abc-123
---

Erik said so on 2026-09-07.
"""


def _write(dir_: Path, name: str, text: str) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    p = dir_ / f"{name}.md"
    p.write_text(text, encoding="utf-8")
    return p


def _mp_supersede(root: str, old: str, new: str, started, go, result) -> None:
    """Spawn-safe worker: wait for ``go``, then supersede ``old`` with ``new``."""
    from gptme.memory.roots import MemoryRoot
    from gptme.memory.store import MemoryStore

    started.set()
    go.wait(timeout=15)
    store = MemoryStore([MemoryRoot("project", Path(root))])
    try:
        store.supersede(old, new, scope="project")
        result.put(("ok", new))
    except Exception as exc:
        result.put(("err", new, type(exc).__name__, str(exc)))


def _mp_supersede_now(root: str, old: str, new: str, started, result) -> None:
    """Spawn-safe worker: signal ready, then supersede immediately."""
    from gptme.memory.roots import MemoryRoot
    from gptme.memory.store import MemoryStore

    started.set()
    store = MemoryStore([MemoryRoot("project", Path(root))])
    try:
        store.supersede(old, new, scope="project")
        result.put(("ok", new))
    except Exception as exc:
        result.put(("err", new, type(exc).__name__, str(exc)))


class TestSchema:
    def test_parse_cc_file(self, tmp_path):
        e = parse_entry(_write(tmp_path, "prefer-short-answers", CC_FILE))
        assert e.name == "prefer-short-answers"
        assert e.type == "feedback"
        assert e.description == "User prefers short, direct answers."
        assert e.metadata == {"originSessionId": "abc-123"}
        assert e.body == "Erik said so on 2026-09-07."
        assert e.is_living

    def test_render_round_trip(self):
        e = entry_from_text(CC_FILE)
        again = entry_from_text(e.to_markdown())
        assert again.to_dict() == e.to_dict()
        assert again.body == e.body
        # CC fields keep their exact shape
        assert (
            "metadata:\n  type: feedback\n  originSessionId: abc-123" in e.to_markdown()
        )

    def test_optional_fields_round_trip(self):
        e = MemoryEntry(
            name="x",
            description="d",
            type="project",
            title="X the thing",
            status="superseded",
            superseded_by="y",
            supersedes=["w"],
            provenance={"session": "b831", "source": "knowledge/design/a.md"},
            confidence=0.9,
            keywords=["pacing floor", "fable window"],
            recheck="2026-09-28",
            body="body",
        )
        again = entry_from_text(e.to_markdown())
        assert again.to_dict() == e.to_dict()
        assert again.index_line() == "- [X the thing](x.md) — d"

    def test_top_level_type_and_lenient_yaml(self, tmp_path):
        # Unquoted colon makes PyYAML fail; the lenient parser still yields an entry.
        text = "---\nname: odd\ndescription: note: this has a colon\ntype: reference\n---\nbody\n"
        e = parse_entry(_write(tmp_path, "odd", text))
        assert e.type == "reference"
        assert "colon" in e.description

    def test_no_frontmatter_raises(self, tmp_path):
        with pytest.raises(MemoryParseError):
            parse_entry(_write(tmp_path, "plain", "# Just a heading\n"))

    def test_name_falls_back_to_stem(self, tmp_path):
        e = parse_entry(_write(tmp_path, "from-stem", "---\ndescription: d\n---\n"))
        assert e.name == "from-stem"

    def test_slugify(self):
        assert slugify("My Cool Fact!") == "my-cool-fact"
        assert slugify("") == "memory"

    @pytest.mark.parametrize(
        "name", ["on", "off", "yes", "no", "null", "true", "false", "2026"]
    )
    def test_yaml_scalar_name_round_trips(self, name):
        """Names that YAML parses as non-string scalars must survive a to_markdown round-trip."""
        e = MemoryEntry(name=name, description="desc")
        md = e.to_markdown()
        # The name must be quoted in the serialised output so YAML re-reads it as a string.
        assert f'name: "{name}"' in md
        again = entry_from_text(md)
        assert again.name == name

    def test_yaml_scalar_name_save_rejects_used_to_fail(self, tmp_path, monkeypatch):
        """MemoryStore.save must not reject YAML-scalar names (regression for issue #4511)."""
        from gptme.memory import MemoryStore
        from gptme.memory.roots import MemoryRoot

        store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
        # These all used to raise "invalid name: expected non-empty string"
        for name in ("on", "yes", "null", "2026"):
            path = store.save(name, f"description for {name}")
            assert path.exists(), f"save({name!r}) did not create a file"
            assert entry_from_text(path.read_text()).name == name


class TestRoots:
    def test_explicit_env_overrides_everything(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        roots = resolve_roots(tmp_path, env={"GPTME_MEMORY_DIRS": f"{a}:{b}"})
        assert [r.scope for r in roots] == ["explicit", "explicit"]
        assert [r.path for r in roots] == [a, b]

    def test_layer_order(self, tmp_path, monkeypatch):
        ws = tmp_path / "ws"
        (ws / "memory").mkdir(parents=True)
        agent = tmp_path / "brain"
        (agent / "memory").mkdir(parents=True)
        cfg = tmp_path / "cfg"
        monkeypatch.setattr(
            "gptme.memory.roots.get_cc_memory_dir", lambda _ws: tmp_path / "cc"
        )
        roots = resolve_roots(
            ws, env={"GPTME_AGENT_WORKSPACE": str(agent)}, config_dir=cfg
        )
        assert [r.scope for r in roots] == ["project", "cc", "agent", "user"]
        assert roots[0].path == ws / "memory"
        assert roots[3].path == cfg / "memory"
        assert default_write_root(roots).scope == "project"

    def test_same_dir_collapses_onto_first_scope(self, tmp_path, monkeypatch):
        ws = tmp_path / "ws"
        (ws / "memory").mkdir(parents=True)
        monkeypatch.setattr(
            "gptme.memory.roots.get_cc_memory_dir", lambda _ws: ws / "memory"
        )
        roots = resolve_roots(ws, env={}, config_dir=tmp_path / "cfg")
        assert [r.scope for r in roots] == ["project", "user"]

    def test_relative_explicit_roots_deduplicate_in_workspace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "workspace"
        server = tmp_path / "server"
        workspace.mkdir()
        server.mkdir()
        monkeypatch.chdir(server)
        target = workspace / "memories"
        roots = resolve_roots(
            workspace,
            env={"GPTME_MEMORY_DIRS": os.pathsep.join(("./memories", str(target)))},
        )
        assert roots == [MemoryRoot("explicit", target)]
        assert not target.exists()
        assert not (server / "memories").exists()

    def test_relative_agent_alias_collapses_onto_project(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "workspace"
        (workspace / "memory").mkdir(parents=True)
        monkeypatch.chdir(tmp_path)
        roots = resolve_roots(
            workspace, env={"GPTME_AGENT_WORKSPACE": "."}, config_dir=tmp_path / "cfg"
        )
        assert "agent" not in [root.scope for root in roots]
        assert roots[0] == MemoryRoot("project", workspace / "memory")

    def test_cc_is_default_write_root_without_project_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "gptme.memory.roots.get_cc_memory_dir", lambda _ws: tmp_path / "cc"
        )
        roots = resolve_roots(tmp_path / "ws", env={}, config_dir=tmp_path / "cfg")
        assert default_write_root(roots).scope == "cc"


class TestLegacySavePublication:
    @pytest.mark.skipif(
        sys.platform != "linux", reason="requires Linux POSIX ACL xattrs"
    )
    @pytest.mark.parametrize("writer", ["save", "update_index_line"])
    def test_preserves_index_access_acl(self, tmp_path, writer):
        root = tmp_path / "legacy"
        root.mkdir()
        index = root / "MEMORY.md"
        index.write_text("# Curated\n\nKeep me.\n")
        # Linux POSIX ACL: owning group has no access, while a named user can
        # read. stat's group bits represent the ACL mask, not group access.
        acl = struct.pack("<I", 2) + b"".join(
            struct.pack("<HHI", tag, perm, uid)
            for tag, perm, uid in [
                (1, 6, 0xFFFFFFFF),
                (2, 4, os.getuid() + 1),
                (4, 0, 0xFFFFFFFF),
                (16, 4, 0xFFFFFFFF),
                (32, 0, 0xFFFFFFFF),
            ]
        )
        try:
            os.setxattr(index, "system.posix_acl_access", acl)
        except OSError as exc:
            pytest.skip(f"POSIX access ACL unavailable: {exc}")
        expected = os.getxattr(index, "system.posix_acl_access")
        if writer == "save":
            MemoryStore([MemoryRoot("explicit", root)]).save("fact", "Changed")
        else:
            update_index_line(root, MemoryEntry(name="fact", description="Changed"))
        assert os.getxattr(index, "system.posix_acl_access") == expected
        assert "fact.md" in index.read_text()

    @pytest.mark.skipif(
        sys.platform != "linux", reason="requires Linux POSIX ACL xattrs"
    )
    @pytest.mark.parametrize("failure", ["read", "copy", "remove"])
    def test_acl_error_leaves_legacy_save_unpublished(
        self, tmp_path, monkeypatch, failure
    ):
        root = tmp_path / "legacy"
        store = MemoryStore([MemoryRoot("explicit", root)])
        entry = store.save("fact", "Original", "Original body")
        index = root / "MEMORY.md"
        before = {path: path.read_bytes() for path in (entry, index)}
        real_get = os.getxattr
        real_set = os.setxattr
        real_remove = os.removexattr

        def get_acl(path, name):
            if Path(path) == index:
                if failure == "read":
                    raise PermissionError("ACL read denied")
                if failure == "remove":
                    raise OSError(errno.ENODATA, "no destination ACL")
                return b"existing ACL"
            return real_get(path, name)

        def set_acl(path, name, value):
            if Path(path).name.startswith(".MEMORY.md."):
                raise PermissionError("ACL copy denied")
            return real_set(path, name, value)

        def remove_acl(path, name):
            if Path(path).name.startswith(".MEMORY.md."):
                raise PermissionError("ACL remove denied")
            return real_remove(path, name)

        monkeypatch.setattr(os, "getxattr", get_acl)
        monkeypatch.setattr(os, "setxattr", set_acl)
        monkeypatch.setattr(os, "removexattr", remove_acl)
        with pytest.raises(PermissionError, match=f"ACL {failure} denied"):
            store.save("fact", "Changed", "Changed body")
        assert {path: path.read_bytes() for path in (entry, index)} == before
        assert not list(root.glob(".*.tmp"))

    @pytest.mark.skipif(
        sys.platform != "linux", reason="requires Linux POSIX ACL xattrs"
    )
    @pytest.mark.parametrize("writer", ["save", "update_index_line"])
    def test_does_not_publish_inherited_acl(self, tmp_path, writer):
        root = tmp_path / "legacy"
        root.mkdir()
        index = root / "MEMORY.md"
        index.write_text("# Curated\n\nKeep me.\n")
        index.chmod(0o640)
        # Install a default ACL only after creating the private index. Staged
        # replacements inherit it; chmod(0640) must not activate its named user.
        acl = struct.pack("<I", 2) + b"".join(
            struct.pack("<HHI", tag, perm, uid)
            for tag, perm, uid in [
                (1, 7, 0xFFFFFFFF),
                (2, 4, os.getuid() + 1),
                (4, 0, 0xFFFFFFFF),
                (16, 4, 0xFFFFFFFF),
                (32, 0, 0xFFFFFFFF),
            ]
        )
        try:
            os.setxattr(root, "system.posix_acl_default", acl)
        except OSError as exc:
            pytest.skip(f"POSIX default ACL unavailable: {exc}")
        if writer == "save":
            MemoryStore([MemoryRoot("explicit", root)]).save("fact", "Changed")
        else:
            update_index_line(root, MemoryEntry(name="fact", description="Changed"))
        assert "system.posix_acl_access" not in os.listxattr(index)
        assert stat.S_IMODE(index.stat().st_mode) == 0o640
        assert "fact.md" in index.read_text()

    @pytest.mark.skipif(os.name != "posix", reason="requires POSIX ownership")
    @pytest.mark.parametrize("writer", ["save", "update_index_line"])
    def test_preserves_index_ownership(self, tmp_path, writer):
        other_groups = [gid for gid in os.getgroups() if gid != os.getegid()]
        if not other_groups:
            pytest.skip("requires membership in a second group")
        root = tmp_path / "legacy"
        root.mkdir()
        index = root / "MEMORY.md"
        index.write_text("# Curated\n\nKeep me.\n")
        os.chown(index, -1, other_groups[0])
        index.chmod(0o640)
        before = index.stat()
        if writer == "save":
            MemoryStore([MemoryRoot("explicit", root)]).save("fact", "Changed")
        else:
            update_index_line(root, MemoryEntry(name="fact", description="Changed"))
        after = index.stat()
        assert (after.st_uid, after.st_gid) == (before.st_uid, before.st_gid)
        assert stat.S_IMODE(after.st_mode) == stat.S_IMODE(before.st_mode)
        assert "fact.md" in index.read_text()

    @pytest.mark.skipif(os.name != "posix", reason="requires POSIX ownership")
    def test_ownership_error_leaves_legacy_save_unpublished(
        self, tmp_path, monkeypatch
    ):
        other_groups = [gid for gid in os.getgroups() if gid != os.getegid()]
        if not other_groups:
            pytest.skip("requires membership in a second group")
        root = tmp_path / "legacy"
        store = MemoryStore([MemoryRoot("explicit", root)])
        entry = store.save("fact", "Original", "Original body")
        index = root / "MEMORY.md"
        os.chown(index, -1, other_groups[0])
        before = {path: path.read_bytes() for path in (entry, index)}

        def denied_chown(path, uid, gid):
            raise PermissionError("ownership copy denied")

        monkeypatch.setattr(os, "chown", denied_chown)
        with pytest.raises(PermissionError, match="ownership copy denied"):
            store.save("fact", "Changed", "Changed body")
        assert {path: path.read_bytes() for path in (entry, index)} == before
        assert index.stat().st_gid == other_groups[0]
        assert not list(root.glob(".*.tmp"))

    @pytest.mark.parametrize("first_writer", ["save", "update_index_line"])
    @pytest.mark.parametrize("second_writer", ["save", "update_index_line"])
    def test_shared_index_serializes_roots(
        self, tmp_path, monkeypatch, first_writer, second_writer
    ):
        from gptme.memory import store as store_module

        target = tmp_path / "index.md"
        target.write_text("# Curated\n\nKeep me.\n")
        roots = [tmp_path / "a", tmp_path / "b"]
        for root in roots:
            root.mkdir()
            try:
                (root / "MEMORY.md").symlink_to("../index.md")
            except OSError as exc:
                pytest.skip(f"symlinks unavailable: {exc}")
        first_read = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        second_read = threading.Event()
        real_render = store_module._legacy_index_text

        def render(path, entry):
            text = real_render(path, entry)
            if entry.name == "first":
                first_read.set()
                assert release_first.wait(timeout=5)
            else:
                second_read.set()
            return text

        def write(root, writer, name):
            if name == "second":
                second_started.set()
            if writer == "save":
                MemoryStore([MemoryRoot("explicit", root)]).save(name, name)
            else:
                update_index_line(root, MemoryEntry(name=name, description=name))

        monkeypatch.setattr(store_module, "_legacy_index_text", render)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(write, roots[0], first_writer, "first")
            try:
                assert first_read.wait(timeout=5)
                second = pool.submit(write, roots[1], second_writer, "second")
                assert second_started.wait(timeout=5)
                read_while_locked = second_read.wait(timeout=0.2)
                if read_while_locked:
                    # Complete the competing publication before releasing the
                    # first snapshot, avoiding a same-process temp-file race.
                    second.result(timeout=5)
            finally:
                release_first.set()
            first.result(timeout=5)
            second.result(timeout=5)
        assert not read_while_locked
        assert target.read_text() == (
            "# Curated\n\nKeep me.\n"
            "- [first](first.md) — first\n"
            "- [second](second.md) — second\n"
        )
        assert all((root / "MEMORY.md").is_symlink() for root in roots)
        assert not list(tmp_path.rglob(".*.tmp"))

    @pytest.mark.parametrize("writer", ["save", "update_index_line"])
    @pytest.mark.parametrize("target_exists", [False, True])
    def test_symlinked_index_updates_target(self, tmp_path, writer, target_exists):
        root = tmp_path / "legacy"
        root.mkdir()
        shared = tmp_path / "shared"
        shared.mkdir()
        target = shared / "index.md"
        curated = "# Curated\n\nKeep me.\n"
        if target_exists:
            target.write_text(curated)
            target.chmod(0o640)
        index = root / "MEMORY.md"
        try:
            index.symlink_to("../shared/index.md")
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
        original_mode = stat.S_IMODE(target.stat().st_mode) if target_exists else None
        store = MemoryStore([MemoryRoot("explicit", root)])
        if writer == "save":
            store.save("fact", "Changed", "New body")
        else:
            update_index_line(root, MemoryEntry(name="fact", description="Changed"))
        assert index.is_symlink()
        assert os.readlink(index) == "../shared/index.md"
        expected = curated if target_exists else "# Persistent Memory\n\n"
        assert target.read_text() == expected + "- [fact](fact.md) — Changed\n"
        if target_exists:
            assert stat.S_IMODE(target.stat().st_mode) == original_mode
        assert not list(tmp_path.rglob(".*.tmp"))

    @pytest.mark.parametrize("existing", [False, True])
    @pytest.mark.parametrize("index_exists", [False, True])
    @pytest.mark.parametrize("failure", ["stage", "publish"])
    @pytest.mark.parametrize("symlink", [False, True])
    def test_failed_save_preserves_entry_and_index(
        self, tmp_path, monkeypatch, existing, index_exists, failure, symlink
    ):
        from gptme.memory import store as store_module

        root = tmp_path / "legacy"
        root.mkdir()
        store = MemoryStore([MemoryRoot("explicit", root)])
        entry = root / "fact.md"
        index = root / "MEMORY.md"
        if existing:
            store.save(
                "fact",
                "Original",
                "Old body",
                type="reference",
                metadata={"owner": "original"},
                keywords=["old"],
            )
            entry.chmod(0o640)
        if index_exists:
            index.write_text(
                "# Hand curated\n\nKeep this prose.\n- [Fact](fact.md) — Original\n"
            )
            index.chmod(0o444)
        else:
            index.unlink(missing_ok=True)
        link = root / "MEMORY.md"
        if symlink:
            shared = tmp_path / "shared"
            shared.mkdir()
            index = shared / "MEMORY.md"
            if link.exists():
                link.replace(index)
            try:
                link.symlink_to("../shared/MEMORY.md")
            except OSError as exc:
                pytest.skip(f"symlinks unavailable: {exc}")
        before = {
            p: (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
            for p in (entry, index)
            if p.exists()
        }
        real_replace = store_module.os.replace
        real_open = store_module.os.open
        published = []

        def fail_index_publish(src, dst, *args, **kwargs):
            if Path(dst) == index:
                assert entry.read_text().endswith("New body\n")
                raise OSError("index publication failed")
            published.append(Path(dst).name)
            return real_replace(src, dst, *args, **kwargs)

        def fail_index_stage(path, *args, **kwargs):
            if Path(path).name.startswith(".MEMORY.md."):
                raise OSError("index staging failed")
            return real_open(path, *args, **kwargs)

        if failure == "publish":
            monkeypatch.setattr(store_module.os, "replace", fail_index_publish)
        else:
            monkeypatch.setattr(store_module.os, "open", fail_index_stage)
        with pytest.raises(OSError, match="index .* failed"):
            store.save("fact", "Changed", "New body", metadata={"owner": "changed"})
        assert {
            p: (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
            for p in (entry, index)
            if p.exists()
        } == before
        if symlink:
            assert link.is_symlink()
            assert os.readlink(link) == "../shared/MEMORY.md"
        assert not list(tmp_path.rglob(".*.tmp"))
        if failure == "publish":
            assert "fact.md" in published
        if existing:
            saved = parse_entry(entry)
            assert saved.metadata == {"owner": "original"}
            assert saved.keywords == ["old"]

    @pytest.mark.parametrize("existing", [False, True])
    def test_directory_at_index_does_not_publish_entry(self, tmp_path, existing):
        root = tmp_path / "legacy"
        root.mkdir()
        store = MemoryStore([MemoryRoot("explicit", root)])
        entry = root / "fact.md"
        index = root / "MEMORY.md"
        if existing:
            store.save("fact", "Original", "Old body")
            index.unlink()
        index.mkdir()
        before = entry.read_bytes() if existing else None
        with pytest.raises(OSError, match="[Dd]irectory|[Pp]ermission|[Aa]ccess"):
            store.save("fact", "Changed", "New body")
        assert (entry.read_bytes() if entry.exists() else None) == before
        assert index.is_dir()
        assert not list(root.glob(".*.tmp"))

    def test_success_preserves_curated_index_and_metadata(self, tmp_path):
        root = tmp_path / "legacy"
        store = MemoryStore([MemoryRoot("explicit", root)])
        entry = store.save("fact", "Original", "Old body", metadata={"custom": 1})
        entry.chmod(0o640)
        index = root / "MEMORY.md"
        index.write_text("# Curated\n\nKeep me.\n- [Fact](fact.md) — Original\nTail.\n")
        index.chmod(0o444)
        store.save("fact", "Changed", "New body")
        assert (
            index.read_text()
            == "# Curated\n\nKeep me.\n- [fact](fact.md) — Changed\nTail.\n"
        )
        assert stat.S_IMODE(entry.stat().st_mode) == 0o640
        assert stat.S_IMODE(index.stat().st_mode) == 0o444
        assert parse_entry(entry).metadata == {"custom": 1}
        assert parse_entry(entry).body == "New body"

    def test_save_rejects_distinct_name_with_colliding_slug(self, tmp_path):
        store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
        p = store.save("C++ tips", "cpp", "cpp body")

        with pytest.raises(ValueError, match="already exists"):
            store.save("C# tips", "csharp", "csharp body")

        preserved = parse_entry(p)
        assert preserved.description == "cpp"
        assert preserved.body == "cpp body"

        # Updating the same entry with the original name still succeeds.
        store.save("C++ tips", "cpp v2", "cpp body v2")
        updated = parse_entry(p)
        assert updated.description == "cpp v2"
        assert updated.body == "cpp body v2"

    def test_save_rejects_non_ascii_slug_collision(self, tmp_path):
        store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
        p = store.save("日本 notes", "jp", "jp body")

        with pytest.raises(ValueError, match="already exists"):
            store.save("中文 notes", "zh", "zh body")

        assert parse_entry(p).body == "jp body"


class TestStore:
    def _store(self, tmp_path) -> MemoryStore:
        return MemoryStore(
            [
                MemoryRoot("project", tmp_path / "project"),
                MemoryRoot("user", tmp_path / "user"),
            ]
        )

    def test_supersede_links_both_entries_and_regenerates_index(self, tmp_path):
        store = self._store(tmp_path)
        store.save("old-belief", "Old belief", "Old body", scope="project")
        store.save("new-belief", "New belief", "New body", scope="project")

        old, new = store.supersede("old-belief", "new-belief", scope="project")

        assert old.status == "superseded"
        assert old.superseded_by == "new-belief"
        assert new.supersedes == ["old-belief"]
        assert not old.is_living
        reparsed_old = parse_entry(tmp_path / "project" / "old-belief.md")
        reparsed_new = parse_entry(tmp_path / "project" / "new-belief.md")
        assert reparsed_old.superseded_by == "new-belief"
        assert reparsed_new.supersedes == ["old-belief"]
        index = (tmp_path / "project" / "MEMORY.md").read_text()
        assert "new-belief.md" in index
        assert "old-belief.md" not in index

    def test_supersede_requires_strict_frontmatter_before_rewriting(self, tmp_path):
        root = tmp_path / "project"
        _write(
            root,
            "old",
            "---\nname: old\ndescription: unquoted: colon\n---\nold body\n",
        )
        _write(root, "new", "---\nname: new\ndescription: fine\n---\nnew body\n")
        store = self._store(tmp_path)

        with pytest.raises(ValueError, match="invalid YAML"):
            store.supersede("old", "new", scope="project")

        assert "status: superseded" not in (root / "old.md").read_text()

    def test_supersede_rolls_back_entries_when_index_write_fails(
        self, tmp_path, monkeypatch
    ):
        store = self._store(tmp_path)
        store.save("old", "old", scope="project")
        store.save("new", "new", scope="project")
        root = tmp_path / "project"
        before = {path.name: path.read_text() for path in root.glob("*.md")}

        def fail_commit(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr("gptme.memory.store._commit_replacements", fail_commit)
        with pytest.raises(OSError, match="disk full"):
            store.supersede("old", "new", scope="project")

        assert {path.name: path.read_text() for path in root.glob("*.md")} == before

    def test_supersede_restores_after_partial_replace(self, tmp_path, monkeypatch):
        store = self._store(tmp_path)
        store.save("old", "old", scope="project")
        store.save("new", "new", scope="project")
        root = tmp_path / "project"
        before = {path.name: path.read_text() for path in root.glob("*.md")}
        real_replace = __import__("os").replace
        calls = {"n": 0}

        def fail_second(src, dst, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("rename failed")
            return real_replace(src, dst, *args, **kwargs)

        monkeypatch.setattr("gptme.memory.store.os.replace", fail_second)
        with pytest.raises(OSError, match="rename failed"):
            store.supersede("old", "new", scope="project")

        assert {path.name: path.read_text() for path in root.glob("*.md")} == before

    def test_supersede_preserves_existing_file_mode(self, tmp_path):
        store = self._store(tmp_path)
        store.save("old", "old", scope="project")
        store.save("new", "new", scope="project")
        root = tmp_path / "project"
        for name in ("old.md", "new.md", "MEMORY.md"):
            (root / name).chmod(0o600)

        previous = os.umask(0o022)
        try:
            store.supersede("old", "new", scope="project")
        finally:
            os.umask(previous)

        for name in ("old.md", "new.md", "MEMORY.md"):
            assert stat.S_IMODE((root / name).stat().st_mode) == 0o600

    def test_write_index_preserves_existing_file_mode(self, tmp_path):
        store = self._store(tmp_path)
        store.save("fact", "fact", scope="project")
        index = tmp_path / "project" / "MEMORY.md"
        index.chmod(0o600)

        previous = os.umask(0o022)
        try:
            store.write_index(scope="project")
        finally:
            os.umask(previous)

        assert stat.S_IMODE(index.stat().st_mode) == 0o600

    @pytest.mark.parametrize("mutation", ["save", "supersede"])
    def test_write_index_reads_after_acquiring_root_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        from gptme.memory import store as store_module

        store = self._store(tmp_path)
        store.save("old", "Old belief", scope="project")
        store.save("new", "New belief", scope="project")
        main_thread = threading.current_thread()
        index_waiting = threading.Event()
        mutation_done = threading.Event()
        locked_root = store_module._locked_root

        @contextmanager
        def pause_before_index_lock(
            root: Path, *, lock_name: str = store_module.LOCK_FILENAME
        ) -> Iterator[None]:
            if threading.current_thread() is not main_thread:
                index_waiting.set()
                assert mutation_done.wait(10), "concurrent mutation did not finish"
            with locked_root(root, lock_name=lock_name):
                yield

        monkeypatch.setattr(store_module, "_locked_root", pause_before_index_lock)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(store.write_index, scope="project")
            try:
                assert index_waiting.wait(10), "index writer did not reach the lock"
                # Complete a real mutation in the window before the index writer
                # acquires its root lock. A pre-lock snapshot would now be stale.
                if mutation == "save":
                    store.save("latest", "Latest belief", scope="project")
                else:
                    store.supersede("old", "new", scope="project")
            finally:
                mutation_done.set()
            pending.result(timeout=10)

        assert store.check_index(scope="project")
        index = store.index_path("project").read_text()
        if mutation == "save":
            assert "latest.md" in index
        else:
            assert "old.md" not in index

    def test_supersede_rejects_cross_root_entries(self, tmp_path):
        store = self._store(tmp_path)
        store.save("old", "old", scope="project")
        store.save("new", "new", scope="user")

        with pytest.raises(KeyError, match="new"):
            store.supersede("old", "new", scope="project")

    def test_supersede_rejects_self_and_non_living_replacement(self, tmp_path):
        store = self._store(tmp_path)
        store.save("one", "one", scope="project")
        store.save("two", "two", scope="project")

        with pytest.raises(ValueError, match="itself"):
            store.supersede("one", "one", scope="project")
        store.supersede("one", "two", scope="project")
        # Repeating the exact supersession is idempotent.
        store.supersede("one", "two", scope="project")
        store.save("three", "three", scope="project")
        with pytest.raises(ValueError, match="not living"):
            store.supersede("three", "one", scope="project")
        with pytest.raises(ValueError, match="not living"):
            store.supersede("one", "three", scope="project")

    @pytest.mark.slow
    def test_supersede_waits_for_held_root_lock(self, tmp_path):
        from gptme.memory.store import _locked_root

        store = self._store(tmp_path)
        store.save("old", "old", scope="project")
        store.save("new", "new", scope="project")
        ctx = multiprocessing.get_context("spawn")
        started = ctx.Event()
        result = ctx.Queue()
        proc = ctx.Process(
            target=_mp_supersede_now,
            args=(str(tmp_path / "project"), "old", "new", started, result),
        )
        with _locked_root(tmp_path / "project"):
            proc.start()
            assert started.wait(timeout=10)
            proc.join(timeout=1.0)
            assert proc.is_alive(), "supersede returned while the root lock was held"
            assert result.empty()
        proc.join(timeout=10)
        assert not proc.is_alive()
        assert result.get(timeout=2)[0] == "ok"

    def test_concurrent_supersede_keeps_links_consistent(self, tmp_path):
        store = self._store(tmp_path)
        store.save("old", "old", scope="project")
        store.save("a", "a", scope="project")
        store.save("b", "b", scope="project")
        ctx = multiprocessing.get_context("spawn")
        go = ctx.Event()
        result = ctx.Queue()
        procs = []
        for name in ("a", "b"):
            started = ctx.Event()
            proc = ctx.Process(
                target=_mp_supersede,
                args=(str(tmp_path / "project"), "old", name, started, go, result),
            )
            proc.start()
            assert started.wait(timeout=10)
            procs.append(proc)
        go.set()
        for proc in procs:
            proc.join(timeout=10)
            assert not proc.is_alive()

        outcomes = [result.get(timeout=2) for _ in range(2)]
        oks = [item for item in outcomes if item[0] == "ok"]
        errs = [item for item in outcomes if item[0] == "err"]
        assert len(oks) == 1, outcomes
        assert len(errs) == 1, outcomes
        assert "not living" in errs[0][-1]

        store = self._store(tmp_path)
        assert store.audit(scope="project") == []
        old = store.get("old", scope="project")
        assert old is not None
        winner_name = old.superseded_by
        assert winner_name is not None
        assert winner_name == oks[0][1]
        winner = store.get(winner_name, scope="project")
        assert winner is not None
        assert "old" in winner.supersedes
        loser_name = "b" if old.superseded_by == "a" else "a"
        loser = store.get(loser_name, scope="project")
        assert loser is not None
        assert "old" not in loser.supersedes

    @pytest.mark.parametrize(
        "field",
        [
            "status: bogus",
            "status: false",
            "confidence: nope",
            "confidence: 2",
            "confidence: true",
            "metadata: nope",
            "provenance: nope",
            "supersedes: 42",
            "keywords: [fine, 42]",
            "superseded_by: 42",
            "recheck: 42",
            "title: 42",
            "description: 42",
            "name: false",
            "name: ''",
        ],
    )
    def test_audit_reports_invalid_field_types(self, tmp_path, field):
        root = tmp_path / "project"
        _write(
            root,
            "invalid",
            f"---\nname: invalid\ndescription: invalid\n{field}\n---\nbody\n",
        )

        issues = self._store(tmp_path).audit(scope="project")

        assert len(issues) == 1
        assert issues[0].code == "invalid-yaml"

    def test_audit_reports_duplicate_names(self, tmp_path):
        root = tmp_path / "project"
        _write(root, "a", "---\nname: same\ndescription: first\n---\n")
        _write(root, "z", "---\nname: same\ndescription: second\n---\n")

        issues = self._store(tmp_path).audit(scope="project")

        assert [(issue.code, issue.entry) for issue in issues] == [
            ("duplicate-name", "z.md")
        ]

    def test_audit_reports_invalid_yaml_and_broken_supersession(self, tmp_path):
        root = tmp_path / "project"
        _write(
            root,
            "invalid",
            "---\nname: invalid\ndescription: unquoted: colon\n---\nbody\n",
        )
        _write(
            root,
            "old",
            "---\nname: old\ndescription: old\nstatus: superseded\nsuperseded_by: missing\n---\n",
        )
        store = self._store(tmp_path)

        issues = store.audit(scope="project")

        assert {(issue.code, issue.entry) for issue in issues} >= {
            ("invalid-yaml", "invalid.md"),
            ("dangling-superseded-by", "old"),
        }

    def test_audit_reports_asymmetric_reverse_link(self, tmp_path):
        root = tmp_path / "project"
        _write(
            root,
            "old",
            "---\nname: old\ndescription: old\nstatus: superseded\nsuperseded_by: new\n---\n",
        )
        _write(root, "new", "---\nname: new\ndescription: new\n---\n")

        issues = self._store(tmp_path).audit(scope="project")

        assert {(issue.code, issue.entry) for issue in issues} == {
            ("asymmetric-supersession", "old")
        }

    def test_audit_reports_dangling_and_asymmetric_forward_links(self, tmp_path):
        root = tmp_path / "project"
        _write(
            root,
            "new",
            "---\nname: new\ndescription: new\nsupersedes: [missing, old]\n---\n",
        )
        _write(root, "old", "---\nname: old\ndescription: old\n---\n")

        issues = self._store(tmp_path).audit(scope="project")

        assert {(issue.code, issue.entry) for issue in issues} == {
            ("dangling-supersedes", "new"),
            ("asymmetric-supersession", "new"),
        }

    def test_union_and_nearest_wins(self, tmp_path):
        _write(
            tmp_path / "project",
            "shared",
            "---\nname: shared\ndescription: near\n---\n",
        )
        _write(
            tmp_path / "user", "shared", "---\nname: shared\ndescription: far\n---\n"
        )
        _write(
            tmp_path / "user",
            "only-user",
            "---\nname: only-user\ndescription: u\n---\n",
        )
        entries = self._store(tmp_path).entries()
        assert [e.name for e in entries] == ["only-user", "shared"]
        assert entries[1].description == "near"
        assert entries[1].scope == "project"

    def test_skips_index_and_non_entries(self, tmp_path):
        _write(tmp_path / "project", "MEMORY", "# Persistent Memory\n")
        _write(tmp_path / "project", "MEMORY-archive", "- old\n")
        _write(tmp_path / "project", "notes", "no frontmatter\n")
        _write(tmp_path / "project", "real", "---\nname: real\ndescription: r\n---\n")
        store = self._store(tmp_path)
        assert [e.name for e in store.entries()] == ["real"]
        assert [p.name for p, _ in store.errors] == ["notes.md"]

    def test_save_writes_file_and_index_line(self, tmp_path):
        store = self._store(tmp_path)
        path = store.save("My Fact", "A fact.", "Detail.", type="project")
        assert path == tmp_path / "project" / "my-fact.md"
        text = path.read_text()
        assert 'description: "A fact."' in text and "type: project" in text
        index = (tmp_path / "project" / "MEMORY.md").read_text()
        assert index.startswith("# Persistent Memory\n\n")
        assert "- [my-fact](my-fact.md) — A fact." in index
        # re-save updates the same line, never duplicates it
        store.save("my fact", "Changed.", type="project")
        index = (tmp_path / "project" / "MEMORY.md").read_text()
        assert index.count("my-fact.md") == 1 and "Changed." in index

    @pytest.mark.parametrize("scope", ["project", "user"])
    def test_legacy_resave_superseded_entry_keeps_it_out_of_index(
        self, tmp_path: Path, scope: str
    ) -> None:
        store = self._store(tmp_path)
        for root_scope in ("project", "user"):
            store.save("old", "Old belief", "Old body", scope=root_scope)
            store.save("new", "New belief", "New body", scope=root_scope)
        store.supersede("old", "new", scope=scope)
        root = tmp_path / scope
        index_path = root / "MEMORY.md"
        # Supersede regenerates the index; add hand-curated prose afterwards.
        prose = "\n## Compatibility notes\nKeep this hand-curated guidance.\n"
        index_before = index_path.read_text() + prose
        index_path.write_text(index_before, encoding="utf-8")
        other_root = tmp_path / ("user" if scope == "project" else "project")
        untouched = {
            name: (other_root / name).read_bytes()
            for name in ("old.md", "new.md", "MEMORY.md")
        }
        replacement_before = (root / "new.md").read_bytes()

        path = store.save("old", "Revised retired belief", "Revised body", scope=scope)

        retired = parse_entry(path, strict=True)
        assert path == root / "old.md"
        assert retired.description == "Revised retired belief"
        assert retired.body == "Revised body"
        assert retired.status == "superseded"
        assert retired.superseded_by == "new"
        assert not retired.is_living
        assert parse_entry(root / "new.md", strict=True).supersedes == ["old"]
        assert (root / "new.md").read_bytes() == replacement_before
        assert {
            name: (other_root / name).read_bytes() for name in untouched
        } == untouched
        index = index_path.read_text()
        assert "old.md" not in index
        assert "new.md" in index
        assert index == index_before

    @pytest.mark.parametrize("title", ["Original title", "Use [cache] carefully"])
    def test_legacy_resave_living_entry_updates_body_and_pointer(
        self, tmp_path: Path, title: str
    ) -> None:
        store = self._store(tmp_path)
        path = store.save("living", "Original", "Original body", title=title)
        index_path = path.parent / "MEMORY.md"
        prose = "\n## Compatibility notes\nKeep this hand-curated guidance.\n"
        index_path.write_text(index_path.read_text() + prose, encoding="utf-8")

        store.save("living", "Revised", "Revised body", title="Revised title")

        entry = parse_entry(path, strict=True)
        assert entry.is_living
        assert entry.description == "Revised"
        assert entry.body == "Revised body"
        index = index_path.read_text()
        assert index.count("living.md") == 1
        assert "- [Revised title](living.md) — Revised" in index
        assert "Original" not in index
        assert prose in index

    @pytest.mark.parametrize("status", ["superseded", "historical"])
    @pytest.mark.parametrize("existing_index", [True, False])
    @pytest.mark.parametrize("title", [None, "Use [cache] carefully"])
    def test_update_legacy_index_line_excludes_retired_entry(
        self, tmp_path: Path, existing_index: bool, status: str, title: str | None
    ) -> None:
        store = self._store(tmp_path)
        store.save("old", "Old belief", "Old body")
        store.save("new", "New belief", "New body")
        retired, replacement = store.supersede("old", "new")
        root = tmp_path / "project"
        retired.status = status
        retired.title = title
        (root / "old.md").write_text(retired.to_markdown(), encoding="utf-8")
        retired = parse_entry(root / "old.md", strict=True)
        index_path = root / "MEMORY.md"
        unrelated = (
            "# Hand-curated memory\n\nKeep this compatibility prose.\n\n"
            + replacement.index_line()
            + "\n\nDo not regenerate this footer.\n"
        )
        if existing_index:
            # Simulate a stale pointer left in an otherwise hand-curated index.
            index_path.write_text(
                unrelated + retired.index_line() + "\n", encoding="utf-8"
            )
        else:
            index_path.unlink()

        update_index_line(root, retired)

        index = index_path.read_text() if index_path.exists() else ""
        assert "old.md" not in index
        if existing_index:
            assert index == unrelated
        assert parse_entry(root / "old.md", strict=True).status == status

    @pytest.mark.parametrize("status", ["living", "superseded", "historical"])
    @pytest.mark.parametrize("existing_pointer", [True, False])
    @pytest.mark.parametrize(
        "title",
        [
            "Old",
            "Use [cache] carefully",
            "Read [cache](cache.md)",
            "Use [[cache]] carefully",
            "Use [cache",
            "Read [nested [cache](cache.md)](guide.md)",
            r"Use \[cache",
            r"Use \[cache] carefully",
            r"See \[Old](old.md)",
            r"Use C:\cache",
            r"Use cache\] carefully",
            r"Use \\[cache] carefully",
        ],
    )
    def test_update_legacy_index_matches_only_leading_pointer(
        self,
        tmp_path: Path,
        status: str,
        existing_pointer: bool,
        title: str,
    ) -> None:
        store = self._store(tmp_path)
        path = store.save("old", "See [Guide](guide.md)", title=title)
        entry = parse_entry(path, strict=True)
        entry.status = status
        index_path = path.parent / "MEMORY.md"
        unrelated = (
            "# Hand-curated memory\n\n"
            "- [Current [cache] advice](current.md) — See [Old](old.md)\n"
            "- [See [Old](old.md) — [cache](current.md) — Keep\n"
            "- [See \\[Old](old.md) — [cache](current.md) — Keep\n"
            "- [See \\[Old](old.md)](current.md) — Keep\n"
            "\nKeep this footer with [Old](old.md).\n"
        )
        index_path.write_text(
            unrelated + (entry.index_line() + "\n" if existing_pointer else ""),
            encoding="utf-8",
        )
        entry.title = "Updated title"
        entry.description = "Updated description"

        update_index_line(path.parent, entry)

        expected = unrelated + (entry.index_line() + "\n" if entry.is_living else "")
        assert index_path.read_text() == expected

    @pytest.mark.parametrize("status", ["living", "superseded", "historical"])
    @pytest.mark.parametrize("filename", ["cache(v2).md", "cache((v2)).md"])
    def test_update_legacy_index_raw_title_parenthesized_filename(
        self, tmp_path: Path, status: str, filename: str
    ) -> None:
        store = self._store(tmp_path)
        path = store.save("old", "Original", title="Use [cache")
        entry = parse_entry(path, strict=True)
        entry.path = path.with_name(filename)
        index_path = path.parent / "MEMORY.md"
        unrelated = (
            "# Hand-curated memory\n\n"
            f"- [See [Old]({filename}) — [cache](current.md) — Keep\n"
            f"- [Current](current.md) — See [Old]({filename})\n"
            "\nKeep this footer.\n"
        )
        index_path.write_text(unrelated + entry.index_line() + "\n")
        entry.title = "Updated"
        entry.description = "Updated"
        entry.status = status

        update_index_line(path.parent, entry)

        expected = unrelated + (entry.index_line() + "\n" if entry.is_living else "")
        assert index_path.read_text() == expected

    @pytest.mark.parametrize("status", ["living", "superseded", "historical"])
    @pytest.mark.parametrize("field", ["title", "description"])
    def test_update_legacy_index_unicode_separator_is_not_a_newline(
        self, tmp_path: Path, status: str, field: str
    ) -> None:
        store = self._store(tmp_path)
        path = store.save("old", "Original")
        entry = parse_entry(path)
        setattr(entry, field, "Before\u2028after")
        index_path = path.parent / "MEMORY.md"
        footer = "\nKeep this footer.\n"
        index_path.write_text(entry.index_line() + "\n" + footer)
        entry.title = "Updated"
        entry.description = "Updated"
        entry.status = status

        update_index_line(path.parent, entry)

        expected = (entry.index_line() + "\n" if entry.is_living else "") + footer
        assert index_path.read_text() == expected

    def test_update_legacy_index_many_links_does_not_backtrack(
        self, tmp_path: Path
    ) -> None:
        store = self._store(tmp_path)
        path = store.save("old", "Original")
        index_path = path.parent / "MEMORY.md"
        unrelated = "- [" + "[x](u)" * 40 + "](other.md) — Keep this pointer.\n"
        index_path.write_text(unrelated, encoding="utf-8")

        # Run outside pytest so a backtracking regression can be killed without
        # leaving a thread holding the root/index locks indefinitely.
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from pathlib import Path; "
                    "from gptme.memory import parse_entry; "
                    "from gptme.memory.store import update_index_line; "
                    "p = Path(sys.argv[1]); update_index_line(p.parent, parse_entry(p))"
                ),
                str(path),
            ],
            check=True,
            timeout=5,
        )

        assert (
            index_path.read_text() == unrelated + parse_entry(path).index_line() + "\n"
        )

    def test_save_to_scope_and_unknown_scope(self, tmp_path):
        store = self._store(tmp_path)
        assert store.save("u", "d", scope="user").parent == tmp_path / "user"
        with pytest.raises(KeyError):
            store.save("u", "d", scope="agent")

    @pytest.mark.parametrize("name", ["memory", "MEMORY", "memory archive"])
    def test_save_rejects_reserved_index_names(self, tmp_path, name):
        store = self._store(tmp_path)

        with pytest.raises(ValueError, match="reserved for memory indexes"):
            store.save(name, "description")

        assert not (tmp_path / "project" / "MEMORY.md").exists()

    def test_index_groups_by_type_and_is_byte_stable(self, tmp_path):
        store = self._store(tmp_path)
        store.save("b-proj", "B", type="project")
        store.save("a-proj", "A", type="project")
        store.save("fb", "F", type="feedback")
        store.save("custom", "C", type="decision")
        _write(
            tmp_path / "project",
            "old",
            "---\nname: old\ndescription: gone\nstatus: historical\n---\n",
        )
        assert not store.check_index()
        store.write_index()
        text = (tmp_path / "project" / "MEMORY.md").read_text()
        assert text == (
            "# Persistent Memory\n\n"
            "## Feedback\n- [fb](fb.md) — F\n\n"
            "## Project\n- [a-proj](a-proj.md) — A\n- [b-proj](b-proj.md) — B\n\n"
            "## Decision\n- [custom](custom.md) — C\n"
        )
        assert "gone" not in text
        assert store.check_index()

    def test_index_budget_omits_deterministically(self, tmp_path):
        store = self._store(tmp_path)
        for i in range(20):
            store.save(f"e{i:02d}", "x" * 40, type="project")
        full = store.render_index(store.entries())
        small = store.render_index(store.entries(), budget=400)
        assert len(small.encode()) <= 400
        assert "more entries omitted" in small
        assert small == store.render_index(store.entries(), budget=400)
        assert len(full.encode()) > 400

    def test_index_budget_counts_entries_in_later_groups(self, tmp_path):
        store = self._store(tmp_path)
        store.save("first", "x" * 80, type="feedback")
        store.save("second", "x" * 80, type="project")
        text = store.render_index(store.entries(), budget=130)
        assert len(text.encode()) <= 130
        assert "2 more entries omitted" in text

    def test_index_budget_too_small_raises(self, tmp_path):
        store = self._store(tmp_path)
        store.save("first", "x" * 80, type="feedback")
        with pytest.raises(ValueError, match="too small"):
            store.render_index(store.entries(), budget=1)
        with pytest.raises(ValueError, match="too small"):
            store.render_index(store.entries(), budget=0)

    def test_index_uses_only_selected_physical_root(self, tmp_path):
        first, second = tmp_path / "first", tmp_path / "second"
        _write(first, "one", "---\nname: one\ndescription: first\n---\n")
        _write(second, "two", "---\nname: two\ndescription: second\n---\n")
        store = MemoryStore(
            [MemoryRoot("explicit", first), MemoryRoot("explicit", second)]
        )
        store.write_index("explicit")
        text = (first / "MEMORY.md").read_text()
        assert "one.md" in text
        assert "two.md" not in text


class TestRecall:
    @staticmethod
    def _entry(
        root: Path,
        name: str,
        description: str,
        body: str = "",
        *,
        status: str = "living",
    ) -> MemoryEntry:
        path = _write(
            root,
            name,
            "---\n"
            f"name: {name}\n"
            f'description: "{description}"\n'
            f"status: {status}\n"
            "---\n"
            f"{body}\n",
        )
        return parse_entry(path, scope="explicit")

    def test_overlap_fallback_ranks_all_layered_roots(self, tmp_path, monkeypatch):
        near = tmp_path / "near"
        far = tmp_path / "far"
        self._entry(
            near,
            "openrouter-guardrail",
            "OpenRouter guardrail blocks Anthropic model IDs",
            "Use another provider when Anthropic requests return 404.",
        )
        self._entry(
            far,
            "slot-refresh",
            "Refresh dead Claude subscription slots",
            "An invalid_grant means the slot needs login.",
        )
        self._entry(
            far,
            "old-guardrail",
            "OpenRouter guardrail historical note",
            status="superseded",
        )
        store = MemoryStore([MemoryRoot("explicit", near), MemoryRoot("user", far)])

        def unavailable(*_args, **_kwargs):
            raise RecallBackendUnavailable("gptme-rag unavailable")

        recall_module = importlib.import_module("gptme.memory.recall")
        monkeypatch.setattr(recall_module, "_recall_tfidf", unavailable)
        result = recall(
            store,
            "Why are Anthropic model requests blocked by the OpenRouter guardrail?",
            limit=3,
        )
        assert result.backend == "overlap"
        assert [hit.entry.name for hit in result.hits] == ["openrouter-guardrail"]
        assert result.hits[0].matched_terms == [
            "anthropic",
            "guardrail",
            "model",
            "openrouter",
            "requests",
        ]

        second = recall(
            store,
            "The Claude slot says invalid grant and needs login refresh",
            backend="overlap",
        )
        assert [hit.entry.name for hit in second.hits] == ["slot-refresh"]
        assert second.hits[0].entry.scope == "user"

    def test_auto_prefers_tfidf_when_available(self, tmp_path, monkeypatch):
        entry = self._entry(tmp_path, "one", "One useful memory")
        store = MemoryStore([MemoryRoot("explicit", tmp_path)])
        expected = [RecallHit(entry=entry, score=0.42, matched_terms=[])]
        recall_module = importlib.import_module("gptme.memory.recall")
        monkeypatch.setattr(
            recall_module,
            "_recall_tfidf",
            lambda entries, query, limit: expected,
        )
        result = recall(store, "useful memory", backend="auto")
        assert result.backend == "tfidf"
        assert result.hits == expected

    def test_real_tfidf_backend_when_optional_package_is_installed(self, tmp_path):
        pytest.importorskip("gptme_rag.lexical")
        store = MemoryStore([MemoryRoot("explicit", tmp_path)])
        self._entry(
            tmp_path,
            "guardrail",
            "OpenRouter guardrail blocks Anthropic models",
            "The account returns a provider-specific 404.",
        )
        self._entry(
            tmp_path,
            "database",
            "PostgreSQL migration procedure",
            "Back up the database before applying migrations.",
        )
        result = recall(
            store,
            "Why does the OpenRouter Anthropic guardrail return 404?",
            backend="tfidf",
        )
        assert result.backend == "tfidf"
        assert [hit.entry.name for hit in result.hits] == ["guardrail"]
        assert result.hits[0].score > 0

    def test_forced_tfidf_does_not_silently_fallback(self, tmp_path, monkeypatch):
        store = MemoryStore([MemoryRoot("explicit", tmp_path)])
        self._entry(tmp_path, "one", "One useful memory")

        def unavailable(*_args, **_kwargs):
            raise RecallBackendUnavailable("install gptme-rag[lexical]")

        recall_module = importlib.import_module("gptme.memory.recall")
        monkeypatch.setattr(recall_module, "_recall_tfidf", unavailable)
        with pytest.raises(RecallBackendUnavailable, match="gptme-rag"):
            recall(store, "useful memory", backend="tfidf")

    def test_render_bounds_and_flattens_entry_body(self, tmp_path):
        store = MemoryStore([MemoryRoot("explicit", tmp_path)])
        self._entry(tmp_path, "one", "Useful memory", "line one\n" + "x" * 80)
        result = recall(store, "one useful memory", backend="overlap")
        rendered = render_recall(result, body_chars=20)
        assert "line one xxxxxxxx..." in rendered
        assert "line one\n" not in rendered

    def test_render_tiny_body_chars_does_not_bypass_bound(self, tmp_path):
        store = MemoryStore([MemoryRoot("explicit", tmp_path)])
        self._entry(tmp_path, "one", "Useful memory", "line one\n" + "x" * 80)
        result = recall(store, "one useful memory", backend="overlap")
        for body_chars in (1, 2, 3):
            tiny = render_recall(result, body_chars=body_chars)
            body_line = next(
                line
                for line in tiny.splitlines()
                if line.startswith("  ") and not line.startswith("  Match:")
            )
            assert len(body_line[2:]) <= body_chars
            assert "x" * 10 not in tiny


class TestCli:
    @pytest.fixture
    def env(self, tmp_path, monkeypatch):
        root = tmp_path / "mem"
        monkeypatch.setenv("GPTME_MEMORY_DIRS", str(root))
        return root

    def test_save_list_show_index(self, env):
        runner = CliRunner()
        r = runner.invoke(
            util_main,
            ["memory", "save", "pref", "Short answers.", "--type", "feedback"],
            input="Body text.\n",
        )
        assert r.exit_code == 0, r.output
        assert (env / "pref.md").exists()

        r = runner.invoke(util_main, ["memory", "list", "--type", "feedback"])
        assert r.exit_code == 0 and "pref" in r.output

        r = runner.invoke(util_main, ["memory", "show", "pref", "--json"])
        assert r.exit_code == 0 and '"body": "Body text."' in r.output

        r = runner.invoke(util_main, ["memory", "show", "nope"])
        assert r.exit_code == 1

        r = runner.invoke(util_main, ["memory", "index", "--check"])
        assert r.exit_code == 1 and "DRIFT" in r.output
        r = runner.invoke(util_main, ["memory", "index", "--write"])
        assert r.exit_code == 0
        r = runner.invoke(util_main, ["memory", "index", "--check"])
        assert r.exit_code == 0, r.output

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("--scope", "missing"),
            ("--status", "obsolete"),
        ],
    )
    def test_list_rejects_unknown_filter(self, env, option, value):
        result = CliRunner().invoke(util_main, ["memory", "list", option, value])

        assert result.exit_code == 2
        assert f"Invalid value for '{option}'" in result.output

    @pytest.mark.parametrize("command", ["list", "search"])
    def test_read_commands_reject_unknown_scope(self, env, command):
        args = ["memory", command]
        if command == "search":
            args.append("anything")
        args.extend(["--scope", "missing"])

        result = CliRunner().invoke(util_main, args)

        assert result.exit_code == 2
        assert "Invalid value for '--scope'" in result.output

    @pytest.mark.parametrize("command", ["list", "search"])
    def test_read_commands_accept_explicit_scope(self, env, command):
        args = ["memory", command]
        if command == "search":
            args.append("anything")
        args.extend(["--scope", "explicit"])

        result = CliRunner().invoke(util_main, args)

        assert result.exit_code == 0, result.output

    @pytest.mark.parametrize("name", ["memory", "MEMORY", "memory archive"])
    def test_save_rejects_reserved_index_names(self, env, name):
        r = CliRunner().invoke(util_main, ["memory", "save", name, "description"])

        assert r.exit_code == 1
        assert "reserved for memory indexes" in r.output
        assert not env.exists()

    def test_human_output_strips_controls_but_preserves_lines(self, env):
        _write(
            env,
            "unsafe",
            '---\nname: unsafe\ndescription: "red \u001b[31mtext\u001b[0m"\n---\n\nline 1\r\nline 2\n',
        )
        runner = CliRunner()
        shown = runner.invoke(util_main, ["memory", "show", "unsafe"])
        assert shown.exit_code == 0
        assert "\x1b" not in shown.output
        assert "\r" not in shown.output
        assert "line 1\nline 2" in shown.output
        listed = runner.invoke(util_main, ["memory", "list"])
        assert "\x1b" not in listed.output
        assert "\r" not in listed.output
        indexed = runner.invoke(util_main, ["memory", "index"])
        assert "\x1b" not in indexed.output
        assert "\r" not in indexed.output

    def test_index_budget_cli_rejects_non_positive(self, env):
        r = CliRunner().invoke(util_main, ["memory", "index", "--budget", "0"])
        assert r.exit_code != 0

    def test_supersede_and_audit_cli(self, env):
        runner = CliRunner()
        for name in ("old", "new"):
            result = runner.invoke(
                util_main,
                ["memory", "save", name, f"{name} description"],
            )
            assert result.exit_code == 0, result.output

        result = runner.invoke(util_main, ["memory", "supersede", "old", "new"])
        assert result.exit_code == 0, result.output
        assert "old -> new" in result.output
        result = runner.invoke(util_main, ["memory", "audit", "--quiet"])
        assert result.exit_code == 0, result.output
        assert result.output == ""

    def test_audit_cli_fails_on_invalid_yaml(self, env):
        _write(
            env,
            "invalid",
            "---\nname: invalid\ndescription: unquoted: colon\n---\nbody\n",
        )

        result = CliRunner().invoke(util_main, ["memory", "audit"])

        assert result.exit_code == 1
        assert "invalid-yaml" in result.output
        assert "invalid.md" in result.output

    def test_recall_hook_json_reads_claude_payload(self, env):
        _write(
            env,
            "provider-policy",
            "---\n"
            "name: provider-policy\n"
            'description: "Keep private code off training providers"\n'
            "metadata:\n"
            "  type: feedback\n"
            "---\n"
            "Route sensitive review through a private provider.\n",
        )
        result = CliRunner().invoke(
            util_main,
            [
                "memory",
                "recall",
                "--prompt",
                "-",
                "--backend",
                "overlap",
                "--format",
                "hook-json",
            ],
            input='{"prompt":"Which provider should review private sensitive code?"}',
        )
        assert result.exit_code == 0, result.output
        payload = __import__("json").loads(result.output)
        hook = payload["hookSpecificOutput"]
        assert hook["hookEventName"] == "UserPromptSubmit"
        assert "provider-policy" in hook["additionalContext"]
        assert "backend=overlap" in hook["additionalContext"]

    def test_recall_json_discloses_backend_and_empty_results(self, env):
        result = CliRunner().invoke(
            util_main,
            [
                "memory",
                "recall",
                "no matching signal here",
                "--backend",
                "overlap",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        payload = __import__("json").loads(result.output)
        assert payload == {"backend": "overlap", "hits": []}

    def test_roots(self, env):
        r = CliRunner().invoke(util_main, ["memory", "roots"])
        assert r.exit_code == 0 and "explicit" in r.output and "(missing)" in r.output

    def test_search_finds_match_in_name_description_body(self, env):
        runner = CliRunner()
        # Save two entries
        runner.invoke(
            util_main,
            ["memory", "save", "deploy-rule", "Deployment checklist."],
            input="Run smoke tests before deploy.\n",
        )
        runner.invoke(
            util_main,
            ["memory", "save", "review-note", "Code review guidance."],
            input="Always review diffs.\n",
        )
        # Match by name
        r = runner.invoke(util_main, ["memory", "search", "deploy"])
        assert r.exit_code == 0 and "deploy-rule" in r.output
        assert "review-note" not in r.output
        # Match by description
        r = runner.invoke(util_main, ["memory", "search", "review guidance"])
        assert r.exit_code == 0 and "review-note" in r.output
        # Match by body
        r = runner.invoke(util_main, ["memory", "search", "smoke tests"])
        assert r.exit_code == 0 and "deploy-rule" in r.output
        # No match returns empty output, exit 0
        r = runner.invoke(util_main, ["memory", "search", "xyzzy-notfound"])
        assert r.exit_code == 0 and r.output.strip() == ""

    def test_search_json_flag(self, env):
        runner = CliRunner()
        runner.invoke(
            util_main,
            ["memory", "save", "search-json-test", "For JSON search test."],
            input="body\n",
        )
        r = runner.invoke(util_main, ["memory", "search", "JSON search", "--json"])
        assert r.exit_code == 0
        import json as _json

        data = _json.loads(r.output)
        assert isinstance(data, list) and len(data) == 1
        assert data[0]["name"] == "search-json-test"

    def test_export_cc_view(self, env):
        runner = CliRunner()
        runner.invoke(
            util_main,
            ["memory", "save", "cc-export-entry", "An entry to export."],
            input="Body.\n",
        )
        # Write the index first so check passes, then test export --view cc
        runner.invoke(util_main, ["memory", "index", "--write"])
        r = runner.invoke(util_main, ["memory", "export", "--view", "cc"])
        assert r.exit_code == 0 and "cc-export-entry" in r.output
        assert "# Persistent Memory" in r.output

    def test_export_codex_view(self, env):
        runner = CliRunner()
        runner.invoke(
            util_main,
            ["memory", "save", "codex-export-entry", "A codex export entry."],
            input="Body.\n",
        )
        r = runner.invoke(util_main, ["memory", "export", "--view", "codex"])
        assert r.exit_code == 0
        assert "## Memory" in r.output
        assert "gptme-util memory recall" in r.output
        assert "codex-export-entry" in r.output

    def test_export_codex_view_empty(self, env):
        """Export with no living entries prints a notice and exits 0."""
        r = CliRunner().invoke(util_main, ["memory", "export", "--view", "codex"])
        assert r.exit_code == 0
        assert "nothing to export" in r.output

    def test_export_codex_view_respects_budget(self, env):
        """--budget must cap codex output, not just cc output (docs promise both)."""
        runner = CliRunner()
        for i in range(20):
            runner.invoke(
                util_main,
                ["memory", "save", f"codex-budget-entry-{i}", "A" * 200],
                input="Body.\n",
            )
        unbounded = runner.invoke(util_main, ["memory", "export", "--view", "codex"])
        assert unbounded.exit_code == 0
        assert len(unbounded.output.encode()) > 500

        bounded = runner.invoke(
            util_main, ["memory", "export", "--view", "codex", "--budget", "500"]
        )
        assert bounded.exit_code == 0
        assert len(bounded.output.encode()) <= 500
        assert "more entries omitted" in bounded.output


class TestCodexAgentsMdPattern:
    """Exercises the Codex / AGENTS.md integration pattern.

    Codex has no hook mechanism; it drives memory via shell commands listed in
    AGENTS.md. These tests verify that the exact CLI patterns documented there
    and in docs/memory.rst produce the expected round-trip behaviour.
    """

    @pytest.fixture
    def mem_env(self, tmp_path, monkeypatch):
        """Isolated memory root so tests don't interact with real user memory."""
        root = tmp_path / "mem"
        monkeypatch.setenv("GPTME_MEMORY_DIRS", str(root))
        return root

    def test_save_from_agents_md_pattern(self, mem_env):
        """gptme-util memory save <slug> "<desc>" --type feedback <<'EOF' ... EOF"""
        runner = CliRunner()
        r = runner.invoke(
            util_main,
            [
                "memory",
                "save",
                "codex-pref",
                "Prefer succinct responses.",
                "--type",
                "feedback",
            ],
            input="Keep answers short and code-first.\n",
        )
        assert r.exit_code == 0, r.output
        # File written to the explicit root
        assert (mem_env / "codex-pref.md").exists()
        content = (mem_env / "codex-pref.md").read_text()
        assert 'name: "codex-pref"' in content
        assert "Prefer succinct responses." in content
        assert "Keep answers short and code-first." in content

    def test_recall_plain_text_from_agents_md_pattern(self, mem_env):
        """gptme-util memory recall "<query>" -k 5  (AGENTS.md session-start pattern)."""
        _write(
            mem_env,
            "provider-policy",
            "---\n"
            "name: provider-policy\n"
            'description: "Route sensitive code through private providers"\n'
            "metadata:\n"
            "  type: feedback\n"
            "---\n"
            "Never send private code to public training providers.\n",
        )
        runner = CliRunner()
        r = runner.invoke(
            util_main,
            [
                "memory",
                "recall",
                "which provider for sensitive code review",
                "-k",
                "5",
            ],
        )
        assert r.exit_code == 0, r.output
        # Documented no-flag command names the backend that actually ran.
        # Mirror recall()'s auto path: try the optional TF-IDF import, else overlap.
        try:
            import gptme_rag.lexical  # noqa: F401
        except ImportError:
            expected_backend = "overlap"
        else:
            expected_backend = "tfidf"
        assert f"backend={expected_backend}" in r.output
        # Plain text output must contain the matched entry name and body text
        assert "provider-policy" in r.output
        assert "private code" in r.output

    def test_cross_harness_roundtrip(self, tmp_path, monkeypatch):
        """Codex-written memory is reachable from a reader whose write root differs.

        Save lands on the Codex write root. A second harness then lists/recalls
        with its own root first and the Codex root still in the layer list —
        the lookup that would miss if list/recall only searched the write root.
        """
        write_root = tmp_path / "codex"
        reader_root = tmp_path / "cc"
        write_root.mkdir()
        reader_root.mkdir()
        monkeypatch.setenv(
            "GPTME_MEMORY_DIRS", os.pathsep.join((str(write_root), str(reader_root)))
        )
        runner = CliRunner()
        r = runner.invoke(
            util_main,
            [
                "memory",
                "save",
                "xharness",
                "Cross-harness test entry.",
                "--type",
                "project",
            ],
            input="Written by a Codex session to test cross-harness sharing.\n",
        )
        assert r.exit_code == 0, r.output
        assert (write_root / "xharness.md").exists()
        assert not (reader_root / "xharness.md").exists()

        # Reader harness: own root first, Codex write root still layered in
        monkeypatch.setenv(
            "GPTME_MEMORY_DIRS", os.pathsep.join((str(reader_root), str(write_root)))
        )
        r = runner.invoke(util_main, ["memory", "list"])
        assert r.exit_code == 0 and "xharness" in r.output

        r = runner.invoke(
            util_main,
            ["memory", "recall", "Cross-harness test entry", "-k", "5"],
        )
        assert r.exit_code == 0, r.output
        assert "xharness" in r.output
        assert "Written by a Codex session to test cross-harness sharing." in r.output

    def test_save_all_valid_types(self, mem_env):
        """All four types documented in AGENTS.md are accepted without error."""
        runner = CliRunner()
        for type_ in ("user", "feedback", "project", "reference"):
            r = runner.invoke(
                util_main,
                [
                    "memory",
                    "save",
                    f"test-{type_}",
                    f"Test {type_} entry.",
                    "--type",
                    type_,
                ],
                input=f"Body for {type_}.\n",
            )
            assert r.exit_code == 0, f"--type {type_} failed: {r.output}"
            assert (mem_env / f"test-{type_}.md").exists()


@pytest.mark.skipif(
    not Path("/home/bob/bob/memory").is_dir(), reason="Bob's memory dir not present"
)
def test_bob_memory_dir_round_trip(tmp_path):
    """Real-world corpus: every CC-written entry parses and the index is byte-stable."""
    import shutil

    copy = tmp_path / "memory"
    shutil.copytree("/home/bob/bob/memory", copy)
    store = MemoryStore([MemoryRoot("explicit", copy)])
    entries = store.entries()
    assert len(entries) >= 400
    assert all(e.description for e in entries[:50])
    store.write_index()
    assert store.check_index()


# ── regression tests for AI-review findings (2026-09-09) ───────────────────


def test_supersede_rejects_cross_root_old_entry(tmp_path):
    """P1: supersede must reject when old entry lives in a different root.

    A multi-root store with two roots sharing the same scope name lets
    self.get() find entries in either root.  The locked root is always the
    *first* root with that scope.  If old is only in the second root,
    supersede must raise rather than write across the lock boundary.
    """
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    # Two roots sharing scope "explicit"; save() and root() both resolve to root_a.
    store = MemoryStore(
        [MemoryRoot("explicit", root_a), MemoryRoot("explicit", root_b)]
    )
    # new-entry goes to root_a (the locked root).
    store.save("new-entry", "new description", body="new")

    # Write old-entry directly to root_b to simulate an entry from a foreign root.
    root_b.mkdir(parents=True, exist_ok=True)
    old_md = MemoryEntry(
        name="old-entry",
        description="from root_b",
        type="reference",
        body="old",
        scope="explicit",
    )
    old_path = root_b / old_md.filename
    old_path.write_text(old_md.to_markdown(), encoding="utf-8")

    # supersede locks root_a; get() finds old-entry in root_b → must reject.
    with pytest.raises(KeyError, match="old-entry"):
        store.supersede("old-entry", "new-entry")


def test_supersede_rejects_cross_root_new_entry(tmp_path):
    """P1: supersede must reject when *new* entry lives in a different root."""
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    # Two roots sharing scope; old goes to root_a (locked); new only in root_b.
    store = MemoryStore(
        [MemoryRoot("explicit", root_a), MemoryRoot("explicit", root_b)]
    )
    store.save("old-entry", "old", body="old")

    root_b.mkdir(parents=True, exist_ok=True)
    new_md = MemoryEntry(
        name="new-entry",
        description="from root_b",
        type="user",
        body="new",
        scope="explicit",
    )
    new_path = root_b / new_md.filename
    new_path.write_text(new_md.to_markdown(), encoding="utf-8")

    # new-entry is outside the locked root_a → must reject.
    with pytest.raises(KeyError, match="new-entry"):
        store.supersede("old-entry", "new-entry")


def test_entry_from_text_lenient_coerces_non_string_name(tmp_path):
    """P2 (schema.py): lenient mode must coerce numeric names with str(), not fall back to stem.

    Old behaviour (pre-PR): ``name: 42`` in file ``my-note.md`` produced entry
    name ``"42"`` because the code called ``str(name)`` on the raw value.
    The PR changed the logic to use ``isinstance(..., str)`` which silently
    switched the name to ``"my-note"``, breaking recall lookups for existing
    entries.  The fix restores the old coercion in lenient mode.
    """
    note = tmp_path / "my-note.md"
    note.write_text(
        "---\nname: 42\ndescription: numeric name test\n---\nBody.\n",
        encoding="utf-8",
    )
    entry = entry_from_text(note.read_text(), path=note, strict=False)
    assert entry.name == "42", (
        f"lenient mode should coerce 42 → '42', got {entry.name!r}"
    )


def test_entry_from_text_strict_rejects_non_string_name(tmp_path):
    """Strict mode rejects numeric names (no coercion there)."""
    from gptme.memory.schema import MemoryFrontmatterError

    note = tmp_path / "my-note.md"
    note.write_text(
        "---\nname: 42\ndescription: numeric name test\n---\nBody.\n",
        encoding="utf-8",
    )
    with pytest.raises(MemoryFrontmatterError, match="name"):
        entry_from_text(note.read_text(), path=note, strict=True)
