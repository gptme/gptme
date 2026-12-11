import pytest

from gptme.memory import MemoryStore
from gptme.memory.roots import MemoryRoot
from gptme.memory.schema import parse_entry


def test_save_rejects_distinct_name_with_colliding_slug(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    p = store.save("C++ tips", "cpp", "cpp body")

    with pytest.raises(ValueError, match="already exists"):
        store.save("C# tips", "csharp", "csharp body")

    preserved = parse_entry(p)
    assert preserved.description == "cpp"
    assert preserved.body == "cpp body"

    # Updating with the original name succeeds.
    store.save("C++ tips", "cpp v2", "cpp body v2")
    updated = parse_entry(p)
    assert updated.description == "cpp v2"
    assert updated.body == "cpp body v2"

    # Updating with the canonical slug also succeeds.
    store.save("c-tips", "cpp v3", "cpp body v3")
    canonical = parse_entry(p)
    assert canonical.description == "cpp v3"
    assert canonical.body == "cpp body v3"


def test_save_rejects_non_ascii_slug_collision(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    p = store.save("日本 notes", "jp", "jp body")

    with pytest.raises(ValueError, match="already exists"):
        store.save("中文 notes", "zh", "zh body")

    assert parse_entry(p).body == "jp body"


def test_save_allows_case_only_update(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    p = store.save("My Fact", "first", "body 1")
    store.save("my fact", "second", "body 2")
    updated = parse_entry(p)
    assert updated.description == "second"
    assert updated.body == "body 2"


def test_save_allows_legacy_entry_without_source_name_and_backfills(tmp_path):
    root = tmp_path / "project"
    root.mkdir(parents=True)
    legacy_path = root / "c-tips.md"
    legacy_path.write_text(
        "---\nname: c-tips\ndescription: legacy desc\nmetadata:\n  type: general\n---\n\nlegacy body\n",
        encoding="utf-8",
    )

    store = MemoryStore([MemoryRoot("project", root)])
    # Pre-upgrade entry without source_name accepts an update with its noncanonical name
    # and backfills source_name so future distinct colliding names are rejected.
    store.save("C++ tips", "new desc", "new body")
    updated = parse_entry(legacy_path)
    assert updated.description == "new desc"
    assert updated.metadata.get("source_name") == "C++ tips"

    with pytest.raises(ValueError, match="already exists"):
        store.save("C# tips", "csharp", "csharp body")


def test_save_canonical_first_rejects_colliding_name(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    p1 = store.save("c", "C language", "c body")

    with pytest.raises(ValueError, match="already exists"):
        store.save("C++", "cpp", "cpp body")

    assert parse_entry(p1).body == "c body"
    assert parse_entry(p1).metadata.get("source_name") == "c"

    p2 = store.save("c-tips", "C tips", "c-tips body")
    with pytest.raises(ValueError, match="already exists"):
        store.save("C# tips", "csharp", "csharp body")

    assert parse_entry(p2).body == "c-tips body"


def test_save_legacy_entry_canonical_update_backfills_source_name(tmp_path):
    root = tmp_path / "project"
    root.mkdir(parents=True)
    legacy_path = root / "c-tips.md"
    legacy_path.write_text(
        "---\nname: c-tips\ndescription: legacy desc\nmetadata:\n  type: general\n---\n\nlegacy body\n",
        encoding="utf-8",
    )

    store = MemoryStore([MemoryRoot("project", root)])
    store.save("c-tips", "updated desc", "updated body")
    updated = parse_entry(legacy_path)
    assert updated.metadata.get("source_name") == "c-tips"

    with pytest.raises(ValueError, match="already exists"):
        store.save("C# tips", "csharp", "csharp body")
