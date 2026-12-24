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


def test_names_in_other_scripts_do_not_collide(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    jp = store.save("日本 notes", "jp", "jp body")
    zh = store.save("中文 notes", "zh", "zh body")

    assert (jp.name, zh.name) == ("日本-notes.md", "中文-notes.md")
    assert parse_entry(jp).body == "jp body"
    assert parse_entry(zh).body == "zh body"


@pytest.mark.parametrize(
    ("name", "filename"),
    [
        ("Kaffe på morgonen", "kaffe-på-morgonen.md"),
        ("Kaffe pa\u030a morgonen", "kaffe-på-morgonen.md"),  # decomposed, as on macOS
        ("язык", "язык.md"),
        ("日本語", "日本語.md"),
        ("हिन्दी", "हिन्दी.md"),
        ("../../evil", "evil.md"),
    ],
)
def test_names_keep_the_letters_of_every_script(tmp_path, name, filename):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    path = store.save(name, "description")
    assert path == tmp_path / "project" / filename
    entry = store.get(name)
    assert entry is not None and entry.path == path


@pytest.mark.parametrize("name", ["", "  ", "!?", "🎉"])
def test_name_without_letters_says_so(tmp_path, name):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    with pytest.raises(ValueError, match="no letters or digits"):
        store.save(name, "description")


def test_save_allows_update_between_composed_and_decomposed_names(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    p = store.save("Kaffe p\u00e5 morgonen", "first", "body 1")
    store.save("Kaffe pa\u030a morgonen", "second", "body 2")
    assert parse_entry(p).description == "second"


def test_save_allows_case_only_update(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    p = store.save("My Fact", "first", "body 1")
    store.save("my fact", "second", "body 2")
    updated = parse_entry(p)
    assert updated.description == "second"
    assert updated.body == "body 2"


def test_save_legacy_entry_without_source_name_requires_canonical_slug(tmp_path):
    root = tmp_path / "project"
    root.mkdir(parents=True)
    legacy_path = root / "c-tips.md"
    legacy_path.write_text(
        "---\nname: c-tips\ndescription: legacy desc\nmetadata:\n  type: general\n---\n\nlegacy body\n",
        encoding="utf-8",
    )

    store = MemoryStore([MemoryRoot("project", root)])
    with pytest.raises(ValueError, match="c-tips"):
        store.save("C++ tips", "new desc", "new body")

    assert parse_entry(legacy_path).body == "legacy body"

    store.save("c-tips", "updated desc", "updated body")
    updated = parse_entry(legacy_path)
    assert updated.description == "updated desc"
    assert updated.body == "updated body"
    assert "source_name" not in updated.metadata


def test_save_canonical_first_rejects_colliding_name(tmp_path):
    store = MemoryStore([MemoryRoot("project", tmp_path / "project")])
    p1 = store.save("c", "C language", "c body")
    assert "source_name" not in parse_entry(p1).metadata

    with pytest.raises(ValueError, match="already exists"):
        store.save("C++", "cpp", "cpp body")

    assert parse_entry(p1).body == "c body"
    assert "source_name" not in parse_entry(p1).metadata

    p2 = store.save("c-tips", "C tips", "c-tips body")
    with pytest.raises(ValueError, match="already exists"):
        store.save("C# tips", "csharp", "csharp body")

    assert parse_entry(p2).body == "c-tips body"
