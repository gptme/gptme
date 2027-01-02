"""``keyworded_entries`` skips YAML for most files; it must not change the result."""

import itertools
from pathlib import Path

import pytest

from gptme.memory.roots import MemoryRoot
from gptme.memory.schema import name_if_no_keywords
from gptme.memory.store import MemoryStore


def _store(tmp_path: Path) -> MemoryStore:
    roots = [MemoryRoot(scope, tmp_path / scope) for scope in ("project", "user")]
    for root in roots:
        root.path.mkdir()
    return MemoryStore(roots)


def _write(directory: Path, filename: str, frontmatter: str) -> None:
    (directory / f"{filename}.md").write_text(
        f"---\n{frontmatter}\n---\nbody\n", encoding="utf-8"
    )


# Ways to write (or fail to write) the name ``shared``, or something near it.
NAMES = [
    "name: shared",
    "name: 'shared'",
    'name: "sh\\u0061red"',
    'name: "shared"',
    "name: \"shared'",
    'name: shared\ndescription: "say \\"hi\\" \\\\ there"',
    'name: other\n"n\\x61me": shared',
    "name: shared # comment",
    "name: shared\n  thing",
    "name: shared\n\n  thing",
    "name: >\n  shared",
    "name: &a shared",
    '"name": shared',
    "name : shared",
    "? name\n: shared",
    "{name: shared, description: x}",
    "name: other\nname: shared",
    "name: other\nmetadata:\n  name: shared",
    'description: "a\nname: shared\nb"',
    "name: true",
    "name: Null",
    "name: 1234",
    "name: 2026-01-02",
    "description: no name",
    "name: shared\ndescription: broken: yaml: here",
    "name: shared\nstatus: historical",
    "name: shared\ntype: [unclosed",
]


@pytest.mark.parametrize("first", NAMES)
def test_same_result_as_filtering_all_entries(tmp_path: Path, first: str) -> None:
    store = _store(tmp_path)
    project, user = (root.path for root in store.roots)
    _write(project, "shared-file", first)
    _write(project, "broken", "[]")
    (project / "no-frontmatter.md").write_text("text", encoding="utf-8")
    for i, name in enumerate(NAMES):
        if not name.startswith("{"):
            _write(user, f"entry-{i}", f"{name}\nkeywords: [k{i}]")
    for i, name in enumerate(("True", "None", "shared-file", "shared thing")):
        _write(user, f"extra-{i}", f'name: "{name}"\nkeywords: [e{i}]')

    expected = [e for e in store.entries(status="living") if e.keywords]
    errors = store.errors
    assert store.keyworded_entries() == expected
    assert store.errors == errors


def test_escaped_keywords_key_is_found(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _write(store.roots[0].path, "a", 'name: rule\n"k\\u0065ywords": [deploy]')
    assert [e.keywords for e in store.keyworded_entries()] == [["deploy"]]


def test_entry_without_keywords_still_shadows(tmp_path: Path) -> None:
    store = _store(tmp_path)
    project, user = (root.path for root in store.roots)
    _write(project, "a", "name: shared")
    _write(user, "b", "name: shared\nkeywords: [deploy]")
    assert store.keyworded_entries() == []


def test_plain_entries_are_not_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The point of the check: YAML is loaded only for entries that need it."""
    from gptme.memory import schema

    store = _store(tmp_path)
    for i in range(20):
        _write(store.roots[0].path, f"plain-{i}", f"name: plain-{i}\ndescription: d")
    _write(store.roots[0].path, "rule", "name: rule\nkeywords: [deploy]")
    parsed = []
    original = schema.parse_frontmatter
    monkeypatch.setattr(
        schema,
        "parse_frontmatter",
        lambda raw, **kw: parsed.append(raw) or original(raw, **kw),  # type: ignore[func-returns-value]
    )
    assert [e.name for e in store.keyworded_entries()] == ["rule"]
    assert len(parsed) == 1


def test_name_if_no_keywords_never_guesses() -> None:
    for name, extra in itertools.product(NAMES, ("", "\nkeywords: [x]")):
        text = f"---\n{name}{extra}\n---\n"
        assert name_if_no_keywords(text) in (None, "shared")
        if extra:
            assert name_if_no_keywords(text) is None
