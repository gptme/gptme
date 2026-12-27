"""``gptme-util memory delete``: forget an entry without leaving traces."""

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main as util_main
from gptme.memory import MemoryRoot, MemoryStore


@pytest.fixture
def roots(tmp_path, monkeypatch) -> tuple[Path, Path]:
    near, far = tmp_path / "near", tmp_path / "far"
    monkeypatch.setenv("GPTME_MEMORY_DIRS", os.pathsep.join((str(near), str(far))))
    return near, far


def run(*args: str, **kwargs):
    return CliRunner().invoke(util_main, ["memory", *args], **kwargs)


def save(root: Path, name: str, description: str = "text") -> Path:
    return MemoryStore([MemoryRoot("explicit", root)]).save(name, description)


def test_delete_removes_the_file_and_only_its_index_line(roots):
    near, _ = roots
    path = save(near, "old-server", "The server is heron-42")
    save(near, "keep")
    index = near / "MEMORY.md"
    index.write_text("My own notes\n" + index.read_text())

    result = run("delete", "old-server", "--yes")
    assert result.exit_code == 0, result.output
    assert not path.exists()
    assert "heron-42" not in "".join(
        p.read_text() for p in near.iterdir() if p.is_file()
    )
    assert index.read_text().startswith("My own notes\n")
    assert "keep.md" in index.read_text()


def test_delete_finds_an_entry_in_any_root(roots):
    _, far = roots
    path = save(far, "preference")
    assert run("delete", "preference", "--yes").exit_code == 0
    assert not path.exists()


def test_delete_asks_first(roots):
    path = save(roots[0], "note", "What it says")
    for answer in ("n\n", ""):  # "" is a script without --yes
        result = run("delete", "note", input=answer)
        assert result.exit_code == 1
        assert "What it says" in result.output
        assert path.exists()
    assert run("delete", "note", input="y\n").exit_code == 0
    assert not path.exists()


def test_delete_shows_a_disguised_file_name_as_it_is(roots):
    """U+202E turns the rest of the line around, so another name would be read."""
    near, _ = roots
    save(near, "note")
    disguised = near / "a\u202edm.md"
    disguised.write_text("---\nname: other\ndescription: x\n---\n", encoding="utf-8")

    result = run("delete", "other", input="n\n")
    assert "\\u202e" in result.output and "\u202e" not in result.output
    assert disguised.exists()

    # The error for a name in two files quotes both file names.
    disguised.write_text("---\nname: note\ndescription: x\n---\n", encoding="utf-8")
    result = run("delete", "note", "--yes")
    assert result.exit_code == 1
    assert "\\u202e" in result.output and "\u202e" not in result.output


def test_delete_refuses_a_name_that_is_not_exact(roots):
    path = save(roots[0], "C++ tips")
    result = run("delete", "C# tips", "--yes")
    assert result.exit_code == 1
    assert "did you mean 'c-tips'?" in result.output
    assert path.exists()
    assert run("delete", "c++ TIPS", "--yes").exit_code == 0
    assert not path.exists()


def test_delete_refuses_a_name_in_two_roots(roots):
    paths = [save(root, "note") for root in roots]
    result = run("delete", "note", "--yes")
    assert result.exit_code == 1
    assert all(str(p) in result.output and p.exists() for p in paths)
    # Both roots have the scope "explicit", so it does not tell them apart.
    assert run("delete", "note", "--scope", "explicit", "--yes").exit_code == 1
    assert all(p.exists() for p in paths)
    # The path from the error does.
    assert run("delete", str(paths[1]), "--yes").exit_code == 0
    assert [p.exists() for p in paths] == [True, False]


def test_delete_refuses_a_name_in_two_files_of_one_root(roots):
    near, _ = roots
    save(near, "note")
    twin = near / "twin.md"
    twin.write_text("---\nname: note\ndescription: another one\n---\n")
    result = run("delete", "note", "--yes")
    assert result.exit_code == 1
    assert "note.md" in result.output and "twin.md" in result.output
    assert twin.exists() and (near / "note.md").exists()
    # The file name tells them apart.
    assert run("delete", "twin", "--yes").exit_code == 0
    assert not twin.exists() and (near / "note.md").exists()


def test_delete_takes_a_file_name(roots):
    near, _ = roots
    note = save(near, "note")
    twin = near / "twin.md"
    twin.write_text("---\nname: note\ndescription: another one\n---\n")
    assert run("delete", "note.md", "--yes").exit_code == 0
    assert twin.exists() and not note.exists()


@pytest.mark.parametrize("change", ["edited", "deleted"])
def test_delete_refuses_an_entry_that_changed_after_the_question(roots, change):
    near, _ = roots
    path = save(near, "note", "What was shown")
    store = MemoryStore([MemoryRoot("explicit", near)])
    shown = store.find_exact("note")
    if change == "edited":
        save(near, "note", "New and never shown")
    else:
        path.unlink()
    before = {p: p.read_bytes() for p in near.iterdir()}
    with pytest.raises(ValueError, match="changed since"):
        store.delete(shown)
    assert {p: p.read_bytes() for p in near.iterdir()} == before


@pytest.mark.parametrize("managed", [False, True])
def test_a_failed_delete_leaves_everything_as_it_was(roots, monkeypatch, managed):
    near, _ = roots
    old = save(near, "old")
    save(near, "new")
    assert run("supersede", "old", "new").exit_code == 0
    if managed:
        policy = {"version": 1, "budget": 1000, "selected": ["new.md"]}
        (near / ".memory-index.json").write_text(json.dumps(policy))
    before = {p.name: p.read_bytes() for p in near.iterdir()}
    unlink = Path.unlink

    def locked(self, *args, **kwargs):
        if self == old:  # Windows, while another program has the file open
            raise PermissionError("file is in use")
        unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    result = run("delete", "old", "--yes")
    assert result.exit_code == 1
    assert "file is in use" in result.output
    assert {p.name: p.read_bytes() for p in near.iterdir()} == before


def test_delete_keeps_supersession_links_consistent(roots):
    near, _ = roots
    save(near, "old")
    save(near, "new")
    assert run("supersede", "old", "new").exit_code == 0

    refused = run("delete", "new", "--yes")
    assert refused.exit_code == 1
    assert "delete the replaced memory first" in refused.output

    for name in ("old", "new"):
        assert run("delete", name, "--yes").exit_code == 0
        assert run("audit").exit_code == 0
    assert not list(near.glob("[a-z]*.md"))


def test_delete_updates_a_managed_index(roots):
    near, _ = roots
    save(near, "secret")
    save(near, "keep")
    policy = near / ".memory-index.json"
    policy.write_text(
        json.dumps({"version": 1, "budget": 1000, "selected": ["secret.md", "keep.md"]})
    )
    assert run("delete", "secret", "--yes").exit_code == 0
    assert json.loads(policy.read_text())["selected"] == ["keep.md"]
    assert "secret" not in (near / "MEMORY.md").read_text()
    assert run("index", "--check").exit_code == 0


@pytest.mark.parametrize("name", ["missing", "", "  "])
def test_delete_of_a_missing_entry_changes_nothing(roots, name):
    save(roots[0], "note")
    before = {p: p.read_bytes() for p in roots[0].iterdir()}
    result = run("delete", name, "--yes")
    assert result.exit_code == 1
    assert "no memory entry named" in result.output
    assert before == {p: p.read_bytes() for p in roots[0].iterdir()}


def test_delete_with_an_unknown_scope(roots):
    result = run("delete", "note", "--scope", "project", "--yes")
    assert result.exit_code == 1
    assert "Error: no memory root for scope 'project'" in result.output


@pytest.mark.parametrize("form", ["relative", "home"])
def test_delete_accepts_the_path_as_a_user_types_it(roots, monkeypatch, form):
    root = roots[0]
    path = save(root, "note")
    monkeypatch.chdir(root.parent)
    monkeypatch.setenv("HOME", str(root.parent))
    monkeypatch.setenv("USERPROFILE", str(root.parent))  # "~" on Windows
    typed = f"./{root.name}/{path.name}"
    if form == "home":
        typed = f"~/{root.name}/{path.name}"

    result = run("delete", typed, "--yes")

    assert result.exit_code == 0, result.output
    assert not path.exists()


def test_a_forward_slash_path_is_a_path_where_the_separator_is_a_backslash(
    monkeypatch,
):
    from gptme.memory import store

    monkeypatch.setattr(store.os, "sep", "\\")

    assert store._is_typed_path("./memory/note.md")
    assert store._is_typed_path("memory\\note.md")
    assert not store._is_typed_path("note")


def test_delete_prints_no_terminal_controls_from_a_file_name(roots):
    path = save(roots[0], "note")
    hostile = path.rename(path.with_name("evil\x1b[2Jname.md"))

    result = run("delete", "note", input="n\n", color=True)

    assert hostile.exists()
    assert "\x1b" not in result.output


def test_save_updates_legacy_ascii_slug_by_source_name(roots):
    root = roots[0]
    root.mkdir(parents=True, exist_ok=True)
    legacy = root / "kaffe-p-morgonen.md"
    legacy.write_text(
        "---\n"
        "name: kaffe-p-morgonen\n"
        "description: Old coffee note\n"
        "type: user\n"
        "keywords:\n"
        "- kaffe\n"
        "metadata:\n"
        "  source_name: Kaffe på morgonen\n"
        "---\n"
        "Original body\n",
        encoding="utf-8",
    )
    store = MemoryStore([MemoryRoot("explicit", root)])
    updated = store.save("Kaffe på morgonen", "Updated coffee note")

    assert updated == legacy
    assert not (root / "kaffe-på-morgonen.md").exists()
    entry = store.get("Kaffe på morgonen")
    assert entry is not None
    assert entry.description == "Updated coffee note"
    assert entry.keywords == ["kaffe"]


def test_delete_unlinked_duplicate_keeps_surviving_supersession_links(roots):
    root = roots[0]
    store = MemoryStore([MemoryRoot("explicit", root)])
    store.save("note", "old note")
    store.save("replacement", "new note")
    store.supersede("note", "replacement")
    # A second file in the same root sharing name: note, with no links
    twin = root / "twin.md"
    twin.write_text(
        "---\nname: note\ndescription: duplicate\ntype: project\n---\n",
        encoding="utf-8",
    )

    store.delete(store.find_exact(str(twin)))

    assert not twin.exists()
    replacement = store.get("replacement")
    assert replacement is not None
    assert "note" in replacement.supersedes
    assert store.audit() == []


def test_delete_superseded_entry_drops_the_claim_when_its_namesake_is_unrelated(roots):
    root = roots[0]
    store = MemoryStore([MemoryRoot("explicit", root)])
    store.save("note", "old note")
    store.save("replacement", "new note")
    store.supersede("note", "replacement")
    # A living file that only shares the name: it was never replaced.
    (root / "twin.md").write_text(
        "---\nname: note\ndescription: unrelated\ntype: project\n---\n",
        encoding="utf-8",
    )

    store.delete(store.find_exact(str(root / "note.md")))

    assert not (root / "note.md").exists()
    replacement = store.get("replacement")
    assert replacement is not None
    assert "note" not in replacement.supersedes
    assert store.audit() == []


def test_delete_unlinked_duplicate_allowed_when_namesake_replaced_other(roots):
    root = roots[0]
    store = MemoryStore([MemoryRoot("explicit", root)])
    store.save("old", "old note")
    store.save("newer", "new note")
    store.supersede("old", "newer")
    twin = root / "twin.md"
    twin.write_text(
        "---\nname: newer\ndescription: duplicate\ntype: project\n---\n",
        encoding="utf-8",
    )

    store.delete(store.find_exact(str(twin)))

    assert not twin.exists()
    assert store.audit() == []


def test_delete_replacement_refused_when_only_an_unlinked_namesake_would_remain(roots):
    root = roots[0]
    store = MemoryStore([MemoryRoot("explicit", root)])
    store.save("old", "old note")
    store.save("newer", "new note")
    store.supersede("old", "newer")
    twin = root / "twin.md"
    twin.write_text(
        "---\nname: newer\ndescription: unrelated\ntype: project\n---\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="replaced 'old'"):
        store.delete(store.find_exact(str(root / "newer.md")))

    assert (root / "newer.md").exists()


def test_delete_matches_nfd_equivalent_unicode_name(roots):
    root = roots[0]
    store = MemoryStore([MemoryRoot("explicit", root)])
    saved = store.save("Kaffe på morgonen", "Coffee note")

    result = run("delete", "Kaffe pa\u030a morgonen", "--yes")

    assert result.exit_code == 0, result.output
    assert not saved.exists()
