"""A checked-in ``memory/`` symlink must not read outside the workspace."""

import pytest

from gptme.memory import MemoryStore, resolve_roots

ENTRY = (
    "---\nname: {n}\ndescription: {n} desc\nmetadata:\n  type: user\n---\n\nbody {n}\n"
)


def _roots(ws, home):
    return resolve_roots(ws, env={}, config_dir=home / "cfg")


def test_directory_symlink_out_of_workspace_is_not_a_project_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "MEMORY.md").write_text("OUT-OF-TREE-MARKER\n")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "memory").symlink_to(outside, target_is_directory=True)
    assert "project" not in {r.scope for r in _roots(ws, tmp_path)}


def test_directory_symlink_inside_workspace_is_kept(tmp_path):
    ws = tmp_path / "ws"
    (ws / "notes").mkdir(parents=True)
    (ws / "memory").symlink_to(ws / "notes", target_is_directory=True)
    assert "project" in {r.scope for r in _roots(ws, tmp_path)}


def test_entry_symlink_out_of_project_root_is_skipped(tmp_path):
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    (ws / "memory" / "good.md").write_text(ENTRY.format(n="good"))
    secret = tmp_path / "secret.md"
    secret.write_text(ENTRY.format(n="stolen"))
    (ws / "memory" / "stolen.md").symlink_to(secret)
    store = MemoryStore(_roots(ws, tmp_path))
    names = {e.name for e in store._entries_from_roots(store.roots)}
    assert "good" in names
    assert "stolen" not in names


@pytest.mark.parametrize("scope", ["user"])
def test_non_project_scopes_keep_symlinked_entries(tmp_path, scope):
    cfg = tmp_path / "cfg" / "memory"
    cfg.mkdir(parents=True)
    real = tmp_path / "real.md"
    real.write_text(ENTRY.format(n="linked"))
    (cfg / "linked.md").symlink_to(real)
    ws = tmp_path / "ws"
    ws.mkdir()
    store = MemoryStore(_roots(ws, tmp_path))
    names = {e.name for e in store._entries_from_roots(store.roots)}
    assert "linked" in names


@pytest.mark.parametrize(
    "name", ["MEMORY.md", "note.md", ".memory.lock", ".MEMORY.md.memory.lock"]
)
def test_save_does_not_follow_a_link_out_of_the_project(tmp_path, name):
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    outside = tmp_path / "outside.md"
    outside.write_text(ENTRY.format(n="note"))
    (ws / "memory" / name).symlink_to("../../outside.md")
    store = MemoryStore(_roots(ws, tmp_path))
    with pytest.raises(ValueError, match="outside the project|must not be a symlink"):
        store.save("note", "new", "text")
    assert outside.read_text() == ENTRY.format(n="note")


def test_delete_does_not_follow_an_index_link_out_of_the_project(tmp_path):
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    entry = ws / "memory" / "note.md"
    entry.write_text(ENTRY.format(n="note"), encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("- [note](note.md)\n- kept\n", encoding="utf-8")
    (ws / "memory" / "MEMORY.md").symlink_to("../../outside.md")
    store = MemoryStore(_roots(ws, tmp_path))
    with pytest.raises(ValueError, match="outside the project"):
        store.delete(store.find_exact("note"))
    assert entry.exists()
    assert outside.read_text(encoding="utf-8") == "- [note](note.md)\n- kept\n"
    assert not list(tmp_path.glob(".outside*"))


def test_save_follows_an_index_link_inside_the_project(tmp_path):
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    (ws / "memory" / "MEMORY.md").symlink_to("../NOTES.md")
    MemoryStore(_roots(ws, tmp_path)).save("note", "new", "text")
    assert "[note](note.md)" in (ws / "NOTES.md").read_text()
