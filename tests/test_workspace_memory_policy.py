"""Policy-aware layered prompt loading, including legacy root compatibility."""

import json
import re
from pathlib import Path
from typing import IO, Any
from unittest.mock import patch

import pytest

from gptme.memory import MemoryRoot, MemoryStore
from gptme.memory.policy import POLICY_FILENAME
from gptme.prompts.workspace import prompt_workspace


@pytest.fixture(autouse=True)
def _isolate_memory_prompt_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GPTME_MEMORY_PROMPT_BUDGET", raising=False)


def _entry(root: Path, name: str) -> None:
    (root / f"{name}.md").write_text(
        f"---\nname: {name}\ndescription: About {name}\ntype: feedback\n---\n"
        f"Remember {name}.\n",
        encoding="utf-8",
    )


def _policy(root: Path, selected: list[str], budget: int = 2048) -> None:
    (root / POLICY_FILENAME).write_text(
        json.dumps({"version": 1, "budget": budget, "selected": selected}),
        encoding="utf-8",
    )


def _memory_message(
    workspace: Path, roots: list[MemoryRoot], budget: int = 65536
) -> str:
    with (
        patch("gptme.prompts.workspace.resolve_roots", return_value=roots),
        patch("gptme.prompts.workspace.get_config") as config,
        patch("gptme.prompts.workspace.get_project_config", return_value=None),
        patch("gptme.prompts.workspace.get_tree_output", return_value=None),
        patch("gptme.prompts.workspace._get_git_status", return_value=None),
        patch("gptme.prompts.workspace.find_agent_files_in_tree", return_value=[]),
        patch("gptme.prompts.workspace._MEMORY_BUDGET_BYTES", budget),
    ):
        config.return_value.user = None
        messages = list(
            prompt_workspace(
                workspace=workspace,
                include_user_context=True,
                include_context_cmd=False,
            )
        )
    memories = [
        m.content for m in messages if m.content.startswith("## Persistent Memory")
    ]
    return memories[0] if memories else ""


def _memory_content(
    workspace: Path, roots: list[MemoryRoot], budget: int = 65536
) -> str:
    """The memory text alone; folder names are not part of the budget."""
    message = _memory_message(workspace, roots, budget)
    content = message.split("):\n\n", 1)[1] if message else ""
    return re.sub(r"^From `.*`, scope: \w+:\n\n", "", content, flags=re.MULTILINE)


def test_each_memory_list_names_its_scope(tmp_path: Path) -> None:
    """A correction must reach the scope the memory came from (#7665)."""
    roots = [MemoryRoot(s, tmp_path / s) for s in ("project", "cc", "user")]
    for root in roots:
        root.path.mkdir()
    MemoryStore(roots).save("build", "Uses make", scope="project")
    MemoryStore(roots).save("diet", "Vegetarian", scope="user")

    message = _memory_message(tmp_path, roots)
    project, user = message.split("From `")[1:]
    assert project.startswith(f"{roots[0].path}`, scope: project:\n")
    assert "build.md" in project
    assert user.startswith(f"{roots[2].path}`, scope: user:\n")
    assert "diet.md" in user
    # a folder without memories is not offered
    assert "scope: cc" not in message

    message = _memory_message(tmp_path, roots[1:])
    assert f"(from `{roots[2].path}`, scope: user):" in message


@pytest.mark.parametrize("managed", [False, True])
def test_resaved_superseded_memory_stays_out_of_startup(
    tmp_path: Path, managed: bool
) -> None:
    root = tmp_path / "memory"
    roots = [MemoryRoot("project", root)]
    store = MemoryStore(roots)
    store.save("old", "Obsolete advice", "Original body")
    store.save("replacement", "Current advice", "Replacement body")
    store.save("living", "Living control")
    if managed:
        _policy(root, ["old.md", "living.md"])
        store.write_index()
    store.supersede("old", "replacement")
    assert "(old.md)" not in _memory_content(tmp_path, roots)
    index = root / "MEMORY.md"
    if not managed:
        index.write_text(index.read_text() + "\nKeep this compatibility prose.\n")

    store.save("old", "Annotated obsolete advice", "Annotated retired body")
    store.save("living", "Updated living advice")

    content = _memory_content(tmp_path, roots)
    assert "(old.md)" not in content
    assert "(replacement.md)" in content
    assert "Updated living advice" in content
    if managed:
        assert store.check_index()
        assert len(index.read_bytes()) <= 2048
    else:
        assert "Keep this compatibility prose." in content
    retired = store.get("old")
    replacement = store.get("replacement")
    assert retired is not None and replacement is not None
    assert retired.status == "superseded"
    assert retired.superseded_by == "replacement"
    assert retired.body.strip() == "Annotated retired body"
    assert replacement.supersedes == ["old"]


def test_prompt_uses_stored_selection_without_hiding_recall(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    root.mkdir()
    _entry(root, "selected")
    _entry(root, "recall-only")
    _policy(root, ["selected.md"])
    (root / "MEMORY.md").write_text("stale-index", encoding="utf-8")
    roots = [MemoryRoot("project", root)]

    content = _memory_content(tmp_path, roots)

    assert "selected.md" in content
    assert "recall-only" not in content
    assert "stale-index" not in content
    assert {entry.name for entry in MemoryStore(roots).entries()} == {
        "selected",
        "recall-only",
    }


@pytest.mark.parametrize(
    "policy_case",
    ["empty", "missing", "malformed", "overflow", "unreadable", "symlink", "dangling"],
)
def test_policy_never_falls_back_and_healthy_roots_survive(
    tmp_path: Path, policy_case: str
) -> None:
    before, target, after = [tmp_path / name for name in ("before", "target", "after")]
    for root in (before, target, after):
        root.mkdir()
    _entry(before, "healthy-before")
    _entry(after, "healthy-after")
    (target / "MEMORY.md").write_text("stale-index", encoding="utf-8")
    if policy_case == "empty":
        _policy(target, [])
    elif policy_case == "missing":
        _policy(target, ["missing.md"])
    elif policy_case == "malformed":
        (target / POLICY_FILENAME).write_text("{broken", encoding="utf-8")
    elif policy_case == "overflow":
        _entry(target, "selected")
        _policy(target, ["selected.md"], budget=1)
    elif policy_case == "unreadable":
        (target / POLICY_FILENAME).mkdir()
    else:
        _entry(target, "selected")
        policy_target = tmp_path / "outside-policy.json"
        if policy_case == "symlink":
            policy_target.write_text(
                json.dumps({"version": 1, "budget": 2048, "selected": ["selected.md"]}),
                encoding="utf-8",
            )
        (target / POLICY_FILENAME).symlink_to(policy_target)

    content = _memory_content(
        tmp_path,
        [
            MemoryRoot("project", before),
            MemoryRoot("cc", target),
            MemoryRoot("user", after),
        ],
    )

    assert "healthy-before.md" in content
    assert "healthy-after.md" in content
    assert "stale-index" not in content
    assert "selected.md" not in content


def test_policy_over_shared_budget_skips_only_that_root(tmp_path: Path) -> None:
    target, healthy = tmp_path / "target", tmp_path / "healthy"
    target.mkdir()
    healthy.mkdir()
    _entry(target, "too-big")
    _policy(target, ["too-big.md"])
    (target / "MEMORY.md").write_text("stale-index", encoding="utf-8")
    (healthy / "MEMORY.md").write_text("healthy", encoding="utf-8")

    content = _memory_content(
        tmp_path, [MemoryRoot("project", target), MemoryRoot("cc", healthy)], budget=10
    )

    assert content == "healthy"


def test_legacy_reads_and_separators_obey_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "MEMORY.md").write_text("12345", encoding="utf-8")
    (second / "MEMORY.md").write_text("é" * 100000, encoding="utf-8")
    read_sizes: list[int] = []
    original_open = Path.open

    def recording_open(path: Path, *args: Any, **kwargs: Any) -> IO[Any]:
        file = original_open(path, *args, **kwargs)
        if path.name != "MEMORY.md" or not args or args[0] != "rb":
            return file
        original_read = file.read

        def recording_read(size: int = -1) -> bytes:
            read_sizes.append(size)
            return original_read(size)

        file.read = recording_read
        return file

    monkeypatch.setattr(Path, "open", recording_open)
    content = _memory_content(
        tmp_path,
        [MemoryRoot("project", first), MemoryRoot("cc", second)],
        budget=10,
    )

    assert content == "12345\n\né"
    assert len(content.encode("utf-8")) <= 10
    # The first root may read at most the full shared budget. The second must
    # receive only the three bytes left after the first root and separator.
    assert read_sizes == [10, 3]


def test_legacy_read_charges_raw_bytes_after_incomplete_utf8(
    tmp_path: Path,
) -> None:
    first, second, third = [tmp_path / name for name in ("first", "second", "third")]
    for root in (first, second, third):
        root.mkdir()
    (first / "MEMORY.md").write_text("12345", encoding="utf-8")
    (second / "MEMORY.md").write_text("ééé", encoding="utf-8")
    (third / "MEMORY.md").write_text("must-not-fit", encoding="utf-8")

    content = _memory_content(
        tmp_path,
        [
            MemoryRoot("project", first),
            MemoryRoot("cc", second),
            MemoryRoot("user", third),
        ],
        budget=12,
    )

    assert content == "12345\n\néé"
    assert "must-not-fit" not in content


def test_legacy_only_root_rejects_symlinked_index(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    root.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("must-not-load", encoding="utf-8")
    (root / "MEMORY.md").symlink_to(outside)

    content = _memory_content(tmp_path, [MemoryRoot("cc", root)])

    assert content == ""


def _three_entry_root(tmp_path: Path) -> list[MemoryRoot]:
    root = tmp_path / "memory"
    roots = [MemoryRoot("project", root)]
    store = MemoryStore(roots)
    for name in ("alpha", "beta", "gamma"):
        store.save(name, f"About {name} " + "x" * 200)
    return roots


def test_memory_prompt_budget_env_zero_disables_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _three_entry_root(tmp_path)
    assert "(alpha.md)" in _memory_content(tmp_path, roots)
    monkeypatch.setenv("GPTME_MEMORY_PROMPT_BUDGET", "0")
    assert _memory_content(tmp_path, roots) == ""


def test_memory_prompt_budget_env_lowers_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _three_entry_root(tmp_path)
    full = _memory_content(tmp_path, roots)
    monkeypatch.setenv("GPTME_MEMORY_PROMPT_BUDGET", "300")
    capped = _memory_content(tmp_path, roots)
    assert capped and len(capped.encode()) <= 300 < len(full.encode())


@pytest.mark.parametrize("value", ["300", "2048"])
def test_memory_prompt_budget_env_preserves_atomic_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    roots = _three_entry_root(tmp_path)
    root = roots[0].path
    _policy(root, ["alpha.md", "beta.md", "gamma.md"])
    store = MemoryStore(roots)
    store.write_index()
    original_index = (root / "MEMORY.md").read_bytes()
    original_policy = (root / POLICY_FILENAME).read_bytes()
    healthy = tmp_path / "healthy"
    healthy.mkdir()
    (healthy / "MEMORY.md").write_text("healthy", encoding="utf-8")
    roots.append(MemoryRoot("cc", healthy))

    monkeypatch.setenv("GPTME_MEMORY_PROMPT_BUDGET", value)
    content = _memory_content(tmp_path, roots)

    if value == "300":
        # Required selections are not silently trimmed to the session cap.
        assert content == "healthy"
    else:
        assert all(f"({name}.md)" in content for name in ("alpha", "beta", "gamma"))
        assert content.endswith("healthy")
    assert len(content.encode()) <= int(value)
    assert (root / "MEMORY.md").read_bytes() == original_index
    assert (root / POLICY_FILENAME).read_bytes() == original_policy
    assert {entry.name for entry in store.entries()} == {"alpha", "beta", "gamma"}


@pytest.mark.parametrize("value", ["-1", "lots", "999999999"])
def test_memory_prompt_budget_env_never_raises_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    # Invalid values keep the default; a huge value is clamped to the built-in cap.
    roots = _three_entry_root(tmp_path)
    baseline = _memory_content(tmp_path, roots, budget=300)
    monkeypatch.setenv("GPTME_MEMORY_PROMPT_BUDGET", value)
    assert _memory_content(tmp_path, roots, budget=300) == baseline
