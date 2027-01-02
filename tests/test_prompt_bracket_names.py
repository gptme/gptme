"""Files and folders with brackets in their name, such as Next.js' ``[slug]``."""

from pathlib import Path

import pytest

from gptme.prompts import prompt_workspace

FILES = [
    "app/[slug]/page.tsx",
    "app/[slug]/layout.tsx",
    "app/[[...all]]/page.tsx",
    "app/s/page.tsx",
    "notes [old].md",
    "a.md",
    "b.md",
]


def _selected(
    workspace: Path, files: list[str], exclude: list[str] | None = None
) -> set[str]:
    for name in FILES:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    (workspace / "gptme.toml").write_text(
        f"[prompt]\nfiles = {files!r}\nexclude = {exclude or []!r}\n", encoding="utf-8"
    )
    messages = list(prompt_workspace(workspace, include_user_context=False))
    return {
        Path(str(f)).relative_to(workspace).as_posix()
        for m in messages
        for f in m.files
    }


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        # As before, a bracket is also a wildcard: [slug] matches the folder "s"
        ("app/[slug]/page.tsx", {"app/[slug]/page.tsx", "app/s/page.tsx"}),
        ("app/[[...all]]/page.tsx", {"app/[[...all]]/page.tsx"}),
        ("app/[slug]/layout.tsx", {"app/[slug]/layout.tsx"}),
        (
            "app/[slug]/*.tsx",
            {"app/[slug]/page.tsx", "app/[slug]/layout.tsx", "app/s/page.tsx"},
        ),
        ("notes [old].md", {"notes [old].md"}),
        ("[ab].md", {"a.md", "b.md"}),
    ],
)
def test_files_with_brackets_are_included(
    tmp_path: Path, entry: str, expected: set[str]
) -> None:
    assert _selected(tmp_path, [entry]) == expected


def test_absolute_entry_with_brackets(tmp_path: Path) -> None:
    entry = str(tmp_path / "app/[slug]/layout.tsx")
    assert _selected(tmp_path, [entry]) == {"app/[slug]/layout.tsx"}


@pytest.mark.parametrize(
    ("exclude", "left"),
    [
        ("app/[slug]/layout.tsx", {"app/[slug]/page.tsx"}),
        ("app/[slug]/*", set()),
        ("layout.tsx", {"app/[slug]/page.tsx"}),
    ],
)
def test_files_with_brackets_are_excluded(
    tmp_path: Path, exclude: str, left: set[str]
) -> None:
    files = ["app/?slug?/*.tsx"]  # finds them on master too
    assert _selected(tmp_path, files, [exclude]) == left


def test_exclude_by_a_name_with_brackets(tmp_path: Path) -> None:
    assert _selected(tmp_path, ["*.md"], ["notes [old].md"]) == {"a.md", "b.md"}
    assert _selected(tmp_path, ["*.md"], ["[ab].md"]) == {"notes [old].md"}


@pytest.mark.parametrize("folder", ["bob", "[bob]"])
def test_an_excluded_alias_is_no_evidence_of_a_loaded_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requires_symlinks: None,
    folder: str,
) -> None:
    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: tmp_path)
    workspace = tmp_path / "ws"
    agent = workspace / folder
    agent.mkdir(parents=True)
    (agent / "gptme.toml").write_text('[agent]\nname = "bob"\n', encoding="utf-8")
    (workspace / "rules.md").write_text("# rules\n", encoding="utf-8")
    (agent / "AGENTS.md").symlink_to(workspace / "rules.md")
    entry = f"{folder}/AGENTS.md"

    def roots(exclude: list[str]) -> list[str]:
        (workspace / "gptme.toml").write_text(
            f"[prompt]\nfiles = {['rules.md', entry]!r}\nexclude = {exclude!r}\n",
            encoding="utf-8",
        )
        messages = list(prompt_workspace(workspace, include_user_context=False))
        assert [f for m in messages for f in m.files] == [workspace / "rules.md"]
        return [
            root
            for m in messages
            for root in (m.metadata or {}).get("startup_agent_roots", [])
        ]

    assert roots([]) == [str(agent.resolve())]
    assert roots([entry]) == []
