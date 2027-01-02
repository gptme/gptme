"""Harness wrappers must retain provenance through the public save command."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main as util_main
from gptme.memory import MemoryRoot, MemoryStore
from gptme.memory.schema import parse_entry


@pytest.mark.parametrize("scope", ["agent", "user"])
@pytest.mark.parametrize("managed", [False, True])
def test_scoped_save_json_reports_written_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, managed: bool
) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "memory").mkdir(parents=True)
    agent = tmp_path / "agent"
    (agent / "memory").mkdir(parents=True)
    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    monkeypatch.setenv("GPTME_WORKSPACE", str(workspace))
    monkeypatch.setenv("GPTME_AGENT_WORKSPACE", str(agent))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = MemoryStore.from_workspace()
    project_path = store.save(
        "shared-policy",
        "Project policy",
        "Project body",
        scope="project",
        metadata={"originSessionId": "project-origin"},
    )
    path = store.save(
        "shared-policy",
        "Original broader policy",
        scope=scope,
        title="Curated broader policy",
        metadata={"source": "operator"},
    )
    if managed:
        (path.parent / ".memory-index.json").write_text(
            json.dumps({"version": 1, "budget": 1000, "selected": [path.name]})
        )
    project_before = {p.name: p.read_bytes() for p in project_path.parent.iterdir()}

    result = CliRunner().invoke(
        util_main,
        [
            "memory",
            "save",
            "shared-policy",
            "Updated broader policy",
            "--scope",
            scope,
            "--type",
            "feedback",
            "--metadata",
            '{"originSessionId":"broader-origin"}',
            "--json",
        ],
        input="Updated broader body",
    )

    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    written = parse_entry(path, scope=scope, strict=True)
    assert receipt == written.to_dict()
    assert receipt["description"] == "Updated broader policy"
    assert receipt["metadata"] == {
        "source": "operator",
        "originSessionId": "broader-origin",
    }
    assert receipt["title"] == "Curated broader policy"
    assert written.body.strip() == "Updated broader body"
    assert {
        p.name: p.read_bytes() for p in project_path.parent.iterdir()
    } == project_before
    if managed:
        assert store.check_index(scope=scope)


def test_cli_metadata_preserves_other_fields_and_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path))
    store = MemoryStore([MemoryRoot("explicit", tmp_path)])
    store.save(
        "kept", "Original", title="Curated label", metadata={"source": "operator"}
    )
    policy = tmp_path / ".memory-index.json"
    policy.write_text(
        json.dumps({"version": 1, "budget": 1000, "selected": ["kept.md"]})
    )
    before_policy = policy.read_bytes()
    result = CliRunner().invoke(
        util_main,
        [
            "memory",
            "save",
            "kept",
            "Updated",
            "--scope",
            "explicit",
            "--type",
            "feedback",
            "--metadata",
            '{"originSessionId":"session-123","node_type":"memory"}',
        ],
        input="Body with provenance",
    )
    assert result.exit_code == 0, result.output
    entry = store.get("kept")
    assert entry is not None
    assert entry.metadata["source"] == "operator"
    assert entry.metadata["originSessionId"] == "session-123"
    assert entry.title == "Curated label"
    assert entry.type == "feedback"
    assert entry.body.strip() == "Body with provenance"
    assert policy.read_bytes() == before_policy
    assert store.check_index()


@pytest.mark.parametrize("metadata", ["[]", "null", '"text"', "123", "{broken"])
def test_invalid_metadata_does_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: str
) -> None:
    root = tmp_path / "new-root"
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(root))
    result = CliRunner().invoke(
        util_main,
        ["memory", "save", "entry", "Description", "--metadata", metadata],
        input="Body",
    )
    assert result.exit_code != 0
    assert "--metadata" in result.output and "JSON object" in result.output
    assert not root.exists()


def test_metadata_cannot_override_canonical_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path))
    store = MemoryStore([MemoryRoot("explicit", tmp_path)])
    path = store.save("kept", "Original", type="feedback")
    before = path.read_bytes()
    result = CliRunner().invoke(
        util_main,
        [
            "memory",
            "save",
            "kept",
            "Changed",
            "--type",
            "feedback",
            "--metadata",
            '{"type":"project"}',
        ],
        input="Changed body",
    )
    assert result.exit_code != 0
    assert "--type" in result.output
    assert path.read_bytes() == before


def test_save_over_malformed_existing_entry_shows_friendly_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI must not traceback when the existing entry has malformed YAML frontmatter.

    store.save() calls parse_entry(..., strict=True) on the existing path and
    raises MemoryFrontmatterError (a MemoryParseError subclass, not ValueError).
    Without the fix, the CLI's except clause silently misses it and the process
    exits with a raw traceback.
    """
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path))
    broken = tmp_path / "broken-entry.md"
    broken.write_text(
        "---\nname: broken-entry\ntype: [invalid yaml: unclosed\n---\n\nBody.\n"
    )
    result = CliRunner().invoke(
        util_main,
        ["memory", "save", "broken-entry", "New description"],
        input="New body",
    )
    assert result.exit_code != 0
    # Must be a friendly error message, not a raw Python traceback
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "MemoryFrontmatterError" not in (result.output or "")
    assert "Traceback" not in (result.output or "")


@pytest.mark.parametrize("stdin", ["", "\n", " \t\n"])
def test_save_without_body_keeps_existing_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdin: str
) -> None:
    """Rewording a description must not erase the stored body (#5895)."""
    store = MemoryStore([MemoryRoot("project", tmp_path / "memory")])
    monkeypatch.setattr("gptme.cli.cmd_memory._store", lambda: store)
    path = store.save(
        "release-rule", "Release rule", "line one\nline two\n", scope="project"
    )
    before = parse_entry(path, scope="project").body

    result = CliRunner().invoke(
        util_main,
        ["memory", "save", "release-rule", "Reworded", "--scope", "project"],
        input=stdin,
    )

    assert result.exit_code == 0, result.output
    entry = parse_entry(path, scope="project")
    assert entry.description == "Reworded"
    assert entry.body == before


def test_save_with_empty_body_file_clears_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicitly supplied empty body is still a replacement."""
    store = MemoryStore([MemoryRoot("project", tmp_path / "memory")])
    monkeypatch.setattr("gptme.cli.cmd_memory._store", lambda: store)
    path = store.save("release-rule", "Release rule", "old body", scope="project")
    empty = tmp_path / "empty.md"
    empty.write_text("")

    result = CliRunner().invoke(
        util_main,
        ["memory", "save", "release-rule", "Reworded", "--scope", "project"]
        + ["--body-file", str(empty)],
    )

    assert result.exit_code == 0, result.output
    assert parse_entry(path, scope="project").body.strip() == ""


def test_save_body_file_non_utf8_reports_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-UTF-8 --body-file should print an Error and exit 1 instead of a traceback."""
    store = MemoryStore([MemoryRoot("project", tmp_path / "memory")])
    monkeypatch.setattr("gptme.cli.cmd_memory._store", lambda: store)
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\xff\xfe")

    result = CliRunner().invoke(
        util_main,
        ["memory", "save", "bad-body", "desc", "--scope", "project"]
        + ["--body-file", str(bad)],
    )

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Error:" in result.output
