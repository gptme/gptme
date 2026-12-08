"""Tests for the optional, read-only gptodo task source (gptme/server/gptodo_api.py)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)
pytest.importorskip("gptodo", reason="gptodo not installed (optional task source)")

from typing import TYPE_CHECKING

from gptme.server.gptodo_api import canonical_workspace, classify

if TYPE_CHECKING:
    from pathlib import Path


def _task(directory: Path, name: str, state: str, body: str = "", **meta) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["---", f"state: {state}", "created: 2026-12-01T00:00:00"]
    for key, value in meta.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"- {v}" for v in value)
        else:
            lines.append(f"{key}: {value}")
    lines += ["---", "", body or f"# {name}", ""]
    path = directory / f"{name}.md"
    path.write_text("\n".join(lines))
    return path


def _snapshot(root: Path) -> dict[str, tuple[bytes | None, int]]:
    return {
        str(p.relative_to(root)): (
            p.read_bytes() if p.is_file() else None,
            p.stat().st_mtime_ns,
        )
        for p in sorted(root.rglob("*"))
    }


@pytest.fixture
def mock_auth():
    import gptme.server.auth as auth_mod

    original = auth_mod._auth_enabled
    auth_mod._auth_enabled = False
    yield
    auth_mod._auth_enabled = original


@pytest.fixture
def plugin_config():
    """Mutable ``[plugin.gptodo]`` config used by the adapter."""
    cfg: dict = {}
    with patch("gptme.server.gptodo_api._plugin_config", side_effect=lambda: cfg):
        yield cfg


@pytest.fixture
def client(mock_auth, plugin_config):
    import flask

    from gptme.server.gptodo_api import gptodo_api

    app = flask.Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(gptodo_api)
    return app.test_client()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A task-only workspace: a local tasks/ dir and no sessions at all."""
    ws = tmp_path / "project"
    tasks = ws / "tasks"
    _task(tasks, "ship-it", "active", next_action="Open the PR")
    _task(tasks, "write-docs", "todo", tracking_issue="https://github.com/o/r/issues/1")
    _task(tasks, "follow-up", "todo", depends=["write-docs"])
    _task(tasks, "await-review", "waiting", waiting_for="maintainer review")
    _task(tasks, "old", "done")
    _task(tasks, "idea", "someday")
    return ws


def _get(client, url: str, **params):
    resp = client.get(url, query_string=params)
    return resp.status_code, resp.get_json()


@pytest.mark.parametrize("route", ["status", "tasks", "task"])
def test_openapi_documents_json_responses(client, project, route):
    from gptme.server import gptodo_api as adapter
    from gptme.server.openapi_docs import generate_openapi_spec

    with client.application.app_context():
        spec = generate_openapi_spec()
    response = spec["paths"][f"/api/v2/gptodo/{route}"]["get"]["responses"]["200"]
    assert set(response["content"]) == {"application/json"}
    schema = response["content"]["application/json"]["schema"]
    model_name = schema["$ref"].rsplit("/", 1)[-1]
    assert model_name in spec["components"]["schemas"]

    def assert_no_const(value):
        if isinstance(value, dict):
            assert "const" not in value, "OpenAPI 3.0 does not support const"
            for nested in value.values():
                assert_no_const(nested)
        elif isinstance(value, list):
            for nested in value:
                assert_no_const(nested)

    for name, component in spec["components"]["schemas"].items():
        if name.startswith("Gptodo"):
            assert_no_const(component)
    model = getattr(adapter, model_name)
    params = {"workspace": str(project), "key": "project:ship-it"}
    code, data = _get(client, f"/api/v2/gptodo/{route}", **params)
    assert code == 200
    model.model_validate(data)
    with patch(
        "gptme.server.gptodo_api.gptodo_availability",
        return_value=(False, "gptodo is not installed"),
    ):
        code, data = _get(client, f"/api/v2/gptodo/{route}", **params)
    assert code == 200
    model.model_validate(data)


# ── classification ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("state", "ready", "waiting", "bucket"),
    [
        ("active", True, False, "active"),
        ("active", False, False, "blocked"),
        ("todo", True, False, "ready"),
        ("backlog", True, False, "ready"),
        ("todo", False, False, "blocked"),
        ("todo", False, True, "waiting"),
        ("waiting", False, True, "waiting"),
        ("ready_for_review", True, False, "review"),
        ("someday", True, False, "backlog"),
        ("done", True, False, "closed"),
        ("cancelled", False, False, "closed"),
    ],
)
def test_classify(state, ready, waiting, bucket):
    assert classify(state, ready, waiting) == bucket


# ── availability / configuration states ─────────────────────────────


def test_unavailable_is_distinct_from_empty(client, project):
    with patch(
        "gptme.server.gptodo_api.gptodo_availability",
        return_value=(False, "gptodo is not installed"),
    ):
        _, status = _get(client, "/api/v2/gptodo/status")
        _, tasks = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert status["available"] is False
    assert "not installed" in status["reason"]
    assert tasks == {
        "available": False,
        "reason": "gptodo is not installed",
        "state": "unavailable",
    }


def test_unconfigured_workspace_without_tasks_dir(client, tmp_path):
    ws = tmp_path / "no-tasks-here"
    ws.mkdir()
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert code == 200
    assert data["available"] is True
    assert data["state"] == "unconfigured"
    assert data["stores"] == []
    assert data["tasks"] == []


def test_empty_store(client, tmp_path):
    ws = tmp_path / "ws"
    (ws / "tasks").mkdir(parents=True)
    _, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert data["state"] == "empty"
    assert data["stores"][0]["status"] == "ok"
    assert data["stores"][0]["count"] == 0


def test_missing_configured_store_is_an_error_not_empty(
    client, tmp_path, plugin_config
):
    ws = tmp_path / "ws"
    ws.mkdir()
    plugin_config["workspaces"] = {str(ws): {"agent": str(tmp_path / "nope")}}
    _, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert data["state"] == "error"
    assert data["mapping_source"] == "config"
    assert data["stores"][0]["status"] == "missing"


def test_empty_healthy_store_with_missing_store_is_error(
    client, tmp_path, plugin_config
):
    ws = tmp_path / "ws"
    (ws / "tasks").mkdir(parents=True)
    plugin_config["workspaces"] = {
        str(ws): {"local": str(ws / "tasks"), "central": str(tmp_path / "missing")}
    }
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert code == 200
    assert data["state"] == "error"
    assert data["tasks"] == []


def test_non_string_title_does_not_break_listing(client, project):
    _task(project / "tasks", "odd-title", "todo", title="!!set {a: null}")
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert len(data["tasks"]) == 7
    task = next(t for t in data["tasks"] if t["id"] == "odd-title")
    assert isinstance(task["title"], str)


def test_unserializable_metadata_is_isolated(client, project):
    _task(project / "tasks", "bad-parent", "todo", parent="!!set {a: null}")
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert len(data["tasks"]) == 6
    assert data["stores"][0]["load_errors"][0]["path"].endswith("bad-parent.md")


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf"])
def test_nonfinite_metadata_is_isolated(client, project, value):
    _task(project / "tasks", "bad-parent", "todo", parent=value)
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert len(data["tasks"]) == 6
    assert data["stores"][0]["load_errors"][0]["path"].endswith("bad-parent.md")


def test_failed_task_details_report_error_not_missing(client, project):
    _task(project / "tasks", "bad", "todo", depends=["prep"])
    _task(project / "tasks" / "archive", "prep", "done", depends=[7])
    code, data = _get(
        client, "/api/v2/gptodo/task", workspace=str(project), key="project:bad"
    )
    assert code == 500
    assert data["error"]


def test_released_machine_wait_is_ready(client, project):
    _task(
        project / "tasks", "released", "waiting", wait_kind="machine", wait="2000-01-01"
    )
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    released = next(t for t in data["tasks"] if t["id"] == "released")
    assert released["ready"] is True
    assert released["bucket"] == "ready"
    assert data["overview"]["ready"] == 2


def test_malformed_dependency_does_not_hide_healthy_store(
    client, project, tmp_path, plugin_config
):
    broken = tmp_path / "broken"
    _task(broken, "bad", "todo", depends=[7])
    plugin_config["workspaces"] = {
        str(project): {"healthy": str(project / "tasks"), "broken": str(broken)}
    }
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert data["state"] == "ok"
    assert {s["name"]: s["status"] for s in data["stores"]} == {
        "healthy": "ok",
        "broken": "error",
    }
    assert len(data["tasks"]) == 6
    code, detail = _get(
        client, "/api/v2/gptodo/task", workspace=str(project), key="healthy:ship-it"
    )
    assert code == 200
    assert detail["body"]


@pytest.mark.parametrize("excluded", ["missing", "malformed"])
def test_cross_store_dependency_on_excluded_store(
    client, project, tmp_path, plugin_config, excluded
):
    broken = tmp_path / "broken"
    if excluded == "malformed":
        _task(broken, "prep", "todo", depends=[7])
    _task(project / "tasks", "ship", "todo", depends=["broken:prep"])
    plugin_config["workspaces"] = {
        str(project): {"healthy": str(project / "tasks"), "broken": str(broken)}
    }
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert data["state"] == "ok"
    assert len(data["tasks"]) == 7
    ship = next(t for t in data["tasks"] if t["id"] == "ship")
    assert ship["ready"] is False
    assert ship["blocking_reasons"]
    code, detail = _get(
        client, "/api/v2/gptodo/task", workspace=str(project), key="healthy:ship-it"
    )
    assert code == 200
    assert detail["body"]


def test_malformed_archived_dependency_does_not_hide_other_tasks(client, project):
    _task(project / "tasks", "bad", "todo", depends=["prep"])
    _task(project / "tasks" / "archive", "prep", "done", depends=[7])
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert data["state"] == "ok"
    assert "project:ship-it" in {t["key"] for t in data["tasks"]}
    assert "project:bad" not in {t["key"] for t in data["tasks"]}
    assert data["stores"][0]["load_errors"][0]["path"].endswith("bad.md")
    assert data["stores"][0]["count"] == len(data["tasks"]) == 6
    code, detail = _get(
        client, "/api/v2/gptodo/task", workspace=str(project), key="project:ship-it"
    )
    assert code == 200
    assert detail["body"]


@pytest.mark.parametrize("failure", ["parse", "serialize"])
def test_only_failed_tasks_are_error_not_empty(client, tmp_path, failure):
    ws = tmp_path / "ws"
    tasks = ws / "tasks"
    if failure == "serialize":
        _task(tasks, "bad", "todo", depends=["prep"])
        _task(tasks / "archive", "prep", "done", depends=[7])
    else:
        tasks.mkdir(parents=True)
        (tasks / "bad.md").write_text("---\nstate: [unclosed\n---\n")
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert code == 200
    assert data["tasks"] == []
    assert data["stores"][0]["count"] == 0
    assert data["stores"][0]["load_errors"]
    assert data["state"] == "error"


def test_colon_workspace_archived_dependency(client, tmp_path):
    ws = tmp_path / "a:b"
    _task(ws / "tasks", "ship", "todo", depends=["prep"])
    _task(ws / "tasks" / "archive", "prep", "done")
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert code == 200
    assert data["tasks"][0]["key"] == "a_b:ship"
    assert data["tasks"][0]["ready"] is True


def test_unreadable_directory_is_not_empty(client, tmp_path):
    ws = tmp_path / "ws"
    store = ws / "tasks"
    store.mkdir(parents=True)
    store.chmod(0o111)
    try:
        try:
            list(store.iterdir())
        except PermissionError:
            pass
        else:
            pytest.skip("Process can enumerate execute-only directories")
        code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
        assert code == 200
        assert data["state"] == "error"
        assert data["stores"][0]["status"] == "error"
    finally:
        store.chmod(0o700)


def test_unparseable_task_is_reported(client, tmp_path):
    ws = tmp_path / "ws"
    tasks = ws / "tasks"
    _task(tasks, "good", "todo")
    (tasks / "broken.md").write_text("---\nstate: [unclosed\n---\n")
    _, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert data["state"] == "ok"
    assert [t["id"] for t in data["tasks"]] == ["good"]
    errors = data["stores"][0]["load_errors"]
    assert len(errors) == 1 and errors[0]["path"].endswith("broken.md")


@pytest.mark.parametrize("configured", [False, True])
def test_inaccessible_store_path_is_isolated(
    client, project, tmp_path, plugin_config, configured
):
    parent = tmp_path / "private"
    store = parent / "tasks"
    _task(store, "secret", "todo")
    if configured:
        plugin_config["workspaces"] = {
            str(project): {"healthy": str(project / "tasks"), "private": str(store)}
        }
        workspace = project
    else:
        workspace = parent
    parent.chmod(0)
    try:
        try:
            store.stat()
        except PermissionError:
            pass
        else:
            pytest.skip("Process can traverse inaccessible directories")
        code, status = _get(client, "/api/v2/gptodo/status")
        assert code == 200
        if configured:
            private = next(
                s for s in status["workspaces"][0]["stores"] if s["name"] == "private"
            )
            assert private["status"] == "error"
            assert private["error"]
        code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(workspace))
        assert code == 200
        assert data["state"] == ("ok" if configured else "error")
        failed = next(s for s in data["stores"] if s["status"] == "error")
        assert failed["error"]
        if configured:
            assert len(data["tasks"]) == 6
            code, detail = _get(
                client,
                "/api/v2/gptodo/task",
                workspace=str(project),
                key="healthy:ship-it",
            )
            assert code == 200
            assert detail["body"]
    finally:
        parent.chmod(0o700)


@pytest.mark.parametrize("route", ["tasks", "task"])
def test_unknown_home_user_is_bad_request(client, route):
    code, data = _get(
        client,
        f"/api/v2/gptodo/{route}",
        workspace="~gptme_nonexistent_user_5711/project",
        key="project:ship-it",
    )
    assert code == 400
    assert "absolute" in data["error"]


@pytest.mark.parametrize("invalid", ["workspace", "store"])
def test_unknown_home_user_in_config_is_isolated(
    client, project, plugin_config, invalid, caplog
):
    mappings = {str(project): {"healthy": str(project / "tasks")}}
    bad = "~gptme_nonexistent_user_5711/project"
    if invalid == "workspace":
        mappings[bad] = {"bad": "tasks"}
    else:
        mappings[str(project)]["bad"] = bad
    plugin_config["workspaces"] = mappings
    code, _ = _get(client, "/api/v2/gptodo/status")
    assert code == 200
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert len(data["tasks"]) == 6
    assert "Invalid gptodo" in caplog.text


@pytest.mark.parametrize("workspace", ["", "relative/path"])
def test_workspace_must_be_absolute(client, workspace):
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=workspace)
    assert code == 400
    assert "absolute" in data["error"]


# ── real Markdown tasks / overview ──────────────────────────────────


def test_task_only_workspace_overview(client, project):
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
    assert code == 200
    assert data["state"] == "ok"
    assert data["workspace"] == canonical_workspace(project)
    assert data["mapping_source"] == "workspace"
    by_id = {t["id"]: t for t in data["tasks"]}
    assert {k: v["bucket"] for k, v in by_id.items()} == {
        "ship-it": "active",
        "write-docs": "ready",
        "follow-up": "blocked",
        "await-review": "waiting",
        "old": "closed",
        "idea": "backlog",
    }
    assert data["overview"] == {
        "active": 1,
        "ready": 1,
        "waiting": 1,
        "blocked": 1,
        "review": 0,
        "backlog": 1,
        "closed": 1,
    }
    follow_up = by_id["follow-up"]
    assert follow_up["ready"] is False
    assert follow_up["blocking_reasons"] == ["Blocked by: project:write-docs (todo)"]
    assert by_id["ship-it"]["next_action"] == "Open the PR"
    assert by_id["write-docs"]["tracking_issue"] == "https://github.com/o/r/issues/1"
    assert by_id["await-review"]["waiting_for"] == "maintainer review"
    assert all(t["key"] == f"project:{t['id']}" for t in data["tasks"])


def test_task_details_include_markdown(client, project):
    _task(
        project / "tasks",
        "ship-it",
        "active",
        body="# Ship it\n\n- [x] code\n- [ ] review\n",
    )
    code, data = _get(
        client, "/api/v2/gptodo/task", workspace=str(project), key="project:ship-it"
    )
    assert code == 200
    assert data["key"] == "project:ship-it"
    assert data["body"].startswith("# Ship it")
    assert data["subtasks"] == {"completed": 1, "total": 2, "skipped": 0}


@pytest.mark.parametrize("key", ["project:nope", "other:ship-it", "project:../x"])
def test_task_details_only_address_workspace_tasks(client, project, key):
    code, _ = _get(client, "/api/v2/gptodo/task", workspace=str(project), key=key)
    assert code == 404


# ── explicit mapping / central stores / duplicates ──────────────────


def test_central_store_mapping_and_duplicate_names(client, tmp_path, plugin_config):
    ws = tmp_path / "code" / "gptme"
    ws.mkdir(parents=True)
    project_store = tmp_path / "project-tasks"
    agent_store = tmp_path / "agent-brain" / "tasks"
    _task(project_store, "release", "todo")
    _task(project_store, "prep", "done")
    _task(project_store, "publish", "todo", depends=["prep"])
    # Same name in a central agent store; its plain dep resolves in its own store.
    _task(agent_store, "release", "todo", depends=["prep"])
    _task(agent_store, "prep", "active")
    plugin_config["workspaces"] = {
        str(ws): {"gptme": str(project_store), "bob": str(agent_store)}
    }

    _, status = _get(client, "/api/v2/gptodo/status")
    assert status["available"] is True
    assert status["read_only"] is True
    assert [w["workspace"] for w in status["workspaces"]] == [canonical_workspace(ws)]
    assert {s["name"] for s in status["workspaces"][0]["stores"]} == {"gptme", "bob"}

    _, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert data["mapping_source"] == "config"
    by_key = {t["key"]: t for t in data["tasks"]}
    assert set(by_key) == {
        "gptme:release",
        "gptme:prep",
        "gptme:publish",
        "bob:release",
        "bob:prep",
    }
    assert by_key["gptme:release"]["bucket"] == "ready"
    assert by_key["gptme:publish"]["bucket"] == "ready"  # gptme:prep is done
    assert by_key["bob:release"]["bucket"] == "blocked"  # bob:prep is active
    assert {s["name"]: s["count"] for s in data["stores"]} == {"gptme": 3, "bob": 2}

    _, detail = _get(
        client, "/api/v2/gptodo/task", workspace=str(ws), key="bob:release"
    )
    assert detail["store"] == "bob"
    assert detail["path"] == str(agent_store / "release.md")


@pytest.mark.parametrize("directory", ["tasks", "../central"])
def test_relative_store_paths_use_workspace(
    client, tmp_path, plugin_config, monkeypatch, directory
):
    ws = tmp_path / "project"
    ws.mkdir()
    store = (ws / directory).resolve()
    _task(store, "correct", "todo")
    launch = tmp_path / "unrelated" / "launch"
    launch.mkdir(parents=True)
    _task(launch / directory, "wrong", "todo")
    plugin_config["workspaces"] = {str(ws): {"s": directory}}
    monkeypatch.chdir(launch)

    code, status = _get(client, "/api/v2/gptodo/status")
    assert code == 200
    assert status["workspaces"][0]["stores"][0]["path"] == str(store)
    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
    assert code == 200
    assert [t["key"] for t in data["tasks"]] == ["s:correct"]
    code, detail = _get(
        client, "/api/v2/gptodo/task", workspace=str(ws), key="s:correct"
    )
    assert code == 200
    assert detail["path"] == str(store / "correct.md")


def test_workspace_switching_is_isolated(client, tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    _task(a / "tasks", "only-in-a", "todo")
    _task(b / "tasks", "only-in-b", "todo")
    _, da = _get(client, "/api/v2/gptodo/tasks", workspace=str(a))
    _, db = _get(client, "/api/v2/gptodo/tasks", workspace=str(b))
    assert [t["id"] for t in da["tasks"]] == ["only-in-a"]
    assert [t["id"] for t in db["tasks"]] == ["only-in-b"]
    code, _ = _get(client, "/api/v2/gptodo/task", workspace=str(b), key="a:only-in-a")
    assert code == 404


def test_symlinked_workspace_is_canonicalized(client, tmp_path, plugin_config):
    real = tmp_path / "real"
    real.mkdir()
    store = tmp_path / "store"
    _task(store, "t", "todo")
    link = tmp_path / "link"
    link.symlink_to(real)
    plugin_config["workspaces"] = {str(link): {"s": str(store)}}
    _, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(real))
    assert data["workspace"] == str(real.resolve())
    assert [t["key"] for t in data["tasks"]] == ["s:t"]


def test_canonical_workspace_collision_warns(client, tmp_path, plugin_config, caplog):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    first = tmp_path / "first-store"
    second = tmp_path / "second-store"
    _task(first, "first", "todo")
    _task(second, "second", "todo")
    plugin_config["workspaces"] = {
        str(real): {"first": str(first)},
        str(link): {"second": str(second)},
    }

    code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(real))
    assert code == 200
    assert [t["key"] for t in data["tasks"]] == ["second:second"]
    assert "Duplicate canonical gptodo workspace" in caplog.text
    assert str(real.resolve()) in caplog.text


# ── read-only guarantee ─────────────────────────────────────────────


def test_snapshot_detects_empty_directory_creation(tmp_path):
    before = _snapshot(tmp_path)
    (tmp_path / "unexpected-empty-directory").mkdir()
    assert _snapshot(tmp_path) != before


def test_reads_do_not_mutate_or_create_files(client, project, tmp_path, plugin_config):
    central = tmp_path / "central"
    _task(central, "agent-task", "todo", depends=["missing-dep"])
    plugin_config["workspaces"] = {str(project): {"project": str(project / "tasks")}}
    other = tmp_path / "other"
    other.mkdir()
    plugin_config["workspaces"][str(other)] = {"central": str(central)}

    before = _snapshot(tmp_path)
    code, _ = _get(client, "/api/v2/gptodo/status")
    assert code == 200
    for ws in (project, other):
        code, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(ws))
        assert code == 200
        assert data["tasks"]
        for task in data["tasks"]:
            code, detail = _get(
                client, "/api/v2/gptodo/task", workspace=str(ws), key=task["key"]
            )
            assert code == 200
            assert detail["body"]
    assert _snapshot(tmp_path) == before


def test_unparseable_task_details_report_error_not_missing(client, tmp_path):
    """A task whose file fails to parse is a load error, not a missing task."""
    ws = tmp_path / "ws"
    tasks = ws / "tasks"
    _task(tasks, "good", "todo")
    (tasks / "broken.md").write_text("---\nstate: [unclosed\n---\n")
    code, data = _get(client, "/api/v2/gptodo/task", workspace=str(ws), key="ws:broken")
    assert code == 500
    assert "not found" not in data["error"]
    code, _ = _get(client, "/api/v2/gptodo/task", workspace=str(ws), key="ws:absent")
    assert code == 404


@pytest.mark.parametrize("failure", ["malformed", "missing", "unreadable"])
def test_failed_store_details_report_error_not_missing(
    client, project, tmp_path, plugin_config, failure
):
    broken = tmp_path / "broken"
    if failure != "missing":
        _task(broken, "bad", "todo", depends=[7] if failure == "malformed" else [])
    plugin_config["workspaces"] = {
        str(project): {"healthy": str(project / "tasks"), "broken": str(broken)}
    }
    if failure == "unreadable":
        broken.chmod(0o111)
    try:
        if failure == "unreadable":
            try:
                list(broken.iterdir())
            except PermissionError:
                pass
            else:
                pytest.skip("Process can enumerate execute-only directories")
        code, listing = _get(client, "/api/v2/gptodo/tasks", workspace=str(project))
        assert code == 200
        store = next(s for s in listing["stores"] if s["name"] == "broken")
        assert store["status"] == ("missing" if failure == "missing" else "error")
        assert store["error"]
        code, detail = _get(
            client, "/api/v2/gptodo/task", workspace=str(project), key="broken:bad"
        )
        assert code == 500
        assert detail["error"] == f"Error loading gptodo task: {store['error']}"
        for key in ("healthy:absent", "broken-other:bad", "unknown:bad"):
            code, _ = _get(
                client, "/api/v2/gptodo/task", workspace=str(project), key=key
            )
            assert code == 404
    finally:
        if failure == "unreadable":
            broken.chmod(0o700)


def test_workspace_path_whitespace_is_not_stripped(client, tmp_path):
    """`<ws>%20` names its own directory, not the unspaced sibling."""
    _task(tmp_path / "proj" / "tasks", "plain", "todo")
    _task(tmp_path / "proj " / "tasks", "spaced", "todo")
    _, data = _get(client, "/api/v2/gptodo/tasks", workspace=str(tmp_path / "proj "))
    assert [t["id"] for t in data["tasks"]] == ["spaced"]
