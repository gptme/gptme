"""Ownership checks for workspace discovery and conversation checkout boundaries."""

from pathlib import Path

import pytest

from gptme.prompts import get_prompt
from gptme.tools import init_tools


@pytest.fixture(autouse=True)
def init() -> None:
    init_tools()


@pytest.mark.parametrize("recorded_checkout", [False, True])
def test_foreign_instruction_discovery_avoids_redundant_ownership_scans(
    foreign_checkout: tuple[Path, dict[Path, int]],
    monkeypatch: pytest.MonkeyPatch,
    recorded_checkout: bool,
) -> None:
    from gptme.prompts import workspace

    checkout, owners = foreign_checkout
    ancestor = checkout / "pkg" / "src"
    deep = ancestor.joinpath(*(f"level-{i}" for i in range(16)))
    deep.mkdir(parents=True)
    foreign_rules = [deep / "AGENTS.md", deep / "CLAUDE.md"]
    root_rules = deep / "GEMINI.md"
    for rules in foreign_rules:
        rules.write_text(rules.name)
        owners[rules] = 1000
    root_rules.write_text("Root's rules")
    owners[root_rules] = 0

    boundary = workspace._trusted_checkout(checkout) if recorded_checkout else None
    if recorded_checkout:
        assert boundary is not None

    def discover() -> list[Path]:
        if recorded_checkout:
            return workspace.find_agent_files_in_tree(deep, checkout=boundary)
        return workspace.find_agent_files_in_tree(deep, vouching_workspace=checkout)

    original_owner = workspace._file_owner_uid
    ancestor_checks = 0

    def count_owner(path: Path, *, follow_symlinks: bool = True) -> int | None:
        nonlocal ancestor_checks
        if path == ancestor:
            ancestor_checks += 1
        return original_owner(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(workspace, "_file_owner_uid", count_owner)
    assert discover() == [
        checkout / "pkg" / "AGENTS.md",
        *foreign_rules,
        root_rules,
    ]
    assert ancestor_checks == len(foreign_rules)

    # A subsequent walk must still check whether the checkout owner owns the path.
    owners[ancestor] = 1001
    assert discover() == [
        checkout / "pkg" / "AGENTS.md",
        root_rules,
    ]


def test_removing_git_mid_session_does_not_widen_trust(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    from contextvars import Context

    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.logmanager import Log

    outer, _ = foreign_checkout
    (outer / "AGENTS.md").write_text("outer rules")
    nested = outer / "vendor" / "nested"
    (nested / ".git").mkdir(parents=True)
    first = Log(Context().run(get_prompt, [], prompt="short", workspace=nested))
    assert all("outer rules" not in msg.content for msg in first)
    (nested / ".git").rmdir()
    assert not list(on_cwd_changed(first, nested, str(nested), str(outer), None))


def test_second_session_does_not_widen_the_first_ones_trust(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    from contextvars import Context

    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.logmanager import Log

    outer, _ = foreign_checkout
    (outer / "AGENTS.md").write_text("outer rules")
    nested = outer / "vendor" / "nested"
    (nested / ".git").mkdir(parents=True)
    first = Log(Context().run(get_prompt, [], prompt="short", workspace=nested))
    (nested / ".git").rmdir()

    second = Context().run(get_prompt, [], prompt="short", workspace=nested)
    assert any("outer rules" in msg.content for msg in second)
    assert not list(on_cwd_changed(first, nested, str(nested), str(outer), None))
    rebuilt = Context().run(
        get_prompt, [], prompt="short", workspace=nested, previous_messages=first
    )
    assert all("outer rules" not in msg.content for msg in rebuilt)
    assert not list(on_cwd_changed(Log(rebuilt), nested, str(nested), str(outer), None))


def test_new_conversation_uses_current_checkout_root(
    foreign_checkout: tuple[Path, dict[Path, int]], tmp_path: Path
) -> None:
    from contextvars import Context

    from gptme.hooks.agents_md_inject import on_cwd_changed
    from gptme.hooks.tool_target_instructions import on_tool_execute_post
    from gptme.hooks.types import ToolExecutePostData
    from gptme.logmanager import LogManager
    from gptme.tools import ToolUse

    outer, _ = foreign_checkout
    (outer / "AGENTS.md").write_text("outer rules")
    nested = outer / "vendor" / "nested"
    (nested / ".git").mkdir(parents=True)
    (nested / "AGENTS.md").write_text("nested rules")

    for name in ("first", "second"):
        if name == "second":
            (nested / ".git").rmdir()
        messages = Context().run(
            get_prompt, [], prompt="short", workspace=nested, interactive=False
        )
        manager = LogManager.load(tmp_path / name, initial_msgs=messages, create=True)
        manager.write()

    first = LogManager.load(tmp_path / "first").log
    second = LogManager.load(tmp_path / "second").log
    assert any("nested rules" in msg.content for msg in first)
    assert all("outer rules" not in msg.content for msg in first)
    assert any("nested rules" in msg.content for msg in second)
    assert any("outer rules" in msg.content for msg in second), (
        "new conversation did not load the outer checkout's instructions"
    )

    sibling = outer / "pkg"
    for log, expected in ((first, False), (second, True)):
        cwd_messages = Context().run(
            list, on_cwd_changed(log, nested, str(nested), str(sibling), None)
        )
        use = ToolUse("read", [], None, kwargs={"path": str(sibling / "main.py")})
        tool_data = ToolExecutePostData(log=log, workspace=nested, tool_use=use)
        tool_messages = Context().run(list, on_tool_execute_post(tool_data))
        for injected in (cwd_messages, tool_messages):
            assert (
                any("pkg rules" in getattr(msg, "content", "") for msg in injected)
                is expected
            )


def test_legacy_prompt_rebuild_records_checkout_for_later_hooks(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    from contextvars import Context

    from gptme.hooks.agents_md_inject import _session_checkout
    from gptme.logmanager import Log
    from gptme.message import Message

    checkout, _ = foreign_checkout
    project = checkout / "pkg"
    original = [Message("system", "Legacy prompt", pinned=True), Message("user", "Hi")]
    rebuilt = Context().run(
        get_prompt,
        [],
        prompt="short",
        workspace=project,
        previous_messages=original,
        prompt_generation="legacy-rebuild",
    )

    assert any("pkg rules" in message.content for message in rebuilt)
    history = Log(original + rebuilt)
    assert _session_checkout(history, project) == (checkout, 1000)
    next_prompt = Context().run(
        get_prompt, [], prompt="short", workspace=project, previous_messages=history
    )
    assert next_prompt[0].metadata is not None
    assert next_prompt[0].metadata["checkout_trust"] == {
        str(project): {"root": str(checkout), "owner": 1000}
    }


def test_empty_recorded_snapshot_is_not_a_legacy_log(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    from contextvars import Context

    from gptme.message import Message

    checkout, _ = foreign_checkout
    project = checkout / "pkg"
    rebuilt = Context().run(
        get_prompt,
        [],
        prompt="short",
        workspace=project,
        previous_messages=[
            Message("system", "Pinned", metadata={"checkout_trust": {}})
        ],
    )

    assert all("pkg rules" not in message.content for message in rebuilt)
    assert rebuilt[0].metadata is not None
    assert rebuilt[0].metadata["checkout_trust"] == {}


@pytest.mark.parametrize("setting", ["workspace", "agent"])
def test_config_patch_records_explicit_checkout_selection(
    foreign_checkout: tuple[Path, dict[Path, int]],
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    from gptme.hooks.agents_md_inject import _session_checkout
    from gptme.logmanager import LogManager
    from gptme.prompts.workspace import _recorded_checkout_trust

    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    _, owners = foreign_checkout
    conversation = f"checkout-selection-{setting}"
    url = f"/api/v2/conversations/{conversation}"
    assert client.put(url, json={"prompt": "Initial prompt"}).status_code == 200
    baseline = _recorded_checkout_trust(LogManager.load(conversation, lock=False).log)
    assert baseline is not None

    project = logs / conversation / "new-project"
    (project / ".git").mkdir(parents=True)
    owners[project] = 1000
    (project / "AGENTS.md").write_text("Newly selected project rules")
    response = client.patch(f"{url}/config", json={"chat": {setting: str(project)}})
    assert response.status_code == 200, response.get_json()
    reloaded = LogManager.load(conversation, lock=False).log
    assert any("Newly selected project rules" in msg.content for msg in reloaded)
    assert _session_checkout(reloaded, project) == (project, 1000)
    recorded = _recorded_checkout_trust(reloaded)
    assert recorded is not None
    assert all(recorded[key] == value for key, value in baseline.items())
    assert recorded[str(project)] == {"root": str(project), "owner": 1000}


def test_foreign_parent_git_root_does_not_supply_project_prompt(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    """A parent git root owned by another user must not set base_prompt/prompt."""
    from gptme.prompts.templates import _get_project_dir, prompt_gptme
    from gptme.util.workspace import workspace_scope

    parent, owners = foreign_checkout
    owners[parent] = 0
    (parent / "gptme.toml").write_text('base_prompt = "FOREIGN_BASE_PROMPT"\n')
    child = parent / "victim-work"
    child.mkdir()
    owners[child] = 1000

    with workspace_scope(child):
        assert _get_project_dir() is None
        text = "\n".join(m.content for m in prompt_gptme(interactive=False))
    assert "FOREIGN_BASE_PROMPT" not in text


def test_own_parent_git_root_still_supplies_project_prompt(
    foreign_checkout: tuple[Path, dict[Path, int]],
) -> None:
    from gptme.prompts.templates import _get_project_dir
    from gptme.util.workspace import workspace_scope

    parent, _ = foreign_checkout
    child = parent / "pkg"
    with workspace_scope(child):
        assert _get_project_dir() == parent


@pytest.mark.parametrize("name", ["gptme.toml", ".github/gptme.toml"])
def test_config_planted_in_a_shared_git_root_does_not_supply_project_prompt(
    foreign_checkout: tuple[Path, dict[Path, int]], tmp_path: Path, name: str
) -> None:
    """Root works below ``/tmp``; another user adds ``.git`` and a config there."""
    from gptme.prompts.templates import _get_project_dir, prompt_gptme
    from gptme.util.workspace import workspace_scope

    _, owners = foreign_checkout
    shared = tmp_path / "shared"
    child = shared / "work"
    child.mkdir(parents=True)
    planted = shared / name
    for path in (shared / ".git", planted.parent):
        path.mkdir(exist_ok=True)
    planted.write_text('base_prompt = "PLANTED_BASE_PROMPT"\n')
    owners[planted.resolve()] = 2000

    with workspace_scope(child):
        assert _get_project_dir() is None
        text = "\n".join(m.content for m in prompt_gptme(interactive=False))
    assert "PLANTED_BASE_PROMPT" not in text

    owners[planted.resolve()] = 0
    with workspace_scope(child):
        assert _get_project_dir() == shared
