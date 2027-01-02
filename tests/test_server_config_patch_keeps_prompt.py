"""Config PATCH keeps the prompt choices a conversation was started with."""

from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("flask", reason="install server extras (-E server)")

from flask.testing import FlaskClient  # fmt: skip

from gptme.commands.resume_prompt import ResumePromptArgs, stamp_prompt_args
from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.profiles import get_profile
from gptme.prompts import get_prompt
from gptme.prompts.workspace import has_no_workspace, mark_no_workspace
from gptme.server import api_v2

pytestmark = [pytest.mark.timeout(15)]

PIRATE = "You are a pirate."
RULES = "Unique workspace rules"


@pytest.fixture(autouse=True)
def _no_chat_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "false")


def _create(client: FlaskClient, workspace: Path, chat=None, **body) -> str:
    cid = f"test-patch-keeps-{uuid4().hex}"
    chat = {"workspace": str(workspace), "tools": [], **(chat or {})}
    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "config": {"chat": chat},
            **body,
        },
    )
    assert response.status_code == 200, response.get_json()
    return cid


def _patch(client: FlaskClient, cid: str, chat: dict) -> None:
    response = client.patch(f"/api/v2/conversations/{cid}/config", json={"chat": chat})
    assert response.status_code == 200, response.get_json()


def _messages(cid: str) -> list:
    with LogManager.load(cid, lock=True) as manager:
        return list(manager.log.messages)


def _system_text(cid: str) -> str:
    return "\n".join(m.content for m in _messages(cid) if m.role == "system")


def _restart_like_cli(cid: str, args: ResumePromptArgs) -> None:
    """Give the conversation the startup prompt the CLI writes for ``args``."""
    with LogManager.load(cid, lock=True) as manager:
        prompt = get_prompt(
            [],
            prompt=args.system_prompt or "full",
            workspace=manager.workspace,
            context_mode=args.context_mode,
            context_include=args.context_include,
        )
        if args.context_include == []:
            prompt = mark_no_workspace(prompt)
        rest = [m for m in manager.log.messages if m.role != "system"]
        manager.log = manager.log.replace(
            messages=[*stamp_prompt_args(prompt, args), *rest]
        )
        manager.write()


def test_rename_leaves_the_log_alone(client: FlaskClient, tmp_path: Path) -> None:
    cid = _create(client, tmp_path)
    before = _messages(cid)
    # A rebuild would pick this up.
    (tmp_path / "AGENTS.md").write_text(RULES, encoding="utf-8")

    _patch(client, cid, {"name": "New title"})
    assert _messages(cid) == before

    # The web UI's settings form sends every value back.
    config = client.get(f"/api/v2/conversations/{cid}/config").get_json()
    _patch(client, cid, {**config["chat"], "name": "Newer title"})
    assert _messages(cid) == before


@pytest.mark.parametrize(
    "change", [{"name": "New title"}, {"interactive": False}], ids=["rename", "rebuild"]
)
def test_patch_keeps_api_prompt(
    client: FlaskClient, tmp_path: Path, change: dict
) -> None:
    cid = _create(client, tmp_path, prompt=PIRATE)
    for _ in range(2):  # the rebuilt prompt must carry the choice on
        _patch(client, cid, change)
        assert _messages(cid)[0].content.startswith(PIRATE)
        change = {"interactive": True} if "interactive" in change else change


def test_empty_patch_rebuilds_the_prompt(client: FlaskClient, tmp_path: Path) -> None:
    cid = _create(client, tmp_path, prompt=PIRATE)
    (tmp_path / "AGENTS.md").write_text(RULES, encoding="utf-8")
    _patch(client, cid, {})
    assert _messages(cid)[0].content.startswith(PIRATE)
    assert RULES in _system_text(cid)


def test_rebuild_keeps_cli_choices(client: FlaskClient, tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text(RULES, encoding="utf-8")
    cid = _create(client, tmp_path)
    assert RULES in _system_text(cid)
    _restart_like_cli(cid, ResumePromptArgs(PIRATE, "selective", []))
    assert RULES not in _system_text(cid)

    _patch(client, cid, {"interactive": False})
    messages = _messages(cid)
    assert messages[0].content.startswith(PIRATE)
    assert RULES not in _system_text(cid)
    assert has_no_workspace(messages)


@pytest.mark.parametrize(
    "change",
    [
        {"name": "Renamed"},
        {"model": "openai/gpt-4o"},
        {"tools": ["shell"]},
        {"interactive": False},
    ],
    ids=["rename", "model", "tools", "interactive"],
)
@pytest.mark.parametrize("prompt", [None, "full"])
def test_full_config_echo_keeps_cli_choices(
    client: FlaskClient, tmp_path: Path, change: dict, prompt: str | None
) -> None:
    (tmp_path / "AGENTS.md").write_text(RULES, encoding="utf-8")
    options = {"prompt": prompt} if prompt is not None else {}
    cid = _create(client, tmp_path, **options)
    _restart_like_cli(cid, ResumePromptArgs(PIRATE, "selective", []))
    before = _messages(cid)

    config = client.get(f"/api/v2/conversations/{cid}/config").get_json()
    # Schema-based clients may materialize an omitted nullable field as null.
    config["chat"]["prompt"] = prompt
    config["chat"].update(change)
    response = client.patch(f"/api/v2/conversations/{cid}/config", json=config)
    assert response.status_code == 200, response.get_json()
    if "name" in change:
        assert _messages(cid) == before
    for update in ({"interactive": False}, {"interactive": True}):
        _patch(client, cid, update)
        messages = _messages(cid)
        assert messages[0].content.startswith(PIRATE)
        assert RULES not in _system_text(cid)
        assert has_no_workspace(messages)
        assert [m.content for m in messages if m.role == "user"] == ["hi"]


@pytest.mark.parametrize(
    ("initial_prompt", "prompt"), [(None, "short"), ("full", "short"), ("full", None)]
)
def test_explicit_prompt_patch_supersedes_cli_system(
    client: FlaskClient, tmp_path: Path, initial_prompt: str | None, prompt: str | None
) -> None:
    (tmp_path / "AGENTS.md").write_text(RULES, encoding="utf-8")
    # Null resets a persisted selection; echoing an already-null value does not.
    options = {"prompt": initial_prompt} if initial_prompt is not None else {}
    cid = _create(client, tmp_path, **options)
    _restart_like_cli(cid, ResumePromptArgs(PIRATE, "selective", []))

    _patch(client, cid, {"prompt": prompt})
    for change in ({"interactive": False}, {"interactive": True}):
        messages = _messages(cid)
        assert PIRATE not in messages[0].content
        expected = (
            "You help users with programming tasks"
            if prompt == "short"
            else "You are designed to help users with programming tasks"
        )
        assert expected in messages[0].content
        assert RULES not in _system_text(cid)
        assert has_no_workspace(messages)
        _patch(client, cid, change)


@pytest.mark.parametrize("command", ["model", "tools"])
@pytest.mark.parametrize("prompt", [PIRATE, "short", ""])
def test_runtime_command_keeps_api_prompt(
    client: FlaskClient, tmp_path: Path, command: str, prompt: str
) -> None:
    from gptme.commands.base import CommandContext
    from gptme.commands.llm import cmd_model, cmd_tools
    from gptme.commands.resume_prompt import saved_prompt_args
    from gptme.tools import clear_tools, init_tools

    cid = _create(
        client, tmp_path, {"tools": ["save"], "model": "mock/echo"}, prompt=prompt
    )
    clear_tools()
    init_tools(["save"])
    args = ["mock/static"] if command == "model" else ["load", "shell"]
    with LogManager.load(cid, lock=True) as manager:
        ctx = CommandContext(args=args, full_args=" ".join(args), manager=manager)
        generated = list(cmd_model(ctx) if command == "model" else cmd_tools(ctx))
        assert generated
        content = "\n".join(m.content for m in generated)
        if prompt == PIRATE:
            assert generated[0].content.startswith(PIRATE)
        elif prompt == "short":
            assert "You help users with programming tasks" in content
        else:
            assert "You are gptme" not in content
        assert "You are designed to help users with programming tasks" not in content
        # A persisted HTTP selection must not become a synthetic CLI override.
        assert saved_prompt_args(generated).system_prompt is None
        for message in generated:
            manager.append(message)

    assert ChatConfig.from_logdir(api_v2.get_logs_dir() / cid).prompt == prompt


def test_rebuild_keeps_agent_profile(client: FlaskClient, tmp_path: Path) -> None:
    profile = get_profile("explorer")
    assert profile and profile.system_prompt
    cid = _create(client, tmp_path, {"agent_profile": "explorer"})
    assert _system_text(cid).count(profile.system_prompt) == 1

    _patch(client, cid, {"interactive": False})
    assert _system_text(cid).count(profile.system_prompt) == 1


def test_setting_an_effort_leaves_the_log_alone(
    client: FlaskClient, tmp_path: Path
) -> None:
    cid = _create(client, tmp_path, {"model": "anthropic/claude-sonnet-5-5"})
    before = _messages(cid)
    (tmp_path / "AGENTS.md").write_text(RULES, encoding="utf-8")
    _patch(client, cid, {"reasoning_effort": "high"})
    assert _messages(cid) == before


@pytest.mark.parametrize("step", ["rebuild", "write"])
def test_failed_patch_does_not_save_the_change(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    """Otherwise the retry sees no change and leaves the old prompt in place."""
    cid = _create(client, tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError(f"{step} failed")

    with monkeypatch.context() as patched:
        if step == "rebuild":
            patched.setattr(api_v2, "get_prompt", fail)
        else:
            patched.setattr(LogManager, "write", fail)
        response = client.patch(
            f"/api/v2/conversations/{cid}/config",
            json={"chat": {"system_prompt": PIRATE}},
        )
        assert response.status_code == 500
    logdir = api_v2.get_logs_dir() / cid
    assert ChatConfig.from_logdir(logdir).system_prompt is None

    _patch(client, cid, {"system_prompt": PIRATE})
    assert PIRATE in _system_text(cid)
