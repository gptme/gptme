"""Loading a tool uses this run's provenance and keeps run-only selections local."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gptme.commands.base import CommandContext
from gptme.commands.llm import cmd_tools
from gptme.config import ChatConfig, get_config, setup_config_from_cli
from gptme.tools import clear_tools, get_tools, init_tools
from gptme.tools.base import ToolSpec


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("TOOL_ALLOWLIST", raising=False)
    monkeypatch.delenv("GPTME_TOOL_ALLOWLIST", raising=False)
    monkeypatch.setattr("gptme.commands.llm._replacement_prompt", lambda *a, **k: [])
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model",
        lambda: SimpleNamespace(full="mock/echo", provider="mock"),
    )
    previous = get_config().chat
    clear_tools()
    yield
    clear_tools()
    get_config().chat = previous


def start(
    tmp_path: Path,
    selection: str | None,
    *,
    interactive: bool = True,
    run_only: bool = False,
) -> ChatConfig:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    config = setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "logs",
        tool_allowlist=selection,
        interactive=interactive,
        tools_for_this_run=run_only,
    )
    assert config.chat is not None
    clear_tools()
    init_tools(config.chat.tools, interactive=interactive)
    return config.chat


def load(logdir: Path, name: str) -> None:
    manager = MagicMock(logdir=logdir, log=[])
    list(
        cmd_tools(
            CommandContext(
                manager=manager, args=["load", name], full_args=f"load {name}"
            )
        )
        or []
    )


@pytest.mark.parametrize(
    ("selection", "implicit"),
    [(None, True), ("+read", True), ("+wat*", False), ("+hint:events", False)],
)
def test_load_keeps_live_watch_provenance_after_saved_selection_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selection: str | None,
    implicit: bool,
) -> None:
    from gptme.tools import get_available_tools

    def available(*, include_mcp: bool = True) -> list[ToolSpec]:
        return [
            replace(tool, hints=tool.hints | {"events"})
            if tool.name == "watch"
            else tool
            for tool in get_available_tools(include_mcp=include_mcp)
        ]

    monkeypatch.setattr("gptme.tools.get_available_tools", available)
    chat = start(tmp_path, selection)
    if selection is not None:
        assert chat.implicit_watch is implicit
    logdir = tmp_path / "logs"
    # Another frontend can save settings while this run keeps its loaded tools.
    saved = ChatConfig.from_logdir(logdir)
    saved.tools = ["-watch"]
    saved.save()

    load(logdir, "clarify")
    saved = ChatConfig.from_logdir(logdir)
    assert saved.implicit_watch is implicit
    assert "watch" in (saved.tools or [])
    chat.save()
    assert ChatConfig.from_logdir(logdir).implicit_watch is implicit

    start(tmp_path, None, interactive=False)
    assert ("watch" in {t.name for t in get_tools()}) is (not implicit)


@pytest.mark.parametrize("direct", [False, True], ids=["cli-setup", "direct-init"])
@pytest.mark.parametrize(
    ("selection", "disk_selection", "explicit_complete"),
    [
        ("+comp*", "-watch", True),
        ("-watch", "+complete", False),
        ("shell,complete", "+complete", True),
        ("shell", "+complete", False),
        ("shell,complete", "shell", True),
        (None, "+complete", False),
    ],
)
def test_load_keeps_live_complete_choice_after_saved_selection_changes(
    tmp_path: Path,
    direct: bool,
    selection: str | None,
    disk_selection: str,
    explicit_complete: bool,
) -> None:
    logdir = tmp_path / "logs"
    if direct:
        chat = ChatConfig(
            _logdir=logdir,
            tools=selection.split(",") if selection else None,
            interactive=False,
        )
        chat.save()
        get_config().chat = chat
        init_tools(chat.tools)
    else:
        chat = start(tmp_path, selection, interactive=False)
    if (
        not direct
        or selection is None
        or selection.startswith(("+", "-"))
        or explicit_complete
    ):
        assert "complete" in {tool.name for tool in get_tools()}
    saved = ChatConfig.from_logdir(logdir)
    saved.tools = [disk_selection]
    saved.save()

    load(logdir, "clarify")
    assert ("complete" in (chat.tools or [])) is explicit_complete
    assert (
        "complete" in (ChatConfig.from_logdir(logdir).tools or [])
    ) is explicit_complete
    chat.save()
    start(tmp_path, None, interactive=True)
    assert ("complete" in {tool.name for tool in get_tools()}) is explicit_complete


def test_second_load_keeps_explicit_completion_choice(tmp_path: Path) -> None:
    chat = start(tmp_path, "shell", interactive=True)
    logdir = tmp_path / "logs"
    load(logdir, "complete")
    load(logdir, "clarify")
    assert "complete" in (chat.tools or [])
    chat.save()
    start(tmp_path, None, interactive=True)
    assert "complete" in {tool.name for tool in get_tools()}


def test_run_only_load_does_not_replace_a_saved_exclusion(tmp_path: Path) -> None:
    start(tmp_path, "-watch")
    chat = start(tmp_path, "+read", run_only=True)
    assert chat.implicit_watch
    logdir = tmp_path / "logs"

    load(logdir, "clarify")
    assert "clarify" in {tool.name for tool in get_tools()}
    assert chat.implicit_watch
    chat.save()
    assert ChatConfig.from_logdir(logdir).tools == ["-watch"]

    start(tmp_path, None, interactive=False)
    assert "watch" not in {tool.name for tool in get_tools()}


def test_load_after_direct_relative_initialization_keeps_implicit_watch(
    tmp_path: Path,
) -> None:
    logdir = tmp_path / "logs"
    ChatConfig(_logdir=logdir, tools=["+read"], interactive=True).save()
    chat = ChatConfig.from_logdir(logdir)
    get_config().chat = chat
    init_tools(chat.tools)
    assert "watch" in {tool.name for tool in get_tools()}
    saved = ChatConfig.from_logdir(logdir)
    saved.tools = ["-watch"]
    saved.save()

    load(logdir, "clarify")
    assert ChatConfig.from_logdir(logdir).implicit_watch
    chat.save()
    assert ChatConfig.from_logdir(logdir).implicit_watch


def test_load_without_live_config_resolves_provenance_without_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.tools import resolve_tool_allowlist_spec

    start(tmp_path, "+read")
    get_config().chat = None
    discoveries: list[bool] = []

    def resolve(
        spec: str,
        *,
        interactive: bool,
        include_mcp: bool = True,
        strict: bool = True,
    ) -> tuple[list[str], bool]:
        discoveries.append(include_mcp)
        return resolve_tool_allowlist_spec(
            spec, interactive=interactive, include_mcp=include_mcp, strict=strict
        )

    monkeypatch.setattr("gptme.tools.resolve_tool_allowlist_spec", resolve)
    load(tmp_path / "logs", "clarify")
    assert discoveries == [False]
    assert ChatConfig.from_logdir(tmp_path / "logs").implicit_watch


def test_recovering_a_plugin_in_a_run_only_selection_keeps_saved_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.plugins import registry
    from gptme.plugins.plugin import GptmePlugin

    recovered = False

    def initialize() -> ToolSpec:
        if not recovered:
            raise RuntimeError("temporarily unavailable")
        return flaky

    flaky = ToolSpec(name="flaky", desc="recovers during the run", init=initialize)
    monkeypatch.setattr(
        registry, "_all_plugins", [GptmePlugin(name="recovery", tools=[flaky])]
    )
    start(tmp_path, "read")
    chat = start(tmp_path, "read,flaky", run_only=True)
    assert {t.name for t in get_tools()} == {"read"}

    recovered = True
    load(tmp_path / "logs", "flaky")
    assert {t.name for t in get_tools()} == {"read", "flaky"}
    chat.save()
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["read"]
