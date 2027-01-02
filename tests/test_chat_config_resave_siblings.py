"""Every ChatConfig.save() reached after a lenient from_logdir read must not
delete saved values the reader dropped (gptme/gptme#6307 sibling sites).

Each test seeds config.toml with one value the lenient reader drops, runs one
real save site, then asserts every seeded value survives except the key(s) the
operation intentionally changes. No LLM calls (naming and step threads mocked).
"""

import errno
import json
import os
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest
import tomllib

from gptme.config import ChatConfig

ROW = {"role": "user", "content": "hello", "timestamp": "2026-01-01T00:00:00"}

# id -> (extra [chat] lines, extra trailing TOML). A value of None for the
# workspace means "use the real tmp workspace".
SEEDS = {
    # dropped only by the #6307 lenient retry (on master these make the read fail)
    "legacy-type": ('temperature = "0.7"\n', ""),
    "unresolvable-workspace": ('workspace = "~nouser_zz/x"\n', ""),
    "newer-enum-effort": ('reasoning_effort = "ultra"\n', ""),
    # dropped/normalised by from_logdir on master already
    "newer-tool-format": ('tool_format = "json"\n', ""),
    "unknown-approval-policy": ('approval_policy = "always"\n', ""),
    "malformed-env-entry": ("", '[env]\nGOOD = "1"\nBAD = [1, 2]\n'),
    "unknown-section": ("", "[future]\nx = 1\n"),
    # control: unknown [chat] keys are already preserved by save()
    "unknown-chat-key": ("future_key = 1\n", ""),
}


def _seed_bytes(ws: Path, seed: str, named: bool = True) -> bytes:
    chat_extra, tail = SEEDS[seed]
    lines = ["[chat]", 'model = "openai/gpt-4o"']
    if named:
        lines.append('name = "orig"')
    if "workspace =" not in chat_extra:
        lines.append(f'workspace = "{ws}"')
    return ("\n".join(lines) + "\n" + chat_extra + tail).encode()


def _flatten(d: dict) -> dict:
    return {
        (s, k): v for s, t in d.items() if isinstance(t, dict) for k, v in t.items()
    }


# Non-scalar [env] entries are scrubbed on save on purpose: they are invisible
# to the API/UI, so a preserved one could never be removed.
SCRUBBED = {("env", "BAD")}


def assert_survives(cfg: Path, seeded: bytes, intended: set):
    before = _flatten(tomllib.loads(seeded.decode()))
    after = _flatten(tomllib.loads(cfg.read_text(encoding="utf-8")))
    lost = {
        f"{s}.{k}": (v, after.get((s, k), "<deleted>"))
        for (s, k), v in before.items()
        if (s, k) not in intended
        and after.get((s, k), "<deleted>") != v
        and not ((s, k) in SCRUBBED and (s, k) not in after)
    }
    assert not lost, f"save() lost/rewrote seeded values: {lost}"


@pytest.fixture(autouse=True)
def isolate(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local/share"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local/state"))
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    for k in list(os.environ):
        if k.endswith("_API_KEY") or k in (
            "MODEL",
            "GPTME_MODEL",
            "TOOL_FORMAT",
            "GPTME_TOOL_FORMAT",
            "TOOL_ALLOWLIST",
            "GPTME_TOOL_ALLOWLIST",
        ):
            monkeypatch.delenv(k, raising=False)
    import gptme.config as config_module
    import gptme.config.user as user_module
    from gptme.config.core import _config_var

    cfg = home / ".config" / "gptme" / "config.toml"
    monkeypatch.setattr(user_module, "config_path", str(cfg))
    monkeypatch.setattr(config_module, "config_path", str(cfg))
    token = _config_var.set(None)
    cwd = os.getcwd()
    try:
        yield
    finally:
        _config_var.reset(token)
        os.chdir(cwd)


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    (tmp_path / "logs").mkdir()
    return tmp_path / "logs"


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    w.mkdir()
    return w


def _mkconv(logs: Path, raw: bytes, cid: str = "c") -> Path:
    d = logs / cid
    d.mkdir(parents=True, exist_ok=True)
    # Mirror what save() publishes for an external workspace: logdir/workspace
    # symlink. (Without it, PATCH infers workspace=logdir; see report, side note.)
    ws = tomllib.loads(raw.decode())["chat"].get("workspace", "")
    link = d / "workspace"
    if ws.startswith("/") and Path(ws).is_dir():
        if link.is_symlink() or link.exists():
            link.unlink() if link.is_symlink() else link.rmdir()
        link.symlink_to(ws, target_is_directory=True)
    if not (d / "conversation.jsonl").exists():
        (d / "conversation.jsonl").write_text(json.dumps(ROW) + "\n")
    (d / "config.toml").write_bytes(raw)
    return d


@pytest.fixture
def client(logs):
    pytest.importorskip("flask")
    from gptme.server.app import create_app

    with create_app().test_client() as c:
        yield c


@pytest.fixture(autouse=True)
def saves(monkeypatch):
    """Logdirs whose ChatConfig.save() completed, so a site that raises or
    returns an error before saving cannot pass as "preserved"."""
    done: list[Path] = []
    original = ChatConfig.save

    def spy(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        done.append(Path(self._logdir).resolve())
        return result

    monkeypatch.setattr(ChatConfig, "save", spy)
    return done


def assert_reached(reached: bool, d: Path):
    """A site may skip its write only when the seeded config is unreadable here
    (the lenient-retry seeds: a degraded read refuses to save). Any other skipped
    write would let the survival check pass without exercising the save."""
    if reached:
        return
    # The lenient retry (gptme/gptme#6307) reads these seeds as degraded configs,
    # and a degraded config refuses to save rather than rewrite the file; the
    # survival check below still proves the bytes were left intact.
    assert ChatConfig.from_logdir(d)._degraded


def assert_saved(saves: list[Path], d: Path):
    assert_reached(d.resolve() in saves, d)


def _run(fn):
    """Run a save site; a refusal (exception) is fine, data loss is not."""
    try:
        r = fn()
    except Exception as e:
        print(f"OUTCOME raised {type(e).__name__}: {str(e)[:90]}")
        return e
    status = getattr(r, "status_code", None)
    print(f"OUTCOME ok{'' if status is None else f' HTTP {status}'}")
    return None


P = pytest.mark.parametrize("seed", list(SEEDS))


# --- CLI ---------------------------------------------------------------------


@P
def test_cli_resume(seed, logs, ws, saves):
    """gptme --resume / --name <existing>: cli_setup.py persist_chat.save()."""
    from gptme.config import setup_config_from_cli

    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(
        lambda: setup_config_from_cli(
            workspace=ws, logdir=d, interactive=False, no_confirm=True
        )
    )
    assert_saved(saves, d)
    assert_survives(d / "config.toml", raw, set())


@pytest.mark.parametrize("interactive", [True, False])
@pytest.mark.parametrize("default_format", ["markdown", "xml"])
@pytest.mark.parametrize("explicit_format", [None, "markdown", "xml"])
def test_cli_resume_then_auto_naming_preserves_unknown_format(
    logs, ws, monkeypatch, interactive, default_format, explicit_format
):
    """The CLI passes the resumed runtime config to auto-naming, not a fresh read."""
    from gptme.config import get_config, setup_config_from_cli
    from gptme.message import Message
    from gptme.util import auto_naming

    monkeypatch.setenv("GPTME_TOOL_FORMAT", default_format)
    raw = _seed_bytes(ws, "newer-tool-format", named=False)
    d = _mkconv(logs, raw)
    config = setup_config_from_cli(
        workspace=ws,
        logdir=d,
        interactive=interactive,
        no_confirm=not interactive,
        tool_format=explicit_format,
    )
    chat = get_config().chat
    assert chat is config.chat and chat is not None
    assert chat.tool_format == (explicit_format or default_format)
    expected = explicit_format or "json"
    assert (
        tomllib.loads((d / "config.toml").read_text())["chat"]["tool_format"]
        == expected
    )

    with patch.object(auto_naming, "auto_generate_display_name", return_value="auto"):
        assert (
            auto_naming.try_auto_name(
                chat,
                [Message("user", "hi"), Message("assistant", "hello")],
                "openai/gpt-4o",
            )
            == "auto"
        )
    saved = tomllib.loads((d / "config.toml").read_text())["chat"]
    assert saved["name"] == "auto"
    assert saved["tool_format"] == expected

    # A subsequent intentional change retires preservation; reverting or clearing
    # after that must still work on the same long-lived config object.
    changed: Literal["xml", "markdown"] = (
        "xml" if chat.tool_format == "markdown" else "markdown"
    )
    chat.tool_format = changed
    chat.save()
    assert (
        tomllib.loads((d / "config.toml").read_text())["chat"]["tool_format"] == changed
    )
    chat.tool_format = None
    chat.save()
    assert "tool_format" not in tomllib.loads((d / "config.toml").read_text())["chat"]


@pytest.mark.parametrize("explicit_format", ["markdown", "xml"])
def test_cli_resume_explicit_format_then_clear(logs, ws, explicit_format):
    """The initial save through a run-mode copy must retire the live marker too."""
    from gptme.config import setup_config_from_cli

    d = _mkconv(logs, _seed_bytes(ws, "newer-tool-format"))
    config = setup_config_from_cli(
        workspace=ws,
        logdir=d,
        interactive=False,
        no_confirm=True,
        tool_format=explicit_format,
    )
    assert (
        tomllib.loads((d / "config.toml").read_text())["chat"]["tool_format"]
        == explicit_format
    )
    assert config.chat is not None
    config.chat.tool_format = None
    config.chat.save()
    assert "tool_format" not in tomllib.loads((d / "config.toml").read_text())["chat"]


@P
def test_auto_naming(seed, logs, ws, saves):
    """util/auto_naming.try_auto_name -> config.save() (CLI thread + server)."""
    from gptme.message import Message
    from gptme.util import auto_naming

    raw = _seed_bytes(ws, seed, named=False)
    d = _mkconv(logs, raw)
    msgs = [Message("user", "hi"), Message("assistant", "hello")]
    with patch.object(auto_naming, "auto_generate_display_name", return_value="auto"):
        # On master from_logdir itself raises for some seeds: nothing is written.
        _run(
            lambda: auto_naming.try_auto_name(
                ChatConfig.from_logdir(d), msgs, "openai/gpt-4o"
            )
        )
    assert_saved(saves, d)
    assert_survives(d / "config.toml", raw, {("chat", "name")})


def _ctx(d: Path, args: list[str]):
    from gptme.commands.base import CommandContext
    from gptme.logmanager import LogManager

    manager = LogManager.load(logdir=d, lock=False)
    return CommandContext(args=args, full_args=" ".join(args), manager=manager)


@P
def test_slash_model(seed, logs, ws, saves):
    """/model <m>: commands/llm.py cmd_model -> save() (changes model+tool_format)."""
    from gptme.commands.llm import cmd_model

    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(lambda: list(cmd_model(_ctx(d, ["mock/echo"])) or []))
    assert_saved(saves, d)
    assert_survives(
        d / "config.toml", raw, {("chat", "model"), ("chat", "tool_format")}
    )


@P
def test_slash_tools_load(seed, logs, ws, saves):
    """/tools load <t>: commands/llm.py cmd_tools -> save() (changes tools)."""
    from gptme.commands.llm import cmd_tools

    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(lambda: list(cmd_tools(_ctx(d, ["load", "choice"])) or []))
    assert_saved(saves, d)
    assert_survives(d / "config.toml", raw, {("chat", "tools")})


@P
def test_slash_rename(seed, logs, ws, saves):
    """/rename <n>: commands/session.py -> save() (changes name)."""
    from gptme.commands.session import cmd_rename

    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(lambda: cmd_rename(_ctx(d, ["renamed"])))
    assert (d / "config.toml").exists()
    assert_saved(saves, d)
    assert_survives(d / "config.toml", raw, {("chat", "name")})


@P
def test_logmanager_rename_control(seed, logs, ws):
    """gptme-util chats rename: conversations.rename_conversation edits TOML in place."""
    from gptme.logmanager.conversations import rename_conversation

    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(lambda: rename_conversation(d.name, "renamed"))
    saved = tomllib.loads((d / "config.toml").read_text())
    assert_reached(saved["chat"]["name"] == "renamed", d)
    assert_survives(d / "config.toml", raw, {("chat", "name")})


# --- server v2 ---------------------------------------------------------------


@P
def test_server_get(seed, client, logs, ws, saves):
    """GET /api/v2/conversations/<id> (the #6307 site itself)."""
    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(lambda: client.get("/api/v2/conversations/c"))
    assert_saved(saves, d)
    assert_survives(d / "config.toml", raw, set())


@P
def test_server_patch_config_name(seed, client, logs, ws, saves):
    """PATCH /api/v2/conversations/<id>/config changing only chat.name."""
    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(
        lambda: client.patch(
            "/api/v2/conversations/c/config", json={"chat": {"name": "renamed"}}
        )
    )
    assert_saved(saves, d)
    assert_survives(d / "config.toml", raw, {("chat", "name")})


@P
@pytest.mark.usefixtures("no_step_startup_wait")
def test_server_step_model_change(seed, client, logs, ws, saves):
    """POST /step with a new model: api_v2_sessions.py chat_config.save()."""
    r = client.put("/api/v2/conversations/s", json={"prompt": "test"})
    assert r.status_code == 200, r.get_json()
    session_id = r.get_json()["session_id"]
    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw, cid="s")
    # The PUT above already saved this logdir; only the step's save counts.
    saves.clear()
    with patch("gptme.server.api_v2_sessions._start_step_thread", return_value=True):
        _run(
            lambda: client.post(
                "/api/v2/conversations/s/step",
                json={"session_id": session_id, "model": "openai/gpt-4o-mini"},
            )
        )
    assert_saved(saves, d)
    if d.resolve() in saves:
        on_disk = tomllib.loads((d / "config.toml").read_text())
        assert on_disk["chat"]["model"] == "openai/gpt-4o-mini"
    assert_survives(d / "config.toml", raw, {("chat", "model")})


@P
def test_server_fork_source_untouched(seed, client, logs, ws):
    """POST /fork must leave the source config.toml byte-identical."""
    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    _run(lambda: client.post("/api/v2/conversations/c/fork?after_message=0"))
    assert (d / "config.toml").read_bytes() == raw


# --- the intended change still lands -------------------------------------------


@pytest.mark.parametrize(
    ("seed", "attr", "value", "key"),
    [
        ("newer-tool-format", "tool_format", "xml", ("chat", "tool_format")),
        (
            "unknown-approval-policy",
            "approval_policy",
            "session",
            ("chat", "approval_policy"),
        ),
    ],
)
def test_explicit_change_of_dropped_value_is_saved(seed, attr, value, key, logs, ws):
    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    cfg = ChatConfig.from_logdir(d)
    setattr(cfg, attr, value)
    cfg.save()
    saved = _flatten(tomllib.loads((d / "config.toml").read_text()))
    assert saved[key] == value


@pytest.mark.parametrize(
    ("seed", "attr", "changed", "revert"),
    [
        ("newer-tool-format", "tool_format", "xml", None),
        ("unknown-approval-policy", "approval_policy", "session", "ask"),
    ],
)
def test_revert_to_stand_in_after_save_is_written(
    seed, attr, changed, revert, logs, ws
):
    """A long-lived config that saves a change and later reverts to the
    read-time stand-in value must write the revert, not keep the change."""
    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    cfg = ChatConfig.from_logdir(d)
    assert getattr(cfg, attr) == revert
    setattr(cfg, attr, changed)
    cfg.save()
    assert tomllib.loads((d / "config.toml").read_text())["chat"][attr] == changed
    setattr(cfg, attr, revert)
    cfg.save()
    assert tomllib.loads((d / "config.toml").read_text())["chat"].get(attr) == revert


def test_explicit_env_value_replaces_malformed_entry(logs, ws):
    raw = _seed_bytes(ws, "malformed-env-entry")
    d = _mkconv(logs, raw)
    cfg = ChatConfig.from_logdir(d)
    cfg.env = {**cfg.env, "BAD": "fixed"}
    cfg.save()
    saved = tomllib.loads((d / "config.toml").read_text())
    assert saved["env"] == {"GOOD": "1", "BAD": "fixed"}


def test_malformed_env_entry_is_scrubbed_on_save(logs, ws):
    """A non-scalar [env] entry is invisible to the API, so save() must not keep it."""
    d = _mkconv(logs, _seed_bytes(ws, "malformed-env-entry"))
    cfg = ChatConfig.from_logdir(d)
    assert cfg.env == {"GOOD": "1"}
    cfg.save()
    assert tomllib.loads((d / "config.toml").read_text())["env"] == {"GOOD": "1"}


@pytest.mark.parametrize(
    "seed", ["newer-tool-format", "unknown-section", "unknown-chat-key"]
)
def test_fallback_write_keeps_unowned_and_dropped_values(seed, logs, ws, monkeypatch):
    """If tomlkit cannot load the file at save time, the fresh write still keeps
    what the in-place update would have kept."""
    import gptme.config.chat as chat_module

    raw = _seed_bytes(ws, seed)
    d = _mkconv(logs, raw)
    cfg = ChatConfig.from_logdir(d)

    def refuse(_text):
        raise chat_module.TOMLKitError("unparseable for tomlkit")

    monkeypatch.setattr(chat_module.tomlkit, "loads", refuse)
    cfg.name = "renamed"
    cfg.save()
    assert tomllib.loads((d / "config.toml").read_text())["chat"]["name"] == "renamed"
    assert_survives(d / "config.toml", raw, {("chat", "name")})


def test_save_aborts_when_existing_file_cannot_be_reread(logs, ws, monkeypatch):
    """If config.toml is unreadable at save time, do not replace it with owned-only data.

    Reproduces the gptme/gptme#6394 P2: save() caught OSError from
    `_read_config_text` (EACCES while the logdir stayed writable),
    `_restore_unowned` hit the same error and returned, and the atomic
    write then dropped unknown sections such as `[future]`.
    """
    import gptme.config.chat as chat_module

    raw = _seed_bytes(ws, "unknown-section")
    d = _mkconv(logs, raw)
    cfg = ChatConfig.from_logdir(d)
    original = (d / "config.toml").read_bytes()

    def unreadable(path):
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(chat_module, "_read_config_text", unreadable)
    cfg.name = "renamed"
    with pytest.raises(PermissionError):
        cfg.save()
    assert (d / "config.toml").read_bytes() == original
    assert tomllib.loads(original.decode())["future"] == {"x": 1}


def test_removed_mcp_section_is_still_deleted(logs, ws):
    raw = _seed_bytes(ws, "unknown-section") + b"[mcp]\nenabled = true\n"
    d = _mkconv(logs, raw)
    cfg = ChatConfig.from_logdir(d)
    assert cfg.mcp is not None
    cfg.mcp = None
    cfg.save()
    saved = tomllib.loads((d / "config.toml").read_text())
    assert "mcp" not in saved and saved["future"] == {"x": 1}
