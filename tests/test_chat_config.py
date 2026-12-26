import subprocess
import sys
import textwrap
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest
import tomlkit

from gptme.config import ChatConfig, ensure_workspace_dir, require_workspace_exists


def test_chat_config_from_logdir(tmp_path: Path):
    """Test loading ChatConfig from a log directory."""
    config = ChatConfig(_logdir=tmp_path, model="test-model")
    config.save()
    loaded = ChatConfig.from_logdir(tmp_path)
    assert loaded.model == "test-model"


def test_chat_config_from_logdir_permission_error(tmp_path: Path, monkeypatch):
    """from_logdir must not crash when workspace dir can't be created (PermissionError).

    Reproduces the gptme/gptme#2958 scenario: log dirs seeded by one user and
    then mounted read-only into a container running as a different user.
    """
    logdir = tmp_path / "conv"
    logdir.mkdir()
    # No config.toml → hits the ensure_workspace_dir branch

    def _raise(_path):
        raise PermissionError(13, "Permission denied", str(_path))

    monkeypatch.setattr(
        "gptme.config.chat.ensure_workspace_dir",
        _raise,
    )

    loaded = ChatConfig.from_logdir(logdir)
    # Conversation is still listed; workspace points to the intended path
    assert loaded.workspace == (logdir / "workspace").resolve()


def test_chat_config_from_logdir_workspace_symlink(tmp_path: Path):
    """from_logdir must not crash when 'workspace' is a pre-existing symlink.

    Some older conversations have a manually-created 'workspace' symlink
    instead of a directory. mkdir(exist_ok=True) raises FileExistsError on a
    symlink/non-dir, which previously 500'd the conversations list endpoint.
    """
    logdir = tmp_path / "conv"
    logdir.mkdir()
    target = tmp_path / "linked-workspace"
    (logdir / "workspace").symlink_to(target)  # broken symlink (target absent)

    loaded = ChatConfig.from_logdir(logdir)
    assert loaded.workspace == target


def test_ensure_workspace_dir(tmp_path: Path):
    """ensure_workspace_dir creates a missing dir but tolerates symlinks."""
    # Missing → created
    ws = tmp_path / "ws"
    ensure_workspace_dir(ws)
    assert ws.is_dir()

    # Pre-existing dir → no-op, no error
    ensure_workspace_dir(ws)

    # Broken symlink → left as-is, no FileExistsError
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "absent")
    ensure_workspace_dir(link)
    assert link.is_symlink()
    assert not link.exists()  # target still absent — not created


def test_require_workspace_exists(tmp_path: Path):
    """require_workspace_exists raises an actionable error only when missing."""
    existing = tmp_path / "here"
    existing.mkdir()
    require_workspace_exists(existing)  # no raise

    missing = tmp_path / "gone"
    with pytest.raises(FileNotFoundError, match="workspace does not exist"):
        require_workspace_exists(missing)

    # Broken symlink counts as missing (target absent)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="workspace does not exist"):
        require_workspace_exists(link)


def test_chat_config_load_or_create(tmp_path: Path):
    """Test loading or creating ChatConfig with CLI overrides."""
    # Test with no existing config
    cli_config = ChatConfig(model="cli-model", stream=False)
    config = ChatConfig.load_or_create(tmp_path, cli_config).save()
    assert config.model == "cli-model"
    assert config.stream is False
    assert config.interactive is True  # default value preserved

    # Test with existing config
    existing = ChatConfig(_logdir=tmp_path, model="existing-model", interactive=False)
    existing.save()

    # CLI overrides should take precedence
    config = ChatConfig.load_or_create(tmp_path, cli_config).save()
    assert config.model == "cli-model"  # CLI value
    assert config.stream is False  # CLI value
    assert config.interactive is False  # existing value preserved

    # Values equal to defaults should not override existing config
    # stream=True is default
    cli_config_with_defaults = ChatConfig(model="cli-model", stream=True)
    config = ChatConfig.load_or_create(tmp_path, cli_config_with_defaults).save()
    assert config.model == "cli-model"  # CLI value
    assert (
        config.stream is False
    )  # existing value preserved (not overridden by default)
    assert config.interactive is False  # existing value preserved


@pytest.mark.skipif(sys.platform == "win32", reason="cannot remove an active cwd")
def test_chat_config_load_or_create_with_removed_cwd(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path

        from gptme.config import ChatConfig

        root = Path(sys.argv[1]).resolve()
        logdir = root / "conversation"
        saved_workspace = logdir / "workspace"
        workspace = root / "explicit-workspace"
        workspace.mkdir()
        ChatConfig(_logdir=logdir, workspace=saved_workspace, stream=False).save()

        os.chdir(workspace)
        config = ChatConfig.load_or_create(logdir, ChatConfig())
        assert config.workspace == saved_workspace
        assert not config.stream

        cwd = root / "gone"
        cwd.mkdir()
        os.chdir(cwd)
        cwd.rmdir()

        request = ChatConfig(workspace=workspace)
        assert ChatConfig.load_or_create(root / "new", request).workspace == workspace
        resumed = ChatConfig.load_or_create(logdir, request)
        assert resumed.workspace == workspace
        assert not resumed.stream
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_chat_config_save_preserves_formatting(tmp_path: Path):
    """Test that saving a config preserves TOML comments and formatting."""
    config_path = tmp_path / "config.toml"

    # Write a config with comments
    config_path.write_text(
        "# Chat session configuration\n"
        "[chat]\n"
        "# The model to use for this conversation\n"
        'model = "openai/gpt-4o"\n'
        "stream = true\n"
        "\n"
        "[env]\n"
    )

    # Load, modify, and save
    config = ChatConfig.from_logdir(tmp_path)
    assert config.model == "openai/gpt-4o"

    # Update model and save
    config = dc_replace(config, model="anthropic/claude-sonnet-4-5-20250514")
    config.save()

    # Verify comments are preserved
    saved = config_path.read_text()
    assert "# Chat session configuration" in saved
    assert "# The model to use for this conversation" in saved
    assert 'model = "anthropic/claude-sonnet-4-5-20250514"' in saved


def test_chat_config_save_roundtrip(tmp_path: Path):
    """Test that save/load roundtrip produces valid TOML."""
    config = ChatConfig(
        _logdir=tmp_path,
        model="test/model",
        stream=False,
        tools=["shell", "python"],
    )
    config.save()

    # Verify file is valid TOML
    config_path = tmp_path / "config.toml"
    with open(config_path, encoding="utf-8") as f:
        data = tomlkit.load(f).unwrap()
    assert data["chat"]["model"] == "test/model"
    assert data["chat"]["stream"] is False
    assert data["chat"]["tools"] == ["shell", "python"]

    # Load back and verify
    loaded = ChatConfig.from_logdir(tmp_path)
    assert loaded.model == "test/model"
    assert loaded.stream is False
    assert loaded.tools == ["shell", "python"]


def test_chat_config_save_new_section_uses_header(tmp_path: Path):
    """Test that a new dict section added to an existing config uses a proper [section] header."""
    config_path = tmp_path / "config.toml"

    # Write a config that only has [chat] — no [env] section
    config_path.write_text('[chat]\nmodel = "test/model"\n')

    # Save a config that adds an env section for the first time
    config = ChatConfig(_logdir=tmp_path, model="test/model", env={"MY_VAR": "hello"})
    config.save()

    saved = config_path.read_text()
    # Should serialize as [env] header, not inline: env = {MY_VAR = "hello"}
    assert "[env]" in saved, f"Expected [env] section header, got:\n{saved}"


def test_chat_config_system_prompt_roundtrip(tmp_path: Path):
    """system_prompt survives a save/load round-trip."""
    config = ChatConfig(_logdir=tmp_path, system_prompt="Answer tersely.")
    config.save()

    loaded = ChatConfig.from_logdir(tmp_path)
    assert loaded.system_prompt == "Answer tersely."


def test_chat_config_load_or_create_empty_system_prompt_clears_existing(tmp_path: Path):
    """An empty-string override clears an existing system_prompt."""
    existing = ChatConfig(_logdir=tmp_path, system_prompt="Old prompt")
    existing.save()

    cleared = ChatConfig.load_or_create(tmp_path, ChatConfig(system_prompt="")).save()
    assert cleared.system_prompt is None
    assert "system_prompt" not in cleared.to_dict()["chat"]


def test_chat_config_system_prompt_from_dict_validation(tmp_path: Path):
    """Non-string system_prompt in from_dict raises ValueError."""
    config = ChatConfig(_logdir=tmp_path)
    data = config.to_dict()
    data["chat"]["system_prompt"] = {"nested": "dict"}
    with pytest.raises(ValueError, match="chat.system_prompt must be a string"):
        ChatConfig.from_dict(data)


def test_chat_config_unknown_chat_key_raises_value_error(tmp_path: Path):
    """An unknown key under [chat] raises ValueError, not TypeError.

    Untrusted callers (the v2 conversation endpoints) only catch ValueError, so
    an unknown key must surface as a clean 400 rather than a 500 from the
    ChatConfig(**chat_data) constructor.
    """
    config = ChatConfig(_logdir=tmp_path)
    data = config.to_dict()
    data["chat"]["foobar"] = 1
    with pytest.raises(ValueError, match="Unknown keys in chat config"):
        ChatConfig.from_dict(data)


def test_chat_config_from_logdir_unknown_chat_key_ignored(tmp_path: Path):
    """Unknown [chat] keys on disk are dropped with a warning, not fatal.

    A config written by a newer gptme (or containing a typo) must not make an
    existing conversation unreadable: ``from_logdir`` is used by resume and by
    conversation listing, which do not all catch ValueError.
    """
    (tmp_path / "config.toml").write_text(
        '[chat]\nfoobar = 1\nworkspace = "."\nmodel = "test-model"\n',
        encoding="utf-8",
    )

    loaded = ChatConfig.from_logdir(tmp_path, create_workspace=False)

    assert loaded.model == "test-model"
    assert loaded._logdir == tmp_path


def test_chat_config_save_keeps_unknown_saved_chat_keys(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[chat]\nmodel = "test-model"\ntemperature = 0.5\n'
        '# Written by a newer version\nfuture_key = { mode = "custom" }\n',
        encoding="utf-8",
    )
    config = ChatConfig.from_logdir(tmp_path, create_workspace=False)
    assert config.temperature == 0.5
    dc_replace(config, model="new-model", temperature=None).save()

    saved = path.read_text(encoding="utf-8")
    assert '# Written by a newer version\nfuture_key = { mode = "custom" }' in saved
    updated = ChatConfig.from_logdir(tmp_path, create_workspace=False)
    assert updated.model == "new-model"
    assert updated.temperature is None


def test_chat_config_agent_profile_roundtrip(tmp_path: Path):
    """agent_profile survives a save/load round-trip under [chat]."""
    config = ChatConfig(_logdir=tmp_path, agent_profile="explorer")
    config.save()

    loaded = ChatConfig.from_logdir(tmp_path)
    assert loaded.agent_profile == "explorer"
    assert loaded.to_dict()["chat"]["agent_profile"] == "explorer"


def test_chat_config_agent_profile_absent_by_default(tmp_path: Path):
    """No profile set → the key is omitted from the saved config."""
    config = ChatConfig(_logdir=tmp_path)
    config.save()

    assert "agent_profile" not in config.to_dict()["chat"]
    assert ChatConfig.from_logdir(tmp_path).agent_profile is None


def test_chat_config_load_or_create_agent_profile_precedence(tmp_path: Path):
    """Explicit CLI profile overrides and persists; an omitted one preserves."""
    # New conversation: CLI profile is stored.
    created = ChatConfig.load_or_create(
        tmp_path, ChatConfig(agent_profile="explorer")
    ).save()
    assert created.agent_profile == "explorer"

    # Resume with a different explicit profile: it wins.
    overridden = ChatConfig.load_or_create(
        tmp_path, ChatConfig(agent_profile="researcher")
    ).save()
    assert overridden.agent_profile == "researcher"

    # Resume without a profile: the persisted value is preserved, not cleared.
    preserved = ChatConfig.load_or_create(tmp_path, ChatConfig()).save()
    assert preserved.agent_profile == "researcher"
    assert ChatConfig.from_logdir(tmp_path).agent_profile == "researcher"


def test_chat_config_agent_profile_from_dict_validation(tmp_path: Path):
    """A non-string agent_profile in from_dict raises ValueError."""
    config = ChatConfig(_logdir=tmp_path)
    data = config.to_dict()
    data["chat"]["agent_profile"] = {"nested": "dict"}
    with pytest.raises(ValueError, match="chat.agent_profile must be a string"):
        ChatConfig.from_dict(data)


def test_chat_config_name_from_dict_validation(tmp_path: Path):
    """Non-string name in from_dict raises ValueError.

    A non-string name (e.g. int or dict) must be rejected at the API boundary.
    Otherwise it is saved and later causes conversation search to 500 for every
    caller when code does ``conv.name.lower()``.
    """

    def fresh():
        config = ChatConfig(_logdir=tmp_path)
        return config.to_dict()

    data = fresh()
    data["chat"]["name"] = 123
    with pytest.raises(ValueError, match="chat.name must be a string"):
        ChatConfig.from_dict(data)

    data = fresh()
    data["chat"]["name"] = {"bad": "object"}
    with pytest.raises(ValueError, match="chat.name must be a string"):
        ChatConfig.from_dict(data)

    # Valid values still work
    data = fresh()
    data["chat"]["name"] = "valid name"
    cfg = ChatConfig.from_dict(data)
    assert cfg.name == "valid name"

    data = fresh()
    data["chat"]["name"] = None
    cfg = ChatConfig.from_dict(data)
    assert cfg.name is None


def test_chat_config_name_load_degrades_non_string(tmp_path: Path):
    """Non-string name in a saved config is degraded on load so the conversation remains readable.

    from_logdir uses tolerate_malformed_env=True; a poisoned name must not raise,
    allowing the chat to be opened and then repaired.
    """
    logdir = tmp_path / "conv"
    logdir.mkdir()
    # Write a config with a non-string name (TOML can represent integers)
    (logdir / "config.toml").write_text("[chat]\nname = 123\n")
    cfg = ChatConfig.from_logdir(logdir)
    assert cfg.name is None  # degraded to default
    # And the conversation is still loadable
    assert cfg.workspace is not None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tools", "shell"),
        ("tools", [1, 2]),
        ("model", 5),
        ("name", 5),
        ("stream", "yes"),
        ("interactive", "no"),
        ("no_confirm", "x"),
    ],
)
def test_from_dict_rejects_wrong_scalar_types(key, value):
    """Wrong-typed scalars raise ValueError at the boundary (not later crashes)."""
    with pytest.raises(ValueError, match=f"chat.{key}"):
        ChatConfig.from_dict({"chat": {key: value}}, create_workspace=False)


@pytest.mark.parametrize("key", ["tools", "model"])
def test_saved_wrong_type_is_dropped_and_degraded(tmp_path, key):
    """A hand-edited config.toml with tools = "shell" / model = 5 loads degraded,
    without the bad value (tools used to become the characters s,h,e,l,l)."""
    (tmp_path / "config.toml").write_text(
        "[chat]\n" + ('tools = "shell"\n' if key == "tools" else "model = 5\n")
    )
    config = ChatConfig.load_or_create(tmp_path)
    assert getattr(config, key) is None
    assert config._degraded


@pytest.mark.parametrize(
    "raw",
    [
        b"this is = = not toml",
        b'[chat]\nmodel = "unterminated\n',
        b"\xff\xfe[chat]\nmodel = 'x'\n",
    ],
    ids=["bad-syntax", "unterminated-string", "not-utf8"],
)
def test_unreadable_config_save_names_the_file(tmp_path, raw):
    """Resume on a config.toml that cannot be parsed must name the file, not
    report the internal 'ChatConfig has no logdir set' invariant."""
    (tmp_path / "config.toml").write_bytes(raw)
    config = ChatConfig.load_or_create(tmp_path)
    with pytest.raises(ValueError, match=r"could not read .*config\.toml"):
        config.save()
    assert "_load_failure" not in config.to_dict().get("chat", {})
    assert (tmp_path / "config.toml").read_bytes() == raw


def test_readable_config_has_no_load_failure(tmp_path):
    (tmp_path / "config.toml").write_text('[chat]\nmodel = "x"\n')
    assert ChatConfig.load_or_create(tmp_path)._load_failure is None
