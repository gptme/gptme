"""Regression tests for user-level agent files in workspace prompts."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _user_config_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Local README")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    cfg = SimpleNamespace(user=SimpleNamespace(prompt=SimpleNamespace(files=[])))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path", str(config_dir / "config.toml")
    )
    monkeypatch.setattr("gptme.prompts.workspace.get_config", lambda: cfg)
    return prompt_workspace, workspace, config_dir


@pytest.mark.timeout(5)
def test_prompt_workspace_ignores_user_level_fifo(tmp_path, monkeypatch):
    """A FIFO under a user-level agent filename must not block prompt assembly."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX FIFOs only")

    prompt_workspace, workspace, config_dir = _user_config_workspace(
        tmp_path, monkeypatch
    )
    fifo = config_dir / "AGENTS.md"
    os.mkfifo(fifo)
    valid = config_dir / "CLAUDE.md"
    valid.write_text("# Valid user rules")

    msgs = list(
        prompt_workspace(
            workspace, include_user_context=True, include_runtime_context=False
        )
    )

    files = [str(f) for msg in msgs for f in msg.files]
    assert str(fifo.resolve()) not in files
    assert str(valid.resolve()) in files


def test_prompt_workspace_ignores_user_level_directory(tmp_path, monkeypatch):
    """A directory under a user-level agent filename must not be listed or read."""
    prompt_workspace, workspace, config_dir = _user_config_workspace(
        tmp_path, monkeypatch
    )
    directory = config_dir / "AGENTS.md"
    directory.mkdir()
    valid = config_dir / "CLAUDE.md"
    valid.write_text("# Valid user rules")

    msgs = list(
        prompt_workspace(
            workspace, include_user_context=True, include_runtime_context=False
        )
    )

    files = [str(f) for msg in msgs for f in msg.files]
    assert str(directory.resolve()) not in files
    assert str(valid.resolve()) in files


@pytest.mark.parametrize("location", ["user", "workspace"])
@pytest.mark.parametrize(
    ("data", "expected_kb"),
    [
        pytest.param(b"x" * 300_000, 292, id="ascii"),
        pytest.param(b"x\r\n" * 100_000, 292, id="crlf"),
        pytest.param(b"\xe9" * 300_000, 292, id="cp1252-large"),
        pytest.param(b"\xe9" * 200_000, None, id="cp1252-small"),
        pytest.param(b"x" * (256 * 1024), None, id="at-threshold"),
    ],
)
def test_prompt_workspace_warns_on_large_instruction_file(
    tmp_path, monkeypatch, caplog, location, data, expected_kb
):
    """Warnings use on-disk bytes, regardless of decoding or newline conversion."""
    prompt_workspace, workspace, config_dir = _user_config_workspace(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.locale.getpreferredencoding", lambda _: "cp1252"
    )
    big = (config_dir if location == "user" else workspace) / "AGENTS.md"
    big.write_bytes(data)
    small = config_dir / "CLAUDE.md"
    small.write_text("# Small user rules")

    with caplog.at_level("WARNING", logger="gptme.prompts.workspace"):
        msgs = list(
            prompt_workspace(
                workspace, include_user_context=True, include_runtime_context=False
            )
        )

    files = [str(f) for msg in msgs for f in msg.files]
    if location == "user":
        assert str(big.resolve()) in files
    else:
        content = data.decode("cp1252").replace("\r\n", "\n")
        assert any(content in msg.content for msg in msgs)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    large = [w for w in warnings if "Agent instruction file" in w]
    if expected_kb is None:
        assert not large
    else:
        assert len(large) == 1
        assert f"{expected_kb} KB" in large[0]
        assert str(big) in large[0]
    assert not any("CLAUDE.md" in w for w in warnings)


def test_injection_budget_skip_does_not_warn_about_large_file(tmp_path, caplog):
    """The tool-target hook's 12 KB per-event budget skips a 300 KB file; the
    skipped file is re-read on every later event, so it must not warn each time."""
    from gptme.hooks.agents_md_inject import inject_agent_instruction_files
    from gptme.hooks.tool_target_instructions import _MAX_BYTES_PER_EVENT

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    big = workspace / "AGENTS.md"
    big.write_bytes(b"budget-skip\n" * 25_000)

    with caplog.at_level("WARNING", logger="gptme.prompts.workspace"):
        for _ in range(2):
            msgs = list(
                inject_agent_instruction_files(
                    None, [big], workspace=workspace, max_bytes=_MAX_BYTES_PER_EVENT
                )
            )
            assert any("per-event budget" in m.content for m in msgs)
    assert not [r for r in caplog.records if "Agent instruction file" in r.getMessage()]

    # Uncapped callers do include the file, so they warn (once: it is then loaded).
    caplog.clear()
    with caplog.at_level("WARNING", logger="gptme.prompts.workspace"):
        for _ in range(2):
            list(inject_agent_instruction_files(None, [big], workspace=workspace))
    warned = [r for r in caplog.records if "Agent instruction file" in r.getMessage()]
    assert len(warned) == 1


def test_injection_survives_file_removed_after_read(tmp_path, monkeypatch, caplog):
    """The size check runs after the read; a file deleted in between must not
    abort injection or raise out of the hook."""
    import gptme.hooks.agents_md_inject as inject_mod

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    gone = workspace / "AGENTS.md"
    gone.write_text("# Rules")
    monkeypatch.setattr(
        inject_mod, "read_agent_file", lambda *a, **k: (gone.unlink(), "# Rules")[1]
    )

    with caplog.at_level("WARNING", logger="gptme.prompts.workspace"):
        msgs = list(
            inject_mod.inject_agent_instruction_files(None, [gone], workspace=workspace)
        )

    assert any("# Rules" in m.content for m in msgs)
    assert not [r for r in caplog.records if "Agent instruction file" in r.getMessage()]
