"""Tests for _session_decisions invalidation when project-trust.toml changes."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from gptme.config import trust as trust_mod
from gptme.config.models import PluginsConfig, ProjectConfig, RagConfig
from gptme.config.project import _get_project_config_cached, get_project_config


@pytest.fixture(autouse=True)
def _isolate_trust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)
    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    monkeypatch.setattr(trust_mod, "_prompts_disabled", False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    trust_mod._session_decisions.clear()
    _get_project_config_cached.cache_clear()
    yield
    trust_mod._session_decisions.clear()
    _get_project_config_cached.cache_clear()


def _write_project(tmp_path: Path, name: str, toml_text: str) -> Path:
    ws = tmp_path / name
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "gptme.toml").write_text(toml_text, encoding="utf-8")
    return ws


def test_external_revocation_approved_false_withholds_project_config(tmp_path: Path):
    """Flipping approved=true to false externally revokes trust in-process."""
    ws = _write_project(
        tmp_path,
        "repo",
        'context_cmd = "echo hi"\n[env]\nSECRET = "1"\n[rag]\nenabled = true\n',
    )
    project = ProjectConfig(
        _workspace=ws,
        context_cmd="echo hi",
        env={"SECRET": "1"},
        rag=RagConfig(enabled=True),
    )
    trust_mod._record(trust_mod.compute_project_hash(project), True, ws)

    before = get_project_config(ws, quiet=True)
    assert before is not None and before.env == {"SECRET": "1"} and before.rag.enabled
    assert trust_mod.check_project_trust(project, ws, interactive=False) is True

    db = trust_mod._trust_db_path()
    db.write_text(
        db.read_text(encoding="utf-8").replace("approved = true", "approved = false"),
        encoding="utf-8",
    )

    after = get_project_config(ws, quiet=True)
    assert after is not None and after.env == {} and not after.rag.enabled
    assert trust_mod.is_project_trusted(project, ws) is False
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False


def test_external_db_delete_revokes_project_and_shell_trust(tmp_path: Path):
    """Deleting project-trust.toml externally revokes cached approvals."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo hi"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo hi", env={"K": "v"})
    trust_mod._record(trust_mod.compute_project_hash(project), True, ws)
    trust_mod._record(trust_mod.compute_shell_hash("echo hi", []), True, ws)

    assert trust_mod.is_project_trusted(project, ws) is True
    assert trust_mod.check_project_shell_trust("echo hi", [], ws, interactive=False)

    trust_mod._trust_db_path().unlink()

    assert trust_mod.is_project_trusted(project, ws) is False
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False
    assert not trust_mod.check_project_shell_trust("echo hi", [], ws, interactive=False)


def test_external_revocation_of_precommit_trust(tmp_path: Path):
    """Deleting or revoking project-trust.toml revokes cached pre-commit trust."""
    ws = tmp_path / "repo"
    ws.mkdir()
    pc = ws / ".pre-commit-config.yaml"
    pc.write_text("repos: []\n", encoding="utf-8")

    trust_mod._record(trust_mod.precommit_trust_hash(pc), True, ws)
    assert trust_mod.check_precommit_trust(pc, ws, prompt=False) is True

    trust_mod._trust_db_path().unlink()
    assert trust_mod.check_precommit_trust(pc, ws, prompt=False) is False


def test_external_revocation_of_partial_empty_allowlist_approval(tmp_path: Path):
    """Revoking the DB drops cached _approved_without_empty_allowlist approvals."""
    ws = _write_project(tmp_path, "repo", '[env]\nFOO = "1"\n[plugins]\nenabled = []\n')
    rest = ProjectConfig(
        _workspace=ws, env={"FOO": "1"}, plugins=PluginsConfig(enabled=None)
    )
    trust_mod._record(trust_mod.compute_project_hash(rest), True, ws)

    before = get_project_config(ws, quiet=True)
    assert before is not None and before.env == {"FOO": "1"}

    trust_mod._trust_db_path().unlink()
    after = get_project_config(ws, quiet=True)
    assert after is not None and after.env == {}


def test_external_full_config_denial_overrides_legacy_shell_approval(tmp_path: Path):
    """Externally flipping full-config approval to false overrides legacy shell trust."""
    ws = _write_project(
        tmp_path, "repo", 'context_cmd = "ctx.sh"\n[rag]\nenabled = true\n'
    )
    project = ProjectConfig(
        _workspace=ws, context_cmd="ctx.sh", rag=RagConfig(enabled=True)
    )
    trust_mod._record(trust_mod.compute_shell_hash("ctx.sh", []), True, ws)
    full_hash = trust_mod.compute_project_hash(project)
    trust_mod._record(full_hash, True, ws)

    assert trust_mod.check_project_trust(project, ws, interactive=False) is True

    db = trust_mod._trust_db_path()
    parts = db.read_text(encoding="utf-8").split(full_hash)
    assert len(parts) == 2
    parts[1] = parts[1].replace("approved = true", "approved = false", 1)
    db.write_text(full_hash.join(parts), encoding="utf-8")

    assert trust_mod._project_denied(project, ws) is True
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False


def test_same_size_same_tick_inplace_overwrite_invalidates_cache(tmp_path: Path):
    """In-place overwrite with identical byte length and coarse mtime still revokes."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo s"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo s")
    h = trust_mod.compute_project_hash(project)
    trust_mod._record(h, True, ws)

    db = trust_mod._trust_db_path()
    raw_true = db.read_text(encoding="utf-8").replace(
        "approved = true", "approved = true "
    )
    raw_false = raw_true.replace("approved = true ", "approved = false")
    assert len(raw_true.encode()) == len(raw_false.encode())

    db.write_text(raw_true, encoding="utf-8")
    assert trust_mod.is_project_trusted(project, ws) is True
    before = db.stat()

    db.write_text(raw_false, encoding="utf-8")
    # Put the timestamp back so only the content hash can tell the files apart.
    os.utime(db, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = db.stat()
    assert (after.st_size, after.st_mtime_ns, after.st_ino) == (
        before.st_size,
        before.st_mtime_ns,
        before.st_ino,
    )
    assert trust_mod.is_project_trusted(project, ws) is False


def test_in_session_denial_holds_after_external_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A "no" given in this session is not overturned by an external db edit.

    Only cached approvals are dropped when the db changes; the denial holds for
    the session, as the denial log line says. A fresh process sees the approval.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo d"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo d")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: False)

    assert trust_mod.check_project_trust(project, ws, interactive=True) is False
    assert trust_mod.is_project_trusted(project, ws) is False

    db = trust_mod._trust_db_path()
    db.write_text(
        db.read_text(encoding="utf-8").replace("approved = false", "approved = true"),
        encoding="utf-8",
    )

    assert trust_mod.is_project_trusted(project, ws) is False
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False
    trust_mod._session_decisions.clear()  # as in a fresh process
    assert trust_mod.check_project_trust(project, ws, interactive=False) is True


def test_trust_db_path_switch_invalidates_cached_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Switching the active trust db path must not leak prior decisions."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo x"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo x")
    trust_mod._record(trust_mod.compute_project_hash(project), True, ws)
    assert trust_mod.is_project_trusted(project, ws) is True

    other_db = tmp_path / "cfg_empty" / "project-trust.toml"
    monkeypatch.setattr(trust_mod, "_trust_db_path", lambda: other_db)
    assert trust_mod.is_project_trusted(project, ws) is False


def test_in_process_record_flip_invalidates_cached_decision(tmp_path: Path):
    """Calling _record() directly invalidates a stale cached decision."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo r"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo r")
    h = trust_mod.compute_project_hash(project)
    trust_mod._record(h, True, ws)
    assert trust_mod.is_project_trusted(project, ws) is True

    trust_mod._record(h, False, ws)
    assert trust_mod.is_project_trusted(project, ws) is False
    assert trust_mod._is_denied(h, ws) is True


def test_interactive_denial_does_not_reprompt_after_other_workspace_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Approving workspace B in-session does not drop workspace A's session denial."""
    ws_a = _write_project(tmp_path, "repo_a", 'context_cmd = "echo a"\n')
    ws_b = _write_project(tmp_path, "repo_b", 'context_cmd = "echo b"\n')
    proj_a = ProjectConfig(_workspace=ws_a, context_cmd="echo a")
    proj_b = ProjectConfig(_workspace=ws_b, context_cmd="echo b")

    answers = iter([False, True])
    prompts: list[Path | None] = []

    def fake_prompt(_lines, workspace, **_kwargs):
        prompts.append(workspace)
        return next(answers)

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", fake_prompt)

    assert trust_mod.check_project_trust(proj_a, ws_a, interactive=True) is False
    assert trust_mod.check_project_trust(proj_b, ws_b, interactive=True) is True
    # Re-checking A in the same session must not prompt a second time.
    assert trust_mod.check_project_trust(proj_a, ws_a, interactive=True) is False
    assert prompts == [ws_a, ws_b]


def test_concurrent_revocation_mid_read_does_not_poison_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """If project-trust.toml is revoked during is_trusted(), True is not cached."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo c"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo c")
    h = trust_mod.compute_project_hash(project)
    trust_mod._record(h, True, ws)

    orig_is_trusted = trust_mod.is_trusted
    revoked_once = False

    def racing_is_trusted(shell_hash: str, workspace: Path | None) -> bool:
        nonlocal revoked_once
        result = orig_is_trusted(shell_hash, workspace)
        if not revoked_once:
            revoked_once = True
            trust_mod._trust_db_path().unlink()
        return result

    monkeypatch.setattr(trust_mod, "is_trusted", racing_is_trusted)

    assert trust_mod.is_project_trusted(project, ws) is True
    # Because the DB was deleted mid-read, True must not have been cached.
    assert trust_mod.is_project_trusted(project, ws) is False


def test_db_replaced_with_directory_invalidates_and_fails_closed(tmp_path: Path):
    """Replacing project-trust.toml with a non-regular file invalidates cache safely."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo dir"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo dir")
    trust_mod._record(trust_mod.compute_project_hash(project), True, ws)
    assert trust_mod.is_project_trusted(project, ws) is True

    db = trust_mod._trust_db_path()
    db.unlink()
    db.mkdir()

    assert trust_mod.is_project_trusted(project, ws) is False


def test_unsaved_session_denial_survives_external_db_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A denial that could not be saved still holds after another process writes the db.

    ``_save_db`` keeps such a denial for this session only. Clearing it when an
    unrelated write changes the db would let the stored pre-upgrade shell
    approval run the ``context_cmd`` the user just refused.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo d"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo d", env={"K": "v"})
    # Pre-upgrade approval of the shell commands only.
    trust_mod._record(trust_mod.compute_shell_hash("echo d", []), True, ws)

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: False)
    real_save = trust_mod._save_db
    monkeypatch.setattr(trust_mod, "_save_db", lambda *a, **k: None)  # write fails
    assert trust_mod.check_project_trust(project, ws, interactive=True) is False
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False

    # Another process records an unrelated decision.
    monkeypatch.setattr(trust_mod, "_save_db", real_save)
    other = _write_project(tmp_path, "other", 'context_cmd = "echo o"\n')
    db = trust_mod._load_db()
    db["workspaces"][trust_mod._workspace_key(other)] = {
        "abc": {"approved": True, "at": "2026-12-23T00:00:00+00:00"}
    }
    real_save(db)

    assert trust_mod.check_project_trust(project, ws, interactive=False) is False


def test_approval_revoked_between_record_and_cache_is_not_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A db revoked right after the interactive approval is written stays revoked.

    Without the check, the approval is cached against the revoked file's
    fingerprint and keeps allowing the project's commands.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo r"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo r", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    real_record = trust_mod._record

    def record_then_revoke(*args, **kwargs):
        saved = real_record(*args, **kwargs)
        trust_mod._trust_db_path().unlink()  # another process revokes
        return saved

    monkeypatch.setattr(trust_mod, "_record", record_then_revoke)

    assert trust_mod.check_project_trust(project, ws, interactive=True) is False
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False


def test_approval_revoked_after_adoption_is_not_cached_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A revocation landing right after the approval was adopted is not overwritten.

    ``_check_trust`` must not write the decision to the cache a second time:
    that second write re-syncs to the revoked fingerprint and then stores True.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo a"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo a", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    real_adopt = trust_mod._adopt_saved_approval

    def adopt_then_revoke(*args, **kwargs):
        adopted = real_adopt(*args, **kwargs)
        trust_mod._trust_db_path().unlink()  # another process revokes
        return adopted

    monkeypatch.setattr(trust_mod, "_adopt_saved_approval", adopt_then_revoke)

    assert trust_mod.check_project_trust(project, ws, interactive=True) is True
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False


def test_unsaved_approval_is_still_cached_for_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When the db cannot be written, the user's approval still holds for init."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo u"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo u", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    monkeypatch.setattr(trust_mod, "_save_db", lambda *a, **k: False)

    assert trust_mod.check_project_trust(project, ws, interactive=True) is True
    assert trust_mod.check_project_trust(project, ws, interactive=False) is True


def _refuse_approval_saves(monkeypatch: pytest.MonkeyPatch):
    """Make ``_save_db`` behave like a refused rename with no lock held.

    ``_publish`` then drops approvals but still writes denials in place.
    """
    real_save = trust_mod._save_db

    def save(db, *, records_denial: bool = False) -> bool:
        return real_save(db, records_denial=True) if records_denial else False

    monkeypatch.setattr(trust_mod, "_save_db", save)
    return real_save


def test_unsaved_approval_survives_own_later_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An approval that could not be saved holds after this process saves a denial.

    At startup the project config is approved but the db refuses the write.
    Declining the pre-commit hooks next writes a denial in place, which changes
    the db fingerprint. The project approval must not be dropped with the
    other cached approvals, or [env]/MCP/RAG are withheld mid-session.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo s"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo s", env={"K": "v"})
    trust_mod._trust_db_path().parent.mkdir(parents=True, exist_ok=True)
    trust_mod._trust_db_path().write_text("", encoding="utf-8")

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    _refuse_approval_saves(monkeypatch)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    assert trust_mod.check_project_trust(project, ws, interactive=True) is True
    assert not trust_mod.is_trusted(trust_mod.compute_project_hash(project), ws)

    # The user declines something else; the denial is written in place.
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: False)
    assert (
        trust_mod.check_project_shell_trust("echo other", [], ws, interactive=True)
        is False
    )
    assert trust_mod._is_denied(trust_mod.compute_shell_hash("echo other", []), ws)

    assert trust_mod.check_project_trust(project, ws, interactive=False) is True
    assert trust_mod.is_project_trusted(project, ws) is True


def test_unsaved_approval_survives_unrelated_external_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Another process writing an unrelated entry does not drop an unsaved approval."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo x"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo x", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    real_save = _refuse_approval_saves(monkeypatch)
    assert trust_mod.check_project_trust(project, ws, interactive=True) is True

    other = _write_project(tmp_path, "other", 'context_cmd = "echo o"\n')
    db = trust_mod._load_db()
    db.setdefault("workspaces", {})[trust_mod._workspace_key(other)] = {
        "abc": {"approved": True, "at": "2026-12-23T00:00:00+00:00"}
    }
    real_save(db)

    assert trust_mod.check_project_trust(project, ws, interactive=False) is True


def test_unsaved_approval_yields_to_external_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An explicit denial of the same config written by another process wins."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo y"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo y", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    real_save = _refuse_approval_saves(monkeypatch)
    assert trust_mod.check_project_trust(project, ws, interactive=True) is True

    db = trust_mod._load_db()
    db.setdefault("workspaces", {})[trust_mod._workspace_key(ws)] = {
        trust_mod.compute_project_hash(project): {
            "approved": False,
            "at": "2026-12-23T00:00:00+00:00",
        }
    }
    real_save(db)

    assert trust_mod.check_project_trust(project, ws, interactive=False) is False
    assert trust_mod.is_project_trusted(project, ws) is False


def test_unsaved_approval_rejects_denial_written_while_answering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A denial written between the question and the record is not a baseline.

    The baseline is the db state when the user was asked. A denial another
    process writes while they answer is newer than the approval, so it must
    revoke it instead of being recorded as pre-existing.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo q"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo q", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    real_save = _refuse_approval_saves(monkeypatch)

    def prompt_then_concurrent_denial(*args, **kwargs):
        # Another gptme session denies the same config while the user answers.
        _store_denial(project, ws, "2026-12-24T00:00:00+00:00", real_save)
        return True

    monkeypatch.setattr(trust_mod, "_prompt_user", prompt_then_concurrent_denial)

    assert trust_mod.check_project_trust(project, ws, interactive=True) is False
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False
    assert trust_mod.is_project_trusted(project, ws) is False


def test_unsaved_approval_rejects_denial_written_after_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A denial landing between the record and the cache write is not masked.

    ``_record`` reads the prior denial under the write lock, so a denial another
    process writes after the user answers has a different stamp. Recording it
    as the old baseline would keep the approval for the rest of the process.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo c"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo c", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    real_save = _refuse_approval_saves(monkeypatch)
    real_record = trust_mod._record

    def record_then_concurrent_denial(*args, **kwargs):
        result = real_record(*args, **kwargs)
        # Another gptme session denies the same config before we cache the yes.
        _store_denial(project, ws, "2026-12-24T00:00:00+00:00", real_save)
        return result

    monkeypatch.setattr(trust_mod, "_record", record_then_concurrent_denial)

    assert trust_mod.check_project_trust(project, ws, interactive=True) is False
    assert trust_mod.check_project_trust(project, ws, interactive=False) is False
    assert trust_mod.is_project_trusted(project, ws) is False


def _store_denial(project: ProjectConfig, ws: Path, at: str, save) -> None:
    db = trust_mod._load_db()
    db.setdefault("workspaces", {})[trust_mod._workspace_key(ws)] = {
        trust_mod.compute_project_hash(project): {"approved": False, "at": at}
    }
    save(db, records_denial=True)


def test_unsaved_approval_outranks_older_stored_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An earlier session's denial of this config is not a revocation of a new yes.

    The approval could not be saved, so the old denial is still in the db. A
    later in-place denial of something else changes the fingerprint; the sync
    must tell the stale denial from a new one rather than drop the approval.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo z"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo z", env={"K": "v"})
    real_save = trust_mod._save_db
    _store_denial(project, ws, "2026-12-01T00:00:00+00:00", real_save)

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    _refuse_approval_saves(monkeypatch)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    assert trust_mod.check_project_trust(project, ws, interactive=True) is True

    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: False)
    assert (
        trust_mod.check_project_shell_trust("echo other", [], ws, interactive=True)
        is False
    )

    assert trust_mod.check_project_trust(project, ws, interactive=False) is True
    assert trust_mod.is_project_trusted(project, ws) is True


def test_unsaved_approval_yields_to_newer_denial_over_older_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A denial written after the approval still revokes it, stale one or not."""
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo w"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo w", env={"K": "v"})
    real_save = trust_mod._save_db
    _store_denial(project, ws, "2026-12-01T00:00:00+00:00", real_save)

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    _refuse_approval_saves(monkeypatch)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    assert trust_mod.check_project_trust(project, ws, interactive=True) is True

    _store_denial(project, ws, "2026-12-23T23:00:00+00:00", real_save)

    assert trust_mod.check_project_trust(project, ws, interactive=False) is False
    assert trust_mod.is_project_trusted(project, ws) is False


@pytest.mark.parametrize("wipe", ["delete", "truncate"])
def test_unsaved_approval_yields_to_a_wiped_trust_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wipe: str
):
    """Deleting or truncating project-trust.toml revokes an unsaved approval too.

    Same reset a user does for saved approvals (see
    ``test_external_db_delete_revokes_project_and_shell_trust``). The approval
    is not in the db, so only the wipe itself can revoke it.
    """
    ws = _write_project(tmp_path, "repo", 'context_cmd = "echo w"\n[env]\nK = "v"\n')
    project = ProjectConfig(_workspace=ws, context_cmd="echo w", env={"K": "v"})

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr(sys.stdin, "readable", lambda: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **k: True)
    real_save = _refuse_approval_saves(monkeypatch)
    # A db that already holds another workspace's entry, as on a real machine.
    other = _write_project(tmp_path, "other", 'context_cmd = "echo o"\n')
    db = trust_mod._load_db()
    db.setdefault("workspaces", {})[trust_mod._workspace_key(other)] = {
        "abc": {"approved": True, "at": "2026-12-23T00:00:00+00:00"}
    }
    real_save(db)

    assert trust_mod.check_project_trust(project, ws, interactive=True) is True
    assert trust_mod.check_project_trust(project, ws, interactive=False) is True

    if wipe == "delete":
        trust_mod._trust_db_path().unlink()
    else:
        trust_mod._trust_db_path().write_text("", encoding="utf-8")

    assert trust_mod.check_project_trust(project, ws, interactive=False) is False
    assert trust_mod.is_project_trusted(project, ws) is False
