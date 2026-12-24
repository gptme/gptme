"""An agent's own gptme.toml must be approved before its unattended runs use it.

Scheduled runs skip an unapproved project config, so a freshly created agent
ran without its context_cmd while ``gptme-agent doctor`` reported all passed.
"""

from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.agent.cli import main
from gptme.agent.doctor import DoctorReport, check_config_approval
from gptme.config.project import get_project_config
from gptme.config.trust import _record, compute_project_hash, trust_source


@pytest.fixture(autouse=True)
def _untrusted_workspace_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    from gptme.config import trust

    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)
    monkeypatch.setattr(trust, "_launcher_trusts_all", False)
    # The minimal workspace has no context_cmd; give it one like the template's.
    monkeypatch.setattr(
        "gptme.agent.cli.create_workspace_structure",
        lambda path, name: _workspace(Path(path)),
    )


def _workspace(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "gptme.toml").write_text('[prompt]\ncontext_cmd = "echo hi"\n')
    return tmp_path


def _approve(ws: Path) -> None:
    project = get_project_config(ws)
    assert project is not None
    _record(compute_project_hash(trust_source(project)), True, ws)


def _status(ws: Path) -> str:
    report = DoctorReport()
    check_config_approval(ws, report)
    (result,) = report.results
    return result.status


def test_doctor_warns_until_the_config_is_approved(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    assert _status(ws) == "warn"
    _approve(ws)
    assert _status(ws) == "pass"


def test_non_interactive_create_says_how_to_approve(tmp_path: Path) -> None:
    ws = tmp_path / "agent"
    result = CliRunner().invoke(main, ["create", str(ws), "--no-template"])
    assert result.exit_code == 0, result.output
    assert "gptme.toml is not approved yet" in result.output


def test_interactive_create_asks_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[Path] = []

    def approve(project, workspace, *, interactive=None):
        asked.append(workspace)
        _record(compute_project_hash(trust_source(project)), True, workspace)
        return True

    monkeypatch.setattr("gptme.agent.cli._stdin_is_tty", lambda: True)
    monkeypatch.setattr("gptme.config.trust.check_project_trust", approve)
    ws = tmp_path / "agent"
    result = CliRunner().invoke(main, ["create", str(ws), "--no-template"])

    assert result.exit_code == 0, result.output
    assert asked == [ws.resolve()]
    assert "not approved yet" not in result.output
    assert _status(ws) == "pass"


def test_shell_override_does_not_count_as_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service unit doesn't inherit GPTME_TRUST_PROJECT_SHELL."""
    monkeypatch.setattr("gptme.config.trust._launcher_trusts_all", True)
    assert _status(_workspace(tmp_path / "old")) == "warn"
    ws = tmp_path / "agent"
    result = CliRunner().invoke(main, ["create", str(ws), "--no-template"])
    assert "gptme.toml is not approved yet" in result.output, result.output
