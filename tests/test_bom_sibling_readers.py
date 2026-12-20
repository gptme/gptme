"""TOML readers that must accept a UTF-8 BOM (Windows editors add one), like #6279's loaders."""

from pathlib import Path

import pytest

BOM = b"\xef\xbb\xbf"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(BOM + text.encode())
    return path


def test_doctor_gptme_toml_accepts_bom(tmp_path):
    from gptme.agent.doctor import DoctorReport, check_gptme_toml

    _write(tmp_path / "gptme.toml", '[agent]\nname = "x"\n')
    report = DoctorReport()
    check_gptme_toml(tmp_path, report)
    assert not [r for r in report.results if r.status == "fail"]


def test_toml_profile_accepts_bom(tmp_path):
    from gptme.profiles import _load_toml_profiles

    _write(tmp_path / "p.toml", 'name = "p1"\ndescription = "d"\n')
    assert "p1" in _load_toml_profiles(tmp_path)


def test_hooks_lesson_dirs_accepts_bom(tmp_path):
    from gptme.cli.cmd_hooks import _load_lesson_dirs

    _write(tmp_path / "gptme.toml", '[lessons]\ndirs = ["mylessons"]\n')
    assert _load_lesson_dirs(tmp_path) == [tmp_path / "mylessons"]


def test_context_files_config_accepts_bom(tmp_path):
    from click.testing import CliRunner

    from gptme.cli.util import main

    _write(tmp_path / "gptme.toml", 'files = ["a.md"]\n')
    (tmp_path / "a.md").write_text("x")
    r = CliRunner().invoke(
        main, ["context", "files", "--config", str(tmp_path / "gptme.toml")]
    )
    assert r.exit_code == 0, r.output
    assert "a.md" in r.output


def test_resume_session_name_accepts_bom(tmp_path):
    from gptme.cli.cmd_resume import _session_name

    d = tmp_path / "dirname"
    _write(d / "config.toml", '[chat]\nname = "pretty"\n')
    assert _session_name(d) == "pretty"


def test_server_user_mcp_config_accepts_bom(tmp_path, monkeypatch):
    pytest.importorskip("flask")
    import gptme.config.user as U
    from gptme.server import api_v2

    cfg = _write(
        tmp_path / "config.toml", '[user]\nname = "u"\n\n[mcp]\nenabled = true\n'
    )
    monkeypatch.setattr(U, "config_path", str(cfg))
    api_v2._read_user_mcp_config()  # EmptyKeyError (-> 500) before the fix


def test_agent_workspace_merge_accepts_bom_and_writes_utf8(tmp_path):
    from gptme.agent.workspace import _merge_project_config

    cfg = _write(tmp_path / "gptme.toml", '[prompt]\nfiles = ["README.md"]\n')
    _merge_project_config(tmp_path, "Agenté", None)
    raw = cfg.read_bytes()
    assert not raw.startswith(BOM)
    assert 'name = "Agenté"' in raw.decode("utf-8")
    assert "README.md" in raw.decode("utf-8")


def test_trust_db_accepts_bom(tmp_path, monkeypatch):
    from gptme.config import trust

    db = _write(tmp_path / "project-trust.toml", '[shell]\nabc = "x"\n')
    monkeypatch.setattr(trust, "_trust_db_path", lambda: db)
    assert trust._load_db() == {"shell": {"abc": "x"}}


def test_credentials_accept_bom(tmp_path):
    from gptme.credentials import _load_credentials_doc

    creds = _write(tmp_path / "credentials.toml", '[api_keys]\nopenai = "k"\n')
    assert _load_credentials_doc(creds)["api_keys"]["openai"] == "k"


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("credentials.toml", '[api_keys]\nopenai = "k"\n'),
        ("config.toml", '[env]\nX = "1"\n'),
    ],
)
def test_doctor_config_audit_accepts_bom(tmp_path, name, text):
    """The doctor audit must judge the same files the loaders now accept."""
    from gptme.config.validate import detect_config_problems

    _write(tmp_path / name, text)
    assert detect_config_problems(config_root=tmp_path) == []


@pytest.mark.parametrize("strict", [False, True])
def test_conversation_metadata_sidecar_accepts_bom(tmp_path, strict):
    from gptme.logmanager.metadata import METADATA_FILENAME, read_metadata

    _write(tmp_path / METADATA_FILENAME, 'tags = ["a"]\nstarred = true\n')
    md = read_metadata(tmp_path, strict=strict)  # was silent defaults / raise
    assert md.tags == ["a"]
    assert md.starred is True


CORRUPT_PROVIDERS_TOML = """\
providers = [name = "fixture"
base_url = "http://127.0.0.1:37453/v1"
]
"""


@pytest.mark.parametrize(
    "prefix",
    ["", 'model = "openai/gpt-4o-mini"\n'],
    ids=["providers-first-line", "providers-after-settings"],
)
def test_doctor_providers_repair_accepts_bom(tmp_path, prefix):
    """The audit recommends `gptme-doctor --fix` for a BOM file; --fix must work.

    detect_config_problems decodes as utf-8-sig, so it sees the corrupt
    providers array and asks for a repair. fix_providers_corruption used to
    decode as plain utf-8, keeping U+FEFF and never matching the block.
    """
    from gptme.config.validate import (
        detect_config_problems,
        fix_providers_corruption,
    )

    cfg = _write(tmp_path / "config.toml", prefix + CORRUPT_PROVIDERS_TOML)
    problems = [
        p
        for p in detect_config_problems(config_root=tmp_path)
        if p.name == "providers-not-array"
    ]
    assert problems, "audit must flag the corrupt array it can decode"
    assert problems[0].repair_cmd == "gptme-doctor --fix"

    fix_providers_corruption(cfg)  # ValueError("no safe providers repair") before

    import tomllib

    parsed = tomllib.loads(cfg.read_text(encoding="utf-8"))
    assert parsed["providers"] == [
        {
            "name": "fixture",
            "base_url": "http://127.0.0.1:37453/v1",
        }
    ]
    if prefix:
        assert parsed["model"] == "openai/gpt-4o-mini"
    assert not any(
        p.name == "providers-not-array"
        for p in detect_config_problems(config_root=tmp_path)
    )


def test_hooks_lesson_dirs_accepts_legacy_encoding(tmp_path):
    """A latin-1 gptme.toml must not make the hook ignore configured dirs.

    doctor and `context files` read this file through _read_config_text, so a
    legacy-encoded [lessons] table parses there; a strict decode here raised
    UnicodeDecodeError, which the hook swallowed and fell back to
    workspace/lessons.
    """
    from gptme.cli.cmd_hooks import _load_lesson_dirs

    (tmp_path / "gptme.toml").write_bytes(
        b'# caf\xe9\n[lessons]\ndirs = ["mylessons"]\n'
    )
    assert _load_lesson_dirs(tmp_path) == [tmp_path / "mylessons"]
