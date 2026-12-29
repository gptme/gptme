"""Which folder and which options a reader in a shell command really has."""

import time
from pathlib import Path

import pytest

from gptme.guards import check


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    for folder in (".ssh", "work/src", "notes"):
        (home / folder).mkdir(parents=True)
    (home / ".ssh" / "deploy").write_text("x --no-config\n", encoding="utf-8")
    (home / "notes" / "a.md").write_text("x\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)
    monkeypatch.chdir(home / "work")
    return home


def _denied(command: str) -> bool:
    decision = check(command, cwd=Path.cwd(), env={})
    assert decision.rule in ("", "secret-path"), decision
    return decision.action == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "cd ~ && cat .ssh/deploy",
        "cd ~; cat .ssh/deploy",
        "cd ~\ncat .ssh/deploy",
        "cd && cat .ssh/deploy",
        "cd -- ~ && cat .ssh/deploy",
        "cd $HOME && cat .ssh/deploy",
        'cd "$HOME" && cat .ssh/deploy',
        "cd .. && cat .ssh/deploy",
        "cd src && cat ../../.ssh/deploy",
        "ls; cd ~ && cat .ssh/deploy",
        "(cd ~ && cat .ssh/deploy)",
        "cd ~ && cd .ssh && cat deploy",
        "cd src; cd ../..; cd .ssh; ls",
        "cd ~ && head -1 < .ssh/deploy",
        "cd ~ && rg --hidden x",
        "cd -; cd ~ && cat .ssh/deploy",
        'cd "$NO_SUCH"; cd ~ && cat .ssh/deploy',
        "cd $NO_SUCH/x; cd src; cd ~ && cat .ssh/deploy",
        "cd .; " * 16 + "cd ~ && cat .ssh/deploy",
        "cd .; " * 63 + "cd ~ && cat .ssh/deploy",
        "cd .; " * 100 + "cd ~ && cat .ssh/deploy",
    ],
)
def test_a_command_after_cd_is_judged_there(home: Path, command: str) -> None:
    assert _denied(command)


@pytest.mark.parametrize(
    "command",
    [
        "cd ~ && cat notes/a.md",
        "cd ~ && ls",
        "cd src && cat .ssh/deploy",
        "cd ~/notes && grep -rn x .",
        "cd '~' && cat .ssh/deploy",
        "cd - && cat .ssh/deploy",
        "cd .; " * 64 + "cat .ssh/deploy",
        "abcd ~ && cat .ssh/deploy",
    ],
)
def test_other_folders_stay_readable(home: Path, command: str) -> None:
    assert not _denied(command)


def test_many_cds_are_judged_quickly(home: Path) -> None:
    start = time.monotonic()
    assert _denied("cd a; " * 5000)
    assert not _denied("cd a; " * 64)
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("option", ["--hidden", "-.", "-uu", "# all\n\n  --hidden  "])
def test_ripgrep_config_file_counts(
    home: Path, monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    assert not _denied("rg x ~")
    config = home / "ripgreprc"
    config.write_text(f"--smart-case\n{option}\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(config))
    assert _denied("rg x ~")
    assert not _denied("rg --no-config x ~")
    assert _denied("rg -e x -e --no-config ~")
    assert _denied("rg -- --no-config ~")
    assert not _denied("rg x ~/notes")
    assert not _denied("grep x ~/notes/a.md")


def test_unreadable_ripgrep_config_file(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(home / "missing"))
    assert not _denied("rg x ~/notes")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(home))
    assert not _denied("rg x ~/notes")
