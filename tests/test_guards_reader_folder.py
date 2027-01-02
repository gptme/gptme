"""Which folder and which options a reader in a shell command really has."""

import os
import time
from functools import partial
from pathlib import Path

import pytest

from gptme.guards import check

# Whether a folder is slow to search is another rule's question.
_SKIP = ("wide-search",)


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
    decision = check(command, cwd=Path.cwd(), env={}, skip=_SKIP)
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
        "cd ~ || exit; cat .ssh/deploy",
        "{ cd ~; cat .ssh/deploy; }",
        "if true; then cd ~; cat .ssh/deploy; fi",
        "for i in 1; do cd ~; cat .ssh/deploy; done",
        "if cd ~; then cat .ssh/deploy; fi",
        "cd ~ 2>/dev/null && cat .ssh/deploy",
        "cd ~>/dev/null && cat .ssh/deploy",
        "cd ~ &>/dev/null; cat .ssh/deploy",
        "cd ~ >/dev/null 2>&1 && cat .ssh/deploy",
        "cd 2>/dev/null; cat .ssh/deploy",
        "cd -P ~ && cat .ssh/deploy",
        "cd -L -- ~ && cat .ssh/deploy",
        "command cd ~; cat .ssh/deploy",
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
        # Only the shell knows these folders, quoted or not.
        "cd ~ && cd $(mktemp -d) && cat .ssh/deploy",
        'cd ~ && cd "$(mktemp -d)" && cat .ssh/deploy',
        "cd ~ && cd `mktemp -d` && cat .ssh/deploy",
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
    for text in (
        "cd " + "a2>" * 5000 + "a x",
        "cd 2>&1--2>&" * 5000,
        "cd" + " 2>2" * 5000,
        "then " * 5000,
        "cd " + "2>&1 " * 5000,
        "cd" + " -P" * 5000,
    ):
        _denied(text + "|")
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
    assert _denied("r''g x ~")
    assert _denied("$'r\\x67' x ~")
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


@pytest.mark.parametrize("option", ["--count", "-l", "-q", "--files"])
def test_a_quieter_ripgrep_config_file_excuses_nothing(
    home: Path, monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    config = home / "ripgreprc"
    config.write_text(f"{option}\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(config))
    for command in (
        "rg --hidden x ~",
        "rg --hidden x ~ --no-config",
        "RIPGREP_CONFIG_PATH=/dev/null rg --hidden x ~",
        "env -u RIPGREP_CONFIG_PATH rg --hidden x ~",
    ):
        assert _denied(command), command


@pytest.mark.timeout(20)
def test_a_pipe_as_ripgrep_config_file_does_not_block(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.mkfifo(home / "ripgreprc")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(home / "ripgreprc"))
    assert not _denied("rg x ~/notes")
    assert _denied("rg --hidden x ~")


def test_a_relative_ripgrep_config_file_starts_at_the_command_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (home / "work" / "ripgreprc").write_text("--hidden\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", "ripgreprc")
    monkeypatch.chdir(home / "notes")
    decide = partial(check, "rg x ~", env={}, skip=_SKIP)
    assert decide(cwd=home / "work").action == "deny"
    assert decide(cwd=home / "notes").action != "deny"
