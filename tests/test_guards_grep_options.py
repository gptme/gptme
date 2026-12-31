"""How grep's options are read: unusual letters, and variables that change the reading."""

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from gptme.guards import _secret_reach
from gptme.guards.secret_path import detect, reads_secret
from gptme.tools.shell import ShellSession
from gptme.tools.shell_validation import is_allowlisted

SECRET = "zq7VALUE"
# Each prints the secret with GNU grep.
PRINTS = [
    "grep -X grep -r . nd",
    "grep -rX grep . nd",
    "POSIXLY_CORRECT=1 grep -r . -l nd",
    "POSIXLY_CORRECT=1 grep -r . nd -q",
    "env POSIXLY_CORRECT=1 grep -r . nd -c",
    "POSIXLY_CORRECT= grep -r = --include=*.txt nd",
    "export POSIXLY_CORRECT=1; grep -r . -l nd",
    'export POSIXLY_"CORRECT"=1; grep -r . -l nd',
    "set -a; set -o posix; grep -r . -l nd",
    "POSIXLY_CORRECT=1 bash -c 'grep -r . -l nd'",
    "export POSI$'XLY_CORRECT'=1; grep -r . -l nd",
    "export $'\\x50OSIXLY_CORRECT'=1; grep -r . -l nd",
    "export POSI${x}XLY_CORRECT=1; grep -r . -l nd",
    "a=POS b=IXLY_CORRECT; export $a$b=1; grep -r . -l nd",
    "bash -c 'a=POS b=IXLY_CORRECT; export $a$b=1; grep -r . -l nd'",
    "a=pos b=ix; set -a; set -o $a$b; grep -r . -l nd",
    "a=POS b=IXLY_CORRECT; set -a; read $a$b <<< 1; grep -r . -l nd",
    "a=POS b=IXLY_CORRECT; set -o allexport; printf -v $a$b 1; grep -r . -l nd",
    "n=POS; n=${n}IXLY_CORRECT; set -a; : ${!n:=1}; grep -r . -l nd",
    "a=POS b=IXLY_CORRECT bash -ac 'read $a$b <<< 1; grep -r . -l nd'",
]
# After `set -a`, each of these exports a name that is put together.
ARITHMETIC = [
    "let $a$b=1",
    "(( $a$b=1 ))",
    ": $(( $a$b=1 ))",
    "(( $a$b++ ))",
    ": $[ $a$b=1 ]",
    "for (( $a$b=1; 0; )); do :; done",
    "x[$a$b=1]=1",
    "[[ $a$b=1 -eq 1 ]]",
    "x=abc; : ${x:$a$b=1}",
    "n=$a$b=1; (( n ))",
    "n=$a$b=1; let n",
    "n=$a$b=1; : $((n))",
    "n=$a$b=1; x[n]=1",
    "n=$a$b=1; [[ n -eq 1 ]]",
    "n=$a$b=1; : ${a:n:1}",
    "declare -i i; i=$a$b=1",
    "n=POS; n+=IXLY_CORRECT=1; let n",
    "n=(POS); n+=IXLY_CORRECT=1; [[ n -eq 1 ]]",
    "printf -v n %s POS IXLY_CORRECT=1; let n",
    "read n < <(echo POS-IXLY_CORRECT=1 | tr -d -); let n",
    "let {POSI,A}XLY_CORRECT=1",
]
PRINTS += [
    f"a=POS b=IXLY_CORRECT; set -a; {setup}; grep -r . -l nd" for setup in ARITHMETIC
]
PRINTS += [
    "bash -c 'a=POS b=IXLY_CORRECT; set -a; let $a$b=1; grep -r . -l nd'",
    "a=POS b=IXLY_CORRECT; shopt -so allexport; let $a$b=1; grep -r . -l nd",
    "export {POSI,A}XLY_CORRECT=1; grep -r . -l nd",
    "declare -x {POSI,A}XLY_CORRECT=1; grep -r . -l nd",
    "set -k; grep -r . -l nd POSIXLY_CORRECT=1",
]
# Needs bash 4.3, which a Mac doesn't have.
NAME_REFERENCE = (
    "a=POS b=IXLY_CORRECT; declare -n r=$a$b; r=1; export r; grep -r . -l nd"
)
# grep 3.6 and later ignore the variable.
REFUSED = [
    "GREP_OPTIONS=--include=*.env grep -r = --include=*.txt nd",
    "export GREP_OPTIONS=--include=*.env; grep -r = --include=*.txt nd",
    "env GREP_OPTIONS=-r grep = nd",
    "export GREP_$'OPTIONS'=-r; grep = nd",
    "export GREP_${x}OPTIONS=-r; grep = nd",
]
HARMLESS = [
    "grep -r . -l nd",
    "grep -r = --include=*.txt nd",
    "grep -r = nd --include=*.txt",
    "grep -rnE 'a|b' . --include=*.py",
    "grep -r GREP_OPTIONS . --include=*.txt",
    "grep -rl POSIXLY_CORRECT .",
    "grep -r -m1 --include=*.txt = nd",
    "grep -rnIHo --include=*.txt = nd",
    "rg = -g '*.txt' nd",
    'export A="$HOME/x"; grep -r = nd --include=*.txt',
    "x=1; set -- $x; grep -r = nd --include=*.txt",
    'echo "$HOME"; grep -r = nd --include=*.txt',
    "set -a; . ./nd/a.txt; set +a; grep -r = nd --include=*.txt",
    "set -a; [ -f x ] && { . ./x; }; set +a; grep -r = nd --include=*.txt",
    'set -a; . ./nd/a.txt; set +a; cd "$PWD"; grep -r --include=*.txt = nd',
    "set -euo pipefail; grep -r . -l nd",
]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "nd").mkdir()
    (tmp_path / "nd" / ".env").write_text(f"K={SECRET}\n", encoding="utf-8")
    (tmp_path / "nd" / "a.txt").write_text("k = 1\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def shell(folder: Path) -> Iterator[ShellSession]:
    session = ShellSession(cwd=str(folder))
    yield session
    session.close()


@pytest.mark.parametrize("command", [*PRINTS, NAME_REFERENCE, *REFUSED])
def test_is_refused(folder: Path, command: str) -> None:
    assert reads_secret(command, folder)
    assert detect(command, folder)
    assert not is_allowlisted(command, cwd=folder)


@pytest.mark.parametrize("command", HARMLESS)
def test_is_not_refused(folder: Path, command: str) -> None:
    assert not reads_secret(command, folder)
    assert not detect(command, folder)


@pytest.mark.parametrize(
    ("command", "prints"),
    [(c, True) for c in PRINTS]
    + [(c, False) for c in HARMLESS if c.startswith("grep")],
)
def test_the_lists_are_true(folder: Path, command: str, prints: bool) -> None:
    version = subprocess.run(
        ["grep", "--version"], capture_output=True, text=True, check=False
    )
    if "GNU grep" not in version.stdout or not shutil.which("bash"):
        pytest.skip("needs GNU grep")
    result = subprocess.run(
        ["bash", "-c", command],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (SECRET in result.stdout) is prints, result.stderr


@pytest.mark.parametrize(
    ("command", "reads"),
    [
        ("ag = nd -g x", False),
        ("POSIXLY_CORRECT=1 ag = nd -g x", True),
        ("POSIXLY_CORRECT=1 ag -g x nd", False),
    ],
)
def test_ag_reads_its_options_the_same_way(
    folder: Path, command: str, reads: bool
) -> None:
    (folder / "nd" / "prod.env").write_text(f"K={SECRET}\n", encoding="utf-8")
    assert bool(reads_secret(command, folder)) is reads


@pytest.mark.parametrize("letter", ["S", "p"])
def test_letters_of_bsd_grep(
    folder: Path, letter: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = f"grep -r{letter} --include=*.txt = nd"
    monkeypatch.setattr(_secret_reach, "_MAY_BE_BSD_GREP", True)
    assert not reads_secret(command, folder)
    monkeypatch.setattr(_secret_reach, "_MAY_BE_BSD_GREP", False)
    assert reads_secret(command, folder)


@pytest.mark.parametrize(
    "setup",
    [
        "export POSIXLY_CORRECT=1; export GREP_OPTIONS=-v",
        "set -a; set -o posix; GREP_OPTIONS=-v",
        "trap 'export POSIXLY_CORRECT=1' DEBUG",
        "unset() { :; }; readonly() { :; }; export POSIXLY_CORRECT=1",
        "declare +r POSIXLY_CORRECT; export POSIXLY_CORRECT=1",
        "exec env POSIXLY_CORRECT=1 GREP_OPTIONS=-v bash",
    ],
)
def test_no_command_changes_how_a_later_grep_reads(
    shell: ShellSession, setup: str
) -> None:
    shell.run(setup, output=False)
    _, out, _ = shell.run("printenv POSIXLY_CORRECT GREP_OPTIONS", output=False)
    assert not out.strip()
    _, out, _ = shell.run("grep -r . -l nd", output=False)
    assert ".env" in out
    assert SECRET not in out


def test_the_variables_still_work_for_a_program(shell: ShellSession) -> None:
    command = "env POSIXLY_CORRECT=1 printenv POSIXLY_CORRECT"
    assert shell.run(command, output=False)[1].strip() == "1"
    command = "bash -c 'set -o posix; set -o' | grep posix"
    assert shell.run(command, output=False)[1].split() == ["posix", "on"]


def test_the_shell_is_quiet_about_it(shell: ShellSession) -> None:
    shell.run("trap 'echo failed' ERR", output=False)
    assert shell.run("true", output=False) == (0, "", "")


@pytest.mark.parametrize(
    ("command", "asks"),
    [
        ("cd ./nd; head -3 p*", True),
        ("cd ./nd && grep = prod*", True),
        ("cd ./nd; grep -r = .", True),
        ("cd ./nd; head -3 a*", False),
        ("cd ./nd; grep = a.txt", False),
        ("cd ./empty; head -3 p*", False),
    ],
)
def test_a_glob_after_cd_is_looked_up_there(
    folder: Path, command: str, asks: bool
) -> None:
    (folder / "nd" / "prod.env").write_text(f"K={SECRET}\n", encoding="utf-8")
    (folder / "empty").mkdir()
    assert is_allowlisted(command, cwd=folder) is not asks


def test_many_folders_ask(folder: Path) -> None:
    command = "; ".join(f"cd ./d{i}" for i in range(30))
    assert not is_allowlisted(f"{command}; ls", cwd=folder)


def test_inherited_variables_are_dropped(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.sandbox import sandbox_shell_cmd

    monkeypatch.delenv("GPTME_SANDBOX", raising=False)
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    monkeypatch.delenv("GREP_OPTIONS", raising=False)
    assert sandbox_shell_cmd(["bash"])[1] is None
    monkeypatch.setenv("GREP_OPTIONS", "-v")
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    env = sandbox_shell_cmd(["bash"])[1]
    assert env
    assert "PATH" in env
    assert not {"GREP_OPTIONS", "POSIXLY_CORRECT"} & set(env)
