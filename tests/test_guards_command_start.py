"""The program behind the settings of env and sudo, and greps for compressed files."""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from gptme.guards._credential_output import credential_output_reason
from gptme.guards.secret_path import detect, reads_secret
from gptme.tools.shell_validation import is_allowlisted

SECRET = "zq7VALUE"
# What would change the commands in the lists below, if it came from outside.
UNSET = {"PAGER", "LESSOPEN", "x", "y", "D", "POSIXLY_CORRECT", "GREP_OPTIONS"}
SUDO = [
    "sudo A=1 grep -r KEY nd",
    "sudo -u root A=1 grep -r KEY nd",
    "sudo -E A=1 B=2 grep -r KEY nd",
    "sudo a-b=1 grep -r KEY nd",
    "sudo a/b=1 grep -r KEY nd",
    "sudo $x=1 grep -r KEY nd",
    "sudo A=1 -u root grep -r KEY nd",
    "sudo A=1 -u root B=2 cat nd/.e*",
    "sudo A=1 -- grep -r KEY nd",
    "sudo A=$(date +%s -d now) grep -r KEY nd",
    "sudo -p -- A=1 grep -r KEY nd",
    "sudo A=1 rg --hidden KEY nd",
    "sudo A=1 bash -c 'grep -r KEY nd'",
    "sudo A=1 env grep -r KEY nd",
    "sudo A=1 sudo B=2 grep -r KEY nd",
    "sudo POSIXLY_CORRECT=1 grep -r . -l nd",
    "sudo ?OSIX*=1 grep -r . -l nd",
    "sudo ?OSIX* grep -r . -l nd",
    "sudo A${x}=b/c grep -r KEY nd",
    "sudo PO${x}XLY_CORRECT=a/b grep -r . -l nd",
    "sudo $x grep -r KEY nd",
    "sudo $x $y grep -r KEY nd",
    "sudo -u root $x grep -r KEY nd",
    "sudo $x -u root grep -r KEY nd",
    "sudo $x A=1 grep -r KEY nd",
    "sudo A=1 $x grep -r KEY nd",
    "sudo -- $x grep -r KEY nd",
    "sudo $(true a) grep -r KEY nd",
    "sudo A='$(' grep -r KEY nd ')' y",
    "sudo ${x:-A=1 B=2} grep -r KEY nd",
    "sudo A=$((1 + 2)) grep -r KEY nd",
]
# Each prints the secret with x unset.
ENV = [
    "env $x grep -r KEY nd",
    "env ${x} grep -r KEY nd",
    "env -i $x grep -r KEY nd",
    "env $x -i grep -r KEY nd",
    "env $x -u A grep -r KEY nd",
    "env $x $y grep -r KEY nd",
    "env $(true) grep -r KEY nd",
    "env `true` grep -r KEY nd",
    "env $(true /a) grep -r KEY nd",
    "env $(true -a b | xargs) grep -r KEY nd",
    "env `true a b` grep -r KEY nd",
    "env $(true $(true a) b) grep -r KEY nd",
    "env A=$(date +%s -d now) grep -r KEY nd",
    "env -i A=`date +%s -d now` cat nd/.e*",
    "env A='$(' grep -r KEY nd ')'",
    "env A='$(' grep -r KEY nd ')' y",
    "env A='`' grep -r KEY nd '`' y",
    'env A="\\$(" grep -r KEY nd ")" y',
    "env A=\\$\\( grep -r KEY nd ')' y",
    "env A=$'$(' grep -r KEY nd ')' y",
    "env A=$(echo '(') grep -r KEY nd ')' y",
    "env A=$(true a)$(true b) grep -r KEY nd",
    "x=POSIXLY_CORRECT; env A='$(' $x=1 B=')' grep -r KEY nd --include=*.py",
    "env $x POSIXLY_CORRECT=1 grep -r . -l nd",
    "env $x -v grep -r KEY nd",
    "env $x -iu A grep -r KEY nd",
    "env $x --ignore-env grep -r KEY nd",
    "x=POSIXLY_CORRECT; env <<< a $x=1 grep -r KEY nd --include=*.py",
    "x=POSIXLY_CORRECT; env 2>&1 $x=1 grep -r KEY nd --include=*.py",
    "x=POSIXLY_CORRECT; env $x=1 <<< a grep -r KEY nd --include=*.py",
    'x=A=1; env "$x" grep -r KEY nd',
    "x==1; env A$x grep -r KEY nd",
    "env ${x:-A=1 B=2} grep -r KEY nd",
    "env A=${x:-1 B=2} grep -r KEY nd",
    "env A=$((1 + 2)) grep -r KEY nd",
    "env A=<(true a b) grep -r KEY nd",
    "env -u ${x:-A B=1} grep -r KEY nd",
]
PLAIN_FILES = [
    *(
        f"{compression}{grep} KEY nd/.e*"
        for compression in ("z", "bz", "xz", "lz", "zstd")
        for grep in ("grep", "egrep", "fgrep")
    ),
    *(f"{name}cat -f nd/.e*" for name in ("z", "gz", "bz", "xz", "lz", "zstd")),
    *(f"{name}less nd/.e*" for name in ("z", "bz", "xz")),
    *(f"{name}more nd/.e*" for name in ("z", "bz", "xz")),
]
A_PROGRAM_IN_A_FOLDER = [
    "env $HOME/bin/cat nd/.e*",
    'env "$HOME/bin/grep" KEY nd/.e*',
    "sudo A=1 $HOME/bin/cat nd/.e*",
]
HARMLESS = [
    "env [ -f x ]",
    "env A=1 [ -f x ]",
    "env FOO=1 grep -rn 'a.*b' . --include=*.py",
    "env -i grep -rn 'a.*b' . --include=*.py",
    "env -u FOO grep -rn 'a.*b' . --include=*.py",
    "env FOO=1 python x.py 'a*'; grep -rn KEY . --include=*.py",
    'env A=1 "$PYTHON" -m pytest',
    'env A=1 "$PYTHON" -u x.py',
    "env A=1 $MAKE -C dir",
    'env A=1 "$BIN"',
    "env $x ./run.sh",
    "env $(grep -v '^#' a.txt | xargs) python3 a.py",
    "env A=$(date +%s -d now) make",
    "env A=$(date -u +%F) make",
    "sudo A=$(date -d now) make",
    "env A=$(echo $x) make",
    "env A=$(echo $x 2>/dev/null) make all",
    "env A=$(echo $x | cut -c1) make all",
    "env A=$(printf '%s\\n' $x) make all",
    "env A=$(git describe HEAD) make all",
    "env A=$(cat a.txt b.txt) make all",
    "sudo A=$(echo $x) make all",
    "sudo A=$x make",
    "sudo A${x}=b/c make",
    "sudo a${x:=b}/tool c",
    "env $(cat a.txt) python3 a.py",
    'env -u A "$HOME/.venv/bin/python" -m pytest',
    "env $x grep -r --include=*.txt KEY nd",
    "sudo A=1 grep -r KEY nd --include=*.txt",
    "sudo A=1 grep -rn 'a.*b' . --include=*.py",
    "sudo -E grep -rn 'a.*b' . --include=*.py",
    "sudo A=1 grep KEY nd/*.txt",
    "sudo -- A=1 grep -r KEY nd",
    'sudo "$PYTHON" -m pytest',
    'sudo "$PYTHON" -u x.py',
    "sudo $BIN",
    "sudo -- $BIN --version",
    "sudo $x ./run.sh",
    "sudo $x grep -r --include=*.txt KEY nd",
    "env A=1 <<< a grep -rn 'a.*b' . --include=*.py",
    "sudo find /x -name '*.py'; grep -rn KEY . --include=*.py",
    "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y a=1.0 b*",
    "env A='$(' make ')' y",
    "sudo sed -i 's/a=`/b/' a.txt",
    "env A=${x:-1 B=2} make",
    "env A=$((1 + 2)) make",
    "sudo A=$((1 + 2)) make",
    "sudo A=${x:-1 B=2} make",
    "env ${x:-A=1 B=2} make all",
    "sudo ${x:-A=1 -u root} make all",
    "env $y ${x:-A=1 B=2} make",
    "env A=1 ${PYTHON:-uv run python} a.py",
    "env ${PYTHON:-uv run python} a.py",
    "sudo ${PYTHON:-uv run python} a.py",
    "sudo ${x:=my tool}",
    # The value of an option names no variable.
    *(
        f"{start} grep -rn KEY . --include=*.py"
        for start in (
            'sudo -u "$USER"',
            'sudo -u"$USER"',
            'sudo --user "$USER"',
            'sudo -g "$(id -gn)"',
            'sudo -Eu "$USER" A=1',
            'sudo -D "$PWD"',
            "sudo -",
            'env -C "$PWD"',
            'env -i -u "$NAME" A=1',
            'sudo -u "$USER" env -C "$PWD"',
        )
    ),
    "zgrep KEY nd/*.txt",
    "zgrep -l KEY nd/.e*",
    "zcat nd/*.txt",
]


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in UNSET:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "nd").mkdir()
    (tmp_path / "nd" / ".env").write_text(f"KEY={SECRET}\n", encoding="utf-8")
    (tmp_path / "nd" / "a.txt").write_text("KEY none\n", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("command", [*SUDO, *ENV, *PLAIN_FILES, *A_PROGRAM_IN_A_FOLDER])
def test_is_refused(folder: Path, command: str) -> None:
    assert reads_secret(command, folder)
    assert detect(command, folder)
    assert not is_allowlisted(command, cwd=folder)


@pytest.mark.parametrize(
    "start",
    [
        # Each may put `POSIXLY_CORRECT=1` before grep, which then reads every file.
        "sudo -u $x",
        'sudo -u "$@"',
        'sudo -u "${a[@]}"',
        'sudo -u "${!x}"',
        'sudo -u root "$x"',
        'sudo -u "$USER" "$x"',
        'sudo -u "$USER" "$x=1"',
        'sudo -E "$x"',
        'env -C "$PWD" "$x"',
        "env -C $x",
    ],
)
def test_a_computed_setting_is_still_noticed(folder: Path, start: str) -> None:
    assert reads_secret(f"{start} grep -rn KEY . --include=*.py", folder)


@pytest.mark.parametrize("command", HARMLESS)
def test_is_not_refused(folder: Path, command: str) -> None:
    assert not reads_secret(command, folder)
    assert not detect(command, folder)
    assert not credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "env $x env",
        "env $x -S printenv",
        "env $x --split-string=printenv",
        "env $x -v printenv",
        "env $x -S 'grep -r KEY nd'",
        "env $x -vS 'grep -r KEY nd'",
        "sudo $x printenv",
        'env "$x" printenv',
        "env $(true) bash -c env",
        "env A='$(' bash -c env ')' y",
        "env A='`' bash -c env '`' y",
        "env $(true a -b) env",
        "env A=$(date -d now) make",
        "sudo A=$(echo -n x printenv)",
        "sudo A=$(echo x printenv)",
        "sudo -E A=$x",
        "env ${x:-A=1 printenv}",
        "env ${x:-A=1 -i printenv}",
        'env ${x:-"A=1" printenv}',
        "env ${x:+A=1 printenv}",
        "env A=${x:-1 printenv}",
        "env -u ${x:-A printenv}",
        "env A=$((1 + 2)) printenv",
        "env A=<(true a b) printenv",
        "env A=$(echo -i printenv)",
        "env A=$(true -i y) printenv",
        "env A=$(true -u X y) printenv",
        "env A=$(true -uX y) printenv",
        "env A=$(true -- y) printenv",
        "sudo ${x:-A=1 printenv}",
        "sudo A=${x:-1 printenv}",
        "sudo ${x:-A=1 -u root printenv}",
        "sudo A${x}=b/c printenv",
        "env ${x:-A=1 printenv} API_KEY",
        "env ${x:-A=1 cat} nd/.env",
        "env ${x:-A=1 grep -r} KEY nd",
        "env ${x-A=1 cat} nd/.env",
        "env $y ${x:-A=1 cat} nd/.env",
        "env A=${x:-1 cat} nd/.env",
        "env -u ${x:-A cat} nd/.env",
        "sudo ${x:-A=1 printenv} API_KEY",
        "sudo ${x:-A=1 -u root cat} nd/.env",
        "sudo A=${x:-1 cat} nd/.env",
        "sudo -u ${x:-root cat} nd/.env",
        "env A=$(echo x printenv) API_KEY",
        "env A=`echo x printenv` API_KEY",
        "env A=$(/bin/echo x printenv 2>/dev/null) API_KEY",
        "env A=$(printf 'x %s' printenv) API_KEY",
        "env A=$(printf '%s ' x printenv) API_KEY",
        "env $(echo A=1 printenv) API_KEY",
        "env A=$(echo x cat) nd/.env",
        "sudo A=$(echo x printenv) API_KEY",
        "sudo A=$(echo -n x printenv) API_KEY",
        "sudo A=$(echo x cat) nd/.env",
        "env ${D}/printenv API_KEY",
        "env A=1 $HOME/bin/printenv API_KEY",
    ],
)
def test_the_environment_is_not_printed(command: str) -> None:
    assert credential_output_reason(command)


@pytest.mark.parametrize("start", ["env", "sudo"])
def test_many_expansions_take_no_long_time(start: str) -> None:
    begin = time.perf_counter()
    assert credential_output_reason(f"{start} {'${x:-a b} ' * 4000}make")
    assert time.perf_counter() - begin < 2


@pytest.mark.parametrize("command", [*ENV, *PLAIN_FILES])
def test_the_lists_are_true(folder: Path, command: str) -> None:
    program = command.split()[0]
    pager = [p for p in ("less", "more") if program.endswith(p)]
    if "=" in program:
        program = "env"
    for needed in ("bash", program, *pager):
        if not shutil.which(needed):
            pytest.skip(f"needs {needed}")
    version = subprocess.run(
        ["grep", "--version"], capture_output=True, text=True, check=False
    )
    if "GNU grep" not in version.stdout:
        pytest.skip("needs GNU grep")
    result = subprocess.run(
        ["bash", "-c", command],
        cwd=folder,
        env={k: v for k, v in os.environ.items() if k not in UNSET},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert SECRET in result.stdout, result.stderr
