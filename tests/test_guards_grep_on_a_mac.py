"""The grep of macOS reads some options and file name filters differently from GNU grep."""

import subprocess
import sys
from pathlib import Path

import pytest

from gptme.guards import _secret_reach
from gptme.guards.secret_path import reads_secret
from gptme.tools.shell_validation import is_allowlisted

# Each prints the secret with the grep that comes with macOS.
PRINTS_ON_A_MAC = [
    "grep -r --exclude-dir=sub/ client .",
    "grep -r --exclude-dir='*/' client sub",
    "grep -r --exclude-dir='s*' client ./sub/",
    "grep -r --include='sub/*' client sub",
    "grep -r --include='sub/*' client sub/",
    "grep -r --include='s*' client s*",
    "grep -r --include=./sub/prod.env client .",
    "grep -r --include=./sub/prod.env client",
    "grep -r --include='*/*.env' client",
    "grep -r --include-dir '*' client .",
    "grep -rF --include-d '*' client .",
    "grep -r --exclude-dir=sub --include-dir='*' client .",
    "grep -r --exclude-dir=sub --include-dir '*' client sub",
    "grep --context client sub/prod.env",
    "grep --context sub/prod.env -e client",
    "grep -e client --context sub/prod.env",
    "grep client --context sub/prod.env",
    "grep -r --context client",
    "grep --context -r client .",
    "grep --context -rS client links",
    "grep -r --context client sub",
    "grep -rS client links",
    "grep -r --exclude='[[:blank:]!-z]*' client .",
    "grep -r --exclude='[[:upper:]a-z]*' client .",
    "grep -r --exclude-dir='[[:blank:]!-z]*' client .",
    "grep -r --exclude- x client .",
    "grep -r --exclude- x client",
]
# These read no secret there, and GNU grep reads none either.
HARMLESS = [
    "grep -r --include='*.py' TODO src",
    "grep -r --include='*.py' client .",
    "grep -r --include='src/*' client src",
    "grep -r --exclude-dir=sub --exclude-dir=links client .",
    "grep -r --exclude-dir=sub client ./sub",
    "grep -r --exclude-dir='s*' client sub/",
    "grep -r --exclude='*.env' client .",
    "grep -r --exclude='[[:lower:]]*.env' client .",
    "grep -r --exclude='[a-z[:upper:]]*' client .",
    "grep -r --include='[![:upper:]a-z]*' client sub",
    "grep --context=3 client a.py",
    "grep --context client a.py",
    "grep -r --context client src",
    "grep --context -r --include='*.py' client .",
]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name in ("sub", "src", "links"):
        (tmp_path / name).mkdir()
    (tmp_path / "sub" / "prod.env").write_text("client_secret=zq7VALUE\n")
    (tmp_path / "links" / "prod.env").symlink_to(tmp_path / "sub" / "prod.env")
    for name in ("a.py", "src/b.py"):
        (tmp_path / name).write_text("client = 1  # TODO\n")
    return tmp_path


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_secret_reach, "_MAY_BE_BSD_GREP", True)


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize("command", PRINTS_ON_A_MAC)
def test_asks_on_a_mac(folder: Path, command: str) -> None:
    assert reads_secret(command, folder)
    assert not is_allowlisted(command, cwd=folder)


@pytest.mark.usefixtures("mac")
def test_operand_with_several_slashes(folder: Path) -> None:
    """Which of them the names keep may depend on the version, so both count."""
    for include in ("sub/*", "sub//*"):
        assert reads_secret(f"grep -r --include='{include}' client sub//", folder)


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize(
    "command", ["grep -r --context 3 client", "grep -r -e client --context 3"]
)
def test_context_with_a_number_reaches_this_folder(folder: Path, command: str) -> None:
    """BSD grep takes the 3 as the pattern or a file, GNU grep searches the folder."""
    assert reads_secret(command, folder)


@pytest.mark.usefixtures("mac")
def test_an_exclude_after_an_include_dir_still_counts(folder: Path) -> None:
    command = "grep -r --include-dir='*' --exclude-dir=sub --exclude-dir=links client ."
    assert not reads_secret(command, folder)


@pytest.mark.usefixtures("mac")
@pytest.mark.parametrize("command", HARMLESS)
def test_does_not_ask_on_a_mac(folder: Path, command: str) -> None:
    assert not reads_secret(command, folder)
    assert is_allowlisted(command, cwd=folder)


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --exclude-dir=sub/ client .",
        "grep -r --include='sub/*' client sub",
        "grep -r --exclude='[[:upper:]a-z]*' client .",
    ],
)
def test_gnu_grep_keeps_its_own_rules(
    folder: Path, command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_secret_reach, "_MAY_BE_BSD_GREP", False)
    assert not reads_secret(command, folder)


@pytest.mark.skipif(sys.platform != "darwin", reason="needs the grep of macOS")
@pytest.mark.parametrize(
    ("command", "prints"),
    [(c, True) for c in PRINTS_ON_A_MAC] + [(c, False) for c in HARMLESS],
)
def test_the_lists_are_true(folder: Path, command: str, prints: bool) -> None:
    result = subprocess.run(
        ["/bin/bash", "-c", command.replace("grep", "/usr/bin/grep", 1)],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ("zq7VALUE" in result.stdout) is prints, result.stderr
