"""grep and the shell read a pattern in their own way, and a glob can give an option."""

import ctypes
import itertools
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gptme.guards._glob_reading import (
    bash_glob_pattern,
    filter_matches,
    is_unclear_in_grep,
)
from gptme.guards._secret_reach import _glob_patterns, _may_give_option
from gptme.guards.secret_path import reads_secret
from gptme.tools.shell_validation import is_allowlisted

# The C library that the tests compare with is the one that grep uses here.
BSD = sys.platform == "darwin"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "prod.env").write_text("client_secret=zq7VALUE\n")
    (tmp_path / "a.py").write_text("client = 1\n")
    return tmp_path


def _prints_secret(folder: Path, command: str) -> bool:
    result = subprocess.run(
        ["bash", "-c", command],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    return "zq7VALUE" in result.stdout


@pytest.mark.parametrize(
    "command",
    [
        r"grep -r --include='\p*' client .",
        "grep -r --include='[[:lower:]]rod.env' client .",
        "grep -r --include='*[[:punct:]]env' client .",
        "grep -r --include='[[=p=]]*' client .",
        "grep -r --exclude='[[:upper:]]*' client .",
        r"grep -r --exclude='\P*' client .",
        "grep -r --exclude-dir='[[:digit:]]*' client .",
        # grep has no such class, and reads `!` and `-` here as themselves.
        "grep -r --exclude='[[:word:]]*' client .",
        "grep -r --exclude='[[:ascii:]]*' client .",
        "grep -r --exclude-dir='[[:word:]]*' client .",
        "grep -r --exclude='[[=!=]x]*' client .",
        "grep -r --exclude='[[.!.]x]*' client .",
        "grep -r --exclude='[a[=-=]z]*' client .",
        "grep -r --exclude='[!*[:digit:]*' client .",
        "grep -r --exclude='[[:lower:]=[.]rod.env' client .",
        # A `]` right after `[` is a member, so these brackets never end.
        "grep -r --exclude='*[][:lower:][:upper:]' client .",
        "grep -r --exclude='[][:alpha:][:space:]*' client .",
        "grep -r --exclude='[!][:upper:][:digit:]*' client .",
        "grep -r --exclude-dir='[][:lower:][:upper:]*' client .",
        "grep -r --exclude='[x-.!]*' client .",
        # A `-` after a class is itself, and makes no range with what follows.
        "grep -r --exclude='[[:blank:]-z]*' client .",
        "grep -r --exclude-dir='[[:blank:]-z]*' client .",
        "grep -r --include='[![:blank:]-z]*' client .",
        "cat sub/[![:blank:]-z]*",
        "cat sub/[![=a=]-z]*",
        "cat sub/[[=!=]p]*",
        "cat sub/[[.hyphen.]p]*",
        "cat sub/[![:nothing:]]*",
        # A range up to a class ends at its `[`, and the next `]` ends the brackets.
        "cat sub/[o-[:alpha:]*[v]",
        "cat sub/[o-[=p=]*[v]",
        "cat sub/[x-[:alpha:][.r.]od.env",
        "cat [r-[:space:]*[b]/prod.env",
        "grep client sub/[o-[:alpha:]*[v]",
        "cat sub/[[=p=][:a-[..]]*",
        "cat sub/[[:alpha:]]*",
        "cat s[[:lower:]]b/p*",
        "grep client sub/[![:upper:]]*",
    ],
)
def test_pattern_that_python_reads_differently(folder: Path, command: str) -> None:
    if sys.platform == "linux":  # some of them print nothing on a Mac
        assert _prints_secret(folder, command)
    assert reads_secret(command, folder)
    assert not is_allowlisted(command, folder)


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --exclude='[[:lower:]]*.env' client .",
        "grep -r --include='[[:lower:]]*.py' client .",
        "grep -r --include='[[:digit:]]*' client .",
    ],
)
def test_class_that_leaves_the_secret_file_out(folder: Path, command: str) -> None:
    assert not _prints_secret(folder, command)
    assert not reads_secret(command, folder)
    assert is_allowlisted(command, folder)


@pytest.mark.parametrize(
    ("name", "command"),
    [
        ("-m", "grep -r client [-]m 3"),
        ("-m", "grep -r client ?m 3"),
        ("-m", "grep -r client -* 3"),
        ("-r", "grep client [-]r"),
        ("-v", "grep -r zzz [-]v ."),
        ("-e", "grep -r zzz [-]e client ."),
        ("-e", "grep -r client [-]e --exclude=*.env -e client ."),
        ("-e", "grep -r client [-]e -l -e client ."),
        # The first glob is before the `--`, or takes it as its value.
        ("-r", "grep client [-]r -- s*"),
        ("-e", "grep -r [-]e -- [-]e client ."),
    ],
)
def test_file_named_like_an_option(folder: Path, name: str, command: str) -> None:
    (folder / name).touch()
    assert _prints_secret(folder, command)
    assert reads_secret(command, folder)
    assert not is_allowlisted(command, folder)


def test_file_named_like_the_option_that_follows_links(tmp_path: Path) -> None:
    (tmp_path / "prod.env").write_text("client_secret=zq7VALUE\n")
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "leak").symlink_to(tmp_path / "prod.env")
    (folder / "-R").touch()
    command = "grep client [-]R"
    if sys.platform == "linux":  # it prints nothing on a Mac
        assert _prints_secret(folder, command)
    assert reads_secret(command, folder)
    assert not is_allowlisted(command, folder)


@pytest.mark.parametrize("name", ["-D", "--debug"])
def test_file_named_like_the_debug_option_of_ag(tmp_path: Path, name: str) -> None:
    """With it, ag prints the ignore files it loads. Any can be a link to a secret."""
    (tmp_path / "a.py").write_text("client = 1\n")
    assert not reads_secret("ag client *", tmp_path)
    (tmp_path / name).touch()
    for command in ("ag client -*", f"ag client [-]{name[1:]}"):
        assert reads_secret(command, tmp_path)
        assert not is_allowlisted(command, tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --include='[[:alpha:]]*' client .",
        "grep -r --include='[![:alpha:]]*' client .",
        "grep -r --include='?.env' client .",
        "grep -r --include='??.env' client .",
        "grep -r --exclude='[[:alpha:]]*' client .",
        "cat sub/[[:alpha:]]*",
        "cat sub/[[:lower:]_-]*",
        "cat sub/[![:alpha:]]*",
        "cat sub/[^[:alpha:]]*",
    ],
)
def test_name_beyond_ascii(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """The locale decides whether `é` is a letter, and one character or two."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "é.env").write_text("client_secret=zq7VALUE\n")
    printed = []
    for locale in ("C", "C.UTF-8"):
        monkeypatch.setenv("LC_ALL", locale)
        printed.append(_prints_secret(tmp_path, command))
    assert any(printed)
    assert reads_secret(command, tmp_path)
    assert not is_allowlisted(command, tmp_path)


def test_filter_without_brackets_still_counts_beyond_ascii(tmp_path: Path) -> None:
    (tmp_path / "é.env").write_text("client_secret=zq7VALUE\n")
    command = "grep -r --exclude='*.env' client ."
    assert not _prints_secret(tmp_path, command)
    assert not reads_secret(command, tmp_path)


def test_too_many_files_to_look_for_an_option(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (folder / "-m").touch()
    monkeypatch.setattr("gptme.guards._secret_reach._NAME_LIMIT", 1)
    assert _may_give_option(["[-]m"], folder)


@pytest.mark.parametrize(
    "command",
    [
        "grep client ./*",
        "grep client *.py",
        "grep -r client *.py",
        "grep -l -- client *",
        "grep -- client [-]m",
    ],
)
def test_file_named_like_an_option_is_not_matched(folder: Path, command: str) -> None:
    (folder / "-m").touch()
    assert not _prints_secret(folder, command)
    assert not reads_secret(command, folder)


@pytest.mark.parametrize(
    ("name", "option"),
    [
        ("prod.env", "--exclude prod[[:nothing:]]env"),
        ("prod.env", "--exclude prod[[:blank:]-z]env"),
        ("prod.env", "--exclude prod[[=ab=]]env"),
        ("sub/x.env", "--exclude-dir s[[:nothing:]]b"),
        ("érod.env", "--exclude [[:alpha:]]rod.env"),
        ("érod.env", "--exclude ?rod.env"),
    ],
)
def test_exclude_that_the_shell_may_not_expand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, option: str
) -> None:
    """The guard finds one match for the glob, but bash hands it to grep unchanged."""
    monkeypatch.setenv("LC_ALL", "C")
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).write_text("client_secret=zq7VALUE\n")
    (tmp_path / "a.py").write_text("client = 1\n")
    command = f"grep -r {option} client ."
    assert _prints_secret(tmp_path, command)
    assert reads_secret(command, tmp_path)
    assert not is_allowlisted(command, tmp_path)


@pytest.mark.parametrize(
    "glob",
    [
        '[[":"lower:]]rod.env',
        "[[\\:lower:]]rod.env",
        "[[:lower':'x]]rod.env",
        '[l"]"x]]rod.env',
    ],
)
def test_exclude_with_a_quoted_character_in_brackets(tmp_path: Path, glob: str) -> None:
    """Quoted, it is no part of a class and doesn't end the brackets."""
    (tmp_path / "prod.env").write_text("client_secret=zq7VALUE\n")
    (tmp_path / "l]rod.env").touch()
    command = f"grep -r --exclude {glob} client ."
    assert _prints_secret(tmp_path, command)
    assert reads_secret(command, tmp_path)
    assert not is_allowlisted(command, tmp_path)


@pytest.mark.parametrize(
    "glob",
    [
        '[[":"lower:]].env',
        '[[":"alpha:]]*',
        "[[:alpha:']']*",
        '[x[":"alpha:]]*',
        '[:"]"]].env',
        '":"]*',
    ],
)
def test_read_with_a_quoted_character_in_brackets(tmp_path: Path, glob: str) -> None:
    (tmp_path / ":].env").write_text("client_secret=zq7VALUE\n")
    command = f"cat {glob}"
    assert _prints_secret(tmp_path, command)
    assert reads_secret(command, tmp_path)


def test_quoted_character_outside_brackets_leaves_the_glob_exact() -> None:
    assert _glob_patterns("[0-9]*'-x'.log") == ["[0-9]*-x.log"]
    assert _glob_patterns("'*'[ab]/\\[c") == ["[*][ab]/[[]c"]


@pytest.mark.parametrize("glob", ["pro?.env", "[[:lower:]]rod.env", "p*"])
def test_exclude_that_the_shell_expands_to_the_secret_file(
    tmp_path: Path, glob: str
) -> None:
    (tmp_path / "prod.env").write_text("client_secret=zq7VALUE\n")
    (tmp_path / "a.py").write_text("client = 1\n")
    command = f"grep -r --exclude {glob} client ."
    assert not _prints_secret(tmp_path, command)
    assert not reads_secret(command, tmp_path)


def test_filters_match_as_in_the_c_library() -> None:
    libc = ctypes.CDLL(None)
    names = ["prod.env", ".env", "Prod1", "a b", "9", "_x", "-", "^p", "]", "a:l"]
    parts = ["[[:%s:]]", "[![:%s:]]", "[a[:%s:]-]", "[[:%s:]_9]"]
    classes = "alnum alpha blank digit graph lower print punct space upper xdigit"
    patterns = [
        before + part % kind + after
        for part in parts
        for kind in classes.split()
        for before in ("", "?", "*")
        for after in ("", "*", "rod.env")
    ]
    different = [
        (name, pattern)
        for name in names
        for pattern in patterns
        if filter_matches(name, pattern, include=True, bsd=BSD)
        != (libc.fnmatch(pattern.encode(), name.encode(), 0) == 0)
    ]
    assert different == []


def test_no_filter_hides_a_file_that_the_c_library_keeps() -> None:
    libc = ctypes.CDLL(None)
    names = ["prod.env", ".env", "Prod1", "9", "_x", "-", "^p", "~"]
    parts = ["[:blank:]", "[:cntrl:]", "[:lower:]", "-", "!", "^", "z", ".", "]"]
    patterns = [
        f"[{''.join(inside)}]*"
        for count in range(1, 5)
        for inside in itertools.product(parts, repeat=count)
    ]
    wrong = []
    for pattern in patterns:
        for name in names:
            matches = libc.fnmatch(pattern.encode(), name.encode(), 0) == 0
            if not matches and filter_matches(name, pattern, include=False, bsd=BSD):
                wrong.append((name, pattern, "exclude"))
            if matches and not filter_matches(name, pattern, include=True, bsd=BSD):
                wrong.append((name, pattern, "include"))
    assert wrong == []


@pytest.mark.parametrize(
    "pattern",
    [
        "]" + "[[:lower" * 8000,
        "[" * 40000 + "]",
        "[" + "[:a:]" * 8000 + "[",
        "[" * 40000,
        "[]" * 20000,
        "[]" + "[:a:]" * 8000,
    ],
)
def test_long_pattern_is_read_quickly(pattern: str) -> None:
    start = time.process_time()
    bash_glob_pattern(pattern)
    is_unclear_in_grep(pattern)
    assert time.process_time() - start < 1
