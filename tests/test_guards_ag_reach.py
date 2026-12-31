"""Which files the silver searcher (``ag``) prints, as checked against ag 2.2.0."""

from pathlib import Path
from typing import Any

import pytest

from gptme.guards import _secret_reach
from gptme.guards._secret_reach import find_secret_reach
from gptme.guards.secret_path import reads_secret
from gptme.tools.shell_flags import flags_permitted
from gptme.tools.shell_validation import is_allowlisted


@pytest.fixture
def gnu_grep(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rules of GNU grep, also when the tests run on a Mac."""
    monkeypatch.setattr(_secret_reach, "_MAY_BE_BSD_GREP", False)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("# API note\nAPI_KEY=synthetic\n")
    (tmp_path / "prod.env").write_text("client_secret=synthetic\n")
    (tmp_path / "notes.txt").write_text("a token is needed\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("api_key = load()\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.env").write_text("TOKEN=synthetic\nN=éSECRET=synthetic\n")
    (tmp_path / "link.txt").symlink_to(".env")
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        # Without a path, and in subfolders.
        "ag client_secret",
        "ag TOKEN",
        "ag token .",  # smart case is the default
        "ag -s -i Client_Secret",
        # Hidden files need one of these; a single -u is enough.
        "ag --hidden api_key",
        "ag -u api_key",
        "ag -iu API_key",
        # -f follows links to files.
        "ag -f api_key",
        # Context prints the lines around a harmless match.
        "ag -C 'API note' .env",
        "ag -A 1 'API note' .env",
        "ag --context 'API note' .env",
        # The value of an option is not the search pattern.
        "ag -G env client_secret",
        "ag -m 1 client_secret",
        "ag --color-match 30 client_secret",
        "ag --context 2 -v",
        # Unlike grep -w, a word boundary is enough.
        "ag -w = prod.env",
        "ag -w SECRET sub",
        # -g lists a folder, but prints a file it is given, also from stdin.
        "ag -g x prod.env",
        "ag -g x < prod.env",
        "ag -l --passthrough zzz < prod.env",
        # These search the folder although something is piped in.
        "echo x | ag --vimgrep client_secret",
        "echo x | ag --search-files client_secret",
        "printf '' | xargs ag client_secret",
    ],
)
def test_ag_that_prints_a_secret_asks(project: Path, command: str) -> None:
    assert reads_secret(command, project)
    assert not is_allowlisted(command)


@pytest.mark.parametrize(
    "command",
    [
        "ag load",
        "ag api_key",  # .env is hidden, link.txt is a link
        "ag -a api_key",  # -a does not search hidden files
        "ag --hidden load",
        "ag -s API_key --hidden",
        "ag client_secret src",
        "ag --hidden -w KEY",
        "ag -f --nofollow api_key",
        "ag --passthrough load",
        # Names and counts only.
        "ag -l client_secret",
        "ag -L client_secret",
        "ag -c client_secret",
        "ag --stats-only client_secret",
        "ag -g env",
        "ag -g env sub",
        # Only the comment in .env matches, and only that line is printed.
        "ag -C 0 'API note' .env",
        "echo x | ag client_secret",
        "echo x | env ag client_secret",
    ],
)
def test_ag_that_prints_no_secret_is_not_a_read(project: Path, command: str) -> None:
    assert not reads_secret(command, project)


@pytest.mark.parametrize(
    "command",
    ["ag load", "ag api_key", "ag --hidden load", "ag -l client_secret", "ag -g env"],
)
def test_ordinary_ag_still_runs_unasked(project: Path, command: str) -> None:
    assert is_allowlisted(command)


@pytest.mark.parametrize(
    "command",
    [
        "ag --hid api_key",
        "ag --unres api_key",
        "ag --foll api_key",
        "ag --cont 'API note' .env",
        "ag --max 1 client_secret",
        "ag --file-s env client_secret",
        "ag --filename-p x prod.env",
        # Two names for one option are not ambiguous.
        "ag --pass zzz < prod.env",
        "ag --passthru zzz < prod.env",
        "echo x | ag --vimg client_secret",
    ],
)
def test_ag_accepts_any_unique_start_of_a_long_option(
    project: Path, command: str
) -> None:
    assert reads_secret(command, project)
    assert not is_allowlisted(command)


def test_ag_shortened_option_that_prints_no_secret(project: Path) -> None:
    assert not reads_secret("ag --files-witho client_secret", project)
    assert not reads_secret("ag --cou client_secret", project)
    # Ambiguous (--heading, --help, --hidden): ag refuses it.
    assert not reads_secret("ag --h api_key", project)


def test_ag_debug_output_asks(project: Path) -> None:
    """It prints every line of the ignore file, here through a glob."""
    assert not is_allowlisted("ag -D -p pr* load")
    assert not is_allowlisted("ag -Dp pr* load")


@pytest.mark.parametrize(
    "options",
    [
        "-D -p prod.env",
        "-Dp prod.env",
        "-Dpprod.env",
        "-p prod.env -D",
        "-p 'prod.env' -l -D",
        "-p notes.txt -p prod.env -D",
        "-D -p pr*.env",
        "--debug --path-to-ignore prod.env",
        "--debug --path-to-ignore=prod.env",
        "--deb --path='prod.env'",
        # Without -p too: .ignore, .gitignore and core.excludesfile can lead to a secret.
        "-D",
        "-Dl",
        "-uD",
        "--debug",
    ],
)
def test_ag_debug_prints_ignore_files(project: Path, options: str) -> None:
    # The word is in no file: ignore files are printed whatever the pattern is.
    assert reads_secret(f"ag {options} nowhere", project)


@pytest.mark.parametrize("options", ["-p prod.env", "--path-to-ignore=prod.env"])
def test_ag_ignore_file_is_printed_only_with_debug(project: Path, options: str) -> None:
    assert not reads_secret(f"ag {options} nowhere", project)


@pytest.mark.parametrize("context", ["-A", "-B", "-C", "-iC"])
def test_ag_option_after_a_context_option_is_checked(
    project: Path, context: str
) -> None:
    """ag takes only a number as the value, and reads any other word as usual."""
    assert not is_allowlisted(f"ag {context} -D -p pr* load")
    assert not is_allowlisted(f"ag {context} -z TODO")
    assert is_allowlisted(f"ag {context} 2 TODO")
    assert is_allowlisted(f"ag {context} TODO")
    assert is_allowlisted(f"ag {context} -i TODO")


@pytest.mark.parametrize("context", ["-C", "-uC", "--after", "--before", "--context"])
@pytest.mark.parametrize("option", ["-D -p pr*", "-uD -p pr*", "-z"])
def test_ag_option_after_any_context_option_asks(
    project: Path, context: str, option: str
) -> None:
    # The word is in no file, so only the option itself can be the reason to ask.
    assert not is_allowlisted(f"ag {context} {option} nowhere")


@pytest.mark.parametrize("context", ["--after", "--before", "--context"])
def test_ag_long_context_option_takes_only_an_attached_value(
    project: Path, context: str
) -> None:
    assert not is_allowlisted(f"ag -C {context} -D -p pr* nowhere")
    assert is_allowlisted(f"ag {context} TODO")
    assert is_allowlisted(f"ag {context}=2 TODO")
    assert is_allowlisted(f"ag {context} -i TODO")
    assert is_allowlisted(f"ag TODO {context}")


@pytest.mark.parametrize(
    "options",
    [
        "-C 99999999999999999999",
        "-A 9223372036854775808",
        "-B +9223372036854775808",
        "-C -9223372036854775809",
        "-uC 99999999999999999999",
        "-C99999999999999999999",
        "--context=99999999999999999999",
        # ag gives back every later value too, also after a word that only starts
        # with such a number.
        "-A 99999999999999999999 -C 2",
        "-C 2 -A 99999999999999999999",
        "-A 99999999999999999999x -C 2",
        # The other options that take a number have the same effect.
        "-m 99999999999999999999 -C 1",
        "-m99999999999999999999 -C 1",
        "-um 99999999999999999999 -C 1",
        "-m -99999999999999999999 -C 1",
        "-m 99999999999999999999x -C 1",
        "--max-count=99999999999999999999 -A 1",
        "--max-count 99999999999999999999 -A 1",
        "--depth=99999999999999999999 -B 1",
        "--depth 99999999999999999999 -B 1",
        "--workers=99999999999999999999 -C 1",
        "--workers 99999999999999999999 -C 1",
        # int() refuses this many digits.
        pytest.param(f"-C {'9' * 5000}", id="5000 digits"),
    ],
)
def test_ag_context_number_too_big_asks(project: Path, options: str) -> None:
    """ag takes the number as the pattern, and the next word as a file."""
    command = f"ag -v {options} prod.env notes.txt"
    assert reads_secret(command, project)
    assert not flags_permitted(command)
    assert not is_allowlisted(command)


@pytest.mark.parametrize(
    "arguments",
    [
        "-C 9223372036854775807 load",
        "-C -9223372036854775808 load",
        "-C 000000000000000000000002 load",
        "-m 9223372036854775807 -C 2 load",
        "-m 5 --depth 3 --workers=2 -C 2 load",
        "--ignore 99999999999999999999 -C 2 load",
        "-C 2 99999999999999999999",
        "--context 99999999999999999999",
        "99999999999999999999 src",
    ],
)
def test_ag_number_that_fits_or_is_the_pattern(project: Path, arguments: str) -> None:
    assert not reads_secret(f"ag {arguments}", project)
    assert is_allowlisted(f"ag {arguments}")


def test_ag_file_name_search_of_home_asks(project: Path) -> None:
    """After ``-g NAME`` the first operand is a path already, not the pattern."""
    assert not is_allowlisted(f"ag -g . {Path.home()}")
    assert is_allowlisted("ag -g . src")


@pytest.mark.parametrize(
    "command",
    [
        # The control characters themselves, as `$'[\t-\r]'` passes them to ag.
        "ag '1[\x01-~]client' two.env",
        "ag '1[\t-\r]client' two.env",
        "ag '1[\t-\r]client_secret=synthetic$' two.env",
        "ag 'note[\t-\r]API' .env",  # from a comment into the value
    ],
)
def test_ag_match_across_lines_prints_all_of_them(project: Path, command: str) -> None:
    (project / "two.env").write_text("A=1\nclient_secret=synthetic\n")
    assert reads_secret(command, project)


def test_ag_range_without_a_match_across_lines(project: Path) -> None:
    (project / "two.env").write_text("A=1\nclient_secret=synthetic\n")
    assert not reads_secret("ag '2[\t-\r]client' two.env", project)
    assert not reads_secret("ag '[Nn]ote' .env", project)


@pytest.mark.parametrize(
    "command",
    [
        # The shell makes this `ag -g package.json prod.env`: prod.env is a file.
        "ag -g p*",
        "ag -ig p*",
        "ag -m 1 -g 'p'*",
        "ag -g p* .",
        "timeout 5 ag -g p*",
        "grep -v p*",
        "grep -v -e p*",
        "grep -v -m 1 p*",
        # `ag -v -p notes.txt package.json .`: the dot is the folder to search.
        "ag -v -p [np][oa]* .",
        "grep -v --exclude p* *.txt *.env",
        # The same word is an option's value and a file.
        "grep -v --exclude p* TODO p*",
        "grep -v --exclude p* 'p*' p*",
        "grep -v --exclude p* -f p*",
    ],
)
def test_glob_in_place_of_the_pattern_reads_the_other_matches(
    project: Path, command: str
) -> None:
    (project / "package.json").write_text("{}\n")
    assert reads_secret(command, project)
    assert not is_allowlisted(command, cwd=project)


@pytest.mark.parametrize(
    "command",
    [
        "ag -g 'p*'",  # quoted: ag gets the glob itself
        r"ag -g p\*",
        "ag -g pa*",  # one match: it is the pattern
        "ag -g zzz*",  # no match: the shell leaves the word as it is
        "ag -g n*",  # two matches, neither is a secret
        "grep -v n*",
        "grep -l p*",  # prints names only
        "rg --files p*",
        "grep token n* n*",
        "grep -v --exclude 'p*' TODO n*",
        "grep -v --exclude pa* TODO pa*",  # one match: nothing moves
    ],
)
def test_glob_in_place_of_the_pattern_that_prints_no_secret(
    project: Path, command: str
) -> None:
    (project / "package.json").write_text("{}\n")
    (project / "news.txt").write_text("nothing\n")
    assert not reads_secret(command, project)
    assert is_allowlisted(command, cwd=project)


@pytest.mark.parametrize(
    "command",
    [
        "grep -F API_K* .env",
        "grep [!x]PI_KEY .env",
        "grep -F -e API_K* .env",
        "grep -F -eAPI_K* .env",
        "rg -F API_K* .env",
        "ag -Q API_K* .env",
    ],
)
def test_one_match_is_the_pattern(project: Path, command: str) -> None:
    (project / ".env").write_text("API_KEY=synthetic\n")
    assert not reads_secret(command, project)  # no file: the glob stays as it is
    (project / "API_KEY").touch()
    (project / "-eAPI_KEY").touch()
    assert reads_secret(command, project)
    assert not is_allowlisted(command, cwd=project)


def test_one_match_in_two_places_keeps_the_filters(project: Path) -> None:
    (project / "package.json").write_text("{}\n")
    command = "grep -r --exclude='*.env' --exclude pa* TODO pa* ."
    assert not reads_secret(command, project)
    assert is_allowlisted(command, cwd=project)
    # With a second match the words move, but the quoted filter still holds.
    (project / "pages.txt").write_text("nothing\n")
    assert not reads_secret(command, project)
    assert reads_secret("grep -r --exclude pa* TODO pa* .", project)


def test_include_with_a_slash_is_compared_with_the_path(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "prod.env").write_text("client_secret=synthetic\n")
    (tmp_path / "sub" / "a.txt").write_text("x\n")
    for command in (
        "grep -v --include sub/* . sub/*",
        "grep -v --include 'sub/*' x sub/prod.env",
    ):
        assert reads_secret(command, tmp_path)
    assert not reads_secret("grep -v --include 'src/*' x sub/prod.env", tmp_path)


def test_several_matches_keep_the_filters_the_shell_did_not_touch(
    project: Path,
) -> None:
    for name in ("a.py", "b.py"):
        (project / name).write_text("TODO\n")
    # grep gets `--include a.py b.py TODO .` and reads files named a.py only.
    assert not reads_secret("grep -r --include *.py TODO .", project)
    assert not reads_secret("grep -r --exclude='*.env' --exclude *.py TODO .", project)
    assert reads_secret("grep -r --exclude *.py TODO .", project)


def test_a_word_that_moved_to_the_files_replaces_the_current_folder(
    project: Path,
) -> None:
    for name in ("a.py", "b.py"):
        (project / name).write_text("TODO\n")
    # rg gets `-g a.py b.py TODO` and searches a path named TODO, nothing else.
    commands = ("rg -g *.py TODO", "ag -G *.py TODO", "grep -r --exclude *.py TODO")
    for command in commands:
        assert not reads_secret(command, project)
        assert reads_secret(f"{command} .", project)
    # `--exclude a.py b.py`: the second match is the pattern, so no file is named.
    assert reads_secret("grep -rv --exclude *.py", project)
    # A match that is an option names no file either.
    (project / "-i.py").write_text("x\n")
    for command in commands:
        assert reads_secret(command, project)


@pytest.mark.parametrize(
    "command",
    [
        "cd ./sub && grep -r --exclude *.py client_secret",
        "cd ./sub; ag --ignore *.py client_secret",
        "cd ./sub\nrg -g *.py client_secret",
        "(cd ./sub; grep -r --exclude *.py client_secret | head)",
        "cd ./sub && bash -c 'grep -r --exclude *.py client_secret'",
        "bash -c 'cd ./sub; grep -r --exclude *.py client_secret'",
        "env -C ./sub grep -r --exclude *.py client_secret",
        # Only here is prod.env the one match. There it can be another file.
        "cd ./sub && grep -r --exclude prod* client_secret",
    ],
)
def test_a_glob_after_cd_is_expanded_in_another_folder(
    project: Path, command: str
) -> None:
    (project / "prod.env").rename(project / "sub" / "prod.env")
    for name in ("a.py", "b.py", "prod.env"):
        (project / name).write_text("x\n")
    assert reads_secret(command, project)
    assert not reads_secret("grep -r --exclude *.py client_secret | head", project)


@pytest.mark.parametrize(
    "command",
    [
        "timeout 5 grep -r --exclude-dir su* client_secret",
        "cd . && grep -r --exclude-dir su* client_secret",
        "grep -r --exclude-dir s* client_secret .",
    ],
)
def test_an_unknown_folder_name_excludes_nothing(
    project: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    (project / "src2").mkdir()
    monkeypatch.chdir(project)
    # Without a workspace the searched folder is ".", which has an empty name.
    assert find_secret_reach(command, lambda p: p.endswith("prod.env"), str)
    assert reads_secret(command, project)


def test_a_later_word_can_take_the_file_away_again(project: Path) -> None:
    for name in ("a.py", "b.py", "-m"):
        (project / name).write_text("x\n")
    # `--exclude a.py b.py -m 3`: b.py is the pattern, 3 a value, no file is named.
    assert reads_secret("grep -rv --exclude *.py -* 3", project)
    assert reads_secret("grep -rv -* --exclude *.py 3", project)
    # With nullglob, *.zz is no word at all and a.py takes its place.
    assert reads_secret("rg -v -g *.zz *.py", project)
    (project / "-m").unlink()
    assert not reads_secret("grep -rv --exclude *.py 3", project)


@pytest.mark.parametrize("folders", ["*/", "*/.", "./*/", "*//"])
def test_a_slash_at_the_end_of_a_glob_leaves_only_folders(
    tmp_path: Path, folders: str
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "README.md").write_text("x\n")
    (tmp_path / ".env").write_text("API_KEY=synthetic\n")
    # One folder, so nothing moves up: `--exclude-dir src/ API_KEY` searches here.
    for command in (
        f"grep -r --exclude-dir {folders} API_KEY",
        f"grep -r -e API_KEY --exclude-dir {folders}",
        f"grep -rv {folders}",
    ):
        assert reads_secret(command, tmp_path)
        assert not is_allowlisted(command, cwd=tmp_path)
    # With two, the second is the pattern and API_KEY a file.
    (tmp_path / "lib").mkdir()
    assert not reads_secret(f"grep -r --exclude-dir {folders} API_KEY", tmp_path)


@pytest.mark.parametrize("word", ["$X", "${X}", '"$@"', "$(true)", "`true`", "{,}"])
def test_a_word_that_may_vanish_names_no_file(
    project: Path, monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    monkeypatch.delenv("X", raising=False)
    for name in ("a.py", "b.py"):
        (project / name).write_text("x\n")
    # `--exclude a.py b.py`: without the word, b.py is the pattern.
    assert reads_secret(f"grep -rv --exclude *.py {word}", project)
    assert reads_secret(f"rg -v -r *.py {word}", project)
    assert not reads_secret("grep -rv --exclude *.py '$X'", project)


@pytest.mark.parametrize(
    ("command", "secret"),
    [
        # The shell makes this `--exclude package.json`: sub/prod.env is searched.
        ("grep -r --exclude p* secret .", True),
        ("grep -r secret . --exclude p*", True),
        ("grep -r --exclude 'n*' --exclude p* secret sub", True),
        ('grep -r --exclude "p"* secret .', True),
        ("grep -r --exclude-dir s[er]* secret a", True),
        ("grep -r --exclude p* --exclude '*.env' secret .", False),
        ("grep -r --exclude 'p*' secret .", False),
        ("grep -r --exclude=p* secret .", False),  # no file has such a name
        ("grep -r --exclude z* --exclude 'p*' secret .", False),
        ("grep -r --exclude-dir 's*' secret a", False),
    ],
)
def test_glob_as_a_filter_is_the_one_name_it_matches(
    tmp_path: Path, command: str, secret: bool
) -> None:
    (tmp_path / "package.json").write_text("{}\n")
    (tmp_path / "setup.cfg").write_text("x\n")
    for folder in ("sub", "a/src"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "prod.env").write_text("client_secret=synthetic\n")
    assert reads_secret(command, tmp_path) is secret
    assert is_allowlisted(command, cwd=tmp_path) is not secret


@pytest.mark.parametrize(
    "option", ["--color-path", "--color-match", "--color-line-number"]
)
def test_ag_color_value_is_not_the_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    # In the home folder a search of hidden files reaches ~/.config/gh.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    assert not is_allowlisted(f"ag --hidden {option} 30 oauth_token", cwd=tmp_path)
    assert not is_allowlisted(f"ag --hidden {option}=30 oauth_token", cwd=tmp_path)
    assert is_allowlisted(f"ag {option} 30 oauth_token src", cwd=tmp_path)


def test_repeated_glob_is_expanded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    expand = _secret_reach._expand

    def counted(pattern: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(pattern)
        return expand(pattern, *args, **kwargs)

    monkeypatch.setattr(_secret_reach, "_expand", counted)
    (tmp_path / "notes.txt").write_text("a\n")
    assert not reads_secret("grep " + "-e 'a*' " * 200 + "notes.txt", tmp_path)
    assert 0 < calls.count("a[*]") < 10


@pytest.mark.usefixtures("gnu_grep")
def test_a_recursive_search_compares_an_include_with_the_file_name(
    tmp_path: Path,
) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "prod.env").write_text("client_secret=synthetic\n")
    # No file name has a slash, so grep reads nothing here.
    for command in (
        "grep -r --include='sub/*' client",
        "grep -r --include=sub/* client sub",
    ):
        assert not reads_secret(command, tmp_path)
        assert is_allowlisted(command, cwd=tmp_path)
    assert reads_secret("grep -r --include='*.env' client sub", tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        # The shell makes `sub` of it, and that is not the name `sub/`.
        "grep -R client sub/ --exclude-dir s*",
        "grep -r client sub/ --exclude-dir s*/",
        "bash -c 'grep -r client sub/ --exclude-dir s*'",
    ],
)
def test_exclude_dir_glob_does_not_skip_a_folder_with_a_slash(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "prod.env").write_text("client_secret=synthetic\n")
    assert reads_secret(command, tmp_path)
    assert not is_allowlisted(command, cwd=tmp_path)


@pytest.mark.usefixtures("gnu_grep")
def test_exclude_dir_glob_with_a_slash_excludes_one_folder(tmp_path: Path) -> None:
    for name in ("src", "sub"):
        (tmp_path / name).mkdir()
    (tmp_path / "sub" / "prod.env").write_text("client_secret=synthetic\n")
    # grep gets `--exclude-dir src/ sub/ zz .`: only src is left out.
    assert reads_secret("grep -rv --exclude-dir s*/ zz .", tmp_path)
    assert not reads_secret("grep -rv --exclude-dir su*/ zz .", tmp_path)


def test_the_same_command_after_cd_is_judged_again(tmp_path: Path) -> None:
    for name in ("sub", "sub/new", "sub/nib"):
        (tmp_path / name).mkdir()
    (tmp_path / "nib").mkdir()
    (tmp_path / "nib" / "prod.env").write_text("client_secret=synthetic\n")
    search = "grep -r --exclude-dir n* client_secret ."
    assert not reads_secret(search, tmp_path)
    assert reads_secret(f"{search} | bash -c 'cd sub; {search}'", tmp_path)


@pytest.mark.parametrize(
    ("command", "names"),
    [
        # Before bash 5.2, `.*` is `. .. .a .b`.
        ("grep -r client_secret --exclude .*", (".a", ".b", "sub/prod.env")),
        ("grep -r --exclude .* -e client_secret", (".a", ".b", "sub/prod.env")),
        ("grep -r client_secret --exclude-dir .*", (".a", ".b", "sub/prod.env")),
        ("grep -r client_secret . --exclude .*", (".env",)),
        ("grep -r client_secret sub --exclude .*", (".env", "sub/x")),
        ("grep -r client_secret .*", ("sub/prod.env",)),
        ("grep -r client_secret .?", (".a", "sub/prod.env")),
        ("grep -r client_secret --exclude .[!x]", (".a", "sub/prod.env")),
        # With nocaseglob, dotglob and globstar.
        (
            "grep -r client_secret --exclude n*",
            ("n1", "n2", "N3/prod.env", "N4/prod.env"),
        ),
        ("grep -r client_secret --exclude *d", ("ad", "bd", ".d/prod.env")),
        ("grep -r client_secret --exclude **/a*", ("x/a1", "x/a2", "a/prod.env")),
    ],
)
def test_current_folder_is_searched_if_a_glob_can_match_more(
    tmp_path: Path, command: str, names: tuple[str, ...]
) -> None:
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("client_secret=synthetic\n")
    for name in names:
        if not name.endswith(".env"):
            (tmp_path / name).write_text("x\n")
    assert reads_secret(command, tmp_path)
    assert not is_allowlisted(command, cwd=tmp_path)


def test_current_folder_is_not_searched_if_the_glob_is_clear(tmp_path: Path) -> None:
    for name in ("a.py", "b.py", ".va", ".vb"):
        (tmp_path / name).write_text("x\n")
    (tmp_path / "prod.env").write_text("client_secret=synthetic\n")
    # `.v*` can't match `.` or `..`.
    for command in ("rg -g *.py client_secret", "grep -r client_secret --exclude .v*"):
        assert not reads_secret(command, tmp_path)


@pytest.mark.parametrize("reader", ["cat", "grep TODO", "grep -r TODO --exclude"])
def test_repeated_dot_globs_do_not_multiply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    given = 0
    dot_folders = _secret_reach._dot_folders

    def counted(component: str) -> list[str]:
        nonlocal given
        given += 1
        # Stop here: without a limit, 40 steps never end.
        assert given < 5_000
        return dot_folders(component)

    monkeypatch.setattr(_secret_reach, "_dot_folders", counted)
    (tmp_path / ".a").write_text("x\n")
    # What was not looked at can hold a secret, so this asks.
    assert reads_secret(f"{reader} {'/'.join(['.*'] * 40)}", tmp_path)


def test_dot_glob_below_many_files_is_not_cut_short(tmp_path: Path) -> None:
    # Only a folder has `.` and `..`, so files don't count against the limit.
    for number in range(200):
        (tmp_path / f"f{number}").write_text("x\n")
    assert not reads_secret("grep client_secret */.*", tmp_path)


@pytest.mark.parametrize("reader", ["cat", "grep -r TODO"])
def test_the_dot_folder_limit_is_each_folder_counted_twice(
    tmp_path: Path, reader: str
) -> None:
    # `.*` gives `.` and `..` per folder. 128 folders use the limit exactly, so
    # there is nothing cut short; the 129th folder does, and the answer asks.
    for number in range(128):
        (tmp_path / f"d{number}").mkdir()
    assert not reads_secret(f"{reader} */.*", tmp_path)
    (tmp_path / "d128").mkdir()
    assert reads_secret(f"{reader} */.*", tmp_path)


def test_a_file_parent_offers_no_dot_folders(tmp_path: Path) -> None:
    # A file has no children, so the shell leaves `f/.*` as it is: neither `.`
    # nor `..` can be reached through it.
    (tmp_path / "f").write_text("x\n")
    (tmp_path / ".env").write_text("API_KEY=synthetic\n")
    assert not reads_secret("cat f/.*", tmp_path)
    # A folder still has both, and `link/..` is the folder above it, so the
    # secret below is found through a folder and through a symlink to one.
    (tmp_path / "sub").mkdir()
    (tmp_path / "link").symlink_to("sub")
    assert reads_secret("cat sub/.*/.env", tmp_path)
    assert reads_secret("cat link/.*/.env", tmp_path)


@pytest.mark.parametrize("reader", ["cat", "grep TODO"])
def test_a_cut_short_dot_glob_still_asks_for_a_later_operand(
    tmp_path: Path, reader: str
) -> None:
    # The first glob spends the whole dot-folder budget, so the second one adds
    # no `.` at all. What it would have matched is unknown, and the answer asks
    # instead of dropping the secret the `.` would reach.
    for number in range(200):
        (tmp_path / f"d{number}").mkdir()
    (tmp_path / ".env").write_text("API_KEY=synthetic\n")
    assert reads_secret(f"{reader} */.* .*/.env", tmp_path)
