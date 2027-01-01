"""The denylist and deletes that take a home folder or the disk. Nothing is run here."""

import os.path
import time
from types import SimpleNamespace

import pytest

from gptme.guards import _rm_targets, denylist

_passwd_homes = _rm_targets._passwd_homes  # before the fixture stands in for it


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/home/sam")
    monkeypatch.setenv("USERPROFILE", "/home/sam")
    # The users of the computer that runs the tests are none of their business.
    monkeypatch.setattr(_rm_targets, "_passwd_homes", lambda: ())


@pytest.mark.parametrize("flags", ["-rf", "-fr", "-r -f", "-Rf", "-rfv", "--recursive"])
@pytest.mark.parametrize(
    "target",
    [
        *["/", "//", "/*", "/./", "/..", "'/'", '/""', "*", "*/", "-- /"],
        *["~", "~/", "~/*", "~/.*", "~/.[!.]*", "~/{*,.*}", "~/x/..", "~nobody-here"],
        *["$HOME", "${HOME}", '"$HOME"', '"$HOME"/*', '"${HOME:?}/"', "$HOME/."],
        *["${HOME:-/x}", "${HOME-/x}", "${HOME:=/x}", '"${HOME?}"'],
        # What is cut off the end leaves the home folder or the one above it.
        *['"${HOME%/*}"', "${HOME%/}", '"${HOME%/}"/*', "${HOME%/*}/*", "${HOME%%/}"],
        *["?*", "[!.]*", "*/*", "build ?*/"],
        *["/home/sam", "/home/sam/", "'/home/sam'", "/home/sam/*", "/home", "/home/*/"],
        # Two slashes in front are one. `/$HOME` is an easy slip.
        *["//home/sam", "//home/sam/*", "//home", "//root", "/$HOME", "/${HOME}/*"],
        # The slip that matters: a harmless list with one word too many.
        *["build dist ~/", "-- build $HOME", "build 2>/dev/null ~/"],
        # The same slip in braces, which bash expands before `~`.
        *["~/{tmp,}", "{build,dist,~}", "{build,{dist,$HOME}}", "/{home,x}", "~{,x}"],
        *["/home/{sam,x}", '{"my build",~/}', "${HOME}/{.,x}", "{a,b} ~/{x,y/..}"],
    ],
)
def test_deleting_a_home_folder_or_the_disk_is_denied(flags: str, target: str) -> None:
    assert denylist.detect(f"rm {flags} {target}")
    assert denylist.detect(f"cd /tmp && sudo rm {flags} {target}; ls")


def test_the_denial_names_the_target() -> None:
    denied, _, matched = denylist.is_denylisted("ls; rm -rf build ~/ dist; ls")
    assert (denied, matched) == (True, "rm -rf build ~/")


@pytest.mark.parametrize(
    "command", ["rm ~/ -rf", "(/bin/rm -rf ~)", "rm -rf \\\n  build \\\n  ~/"]
)
def test_other_ways_to_write_it_are_denied(command: str) -> None:
    assert denylist.detect(command)


@pytest.mark.parametrize(
    "command",
    [
        *['"rm" -rf ~', "'rm' -rf /", '"/bin/rm" -rf "$HOME"', '/bin/"rm" -rf ~'],
        *['r"m" -rf ~', "\\rm -rf ~", "'\\rm' -rf x; \"rm\" -rf ~", '"rm" \\\n -rf ~'],
        *['cd /tmp && "rm" -rf ~', 'sudo "rm" -rf ~', 'A="x y" "rm" -rf ~'],
        *['x=$("rm" -rf ~)', 'echo "$("rm" -rf ~)"', 'ls\n"rm" -rf ~'],
    ],
)
def test_quotes_around_the_command_change_nothing(command: str) -> None:
    assert denylist.detect(command)


@pytest.mark.parametrize(
    "command",
    [
        *['"rm" -rf build', 'grep "rm" -r ~', "grep -e 'rm' -r ~/", '"rm -rf ~"'],
        *["echo '; \"rm\" -rf ~'", '"farm" -r ~', '"rm.sh" -r ~', "git 'rm' -r *"],
        *['rm -rf "/tmp/${HOME##*/}"', '"rm" -rf "${HOME##*/}"'],
        *['rm -rf "${HOME%/*}/shared/build"', "rm -rf '${HOME%/*}'"],
    ],
)
def test_quotes_around_other_words_are_no_command(command: str) -> None:
    assert denylist.detect(command) is None


@pytest.mark.parametrize("target", ["~alice", "~alice/", "~alice/*", "~alice/.."])
def test_the_home_folder_of_another_user_is_denied(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    expanduser = os.path.expanduser

    def with_alice(path: str) -> str:
        return "/srv/alice" if path == "~alice" else expanduser(path)

    monkeypatch.setattr(os.path, "expanduser", with_alice)
    assert denylist.detect(f"sudo rm -rf {target}")
    assert denylist.detect("rm -rf ~alice/.cache/x ~alice/build/*") is None


@pytest.mark.parametrize("own", ["/root", "/srv/sam"])
def test_full_paths_of_home_folders_are_denied_for_every_user(
    monkeypatch: pytest.MonkeyPatch, own: str
) -> None:
    monkeypatch.setenv("HOME", own)
    monkeypatch.setenv("USERPROFILE", own)
    for target in [
        "/home",
        "/home/*",
        "/home/bob",
        "/home/bob/*",
        "/Users/bob/",
        "/root",
    ]:
        assert denylist.detect(f"rm -rf build {target}"), target
    allowed = (
        "/home/bob/build /Users/bob/x/* /root/.cache /rootfs /homes/x /srv/samantha"
    )
    assert denylist.detect(f"rm -rf {allowed}") is None


@pytest.mark.parametrize(
    "target",
    [
        "/srv/alice",
        "/srv/alice/",
        "/srv/alice/*",
        "/srv/alice/..",
        "/srv",
        "//srv/alice",
    ],
)
def test_a_home_folder_from_the_passwd_database_is_denied_by_its_path(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """`~alice` is refused, so `/srv/alice` is too, though it is not under `/home`."""
    monkeypatch.setattr(_rm_targets, "_passwd_homes", lambda: ("/srv/alice",))
    assert denylist.detect(f"sudo rm -rf {target}"), target
    assert (
        denylist.detect("rm -rf /srv/alice/.cache/x /srv/alice/build/* /srv/al") is None
    )


@pytest.mark.parametrize(
    ("platform", "mac_user"), [("linux", ()), ("darwin", ("/Volumes/Data/carol",))]
)
def test_the_passwd_database_gives_root_and_people_but_not_system_users(
    monkeypatch: pytest.MonkeyPatch, platform: str, mac_user: tuple[str, ...]
) -> None:
    """macOS gives people uids from 501 and system users uids below that."""
    pwd = pytest.importorskip("pwd")
    users = [
        SimpleNamespace(pw_uid=0, pw_dir="/var/root"),
        SimpleNamespace(pw_uid=33, pw_dir="/var/www"),
        SimpleNamespace(pw_uid=501, pw_dir="/Volumes/Data/carol"),
        SimpleNamespace(pw_uid=1000, pw_dir="/srv/alice/"),
        SimpleNamespace(pw_uid=1001, pw_dir=""),
        SimpleNamespace(pw_uid=65534, pw_dir="/nonexistent"),
        SimpleNamespace(pw_uid=-2, pw_dir="/var/empty"),
        SimpleNamespace(pw_uid=4294967294, pw_dir="/var/empty"),
        SimpleNamespace(pw_uid=200000, pw_dir="//data/bob"),
    ]
    monkeypatch.setattr(pwd, "getpwall", lambda: users)
    monkeypatch.setattr(_rm_targets.sys, "platform", platform)
    _passwd_homes.cache_clear()
    try:
        expected = ("/var/root", *mac_user, "/srv/alice", "/data/bob")
        assert _passwd_homes() == expected
    finally:
        _passwd_homes.cache_clear()


def test_passwd_lookup_retries_after_an_error_and_caches_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pwd = pytest.importorskip("pwd")
    calls = 0

    def getpwall() -> list[SimpleNamespace]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("passwd service temporarily unavailable")
        return [SimpleNamespace(pw_uid=1000, pw_dir="/srv/alice")]

    monkeypatch.setattr(pwd, "getpwall", getpwall)
    monkeypatch.setattr(_rm_targets, "_passwd_homes", _passwd_homes)
    _passwd_homes.cache_clear()
    try:
        # The real caller must tolerate lookup errors and keep checking known homes.
        assert denylist.detect("rm -rf ~/ build")
        assert denylist.detect("rm -rf /srv/alice")
        assert _passwd_homes() == ("/srv/alice",)
        assert denylist.detect("rm -rf /srv/alice/*")
        assert calls == 2
    finally:
        _passwd_homes.cache_clear()


def test_home_folders_are_denied_in_upper_and_lower_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On macOS, `/users/sam` is the folder `/Users/sam`."""
    for own in ["/Users/sam", "/Volumes/Data/Sam"]:
        monkeypatch.setenv("HOME", own)
        monkeypatch.setenv("USERPROFILE", own)
        for target in [own, own.lower(), own.upper(), f"{own.lower()}/*"]:
            assert denylist.detect(f"rm -rf {target}"), target
        assert denylist.detect(f"rm -rf {own.lower()}/build") is None
    for target in ["/users", "/HOME/bob", "/Root"]:
        assert denylist.detect(f"rm -rf {target}"), target


@pytest.mark.parametrize(
    "command",
    [
        "sudo -u git rm -r /*",
        "sudo --user git rm -r ~",
        "find . -name .git -exec rm -r ~ {} \\;",
        "find git -exec rm -r ~ {} \\;",
        "A=1;find git -exec rm -r ~ {} +",
        "A=1&&find git -exec rm -r / {} +",
        "A=1|sudo -u git rm -r ~",
        "git status; rm -r ~",
        "git --version; rm -r ~",
        "git --version; rm -r /",
        "git --no-pager& rm -r ~",
        "git -c x; rm -r ~",
        "git --version \nrm -r ~",
        "git rm -rf *",
        "git rm -rf -- * --cached",
        "sudo rm -rf --cached *",
        # bash knows no `\\'` in single quotes: they end there.
        "A='; git -\\' rm -r ~",
        "echo 'x\ngit -\\' ; rm -r ~",
    ],
)
def test_the_word_git_does_not_excuse_another_rm(command: str) -> None:
    assert denylist.detect(command)


@pytest.mark.parametrize(
    "command",
    [
        "git rm -r *",
        "cd x && git -C 'my repo' -c a.b=c --no-pager rm -r --cached *",
        "if true; then sudo git rm -r *; fi",
        "GIT_DIR=x git rm -r --cached *",
        "GIT_DIR='my repo' A= git rm -r --cached *",
        "git rm -rf --cached *",
        "git rm -r --cached --force *",
    ],
)
def test_git_rm_is_allowed(command: str) -> None:
    assert denylist.detect(command) is None


@pytest.mark.parametrize(
    "words", ["git -C -C ", "A=b ", "sudo ", "git -c 'a' ", "git --a='b' ", "--a='b' "]
)
def test_many_words_before_git_rm_are_read_quickly(words: str) -> None:
    start = time.perf_counter()
    denylist.detect(words * 1000 + "rm -r *")
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf *.tmp",
        "rm -rf *.egg-info build dist",
        "rm -rf ~/{tmp,build} {a,b}{c,d} /tmp/{x,}",
        "rm -rf {build,'~'} '{build,~}' \\{build,~} {~} {build,~",
        "find . -name x -exec rm -rf {} +",
        "rm -rf *~",
        "rm -rf ~/*~ ~/.#* *-",
        "rm -rf ~/.cache/thumbnails/*",
        'rm -rf "$HOME/projects/site/node_modules"',
        "rm -rf ~/projects/*/node_modules",
        "rm -rf /home/sam/.cache /home/samantha/build /tmp/home /srv/home/x",
        "rm -rf $HOMEWORK ${HOME}work",
        "rm -rf -- build # not ~ of course",
        "rm -rf build && ls ~",
        "rm -rf build 2>/dev/null; ls /",
        "rm -rf build > ~",
        # a folder that is really called `~`, left behind by a wrong command
        "rm -rf '~'",
        'rm -rf "~" ./~ \\~',
        "rm -rf '$HOME' '*'",
        'rm -rf "\\$HOME" "\\${HOME}"/* \\$HOME {build,"\\$HOME"}',
        # a quoted character behind `~` makes it an ordinary name
        "rm -rf ~\\* ~'*' ~'$'/x",
        'rm -rf ~"*" ~"?"/*',
        "rm -rf ~*",
        'rm -rf "${HOME:+/tmp/scratch}" ${HOME+/tmp/x}',
        "rm -rf ./?* .[!.]* build/?*",
        'rm -rf ""',
        "rm -rf //home/sam/build /$HOME/build/* '\\home'",
        "rm -f ~/*",
        "rm ~/notes.txt",
        "docker run --rm -r ~ x",
        "git rm -r --cached *",
        "echo 'rm -rf ~'",
        "cat > x <<'E'\nrm -rf ~\nE",
    ],
)
def test_deleting_something_else_is_allowed(command: str) -> None:
    assert denylist.detect(command) is None


@pytest.mark.parametrize("word", ["{a,b}" * 20, "{a," * 20 + "}" * 20, "{" * 50_000])
def test_many_braces_are_read_quickly(word: str) -> None:
    start = time.perf_counter()
    assert denylist.detect(f"rm {word}{'x' * 9000} " * 5) is None
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize(
    "word",
    [
        "{~," + "x" * 10_001 + "}",
        "{~," + "{}," * 20 + "x}",
        "{" + "{a,b}" * 15 + ",~}",
    ],
    ids=["long", "many", "large"],
)
def test_braces_too_large_to_read_are_denied(word: str) -> None:
    assert denylist.detect(f"rm -rf {word}")


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf $(ls -d build*) ~/",
        "rm -rf $TMP/$(date +%s) ~",
        "rm -rf `ls -d build*` ~/",
        "rm -rf <(ls) >(cat) ~",
        "rm -rf $(echo $(ls (a) `x`) $((1 + 2))) ~",
        "rm -rf build$(x)/y ~ $(z",
        "rm $(echo -v) -rf ~",
        # the delete is in the substitution itself
        "x=`rm -rf ~`",
        "echo `rm -rf /`",
        "x=$(rm -rf ~)",
        "rm -rf $(rm -rf ~) build",
        "rm -rf `cd x; rm -rf $HOME` build",
        "diff <(rm -rf ~) x",
        "echo `ls` `ls` && rm -rf ~ `ls`",
        "echo $(sudo -u git rm -r ~)",
    ],
)
def test_command_substitutions_hide_no_target(command: str) -> None:
    assert denylist.detect(command)


@pytest.mark.parametrize(
    "command",
    [
        'out="$(rm -rf ~)"',
        'echo "`rm -rf /`"',
        'echo "done: $(cd x; rm -rf "$HOME")"',
        'echo "$(echo "a"; rm -rf ~)"',
        'echo "$(echo "$(rm -rf ~)")"',
        'echo "a $(ls) b `ls` $(rm -rf ~)"',
        'echo "$(rm \\\n  -rf ~)"',
        'echo "`rm -rf \\"$HOME\\"`"',
        "echo `echo \\`rm -rf ~\\``",
        'rm -rf "$(pwd)/build" ~',
        'rm -rf "`x "a;b"`" ~',
        'echo "$(ls)"; rm -rf ~; echo "$(ls)"',
        "cat <<EOF\n$(rm -rf ~)\nEOF",
        "cat <<EOF\nit's `rm -rf ~`\nEOF",
        "cat <<'A' <<B\ntext\nA\n$(rm -rf ~)\nB",
        'x="$(cat <<EOF\n$(rm -rf ~)\nEOF\n)"',
        'x="$(cat <<\'EOF\'\nsay "hi\nEOF\n)"; rm -rf ~',
        'x="$(cat <<EOF\nhi\nEOF)"; rm -rf ~',
        "echo $((1 <<X))\nrm -rf ~\nX",
        "a[1 <<X]=2\nrm -rf ~\nX",
        "ls # don't\nrm -rf ~ # don't",
        "echo $(ls # :)\nrm -rf ~)",
    ],
)
def test_substitutions_run_in_double_quotes_and_heredocs(command: str) -> None:
    assert denylist.detect(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo '$(rm -rf ~)'",
        "echo $'\\'$(rm -rf ~)'",
        'echo "\\$(rm -rf ~)"',
        'echo "\\`rm -rf ~\\`"',
        'echo "never run rm -rf ~"',
        'echo "$(echo "never run rm -rf ~")"',
        "echo \"$(echo 'rm -rf ~')\"",
        'echo "$(rm -rf build)" ~',
        "cat <<'EOF'\n$(rm -rf ~)\nEOF",
        "cat <<EOF\nrm -rf ~ \\$(rm -rf ~)\nEOF",
        # how agents write a commit message
        'git commit -m "$(cat <<\'EOF\'\nfix: don\'t run `rm -rf ~` ("never")\nEOF\n)"',
        'git commit -m "$(cat <<EOF\nfix: rm -rf ~ :)\nEOF\n)" && ls',
        "ls # rm -rf ~",
    ],
)
def test_text_in_quotes_and_heredocs_is_no_command(command: str) -> None:
    assert denylist.detect(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf $(ls -d build*) dist",
        "rm -rf `ls ~` $(ls / ~) <(ls ~)",
        "rm -rf ~/$(date +%s) /`date`",
        "rm -rf `ls -d build*`; ls ~",
        "x=`rm -rf build` ls ~",
        "x=$(git rm -r --cached *) y=`git rm -r *`",
        "echo '`rm -rf ~`' \\`rm build\\`",
    ],
)
def test_command_substitutions_are_no_targets(command: str) -> None:
    assert denylist.detect(command) is None


def test_the_denial_names_the_target_behind_a_substitution() -> None:
    _, _, matched = denylist.is_denylisted("ls $(rm -rf `x y` ~/ dist)")
    assert matched == "rm -rf `x y` ~/"


def test_substitutions_nested_too_deep_to_read_are_denied() -> None:
    assert denylist.detect("rm -rf " + "$(echo " * 30 + "x" + ")" * 30 + " ~")
    assert denylist.detect("echo " + "$(echo " * 30 + "x" + ")" * 30) is None


@pytest.mark.parametrize(
    "words",
    [
        "$(x) ",
        "`x` ",
        "$(",
        "(",
        ")",
        "$(rm a) ",
        '"$(x)" ',
        '"$(',
        "# ",
        "((<<E ",
    ],
)
def test_many_substitutions_are_read_quickly(words: str) -> None:
    start = time.perf_counter()
    denylist.detect("rm " + words * 5000)
    assert time.perf_counter() - start < 5


def test_many_braces_that_are_not_expanded_are_allowed() -> None:
    quoted = "'" + "{" * 30 + "'"
    assert denylist.detect("rm -rf build/" + "${x}" * 30 + quoted) is None


@pytest.mark.parametrize("words", ["rm a ", "git rm -r ", "rm -rf '", ';"rm" a '])
def test_a_very_long_line_is_read_once(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    from gptme.guards import _rm_targets

    seen: list[str] = []
    unquote = _rm_targets._unquote

    def counted(word: str) -> str:
        seen.append(word)
        return unquote(word)

    monkeypatch.setattr(_rm_targets, "_unquote", counted)
    assert denylist.detect(words * 300) is None
    assert len(seen) <= 3 * 300
