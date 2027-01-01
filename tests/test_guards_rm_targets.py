"""The denylist and deletes that take a home folder or the disk. Nothing is run here."""

import pytest

from gptme.guards import denylist


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/home/sam")
    monkeypatch.setenv("USERPROFILE", "/home/sam")


@pytest.mark.parametrize("flags", ["-rf", "-fr", "-r -f", "-Rf", "-rfv", "--recursive"])
@pytest.mark.parametrize(
    "target",
    [
        *["/", "//", "/*", "/./", "/..", "'/'", '/""', "*", "*/", "-- /"],
        *["~", "~/", "~/*", "~/.*", "~/.[!.]*", "~/{*,.*}", "~/x/..", "~nobody-here"],
        *["$HOME", "${HOME}", '"$HOME"', '"$HOME"/*', '"${HOME:?}/"', "$HOME/."],
        *["/home/sam", "/home/sam/", "'/home/sam'", "/home/sam/*", "/home", "/home/*/"],
        # The slip that matters: a harmless list with one word too many.
        *["build dist ~/", "-- build $HOME", "build 2>/dev/null ~/"],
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
        "rm -rf *.tmp",
        "rm -rf *.egg-info build dist",
        "rm -rf ~/.cache/thumbnails/*",
        'rm -rf "$HOME/projects/site/node_modules"',
        "rm -rf ~/projects/*/node_modules",
        "rm -rf /home/sam/.cache /home/samantha /tmp/home",
        "rm -rf $HOMEWORK ${HOME}work",
        "rm -rf -- build # not ~ of course",
        "rm -rf build && ls ~",
        "rm -rf build 2>/dev/null; ls /",
        "rm -rf build > ~",
        # a folder that is really called `~`, left behind by a wrong command
        "rm -rf '~'",
        'rm -rf "~" ./~ \\~',
        "rm -rf '$HOME' '*'",
        'rm -rf ""',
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


@pytest.mark.parametrize("words", ["rm a ", "git rm -r ", "rm -rf '"])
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
