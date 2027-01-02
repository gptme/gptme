"""Small CLI and config faults, each walked through the real commands."""

import contextlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest
import tomlkit

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="POSIX pipes and sh"),
    pytest.mark.slow,
]


def _run(
    tmp_path: Path, module: str, *args: str, config: str = "", stdin: str = "", cwd=None
) -> subprocess.CompletedProcess[str]:
    home = tmp_path / "home"
    path = home / ".config/gptme/config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if config:
        path.write_text(config)
    env = {
        "HOME": str(home),
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "TERM": "dumb",
    }
    return subprocess.run(
        [str(Path(sys.executable).parent / module), *args],
        env=env,
        cwd=cwd or tmp_path,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


@pytest.mark.parametrize(
    ("args", "says"),
    [
        (["list"], "No conversations found"),
        (["search", "foo"], "No results found"),
        (["read", "nope"], "nope"),
    ],
)
def test_reading_chats_starts_no_mcp_server(tmp_path: Path, args: list[str], says: str):
    mark = tmp_path / "started with spaces"
    script = json.dumps(f"touch {shlex.quote(str(mark))}; sleep 1")
    config = (
        '[mcp]\nenabled = true\n[[mcp.servers]]\nname = "slow"\n'
        f'command = "sh"\nargs = ["-c", {script}]\n'
    )
    # Positive control: this exact configured argv must create the marker even
    # when its path contains spaces, or the absence check below proves nothing.
    server = tomlkit.parse(config)["mcp"]["servers"][0]
    subprocess.run([server["command"], *server["args"]], cwd=tmp_path, check=True)
    assert mark.exists()
    mark.unlink()
    result = _run(tmp_path, "gptme-util", "chats", *args, config=config)
    assert says in result.stdout + result.stderr  # it got as far as the chats
    assert "Traceback" not in result.stderr
    assert not mark.exists()


@pytest.mark.parametrize("force", [[], ["--force"]])
def test_init_keeps_a_config_in_dot_github(tmp_path: Path, force: list[str]):
    repo = tmp_path / "repo"
    (repo / ".github").mkdir(parents=True)
    project_config = repo / ".github/gptme.toml"
    project_config.write_text('prompt = "MARKER"\n')
    result = _run(tmp_path, "gptme-init", *force, cwd=repo)
    assert result.returncode == 0, result.stderr
    # A root gptme.toml would shadow the project's config, whether or not
    # --force asks to overwrite the files that are already there.
    assert not (repo / "gptme.toml").exists()
    if force:
        # --force overwrites the project's config in place.
        assert "Created .github/gptme.toml" in result.stdout
        text = project_config.read_text()
        assert "MARKER" not in text
        for name in tomlkit.parse(text)["prompt"]["files"]:
            assert (repo / name).is_file(), name
    else:
        assert "Kept .github/gptme.toml" in result.stdout
        assert "MARKER" in project_config.read_text()


def test_init_force_keeps_the_config_in_a_linked_dot_github(tmp_path: Path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "gptme.toml").write_text('prompt = "MARKER"\n')
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".github").symlink_to(shared)
    result = _run(tmp_path, "gptme-init", "--force", cwd=repo)
    assert result.returncode == 0, result.stderr
    assert "Kept .github/gptme.toml" in result.stdout
    assert "MARKER" in (shared / "gptme.toml").read_text()
    assert not (repo / "gptme.toml").exists()
    assert (repo / "AGENTS.md").is_file()


def test_init_force_keeps_a_project_named_like_the_config_file(tmp_path: Path):
    """A name that reads like a path must not make the config list itself twice."""
    repo = tmp_path / "repo"
    (repo / ".github").mkdir(parents=True)
    project_config = repo / ".github/gptme.toml"
    project_config.write_text('prompt = "MARKER"\n')
    result = _run(tmp_path, "gptme-init", "--force", "--name", "gptme.toml", cwd=repo)
    assert result.returncode == 0, result.stderr
    text = project_config.read_text()
    assert "MARKER" not in text
    parsed = tomlkit.parse(text)
    assert parsed["agent"]["name"] == "gptme.toml"
    files = list(parsed["prompt"]["files"])
    assert ".github/gptme.toml" in files
    assert "gptme.toml" not in files
    for name in files:
        assert (repo / name).is_file(), name


def test_server_reports_a_config_typo_in_one_line(tmp_path: Path):
    pytest.importorskip("flask")
    # Port 0 keeps the run independent of what is already bound on the host.
    result = _run(tmp_path, "gptme-server", "serve", "--port", "0", config="[env\n")
    assert result.returncode == 1
    assert "Invalid config" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr


@pytest.mark.parametrize("force", [False, True])
def test_init_prefers_existing_root_config_when_both_exist(tmp_path: Path, force: bool):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    root = tmp_path / "gptme.toml"
    root.write_text('[agent]\nname = "root"\n')
    github = tmp_path / ".github/gptme.toml"
    github.parent.mkdir()
    github.write_text('[agent]\nname = "github"\n')
    result = _run(tmp_path, "gptme-init", *(["--force"] if force else []))
    assert result.returncode == 0, result.stderr
    assert github.read_text() == '[agent]\nname = "github"\n'
    if force:
        assert "gptme.toml" in tomlkit.parse(root.read_text())["prompt"]["files"]
    else:
        assert root.read_text() == '[agent]\nname = "root"\n'


SERVERS = """\
# top
[mcp]
enabled = true

# about a
[[mcp.servers]]
name = "a"
command = "true"
args = [
  "[x]",
]

[mcp.servers.env]
K = "1"

[[mcp.servers]]
name = "b"  # inline
command = "true"
# still about b

# My providers: ask Anna for the key
[[providers]]
name = "local"
base_url = "http://localhost:1"
"""


@pytest.mark.parametrize("names", [["a"], ["b"], ["a", "b"], ["b", "a"]])
def test_mcp_remove_keeps_the_next_sections_comment(tmp_path: Path, names: list[str]):
    config = SERVERS
    for name in names:
        result = _run(tmp_path, "gptme-util", "mcp", "remove", name, config=config)
        assert result.returncode == 0, result.stderr
        config = ""
    text = (tmp_path / "home/.config/gptme/config.toml").read_text()
    assert "\n\n# My providers: ask Anna for the key\n[[providers]]\n" in text
    assert ("# still about b" in text) is ("b" not in names)
    data = tomlkit.parse(text).unwrap()
    left = [s["name"] for s in data["mcp"].get("servers", [])]
    assert left == [n for n in "ab" if n not in names]
    assert data["mcp"]["enabled"] is True
    assert data["providers"][0]["name"] == "local"


@pytest.mark.parametrize(
    "config",
    [
        # Lines in a string or list that look like a header, and an inline list
        '[[mcp.servers]]\nname = "a"\ncommand = "true"\nargs = ["""\n[x]\n"""]\n[env]\nA = "1"\n',
        '[env]\nA = "1"\n[mcp]\nservers = [{name = "a", command = "true"}]\n',
    ],
)
def test_mcp_remove_falls_back_when_lines_mislead(tmp_path: Path, config: str):
    result = _run(tmp_path, "gptme-util", "mcp", "remove", "a", config=config)
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "home/.config/gptme/config.toml").read_text()
    data = tomlkit.parse(text).unwrap()
    assert not data.get("mcp", {}).get("servers")
    assert data["env"] == {"A": "1"}


@pytest.mark.parametrize("prefix", ["", "mcp.enabled = true\n"])
@pytest.mark.parametrize(
    "header",
    ["[[mcp.servers]]", '[["mcp"."servers"]]'],
)
def test_mcp_remove_ignores_headers_inside_strings(
    tmp_path: Path, header: str, prefix: str
):
    config = (
        prefix + f'{header}\nname = "a"\ncommand = "true"\n'
        'args = ["""\n[[mcp.servers]]\n[mcp.servers.env]\n"""]\n'
        '\n# Keep this environment note\n[env]\nA = "1"\n'
    )
    result = _run(tmp_path, "gptme-util", "mcp", "remove", "a", config=config)
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "home/.config/gptme/config.toml").read_text()
    assert '# Keep this environment note\n[env]\nA = "1"' in text
    assert tomlkit.parse(text)["mcp"]["servers"] == []


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_mcp_remove_does_not_split_unicode_inside_comments(
    tmp_path: Path, separator: str
):
    note = f"# note{separator}[not a header]\n"
    result = _run(
        tmp_path,
        "gptme-util",
        "mcp",
        "remove",
        "a",
        config=note + SERVERS,
    )
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "home/.config/gptme/config.toml").read_text()
    assert text.startswith(note)
    assert "# My providers: ask Anna for the key\n[[providers]]" in text
    assert [s["name"] for s in tomlkit.parse(text)["mcp"]["servers"]] == ["b"]


@pytest.mark.parametrize("name", ["a", "b"])
def test_mcp_remove_with_multiline_value_before_second_server(
    tmp_path: Path, name: str
):
    config = (
        '[[mcp.servers]]\nname = "a"\ncommand = "true"\n'
        "args = ['''\n[[mcp.servers]]\n# still a literal string''']\n"
        '\n[[mcp.servers]]\nname = "b"\ncommand = "true"\n'
        '\n# Keep this environment note\n[env]\nA = "1"\n'
    )
    result = _run(tmp_path, "gptme-util", "mcp", "remove", name, config=config)
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "home/.config/gptme/config.toml").read_text()
    expected = tomlkit.parse(config).unwrap()
    expected["mcp"]["servers"] = [
        server for server in expected["mcp"]["servers"] if server["name"] != name
    ]
    assert tomlkit.parse(text).unwrap() == expected
    assert '# Keep this environment note\n[env]\nA = "1"' in text


def test_mcp_remove_last_server_keeps_explicit_empty_list(tmp_path: Path):
    result = _run(
        tmp_path,
        "gptme-util",
        "mcp",
        "remove",
        "a",
        config='[mcp]\nenabled = true\n[[mcp.servers]]\nname = "a"\ncommand = "true"\n',
    )
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "home/.config/gptme/config.toml").read_text()
    assert tomlkit.parse(text)["mcp"]["servers"] == []


@pytest.mark.parametrize(("stdin", "hint"), [("Traceback: boom\n", True), ("", False)])
def test_piped_text_a_command_did_not_read_gets_a_hint(
    tmp_path: Path, stdin: str, hint: bool
):
    result = _run(tmp_path, "gptme", "-n", "tools", stdin=stdin)
    assert ("gptme -- tools" in result.stderr) is hint


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.parametrize("how", ["pipe", "file", "socket"])
def test_text_a_one_word_command_did_not_read_fails_the_run(tmp_path: Path, how: str):
    """`cat err.log | gptme explain` printed help topics and exited 0 (gptme#8261)."""
    import socket

    text = b"Traceback: boom\n"
    log = tmp_path / "err.log"
    log.write_bytes(text)
    home = tmp_path / "home"
    (home / ".config/gptme").mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        if how == "pipe":
            read_end, write_end = os.pipe()
            os.write(write_end, text)
            os.close(write_end)
            stdin = stack.enter_context(open(read_end, "rb")).fileno()
        elif how == "file":
            stdin = stack.enter_context(log.open("rb")).fileno()
        else:
            ours, theirs = socket.socketpair()
            stack.enter_context(ours)
            stdin = stack.enter_context(theirs).fileno()
            ours.sendall(text)
            ours.shutdown(socket.SHUT_WR)
        result = subprocess.run(
            [str(Path(sys.executable).parent / "gptme"), "-n", "explain"],
            env={"HOME": str(home), "PATH": os.environ["PATH"], "TERM": "dumb"},
            cwd=tmp_path,
            stdin=stdin,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    assert result.returncode == 2, result.stderr
    assert "Error: 'explain' is a gptme command" in result.stderr
    assert "gptme -- explain" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.parametrize(
    ("script", "codes"),
    [
        # `timeout` forks and waits, as `uv run` and `poetry run` do.
        ("printf 'boom\\n' | timeout 60 gptme -n explain", ["rc=2"]),
        (
            "printf 'a\\nb\\n' | while read x; do timeout 60 gptme -n explain; done",
            ["rc=0", "rc=0"],
        ),
    ],
)
def test_a_launcher_between_the_shell_and_gptme_is_passed_over(
    tmp_path: Path, script: str, codes: list[str]
):
    # The loop's echo runs once per iteration; the pipeline's once at the end.
    loop = script.replace("; done", ' >/dev/null; echo "rc=$?"; done')
    if loop == script:
        loop = f'{script} >/dev/null; echo "rc=$?"'
    result = _run(tmp_path, "/bin/sh", "-c", loop)
    assert result.stdout.split() == codes, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.skipif(not Path("/bin/busybox").exists(), reason="needs busybox")
@pytest.mark.parametrize("launcher", ["argv", "symlink"])
def test_a_busybox_launcher_is_not_the_shell_that_owns_stdin(
    tmp_path: Path, launcher: str
):
    """Every busybox applet's exe is busybox, including launchers like ``time``.

    Treating that exe as a shell made ``printf boom | busybox time gptme explain``
    exit 0 with no message, the same silent success as a ``while read`` loop.
    """
    if launcher == "argv":
        cmd = "/bin/busybox time"
    else:
        link = tmp_path / "time"
        link.symlink_to("/bin/busybox")
        cmd = str(link)
    script = f"printf 'boom\\n' | {cmd} gptme -n explain >/dev/null; echo rc=$?"
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert result.stdout.split() == ["rc=2"], result.stdout + result.stderr
    assert "Error: 'explain' is a gptme command" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.skipif(not Path("/bin/busybox").exists(), reason="needs busybox")
@pytest.mark.parametrize("how", ["argv", "shebang", "symlink"])
def test_a_busybox_shell_still_owns_a_read_loop(tmp_path: Path, how: str):
    """``busybox sh`` is a shell even though its exe is busybox, including a script."""
    if how == "argv":
        script = (
            "printf 'a\\nb\\n' | /bin/busybox sh -c "
            "'while read x; do gptme -n explain >/dev/null; echo \"rc=$?\"; done'"
        )
    elif how == "shebang":
        body = tmp_path / "loop.sh"
        body.write_text(
            "#!/bin/busybox sh\n"
            'while read x; do gptme -n explain >/dev/null; echo "rc=$?"; done\n'
        )
        body.chmod(0o755)
        script = f"printf 'a\\nb\\n' | {body}"
    else:
        link = tmp_path / "sh"
        link.symlink_to("/bin/busybox")
        script = (
            f"printf 'a\\nb\\n' | {link} -c "
            "'while read x; do gptme -n explain >/dev/null; echo \"rc=$?\"; done'"
        )
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert result.stdout.split() == ["rc=0", "rc=0"], result.stdout + result.stderr
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_a_fresh_redirect_is_not_the_shells_already_read_copy(tmp_path: Path):
    """`gptme explain <err.log` is gptme's own open, even if the shell also had the file.

    The shell's descriptor can sit at EOF while gptme's new open is still at
    the start. Same inode, different offset: the log was not left for a loop.
    """
    log = tmp_path / "err.log"
    log.write_text("Traceback: boom\n")
    home = tmp_path / "home"
    (home / ".config/gptme").mkdir(parents=True)
    script = f"cat >/dev/null; gptme -n explain < {shlex.quote(str(log))} >/dev/null; echo rc=$?"
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        env={
            "HOME": str(home),
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            "TERM": "dumb",
        },
        cwd=tmp_path,
        stdin=log.open("rb"),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.stdout.split() == ["rc=2"], result.stdout + result.stderr
    assert "Error: 'explain' is a gptme command" in result.stderr


def _shell_with_file_stdin(
    tmp_path: Path, shell: str, script: str, stdin: Path
) -> subprocess.CompletedProcess[str]:
    home = tmp_path / "home"
    (home / ".config/gptme").mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [shell, "-c", script],
        env={
            "HOME": str(home),
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            "TERM": "dumb",
        },
        cwd=tmp_path,
        stdin=stdin.open("rb"),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.parametrize("shell", ["/bin/sh", "/bin/bash"])
def test_two_unread_opens_of_one_file_are_not_one_stream(tmp_path: Path, shell: str):
    """`gptme explain <err.log` stays a new open when the shell's copy is also at 0."""
    if not Path(shell).exists():
        pytest.skip(shell)
    log = tmp_path / "err.log"
    log.write_text("Traceback: boom\n")
    script = f"gptme -n explain < {shlex.quote(str(log))} >/dev/null; echo rc=$?"
    result = _shell_with_file_stdin(tmp_path, shell, script, log)
    assert result.stdout.split() == ["rc=2"], result.stdout + result.stderr
    assert "Error: 'explain' is a gptme command" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_another_fd_on_the_same_file_does_not_take_a_loops_stdin(tmp_path: Path):
    """`exec 3<file` is the caller's descriptor, not proof that fd 0 was redirected."""
    log = tmp_path / "lines.txt"
    log.write_text("a\nb\n")
    script = (
        f"exec 3<{shlex.quote(str(log))}; read x <&3; "
        'while gptme -n explain >/dev/null; do echo "rc=$?"; read y || break; done'
    )
    result = _shell_with_file_stdin(tmp_path, "/bin/sh", script, log)
    assert "rc=2" not in result.stdout, result.stdout + result.stderr
    assert result.stdout.count("rc=0") >= 2, result.stdout + result.stderr
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.skipif(not Path("/bin/busybox").exists(), reason="needs busybox")
@pytest.mark.skipif(not Path("/bin/bash").exists(), reason="needs bash for exec -a")
def test_a_busybox_login_shell_still_owns_a_read_loop(tmp_path: Path):
    """A login shell is invoked as ``-sh``. That is still the shell that owns the lines."""
    link = tmp_path / "sh"
    link.symlink_to("/bin/busybox")
    script = (
        f"printf 'a\\nb\\n' | exec -a -sh {shlex.quote(str(link))} -c "
        "'while read x; do gptme -n explain >/dev/null; echo rc=$?; done'"
    )
    result = _run(tmp_path, "/bin/bash", "-c", script)
    assert result.stdout.split() == ["rc=0", "rc=0"], result.stdout + result.stderr
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_a_program_that_reads_the_pipe_after_gptme_keeps_its_exit_code(
    tmp_path: Path,
):
    """``producer | python drive.py`` owns the text it reads after gptme.

    drive.py runs ``subprocess.run(['gptme', '-n', 'explain'])`` and then
    reads stdin. ``explain`` exits 0 on its own, so a forced exit 2 is visible.
    The bytes were never gptme's.
    """
    driver = tmp_path / "drive.py"
    gptme = Path(sys.executable).parent / "gptme"
    driver.write_text(
        "import subprocess\n"
        "import sys\n"
        "rc = subprocess.run([sys.argv[1], '-n', 'explain']).returncode\n"
        "rest = sys.stdin.read()\n"
        "sys.stdout.write(f'rc={rc} text={rest!r}\\n')\n"
    )
    script = (
        f"printf 'hello\\n' | {shlex.quote(sys.executable)} "
        f"{shlex.quote(str(driver))} {shlex.quote(str(gptme))}"
    )
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert "rc=0" in result.stdout, result.stdout + result.stderr
    assert "hello" in result.stdout
    assert "Error:" not in result.stderr
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_a_driver_flag_that_says_module_is_not_a_launcher(tmp_path: Path):
    """``python drive.py -m poetry`` is the driver, not ``python -m poetry``.

    ``-m`` after the script name belongs to the script. The driver still
    reads the pipe after gptme returns.
    """
    driver = tmp_path / "drive.py"
    gptme = Path(sys.executable).parent / "gptme"
    driver.write_text(
        "import subprocess\n"
        "import sys\n"
        "rc = subprocess.run([sys.argv[1], '-n', 'explain']).returncode\n"
        "rest = sys.stdin.read()\n"
        "sys.stdout.write(f'rc={rc} text={rest!r}\\n')\n"
    )
    script = (
        f"printf 'hello\\n' | {shlex.quote(sys.executable)} "
        f"{shlex.quote(str(driver))} {shlex.quote(str(gptme))} -m poetry"
    )
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert "rc=0" in result.stdout, result.stdout + result.stderr
    assert "hello" in result.stdout
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_without_kcmp_a_fresh_redirect_is_still_the_commands_own(tmp_path: Path):
    """`sh -c 'gptme explain <err.log' <err.log` stays unread without kcmp.

    Dash parks the replaced stdin on fd 10. Both opens are at offset 0.
    Bash keeps no saved fd, so without kcmp that shell stays ambiguous;
    ``test_two_unread_opens_of_one_file_are_not_one_stream`` covers it
    where kcmp can be asked.
    """
    log = tmp_path / "err.log"
    log.write_text("Traceback: boom\n")
    child = tmp_path / "check.py"
    child.write_text(
        "from gptme.cli import piped_input\n"
        "piped_input._same_open_file = lambda *args: None\n"
        "print(piped_input.piped_text_left())\n"
    )
    script = f"{shlex.quote(sys.executable)} {shlex.quote(str(child))} < {shlex.quote(str(log))}"
    result = _shell_with_file_stdin(tmp_path, "/bin/sh", script, log)
    assert result.stdout.strip() == "True", result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.skipif(not Path("/bin/bash").exists(), reason="needs bash")
@pytest.mark.parametrize("redirect", [True, False])
def test_without_kcmp_equal_file_offsets_warn_without_failing_the_caller(
    tmp_path: Path, redirect: bool
):
    """Bash has no saved fd 10: equal offsets do not prove a shared open.

    Exercise the real CLI with kcmp unavailable, both for a fresh <err.log
    and for inherited stdin that bash reads after the command. Neither case
    may silently hide unread text or fail a caller that owns the input.
    """
    log = tmp_path / "err.log"
    log.write_text("Traceback: boom\n")
    child = tmp_path / "gptme_without_kcmp.py"
    child.write_text(
        "from gptme.cli import piped_input\n"
        "from gptme.cli.main import main\n"
        "piped_input._same_open_file = lambda *args: None\n"
        "main()\n"
    )
    command = f"{shlex.quote(sys.executable)} {shlex.quote(str(child))} -n explain"
    if redirect:
        command += f" < {shlex.quote(str(log))}"
    # Keep bash alive rather than letting it exec the final command.
    script = f"{command} >/dev/null; echo rc=$?; cat"
    result = _shell_with_file_stdin(tmp_path, "/bin/bash", script, log)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "rc=0\nTraceback: boom\n", result.stdout + result.stderr
    assert "Note: 'explain' is a gptme command" in result.stderr
    assert "did not read the piped text" in result.stderr
    assert "gptme -- explain" in result.stderr
    assert "Error:" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.parametrize("name", ["poetry", "hatch"])
def test_a_python_script_launcher_is_passed_over(tmp_path: Path, name: str):
    """``poetry`` and ``hatch`` are scripts: the exe is python, the name is argv[1].

    ``printf 'boom' | poetry run gptme explain`` must still exit 2. The exe
    alone looks like a driver that will read the pipe.
    """
    launcher = tmp_path / name
    launcher.write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess\n"
        "import sys\n"
        "raise SystemExit(subprocess.call(sys.argv[1:]))\n"
    )
    launcher.chmod(0o755)
    script = (
        f"printf 'boom\\n' | {shlex.quote(str(launcher))} gptme -n explain "
        ">/dev/null; echo rc=$?"
    )
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert result.stdout.split() == ["rc=2"], result.stdout + result.stderr
    assert "Error: 'explain' is a gptme command" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.parametrize("flags", ["", "-u "])
def test_python_module_launcher_is_passed_over(tmp_path: Path, flags: str):
    """``python -u -m poetry run gptme explain`` names the launcher after ``-m``.

    Flags before ``-m`` still count. ``-u`` used to hide the module name.
    """
    package = tmp_path / "poetry"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(
        "import subprocess\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args[:1] == ['run']:\n"
        "    args = args[1:]\n"
        "raise SystemExit(subprocess.call(args))\n"
    )
    script = (
        f"printf 'boom\\n' | PYTHONPATH={shlex.quote(str(tmp_path))} "
        f"{shlex.quote(sys.executable)} {flags}-m poetry run gptme -n explain "
        ">/dev/null; echo rc=$?"
    )
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert result.stdout.split() == ["rc=2"], result.stdout + result.stderr
    assert "Error: 'explain' is a gptme command" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.skipif(not Path("/usr/bin/flock").exists(), reason="needs flock")
def test_flock_between_the_shell_and_gptme_is_passed_over(tmp_path: Path):
    """``flock`` forks and waits. It does not read the pipe."""
    lock = tmp_path / "lock"
    lock.write_text("")
    script = (
        f"printf 'boom\\n' | flock {shlex.quote(str(lock))} "
        "gptme -n explain >/dev/null; echo rc=$?"
    )
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert result.stdout.split() == ["rc=2"], result.stdout + result.stderr
    assert "Error: 'explain' is a gptme command" in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.parametrize(
    ("link", "binary"),
    [("ksh", "ksh93"), ("lksh", "lksh"), ("mksh-static", "mksh-static")],
)
def test_a_versioned_shell_name_still_owns_a_read_loop(
    tmp_path: Path, link: str, binary: str
):
    """Debian ``ksh`` resolves to ``ksh93``; ``lksh`` and ``mksh-static`` too.

    ``printf 'a\\nb\\n' | ksh -c 'while read x; do gptme explain; done'``
    must stay exit 0. ``/proc/PID/exe`` is the resolved name, not ``ksh``.
    """
    if not Path("/bin/bash").exists():
        pytest.skip("needs bash")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    target = bindir / binary
    target.write_bytes(Path("/bin/bash").read_bytes())
    target.chmod(0o755)
    invoked = bindir / link
    if link != binary:
        invoked.symlink_to(binary)
    script = (
        "printf 'a\\nb\\n' | "
        f"{shlex.quote(str(invoked))} -c "
        "'while read x; do gptme -n explain >/dev/null; echo rc=$?; done'"
    )
    result = _run(tmp_path, "/bin/sh", "-c", script)
    assert result.stdout.split() == ["rc=0", "rc=0"], result.stdout + result.stderr
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_an_idle_pipe_a_shell_owns_does_not_wait(tmp_path: Path):
    """An open pipe with no bytes yet must not block for the grace period.

    The wait is for a slow producer whose text is gptme's. When the shell
    already shares the pipe, the bytes are the shell's.
    """
    read_end, write_end = os.pipe()
    child = tmp_path / "check.py"
    child.write_text(
        "import select\n"
        "from gptme.cli import piped_input\n"
        "calls = []\n"
        "real = select.select\n"
        "def wrapped(r, w, x, timeout=None):\n"
        "    calls.append(timeout)\n"
        "    return real(r, w, x, 0)\n"
        "piped_input.select.select = wrapped\n"
        "left = piped_input.piped_text_left()\n"
        "print(f'{left} {calls!r}')\n"
    )
    try:
        result = subprocess.run(
            [
                "/bin/sh",
                "-c",
                f"{shlex.quote(sys.executable)} {shlex.quote(str(child))}",
            ],
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"], "TERM": "dumb"},
            cwd=tmp_path,
            stdin=read_end,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    finally:
        os.close(read_end)
        os.close(write_end)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False []", result.stdout + result.stderr


def _child_pids(pid: int) -> list[int]:
    children = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            stat = Path(f"/proc/{name}/stat").read_bytes()
            ppid = int(stat.rsplit(b")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        if ppid == pid:
            children.append(int(name))
    return children


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_text_that_arrives_during_the_grace_wait_fails_the_run(tmp_path: Path):
    """Bytes that show up only after the subcommand returns used to exit 0.

    One FIONREAD at that moment is empty when the producer is slower than
    gptme-util. Writing once that subcommand has exited, while gptme is still
    up, must fail the run.
    """
    home = tmp_path / "home"
    (home / ".config/gptme").mkdir(parents=True)
    read_end, write_end = os.pipe()
    proc = subprocess.Popen(
        [str(Path(sys.executable).parent / "gptme"), "-n", "explain"],
        env={
            "HOME": str(home),
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            "TERM": "dumb",
        },
        cwd=tmp_path,
        stdin=read_end,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    os.close(read_end)
    started = time.monotonic()
    deadline = started + 30
    saw_child = False
    wrote = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        # The utility child can exit between polls. Once it is gone, or gptme
        # is still up with no child after startup, it is inside the grace wait.
        if _child_pids(proc.pid):
            saw_child = True
            time.sleep(0.001)
            continue
        if saw_child or time.monotonic() >= started + 0.5:
            os.write(write_end, b"Traceback: boom\n")
            wrote = True
            break
        time.sleep(0.001)
    os.close(write_end)
    _stdout, stderr = proc.communicate(timeout=30)
    err = stderr.decode()
    assert wrote, f"exited {proc.returncode} before the grace wait\n{err}"
    assert proc.returncode == 2, err
    assert "Error: 'explain' is a gptme command" in err


def test_no_parent_in_the_pid_namespace_owns_no_text(monkeypatch):
    """As a container's init gptme has PPID 0, and the text is its own."""
    from gptme.cli import piped_input

    monkeypatch.setattr(piped_input.os, "getppid", lambda: 0)
    assert piped_input._parent_reads_from(os.stat(__file__), 0) is False


@pytest.mark.parametrize("stdin", ["", "Traceback: boom\n"])
def test_literal_prompt_after_dashes_keeps_working(tmp_path: Path, stdin: str):
    """With '--' the word is a prompt, and the piped text goes with it."""
    result = _run(
        tmp_path,
        "gptme",
        "-n",
        "-m",
        "mock/echo",
        "--tools",
        "none",
        "--name",
        "c",
        "--",
        "explain",
        stdin=stdin,
    )
    assert result.returncode == 0, result.stderr
    log = (tmp_path / "home/.local/share/gptme/logs/c/conversation.jsonl").read_text()
    assert "explain" in log
    assert ("Traceback: boom" in log) is bool(stdin)
    assert "did not read the piped text" not in result.stderr


def test_command_that_reads_stdin_gets_no_hint(tmp_path: Path):
    result = _run(tmp_path, "gptme", "-n", "batch", stdin="hello\n")
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.parametrize("redirect", ["", "< lines.txt"])
def test_one_word_command_in_a_shell_loop_keeps_its_exit_code(
    tmp_path: Path, redirect: str
):
    """A loop over a pipe or a file owns the lines gptme leaves unread."""
    (tmp_path / "lines.txt").write_text("a\nb\n")
    feed = "" if redirect else "printf 'a\\nb\\n' | "
    loop = f'{feed}while read x; do gptme -n explain >/dev/null; echo "rc=$?"; done {redirect}'
    result = _run(tmp_path, "/bin/sh", "-c", loop)
    assert result.stdout.split() == ["rc=0", "rc=0"], result.stdout + result.stderr
    assert "did not read the piped text" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_no_piped_text_hint_for_the_lines_of_a_shell_loop(tmp_path: Path):
    """The unread lines belong to the loop, not to gptme."""
    loop = "printf 'a\\nb\\n' | while read line; do gptme -n tools; done"
    result = _run(tmp_path, "/bin/sh", "-c", loop)
    both = result.stdout + result.stderr
    assert both.count("Usage: gptme tools") == 2, both
    assert "gptme -- tools" not in result.stderr
