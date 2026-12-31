"""scripts/install.sh, the documented one-line installer, run against stub tools."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "install.sh"

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX shell installer")

# Stands in for uv: logs its arguments and "installs" a gptme that starts.
UV_STUB = """#!/bin/sh
echo "uv $*" >> "$HOME/calls"
case "$*" in
  "tool dir --bin") echo "$HOME/.local/bin" ;;
  "tool install"*)
    mkdir -p "$HOME/.local/bin"
    printf '#!/bin/sh\\necho 1.2.3\\n' > "$HOME/.local/bin/gptme"
    chmod +x "$HOME/.local/bin/gptme" ;;
esac
"""

# Prints an installer that puts uv in ~/.local/bin, as the real one does.
BOOTSTRAP_CURL = """#!/bin/sh
echo "curl $*" >> "$HOME/calls"
echo 'mkdir -p "$HOME/.local/bin"; cp "$HOME/uv-stub" "$HOME/.local/bin/uv"'
"""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _printed_commands(stdout: str) -> list[str]:
    """The commands the installer tells the user to type, in order."""
    return [
        re.sub(r"\x1b\[\d*m", "", line).strip()
        for line in stdout.split("Installation complete!")[1].splitlines()
        if line.startswith("  ")
    ]


def _type(commands: list[str], home: Path, path: str) -> str:
    """Run the commands in one shell that has the user's own PATH."""
    sh = shutil.which("sh")
    assert sh
    result = subprocess.run(
        [sh, "-ec", "\n".join(commands)],
        env={"PATH": path, "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def machine(tmp_path):
    """A machine with basic tools but no Python, pip, pipx or uv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in (
        "sh",
        "cat",
        "grep",
        "head",
        "mkdir",
        "chmod",
        "cp",
        "dirname",
    ):
        path = shutil.which(tool)
        assert path
        (bin_dir / tool).symlink_to(path)
    # As on macOS before 12.3: no -f.
    _write(
        bin_dir / "readlink",
        f'#!/bin/sh\n[ "$1" != -f ] || exit 1\nexec {shutil.which("readlink")} "$@"\n',
    )
    home = tmp_path / "home"
    home.mkdir()

    def run(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
        # On stdin, as in `curl ... | sh`.
        return subprocess.run(
            [str(bin_dir / "sh"), "-s", "--", "--yes", *args],
            input=SCRIPT.read_text(),
            env={"PATH": str(bin_dir), "HOME": str(home), **env},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    return bin_dir, home, run


def test_installs_uv_when_no_installer_exists(machine):
    bin_dir, home, run = machine
    _write(home / "uv-stub", UV_STUB)
    _write(bin_dir / "curl", BOOTSTRAP_CURL)
    # A pip that refuses, as on PEP 668 distros, must not be used.
    _write(bin_dir / "pip3", '#!/bin/sh\necho "pip3 $*" >> "$HOME/calls"\nexit 1\n')

    result = run()

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text()
    assert "curl -LsSf https://astral.sh/uv/install.sh" in calls
    # Without the upper bound uv fetches a Python that some dependencies lack wheels for.
    assert (
        "uv tool install --upgrade --force --python >=3.11.5,<3.15 gptme[browser]"
        in calls
    )
    assert "pip3" not in calls
    assert "gptme installed: 1.2.3" in result.stdout


# What the script changes on PATH does not reach the user's shell, so its last lines must
# work there as printed: "Run gptme" alone ended in "command not found".
@pytest.mark.parametrize("installer", ["none", "uv", "pipx"])
def test_last_lines_start_gptme_in_the_same_terminal(machine, installer):
    bin_dir, home, run = machine
    _write(home / "uv-stub", UV_STUB)
    _write(bin_dir / "curl", BOOTSTRAP_CURL)
    if installer == "uv":
        _write(bin_dir / "uv", UV_STUB)
    elif installer == "pipx":
        _write(bin_dir / "pipx", UV_STUB.replace('"tool install"*)', '"install"*)'))
        _write(bin_dir / "python3", "#!/bin/sh\nexit 0\n")

    result = run("--no-extras")

    assert result.returncode == 0, result.stderr
    commands = _printed_commands(result.stdout)
    # Before the export: with the directory on PATH, these two find nothing to do.
    update_shell = {"uv": ["uv tool update-shell"], "pipx": ["pipx ensurepath"]}
    assert commands == [
        # The uv installer has just done it, and uv is not on the user's PATH yet.
        *update_shell.get(installer, []),
        f'export PATH="{home}/.local/bin:$PATH"',
        "gptme",
    ]
    assert _type(commands, home, str(bin_dir)) == "1.2.3\n"
    assert ("If a new terminal does not find gptme" in result.stdout) == (
        installer == "none"
    )


def test_finds_uv_installed_next_to_xdg_data_home(machine):
    bin_dir, home, run = machine
    (home / "data" / "share").mkdir(parents=True)
    _write(home / "uv-stub", UV_STUB)
    _write(
        bin_dir / "curl", BOOTSTRAP_CURL.replace("$HOME/.local/bin", "$HOME/data/bin")
    )

    result = run(XDG_DATA_HOME=str(home / "data" / "share"))

    assert result.returncode == 0, result.stderr
    assert "gptme installed: 1.2.3" in result.stdout


@pytest.fixture
def updating(machine):
    """A machine where uv has installed an older gptme."""
    bin_dir, home, run = machine

    # allows: the requirements that the newest gptme meets, as a shell pattern
    def installed(line: str = "gptme v0.39.0", allows: str = "gptme") -> None:
        _write(
            bin_dir / "uv",
            UV_STUB.replace(
                '"tool install"*)',
                f'"tool list"*) echo "{line}" ;;\n'
                '  "tool dir") echo "$HOME/tools" ;;\n'
                '  "tool upgrade"*--help) ;;\n'
                f'  "pip compile"*) read -r spec; case "$spec" in {allows}) '
                "echo gptme==0.41.2 ;; *) echo gptme==0.39.0 ;; esac ;;\n"
                '  "tool install"*|"tool upgrade"*)',
            ),
        )

    (home / "tools" / "gptme").mkdir(parents=True)
    installed()
    return installed, home, run


UPGRADE = "uv tool upgrade --python >=3.11.5,<3.15 gptme\n"


def test_running_it_again_updates_and_keeps_what_was_added(updating):
    _, home, run = updating

    result = run()

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text()
    assert UPGRADE in calls
    # This would remove extras and packages the user added.
    assert "tool install" not in calls
    assert "Updating: gptme" in result.stdout
    assert "keeping:  the extras and packages you added" in result.stdout
    assert "version limit" not in result.stderr


@pytest.mark.parametrize("has_playwright", [True, False])
def test_update_names_playwright_only_when_it_is_there(updating, has_playwright):
    """An update doesn't know which extras are installed, so it has to look."""
    _, home, run = updating
    env_bin = home / "tools" / "gptme" / "bin"
    _write(env_bin / "gptme", "#!/bin/sh\necho 1.2.3\n")
    if has_playwright:
        _write(env_bin / "playwright", "#!/bin/sh\n")
    (home / ".local" / "bin").mkdir(parents=True)
    (home / ".local" / "bin" / "gptme").symlink_to(env_bin / "gptme")

    result = run()

    assert result.returncode == 0, result.stderr
    assert (f'"{env_bin}/playwright" install chromium' in result.stdout) == (
        has_playwright
    )


def test_a_failed_update_is_an_error(updating):
    _, home, run = updating
    uv = home.parent / "bin" / "uv"
    fails = (
        '#!/bin/sh\ncase "$*" in *--help) ;; "tool upgrade"*) '
        'echo "uv\'s reason" >&2; exit 2 ;; esac\n'
    )
    _write(uv, uv.read_text().replace("#!/bin/sh\n", fails, 1))

    result = run()

    assert result.returncode != 0
    assert "uv's reason" in result.stderr
    assert "Installation complete" not in result.stdout
    assert "tool install" not in (home / "calls").read_text()


@pytest.mark.parametrize(
    "args", [("--extras", "server"), ("--extras=server",), ("--no-extras",), ("--dev",)]
)
def test_options_replace_the_installed_gptme_and_say_so(updating, args):
    _, home, run = updating

    result = run(*args)

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text()
    assert "uv tool install --upgrade --force" in calls
    assert "tool upgrade" not in calls
    assert "packages you added will be gone" in result.stderr


@pytest.mark.parametrize(
    "limit", ["==0.39.0", "<0.40", ">=0.30, <0.40", "~=0.39.0", "<=0.39.0", "!=0.41.2"]
)
def test_update_says_that_a_version_limit_stays(updating, limit):
    installed, home, run = updating
    installed(f"gptme v0.39.0 [required: {limit}]")

    result = run()

    assert result.returncode == 0, result.stderr
    assert UPGRADE in (home / "calls").read_text()
    assert "installed with a version limit" in result.stderr
    assert limit in result.stdout
    # The command it names installs anew, with only the extras given there.
    assert "Other extras and packages you added will be gone" in result.stderr


@pytest.mark.parametrize(
    "required", [">=0.30", " git+https://github.com/gptme/gptme.git"]
)
def test_no_warning_about_a_requirement_that_does_not_hold_it_back(updating, required):
    installed, _, run = updating
    installed(f"gptme v0.39.0 [required: {required}]")

    result = run()

    assert result.returncode == 0, result.stderr
    assert "version limit" not in result.stderr


@pytest.mark.parametrize("limit", ["<2", ">=0.30, <1", "~=0.39", "!=0.38.0"])
def test_no_warning_about_a_limit_that_allows_the_newest_gptme(updating, limit):
    installed, home, run = updating
    installed(f"gptme v0.39.0 [required: {limit}]", allows=f'gptme|"gptme{limit}"')

    result = run()

    assert result.returncode == 0, result.stderr
    assert UPGRADE in (home / "calls").read_text()
    assert "version limit" not in result.stderr


def test_looks_for_the_newest_gptme_with_the_python_the_update_uses(updating):
    """The one gptme has now can be too old for it, and then hides what a limit does."""
    installed, home, run = updating
    installed("gptme v0.39.0 [required: <0.40]")

    result = run()

    assert result.returncode == 0, result.stderr
    assert "installed with a version limit" in result.stderr
    calls = (home / "calls").read_text().splitlines()
    compiles = [call for call in calls if "pip compile" in call]
    assert len(compiles) == 2
    assert all("--python >=3.11.5,<3.15 -" in call for call in compiles)


def test_warns_about_a_limit_when_uv_cannot_tell_the_newest_gptme(updating):
    installed, home, run = updating
    installed("gptme v0.39.0 [required: <2]")
    uv = home.parent / "bin" / "uv"
    fails = '#!/bin/sh\ncase "$*" in "pip compile"*) exit 2 ;; esac\n'
    _write(uv, uv.read_text().replace("#!/bin/sh\n", fails, 1))

    result = run()

    assert result.returncode == 0, result.stderr
    assert UPGRADE in (home / "calls").read_text()
    assert "installed with a version limit" in result.stderr


@pytest.mark.parametrize("status", [0, 2])
def test_says_why_additions_are_lost_when_uv_cannot_update(updating, status):
    """As when its Python is gone: uv then doesn't list gptme, and can't upgrade it."""
    installed, home, run = updating
    installed(f'other v1.0"; echo "uv\'s reason" >&2; exit {status}; echo "')

    result = run()

    assert result.returncode == 0, result.stderr
    assert "uv tool install --upgrade --force" in (home / "calls").read_text()
    assert "uv's reason" in result.stderr
    assert "packages you added will be gone" in result.stderr


def test_uv_too_old_to_update_changes_nothing(updating):
    """uv before 0.4.17 has no `tool upgrade --python`."""
    _, home, run = updating
    uv = home.parent / "bin" / "uv"
    too_old = '#!/bin/sh\ncase "$*" in "tool upgrade --python"*) exit 2 ;; esac\n'
    _write(uv, uv.read_text().replace("#!/bin/sh\n", too_old, 1))

    result = run()

    assert result.returncode == 1
    assert "uv self update" in result.stderr
    assert "tool install" not in (home / "calls").read_text()

    # Asked for by name, it is installed anew: that works with an old uv too.
    assert run("--extras", "server").returncode == 0
    assert "tool install" in (home / "calls").read_text()


def test_updates_with_a_uv_that_is_not_on_path_yet(updating):
    """As in the terminal where the installer has just installed uv."""
    _, home, run = updating
    bin_dir = home.parent / "bin"
    (home / ".local" / "bin").mkdir(parents=True)
    (bin_dir / "uv").rename(home / ".local" / "bin" / "uv")

    result = run()

    assert result.returncode == 0, result.stderr
    assert UPGRADE in (home / "calls").read_text()
    # Not `uv tool update-shell`: the user's shell doesn't find uv yet.
    commands = _printed_commands(result.stdout)
    assert commands == [f'export PATH="{home}/.local/bin:$PATH"', "gptme"]
    assert _type(commands, home, str(bin_dir)) == "1.2.3\n"
    assert "If a new terminal does not find gptme" in result.stdout


@pytest.fixture
def from_pipx(machine):
    """A machine where pipx has installed gptme, with a python3 that new releases support."""
    bin_dir, home, run = machine
    env = home / ".local" / "share" / "pipx" / "venvs" / "gptme"
    _write(env / "bin" / "gptme", "#!/bin/sh\necho 1.2.3\n")
    _write(env / "bin" / "python", "#!/bin/sh\nexit 0\n")
    _write(env / "pipx_metadata.json", "{}")
    (home / ".local" / "bin").mkdir(parents=True)
    (home / ".local" / "bin" / "gptme").symlink_to(env / "bin" / "gptme")
    _write(bin_dir / "pipx", '#!/bin/sh\necho "pipx $*" >> "$HOME/calls"\n')
    _write(bin_dir / "python3", "#!/bin/sh\nexit 0\n")
    return bin_dir, home, env, run


# uv would install a second gptme, without what was added to the one from pipx.
@pytest.mark.parametrize("has_uv", [True, False])
def test_pipx_updates_what_pipx_installed(from_pipx, has_uv):
    bin_dir, home, _, run = from_pipx
    if has_uv:
        _write(bin_dir / "uv", UV_STUB)

    result = run()

    assert result.returncode == 0, result.stderr
    # With pipx 1.0, `install --force` leaves the old version in place.
    assert (home / "calls").read_text() == "pipx upgrade gptme\n"
    assert "keeping:  the extras and packages you added" in result.stdout
    assert "will be gone" not in result.stderr


@pytest.mark.parametrize("python", ["gone", "too old"])
def test_pipx_moves_gptme_to_a_supported_python(from_pipx, python):
    """After a system upgrade. pipx itself keeps the environment's Python."""
    _, home, env, run = from_pipx
    (env / "bin" / "python").unlink()
    if python == "too old":
        _write(env / "bin" / "python", "#!/bin/sh\nexit 1\n")

    result = run()

    assert result.returncode == 0, result.stderr
    assert (home / "calls").read_text() == (
        "pipx reinstall --python python3 gptme\npipx upgrade gptme\n"
    )


def test_options_reach_a_gptme_from_pipx(from_pipx):
    _, home, _, run = from_pipx

    result = run("--extras", "server")

    assert result.returncode == 0, result.stderr
    assert (home / "calls").read_text() == (
        "pipx install --force --python python3 gptme[server]\n"
    )


def test_pipx_updates_a_gptme_with_a_python_of_its_own(from_pipx):
    """From `pipx install --python python3.12 gptme`, where python3 is too old."""
    bin_dir, home, _, run = from_pipx
    _write(bin_dir / "uv", UV_STUB)
    _write(bin_dir / "python3", "#!/bin/sh\nexit 1\n")

    result = run()

    assert result.returncode == 0, result.stderr
    assert (home / "calls").read_text() == "pipx upgrade gptme\n"


# pipx removes the environment, then installs. If it fails before that, `install --force`
# would use the old Python, and could install an old gptme.
@pytest.mark.parametrize("removed", [True, False])
@pytest.mark.parametrize("args", [(), ("--extras", "server")])
def test_a_failed_move_to_another_python(from_pipx, args, removed):
    bin_dir, home, env, run = from_pipx
    (env / "bin" / "python").unlink()
    _write(
        bin_dir / "pipx",
        '#!/bin/sh\necho "pipx $*" >> "$HOME/calls"\n[ "$1" = reinstall ] || exit 0\n'
        + (f'{shutil.which("rm")} -r "{env}"\n' if removed else "")
        + "exit 1\n",
    )

    result = run(*args)

    calls = "pipx reinstall --python python3 gptme\n"
    if args and removed:
        # The stand-in for pipx installs nothing, so the script stops after it.
        assert "does not start" in result.stderr
        calls += "pipx install --force --python python3 gptme[server]\n"
    else:
        assert result.returncode != 0
        expected = "pipx removed gptme" if removed else "could not move gptme"
        assert expected in result.stderr
        assert ("Run this installer again" in result.stderr) == removed
    assert (home / "calls").read_text() == calls


def test_a_gptme_injected_into_another_tool_gets_its_own_install(from_pipx):
    """From `pipx inject some-tool gptme --include-apps`: pipx has no gptme to upgrade."""
    _, home, env, run = from_pipx
    other = env.rename(env.with_name("some-tool"))
    link = home / ".local" / "bin" / "gptme"
    link.unlink()
    link.symlink_to(other / "bin" / "gptme")

    result = run()

    assert result.returncode == 0, result.stderr
    assert (home / "calls").read_text() == (
        "pipx install --force --python python3 gptme[browser]\n"
    )


def test_a_link_to_a_deleted_pipx_environment_is_no_error(from_pipx):
    _, home, env, run = from_pipx
    shutil.rmtree(env)

    result = run()

    assert (home / "calls").read_text() == (
        "pipx install --force --python python3 gptme[browser]\n"
    )
    assert "cd" not in result.stderr


@pytest.mark.parametrize(
    ("missing", "reason"),
    [
        ("pipx", "pipx command was not found"),
        ("python", "nor python3 is version 3.11.5 to 3.14"),
    ],
)
def test_uv_says_so_when_it_replaces_a_gptme_from_pipx(from_pipx, missing, reason):
    bin_dir, home, env, run = from_pipx
    _write(bin_dir / "uv", UV_STUB)
    if missing == "pipx":
        (bin_dir / "pipx").unlink()
    else:
        (env / "bin" / "python").unlink()
        (bin_dir / "python3").unlink()

    result = run()

    assert result.returncode == 0, result.stderr
    assert "uv tool install --upgrade --force" in (home / "calls").read_text()
    assert "pipx installed your gptme" in result.stderr
    assert reason in result.stderr
    assert "packages you added will be gone" in result.stderr


def test_failed_uv_bootstrap_is_an_error(machine):
    bin_dir, _, run = machine
    _write(bin_dir / "curl", "#!/bin/sh\nexit 22\n")

    result = run()

    assert result.returncode == 1
    assert "Could not install uv" in result.stderr
    assert "Installation complete" not in result.stdout


def test_existing_uv_on_path_is_used_without_path_warning(machine):
    bin_dir, home, run = machine
    _write(bin_dir / "uv", UV_STUB)
    _write(bin_dir / "curl", '#!/bin/sh\necho "curl $*" >> "$HOME/calls"\n')
    (bin_dir / "gptme").symlink_to(home / ".local/bin/gptme")

    result = run("--no-extras")

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text()
    assert "curl" not in calls
    assert "uv tool install --upgrade --force --python >=3.11.5,<3.15 gptme\n" in calls
    assert "export PATH" not in result.stdout
    # A symlink to the fresh install is the same gptme, not a shadowing one.
    assert "another copy" not in result.stderr


# "absent": the install dir is not on PATH at all, as after installing uv
@pytest.mark.parametrize("install_dir_is", ["later", "absent", "first"])
def test_warns_when_an_older_gptme_comes_first_on_path(machine, install_dir_is):
    bin_dir, home, run = machine
    _write(bin_dir / "uv", UV_STUB)
    # An older gptme from another source (conda, Homebrew, pip --user elsewhere).
    old_dir = home / "old" / "bin"
    _write(old_dir / "gptme", "#!/bin/sh\necho 0.1.0\n")
    install_dir = home / ".local" / "bin"
    dirs = {
        "later": [old_dir, install_dir],
        "absent": [old_dir],
        "first": [install_dir, old_dir],
    }[install_dir_is]

    path = ":".join(map(str, [bin_dir, *dirs]))
    result = run("--no-extras", PATH=path)

    assert result.returncode == 0, result.stderr
    assert "gptme installed: 1.2.3" in result.stdout
    # Whatever comes first, the last lines start the gptme just installed.
    commands = _printed_commands(result.stdout)
    assert _type(commands or ["gptme"], home, path) == "1.2.3\n"
    if install_dir_is != "first":
        assert (
            f"runs another copy: {old_dir}/gptme, not {install_dir}/gptme"
            in result.stderr
        )
        assert "shell profile" in result.stderr
        assert f'export PATH="{install_dir}:$PATH"' in result.stderr
        # Uninstalling the other copy would leave no gptme on PATH at all.
        assert ("Uninstall that copy" in result.stderr) == (install_dir_is == "later")
    else:
        assert "another copy" not in result.stderr


@pytest.mark.parametrize(("python_ok", "used"), [(True, "pipx"), (False, "uv")])
def test_pipx_is_used_only_with_a_supported_python(machine, python_ok, used):
    bin_dir, home, run = machine
    _write(home / "uv-stub", UV_STUB)
    _write(bin_dir / "curl", BOOTSTRAP_CURL)
    # Only knows `install`, like the pipx 1.0 in Ubuntu 22.04.
    _write(
        bin_dir / "pipx",
        UV_STUB.replace("uv $*", "pipx $*")
        .replace('"tool install"*)', '"install"*)')
        .replace("esac", "  *) exit 2 ;;\nesac"),
    )
    _write(bin_dir / "python3", f"#!/bin/sh\nexit {0 if python_ok else 1}\n")

    result = run()

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text()
    assert ("pipx install --force --python python3 gptme[browser]" in calls) == (
        used == "pipx"
    )
    assert ("uv tool install" in calls) == (used == "uv")


def test_resolve_ignores_cdpath(tmp_path: Path) -> None:
    """resolve() must not search CDPATH or capture its stdout for relative paths."""
    text = SCRIPT.read_text(encoding="utf-8")
    start = text.index("resolve() (")
    end = text.index("\n)\n", start) + len("\n)\n")
    resolve_fn = text[start:end]

    real_dir = tmp_path / "real"
    target = real_dir / "bin" / "gptme"
    _write(target, "#!/bin/sh\n")

    cdpath_base = tmp_path / "cdpath_base"
    (cdpath_base / "bin").mkdir(parents=True)

    env = os.environ.copy()
    env["CDPATH"] = str(cdpath_base)
    result = subprocess.run(
        ["sh", "-c", f"{resolve_fn}\nresolve 'bin/gptme'\n"],
        cwd=real_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == str(target.resolve())
    assert "\n" not in result.stdout.strip()
