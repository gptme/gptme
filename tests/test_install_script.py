"""scripts/install.sh, the documented one-line installer, run against stub tools."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "install.sh"

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX shell installer")

# Stands in for uv: logs its arguments and "installs" a gptme that starts.
UV_STUB = """#!/bin/sh
echo "uv $*" >> "$HOME/calls"
case "$*" in
  "tool dir") echo "$HOME/tools" ;;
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
        "mktemp",
        "rm",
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
    # The script's own PATH change does not reach the user's shell, so say so.
    assert f'export PATH="{home}/.local/bin:$PATH"' in result.stderr
    # The uv installer may not have edited the user's shell profile (UV_NO_MODIFY_PATH, other shells).
    assert "uv tool update-shell" in result.stderr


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


RECEIPT = """[tool]
requirements = [
    { name = "gptme", extras = ["browser", "server"], specifier = "==0.39.0" },
    { name = "wikipedia" },
    { name = "pandas", extras = ["excel"], specifier = ">=2" },
    { name = "my-plugin", editable = "/home/sam/my plugin" },
    { name = "tool", git = "https://example.com/t.git?rev=v1" },
]
"""


@pytest.fixture
def updating(machine):
    """A machine where `uv tool install` has put an older gptme, with additions."""
    bin_dir, home, run = machine
    # One argument a line, as they can have spaces. Keeps the file of addresses.
    _write(
        bin_dir / "uv",
        UV_STUB.replace('echo "uv $*"', "printf '%s\\n' uv \"$@\"")
        .replace(
            '"tool install"*)',
            """"tool install"*)
    previous=
    for arg in "$@"; do
      [ "$previous" != --with-requirements ] || cp -p "$arg" "$HOME/addresses"
      previous=$arg
    done""",
        )
        .replace(
            '"tool dir --bin")',
            # No Python to be had from uv, unless a test gives it one.
            '"python find "*|"run "*) exit 2 ;;\n  "tool dir --bin")',
        ),
    )
    tool = home / "tools" / "gptme"
    (tool / "bin").mkdir(parents=True)
    (tool / "bin" / "python").symlink_to(sys.executable)
    (tool / "uv-receipt.toml").write_text(RECEIPT, encoding="utf-8")
    return tool, home, run


@pytest.mark.parametrize(
    ("args", "package"),
    [
        ((), "gptme[browser,server]"),
        (("--extras", "datascience"), "gptme[datascience,browser,server]"),
        (("--no-extras",), "gptme"),
    ],
)
def test_update_keeps_what_was_added(updating, args, package):
    _, home, run = updating

    result = run(*args)

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text().splitlines()
    install = calls[calls.index("--force") :]
    address_file = install[install.index("--with-requirements") + 1]
    # The version is the one thing not kept: it would stop the update.
    assert install[: install.index(package) + 1] == [
        "--force",
        "--python",
        ">=3.11.5,<3.15",
        "--with",
        "wikipedia",
        "--with",
        "pandas[excel]>=2",
        "--with-editable",
        "/home/sam/my plugin",
        "--with-requirements",
        address_file,
        package,
    ]
    addresses = home / "addresses"
    assert addresses.read_text() == "tool @ git+https://example.com/t.git@v1\n"
    assert addresses.stat().st_mode & 0o077 == 0
    assert not Path(address_file).exists()
    assert "wikipedia" in result.stdout


@pytest.mark.parametrize(
    ("env", "changed"),
    [
        ({}, {}),
        # A mirror that has moved: the old one must not win, under either name.
        (
            {"UV_INDEX_URL": "https://new.example/simple"},
            {"DEFAULT_INDEX": "", "INDEX_URL": "https://new.example/simple"},
        ),
        (
            {"UV_DEFAULT_INDEX": "https://new.example/simple"},
            {"DEFAULT_INDEX": "https://new.example/simple", "INDEX_URL": ""},
        ),
        # The earlier ones stay: a kept package may be only there.
        (
            {
                "UV_INDEX": "https://new.example/simple",
                "UV_EXTRA_INDEX_URL": "https://extra.example/simple",
                "UV_FIND_LINKS": "/new wheels",
                "UV_INDEX_STRATEGY": "first-index",
                "UV_KEYRING_PROVIDER": "disabled",
            },
            {
                "INDEX": "https://new.example/simple acme=https://acme.example/simple",
                "FIND_LINKS": "/new wheels,file:///home/sam/my%20wheels",
                "INDEX_STRATEGY": "first-index",
                "KEYRING_PROVIDER": "disabled",
            },
        ),
    ],
)
def test_update_keeps_where_packages_came_from(updating, env, changed):
    """Else a private package is looked up on PyPI, where anybody can take its name."""
    tool, home, run = updating
    options = """
[tool.options]
index = [
    { name = "acme", url = "https://acme.example/simple", explicit = false, default = false },
    { url = "https://mirror.example/simple", explicit = false, default = true },
    { name = "torch", url = "https://torch.example/simple", explicit = true, default = false },
]
index-url = "https://sam:secret@old.example/simple"
extra-index-url = ["https://extra.example/simple"]
find-links = ["file:///home/sam/my%20wheels"]
index-strategy = "unsafe-best-match"
keyring-provider = "subprocess"
no-index = true
"""
    (tool / "uv-receipt.toml").write_text(RECEIPT + options, encoding="utf-8")
    stub = home.parent / "bin" / "uv"
    log = """"tool install"*)
    for name in DEFAULT_INDEX INDEX INDEX_URL EXTRA_INDEX_URL FIND_LINKS INDEX_STRATEGY KEYRING_PROVIDER; do
      eval "echo \\"\\$UV_$name\\"" >> "$HOME/sources"
    done"""
    _write(stub, stub.read_text().replace('"tool install"*)', log))

    result = run(**env)

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text().splitlines()
    start = calls.index("/home/sam/my plugin") + 1
    assert calls[start : calls.index("--with-requirements")] == ["--no-index"]
    expected = {
        "DEFAULT_INDEX": "https://mirror.example/simple",
        "INDEX": "acme=https://acme.example/simple",
        "INDEX_URL": "https://sam:secret@old.example/simple",
        "EXTRA_INDEX_URL": "https://extra.example/simple",
        "FIND_LINKS": "file:///home/sam/my%20wheels",
        "INDEX_STRATEGY": "unsafe-best-match",
        "KEYRING_PROVIDER": "subprocess",
    }
    sources = (home / "sources").read_text().splitlines()
    assert sources == list((expected | changed).values())
    # Other users of the machine can see the arguments.
    assert not any("secret" in call for call in calls)
    assert "wikipedia" in result.stdout
    assert "secret" not in result.stdout


def test_update_does_not_show_a_password_in_an_address(updating):
    tool, home, run = updating
    url = "https://sam:secret@acme.example/acme-1.0-py3-none-any.whl"
    receipt = RECEIPT.replace(
        '{ name = "wikipedia"',
        f'{{ name = "acme", url = "{url}" }},\n{{ name = "wikipedia"',
    )
    assert url in receipt
    (tool / "uv-receipt.toml").write_text(receipt, encoding="utf-8")

    result = run()

    assert result.returncode == 0, result.stderr
    assert f"acme @ {url}" in (home / "addresses").read_text().splitlines()
    # Other users of the machine can see the arguments.
    assert "secret" not in (home / "calls").read_text()
    assert "acme" in result.stdout
    assert "secret" not in result.stdout + result.stderr


def test_update_does_not_use_the_index_of_one_package_for_all(updating):
    tool, home, run = updating
    receipt = RECEIPT.replace(
        '{ name = "wikipedia"',
        '{ name = "wikipedia", index = "https://torch.example/simple"',
    )
    assert receipt != RECEIPT
    (tool / "uv-receipt.toml").write_text(receipt, encoding="utf-8")

    result = run()

    assert result.returncode == 0, result.stderr
    assert "add them again after this: wikipedia pandas my-plugin tool" in result.stderr
    calls = (home / "calls").read_text()
    assert "torch.example" not in calls
    assert "wikipedia" not in calls
    # The extras need no index, and no second Python is fetched to read the same again.
    assert "gptme[browser,server]" in calls.splitlines()
    assert "run" not in calls.splitlines()


def test_update_keeps_what_was_added_when_uv_is_not_on_path(updating):
    tool, home, run = updating
    bin_dir = home.parent / "bin"
    (bin_dir / "uv").rename(home / "uv-stub")
    _write(bin_dir / "curl", BOOTSTRAP_CURL)
    default = home / ".local" / "share" / "uv" / "tools"
    default.mkdir(parents=True)
    tool.rename(default / "gptme")

    result = run()

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text().splitlines()
    assert "wikipedia" in calls
    assert "gptme[browser,server]" in calls


def test_update_keeps_what_was_added_on_python_3_10(updating):
    """It has no tomllib. gptme's own tomlkit reads the receipt."""
    tool, home, run = updating
    python = tool / "bin" / "python"
    python.unlink()
    hide = "import sys; sys.modules['tomllib'] = None; sys.argv = sys.argv[2:]; exec(sys.stdin.read())"
    _write(python, f'#!/bin/sh\nexec "{sys.executable}" -c "{hide}" "$@"\n')

    result = run()

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text().splitlines()
    assert "wikipedia" in calls
    assert "gptme[browser,server]" in calls


@pytest.fixture
def python_gone(updating):
    """The Python gptme was installed with is gone, and `uv run` gets another."""
    tool, home, run = updating
    python = tool / "bin" / "python"
    python.unlink()
    python.symlink_to(home / "removed-python")
    stub = home.parent / "bin" / "uv"
    # uv run --no-project --python RANGE python ARGS...
    _write(
        stub,
        stub.read_text().replace(
            '"python find "*|"run "*) exit 2',
            '"python find "*) [ -e "$HOME/has-python" ] || exit 2 ;;\n'
            f'  "run "*) shift 5; exec "{sys.executable}" "$@"',
        ),
    )
    return home, run


@pytest.mark.parametrize("has_python", [True, False])
def test_update_keeps_what_was_added_when_its_python_is_gone(python_gone, has_python):
    home, run = python_gone
    if has_python:
        (home / "has-python").touch()

    result = run()

    assert result.returncode == 0, result.stderr
    calls = (home / "calls").read_text().splitlines()
    assert "wikipedia" in calls
    assert "gptme[browser,server]" in calls


def test_no_python_is_downloaded_before_the_user_agrees(python_gone):
    home, _ = python_gone
    bin_dir = home.parent / "bin"

    # No --yes, and a session of its own: no terminal to ask on.
    result = subprocess.run(
        [str(bin_dir / "sh"), "-s"],
        input=SCRIPT.read_text(),
        env={"PATH": str(bin_dir), "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        start_new_session=True,
    )

    assert result.returncode == 1
    assert "uv would download now" in result.stdout
    calls = (home / "calls").read_text().splitlines()
    assert "run" not in calls
    assert "install" not in calls


def test_update_says_so_when_it_cannot_read_what_was_added(updating):
    tool, home, run = updating
    (tool / "uv-receipt.toml").write_text("not toml", encoding="utf-8")

    result = run()

    assert result.returncode == 0, result.stderr
    assert "Could not read what you added" in result.stderr
    calls = (home / "calls").read_text().splitlines()
    assert "gptme[browser]" in calls
    # Its Python works, so another one would not help and must not be downloaded.
    assert "--no-project" not in calls


def test_update_that_fails_says_how_to_start_over(updating):
    tool, home, run = updating
    stub = home.parent / "bin" / "uv"
    _write(
        stub, stub.read_text().replace('"tool install"*)', '"tool install"*) exit 2')
    )

    result = run()

    assert result.returncode == 1
    # Uninstalling deletes the only list of what was added.
    save = result.stderr.index(f'cp "{tool}/uv-receipt.toml"')
    assert save < result.stderr.index("uv tool uninstall gptme")
    assert "Installation complete" not in result.stdout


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
    assert "not on your PATH" not in result.stderr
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

    result = run("--no-extras", PATH=":".join(map(str, [bin_dir, *dirs])))

    assert result.returncode == 0, result.stderr
    assert "gptme installed: 1.2.3" in result.stdout
    assert "not on your PATH yet" not in result.stderr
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
