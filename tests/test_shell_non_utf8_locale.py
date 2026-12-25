"""Commands reach bash, and its output comes back, whatever the locale encoding is.

On Windows the locale encoding is the ANSI code page, often cp1252, which has
no CJK or emoji. A C locale with UTF-8 mode and locale coercion off gives a
narrower encoder on Linux, so the same code path fails there.
"""

import os
import shutil
import subprocess
import sys

import pytest

SCRIPT = """
from gptme.tools.shell import ShellSession
s = ShellSession()
try:
    # escapes keep this argv ASCII, which the C locale can decode
    rc, out, err = s.run("echo 'Gr\\xfc\\xdfe \\u65e5\\u672c \\U0001f44b'", output=False)
    print(rc, out.encode("unicode_escape").decode())
finally:
    s.close()
"""


HEREDOC_SCRIPT = SCRIPT.replace(
    "echo 'Gr\\xfc\\xdfe \\u65e5\\u672c \\U0001f44b'",
    # bash warns about this here-document, which sends the script through the
    # second syntax probe
    "msg=$(cat <<EOF\\n\\u65e5\\u672c\\nEOF)\\necho ok",
)


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_command_outside_the_locale_encoding_runs(tmp_path):
    env = dict(
        os.environ,
        LC_ALL="C",
        PYTHONUTF8="0",
        PYTHONCOERCECLOCALE="0",
        PYTHONIOENCODING="utf-8",
        HOME=str(tmp_path),
    )
    env.pop("XDG_CONFIG_HOME", None)
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
        check=False,
    )
    stderr = result.stderr.decode("utf-8", "replace")
    assert "UnicodeEncodeError" not in stderr, stderr
    assert result.stdout.decode().strip() == (
        "0 Gr\\xfc\\xdfe \\u65e5\\u672c \\U0001f44b"
    ), stderr


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_unicode_heredoc_in_command_substitution_runs(tmp_path):
    env = dict(
        os.environ,
        LC_ALL="C",
        PYTHONUTF8="0",
        PYTHONCOERCECLOCALE="0",
        PYTHONIOENCODING="utf-8",
        HOME=str(tmp_path),
    )
    env.pop("XDG_CONFIG_HOME", None)
    result = subprocess.run(
        [sys.executable, "-c", HEREDOC_SCRIPT],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
        check=False,
    )
    stderr = result.stderr.decode("utf-8", "replace")
    assert "UnicodeEncodeError" not in stderr, stderr
    assert result.stdout.decode().strip() == "0 ok", stderr


def _compile_latin1_locale(tmp_path):
    """Compile a temporary de_DE.ISO-8859-1 locale for Latin-1 tests."""
    locale_dir = tmp_path / "locale"
    locale_dir.mkdir()
    res = subprocess.run(
        [
            "localedef",
            "-i",
            "de_DE",
            "-f",
            "ISO-8859-1",
            str(locale_dir / "de_DE.ISO-8859-1"),
        ],
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        pytest.skip(
            f"localedef unavailable: {res.stderr.decode('utf-8', 'replace').strip()}"
        )
    return locale_dir


LATIN1_SCRIPT = """
import os
from pathlib import Path
from gptme.tools import shell
from gptme.tools.shell import ShellSession

# escapes keep this argv ASCII, so the Latin-1 child reads the intended characters
Path("\\xfcber.txt").write_text("hallo\\n", encoding="utf-8")
Path("\\xfcber").mkdir()
Path("utf8.txt").write_text("\\xe4 \\u65e5\\n", encoding="utf-8")
folder = os.path.abspath("\\xfcber")
s = ShellSession()
try:
    for command in (
        "cat \\xfcber.txt",
        "cat \\xfcber.txt && echo '\\u65e5\\u672c'",
        "ls -d \\xfc*.txt",
        "printf '\\xe4\\nz\\na\\n' | sort",
        "cat utf8.txt",
        "cd \\xfcber && echo in",
    ):
        rc, out, err = s.run(command, output=False)
        print(rc, ascii(out.split()))
    print(s._cwd == folder)
    # What a promoted command hands to the next shell, from a folder named in Latin-1
    shell._promoted_next_state.set(shell._snapshot_promoted_state(s))
    fresh = ShellSession()
    try:
        shell._apply_promoted_state(fresh)
        print(fresh._cwd == folder)
    finally:
        fresh.close()
    # sudo's path
    rc, out, err = s._run_with_tty("ls -d ../\\xfc*.txt; echo '\\u65e5'", output=False)
    print(rc, ascii(out.split()))
finally:
    s.close()
"""


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("localedef") is None,
    reason="needs bash and localedef",
)
def test_latin1_locale_names_and_output(tmp_path):
    """bash finds the files Python wrote, and its output comes back readable."""
    locale_dir = _compile_latin1_locale(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    env = dict(
        os.environ,
        LOCPATH=str(locale_dir),
        LC_ALL="de_DE.ISO-8859-1",
        PYTHONUTF8="0",
        PYTHONIOENCODING="utf-8",
        HOME=str(tmp_path),
    )
    env.pop("XDG_CONFIG_HOME", None)
    result = subprocess.run(
        [sys.executable, "-c", LATIN1_SCRIPT],
        env=env,
        cwd=workdir,
        capture_output=True,
        timeout=120,
        check=False,
    )
    stderr = result.stderr.decode("utf-8", "replace")
    assert result.stdout.decode().splitlines() == [
        "0 ['hallo']",
        "0 ['hallo', '\\u65e5\\u672c']",
        "0 ['\\xfcber.txt']",
        "0 ['a', '\\xe4', 'z']",
        "0 ['\\xe4', '\\u65e5']",
        "0 ['in']",
        "True",
        "True",
        "0 ['../\\xfcber.txt', '\\u65e5']",
    ], stderr
