"""Shell commands must reach bash as UTF-8 whatever the locale encoding is.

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
