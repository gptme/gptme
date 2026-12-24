"""Console commands must not crash when stdout cannot encode their symbols.

A redirected stdout on Windows uses the ANSI code page, often cp1252, which has
no check mark or emoji. ``PYTHONIOENCODING=cp1252`` gives the same strict
encoder on any platform.
"""

import os
import subprocess
import sys

import pytest


@pytest.mark.slow
@pytest.mark.parametrize(
    ("module", "args"),
    [
        ("gptme.cli.util_entry", ["tools", "list"]),
        ("gptme.cli.doctor", []),
    ],
    ids=["util-tools-list", "doctor"],
)
def test_cp1252_stdout_does_not_crash(tmp_path, module, args):
    env = dict(
        os.environ,
        PYTHONIOENCODING="cp1252",
        PYTHONUTF8="0",
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
    )
    env.pop("XDG_CONFIG_HOME", None)
    result = subprocess.run(
        [sys.executable, "-c", f"from {module} import main; main()", *args],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert b"UnicodeEncodeError" not in result.stderr, result.stderr.decode("cp1252")
    # the symbol is escaped, and the command still prints its report
    assert b"\\u2" in result.stdout or b"\\U0001" in result.stdout
