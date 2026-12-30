"""The guard reads files on Windows too, where ``os`` has no ``O_NONBLOCK``."""

import os

import pytest

from gptme.guards.secret_path import _find_secret_path_in_cmd
from gptme.tools.shell_validation import is_allowlisted


@pytest.mark.parametrize(
    "command",
    [
        # Reads the .npmrc, to see whether there is a login in it.
        "grep -r registry .",
        # Reads the file that says what to leave out.
        "grep -r --exclude-from=skip registry .",
    ],
)
def test_guard_reads_files_without_nonblock(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "skip").write_text("node_modules\n", encoding="utf-8")
    npmrc = tmp_path / ".npmrc"

    def verdict() -> tuple[bool, bool]:
        # Only for these calls: pytest itself needs it to remove the folder.
        with monkeypatch.context() as windows:
            windows.delattr(os, "O_NONBLOCK", raising=False)
            return (
                _find_secret_path_in_cmd(command, tmp_path) is not None,
                is_allowlisted(command, cwd=tmp_path),
            )

    npmrc.write_text("audit=false\n", encoding="utf-8")
    assert verdict() == (False, True)

    npmrc.write_text("//registry.npmjs.org/:_authToken=made-up\n", encoding="utf-8")
    assert verdict() == (True, False)
