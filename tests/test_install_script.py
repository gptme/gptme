"""Tests for scripts/install.sh helpers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

INSTALL_SH = Path(__file__).resolve().parent.parent / "scripts" / "install.sh"


def _extract_resolve_fn() -> str:
    text = INSTALL_SH.read_text(encoding="utf-8")
    start = text.index("resolve() (")
    end = text.index("\n)\n", start) + len("\n)\n")
    return text[start:end]


def test_resolve_ignores_cdpath(tmp_path: Path) -> None:
    """resolve() must not search CDPATH or capture its stdout when given a relative path."""
    real_dir = tmp_path / "real"
    real_bin = real_dir / "bin"
    real_bin.mkdir(parents=True)
    target = real_bin / "gptme"
    target.write_text("#!/bin/sh\n", encoding="utf-8")

    cdpath_base = tmp_path / "cdpath_base"
    (cdpath_base / "bin").mkdir(parents=True)

    script = f"{_extract_resolve_fn()}\nresolve 'bin/gptme'\n"
    env = os.environ.copy()
    env["CDPATH"] = str(cdpath_base)

    result = subprocess.run(
        ["sh", "-c", script],
        cwd=real_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == str(target.resolve())
    assert "\n" not in result.stdout.strip()
