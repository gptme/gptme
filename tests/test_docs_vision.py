"""Render vision annotations with the real docs type-resolution settings."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.slow
def test_vision_autodoc_with_lazy_pillow_import(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text(
        "import runpy\n"
        f"settings = runpy.run_path({str(root / 'docs' / 'conf.py')!r})\n"
        "extensions = ['sphinx.ext.autodoc']\n"
        "root_doc = 'index'\n"
        "nitpicky = settings['nitpicky']\n"
        "nitpick_ignore = settings['nitpick_ignore']\n"
        "autodoc_typehints_format = settings['autodoc_typehints_format']\n",
        encoding="utf-8",
    )
    (source / "index.rst").write_text(
        "Vision\n======\n\n.. autofunction:: gptme.tools.vision.view_image\n"
        "\n.. py:class:: gptme.message.Message\n",
        encoding="utf-8",
    )
    build = subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx.cmd.build",
            "-b",
            "html",
            "-W",
            str(source),
            str(tmp_path / "html"),
        ],
        env={
            **os.environ,
            "GPTME_MCP_IMPORT": "0",
            "GPTME_LOGS_HOME": str(tmp_path / "logs"),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert build.returncode == 0, build.stdout + build.stderr
