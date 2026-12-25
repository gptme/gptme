#!/usr/bin/env python3
"""Validate that a built gptme package contains required runtime assets."""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path

_WEBUI_INDEX = "gptme/server/webui-dist/index.html"
_WEBUI_ASSETS_PREFIX = "gptme/server/webui-dist/assets/"
_RUNTIME_ASSETS = (
    "gptme/py.typed",
    "gptme/__init__.pyi",
    "gptme/data/faq.yaml",
    "gptme/eval/tbench/setup.sh",
    "gptme/server/computer_view/computer.html",
    "gptme/util/export_templates/index.html",
    "gptme/util/export_templates/main.js",
    "gptme/util/export_templates/style.css",
    "media/bell.wav",
    "media/camera_shutter.wav",
    "media/cancel.wav",
    "media/chime.wav",
    "media/chime_clean_ring.wav",
    "media/chime_complex_ring.wav",
    "media/chime_improved.wav",
    "media/dispatch.wav",
    "media/drilling.wav",
    "media/error.wav",
    "media/file_write.wav",
    "media/icon-mono.svg",
    "media/icon.svg",
    "media/logo.png",
    "media/page_turn.wav",
    "media/sawing.wav",
    "media/seashell_click.wav",
    "media/success.wav",
    "media/timeout.wav",
)


def _archive_members(path: Path) -> set[str]:
    """Return normalized member names from a wheel or source archive."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return set(archive.namelist())
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            members = archive.getnames()
        # Source distributions wrap all files in a versioned root directory.
        return {name.split("/", 1)[-1] for name in members if "/" in name}
    raise ValueError(f"unsupported package archive: {path}")


def validate_package(path: Path) -> None:
    """Raise ValueError when a package omits required runtime assets."""
    members = _archive_members(path)
    missing: list[str] = []
    if _WEBUI_INDEX not in members:
        missing.append(_WEBUI_INDEX)
    if not any(name.startswith(_WEBUI_ASSETS_PREFIX) for name in members):
        missing.append(f"{_WEBUI_ASSETS_PREFIX}*")
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{path} is missing required bundled web UI assets: {joined}")
    missing = [name for name in _RUNTIME_ASSETS if name not in members]
    if missing:
        raise ValueError(
            f"{path} is missing required runtime assets: {', '.join(missing)}"
        )


class _Arguments(argparse.Namespace):
    archives: list[Path]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args(namespace=_Arguments())

    try:
        for archive in args.archives:
            validate_package(archive)
            print(f"Validated runtime assets in {archive}")
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
