#!/usr/bin/env python3
"""Vendor gptme_sessions from a pinned gptme-contrib commit for PyInstaller builds.

The PyInstaller sidecar (``scripts/pyinstaller/gptme-server.spec``) bundles
``gptme_sessions`` at build time so packaged desktop installs can discover and
inspect external sessions without requiring a separate ``gptme-sessions`` CLI
on PATH (see gptme/gptme#5700).

Set ``GPTME_SESSIONS_SRC`` (or pass ``--source``) to copy from a local
``gptme_sessions`` package directory instead of downloading from GitHub.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

GPTME_CONTRIB_REPO = "gptme/gptme-contrib"
GPTME_CONTRIB_COMMIT = "23458af7a7dad1784e2b086147d519a6ed383f26"
PACKAGE_SUBPATH = "packages/gptme-sessions/src/gptme_sessions"


def _archive_url(commit: str) -> str:
    return f"https://github.com/{GPTME_CONTRIB_REPO}/archive/{commit}.tar.gz"


def vendor_from_local(source: Path, dest_root: Path) -> Path:
    src = source.resolve()
    if (src / "gptme_sessions" / "discovery.py").is_file():
        src = src / "gptme_sessions"
    if not (src / "discovery.py").is_file():
        raise FileNotFoundError(f"Expected gptme_sessions/discovery.py under {source}")
    target = dest_root / "gptme_sessions"
    if target.exists():
        shutil.rmtree(target)
    dest_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src,
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    return target


def vendor_from_tarball(tar_bytes: bytes, dest_root: Path) -> Path:
    target = dest_root / "gptme_sessions"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    target_resolved = target.resolve()

    marker = f"/{PACKAGE_SUBPATH}/"
    extracted = 0
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            idx = member.name.find(marker)
            if idx == -1:
                continue
            rel = member.name[idx + len(marker) :]
            if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                continue
            if "__pycache__" in Path(rel).parts or rel.endswith((".pyc", ".pyo")):
                continue
            out_path = (target / rel).resolve()
            if target_resolved not in out_path.parents:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is None:
                continue
            with src_f, out_path.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            extracted += 1

    if extracted == 0 or not (target / "discovery.py").is_file():
        raise RuntimeError(
            f"Failed to extract {PACKAGE_SUBPATH}/discovery.py from tarball "
            f"(extracted {extracted} files)"
        )
    return target


def vendor_from_github(commit: str, dest_root: Path, timeout: float = 60.0) -> Path:
    url = _archive_url(commit)
    req = urllib.request.Request(
        url, headers={"User-Agent": "gptme-pyinstaller-vendor/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    return vendor_from_tarball(data, dest_root)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("build/vendor"),
        help="Destination root directory (default: build/vendor)",
    )
    ap.add_argument(
        "--commit",
        default=os.environ.get("GPTME_CONTRIB_COMMIT", GPTME_CONTRIB_COMMIT),
        help="Pinned gptme-contrib commit SHA",
    )
    ap.add_argument(
        "--source",
        type=Path,
        default=(
            Path(os.environ["GPTME_SESSIONS_SRC"])
            if os.environ.get("GPTME_SESSIONS_SRC")
            else None
        ),
        help="Local gptme_sessions directory (overrides GitHub download)",
    )
    args = ap.parse_args(argv)

    if args.source is not None:
        target = vendor_from_local(args.source, args.output)
        print(f"Vendored gptme_sessions from local path {args.source} -> {target}")
    else:
        target = vendor_from_github(args.commit, args.output)
        print(
            f"Vendored gptme_sessions from {GPTME_CONTRIB_REPO}@{args.commit[:12]} -> {target}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
