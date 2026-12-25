"""Tests for build-time vendoring of gptme_sessions into PyInstaller builds."""

from __future__ import annotations

import importlib.util
import io
import tarfile
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "pyinstaller"
    / "vendor_gptme_sessions.py"
)
_SPEC = importlib.util.spec_from_file_location("vendor_gptme_sessions", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
vendor = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vendor)


def _make_tarball(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_vendor_from_tarball_extracts_package_and_skips_unrelated_and_traversal(
    tmp_path: Path,
):
    prefix = "gptme-contrib-abc123/packages/gptme-sessions/src/gptme_sessions"
    tar_bytes = _make_tarball(
        {
            f"{prefix}/__init__.py": b"__version__ = '0.2.0'\n",
            f"{prefix}/discovery.py": b"def discover_sessions(): return []\n",
            f"{prefix}/__pycache__/discovery.cpython-312.pyc": b"junk",
            f"{prefix}/../escape.py": b"nope",
            "gptme-contrib-abc123/README.md": b"ignored",
        }
    )

    target = vendor.vendor_from_tarball(tar_bytes, tmp_path / "vendor")
    assert (target / "__init__.py").is_file()
    assert (target / "discovery.py").is_file()
    assert not (target / "__pycache__").exists()
    assert not (tmp_path / "vendor" / "escape.py").exists()
    assert not (tmp_path / "vendor" / "README.md").exists()


def test_vendor_from_tarball_fails_when_discovery_missing(tmp_path: Path):
    tar_bytes = _make_tarball({"gptme-contrib-abc123/README.md": b"only readme"})
    with pytest.raises(RuntimeError, match="Failed to extract"):
        vendor.vendor_from_tarball(tar_bytes, tmp_path / "vendor")


def test_vendor_from_local_copies_package_and_validates(tmp_path: Path):
    src_pkg = tmp_path / "src" / "gptme_sessions"
    src_pkg.mkdir(parents=True)
    (src_pkg / "__init__.py").write_text("", encoding="utf-8")
    (src_pkg / "discovery.py").write_text("X = 1\n", encoding="utf-8")

    target = vendor.vendor_from_local(tmp_path / "src", tmp_path / "out")
    assert (target / "discovery.py").read_text(encoding="utf-8") == "X = 1\n"

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="discovery.py"):
        vendor.vendor_from_local(empty, tmp_path / "out2")
