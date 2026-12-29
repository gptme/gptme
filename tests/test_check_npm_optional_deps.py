"""scripts/check_npm_optional_deps.cjs follows npm's os/cpu negation rules."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "check_npm_optional_deps.cjs"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or sys.platform != "linux",
    reason="needs node on linux (the lockfile fixtures name linux)",
)


def _missing_packages(
    tmp_path: Path, *node_args: str, **meta: object
) -> subprocess.CompletedProcess:
    """Lockfile with one optional package that is not installed in node_modules."""
    lock = {"packages": {"node_modules/native-pkg": {"optional": True, **meta}}}
    (tmp_path / "package-lock.json").write_text(json.dumps(lock))
    return subprocess.run(
        ["node", *node_args, str(SCRIPT), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "meta",
    [
        {"os": ["linux"]},
        {"os": ["!win32"]},  # npm installs this on linux
        {"os": ["!win32", "!darwin"]},
        {"cpu": ["!no-such-cpu"]},
        {"os": ["linux"], "cpu": ["!no-such-cpu"]},
    ],
)
def test_missing_package_npm_would_install_here_is_reported(
    tmp_path: Path, meta: dict[str, list[str]]
) -> None:
    result = _missing_packages(tmp_path, **meta)
    assert result.returncode == 1, result.stderr
    assert "node_modules/native-pkg" in result.stderr


@pytest.mark.parametrize(
    "meta",
    [
        {"os": ["win32"]},
        {"os": ["!linux"]},
        {"cpu": ["arm64-nonexistent"]},
    ],
)
def test_missing_package_npm_would_skip_here_is_ignored(
    tmp_path: Path, meta: dict[str, list[str]]
) -> None:
    assert _missing_packages(tmp_path, **meta).returncode == 0


def test_package_that_excludes_this_cpu_is_ignored(tmp_path: Path) -> None:
    arch = subprocess.check_output(["node", "-p", "process.arch"], text=True).strip()
    meta = {"os": ["linux"], "cpu": [f"!{arch}", "!no-such-cpu"]}
    assert _missing_packages(tmp_path, **meta).returncode == 0


def test_npm_skips_every_libc_entry_outside_linux(tmp_path: Path) -> None:
    mac = tmp_path / "mac.cjs"
    mac.write_text("Object.defineProperty(process, 'platform', {value: 'darwin'});")
    preload = ("-r", str(mac))
    cpu = ["!no-such-cpu"]
    assert _missing_packages(tmp_path, *preload, cpu=cpu).returncode == 1
    result = _missing_packages(tmp_path, *preload, cpu=cpu, libc=["!musl"])
    assert result.returncode == 0, result.stderr
