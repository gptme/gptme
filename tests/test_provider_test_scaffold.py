"""The scaffold that the docs tell provider plugin authors to copy must pass as is."""

import shutil
import subprocess
import sys
from pathlib import Path

SCAFFOLD = Path(__file__).parent / "fixtures" / "provider_test_scaffold.py"


def test_copied_scaffold_passes(tmp_path: Path) -> None:
    """Run it like an author does: copied elsewhere, without gptme's conftest."""
    copy = tmp_path / "test_my_provider.py"
    shutil.copy(SCAFFOLD, copy)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(copy)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
