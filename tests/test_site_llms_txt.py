"""Exercise the site build's llms.txt checks with actual make recipes."""

import shutil
import subprocess
from pathlib import Path

import pytest

MAKEFILE = Path(__file__).resolve().parents[1] / "Makefile"
GOOD_LINK = "- [Intro](https://gptme.org/docs/_sources/index.rst)\n"


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("make") is None, reason="make is required")
@pytest.mark.parametrize(
    ("content", "valid"),
    [
        pytest.param(GOOD_LINK, True, id="absolute-docs-link"),
        pytest.param(
            GOOD_LINK + "- [Tools](https://gptme.org/docs/tools.html)\n",
            True,
            id="multiple-absolute-links",
        ),
        pytest.param(GOOD_LINK + "- [Tools](tools.html)\n", False, id="mixed-relative"),
        pytest.param("- [Tools](tools.html)\n", False, id="all-relative"),
        pytest.param("", False, id="empty"),
        pytest.param("# gptme\nNo links here.\n", False, id="no-links"),
        pytest.param(None, False, id="missing"),
        pytest.param(
            GOOD_LINK + "- [Tools](https://example.org/tools.html)\n",
            False,
            id="wrong-domain",
        ),
        pytest.param(
            GOOD_LINK + "- [Tools](https://gptme.org/tools.html)\n",
            False,
            id="outside-docs",
        ),
        pytest.param(
            GOOD_LINK + "- [Tools](https://gptmeXorg/docs/tools.html)\n",
            False,
            id="literal-domain",
        ),
    ],
)
def test_site_check_llms_txt(tmp_path: Path, content: str | None, valid: bool) -> None:
    dist = tmp_path / "site" / "dist"
    dist.mkdir(parents=True)
    if content is not None:
        (dist / "llms.txt").write_text(content)
    result = subprocess.run(
        ["make", "--no-print-directory", "-f", str(MAKEFILE), "site-check-llms"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    assert (result.returncode == 0) == valid, result.stdout + result.stderr
