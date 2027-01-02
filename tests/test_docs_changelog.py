"""Check that stable release notes appear in the rendered Sphinx changelog."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("version", "published_body_sha256"),
    [
        ("v0.40.1", "e63ddcddbafad047b81d1eff366ff66d6946a5a0d4f92b9bdbaec3ca84adcf1c"),
        ("v0.40.2", "2efa56082dfad4873fdb4142d5cf74bf1d1d6afbb378138c3057b1988172ff72"),
        # GET /repos/gptme/gptme/releases/tags/v0.41.3 on 2027-01-02:
        # published_at=2026-12-31T11:14:52Z, draft=false, prerelease=false.
        # Its range starts at v0.41.2^ (aea75aabd), because the version/notes
        # commit at v0.41.2 is tag-only; the later master docs follow-up #7768
        # is therefore correctly listed among v0.41.3's miscellaneous changes.
        ("v0.41.3", "f6b70cddde5c4ea60a7e3dea43209e23bd967fbe8b404a70f6fe593913858f9b"),
    ],
)
def test_release_notes_match_published_bodies(
    version: str, published_body_sha256: str
) -> None:
    # Snapshots of the published GitHub release bodies (v0.40.x: 2026-12-28;
    # v0.41.3: 2027-01-02, with release provenance recorded above).
    # Hash the complete body, not selected phrases: omitted lines and older wording
    # must both fail, without a network dependency or duplicating the release text.
    docs = Path(__file__).resolve().parents[1] / "docs"
    page = (docs / "releases" / f"{version}.md").read_text(encoding="utf-8")
    body = page.split(f"# {version}\n", 1)[1].strip()
    assert hashlib.sha256(body.encode()).hexdigest() == published_body_sha256


@pytest.mark.slow
def test_stable_release_notes_in_published_changelog(tmp_path: Path) -> None:
    docs = Path(__file__).resolve().parents[1] / "docs"
    source = tmp_path / "source"
    source.mkdir()
    shutil.copyfile(docs / "changelog.rst", source / "changelog.rst")
    shutil.copytree(docs / "releases", source / "releases")
    # Build the actual changelog tree without unrelated autodoc and network inputs.
    (source / "conf.py").write_text(
        "extensions = ['myst_parser']\nroot_doc = 'changelog'\n", encoding="utf-8"
    )
    output = tmp_path / "html"
    build = subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx.cmd.build",
            "-b",
            "html",
            "-W",
            str(source),
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    changelog = (output / "changelog.html").read_text(encoding="utf-8")
    versions = (
        "v0.41.3",
        "v0.41.2",
        "v0.41.1",
        "v0.41.0",
        "v0.40.2",
        "v0.40.1",
        "v0.40.0",
        "v0.39.0",
        "v0.38.0",
        "v0.37.0",
        "v0.36.0",
        "v0.35.1",
    )
    release_links = [f'href="releases/{version}.html"' for version in versions]
    for version, link in zip(versions, release_links, strict=True):
        assert link in changelog, f"{version} is missing from the rendered changelog"
        page = (output / "releases" / f"{version}.html").read_text(encoding="utf-8")
        assert f"These are the release notes for gptme version {version}." in page
    positions = [changelog.index(link) for link in release_links]
    assert positions == sorted(positions)
