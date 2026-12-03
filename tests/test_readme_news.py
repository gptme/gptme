"""Keep README News current when stable release notes are added to the docs."""

import re
from pathlib import Path


def test_readme_news_covers_latest_documented_release() -> None:
    root = Path(__file__).resolve().parents[1]
    versions = [
        tuple(map(int, match.groups()))
        for path in (root / "docs" / "releases").glob("v*.md")
        if (match := re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)\.md", path.name))
    ]
    assert versions, "No stable release notes found"
    latest = max(versions)
    readme = (root / "README.md").read_text(encoding="utf-8")
    news = readme.split("## 📢 News\n", 1)[1].split("\n## ", 1)[0]
    first_entry = next(line for line in news.splitlines() if line.startswith("- "))
    releases = re.findall(
        r"https://github\.com/gptme/gptme/releases/tag/v(\d+)\.(\d+)\.(\d+)(?=\))",
        first_entry,
    )
    assert releases, "The first News entry must link to the latest stable release"
    newest_news = max(tuple(map(int, version)) for version in releases)
    assert newest_news >= latest, (
        f"README News is behind v{'.'.join(map(str, latest))}; "
        "add a dated release summary at the top of News in the release docs PR"
    )
