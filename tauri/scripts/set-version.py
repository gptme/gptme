"""Stamp a release tag's version into the Tauri config files.

Usage, from the repository root: python3 tauri/scripts/set-version.py v1.2.3
"""

import json
import re
import sys
from pathlib import Path

pep440_version = sys.argv[1].removeprefix("v")


def pep440_to_semver(version: str) -> str:
    patterns = [
        (r"^(\d+\.\d+\.\d+)\.dev(\d+)$", "dev"),
        (r"^(\d+\.\d+\.\d+)\.(a|b|rc)(\d+)$", None),
        (r"^(\d+\.\d+\.\d+)(a|b|rc)(\d+)$", None),
    ]
    for pattern, fixed_label in patterns:
        match = re.match(pattern, version)
        if not match:
            continue
        base = match.group(1)
        label = fixed_label or match.group(2)
        number = match.group(2 if fixed_label else 3)
        return f"{base}-{label}.{number}"
    return version


semver_version = pep440_to_semver(pep440_version)

version_pattern = re.compile(
    r'(^\s*"version"\s*:\s*")[^"]+(",?$)',
    flags=re.MULTILINE,
)
json_paths = [Path("tauri/src-tauri/tauri.conf.json"), Path("tauri/package.json")]
for path in json_paths:
    original = path.read_text(encoding="utf-8")
    data = json.loads(original)
    if "version" not in data:
        raise RuntimeError(f"Missing version field in {path}")
    if not version_pattern.search(original):
        raise RuntimeError(f"Failed to locate version field in {path}")
    updated = version_pattern.sub(rf"\g<1>{semver_version}\2", original, count=1)
    path.write_text(updated, encoding="utf-8")

cargo = Path("tauri/src-tauri/Cargo.toml")
cargo_text = cargo.read_text(encoding="utf-8")
cargo_pattern = re.compile(r'^version = ".*"$', flags=re.MULTILINE)
if not cargo_pattern.search(cargo_text):
    raise RuntimeError("Failed to locate Cargo.toml version")
cargo_updated = cargo_pattern.sub(f'version = "{semver_version}"', cargo_text, count=1)
cargo.write_text(cargo_updated, encoding="utf-8")

print(f"Release tag version: {pep440_version}")
print(f"Tauri semver version: {semver_version}")
