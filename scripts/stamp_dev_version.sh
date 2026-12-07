#!/bin/bash
# Stamp pyproject.toml with the development version of the checked-out commit.
#
# Releases publish by tag only (scripts/publish_release.sh): master requires the
# merge queue, so the version-bump commit is never merged back, and
# pyproject.toml on master keeps the last version that was merged there. Images
# and binaries built from master then report that stale version in
# `gptme --version`, the server API and the A2A agent card.
#
# Non-release builds run this before building. It sets the version (in
# pyproject.toml and the root entry of uv.lock) that a dev release cut from this
# commit would get, plus the commit:
#
#   <last stable X.Y.(Z+1)>.dev<commit date, UTC YYYYMMDD>+g<short sha>
#
# The "g" (as in `git describe`) keeps an all-digit sha from being normalized
# as a number, which would drop its leading zeros.
#
# A checkout of a release tag (HEAD tagged v<pyproject version>) is left as is.
# The release tags must be present: in a shallow CI checkout, fetch them first
# (`git fetch --force --tags --depth=1 origin`).
#
# Usage:
#   ./scripts/stamp_dev_version.sh             # update pyproject.toml, print the version
#   ./scripts/stamp_dev_version.sh --dry-run   # only print the version

set -euo pipefail

DRY_RUN=false
case "${1:-}" in
    "") ;;
    --dry-run) DRY_RUN=true ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
esac

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

CURRENT=$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml | head -1)
if git tag --points-at HEAD | grep -qxF "v${CURRENT}"; then
    echo "$CURRENT"
    exit 0
fi

# Same stable-tag selection as bump_version.sh.
LAST_STABLE=$(git tag --sort=-version:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -1 || true)
if [ -z "$LAST_STABLE" ]; then
    echo "Error: no stable release tag (vX.Y.Z) found; fetch the tags first." >&2
    exit 1
fi
IFS='.' read -r MAJOR MINOR PATCH <<< "${LAST_STABLE#v}"

DATE=$(TZ=UTC git log -1 --format=%cd --date=format-local:%Y%m%d HEAD)
SHA=$(git rev-parse --short=8 HEAD)
VERSION="${MAJOR}.${MINOR}.$((PATCH + 1)).dev${DATE}+g${SHA}"

if [ "$DRY_RUN" = "false" ]; then
    # Portable in-place sed (BSD and GNU), as in bump_version.sh.
    sed -i.bak "s/^version = \".*\"/version = \"${VERSION}\"/" pyproject.toml
    rm pyproject.toml.bak
    # Keep the lock's root package entry in step (what `uv lock` would write),
    # so a later `uv run` without --frozen does not see a stale lock and
    # re-resolve dependencies over the network.
    if [ -f uv.lock ]; then
        awk -v v="$VERSION" '
            prev == "name = \"gptme\"" && /^version = / { $0 = "version = \"" v "\"" }
            { print; prev = $0 }
        ' uv.lock > uv.lock.tmp
        mv uv.lock.tmp uv.lock
    fi
fi
echo "$VERSION"
