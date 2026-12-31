#!/usr/bin/env bash
# tauri-action tauriScript for the signed macOS release: notarize and staple
# the .dmg BEFORE the action uploads it. Tauri notarizes the .app it bundles,
# but leaves the .dmg around it unnotarized, so Gatekeeper reports
# "Unnotarized Developer ID" for the disk image itself (#7698).
#
# The action appends `build [args...]` and runs this from the project path
# (tauri/). The workflow runs its own copy of this script, so re-dispatching an
# older tag still notarizes; the build itself uses the tag's tree in the cwd.
set -euo pipefail

if [[ "${1:-}" != build ]]; then
    echo "Expected tauri-action build command" >&2
    exit 1
fi
if [[ ! -d src-tauri ]]; then
    echo "Run from the Tauri project path (no src-tauri in $PWD)" >&2
    exit 1
fi
for var in APPLE_ID APPLE_PASSWORD APPLE_TEAM_ID; do
    if [[ -z "${!var:-}" ]]; then
        echo "macOS release requires $var to notarize the .dmg" >&2
        exit 1
    fi
done

# Start from a clean dmg directory so a stale image from an earlier build in
# the same target dir can never be the one notarized and uploaded.
rm -rf src-tauri/target/*/release/bundle/dmg src-tauri/target/release/bundle/dmg

npm run tauri -- "$@"

shopt -s nullglob
dmgs=(src-tauri/target/*/release/bundle/dmg/*.dmg src-tauri/target/release/bundle/dmg/*.dmg)
if [[ "${#dmgs[@]}" -ne 1 ]]; then
    echo "Expected exactly one .dmg to notarize, found ${#dmgs[@]}: ${dmgs[*]}" >&2
    exit 1
fi
dmg="${dmgs[0]}"
echo "Notarizing $dmg"

result="$(mktemp)"
trap 'rm -f "$result"' EXIT
# --wait can exit 0 for a rejected submission; read the status instead.
xcrun notarytool submit "$dmg" \
    --apple-id "$APPLE_ID" \
    --password "$APPLE_PASSWORD" \
    --team-id "$APPLE_TEAM_ID" \
    --wait --timeout 20m \
    --output-format json > "$result" || true
# Tab-separated: a status can hold a space ("In Progress" after --timeout).
IFS=$'\t' read -r submission_id status < <(python3 -c '
import json, sys
try:
    data = json.load(open(sys.argv[1]))
except ValueError:
    data = {}
print(data.get("id") or "none", data.get("status") or "none", sep="\t")
' "$result")
if [[ "$status" != Accepted ]]; then
    echo "::error::Notarization of $dmg ended with status $status" >&2
    cat "$result" >&2 || true
    if [[ "$submission_id" != none ]]; then
        xcrun notarytool log "$submission_id" \
            --apple-id "$APPLE_ID" \
            --password "$APPLE_PASSWORD" \
            --team-id "$APPLE_TEAM_ID" >&2 || true
    fi
    exit 1
fi

xcrun stapler staple "$dmg"
xcrun stapler validate "$dmg"
# The check that found #7698: Gatekeeper must accept the disk image itself.
spctl --assess --type open --context context:primary-signature --verbose=2 "$dmg"
