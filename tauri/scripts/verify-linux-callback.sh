#!/usr/bin/env bash
# Confirm the packaged .desktop file forwards a login callback URL to the
# launcher. Used by the Linux CI build and by release-appimage.sh before
# tauri-action uploads.
set -euo pipefail

deb_dir=""
for candidate in \
    tauri/src-tauri/target/release/bundle/deb \
    src-tauri/target/release/bundle/deb; do
    if [[ -d "$candidate" ]]; then
        deb_dir="$candidate"
        break
    fi
done
[[ -n "$deb_dir" ]] || { echo "no Linux deb bundle directory" >&2; exit 1; }

deb_file=$(find "$deb_dir" -name '*.deb' -print -quit)
[[ -n "$deb_file" ]] || { echo "no .deb produced" >&2; exit 1; }

test_dir=$(mktemp -d)
trap 'rm -rf "$test_dir"' EXIT
dpkg-deb --extract "$deb_file" "$test_dir/package"
mkdir "$test_dir/bin"
# Record what the actual desktop launcher passes, without starting a sidecar.
cat > "$test_dir/bin/gptme-tauri" <<'SH'
#!/bin/sh
printf '%s\n' "$@" > "$GPTME_DESKTOP_TEST_OUTPUT"
SH
chmod +x "$test_dir/bin/gptme-tauri"
export GPTME_DESKTOP_TEST_OUTPUT="$test_dir/argv"
callback='gptme://callback?code=desktop-launch-check&state=a%2Fb'
PATH="$test_dir/bin:$PATH" gio launch "$test_dir/package/usr/share/applications/gptme.desktop" "$callback"
for _attempt in {1..50}; do
    [[ -s "$GPTME_DESKTOP_TEST_OUTPUT" ]] && break
    sleep 0.1
done
[[ "$(cat "$GPTME_DESKTOP_TEST_OUTPUT")" == "$callback" ]]
