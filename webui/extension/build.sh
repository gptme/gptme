#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEBUI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
EXT_DIR="$SCRIPT_DIR"
OUT_DIR="$EXT_DIR/dist"
VITE_BIN="$WEBUI_DIR/node_modules/.bin/vite"
ESBUILD_BIN="$EXT_DIR/node_modules/.bin/esbuild"

# Handle optional --watch flag
WATCH=0
for arg in "$@"; do
  case "$arg" in
    --watch)
      WATCH=1
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

WATCH_PIDS=()

require_node_deps() {
  if [ ! -x "$VITE_BIN" ]; then
    echo "Missing webui dependencies. Run: cd $WEBUI_DIR && npm install" >&2
    exit 1
  fi
  if [ ! -x "$ESBUILD_BIN" ]; then
    echo "Missing extension dependencies. Run: cd $EXT_DIR && npm install" >&2
    exit 1
  fi
}

cleanup_watchers() {
  if [ "${#WATCH_PIDS[@]}" -gt 0 ]; then
    for pid in "${WATCH_PIDS[@]}"; do
      pkill -TERM -P "$pid" 2>/dev/null || true
    done
    kill "${WATCH_PIDS[@]}" 2>/dev/null || true
    wait "${WATCH_PIDS[@]}" 2>/dev/null || true
  fi
}

copy_static_assets() {
  mkdir -p "$OUT_DIR/options" "$OUT_DIR/icons"
  cp "$EXT_DIR/manifest.json" "$OUT_DIR/"
  cp "$EXT_DIR/options/options.html" "$OUT_DIR/options/"
  cp "$EXT_DIR"/icons/*.png "$OUT_DIR/icons/"
}

build_esbuild_once() {
  echo "→ Building extension worker + content script (esbuild)..."
  cd "$EXT_DIR"
  "$ESBUILD_BIN" background.ts --bundle --outfile="$OUT_DIR/background.js" --platform=browser --format=esm --tsconfig=tsconfig.json
  "$ESBUILD_BIN" content/content.ts --bundle --outfile="$OUT_DIR/content/content.js" --platform=browser --format=iife --tsconfig=tsconfig.json --external:chrome
  "$ESBUILD_BIN" options/options.ts --bundle --outfile="$OUT_DIR/options/options.js" --platform=browser --format=iife --tsconfig=tsconfig.json
}

start_esbuild_watchers() {
  echo "→ Watching extension worker + content script (esbuild)..."
  cd "$EXT_DIR"
  "$ESBUILD_BIN" background.ts --bundle --outfile="$OUT_DIR/background.js" --platform=browser --format=esm --tsconfig=tsconfig.json --watch=forever &
  WATCH_PIDS+=("$!")
  "$ESBUILD_BIN" content/content.ts --bundle --outfile="$OUT_DIR/content/content.js" --platform=browser --format=iife --tsconfig=tsconfig.json --external:chrome --watch=forever &
  WATCH_PIDS+=("$!")
  "$ESBUILD_BIN" options/options.ts --bundle --outfile="$OUT_DIR/options/options.js" --platform=browser --format=iife --tsconfig=tsconfig.json --watch=forever &
  WATCH_PIDS+=("$!")
}

require_node_deps
echo "→ Building webui panel (Vite)..."
cd "$WEBUI_DIR"
if [ "$WATCH" -eq 1 ]; then
  copy_static_assets
  start_esbuild_watchers
  trap cleanup_watchers EXIT
  trap 'cleanup_watchers; exit 130' INT TERM
  cd "$WEBUI_DIR"
  VITE_EXTENSION_BUILD=1 "$VITE_BIN" build --outDir "$OUT_DIR/panel" --emptyOutDir --watch
else
  VITE_EXTENSION_BUILD=1 "$VITE_BIN" build --outDir "$OUT_DIR/panel" --emptyOutDir
  build_esbuild_once
  copy_static_assets

  echo "✓ Extension built to $OUT_DIR"
  echo "  Load $OUT_DIR in chrome://extensions (Developer mode → Load unpacked)"
fi
