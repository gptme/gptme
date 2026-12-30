#!/usr/bin/env sh
# gptme installer — https://gptme.ai/install.sh
#
# Usage:
#   curl -sSf https://gptme.ai/install.sh | sh
#   curl -sSf https://gptme.ai/install.sh | sh -s -- --dev
#   curl -sSf https://gptme.ai/install.sh | sh -s -- --extras browser,datascience
#
# Options:
#   --dev         Install latest git master instead of the PyPI release
#   --extras E    Comma-separated list of extras (default: browser)
#   --no-extras   Install without any extras
#   --yes         Non-interactive (skip confirmation prompts)
#   --help        Show this help

set -e

SCRIPT_URL="https://gptme.ai/install.sh"
UV_INSTALL_URL="https://astral.sh/uv/install.sh"

usage() {
  cat <<EOF
gptme installer

USAGE:
  curl -sSf $SCRIPT_URL | sh
  curl -sSf $SCRIPT_URL | sh -s -- [OPTIONS]

OPTIONS:
  --dev         Install latest git master instead of the PyPI release
  --extras E    Comma-separated extras to include (default: browser)
                Available: browser, datascience, server, all
  --no-extras   Install without any extras
  --yes, -y     Non-interactive (skip confirmation prompts)
  --help, -h    Show this help

EXAMPLES:
  # Default install (gptme with browser support)
  curl -sSf $SCRIPT_URL | sh

  # Install git master with no extras
  curl -sSf $SCRIPT_URL | sh -s -- --dev --no-extras

  # Install with datascience extras
  curl -sSf $SCRIPT_URL | sh -s -- --extras datascience
EOF
}

# --- helpers ---
say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m  ✓\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarn:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

has() { command -v "$1" >/dev/null 2>&1; }

# The file behind a path, symlinks followed. Not `readlink -f`: macOS before 12.3 lacks it.
resolve() (
  file=$1
  while [ -L "$file" ]; do
    link=$(readlink "$file")
    case "$link" in
      /*) file=$link ;;
      *)  file=$(dirname "$file")/$link ;;
    esac
  done
  printf '%s/%s\n' "$(CDPATH='' cd -P -- "$(dirname "$file")" && pwd)" "${file##*/}"
)

confirm() {
  [ "$YES" -eq 1 ] && return 0
  # When piped from curl, stdin is the script — read from the terminal directly.
  printf '%s [y/N] ' "$1"
  if ! read -r ans </dev/tty 2>/dev/null; then
    printf '\033[1;31merror:\033[0m No terminal available for confirmation.\n' >&2
    printf '  Re-run with --yes/-y to install non-interactively:\n' >&2
    printf '  curl -sSf %s | sh -s -- --yes\n' "$SCRIPT_URL" >&2
    exit 1
  fi
  case "$ans" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

# --- defaults ---
DEV=0
EXTRAS="browser"
NO_EXTRAS=0
YES=0
BOOTSTRAP_UV=0
# On a machine without Python, uv downloads the newest one, which can be too new for
# some dependencies to have wheels; building them needs a compiler.
UV_PYTHON_RANGE=">=3.11.5,<3.15"

# --- parse args ---
while [ $# -gt 0 ]; do
  case "$1" in
    --help|-h)   usage; exit 0 ;;
    --dev)       DEV=1; shift ;;
    --no-extras) NO_EXTRAS=1; shift ;;
    --yes|-y)    YES=1; shift ;;
    --extras)
      if [ -z "$2" ] || [ "${2#-}" != "$2" ]; then
        die "--extras requires a value (e.g. --extras browser,datascience)"
      fi
      EXTRAS="$2"; shift 2 ;;
    --extras=*)  EXTRAS="${1#--extras=}"; shift ;;
    *)
      printf 'Unknown option: %s\nRun with --help for usage.\n' "$1" >&2
      exit 1 ;;
  esac
done

# --- build package spec ---
if [ "$DEV" -eq 1 ]; then
  PKG_BASE="git+https://github.com/gptme/gptme.git"
else
  PKG_BASE="gptme"
fi

if [ "$NO_EXTRAS" -eq 1 ] || [ -z "$EXTRAS" ]; then
  PKG="$PKG_BASE"
else
  PKG="${PKG_BASE}[${EXTRAS}]"
fi

# --- detect installer ---
say "Detecting package manager..."

if has uv; then
  INSTALLER="uv"
  ok "Found uv"
elif has pipx && python3 -c 'import sys; sys.exit(not ((3, 11, 5) <= sys.version_info[:3] < (3, 15)))' 2>/dev/null; then
  # Same range as UV_PYTHON_RANGE. An older Python makes pipx install an old gptme
  # release without saying so; 3.15 has no tree-sitter wheel.
  INSTALLER="pipx"
  ok "Found pipx"
else
  # Not pip: recent Debian, Ubuntu and Homebrew refuse `pip install --user` (PEP 668),
  # and the system Python may be too old. uv brings its own Python.
  INSTALLER="uv"
  BOOTSTRAP_UV=1
  ok "No uv, and no pipx with Python 3.11.5+; uv will be installed first"
fi

# --- show plan ---
say "Installing: gptme"
if [ "$DEV" -eq 1 ]; then
  printf '  source:   git master\n'
else
  printf '  source:   PyPI (latest release)\n'
fi
if [ "$NO_EXTRAS" -eq 0 ] && [ -n "$EXTRAS" ]; then
  printf '  extras:   %s\n' "$EXTRAS"
fi
if [ "$BOOTSTRAP_UV" -eq 1 ]; then
  printf '  via:      uv (installed from %s)\n\n' "$UV_INSTALL_URL"
else
  printf '  via:      %s\n\n' "$INSTALLER"
fi

if ! confirm "Proceed with installation?"; then
  say "Installation cancelled."
  exit 0
fi

# --- install ---
# The PATH the user's shell has, to tell them if gptme is not on it.
USER_PATH="$PATH"

if [ "$BOOTSTRAP_UV" -eq 1 ]; then
  say "Installing uv..."
  curl -LsSf "$UV_INSTALL_URL" | sh
  # Every directory the uv installer may choose.
  PATH="${UV_INSTALL_DIR:+$UV_INSTALL_DIR:}${XDG_BIN_HOME:+$XDG_BIN_HOME:}${XDG_DATA_HOME:+$XDG_DATA_HOME/../bin:}$HOME/.local/bin:$PATH"
  export PATH
  has uv || die "Could not install uv. Install it (https://docs.astral.sh/uv/) and retry."
fi

say "Installing gptme..."

case "$INSTALLER" in
  uv)
    # Running this again upgrades, and replaces a gptme that something else installed.
    uv tool install --upgrade --force --python "$UV_PYTHON_RANGE" "$PKG"
    BIN_DIR=$(uv tool dir --bin)
    ;;
  pipx)
    # --force handles re-installs cleanly (plain install exits 1 if already installed).
    # --python is the interpreter checked above; pipx would otherwise use its own.
    pipx install --force --python python3 "$PKG"
    BIN_DIR="${PIPX_BIN_DIR:-$HOME/.local/bin}"
    ;;
esac

# --- post-install ---
say "Installation complete!"

VERSION=$("$BIN_DIR/gptme" --version 2>/dev/null | head -1)
[ -n "$VERSION" ] || die "gptme was installed to $BIN_DIR but does not start. Run $BIN_DIR/gptme to see why."
ok "gptme installed: $VERSION"

# The gptme the user's shell runs. It can be an older copy from somewhere else
# (conda, Homebrew, pip) that comes before $BIN_DIR on PATH.
USER_GPTME=$(PATH="$USER_PATH"; command -v gptme 2>/dev/null || true)
FOUND=missing
if [ -n "$USER_GPTME" ]; then
  FOUND=other
  # Compare resolved files: a symlink to $BIN_DIR/gptme elsewhere on PATH is fine.
  [ "$(resolve "$USER_GPTME")" != "$(resolve "$BIN_DIR/gptme")" ] || FOUND=this
fi
if [ "$FOUND" = other ]; then
  # Not `uv tool update-shell`: it does nothing when $BIN_DIR is on PATH, only later.
  # The profile line works whether or not $BIN_DIR is on PATH; uninstalling the
  # other copy only helps when it is.
  warn "Typing gptme runs another copy: $USER_GPTME, not $BIN_DIR/gptme."
  case ":$USER_PATH:" in
    *":$BIN_DIR:"*) warn "Uninstall that copy, or add this line to the end of your shell profile:" ;;
    *) warn "Add this line to the end of your shell profile:" ;;
  esac
  warn "  export PATH=\"$BIN_DIR:\$PATH\""
fi

# Playwright install hint if browser extra was requested
if [ "$NO_EXTRAS" -eq 0 ] && [ -n "$EXTRAS" ] && printf '%s' "$EXTRAS" | grep -q browser; then
  # uv and pipx link gptme from its own environment; playwright is only in there.
  PLAYWRIGHT="$(dirname "$(resolve "$BIN_DIR/gptme")")/playwright"
  printf '\n'
  say "Browser support requires Playwright browsers:"
  printf '  "%s" install chromium\n\n' "$PLAYWRIGHT"
fi

if [ "$FOUND" = this ]; then
  printf '\nRun \033[1mgptme\033[0m to get started.\n'
else
  if [ "$FOUND" = missing ] && [ "$BOOTSTRAP_UV" -eq 0 ]; then
    # Before the export: with $BIN_DIR on PATH, both commands find nothing to do.
    UPDATE_SHELL="uv tool update-shell"
    [ "$INSTALLER" = "uv" ] || UPDATE_SHELL="pipx ensurepath"
    printf '\nSo that new terminals find gptme, run this first:\n  %s\n' "$UPDATE_SHELL"
  fi
  printf '\nTo start gptme in this terminal, run:\n'
  printf '  %s\n  \033[1mgptme\033[0m\n\n' "export PATH=\"$BIN_DIR:\$PATH\""
  if [ "$FOUND" = missing ] && [ "$BOOTSTRAP_UV" -eq 1 ]; then
    # The uv installer adds uv's own directory to the profiles of the usual shells. With
    # UV_INSTALL_DIR that is not the one gptme is in.
    if [ "$(command -v uv)" = "$BIN_DIR/uv" ] && [ -z "${UV_NO_MODIFY_PATH:-}" ]; then
      printf 'In a new terminal, gptme is enough. If it is not found there, add the export line\n'
      printf 'to your shell profile.\n\n'
    else
      printf 'So that new terminals find gptme, add the export line to your shell profile.\n\n'
    fi
  fi
fi
printf 'Docs: https://gptme.org/docs/getting-started.html\n'
