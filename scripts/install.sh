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
#
# Run again, it updates gptme. With --dev, --extras or --no-extras it installs anew.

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

Run it again without --dev, --extras or --no-extras to update gptme. The extras and
packages you added stay. If they can't, it says so before it asks to proceed.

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
  # The folder is gone when a link was left behind, as by a pipx environment deleted by hand.
  printf '%s/%s\n' "$(CDPATH='' cd -P -- "$(dirname "$file")" 2>/dev/null && pwd)" "${file##*/}"
)

# The newest gptme that a version limit such as "<0.40" allows, or without one if it is
# empty. Prints nothing if uv can't tell. For the Pythons that the update may choose, not
# the one gptme has now: that can be too old for the newest gptme. Not from the current
# directory: a project there can have uv settings of its own.
newest() (
  cd / && printf 'gptme%s\n' "$1" | uv pip compile --quiet --no-deps --no-header --no-annotate \
    --python "$UV_PYTHON_RANGE" - 2>/dev/null
)

# Same range as UV_PYTHON_RANGE. An older Python makes pipx install an old gptme release
# without saying so; 3.15 has no tree-sitter wheel.
python_ok() {
  "$1" -c 'import sys; sys.exit(not ((3, 11, 5) <= sys.version_info[:3] < (3, 15)))' 2>/dev/null
}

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
# 1 when the user says what to install. An installed gptme is then replaced, not updated.
CHOSEN=0
BOOTSTRAP_UV=0
# On a machine without Python, uv downloads the newest one, which can be too new for
# some dependencies to have wheels; building them needs a compiler.
UV_PYTHON_RANGE=">=3.11.5,<3.15"

# --- parse args ---
while [ $# -gt 0 ]; do
  case "$1" in
    --help|-h)   usage; exit 0 ;;
    --dev)       DEV=1; CHOSEN=1; shift ;;
    --no-extras) NO_EXTRAS=1; CHOSEN=1; shift ;;
    --yes|-y)    YES=1; shift ;;
    --extras)
      if [ -z "$2" ] || [ "${2#-}" != "$2" ]; then
        die "--extras requires a value (e.g. --extras browser,datascience)"
      fi
      EXTRAS="$2"; CHOSEN=1; shift 2 ;;
    --extras=*)  EXTRAS="${1#--extras=}"; CHOSEN=1; shift ;;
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
# The PATH the user's shell has, to tell them if gptme is not on it.
USER_PATH="$PATH"
# Every directory the uv installer may choose. An earlier run may have put uv there, and
# the user's shell doesn't have to know yet.
PATH="$PATH${UV_INSTALL_DIR:+:$UV_INSTALL_DIR}${XDG_BIN_HOME:+:$XDG_BIN_HOME}${XDG_DATA_HOME:+:$XDG_DATA_HOME/../bin}:$HOME/.local/bin"
export PATH

say "Detecting package manager..."

# The environment of a gptme that pipx installed. Found by its link, so also when its Python is gone.
PIPX_ENV=
PIPX_LINK="${PIPX_BIN_DIR:-$HOME/.local/bin}/gptme"
if [ -L "$PIPX_LINK" ]; then
  PIPX_ENV=$(dirname "$(dirname "$(resolve "$PIPX_LINK")")")
  # Under another name, gptme was injected into some other tool: pipx can't update it there.
  [ "${PIPX_ENV##*/}" = gptme ] && [ -f "$PIPX_ENV/pipx_metadata.json" ] || PIPX_ENV=
fi

if [ -n "$PIPX_ENV" ] && has pipx &&
  { python_ok "$PIPX_ENV/bin/python" || python_ok python3; }; then
  # Also when there is uv: it would install a second gptme, without what the user added.
  INSTALLER="pipx"
  ok "Found pipx, which installed your gptme"
elif has uv; then
  INSTALLER="uv"
  ok "Found uv"
elif has pipx && python_ok python3; then
  INSTALLER="pipx"
  ok "Found pipx"
else
  # Not pip: recent Debian, Ubuntu and Homebrew refuse `pip install --user` (PEP 668),
  # and the system Python may be too old. uv brings its own Python.
  INSTALLER="uv"
  BOOTSTRAP_UV=1
  ok "No uv, and no pipx with Python 3.11.5+; uv will be installed first"
fi

# --- look for an installed gptme ---
UPDATE=0
INSTALLED=
if [ "$INSTALLER" = "uv" ] && [ "$BOOTSTRAP_UV" -eq 0 ]; then
  # Before 0.4.17 uv can't update within a range of Pythons, and installing anew would
  # remove what the user added.
  if [ "$CHOSEN" -eq 0 ] && [ -d "$(uv tool dir 2>/dev/null)/gptme" ] &&
    ! uv tool upgrade --python "$UV_PYTHON_RANGE" --help >/dev/null 2>&1; then
    die "Your uv is too old to update gptme. Update uv first, with \`uv self update\` or the way you installed it, and run this again."
  fi
  # Such as: gptme v0.39.0 [required: ==0.39.0]
  INSTALLED=$(uv tool list --show-version-specifiers 2>/dev/null | grep '^gptme v' || true)
  if [ -n "$INSTALLED" ]; then
    [ "$CHOSEN" -eq 1 ] || UPDATE=1
  elif [ -d "$(uv tool dir 2>/dev/null)/gptme" ]; then
    # Mostly because its Python is gone. uv says why.
    uv tool list --show-version-specifiers >/dev/null || true
    warn "uv can't update your installed gptme (its reason is above, if it gave one). This installs"
    warn "gptme anew. Other extras and packages you added will be gone; add them again after it."
  fi
elif [ "$INSTALLER" = "pipx" ] && [ -n "$PIPX_ENV" ] && [ "$CHOSEN" -eq 0 ]; then
  UPDATE=1
fi

# --- show plan ---
if [ "$UPDATE" -eq 1 ]; then
  say "Updating: gptme"
  # pipx says it itself.
  [ -z "$INSTALLED" ] || printf '  from:     %s\n' "${INSTALLED#gptme }"
  printf '  keeping:  the extras and packages you added\n'
else
  say "Installing: gptme"
  if [ "$DEV" -eq 1 ]; then
    printf '  source:   git master\n'
  else
    printf '  source:   PyPI (latest release)\n'
  fi
  if [ "$NO_EXTRAS" -eq 0 ] && [ -n "$EXTRAS" ]; then
    printf '  extras:   %s\n' "$EXTRAS"
  fi
fi
if [ "$BOOTSTRAP_UV" -eq 1 ]; then
  printf '  via:      uv (installed from %s)\n\n' "$UV_INSTALL_URL"
else
  printf '  via:      %s\n\n' "$INSTALLER"
fi

if [ "$UPDATE" -eq 1 ]; then
  case "$INSTALLED" in
    # Not pipx: its update goes past a limit.
    *"[required: "*"<"*|*"[required: "*"=="*|*"[required: "*"~="*|*"[required: "*"!="*)
      LIMIT=${INSTALLED#*"[required: "}
      NEWEST=$(newest "" || true)
      # Limits such as "<2" allow the newest one: nothing to say then.
      if [ -z "$NEWEST" ] || [ "$(newest "${LIMIT%%]*}" || true)" != "$NEWEST" ]; then
        warn "gptme was installed with a version limit (after \"required\" above) and stays within it."
        warn "To get the newest one, name every extra you want:"
        warn "  curl -sSf $SCRIPT_URL | sh -s -- --extras browser"
        warn "Other extras and packages you added will be gone; add them again after it."
      fi ;;
  esac
elif [ -n "$INSTALLED" ]; then
  warn "This replaces your installed gptme. Other extras and packages you added will be gone."
elif [ -n "$PIPX_ENV" ] && [ "$INSTALLER" = "uv" ]; then
  if has pipx; then
    warn "pipx installed your gptme, but neither its Python nor python3 is version 3.11.5 to 3.14."
  else
    warn "pipx installed your gptme, but the pipx command was not found."
  fi
  warn "The gptme from uv takes its place."
  warn "Other extras and packages you added will be gone; add them again after it."
fi

if ! confirm "Proceed with installation?"; then
  say "Installation cancelled."
  exit 0
fi

# --- install ---
if [ "$BOOTSTRAP_UV" -eq 1 ]; then
  say "Installing uv..."
  curl -LsSf "$UV_INSTALL_URL" | sh
  has uv || die "Could not install uv. Install it (https://docs.astral.sh/uv/) and retry."
fi

say "Installing gptme..."

case "$INSTALLER" in
  uv)
    if [ "$UPDATE" -eq 1 ]; then
      # Unlike `uv tool install`, this keeps extras, added packages and where they are from.
      uv tool upgrade --python "$UV_PYTHON_RANGE" gptme
    else
      # --force replaces a gptme that something else installed.
      uv tool install --upgrade --force --python "$UV_PYTHON_RANGE" "$PKG"
    fi
    BIN_DIR=$(uv tool dir --bin)
    ;;
  pipx)
    if [ -n "$PIPX_ENV" ] && ! python_ok "$PIPX_ENV/bin/python"; then
      # Gone since a system upgrade, or too old for a new gptme. The commands below keep
      # that Python, `install --force --python` too; this one moves gptme and what was
      # added to it. It removes the old environment first. So if it fails after that, an
      # install with options can still start anew.
      if ! pipx reinstall --python python3 gptme; then
        [ ! -d "$PIPX_ENV" ] ||
          die "pipx could not move gptme to a newer Python (its reason is above)."
        [ "$UPDATE" -eq 0 ] ||
          die "pipx removed gptme, but could not install it again (its reason is above). Your chats and settings are still there. Run this installer again to install gptme; extras and packages you added have to be added again."
      fi
    fi
    if [ "$UPDATE" -eq 1 ]; then
      pipx upgrade gptme
    else
      # --force handles re-installs cleanly (plain install exits 1 if already installed).
      # --python is the interpreter checked above; pipx would otherwise use its own. An
      # environment that is there keeps its Python, which was checked too.
      pipx install --force --python python3 "$PKG"
    fi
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

# Playwright comes with the browser extra. uv and pipx link gptme from its own environment;
# playwright is only in there.
PLAYWRIGHT="$(dirname "$(resolve "$BIN_DIR/gptme")")/playwright"
if [ -x "$PLAYWRIGHT" ]; then
  printf '\n'
  say "Browser support requires Playwright browsers:"
  printf '  "%s" install chromium\n\n' "$PLAYWRIGHT"
fi

if [ "$FOUND" = this ]; then
  printf '\nRun \033[1mgptme\033[0m to get started.\n'
else
  # uv may be new, or from an earlier run, and not on the user's PATH: then they can't type it.
  CAN_TYPE=$(PATH="$USER_PATH"; command -v "$INSTALLER" 2>/dev/null || true)
  if [ "$FOUND" = missing ] && [ -n "$CAN_TYPE" ]; then
    # Before the export: with $BIN_DIR on PATH, both commands find nothing to do.
    UPDATE_SHELL="uv tool update-shell"
    [ "$INSTALLER" = "uv" ] || UPDATE_SHELL="pipx ensurepath"
    printf '\nSo that new terminals find gptme, run this first:\n  %s\n' "$UPDATE_SHELL"
  fi
  printf '\nTo start gptme in this terminal, run:\n'
  printf '  %s\n  \033[1mgptme\033[0m\n\n' "export PATH=\"$BIN_DIR:\$PATH\""
  if [ "$FOUND" = missing ] && [ -z "$CAN_TYPE" ]; then
    # The uv installer usually did this, but not with UV_INSTALL_DIR or UV_NO_MODIFY_PATH.
    printf 'If a new terminal does not find gptme, add the export line to your shell profile.\n\n'
  fi
fi
printf 'Docs: https://gptme.org/docs/getting-started.html\n'
