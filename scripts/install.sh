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
                An update with uv keeps the extras you have and adds these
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

# What an earlier `uv tool install` put into gptme: its extras on the first line, then
# the options for the packages added with --with, ADDRESS= for those from an address, and
# UV_ variables for the indexes. Or DROPPED= with the names, if they can't be kept.
# $1 is the receipt, the rest is the Python to read it with.
read_receipt() {
  receipt=$1
  shift
  "$@" -I - "$receipt" 2>/dev/null <<'PY'
import os
import sys
from urllib.parse import parse_qsl, urlsplit, urlunsplit

try:
    import tomllib
except ImportError:  # Python 3.10, where gptme itself brings tomlkit
    import tomlkit as tomllib


def spell(r):
    extras = "[%s]" % ",".join(r["extras"]) if r.get("extras") else ""
    for key in ("editable", "directory", "path"):
        if key in r:
            return r[key] + extras
    name = r["name"] + extras
    if "git" in r:
        url = urlsplit(r["git"])
        query = dict(parse_qsl(url.query))
        ref = query.get("rev") or query.get("tag") or query.get("branch")
        folder = query.get("subdirectory")
        name += " @ git+" + urlunsplit(url._replace(query="", fragment=""))
        name += "@" + ref if ref else ""
        return name + ("#subdirectory=" + folder if folder else "")
    if "url" in r:
        return name + " @ " + r["url"]
    return name + r.get("specifier", "")


# Without its index, a private package would be looked up by name on PyPI, where
# anybody can register that name. In variables, as every user of the machine can see the
# arguments of a program, and an address can have a password in it.
# What the user has set in these variables now comes first.
def sources(options):
    def both(name, kept, separator=" "):
        now = [v for v in os.environ.get(name, "").split(separator) if v]
        return name, separator.join(dict.fromkeys(now + kept))

    indexes = [i for i in options.get("index", []) if not i.get("explicit")]
    named = [(i["name"] + "=" if i.get("name") else "") + i["url"] for i in indexes]
    # Two names for the same setting: an old mirror in one would hide the new one in the other.
    if not (os.environ.get("UV_DEFAULT_INDEX") or os.environ.get("UV_INDEX_URL")):
        yield "UV_DEFAULT_INDEX", " ".join(n for n, i in zip(named, indexes) if i.get("default"))
        yield "UV_INDEX_URL", options.get("index-url", "")
    # Added to, not replaced: a kept package may be only in the earlier ones.
    yield both("UV_INDEX", [n for n, i in zip(named, indexes) if not i.get("default")])
    yield both("UV_EXTRA_INDEX_URL", options.get("extra-index-url", []))
    yield both("UV_FIND_LINKS", options.get("find-links", []), ",")
    for option in ("index-strategy", "keyring-provider"):
        name = "UV_" + option.upper().replace("-", "_")
        yield name, os.environ.get(name) or options.get(option, "")


with open(sys.argv[1], "rb") as f:
    tool = tomllib.load(f)["tool"]
requirements = tool["requirements"]
options = tool.get("options", {})
print(",".join(e for r in requirements if r["name"] == "gptme" for e in r.get("extras", [])))
added = [r for r in requirements if r["name"] != "gptme"]
# No option of uv takes an index for one package only, and an index in UV_INDEX is for all.
# The other packages go too: one of them may need that one, and would get it from PyPI.
if any("index" in r for r in requirements):
    print("DROPPED=" + " ".join(r["name"] for r in added))
    sys.exit()
lines = []
for r in added:
    if "url" in r or "git" in r:
        lines += ["ADDRESS=" + spell(r)]
    else:
        lines += ["--with-editable" if "editable" in r else "--with", spell(r)]
lines += [name + "=" + value for name, value in sources(options) if value]
if options.get("no-index"):
    lines += ["--no-index"]
print("\n".join(lines))
PY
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

# Is there a Python for uv to use? Asks before downloading one, which is only needed this
# early to read what was added to gptme.
find_python() {
  has uv || return 1
  uv python find "$UV_PYTHON_RANGE" >/dev/null 2>&1 && return 0
  confirm "Reading what you added to gptme needs Python, which uv would download now. Download it?" || return 1
  uv run --no-project --python "$UV_PYTHON_RANGE" python -c "" </dev/null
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

# --- choose source ---
if [ "$DEV" -eq 1 ]; then
  PKG_BASE="git+https://github.com/gptme/gptme.git"
else
  PKG_BASE="gptme"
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

# --- keep what was added to an installed gptme ---
# `uv tool install` replaces it, with its extras and added packages. pipx keeps them.
set --
KEPT_MORE=0
KEEPING=
ADDRESSES=
if [ "$INSTALLER" = "uv" ]; then
  # uv can be missing from PATH and still have installed gptme: look in its default folder.
  TOOL=$(uv tool dir 2>/dev/null) || TOOL="${UV_TOOL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools}"
  TOOL="$TOOL/gptme"
  if [ -f "$TOOL/uv-receipt.toml" ]; then
    # The installed gptme's own Python, as the machine may have no other. If that one is
    # gone, any that uv finds, or gets if the user agrees. If it runs, it is the receipt
    # that can't be read, and another Python would not help.
    if KEPT=$(read_receipt "$TOOL/uv-receipt.toml" "$TOOL/bin/python") ||
      { ! "$TOOL/bin/python" -c "" 2>/dev/null && find_python && KEPT=$(read_receipt "$TOOL/uv-receipt.toml" uv run --no-project --python "$UV_PYTHON_RANGE" python); }; then
      KEPT_EXTRAS=
      FIRST=1
      while IFS= read -r line; do
        if [ "$FIRST" -eq 1 ]; then
          KEPT_EXTRAS=$line
          FIRST=0
          continue
        fi
        case "$line" in
          DROPPED=*)
            warn "One of the packages you added is from an index of its own, which can't be kept."
            warn "These will be gone; add them again after this: ${line#DROPPED=}"
            continue ;;
        esac
        KEPT_MORE=1
        case "$line" in
          UV_*=*) export "${line?}" ;;
          ADDRESS=*)
            line=${line#ADDRESS=}
            KEEPING="$KEEPING ${line%% @ *}"
            ADDRESSES="$ADDRESSES$line
" ;;
          *)      set -- "$@" "$line" ;;
        esac
      done <<EOF
$KEPT
EOF
      OLD_IFS=$IFS
      IFS=,
      for extra in $KEPT_EXTRAS; do
        case ",$EXTRAS," in
          *",$extra,"*) ;;
          *) EXTRAS="${EXTRAS:+$EXTRAS,}$extra" ;;
        esac
      done
      IFS=$OLD_IFS
    else
      warn "Could not read what you added to gptme earlier. Extras and packages other than"
      warn "the ones below will be gone; add them again after this."
    fi
  fi
fi

# --- build package spec ---
if [ "$NO_EXTRAS" -eq 1 ] || [ -z "$EXTRAS" ]; then
  PKG="$PKG_BASE"
else
  PKG="${PKG_BASE}[${EXTRAS}]"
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
# Names only for ADDRESSES: an address can have a password in it.
PREVIOUS=
for arg in "$@"; do
  case "$PREVIOUS" in --with|--with-editable) KEEPING="$KEEPING $arg" ;; esac
  PREVIOUS=$arg
done
[ -z "$KEEPING" ] || printf '  keeping: %s\n' "$KEEPING"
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
    if [ -n "$ADDRESSES" ]; then
      # In a file only this user can read, for the same reason as the variables above.
      ADDRESS_FILE=$(mktemp)
      trap 'rm -f "$ADDRESS_FILE"' EXIT
      trap 'exit 1' HUP INT TERM
      printf '%s' "$ADDRESSES" > "$ADDRESS_FILE"
      set -- "$@" --with-requirements "$ADDRESS_FILE"
    fi
    # Running this again upgrades, and replaces a gptme that something else installed.
    uv tool install --upgrade --force --python "$UV_PYTHON_RANGE" "$@" "$PKG" || {
      # Such as a plugin whose folder has moved. uv leaves the installed gptme as it was.
      if [ "$KEPT_MORE" -eq 1 ]; then
        warn "If a package or index kept from the earlier install is the reason, start over without them."
        warn "This forgets all you added, so the first line saves the list of it:"
        warn "  cp \"$TOOL/uv-receipt.toml\" \"\$HOME/gptme-packages.toml\""
        warn "  uv tool uninstall gptme"
        warn "Then run this installer again."
      fi
      die "uv could not install gptme."
    }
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
if [ -z "$USER_GPTME" ]; then
  warn "$BIN_DIR is not on your PATH yet. For this terminal, run:"
  warn "  export PATH=\"$BIN_DIR:\$PATH\""
  if [ "$INSTALLER" = "uv" ]; then
    warn "For new terminals, run: uv tool update-shell"
  else
    warn "For new terminals, run: pipx ensurepath"
  fi
# Compare resolved files: a symlink to $BIN_DIR/gptme elsewhere on PATH is fine.
elif [ "$(resolve "$USER_GPTME")" != "$(resolve "$BIN_DIR/gptme")" ]; then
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

printf '\nRun \033[1mgptme\033[0m to get started.\n'
printf 'Docs: https://gptme.org/docs/getting-started.html\n'
