"""Which lines of an env file or an ``.npmrc`` may hold a secret."""

import io
import re

from ._reach_inputs import open_regular


def env_value_lines(lines: list[str]) -> list[str]:
    """Lines of an env file that carry a value, incl. those of a quoted multiline one."""
    kept: list[str] = []
    quote = ""  # the quote a value opened on an earlier line
    for line in lines:
        if quote:
            kept.append(line)
            rest = line
        elif "=" in line and not line.lstrip().startswith("#"):
            kept.append(line)
            value = line.partition("=")[2].lstrip()
            if value[:1] not in ("'", '"'):
                continue
            quote, rest = value[0], value[1:]
        else:
            continue
        if quote == '"':
            rest = re.sub(r"\\.", "", rest)
        if quote in rest:
            quote = ""
    return kept


READ_LIMIT = 65536


def read_start(path: str) -> str:
    """The start of a file as UTF-8, or a zero byte if it says it is UTF-16."""
    with open_regular(path) as file:
        if file.peek(2)[:2] in (b"\xff\xfe", b"\xfe\xff"):
            return "\0"
        with io.TextIOWrapper(
            file, encoding="utf-8", errors="replace", newline=""
        ) as stream:
            return stream.read(READ_LIMIT)


# What an ``.npmrc`` may hold without being a login: known settings with a value that
# cannot be one. Anything not listed counts as a possible login, comments included.
_NPM_SWITCHES = """
    allow-same-version always-auth audit auto-install-peers bin-links color
    commit-hooks dedupe-peer-dependents depth disallow-workspace-cycles
    enable-pre-post-scripts engine-strict fetch-retries fetch-retry-factor
    fetch-retry-maxtimeout fetch-retry-mintimeout fetch-timeout force
    foreground-scripts format-package-lock frozen-lockfile fund git-tag-version
    global hoist ignore-scripts ignore-workspace-root-check include-workspace-root
    install-links json legacy-peer-deps link-workspace-packages lockfile
    lockfile-version long manage-package-manager-versions maxsockets
    min-release-age network-concurrency offline omit-lockfile-registry-resolved optional
    package-lock package-lock-only package-manager-strict prefer-dedupe
    prefer-frozen-lockfile prefer-offline prefer-online prefer-workspace-packages
    production progress provenance recursive-install
    resolve-peers-from-workspace-root save save-bundle save-dev save-exact
    save-optional save-peer save-prod save-workspace-protocol shamefully-hoist
    shared-workspace-lockfile shrinkwrap side-effects-cache sign-git-commit
    sign-git-tag strict-peer-dependencies strict-peer-deps strict-ssl symlink
    timeout unicode update-notifier verify-store-integrity workspace-concurrency
    workspaces workspaces-update
""".split()
_NPM_WORDS = {
    "access": "public restricted",
    "allow-git": "all none root",
    "audit-level": "info low moderate high critical none",
    "auth-type": "legacy web",
    "include": "prod dev optional peer",
    "install-strategy": "hoisted nested shallow linked",
    "loglevel": "silent error warn notice http timing info verbose silly",
    "node-linker": "hoisted isolated pnp",
    "omit": "dev optional peer",
    "replace-registry-host": "never always npmjs",
    "resolution-mode": "highest time-based lowest-direct",
    "save-prefix": "^ ~",
    "save-workspace-protocol": "rolling",
}
_NPM_VARIABLE = r"\$\{\w+\??\}"
# Host, port and folders. A longer folder name could be a token,
# ``https://npm.example/<token>/account/``.
_NPM_ADDRESS = r"[A-Za-z0-9.-]+(?::\d{1,5})?(?:/[\w.~-]{0,11})*"


def _npm_setting(key: str, value: str) -> str:
    value = rf"(?:{value}|{_NPM_VARIABLE})?"
    return rf"(?:{key})[ \t]*=[ \t]*(?:{value}|\"{value}\"|'{value}')"


_NPM_SWITCH = rf"(?:{'|'.join(_NPM_SWITCHES)})"
_NPM_LOGIN = r"_auth|_authToken|_password|username|email|certfile|keyfile"
_NPM_HARMLESS_LINE = re.compile(
    "|".join(
        [
            _NPM_SWITCH,  # without a value: true
            rf"(?://{_NPM_ADDRESS}/:)?"
            + _npm_setting(_NPM_SWITCH, r"(?:true|false|null|\d{1,9})"),
            *(
                _npm_setting(key, f"(?:{'|'.join(map(re.escape, words.split()))})")
                for key, words in _NPM_WORDS.items()
            ),
            _npm_setting(
                r"(?:@[\w.~-]+:)?registry",
                rf"https?://(?:{_NPM_VARIABLE}(?::{_NPM_VARIABLE})?@)?{_NPM_ADDRESS}",
            ),
            # A login that is only named: ``_authToken=${NPM_TOKEN}``, or empty.
            rf"(?://{_NPM_ADDRESS}/:)?" + _npm_setting(_NPM_LOGIN, _NPM_VARIABLE),
        ]
    ),
    re.ASCII,
)


def npmrc_other_lines(lines: list[str]) -> list[str]:
    """Lines of an ``.npmrc`` that are not known to be harmless.

    Many projects check in an ``.npmrc`` with settings only, and a search of the
    project should not ask because of it.
    """
    return [
        line
        for line in lines
        if (setting := line.removesuffix("\r").strip(" \t"))
        and not _NPM_HARMLESS_LINE.fullmatch(setting)
    ]
