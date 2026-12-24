"""Parse each launch argument into a slot, then mask by the slot's kind.

The user is approving a launch, so visibility wins ties. An argument is split
into the text shown as written (its label) and its value, and the *name* in
front of the value decides what may be hidden (:class:`Kind`). The value's
shape only ever narrows that: something that may be code stays visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum, auto
from pathlib import Path
from urllib.parse import unquote

from ..config.trust import sanitize_for_prompt
from .dsn import (
    _AUTH_SCHEME_RE,
    _CODE_CHARS_RE,
    _mask_connection_secrets,
    _may_be_code,
)
from .launch_code import is_code_env, is_path_env
from .pem import is_key_material as _is_key_material
from .pem import is_pem_blocks as _is_pem_blocks

# the bounded scheme keeps matching linear on long server-supplied messages
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,30}://[^\s'\"<>`]+")

# ... unless their name says they are a credential
_MIN_NAMED_SECRET_LEN = 4
# not "AUTHOR" or "PASSTHROUGH"; "authorization" still counts
_CREDENTIAL_NAME_RE = re.compile(
    r"pass(?!through)|pwd|secret|token|key|auth(?!or(?!i[sz]))|cookie|credential",
    re.IGNORECASE,
)
_LITERALS = {"true", "false", "null", "none"}
# A flag takes a credential value if a word of its name is a credential word,
# unless its last word says the value is something else (a file, a command, an
# id). Whole words only: "--monkey", "--noauth" and "--authors" stay visible.
# Words break at "-", "_", "." and camelCase humps, also after an acronym
# ("APIToken").
_FLAG_RE = re.compile(r"--?([A-Za-z0-9_.-]+)")
# two capitals before an acronym break, so "OAuth" stays one word
_FLAG_WORD_BREAK_RE = re.compile(
    r"[-_.]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z]{2})(?=[A-Z][a-z])"
)
_CREDENTIAL_WORDS = frozenset(
    "token tokens key apikey secret secrets password passwd pass passphrase pwd "
    "credential credentials bearer pat cookie authorization authtoken accesstoken "
    "clientsecret apitoken apisecret secretkey privatekey accesskey dbpassword "
    # fused names that are also spelled as flags ("--openaikey")
    "pgpassword mysqlpassword openaikey redispass rootpass".split()
)
# Slots that also hold a parsed private key ("--tls-pem", "TLS_PEM"). "pem",
# "cert" and "keys" name the key content anywhere in the name ("--pem-bundle");
# "ssl" and "tls" only as the last word, because "--tls-wrapper" and
# "--ssl-launcher" take ordinary values, or code.
_KEY_WORDS = frozenset("keys pem cert certs".split())
_KEY_PROTOCOL_WORDS = frozenset("ssl tls".split())
# A key word fused to a prefix, with no boundary to split it off ("SSHKEY").
# Not a substring search: "MONKEYPATCH", "KEYMAP" and "TURNKEY" name something
# else, and a positional value there can be code that a shell runs.
_FUSED_KEY_NAMES = frozenset(
    "sshkey sshkeys deploykey deploykeys gpgkey gpgkeys jwtkey jwtkeys "
    "signkey signkeys signingkey signingkeys".split()
)
# words that hold "key", "pass" or "auth" without naming a secret
_NOT_KEY_WORDS = frozenset(
    "monkey monkeypatch hotkey turnkey keymap keyboard compass bypass author".split()
)
_NON_VALUE_SUFFIXES = frozenset(
    # "header": the value is a whole header, which is matched as a labelled pair
    "command cmd file path dir url uri env var name id type mode header helper "
    "stdin script process exec program hook plugin entrypoint".split()
)
# env-only: last word names a credentials *file* (GOOGLE_APPLICATION_CREDENTIALS).
# Not a flag suffix: "--credentials=x" still takes a secret.
# env-only: names a credentials *file*, not the credential. Exact names only:
# generalising to every "*_CREDENTIALS" key exposed inline credentials.
_CREDENTIAL_PATH_NAMES = frozenset({"google_application_credentials"})
# suffixes whose value can be the secret itself, so an env key ending in one
# stays hidden (a webhook URL, a whole "Bearer x" header)
_SECRET_BEARING_SUFFIXES = frozenset("url uri header".split())
# non-value suffixes saying the value is run, not merely named
_CODE_NAME_SUFFIXES = frozenset(
    # a credential helper is run through a shell
    "command cmd script process exec program hook plugin helper entrypoint".split()
)
# a flag starting with one of these is a switch ("--no-token", "--with-token")
# and takes no value
_SWITCH_PREFIXES = frozenset(
    "no skip disable require use enable without allow with ask".split()
)
# the switches that negate: "--use-hook" or "--with-hook" can still take code
_NEGATING_PREFIXES = frozenset("no skip disable without".split())
# An environment-style name ("PGPASSWORD", "DBPASS", "MYSQLPASSWORD") fuses its
# credential word to a prefix, so it has no whole credential word. Such a name in
# a positional "NAME=value" is a credential if its last word ends in one of
# these. Not "key": "MONKEY" and "HOTKEY" stay visible. Short "pass"/"pwd"
# endings need a known credential name: "BYPASS", "COMPASS" and "OLDPWD" are
# ordinary settings, even when prefixed ("PROXY_BYPASS").
_ENV_NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]*")
_FUSED_CREDENTIAL_SUFFIXES = (
    "password",
    "passwd",
    "token",
    "secret",
    "apikey",
    "accesskey",
)
_FUSED_SHORT_CREDENTIAL_NAMES = frozenset(
    "dbpass dbpwd pgpass pgpwd mysqlpass mysqlpwd".split()
)
# the argument after one of these is code ("-lc" and "-Ic" end in "-c")
_CODE_FLAG_RE = re.compile(r"-[A-Za-z]{0,3}c|-e|-r|--eval|eval")
# ... except that "-e" sets an environment variable for these
_CONTAINER_RUNNERS = {"docker", "podman", "nerdctl"}
# commands whose attached "-eCODE" is run, versioned names included
_ATTACHED_CODE_RUNNER_RE = re.compile(
    r"(?:ruby|perl|node|nodejs|lua|luajit)[0-9.]*(?:\.exe)?"
)
# code flags that mean something else to other commands ("-p" is often a port)
_COMMAND_CODE_FLAGS = {"node": {"-p", "--print"}, "perl": {"-E"}}
# a value that starts as a URL
_URL_START_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")
# A webhook is called over the network. Any other scheme-like value under a hook
# can be a relative path that a shell runs ("evil://payload" runs ./evil:/payload).
_WEBHOOK_URL_RE = re.compile(r"https?://", re.IGNORECASE)
# the connection string rule applies to env keys with one of these words, or a
# credential name
_CONNECTION_KEY_WORDS = frozenset(
    "dsn conn connection connstr connectionstring database db".split()
)
# The second form is a password with an unencoded "#" or "?". It stops at the
# first "@", and digits before a separator are a port: masking more than that
# could hide the host from the user approving it.
# bounded like _URL_RE: an open-ended scheme is quadratic over a long run of letters
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,30}://")
# WHATWG URL parsing ends the authority at a backslash only for the special
# schemes, so "https://host\@evil" has no userinfo. Any other scheme keeps the
# backslash in a password ("postgres://user:Zq9\x@db/app"): it stays masked.
_URL_SPECIAL_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp", "file"})


def _userinfo_re(slashes: str) -> re.Pattern[str]:
    sep = slashes + "?#"
    return re.compile(
        rf"[^{sep}]+(?=@)"
        # no name before the colon: there is no host for a port to protect
        rf"|:[^{slashes}\s@]*(?=@)"
        rf"|[^{sep}@:\s\[\]]+:(?![0-9]*(?:[{sep},;]|$))[^{slashes}\s@]*(?=@)"
    )


_URL_USERINFO_RE = _userinfo_re("/")
_URL_SPECIAL_USERINFO_RE = _userinfo_re("/\\\\")
# signature and OAuth code parameters: whole names only ("zipcode" stays visible)
_URL_SECRET_PARAMS = frozenset({"sig", "code"})


def _mask(value: str) -> str:
    """``***``, unless ``value`` may be code, which has to stay visible."""
    return value if _may_be_code(value) else "***"


def _mask_url_params(url: str) -> str:
    """Mask credential values; scan names directly to allow any number of ``?``.
    Values may hold ``?``/``=``; a raw fragment route ends at its first ``?``.
    """
    out: list[str] = []
    last = 0
    i = 0
    n = len(url)
    fragment = url.find("#")
    while i < n:
        if url[i] not in "?&#":
            i += 1
            continue
        eq = i + 1
        while eq < n and url[eq] not in "=&#":
            eq += 1
        if eq >= n or url[eq] != "=":
            i = eq  # no "name=value" here: skip the whole segment
            continue
        name = url[i + 1 : eq]
        # Split the raw route at its first "?"; encoded separators are key data.
        path, sep, tail = name.partition("?")
        if url[i] == "#" and sep and "/" in path:
            name = tail
        name = unquote(name)
        # "code?x" is a code parameter; "zipcode" is a whole name of its own
        if _CREDENTIAL_NAME_RE.search(name) or (
            set(re.split(r"\?", name.lower())) & _URL_SECRET_PARAMS
        ):
            # past the first "#" a later "#" is content, not a new fragment
            stop = "&" if 0 <= fragment <= i else "&#"
            end = eq + 1
            while end < n and url[end] not in stop:
                end += 1
            out.append(url[last : eq + 1])
            out.append(_mask(url[eq + 1 : end]))
            last = i = end
        else:
            # keep scanning inside the value: a "?" may start another parameter
            i = eq
    out.append(url[last:])
    return "".join(out)


def _mask_url(url: str) -> str:
    """Mask a URL's userinfo and credential-named query or fragment values."""
    for scheme in _URL_SCHEME_RE.finditer(url):
        special = scheme[0][:-3].lower() in _URL_SPECIAL_SCHEMES
        pattern = _URL_SPECIAL_USERINFO_RE if special else _URL_USERINFO_RE
        if userinfo := pattern.match(url, scheme.end()):
            url = url[: userinfo.start()] + _mask(userinfo[0]) + url[userinfo.end() :]
            break
    return _mask_url_params(url)


def _mask_value(value: str, *, pem_shape: bool = True) -> str:
    """``value`` as a credential: hidden, except an auth scheme in front of it.

    ``pem_shape`` is False in a command line, where a PEM-*shaped* value can be
    a script (see :func:`_is_key_material`): only real key material is hidden.
    """
    m = _AUTH_SCHEME_RE.match(value)
    scheme = m[0] if m else ""
    secret = value[len(scheme) :]
    if len(secret) < _MIN_NAMED_SECRET_LEN or secret.lower() in _LITERALS:
        return value
    # PEM blocks start with "-": the code rule would otherwise leave them visible
    if (
        _is_key_material(secret)
        or _is_key_material(value)
        or (pem_shape and (_is_pem_blocks(secret) or _is_pem_blocks(value)))
    ):
        return f"{scheme}***"
    if _may_be_code(secret) or _is_existing_path(secret):
        return value
    return f"{scheme}***"


def _name_words(name: str) -> list[str]:
    """The lower-cased words of a flag, label or env key name."""
    return [w.lower() for w in _FLAG_WORD_BREAK_RE.split(name) if w]


def _is_fused_credential_word(word: str) -> bool:
    """True if ``word`` fuses a credential word to a prefix ("stripeapikey")."""
    return word.endswith(_FUSED_CREDENTIAL_SUFFIXES) or word in (
        _FUSED_SHORT_CREDENTIAL_NAMES
    )


def _is_credential_flag(
    flag: str,
    credential_words: frozenset[str] = _CREDENTIAL_WORDS,
    *,
    last_word_words: frozenset[str] = frozenset(),
) -> bool:
    """True if ``flag`` is named as taking a credential value.

    ``last_word_words`` counts only as the last word, for words that name a
    credential only when they end the name ("--tls-pem", not "--tls-wrapper").
    """
    m = _FLAG_RE.fullmatch(flag)
    if not m:
        return False
    # a Java system property is fused to its "-D": "-Dpassword=x"
    name = m[1][1:] if flag.startswith("-D") else m[1]
    words = _name_words(name)
    if "_".join(words) in _CREDENTIAL_PATH_NAMES:
        # a flag naming the credentials file, not the credential
        return False
    return (
        bool(words)
        and words[0] not in _SWITCH_PREFIXES
        and words[-1] not in _NON_VALUE_SUFFIXES
        # "auth" counts only as the last word: "--auth-hook" can name code
        and (
            words[-1] == "auth"
            or words[-1] in last_word_words
            or not credential_words.isdisjoint(words)
        )
    )


def _is_key_slot_flag(flag: str) -> bool:
    """True if ``flag`` is named as taking a credential or a private key.

    "ssl"/"tls" count only as the last word, so "--tls-wrapper" and
    "--ssl-launcher" keep their operand: it can be code.
    """
    return _is_credential_flag(
        flag,
        _CREDENTIAL_WORDS | _KEY_WORDS,
        last_word_words=_KEY_PROTOCOL_WORDS,
    )


def _ends_in_credential_word(name: str) -> bool:
    """True if the last word of ``name`` says it is a credential."""
    words = _name_words(name)
    return bool(words) and (words[-1] == "auth" or words[-1] in _CREDENTIAL_WORDS)


def _is_fused_credential_env_name(name: str) -> bool:
    """True for an env-style name whose last word ends in a credential word."""
    words = _name_words(name)
    return (
        bool(_ENV_NAME_RE.fullmatch(name))
        and bool(words)
        and _is_fused_credential_word(words[-1])
    )


def _names_non_secret(key: str, value: str = "") -> bool:
    """True if env ``key`` is named as something about a credential, not as one.

    "TOKEN_COMMAND" or "KEY_FILE": the flag rule's non-value suffixes.
    "AUTH_HOOK" and "AUTH_PLUGIN": a hook or plugin, not the secret itself
    (gptme/gptme#5576). "GOOGLE_APPLICATION_CREDENTIALS" names a credentials
    file, but only that exact variable does: "REGISTRY_CREDENTIALS" and
    "DB_CREDENTIALS" hold the credential itself.
    """
    words = _name_words(key)
    suffixes = _NON_VALUE_SUFFIXES - _SECRET_BEARING_SUFFIXES
    if words and words[-1] in suffixes:
        # "hook" is also a webhook, whose secret is in the URL path. Only a bare
        # http(s) URL is one: "x=1;token=./evil.sh;u=https://h" is a command that
        # merely contains a URL
        webhook = bool(_WEBHOOK_URL_RE.match(value)) and not _CODE_CHARS_RE.search(
            value
        )
        return not (words[-1] == "hook" and webhook)
    return key.lower() in _CREDENTIAL_PATH_NAMES


def _is_code_named(name: str, value: str = "") -> bool:
    """True if ``name`` ends in a word saying its value is run, not just named.

    "AUTH_HOOK", "--command", "DEPLOY_SCRIPT": the user approves what runs, so
    nothing in such a slot is ever masked, a parsed private key included: a
    secret shown there is a far smaller harm than code hidden from approval
    (gptme/gptme#6433). A bare-URL "hook" is a webhook, not code.
    """
    words = _name_words(name)
    return (
        bool(words)
        and words[-1] in _CODE_NAME_SUFFIXES
        and _names_non_secret(name, value)
    )


def _is_code_setting(arg: str) -> bool:
    """True for ``NAME=value`` setting a code-loading variable in ``args``.

    Also in the ``--env=NAME=value`` and ``-eNAME=value`` forms containers take.
    """
    name, sep, value = arg.removeprefix("--env=").removeprefix("-e").partition("=")
    return (
        bool(sep)
        and name == name.upper()
        and (
            is_code_env(name)
            or (
                _ENV_NAME_RE.fullmatch(name) is not None and _is_code_named(name, value)
            )
        )
    )


def _is_path_setting(arg: str) -> bool:
    """True for a code setting in ``args`` whose value is only file paths."""
    name, _, value = arg.removeprefix("--env=").removeprefix("-e").partition("=")
    return _is_code_setting(arg) and is_path_env(name, value)


def _is_existing_path(value: str) -> bool:
    """True for an absolute path, or ``--flag=/path``, that exists here."""
    if value.startswith("-"):
        value = value.partition("=")[2]
    try:
        path = Path(value)
        return path.is_absolute() and path.exists()
    except (OSError, ValueError):
        return False


def _is_secret_env_name(name: str) -> bool:
    """True if a word of ``name`` is a credential word or "auth"."""
    words = _name_words(name)
    return (
        "auth" in words
        or not _CREDENTIAL_WORDS.isdisjoint(words)
        or _is_fused_credential_env_name(name)
    )


def _env_name_is_secret(name: str) -> bool:
    """A credential name that does not name a hook, plugin or credentials path."""
    return _is_secret_env_name(name) and not _names_non_secret(name)


def _is_key_slot_name(name: str) -> bool:
    """True if ``name`` is named as holding a secret or a private key.

    Whole words, as for flags: "MONKEYPATCH", "KEYMAP", "COMPASS" and "TURNKEY"
    name something else. "ssl"/"tls" count only as the last word ("TLS_PEM", not
    "TLS_WRAPPER"), and a known fused key name ("SSHKEY") counts as one word.
    A fused name ("TLSKEY", "PRIVKEY", "GITHUB_OAUTH") has no word to match, so a
    credential substring counts unless a word in ``_NOT_KEY_WORDS`` is present.
    """
    words = _name_words(name)
    if not words:
        return False
    if (
        _is_secret_env_name(name)
        or not _KEY_WORDS.isdisjoint(words)
        or words[-1] in _KEY_PROTOCOL_WORDS
        or "".join(words) in _FUSED_KEY_NAMES
    ):
        return True
    return bool(_CREDENTIAL_NAME_RE.search(name)) and _NOT_KEY_WORDS.isdisjoint(words)


def _is_webhook(name: str, value: str) -> bool:
    """True for a credential-named hook flag given a bare URL.

    Such a value is called, not run, and its path is the secret
    ("--slack-auth-hook=https://hooks.example/T0/B0/x"). Env names get the same
    answer from :func:`_names_non_secret`.
    """
    words = _name_words(name)
    return (
        bool(words)
        and words[-1] == "hook"
        and words[0] not in _NEGATING_PREFIXES
        and _is_secret_env_name(name)
        and not _names_non_secret(name, value)
    )


def _is_option(arg: str) -> bool:
    """A one-word ``-x`` or ``--flag``: a multi-line PEM block starts with dashes too."""
    return arg.startswith("-") and not any(c.isspace() for c in arg)


def _is_code_named_flag(arg: str) -> bool:
    """True for a separate-form flag whose operand is run: ``--command SCRIPT``."""
    name = arg.lstrip("-")  # "--no-hook" is a switch: it takes no operand
    switch = _NEGATING_PREFIXES.intersection(_name_words(name)[:1])
    return (
        arg.startswith("-") and "=" not in arg and not switch and _is_code_named(name)
    )


# --- slots --------------------------------------------------------------------

# a whole argument "--flag=x", "TOKEN=x" or "Authorization: x". No space before
# "=": "token = x" is code, not a labelled value.
_INLINE_PAIR_RE = re.compile(r"(-[^=\s]*=|[\w-]+(?:=|:\s*))(.*)", re.DOTALL)


class Kind(Enum):
    """What may be hidden in a slot's value."""

    CODE = auto()  # run: shown as written
    SECRET = auto()  # a credential: hidden unless it may be code
    KEY = auto()  # a parsed private key, else connection-string fields
    PLAIN = auto()  # connection-string fields only


class Form(Enum):
    """How the value was written, which decides where its DSN fields start."""

    BARE = auto()  # no name: "host=db password=x", a positional
    FLAG = auto()  # "--name=value"
    ENV = auto()  # "NAME=value"
    LABEL = auto()  # "Name: value"
    OPERAND = auto()  # the argument after "--name"


@dataclass(frozen=True)
class Slot:
    """One argument: ``prefix + label`` is shown as written, ``value`` may not be."""

    value: str
    kind: Kind
    form: Form = Form.BARE
    label: str = ""
    prefix: str = ""  # "--env=", "--header=" or "-e" wrapping another pair


def parse_argument(
    arg: str, container: bool = False, attached_code: bool = False
) -> Slot:
    """The slot of an argument that no preceding flag claims.

    ``container`` is True for a container runner, whose ``-eNAME=x`` sets an
    environment variable. ``attached_code`` is True for a command that runs
    what is attached to ``-e``; for any other, "-encryption-key=x" is a flag.
    """
    m = _INLINE_PAIR_RE.fullmatch(arg)
    if not m:
        return Slot(arg, Kind.PLAIN)
    label, value = m[1], m[2]
    if _CODE_FLAG_RE.fullmatch(label[:-1]) and not (container and label == "-e="):
        return Slot(value, Kind.CODE, Form.FLAG, label)
    if attached_code and label.startswith("-e"):
        # the attached "-eNAME=x" of an interpreter is code, not a flag named
        # "eNAME": "ruby -eAPI_KEY=%x[id]" runs id
        return Slot(arg[2:], Kind.CODE, Form.FLAG, "-e")
    if label in {"--env=", "--header="}:
        inner = parse_argument(value)
        return replace(inner, prefix=label + inner.prefix)
    if (
        container
        and label.startswith("-e")
        and not label.startswith("--")
        and (
            _ENV_NAME_RE.fullmatch(label[2:-1])
            # lower-case only for a credential name ("-epgpassword=x")
            or _env_name_is_secret(label[2:-1])
        )
    ):
        # the attached container form "-ePGPASSWORD=x": judged as the
        # positional "PGPASSWORD=x" it is, as the flag rule sees "-ePGPASSWORD".
        # Otherwise the flag rule below still applies ("-eAPI_KEY=a b")
        inner = parse_argument(arg[2:])
        if mask(inner) != arg[2:] or not _env_name_is_secret(label[2:-1]):
            # an unchanged result under a name that is no secret is a decision
            # ("-eAUTH_HOOK=token=./x.sh"): the flag rule must not undo it
            return replace(inner, prefix="-e" + inner.prefix)
    if label.startswith("-"):
        return Slot(value, _flag_kind(label[:-1], value), Form.FLAG, label)
    if label.endswith("="):
        return Slot(value, _env_kind(label[:-1], value), Form.ENV, label)
    return Slot(value, _label_kind(label, value), Form.LABEL, label)


def _flag_kind(flag: str, value: str) -> Kind:
    """The kind of ``--flag=value``."""
    if _is_credential_flag(flag) or _is_webhook(flag, value):
        return Kind.SECRET
    words = _name_words(flag)
    if words and words[-1] in _CODE_NAME_SUFFIXES:
        # "--auth-hook=x=1;token=./evil.sh": the flag says the value is run, so
        # no field of it is a credential, and a parsed key is not hidden either
        return Kind.CODE
    if (
        flag.startswith("--")
        and words
        and words[0] not in _SWITCH_PREFIXES
        and _is_fused_credential_word(words[-1])
    ):
        # "--stripeapikey=x": the value is attached, so masking it cannot hide a
        # following operand. Separate "--stripeapikey SECRET" stays visible:
        # _is_credential_flag is false, so the operand is judged on its own.
        return Kind.SECRET
    return Kind.KEY if _is_key_slot_flag(flag) else Kind.PLAIN


def _env_kind(name: str, value: str) -> Kind:
    """The kind of ``NAME=value``, judged as the env entry it looks like."""
    words = _name_words(name)
    non_secret = _names_non_secret(name, value)
    if words and words[-1] in _CODE_NAME_SUFFIXES and non_secret:
        # "RUN_HOOK=x=1;token=./evil.sh": the whole value is what runs
        return Kind.CODE
    if not _is_secret_env_name(name):
        return Kind.KEY if _is_key_slot_name(name) and not non_secret else Kind.PLAIN
    # "TOKEN_COMMAND" is about a credential; "PGPASSWORD=x ./run.sh" may be a
    # command line. Neither is hidden whole
    return Kind.KEY if non_secret or _may_be_code(value) else Kind.SECRET


def _label_kind(label: str, value: str) -> Kind:
    """The kind of ``name:value`` or ``Name: value``."""
    # also an image or host reference ("keycloak:24.0", "keydb:6379"): whole
    # words only, as for flags. Without a space after the colon the last word has
    # to be the credential one, as the tag of "vault-token-mcp:2.1.0" has to stay
    # visible
    name = label.partition(":")[0]
    if not _is_credential_flag("--" + name) or (
        label.endswith(":") and not _ends_in_credential_word(name)
    ):
        return Kind.KEY if _is_key_slot_flag("--" + name) else Kind.PLAIN
    # something with spaces may be a command line, which has to stay visible
    spaced = any(c.isspace() for c in _AUTH_SCHEME_RE.sub("", value))
    return Kind.KEY if spaced else Kind.SECRET


def mask(slot: Slot) -> str:
    """``slot`` as the load confirmation shows it."""
    value = slot.value
    if slot.kind is Kind.CODE:
        shown = slot.label + value
    elif slot.kind is Kind.KEY and _is_key_material(value):
        shown = slot.label + "***"
    elif slot.kind is not Kind.SECRET:
        shown = _mask_fields(slot)
    elif slot.form is Form.FLAG or slot.form is Form.OPERAND:
        shown = slot.label + _mask_credential_value(value)
    else:
        hidden = _mask_value(value, pem_shape=False)
        if hidden != value:
            shown = slot.label + hidden
        elif "=" in value:
            # kept visible as possible code: a connection string still hides its
            # password ("password:Server=db;Password=x")
            shown = _mask_fields(slot)
        else:
            # kept visible on purpose ("token=/bin/sh", "token=true"): no field
            # to hide, and the label alone is not a connection string
            shown = slot.label + value
    return slot.prefix + shown


def _mask_fields(slot: Slot) -> str:
    """Hide the secret fields of a connection string in ``slot``, label kept.

    A connection string is masked with or without a credential name
    (gptme/gptme#5576). A private key is not: key blocks carry free bytes, so
    hiding one by shape could hide a command (gptme/gptme#6433).
    """
    arg = slot.label + slot.value
    if slot.form is Form.ENV:
        name = slot.label[:-1]
        if (
            _ENV_NAME_RE.fullmatch(name)
            and _CONNECTION_KEY_WORDS.isdisjoint(_name_words(name))
            # a credential-named env ("REGISTRY_CREDENTIALS=password=x host=db")
            # holds the credential: as the label would absorb the first field,
            # its value is judged alone, below
            and not _env_name_is_secret(name)
        ):
            # an env-style name that does not hold a connection string may hold
            # code ("RUN_HOOK=token=./evil.sh;x=1"): the label is judged as the
            # first field of the whole argument, as an uppercase ODBC field is
            # ("SERVER=db;UID=u;PWD=x")
            return _mask_connection_secrets(arg)
    masked = _mask_connection_secrets(slot.value)
    if masked != slot.value:
        # "PG_DSN=password=x host=db": the label is not a DSN field, and would
        # absorb the first one
        return slot.label + masked
    # "host=db password=x": the label is itself the first field
    return _mask_connection_secrets(arg) if slot.form is Form.ENV else arg


def _mask_credential_value(value: str) -> str:
    """The value of a credential-named flag: a connection string by its fields.

    ``--credentials=host=db password=x`` holds a connection string, whose
    whitespace would otherwise make :func:`_mask_value` take it for code.
    """
    if _is_key_material(value):
        return "***"
    shaped = _mask_connection_secrets(value)
    if shaped != value:
        return shaped
    return _mask_value(value, pem_shape=False)


# where the word holding a URL-looking match can start
_WORD_BREAKS = frozenset(" \t\r\n'\"`=:,;|&()<>")


# Options whose operand is a file or module path, never a URL.
_PATH_OPTION_RE = re.compile(r"-(?:javaagent|agentpath|Xbootclasspath(?:/[ap])?):")
_NODE_PATH_OPTION_RE = re.compile(r"(?:^|[\s=])(?:--require[=\s]+|-r\s+)['\"]?")


def _is_inside_path(text: str, start: int, *, node_options: bool = False) -> bool:
    """True if ``text[start:]`` is part of a path: "./https://x@h/a.sh"."""
    # Bound the context scan: many URL matches must not rescan the whole script.
    before = text[max(0, start - 64) : start]
    patterns = (
        (_PATH_OPTION_RE, _NODE_PATH_OPTION_RE) if node_options else (_PATH_OPTION_RE,)
    )
    if any(
        m.end() == len(before) for pattern in patterns for m in pattern.finditer(before)
    ):
        return True
    while start and text[start - 1] not in _WORD_BREAKS:
        start -= 1
        if text[start] in "/\\":
            return True
    return False


def mask_userinfo(text: str, *, node_options: bool = False) -> str:
    """Hide only the userinfo of the URLs in code.

    A URL's host and path select what runs; its userinfo never does. A match
    inside a local path is not a URL: all of it names the file that runs.
    """

    def hide(match: re.Match[str]) -> str:
        url = match[0]
        if _is_inside_path(text, match.start(), node_options=node_options):
            return url
        # only the URL's own userinfo: a later "https://u:p@" is in its path,
        # which selects what the host serves
        scheme = _URL_SCHEME_RE.match(url)
        if scheme is None:
            return url
        special = scheme[0][:-3].lower() in _URL_SPECIAL_SCHEMES
        pattern = _URL_SPECIAL_USERINFO_RE if special else _URL_USERINFO_RE
        if userinfo := pattern.match(url, scheme.end()):
            masked = _mask(userinfo[0])
            return url[: userinfo.start()] + masked + url[userinfo.end() :]
        return url

    return _URL_RE.sub(hide, text)


def parse_args(command: str, args: list[str]) -> list[Slot]:
    """One slot per argument, including what the preceding flag says of it."""
    container = Path(command).stem in _CONTAINER_RUNNERS
    attached_code = bool(_ATTACHED_CODE_RUNNER_RE.fullmatch(Path(command).name))
    slots = []
    previous = ""
    # after a shell's "-c" ("bash -c -x SCRIPT") it takes its options first, so
    # the operand is not always right behind the flag; "server -c cfg" is not a shell
    is_shell = Path(command).stem in {"sh", "bash", "zsh", "dash", "ksh"}
    in_code = False
    code_flags = _COMMAND_CODE_FLAGS.get(Path(command).stem, set())
    for arg in args:
        code_flag = previous in code_flags or (
            _CODE_FLAG_RE.fullmatch(previous) and not (container and previous == "-e")
        )
        in_code = in_code or bool(code_flag and is_shell and previous.endswith("c"))
        # only the script is code ("-o posix" takes an argument)
        script = in_code and not _is_option(arg) and not _is_credential_flag(previous)
        # "-o posix", "-xo posix": the option's name; "+x": an option
        script = script and not re.fullmatch(r"[-+][A-Za-z]*[oO]|--rcfile", previous)
        script = script and not re.fullmatch(r"\+[A-Za-z]+", arg)
        in_code = in_code and not script
        webhook = (
            previous.startswith("-")
            and "=" not in previous
            and _is_webhook(previous, arg)
        )
        if code_flag or script or (not webhook and _is_code_named_flag(previous)):
            slot = Slot(arg, Kind.CODE, Form.OPERAND)
        elif _is_code_setting(arg) and not (
            # an interpreter's attached "-ePATH=..." is code, not a setting
            attached_code and arg.startswith("-e")
        ):
            slot = Slot(arg, Kind.CODE)
        elif (
            _is_key_slot_flag(previous)
            and not previous.startswith("-D")
            and _is_key_material(arg)
        ):
            slot = Slot(arg, Kind.KEY, Form.OPERAND)
        elif webhook or (
            _is_credential_flag(previous)
            # a "-D" property takes no next argument (it may be the class to run)
            and not previous.startswith("-D")
            # an option, not the "-----BEGIN" line of a key block
            and not (arg.startswith("--") and _is_option(arg))
        ):
            slot = Slot(arg, Kind.SECRET, Form.OPERAND)
        else:
            slot = parse_argument(arg, container, attached_code)
        slots.append(slot)
        previous = arg
    return slots


def shown_args(command: str, args: list[str]) -> list[str]:
    """``args`` as the load confirmation shows them.

    Much narrower than the error scrubbing: the user is approving this command,
    so visibility wins ties. A value found in one slot is never replaced
    anywhere else. Whether a value was substituted from the environment makes no
    difference: any argument may be what a launcher is asked to run.
    """
    shown = []
    for slot in parse_args(command, args):
        value = mask(slot)
        if slot.kind is Kind.CODE:
            # it selects what code runs: only a URL's userinfo is hidden
            if not (slot.form is Form.BARE and _is_path_setting(slot.value)):
                setting = slot.value.removeprefix("--env=").removeprefix("-e")
                node_options = slot.form is Form.BARE and setting.startswith(
                    "NODE_OPTIONS="
                )
                value = mask_userinfo(value, node_options=node_options)
        else:
            value = _URL_RE.sub(lambda m: _mask_url(m[0]), value)
        # a newline or escape sequence must not redraw the prompt
        shown.append(sanitize_for_prompt(value))
    return shown
