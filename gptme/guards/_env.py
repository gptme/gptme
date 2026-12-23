"""The environment a guarded command runs with, for the rules that expand it.

:func:`gptme.guards.check` takes the command's ``env``, which can differ from
the guard process's own (a harness that runs commands with a different
environment). Rules that expand ``$VAR`` or ``~`` read it through these
helpers instead of :data:`os.environ`. Outside :func:`using` they fall back to
:data:`os.environ`, so direct callers keep the old behaviour.
"""

from __future__ import annotations

import contextvars
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

_ENV: contextvars.ContextVar[Mapping[str, str] | None] = contextvars.ContextVar(
    "gptme_guards_env", default=None
)
# Same syntax as posixpath.expandvars: `$name` and `${name}`.
_VAR = re.compile(r"\$(\w+|\{[^}]*\})", re.ASCII)


@contextmanager
def using(env: Mapping[str, str] | None) -> Iterator[None]:
    """Expand against *env* inside the block; ``None`` keeps the current one.

    :data:`os.environ` itself also keeps the current one, so ``check()``'s
    default changes nothing (``~`` still comes from :meth:`Path.home`).
    """
    if env is None or env is os.environ:
        yield
        return
    token = _ENV.set(env)
    try:
        yield
    finally:
        _ENV.reset(token)


def environ() -> Mapping[str, str]:
    env = _ENV.get()
    return os.environ if env is None else env


def home() -> str:
    """The command's ``$HOME``; the guard process's home if it has none.

    The fallback keeps ``~`` and ``$HOME`` pointing at a real home, so the
    home-relative secret directories still apply (fail closed).
    """
    env = _ENV.get()
    if env is not None and env.get("HOME"):
        return env["HOME"]
    return str(Path.home())


def expandvars(text: str) -> str:
    """:func:`os.path.expandvars` against the command's environment."""
    env = _ENV.get()
    if env is None:
        return os.path.expandvars(text)

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name.startswith("{"):
            name = name[1:-1]
        # Unset names stay as written, like os.path.expandvars.
        return env.get(name, match.group(0))

    return _VAR.sub(replace, text)


def expanduser(text: str) -> str:
    """:func:`os.path.expanduser` with the command's ``$HOME`` for a bare ``~``."""
    if _ENV.get() is None or not (text == "~" or text.startswith("~/")):
        # `~user` comes from the password database, not the environment.
        return os.path.expanduser(text)
    return home().rstrip("/") + text[1:] if text != "~" else home()
