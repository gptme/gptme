"""
Utility package for gptme.
"""

import errno
import functools
import logging
import os
import re
import shutil
import textwrap
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")

EMOJI_WARN = "⚠️"

logger = logging.getLogger(__name__)


def __getattr__(name: str):
    # The shared rich console is created on first use: importing rich (and
    # xml.sax.saxutils, which pulls in urllib.request) cost every `import gptme`
    # noticeable time, including latency-sensitive hook processes.
    if name == "console":
        from rich.console import Console

        globals()["console"] = value = Console(log_path=False)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def epoch_to_age(epoch, incl_date=False):
    # takes epoch and returns "x minutes ago", "3 hours ago", "yesterday", etc.
    age = datetime.now(tz=timezone.utc) - datetime.fromtimestamp(epoch, tz=timezone.utc)
    if age < timedelta(minutes=1):
        return "just now"
    if age < timedelta(hours=1):
        return f"{age.seconds // 60} minutes ago"
    if age < timedelta(days=1):
        return f"{age.seconds // 3600} hours ago"
    if age < timedelta(days=2):
        return "yesterday"
    return f"{age.days} days ago" + (
        f" ({datetime.fromtimestamp(epoch, tz=timezone.utc).strftime('%Y-%m-%d')})"
        if incl_date
        else ""
    )


def clean_example(s: str, strict=False, quote=False, strip_system=False) -> str:
    orig = s
    s = re.sub(
        r"(^|\n)([>] )?([A-Za-z]+):",
        rf"\1{'> ' if quote else ''}\3:",
        s,
    )
    if strip_system:
        s = _strip_system_blocks(s)
    if strict:
        assert s != orig, "Couldn't find a message"
    return s


def _strip_system_blocks(s: str) -> str:
    """Remove System message blocks from example text.

    Filters out lines starting with 'System:' and all subsequent lines
    until the next role header or blank line. Codeblock state is NOT
    tracked inside skipped content to avoid state desynchronization.
    """
    lines = s.split("\n")
    filtered = []
    skipping = False
    for line in lines:
        if skipping:
            # Stop skipping at blank line or new non-System role header
            if not line.strip() or (
                re.match(r"^(> )?[A-Za-z]+:", line)
                and not re.match(r"^(> )?System:", line)
            ):
                skipping = False
                if line.strip():
                    filtered.append(line)
            # else: skip the line (including consecutive System headers)
            continue
        if re.match(r"^(> )?System:", line):
            skipping = True
            continue
        filtered.append(line)
    return "\n".join(filtered)


def example_to_xml(s: str) -> str:
    """
    Transforms an example with "> Role:" dividers into XML format <role>message</role>.
    """
    from xml.sax.saxutils import escape as xml_escape

    s = clean_example(s)
    orig = s

    lines = s.split("\n")
    result = []
    current_role = None
    current_message = []

    for line in lines:
        role_match = re.match(r"([A-Za-z]+):\s*(.*)", line)
        if role_match:
            if current_role and current_message:
                # Close previous role block - escape content for XML safety
                result.append(
                    f"<{current_role}>\n"
                    + xml_escape("\n".join(current_message))
                    + f"\n</{current_role}>"
                )
                current_message = []
            current_role = role_match.group(1).lower()
            current_message.append(role_match.group(2))
        else:
            if current_role:
                if line.strip() == "":
                    # Blank line indicates end of message - escape content for XML safety
                    result.append(
                        f"<{current_role}>\n"
                        + xml_escape("\n".join(current_message))
                        + f"\n</{current_role}>\n"
                    )
                    current_role = None
                    current_message = []
                else:
                    current_message.append(line)
            else:
                result.append(line)

    # Close any remaining role block - escape content for XML safety
    if current_role and current_message:
        result.append(
            f"<{current_role}>\n"
            + xml_escape("\n".join(current_message))
            + f"\n</{current_role}>\n"
        )

    s = "\n".join(result).strip()
    assert s != orig, "Couldn't find place to put start of directive"
    return s


def transform_examples_to_chat_directives(s: str, strict=False) -> str:
    """
    Transforms an example with "> Role:" dividers into ".. chat::" directive.
    """
    s = clean_example(s, strict=strict)
    s = textwrap.indent(s, "   ")
    orig = s
    s = re.sub(
        r"(^|\n)(   [# ]+(.+)(\n\s*)+)?   User:",
        r"\1\3\n\n.. chat::\n\n   User:",
        s,
    )
    if strict:
        assert s != orig, "Couldn't find place to put start of directive"
    return s


@lru_cache
def _is_sphinx_build() -> bool:
    """Check if the code is being executed in a Sphinx build."""
    try:
        # noreorder
        import sphinx  # fmt: skip

        is_sphinx = hasattr(sphinx, "application")
    except ImportError:
        is_sphinx = False
    # print(f"Is Sphinx build: {is_sphinx}")
    return is_sphinx


def document_prompt_function(*args, **kwargs):
    """Decorator for adding example output of prompts to docstrings in rst format"""

    def decorator(func):  # pragma: no cover
        # only do the __doc__ decoration if in a Sphinx build
        if not _is_sphinx_build():
            return func

        # noreorder
        from ..message import len_tokens  # fmt: skip
        from ..tools import init_tools  # fmt: skip

        init_tools()

        # Evaluate callable kwargs (for lazy evaluation)
        resolved_kwargs = {k: v() if callable(v) else v for k, v in kwargs.items()}

        prompt = "\n\n".join([msg.content for msg in func(*args, **resolved_kwargs)])
        prompt = textwrap.indent(prompt, "   ")
        # Use a default model for documentation purposes
        prompt_tokens = len_tokens(prompt, model="gpt-4")
        kwargs_str = (
            (" (" + ", ".join(f"{k}={v!r}" for k, v in kwargs.items()) + ")")
            if kwargs
            else ""
        )
        # unindent
        func.__doc__ = textwrap.dedent(func.__doc__ or "")
        func.__doc__ = func.__doc__.strip()
        func.__doc__ += f"\n\nExample output{kwargs_str}:"
        func.__doc__ += f"\n\n.. code-block:: markdown\n\n{prompt}"
        func.__doc__ += f"\n\nTokens: {prompt_tokens}"
        return func

    return decorator


def resolve_path(path: str | Path) -> Path:
    """Resolve a path, reporting a symlink loop as OSError(ELOOP), not RuntimeError.

    Only Python < 3.13 raises (RuntimeError) for a loop. Later versions return the
    path, and the caller's next filesystem call raises OSError(ELOOP).
    """
    try:
        return Path(path).resolve()
    except RuntimeError as exc:
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path)) from exc


def path_with_tilde(path: Path) -> Path:
    """The path with the home directory as ``~`` (``/home/me/x`` -> ``~/x``)."""
    try:
        return Path("~") / Path(path).relative_to(Path.home())
    except ValueError:  # not under home (or relative): as is
        return path


@functools.lru_cache
def get_installed_programs(candidates: tuple[str, ...]) -> set[str]:
    installed = set()
    for candidate in candidates:
        if shutil.which(candidate) is not None:
            installed.add(candidate)
    return installed


def serialized(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run ``fn`` under its own lock, so concurrent calls execute one at a time."""
    lock = threading.RLock()

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with lock:
            return fn(*args, **kwargs)

    return wrapper
