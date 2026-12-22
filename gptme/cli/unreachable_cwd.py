"""Report a working directory under a non-searchable ancestor cleanly.

When an ancestor of the cwd lacks search (x) permission, every absolute-path
probe below it raises PermissionError: ``Path.exists()`` only swallows
ENOENT/ENOTDIR/ELOOP/EBADF. gptme probes hundreds of such paths, so rather than
guarding each call site, the CLI entry points turn the resulting
PermissionError into a one-line error naming the actual cause.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import click

if TYPE_CHECKING:
    from collections.abc import Iterator


def _unreachable_cwd() -> str | None:
    """The cwd, if it cannot be reached by its absolute path; else None."""
    # Bound before the try: if os.getcwd() itself raises, there is no cwd to
    # name, and the original error must propagate rather than an
    # UnboundLocalError from inside this handler.
    cwd: str | None = None
    try:
        cwd = os.getcwd()
        os.stat(cwd)
    except PermissionError:
        return cwd
    except OSError:
        # A deleted cwd, for instance: a different failure, not this one.
        return None
    return None


@contextmanager
def report_unreachable_cwd() -> Iterator[None]:
    """Re-raise a PermissionError caused by an unreachable cwd as a usage error.

    Other PermissionErrors, and any raised while the cwd is reachable,
    propagate unchanged.
    """
    try:
        yield
    except PermissionError as e:
        cwd = _unreachable_cwd()
        if cwd is None:
            raise
        raise click.ClickException(
            f"Cannot access the current directory {cwd}: a parent directory "
            f"is not searchable ({e}). "
            "Run gptme from a directory you can access."
        ) from e


class ReportUnreachableCwd(click.Command):
    """Mixin for the CLI entry points: run the command under the handler.

    ``make_context`` is covered too: option conversion (``--workspace`` probes
    the path with ``Path.exists()``) runs before ``invoke``, so a
    ``PermissionError`` raised while parsing would otherwise escape as a
    traceback.
    """

    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: click.Context | None = None,
        **extra: Any,
    ) -> click.Context:
        with report_unreachable_cwd():
            return super().make_context(info_name, args, parent, **extra)

    def invoke(self, ctx: click.Context) -> Any:
        with report_unreachable_cwd():
            return super().invoke(ctx)
