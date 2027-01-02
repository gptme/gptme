"""Option types shared by the ``gptme`` and ``gptme-tui`` commands."""

from typing import Any

import click


class NonBlankPath(click.Path):
    """A path option that refuses an empty value.

    ``Path("")`` is the current directory, so ``-w "$DIR"`` with DIR unset would
    silently work on whatever folder the command was started in.
    """

    def convert(
        self,
        value: Any,
        param: click.Parameter | None,
        ctx: click.Context | None,
    ) -> Any:
        if not str(value).strip():
            self.fail("value cannot be empty.", param, ctx)
        return super().convert(value, param, ctx)
