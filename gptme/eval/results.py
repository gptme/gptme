"""Where eval results are kept, and which of them say something about a model."""

import os
from pathlib import Path

_PACKAGE_PARENT = Path(__file__).parent.parent.parent


def source_checkout() -> Path | None:
    """The gptme source checkout this package runs from, or None if installed."""
    try:
        pyproject = (_PACKAGE_PARENT / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    return _PACKAGE_PARENT if 'name = "gptme"' in pyproject else None


def default_results_dir() -> Path:
    """``$EVAL_RESULTS_DIR``, else ``eval_results`` in the checkout or current folder.

    An installed gptme must not write next to its package: that is
    ``site-packages``, which may be read-only and is emptied by a reinstall.
    """
    if override := os.environ.get("EVAL_RESULTS_DIR"):
        return Path(override)
    return (source_checkout() or Path.cwd()) / "eval_results"


def never_answered(status: str | None, num_steps: int, tokens_output: int) -> bool:
    """Whether an eval failed before the model gave any reply.

    That is a missing API key, an unknown model or a provider outage. It is a
    fault of the setup, so it must not count as a failed test of the model.
    """
    return status == "error" and num_steps == 0 and tokens_output == 0


def csv_row_never_answered(row: dict[str, str]) -> bool:
    """`never_answered` for a row of ``eval_results.csv``.

    Rows from before these columns existed can't be told apart, so they count.
    """
    try:
        return never_answered(
            row.get("Status"), int(row["Num Steps"]), int(row["Tokens Output"])
        )
    except (KeyError, TypeError, ValueError):
        return False
