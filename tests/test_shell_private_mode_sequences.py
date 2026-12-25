"""Shell output must not carry escape sequences the model cannot use.

`gptme/tools/shell.py` had its own pattern, ``\\x1b\\[[0-9;]*[a-zA-Z]``, which
only knew about digits and semicolons before the final letter. A sequence with
a private-mode marker — ``\\x1b[?25l`` to hide the cursor — matched nothing and
went through untouched, so bytes a program wrote for a terminal ended up in the
text the model read. A single-byte CSI (``\\x9b``) leaked the same way, while
the plain digit forms like ``\\x1b[2K`` were already handled. The general CSI
pattern already lived in `gptme/util/terminal.py`, and `python.py`/`browser.py`
already used it.

The shell keeps its carriage returns, unlike `strip_terminal_controls()`. That
is the pre-existing scope of this helper, not a line-counting requirement:
`splitlines()` breaks on a lone `\\r` as readily as on `\\n`, so flattening them
would not change how a progress line is counted. Leaving them alone keeps the
change to the leak that was reported.
"""

from gptme.tools.shell import strip_ansi_codes
from gptme.util.terminal import strip_terminal_controls

HIDE_CURSOR = "\x1b[?25l"
ERASE_LINE = "\x1b[2K"
SGR_RED = "\x1b[1;31m"


def test_a_private_mode_sequence_is_removed():
    assert strip_ansi_codes(f"building{ERASE_LINE} done") == "building done"


def test_a_hidden_cursor_is_removed():
    assert strip_ansi_codes(f"{HIDE_CURSOR}output") == "output"


def test_a_single_byte_csi_is_removed():
    assert strip_ansi_codes("before\x9b01;31mafter") == "beforeafter"


def test_colour_codes_are_still_removed():
    assert strip_ansi_codes(f"{SGR_RED}red\x1b[0m") == "red"


def test_a_carriage_return_is_kept():
    # Deliberate: this helper removes escape sequences and does nothing else,
    # which is what it did before. `splitlines()` breaks on a lone `\r` either
    # way, so the point is not widening the change — not a line count.
    assert strip_ansi_codes("10%\r50%\r100%") == "10%\r50%\r100%"


def test_text_without_escapes_is_untouched():
    assert strip_ansi_codes("  make test\nall good\n") == "  make test\nall good\n"


def test_the_stricter_helper_still_flattens_carriage_returns():
    # The two answers differ on purpose; this pins the difference so neither
    # drifts into the other's behaviour.
    assert strip_terminal_controls("10%\r50%") == "10%\n50%"
    assert strip_ansi_codes("10%\r50%") == "10%\r50%"
