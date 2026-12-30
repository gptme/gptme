"""
Tool that lets the user edit something in a temporary file using their $EDITOR.

This is typically used to edit a conversation log with /edit.
"""

import locale
import logging
import os
import shlex
import subprocess
import tempfile

logger = logging.getLogger(__name__)


def _unquote(token: str) -> str:
    """Remove a single matched pair of wrapping quotes, preserving interior ones."""
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    return token


def split_command(command: str) -> list[str]:
    """Split a command into argv, respecting the platform's path syntax."""
    if os.name == "nt":
        # POSIX-mode shlex treats backslashes as escapes and would mangle
        # Windows paths like C:\tools\edit.exe. Non-POSIX splitting preserves
        # them but keeps quote characters in the tokens, so unwrap the pair.
        return [_unquote(token) for token in shlex.split(command, posix=False)]
    return shlex.split(command)


def edit_text_with_editor(initial_text: str, ext: str | None = None) -> str:
    """Edit some text in a temporary file using the user's $EDITOR."""
    suffix = f".{ext}" if ext else ""
    # Retain content CRs in previews that already contain them.
    newline = "" if "\r" in initial_text else None
    # Keep cleanup active while writing and closing the initial file too.
    initial_file = tempfile.NamedTemporaryFile(
        suffix=suffix, mode="w", newline=newline, delete=False, encoding="utf-8"
    )
    temp_filename = initial_file.name
    preserve_edit = False
    try:
        with initial_file:
            initial_file.write(initial_text)

        # use vi or die trying
        editor = os.environ.get("EDITOR", "").strip() or "nano"

        # Open the file in the user's editor.
        command = [*(split_command(editor) or ["nano"]), temp_filename]
        logger.debug("Running editor: %s", command)
        p = subprocess.run(command, check=False)
        # now, we wait

        # Check that the editor exited successfully.
        if p.returncode != 0:
            raise RuntimeError(f"Editor exited with non-zero exit code: {p.returncode}")

        # Read the edited text back in. utf-8-sig: some editors (older Windows
        # Notepad) save a BOM, which must not become part of the edited text.
        try:
            with open(temp_filename, newline=newline, encoding="utf-8-sig") as f:
                edited_text = f.read()
        except UnicodeDecodeError:
            # An editor configured for the legacy locale code page (classic
            # Notepad, cp1252) must not cost the user the whole edit: the file
            # is deleted in the finally block.
            try:
                with open(
                    temp_filename,
                    newline=newline,
                    encoding=locale.getpreferredencoding(False),
                ) as f:
                    edited_text = f.read()
            except UnicodeDecodeError as exc:
                # Neither known codec can read the edit losslessly. Keep the
                # original bytes instead of returning replacement characters
                # and deleting the only recoverable copy.
                preserve_edit = True
                raise RuntimeError(
                    "Could not decode the edited text as UTF-8 or the locale "
                    f"encoding. Original bytes preserved at {temp_filename}; "
                    "save them as UTF-8 before retrying."
                ) from exc

        # Check that the user actually edited the file.
        if edited_text == initial_text:
            logger.info("No changes made, exiting.")

        return edited_text
    finally:
        # Clean up unless decoding failed and the user needs the original bytes.
        if not preserve_edit:
            try:
                os.remove(temp_filename)
            except OSError:
                pass
