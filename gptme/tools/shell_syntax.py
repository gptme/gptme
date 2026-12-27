"""Bash parsing, syntax validation and command splitting for the shell tool.

Extracted byte-identically from :mod:`gptme.tools.shell` so the parser and
``bash -n`` validation helpers live in one focused module instead of growing
``shell.py``. ``gptme.tools.shell`` re-exports these names, so existing imports
keep working; a test that stubs a helper called by another helper here (for
example ``_bash_syntax_error`` under ``split_commands``) must patch this module.
"""

import os
import re
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


from ..guards._bash_parse import _parse_bash
from ..util.bash_cmd import find_bash

_HEREDOC_EOF_WARNING_RE = re.compile(
    r"here-document at line \d+ delimited by end-of-file"
)


def _heredoc_swallows_trailer(bash: str, script: str, env: dict[str, str]) -> bool:
    """Whether an end-of-file-delimited here-document eats text after the script.

    ``bash -n`` warns about a here-document whose delimiter never appears, but it
    emits the same warning for one a surrounding ``$(...)`` already closes, where
    the delimiter line ends in ``)`` and the rest of the script parses normally.
    Appending a token that is a top-level syntax error tells the two apart: if
    bash still accepts the script, the token was swallowed as here-document
    content, so the open document really does run to end-of-file.
    """
    try:
        probe = subprocess.run(
            [bash, "-n"],
            input=script + "\n}\n",
            capture_output=True,
            text=True,
            # not the locale default: cp1252 on Windows rejects most of Unicode
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        # Cannot distinguish the two cases; keep the fail-closed behaviour.
        return True
    return probe.returncode == 0


def _bash_syntax_error(
    script: str, fallback: str | None, strict: bool = False
) -> str | None:
    """Ask bash itself whether ``script`` is syntactically valid.

    Tree-sitter error recovery may produce an incomplete tree for valid bash it
    does not fully model, so its error flag alone cannot distinguish "unsupported"
    from "broken". ``bash -n`` parses without executing anything and is the
    authority.

    Returns None when bash accepts the script, bash's own error message when it
    rejects it, and ``fallback`` when bash is unavailable. Bash is resolved
    the same way :class:`ShellSession` launches it (``util.bash_cmd``), so the split
    boundary validation also applies on Windows/Msys2-Git-Bash — otherwise the
    new splitter would be silently disabled on that supported path and lose
    stop-on-failure for extended-syntax scripts.

    Distinguishes "bash unavailable" (a platform property; the caller's
    ``fallback`` applies) from "bash present but the check failed"
    (OSError/timeout; with ``strict=True`` this raises instead of silently
    treating the script as validated).
    """
    bash = find_bash()
    if bash is None:
        return fallback
    try:
        # Pin the locale: the here-document diagnostic below is matched by its
        # English message text, which bash localizes through gettext under a
        # non-English LANG/LC_MESSAGES and would then never match. LANGUAGE is
        # pinned too: gettext ignores it under a C locale (verified on glibc),
        # but setting it makes the pin independent of that precedence rule.
        check_env = {**os.environ, "LC_ALL": "C", "LANG": "C", "LANGUAGE": "C"}
        result = subprocess.run(
            [bash, "-n"],
            input=script,
            capture_output=True,
            text=True,
            # not the locale default: cp1252 on Windows rejects most of Unicode
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            env=check_env,
        )
    except (OSError, subprocess.SubprocessError) as e:
        if strict:
            raise ValueError(
                f"Cannot validate shell syntax (bash -n check failed: {e}). "
                f"Please fix the syntax or use a different approach."
            ) from e
        return fallback
    if result.returncode == 0:
        # `bash -n` exits 0 for a here-document whose delimiter never appears,
        # warning only on stderr that the document is delimited by end-of-file.
        # In the persistent shell that open here-document swallows the appended
        # completion trailer into the user's target file and hangs until the
        # command timeout, so treat the warning as a syntax error rather than
        # sending the fragment to the shell (gptme/gptme#6152).
        if _HEREDOC_EOF_WARNING_RE.search(result.stderr) and _heredoc_swallows_trailer(
            bash, script, check_env
        ):
            message = re.sub(
                r"^\S*bash: ", "", result.stderr.strip(), flags=re.MULTILINE
            )
            return message or "bash -n accepted an unterminated here-document"
        return None
    # "/usr/bin/bash: line 2: syntax error ..." -> "line 2: syntax error ..."
    message = re.sub(r"^\S*bash: ", "", result.stderr.strip(), flags=re.MULTILINE)
    return message or fallback or "bash -n rejected the script without a diagnostic"


def _require_valid_bash(script: str) -> None:
    bash_error = _bash_syntax_error(script, fallback=None, strict=True)
    if bash_error is not None:
        raise ValueError(
            f"Shell syntax error: {bash_error}\n"
            f"Please fix the syntax or use a different approach."
        )


def split_commands(script: str) -> list[str]:
    """Split at top-level newlines, preserving Bash lists and original source.

    Tree-sitter spans include heredoc bodies and use byte offsets, so slicing
    UTF-8 source preserves quoted delimiters and non-ASCII text without rewrites.
    When tree-sitter cannot produce a clean tree, ``bash -n`` is the authority:
    actual syntax errors raise ValueError; valid-but-unparseable scripts are
    returned as a single command.
    """
    source = script.encode("utf-8")
    root = _parse_bash(source)
    if root.has_error:
        # strict=True: bash present but the check itself failed must not be
        # mistaken for "bash accepted the script" — fail closed instead of
        # sending a suspect script whole to the persistent shell.
        _require_valid_bash(script)
        return [script]

    commands: list[str] = []
    start: int | None = None
    end = 0
    after_comment = False
    for node in root.children:
        if node.type == "comment":
            after_comment = True
            continue
        # Semicolon/background lists stay together on the same logical line.
        # Newlines inside compound statements, pipelines, and heredocs are
        # already contained by their top-level node.
        gap = source[end : node.start_byte]
        if not after_comment:
            gap = gap.replace(b"\\\n", b"")
        if start is not None and b"\n" in gap:
            commands.append(source[start:end].decode("utf-8"))
            start = None
        if start is None:
            start = node.start_byte
        end = node.end_byte
        after_comment = False
    if start is not None:
        commands.append(source[start:end].decode("utf-8"))

    if len(commands) == 1:
        # An invalid eval payload cannot emit its completion marker.
        _require_valid_bash(commands[0])
        return commands

    # A clean tree is not proof of correct Bash boundaries. In particular,
    # tree-sitter can parse `time { ... }` as ordinary words, with no ERROR
    # node. Let Bash reject incomplete fragments before they reach the shell.
    # strict=True so a check failure (OSError/timeout) does not read as
    # "bash accepted the boundary" and run the script whole.
    if len(commands) > 1 and any(
        _bash_syntax_error(
            command, fallback="Cannot validate split boundary", strict=True
        )
        is not None
        for command in commands
    ):
        # A rejected fragment does not prove the script is broken — the splitter
        # may be the thing at fault on a grammar gap. But returning the script
        # unchanged would run its leading commands and only then hit bash's
        # syntax error, so give the whole script one more bash -n check: raise on
        # a genuine syntax error, otherwise keep the conservative single-command
        # return. `fallback=None` keeps the bash-unavailable case benign.
        _require_valid_bash(script)
        return [script]
    return commands
