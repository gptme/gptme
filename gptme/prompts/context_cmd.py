import logging
import os
import subprocess
import time
from pathlib import Path

from ..message import len_tokens
from ..util.context import md_codeblock

logger = logging.getLogger(__name__)

# Maximum characters for context_cmd output to prevent context explosion
# ~100k chars ~ ~25k tokens, a reasonable safeguard for most context windows
CONTEXT_CMD_MAX_CHARS = 100_000
# Linux commonly limits one environment entry to 128 KiB. Keep headroom for
# the variable name and avoid making context generation fail to spawn.
CONTEXT_CMD_PROMPT_MAX_BYTES = 120_000


def _truncate_context_output(
    output: str, max_chars: int = CONTEXT_CMD_MAX_CHARS
) -> str:
    """Truncate context output if it exceeds max_chars, with a clear message."""
    if len(output) <= max_chars:
        return output

    # Keep the first portion of output with truncation notice
    truncated = output[:max_chars]
    # Find a good break point (newline) to avoid cutting mid-line
    # Use max(0, ...) to handle edge case where max_chars < 1000
    last_newline = truncated.rfind("\n", max(0, max_chars - 1000), max_chars)
    if last_newline > max(0, max_chars - 1000):
        truncated = truncated[:last_newline]

    original_chars = len(output)
    kept_chars = len(truncated)
    logger.warning(
        f"Context command output truncated: {original_chars:,} chars -> {kept_chars:,} chars "
        f"(limit: {max_chars:,}). Consider optimizing your context_cmd."
    )

    truncation_notice = (
        f"\n\n... [TRUNCATED: output was {original_chars:,} chars, "
        f"showing first {kept_chars:,} chars to prevent context overflow] ..."
    )
    return truncated + truncation_notice


CONTEXT_CMD_TIMEOUT = 60


def _as_text(output: str | bytes | None) -> str:
    """Partial output on ``TimeoutExpired`` can be raw bytes even in text mode."""
    if output is None:
        return ""
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output


def _context_error_block(cmd: str, stdout: str, stderr: str, header: str) -> str:
    """Render partial stdout plus an error header and stderr preview.

    The LLM sees what worked and what failed, so it can self-recover. Stdout is
    truncated to prevent context explosion; stderr is capped for safety.
    """
    output = _truncate_context_output(stdout)
    if output:
        output += "\n\n"
    output += f"## Context Generation Error ({header})"
    stderr_stripped = stderr.strip()
    if stderr_stripped:
        stderr_preview = stderr_stripped[:500]
        if len(stderr_stripped) > 500:
            stderr_preview += "\n... (truncated)"
        output += f"\n\n{stderr_preview}"
    return md_codeblock(cmd, output)


def get_project_context_cmd_output(
    cmd: str, workspace: Path, *, initial_prompt: str | None = None
) -> str | None:
    """Run a context command with the first user prompt in its environment.

    ``GPTME_PROMPT_INITIAL`` is intentionally an environment variable rather
    than shell interpolation, so commands can consume arbitrary prompt text.
    """
    from ..util import console

    # The command can contain "[/]", which Rich would reject as a closing tag.
    console.log(f"Using project context command: {cmd}", markup=False)
    try:
        start = time.time()
        env = os.environ.copy()
        if initial_prompt is None:
            env.pop("GPTME_PROMPT_INITIAL", None)
        else:
            prompt_bytes = initial_prompt.encode("utf-8")
            if len(prompt_bytes) > CONTEXT_CMD_PROMPT_MAX_BYTES:
                logger.warning(
                    "Initial prompt is too large for the context_cmd environment "
                    "(%d bytes; limit %d); omitting GPTME_PROMPT_INITIAL",
                    len(prompt_bytes),
                    CONTEXT_CMD_PROMPT_MAX_BYTES,
                )
                env.pop("GPTME_PROMPT_INITIAL", None)
            else:
                env["GPTME_PROMPT_INITIAL"] = initial_prompt
        # shell=True is intentional: `cmd` is a user-configured project context
        # command. The trust model is that the user controls `cmd` and is also
        # the threat model — no untrusted input should ever reach this path.
        result = subprocess.run(
            cmd,
            check=False,
            cwd=workspace,
            shell=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=CONTEXT_CMD_TIMEOUT,
            env=env,
        )
        duration = time.time() - start
        logger.log(
            logging.WARNING if duration > 10.0 else logging.DEBUG,
            f"Context command took {duration:.2f}s",
        )
        if result.returncode == 0:
            output = _truncate_context_output(result.stdout)
            length = len_tokens(output, "gpt-4")
            if length > 10000:
                logger.warning(
                    f"Context command '{cmd}' output is large: ~{length} tokens, consider optimizing."
                )
            return md_codeblock(cmd, output)
        logger.warning(f"Context command '{cmd}' exited with code {result.returncode}")
        return _context_error_block(
            cmd, result.stdout, result.stderr, f"exit {result.returncode}"
        )
    except subprocess.TimeoutExpired as e:
        # Keep the section so the LLM knows computed context is missing.
        logger.error(f"Context command '{cmd}' timed out after {e.timeout}s")
        return _context_error_block(
            cmd,
            _as_text(e.stdout),
            _as_text(e.stderr),
            f"timed out after {e.timeout:g}s",
        )
    except Exception as e:
        logger.error(f"Error running context command: {e}")
    return None
