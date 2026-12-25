"""Concurrency limiter for parallel subagents.

Provides a module-level semaphore that caps the number of concurrently running
subagents. The limit is resolved at first use from (highest to lowest priority):

1. ``GPTME_SUBAGENT_MAX_CONCURRENT`` environment variable
2. ``[subagent] max_concurrent`` in ``gptme.toml``
3. ``GPTME_DELEGATE`` (the ``--delegate`` cap, after its memory clamp);
   a project ``max_concurrent`` is a ceiling on it, not a replacement
4. ``min(8, os.cpu_count() or 2)`` safe default (mirrors Claude Code's ``min(16, cores-2)``)
"""

import logging
import os
import threading

logger = logging.getLogger(__name__)

_slot_sem: threading.BoundedSemaphore | None = None
_slot_sem_lock = threading.Lock()


def _max_concurrent() -> int:
    """Resolve max concurrent subagents: env > config (bounding delegate) > delegate > cpu default."""
    env_val = os.environ.get("GPTME_SUBAGENT_MAX_CONCURRENT")
    if env_val:
        try:
            val = int(env_val)
            if val < 1:
                raise ValueError(f"must be >= 1, got {val}")
            return val
        except ValueError as e:
            logger.warning(
                f"Ignoring invalid GPTME_SUBAGENT_MAX_CONCURRENT={env_val!r}: {e}"
            )
    from gptme.util.delegate import configured_delegate

    try:
        from gptme.config import get_config

        project = get_config().project
        if project is not None:
            mc = project.subagent.max_concurrent
            if mc is not None:
                # The config dataclass does not type-check: a float reaches
                # BoundedSemaphore and never blocks (1.5 -> unlimited), and a
                # string raises TypeError below, which was swallowed silently.
                if not isinstance(mc, int) or isinstance(mc, bool) or mc < 1:
                    logger.warning(
                        f"Ignoring invalid [subagent] max_concurrent={mc!r}: "
                        "must be an integer >= 1"
                    )
                else:
                    delegate = configured_delegate()
                    return mc if delegate is None else min(mc, delegate)
    except Exception:
        pass
    # Delegation cap: below an explicit env var, and bounded by a project cap above.
    delegate = configured_delegate()
    if delegate is not None:
        return delegate
    return min(8, os.cpu_count() or 2)


def get_slot_sem() -> threading.BoundedSemaphore:
    """Return the global concurrency semaphore, initializing lazily on first call."""
    global _slot_sem
    with _slot_sem_lock:
        if _slot_sem is None:
            _slot_sem = threading.BoundedSemaphore(_max_concurrent())
        return _slot_sem


def _reset_slot_sem(max_concurrent: int | None = None) -> None:
    """Reset the semaphore (for testing only)."""
    global _slot_sem
    if max_concurrent is not None and max_concurrent < 1:
        raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
    with _slot_sem_lock:
        _slot_sem = (
            threading.BoundedSemaphore(max_concurrent)
            if max_concurrent is not None
            else None
        )
