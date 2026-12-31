"""Client-side degeneration guard for streamed LLM responses.

Detects repetitive output in OpenAI-compatible streams and raises
``DegenerationDetected`` so the caller can abort or retry on another
subprovider.
"""

from __future__ import annotations

import logging
import re
from collections import deque

logger = logging.getLogger(__name__)

_ENV_DEGEN_THRESHOLD = "GPTME_DEGENERATION_THRESHOLD"
_ENV_DEGEN_RETRY = "GPTME_DEGENERATION_RETRY"
_DEGEN_THRESHOLD_DEFAULT = 0.85
# n-gram length (chars). ~32 chars ≈ 8 tokens at 4 chars/token.
_DEGEN_NGRAM = 32
# Rolling window size (chars) over which the repetition score is computed.
_DEGEN_WINDOW = 2000
# Number of consecutive above-threshold checks before tripping the guard.
_DEGEN_TRIP_COUNT = 3
# Minimum chars of non-code content to accumulate before checking.
_DEGEN_MIN_CONTENT = 400
# Chars of new non-code content between each check.
_DEGEN_CHECK_INTERVAL = 200
# Fenced code is scored separately (legit code such as tables or repeated test
# cases is repetitive) so it needs a stricter bar to trip.  Runaway output
# inside a fence -- e.g. one ``cat file`` command repeated thousands of times
# in an unclosed block -- scores ~0.97+, while real code stays far below.
_DEGEN_CODE_THRESHOLD_MIN = 0.95
# ...and fenced code must also have streamed this many chars before it is
# scored at all: a few hundred identical lines can be legitimate, thousands
# are a loop.
_DEGEN_CODE_MIN_CONTENT = 8000
# Max chars withheld while a clean retry is still possible.  Bounds the buffer
# and keeps output flowing for responses that never accumulate enough non-code
# text to disarm (e.g. code-only replies); once flushed, a later trip aborts
# rather than retries, so abandoned output is still never appended.
_DEGEN_WITHHOLD_MAX = 8192


class DegenerationDetected(RuntimeError):
    """Raised when repetition invalidates a streamed response."""

    def __init__(self, provider: str | None, score: float) -> None:
        self.degenerate_provider = provider
        self.score = score
        super().__init__(
            f"Degeneration detected (score={score:.2f}, provider={provider!r})"
        )


class _RepetitionDetector:
    """Sliding-window n-gram repetition detector for streamed text.

    Tracks the fraction of repeated n-gram positions in the last
    ``window`` characters of accumulated *non-code* content.  The guard
    trips when the score stays above ``threshold`` for ``trip_count``
    consecutive checks.

    Fenced code blocks are tracked across chunk boundaries (a fence split
    between two chunks is still recognized) and scored in a separate window
    against a stricter threshold, so legitimately repetitive code (tables,
    test cases) does not trip the guard but a runaway loop inside a fence
    (or an unclosed one) still does.  The scored buffers are bounded to
    ``window`` characters, so the detector does not retain or re-join the
    whole stream.
    """

    def __init__(
        self,
        *,
        threshold: float = _DEGEN_THRESHOLD_DEFAULT,
        ngram: int = _DEGEN_NGRAM,
        window: int = _DEGEN_WINDOW,
        trip_count: int = _DEGEN_TRIP_COUNT,
        min_content: int = _DEGEN_MIN_CONTENT,
        check_interval: int = _DEGEN_CHECK_INTERVAL,
        code_min_content: int = _DEGEN_CODE_MIN_CONTENT,
    ) -> None:
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")
        self._threshold = threshold
        self._ngram = ngram
        self._window = window
        self.trip_count = trip_count
        self._min_content = min_content
        self._check_interval = check_interval

        # Rolling window over non-code text only, bounded to `window` chars.
        self._clean_chunks: deque[str] = deque()
        self._window_len = 0  # chars currently held in _clean_chunks
        self._clean_len = 0  # non-code chars accumulated (lifetime)
        self._since_check = 0  # non-code chars since last check

        # Separate rolling window over fenced-code text.
        self._code_min_content = code_min_content
        self._code_threshold = max(threshold, _DEGEN_CODE_THRESHOLD_MIN)
        self._code_chunks: deque[str] = deque()
        self._code_window_len = 0
        self._code_len = 0
        self._code_since_check = 0
        self._code_consecutive = 0

        # Code-fence tracking (``` fences only), carried across chunks so a
        # fence split between two chunks is still recognized.
        self._in_code = False
        self._line_carry = ""
        self._carry_counted_len = 0
        # True while the next text continues a line whose start was already
        # flushed, so it must not be read as the start of a (fence) line.
        self._mid_line = False
        self._fence_re = re.compile(r"^[ \t]*```")

        self._consecutive = 0
        self.checks_performed = 0
        self.tripped = False
        self.score: float = 0.0

    # ------------------------------------------------------------------
    def feed(self, text: str) -> bool:
        """Feed a new chunk of streamed text.

        Returns True when the degeneration guard trips (first time only).
        Subsequent calls are no-ops after tripping.
        """
        if self.tripped or not text:
            return self.tripped

        self._ingest(text)

        # A single large chunk may span multiple check intervals; loop until
        # we've consumed all pending intervals (or the guard trips).
        while (
            self._clean_len >= self._min_content
            and self._since_check >= self._check_interval
        ):
            self._since_check -= self._check_interval
            self.checks_performed += 1
            self.score = self._compute_score(self._clean_chunks)

            if self.score >= self._threshold:
                self._consecutive += 1
            else:
                self._consecutive = 0

            if self._consecutive >= self.trip_count:
                self.tripped = True
                return True

        while (
            self._code_len >= max(self._min_content, self._code_min_content)
            and self._code_since_check >= self._check_interval
        ):
            self._code_since_check -= self._check_interval
            self.checks_performed += 1
            code_score = self._compute_score(self._code_chunks)

            if code_score >= self._code_threshold:
                self._code_consecutive += 1
                self.score = max(self.score, code_score)
            else:
                self._code_consecutive = 0

            if self._code_consecutive >= self.trip_count:
                self.tripped = True
                self.score = code_score
                return True

        return self.tripped

    # ------------------------------------------------------------------
    def _ingest(self, text: str) -> None:
        """Split ``text`` into lines and append its non-code content.

        Incomplete trailing lines are carried into the next chunk so a fence
        marker that straddles a chunk boundary is still detected.  The carried
        fragment is counted provisionally and rolled back when it completes, so
        a stream that never sends a final newline is still scored.
        """
        # Roll back the provisional fragment from the scored window.  Its
        # lifetime/check counters stay monotonic because the bytes were already
        # streamed and any checks they triggered must not run a second time.
        previous_carry_len = self._carry_counted_len
        if previous_carry_len:
            self._drop_buffer_tail(previous_carry_len)
            self._carry_counted_len = 0

        continuation = self._mid_line
        self._mid_line = False
        combined = self._line_carry + text
        self._line_carry = ""
        chunk_lines = combined.splitlines(keepends=True)
        if chunk_lines and not chunk_lines[-1].endswith(("\n", "\r")):
            self._line_carry = chunk_lines.pop()
        if continuation and not chunk_lines:
            # Still inside the line whose start was flushed earlier.
            self._mid_line = True

        for idx, line in enumerate(chunk_lines):
            stripped = line.rstrip("\r\n")
            # The first line of a continuation began in an earlier chunk, so
            # backticks at its start are line content, not a fence.
            is_fence = not (continuation and idx == 0) and bool(
                self._fence_re.match(stripped)
            )
            if is_fence:
                self._in_code = not self._in_code
            if self._in_code and line and not is_fence:
                self._append_code(line)
            elif not self._in_code and line:
                self._append_buffer(line, count_from=previous_carry_len)
            previous_carry_len = 0

        # Count the trailing fragment provisionally (fence lines are excluded
        # once the state has flipped).
        if self._line_carry and not self._in_code:
            self._append_buffer(self._line_carry, count_from=previous_carry_len)
            self._carry_counted_len = len(self._line_carry)
        elif self._line_carry and len(self._line_carry) > self._window:
            # A newline-free run inside a fence would otherwise never be
            # scored (and the carry would grow without bound).  A line this
            # long cannot be a fence marker, so flush it into the code window.
            self._append_code(self._line_carry)
            self._line_carry = ""
            self._mid_line = True

    # ------------------------------------------------------------------
    def _append_buffer(self, text: str, *, count_from: int = 0) -> None:
        """Append non-code text, counting only the not-yet-seen suffix."""
        self._clean_chunks.append(text)
        self._window_len += len(text)
        new_len = max(len(text) - count_from, 0)
        self._clean_len += new_len
        self._since_check += new_len
        # Trim the window from the front.  A chunk larger than the window is
        # partially kept (its tail) rather than evicted whole: otherwise a
        # single long newline-free line would empty the window and hide
        # repetition behind a score of 0.
        while self._window_len > self._window and self._clean_chunks:
            head = self._clean_chunks[0]
            drop = self._window_len - self._window
            if drop >= len(head):
                self._clean_chunks.popleft()
                self._window_len -= len(head)
            else:
                self._clean_chunks[0] = head[drop:]
                self._window_len -= drop

    # ------------------------------------------------------------------
    def _append_code(self, text: str) -> None:
        """Append fenced-code text to its own bounded rolling window."""
        self._code_chunks.append(text)
        self._code_window_len += len(text)
        # Only chars past the scoring gate drive the check cadence; otherwise
        # the pre-gate backlog would fire a burst of back-to-back checks on
        # one unchanged window and defeat the consecutive-checks hysteresis.
        gate = max(self._min_content, self._code_min_content)
        before = self._code_len
        self._code_len += len(text)
        self._code_since_check += max(self._code_len - max(before, gate), 0)
        while self._code_window_len > self._window and self._code_chunks:
            head = self._code_chunks[0]
            drop = self._code_window_len - self._window
            if drop >= len(head):
                self._code_chunks.popleft()
                self._code_window_len -= len(head)
            else:
                self._code_chunks[0] = head[drop:]
                self._code_window_len -= drop

    # ------------------------------------------------------------------
    def _drop_buffer_tail(self, count: int) -> None:
        """Remove ``count`` chars from the tail of the scored buffer."""
        while count > 0 and self._clean_chunks:
            last = self._clean_chunks[-1]
            if len(last) <= count:
                self._clean_chunks.pop()
                self._window_len -= len(last)
                count -= len(last)
            else:
                self._clean_chunks[-1] = last[:-count]
                self._window_len -= count
                count = 0

    def _compute_score(self, chunks: deque[str]) -> float:
        """Return the fraction of repeated n-gram positions in the window.

        0.0 = no repetition; 1.0 = every position is a duplicate.
        """
        # Rolling window from the tail of the accumulated chunks.
        buf = "".join(chunks)
        window = buf[-self._window :]

        n = self._ngram
        total = len(window) - n + 1
        if total <= 0:
            return 0.0

        seen: set[str] = set()
        repeated = 0
        for i in range(total):
            ng = window[i : i + n]
            if ng in seen:
                repeated += 1
            else:
                seen.add(ng)

        return repeated / total


def _degeneration_threshold() -> float | None:
    """Return the configured threshold, or None when the guard is disabled.

    The value must be a finite float in (0, 1]; anything else (including
    ``nan``, infinities, negatives, or a value above 1) is rejected in favour
    of the default rather than silently disabling or over-arming the guard.
    """
    from ..config import get_config

    value = get_config().get_env(_ENV_DEGEN_THRESHOLD)
    if value is None:
        return _DEGEN_THRESHOLD_DEFAULT  # on by default
    value = value.strip().lower()
    if value in {"0", "false", "off", "no", "disabled"}:
        return None
    try:
        parsed = float(value)
    except ValueError:
        parsed = None
    if parsed is None or not (0.0 < parsed <= 1.0):
        logger.warning(
            "%s=%r is not a finite threshold in (0, 1]; using default %.2f",
            _ENV_DEGEN_THRESHOLD,
            value,
            _DEGEN_THRESHOLD_DEFAULT,
        )
        return _DEGEN_THRESHOLD_DEFAULT
    return parsed


def _degeneration_retry_enabled() -> bool:
    """Whether a detected degeneration may retry on another subprovider.

    Off by default.  A same-turn retry is only safe when nothing has been
    handed to the caller yet — otherwise the retry's output is appended to
    abandoned text the caller has already accumulated.  Enabling this makes
    the stream withhold its prefix until the guard has had its earliest chance
    to trip, so an early trip can be discarded cleanly; a trip that happens
    after the prefix is flushed aborts the stream without a retry.
    """
    from ..config import get_config

    return (get_config().get_env(_ENV_DEGEN_RETRY) or "").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
        "enabled",
    }
