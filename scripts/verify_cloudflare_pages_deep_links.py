#!/usr/bin/env python3
from __future__ import annotations

import argparse
import http.client
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from collections.abc import Callable


def load_spa_redirect_sources(redirects_path: Path) -> list[str]:
    sources: list[str] = []
    for raw_line in redirects_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        source, destination, status = line.split()
        if destination == "/" and status == "200":
            sources.append(source)
    if not sources:
        raise ValueError(f"no SPA redirect rules found in {redirects_path}")
    return sources


def probe_path_for_redirect_source(source: str) -> str:
    if source.endswith("/*"):
        return f"{source[:-1]}deep-link-smoke"
    if "*" in source:
        return source.replace("*", "deep-link-smoke")
    return source


def probe_deep_link(url: str, timeout: float) -> tuple[str | None, bool]:
    """Probe one URL; return (failure message or None, whether it may be transient)."""
    request = Request(
        url,
        headers={"User-Agent": "gptme-webui-deep-link-smoke/1.0"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            status = response.getcode()
            content_type = response.headers.get("Content-Type", "")
    except HTTPError as exc:
        # 5xx right after `pages deploy` is edge propagation, not a missing rule.
        return f"HTTP {exc.code}", exc.code >= 500
    except URLError as exc:
        return str(exc.reason), True
    except (OSError, http.client.HTTPException) as exc:
        # urlopen only wraps request errors in URLError; a header read timeout
        # or a dropped connection surfaces as a bare TimeoutError / OSError /
        # RemoteDisconnected.
        return f"{type(exc).__name__}: {exc}", True

    if status != 200 or "text/html" not in content_type.lower():
        return f"expected 200 text/html, got {status} {content_type!r}", False
    return None, False


def verify_deep_links(
    base_url: str,
    redirects_path: Path,
    timeout: float,
    attempts: int = 4,
    retry_delay: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    if attempts < 1:
        raise ValueError(f"attempts must be >= 1, got {attempts}")
    if not math.isfinite(retry_delay) or retry_delay < 0:
        raise ValueError(f"retry_delay must be finite and >= 0, got {retry_delay}")
    failures: list[str] = []
    sources = load_spa_redirect_sources(redirects_path)
    probe_paths = sorted({probe_path_for_redirect_source(source) for source in sources})
    normalized_base = base_url.rstrip("/")

    for probe_path in probe_paths:
        url = f"{normalized_base}{probe_path}"
        delay = retry_delay
        for attempt in range(1, attempts + 1):
            failure, transient = probe_deep_link(url, timeout)
            if failure is None:
                break
            if not transient or attempt == attempts:
                suffix = f" (after {attempt} attempts)" if attempt > 1 else ""
                failures.append(f"{probe_path}: {failure}{suffix}")
                break
            print(
                f"RETRY {probe_path}: {failure}; attempt {attempt}/{attempts}, "
                f"waiting {delay:g}s",
                file=sys.stderr,
            )
            sleep(delay)
            delay *= 2

    return failures


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def _nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {value}")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify that deployed Cloudflare Pages SPA deep links work."
    )
    parser.add_argument(
        "--redirects-path",
        type=Path,
        required=True,
        help="Path to the deployed _redirects file to derive probe routes from.",
    )
    parser.add_argument(
        "--base-url",
        default="https://chat.gptme.org",
        help="Base URL to probe. Defaults to the production hosted webui.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--attempts",
        type=_positive_int,
        default=4,
        help="Attempts per route when it returns 5xx or a network error.",
    )
    parser.add_argument(
        "--retry-delay",
        type=_nonnegative_float,
        default=5.0,
        help="Seconds before the first retry; doubles after each retry.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    failures = verify_deep_links(
        args.base_url,
        args.redirects_path,
        args.timeout,
        attempts=args.attempts,
        retry_delay=args.retry_delay,
    )
    if failures:
        for failure in failures:
            print(f"FAIL {failure}", file=sys.stderr)
        return 1

    sources = load_spa_redirect_sources(args.redirects_path)
    probe_paths = sorted({probe_path_for_redirect_source(source) for source in sources})
    print(f"Verified {len(probe_paths)} deep links against {args.base_url}")
    for probe_path in probe_paths:
        print(f"OK   {probe_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
