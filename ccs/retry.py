"""Retry-with-backoff helper used by both HTTP clients.

We avoid pulling in tenacity to keep the dependency footprint small on Jetson.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int,
    initial_backoff_s: float,
    max_backoff_s: float = 30.0,
    retry_on: Iterable[type[BaseException]] = (Exception,),
    operation_name: str = "operation",
) -> T:
    """Call ``fn`` until success or ``max_attempts`` is exhausted.

    Uses exponential backoff with full jitter. Re-raises the last
    exception if all attempts fail.
    """
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except tuple(retry_on) as exc:
            last_exc = exc
            if attempt == max_attempts:
                logger.error(
                    "%s failed after %d attempts: %s",
                    operation_name,
                    attempt,
                    exc,
                )
                raise
            # Exponential backoff with full jitter
            backoff = min(initial_backoff_s * (2 ** (attempt - 1)), max_backoff_s)
            sleep_s = random.uniform(0.0, backoff)
            logger.warning(
                "%s attempt %d/%d failed (%s). Retrying in %.2fs.",
                operation_name,
                attempt,
                max_attempts,
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)
    # Should be unreachable
    assert last_exc is not None
    raise last_exc
