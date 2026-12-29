"""Unified retry & circuit-breaker utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, TypeVar

from .errors import LearningNotesError, TransientError
from .logging_utils import EventLogger

T = TypeVar("T")


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_sec: float = 3.0
    backoff_factor: float = 2.0
    max_delay_sec: float = 30.0

    @classmethod
    def from_dict(cls, data: dict | None) -> "RetryPolicy":
        if not data:
            return cls()
        return cls(
            max_attempts=max(1, int(data.get("max_attempts", 3))),
            base_delay_sec=float(data.get("base_delay_sec", 3.0)),
            backoff_factor=float(data.get("backoff_factor", 2.0)),
            max_delay_sec=float(data.get("max_delay_sec", 30.0)),
        )


def run_with_retry(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    operation: str = "operation",
    logger: EventLogger | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute ``fn`` with exponential backoff ONLY for retryable errors.

    ``FallbackError`` and ``ConfigOrAuthError`` immediately propagate without
    wasting retries (circuit-breaker behavior).
    """
    cfg = policy or RetryPolicy()
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except LearningNotesError as exc:
            if not exc.retryable or attempt >= cfg.max_attempts:
                if logger:
                    logger.emit(
                        "error",
                        operation,
                        f"{operation} failed (attempt {attempt}/{cfg.max_attempts}): {exc}",
                        code=exc.code,
                        retryable=exc.retryable,
                        fallbackable=exc.fallbackable,
                    )
                raise
            delay = min(
                cfg.base_delay_sec * (cfg.backoff_factor ** (attempt - 1)),
                cfg.max_delay_sec,
            )
            if logger:
                logger.emit(
                    "warn",
                    operation,
                    f"{operation} transient error (attempt {attempt}/{cfg.max_attempts}), retrying in {delay:.1f}s",
                    error=str(exc),
                    delay_sec=delay,
                )
            sleep_fn(delay)
        except (TimeoutError, ConnectionError, OSError) as exc:
            wrapped = TransientError(f"{operation}: {exc}")
            if attempt >= cfg.max_attempts:
                raise wrapped from exc
            delay = min(
                cfg.base_delay_sec * (cfg.backoff_factor ** (attempt - 1)),
                cfg.max_delay_sec,
            )
            if logger:
                logger.emit(
                    "warn",
                    operation,
                    f"{operation} OS/network error (attempt {attempt}/{cfg.max_attempts}), retrying in {delay:.1f}s",
                    error=str(exc),
                    delay_sec=delay,
                )
            sleep_fn(delay)
