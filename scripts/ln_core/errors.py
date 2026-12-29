"""Categorized exception hierarchy for unified retry & fallback control.

Every error carries a machine-readable ``code`` and an optional
``suggested_action`` so both the CLI JSON output and an orchestrating Agent
know whether to retry, switch to the next fallback provider, or ask the user.
"""

from __future__ import annotations

from typing import Any


class LearningNotesError(Exception):
    """Base error for all learning-notes layers."""

    code: str = "LN_ERROR"
    retryable: bool = False
    fallbackable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        suggested_action: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.suggested_action = suggested_action
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "code": self.code,
            "type": self.__class__.__name__,
            "message": str(self),
            "retryable": self.retryable,
            "fallbackable": self.fallbackable,
        }
        if self.suggested_action:
            data["suggested_action"] = self.suggested_action
        if self.details:
            data["details"] = self.details
        return data


class TransientError(LearningNotesError):
    """Temporary network/process glitch — safe to retry with backoff."""

    code = "TRANSIENT_ERROR"
    retryable = True
    fallbackable = True


class FallbackError(LearningNotesError):
    """Deterministic provider failure (e.g. HTTP 412 anti-bot, no subtitle, OOM).

    Must NOT be retried on the same provider; immediately circuit-break to the
    next adapter/engine in the chain.
    """

    code = "FALLBACK_REQUIRED"
    retryable = False
    fallbackable = True


class ConfigOrAuthError(LearningNotesError):
    """Missing credentials, invalid config, or disconnected local bridge.

    Must fail fast and report actionable remediation steps to the user/Agent.
    """

    code = "CONFIG_OR_AUTH_ERROR"
    retryable = False
    fallbackable = False


class GateFailedError(LearningNotesError):
    """Quality/language/structure gate failed with structured diagnostics."""

    code = "GATE_FAILED"
    retryable = False
    fallbackable = False


class UnsupportedSourceError(LearningNotesError):
    """No registered SourceAdapter can handle the given input reference."""

    code = "UNSUPPORTED_SOURCE"
    retryable = False
    fallbackable = False
