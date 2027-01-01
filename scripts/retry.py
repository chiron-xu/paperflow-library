"""Bounded backoff for transient upstream failures."""

import os
import re
from datetime import UTC
from email.utils import parsedate_to_datetime
from math import isfinite
from time import monotonic, sleep, time

HTTP_BACKOFF = (5, 15, 30)
TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504})
MAX_DELAY = 60

# Actions gives the script a retry window with headroom before the job timeout.
_window = os.getenv("PAPERFLOW_RETRY_WINDOW_SECONDS", "").strip()
try:
    _deadline = monotonic() + int(_window) if _window else float("inf")
except (ValueError, OverflowError):
    _deadline = float("inf")


def retry_after_seconds(value: str | None) -> float:
    if not value:
        return 0
    value = value.strip()
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        seconds = float(value)
        return seconds if isfinite(seconds) else MAX_DELAY
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return max(0, date.timestamp() - time())
    except (ValueError, OverflowError, OSError):
        return 0


def has_retry_budget(min_seconds: float = 0) -> bool:
    """Return whether at least min_seconds remain inside the process retry window."""
    return monotonic() + max(0.0, min_seconds) < _deadline


def wait_before_retry(base_delay: float, retry_after: float = 0, *, max_delay: float = MAX_DELAY) -> bool:
    """Wait for another attempt if the process is still inside its retry window."""
    delay = min(max_delay, max(base_delay, retry_after))
    if monotonic() + delay >= _deadline:
        return False
    sleep(delay)
    return True
