from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from scripts.retry import has_retry_budget, retry_after_seconds, wait_before_retry


@pytest.mark.parametrize(("header", "delay"), [
    (None, 15), ("nonsense", 15), ("-10", 15), ("1", 15), (" 23 ", 23), ("18.5", 18.5),
    ("1800", 60), ("9" * 500, 60),
])
def test_numeric_retry_after_uses_backoff_floor_and_caps_wait(header, delay, retry_sleeps):
    wait_before_retry(15, retry_after_seconds(header))
    assert retry_sleeps == [delay]


def test_overlong_numeric_retry_after_parses_to_finite_cap():
    assert retry_after_seconds("9" * 500) == 60


def test_http_date_retry_after_including_past_and_far_future(monkeypatch, retry_sleeps):
    now = datetime(2026, 12, 31, tzinfo=UTC)
    monkeypatch.setattr("scripts.retry.time", now.timestamp)
    for seconds in (25, -10, 3600):
        date = format_datetime(now + timedelta(seconds=seconds), usegmt=True)
        wait_before_retry(5, retry_after_seconds(date))
    assert retry_sleeps == [25, 5, 60]


def test_retry_window_prevents_wait_past_deadline(monkeypatch, retry_sleeps):
    times = iter([100, 110, 115])
    monkeypatch.setattr("scripts.retry.monotonic", lambda: next(times))
    monkeypatch.setattr("scripts.retry._deadline", 120)
    assert not wait_before_retry(5, 25)
    assert wait_before_retry(5)
    assert not wait_before_retry(5)
    assert retry_sleeps == [5]


def test_has_retry_budget_checks_remaining_window(monkeypatch):
    times = iter([100, 110, 115])
    monkeypatch.setattr("scripts.retry.monotonic", lambda: next(times))
    monkeypatch.setattr("scripts.retry._deadline", 120)
    assert has_retry_budget(15)
    assert not has_retry_budget(10)
    assert has_retry_budget(0)
