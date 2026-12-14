"""Ground-truth wait-time label construction and baseline estimators.

Pure Python (stdlib only) so it can run inside the lean collector container
or any local Python 3.12 environment without extra ML dependencies.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Iterable, Sequence

HK_TZ = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class SnapshotPoint:
    """Minimal snapshot fields needed for label building & baseline evaluation."""

    store_id: str
    polled_at: datetime
    wait_minutes: int | None
    called_number: int | None
    waiting_group: int | None
    queue_number: int | None
    reservation_active: int = 0
    store_status: str | None = None


@dataclass(frozen=True)
class LabeledSnapshot:
    """A walk-in queue snapshot annotated with realized wait & baseline estimates."""

    store_id: str
    hk_date: str
    polled_at: datetime
    hk_hour: int
    hk_minute: int
    weekday: int  # 0=Mon .. 6=Sun
    called_number: int
    called_mono: int
    waiting_group: int
    target_ticket: int
    app_wait_min: int | None
    actual_wait_min: float | None
    status: str  # "ok", "censored", "gap_tainted"
    called_at: datetime | None
    drain_15m_rate: float | None  # tickets/min
    drain_30m_rate: float | None  # tickets/min
    drain_15m_wait_min: float | None
    drain_30m_wait_min: float | None
    reservation_active: int
    store_status: str | None


@dataclass(frozen=True)
class MonotonicityStats:
    drops: int
    max_drop: int
    total_transitions: int


@dataclass(frozen=True)
class ErrorMetrics:
    n: int
    mae: float
    rmse: float
    median_ae: float
    p90_ae: float
    bias: float  # mean(pred - actual); negative = underestimates wait


def to_hk(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(HK_TZ)


def time_bucket(hk_hour: int, hk_minute: int) -> str:
    mins = hk_hour * 60 + hk_minute
    if mins < 11 * 60 + 30:
        return "1_open (<=11:30)"
    if mins < 14 * 60 + 30:
        return "2_lunch (11:30-14:30)"
    if mins < 17 * 60 + 30:
        return "3_afternoon (14:30-17:30)"
    if mins < 21 * 60:
        return "4_dinner (17:30-21:00)"
    return "5_late (21:00+)"


def wait_bucket(actual_wait_min: float) -> str:
    if actual_wait_min < 15.0:
        return "0-15m"
    if actual_wait_min < 30.0:
        return "15-30m"
    if actual_wait_min < 60.0:
        return "30-60m"
    return "60m+"


def _rolling_drain_rate(
    times_sec: Sequence[float],
    called_mono: Sequence[int],
    idx: int,
    window_minutes: float,
    min_elapsed_minutes: float = 5.0,
) -> float | None:
    """Estimate walk-in ticket call rate (tickets/min) over the trailing window."""
    t_now = times_sec[idx]
    t_target = t_now - window_minutes * 60.0
    k = bisect_left(times_sec, t_target, 0, idx)
    if k >= idx:
        return None
    elapsed_min = (t_now - times_sec[k]) / 60.0
    if elapsed_min < min_elapsed_minutes:
        return None
    delta = called_mono[idx] - called_mono[k]
    if delta <= 0:
        return None
    return delta / elapsed_min


def build_store_day_labels(
    points: Sequence[SnapshotPoint],
    *,
    max_gap_minutes: float = 5.0,
    max_reasonable_wait_minutes: float = 240.0,
) -> tuple[list[LabeledSnapshot], MonotonicityStats]:
    """Build realized wait-time labels for a single (store_id, hk_date) series.

    Expects points for one store on one HK calendar day (unsorted is fine).
    For each point with `called_number` and `waiting_group > 0`:
      - target_ticket = called_number + waiting_group (or queue_number if set)
      - find earliest j >= i where cummax(called_number)[j] >= target_ticket
      - actual_wait_min = (polled_at[j] - polled_at[i]) in minutes
    """
    valid = [p for p in points if p.called_number is not None]
    if not valid:
        return [], MonotonicityStats(drops=0, max_drop=0, total_transitions=0)

    ordered = sorted(valid, key=lambda p: p.polled_at)
    n = len(ordered)

    times_sec = [p.polled_at.timestamp() for p in ordered]
    called_raw = [int(p.called_number) for p in ordered]  # type: ignore[arg-type]

    # Build monotonic cummax called_number and track raw dips.
    called_mono: list[int] = []
    running_max = called_raw[0]
    drops = 0
    max_drop = 0
    for idx, val in enumerate(called_raw):
        if idx > 0 and val < called_raw[idx - 1]:
            drops += 1
            max_drop = max(max_drop, called_raw[idx - 1] - val)
        if val > running_max:
            running_max = val
        called_mono.append(running_max)

    mono_stats = MonotonicityStats(
        drops=drops,
        max_drop=max_drop,
        total_transitions=max(0, n - 1),
    )

    labels: list[LabeledSnapshot] = []
    max_gap_sec = max_gap_minutes * 60.0

    for i, pt in enumerate(ordered):
        wg = pt.waiting_group
        if wg is None or wg <= 0:
            continue

        # Prefer called_mono + waiting_group so a momentary raw dip doesn't
        # produce a target ticket already in the past.
        target_ticket = called_mono[i] + wg

        j = bisect_left(called_mono, target_ticket, lo=i)
        hk_dt = to_hk(pt.polled_at)

        drain_15 = _rolling_drain_rate(times_sec, called_mono, i, window_minutes=15.0)
        drain_30 = _rolling_drain_rate(times_sec, called_mono, i, window_minutes=30.0)
        est_15 = (wg / drain_15) if drain_15 else None
        est_30 = (wg / drain_30) if drain_30 else None

        if j >= n:
            status = "censored"
            actual_wait = None
            called_at = None
        else:
            # Check if the interval immediately preceding the call had a large
            # polling outage, which would artificially inflate actual_wait_min.
            prev_gap = (times_sec[j] - times_sec[j - 1]) if j > i else 0.0
            wait_min = (times_sec[j] - times_sec[i]) / 60.0
            if prev_gap > max_gap_sec or wait_min > max_reasonable_wait_minutes:
                status = "gap_tainted"
                actual_wait = None
                called_at = ordered[j].polled_at
            else:
                status = "ok"
                actual_wait = wait_min
                called_at = ordered[j].polled_at

        labels.append(
            LabeledSnapshot(
                store_id=pt.store_id,
                hk_date=hk_dt.strftime("%Y-%m-%d"),
                polled_at=pt.polled_at,
                hk_hour=hk_dt.hour,
                hk_minute=hk_dt.minute,
                weekday=hk_dt.weekday(),
                called_number=called_raw[i],
                called_mono=called_mono[i],
                waiting_group=wg,
                target_ticket=target_ticket,
                app_wait_min=pt.wait_minutes,
                actual_wait_min=actual_wait,
                status=status,
                called_at=called_at,
                drain_15m_rate=drain_15,
                drain_30m_rate=drain_30,
                drain_15m_wait_min=est_15,
                drain_30m_wait_min=est_30,
                reservation_active=pt.reservation_active,
                store_status=pt.store_status,
            )
        )

    return labels, mono_stats


def compute_error_metrics(
    pairs: Iterable[tuple[float, float]],
) -> ErrorMetrics | None:
    """Compute MAE, RMSE, median AE, P90 AE, and bias from (pred, actual) pairs."""
    data = list(pairs)
    if not data:
        return None
    errors = [pred - actual for pred, actual in data]
    abs_errors = sorted(abs(e) for e in errors)
    n = len(data)
    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)
    med_ae = float(median(abs_errors))
    p90_idx = min(n - 1, int(math.floor(0.90 * (n - 1))))
    p90_ae = abs_errors[p90_idx]
    bias = sum(errors) / n
    return ErrorMetrics(
        n=n,
        mae=mae,
        rmse=rmse,
        median_ae=med_ae,
        p90_ae=p90_ae,
        bias=bias,
    )
