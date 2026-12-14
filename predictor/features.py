"""Leak-free feature engineering for live Sushiro wait-time / ticket ETA prediction.

Every feature at timestamp `t` uses ONLY observations at `<= t` within the same
(store_id, hk_date) session, so the exact same feature builder works both for:
  1. Offline training & chronological validation on historical Postgres snapshots
  2. Online live inference from the last ~60 minutes of snapshots for a store
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Sequence

from .hk_holidays import (
    is_hk_holiday_eve,
    is_hk_public_holiday,
    is_weekend_like,
)
from .labels import (
    SnapshotPoint,
    build_store_day_labels,
    to_hk,
)

# Ordered list of numeric feature names (store_id_idx is appended as categorical).
NUMERIC_FEATURES: tuple[str, ...] = (
    "waiting_group",
    "app_wait_min",
    "app_min_per_group",
    "called_mono",
    "reservation_active",
    "drain_rate_5m",
    "drain_rate_15m",
    "drain_rate_30m",
    "drain_rate_60m",
    "wg_delta_5m",
    "wg_delta_15m",
    "wg_delta_30m",
    "arrival_rate_15m",
    "arrival_rate_30m",
    "app_wait_delta_15m",
    "smoothed_drain_eta_30m",
    "hk_minute_of_day",
    "tod_sin",
    "tod_cos",
    "weekday",
    "is_weekend",
    "is_public_holiday",
    "is_holiday_eve",
)

ALL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + ("store_id_idx",)


@dataclass(frozen=True)
class FeatureRow:
    """One training/validation or live-inference feature vector."""

    store_id: str
    hk_date: str
    hk_hour: int
    hk_minute: int
    app_wait_min: float | None
    actual_wait_min: float | None  # None during live inference
    values: tuple[float, ...]  # matches NUMERIC_FEATURES order


def _lookback_index(
    times_sec: Sequence[float], idx: int, window_minutes: float
) -> int | None:
    """Return index of earliest point >= t_now - window_minutes, or None."""
    t_now = times_sec[idx]
    t_target = t_now - window_minutes * 60.0
    k = bisect_left(times_sec, t_target, 0, idx)
    if k >= idx:
        return None
    return k


def _trailing_rate(
    times_sec: Sequence[float],
    series: Sequence[int],
    idx: int,
    window_minutes: float,
    min_elapsed_minutes: float,
) -> float:
    k = _lookback_index(times_sec, idx, window_minutes)
    if k is None:
        return math.nan
    elapsed_min = (times_sec[idx] - times_sec[k]) / 60.0
    if elapsed_min < min_elapsed_minutes:
        return math.nan
    return (series[idx] - series[k]) / elapsed_min


def _trailing_delta(
    times_sec: Sequence[float],
    series: Sequence[float | None],
    idx: int,
    window_minutes: float,
    min_elapsed_minutes: float,
) -> float:
    cur = series[idx]
    if cur is None:
        return math.nan
    k = _lookback_index(times_sec, idx, window_minutes)
    if k is None:
        return math.nan
    elapsed_min = (times_sec[idx] - times_sec[k]) / 60.0
    if elapsed_min < min_elapsed_minutes:
        return math.nan
    prev = series[k]
    if prev is None:
        return math.nan
    return float(cur - prev)


def _smoothed_drain_eta(
    times_sec: Sequence[float],
    called_mono: Sequence[int],
    idx: int,
    waiting_group: int,
    window_minutes: float = 30.0,
    prior_tickets: float = 5.0,
    prior_minutes: float = 10.0,
) -> float:
    """Bayesian-smoothed Little's Law ETA (prior ~0.5 tickets/min).

    Unlike raw `waiting_group / drain_rate`, this never divides by zero or
    explodes when only 0-1 tickets were called in the trailing window.
    """
    k = _lookback_index(times_sec, idx, window_minutes)
    if k is None:
        delta = 0.0
        elapsed = 0.0
    else:
        elapsed = max(0.0, (times_sec[idx] - times_sec[k]) / 60.0)
        delta = max(0.0, float(called_mono[idx] - called_mono[k]))
    rate = (delta + prior_tickets) / (elapsed + prior_minutes)
    return waiting_group / rate


def build_feature_rows_for_store_day(
    points: Sequence[SnapshotPoint],
    *,
    max_gap_minutes: float = 5.0,
    include_unlabeled: bool = False,
) -> list[FeatureRow]:
    """Build leak-free feature rows for a single (store_id, hk_date) sequence.

    When `include_unlabeled=False` (training/eval), only rows with a valid
    ground-truth `actual_wait_min` (`status == "ok"`) are returned.
    When `include_unlabeled=True` (live inference), all rows with
    `waiting_group > 0` are returned with `actual_wait_min` as available/None.
    """
    valid = [p for p in points if p.called_number is not None]
    if not valid:
        return []

    ordered = sorted(valid, key=lambda p: p.polled_at)
    times_sec = [p.polled_at.timestamp() for p in ordered]

    called_mono: list[int] = []
    running_max = int(ordered[0].called_number)  # type: ignore[arg-type]
    for p in ordered:
        val = int(p.called_number)  # type: ignore[arg-type]
        if val > running_max:
            running_max = val
        called_mono.append(running_max)

    wg_series: list[float | None] = [
        float(p.waiting_group) if p.waiting_group is not None else None for p in ordered
    ]
    app_wait_series: list[float | None] = [
        float(p.wait_minutes) if p.wait_minutes is not None else None for p in ordered
    ]
    target_series: list[int] = [
        called_mono[i] + (ordered[i].waiting_group or 0) for i in range(len(ordered))
    ]

    # Map polled_at -> label from build_store_day_labels so labeling logic stays
    # single-sourced in predictor/labels.py.
    labels_by_ts: dict[float, float | None] = {}
    ok_ts: set[float] = set()
    if not include_unlabeled:
        labels, _ = build_store_day_labels(ordered, max_gap_minutes=max_gap_minutes)
        for lbl in labels:
            ts = lbl.polled_at.timestamp()
            if lbl.status == "ok" and lbl.actual_wait_min is not None:
                labels_by_ts[ts] = lbl.actual_wait_min
                ok_ts.add(ts)

    rows: list[FeatureRow] = []
    for i, pt in enumerate(ordered):
        wg = pt.waiting_group
        if wg is None or wg <= 0:
            continue
        ts = times_sec[i]
        if not include_unlabeled and ts not in ok_ts:
            continue

        hk_dt = to_hk(pt.polled_at)
        hk_d = hk_dt.date()
        hk_mod = hk_dt.hour * 60 + hk_dt.minute
        angle = 2.0 * math.pi * hk_mod / 1440.0
        weekday = hk_dt.weekday()
        is_weekend = 1.0 if is_weekend_like(hk_dt) else 0.0
        is_holiday = 1.0 if is_hk_public_holiday(hk_d) else 0.0
        is_eve = 1.0 if is_hk_holiday_eve(hk_d) else 0.0

        app_w = float(pt.wait_minutes) if pt.wait_minutes is not None else math.nan
        app_mpg = (app_w / wg) if (not math.isnan(app_w) and wg > 0) else math.nan

        values = (
            float(wg),
            app_w,
            app_mpg,
            float(called_mono[i]),
            float(pt.reservation_active),
            _trailing_rate(times_sec, called_mono, i, 5.0, min_elapsed_minutes=2.0),
            _trailing_rate(times_sec, called_mono, i, 15.0, min_elapsed_minutes=5.0),
            _trailing_rate(times_sec, called_mono, i, 30.0, min_elapsed_minutes=10.0),
            _trailing_rate(times_sec, called_mono, i, 60.0, min_elapsed_minutes=20.0),
            _trailing_delta(times_sec, wg_series, i, 5.0, min_elapsed_minutes=2.0),
            _trailing_delta(times_sec, wg_series, i, 15.0, min_elapsed_minutes=5.0),
            _trailing_delta(times_sec, wg_series, i, 30.0, min_elapsed_minutes=10.0),
            _trailing_rate(times_sec, target_series, i, 15.0, min_elapsed_minutes=5.0),
            _trailing_rate(times_sec, target_series, i, 30.0, min_elapsed_minutes=10.0),
            _trailing_delta(times_sec, app_wait_series, i, 15.0, min_elapsed_minutes=5.0),
            _smoothed_drain_eta(times_sec, called_mono, i, wg),
            float(hk_mod),
            math.sin(angle),
            math.cos(angle),
            float(weekday),
            is_weekend,
            is_holiday,
            is_eve,
        )

        rows.append(
            FeatureRow(
                store_id=pt.store_id,
                hk_date=hk_dt.strftime("%Y-%m-%d"),
                hk_hour=hk_dt.hour,
                hk_minute=hk_dt.minute,
                app_wait_min=float(pt.wait_minutes) if pt.wait_minutes is not None else None,
                actual_wait_min=labels_by_ts.get(ts),
                values=values,
            )
        )

    return rows


def build_feature_row_for_ticket(
    points: Sequence[SnapshotPoint],
    *,
    ticket_number: int,
) -> FeatureRow | None:
    """Build a single live-inference FeatureRow for a user holding `ticket_number`.

    Replaces `waiting_group` with `tickets_ahead = max(0, ticket_number - called_mono)`
    using the latest snapshot and trailing history from the same store-day.
    """
    valid = [p for p in points if p.called_number is not None]
    if not valid:
        return None
    ordered = sorted(valid, key=lambda p: p.polled_at)
    called_mono = max(int(p.called_number) for p in ordered)  # type: ignore[arg-type]
    tickets_ahead = max(0, ticket_number - called_mono)
    if tickets_ahead == 0:
        return None

    latest = ordered[-1]
    scaled_wait = latest.wait_minutes
    if (
        latest.wait_minutes is not None
        and latest.waiting_group is not None
        and latest.waiting_group > 0
    ):
        scaled_wait = round(latest.wait_minutes * (tickets_ahead / latest.waiting_group))

    patched = SnapshotPoint(
        store_id=latest.store_id,
        polled_at=latest.polled_at,
        wait_minutes=scaled_wait,
        called_number=latest.called_number,
        waiting_group=tickets_ahead,
        queue_number=called_mono + tickets_ahead,
        reservation_active=latest.reservation_active,
        store_status=latest.store_status,
    )
    rows = build_feature_rows_for_store_day(
        list(ordered[:-1]) + [patched], include_unlabeled=True
    )
    return rows[-1] if rows else None
