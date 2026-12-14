from datetime import datetime, timedelta, timezone

import pytest

from predictor.labels import (
    SnapshotPoint,
    build_store_day_labels,
    compute_error_metrics,
)


def _ts(minute: int) -> datetime:
    # 2026-11-28 12:00 HKT == 04:00 UTC
    return datetime(2026, 11, 28, 4, 0, tzinfo=timezone.utc) + timedelta(minutes=minute)


def test_build_labels_basic_and_drain_rate():
    # Called number advances by 1 ticket every 2 minutes:
    # t=0 -> called=100, t=2 -> 101, ..., t=30 -> 115
    points = [
        SnapshotPoint(
            store_id="34",
            polled_at=_ts(m),
            wait_minutes=10,
            called_number=100 + (m // 2),
            waiting_group=5,
            queue_number=100 + (m // 2) + 5,
        )
        for m in range(0, 31)
    ]

    labels, mono = build_store_day_labels(points)
    assert mono.drops == 0
    assert len(labels) == 31

    # At t=0: called=100, waiting_group=5 -> target=105, first reached at t=10
    first = labels[0]
    assert first.status == "ok"
    assert first.target_ticket == 105
    assert first.actual_wait_min == pytest.approx(10.0)
    assert first.drain_15m_rate is None  # no history yet

    # At t=16: called=108, target=113 (reached at t=26 -> 10 min wait).
    # Trailing 15m window [t=1..16]: called went 100 -> 108 over 15m (~0.533/min)
    mid = labels[16]
    assert mid.status == "ok"
    assert mid.actual_wait_min == pytest.approx(10.0)
    assert mid.drain_15m_rate is not None
    assert mid.drain_15m_wait_min == pytest.approx(5 / mid.drain_15m_rate)

    # At t=26: called=113, target=118 -> never reached (max is 115) -> censored
    late = labels[26]
    assert late.status == "censored"
    assert late.actual_wait_min is None


def test_build_labels_handles_called_number_dip_via_cummax():
    points = [
        SnapshotPoint("34", _ts(0), 5, called_number=50, waiting_group=2, queue_number=52),
        # Momentary display dip to 48
        SnapshotPoint("34", _ts(1), 5, called_number=48, waiting_group=2, queue_number=50),
        SnapshotPoint("34", _ts(4), 5, called_number=52, waiting_group=1, queue_number=53),
    ]
    labels, mono = build_store_day_labels(points)
    assert mono.drops == 1
    assert mono.max_drop == 2
    # At t=1, called_mono is still 50, so target is 52 -> called at t=4 (3 min)
    assert labels[1].called_mono == 50
    assert labels[1].target_ticket == 52
    assert labels[1].actual_wait_min == pytest.approx(3.0)


def test_build_labels_flags_gap_tainted():
    points = [
        SnapshotPoint("34", _ts(0), 10, called_number=10, waiting_group=5, queue_number=15),
        # 20-minute polling outage before ticket 15 is observed
        SnapshotPoint("34", _ts(20), 10, called_number=16, waiting_group=2, queue_number=18),
    ]
    labels, _ = build_store_day_labels(points, max_gap_minutes=5.0)
    assert labels[0].status == "gap_tainted"
    assert labels[0].actual_wait_min is None


def test_compute_error_metrics():
    metrics = compute_error_metrics([(10.0, 12.0), (20.0, 16.0), (15.0, 15.0)])
    assert metrics is not None
    assert metrics.n == 3
    assert metrics.mae == pytest.approx((2 + 4 + 0) / 3)
    assert metrics.median_ae == pytest.approx(2.0)
    assert metrics.bias == pytest.approx((-2 + 4 + 0) / 3)
