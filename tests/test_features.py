import math
from datetime import datetime, timedelta, timezone

import pytest

from predictor.features import (
    NUMERIC_FEATURES,
    build_feature_row_for_ticket,
    build_feature_rows_for_store_day,
)
from predictor.labels import SnapshotPoint
from predictor.train import split_chronological, split_fit_cal_val


def _ts(day: int, minute: int) -> datetime:
    # day=24..30 Nov 2026, starting at 12:00 HKT (04:00 UTC)
    return datetime(2026, 11, day, 4, 0, tzinfo=timezone.utc) + timedelta(minutes=minute)


def test_features_have_zero_lookahead_leakage():
    base_points = [
        SnapshotPoint(
            store_id="43",
            polled_at=_ts(28, m),
            wait_minutes=30,
            called_number=50 + m,
            waiting_group=10,
            queue_number=60 + m,
            reservation_active=2,
        )
        for m in range(0, 40)
    ]
    # Perturb everything AFTER minute 20 (massive spike in called_number & wait)
    perturbed = list(base_points)
    for m in range(21, 40):
        perturbed[m] = SnapshotPoint(
            store_id="43",
            polled_at=_ts(28, m),
            wait_minutes=120,
            called_number=50 + m * 5,
            waiting_group=50,
            queue_number=100 + m * 5,
            reservation_active=99,
        )

    rows_base = build_feature_rows_for_store_day(base_points, include_unlabeled=True)
    rows_pert = build_feature_rows_for_store_day(perturbed, include_unlabeled=True)

    # Feature vector at minute 20 must be bit-for-bit identical despite future changes!
    assert len(rows_base[20].values) == len(NUMERIC_FEATURES)
    for a, b in zip(rows_base[20].values, rows_pert[20].values):
        if math.isnan(a):
            assert math.isnan(b)
        else:
            assert a == pytest.approx(b)


def test_smoothed_drain_eta_never_explodes_when_no_tickets_called():
    # Queue stalled: called_number stays at 10 for 20 minutes
    points = [
        SnapshotPoint(
            store_id="43",
            polled_at=_ts(28, m),
            wait_minutes=20,
            called_number=10,
            waiting_group=5,
            queue_number=15,
        )
        for m in range(0, 20)
    ]
    rows = build_feature_rows_for_store_day(points, include_unlabeled=True)
    eta_idx = NUMERIC_FEATURES.index("smoothed_drain_eta_30m")
    eta = rows[-1].values[eta_idx]
    assert math.isfinite(eta)
    assert 0.0 < eta < 100.0


def test_build_feature_row_for_ticket_scales_app_wait():
    points = [
        SnapshotPoint("43", _ts(28, m), 40, called_number=70 + m, waiting_group=20, queue_number=90 + m)
        for m in range(0, 15)
    ]
    # Latest called=84, waiting_group=20, app_wait=40. User holds ticket 89 (5 ahead).
    row = build_feature_row_for_ticket(points, ticket_number=89)
    assert row is not None
    wg_idx = NUMERIC_FEATURES.index("waiting_group")
    app_idx = NUMERIC_FEATURES.index("app_wait_min")
    assert row.values[wg_idx] == pytest.approx(5.0)
    # Proportionally scaled: 40 * (5 / 20) = 10
    assert row.values[app_idx] == pytest.approx(10.0)


def test_split_chronological_no_date_overlap():
    all_rows = []
    for day in range(24, 29):  # 5 distinct days
        pts = [
            SnapshotPoint("43", _ts(day, m), 10, called_number=10 + m, waiting_group=2, queue_number=12 + m)
            for m in range(0, 10)
        ]
        all_rows.extend(build_feature_rows_for_store_day(pts))

    train_rows, val_rows, train_dates, val_dates = split_chronological(all_rows, val_days=2)
    assert len(train_dates) == 3
    assert len(val_dates) == 2
    assert set(train_dates).isdisjoint(set(val_dates))
    assert max(train_dates) < min(val_dates)
    assert all(r.hk_date in set(val_dates) for r in val_rows)
    assert all(r.hk_date in set(train_dates) for r in train_rows)


def test_split_fit_cal_val_strict_order():
    all_rows = []
    for day in range(24, 31):  # 7 distinct days
        pts = [
            SnapshotPoint("43", _ts(day, m), 10, called_number=10 + m, waiting_group=2, queue_number=12 + m)
            for m in range(0, 10)
        ]
        all_rows.extend(build_feature_rows_for_store_day(pts))

    fit_r, cal_r, val_r, fit_d, cal_d, val_d = split_fit_cal_val(
        all_rows, cal_days=2, val_days=2
    )
    assert len(fit_d) == 3
    assert len(cal_d) == 2
    assert len(val_d) == 2
    assert max(fit_d) < min(cal_d)
    assert max(cal_d) < min(val_d)
    assert len(fit_r) + len(cal_r) + len(val_r) == len(all_rows)

