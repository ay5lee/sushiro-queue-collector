from datetime import datetime, timedelta, timezone

import pytest

from predictor.labels import SnapshotPoint
from predictor.planner import (
    build_visit_profiles,
    day_type_for,
    parse_hhmm,
    plan_visit,
)


def _hk(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    # Convert HKT to UTC
    return datetime(year, month, day, hour, minute, tzinfo=timezone(timedelta(hours=8))).astimezone(
        timezone.utc
    )


def test_day_type_for_friday_split():
    assert day_type_for(4, parse_hhmm("12:30")) == "weekday"
    assert day_type_for(4, parse_hhmm("17:00")) == "weekend"
    assert day_type_for(4, parse_hhmm("19:00")) == "weekend"
    assert day_type_for(5, parse_hhmm("12:30")) == "weekend"
    assert day_type_for(1, parse_hhmm("19:30")) == "weekday"


def test_visit_planner_inverts_dinner_wait_and_respects_zero_wait_afternoon():
    # Build 2 synthetic Saturdays (2026-11-28, 2026-12-05) for store "43":
    # - 15:00..16:30: waiting_group = 0 (off-peak, 0 min wait)
    # - 18:00..20:30: steady 1 ticket/min call rate with waiting_group = 45
    #   -> realized wait is ~45 min!
    points: list[SnapshotPoint] = []
    for day in (28,):
        # Off-peak afternoon: 0 wait
        for m in range(0, 90, 2):
            points.append(
                SnapshotPoint(
                    store_id="43",
                    polled_at=_hk(2026, 11, day, 15, 0) + timedelta(minutes=m),
                    wait_minutes=0,
                    called_number=50,
                    waiting_group=0,
                    queue_number=50,
                    store_status="OPEN",
                )
            )
        # Dinner rush: 1 ticket/min, 45 groups waiting -> 45 min actual wait
        for m in range(0, 150):
            called = 100 + m
            points.append(
                SnapshotPoint(
                    store_id="43",
                    polled_at=_hk(2026, 11, day, 18, 0) + timedelta(minutes=m),
                    wait_minutes=60,
                    called_number=called,
                    waiting_group=45,
                    queue_number=called + 45,
                    store_status="OPEN",
                )
            )

    profiles = build_visit_profiles(points)
    assert "43" in profiles["stores"]

    # Off-peak 15:30 on Saturday -> should recommend taking a ticket at ~15:30 (0m wait)
    offpeak = plan_visit(profiles, store_id="43", target_time_hhmm="15:30", weekday=5)
    assert offpeak is not None
    assert offpeak["expected_wait"]["p50_min"] <= 2.0
    assert offpeak["recommended_ticket_time_hkt"] == "15:30"

    # Dinner 19:30 on Saturday -> with ~45m wait at 18:45, should recommend ~18:45
    dinner = plan_visit(profiles, store_id="43", target_time_hhmm="19:30", weekday=5)
    assert dinner is not None
    assert dinner["day_type_used"] == "weekend"
    assert dinner["expected_wait"]["p50_min"] == pytest.approx(45.0, abs=3.0)
    rec_min = parse_hhmm(dinner["recommended_ticket_time_hkt"])
    assert abs(rec_min - parse_hhmm("18:45")) <= 5
    assert len(dinner["daily_curve"]) > 10


def test_visit_planner_unknown_store_returns_none():
    profiles = build_visit_profiles([])
    assert plan_visit(profiles, store_id="999", target_time_hhmm="19:30", weekday=5) is None
