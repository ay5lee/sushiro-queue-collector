from datetime import datetime, timedelta, timezone

import pytest

from predictor.labels import SnapshotPoint
from predictor.planner import (
    backtest_visit_planner,
    build_visit_profiles,
    compute_plan_confidence,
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


def test_compute_plan_confidence_levels():
    high = compute_plan_confidence(sample_days=7, spread_min=8.0, day_type_used="weekday")
    assert high["level"] == "high"
    assert high["score_pct"] >= 70

    med = compute_plan_confidence(sample_days=3, spread_min=20.0, day_type_used="weekend")
    assert med["level"] == "medium"

    low = compute_plan_confidence(sample_days=1, spread_min=40.0, day_type_used="weekend")
    assert low["level"] == "low"
    assert low["score_pct"] < 45


def test_backtest_visit_planner_on_held_out_day():
    def _make_saturday(year: int, month: int, day: int, wait_groups: int) -> list[SnapshotPoint]:
        pts: list[SnapshotPoint] = []
        for m in range(0, 150):
            called = 100 + m
            pts.append(
                SnapshotPoint(
                    store_id="43",
                    polled_at=_hk(year, month, day, 18, 0) + timedelta(minutes=m),
                    wait_minutes=wait_groups,
                    called_number=called,
                    waiting_group=wait_groups,
                    queue_number=called + wait_groups,
                    store_status="OPEN",
                )
            )
        return pts

    fit_pts = _make_saturday(2026, 11, 28, wait_groups=30)
    val_pts = _make_saturday(2026, 12, 5, wait_groups=32)
    recs = backtest_visit_planner(fit_pts, val_pts, target_step_minutes=30)
    assert len(recs) >= 2
    # Since fit had ~30m wait and val had ~32m wait, timing error should be tiny (~2-5m)
    assert all(r["abs_error_min"] <= 6.0 for r in recs)


def test_hk_holidays_and_holiday_eve_day_type():
    from datetime import date
    from predictor.planner import holiday_note_for

    # 2026-12-25 is Christmas Day (Friday) -> weekend ALL DAY (even at 12:30 lunch)
    xmas = date(2026, 12, 25)
    assert day_type_for(xmas.weekday(), parse_hhmm("12:30"), xmas) == "weekend"
    assert "Christmas Day" in (holiday_note_for(xmas, parse_hhmm("12:30")) or "")

    # 2026-12-24 is Christmas Eve (Thursday) -> weekday at lunch, weekend at dinner (>=17:00)
    xmas_eve = date(2026, 12, 24)
    assert day_type_for(xmas_eve.weekday(), parse_hhmm("12:30"), xmas_eve) == "weekday"
    assert day_type_for(xmas_eve.weekday(), parse_hhmm("19:00"), xmas_eve) == "weekend"
    assert "Eve of Christmas Day" in (holiday_note_for(xmas_eve, parse_hhmm("19:00")) or "")

    # Normal Thursday (2026-12-03) -> weekday all day
    normal_thu = date(2026, 12, 3)
    assert day_type_for(normal_thu.weekday(), parse_hhmm("19:00"), normal_thu) == "weekday"
    assert holiday_note_for(normal_thu, parse_hhmm("19:00")) is None


def test_same_day_surge_multiplier_detects_2x_surge():
    from datetime import date
    from predictor.planner import compute_same_day_surge_multiplier

    # Historical normal Tuesday (2026-11-24): 20m dinner wait
    hist_pts = [
        SnapshotPoint(
            "43",
            _hk(2026, 11, 24, 18, 0) + timedelta(minutes=m),
            wait_minutes=20,
            called_number=100 + m,
            waiting_group=20,
            queue_number=120 + m,
            store_status="OPEN",
        )
        for m in range(0, 120)
    ]
    profiles = build_visit_profiles(hist_pts)

    # Today (Wed 2026-12-02) has 2x surge: 45m wait!
    today_pts = [
        SnapshotPoint(
            "43",
            _hk(2026, 12, 2, 18, 0) + timedelta(minutes=m),
            wait_minutes=45,
            called_number=100 + m,
            waiting_group=45,
            queue_number=145 + m,
            store_status="OPEN",
        )
        for m in range(0, 90)
    ]
    mult, n_obs = compute_same_day_surge_multiplier(
        profiles,
        store_id="43",
        today_points=today_pts,
        today_date=date(2026, 12, 2),
        live_p50_min=45.0,
    )
    assert n_obs > 0
    assert mult >= 1.5


def test_plan_visit_anchors_to_live_wait_when_same_day():
    from predictor.planner import NUM_SLOTS, SLOT_START_MIN, SLOT_STEP_MIN

    # Historical weekend curve says 40m wait at 17:10..18:00
    hist = [40.0] * NUM_SLOTS
    profiles = {
        "slot_start_min": SLOT_START_MIN,
        "slot_step_min": SLOT_STEP_MIN,
        "num_slots": NUM_SLOTS,
        "stores": {
            "33": {
                "weekday": {"days": 5, "p20": hist, "p50": hist, "p80": hist, "counts": [50] * NUM_SLOTS},
                "weekend": {"days": 3, "p20": hist, "p50": hist, "p80": hist, "counts": [30] * NUM_SLOTS},
                "all": {"days": 8, "p20": hist, "p50": hist, "p80": hist, "counts": [80] * NUM_SLOTS},
            }
        },
    }
    # At 17:10 HKT, live wait is only 16m (13-21m). User wants to eat at 18:00.
    # Should NOT recommend 17:10 (already passed); should recommend ~17:30-17:40!
    plan = plan_visit(
        profiles,
        store_id="33",
        target_time_hhmm="18:00",
        weekday=4,
        surge_multiplier=1.49,
        now_minute=parse_hhmm("17:10"),
        live_quantiles=(13.0, 16.0, 21.0),
    )
    assert plan is not None
    rec = parse_hhmm(plan["recommended_ticket_time_hkt"])
    assert rec > parse_hhmm("17:10")
    assert parse_hhmm("17:20") <= rec <= parse_hhmm("17:45")


def test_visit_profiles_recency_weighting_favors_recent_days():
    # Old Tuesday (28 days ago): 15m wait; Recent Tuesday (today): 60m wait
    old_pts = [
        SnapshotPoint(
            "43",
            _hk(2026, 11, 3, 18, 0) + timedelta(minutes=m),
            wait_minutes=15,
            called_number=100 + m,
            waiting_group=15,
            queue_number=115 + m,
            store_status="OPEN",
        )
        for m in range(0, 120)
    ]
    new_pts = [
        SnapshotPoint(
            "43",
            _hk(2026, 12, 1, 18, 0) + timedelta(minutes=m),
            wait_minutes=60,
            called_number=100 + m,
            waiting_group=60,
            queue_number=160 + m,
            store_status="OPEN",
        )
        for m in range(0, 140)
    ]
    profiles = build_visit_profiles(old_pts + new_pts, recency_half_life_days=7.0)
    # 18:30 slot (index 32) should reflect the much higher recent wait (> 45m), not 15m
    p50_1830 = profiles["stores"]["43"]["weekday"]["p50"][32]
    assert p50_1830 >= 45.0




