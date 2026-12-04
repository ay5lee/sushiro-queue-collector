from datetime import datetime, timezone

from predictor.labels import SnapshotPoint
from predictor.serve import (
    build_prediction_payload,
    format_eta_hkt,
    resolve_store_hours_info,
)

STORE = {
    "store_id": "43",
    "name_en": "Whampoa Fashion World",
    "name_zh": "黃埔時尚坊店",
    "region": "九龍",
}


def _utc(hour: int, minute: int) -> datetime:
    # 11:00 UTC == 19:00 HKT
    return datetime(2026, 12, 4, hour, minute, tzinfo=timezone.utc)


def test_format_eta_hkt():
    # 11:00 UTC = 19:00 HKT -> +25m = 19:25
    assert format_eta_hkt(_utc(11, 0), 25.0) == "19:25"


def test_payload_walkin_waiting():
    snap = SnapshotPoint(
        store_id="43",
        polled_at=_utc(11, 0),
        wait_minutes=40,
        called_number=90,
        waiting_group=15,
        queue_number=105,
        store_status="OPEN",
    )
    out = build_prediction_payload(
        store=STORE,
        latest=snap,
        called_mono=90,
        ticket=None,
        quantiles=(14.2, 20.5, 27.8),
        now_utc=_utc(11, 1),
        model_ready=True,
    )
    assert out["mode"] == "walkin"
    assert out["state"] == "waiting"
    assert out["snapshot_age_sec"] == 60
    assert out["app_wait_min"] == 40
    assert out["prediction"]["p50_min"] == 20.5
    assert out["prediction"]["eta_p50_hkt"] == "19:20"


def test_payload_ticket_waiting_and_already_called():
    snap = SnapshotPoint(
        store_id="43",
        polled_at=_utc(11, 0),
        wait_minutes=40,
        called_number=90,
        waiting_group=15,
        queue_number=105,
        store_status="OPEN",
    )
    waiting = build_prediction_payload(
        store=STORE,
        latest=snap,
        called_mono=90,
        ticket=100,
        quantiles=(9.0, 13.0, 18.0),
        now_utc=_utc(11, 0),
        model_ready=True,
    )
    assert waiting["mode"] == "ticket"
    assert waiting["state"] == "waiting"
    assert waiting["tickets_ahead"] == 10
    assert waiting["prediction"]["eta_p50_hkt"] == "19:13"

    called = build_prediction_payload(
        store=STORE,
        latest=snap,
        called_mono=90,
        ticket=88,
        quantiles=None,
        now_utc=_utc(11, 0),
        model_ready=True,
    )
    assert called["state"] == "already_called"
    assert called["tickets_ahead"] == 0
    assert called["prediction"]["p50_min"] == 0.0


def test_payload_no_wait_and_no_data():
    empty_snap = SnapshotPoint(
        store_id="43",
        polled_at=_utc(11, 0),
        wait_minutes=0,
        called_number=None,
        waiting_group=0,
        queue_number=None,
    )
    no_wait = build_prediction_payload(
        store=STORE,
        latest=empty_snap,
        called_mono=None,
        ticket=None,
        quantiles=None,
        now_utc=_utc(11, 0),
        model_ready=True,
    )
    assert no_wait["state"] == "no_wait"
    assert no_wait["prediction"]["p50_min"] == 0.0

    no_data = build_prediction_payload(
        store=STORE,
        latest=None,
        called_mono=None,
        ticket=None,
        quantiles=None,
        now_utc=_utc(11, 0),
        model_ready=True,
    )
    assert no_data["state"] == "no_recent_data"
    assert no_data["prediction"] is None


def test_resolve_store_hours_info():
    # 2026-12-04 is Friday; 11:00 UTC == 19:00 HKT (open), 14:15 UTC == 22:15 HKT
    open_info = resolve_store_hours_info("43", _utc(11, 0))
    assert open_info["label"] == "10:30–22:00"
    assert open_info["is_open_now"] is True

    closed_default = resolve_store_hours_info("43", _utc(14, 15))
    assert closed_default["is_open_now"] is False

    # With Fri/Sat late-close override to 22:30, 22:15 HKT on Friday is still open
    open_fri = resolve_store_hours_info(
        "43",
        _utc(14, 15),
        overrides={"43": {"open": "10:30", "close": "22:00", "close_fri_sat": "22:30"}},
    )
    assert open_fri["label"] == "10:30–22:30"
    assert open_fri["is_open_now"] is True

