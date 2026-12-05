"""Step 4: Live Wait-Time & Ticket ETA Prediction Service (FastAPI).

Serves live P20 / P50 / P80 wait-time predictions and ticket-holder ETAs from
the latest Postgres `queue_snapshots`, with automatic startup training (when no
model exists yet) and nightly 03:00 HKT retraining + hot-reload.

Run locally:
  DATABASE_URL=postgresql://... uvicorn predictor.serve:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .features import (
    ALL_FEATURES,
    FeatureRow,
    build_feature_row_for_ticket,
    build_feature_rows_for_store_day,
)
from .labels import HK_TZ, SnapshotPoint, to_hk
from .planner import (
    DAY_NAME_TO_WEEKDAY,
    compute_same_day_surge_multiplier,
    parse_hhmm,
    plan_visit,
)
from .train import _load_dotenv_database_url, predict_quantiles, train_production_bundle
from .weather import HKOWeatherCache

logger = logging.getLogger("predictor.serve")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


def format_eta_hkt(base_dt: datetime, minutes: float) -> str:
    """Format `base_dt + minutes` as HH:MM HKT."""
    eta = to_hk(base_dt) + timedelta(minutes=minutes)
    return eta.strftime("%H:%M")


def resolve_store_hours_info(
    store_id: str,
    now_utc: datetime,
    *,
    default_open: str = "10:30",
    default_close: str = "22:00",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute HK store opening hours & live open/closed status."""
    ov = (overrides or {}).get(str(store_id))
    open_s = default_open
    close_s = default_close
    fri_sat_s: str | None = None
    if isinstance(ov, dict):
        if isinstance(ov.get("open"), str):
            open_s = ov["open"]
        if isinstance(ov.get("close"), str):
            close_s = ov["close"]
        if isinstance(ov.get("close_fri_sat"), str):
            fri_sat_s = ov["close_fri_sat"]

    local = to_hk(now_utc)
    eff_close_s = fri_sat_s if (local.weekday() in (4, 5) and fri_sat_s) else close_s
    now_min = local.hour * 60 + local.minute
    try:
        open_min = parse_hhmm(open_s)
        close_min = parse_hhmm(eff_close_s)
        is_open = open_min <= now_min < close_min
    except ValueError:
        is_open = True

    return {
        "open": open_s,
        "close": eff_close_s,
        "label": f"{open_s}–{eff_close_s}",
        "is_open_now": is_open,
    }


def build_prediction_payload(
    *,
    store: dict[str, Any],
    latest: SnapshotPoint | None,
    called_mono: int | None,
    ticket: int | None,
    quantiles: tuple[float, float, float] | None,
    now_utc: datetime,
    model_ready: bool,
    hours: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the JSON response for a single store or ticket prediction."""
    base: dict[str, Any] = {
        "store_id": store["store_id"],
        "name_en": store.get("name_en"),
        "name_zh": store.get("name_zh"),
        "region": store.get("region"),
        "latitude": store.get("latitude"),
        "longitude": store.get("longitude"),
        "hours": hours,
        "model_ready": model_ready,
    }
    if latest is None:
        return {
            **base,
            "state": "no_recent_data",
            "polled_at_hkt": None,
            "snapshot_age_sec": None,
            "called_number": None,
            "waiting_group": None,
            "app_wait_min": None,
            "prediction": None,
        }

    age_sec = max(0, int((now_utc - latest.polled_at).total_seconds()))
    polled_hkt = to_hk(latest.polled_at).strftime("%Y-%m-%d %H:%M:%S HKT")
    effective_called = called_mono if called_mono is not None else latest.called_number

    common = {
        **base,
        "polled_at_hkt": polled_hkt,
        "snapshot_age_sec": age_sec,
        "called_number": effective_called,
        "waiting_group": latest.waiting_group,
        "app_wait_min": latest.wait_minutes,
        "store_status": latest.store_status,
    }

    # Ticket-holder mode
    if ticket is not None:
        if effective_called is None:
            return {
                **common,
                "mode": "ticket",
                "ticket": ticket,
                "state": "no_active_queue",
                "tickets_ahead": None,
                "prediction": None,
            }
        tickets_ahead = ticket - effective_called
        if tickets_ahead <= 0:
            return {
                **common,
                "mode": "ticket",
                "ticket": ticket,
                "state": "already_called",
                "tickets_ahead": 0,
                "prediction": {
                    "p20_min": 0.0,
                    "p50_min": 0.0,
                    "p80_min": 0.0,
                    "eta_p20_hkt": format_eta_hkt(latest.polled_at, 0.0),
                    "eta_p50_hkt": format_eta_hkt(latest.polled_at, 0.0),
                    "eta_p80_hkt": format_eta_hkt(latest.polled_at, 0.0),
                },
            }
        if quantiles is None:
            return {
                **common,
                "mode": "ticket",
                "ticket": ticket,
                "state": "model_not_ready",
                "tickets_ahead": tickets_ahead,
                "prediction": None,
            }
        p20, p50, p80 = quantiles
        return {
            **common,
            "mode": "ticket",
            "ticket": ticket,
            "state": "waiting",
            "tickets_ahead": tickets_ahead,
            "prediction": {
                "p20_min": round(p20, 1),
                "p50_min": round(p50, 1),
                "p80_min": round(p80, 1),
                "eta_p20_hkt": format_eta_hkt(latest.polled_at, p20),
                "eta_p50_hkt": format_eta_hkt(latest.polled_at, p50),
                "eta_p80_hkt": format_eta_hkt(latest.polled_at, p80),
            },
        }

    # Walk-in ("join now") mode
    wg = latest.waiting_group
    if wg is None or wg <= 0:
        return {
            **common,
            "mode": "walkin",
            "state": "no_wait",
            "prediction": {
                "p20_min": 0.0,
                "p50_min": 0.0,
                "p80_min": 0.0,
                "eta_p20_hkt": format_eta_hkt(latest.polled_at, 0.0),
                "eta_p50_hkt": format_eta_hkt(latest.polled_at, 0.0),
                "eta_p80_hkt": format_eta_hkt(latest.polled_at, 0.0),
            },
        }

    if quantiles is None:
        return {
            **common,
            "mode": "walkin",
            "state": "model_not_ready",
            "prediction": None,
        }

    p20, p50, p80 = quantiles
    return {
        **common,
        "mode": "walkin",
        "state": "waiting",
        "prediction": {
            "p20_min": round(p20, 1),
            "p50_min": round(p50, 1),
            "p80_min": round(p80, 1),
            "eta_p20_hkt": format_eta_hkt(latest.polled_at, p20),
            "eta_p50_hkt": format_eta_hkt(latest.polled_at, p50),
            "eta_p80_hkt": format_eta_hkt(latest.polled_at, p80),
        },
    }


def _score_feature_row(
    bundle: dict[str, Any], row: FeatureRow
) -> tuple[float, float, float]:
    import numpy as np

    store_to_idx: dict[str, int] = bundle["store_to_idx"]
    X = np.empty((1, len(ALL_FEATURES)), dtype=np.float32)
    X[0, :-1] = row.values
    X[0, -1] = float(store_to_idx[row.store_id]) if row.store_id in store_to_idx else np.nan
    wg = np.array([float(row.values[0])], dtype=np.float32)
    p20, p50, p80 = predict_quantiles(bundle, X, wg)
    return float(p20[0]), float(p50[0]), float(p80[0])


def _fetch_recent_store_points(
    pool: Any, *, store_id: str | None = None, lookback_minutes: int = 90
) -> dict[str, list[SnapshotPoint]]:
    """Fetch recent non-error snapshots from today (HKT) for live inference."""
    now_hk = datetime.now(HK_TZ)
    day_start_hk = now_hk.replace(hour=0, minute=0, second=0, microsecond=0)
    cutoff = max(day_start_hk, now_hk - timedelta(minutes=lookback_minutes))

    where = "WHERE error IS NULL AND polled_at >= %(cutoff)s"
    params: dict[str, Any] = {"cutoff": cutoff}
    if store_id is not None:
        where += " AND store_id = %(store_id)s"
        params["store_id"] = store_id

    with pool.connection() as conn:
        rows = conn.execute(
            f"""
            SELECT
                store_id,
                polled_at,
                wait_minutes,
                called_number,
                queue_number,
                CASE
                    WHEN COALESCE(
                        raw_json->'derived'->>'waiting_group',
                        raw_json->'storelist'->>'waitingGroup'
                    ) ~ '^-?[0-9]+$'
                    THEN COALESCE(
                        raw_json->'derived'->>'waiting_group',
                        raw_json->'storelist'->>'waitingGroup'
                    )::int
                    ELSE NULL
                END AS waiting_group,
                raw_json->'storelist'->>'storeStatus' AS store_status,
                (
                    CASE WHEN jsonb_typeof(raw_json->'groupqueues'->'reservationQueue') = 'array'
                         THEN jsonb_array_length(raw_json->'groupqueues'->'reservationQueue') ELSE 0 END
                  + CASE WHEN jsonb_typeof(raw_json->'groupqueues'->'reservationCounterQueue') = 'array'
                         THEN jsonb_array_length(raw_json->'groupqueues'->'reservationCounterQueue') ELSE 0 END
                  + CASE WHEN jsonb_typeof(raw_json->'groupqueues'->'reservationBoothQueue') = 'array'
                         THEN jsonb_array_length(raw_json->'groupqueues'->'reservationBoothQueue') ELSE 0 END
                ) AS reservation_active
            FROM queue_snapshots
            {where}
            ORDER BY store_id, polled_at
            """,
            params,
        ).fetchall()

    grouped: dict[str, list[SnapshotPoint]] = defaultdict(list)
    for r in rows:
        grouped[r["store_id"]].append(
            SnapshotPoint(
                store_id=r["store_id"],
                polled_at=r["polled_at"],
                wait_minutes=r["wait_minutes"],
                called_number=r["called_number"],
                waiting_group=r["waiting_group"],
                queue_number=r["queue_number"],
                reservation_active=int(r["reservation_active"] or 0),
                store_status=r["store_status"],
            )
        )
    return grouped


def _fetch_active_stores(pool: Any) -> list[dict[str, Any]]:
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT store_id, name_en, name_zh, region, latitude, longitude
            FROM stores
            WHERE is_active = true
            ORDER BY store_id
            """
        ).fetchall()
    return [dict(r) for r in rows]


class PredictorState:
    def __init__(self) -> None:
        self.db_url: str = (
            os.environ.get("DATABASE_URL")
            or _load_dotenv_database_url()
            or "postgresql://sushiro:sushiro@db:5432/sushiro_queue"
        )
        self.model_path: Path = Path(
            os.environ.get("MODEL_PATH", "models/wait_model.joblib")
        )
        self.retrain_hour_hk: int = int(os.environ.get("RETRAIN_HOUR_HK", "3"))
        self.lookback_days: int = int(os.environ.get("TRAIN_LOOKBACK_DAYS", "60"))
        self.retrain_enabled: bool = os.environ.get("RETRAIN_ENABLED", "1").lower() in {
            "1",
            "true",
            "yes",
        }
        self.pool: Any = None
        self.bundle: dict[str, Any] | None = None
        self.is_training: bool = False
        self.last_train_error: str | None = None
        self._last_retrain_date_hk: str | None = None
        self._train_lock = asyncio.Lock()
        self.default_open_time: str = os.environ.get("DEFAULT_OPEN_TIME", "10:30")
        self.default_close_time: str = os.environ.get("DEFAULT_CLOSE_TIME", "22:00")
        raw_hours = os.environ.get("STORE_HOURS_JSON", "").strip()
        try:
            parsed_ov = json.loads(raw_hours) if raw_hours else {}
            self.store_hours_overrides: dict[str, Any] = (
                parsed_ov if isinstance(parsed_ov, dict) else {}
            )
        except ValueError:
            self.store_hours_overrides = {}
        self.weather = HKOWeatherCache()

    async def retrain_now(self, reason: str) -> None:
        async with self._train_lock:
            self.is_training = True
            self.last_train_error = None
            logger.info("Starting model training (reason=%s, lookback_days=%d)", reason, self.lookback_days)
            try:
                bundle = await asyncio.to_thread(
                    train_production_bundle,
                    self.db_url,
                    output_path=self.model_path,
                    days=self.lookback_days,
                    cal_days=2,
                )
                self.bundle = bundle
                self._last_retrain_date_hk = datetime.now(HK_TZ).strftime("%Y-%m-%d")
                logger.info(
                    "Model trained & loaded (rows=%s, stores=%d, cal=%s)",
                    bundle.get("train_rows"),
                    len(bundle.get("store_to_idx", {})),
                    bundle.get("cal_metrics"),
                )
            except Exception as exc:  # noqa: BLE001
                self.last_train_error = str(exc)
                logger.exception("Model training failed: %s", exc)
            finally:
                self.is_training = False


state = PredictorState()


async def _nightly_retrain_loop() -> None:
    while True:
        await asyncio.sleep(300)
        if not state.retrain_enabled:
            continue
        now_hk = datetime.now(HK_TZ)
        today_hk = now_hk.strftime("%Y-%m-%d")
        if (
            now_hk.hour == state.retrain_hour_hk
            and state._last_retrain_date_hk != today_hk
            and not state.is_training
        ):
            await state.retrain_now(reason="nightly_schedule")


def create_app() -> Any:
    import joblib
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.pool = ConnectionPool(
            conninfo=state.db_url,
            min_size=1,
            max_size=5,
            kwargs={"row_factory": dict_row, "autocommit": True},
            open=True,
        )
        if state.model_path.exists():
            try:
                loaded = joblib.load(state.model_path)
                if (
                    int(loaded.get("version", 0)) >= 4
                    and "visit_profiles" in loaded
                    and list(loaded.get("feature_names") or []) == list(ALL_FEATURES)
                ):
                    state.bundle = loaded
                    logger.info("Loaded model bundle from %s", state.model_path)
                else:
                    logger.info(
                        "Found older/incompatible model bundle (version=%s); retraining in background",
                        loaded.get("version"),
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load %s (%s); will retrain", state.model_path, exc)

        bg_tasks: list[asyncio.Task[Any]] = []
        if state.bundle is None:
            bg_tasks.append(asyncio.create_task(state.retrain_now(reason="cold_start_or_upgrade")))
        if state.retrain_enabled:
            bg_tasks.append(asyncio.create_task(_nightly_retrain_loop()))

        try:
            yield
        finally:
            for t in bg_tasks:
                t.cancel()
            if state.pool is not None:
                state.pool.close()

    app = FastAPI(
        title="HK Sushiro Wait-Time Predictor",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        b = state.bundle
        return {
            "status": "ok" if b is not None else ("training" if state.is_training else "degraded"),
            "is_training": state.is_training,
            "last_train_error": state.last_train_error,
            "model_version": b.get("version") if b else None,
            "trained_at": b.get("trained_at") if b else None,
            "fit_dates": b.get("fit_dates") if b else None,
            "cal_dates": b.get("cal_dates") if b else None,
            "store_count": len(b.get("store_to_idx", {})) if b else 0,
            "cal_metrics": b.get("cal_metrics") if b else None,
        }

    @app.post("/retrain")
    async def trigger_retrain() -> dict[str, Any]:
        if state.is_training:
            return {"status": "already_training"}
        asyncio.create_task(state.retrain_now(reason="manual_api"))
        return {"status": "started"}

    @app.get("/stores")
    def list_stores_with_predictions() -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        stores = _fetch_active_stores(state.pool)
        recent_by_store = _fetch_recent_store_points(state.pool, lookback_minutes=90)
        bundle = state.bundle

        results: list[dict[str, Any]] = []
        for s in stores:
            pts = recent_by_store.get(s["store_id"], [])
            latest = pts[-1] if pts else None
            valid_called = [int(p.called_number) for p in pts if p.called_number is not None]
            called_mono = max(valid_called) if valid_called else None

            quantiles = None
            if bundle is not None and latest is not None and (latest.waiting_group or 0) > 0:
                feat_rows = build_feature_rows_for_store_day(pts, include_unlabeled=True)
                if feat_rows:
                    quantiles = _score_feature_row(bundle, feat_rows[-1])

            results.append(
                build_prediction_payload(
                    store=s,
                    latest=latest,
                    called_mono=called_mono,
                    ticket=None,
                    quantiles=quantiles,
                    now_utc=now_utc,
                    model_ready=bundle is not None,
                    hours=resolve_store_hours_info(
                        s["store_id"],
                        now_utc,
                        default_open=state.default_open_time,
                        default_close=state.default_close_time,
                        overrides=state.store_hours_overrides,
                    ),
                )
            )

        results.sort(
            key=lambda r: (
                r.get("waiting_group") is None,
                -(r.get("waiting_group") or 0),
                r["store_id"],
            )
        )
        weather_obj = state.weather.get()
        return {
            "generated_at_hkt": to_hk(now_utc).strftime("%Y-%m-%d %H:%M:%S HKT"),
            "hk_date": to_hk(now_utc).strftime("%Y-%m-%d"),
            "model_ready": bundle is not None,
            "model_version": bundle.get("version") if bundle else None,
            "cal_metrics": bundle.get("cal_metrics") if bundle else None,
            "weather": weather_obj.to_dict() if weather_obj else None,
            "stores": results,
        }

    @app.get("/metrics")
    def metrics_history() -> dict[str, Any]:
        history_path = state.model_path.parent / "metrics_history.jsonl"
        entries: list[dict[str, Any]] = []
        if history_path.exists():
            for line in history_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    continue
        return {
            "count": len(entries),
            "latest": entries[-1] if entries else None,
            "history": entries[-60:],
        }

    static_dir = Path(__file__).resolve().parent / "static"

    def _serve_png(filename: str) -> Any:
        from fastapi.responses import Response

        path = static_dir / filename
        if not path.exists():
            raise HTTPException(status_code=404, detail="Icon not found")
        return Response(
            content=path.read_bytes(),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/manifest.json")
    def pwa_manifest() -> dict[str, Any]:
        return {
            "name": "HK Sushiro Wait Predictor",
            "short_name": "Sushiro Wait",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0f172a",
            "theme_color": "#0f172a",
            "icons": [
                {
                    "src": "/icon-192.png",
                    "sizes": "192x192",
                    "type": "image/png",
                    "purpose": "any maskable",
                },
                {
                    "src": "/icon-512.png",
                    "sizes": "512x512",
                    "type": "image/png",
                    "purpose": "any maskable",
                },
                {
                    "src": "/icon.svg",
                    "sizes": "any",
                    "type": "image/svg+xml",
                    "purpose": "any",
                },
            ],
        }

    @app.get("/apple-touch-icon.png")
    @app.get("/apple-touch-icon-precomposed.png")
    def apple_touch_icon() -> Any:
        return _serve_png("apple-touch-icon.png")

    @app.get("/icon-192.png")
    @app.get("/favicon.ico")
    def icon_192() -> Any:
        return _serve_png("icon-192.png")

    @app.get("/icon-512.png")
    def icon_512() -> Any:
        return _serve_png("icon-512.png")

    @app.get("/icon.svg")
    def pwa_icon() -> Any:
        from fastapi.responses import Response

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
            '<rect width="128" height="128" rx="28" fill="#0f172a"/>'
            '<rect x="18" y="62" width="92" height="30" rx="14" fill="#f8fafc"/>'
            '<path d="M16 64 C24 34, 104 34, 112 64 Z" fill="#f97316"/>'
            '<path d="M36 46 L48 64 M60 40 L72 64 M84 46 L94 64" stroke="#fed7aa" stroke-width="4" stroke-linecap="round"/>'
            "</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/stores/{store_id}/predict")
    def predict_store(
        store_id: str,
        ticket: int | None = Query(
            default=None,
            ge=1,
            le=999,
            description="Optional walk-in ticket number (e.g. 120) for personal ETA",
        ),
    ) -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        stores = {s["store_id"]: s for s in _fetch_active_stores(state.pool)}
        if store_id not in stores:
            raise HTTPException(status_code=404, detail=f"Store {store_id} not found")

        pts = _fetch_recent_store_points(
            state.pool, store_id=store_id, lookback_minutes=90
        ).get(store_id, [])
        latest = pts[-1] if pts else None
        valid_called = [int(p.called_number) for p in pts if p.called_number is not None]
        called_mono = max(valid_called) if valid_called else None
        bundle = state.bundle

        quantiles = None
        if bundle is not None and latest is not None:
            if ticket is not None:
                row = build_feature_row_for_ticket(pts, ticket_number=ticket)
                if row is not None:
                    quantiles = _score_feature_row(bundle, row)
            elif (latest.waiting_group or 0) > 0:
                feat_rows = build_feature_rows_for_store_day(pts, include_unlabeled=True)
                if feat_rows:
                    quantiles = _score_feature_row(bundle, feat_rows[-1])

        return build_prediction_payload(
            store=stores[store_id],
            latest=latest,
            called_mono=called_mono,
            ticket=ticket,
            quantiles=quantiles,
            now_utc=now_utc,
            model_ready=bundle is not None,
            hours=resolve_store_hours_info(
                store_id,
                now_utc,
                default_open=state.default_open_time,
                default_close=state.default_close_time,
                overrides=state.store_hours_overrides,
            ),
        )

    @app.get("/stores/{store_id}/plan")
    def plan_store_visit(
        store_id: str,
        target_time: str = Query(
            ...,
            description="Desired seating/call time in HKT (HH:MM, e.g. 19:30)",
        ),
        day: str = Query(
            default="today",
            description="Day of week: today, mon..sun, or 0..6 (Mon=0, Sun=6)",
        ),
        target_date: str | None = Query(
            default=None,
            alias="date",
            description="Optional specific date YYYY-MM-DD (HK holiday & holiday-eve aware)",
        ),
    ) -> dict[str, Any]:
        stores = {s["store_id"]: s for s in _fetch_active_stores(state.pool)}
        if store_id not in stores:
            raise HTTPException(status_code=404, detail=f"Store {store_id} not found")

        now_hk = datetime.now(HK_TZ)
        today_hk = now_hk.date()
        parsed_date: date | None = None

        if target_date and target_date.strip():
            try:
                parsed_date = date.fromisoformat(target_date.strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail="Invalid date. Use YYYY-MM-DD."
                ) from exc
            weekday = parsed_date.weekday()
            is_today = parsed_date == today_hk
        else:
            day_norm = day.strip().lower()
            is_today = day_norm in {"", "today"}
            if is_today:
                parsed_date = today_hk
                weekday = today_hk.weekday()
            elif day_norm in DAY_NAME_TO_WEEKDAY:
                weekday = DAY_NAME_TO_WEEKDAY[day_norm]
            elif day_norm.isdigit() and 0 <= int(day_norm) <= 6:
                weekday = int(day_norm)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid day. Use 'today', 'mon'..'sun', or 0..6.",
                )

        try:
            parse_hhmm(target_time)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        bundle = state.bundle
        profiles = bundle.get("visit_profiles") if bundle else None
        if not profiles:
            return {
                "store_id": store_id,
                "name_en": stores[store_id].get("name_en"),
                "name_zh": stores[store_id].get("name_zh"),
                "state": "model_not_ready",
                "plan": None,
            }

        surge_mult = 1.0
        surge_obs = 0
        now_min: int | None = None
        live_quantiles: tuple[float, float, float] | None = None
        if is_today:
            now_min = now_hk.hour * 60 + now_hk.minute
            today_pts = _fetch_recent_store_points(
                state.pool, store_id=store_id, lookback_minutes=720
            ).get(store_id, [])
            live_p50: float | None = None
            if today_pts:
                latest_pt = today_pts[-1]
                if (latest_pt.waiting_group or 0) > 0:
                    feat_rows = build_feature_rows_for_store_day(
                        today_pts, include_unlabeled=True
                    )
                    if feat_rows and bundle is not None:
                        live_quantiles = _score_feature_row(bundle, feat_rows[-1])
                        live_p50 = live_quantiles[1]
                elif latest_pt.waiting_group == 0:
                    live_quantiles = (0.0, 0.0, 0.0)
                    live_p50 = 0.0
            surge_mult, surge_obs = compute_same_day_surge_multiplier(
                profiles,
                store_id=store_id,
                today_points=today_pts,
                today_date=today_hk,
                live_p50_min=live_p50,
            )

        plan = plan_visit(
            profiles,
            store_id=store_id,
            target_time_hhmm=target_time,
            weekday=weekday,
            target_date=parsed_date,
            surge_multiplier=surge_mult,
            now_minute=now_min,
            live_quantiles=live_quantiles,
        )
        if plan is None:
            return {
                "store_id": store_id,
                "name_en": stores[store_id].get("name_en"),
                "name_zh": stores[store_id].get("name_zh"),
                "state": "insufficient_history",
                "plan": None,
            }

        take_now_warning = False
        if is_today:
            rec_min = parse_hhmm(plan["recommended_ticket_time_hkt"])
            now_min = now_hk.hour * 60 + now_hk.minute
            if rec_min <= now_min:
                take_now_warning = True

        return {
            "store_id": store_id,
            "name_en": stores[store_id].get("name_en"),
            "name_zh": stores[store_id].get("name_zh"),
            "region": stores[store_id].get("region"),
            "state": "ok",
            "is_today": is_today,
            "surge_observations": surge_obs,
            "take_now_warning": take_now_warning,
            "plan": plan,
        }

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _DASHBOARD_HTML

    return app


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <meta name="theme-color" content="#0f172a" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta name="apple-mobile-web-app-title" content="Sushiro Wait" />
  <link rel="manifest" href="/manifest.json" />
  <link rel="icon" type="image/png" sizes="192x192" href="/icon-192.png" />
  <link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon.png" />
  <title>HK Sushiro Wait Predictor & Visit Planner</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc; --accent: #f97316; --good: #22c55e; --warn: #eab308; --border: #334155; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang HK", "Noto Sans TC", sans-serif; background: var(--bg); color: var(--text); padding: calc(16px + env(safe-area-inset-top, 0px)) calc(16px + env(safe-area-inset-right, 0px)) calc(24px + env(safe-area-inset-bottom, 0px)) calc(16px + env(safe-area-inset-left, 0px)); }
    .wrap { max-width: 860px; margin: 0 auto; }
    .top-bar { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
    h1 { font-size: 1.3rem; margin: 0 0 4px; }
    .lang-btn { background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 6px 10px; border-radius: 8px; font-size: 0.78rem; font-weight: 600; cursor: pointer; white-space: nowrap; }
    .lang-btn:hover { border-color: var(--accent); }
    .sub { color: var(--muted); font-size: 0.85rem; margin-bottom: 10px; }
    .meta-pills { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 14px; }
    .info-pill { font-size: 0.74rem; color: #cbd5e1; background: var(--card); border: 1px solid var(--border); padding: 3px 9px; border-radius: 999px; }
    .info-pill.rain { border-color: rgba(56,189,248,0.5); color: #7dd3fc; }
    .info-pill.warn { border-color: rgba(234,179,8,0.5); color: #fde047; }
    #activeTicketBanner { background: linear-gradient(90deg, rgba(34,197,94,0.16), var(--card)); border: 1px solid rgba(34,197,94,0.55); border-radius: 11px; padding: 12px 14px; margin-bottom: 14px; display: none; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
    input, select { background: var(--bg); border: 1px solid var(--border); color: var(--text); padding: 9px 11px; border-radius: 8px; font-size: 0.92rem; }
    #search { flex: 1; min-width: 160px; background: var(--card); }
    #storePanel { background: var(--card); border: 1px solid var(--accent); border-radius: 12px; padding: 14px; margin-bottom: 16px; display: none; }
    .tabs { display: flex; gap: 8px; margin: 10px 0 12px; }
    .tab { background: #334155; color: var(--text); border: 0; padding: 7px 12px; border-radius: 7px; font-size: 0.85rem; font-weight: 600; cursor: pointer; }
    .tab.active { background: var(--accent); color: #fff; }
    .btn { background: var(--accent); color: #fff; border: 0; padding: 9px 13px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 0.88rem; }
    .btn.secondary { background: #334155; color: var(--text); }
    .btn.secondary.active { background: #0284c7; color: #fff; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(245px, 1fr)); gap: 10px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; cursor: pointer; transition: border-color .15s; }
    .card:hover { border-color: var(--accent); }
    .card.pinned { border-color: rgba(249,115,22,0.55); background: linear-gradient(180deg, rgba(249,115,22,0.08), var(--card) 48%); }
    .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 6px; }
    .pin-btn { background: transparent; border: 1px solid var(--border); color: var(--muted); border-radius: 6px; padding: 2px 7px; font-size: 0.78rem; cursor: pointer; line-height: 1.3; white-space: nowrap; }
    .pin-btn:hover { border-color: var(--accent); color: var(--text); }
    .pin-btn.active { background: rgba(249,115,22,0.2); border-color: var(--accent); color: #fdba74; }
    .stats-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 8px; margin: 10px 0 12px; padding: 10px; background: var(--bg); border: 1px solid var(--border); border-radius: 9px; }
    .stat-item { display: flex; flex-direction: column; gap: 2px; }
    .stat-lbl { font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
    .stat-val { font-size: 1.05rem; font-weight: 700; color: var(--text); }
    .stat-val.good { color: var(--good); }
    .stat-sub { font-size: 0.72rem; color: var(--muted); }
    .hrs-open { color: #4ade80; }
    .hrs-closed { color: #f87171; }
    .name { font-weight: 600; font-size: 0.95rem; }
    .meta { color: var(--muted); font-size: 0.78rem; margin: 2px 0 8px; }
    .dist { color: #38bdf8; font-weight: 600; }
    .row { display: flex; justify-content: space-between; align-items: baseline; margin-top: 4px; }
    .big { font-size: 1.35rem; font-weight: 700; color: var(--good); }
    .pill { font-size: 0.75rem; color: var(--muted); }
    .app-diff { font-size: 0.78rem; color: var(--muted); margin-top: 6px; border-top: 1px solid var(--border); padding-top: 6px; }
    .plan-hl { font-size: 1.05rem; margin-bottom: 8px; line-height: 1.5; }
    .warn { color: var(--warn); font-weight: 600; margin-bottom: 6px; }
    .conf-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 6px 0 8px; }
    .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.02em; text-transform: uppercase; }
    .badge.high { background: rgba(34,197,94,0.18); color: #4ade80; border: 1px solid rgba(34,197,94,0.45); }
    .badge.medium { background: rgba(234,179,8,0.18); color: #facc15; border: 1px solid rgba(234,179,8,0.45); }
    .badge.low { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.45); }
    .chart { display: flex; align-items: flex-end; gap: 3px; height: 84px; margin-top: 10px; padding-top: 14px; border-top: 1px solid var(--border); }
    .bar-col { flex: 1; display: flex; flex-direction: column; align-items: center; height: 100%; justify-content: flex-end; }
    .bar { width: 100%; background: #475569; border-radius: 3px 3px 0 0; min-height: 2px; transition: background .15s; }
    .bar.rec { background: var(--accent); }
    .bar-lbl { font-size: 0.62rem; color: var(--muted); margin-top: 3px; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="top-bar">
    <h1 id="appTitle">🍣 HK Sushiro Wait Predictor & Visit Planner</h1>
    <button id="langBtn" class="lang-btn" onclick="toggleLang()">繁體中文</button>
  </div>
  <div class="sub" id="status">Loading live store data…</div>
  <div class="meta-pills" id="metaPills"></div>

  <div id="activeTicketBanner">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
      <strong id="activeTicketTitle">🎫 Active Ticket</strong>
      <button id="clearTicketBtn" class="btn secondary" style="padding:3px 9px;font-size:0.75rem;" onclick="clearActiveTicket()">Clear</button>
    </div>
    <div id="activeTicketBody" style="margin-top:5px;font-size:0.9rem;line-height:1.4;"></div>
  </div>

  <div id="storePanel">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
      <strong id="selStoreName"></strong>
      <div style="display:flex; gap:6px; align-items:center;">
        <button id="selPinBtn" class="pin-btn" onclick="togglePinSelected()">☆ Pin</button>
        <button class="btn secondary" style="padding:4px 10px;" onclick="closePanel()">✕</button>
      </div>
    </div>

    <div id="selStoreStats" class="stats-strip"></div>

    <div class="tabs">
      <button id="tabPlan" class="tab active" onclick="switchTab('plan')">📅 Plan a Visit</button>
      <button id="tabTicket" class="tab" onclick="switchTab('ticket')">🎫 Check My Ticket</button>
    </div>

    <div id="panePlan">
      <div class="controls" style="margin-bottom:8px;">
        <label id="eatAtLbl" class="pill">Eat at:</label>
        <input id="planTime" type="time" value="19:30" />
        <select id="planDay" onchange="document.getElementById('planDate').value=''; runPlan();">
          <option value="today">Today</option>
          <option value="mon">Monday</option>
          <option value="tue">Tuesday</option>
          <option value="wed">Wednesday</option>
          <option value="thu">Thursday</option>
          <option value="fri">Friday</option>
          <option value="sat">Saturday</option>
          <option value="sun">Sunday</option>
        </select>
        <input id="planDate" type="date" title="Optional specific date (HK holiday aware)" onchange="runPlan()" />
        <button id="planBtn" class="btn" onclick="runPlan()">When to get ticket?</button>
      </div>
      <div id="planResult" class="sub" style="margin:0;color:var(--text);"></div>
      <div id="planChart" class="chart" style="display:none;"></div>
    </div>

    <div id="paneTicket" style="display:none;">
      <div class="controls" style="margin-bottom:8px;">
        <input id="ticketInput" type="number" min="1" max="999" placeholder="Your ticket # (e.g. 120)" />
        <button id="trackTicketBtn" class="btn" onclick="checkTicket()">Track Ticket</button>
      </div>
      <div id="ticketResult" class="sub" style="margin:0;color:var(--text);"></div>
    </div>
  </div>

  <div class="controls">
    <input id="search" type="text" placeholder="Filter store name or region…" oninput="render()" />
    <button id="nearMeBtn" class="btn secondary" onclick="toggleNearMe()">📍 Near Me</button>
    <button id="refreshBtn" class="btn" onclick="loadStores()">Refresh</button>
  </div>

  <div class="grid" id="grid"></div>
</div>

<script>
const PIN_STORAGE_KEY = 'sushiro_pinned_stores';
const TICKET_STORAGE_KEY = 'sushiro_active_ticket';
const LANG_STORAGE_KEY = 'sushiro_lang';

const I18N = {
  en: {
    title: '🍣 HK Sushiro Wait Predictor & Visit Planner',
    toggleBtn: '繁體中文',
    loading: 'Loading live store data…',
    storesWord: 'stores',
    liveHint: 'Live (tap any store to plan a visit or track your ticket #)',
    trainingHint: 'Training initial model (check /health)…',
    clear: 'Clear',
    pin: '☆ Pin',
    pinned: '📌 Pinned',
    tabPlan: '📅 Plan a Visit',
    tabTicket: '🎫 Check My Ticket',
    eatAt: 'Eat at:',
    planBtn: 'When to get ticket?',
    ticketPlaceholder: 'Your ticket # (e.g. 120)',
    trackBtn: 'Track Ticket',
    ticketPrompt: 'Enter your walk-in ticket number to track it live.',
    searchPlaceholder: 'Filter store name or region…',
    nearMe: '📍 Near Me',
    nearest: '📍 Nearest',
    locating: '📍 Locating…',
    refresh: 'Refresh',
    days: { today: 'Today', mon: 'Monday', tue: 'Tuesday', wed: 'Wednesday', thu: 'Thursday', fri: 'Friday', sat: 'Saturday', sun: 'Sunday' },
    statPred: 'Predicted Wait',
    statApp: 'App Estimate',
    statCalling: 'Now Calling',
    statWaiting: 'Waiting Groups',
    statHours: 'Store Hours',
    openNow: 'Open',
    closedNow: 'Closed',
    walkinQueue: 'Walk-in queue',
    noWait: 'No wait',
    noWaitNow: 'No wait right now',
    noQueue: 'No queue',
    appSays: 'App says',
    called: 'Called',
    waiting: 'waiting',
    min: 'min',
    alreadyCalled: 'Already called!',
    nowCalling: 'Now calling',
    groupsAhead: 'groups ahead',
    est: 'Est.',
    around: 'around',
    window: 'Window',
    takeNowWarn: '⚡ That ticket time has already passed today — grab a ticket NOW!',
    surgeHigh: m => `🔥 Today is running ~${m}× busier than usual — forecast scaled up`,
    surgeLow: m => `😌 Today is running ~${m}× quieter than usual — forecast adjusted`,
    planSentence: (t, w, c) => `Take a ticket around <strong style="color:var(--accent);font-size:1.2rem;">${t} HKT</strong> (expected wait <strong>~${w} min</strong>) to be called around <strong>${c} HKT</strong>.`,
    planDetail: (c20, c80, w20, w80) => `Likely call window (P20–P80): ${c20}–${c80} HKT · Wait range: ${w20}–${w80}m`,
    conf: { high: 'High confidence', medium: 'Medium confidence', low: 'Low confidence' },
    ticketSentence: (t, ahead, w, eta, w20, w80, e20, e80) =>
      `Ticket <strong>#${t}</strong> (${ahead} groups ahead): Expected <strong>${w} min</strong> (around <strong>${eta} HKT</strong>) · Likely window: ${w20}–${w80} min (${e20}–${e80}).`,
    ticketCalledSentence: (t, cur) => `Ticket <strong>#${t}</strong> has already been called (now calling #${cur}).`,
    rain: 'rain',
    modelLbl: (v, mae, appMae) => `📊 Model v${v}: ${mae}m MAE${appMae != null ? ' vs App ' + appMae + 'm' : ''}`,
  },
  zh: {
    title: '🍣 香港壽司郎輪候預測及到訪規劃',
    toggleBtn: 'EN',
    loading: '正在載入即時分店數據…',
    storesWord: '間分店',
    liveHint: '即時數據（點擊分店規劃到訪或追蹤飛仔）',
    trainingHint: '正在訓練模型（請查看 /health）…',
    clear: '清除',
    pin: '☆ 置頂',
    pinned: '📌 已置頂',
    tabPlan: '📅 規劃到訪',
    tabTicket: '🎫 查詢飛仔進度',
    eatAt: '預計入座：',
    planBtn: '幾時攞飛？',
    ticketPlaceholder: '輸入你嘅飛仔號碼（例：120）',
    trackBtn: '追蹤飛仔',
    ticketPrompt: '輸入堂食飛仔號碼以即時追蹤叫號進度。',
    searchPlaceholder: '搜尋分店名稱或地區…',
    nearMe: '📍 附近分店',
    nearest: '📍 最近距離',
    locating: '📍 定位中…',
    refresh: '重新整理',
    days: { today: '今日', mon: '星期一', tue: '星期二', wed: '星期三', thu: '星期四', fri: '星期五', sat: '星期六', sun: '星期日' },
    statPred: '預測輪候',
    statApp: '官方App估計',
    statCalling: '現正叫號',
    statWaiting: '輪候組數',
    statHours: '營業時間',
    openNow: '營業中',
    closedNow: '已關門',
    walkinQueue: '現場等位',
    noWait: '毋須等候',
    noWaitNow: '暫時毋須等候',
    noQueue: '暫無輪候',
    appSays: '官方App',
    called: '叫到',
    waiting: '組等緊',
    min: '分鐘',
    alreadyCalled: '已經叫咗號！',
    nowCalling: '現正叫號',
    groupsAhead: '組喺前面',
    est: '預計',
    around: '約',
    window: '預算時段',
    takeNowWarn: '⚡ 建議攞飛時間已過 — 請即刻攞飛！',
    surgeHigh: m => `🔥 今日比平時繁忙約 ${m} 倍 — 預測已上調`,
    surgeLow: m => `😌 今日比平時清靜約 ${m} 倍 — 預測已調整`,
    planSentence: (t, w, c) => `建議約 <strong style="color:var(--accent);font-size:1.2rem;">${t} HKT</strong> 攞飛（預計輪候 <strong>約 ${w} 分鐘</strong>），約於 <strong>${c} HKT</strong> 叫號。`,
    planDetail: (c20, c80, w20, w80) => `預計叫號時段（P20–P80）：${c20}–${c80} HKT · 輪候範圍：${w20}–${w80} 分鐘`,
    conf: { high: '高信心', medium: '中信心', low: '低信心' },
    ticketSentence: (t, ahead, w, eta, w20, w80, e20, e80) =>
      `飛仔 <strong>#${t}</strong>（前面仲有 ${ahead} 組）：預計仲要等 <strong>${w} 分鐘</strong>（約 <strong>${eta} HKT</strong>）· 預算範圍：${w20}–${w80} 分鐘（${e20}–${e80}）。`,
    ticketCalledSentence: (t, cur) => `飛仔 <strong>#${t}</strong> 已經叫咗號（現正叫到 #${cur}）。`,
    rain: '降雨',
    modelLbl: (v, mae, appMae) => `📊 模型 v${v}：平均誤差 ${mae} 分鐘${appMae != null ? '（官方App ' + appMae + ' 分鐘）' : ''}`,
  }
};

let lang = loadLang();
let allStores = [];
let lastStoresData = null;
let selectedStore = null;
let currentHkDate = '';
let pinnedIds = loadPinned();
let userLoc = null;
let sortNearMe = false;

function loadLang() {
  try {
    const saved = localStorage.getItem(LANG_STORAGE_KEY);
    if (saved === 'en' || saved === 'zh') return saved;
  } catch (_) {}
  return (navigator.language || '').toLowerCase().startsWith('zh') ? 'zh' : 'en';
}

function t() { return I18N[lang] || I18N.en; }

function toggleLang() {
  lang = lang === 'en' ? 'zh' : 'en';
  try { localStorage.setItem(LANG_STORAGE_KEY, lang); } catch (_) {}
  applyStaticI18n();
  if (lastStoresData) {
    renderHeaderStatus(lastStoresData);
    renderMetaPills(lastStoresData);
  }
  render();
  if (selectedStore) {
    renderSelectedStats();
    runPlan();
  }
  refreshActiveTicketBanner();
}

function applyStaticI18n() {
  const s = t();
  document.documentElement.lang = lang === 'zh' ? 'zh-Hant-HK' : 'en';
  document.getElementById('appTitle').textContent = s.title;
  document.getElementById('langBtn').textContent = s.toggleBtn;
  document.getElementById('clearTicketBtn').textContent = s.clear;
  document.getElementById('tabPlan').textContent = s.tabPlan;
  document.getElementById('tabTicket').textContent = s.tabTicket;
  document.getElementById('eatAtLbl').textContent = s.eatAt;
  document.getElementById('planBtn').textContent = s.planBtn;
  document.getElementById('ticketInput').placeholder = s.ticketPlaceholder;
  document.getElementById('trackTicketBtn').textContent = s.trackBtn;
  document.getElementById('search').placeholder = s.searchPlaceholder;
  document.getElementById('refreshBtn').textContent = s.refresh;
  document.getElementById('nearMeBtn').textContent = sortNearMe ? s.nearest : s.nearMe;
  const sel = document.getElementById('planDay');
  for (const opt of sel.options) {
    if (s.days[opt.value]) opt.textContent = s.days[opt.value];
  }
}

function storePrimaryName(s) {
  return lang === 'zh' ? (s.name_zh || s.name_en || s.store_id) : (s.name_en || s.name_zh || s.store_id);
}

function storeSecondaryName(s) {
  return lang === 'zh' ? (s.name_en || '') : (s.name_zh || '');
}

function loadPinned() {
  try {
    const raw = localStorage.getItem(PIN_STORAGE_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(arr) ? arr.map(String) : []);
  } catch (_) {
    return new Set();
  }
}

function savePinned() {
  try { localStorage.setItem(PIN_STORAGE_KEY, JSON.stringify([...pinnedIds])); } catch (_) {}
}

function loadActiveTicket() {
  try {
    const raw = localStorage.getItem(TICKET_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

function saveActiveTicket(obj) {
  try { localStorage.setItem(TICKET_STORAGE_KEY, JSON.stringify(obj)); } catch (_) {}
}

function clearActiveTicket() {
  try { localStorage.removeItem(TICKET_STORAGE_KEY); } catch (_) {}
  document.getElementById('activeTicketBanner').style.display = 'none';
}

function togglePin(id, ev) {
  if (ev) ev.stopPropagation();
  const key = String(id);
  if (pinnedIds.has(key)) pinnedIds.delete(key);
  else pinnedIds.add(key);
  savePinned();
  render();
  if (selectedStore && selectedStore.store_id === key) {
    renderSelectedStats();
  }
}

function togglePinSelected() {
  if (!selectedStore) return;
  togglePin(selectedStore.store_id);
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const toRad = d => d * Math.PI / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

function toggleNearMe() {
  const btn = document.getElementById('nearMeBtn');
  const s = t();
  if (sortNearMe) {
    sortNearMe = false;
    btn.classList.remove('active');
    btn.textContent = s.nearMe;
    render();
    return;
  }
  if (!navigator.geolocation) {
    alert('Geolocation is not supported in this browser.');
    return;
  }
  btn.textContent = s.locating;
  navigator.geolocation.getCurrentPosition(
    pos => {
      userLoc = { lat: pos.coords.latitude, lon: pos.coords.longitude };
      sortNearMe = true;
      btn.classList.add('active');
      btn.textContent = t().nearest;
      render();
    },
    err => {
      btn.textContent = t().nearMe;
      alert('Could not get location (HTTPS required on iOS): ' + err.message);
    },
    { enableHighAccuracy: false, timeout: 8000 }
  );
}

function renderHeaderStatus(data) {
  const s = t();
  document.getElementById('status').textContent =
    `${data.generated_at_hkt} · ${allStores.length} ${s.storesWord} · ` +
    (data.model_ready ? s.liveHint : s.trainingHint);
}

function renderMetaPills(data) {
  const s = t();
  const pills = [];
  if (data.weather) {
    const w = data.weather;
    const icon = w.severe_warning ? '⛈️' : (w.is_raining ? '🌧️' : '🌤️');
    const cls = w.severe_warning ? 'warn' : (w.is_raining ? 'rain' : '');
    let txt = `${icon} HK ${w.temp_c != null ? w.temp_c + '°C' : ''}`;
    if (w.max_rainfall_mm >= 1) txt += ` · ${w.max_rainfall_mm}mm ${s.rain}`;
    if (w.warnings && w.warnings.length) txt += ` · ${w.warnings[0]}`;
    pills.push(`<span class="info-pill ${cls}">${txt}</span>`);
  }
  if (data.cal_metrics && data.cal_metrics.cal_p50_mae != null) {
    const m = data.cal_metrics;
    pills.push(`<span class="info-pill">${s.modelLbl(data.model_version || 4, m.cal_p50_mae, m.cal_app_mae)}</span>`);
  }
  document.getElementById('metaPills').innerHTML = pills.join('');
}

async function refreshActiveTicketBanner() {
  const s = t();
  const saved = loadActiveTicket();
  const banner = document.getElementById('activeTicketBanner');
  if (!saved || (currentHkDate && saved.hk_date && saved.hk_date !== currentHkDate)) {
    banner.style.display = 'none';
    return;
  }
  try {
    const res = await fetch(`/stores/${saved.store_id}/predict?ticket=${saved.ticket}`);
    if (!res.ok) return;
    const d = await res.json();
    banner.style.display = 'block';
    document.getElementById('activeTicketTitle').textContent =
      `🎫 #${saved.ticket} · ${storePrimaryName(d)}`;
    const body = document.getElementById('activeTicketBody');
    if (d.state === 'already_called') {
      body.innerHTML = `<strong style="color:var(--warn);">${s.alreadyCalled}</strong> (${s.nowCalling} #${d.called_number})`;
    } else if (d.prediction) {
      const p = d.prediction;
      body.innerHTML =
        `${s.nowCalling} <strong>#${d.called_number}</strong> (${d.tickets_ahead} ${s.groupsAhead}) · ` +
        `${s.est} <strong style="color:var(--good);">${Math.round(p.p50_min)} ${s.min}</strong> (${s.around} <strong>${p.eta_p50_hkt} HKT</strong>) · ` +
        `${s.window} ${p.eta_p20_hkt}–${p.eta_p80_hkt}`;
    } else {
      body.textContent = `${d.state}`;
    }
  } catch (_) {}
}

async function loadStores() {
  const statusEl = document.getElementById('status');
  try {
    const res = await fetch('/stores');
    if (!res.ok) {
      const text = await res.text();
      statusEl.textContent = `Error loading /stores (HTTP ${res.status}): ${text.slice(0, 180)}`;
      return;
    }
    const data = await res.json();
    lastStoresData = data;
    allStores = data.stores || [];
    currentHkDate = data.hk_date || '';
    renderHeaderStatus(data);
    renderMetaPills(data);
    if (selectedStore) {
      const fresh = allStores.find(x => x.store_id === selectedStore.store_id);
      if (fresh) {
        selectedStore = fresh;
        renderSelectedStats();
      }
    }
    render();
    refreshActiveTicketBanner();
  } catch (err) {
    statusEl.textContent = `Failed to reach /stores: ${err}`;
  }
}

function renderSelectedStats() {
  if (!selectedStore) return;
  const tr = t();
  const s = selectedStore;
  const sec = storeSecondaryName(s);
  document.getElementById('selStoreName').textContent =
    `${storePrimaryName(s)}${sec ? ' (' + sec + ')' : ''} · ${s.region || ''}`;
  const isPinned = pinnedIds.has(String(s.store_id));
  const pinBtn = document.getElementById('selPinBtn');
  pinBtn.textContent = isPinned ? tr.pinned : tr.pin;
  pinBtn.classList.toggle('active', isPinned);

  const p = s.prediction;
  const predMain = p ? `${Math.round(p.p50_min)} ${tr.min}` : '—';
  const predSub = p && p.p50_min > 0
    ? `P20–P80: ${Math.round(p.p20_min)}–${Math.round(p.p80_min)}m · ETA ${p.eta_p50_hkt}`
    : (s.state === 'no_wait' ? tr.noWaitNow : s.state);
  const appVal = s.app_wait_min != null ? `${s.app_wait_min} ${tr.min}` : '—';
  const calledVal = s.called_number != null ? `#${s.called_number}` : '—';
  const wgVal = s.waiting_group != null ? `${s.waiting_group}` : '—';
  const updatedSub = s.polled_at_hkt ? s.polled_at_hkt.slice(11, 16) + ' HKT' : '';
  const hrs = s.hours;
  const hrsVal = hrs ? hrs.label : '10:30–22:00';
  const hrsSub = hrs
    ? (hrs.is_open_now ? `<span class="hrs-open">● ${tr.openNow}</span>` : `<span class="hrs-closed">● ${tr.closedNow}</span>`)
    : '';

  document.getElementById('selStoreStats').innerHTML = `
    <div class="stat-item">
      <span class="stat-lbl">${tr.statPred}</span>
      <span class="stat-val good">${predMain}</span>
      <span class="stat-sub">${predSub}</span>
    </div>
    <div class="stat-item">
      <span class="stat-lbl">${tr.statApp}</span>
      <span class="stat-val">${appVal}</span>
      <span class="stat-sub">${updatedSub}</span>
    </div>
    <div class="stat-item">
      <span class="stat-lbl">${tr.statCalling}</span>
      <span class="stat-val">${calledVal}</span>
      <span class="stat-sub">${tr.walkinQueue}</span>
    </div>
    <div class="stat-item">
      <span class="stat-lbl">${tr.statWaiting}</span>
      <span class="stat-val">${wgVal}</span>
      <span class="stat-sub">${s.store_status || ''}</span>
    </div>
    <div class="stat-item">
      <span class="stat-lbl">${tr.statHours}</span>
      <span class="stat-val" style="font-size:0.92rem;">${hrsVal}</span>
      <span class="stat-sub">${hrsSub}</span>
    </div>`;
}

function render() {
  const tr = t();
  const q = (document.getElementById('search').value || '').toLowerCase();
  const grid = document.getElementById('grid');
  const withDist = allStores.map(s => {
    let distKm = null;
    if (userLoc && s.latitude != null && s.longitude != null) {
      distKm = haversineKm(userLoc.lat, userLoc.lon, s.latitude, s.longitude);
    }
    return { ...s, _distKm: distKm };
  });

  const filtered = withDist
    .filter(s =>
      (s.name_en || '').toLowerCase().includes(q) ||
      (s.name_zh || '').toLowerCase().includes(q) ||
      (s.region || '').toLowerCase().includes(q) ||
      s.store_id === q
    )
    .sort((a, b) => {
      const pa = pinnedIds.has(String(a.store_id)) ? 0 : 1;
      const pb = pinnedIds.has(String(b.store_id)) ? 0 : 1;
      if (pa !== pb) return pa - pb;
      if (sortNearMe) {
        const da = a._distKm != null ? a._distKm : 9999;
        const db = b._distKm != null ? b._distKm : 9999;
        return da - db;
      }
      return 0;
    });

  grid.innerHTML = filtered.map(s => {
    const p = s.prediction;
    const isPinned = pinnedIds.has(String(s.store_id));
    const main = p ? `${Math.round(p.p50_min)} ${tr.min}` : '—';
    const band = p && p.p50_min > 0 ? `${Math.round(p.p20_min)}–${Math.round(p.p80_min)}m · ETA ${p.eta_p50_hkt}` : (s.state === 'no_wait' ? tr.noWait : s.state);
    const app = s.app_wait_min != null ? `${tr.appSays}: ${s.app_wait_min}m` : `${tr.appSays}: —`;
    const called = s.called_number != null ? `${tr.called} #${s.called_number}` : tr.noQueue;
    const wg = s.waiting_group != null ? `${s.waiting_group} ${tr.waiting}` : '';
    const distTxt = s._distKm != null ? ` · <span class="dist">${s._distKm.toFixed(1)} km</span>` : '';
    const hrs = s.hours;
    const hrsTxt = hrs
      ? ` · <span class="${hrs.is_open_now ? 'hrs-open' : 'hrs-closed'}">${hrs.is_open_now ? tr.openNow : tr.closedNow}</span> ${hrs.label}`
      : '';
    const sec = storeSecondaryName(s);
    return `<div class="card ${isPinned ? 'pinned' : ''}" onclick="selectStore('${s.store_id}')">
      <div class="card-head">
        <div class="name">${storePrimaryName(s)}</div>
        <button class="pin-btn ${isPinned ? 'active' : ''}" title="${isPinned ? tr.pinned : tr.pin}" onclick="togglePin('${s.store_id}', event)">${isPinned ? '📌' : '☆'}</button>
      </div>
      <div class="meta">${sec}${sec && s.region ? ' · ' : ''}${s.region || ''}${distTxt}${hrsTxt}</div>
      <div class="row"><span class="big">${main}</span><span class="pill">${band}</span></div>
      <div class="app-diff">${app} · ${called}${wg ? ' · ' + wg : ''}</div>
    </div>`;
  }).join('');
}

function switchTab(which) {
  document.getElementById('tabPlan').classList.toggle('active', which === 'plan');
  document.getElementById('tabTicket').classList.toggle('active', which === 'ticket');
  document.getElementById('panePlan').style.display = which === 'plan' ? 'block' : 'none';
  document.getElementById('paneTicket').style.display = which === 'ticket' ? 'block' : 'none';
}

function selectStore(id) {
  selectedStore = allStores.find(s => s.store_id === id);
  if (!selectedStore) return;
  renderSelectedStats();
  document.getElementById('storePanel').style.display = 'block';
  const saved = loadActiveTicket();
  if (saved && saved.store_id === id) {
    document.getElementById('ticketInput').value = saved.ticket;
  }
  document.getElementById('ticketResult').textContent = t().ticketPrompt;
  runPlan();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function closePanel() {
  selectedStore = null;
  document.getElementById('storePanel').style.display = 'none';
}

async function runPlan() {
  if (!selectedStore) return;
  const tr = t();
  const target = document.getElementById('planTime').value || '19:30';
  const day = document.getElementById('planDay').value || 'today';
  const dateVal = document.getElementById('planDate').value || '';
  const qs = dateVal
    ? `target_time=${encodeURIComponent(target)}&date=${encodeURIComponent(dateVal)}`
    : `target_time=${encodeURIComponent(target)}&day=${encodeURIComponent(day)}`;
  const res = await fetch(`/stores/${selectedStore.store_id}/plan?${qs}`);
  const d = await res.json();
  const el = document.getElementById('planResult');
  const chart = document.getElementById('planChart');
  if (!d.plan) {
    el.textContent = `${d.state}`;
    chart.style.display = 'none';
    return;
  }
  const p = d.plan;
  const warn = d.take_now_warning ? `<div class="warn">${tr.takeNowWarn}</div>` : '';
  const holidayBanner = p.holiday_note
    ? `<div class="warn" style="color:#38bdf8;">🎉 ${p.holiday_note}</div>`
    : '';
  let surgeBanner = '';
  if (d.is_today && p.surge_multiplier && p.surge_multiplier >= 1.15) {
    surgeBanner = `<div class="warn" style="color:#fb923c;">${tr.surgeHigh(p.surge_multiplier)}</div>`;
  } else if (d.is_today && p.surge_multiplier && p.surge_multiplier <= 0.85) {
    surgeBanner = `<div class="warn" style="color:#4ade80;">${tr.surgeLow(p.surge_multiplier)}</div>`;
  }
  const confLvl = (p.confidence || 'low').toLowerCase();
  const confLabel = tr.conf[confLvl] || confLvl;
  const confPct = p.confidence_score_pct != null ? ` (${p.confidence_score_pct}%)` : '';
  const confReason = p.confidence_reason || `${p.sample_days} ${p.day_type_used}`;
  el.innerHTML = warn + holidayBanner + surgeBanner +
    `<div class="plan-hl">${tr.planSentence(p.recommended_ticket_time_hkt, Math.round(p.expected_wait.p50_min), p.expected_call_time_hkt.p50)}</div>` +
    `<div class="conf-row"><span class="badge ${confLvl}">${confLabel}${confPct}</span><span class="pill">${confReason}</span></div>` +
    `<div class="pill">${tr.planDetail(p.expected_call_time_hkt.p20, p.expected_call_time_hkt.p80, Math.round(p.expected_wait.p20_min), Math.round(p.expected_wait.p80_min))}</div>`;

  const maxW = Math.max(15, ...p.daily_curve.map(c => c.p50_min));
  const recHour = p.recommended_ticket_time_hkt.slice(0, 2);
  chart.style.display = 'flex';
  chart.innerHTML = p.daily_curve.map((c, idx) => {
    const h = Math.max(3, Math.round((c.p50_min / maxW) * 58));
    const isRec = c.time_hkt.slice(0, 2) === recHour && Math.abs(parseInt(c.time_hkt.slice(3)) - parseInt(p.recommended_ticket_time_hkt.slice(3))) <= 15;
    const lbl = idx % 2 === 0 ? c.time_hkt.slice(0, 2) : '';
    return `<div class="bar-col" title="${c.time_hkt} HKT: ~${Math.round(c.p50_min)}m (P20 ${Math.round(c.p20_min)}m – P80 ${Math.round(c.p80_min)}m)">
      <div class="bar ${isRec ? 'rec' : ''}" style="height:${h}px"></div>
      <div class="bar-lbl">${lbl}</div>
    </div>`;
  }).join('');
}

async function checkTicket() {
  if (!selectedStore) return;
  const tr = t();
  const tk = parseInt(document.getElementById('ticketInput').value, 10);
  if (!tk || tk < 1) return;
  saveActiveTicket({ store_id: selectedStore.store_id, ticket: tk, hk_date: currentHkDate });
  const res = await fetch(`/stores/${selectedStore.store_id}/predict?ticket=${tk}`);
  const d = await res.json();
  const el = document.getElementById('ticketResult');
  if (d.state === 'already_called') {
    el.innerHTML = tr.ticketCalledSentence(tk, d.called_number);
  } else if (d.prediction) {
    const p = d.prediction;
    el.innerHTML = tr.ticketSentence(
      tk, d.tickets_ahead, Math.round(p.p50_min), p.eta_p50_hkt,
      Math.round(p.p20_min), Math.round(p.p80_min), p.eta_p20_hkt, p.eta_p80_hkt
    );
  } else {
    el.textContent = `${d.state}`;
  }
  refreshActiveTicketBanner();
}

applyStaticI18n();
loadStores();
setInterval(loadStores, 60000);
</script>
</body>
</html>
"""


# Lazy ASGI app instantiation when run by uvicorn (`uvicorn predictor.serve:app`)
try:
    app = create_app()
except ModuleNotFoundError:
    app = None
