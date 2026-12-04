"""Step 4: Live Wait-Time & Ticket ETA Prediction Service (FastAPI).

Serves live P20 / P50 / P80 wait-time predictions and ticket-holder ETAs from
the latest Postgres `queue_snapshots`, with automatic startup training (when no
model exists yet) and nightly 03:00 HKT retraining + hot-reload.

Run locally:
  DATABASE_URL=postgresql://... uvicorn predictor.serve:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .features import (
    ALL_FEATURES,
    FeatureRow,
    build_feature_row_for_ticket,
    build_feature_rows_for_store_day,
)
from .labels import HK_TZ, SnapshotPoint, to_hk
from .train import _load_dotenv_database_url, predict_quantiles, train_production_bundle

logger = logging.getLogger("predictor.serve")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


def format_eta_hkt(base_dt: datetime, minutes: float) -> str:
    """Format `base_dt + minutes` as HH:MM HKT."""
    eta = to_hk(base_dt) + timedelta(minutes=minutes)
    return eta.strftime("%H:%M")


def build_prediction_payload(
    *,
    store: dict[str, Any],
    latest: SnapshotPoint | None,
    called_mono: int | None,
    ticket: int | None,
    quantiles: tuple[float, float, float] | None,
    now_utc: datetime,
    model_ready: bool,
) -> dict[str, Any]:
    """Assemble the JSON response for a single store or ticket prediction."""
    base: dict[str, Any] = {
        "store_id": store["store_id"],
        "name_en": store.get("name_en"),
        "name_zh": store.get("name_zh"),
        "region": store.get("region"),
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
            SELECT store_id, name_en, name_zh, region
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
                state.bundle = joblib.load(state.model_path)
                logger.info("Loaded model bundle from %s", state.model_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load %s (%s); will retrain", state.model_path, exc)

        bg_tasks: list[asyncio.Task[Any]] = []
        if state.bundle is None:
            bg_tasks.append(asyncio.create_task(state.retrain_now(reason="cold_start")))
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
                )
            )

        results.sort(
            key=lambda r: (
                r.get("waiting_group") is None,
                -(r.get("waiting_group") or 0),
                r["store_id"],
            )
        )
        return {
            "generated_at_hkt": to_hk(now_utc).strftime("%Y-%m-%d %H:%M:%S HKT"),
            "model_ready": bundle is not None,
            "stores": results,
        }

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
        )

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _DASHBOARD_HTML

    return app


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>HK Sushiro Live Wait Predictor</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc; --accent: #f97316; --good: #22c55e; --border: #334155; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 16px; }
    .wrap { max-width: 820px; margin: 0 auto; }
    h1 { font-size: 1.35rem; margin: 0 0 4px; }
    .sub { color: var(--muted); font-size: 0.85rem; margin-bottom: 16px; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
    input { background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 10px 12px; border-radius: 8px; font-size: 0.95rem; }
    #search { flex: 1; min-width: 180px; }
    #ticketBox { background: var(--card); border: 1px solid var(--accent); border-radius: 10px; padding: 14px; margin-bottom: 16px; display: none; }
    .btn { background: var(--accent); color: #fff; border: 0; padding: 10px 14px; border-radius: 8px; font-weight: 600; cursor: pointer; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(245px, 1fr)); gap: 10px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; cursor: pointer; transition: border-color .15s; }
    .card:hover { border-color: var(--accent); }
    .name { font-weight: 600; font-size: 0.95rem; }
    .meta { color: var(--muted); font-size: 0.78rem; margin: 2px 0 8px; }
    .row { display: flex; justify-content: space-between; align-items: baseline; margin-top: 4px; }
    .big { font-size: 1.35rem; font-weight: 700; color: var(--good); }
    .pill { font-size: 0.75rem; color: var(--muted); }
    .app-diff { font-size: 0.78rem; color: var(--muted); margin-top: 6px; border-top: 1px solid var(--border); padding-top: 6px; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>🍣 HK Sushiro Live Wait Predictor</h1>
  <div class="sub" id="status">Loading live store data…</div>

  <div id="ticketBox">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
      <strong id="selStoreName"></strong>
      <button class="btn" style="background:#334155;padding:4px 10px;" onclick="closeTicket()">✕</button>
    </div>
    <div class="controls" style="margin-bottom:8px;">
      <input id="ticketInput" type="number" min="1" max="999" placeholder="Your ticket # (e.g. 120)" />
      <button class="btn" onclick="checkTicket()">Check ETA</button>
    </div>
    <div id="ticketResult" class="sub" style="margin:0;color:var(--text);"></div>
  </div>

  <div class="controls">
    <input id="search" type="text" placeholder="Filter store name or region…" oninput="render()" />
    <button class="btn" onclick="loadStores()">Refresh</button>
  </div>

  <div class="grid" id="grid"></div>
</div>

<script>
let allStores = [];
let selectedStore = null;

async function loadStores() {
  const res = await fetch('/stores');
  const data = await res.json();
  allStores = data.stores || [];
  document.getElementById('status').textContent =
    `${data.generated_at_hkt} · ${allStores.length} stores · ` +
    (data.model_ready ? 'Model v2 live (click any store to enter your ticket #)' : 'Training initial model…');
  render();
}

function render() {
  const q = (document.getElementById('search').value || '').toLowerCase();
  const grid = document.getElementById('grid');
  const filtered = allStores.filter(s =>
    (s.name_en || '').toLowerCase().includes(q) ||
    (s.name_zh || '').toLowerCase().includes(q) ||
    (s.region || '').toLowerCase().includes(q) ||
    s.store_id === q
  );
  grid.innerHTML = filtered.map(s => {
    const p = s.prediction;
    const main = p ? `${Math.round(p.p50_min)} min` : '—';
    const band = p && p.p50_min > 0 ? `${Math.round(p.p20_min)}–${Math.round(p.p80_min)}m · ETA ${p.eta_p50_hkt}` : (s.state === 'no_wait' ? 'No wait' : s.state);
    const app = s.app_wait_min != null ? `App says: ${s.app_wait_min}m` : 'App: —';
    const called = s.called_number != null ? `Called #${s.called_number}` : 'No queue';
    const wg = s.waiting_group != null ? `${s.waiting_group} waiting` : '';
    return `<div class="card" onclick="selectStore('${s.store_id}')">
      <div class="name">${s.name_zh || s.name_en || s.store_id}</div>
      <div class="meta">${s.name_en || ''} · ${s.region || ''}</div>
      <div class="row"><span class="big">${main}</span><span class="pill">${band}</span></div>
      <div class="app-diff">${app} · ${called}${wg ? ' · ' + wg : ''}</div>
    </div>`;
  }).join('');
}

function selectStore(id) {
  selectedStore = allStores.find(s => s.store_id === id);
  if (!selectedStore) return;
  document.getElementById('selStoreName').textContent =
    `${selectedStore.name_zh || ''} (${selectedStore.name_en || id}) — Now calling #${selectedStore.called_number ?? '?'}`;
  document.getElementById('ticketBox').style.display = 'block';
  document.getElementById('ticketResult').textContent = 'Enter your walk-in ticket number to estimate when you will be called.';
  document.getElementById('ticketInput').focus();
}

function closeTicket() {
  selectedStore = null;
  document.getElementById('ticketBox').style.display = 'none';
}

async function checkTicket() {
  if (!selectedStore) return;
  const t = parseInt(document.getElementById('ticketInput').value, 10);
  if (!t || t < 1) return;
  const res = await fetch(`/stores/${selectedStore.store_id}/predict?ticket=${t}`);
  const d = await res.json();
  const el = document.getElementById('ticketResult');
  if (d.state === 'already_called') {
    el.innerHTML = `Ticket <strong>#${t}</strong> has already been called (now calling #${d.called_number}).`;
  } else if (d.prediction) {
    const p = d.prediction;
    el.innerHTML = `Ticket <strong>#${t}</strong> (${d.tickets_ahead} groups ahead): ` +
      `Expected <strong>${Math.round(p.p50_min)} min</strong> (around <strong>${p.eta_p50_hkt} HKT</strong>) · ` +
      `Likely window: ${Math.round(p.p20_min)}–${Math.round(p.p80_min)} min (${p.eta_p20_hkt}–${p.eta_p80_hkt}).`;
  } else {
    el.textContent = `Status: ${d.state}`;
  }
}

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
