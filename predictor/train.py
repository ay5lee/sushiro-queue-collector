"""Step 2 & 3: Train and chronologically validate wait-time prediction models.

Model v2 predicts `minutes_per_group = actual_wait_min / waiting_group` weighted
by `waiting_group` (mathematically equivalent to exact minutes-space pinball loss
while preventing tree-leaf compression on 60m+ queues), and applies normalized
Conformalized Quantile Regression (CQR) on a held-out chronological calibration
window so P20/P80 intervals hit their target coverage.

Usage:
  DATABASE_URL=postgresql://... python -m predictor.train --val-days 3 --cal-days 2
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .features import (
    ALL_FEATURES,
    NUMERIC_FEATURES,
    FeatureRow,
    build_feature_rows_for_store_day,
)
from .labels import (
    ErrorMetrics,
    SnapshotPoint,
    compute_error_metrics,
    time_bucket,
    to_hk,
    wait_bucket,
)
from .planner import build_visit_profiles

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv_database_url() -> str | None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip() == "DATABASE_URL":
            return val.strip().strip('"').strip("'")
    return None


def split_chronological(
    rows: Sequence[FeatureRow], val_days: int
) -> tuple[list[FeatureRow], list[FeatureRow], list[str], list[str]]:
    """Split FeatureRows strictly by HK calendar date (last `val_days` for val)."""
    dates = sorted({r.hk_date for r in rows})
    if len(dates) <= val_days:
        raise ValueError(
            f"Need more than {val_days} distinct HK days to split (found {len(dates)}: {dates})"
        )
    val_date_list = dates[-val_days:]
    train_date_list = dates[:-val_days]
    val_set = set(val_date_list)
    train_rows = [r for r in rows if r.hk_date not in val_set]
    val_rows = [r for r in rows if r.hk_date in val_set]
    return train_rows, val_rows, train_date_list, val_date_list


def split_fit_cal_val(
    rows: Sequence[FeatureRow], *, cal_days: int, val_days: int
) -> tuple[
    list[FeatureRow],
    list[FeatureRow],
    list[FeatureRow],
    list[str],
    list[str],
    list[str],
]:
    """Chronological 3-way split: fit_days -> cal_days -> val_days.

    When `val_days == 0` (production retrain), all data is used for fit + cal.
    """
    if val_days > 0:
        train_rows, val_rows, _, val_dates = split_chronological(rows, val_days=val_days)
    else:
        train_rows = list(rows)
        val_rows = []
        val_dates = []

    if cal_days <= 0:
        fit_dates = sorted({r.hk_date for r in train_rows})
        return train_rows, [], val_rows, fit_dates, [], val_dates
    fit_rows, cal_rows, fit_dates, cal_dates = split_chronological(
        train_rows, val_days=cal_days
    )
    return fit_rows, cal_rows, val_rows, fit_dates, cal_dates, val_dates


def train_production_bundle(
    db_url: str,
    *,
    output_path: Path | None = None,
    days: int | None = 60,
    cal_days: int = 7,
    max_iter: int = 250,
    target_mode: str = "rate",
) -> dict[str, Any]:
    """Train a production Model v2+ bundle on Postgres snapshots and optionally save it.

    Uses all available days (up to `days`) for `fit + cal` (val_days=0) so live
    serving benefits from the most recent queue behavior. Uses a full 7-day
    calibration window once 14+ days are available to smooth weekday/weekend swings.
    """
    import joblib
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor

    points, _ = _fetch_snapshots_and_stores(db_url, days)
    if not points:
        raise RuntimeError("No snapshots found in queue_snapshots")

    by_store_day: dict[tuple[str, str], list[SnapshotPoint]] = defaultdict(list)
    for pt in points:
        by_store_day[(pt.store_id, to_hk(pt.polled_at).strftime("%Y-%m-%d"))].append(pt)

    all_rows: list[FeatureRow] = []
    for pts in by_store_day.values():
        all_rows.extend(build_feature_rows_for_store_day(pts))

    distinct_days = sorted({r.hk_date for r in all_rows})
    n_days = len(distinct_days)
    if n_days >= 14:
        eff_cal_days = min(cal_days, n_days - 7)
    elif n_days >= 6:
        eff_cal_days = min(cal_days, max(2, n_days // 3))
    else:
        eff_cal_days = max(0, n_days - 2)
    fit_rows, cal_rows, _, fit_dates, cal_dates, _ = split_fit_cal_val(
        all_rows, cal_days=eff_cal_days, val_days=0
    )

    store_ids = sorted({r.store_id for r in fit_rows})
    store_to_idx = {sid: idx for idx, sid in enumerate(store_ids)}

    X_fit, y_fit, wg_fit = _to_matrix(fit_rows, store_to_idx)
    X_cal, y_cal, wg_cal = _to_matrix(cal_rows, store_to_idx)

    if target_mode == "rate":
        y_fit_target = y_fit / np.maximum(wg_fit, 1.0)
        fit_weights = wg_fit
    else:
        y_fit_target = y_fit
        fit_weights = None

    cat_idx = [len(NUMERIC_FEATURES)]
    models: dict[str, Any] = {}
    raw_cal: dict[str, Any] = {}

    for name, q in (("p20", 0.20), ("p50", 0.50), ("p80", 0.80)):
        reg = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=max_iter,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=2.0,
            categorical_features=cat_idx,
            early_stopping=False,
            random_state=42,
        )
        reg.fit(X_fit, y_fit_target, sample_weight=fit_weights)
        models[name] = reg

        pred_cal = np.clip(reg.predict(X_cal), 0.0, None) if len(X_cal) else np.array([])
        if target_mode == "rate" and len(X_cal):
            pred_cal = pred_cal * wg_cal
        raw_cal[name] = pred_cal

    conformal = compute_conformal_scales(
        y_cal, raw_cal["p20"], raw_cal["p50"], raw_cal["p80"]
    )

    cal_metrics = None
    if len(X_cal):
        _, cal_p50, cal_p80 = apply_conformal_calibration(
            raw_cal["p20"], raw_cal["p50"], raw_cal["p80"], conformal
        )
        m_cal = compute_error_metrics(
            [(float(cal_p50[i]), float(y_cal[i])) for i in range(len(y_cal))]
        )
        m_app_cal = compute_error_metrics(
            [
                (float(cal_rows[i].app_wait_min), float(y_cal[i]))
                for i in range(len(cal_rows))
                if cal_rows[i].app_wait_min is not None
            ]
        )
        cal_gain_pct = None
        if m_cal and m_app_cal and m_app_cal.mae > 0:
            cal_gain_pct = round(100.0 * (m_app_cal.mae - m_cal.mae) / m_app_cal.mae, 1)
        cal_metrics = {
            "cal_p50_mae": round(m_cal.mae, 2) if m_cal else None,
            "cal_app_mae": round(m_app_cal.mae, 2) if m_app_cal else None,
            "cal_gain_pct": cal_gain_pct,
            "cal_p80_cov_pct": round(float(np.mean(y_cal <= cal_p80)) * 100.0, 1),
        }

    visit_profiles = build_visit_profiles(points)

    bundle: dict[str, Any] = {
        "version": 4,
        "target_mode": target_mode,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "fit_dates": fit_dates,
        "cal_dates": cal_dates,
        "val_dates": [],
        "train_rows": len(fit_rows),
        "cal_rows": len(cal_rows),
        "feature_names": list(ALL_FEATURES),
        "store_to_idx": store_to_idx,
        "models": models,
        "conformal": conformal,
        "cal_metrics": cal_metrics,
        "visit_profiles": visit_profiles,
    }

    if output_path is not None:
        import json

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        joblib.dump(bundle, tmp_path)
        tmp_path.replace(output_path)

        # Append compact drift / accuracy tracking entry alongside the model bundle
        history_path = output_path.parent / "metrics_history.jsonl"
        entry = {
            "trained_at": bundle["trained_at"],
            "version": bundle["version"],
            "fit_days": len(fit_dates),
            "cal_days": len(cal_dates),
            "train_rows": len(fit_rows),
            "store_count": len(store_to_idx),
            **(cal_metrics or {}),
        }
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    return bundle


def compute_conformal_scales(
    y_cal: Any,
    raw_p20: Any,
    raw_p50: Any,
    raw_p80: Any,
) -> dict[str, float]:
    """Compute normalized CQR offsets so P(y <= P80) ~= 0.80 and P(y >= P20) ~= 0.80."""
    import numpy as np

    if len(y_cal) == 0:
        return {"delta_lo": 0.0, "delta_hi": 0.0, "scale_floor": 5.0}

    scale_floor = 5.0
    scale = np.maximum(raw_p50, scale_floor)

    # One-sided conformal scores:
    #   hi: y <= raw_p80 + delta_hi * scale  <=>  (y - raw_p80) / scale <= delta_hi
    #   lo: y >= raw_p20 - delta_lo * scale  <=>  (raw_p20 - y) / scale <= delta_lo
    hi_scores = (y_cal - raw_p80) / scale
    lo_scores = (raw_p20 - y_cal) / scale

    delta_hi = float(np.quantile(hi_scores, 0.80))
    delta_lo = float(np.quantile(lo_scores, 0.80))
    return {
        "delta_lo": delta_lo,
        "delta_hi": delta_hi,
        "scale_floor": scale_floor,
    }


def apply_conformal_calibration(
    raw_p20: Any,
    raw_p50: Any,
    raw_p80: Any,
    cal: dict[str, float],
) -> tuple[Any, Any, Any]:
    """Apply conformal calibration and enforce 0 <= p20 <= p50 <= p80."""
    import numpy as np

    p50 = np.clip(raw_p50, 0.0, None)
    scale = np.maximum(p50, cal.get("scale_floor", 5.0))
    p20 = np.clip(raw_p20 - cal.get("delta_lo", 0.0) * scale, 0.0, None)
    p80 = np.clip(raw_p80 + cal.get("delta_hi", 0.0) * scale, 0.0, None)

    p20 = np.minimum(p20, p50)
    p80 = np.maximum(p80, p50)
    return p20, p50, p80


def predict_quantiles(
    bundle: dict[str, Any],
    X: Any,
    waiting_groups: Any,
) -> tuple[Any, Any, Any]:
    """Run P20 / P50 / P80 inference from a saved model bundle."""
    import numpy as np

    models = bundle["models"]
    target_mode = bundle.get("target_mode", "rate")

    raw_preds: dict[str, Any] = {}
    for name in ("p20", "p50", "p80"):
        pred = np.clip(models[name].predict(X), 0.0, None)
        if target_mode == "rate":
            pred = pred * waiting_groups
        raw_preds[name] = pred

    cal = bundle.get("conformal") or {"delta_lo": 0.0, "delta_hi": 0.0, "scale_floor": 5.0}
    return apply_conformal_calibration(
        raw_preds["p20"], raw_preds["p50"], raw_preds["p80"], cal
    )


def _fetch_snapshots_and_stores(
    db_url: str, days: int | None
) -> tuple[list[SnapshotPoint], dict[str, dict[str, Any]]]:
    import psycopg
    from psycopg.rows import dict_row

    where = "WHERE error IS NULL"
    params: dict[str, Any] = {}
    if days is not None:
        where += " AND polled_at >= now() - make_interval(days => %(days)s)"
        params["days"] = days

    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        store_rows = conn.execute(
            "SELECT store_id, name_en, name_zh, region FROM stores"
        ).fetchall()
        stores = {r["store_id"]: dict(r) for r in store_rows}

        snap_rows = conn.execute(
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

    points = [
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
        for r in snap_rows
    ]
    return points, stores


def _to_matrix(
    rows: Sequence[FeatureRow], store_to_idx: dict[str, int]
) -> tuple[Any, Any, Any]:
    import numpy as np

    n = len(rows)
    d = len(ALL_FEATURES)
    X = np.empty((n, d), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    wg = np.empty(n, dtype=np.float32)
    for i, r in enumerate(rows):
        X[i, :-1] = r.values
        X[i, -1] = float(store_to_idx[r.store_id]) if r.store_id in store_to_idx else np.nan
        y[i] = float(r.actual_wait_min) if r.actual_wait_min is not None else np.nan
        wg[i] = float(r.values[0])  # waiting_group is index 0
    return X, y, wg


def _fmt_row(label: str, m: ErrorMetrics | None) -> str:
    if m is None:
        return f"  {label:<24}  n=0"
    return (
        f"  {label:<24}  n={m.n:>6,}  "
        f"MAE={m.mae:>5.1f}m  MedAE={m.median_ae:>5.1f}m  "
        f"P90={m.p90_ae:>5.1f}m  RMSE={m.rmse:>5.1f}m  "
        f"Bias={m.bias:>+6.1f}m"
    )


def _fmt_compare(label: str, app_m: ErrorMetrics | None, mod_m: ErrorMetrics | None) -> str:
    if not app_m or not mod_m:
        return f"  {label:<24}  n=0"
    gain = app_m.mae - mod_m.mae
    pct = (100.0 * gain / app_m.mae) if app_m.mae > 0 else 0.0
    return (
        f"  {label:<24}  n={mod_m.n:>6,}  "
        f"App MAE={app_m.mae:>5.1f}m (Bias {app_m.bias:>+5.1f}m)  ->  "
        f"Model MAE={mod_m.mae:>5.1f}m (Bias {mod_m.bias:>+5.1f}m)  "
        f"[{pct:>+5.1f}%]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train & validate HK Sushiro wait-time quantile models (v2)."
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--days", type=int, default=None, help="Load only last N days")
    parser.add_argument(
        "--val-days",
        type=int,
        default=3,
        help="Most recent HK days held out for final validation (default: 3)",
    )
    parser.add_argument(
        "--cal-days",
        type=int,
        default=2,
        help="Most recent pre-val HK days used for conformal calibration (default: 2)",
    )
    parser.add_argument(
        "--target-mode",
        choices=("rate", "minutes"),
        default="rate",
        help="Predict 'rate' (minutes_per_group * waiting_group) or raw 'minutes' (default: rate)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=250,
        help="Boosting iterations per quantile model (default: 250)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/wait_model.joblib"),
        help="Path to save trained model bundle (default: models/wait_model.joblib)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run training & validation without writing a model file",
    )
    args = parser.parse_args()

    db_url = (
        args.database_url
        or os.environ.get("DATABASE_URL")
        or _load_dotenv_database_url()
    )
    if not db_url:
        print("ERROR: DATABASE_URL not set.", file=sys.stderr)
        return 1

    try:
        import joblib
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ModuleNotFoundError as exc:
        print(
            f"ERROR: Missing ML dependency ({exc.name}). Install via:\n"
            "  pip install -r requirements-ml.txt",
            file=sys.stderr,
        )
        return 1

    print("Loading snapshots from Postgres...")
    points, stores = _fetch_snapshots_and_stores(db_url, args.days)
    if not points:
        print("No snapshots found.", file=sys.stderr)
        return 1

    by_store_day: dict[tuple[str, str], list[SnapshotPoint]] = defaultdict(list)
    for pt in points:
        by_store_day[(pt.store_id, to_hk(pt.polled_at).strftime("%Y-%m-%d"))].append(pt)

    all_rows: list[FeatureRow] = []
    for pts in by_store_day.values():
        all_rows.extend(build_feature_rows_for_store_day(pts))

    fit_rows, cal_rows, val_rows, fit_dates, cal_dates, val_dates = split_fit_cal_val(
        all_rows, cal_days=args.cal_days, val_days=args.val_days
    )

    store_ids = sorted({r.store_id for r in fit_rows})
    store_to_idx = {sid: idx for idx, sid in enumerate(store_ids)}

    X_fit, y_fit, wg_fit = _to_matrix(fit_rows, store_to_idx)
    X_cal, y_cal, wg_cal = _to_matrix(cal_rows, store_to_idx)
    X_val, y_val, wg_val = _to_matrix(val_rows, store_to_idx)

    print("=" * 84)
    print("DATASET & CHRONOLOGICAL 3-WAY SPLIT")
    print("=" * 84)
    print(f"  Fit days ({len(fit_dates)}): {fit_dates[0]} .. {fit_dates[-1]}  ({len(fit_rows):,} rows)")
    if cal_dates:
        print(f"  Cal days ({len(cal_dates)}): {cal_dates[0]} .. {cal_dates[-1]}  ({len(cal_rows):,} rows)")
    print(f"  Val days ({len(val_dates)}): {val_dates[0]} .. {val_dates[-1]}  ({len(val_rows):,} rows)")
    print(f"  Target mode:  {args.target_mode} | Features ({len(ALL_FEATURES)}): {len(NUMERIC_FEATURES)} numeric + store_id")

    if args.target_mode == "rate":
        y_fit_target = y_fit / np.maximum(wg_fit, 1.0)
        fit_weights = wg_fit
    else:
        y_fit_target = y_fit
        fit_weights = None

    cat_idx = [len(NUMERIC_FEATURES)]
    models: dict[str, Any] = {}
    raw_cal: dict[str, Any] = {}
    raw_val: dict[str, Any] = {}

    for name, q in (("p20", 0.20), ("p50", 0.50), ("p80", 0.80)):
        print(f"Training {name} quantile model (q={q:.2f}, target={args.target_mode})...")
        reg = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=args.max_iter,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=2.0,
            categorical_features=cat_idx,
            early_stopping=False,
            random_state=42,
        )
        reg.fit(X_fit, y_fit_target, sample_weight=fit_weights)
        models[name] = reg

        pred_val = np.clip(reg.predict(X_val), 0.0, None)
        pred_cal = np.clip(reg.predict(X_cal), 0.0, None) if len(X_cal) else np.array([])
        if args.target_mode == "rate":
            pred_val = pred_val * wg_val
            pred_cal = pred_cal * wg_cal if len(X_cal) else pred_cal
        raw_val[name] = pred_val
        raw_cal[name] = pred_cal

    # Conformal calibration on unseen cal_days
    conformal = compute_conformal_scales(
        y_cal, raw_cal["p20"], raw_cal["p50"], raw_cal["p80"]
    )
    p20, p50, p80 = apply_conformal_calibration(
        raw_val["p20"], raw_val["p50"], raw_val["p80"], conformal
    )

    # Evaluate on held-out validation days
    app_pairs = [
        (float(r.app_wait_min), float(y_val[i]))
        for i, r in enumerate(val_rows)
        if r.app_wait_min is not None
    ]
    mod_pairs = [(float(p50[i]), float(y_val[i])) for i in range(len(val_rows))]

    m_app = compute_error_metrics(app_pairs)
    m_mod = compute_error_metrics(mod_pairs)

    raw_cov_p80 = float(np.mean(y_val <= np.maximum(raw_val["p80"], p50))) * 100.0
    cov_p80 = float(np.mean(y_val <= p80)) * 100.0
    cov_p20 = float(np.mean(y_val >= p20)) * 100.0
    cov_band = float(np.mean((y_val >= p20) & (y_val <= p80))) * 100.0
    avg_width = float(np.mean(p80 - p20))

    print("\n" + "=" * 84)
    print("HELD-OUT VALIDATION RESULTS (App Baseline vs. Model v2 P50)")
    print("=" * 84)
    print(_fmt_row("Baseline 0: App wait", m_app))
    print(_fmt_row(f"Model v2 ({args.target_mode}) P50", m_mod))
    if m_app and m_mod:
        pct_gain = 100.0 * (m_app.mae - m_mod.mae) / m_app.mae
        print(f"\n  Overall MAE improvement: {m_app.mae:.1f}m -> {m_mod.mae:.1f}m ({pct_gain:+.1f}%)")
    print(
        f"  Conformal offsets:       delta_lo={conformal['delta_lo']:+.3f} | "
        f"delta_hi={conformal['delta_hi']:+.3f}"
    )
    print(
        f"  P80 coverage (target 80%): raw={raw_cov_p80:.1f}% -> calibrated={cov_p80:.1f}%"
    )
    print(
        f"  Band [P20, P80]:           actual >= P20: {cov_p20:.1f}% (target 80%) | "
        f"in band: {cov_band:.1f}% (target 60%, avg width {avg_width:.1f}m)"
    )

    # Breakdown by wait bucket & time of day
    by_wait_app: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_wait_mod: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_tod_app: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_tod_mod: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_store_app: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_store_mod: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for i, r in enumerate(val_rows):
        if r.app_wait_min is None:
            continue
        actual = float(y_val[i])
        wb = wait_bucket(actual)
        tb = time_bucket(r.hk_hour, r.hk_minute)
        by_wait_app[wb].append((r.app_wait_min, actual))
        by_wait_mod[wb].append((float(p50[i]), actual))
        by_tod_app[tb].append((r.app_wait_min, actual))
        by_tod_mod[tb].append((float(p50[i]), actual))
        by_store_app[r.store_id].append((r.app_wait_min, actual))
        by_store_mod[r.store_id].append((float(p50[i]), actual))

    print("\n" + "=" * 84)
    print("BREAKDOWN BY ACTUAL WAIT BUCKET")
    print("=" * 84)
    for wb in ("0-15m", "15-30m", "30-60m", "60m+"):
        print(
            _fmt_compare(
                wb,
                compute_error_metrics(by_wait_app.get(wb, [])),
                compute_error_metrics(by_wait_mod.get(wb, [])),
            )
        )

    print("\n" + "=" * 84)
    print("BREAKDOWN BY HK TIME OF DAY")
    print("=" * 84)
    for tb in sorted(by_tod_app.keys()):
        print(
            _fmt_compare(
                tb,
                compute_error_metrics(by_tod_app[tb]),
                compute_error_metrics(by_tod_mod[tb]),
            )
        )

    store_app_ranked = []
    for sid, pairs in by_store_app.items():
        em = compute_error_metrics(pairs)
        if em and em.n >= 30:
            store_app_ranked.append((sid, em))

    if store_app_ranked:
        print("\n" + "=" * 84)
        print("TOP 5 WORST-APP STORES ON VAL SET (App vs. Model v2)")
        print("=" * 84)
        for sid, em_app in sorted(store_app_ranked, key=lambda x: x[1].mae, reverse=True)[:5]:
            info = stores.get(sid, {})
            name = info.get("name_en") or info.get("name_zh") or sid
            em_mod = compute_error_metrics(by_store_mod[sid])
            print(_fmt_compare(f"{sid} {name[:18]}", em_app, em_mod))

    if not args.no_save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "version": 2,
            "target_mode": args.target_mode,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "fit_dates": fit_dates,
            "cal_dates": cal_dates,
            "val_dates": val_dates,
            "feature_names": list(ALL_FEATURES),
            "store_to_idx": store_to_idx,
            "models": models,
            "conformal": conformal,
            "val_metrics": {
                "app": m_app.__dict__ if m_app else None,
                "model_p50": m_mod.__dict__ if m_mod else None,
                "cov_p80_pct": round(cov_p80, 2),
                "cov_p20_pct": round(cov_p20, 2),
                "cov_band_pct": round(cov_band, 2),
            },
        }
        joblib.dump(bundle, args.output)
        print(f"\nSaved trained model bundle -> {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
