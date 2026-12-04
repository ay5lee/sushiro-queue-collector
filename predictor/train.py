"""Step 2 & 3: Train and chronologically validate wait-time prediction models.

Trains quantile HistGradientBoostingRegressor models (P20 / P50 / P80) on
historical Postgres snapshots, holds out the most recent `--val-days` HK days
for leak-free evaluation, and benchmarks directly against Sushiro's app estimate.

Usage:
  DATABASE_URL=postgresql://... python -m predictor.train --val-days 3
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
) -> tuple[Any, Any]:
    import numpy as np

    n = len(rows)
    d = len(ALL_FEATURES)
    X = np.empty((n, d), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    for i, r in enumerate(rows):
        X[i, :-1] = r.values
        # Unknown stores at inference time map to NaN (handled natively by HGBR).
        X[i, -1] = float(store_to_idx[r.store_id]) if r.store_id in store_to_idx else np.nan
        y[i] = float(r.actual_wait_min) if r.actual_wait_min is not None else np.nan
    return X, y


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
        description="Train & validate HK Sushiro wait-time quantile models."
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--days", type=int, default=None, help="Load only last N days")
    parser.add_argument(
        "--val-days",
        type=int,
        default=3,
        help="Number of most recent HK days to hold out for validation (default: 3)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=300,
        help="Max boosting iterations per quantile model (default: 300)",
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

    train_rows, val_rows, train_dates, val_dates = split_chronological(
        all_rows, val_days=args.val_days
    )

    store_ids = sorted({r.store_id for r in train_rows})
    store_to_idx = {sid: idx for idx, sid in enumerate(store_ids)}

    X_train, y_train = _to_matrix(train_rows, store_to_idx)
    X_val, y_val = _to_matrix(val_rows, store_to_idx)

    print("=" * 84)
    print("DATASET & CHRONOLOGICAL SPLIT")
    print("=" * 84)
    print(f"  Train days ({len(train_dates)}): {train_dates[0]} .. {train_dates[-1]}  ({len(train_rows):,} rows)")
    print(f"  Val days   ({len(val_dates)}): {val_dates[0]} .. {val_dates[-1]}  ({len(val_rows):,} rows)")
    print(f"  Features   ({len(ALL_FEATURES)}): {len(NUMERIC_FEATURES)} numeric + store_id (categorical)")

    cat_idx = [len(NUMERIC_FEATURES)]
    models: dict[str, Any] = {}
    preds: dict[str, Any] = {}

    for name, q in (("p20", 0.20), ("p50", 0.50), ("p80", 0.80)):
        print(f"Training {name} quantile model (q={q:.2f})...")
        reg = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=args.max_iter,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            categorical_features=cat_idx,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )
        reg.fit(X_train, y_train)
        models[name] = reg
        preds[name] = np.clip(reg.predict(X_val), 0.0, None)

    # Enforce monotonic quantiles p20 <= p50 <= p80
    p50 = preds["p50"]
    p20 = np.minimum(preds["p20"], p50)
    p80 = np.maximum(preds["p80"], p50)

    # Evaluate on held-out validation days
    app_pairs = [
        (float(r.app_wait_min), float(y_val[i]))
        for i, r in enumerate(val_rows)
        if r.app_wait_min is not None
    ]
    mod_pairs = [(float(p50[i]), float(y_val[i])) for i in range(len(val_rows))]

    m_app = compute_error_metrics(app_pairs)
    m_mod = compute_error_metrics(mod_pairs)

    cov_p80 = float(np.mean(y_val <= p80)) * 100.0
    cov_band = float(np.mean((y_val >= p20) & (y_val <= p80))) * 100.0
    avg_width = float(np.mean(p80 - p20))

    print("\n" + "=" * 84)
    print("HELD-OUT VALIDATION RESULTS (App Baseline vs. Model P50)")
    print("=" * 84)
    print(_fmt_row("Baseline 0: App wait", m_app))
    print(_fmt_row("Model v1: HGBR P50", m_mod))
    if m_app and m_mod:
        pct_gain = 100.0 * (m_app.mae - m_mod.mae) / m_app.mae
        print(f"\n  Overall MAE improvement: {m_app.mae:.1f}m -> {m_mod.mae:.1f}m ({pct_gain:+.1f}%)")
    print(
        f"  Interval calibration:    actual <= P80: {cov_p80:.1f}% (target ~80%) | "
        f"in [P20, P80]: {cov_band:.1f}% (target ~60%, avg width {avg_width:.1f}m)"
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
        print("TOP 5 WORST-APP STORES ON VAL SET (App vs. Model)")
        print("=" * 84)
        for sid, em_app in sorted(store_app_ranked, key=lambda x: x[1].mae, reverse=True)[:5]:
            info = stores.get(sid, {})
            name = info.get("name_en") or info.get("name_zh") or sid
            em_mod = compute_error_metrics(by_store_mod[sid])
            print(_fmt_compare(f"{sid} {name[:18]}", em_app, em_mod))

    if not args.no_save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "version": 1,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "train_dates": train_dates,
            "val_dates": val_dates,
            "feature_names": list(ALL_FEATURES),
            "store_to_idx": store_to_idx,
            "models": models,
            "val_metrics": {
                "app": m_app.__dict__ if m_app else None,
                "model_p50": m_mod.__dict__ if m_mod else None,
                "cov_p80_pct": round(cov_p80, 2),
                "cov_band_pct": round(cov_band, 2),
            },
        }
        joblib.dump(bundle, args.output)
        print(f"\nSaved trained model bundle -> {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
