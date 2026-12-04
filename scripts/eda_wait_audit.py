#!/usr/bin/env python3
"""Step 1 EDA & Baseline Audit for HK Sushiro queue wait-time prediction.

Connects read-only to Postgres, audits collected snapshot quality, builds
ground-truth realized wait-time labels from `called_number` progression, and
benchmarks:
  - Baseline 0: Official app `wait_minutes` from `storelist`
  - Baseline 1: Live empirical drain rate (waiting_group / rolling call rate)

Usage:
  DATABASE_URL=postgresql://sushiro:pass@localhost:5432/sushiro_queue \\
      python scripts/eda_wait_audit.py

  # Or inside the running Docker/Portainer poller container:
  docker compose exec poller python scripts/eda_wait_audit.py

  # Optional exports:
  python scripts/eda_wait_audit.py --days 14 --export-csv labeled_wait.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    import psycopg

from predictor.labels import (
    ErrorMetrics,
    LabeledSnapshot,
    SnapshotPoint,
    build_store_day_labels,
    compute_error_metrics,
    time_bucket,
    to_hk,
    wait_bucket,
)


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


def _fmt_metrics(label: str, m: ErrorMetrics | None) -> str:
    if m is None:
        return f"  {label:<24}  n=0"
    return (
        f"  {label:<24}  n={m.n:>6,}  "
        f"MAE={m.mae:>5.1f}m  MedAE={m.median_ae:>5.1f}m  "
        f"P90={m.p90_ae:>5.1f}m  RMSE={m.rmse:>5.1f}m  "
        f"Bias={m.bias:>+6.1f}m"
    )


def _query_overview(conn: psycopg.Connection[Any], days: int | None) -> dict[str, Any]:
    where = ""
    params: dict[str, Any] = {}
    if days is not None:
        where = "WHERE polled_at >= now() - make_interval(days => %(days)s)"
        params["days"] = days

    row = conn.execute(
        f"""
        SELECT
            COUNT(*)                                         AS total_rows,
            COUNT(DISTINCT store_id)                         AS stores_polled,
            COUNT(DISTINCT (polled_at AT TIME ZONE 'Asia/Hong_Kong')::date) AS hk_days,
            MIN(polled_at)                                   AS min_polled_at,
            MAX(polled_at)                                   AS max_polled_at,
            COUNT(*) FILTER (WHERE error IS NOT NULL)        AS error_rows,
            COUNT(*) FILTER (WHERE error IS NULL AND wait_minutes IS NULL)  AS null_wait,
            COUNT(*) FILTER (WHERE error IS NULL AND called_number IS NULL) AS null_called,
            COUNT(*) FILTER (WHERE error IS NULL AND queue_number IS NULL)  AS null_queue
        FROM queue_snapshots
        {where}
        """,
        params,
    ).fetchone()
    return dict(row) if row else {}


def _query_raw_json_audit(
    conn: psycopg.Connection[Any], sample_limit: int = 5000
) -> tuple[Counter[str], Counter[str]]:
    """Inspect groupqueues keys and storeStatus distribution on recent rows."""
    rows = conn.execute(
        """
        SELECT
            raw_json->'storelist'->>'storeStatus' AS store_status,
            raw_json->'groupqueues'               AS groupqueues
        FROM queue_snapshots
        WHERE error IS NULL
        ORDER BY polled_at DESC
        LIMIT %(limit)s
        """,
        {"limit": sample_limit},
    ).fetchall()

    status_counts: Counter[str] = Counter()
    queue_nonempty: Counter[str] = Counter()
    for r in rows:
        status_counts[r["store_status"] or "<null>"] += 1
        gq = r["groupqueues"]
        if isinstance(gq, dict):
            for k, v in gq.items():
                if isinstance(v, list) and len(v) > 0:
                    queue_nonempty[k] += 1
    return status_counts, queue_nonempty


def _query_stores(conn: psycopg.Connection[Any]) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT store_id, name_en, name_zh, region, is_active
        FROM stores
        """
    ).fetchall()
    return {r["store_id"]: dict(r) for r in rows}


def _query_snapshots(
    conn: psycopg.Connection[Any], days: int | None
) -> list[SnapshotPoint]:
    where = "WHERE error IS NULL"
    params: dict[str, Any] = {}
    if days is not None:
        where += " AND polled_at >= now() - make_interval(days => %(days)s)"
        params["days"] = days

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

    return [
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
        for r in rows
    ]


def _export_csv(path: Path, labels: list[LabeledSnapshot]) -> None:
    fieldnames = [
        "store_id",
        "hk_date",
        "polled_at",
        "hk_hour",
        "hk_minute",
        "weekday",
        "called_number",
        "called_mono",
        "waiting_group",
        "target_ticket",
        "app_wait_min",
        "actual_wait_min",
        "status",
        "called_at",
        "drain_15m_rate",
        "drain_30m_rate",
        "drain_15m_wait_min",
        "drain_30m_wait_min",
        "reservation_active",
        "store_status",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in labels:
            writer.writerow(
                {
                    "store_id": row.store_id,
                    "hk_date": row.hk_date,
                    "polled_at": row.polled_at.isoformat(),
                    "hk_hour": row.hk_hour,
                    "hk_minute": row.hk_minute,
                    "weekday": row.weekday,
                    "called_number": row.called_number,
                    "called_mono": row.called_mono,
                    "waiting_group": row.waiting_group,
                    "target_ticket": row.target_ticket,
                    "app_wait_min": row.app_wait_min,
                    "actual_wait_min": (
                        round(row.actual_wait_min, 2)
                        if row.actual_wait_min is not None
                        else ""
                    ),
                    "status": row.status,
                    "called_at": row.called_at.isoformat() if row.called_at else "",
                    "drain_15m_rate": (
                        round(row.drain_15m_rate, 4)
                        if row.drain_15m_rate is not None
                        else ""
                    ),
                    "drain_30m_rate": (
                        round(row.drain_30m_rate, 4)
                        if row.drain_30m_rate is not None
                        else ""
                    ),
                    "drain_15m_wait_min": (
                        round(row.drain_15m_wait_min, 2)
                        if row.drain_15m_wait_min is not None
                        else ""
                    ),
                    "drain_30m_wait_min": (
                        round(row.drain_30m_wait_min, 2)
                        if row.drain_30m_wait_min is not None
                        else ""
                    ),
                    "reservation_active": row.reservation_active,
                    "store_status": row.store_status or "",
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit Sushiro queue snapshots and benchmark wait-time baselines."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Postgres URL (defaults to DATABASE_URL env var or .env)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Only analyze the last N days (default: all data)",
    )
    parser.add_argument(
        "--max-gap-minutes",
        type=float,
        default=5.0,
        help="Max polling gap allowed before a target ticket call (default: 5.0)",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Optional path to export labeled rows as CSV",
    )
    parser.add_argument(
        "--export-summary-json",
        type=Path,
        default=None,
        help="Optional path to write a machine-readable JSON summary",
    )
    args = parser.parse_args()

    db_url = (
        args.database_url
        or os.environ.get("DATABASE_URL")
        or _load_dotenv_database_url()
    )
    if not db_url:
        print(
            "ERROR: DATABASE_URL not set. Pass --database-url or set DATABASE_URL.",
            file=sys.stderr,
        )
        return 1

    try:
        import psycopg
        from psycopg.rows import dict_row
    except ModuleNotFoundError:
        print(
            "ERROR: psycopg is not installed. Activate your venv (`pip install -r requirements.txt`) "
            "or run inside the poller container.",
            file=sys.stderr,
        )
        return 1

    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        overview = _query_overview(conn, args.days)
        if not overview or overview["total_rows"] == 0:
            print("No rows found in queue_snapshots.")
            return 0

        stores = _query_stores(conn)
        status_counts, queue_nonempty = _query_raw_json_audit(conn)
        snapshots = _query_snapshots(conn, args.days)

    # 1. Print collection health
    total_rows = overview["total_rows"]
    ok_rows = total_rows - overview["error_rows"]
    err_pct = 100.0 * overview["error_rows"] / total_rows
    min_hk = to_hk(overview["min_polled_at"]).strftime("%Y-%m-%d %H:%M HKT")
    max_hk = to_hk(overview["max_polled_at"]).strftime("%Y-%m-%d %H:%M HKT")

    print("=" * 78)
    print("1. COLLECTION HEALTH & COVERAGE")
    print("=" * 78)
    print(f"  Window:          {min_hk}  ->  {max_hk}")
    print(
        f"  Totals:          {total_rows:,} snapshots | {overview['stores_polled']} stores | "
        f"{overview['hk_days']} HK days"
    )
    print(f"  Errors:          {overview['error_rows']:,} ({err_pct:.2f}%)")
    if ok_rows > 0:
        print(
            f"  Nulls (ok rows): wait_minutes={overview['null_wait']:,} "
            f"({100*overview['null_wait']/ok_rows:.1f}%) | "
            f"called_number={overview['null_called']:,} "
            f"({100*overview['null_called']/ok_rows:.1f}%) | "
            f"queue_number={overview['null_queue']:,} "
            f"({100*overview['null_queue']/ok_rows:.1f}%)"
        )

    print("\n  Recent sample (up to 5,000 ok rows):")
    print(f"    storeStatus:   {dict(status_counts.most_common(8))}")
    print(f"    non-empty gq:  {dict(queue_nonempty.most_common(12))}")

    # 2. Group by (store_id, hk_date), compute polling gaps + ground-truth labels
    by_store_day: dict[tuple[str, str], list[SnapshotPoint]] = defaultdict(list)
    for pt in snapshots:
        hk_date = to_hk(pt.polled_at).strftime("%Y-%m-%d")
        by_store_day[(pt.store_id, hk_date)].append(pt)

    gaps_sec: list[float] = []
    gaps_over_5m = 0
    total_drops = 0
    max_drop = 0
    total_transitions = 0
    all_labels: list[LabeledSnapshot] = []

    for (_, _), pts in by_store_day.items():
        pts_sorted = sorted(pts, key=lambda p: p.polled_at)
        for a, b in zip(pts_sorted, pts_sorted[1:]):
            dt = (b.polled_at - a.polled_at).total_seconds()
            gaps_sec.append(dt)
            if dt > 300.0:
                gaps_over_5m += 1

        day_labels, mono = build_store_day_labels(
            pts_sorted, max_gap_minutes=args.max_gap_minutes
        )
        all_labels.extend(day_labels)
        total_drops += mono.drops
        max_drop = max(max_drop, mono.max_drop)
        total_transitions += mono.total_transitions

    if gaps_sec:
        gaps_sec.sort()
        med_gap = median(gaps_sec)
        p95_gap = gaps_sec[int(0.95 * (len(gaps_sec) - 1))]
    else:
        med_gap = p95_gap = 0.0

    status_tally = Counter(r.status for r in all_labels)
    ok_labels = [r for r in all_labels if r.status == "ok" and r.actual_wait_min is not None]

    print("\n" + "=" * 78)
    print("2. QUEUE SERIES & GROUND-TRUTH LABEL SUMMARY (waiting_group > 0)")
    print("=" * 78)
    print(
        f"  Polling cadence: median={med_gap:.1f}s | P95={p95_gap:.1f}s | "
        f"gaps > 5m={gaps_over_5m:,}"
    )
    drop_pct = (100.0 * total_drops / total_transitions) if total_transitions else 0.0
    print(
        f"  called_number:   {total_drops:,} mid-day drops out of {total_transitions:,} "
        f"transitions ({drop_pct:.2f}%), max_drop={max_drop}"
    )
    print(
        f"  Labeled rows:    total={len(all_labels):,} | "
        f"ok={status_tally['ok']:,} | "
        f"censored={status_tally['censored']:,} | "
        f"gap_tainted={status_tally['gap_tainted']:,}"
    )

    if ok_labels:
        waits = sorted(r.actual_wait_min for r in ok_labels if r.actual_wait_min is not None)
        print(
            f"  Actual wait:     median={median(waits):.1f}m | "
            f"P75={waits[int(0.75*(len(waits)-1))]:.1f}m | "
            f"P90={waits[int(0.90*(len(waits)-1))]:.1f}m | "
            f"max={waits[-1]:.1f}m"
        )

    # 3. Baseline 0 vs Baseline 1
    app_pairs = [
        (float(r.app_wait_min), r.actual_wait_min)
        for r in ok_labels
        if r.app_wait_min is not None and r.actual_wait_min is not None
    ]
    d15_pairs = [
        (r.drain_15m_wait_min, r.actual_wait_min)
        for r in ok_labels
        if r.drain_15m_wait_min is not None and r.actual_wait_min is not None
    ]
    d30_pairs = [
        (r.drain_30m_wait_min, r.actual_wait_min)
        for r in ok_labels
        if r.drain_30m_wait_min is not None and r.actual_wait_min is not None
    ]
    # Matched comparison where both App and Drain-30m are available
    matched_app = []
    matched_d30 = []
    for r in ok_labels:
        if (
            r.app_wait_min is not None
            and r.drain_30m_wait_min is not None
            and r.actual_wait_min is not None
        ):
            matched_app.append((float(r.app_wait_min), r.actual_wait_min))
            matched_d30.append((r.drain_30m_wait_min, r.actual_wait_min))

    print("\n" + "=" * 78)
    print("3. BASELINE BENCHMARK (vs. actual realized wait time)")
    print("=" * 78)
    m_app = compute_error_metrics(app_pairs)
    m_d15 = compute_error_metrics(d15_pairs)
    m_d30 = compute_error_metrics(d30_pairs)
    print(_fmt_metrics("Baseline 0: App wait", m_app))
    print(_fmt_metrics("Baseline 1a: Drain 15m", m_d15))
    print(_fmt_metrics("Baseline 1b: Drain 30m", m_d30))
    if matched_app:
        print("\n  Matched subset (where both App wait & Drain 30m exist):")
        print(_fmt_metrics("  App wait (matched)", compute_error_metrics(matched_app)))
        print(_fmt_metrics("  Drain 30m (matched)", compute_error_metrics(matched_d30)))

    # 4. Breakdown by actual wait bucket & time of day (for App wait)
    print("\n" + "=" * 78)
    print("4. APP ESTIMATE ERROR BY WAIT BUCKET & TIME OF DAY")
    print("=" * 78)
    by_wait: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_tod: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_store: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in ok_labels:
        if r.app_wait_min is None or r.actual_wait_min is None:
            continue
        pair = (float(r.app_wait_min), r.actual_wait_min)
        by_wait[wait_bucket(r.actual_wait_min)].append(pair)
        by_tod[time_bucket(r.hk_hour, r.hk_minute)].append(pair)
        by_store[r.store_id].append(pair)

    print("  By actual wait bucket:")
    for bucket in ("0-15m", "15-30m", "30-60m", "60m+"):
        print(_fmt_metrics(f"  {bucket}", compute_error_metrics(by_wait.get(bucket, []))))

    print("\n  By HK time of day:")
    for bucket in sorted(by_tod.keys()):
        print(_fmt_metrics(f"  {bucket}", compute_error_metrics(by_tod[bucket])))

    # 5. Top stores by sample count and worst App MAE
    store_metrics: list[tuple[str, ErrorMetrics]] = []
    for sid, pairs in by_store.items():
        em = compute_error_metrics(pairs)
        if em and em.n >= 50:
            store_metrics.append((sid, em))

    if store_metrics:
        print("\n" + "=" * 78)
        print("5. PER-STORE APP ACCURACY (top 5 worst MAE, stores with >= 50 samples)")
        print("=" * 78)
        for sid, em in sorted(store_metrics, key=lambda x: x[1].mae, reverse=True)[:5]:
            info = stores.get(sid, {})
            name = info.get("name_en") or info.get("name_zh") or sid
            label = f"{sid} {name[:18]}"
            print(_fmt_metrics(label, em))

    if args.export_csv:
        _export_csv(args.export_csv, all_labels)
        print(f"\nExported {len(all_labels):,} labeled rows -> {args.export_csv}")

    if args.export_summary_json:
        summary = {
            "overview": {
                k: (v.isoformat() if hasattr(v, "isoformat") else v)
                for k, v in overview.items()
            },
            "store_status": dict(status_counts),
            "nonempty_groupqueues": dict(queue_nonempty),
            "cadence": {
                "median_sec": round(med_gap, 2),
                "p95_sec": round(p95_gap, 2),
                "gaps_over_5m": gaps_over_5m,
            },
            "monotonicity": {
                "drops": total_drops,
                "max_drop": max_drop,
                "transitions": total_transitions,
            },
            "label_status": dict(status_tally),
            "baselines": {
                "app_wait": m_app.__dict__ if m_app else None,
                "drain_15m": m_d15.__dict__ if m_d15 else None,
                "drain_30m": m_d30.__dict__ if m_d30 else None,
            },
        }
        args.export_summary_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Exported JSON summary -> {args.export_summary_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
