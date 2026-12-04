#!/usr/bin/env python3
"""Chronological backtest for the Visit Planner / Future Forecast.

Splits Postgres history chronologically into earlier fit days and the most
recent `--val-days` held-out HK days, simulates planning visits every 30 min
across all stores, and reports how closely the actual call time matched the
user's target eat time (overall, by time of day, and by confidence level).

Zero ML dependencies (stdlib + psycopg) — runs in either `poller` or `predictor`
container:

  python scripts/backtest_planner.py --val-days 3
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predictor.labels import SnapshotPoint, time_bucket, to_hk
from predictor.planner import backtest_visit_planner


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


def _summarize(label: str, recs: Sequence[dict[str, Any]]) -> str:
    n = len(recs)
    if n == 0:
        return f"  {label:<24}  n=0"
    abs_errs = sorted(r["abs_error_min"] for r in recs)
    errs = [r["timing_error_min"] for r in recs]
    mae = sum(abs_errs) / n
    med = float(median(abs_errs))
    p90 = abs_errs[min(n - 1, int(math.floor(0.90 * (n - 1))))]
    bias = sum(errs) / n
    w10 = 100.0 * sum(1 for e in abs_errs if e <= 10.0) / n
    w15 = 100.0 * sum(1 for e in abs_errs if e <= 15.0) / n
    band = 100.0 * sum(1 for r in recs if r["in_band"]) / n
    return (
        f"  {label:<24}  n={n:>5,}  "
        f"MAE={mae:>4.1f}m  Med={med:>4.1f}m  P90={p90:>4.1f}m  "
        f"Bias={bias:>+5.1f}m  <=10m:{w10:>5.1f}%  <=15m:{w15:>5.1f}%  "
        f"InBand:{band:>5.1f}%"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chronologically backtest Visit Planner future forecasts."
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--days", type=int, default=None, help="Load only last N days")
    parser.add_argument(
        "--val-days",
        type=int,
        default=3,
        help="Number of most recent HK days to hold out for backtesting (default: 3)",
    )
    parser.add_argument(
        "--step-minutes",
        type=int,
        default=30,
        help="Evaluate target eat times every N minutes (default: 30)",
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
        import psycopg
        from psycopg.rows import dict_row
    except ModuleNotFoundError:
        print("ERROR: psycopg is not installed.", file=sys.stderr)
        return 1

    where = "WHERE error IS NULL"
    params: dict[str, Any] = {}
    if args.days is not None:
        where += " AND polled_at >= now() - make_interval(days => %(days)s)"
        params["days"] = args.days

    with psycopg.connect(db_url, row_factory=dict_row) as conn:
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
                raw_json->'storelist'->>'storeStatus' AS store_status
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
            store_status=r["store_status"],
        )
        for r in rows
    ]
    if not points:
        print("No snapshots found.")
        return 0

    all_dates = sorted({to_hk(p.polled_at).strftime("%Y-%m-%d") for p in points})
    if len(all_dates) <= args.val_days:
        print(
            f"ERROR: Need > {args.val_days} HK days to backtest (found {len(all_dates)}).",
            file=sys.stderr,
        )
        return 1

    val_dates = set(all_dates[-args.val_days :])
    fit_dates = all_dates[: -args.val_days]
    fit_pts = [p for p in points if to_hk(p.polled_at).strftime("%Y-%m-%d") not in val_dates]
    val_pts = [p for p in points if to_hk(p.polled_at).strftime("%Y-%m-%d") in val_dates]

    records = backtest_visit_planner(
        fit_pts, val_pts, target_step_minutes=args.step_minutes
    )

    print("=" * 96)
    print("VISIT PLANNER CHRONOLOGICAL BACKTEST")
    print("=" * 96)
    print(f"  Profile fit days ({len(fit_dates)}): {fit_dates[0]} .. {fit_dates[-1]}")
    print(f"  Backtest days    ({len(val_dates)}): {min(val_dates)} .. {max(val_dates)}")
    print(
        "  Metric: Timing Error = (actual_call_time - target_eat_time) when taking a ticket "
        "at recommended_ticket_time"
    )

    print("\n" + "=" * 96)
    print("1. OVERALL ACCURACY (all simulated visits vs. non-zero wait visits)")
    print("=" * 96)
    print(_summarize("All simulated visits", records))
    busy = [r for r in records if r["realized_wait"] > 0 or r["expected_wait_p50"] > 0]
    print(_summarize("Active-queue visits", busy))

    print("\n" + "=" * 96)
    print("2. BY CONFIDENCE LEVEL (verifying confidence badge predicts accuracy)")
    print("=" * 96)
    for lvl in ("high", "medium", "low"):
        sub = [r for r in records if r["confidence"] == lvl]
        print(_summarize(f"Confidence: {lvl.upper()}", sub))

    print("\n" + "=" * 96)
    print("3. BY TARGET EAT TIME OF DAY (HKT)")
    print("=" * 96)
    by_tod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        tb = time_bucket(r["target_mod"] // 60, r["target_mod"] % 60)
        by_tod[tb].append(r)
    for tb in sorted(by_tod.keys()):
        print(_summarize(tb, by_tod[tb]))

    print("\n" + "=" * 96)
    print("4. BY DAY TYPE")
    print("=" * 96)
    for dt in ("weekday", "weekend", "all"):
        sub = [r for r in records if r["day_type"] == dt]
        if sub:
            print(_summarize(dt, sub))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
