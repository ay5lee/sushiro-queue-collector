"""Future wait-time forecast & Visit Planner ("When should I take a ticket?").

Builds empirical 15-minute slot P20/P50/P80 wait-time profiles per
(store_id, day_type) directly from historical realized waits (including 0-wait
open snapshots so off-peak hours aren't biased upward), and inverts:

    t_take + expected_wait(store, day_type, t_take) ~= target_eat_time

Pure Python (stdlib only) so it stays fast, transparent, and testable without
heavy ML dependencies.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

from .labels import SnapshotPoint, build_store_day_labels, to_hk

# 15-minute slots from 10:30 (630) to 22:00 (1320) -> 46 slots
SLOT_START_MIN = 10 * 60 + 30  # 630
SLOT_END_MIN = 22 * 60  # 1320
SLOT_STEP_MIN = 15
NUM_SLOTS = (SLOT_END_MIN - SLOT_START_MIN) // SLOT_STEP_MIN  # 46

DAY_NAME_TO_WEEKDAY: dict[str, int] = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}


def parse_hhmm(value: str) -> int:
    """Parse 'HH:MM' into minutes since midnight (0..1439)."""
    text = value.strip()
    if ":" not in text:
        raise ValueError(f"Expected HH:MM, got {value!r}")
    h_s, m_s = text.split(":", 1)
    h, m = int(h_s), int(m_s)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid time {value!r}")
    return h * 60 + m


def format_hhmm(minutes: int) -> str:
    minutes = max(0, min(23 * 60 + 59, int(round(minutes))))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def day_type_for(weekday: int, minute_of_day: int) -> str:
    """Map (weekday, minute_of_day) -> 'weekday' or 'weekend'.

    Friday dinner (>= 17:00 HKT) behaves like weekend dinner; Friday lunch
    behaves like weekday lunch.
    """
    if weekday >= 5:
        return "weekend"
    if weekday == 4 and minute_of_day >= 17 * 60:
        return "weekend"
    return "weekday"


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _slot_index(minute_of_day: int) -> int | None:
    if minute_of_day < SLOT_START_MIN or minute_of_day >= SLOT_END_MIN:
        return None
    return (minute_of_day - SLOT_START_MIN) // SLOT_STEP_MIN


def _smooth_series(values: Sequence[float | None]) -> list[float]:
    """Light [0.2, 0.6, 0.2] smoothing over adjacent 15-minute slots, filling gaps."""
    n = len(values)
    # First fill isolated None slots via nearest non-None neighbor
    filled: list[float] = [0.0] * n
    known = [i for i, v in enumerate(values) if v is not None]
    if not known:
        return filled

    for i in range(n):
        if values[i] is not None:
            filled[i] = float(values[i])  # type: ignore[arg-type]
        else:
            # Linear interpolation between nearest left/right known slots
            left = max((k for k in known if k < i), default=None)
            right = min((k for k in known if k > i), default=None)
            if left is not None and right is not None:
                frac = (i - left) / (right - left)
                filled[i] = float(values[left]) * (1.0 - frac) + float(values[right]) * frac  # type: ignore[arg-type]
            elif left is not None:
                filled[i] = float(values[left])  # type: ignore[arg-type]
            else:
                filled[i] = float(values[right])  # type: ignore[arg-type]

    smoothed: list[float] = []
    for i in range(n):
        w_sum = 0.0
        v_sum = 0.0
        for offset, weight in ((-1, 0.2), (0, 0.6), (1, 0.2)):
            j = i + offset
            if 0 <= j < n:
                v_sum += filled[j] * weight
                w_sum += weight
        smoothed.append(round(max(0.0, v_sum / w_sum), 2))
    return smoothed


def build_visit_profiles(
    points: Sequence[SnapshotPoint],
    *,
    max_gap_minutes: float = 5.0,
) -> dict[str, Any]:
    """Build compact per-store 15-minute P20/P50/P80 wait profiles for visit planning.

    Includes BOTH:
      - `waiting_group > 0` snapshots labeled with realized `actual_wait_min`
      - `waiting_group == 0` snapshots (when store is open) as `0.0` min wait
    so off-peak afternoon / morning periods accurately forecast ~0m wait.
    """
    by_store_day: dict[tuple[str, str], list[SnapshotPoint]] = defaultdict(list)
    for pt in points:
        hk_date = to_hk(pt.polled_at).strftime("%Y-%m-%d")
        by_store_day[(pt.store_id, hk_date)].append(pt)

    # Buckets: (store_id, day_type, slot_idx) -> list[actual_wait_min]
    # Also track "all" as fallback when a specific day_type has sparse data.
    buckets: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    day_counts: dict[tuple[str, str], set[str]] = defaultdict(set)
    store_ids: set[str] = set()

    for (store_id, hk_date), day_pts in by_store_day.items():
        store_ids.add(store_id)

        # 1. Ground-truth waits for waiting_group > 0
        labels, _ = build_store_day_labels(day_pts, max_gap_minutes=max_gap_minutes)
        for lbl in labels:
            if lbl.status != "ok" or lbl.actual_wait_min is None:
                continue
            mod = lbl.hk_hour * 60 + lbl.hk_minute
            slot = _slot_index(mod)
            if slot is None:
                continue
            dt = day_type_for(lbl.weekday, mod)
            buckets[(store_id, dt, slot)].append(lbl.actual_wait_min)
            buckets[(store_id, "all", slot)].append(lbl.actual_wait_min)
            day_counts[(store_id, dt)].add(hk_date)
            day_counts[(store_id, "all")].add(hk_date)

        # 2. Zero-wait open snapshots (waiting_group == 0)
        for pt in day_pts:
            if pt.waiting_group is None or pt.waiting_group != 0:
                continue
            hk_dt = to_hk(pt.polled_at)
            mod = hk_dt.hour * 60 + hk_dt.minute
            slot = _slot_index(mod)
            if slot is None:
                continue
            dt = day_type_for(hk_dt.weekday(), mod)
            buckets[(store_id, dt, slot)].append(0.0)
            buckets[(store_id, "all", slot)].append(0.0)
            day_counts[(store_id, dt)].add(hk_date)
            day_counts[(store_id, "all")].add(hk_date)

    stores_out: dict[str, dict[str, Any]] = {}
    for sid in sorted(store_ids):
        store_entry: dict[str, Any] = {}
        for dt in ("weekday", "weekend", "all"):
            raw_p20: list[float | None] = []
            raw_p50: list[float | None] = []
            raw_p80: list[float | None] = []
            counts: list[int] = []

            for slot in range(NUM_SLOTS):
                vals = buckets.get((sid, dt, slot))
                if vals and len(vals) >= 3:
                    sv = sorted(vals)
                    raw_p20.append(_quantile(sv, 0.20))
                    raw_p50.append(_quantile(sv, 0.50))
                    raw_p80.append(_quantile(sv, 0.80))
                    counts.append(len(sv))
                else:
                    raw_p20.append(None)
                    raw_p50.append(None)
                    raw_p80.append(None)
                    counts.append(len(vals) if vals else 0)

            p50_s = _smooth_series(raw_p50)
            p20_s = [min(a, b) for a, b in zip(_smooth_series(raw_p20), p50_s)]
            p80_s = [max(a, b) for a, b in zip(_smooth_series(raw_p80), p50_s)]

            store_entry[dt] = {
                "days": len(day_counts.get((sid, dt), set())),
                "p20": p20_s,
                "p50": p50_s,
                "p80": p80_s,
                "counts": counts,
            }
        stores_out[sid] = store_entry

    return {
        "slot_start_min": SLOT_START_MIN,
        "slot_step_min": SLOT_STEP_MIN,
        "num_slots": NUM_SLOTS,
        "stores": stores_out,
    }


def _interp_slot_curve(
    curve: Sequence[float], minute_of_day: float, start_min: int, step_min: int
) -> float:
    """Linearly interpolate a 15-minute slot curve at `minute_of_day`."""
    # Slot i represents [start + i*step, start + (i+1)*step), centered at +step/2
    pos = (minute_of_day - (start_min + step_min / 2.0)) / step_min
    if pos <= 0:
        return float(curve[0])
    if pos >= len(curve) - 1:
        return float(curve[-1])
    lo = int(math.floor(pos))
    hi = lo + 1
    frac = pos - lo
    return float(curve[lo] * (1.0 - frac) + curve[hi] * frac)


def _lookup_wait(
    store_profile: dict[str, Any],
    weekday: int,
    minute_of_day: float,
    start_min: int,
    step_min: int,
) -> tuple[float, float, float, str, int]:
    """Return (p20, p50, p80, day_type_used, sample_days) at `minute_of_day`."""
    dt = day_type_for(weekday, int(minute_of_day))
    entry = store_profile.get(dt)
    if not entry or entry.get("days", 0) == 0:
        dt = "all"
        entry = store_profile.get("all")
    if not entry:
        return 0.0, 0.0, 0.0, "none", 0

    p20 = _interp_slot_curve(entry["p20"], minute_of_day, start_min, step_min)
    p50 = _interp_slot_curve(entry["p50"], minute_of_day, start_min, step_min)
    p80 = _interp_slot_curve(entry["p80"], minute_of_day, start_min, step_min)
    return p20, p50, p80, dt, int(entry.get("days", 0))


def plan_visit(
    profiles: dict[str, Any],
    *,
    store_id: str,
    target_time_hhmm: str,
    weekday: int,
) -> dict[str, Any] | None:
    """Invert expected wait curve to recommend when to take a ticket.

    Finds candidate `t_take <= target_time` (in 5-minute steps) minimizing
    `| (t_take + p50(t_take)) - target_time |`.
    """
    store_profile = (profiles.get("stores") or {}).get(store_id)
    if not store_profile:
        return None

    start_min = int(profiles.get("slot_start_min", SLOT_START_MIN))
    step_min = int(profiles.get("slot_step_min", SLOT_STEP_MIN))
    num_slots = int(profiles.get("num_slots", NUM_SLOTS))
    end_min = start_min + num_slots * step_min

    target_min = parse_hhmm(target_time_hhmm)
    clamped_target = max(start_min, min(end_min - 5, target_min))

    best_t = clamped_target
    best_diff = float("inf")
    best_tuple = (0.0, 0.0, 0.0, "all", 0)

    # Scan candidate ticket times in 5-minute increments from open up to target_min
    t = start_min
    while t <= clamped_target:
        p20, p50, p80, dt_used, sample_days = _lookup_wait(
            store_profile, weekday, float(t), start_min, step_min
        )
        call_p50 = t + p50
        diff = abs(call_p50 - clamped_target)
        # Prefer later ticket time on near-ties (<= 0.5m) so user doesn't arrive early
        if diff < best_diff - 0.5 or (abs(diff - best_diff) <= 0.5 and t > best_t):
            best_diff = diff
            best_t = t
            best_tuple = (p20, p50, p80, dt_used, sample_days)
        t += 5

    p20, p50, p80, dt_used, sample_days = best_tuple
    if sample_days >= 5:
        confidence = "high"
    elif sample_days >= 2:
        confidence = "medium"
    else:
        confidence = "low"

    # Build a clean 30-minute curve across the day for UI visualization
    curve: list[dict[str, Any]] = []
    for m in range(11 * 60, 21 * 60 + 30, 30):
        c20, c50, c80, _, _ = _lookup_wait(
            store_profile, weekday, float(m), start_min, step_min
        )
        curve.append(
            {
                "time_hkt": format_hhmm(m),
                "p20_min": round(c20, 1),
                "p50_min": round(c50, 1),
                "p80_min": round(c80, 1),
            }
        )

    return {
        "store_id": store_id,
        "target_eat_time_hkt": format_hhmm(clamped_target),
        "weekday": weekday,
        "day_type_used": dt_used,
        "sample_days": sample_days,
        "confidence": confidence,
        "recommended_ticket_time_hkt": format_hhmm(best_t),
        "expected_wait": {
            "p20_min": round(p20, 1),
            "p50_min": round(p50, 1),
            "p80_min": round(p80, 1),
        },
        "expected_call_time_hkt": {
            "p20": format_hhmm(round(best_t + p20)),
            "p50": format_hhmm(round(best_t + p50)),
            "p80": format_hhmm(round(best_t + p80)),
        },
        "daily_curve": curve,
    }
