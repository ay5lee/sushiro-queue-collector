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
from datetime import date, timedelta
from typing import Any, Sequence

from .hk_holidays import hk_holiday_name, is_hk_holiday_eve, is_hk_public_holiday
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


def day_type_for(
    weekday: int, minute_of_day: int, hk_date: date | None = None
) -> str:
    """Map (weekday, minute_of_day, hk_date) -> 'weekday' or 'weekend'.

    Weekend-like periods:
      - Saturday / Sunday (all day)
      - HK Public Holidays (all day)
      - Friday dinner (>= 17:00 HKT)
      - Night before a HK Public Holiday (>= 17:00 HKT)
    """
    if weekday >= 5:
        return "weekend"
    if hk_date is not None and is_hk_public_holiday(hk_date):
        return "weekend"
    if minute_of_day >= 17 * 60:
        if weekday == 4:
            return "weekend"
        if hk_date is not None and is_hk_holiday_eve(hk_date):
            return "weekend"
    return "weekday"


def holiday_note_for(hk_date: date | None, minute_of_day: int) -> str | None:
    """Return a user-facing HK holiday / holiday-eve note if applicable."""
    if hk_date is None:
        return None
    name = hk_holiday_name(hk_date)
    if name:
        return f"{name} (HK Public Holiday — using weekend forecast)"
    if minute_of_day >= 17 * 60 and is_hk_holiday_eve(hk_date):
        tmrw = hk_holiday_name(hk_date + timedelta(days=1)) or "Public Holiday"
        return f"Eve of {tmrw} (HK Holiday Eve — using weekend dinner forecast)"
    return None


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


def _weighted_quantile(pairs: Sequence[tuple[float, float]], q: float) -> float:
    """Compute weighted quantile from `(value, weight)` pairs."""
    if not pairs:
        return 0.0
    ordered = sorted(pairs, key=lambda x: x[0])
    total_w = sum(w for _, w in ordered)
    if total_w <= 0:
        return _quantile([v for v, _ in ordered], q)
    target = q * total_w
    acc = 0.0
    for val, w in ordered:
        acc += w
        if acc >= target:
            return float(val)
    return float(ordered[-1][0])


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
    recency_half_life_days: float = 14.0,
) -> dict[str, Any]:
    """Build compact per-store 15-minute P20/P50/P80 wait profiles for visit planning.

    Includes BOTH:
      - `waiting_group > 0` snapshots labeled with realized `actual_wait_min`
      - `waiting_group == 0` snapshots (when store is open) as `0.0` min wait
    so off-peak afternoon / morning periods accurately forecast ~0m wait.

    Applies exponential recency weighting (`recency_half_life_days`, default 14d)
    so the planner adapts quickly to new monthly Sushiro promo regimes.
    """
    by_store_day: dict[tuple[str, str], list[SnapshotPoint]] = defaultdict(list)
    for pt in points:
        hk_date = to_hk(pt.polled_at).strftime("%Y-%m-%d")
        by_store_day[(pt.store_id, hk_date)].append(pt)

    if by_store_day:
        latest_date = max(date.fromisoformat(d) for _, d in by_store_day.keys())
    else:
        latest_date = date.today()

    # Buckets: (store_id, day_type, slot_idx) -> list[(actual_wait_min, weight)]
    buckets: dict[tuple[str, str, int], list[tuple[float, float]]] = defaultdict(list)
    day_counts: dict[tuple[str, str], set[str]] = defaultdict(set)
    store_ids: set[str] = set()

    for (store_id, hk_date), day_pts in by_store_day.items():
        store_ids.add(store_id)
        hk_d = date.fromisoformat(hk_date)
        age_days = max(0, (latest_date - hk_d).days)
        weight = (
            math.pow(0.5, age_days / recency_half_life_days)
            if recency_half_life_days > 0
            else 1.0
        )

        # 1. Ground-truth waits for waiting_group > 0
        labels, _ = build_store_day_labels(day_pts, max_gap_minutes=max_gap_minutes)
        for lbl in labels:
            if lbl.status != "ok" or lbl.actual_wait_min is None:
                continue
            mod = lbl.hk_hour * 60 + lbl.hk_minute
            slot = _slot_index(mod)
            if slot is None:
                continue
            dt = day_type_for(lbl.weekday, mod, hk_d)
            buckets[(store_id, dt, slot)].append((lbl.actual_wait_min, weight))
            buckets[(store_id, "all", slot)].append((lbl.actual_wait_min, weight))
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
            dt = day_type_for(hk_dt.weekday(), mod, hk_d)
            buckets[(store_id, dt, slot)].append((0.0, weight))
            buckets[(store_id, "all", slot)].append((0.0, weight))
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
                    raw_p20.append(_weighted_quantile(vals, 0.20))
                    raw_p50.append(_weighted_quantile(vals, 0.50))
                    raw_p80.append(_weighted_quantile(vals, 0.80))
                    counts.append(len(vals))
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
    hk_date: date | None = None,
    surge_multiplier: float = 1.0,
) -> tuple[float, float, float, str, int]:
    """Return (p20, p50, p80, day_type_used, sample_days) at `minute_of_day`."""
    dt = day_type_for(weekday, int(minute_of_day), hk_date)
    entry = store_profile.get(dt)
    if not entry or entry.get("days", 0) == 0:
        dt = "all"
        entry = store_profile.get("all")
    if not entry:
        return 0.0, 0.0, 0.0, "none", 0

    mult = max(0.5, min(2.5, float(surge_multiplier)))
    p20 = _interp_slot_curve(entry["p20"], minute_of_day, start_min, step_min) * mult
    p50 = _interp_slot_curve(entry["p50"], minute_of_day, start_min, step_min) * mult
    p80 = _interp_slot_curve(entry["p80"], minute_of_day, start_min, step_min) * mult
    return p20, p50, p80, dt, int(entry.get("days", 0))


def compute_same_day_surge_multiplier(
    profiles: dict[str, Any],
    *,
    store_id: str,
    today_points: Sequence[SnapshotPoint],
    today_date: date,
    live_p50_min: float | None = None,
    max_gap_minutes: float = 5.0,
) -> tuple[float, int]:
    """Compare today's observed waits against this store's historical baseline.

    Uses Bayesian shrinkage toward 1.0 (prior_wait=20m) and clamps to [0.65, 2.2]
    so genuine promo/surge days (like a 2x menu launch) adjust today's forecast
    while noisy quiet periods stay near 1.0.
    """
    store_profile = (profiles.get("stores") or {}).get(store_id)
    if not store_profile or not today_points:
        return 1.0, 0

    start_min = int(profiles.get("slot_start_min", SLOT_START_MIN))
    step_min = int(profiles.get("slot_step_min", SLOT_STEP_MIN))
    weekday = today_date.weekday()

    obs_sum = 0.0
    base_sum = 0.0
    n_obs = 0

    # 1. Completed realized waits from earlier today (sampled every 5 min to avoid autocorrelation)
    labels, _ = build_store_day_labels(today_points, max_gap_minutes=max_gap_minutes)
    for lbl in labels:
        if lbl.status != "ok" or lbl.actual_wait_min is None:
            continue
        if lbl.hk_minute % 5 != 0:
            continue
        mod = lbl.hk_hour * 60 + lbl.hk_minute
        _, base_p50, _, _, _ = _lookup_wait(
            store_profile, weekday, float(mod), start_min, step_min, hk_date=today_date
        )
        if base_p50 >= 5.0 or lbl.actual_wait_min >= 10.0:
            obs_sum += lbl.actual_wait_min
            base_sum += max(base_p50, 5.0)
            n_obs += 1

    # 2. Latest live Model v2 prediction (weighted 3x since it reflects right now)
    if live_p50_min is not None and today_points:
        latest = max(today_points, key=lambda p: p.polled_at)
        hk_dt = to_hk(latest.polled_at)
        mod = hk_dt.hour * 60 + hk_dt.minute
        _, base_p50, _, _, _ = _lookup_wait(
            store_profile, weekday, float(mod), start_min, step_min, hk_date=today_date
        )
        if base_p50 >= 5.0 or live_p50_min >= 10.0:
            obs_sum += 3.0 * live_p50_min
            base_sum += 3.0 * max(base_p50, 5.0)
            n_obs += 1

    if n_obs == 0 or base_sum <= 0.0:
        return 1.0, 0

    # Bayesian shrinkage toward 1.0
    prior_minutes = 20.0
    ratio = (obs_sum + prior_minutes) / (base_sum + prior_minutes)
    clamped = max(0.65, min(2.2, ratio))
    return round(clamped, 2), n_obs


def compute_plan_confidence(
    *,
    sample_days: int,
    spread_min: float,
    day_type_used: str,
) -> dict[str, Any]:
    """Compute a 0-100% confidence score & level from sample support and P20-P80 spread.

    - High sample_days + tight P20-P80 spread -> High confidence
    - Few matching days OR wide day-to-day volatility -> Medium / Low confidence
    """
    # Data support factor: saturates smoothly toward 1.0 around 8+ matching days
    support = min(1.0, sample_days / 8.0)
    if day_type_used == "all":
        support *= 0.65

    # Volatility factor: half-width of [P20, P80] band; ±5m -> ~0.83, ±15m -> ~0.50, ±30m -> ~0.25
    half_spread = max(0.0, spread_min / 2.0)
    stability = 1.0 / (1.0 + (half_spread / 15.0))

    raw_score = 0.55 * support + 0.45 * stability
    score_pct = max(10, min(98, int(round(raw_score * 100))))

    if score_pct >= 70 and sample_days >= 4:
        level = "high"
    elif score_pct >= 45 and sample_days >= 2:
        level = "medium"
    else:
        level = "low"

    if half_spread <= 6.0:
        spread_desc = f"tight ±{round(half_spread)}m spread"
    elif half_spread <= 15.0:
        spread_desc = f"moderate ±{round(half_spread)}m spread"
    else:
        spread_desc = f"wide ±{round(half_spread)}m spread"

    day_label = f"{sample_days} {day_type_used} day" + ("s" if sample_days != 1 else "")
    return {
        "level": level,
        "score_pct": score_pct,
        "reason": f"{day_label} · {spread_desc}",
    }


def _blend_live(
    hist: tuple[float, float, float],
    live: tuple[float, float, float] | None,
    t_min: float,
    now_min: int | None,
    tau_minutes: float = 45.0,
) -> tuple[float, float, float]:
    """Smoothly blend live Model v2 prediction at `now_min` into historical curve."""
    if live is None or now_min is None or t_min < now_min:
        return hist
    dt = t_min - now_min
    w = math.exp(-dt / tau_minutes)
    p20 = w * live[0] + (1.0 - w) * hist[0]
    p50 = w * live[1] + (1.0 - w) * hist[1]
    p80 = w * live[2] + (1.0 - w) * hist[2]
    p20 = min(p20, p50)
    p80 = max(p80, p50)
    return p20, p50, p80


def plan_visit(
    profiles: dict[str, Any],
    *,
    store_id: str,
    target_time_hhmm: str,
    weekday: int,
    target_date: date | None = None,
    surge_multiplier: float = 1.0,
    now_minute: int | None = None,
    live_quantiles: tuple[float, float, float] | None = None,
) -> dict[str, Any] | None:
    """Invert expected wait curve to recommend when to take a ticket.

    Finds candidate `t_take <= target_time` (in 5-minute steps) minimizing
    `| (t_take + p50(t_take)) - target_time |`.

    When `now_minute` and `live_quantiles` are provided (same-day planning),
    anchors `t = now_minute` to the live Model v2 prediction and blends
    smoothly into the historical curve over ~45–90 minutes so near-term plans
    never contradict the live wait estimate.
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
    eff_weekday = target_date.weekday() if target_date is not None else weekday

    # When planning for today, only consider taking a ticket from `now_minute` onward.
    scan_start = start_min
    if now_minute is not None:
        scan_start = max(start_min, min(clamped_target, now_minute))

    candidates: list[int] = [scan_start]
    # Align subsequent candidates to 5-minute boundaries
    first_grid = ((scan_start // 5) + 1) * 5
    t = first_grid
    while t <= clamped_target:
        candidates.append(t)
        t += 5

    best_t = clamped_target
    best_diff = float("inf")
    best_tuple = (0.0, 0.0, 0.0, "all", 0)

    for cand in candidates:
        hp20, hp50, hp80, dt_used, sample_days = _lookup_wait(
            store_profile,
            eff_weekday,
            float(cand),
            start_min,
            step_min,
            hk_date=target_date,
            surge_multiplier=surge_multiplier,
        )
        p20, p50, p80 = _blend_live(
            (hp20, hp50, hp80), live_quantiles, float(cand), now_minute
        )
        call_p50 = cand + p50
        diff = abs(call_p50 - clamped_target)
        # Prefer later ticket time on near-ties (<= 0.5m) so user doesn't arrive early
        if diff < best_diff - 0.5 or (abs(diff - best_diff) <= 0.5 and cand > best_t):
            best_diff = diff
            best_t = cand
            best_tuple = (p20, p50, p80, dt_used, sample_days)

    p20, p50, p80, dt_used, sample_days = best_tuple
    conf = compute_plan_confidence(
        sample_days=sample_days,
        spread_min=max(0.0, p80 - p20),
        day_type_used=dt_used,
    )
    h_note = holiday_note_for(target_date, clamped_target)

    # Build a clean 30-minute curve across the day for UI visualization
    curve: list[dict[str, Any]] = []
    for m in range(11 * 60, 21 * 60 + 30, 30):
        hc20, hc50, hc80, _, _ = _lookup_wait(
            store_profile,
            eff_weekday,
            float(m),
            start_min,
            step_min,
            hk_date=target_date,
            surge_multiplier=surge_multiplier,
        )
        c20, c50, c80 = _blend_live(
            (hc20, hc50, hc80), live_quantiles, float(m), now_minute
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
        "target_date": target_date.isoformat() if target_date is not None else None,
        "weekday": eff_weekday,
        "day_type_used": dt_used,
        "holiday_note": h_note,
        "surge_multiplier": round(float(surge_multiplier), 2),
        "sample_days": sample_days,
        "confidence": conf["level"],
        "confidence_score_pct": conf["score_pct"],
        "confidence_reason": conf["reason"],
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


def backtest_visit_planner(
    fit_points: Sequence[SnapshotPoint],
    val_points: Sequence[SnapshotPoint],
    *,
    target_step_minutes: int = 30,
    max_gap_minutes: float = 5.0,
) -> list[dict[str, Any]]:
    """Chronologically backtest Visit Planner recommendations on held-out days.

    Builds visit profiles strictly from `fit_points`, then simulates a user
    planning visits every `target_step_minutes` (11:30..21:00 HKT) on each
    (store_id, hk_date) in `val_points`. Evaluates how early/late the user
    would actually have been called if they took a ticket at the recommended time.
    """
    profiles = build_visit_profiles(fit_points, max_gap_minutes=max_gap_minutes)

    val_by_store_day: dict[tuple[str, str], list[SnapshotPoint]] = defaultdict(list)
    for pt in val_points:
        hk_date = to_hk(pt.polled_at).strftime("%Y-%m-%d")
        val_by_store_day[(pt.store_id, hk_date)].append(pt)

    records: list[dict[str, Any]] = []
    for (store_id, hk_date), day_pts in sorted(val_by_store_day.items()):
        if not day_pts:
            continue
        weekday = to_hk(day_pts[0].polled_at).weekday()

        # Build lookup of realized wait by minute-of-day on this held-out day
        actual_by_mod: dict[int, float] = {}
        labels, _ = build_store_day_labels(day_pts, max_gap_minutes=max_gap_minutes)
        for lbl in labels:
            if lbl.status == "ok" and lbl.actual_wait_min is not None:
                actual_by_mod[lbl.hk_hour * 60 + lbl.hk_minute] = lbl.actual_wait_min
        for pt in day_pts:
            if pt.waiting_group == 0:
                hk_dt = to_hk(pt.polled_at)
                mod = hk_dt.hour * 60 + hk_dt.minute
                actual_by_mod.setdefault(mod, 0.0)

        if not actual_by_mod:
            continue

        for target_mod in range(11 * 60 + 30, 21 * 60 + 1, target_step_minutes):
            plan = plan_visit(
                profiles,
                store_id=store_id,
                target_time_hhmm=format_hhmm(target_mod),
                weekday=weekday,
            )
            if plan is None:
                continue

            rec_mod = parse_hhmm(plan["recommended_ticket_time_hkt"])
            # Find nearest actual observation within +/- 2 minutes of recommended time
            realized_wait: float | None = None
            for offset in (0, -1, 1, -2, 2):
                if (rec_mod + offset) in actual_by_mod:
                    realized_wait = actual_by_mod[rec_mod + offset]
                    break
            if realized_wait is None:
                continue

            actual_call_mod = rec_mod + realized_wait
            pred_call_p20 = rec_mod + plan["expected_wait"]["p20_min"]
            pred_call_p50 = rec_mod + plan["expected_wait"]["p50_min"]
            pred_call_p80 = rec_mod + plan["expected_wait"]["p80_min"]
            # Positive error = called LATER than desired target_eat_time
            timing_error = actual_call_mod - target_mod

            records.append(
                {
                    "store_id": store_id,
                    "hk_date": hk_date,
                    "weekday": weekday,
                    "day_type": plan["day_type_used"],
                    "target_mod": target_mod,
                    "rec_mod": rec_mod,
                    "confidence": plan["confidence"],
                    "confidence_score_pct": plan["confidence_score_pct"],
                    "expected_wait_p50": plan["expected_wait"]["p50_min"],
                    "realized_wait": realized_wait,
                    "timing_error_min": timing_error,
                    "abs_error_min": abs(timing_error),
                    "in_band": pred_call_p20 <= actual_call_mod <= pred_call_p80,
                    "under_p80": actual_call_mod <= pred_call_p80,
                    "pred_call_p50": pred_call_p50,
                    "actual_call_mod": actual_call_mod,
                }
            )

    return records
