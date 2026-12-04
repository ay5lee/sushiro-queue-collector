"""Hong Kong General Holidays calendar (2026–2027) for queue modeling & planning.

Models two key HK dining demand effects:
  1. Public Holidays -> behave like weekends all day (lunch + dinner)
  2. Public Holiday Eves (night before a public holiday, >= 17:00 HKT) -> behave
     like Friday night / weekend dinner.

Additional dates can be injected via `EXTRA_HK_HOLIDAYS=YYYY-MM-DD,YYYY-MM-DD`.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta

# Official Hong Kong General Holidays (2026–2027)
HK_GENERAL_HOLIDAYS: dict[date, str] = {
    # 2026
    date(2026, 1, 1): "New Year's Day",
    date(2026, 2, 17): "Lunar New Year's Day",
    date(2026, 2, 18): "2nd day of Lunar New Year",
    date(2026, 2, 19): "3rd day of Lunar New Year",
    date(2026, 4, 3): "Good Friday",
    date(2026, 4, 4): "Day following Good Friday",
    date(2026, 4, 6): "Day following Ching Ming Festival",
    date(2026, 4, 7): "Day following Easter Monday",
    date(2026, 5, 1): "Labour Day",
    date(2026, 5, 25): "Day following Buddha's Birthday",
    date(2026, 6, 19): "Tuen Ng Festival",
    date(2026, 7, 1): "HKSAR Establishment Day",
    date(2026, 9, 26): "Day following Mid-Autumn Festival",
    date(2026, 10, 1): "National Day",
    date(2026, 10, 19): "Day following Chung Yeung Festival",
    date(2026, 12, 25): "Christmas Day",
    date(2026, 12, 26): "Boxing Day",
    # 2027
    date(2027, 1, 1): "New Year's Day",
    date(2027, 2, 6): "Lunar New Year's Day",
    date(2027, 2, 8): "Lunar New Year Holiday",
    date(2027, 2, 9): "Lunar New Year Holiday",
    date(2027, 3, 26): "Good Friday",
    date(2027, 3, 27): "Day following Good Friday",
    date(2027, 3, 29): "Easter Monday",
    date(2027, 4, 5): "Ching Ming Festival",
    date(2027, 5, 1): "Labour Day",
    date(2027, 5, 13): "Buddha's Birthday",
    date(2027, 6, 9): "Tuen Ng Festival",
    date(2027, 7, 1): "HKSAR Establishment Day",
    date(2027, 9, 16): "Day following Mid-Autumn Festival",
    date(2027, 10, 1): "National Day",
    date(2027, 10, 8): "Chung Yeung Festival",
    date(2027, 12, 25): "Christmas Day",
    date(2027, 12, 27): "Day following Christmas Day",
}


def _extra_holidays() -> set[date]:
    raw = os.environ.get("EXTRA_HK_HOLIDAYS", "").strip()
    if not raw:
        return set()
    out: set[date] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            out.add(date.fromisoformat(token))
        except ValueError:
            continue
    return out


def is_hk_public_holiday(d: date) -> bool:
    return d in HK_GENERAL_HOLIDAYS or d in _extra_holidays()


def hk_holiday_name(d: date) -> str | None:
    if d in HK_GENERAL_HOLIDAYS:
        return HK_GENERAL_HOLIDAYS[d]
    if d in _extra_holidays():
        return "Public Holiday"
    return None


def is_hk_holiday_eve(d: date) -> bool:
    """True when tomorrow is a HK public holiday (e.g., Dec 24, Dec 31)."""
    return is_hk_public_holiday(d + timedelta(days=1))


def is_weekend_like(hk_dt: datetime) -> bool:
    """True for Sat/Sun, HK Public Holidays (all day), Fri >= 17:00, and Holiday Eves >= 17:00."""
    d = hk_dt.date()
    wd = d.weekday()
    if wd >= 5 or is_hk_public_holiday(d):
        return True
    if hk_dt.hour >= 17 and (wd == 4 or is_hk_holiday_eve(d)):
        return True
    return False
