"""Lightweight Hong Kong Observatory (HKO) Open Data weather client.

Uses HKO's free, no-API-key JSON endpoints:
  - rhrread: Current Hong Kong temperature & district rainfall
  - warnsum: Active weather warnings (Rainstorm Amber/Red/Black, Tropical Cyclone)

Cached in-memory for 15 minutes so it adds negligible overhead and never blocks
or fails requests if HKO is temporarily unreachable.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

logger = logging.getLogger(__name__)

HKO_RHRREAD_URL = (
    "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=rhrread&lang=en"
)
HKO_WARNSUM_URL = (
    "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=warnsum&lang=en"
)


@dataclass(frozen=True)
class HKWeather:
    temp_c: float | None
    max_rainfall_mm: float
    is_raining: bool
    warnings: tuple[str, ...]
    severe_warning: bool
    fetched_at: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["warnings"] = list(self.warnings)
        return d


def parse_hko_payloads(
    rhrread: dict[str, Any] | None,
    warnsum: dict[str, Any] | None,
    *,
    now_ts: float | None = None,
) -> HKWeather:
    """Parse raw HKO rhrread + warnsum JSON payloads into HKWeather."""
    temp_c: float | None = None
    max_rain = 0.0

    if isinstance(rhrread, dict):
        # Temperature: prefer Hong Kong Observatory station, else average available stations
        temps = (rhrread.get("temperature") or {}).get("data") or []
        if isinstance(temps, list) and temps:
            hko_vals = [
                float(t["value"])
                for t in temps
                if isinstance(t, dict)
                and t.get("place") == "Hong Kong Observatory"
                and t.get("value") is not None
            ]
            if hko_vals:
                temp_c = round(hko_vals[0], 1)
            else:
                all_vals = [
                    float(t["value"])
                    for t in temps
                    if isinstance(t, dict) and t.get("value") is not None
                ]
                if all_vals:
                    temp_c = round(sum(all_vals) / len(all_vals), 1)

        # Rainfall: max district hourly rainfall in mm
        rain_list = (rhrread.get("rainfall") or {}).get("data") or []
        if isinstance(rain_list, list):
            for item in rain_list:
                if not isinstance(item, dict):
                    continue
                val = item.get("max")
                if val is not None:
                    try:
                        max_rain = max(max_rain, float(val))
                    except (TypeError, ValueError):
                        pass

    warnings: list[str] = []
    severe = False
    if isinstance(warnsum, dict):
        for code, info in warnsum.items():
            if not isinstance(info, dict):
                continue
            name = str(info.get("name") or code)
            warnings.append(name)
            # Rainstorm (WRAIN) or Tropical Cyclone (WTCSGNL)
            if code in {"WRAIN", "WTCSGNL"}:
                severe = True

    return HKWeather(
        temp_c=temp_c,
        max_rainfall_mm=round(max_rain, 1),
        is_raining=max_rain >= 1.0,
        warnings=tuple(warnings),
        severe_warning=severe,
        fetched_at=now_ts if now_ts is not None else time.time(),
    )


class HKOWeatherCache:
    """Thread-safe-ish TTL cache (15 min default) for live HK weather."""

    def __init__(self, ttl_seconds: float = 900.0) -> None:
        self.ttl_seconds = ttl_seconds
        self._cached: HKWeather | None = None

    def get(self) -> HKWeather | None:
        now = time.time()
        if self._cached is not None and (now - self._cached.fetched_at) < self.ttl_seconds:
            return self._cached

        try:
            import httpx

            with httpx.Client(timeout=5.0) as client:
                r1 = client.get(HKO_RHRREAD_URL)
                r2 = client.get(HKO_WARNSUM_URL)
                d1 = r1.json() if r1.status_code == 200 else None
                d2 = r2.json() if r2.status_code == 200 else None
                if d1 is not None or d2 is not None:
                    self._cached = parse_hko_payloads(d1, d2, now_ts=now)
        except Exception as exc:  # noqa: BLE001
            logger.debug("HKO weather fetch failed: %s", exc)
        return self._cached
