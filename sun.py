"""
colesurfs — Sunrise/Sunset Calculator (local, no API dependency)

Uses the `astral` library to compute sunrise/sunset for the forecast period.
Replaces the browser-side Open-Meteo API call that was subject to 429 rate limiting.

Accuracy: within 1-2 minutes of NOAA solar calculator — more than sufficient
since the frontend pads sunrise/sunset by ±30 minutes for "first light"/"last light".
"""
from datetime import date, datetime, timedelta
from astral import LocationInfo
from astral.sun import sun
from zoneinfo import ZoneInfo

from config import FORECAST_DAYS


def compute_twilight(lat: float, lon: float, d: date, tz_name: str = "America/New_York") -> dict:
    """One day's four sun events at a point, as epoch ms: first light and
    last light (nautical twilight, sun 12° down), sunrise, sunset. Used by
    /weather (weather_field.py)."""
    from astral import Observer
    from astral.sun import dawn, dusk, sunrise, sunset
    tz = ZoneInfo(tz_name)
    ob = Observer(latitude=lat, longitude=lon, elevation=0)
    ev = {"first": dawn(ob, date=d, depression=12, tzinfo=tz), "rise": sunrise(ob, date=d, tzinfo=tz),
          "set": sunset(ob, date=d, tzinfo=tz), "last": dusk(ob, date=d, depression=12, tzinfo=tz)}
    return {k: int(v.timestamp() * 1000) for k, v in ev.items()}


def compute_sun_data(lat: float, lon: float,
                     tz_name: str = "America/New_York",
                     days: int | None = None) -> dict:
    """
    Compute sunrise/sunset for a location over the forecast period.

    Returns:
      {
        "2026-04-07": {"sunrise": "2026-04-07T06:18", "sunset": "2026-04-07T19:32"},
        ...
      }

    Format matches what the frontend's fetchSunData() expects after parsing.
    """
    if days is None:
        days = FORECAST_DAYS

    tz = ZoneInfo(tz_name)
    loc = LocationInfo(latitude=lat, longitude=lon, timezone=tz_name)

    result = {}
    today = datetime.now(tz).date()     # the place's date, not the server's
    for i in range(days):
        d = today + timedelta(days=i)
        try:
            s = sun(loc.observer, date=d, tzinfo=tz)
            result[d.isoformat()] = {
                "sunrise": s["sunrise"].strftime("%Y-%m-%dT%H:%M"),
                "sunset":  s["sunset"].strftime("%Y-%m-%dT%H:%M"),
            }
        except Exception:
            # Edge case: locations near poles can fail during polar day/night.
            # Not relevant for East Coast US but handle gracefully.
            pass

    return result
