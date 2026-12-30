"""
colesurfs — Open-Meteo Marine API Fetcher (GFS-Wave forecasts)

Requests primary + secondary + tertiary swell partitions plus the wind-sea
partition and falls back to the base variable set on a 400. GFS uses a fallback chain of model
identifiers (ncep_gfswave025 is current — the Marine API requires the
resolution suffix). All spots go out in one multi-location call.

EURO is NOT served from here since v1.5 — it lives in waves_cmems.py.
"""
from datetime import datetime, timezone

import requests
from cache import ttl_cache, record_api_calls
from config import FORECAST_DAYS, TIMEZONE, SPOTS, COAST_TZ, coast_forecast_spots, m_to_ft
from wave_common import safe_float as _safe, rank_with_wind_sea, make_wave_record

MARINE_API = "https://marine-api.open-meteo.com/v1/marine"

# GFS wave model identifier chain — tried in order until one succeeds.
# ncep_gfswave025 is the correct current identifier (0.25° grid, confirmed via API docs).
# Legacy names retained as fallbacks in case of future API renames.
_GFS_MODEL_IDS  = ["ncep_gfswave025", "ncep_gfswave", "gfswave", "gfs_wave"]
_EURO_MODEL_IDS = ["ecmwf_wam025", "ecmwf_wam"]   # 025 suffix is the precise identifier

# Correct Open-Meteo variable names for swell partitions (confirmed via API docs).
# Secondary/tertiary use the prefix form, NOT the _2/_3 suffix form.
_WAVE_VARS_FULL = [
    "wave_height",                    "wave_period",                    "wave_peak_period",                "wave_direction",
    "swell_wave_height",              "swell_wave_period",              "swell_wave_direction",
    "secondary_swell_wave_height",    "secondary_swell_wave_period",    "secondary_swell_wave_direction",
    "tertiary_swell_wave_height",     "tertiary_swell_wave_period",     "tertiary_swell_wave_direction",
    "wind_wave_height",               "wind_wave_period",               "wind_wave_direction",
]

# Fallback: primary swell only + combined (for models that don't expose secondary/tertiary)
_WAVE_VARS_BASE = [
    "wave_height",       "wave_period",       "wave_peak_period",       "wave_direction",
    "swell_wave_height", "swell_wave_period", "swell_wave_direction",
    "wind_wave_height",  "wind_wave_period",  "wind_wave_direction",
]


def _build_components(sw_h,  sw_p,  sw_d,
                       sw_h2, sw_p2, sw_d2,
                       sw_h3, sw_p3, sw_d3,
                       ww_h=None, ww_p=None, ww_d=None):
    """Rank the swell partitions with the wind-sea partition (see
    wave_common.rank_with_wind_sea). Returns (components, wind_sea,
    displaced_swell); combined-sea values ride along on the record for CSC2
    only."""
    return rank_with_wind_sea([
        {"h_m": sw_h,  "p": sw_p,  "d": sw_d,  "type": "swell"},
        {"h_m": sw_h2, "p": sw_p2, "d": sw_d2, "type": "swell2"},
        {"h_m": sw_h3, "p": sw_p3, "d": sw_d3, "type": "swell3"},
    ], {"h_m": ww_h, "p": ww_p, "d": ww_d})


def _parse_response(data) -> list:
    """Parse the Open-Meteo hourly response dict into a list of per-timestep records."""
    hourly = data.get("hourly", {})
    times  = hourly.get("time", [])
    n      = len(times)

    def col(key):
        return [_safe(v) for v in hourly.get(key, [None] * n)]

    # Combined (total) sea — carried on the record for CSC2, never shown as
    # swell. Open-Meteo serves no wave_peak_period for GFS-Wave (null on every
    # row), so the combined period is the mean period.
    wh  = col("wave_height");  wp  = col("wave_period");  wp_peak = col("wave_peak_period");  wd  = col("wave_direction")
    # Swell partitions — preferred source (correct Open-Meteo naming)
    sh  = col("swell_wave_height");           sp  = col("swell_wave_period");           sd  = col("swell_wave_direction")
    sh2 = col("secondary_swell_wave_height"); sp2 = col("secondary_swell_wave_period"); sd2 = col("secondary_swell_wave_direction")
    sh3 = col("tertiary_swell_wave_height");  sp3 = col("tertiary_swell_wave_period");  sd3 = col("tertiary_swell_wave_direction")
    # Wind sea — WW3 files the whole sea here while the wind still drives it.
    wwh = col("wind_wave_height");            wwp = col("wind_wave_period");            wwd = col("wind_wave_direction")

    records = []
    for i in range(n):
        comps, wind_sea, displaced = _build_components(
            sh[i],  sp[i],  sd[i],
            sh2[i], sp2[i], sd2[i],
            sh3[i], sp3[i], sd3[i],
            wwh[i], wwp[i], wwd[i],
        )
        # Top-level fields come from the highest-energy swell component,
        # not the combined wave_height — consistent with what is displayed.
        primary = comps[0] if comps else None

        # No combined-sea fallback (removed v1.13.1). Since v1.13.4 the
        # wind-sea partition is a ranked candidate, so an empty `comps` means
        # nothing — swell or wind sea — cleared the 5 s floor. Honest-empty;
        # csc2.train tags these rows "missing".

        # Raw direction: always include the best available swell direction even
        # when components are filtered out (period < 6s etc.), so the map can
        # still draw an arrow showing where the swell is coming from.
        raw_dir = None
        if primary:
            raw_dir = primary["direction_deg"]
        else:
            # Pick the best raw swell partition direction (prefer primary swell)
            for _rd in [sd[i], sd2[i], sd3[i], wd[i]]:
                if _rd is not None:
                    raw_dir = _rd
                    break

        records.append(make_wave_record(
            times[i], comps, primary, raw_dir,
            wh[i], wp_peak[i] or wp[i], wd[i],
            wind_sea=wind_sea, displaced_swell=displaced,
        ))
    return records


@ttl_cache(ttl_seconds=3600)
def fetch_wave_forecast(lat: float, lon: float, model_key: str, tz: str | None = None) -> list | None:
    """
    Fetch hourly wave forecast from Open-Meteo Marine API (single location).
    Kept as fallback for individual spot retries; primary path is fetch_all_wave_forecasts().
    `tz` (keyword, part of the cache key) labels the hours; default TIMEZONE.
    """
    model_ids = _GFS_MODEL_IDS if model_key == "GFS" else _EURO_MODEL_IDS

    for model_id in model_ids:
        for var_list in [_WAVE_VARS_FULL, _WAVE_VARS_BASE]:
            params = {
                "latitude":      lat,
                "longitude":     lon,
                "hourly":        ",".join(var_list),
                "models":        model_id,
                "forecast_days": FORECAST_DAYS,
                "timezone":      tz or TIMEZONE,
            }
            try:
                record_api_calls("wave_forecast", 1)
                r = requests.get(MARINE_API, params=params, timeout=25,
                                 headers={"User-Agent": "ColeSurfs/1.0"})
                if r.status_code == 400:
                    tag = 'full' if var_list is _WAVE_VARS_FULL else 'base'
                    print(f"[models] {model_key}/{model_id} 400 with {tag} vars — next attempt…")
                    continue
                r.raise_for_status()
                data = r.json()
            except requests.exceptions.HTTPError as e:
                print(f"[models] {model_key}/{model_id} HTTP {e.response.status_code}: "
                      f"{e.response.text[:200]}")
                break  # HTTP error for this model_id — try next model_id
            except Exception as e:
                print(f"[models] {model_key}/{model_id} @ ({lat},{lon}): {e}")
                return None

            if data.get("error"):
                reason = data.get("reason", "?")
                print(f"[models] Open-Meteo error {model_key}/{model_id}: {reason}")
                # Swell partition error → retry with base vars
                if any(k in reason for k in ("secondary", "tertiary", "not available", "not exist", "swell")):
                    continue
                # Model not found → try next model_id
                print(f"[models] {model_key}/{model_id} not found — trying next ID…")
                break

            times = data.get("hourly", {}).get("time", [])
            if not times:
                return None

            print(f"[models] {model_key} OK via model_id={model_id}, vars={len(var_list)}")
            return _parse_response(data)

    print(f"[models] {model_key} all attempts exhausted for ({lat},{lon})")
    return None


def _served_run(model_id: str) -> str | None:
    """Initialisation time of the run Open-Meteo is serving for `model_id`,
    from its own metadata: "YYYY-MM-DDTHH:00Z", or None if it doesn't say.
    Asked twice: one dropped request would leave the forecast without a run
    for the hour it is cached."""
    for attempt in (1, 2):
        try:
            r = requests.get(f"https://marine-api.open-meteo.com/data/{model_id}/static/meta.json",
                             timeout=5, headers={"User-Agent": "ColeSurfs/1.0"})
            r.raise_for_status()
            t = datetime.fromtimestamp(r.json()["last_run_initialisation_time"], timezone.utc)
            return t.strftime("%Y-%m-%dT%H:00Z")
        except Exception as e:
            print(f"[wave_batch] {model_id} run metadata (try {attempt}): {type(e).__name__}: {e}")
    return None


# ─── Batch multi-location wave forecast ──────────────────────────────────────

@ttl_cache(ttl_seconds=3600, skip_none=True)
def fetch_all_wave_forecasts(model_key: str, coast: str = "east") -> dict | None:
    """
    Fetch wave forecasts for ALL buoy spots of `coast` in a single multi-location
    API call, labelled in that coast's time zone. Pass `coast` only for the west
    (a keyword is part of the cache key). Returns {spot_name: [per-timestep
    records]} or None on total failure.

    Uses comma-separated lat/lon — same pattern as wind.py's batched calls.
    Falls back to per-spot sequential calls if the batch request fails,
    so a single-spot error (e.g. one location over land) doesn't break everything.
    """
    model_ids = _GFS_MODEL_IDS if model_key == "GFS" else _EURO_MODEL_IDS
    spots = coast_forecast_spots(coast)

    lats = ",".join(str(s["lat"]) for s in spots)
    lons = ",".join(str(s["lon"]) for s in spots)
    n_spots = len(spots)

    for model_id in model_ids:
        for var_list in [_WAVE_VARS_FULL, _WAVE_VARS_BASE]:
            params = {
                "latitude":      lats,
                "longitude":     lons,
                "hourly":        ",".join(var_list),
                "models":        model_id,
                "forecast_days": FORECAST_DAYS,
                "timezone":      COAST_TZ[coast],
            }
            try:
                # read before the data: a run landing in between is understated
                # until the next fetch, never claimed early
                run = _served_run(model_id)
                record_api_calls("wave_forecast_batch", n_spots)
                r = requests.get(MARINE_API, params=params, timeout=60,
                                 headers={"User-Agent": "ColeSurfs/1.0"})
                if r.status_code == 400:
                    tag = 'full' if var_list is _WAVE_VARS_FULL else 'base'
                    print(f"[wave_batch] {model_key}/{model_id} 400 with {tag} vars — next attempt…")
                    continue
                r.raise_for_status()
                data = r.json()
            except requests.exceptions.HTTPError as e:
                print(f"[wave_batch] {model_key}/{model_id} HTTP {e.response.status_code}: "
                      f"{e.response.text[:200]}")
                break  # try next model_id
            except Exception as e:
                print(f"[wave_batch] {model_key}/{model_id}: {e}")
                # On any network error, fall back to per-spot
                return _fallback_per_spot(model_key, coast)

            # Open-Meteo returns a dict for 1 location, list for N>1
            if isinstance(data, dict):
                data = [data]

            if not data or not isinstance(data, list):
                continue

            # Check for API-level error
            if data[0].get("error"):
                reason = data[0].get("reason", "?")
                print(f"[wave_batch] API error {model_key}/{model_id}: {reason}")
                if any(k in reason for k in ("secondary", "tertiary", "not available", "not exist", "swell")):
                    continue   # retry with base vars
                break  # try next model_id

            # Verify we got data with time steps
            if not data[0].get("hourly", {}).get("time"):
                continue

            # Parse each location's response
            result = {}
            for i, spot in enumerate(spots):
                if i < len(data):
                    try:
                        rows = _parse_response(data[i])
                        if rows:
                            rows[0]["run"] = run   # wave_common.shown_run
                        result[spot["name"]] = rows
                    except Exception as e:
                        print(f"[wave_batch] parse error for {spot['name']}: {e}")
                        result[spot["name"]] = None
                else:
                    result[spot["name"]] = None

            print(f"[wave_batch] {model_key} OK via {model_id}, "
                  f"{len(var_list)} vars, {n_spots} spots in 1 call")
            return result

    # All model IDs exhausted — fall back to per-spot
    print(f"[wave_batch] {model_key} batch exhausted, trying per-spot fallback…")
    return _fallback_per_spot(model_key, coast)


def _fallback_per_spot(model_key: str, coast: str = "east") -> dict | None:
    """Fall back to individual per-spot fetches (sequential, each independently cached)."""
    result = {}
    any_success = False
    run = _served_run((_GFS_MODEL_IDS if model_key == "GFS" else _EURO_MODEL_IDS)[0])
    for s in coast_forecast_spots(coast):
        data = (fetch_wave_forecast(s["lat"], s["lon"], model_key) if coast == "east"
                else fetch_wave_forecast(s["lat"], s["lon"], model_key, tz=COAST_TZ[coast]))
        if data and run:
            data[0].setdefault("run", run)      # a list cached with its run keeps it
        result[s["name"]] = data
        if data is not None:
            any_success = True
    return result if any_success else None
