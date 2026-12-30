"""
colesurfs — Copernicus Marine Service (CMEMS) EURO wave forecast fetcher.

Pulls the ECMWF WAM analysis+forecast product
  cmems_mod_glo_wav_anfc_0.083deg_PT3H-i
which publishes swell-partition fields (VHM0_SW1/SW2, VTM01_SW1/SW2,
VMDR_SW1/SW2) that Open-Meteo's ecmwf_wam025 endpoint does not expose.

Per-buoy geographic granularity: one CMEMS point-subset per region buoy.
All spots in a region share their region's buoy-location forecast. CMEMS
native cadence is 3-hourly; we linearly interpolate magnitudes and
circularly interpolate from-directions to produce an hourly grid that
matches the dashboard's display resolution.

Output record shape is identical to waves._parse_response so the frontend
treats CMEMS as a drop-in replacement. This is the site's only EURO wave
source (Open-Meteo's ecmwf_wam publishes no swell partitions).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone as dtz
from pathlib import Path
from zoneinfo import ZoneInfo

from cache import model_aware_cache, record_api_calls, refresh_wait
from config import FORECAST_DAYS, TIMEZONE, COAST_TZ, coast_forecast_spots
from wave_common import safe_float as _safe, rank_with_wind_sea, make_wave_record, euro_run_day

# copernicusmarine logs every subset at INFO plus a WARNING about "subset
# exceeds coords" when we pad the window past the forecast tail. Silence
# those — the [cmems] print lines below are the signal we care about.
logging.getLogger("copernicusmarine").setLevel(logging.ERROR)
logging.getLogger("copernicus_marine_client").setLevel(logging.ERROR)


CMEMS_PRODUCT = "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i"
CMEMS_VARS = [
    "VHM0", "VTPK", "VMDR",
    "VHM0_SW1", "VTM01_SW1", "VMDR_SW1",
    "VHM0_SW2", "VTM01_SW2", "VMDR_SW2",
    "VHM0_WW",  "VTM01_WW",  "VMDR_WW",
]

# Hard TTL is only the outage backstop — actual refresh is run-aware:
# the cache invalidates when a new CMEMS cycle publishes (~07/19 UTC, per
# MODEL_UPDATE_HOURS_UTC), so the warmer ingests each run within ~30 min
# of publication instead of a flat-TTL lag of up to 6 h. A re-fetch runs in
# the background (the dashboard's request waits ≤ 6 s for it, everything else
# waits it out) and a failed one serves the still-cached previous run for
# 15 min before trying again (cache.REFRESH_WAIT_S / REFRESH_BACKOFF_S).
_CMEMS_TTL_SECONDS = 86400

# CMEMS publishes VTM01_SW1/SW2 (spectral mean period m1) but no VTPK_SW*.
# Windy/Surfline/buoy-DPD use peak period Tp. For typical ocean swell
# spectra Tm01/Tp ≈ 0.83, so we scale Tm01 by 1/0.83 ≈ 1.20 for display.
_TM01_TO_TP = 1.20

_NY = ZoneInfo(TIMEZONE)


def _forecast_window_utc(tz: ZoneInfo = _NY) -> tuple[datetime, datetime]:
    """Today 00:00 in `tz` (New York) → +FORECAST_DAYS, expressed in UTC."""
    now_local = datetime.now(tz)
    start_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    end_local = start_local + timedelta(days=FORECAST_DAYS)
    return start_local.astimezone(dtz.utc), end_local.astimezone(dtz.utc)


def _lerp(a, b, f):
    if a is None and b is None: return None
    if a is None: return b
    if b is None: return a
    return a * (1 - f) + b * f


def _circ_lerp(a, b, f):
    """Interpolate two from-directions along the shorter arc."""
    if a is None and b is None: return None
    if a is None: return b
    if b is None: return a
    ra = math.radians(a); rb = math.radians(b)
    x = (1 - f) * math.cos(ra) + f * math.cos(rb)
    y = (1 - f) * math.sin(ra) + f * math.sin(rb)
    return math.degrees(math.atan2(y, x)) % 360.0


def _interpolate_to_hourly(raw: list[dict]) -> list[dict]:
    """Expand a sorted list of dicts at 3-hour spacing into 1-hour rows.
    Each dict carries a 'utc' datetime and CMEMS_VARS keys."""
    if not raw:
        return []
    out = [raw[0]]
    for i in range(len(raw) - 1):
        a = raw[i]
        b = raw[i + 1]
        gap = int(round((b["utc"] - a["utc"]).total_seconds() / 3600))
        if gap <= 1:
            out.append(b)
            continue
        for k in range(1, gap):
            frac = k / gap
            row = {"utc": a["utc"] + timedelta(hours=k)}
            for v in CMEMS_VARS:
                if v.startswith("VMDR"):
                    row[v] = _circ_lerp(a.get(v), b.get(v), frac)
                else:
                    row[v] = _lerp(a.get(v), b.get(v), frac)
            out.append(row)
        out.append(b)
    return out


def _build_components(sw_h, sw_p, sw_d,
                       sw_h2, sw_p2, sw_d2,
                       ww_h=None, ww_p=None, ww_d=None, wind_sea=True):
    """Rank the SW1/SW2 partitions with the wind-sea (WW) partition — see
    wave_common.rank_with_wind_sea. Returns (components, wind_sea,
    displaced_swell). wind_sea=False keeps the ranking swell-only.

    CMEMS publishes partition period as VTM01_* (spectral mean period m1),
    while Windy / Surfline / buoy-DPD display peak period Tp. For typical
    ocean spectra Tp ≈ Tm01 × (1 / 0.83). We apply a fixed 1.20 scalar to
    the partition period before display so the output aligns with those
    references. The underlying partition Hs and direction are unchanged.
    VTM01_WW takes the same scalar.

    The combined-sea fallback that used to populate this list when all
    partitions were filtered was removed in v1.5 — we display swell only.
    """
    return rank_with_wind_sea([
        {"h_m": sw_h,  "p": sw_p,  "d": sw_d,  "type": "swell"},
        {"h_m": sw_h2, "p": sw_p2, "d": sw_d2, "type": "swell2"},
    ], {"h_m": ww_h, "p": ww_p, "d": ww_d} if wind_sea else None,
        period_scale=_TM01_TO_TP)


def _rows_to_records(rows: list[dict], wind_sea: bool = True, tz: ZoneInfo = _NY) -> list[dict]:
    records = []
    for r in rows:
        t_local = r["utc"].astimezone(tz)
        time_str = t_local.strftime("%Y-%m-%dT%H:%M")

        comps, ws, displaced = _build_components(
            r.get("VHM0_SW1"), r.get("VTM01_SW1"), r.get("VMDR_SW1"),
            r.get("VHM0_SW2"), r.get("VTM01_SW2"), r.get("VMDR_SW2"),
            r.get("VHM0_WW"),  r.get("VTM01_WW"),  r.get("VMDR_WW"),
            wind_sea=wind_sea,
        )
        primary = comps[0] if comps else None

        raw_dir = primary["direction_deg"] if primary else None
        if raw_dir is None:
            for key in ("VMDR_SW1", "VMDR_SW2", "VMDR"):
                v = _safe(r.get(key))
                if v is not None:
                    raw_dir = v
                    break

        records.append(make_wave_record(
            time_str, comps, primary, raw_dir,
            _safe(r.get("VHM0")), _safe(r.get("VTPK")), _safe(r.get("VMDR")),
            wind_sea=ws, displaced_swell=displaced,
        ))
    return records


def _open_dataset(lat: float, lon: float, tz: ZoneInfo = _NY):
    """Ask copernicusmarine for a point subset of the ANFC forecast window.
    Returns an xarray.Dataset or raises."""
    try:
        import copernicusmarine as cm
    except ImportError as e:
        raise RuntimeError(
            "copernicusmarine not installed. `pip install copernicusmarine`"
        ) from e

    start_utc, end_utc = _forecast_window_utc(tz)
    # Pad by 3h (one native CMEMS tick) on each side so hourly interpolation
    # has valid neighbors around the local-midnight window boundaries.
    query_start = start_utc - timedelta(hours=3)
    query_end = end_utc + timedelta(hours=3)
    pad = 0.12  # ~1.5 cells at 0.083°; enough to pick up a neighboring ocean cell
    return cm.open_dataset(
        dataset_id=CMEMS_PRODUCT,
        variables=CMEMS_VARS,
        minimum_longitude=lon - pad, maximum_longitude=lon + pad,
        minimum_latitude=lat - pad, maximum_latitude=lat + pad,
        start_datetime=query_start.strftime("%Y-%m-%dT%H:%M:%S"),
        end_datetime=query_end.strftime("%Y-%m-%dT%H:%M:%S"),
    )


def _ocean_fallback(ds, ds_pt, lat: float, lon: float):
    """A nearshore buoy's nearest cell can be land (all NaN; Topanga
    Nearshore, 46268, was one until v3.1.10 dropped its forecast). Only then, the nearest cell in the fetched box that
    has data; any point whose nearest cell has data is left exactly as it was."""
    import numpy as np
    if "VHM0" not in getattr(ds, "data_vars", {}) or np.isfinite(ds_pt["VHM0"].values).any():
        return ds_pt
    v = ds["VHM0"]
    other = [d for d in v.dims if d not in ("latitude", "longitude")]
    wet = np.isfinite(v.values).any(axis=tuple(v.dims.index(d) for d in other)) if other else np.isfinite(v.values)
    if not wet.any():
        return ds_pt
    la, lo = ds["latitude"].values, ds["longitude"].values
    ii, jj = np.nonzero(wet if v.dims.index("latitude") < v.dims.index("longitude") else wet.T)
    k = int(np.argmin((la[ii] - lat) ** 2 + ((lo[jj] - lon) * np.cos(np.radians(lat))) ** 2))
    return ds.sel(latitude=la[ii[k]], longitude=lo[jj[k]])


def _extract_point_rows(ds, lat: float, lon: float) -> list[dict]:
    """From a 2D lat/lon × time xarray.Dataset, produce a list of raw rows
    (one per CMEMS 3-hourly step) at the nearest ocean cell to (lat, lon)."""
    import pandas as pd  # lazy: only when a fetch succeeds
    try:
        ds_pt = ds.sel(latitude=lat, longitude=lon, method="nearest")
    except Exception:
        ds_pt = ds.squeeze()
    else:
        ds_pt = _ocean_fallback(ds, ds_pt, lat, lon)

    time_name = None
    for cand in ("time", "valid_time"):
        if cand in ds_pt.coords:
            time_name = cand
            break
    if time_name is None:
        raise RuntimeError(f"no time coord in CMEMS point; coords={list(ds_pt.coords)}")

    times = pd.to_datetime(ds_pt[time_name].values, utc=True)
    if len(times) == 0:
        return []

    rows: list[dict] = []
    for i, t in enumerate(times):
        row = {"utc": t.to_pydatetime()}
        for v in CMEMS_VARS:
            if v in getattr(ds_pt, "data_vars", {}):
                try:
                    val = ds_pt[v].values.reshape(-1)[i]
                    row[v] = None if pd.isna(val) else float(val)
                except Exception:
                    row[v] = None
            else:
                row[v] = None
        rows.append(row)
    rows.sort(key=lambda r: r["utc"])
    return rows


def raw_rows_to_hourly_records(raw_rows: list[dict], wind_sea: bool = True) -> list[dict]:
    """Convert raw 3-hourly CMEMS point-series rows into dashboard-format
    hourly records. Shared with csc2/gee_backfill.py so any historical pull
    from GEE flows through the same processing as the live logger.

    Each input row must carry a 'utc' datetime (UTC-aware) plus the
    CMEMS_VARS keys with raw meters / seconds / degrees values (or None).
    Output records carry the same keys as waves._parse_response.
    wind_sea=False ranks the swell partitions alone (/gland).
    """
    return _rows_to_records(_interpolate_to_hourly(raw_rows), wind_sea=wind_sea)


# Which run a series is. The DAY is in the data (euro_run_day). The HOUR is
# not: both bulletins of a day end at the same hour. So the tail of the last
# series seen at each point is remembered: a day's first series is its 00Z run
# and stays 00Z however late it is fetched again, until its values change,
# which is the 12Z bulletin. A day first seen after its 12Z was due could be
# either: Copernicus's file listing then says which bulletin is the newest, and
# the day alone is the tag only when the listing can't be had.
_RUNS_PATH = Path(__file__).parent / ".cache" / "euro_runs.json"
_runs_lock = threading.Lock()
_listed_lock = threading.Lock()
_listed: dict = {"at": 0.0, "bulletin": None}


def _listed_hour(day: str) -> int | None:
    """The run hour of the newest bulletin Copernicus lists, when it is of
    `day` ("YYYY-MM-DD"). One listing answers every point for 10 minutes."""
    with _listed_lock:
        if not _listed["at"] or time.monotonic() - _listed["at"] > 600:
            try:
                from csc2.logger import latest_euro_bulletin    # it imports this module
                _listed["bulletin"] = latest_euro_bulletin(datetime.now(dtz.utc), timeout_s=20)
            except Exception as e:
                _listed["bulletin"] = None
                print(f"[cmems] bulletin listing: {type(e).__name__}: {e}")
            _listed["at"] = time.monotonic()
        b = _listed["bulletin"]
    return b[1] if b and b[0] == day.replace("-", "") else None


def _run_tag(lat: float, lon: float, raw: list[dict], now: datetime | None = None) -> str | None:
    """"YYYY-MM-DDTHH:00Z", "YYYY-MM-DD" (hour unknown), or None (no data)."""
    now = now or datetime.now(dtz.utc)
    rows = [r for r in raw if r.get("VHM0") is not None]
    if not rows:
        return None
    day = euro_run_day(rows[-1]["utc"])
    # the last two days of the run: in every window fetched while it is current
    tail = [(r["utc"].strftime("%Y%m%d%H"), *(None if r.get(v) is None else round(r[v], 3) for v in CMEMS_VARS))
            for r in rows if r["utc"] > rows[-1]["utc"] - timedelta(hours=48)]
    sig = hashlib.md5(json.dumps(tail).encode()).hexdigest()
    twelve_due = datetime(day.year, day.month, day.day, 20, 30, tzinfo=dtz.utc)
    key = f"{lat},{lon}"
    with _runs_lock:
        try:
            seen = json.loads(_RUNS_PATH.read_text())   # the CSC2 logger's process writes it too
        except (OSError, ValueError):
            seen = {}
        old = seen.get(key) or {}
        if old.get("day") != day.isoformat():
            hour = 0 if now < twelve_due else None
        elif old.get("sig") == sig:
            hour = old.get("hour")
        else:
            hour = 12 if now >= twelve_due else 0
        if hour is None:
            hour = _listed_hour(day.isoformat())
        new = {"day": day.isoformat(), "sig": sig, "hour": hour}
        if new != old:
            seen[key] = new
            tmp = None
            try:
                _RUNS_PATH.parent.mkdir(exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=_RUNS_PATH.parent, prefix=_RUNS_PATH.name + ".", suffix=".tmp")
                with os.fdopen(fd, "w") as f:
                    json.dump(seen, f)
                os.replace(tmp, _RUNS_PATH)
            except OSError as e:
                print(f"[cmems] run record not saved: {type(e).__name__}: {e}")
                if tmp and os.path.exists(tmp):
                    os.unlink(tmp)
    return day.isoformat() if hour is None else f"{day.isoformat()}T{hour:02d}:00Z"


# model_arg_index=99 exceeds the (lat, lon) args on purpose so the checker
# always sees the default "EURO" — this cache is EURO-only.
@model_aware_cache(hard_ttl=_CMEMS_TTL_SECONDS, model_arg_index=99, quiet=True)
def fetch_cmems_point(lat: float, lon: float, wind_sea: bool = True, tz: str | None = None) -> list | None:
    """Pull CMEMS wave forecast at a single lat/lon; return per-hour records
    in the waves._parse_response shape, or None on failure. wind_sea=False
    (keyword — it is part of the cache key) ranks swell partitions only.
    `tz` (keyword, also in the key) labels the hours and sets the window's
    first midnight; default TIMEZONE."""
    zone = ZoneInfo(tz) if tz else _NY
    t0 = time.monotonic()
    record_api_calls("cmems_wave_forecast", 1)
    try:
        ds = _open_dataset(lat, lon, zone)
    except Exception as e:
        print(f"[cmems] open_dataset ({lat:.3f},{lon:.3f}) {type(e).__name__}: {e}")
        return None

    try:
        raw = _extract_point_rows(ds, lat, lon)
    except Exception as e:
        print(f"[cmems] extract ({lat:.3f},{lon:.3f}) {type(e).__name__}: {e}")
        return None

    if not raw:
        return None

    hourly = _interpolate_to_hourly(raw)
    start_utc, end_utc = _forecast_window_utc(zone)
    hourly = [r for r in hourly if start_utc <= r["utc"] < end_utc]
    records = _rows_to_records(hourly, wind_sea=wind_sea, tz=zone)
    if records:
        records[0]["run"] = _run_tag(lat, lon, raw)   # travels with the data (wave_common.shown_run)
    elapsed = time.monotonic() - t0
    print(f"[cmems] ({lat:.3f},{lon:.3f}) {len(records)} rows in {elapsed:.1f}s")
    return records


# Run-aware invalidation on the wave-publication schedule (00Z/12Z cycles,
# available ~07/19 UTC). Wired after both modules exist to avoid an import
# cycle if wind.py ever grows a waves dependency.
from wind import make_new_run_checker as _make_new_run_checker
from config import MODEL_UPDATE_HOURS_UTC as _WAVE_HOURS
fetch_cmems_point._new_run_checker = _make_new_run_checker(_WAVE_HOURS)


def fetch_all_cmems_wave_forecasts(wait: float | None = None, coast: str = "east") -> dict | None:
    """Parallel-fetch CMEMS for every region buoy of `coast`, labelled in that
    coast's time zone. Returns {region_name: [hourly records]} or None if
    every buoy fails.

    Per-buoy results are cached individually by fetch_cmems_point, so this
    aggregator is cheap when all entries are warm. `wait` caps how long a buoy
    holding the previous run waits for a due re-fetch (cache.refresh_wait);
    None waits for the new run."""
    t0 = time.monotonic()
    result: dict = {}
    spots = coast_forecast_spots(coast)
    n = len(spots) or 1
    tz = None if coast == "east" else COAST_TZ[coast]   # the east key stays what it was

    def point(s):
        with refresh_wait(wait):
            if tz is None:
                return fetch_cmems_point(s["lat"], s["lon"])
            return fetch_cmems_point(s["lat"], s["lon"], tz=tz)

    with ThreadPoolExecutor(max_workers=min(8, n)) as pool:
        fut_to_spot = {pool.submit(point, s): s for s in spots}
        for fut in as_completed(fut_to_spot):
            s = fut_to_spot[fut]
            try:
                result[s["name"]] = fut.result(timeout=90)
            except Exception as e:
                print(f"[cmems_batch] {s['name']}: {e}")
                result[s["name"]] = None
    elapsed = time.monotonic() - t0
    any_ok = any(v is not None for v in result.values())
    ok_n = sum(1 for v in result.values() if v is not None)
    print(f"[cmems_batch] {coast}: {ok_n}/{n} buoys OK in {elapsed:.1f}s")
    return result if any_ok else None
