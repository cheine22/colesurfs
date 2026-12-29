"""
colesurfs — conditions at a place and a past time

Answers "what were the swell, wind and tide at this point between these two
local times" (or over one day's daylight, when only the date is known) from
the same archives and rules the dashboard and the observed fun+ ledger use:

  swell   buoy observations under .csc_data/observations (fun_days._obs_files):
          partition 1/2 = spectral primary/secondary, partition 0 = combined
          stdmet, the primary's fallback (the precedence load_obs applies)
  wind    Open-Meteo historical-forecast, ecmwf_ifs (the fun+ wind archive's
          source), at the point itself
  tide    NOAA CO-OPS predictions with the spot's Surfline offsets
          (tide._annotate, the dashboard's correction)
  rating  swell_rules / wind_rules; the day's 3 h windows rated with the fun+
          ledger's rule (fun_days.classify_day), wind gate included

Two other sources for points no buoy here covers: kind=gland (G-Land: GFS-Wave
at /gland's offshore node, its own categories, its harmonic tide) and
kind=model (GFS-Wave at a caller-given offshore node, unrated).

Served by /api/conditions_at to loopback callers only (app.py), as are the
readings themselves over a run of days (readings_over, /api/buoy_readings).
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone as dtz
from zoneinfo import ZoneInfo

import requests
from astral import LocationInfo
from astral.sun import sun

import fun_days
import swell_rules
import tide
import wind_rules
from cache import record_api_calls, ttl_cache
from config import SPOTS, WIND_MODELS, m_to_ft, ms_to_mph

FT_PER_M = 3.28084
WIND_API = fun_days.HISTORICAL_API
MARINE_API = "https://marine-api.open-meteo.com/v1/marine"
GFS_WAVE_MODEL = "ncep_gfswave025"
CATS = swell_rules.CATEGORIES
FUN_IDX = CATS.index("FUN")
NEAREST_OBS_S = 90 * 60         # the ledger's tolerance, for a window or a short session
SETTLED_DAYS = 3                # older days never change upstream: cache them long


# ─── Small helpers ───────────────────────────────────────────────────────────

def _circ_mean(degs) -> float | None:
    degs = [d for d in degs if d is not None]
    if not degs:
        return None
    s = sum(math.sin(math.radians(d)) for d in degs)
    c = sum(math.cos(math.radians(d)) for d in degs)
    if abs(s) < 1e-9 and abs(c) < 1e-9:
        return None
    return round(math.degrees(math.atan2(s, c)) % 360, 0)


def _mean(xs, nd=1):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), nd) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def _cat(h, p):
    if h is None or p is None:
        return None
    return swell_rules.categorize(h, p)


def _local_key(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M")


def light_bounds(lat: float, lon: float, day: date, tz: ZoneInfo):
    """First / last light as the dashboard draws them: sunrise −30, sunset +30."""
    try:
        s = sun(LocationInfo(latitude=lat, longitude=lon).observer, date=day, tzinfo=tz)
    except Exception:
        return None
    return s["sunrise"] - fun_days.LIGHT_PAD, s["sunset"] + fun_days.LIGHT_PAD


def _region_of(buoy_id: str) -> str | None:
    for s in SPOTS:
        if s["buoy_id"] == buoy_id:
            return s["name"]
    return None


# ─── Archive reads, kept until their files change ───────────────────────────
# The archives under .csc_data/ grow while the server runs (observations every
# 30 min, the fun+ wind archive daily), so a month or year that can still
# change is read again whenever its files do; one that ended more than
# SETTLED_DAYS ago is kept for good.

_ARCHIVE_MAX = 96
_archive: OrderedDict = OrderedDict()     # key → (file signature, or None once settled; value)
_archive_lock = threading.Lock()


def _signature(paths) -> tuple:
    out = []
    for p in paths:
        try:
            st = p.stat()
        except OSError:
            continue
        out.append((str(p), st.st_mtime_ns, st.st_size))
    return tuple(out)


def _archived(key, settled: bool, paths, load):
    """load(files) for `key`, from memory while `paths()` (the files it reads)
    are unchanged; a settled key is never checked again."""
    with _archive_lock:
        hit = _archive.get(key)
        if hit is not None:
            _archive.move_to_end(key)
            if hit[0] is None:
                return hit[1]
    files = paths()
    sig = _signature(files)
    if hit is not None and hit[0] == sig:
        value = hit[1]
    else:
        value = load(files)
    with _archive_lock:
        _archive[key] = (None if settled else sig, value)
        _archive.move_to_end(key)
        while len(_archive) > _ARCHIVE_MAX:
            _archive.popitem(last=False)
    return value


def _settled(end: date) -> bool:
    """Whether a period that ran up to `end` (exclusive) ended SETTLED_DAYS ago."""
    return (datetime.now(dtz.utc).date() - end).days >= SETTLED_DAYS


# ─── Buoy observations ───────────────────────────────────────────────────────

def _obs_month(buoy_id: str, year: int, month: int):
    """Every partition 0/1/2 reading for one buoy-month, deduped the way
    fun_days.load_obs dedupes: later ingest wins on (valid_utc, partition)."""
    nxt = date(year + month // 12, month % 12 + 1, 1)
    return _archived(("obs", buoy_id, year, month), _settled(nxt),
                     lambda: fun_days._obs_files(buoy_id, {year}, {(year, month)}),
                     lambda files: _read_obs_month(files, year, month))


def _read_obs_month(files, year: int, month: int):
    import pandas as pd
    frames = []
    for f in files:
        try:
            df = pd.read_parquet(f)
        except Exception as e:
            print(f"[conditions_at] unreadable {f.name}: {e}")
            continue
        if not {"valid_utc", "partition", "hs_m", "tp_s"}.issubset(df.columns):
            continue
        if "dp_deg" not in df.columns:
            df["dp_deg"] = None
        cols = ["valid_utc", "partition", "hs_m", "tp_s", "dp_deg"]
        if "ingest_utc" in df.columns:
            cols.append("ingest_utc")
        frames.append(df[cols])
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df[df["partition"].isin([0, 1, 2])].dropna(subset=["hs_m", "tp_s"])
    if "ingest_utc" in df.columns:
        df = df.sort_values("ingest_utc", na_position="first")
    df = df.drop_duplicates(subset=["valid_utc", "partition"], keep="last")
    df["t_utc"] = pd.to_datetime(df["valid_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["t_utc"])
    df = df[(df["t_utc"].dt.year == year) & (df["t_utc"].dt.month == month)]
    return df if len(df) else None


def buoy_readings(buoy_id: str, t0: datetime, t1: datetime) -> list[dict]:
    """Readings in [t0, t1] (aware datetimes), one per timestamp:
    {t (UTC epoch s), h, p, d, h2, p2, d2, source}. The primary is the
    spectral partition 1, else the combined stdmet reading; the secondary is
    partition 2 when the spectral row has one."""
    import pandas as pd
    a, b = t0.astimezone(dtz.utc), t1.astimezone(dtz.utc)
    months, d = set(), date(a.year, a.month, 1)
    while d <= b.date():
        months.add((d.year, d.month))
        d = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
    parts = [m for m in (_obs_month(buoy_id, y, mo) for y, mo in sorted(months)) if m is not None]
    if not parts:
        return []
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["t_utc"] >= pd.Timestamp(a)) & (df["t_utc"] <= pd.Timestamp(b))]
    by_t: dict[float, dict] = {}
    for t, part, hs, tp, dp in zip(df["t_utc"], df["partition"], df["hs_m"],
                                   df["tp_s"], df["dp_deg"]):
        ep = t.timestamp()
        row = by_t.setdefault(ep, {})
        h = round(float(hs) * FT_PER_M, 2) if part in (1, 2) else m_to_ft(float(hs))
        dd = None if dp is None or (isinstance(dp, float) and math.isnan(dp)) else round(float(dp))
        row[int(part)] = (h, round(float(tp), 2), dd)
    out = []
    for ep in sorted(by_t):
        row = by_t[ep]
        prim = row.get(1) or row.get(0)
        sec = row.get(2) if 1 in row else None
        if not prim:
            continue
        out.append({"t": ep, "h": prim[0], "p": prim[1], "d": prim[2],
                    "h2": sec[0] if sec else None, "p2": sec[1] if sec else None,
                    "d2": sec[2] if sec else None,
                    "source": "spectral" if 1 in row else "stdmet"})
    return out


READINGS_MAX_DAYS = 45


def readings_over(buoys: list[str], d0: date, d1: date, tz_name: str) -> dict:
    """Every archived reading over the local days d0..d1, each day from the
    first of `buoys` that has any, and each day's bounds as UTC epochs (a day
    is 23 or 25 h where the clocks change). Archive files only, never upstream."""
    tz = ZoneInfo(tz_name)
    starts = [datetime(d.year, d.month, d.day, tzinfo=tz)
              for d in (d0 + timedelta(days=i) for i in range((d1 - d0).days + 2))]
    have = {b: buoy_readings(b, starts[0], starts[-1]) for b in buoys[:1]}
    days, rows = [], []
    for s, e in zip(starts, starts[1:]):
        a, z = s.timestamp(), e.timestamp()
        used = None
        for b in buoys:
            if b not in have:
                have[b] = buoy_readings(b, starts[0], starts[-1])
            inside = [r for r in have[b] if a <= r["t"] < z]
            if inside:
                used = b
                rows += [{**{k: r[k] for k in ("t", "h", "p", "d", "h2", "p2", "d2")},
                          "category": _cat(r["h"], r["p"]), "category2": _cat(r["h2"], r["p2"])}
                         for r in inside]
                break
        days.append({"date": s.date().isoformat(), "start": a, "end": z, "buoy": used})
    return {"tz": tz_name, "days": days, "readings": rows}


def _nearest(readings: list[dict], ep: float, tol: float = NEAREST_OBS_S):
    best = None
    for r in readings:
        dt = abs(r["t"] - ep)
        if dt <= tol and (best is None or dt < abs(best["t"] - ep)):
            best = r
    return best


GROUND_S = 9.0     # groundswell: the period the storm list and its reading look for


def _secondary(hs, ps, ds) -> dict:
    """The second swell's medians, rated alone (callers may rank the two
    swells their own way)."""
    h, p = round(_median(hs), 1), round(_median(ps), 1)
    return {"h_ft": h, "p_s": p, "d_deg": _circ_mean(ds), "category": _cat(h, p)}


def _swell_summary(readings: list[dict], tz: ZoneInfo) -> dict | None:
    if not readings:
        return None
    h = _median([r["h"] for r in readings])
    p = _median([r["p"] for r in readings])
    h2s = [r["h2"] for r in readings if r["h2"] is not None]
    energies = [(r["h"] * r["h"] * r["p"]) for r in readings
                if r["h"] is not None and r["h"] >= fun_days.PEAK_MIN_H_FT]
    peak = max(readings, key=lambda r: (r["h"] or 0) ** 2 * (r["p"] or 0))
    # The biggest groundswell reading: either partition, period >= GROUND_S.
    # The overall peak can be local wind sea; a storm's swell is in this one.
    ground = [(r["t"], r["h"], r["p"], r["d"]) for r in readings
              if r["h"] is not None and (r["p"] or 0) >= GROUND_S]
    ground += [(r["t"], r["h2"], r["p2"], r["d2"]) for r in readings
               if r.get("h2") is not None and (r.get("p2") or 0) >= GROUND_S]
    gpk = max(ground, key=lambda g: g[1] ** 2 * g[2]) if ground else None
    return {
        "n": len(readings),
        "primary": {"h_ft": round(h, 1) if h is not None else None,
                    "p_s": round(p, 1) if p is not None else None,
                    "d_deg": _circ_mean(r["d"] for r in readings),
                    "h_max_ft": round(max(r["h"] for r in readings), 1)},
        "secondary": (_secondary(h2s, [r["p2"] for r in readings if r["p2"] is not None],
                                 [r["d2"] for r in readings if r["h2"] is not None])
                      if len(h2s) >= max(1, len(readings) // 2) else None),
        "energy": round(_median(energies), 1) if energies else None,
        "peak": {"t": datetime.fromtimestamp(peak["t"], tz).isoformat(timespec="minutes"),
                 "h_ft": peak["h"], "p_s": peak["p"], "d_deg": peak["d"],
                 "energy": round(peak["h"] ** 2 * peak["p"], 1)},
        "peak_ground": ({"t": datetime.fromtimestamp(gpk[0], tz).isoformat(timespec="minutes"),
                         "h_ft": gpk[1], "p_s": gpk[2], "d_deg": gpk[3],
                         "energy": round(gpk[1] ** 2 * gpk[2], 1)} if gpk else None),
        "category": _cat(h, p),
        "spectral": any(r["source"] == "spectral" for r in readings),
    }


# ─── Wind ────────────────────────────────────────────────────────────────────

def _fetch_wind_day(lat: float, lon: float, day_iso: str, tz_name: str) -> dict | None:
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m",
        "wind_speed_unit": "ms", "timezone": tz_name,
        "start_date": day_iso, "end_date": day_iso,
        "models": WIND_MODELS["EURO"],
    }
    try:
        record_api_calls("conditions_at_wind", 1)
        r = requests.get(WIND_API, params=params, timeout=30,
                         headers={"User-Agent": "ColeSurfs/1.0"})
        r.raise_for_status()
        h = r.json().get("hourly") or {}
    except Exception as e:
        print(f"[conditions_at] wind {lat},{lon} {day_iso}: {e}")
        return None
    out = {}
    for i, t in enumerate(h.get("time") or []):
        spd = (h.get("wind_speed_10m") or [None])[i] if i < len(h.get("wind_speed_10m") or []) else None
        if spd is None:
            continue
        dirn = (h.get("wind_direction_10m") or [])[i] if i < len(h.get("wind_direction_10m") or []) else None
        gst = (h.get("wind_gusts_10m") or [])[i] if i < len(h.get("wind_gusts_10m") or []) else None
        out[t] = {"speed_mph": ms_to_mph(spd), "direction_deg": dirn,
                  "gust_mph": ms_to_mph(gst) if gst is not None else None}
    return out or None


@ttl_cache(ttl_seconds=180 * 86400, skip_none=True)
def _wind_day_settled(lat, lon, day_iso, tz_name):
    return _fetch_wind_day(lat, lon, day_iso, tz_name)


@ttl_cache(ttl_seconds=3600, skip_none=True)
def _wind_day_recent(lat, lon, day_iso, tz_name):
    return _fetch_wind_day(lat, lon, day_iso, tz_name)


def wind_hours(lat: float, lon: float, day: date, tz_name: str, today: date) -> dict:
    fn = _wind_day_settled if (today - day).days > SETTLED_DAYS else _wind_day_recent
    return fn(round(lat, 4), round(lon, 4), day.isoformat(), tz_name) or {}


def _wind_summary(hours: list[tuple[str, dict]], shore) -> dict | None:
    if not hours:
        return None
    recs = [r for _, r in hours]
    spd = _mean([r["speed_mph"] for r in recs])
    gst = _mean([r["gust_mph"] for r in recs])
    dirn = _circ_mean(r["direction_deg"] for r in recs)
    return {
        "speed_mph": spd, "gust_mph": gst, "direction_deg": dirn,
        "rating": wind_rules.categorize(spd, dirn, shore, gst) if shore is not None else None,
        "hours": [{"t": t, **r,
                   "rating": (wind_rules.categorize(r["speed_mph"], r["direction_deg"], shore,
                                                    r["gust_mph"]) if shore is not None else None)}
                  for t, r in hours],
    }


# ─── Tide ────────────────────────────────────────────────────────────────────

def _fetch_tide(station: str, begin: str, end: str):
    hourly, hilo = tide._fetch_station(station, begin, end)
    if not hourly:
        return None
    return {"hourly": hourly, "hilo": hilo}


@ttl_cache(ttl_seconds=365 * 86400, skip_none=True)
def _tide_raw(station: str, begin: str, end: str):
    return _fetch_tide(station, begin, end)


def tide_at(station: str, hi_off: int, lo_off: int, t0: datetime, t1: datetime,
            day: date) -> dict | None:
    """Corrected tide over [t0, t1] (naive local datetimes, the station's
    local time as CO-OPS serves it): heights at start / middle / end, the
    stage, where the middle sits in the day's range, and the day's corrected
    highs and lows."""
    begin = (day - timedelta(days=1)).strftime("%Y%m%d")
    end = (day + timedelta(days=1)).strftime("%Y%m%d")
    raw = _tide_raw(station, begin, end)
    if not raw:
        return None
    ann = tide._annotate(raw["hourly"], raw["hilo"], hi_off, lo_off)
    keys = sorted(ann)
    ts = [datetime.strptime(k, "%Y-%m-%dT%H:%M") for k in keys]
    hs = [ann[k]["height_ft"] for k in keys]
    epoch = datetime(1970, 1, 1)
    tsec = [(t - epoch).total_seconds() for t in ts]

    def at(t: datetime):
        return round(tide._interp_height(tsec, hs, t), 2)

    mid = t0 + (t1 - t0) / 2
    slope = at(mid + timedelta(minutes=20)) - at(mid - timedelta(minutes=20))
    day_hs = [h for t, h in zip(ts, hs) if t.date() == day]
    lo_h, hi_h = (min(day_hs), max(day_hs)) if day_hs else (None, None)
    h_mid = at(mid)
    events = []
    for ev in raw["hilo"]:
        try:
            et = datetime.strptime(ev["t"], "%Y-%m-%d %H:%M")
        except (KeyError, ValueError):
            continue
        typ = ev.get("type", "")
        et = et + timedelta(minutes=hi_off if typ == "H" else lo_off)
        if timedelta(hours=-6) <= et - datetime(day.year, day.month, day.day) <= timedelta(hours=30):
            events.append({"t": et.isoformat(timespec="minutes"), "type": typ,
                           "h_ft": round(float(ev["v"]), 1)})
    return {
        "station": station,
        "start_ft": at(t0), "mid_ft": h_mid, "end_ft": at(t1),
        "stage": "rising" if slope > 0.02 else "falling" if slope < -0.02 else "slack",
        "pct": (round((h_mid - lo_h) / (hi_h - lo_h) * 100)
                if lo_h is not None and hi_h - lo_h > 0.01 else None),
        "day_low_ft": lo_h, "day_high_ft": hi_h,
        "events": sorted(events, key=lambda e: e["t"]),
    }


# ─── The day's fun+ windows (fun_days.classify_day, window by window) ────────

def _region_wind_year(region: str, year: int):
    return _archived(("wind", region, year), _settled(date(year + 1, 1, 1)),
                     lambda: [fun_days._wind_year_path(year)],
                     lambda files: fun_days.region_wind_hours(region, fun_days.load_wind([year])))


def day_windows(buoy_id: str, lat: float, lon: float, day: date,
                tz: ZoneInfo, readings: list[dict], gate: bool = True) -> list[dict]:
    bounds = light_bounds(lat, lon, day, tz)
    region = _region_of(buoy_id) if gate else None
    ok, known = (_region_wind_year(region, day.year) if region else (set(), set()))
    out = []
    for hh in fun_days.WINDOW_HOURS:
        w0 = datetime(day.year, day.month, day.day, hh, tzinfo=tz)
        w1 = w0 + timedelta(hours=fun_days.STRIDE_H)
        if bounds and (w1 <= bounds[0] or w0 >= bounds[1]):
            continue
        r = _nearest(readings, w0.timestamp())
        cat = _cat(r["h"], r["p"]) if r else None
        key = _local_key(w0)
        wind_ok = (key in ok) if key in known else None
        h2 = r.get("h2") if r else None
        out.append({"start": w0.isoformat(timespec="minutes"),
                    "end": w1.isoformat(timespec="minutes"),
                    "category": cat,
                    "h_ft": r["h"] if r else None, "p_s": r["p"] if r else None,
                    "d_deg": r["d"] if r else None,
                    # the reading's second swell (spectral rows only), rated alone
                    "h2_ft": h2, "p2_s": r.get("p2") if h2 is not None else None,
                    "d2_deg": r.get("d2") if h2 is not None else None,
                    "category2": _cat(h2, r.get("p2")) if h2 is not None else None,
                    "wind_ok": wind_ok,
                    "fun": bool(cat and CATS.index(cat) >= FUN_IDX and wind_ok is not False)})
    return out


# ─── G-Land and model points ─────────────────────────────────────────────────

def _marine_hours(lat: float, lon: float, d0: date, d1: date, tz_name: str,
                  model: str = GFS_WAVE_MODEL):
    params = {"latitude": lat, "longitude": lon, "models": model,
              "hourly": ",".join(["swell_wave_height", "swell_wave_period", "swell_wave_direction",
                                  "secondary_swell_wave_height", "secondary_swell_wave_period",
                                  "secondary_swell_wave_direction", "wave_height"]),
              "start_date": d0.isoformat(), "end_date": d1.isoformat(), "timezone": tz_name}
    try:
        record_api_calls("conditions_at_marine", 1)
        r = requests.get(MARINE_API, params=params, timeout=30)
        r.raise_for_status()
        return r.json().get("hourly") or {}
    except Exception as e:
        print(f"[conditions_at] marine {lat},{lon}: {e}")
        return None


@ttl_cache(ttl_seconds=180 * 86400, skip_none=True)
def _marine_settled(lat, lon, d0_iso, d1_iso, tz_name, model=GFS_WAVE_MODEL):
    return _marine_hours(lat, lon, date.fromisoformat(d0_iso), date.fromisoformat(d1_iso), tz_name, model)


def model_readings(lat, lon, t0: datetime, t1: datetime, tz: ZoneInfo) -> list[dict]:
    args = (round(lat, 3), round(lon, 3), t0.date().isoformat(), t1.date().isoformat(), str(tz))
    h, source = _marine_settled(*args) or {}, "gfs-wave"
    # GFS-Wave's archive at Open-Meteo starts in 2024; older days come back
    # all-null. Those take Open-Meteo's default blend, labelled as such.
    if not any(v is not None for v in h.get("swell_wave_height") or []):
        h, source = _marine_settled(*args, model="best_match") or {}, "om-blend"
    out = []
    for i, t in enumerate(h.get("time") or []):
        def g(k):
            a = h.get(k) or []
            return a[i] if i < len(a) else None
        lt = datetime.fromisoformat(t).replace(tzinfo=tz)
        if not (t0 <= lt <= t1) or g("swell_wave_height") is None:
            continue
        hm2 = g("secondary_swell_wave_height")
        out.append({"t": lt.timestamp(),
                    "h": round(g("swell_wave_height") * FT_PER_M, 1),
                    "p": g("swell_wave_period"), "d": g("swell_wave_direction"),
                    "h2": round(hm2 * FT_PER_M, 1) if hm2 else None,
                    "p2": g("secondary_swell_wave_period") if hm2 else None,
                    "d2": g("secondary_swell_wave_direction") if hm2 else None,
                    "source": source})
    return out


# ─── The answer ──────────────────────────────────────────────────────────────

def conditions(*, lat: float, lon: float, tz_name: str = fun_days.TIMEZONE,
               start: str | None = None, end: str | None = None, day: str | None = None,
               kind: str = "buoy", buoy: str | None = None, buoy_fallback: str | None = None,
               node: tuple[float, float] | None = None, shore: float | None = None,
               tide_station: str | None = None, tide_hi: int = 0, tide_lo: int = 0) -> dict:
    """Conditions for a session. Give `start` and `end` (local ISO, no zone)
    for a timed session, or `day` (ISO date) for one whose time is unknown —
    then the window is that day's daylight and `best_window` names the
    day's best 3 h window."""
    tz = ZoneInfo(tz_name)
    now = datetime.now(tz)
    if start:
        t0 = datetime.fromisoformat(start).replace(tzinfo=tz)
        t1 = datetime.fromisoformat(end).replace(tzinfo=tz) if end else t0 + timedelta(hours=2)
        d = t0.date()
        precision = "time"
    else:
        d = date.fromisoformat(day)
        lb = light_bounds(lat, lon, d, tz)
        t0, t1 = lb if lb else (datetime(d.year, d.month, d.day, 6, tzinfo=tz),
                                datetime(d.year, d.month, d.day, 19, tzinfo=tz))
        precision = "day"
    out = {"precision": precision, "date": d.isoformat(), "tz": tz_name,
           "start": t0.isoformat(timespec="minutes"), "end": t1.isoformat(timespec="minutes"),
           "kind": kind, "swell": None, "wind": None, "tide": None, "day": None,
           "windows": [], "best_window": None, "buoy": None,
           "complete": t1 < now - timedelta(hours=2)}

    # Swell
    day0 = datetime(d.year, d.month, d.day, tzinfo=tz)
    day1 = day0 + timedelta(days=1)
    readings, used = [], None
    if kind == "buoy":
        for b in [x for x in (buoy, buoy_fallback) if x]:
            day_readings = buoy_readings(b, day0 - timedelta(hours=2), day1 + timedelta(hours=2))
            inside = [r for r in day_readings if t0.timestamp() <= r["t"] <= t1.timestamp()]
            if not inside:
                near = _nearest(day_readings, (t0.timestamp() + t1.timestamp()) / 2)
                inside = [near] if near else []
            if inside:
                readings, used = day_readings, b
                out["swell"] = _swell_summary(inside, tz)
                break
        out["buoy"] = used
        if used:
            out["windows"] = day_windows(used, lat, lon, d, tz, readings)
            region = _region_of(used)
            if region:
                try:
                    out["day"] = fun_days.rows_between(used, d, d).get(d.isoformat())
                except Exception as e:
                    print(f"[conditions_at] ledger {used} {d}: {e}")
    elif kind == "gland":
        import gland
        rs = model_readings(gland.SWELL_NODE_LAT, gland.SWELL_NODE_LON, day0, day1, tz)
        inside = [r for r in rs if t0.timestamp() <= r["t"] <= t1.timestamp()]
        if inside:
            s = _swell_summary(inside, tz)
            s["category"] = gland.categorize_gland(s["primary"]["h_ft"], s["primary"]["p_s"],
                                                   s["primary"]["d_deg"])
            s["scale"] = "gland"
            out["swell"] = s
        out["buoy"] = "gland-gfs"
    elif kind == "model" and node:
        rs = model_readings(node[0], node[1], day0, day1, tz)
        inside = [r for r in rs if t0.timestamp() <= r["t"] <= t1.timestamp()]
        if inside:
            s = _swell_summary(inside, tz)
            s["category"] = None
            s["scale"] = "model"
            out["swell"] = s
        out["buoy"] = rs[0]["source"] if rs else "gfs-wave"

    # Wind
    hrs = wind_hours(lat, lon, d, tz_name, now.date())
    lo_key = _local_key(t0.replace(minute=0))
    hi_key = _local_key(t1)
    in_win = sorted((k, v) for k, v in hrs.items() if lo_key <= k <= hi_key)
    out["wind"] = _wind_summary(in_win, shore)
    if out["wind"] and kind == "gland":
        out["wind"]["rating"] = None

    # Tide
    if tide_station:
        out["tide"] = tide_at(tide_station, tide_hi, tide_lo,
                              t0.replace(tzinfo=None), t1.replace(tzinfo=None), d)
    elif kind == "gland":
        import gland
        series = gland.predict_tide_series(d.isoformat(), d.isoformat()) or []
        mid = (t0 + (t1 - t0) / 2).replace(tzinfo=None)
        pts = [(datetime.fromisoformat(s["time"]), s["height_ft"]) for s in series]
        if pts:
            near = min(pts, key=lambda p: abs(p[0] - mid))
            hs = [p[1] for p in pts]
            out["tide"] = {"station": "gland-harmonic", "mid_ft": near[1],
                           "day_low_ft": min(hs), "day_high_ft": max(hs),
                           "pct": (round((near[1] - min(hs)) / (max(hs) - min(hs)) * 100)
                                   if max(hs) - min(hs) > 0.01 else None)}

    # The session against the day's windows
    if out["windows"]:
        overl = [w for w in out["windows"]
                 if datetime.fromisoformat(w["start"]) < t1 and datetime.fromisoformat(w["end"]) > t0]
        if precision == "time":
            out["session_windows"] = [w["start"] for w in overl]
            out["caught_fun_window"] = any(w["fun"] for w in overl)
        rated = [w for w in out["windows"] if w["category"]]
        if rated:
            best = max(rated, key=lambda w: (w["fun"], CATS.index(w["category"]),
                                             (w["h_ft"] or 0) ** 2 * (w["p_s"] or 0)))
            out["best_window"] = best
    return out
