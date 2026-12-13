"""colesurfs — gridded weather for /weather (v3.0).

Cloud cover, precipitation (with snow and ice), 2 m temperature and sea-level
pressure from the same 0.25° GRIB files the wind map reads (wind_field.py):
GFS through NOMADS' grib filter (AWS .idx byte ranges as the fallback), ECMWF
IFS through the open-data index files + byte ranges. Each run is cut to
wind_field's envelope and kept under .cache/weather_field/<MODEL>/<run>.npz.

`series()` composites the newest run for every valid time from local midnight
today onward and builds two things from that one composite: the map's frames
(gzip'd byte planes: cloud %, precipitation rate, type, pressure) and the
table's point series for LOCATIONS (hourly; instantaneous fields linear in
time, precipitation as each run's own accumulation differenced over its step
and spread evenly across that step's hours, so a day's cells sum to the day's
total). The wind particles on /weather are wind_field's own series.

Reuses wind_field's pure helpers; shares none of its state, lock or store.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

import wind_field as wf
from cache import _DISK_CACHE_DIR
from config import TIMEZONE
from sun import compute_twilight

NY, NX, STEP, LAT_N, LON_W = wf.NY, wf.NX, wf.STEP, wf.LAT_N, wf.LON_W
W_NY, W_NX = wf.W_NY, wf.W_NX                        # wind_field's wide 1° grid, for the zoomed-out map only
DIR = os.path.join(_DISK_CACHE_DIR, "weather_field")
KEEP_HOURS = 36                      # no history: the newest run, the one before, the last 00/12Z for the tail
DAYS = 11                            # local days the table can span
SNOW_RATIO = 10.0                    # snow depth = 10 × its water
ICE_PTYPES = (3, 8, 12)              # ECMWF ptype: freezing rain, ice pellets, freezing drizzle
MM_IN = 1 / 25.4

# The eight pins (lat, lon cross-checked against OSM / Wikidata, 2026-12-10).
LOCATIONS = [
    {"id": "mineola", "name": "Mineola", "short": "MIN", "landmark": "LIRR station", "lat": 40.74041, "lon": -73.64057, "label_side": "r"},
    {"id": "lido", "name": "Lido Beach", "short": "LIDO", "landmark": "Lido West", "lat": 40.58450, "lon": -73.63062, "label_side": "r"},
    {"id": "uws", "name": "Upper West Side", "short": "UWS", "landmark": "Museum of Natural History", "lat": 40.78110, "lon": -73.97424, "label_side": "l"},
    {"id": "watermill", "name": "Water Mill", "short": "WMILL", "landmark": "Bistro Été", "lat": 40.91175, "lon": -72.35231, "label_side": "r"},
    {"id": "montauk", "name": "Montauk", "short": "MTK", "landmark": "Camp Hero", "lat": 41.06219, "lon": -71.87406, "label_side": "r"},
    {"id": "littlecompton", "name": "Little Compton", "short": "LCOMP", "landmark": "Town Landing", "lat": 41.47810, "lon": -71.14845, "label_side": "r"},
    {"id": "narragansett", "name": "Narragansett", "short": "NARR", "landmark": "Monahan's Clam Shack", "lat": 41.42222, "lon": -71.45584, "label_side": "l"},
    {"id": "providence", "name": "Providence", "short": "PVD", "landmark": "Brown University", "lat": 41.82601, "lon": -71.40320, "label_side": "l"},
]

_lock = threading.RLock()
_runs: dict[str, dict[str, dict]] = {"GFS": {}, "EURO": {}}
_series_cache: dict[str, dict] = {}
_status: dict[str, dict] = {"GFS": {}, "EURO": {}}
_loaded = False

FIELDS = ("tcc", "tp", "sw", "fs", "fi", "fr", "t", "msl")   # stored per step, [NY, NX]
WIDE = tuple("w_" + k for k in FIELDS)               # the same planes on the wide grid, [W_NY, W_NX]


# ── decoding ──────────────────────────────────────────────────────────────────

def _decode_all(buf: bytes, which: str = "a") -> list[dict]:
    """Every GRIB2 message in `buf`, cut to the envelope, with the keys that
    tell an instantaneous record from an averaged or accumulated one (the
    NOMADS filter returns both for TCDC, APCP and the precipitation flags)."""
    import eccodes as ec
    out = []
    for msg in wf._split_grib2(buf):
        gid = ec.codes_new_from_message(msg)
        try:
            meta = {k: str(ec.codes_get(gid, k)) for k in ("stepType", "stepRange", "typeOfLevel")}
        finally:
            ec.codes_release(gid)
        f = wf._decode(msg)
        # which is "a" (the envelope), "aw" (the wide grid) or "both" (a global field has the two)
        if which != "aw":
            meta["a"] = wf._cut(f)
        if which != "a":
            meta["aw"] = wf._cut(f, True)
        meta["name"] = f["name"]
        out.append(meta)
    return out


def _norm(model: str, recs: list[dict], step: int, wide: bool = False) -> dict | None:
    """Decoded records → the stored planes, in one unit system: cloud %,
    run-total precipitation mm, run-total snow water mm (EURO), the
    rain / snow / ice flags (GFS; EURO's ice from ptype), °F, hPa. `wide`
    reads the wide-grid cut of the same records."""
    g, a, shape = {}, ("aw" if wide else "a"), ((W_NY, W_NX) if wide else (NY, NX))
    for r in recs:
        n, st, sr = r["name"], r["stepType"], r["stepRange"]
        if n in ("tcc", "2t", "prmsl", "msl", "crain", "csnow", "cicep", "cfrzr", "ptype"):
            if st == "instant":
                g.setdefault("msl" if n == "prmsl" else n, r[a])
        elif n in ("tp", "sf") and (sr.startswith("0-") or sr in ("0", str(step))):
            g[n] = r[a]                                # the total since init, not the 6 h bucket
    if "tcc" not in g or "2t" not in g:
        return None
    z = np.zeros(shape, np.float32)
    eu = model == "EURO"
    return {
        "tcc": np.clip(g["tcc"] * (100.0 if eu else 1.0), 0, 100),
        "tp": np.nan_to_num(g.get("tp", z)) * (1000.0 if eu else 1.0),
        "sw": np.nan_to_num(g.get("sf", z)) * (1000.0 if eu else 1.0),
        "fs": g.get("csnow", z), "fr": g.get("crain", z),
        "fi": (np.isin(np.round(g["ptype"]).astype(int), ICE_PTYPES).astype(np.float32) if eu and "ptype" in g
               else np.clip(g.get("cicep", z) + g.get("cfrzr", z), 0, 1)),
        "t": (g["2t"] - 273.15) * 9 / 5 + 32,
        "msl": g.get("msl", np.full(shape, 101325.0, np.float32)) / 100.0,
    }


def _planes(model: str, recs: list[dict], step: int, wrecs: list[dict] | None = None) -> dict | None:
    """One step's planes: FIELDS, and — when `wrecs` (records cut to the wide
    grid) has them — WIDE under a `w_` prefix."""
    f = _norm(model, recs, step)
    if f is None:
        return None
    w = _norm(model, wrecs, step, True) if wrecs else None
    if w:
        f.update(("w_" + k, v) for k, v in w.items())
    return f


_Q = {"tcc": (1, np.uint8), "tp": (10, np.uint16), "sw": (10, np.uint16), "fs": (1, np.uint8), "fi": (1, np.uint8),
      "fr": (1, np.uint8), "t": (10, np.int16), "msl": (10, np.int16)}


def _q(k: str, a: np.ndarray) -> np.ndarray:
    s, dt = _Q[k]
    info = np.iinfo(dt)
    return np.clip(np.round(a * s), info.min, info.max).astype(dt)


# ── fetchers ──────────────────────────────────────────────────────────────────

_GFS_Q = ("&var_TCDC=on&var_APCP=on&var_CRAIN=on&var_CSNOW=on&var_CICEP=on&var_CFRZR=on&var_TMP=on&var_PRMSL=on"
          "&lev_entire_atmosphere=on&lev_surface=on&lev_2_m_above_ground=on&lev_mean_sea_level=on")
_GFS_IDX = (":TCDC:entire atmosphere:", ":APCP:surface:0-", ":CRAIN:surface:", ":CSNOW:surface:", ":CICEP:surface:",
            ":CFRZR:surface:", ":TMP:2 m above ground:", ":PRMSL:mean sea level:")


def _gfs_nomads(init: datetime, step: int):
    url = (f"{wf.NOMADS}?dir=%2Fgfs.{init:%Y%m%d}%2F{init:%H}%2Fatmos"
           f"&file=gfs.t{init:%H}z.pgrb2.0p25.f{step:03d}{_GFS_Q}"
           f"{wf.BOX}")
    buf = wf._get(url, "weather_field_gfs", timeout=60)
    if not buf or not buf.startswith(b"GRIB"):
        return None
    wrecs = None
    wbuf = wf._gfs_wide(init, step, _GFS_Q, "weather_field_gfs")   # the 3-hourly steps, from the 1° file
    if wbuf:
        try:
            wrecs = _decode_all(wbuf, "aw")
        except Exception as e:
            print(f"[weather_field] GFS {init:%Y%m%d%H} f{step:03d} 1° file: {e}", flush=True)
    return _planes("GFS", _decode_all(buf), step, wrecs)


def _gfs_aws(init: datetime, step: int):
    base = f"{wf.GFS_AWS}/gfs.{init:%Y%m%d}/{init:%H}/atmos/gfs.t{init:%H}z.pgrb2.0p25.f{step:03d}"
    idx = wf._get(base + ".idx", "weather_field_gfs_aws", timeout=30)
    if not idx:
        return None
    lines = idx.decode("ascii", "replace").splitlines()
    starts = [int(l.split(":")[1]) for l in lines]
    ranges = []
    for i, l in enumerate(lines):
        if any(k in l for k in _GFS_IDX) and " ave " not in l:
            ranges.append(f"{starts[i]}-{starts[i + 1] - 1 if i + 1 < len(starts) else ''}")
    if len(ranges) < 3:
        return None
    buf = b"".join(wf._get(base, "weather_field_gfs_aws", timeout=120, headers={"Range": f"bytes={r}"}, ok404=False)
                   for r in ranges)
    recs = _decode_all(buf, "both" if wf._wide_due("GFS", step) else "a")
    return _planes("GFS", recs, step, recs if wf._wide_due("GFS", step) else None)


def _gfs_step(init, step):
    try:
        out = _gfs_nomads(init, step)
        if out is not None:
            return out
    except Exception as e:
        print(f"[weather_field] GFS {init:%Y%m%d%H} f{step:03d} NOMADS: {e}", flush=True)
    return _gfs_aws(init, step)


def _ecmwf_step(init: datetime, step: int):
    stem = f"{init:%Y%m%d}/{init:%H}z/ifs/0p25/oper/{init:%Y%m%d%H}0000-{step}h-oper-fc"
    last = None
    for root in wf.ECMWF_ROOTS:
        try:
            idx = wf._get(f"{root}/{stem}.index", "weather_field_ecmwf", timeout=30)
            if idx is None:
                last = None
                continue
            recs = [json.loads(l) for l in idx.decode().splitlines() if l.strip()]
            want = sorted((r for r in recs if r.get("levtype") == "sfc"
                           and r.get("param") in ("tcc", "tp", "sf", "ptype", "2t", "msl")), key=lambda r: r["_offset"])
            if not any(r["param"] == "tcc" for r in want):
                raise ValueError("tcc not in index")
            spans = []                                 # neighbouring records share one request
            for r in want:
                a, b = r["_offset"], r["_offset"] + r["_length"] - 1
                if spans and a <= spans[-1][1] + 1:
                    spans[-1][1] = b
                else:
                    spans.append([a, b])
            buf = b"".join(wf._get(f"{root}/{stem}.grib2", "weather_field_ecmwf", timeout=180,
                                   headers={"Range": f"bytes={a}-{b}"}, ok404=False) for a, b in spans)
            recs = _decode_all(buf, "both")
            return _planes("EURO", recs, step, recs)
        except Exception as e:
            last = e
            print(f"[weather_field] EURO {init:%Y%m%d%H} +{step}h {root.split('/')[2]}: {e}", flush=True)
    if last is None:
        return None
    raise RuntimeError(f"ECMWF step failed on every mirror: {last}")


FETCH = {"GFS": _gfs_step, "EURO": _ecmwf_step}


# ── run store ─────────────────────────────────────────────────────────────────

def _path(model: str, rid: str) -> str:
    return os.path.join(DIR, model, f"{rid}.npz")


def _save(model: str, run: dict):
    p = _path(model, run["id"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, steps=np.asarray(run["steps"], np.int16), init=np.asarray(run["init"].timestamp()),
                            complete=np.asarray(run["complete"]), wok=np.asarray(run["wok"], bool),
                            **{k: run[k] for k in FIELDS + WIDE})
    os.replace(tmp, p)


def _load_disk():
    global _loaded
    with _lock:
        if _loaded:
            return
        _loaded = True
    cutoff = datetime.now(timezone.utc) - timedelta(hours=KEEP_HOURS)
    for model in ("GFS", "EURO"):
        d = os.path.join(DIR, model)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if not fn.endswith(".npz"):
                continue
            try:
                with np.load(p) as z:
                    init = datetime.fromtimestamp(float(z["init"]), timezone.utc)
                    if init < cutoff:
                        os.remove(p)
                        continue
                    run = {"id": fn[:-4], "init": init, "steps": [int(s) for s in z["steps"]],
                           **{k: z[k] for k in FIELDS}}
                    n = len(run["steps"])
                    # a file written before the wide grid: every step is fetched again
                    if "wok" in z.files and z["w_tcc"].shape[1:] == (W_NY, W_NX):
                        run.update({k: z[k] for k in WIDE}, wok=[bool(x) for x in z["wok"]])
                    else:
                        run.update({"w_" + k: np.zeros((n, W_NY, W_NX), _Q[k][1]) for k in FIELDS}, wok=[False] * n)
                    run["complete"] = bool(z["complete"]) and all(
                        w or not wf._wide_due(model, st) for st, w in zip(run["steps"], run["wok"]))
                with _lock:
                    _runs[model][run["id"]] = run
            except Exception as e:
                print(f"[weather_field] dropping unreadable {p}: {e}", flush=True)
                try:
                    os.remove(p)
                except OSError:
                    pass


def _prune(model: str):
    cutoff = datetime.now(timezone.utc) - timedelta(hours=KEEP_HOURS)
    for rid, run in list(_runs[model].items()):
        if run["init"] < cutoff:
            del _runs[model][rid]
            try:
                os.remove(_path(model, rid))
            except OSError:
                pass


def _fetch_run(model: str, init: datetime, pause: float) -> bool:
    """Fetch (or top up) one run; sources publish in order, so stop at the
    first step that is not there yet and resume on the next pass."""
    rid = wf._run_id(init)
    with _lock:
        run = _runs[model].get(rid)
    planned = wf._planned_steps(model, init)
    have = {s for s, w in zip(run["steps"], run["wok"]) if w or not wf._wide_due(model, s)} if run else set()
    got, t0, misses = {}, time.monotonic(), 0
    for s in (s for s in planned if s not in have):
        try:
            f = FETCH[model](init, s)
        except Exception as e:
            print(f"[weather_field] {model} {rid} +{s}h: {e}", flush=True)
            break
        if f is None:
            if not got and run is None:
                return False
            misses += 1
            if misses >= 3 or s <= 24:
                break
            continue
        misses = 0
        got[s] = {k: _q(k, f[k]) for k in FIELDS}
        got[s]["wok"] = "w_tcc" in f                   # this step came with the wide grid
        got[s].update({"w_" + k: _q(k, f["w_" + k]) if got[s]["wok"] else np.zeros((W_NY, W_NX), _Q[k][1]) for k in FIELDS})
        if pause:
            time.sleep(pause)
    if not got:
        return False
    with _lock:
        run = _runs[model].get(rid)
        steps = sorted((set(run["steps"]) if run else set()) | set(got))
        wok = [got[s]["wok"] if s in got else run["wok"][run["steps"].index(s)] for s in steps]
        new = {"id": rid, "init": init, "steps": steps, "wok": wok,
               "complete": all(s in steps for s in planned)
                           and all(w or not wf._wide_due(model, st) for st, w in zip(steps, wok))}
        for k in FIELDS + WIDE:
            new[k] = np.stack([got[s][k] if s in got else run[k][run["steps"].index(s)] for s in steps])
        _runs[model][rid] = new
        _series_cache.pop(model, None)
    _save(model, new)
    print(f"[weather_field] {model} {rid}: +{len(got)} steps ({sum(wok)}/{len(planned)}"
          f"{', complete' if new['complete'] else ''}) in {time.monotonic() - t0:.0f}s", flush=True)
    return True


def update(model: str, pause: float = 1.0) -> bool:
    _load_disk()
    now = datetime.now(timezone.utc)
    changed = False
    for init in wf._candidates(model, now)[:2]:
        run = _runs[model].get(wf._run_id(init))
        if run and run["complete"]:
            continue
        changed |= _fetch_run(model, init, pause)
    _prune(model)
    _status[model] = {"checked": now.isoformat(timespec="seconds"),
                      "runs": {rid: {"steps": len(r["steps"]), "complete": r["complete"]}
                               for rid, r in sorted(_runs[model].items())}}
    return changed


# ── composite: the map's frames and the table's points ────────────────────────

def _intervals(model: str, run: dict):
    """Per step of one run: the hours since its previous step and the liquid,
    snow-water and ice (mm) that fell in them."""
    if "_iv" in run:
        return run["_iv"]
    st = np.asarray(run["steps"], float)
    span = np.zeros(len(st))
    span[1:] = st[1:] - st[:-1]
    tp = run["tp"].astype(np.float32) / 10
    dP = np.zeros_like(tp)
    dP[1:] = np.clip(tp[1:] - tp[:-1], 0, None)
    dS, dI = np.zeros_like(dP), np.zeros_like(dP)
    ends = lambda k: (run[k][1:].astype(np.float32) + run[k][:-1]) / 2
    if model == "GFS":                                 # the type flags at both ends of the step; none set → by temperature
        fs, fr, fi = ends("fs"), ends("fr"), ends("fi")
        tot = fs + fr + fi
        safe = np.where(tot > 0, tot, 1)
        dS[1:] = dP[1:] * np.where(tot > 0, fs / safe, (run["t"][1:] <= 335).astype(np.float32))   # 33.5 °F
        dI[1:] = dP[1:] * np.where(tot > 0, fi / safe, 0)
    else:                                              # ECMWF carries snowfall itself; ice from its type code
        sw = run["sw"].astype(np.float32) / 10
        dS[1:] = np.clip(sw[1:] - sw[:-1], 0, dP[1:])
        dI[1:] = (dP[1:] - dS[1:]) * ends("fi")
    run["_iv"] = (span, dP, dS, dI)
    return run["_iv"]


def _wide_run(run: dict) -> dict:
    """The run as its wide grid has it: only the steps that carry it (GFS:
    the 3-hourly ones), their planes under the plain FIELDS names — so
    `_intervals` differences precipitation between wide steps. `at` maps a
    step's index in the run to its index here."""
    if "_wide" not in run:
        idx = [i for i, w in enumerate(run["wok"]) if w]
        run["_wide"] = {"steps": [run["steps"][i] for i in idx], "at": {i: j for j, i in enumerate(idx)},
                        **{k: run["w_" + k][idx] for k in FIELDS}}
    return run["_wide"]


NY2, NX2 = (NY + 1) // 2, (NX + 1) // 2              # pressure goes out at half resolution: it is smooth
STEP_BYTES = NY * NX * 3 + NY2 * NX2 * 2
W_STEP_BYTES = W_NY * W_NX * 5                       # the wide grid is coarse already: its pressure is not thinned


def _rate_type(model: str, run: dict, i: int):
    """Step `i` of a run as the map draws it: mm / h over the step ending
    there, and the type code."""
    span, dP, dS, dI = _intervals(model, run)
    sp = span[i] if span[i] > 0 else 1.0
    rate = dP[i] / sp
    wet = dP[i] > 0
    fs = np.where(wet, dS[i] / np.where(wet, dP[i], 1), 0)
    fi = np.where(wet, dI[i] / np.where(wet, dP[i], 1), 0)
    typ = np.where(rate < 0.02, 0, np.where(fi >= 0.4, 3, np.where(fs >= 0.6, 2, np.where(fs >= 0.2, 4, 1))))
    return rate, typ


def _frame_bytes(tcc, rate, typ, msl, thin: int = 2) -> bytes:
    """One map frame on the wire (see `planes` in the meta): cloud to 4 %,
    rate as sqrt(mm/h) × 40, the type code, and pressure thinned to every
    other cell as int16 x-deltas with the high bytes split from the low —
    about a third of the raw planes once gzip'd."""
    m = msl[::thin, ::thin].astype(np.int32)
    d = m.copy()
    d[:, 1:] -= m[:, :-1]
    b = d.astype("<i2").ravel().view(np.uint8).reshape(-1, 2)
    return (np.round(tcc.astype(np.float32) / 4).astype(np.uint8).tobytes()
            + np.clip(np.round(np.sqrt(rate) * 40), 0, 255).astype(np.uint8).tobytes()
            + typ.astype(np.uint8).tobytes()
            + b[:, 1].tobytes() + b[:, 0].tobytes())


def _at_pins(a: np.ndarray) -> np.ndarray:            # [NY, NX] or [n, NY, NX] → [..., npins] bilinear
    lat = np.array([p["lat"] for p in LOCATIONS]); lon = np.array([p["lon"] for p in LOCATIONS])
    fy, fx = (LAT_N - lat) / STEP, (lon - LON_W) / STEP
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    dy, dx = fy - y0, fx - x0
    a = a.astype(np.float32)
    return (a[..., y0, x0] * (1 - dy) * (1 - dx) + a[..., y0, x0 + 1] * (1 - dy) * dx
            + a[..., y0 + 1, x0] * dy * (1 - dx) + a[..., y0 + 1, x0 + 1] * dy * dx)


def series(model: str) -> dict | None:
    """Newest run wins for every valid time from local midnight today. Cached
    until a run changes or the hour turns (the window and `now` move)."""
    _load_disk()
    tz = ZoneInfo(TIMEZONE)
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    with _lock:
        cached = _series_cache.get(model)
        if cached and cached["hour"] == now:
            return cached
        runs = sorted(_runs[model].values(), key=lambda r: r["init"], reverse=True)
        if not runs:
            return None
        day0 = now.astimezone(tz).replace(hour=0)
        t_lo = day0.astimezone(timezone.utc)
        chosen: dict[datetime, tuple] = {}
        for run in runs:
            for i, s in enumerate(run["steps"]):
                t = run["init"] + timedelta(hours=s)
                if t >= t_lo - timedelta(hours=6) and t not in chosen:
                    chosen[t] = (run, i)
        times = sorted(chosen)
        if len(times) < 2:
            return None
        ms = np.array([int(t.timestamp() * 1000) for t in times], np.int64)
        n, npin = len(times), len(LOCATIONS)

        # ── points: an hourly axis from local midnight ──
        # 24 wall-clock slots a day, so index // 24 is the day and index % 24 the
        # local hour whatever the date (on the two DST days a year one slot
        # repeats or skips an hour of the series)
        d0 = day0.date()
        dates = [d0 + timedelta(days=d) for d in range(DAYS)]
        local = [datetime(d.year, d.month, d.day, h, tzinfo=tz) for d in dates for h in range(24)]
        hours = [l.astimezone(timezone.utc) for l in local]
        h_ms = np.array([int(h.timestamp() * 1000) for h in hours], np.int64)
        inst = {k: np.stack([_at_pins(chosen[t][0][k][chosen[t][1]]) for t in times]) for k in ("tcc", "t")}   # [n, npin]
        acc = np.zeros((3, len(hours), npin), np.float32)          # liquid, snow water, ice — mm per hour
        known = np.zeros(len(hours), bool)
        for k, t in enumerate(times):
            run, i = chosen[t]
            span, dP, dS, dI = _intervals(model, run)
            if span[i] <= 0:
                continue
            sel = (h_ms >= ms[k] - int(span[i] * 3600e3)) & (h_ms < ms[k])
            if sel.any():
                acc[0][sel] = _at_pins(dP[i]) / span[i]
                acc[1][sel] = _at_pins(dS[i]) / span[i]
                acc[2][sel] = _at_pins(dI[i]) / span[i]
                known |= sel
        inside = (h_ms >= ms[0]) & (h_ms <= ms[-1])

        def col(a, d):                                 # → JSON list, None where the series has nothing
            return [None if not ok else round(float(x), d) for x, ok in zip(a, np.isfinite(a))]
        pts = []
        for j in range(npin):
            tcc = np.where(inside, np.interp(h_ms, ms, inst["tcc"][:, j]), np.nan)
            tf = np.where(inside, np.interp(h_ms, ms, inst["t"][:, j] / 10), np.nan)
            p, sn, ic = (np.where(known, acc[q][:, j], np.nan) for q in range(3))
            pts.append({"tcc": col(tcc, 0), "t": col(tf, 1), "p": col(p * MM_IN, 4),
                        "sn": col(sn * MM_IN * SNOW_RATIO, 3), "ic": col(ic * MM_IN, 4)})
        days = []
        for d in dates:
            days.append({"date": d.isoformat(), "sun": [compute_twilight(p["lat"], p["lon"], d, TIMEZONE) for p in LOCATIONS]})
        points = {
            "model": model, "tz": TIMEZONE, "now_ms": int(now.timestamp() * 1000), "hours_ms": h_ms.tolist(),
            "pins": LOCATIONS, "days": days, "pts": pts, "run": runs[0]["id"],
            "runs": sorted({chosen[t][0]["id"] for t in times}),
            "first_ms": int(ms[0]), "last_ms": int(ms[-1]),
            "rules": {"snow_ratio": SNOW_RATIO},
        }

        # ── frames: from one step before now ──
        k0 = max(0, int(np.searchsorted(ms, points["now_ms"], side="right")) - 1)
        frames, raw, wraw = [], [], []
        for k in range(k0, n):
            run, i = chosen[times[k]]
            rate, typ = _rate_type(model, run, i)
            raw.append(_frame_bytes(run["tcc"][i], rate, typ, run["msl"][i]))
            # the wide frame: precipitation differenced between the steps that carry the wide grid
            w = bool(run["wok"][i])
            if w:
                wr = _wide_run(run)
                j = wr["at"][i]
                rate, typ = _rate_type(model, wr, j)
                wraw.append(_frame_bytes(wr["tcc"][j], rate, typ, wr["msl"][j], 1))
            else:
                wraw.append(bytes(W_STEP_BYTES))
            frames.append({"ms": int(ms[k]), "run": run["id"], "lead": int(run["steps"][i]), "w": int(w)})
        now_i = int(np.argmin(np.abs(ms[k0:] - points["now_ms"])))
        # chunks: to +24 h (what a visit usually looks at), to +72 h, the tail
        cuts = [0] + [next((k for k, f in enumerate(frames) if f["ms"] - points["now_ms"] > h * 3600e3), len(frames))
                      for h in (24, 72)] + [len(frames)]
        bounds = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
        chunks = [{"i0": a, "i1": b, "gz": gzip.compress(b"".join(raw[a:b]), 6)} for a, b in bounds]
        wchunks = [{"i0": a, "i1": b, "gz": gzip.compress(b"".join(wraw[a:b]), 6)} for a, b in bounds]
        tag = hashlib.blake2b(json.dumps([[f["run"], f["lead"], f["w"]] for f in frames]).encode(), digest_size=4).hexdigest()
        sid = f"{model}-{runs[0]['id']}-{len(frames)}-{now:%Y%m%d%H}-{tag}"
        meta = {"model": model, "grid": wf.GRID, "series": sid, "steps": frames, "now_index": now_i,
                "planes": ["cloud:u8 = % / 4", "rate:u8, mm/h = (x/40)^2", "type:u8 0 none 1 rain 2 snow 3 ice 4 mix",
                           "msl: every other row and column, hPa*10 as int16 x-deltas, high bytes then low bytes"],
                "grid2": {"la1": LAT_N, "lo1": LON_W, "nx": NX2, "ny": NY2, "dx": STEP * 2, "dy": STEP * 2},
                "step_bytes": STEP_BYTES,
                "chunks": [{"i0": c["i0"], "i1": c["i1"], "bytes": len(c["gz"])} for c in chunks],
                # the same frames on the wide 1° grid (pressure too): /api/weather_field/data?wide=1&…
                "wide": {"grid": wf.W_GRID, "grid2": wf.W_GRID, "step_bytes": W_STEP_BYTES,
                         "chunks": [{"i0": c["i0"], "i1": c["i1"], "bytes": len(c["gz"])} for c in wchunks]},
                "runs": points["runs"]}
        points["series"] = sid
        out = {"meta": meta, "chunks": chunks, "raw": raw, "wide_chunks": wchunks, "wide_raw": wraw,
               "points": points, "hour": now,
               "points_json": json.dumps(points, separators=(",", ":"))}
        _series_cache[model] = out
        return out


def step_gz(model: str, i: int, s: dict | None = None, wide: bool = False) -> bytes | None:
    """One frame on its own — the page paints the hour in view from this
    before the chunks arrive."""
    s = s or series(model)
    if not s or not (0 <= i < len(s["raw"])):
        return None
    return gzip.compress(s["wide_raw" if wide else "raw"][i], 6)


def status() -> dict:
    return {m: {**_status.get(m, {}), "series": (_series_cache.get(m) or {}).get("meta", {}).get("series")}
            for m in ("GFS", "EURO")}


# ── updater thread ────────────────────────────────────────────────────────────

def _loop():
    _load_disk()
    for m in ("GFS", "EURO"):
        print(f"[weather_field] {m}: {len(_runs[m])} runs on disk", flush=True)
    for m in ("GFS", "EURO"):
        try:
            series(m)                                  # what is on disk is servable at once
        except Exception as e:
            print(f"[weather_field] {m} series failed: {e}", flush=True)
    time.sleep(120)                                    # let the wind field's first pass at the same hosts go first
    last = 0.0
    while True:
        fetch = time.monotonic() - last >= 590
        for m in ("GFS", "EURO"):
            try:
                if fetch:
                    update(m, pause=1.0)
                series(m)                              # build off the request path, and again as each hour turns
            except Exception as e:
                print(f"[weather_field] {m} update failed: {e}", flush=True)
        if fetch:
            last = time.monotonic()
        # wake for the next pass or two seconds into the next hour, whichever is first: the series is keyed to
        # the hour, and the first visitor after it turns should not be the one who builds it
        time.sleep(max(5.0, min(600 - (time.monotonic() - last), 3602 - time.time() % 3600)))


def start_updater():
    threading.Thread(target=_loop, daemon=True, name="weather-field").start()


if __name__ == "__main__":
    import sys
    for m in sys.argv[1:] or ["GFS", "EURO"]:
        t0 = time.time()
        print(m, "changed" if update(m, pause=0.4) else "no change", f"{time.time() - t0:.0f}s")
        s = series(m)
        if s:
            md, pt = s["meta"], s["points"]
            print(f"  series {md['series']}: {len(md['steps'])} frames, chunks {[c['bytes'] for c in md['chunks']]}, wide {[c['bytes'] for c in md['wide']['chunks']]}, "
                  f"{len(pt['hours_ms'])} hours, runs {pt['runs']}")
