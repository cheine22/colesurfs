"""colesurfs — gridded 10 m wind for the map (v2.0).

The map's wind field comes straight from the models' own 0.25° GRIB output,
not from Open-Meteo point queries (a dense grid would burn the free quota in
one call): GFS through NOMADS' grib filter (a subregion cut of UGRD/VGRD,
~23 KB a step; AWS `noaa-gfs-bdp-pds` byte ranges as the fallback) and ECMWF
IFS through the open-data index files + HTTP byte ranges (one global 10u /
10v field per step, ~0.75 MB each; data.ecmwf.int, AWS mirror as fallback).
Each step carries 10u / 10v and the model's gust (GFS `GUST` at the
surface, ECMWF `10fg`), decoded with eccodes, cut to ENVELOPE, quantised to
0.05 m/s int16 and kept under .cache/wind_field/<MODEL>/<YYYYMMDDHH>.npz; a
run is written as soon as its first steps land and topped up while the
source is still publishing. `series()` composites the newest run for every
valid hour — older runs fill the past hours and, behind a short 06/18Z ECMWF
run, the tail — and the dashboard fetches it as gzip'd int16 chunks.
`sample()` reads the same series at points, with the page's own
interpolation (linear between steps, bilinear in the grid), so the table's
spot winds are the field the map paints.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import requests

from cache import _DISK_CACHE_DIR, record_api_calls
from config import TIMEZONE, COAST_TZ

# ── grid: 0.25°, rows north → south, columns west → east ─────────────────────
LAT_N, LAT_S, LON_W, LON_E = 48.0, 30.0, -82.0, -55.0
STEP = 0.25
NY = int(round((LAT_N - LAT_S) / STEP)) + 1          # 73
NX = int(round((LON_E - LON_W) / STEP)) + 1          # 109
GRID = {"la1": LAT_N, "lo1": LON_W, "nx": NX, "ny": NY, "dx": STEP, "dy": STEP}
# The west coast's own 0.25° box (v3.1, /socal): Point Conception to Baja and
# out past the Channel Islands, wide enough that the default SoCal view and a
# few zooms out stay inside it. Cut from the same GRIB records as the east box
# (NOMADS is asked for the box around both), stored beside it in each run as
# xu / xv / xg. It has no wide grid: past this box the west map is bare.
X_LAT_N, X_LAT_S, X_LON_W, X_LON_E = 42.0, 28.0, -130.0, -112.0
X_NY = int(round((X_LAT_N - X_LAT_S) / STEP)) + 1    # 57
X_NX = int(round((X_LON_E - X_LON_W) / STEP)) + 1    # 73
X_GRID = {"la1": X_LAT_N, "lo1": X_LON_W, "nx": X_NX, "ny": X_NY, "dx": STEP, "dy": STEP}
SCALE = 20                                           # int16 units of 0.05 m/s

# The wide grid (v3.0.2): the same fields at 1° over a much larger box, so
# the map has something to draw when it is zoomed out past the 0.25°
# envelope — south of the Caribbean to Labrador, Oklahoma to the
# mid-Atlantic (a default-centred map at zoom 4). It is low resolution on
# purpose and costs little to fetch: GFS from NCEP's own 1° files, on the
# 3-hourly steps only (`_wide_due`; ~17 KB a step — asking the 0.25° filter
# for this box was 270 KB); ECMWF from the global field it downloads anyway
# (every fourth point). The table and sample() never read it.
W_LAT_N, W_LAT_S, W_LON_W, W_LON_E = 62.0, 6.0, -102.0, -34.0
W_STEP = 1.0
W_EVERY = int(round(W_STEP / STEP))                  # 4
W_NY = int(round((W_LAT_N - W_LAT_S) / W_STEP)) + 1  # 57
W_NX = int(round((W_LON_E - W_LON_W) / W_STEP)) + 1  # 69
W_GRID = {"la1": W_LAT_N, "lo1": W_LON_W, "nx": W_NX, "ny": W_NY, "dx": W_STEP, "dy": W_STEP}
# NOMADS subregions: the envelope (BOX; weather_field's too) and the box
# around both coasts' (BOX_BOTH: the wind's one request a step serves both)
# from the 0.25° filter, the wide box from the 1° one.
BOX = f"&subregion=&toplat={LAT_N:g}&leftlon={LON_W % 360:g}&rightlon={LON_E % 360:g}&bottomlat={LAT_S:g}"
BOX_BOTH = (f"&subregion=&toplat={max(LAT_N, X_LAT_N):g}&leftlon={min(LON_W, X_LON_W) % 360:g}"
            f"&rightlon={max(LON_E, X_LON_E) % 360:g}&bottomlat={min(LAT_S, X_LAT_S):g}")
W_BOX = f"&subregion=&toplat={W_LAT_N:g}&leftlon={W_LON_W % 360:g}&rightlon={W_LON_E % 360:g}&bottomlat={W_LAT_S:g}"


def _wide_due(model: str, step: int) -> bool:
    """Whether this step carries the wide grid: every ECMWF step (they are
    3-hourly or coarser), GFS on the 3-hourly ones (its 1° files)."""
    return model != "GFS" or step % 3 == 0

DIR = os.path.join(_DISK_CACHE_DIR, "wind_field")
KEEP_DAYS = 4                                        # the composite only reaches back 3 days
UA = {"User-Agent": "ColeSurfs/2.0 (surfreport.coleheine.com)"}

# GFS: hourly to f120, 3-hourly to f240 (0.25° pgrb2 is hourly only to 120).
GFS_STEPS = list(range(0, 121)) + list(range(123, 241, 3))
# ECMWF IFS open data: 3-hourly to 144, 6-hourly to 240 (00/12Z); 06/18Z stop at 90.
ECMWF_STEPS_LONG = list(range(0, 145, 3)) + list(range(150, 241, 6))
ECMWF_STEPS_SHORT = list(range(0, 91, 3))

NOMADS = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25_1hr.pl"
NOMADS_1P00 = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_1p00.pl"   # 3-hourly; the wide grid's source
_GFS_Q = "&var_UGRD=on&var_VGRD=on&var_GUST=on&lev_10_m_above_ground=on&lev_surface=on"
GFS_AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
# ECMWF's own server throttles (429) and asks regular users to prefer the
# cloud mirrors; the AWS mirror answers bursts with 503 Slow Down. Google's
# mirror first, AWS next, data.ecmwf.int last.
ECMWF_ROOTS = ("https://storage.googleapis.com/ecmwf-open-data",
               "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
               "https://data.ecmwf.int/forecasts")

# A cycle is probed this long after its init (first 0.25° GFS files land
# ~3 h 20 min after init, ECMWF open data ~6 h 30 min).
READY_AFTER = {"GFS": timedelta(hours=3, minutes=30), "EURO": timedelta(hours=6, minutes=40)}
CYCLE_HOURS = {"GFS": (0, 6, 12, 18), "EURO": (0, 6, 12, 18)}

_lock = threading.RLock()
_runs: dict[str, dict[str, dict]] = {"GFS": {}, "EURO": {}}   # model → run id → {init, steps, u, v}
_series_cache: dict[str, dict] = {}                 # "GFS" / "EURO" (east), "GFS:west" …
_status: dict[str, dict] = {"GFS": {}, "EURO": {}}


# ── GRIB decoding ─────────────────────────────────────────────────────────────

def _split_grib2(buf: bytes):
    """Yield the GRIB2 messages in a byte string (section 0 carries the length)."""
    pos = 0
    while True:
        i = buf.find(b"GRIB", pos)
        if i < 0 or i + 16 > len(buf):
            return
        n = int.from_bytes(buf[i + 8:i + 16], "big")
        if n <= 0 or i + n > len(buf):
            return
        yield buf[i:i + n]
        pos = i + n


def _decode(msg: bytes) -> dict:
    """One GRIB2 message → {name, lat (asc/desc as stored), lon, values[nj, ni]}."""
    import eccodes as ec
    gid = ec.codes_new_from_message(msg)
    try:
        name = ec.codes_get(gid, "shortName")
        ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
        lats = ec.codes_get_array(gid, "distinctLatitudes")
        lons = ec.codes_get_array(gid, "distinctLongitudes")
        vals = ec.codes_get_values(gid).reshape(nj, ni)
        if ec.codes_get(gid, "jScansPositively"):
            vals = vals[::-1]                          # rows north → south
            lats = lats[::-1] if lats[0] < lats[-1] else lats
        else:
            lats = lats[::-1] if lats[0] < lats[-1] else lats
        lons = np.where(lons > 180, lons - 360, lons)
        return {"name": name, "lats": np.asarray(lats, float), "lons": np.asarray(lons, float),
                "values": np.asarray(vals, np.float32)}
    finally:
        ec.codes_release(gid)


def _cut(field: dict, wide: bool = False, west: bool = False) -> np.ndarray:
    """Cut a decoded field to the envelope grid (rows N→S, cols W→E), with
    `west` to the west coast's box, or with `wide` to the wide box: every
    fourth point of a 0.25° field, every point of a 1° one."""
    lats, lons, v = field["lats"], field["lons"], field["values"]
    if lats[0] < lats[-1]:
        lats, v = lats[::-1], v[::-1]
    order = np.argsort(lons)
    lons, v = lons[order], v[:, order]
    spacing = abs(float(lats[0] - lats[1])) if len(lats) > 1 else STEP
    if wide:
        la, lo, ny, nx, k = W_LAT_N, W_LON_W, W_NY, W_NX, int(round(W_STEP / spacing))
    elif west:
        la, lo, ny, nx, k = X_LAT_N, X_LON_W, X_NY, X_NX, 1
    else:
        la, lo, ny, nx, k = LAT_N, LON_W, NY, NX, 1
    r0 = int(np.argmin(np.abs(lats - la)))
    c0 = int(np.argmin(np.abs(lons - lo)))
    out = v[r0:r0 + (ny - 1) * k + 1:k, c0:c0 + (nx - 1) * k + 1:k] if k >= 1 else v[:0]
    if (out.shape != (ny, nx) or abs(lats[r0] - la) > 1e-3 or abs(lons[c0] - lo) > 1e-3
            or abs(spacing * k - (W_STEP if wide else STEP)) > 1e-3):
        raise ValueError(f"grid mismatch: got {out.shape} at lat {lats[r0]} lon {lons[c0]}")
    return out


def _cut_west(field: dict) -> np.ndarray | None:
    """The west box, or None when these records do not cover it."""
    try:
        return _cut(field, west=True)
    except ValueError:
        return None


def _uvg_from(buf: bytes, wide: bool = False) -> tuple:
    """(u, v, gust, wide u, wide v, west u, west v, west gust) from the GRIB
    messages in `buf`; a gust None when absent. `wide` also cuts the wide
    grid from the same records (a global field); otherwise those two are
    None. The west three are None when the records do not reach it."""
    u = v = g = uw = vw = xu = xv = xg = None
    for msg in _split_grib2(buf):
        f = _decode(msg)
        if f["name"] in ("10u", "u"):
            u, uw, xu = _cut(f), (_cut(f, True) if wide else None), _cut_west(f)
        elif f["name"] in ("10v", "v"):
            v, vw, xv = _cut(f), (_cut(f, True) if wide else None), _cut_west(f)
        elif f["name"] == "gust" or f["name"].startswith(("10fg", "fg")):
            g, xg = _cut(f), _cut_west(f)              # GFS `gust`; ECMWF 10fg / 10fg3 / 10fg6
    if u is None or v is None:
        raise ValueError("u/v missing from GRIB")
    return u, v, g, uw, vw, xu, xv, xg


def _gfs_wide(init: datetime, step: int, query: str, label: str) -> bytes | None:
    """The wide box from GFS's 1° file for a 3-hourly step, or None (not due,
    not published, or the request failed — the envelope stands without it and
    the step is asked for again on a later pass)."""
    if not _wide_due("GFS", step):
        return None
    url = (f"{NOMADS_1P00}?dir=%2Fgfs.{init:%Y%m%d}%2F{init:%H}%2Fatmos"
           f"&file=gfs.t{init:%H}z.pgrb2.1p00.f{step:03d}{query}{W_BOX}")
    try:
        buf = _get(url, label, timeout=60)
    except Exception as e:
        print(f"[wind_field] GFS {init:%Y%m%d%H} f{step:03d} 1° file: {e}", flush=True)
        return None
    return buf if buf and buf.startswith(b"GRIB") else None


def _q(a: np.ndarray) -> np.ndarray:
    return np.clip(np.round(a * SCALE), -32767, 32767).astype(np.int16)


NO_GUST = np.int16(-1)                               # gust unknown for this step


def _q_gust(g: np.ndarray | None, shape: tuple = (NY, NX)) -> np.ndarray:
    """Gust field → int16, or NO_GUST everywhere when the step has none (an
    ECMWF +0 h `10fg` is a 224-byte constant field — nothing to show)."""
    if g is None or not np.isfinite(g).any() or float(np.nanmax(g)) <= 0:
        return np.full(shape, NO_GUST, np.int16)
    return np.clip(np.round(np.nan_to_num(g, nan=0.0) * SCALE), 0, 32767).astype(np.int16)


# ── fetchers: one (init, step) → (u, v, gust | None, wide u, wide v,
#    west u, west v, west gust) float32 ───────────────────────────────────────

def _get(url: str, label: str, timeout=60, headers=None, ok404=True) -> bytes | None:
    h = dict(UA)
    if headers:
        h.update(headers)
    record_api_calls(label, 1)
    r = requests.get(url, headers=h, timeout=timeout)
    if r.status_code == 404 and ok404:
        return None
    r.raise_for_status()
    return r.content


def _gfs_nomads(init: datetime, step: int) -> tuple | None:
    url = (f"{NOMADS}?dir=%2Fgfs.{init:%Y%m%d}%2F{init:%H}%2Fatmos"
           f"&file=gfs.t{init:%H}z.pgrb2.0p25.f{step:03d}"
           f"{_GFS_Q}{BOX_BOTH}")
    buf = _get(url, "wind_field_gfs", timeout=60)
    if not buf or not buf.startswith(b"GRIB"):
        return None                                    # not published yet (filter returns HTML)
    u, v, g, _, _, xu, xv, xg = _uvg_from(buf)
    uw = vw = None
    wbuf = _gfs_wide(init, step, _GFS_Q, "wind_field_gfs")
    if wbuf:
        try:
            for msg in _split_grib2(wbuf):
                f = _decode(msg)
                if f["name"] in ("10u", "u"):
                    uw = _cut(f, True)
                elif f["name"] in ("10v", "v"):
                    vw = _cut(f, True)
        except Exception as e:
            print(f"[wind_field] GFS {init:%Y%m%d%H} f{step:03d} 1° file: {e}", flush=True)
            uw = vw = None
    return u, v, g, uw, (vw if uw is not None else None), xu, xv, xg




def _gfs_aws(init: datetime, step: int) -> tuple | None:
    base = f"{GFS_AWS}/gfs.{init:%Y%m%d}/{init:%H}/atmos/gfs.t{init:%H}z.pgrb2.0p25.f{step:03d}"
    idx = _get(base + ".idx", "wind_field_gfs_aws", timeout=30)
    if not idx:
        return None
    lines = idx.decode("ascii", "replace").splitlines()
    starts = [int(l.split(":")[1]) for l in lines]
    ranges = []
    for i, l in enumerate(lines):
        if ":UGRD:10 m above ground:" in l or ":VGRD:10 m above ground:" in l or ":GUST:surface:" in l:
            a = starts[i]
            b = starts[i + 1] - 1 if i + 1 < len(starts) else ""
            ranges.append(f"{a}-{b}")
    if len(ranges) < 2:
        return None
    buf = b"".join(_get(base, "wind_field_gfs_aws", timeout=120, headers={"Range": f"bytes={r}"}, ok404=False)
                   for r in ranges)
    return _uvg_from(buf, _wide_due("GFS", step))      # a global field: the wide grid is in it


def _gfs_step(init, step):
    try:
        out = _gfs_nomads(init, step)
        if out is not None:
            return out
    except Exception as e:
        print(f"[wind_field] GFS {init:%Y%m%d%H} f{step:03d} NOMADS: {e}", flush=True)
    return _gfs_aws(init, step)


def _ecmwf_step(init: datetime, step: int) -> tuple | None:
    stem = f"{init:%Y%m%d}/{init:%H}z/ifs/0p25/oper/{init:%Y%m%d%H}0000-{step}h-oper-fc"
    last = None
    for root in ECMWF_ROOTS:
        try:
            idx = _get(f"{root}/{stem}.index", "wind_field_ecmwf", timeout=30)
            if idx is None:
                last = None
                continue                               # not on this mirror (yet) — try the next
            recs = [json.loads(l) for l in idx.decode().splitlines() if l.strip()]
            sfc = [r for r in recs if r.get("levtype") == "sfc"]
            want = [r for r in sfc if r.get("param") in ("10u", "10v")]
            if len(want) != 2:
                raise ValueError("10u/10v not in index")
            # the gust is `10fg` to +90 h and at the 6-hourly tail, `10fg3`
            # (3 h max) from +93 to +144 — take whichever this step has
            gusts = [r for r in sfc if str(r.get("param", "")).startswith("10fg")]
            if gusts:
                want.append(min(gusts, key=lambda r: len(r["param"])))
            buf = b"".join(_get(f"{root}/{stem}.grib2", "wind_field_ecmwf", timeout=120,
                                headers={"Range": f"bytes={r['_offset']}-{r['_offset'] + r['_length'] - 1}"},
                                ok404=False)
                           for r in want)
            return _uvg_from(buf, True)
        except Exception as e:
            last = e
            print(f"[wind_field] EURO {init:%Y%m%d%H} +{step}h {root.split('/')[2]}: {e}", flush=True)
    if last is None:
        return None                                    # not published on any mirror yet
    raise RuntimeError(f"ECMWF step failed on every mirror: {last}")


FETCH = {"GFS": _gfs_step, "EURO": _ecmwf_step}


def _planned_steps(model: str, init: datetime) -> list[int]:
    if model == "GFS":
        return GFS_STEPS
    return ECMWF_STEPS_LONG if init.hour in (0, 12) else ECMWF_STEPS_SHORT


# ── run store ─────────────────────────────────────────────────────────────────

def _run_id(init: datetime) -> str:
    return f"{init:%Y%m%d%H}"


def _path(model: str, rid: str) -> str:
    return os.path.join(DIR, model, f"{rid}.npz")


def _save(model: str, run: dict):
    p = _path(model, run["id"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, steps=np.asarray(run["steps"], np.int16), u=run["u"], v=run["v"], g=run["g"],
                 gok=np.asarray(run["gok"], bool),
                 uw=run["uw"], vw=run["vw"], wok=np.asarray(run["wok"], bool),
                 xu=run["xu"], xv=run["xv"], xg=run["xg"], xok=np.asarray(run["xok"], bool),
                 init=np.asarray(run["init"].timestamp()), complete=np.asarray(run["complete"]))
    os.replace(tmp, p)


def _load_disk(model: str):
    d = os.path.join(DIR, model)
    if not os.path.isdir(d):
        return
    cutoff = datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".npz"):
            continue
        p = os.path.join(d, fn)
        try:
            with np.load(p) as z:
                init = datetime.fromtimestamp(float(z["init"]), timezone.utc)
                if init < cutoff:
                    os.remove(p)
                    continue
                steps = [int(s) for s in z["steps"]]
                # Files written before gusts (no `g` / `gok`): every step reads
                # as not-yet-fetched, so the updater refills the newest cycles
                # with gusts and the older ones serve the past gust-less.
                g = z["g"] if "g" in z.files else np.full((len(steps), NY, NX), NO_GUST, np.int16)
                gok = [bool(x) for x in z["gok"]] if "gok" in z.files else [False] * len(steps)
                # a step past +0 h fetched without a gust (the fetcher once
                # missed ECMWF's `10fg3` naming) is fetched again
                gok = [ok and not (st > 0 and bool((g[i] < 0).all())) for i, (st, ok) in enumerate(zip(steps, gok))]
                # Files written before the wide grid: no step has it, so the
                # newest cycles are fetched again and the older ones serve
                # the past without it (the map just has no wide field there).
                if "uw" in z.files and z["uw"].shape[1:] == (W_NY, W_NX):
                    uw, vw, wok = z["uw"], z["vw"], [bool(x) for x in z["wok"]]
                else:
                    uw = np.zeros((len(steps), W_NY, W_NX), np.int16)
                    vw, wok = uw.copy(), [False] * len(steps)
                # Files written before the west box (v3.1): the same — the
                # newest cycles are fetched again, the older ones have no
                # west steps (series(coast="west") skips them).
                if "xu" in z.files and z["xu"].shape[1:] == (X_NY, X_NX):
                    xu, xv, xg, xok = z["xu"], z["xv"], z["xg"], [bool(x) for x in z["xok"]]
                else:
                    xu = np.zeros((len(steps), X_NY, X_NX), np.int16)
                    xv, xg, xok = xu.copy(), np.full_like(xu, NO_GUST), [False] * len(steps)
                run = {"id": fn[:-4], "init": init, "steps": steps,
                       "u": z["u"], "v": z["v"], "g": g, "gok": gok, "uw": uw, "vw": vw, "wok": wok,
                       "xu": xu, "xv": xv, "xg": xg, "xok": xok,
                       "complete": bool(z["complete"]) and all(gok) and all(xok)
                                   and all(w or not _wide_due(model, st) for st, w in zip(steps, wok))}
            with _lock:
                _runs[model][run["id"]] = run
        except Exception as e:
            print(f"[wind_field] dropping unreadable {p}: {e}", flush=True)
            try:
                os.remove(p)
            except OSError:
                pass
    _drop_series(model)


def _drop_series(model: str):
    with _lock:
        for k in [k for k in _series_cache if k.split(":")[0] == model]:
            _series_cache.pop(k, None)


def _prune(model: str):
    cutoff = datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)
    for rid, run in list(_runs[model].items()):
        if run["init"] < cutoff:
            del _runs[model][rid]
            try:
                os.remove(_path(model, rid))
            except OSError:
                pass


def _candidates(model: str, now: datetime) -> list[datetime]:
    """Cycle inits that should be published by now, newest first (two days back)."""
    out = []
    for d in range(0, 3):
        day = (now - timedelta(days=d)).replace(hour=0, minute=0, second=0, microsecond=0)
        for h in CYCLE_HOURS[model]:
            init = day.replace(hour=h)
            if init + READY_AFTER[model] <= now:
                out.append(init)
    return sorted(out, reverse=True)


def _fetch_run(model: str, init: datetime, pause: float) -> bool:
    """Fetch (or top up) one run. Returns True if any new step landed.
    Stops at the first unpublished step past +24 h — sources publish in
    order, so the rest isn't there yet; the next pass resumes."""
    rid = _run_id(init)
    with _lock:
        run = _runs[model].get(rid)
    planned = _planned_steps(model, init)
    # a step counts as fetched only once this fetcher (with gusts) has read it
    have = ({s for s, ok, w, x in zip(run["steps"], run["gok"], run["wok"], run["xok"])
             if ok and x and (w or not _wide_due(model, s))}
            if run else set())
    todo = [s for s in planned if s not in have]
    if not todo:
        return False
    got = {}
    fetch = FETCH[model]
    t0 = time.monotonic()
    misses = 0
    for s in todo:
        try:
            uvg = fetch(init, s)
        except Exception as e:
            print(f"[wind_field] {model} {rid} +{s}h: {e}", flush=True)
            if s <= 6 and not got and not run:
                return False                           # source down — try again later
            break                                      # sources publish in order; resume next pass
        if uvg is None:
            if not got and run is None:
                return False                           # run not started
            misses += 1
            if misses >= 3 or s <= 24:
                break                                  # not published yet (a lone skipped file is tolerated)
            continue
        misses = 0
        got[s] = uvg
        if pause:
            time.sleep(pause)
    if not got:
        return False
    with _lock:
        run = _runs[model].get(rid)
        old = set(run["steps"]) if run else set()
        steps = sorted(old | set(got))
        ny, nx = NY, NX
        u = np.zeros((len(steps), ny, nx), np.int16)
        v = np.zeros((len(steps), ny, nx), np.int16)
        g = np.full((len(steps), ny, nx), NO_GUST, np.int16)
        uw = np.zeros((len(steps), W_NY, W_NX), np.int16)
        vw = np.zeros((len(steps), W_NY, W_NX), np.int16)
        xu = np.zeros((len(steps), X_NY, X_NX), np.int16)
        xv = np.zeros((len(steps), X_NY, X_NX), np.int16)
        xg = np.full((len(steps), X_NY, X_NX), NO_GUST, np.int16)
        gok, wok, xok = [], [], []
        for i, s in enumerate(steps):
            if s in got:
                u[i], v[i], g[i] = _q(got[s][0]), _q(got[s][1]), _q_gust(got[s][2])
                w = got[s][3] is not None and got[s][4] is not None
                if w:
                    uw[i], vw[i] = _q(got[s][3]), _q(got[s][4])
                x = got[s][5] is not None and got[s][6] is not None
                if x:
                    xu[i], xv[i], xg[i] = _q(got[s][5]), _q(got[s][6]), _q_gust(got[s][7], (X_NY, X_NX))
                gok.append(True)
                wok.append(w)
                xok.append(x)
            else:
                j = run["steps"].index(s)
                u[i], v[i], g[i] = run["u"][j], run["v"][j], run["g"][j]
                uw[i], vw[i] = run["uw"][j], run["vw"][j]
                xu[i], xv[i], xg[i] = run["xu"][j], run["xv"][j], run["xg"][j]
                gok.append(run["gok"][j])
                wok.append(run["wok"][j])
                xok.append(run["xok"][j])
        new = {"id": rid, "init": init, "steps": steps, "u": u, "v": v, "g": g, "gok": gok,
               "uw": uw, "vw": vw, "wok": wok, "xu": xu, "xv": xv, "xg": xg, "xok": xok,
               "complete": all(s in steps for s in planned) and all(gok) and all(xok)
                           and all(w or not _wide_due(model, st) for st, w in zip(steps, wok))}
        _runs[model][rid] = new
    _drop_series(model)
    _save(model, new)
    print(f"[wind_field] {model} {rid}: +{len(got)} steps ({sum(gok)}/{len(planned)}"
          f"{', complete' if new['complete'] else ''}) in {time.monotonic() - t0:.0f}s", flush=True)
    return True


def update(model: str, pause: float = 0.15) -> bool:
    """One pass: fetch or top up the two newest cycles that should be
    published by now (the newest is usually still publishing; the one
    before it supplies the full ten-day tail)."""
    now = datetime.now(timezone.utc)
    changed = False
    for init in _candidates(model, now)[:2]:
        run = _runs[model].get(_run_id(init))
        if run and run["complete"]:
            continue
        changed |= _fetch_run(model, init, pause)
    _prune(model)
    _status[model] = {"checked": now.isoformat(timespec="seconds"),
                      "runs": {rid: {"steps": len(r["steps"]), "complete": r["complete"]}
                               for rid, r in sorted(_runs[model].items())}}
    return changed


# ── composite series ─────────────────────────────────────────────────────────

def _encode(a: np.ndarray, ny: int = NY, nx: int = NX) -> bytes:
    """Wire format for one field: int16 x-deltas within each row (first
    column raw), the high bytes of every value then the low bytes. The
    client prefix-sums each row back; int16 wraparound cancels exactly."""
    g = a.reshape(ny, nx).astype(np.int32)
    d = g.copy()
    d[:, 1:] -= g[:, :-1]
    b = d.astype(np.int16).ravel().view(np.uint8).reshape(-1, 2)   # little-endian: lo, hi
    return b[:, 1].tobytes() + b[:, 0].tobytes()


def _local_iso(t: datetime, tz: str = TIMEZONE) -> str:
    return t.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%dT%H:%M")


def series(model: str, coast: str = "east") -> dict | None:
    """The map's time series: for every valid hour within [now−3 d, newest
    run +240 h] the newest run that has it. Past hours and hours beyond +48 h
    are kept 3-hourly (the client interpolates between steps); the first 48 h
    keep the model's own cadence. Cached until a run changes. `coast="west"`
    is the same composite over the west box (steps with no west cut are
    skipped), labelled in Pacific time, with no wide grid."""
    west = coast == "west"
    ckey = f"{model}:west" if west else model
    ny, nx = (X_NY, X_NX) if west else (NY, NX)
    with _lock:
        cached = _series_cache.get(ckey)
        if cached and time.monotonic() - cached["built_mono"] < 3600:
            return cached
        runs = sorted(_runs[model].values(), key=lambda r: r["init"], reverse=True)
        if not runs:
            return None
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        t_lo, t_hi = now - timedelta(days=3), runs[0]["init"] + timedelta(hours=240)
        chosen: dict[datetime, tuple] = {}
        for run in runs:                               # newest first → first writer wins
            for i, s in enumerate(run["steps"]):
                t = run["init"] + timedelta(hours=s)
                if t < t_lo or t > t_hi or t in chosen or (west and not run["xok"][i]):
                    continue
                h_ahead = (t - now).total_seconds() / 3600
                if (h_ahead < -1 or h_ahead > 48) and (t.hour % 3):
                    continue
                chosen[t] = (run, i)
        times = sorted(chosen)
        if not times:
            return None
        n = len(times)
        u = np.empty((n, ny * nx), np.int16)
        v = np.empty((n, ny * nx), np.int16)
        g = np.empty((n, ny * nx), np.int16)
        uw = np.empty((0 if west else n, W_NY * W_NX), np.int16)
        vw = np.empty((0 if west else n, W_NY * W_NX), np.int16)
        fu, fv, fg = ("xu", "xv", "xg") if west else ("u", "v", "g")
        tz = COAST_TZ[coast]
        steps = []
        for k, t in enumerate(times):
            run, i = chosen[t]
            u[k] = run[fu][i].ravel()
            v[k] = run[fv][i].ravel()
            g[k] = run[fg][i].ravel()
            if not west:
                uw[k] = run["uw"][i].ravel()
                vw[k] = run["vw"][i].ravel()
            # w: this step has the wide grid (GFS: the 3-hourly steps; a run stored before it: none)
            steps.append({"t": _local_iso(t, tz), "ms": int(t.timestamp() * 1000), "run": run["id"],
                          "lead": int(run["steps"][i]), "w": 0 if west else int(bool(run["wok"][i]))})
        now_i = min(range(n), key=lambda k: abs(times[k] - now))
        # chunks: A = now−3 h … now+48 h, B = the tail, C = the past
        a0 = max(0, now_i - 3)
        a1 = next((k for k in range(a0, n) if (times[k] - now) > timedelta(hours=48)), n)
        bounds = [(a0, a1)]
        if a1 < n:
            bounds.append((a1, n))
        if a0 > 0:
            bounds.append((0, a0))
        chunks, wide_chunks = [], []
        for i0, i1 in bounds:
            raw = b"".join(_encode(u[k], ny, nx) + _encode(v[k], ny, nx) for k in range(i0, i1))
            chunks.append({"i0": i0, "i1": i1, "gz": gzip.compress(raw, 6)})
            if west:
                continue
            raw = b"".join(_encode(uw[k], W_NY, W_NX) + _encode(vw[k], W_NY, W_NX) for k in range(i0, i1))
            wide_chunks.append({"i0": i0, "i1": i1, "gz": gzip.compress(raw, 6)})
        # content token: which run supplies each step — a top-up that only
        # re-sources hours the previous cycle already covered leaves n alone
        tag = hashlib.blake2b(json.dumps([[s["run"], s["lead"], s["w"]] for s in steps]).encode(),
                              digest_size=4).hexdigest()
        sid = f"{model}{'-west' if west else ''}-{runs[0]['id']}-{n}-{now:%Y%m%d%H}-{tag}"
        meta = {"model": model, "grid": X_GRID if west else GRID, "scale": SCALE, "series": sid,
                "steps": steps, "now_index": now_i,
                "chunks": [{"i0": c["i0"], "i1": c["i1"], "bytes": len(c["gz"])} for c in chunks],
                # the same steps on the wide grid: /api/wind_field/data?wide=1&chunk=k | step=i
                "wide": None if west else {
                    "grid": W_GRID,
                    "chunks": [{"i0": c["i0"], "i1": c["i1"], "bytes": len(c["gz"])} for c in wide_chunks]},
                "runs": sorted({s["run"] for s in steps}),
                "built": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        out = {"meta": meta, "chunks": chunks, "wide_chunks": wide_chunks, "u": u, "v": v, "g": g, "uw": uw, "vw": vw,
               "ms": np.asarray([s["ms"] for s in steps], np.int64), "built_mono": time.monotonic(),
               "coast": coast}
        _series_cache[ckey] = out
        return out


def step_gz(model: str, i: int, s: dict | None = None, wide: bool = False,
            coast: str = "east") -> bytes | None:
    s = s or series(model, coast)
    if not s or not (0 <= i < len(s["meta"]["steps"])):
        return None
    if wide:
        if not s["meta"]["wide"]:
            return None
        return gzip.compress(_encode(s["uw"][i], W_NY, W_NX) + _encode(s["vw"][i], W_NY, W_NX), 6)
    ny, nx = (X_NY, X_NX) if s.get("coast") == "west" else (NY, NX)
    return gzip.compress(_encode(s["u"][i], ny, nx) + _encode(s["v"][i], ny, nx), 6)


def sample(model: str, points: list[tuple[float, float]], times_ms, coast: str = "east") -> dict | None:
    """The series read at `points` ((lat, lon) …) for epoch-ms `times_ms`:
    exactly what the page draws at that pixel — u and v linear between the
    two steps bracketing the time, bilinear in the grid, speed from the
    interpolated components. Returns {series, speed_ms, dir_deg, gust_ms}
    (arrays [len(times), len(points)], NaN outside the series' window or the
    grid; gust NaN where the step has none) or None without a series.
    `coast` picks the box (and series) the points are read from."""
    s = series(model, coast)
    if not s:
        return None
    t = np.asarray(times_ms, np.int64)
    ms = s["ms"]
    nt, npt = len(t), len(points)
    out = {"series": s["meta"]["series"],
           "speed_ms": np.full((nt, npt), np.nan), "dir_deg": np.full((nt, npt), np.nan),
           "gust_ms": np.full((nt, npt), np.nan)}
    if not nt or not npt:
        return out
    inside = (t >= ms[0]) & (t <= ms[-1])
    if not inside.any():
        return out
    tt = t[inside]
    b = np.clip(np.searchsorted(ms, tt, side="right"), 1, len(ms) - 1)
    a = b - 1
    span = (ms[b] - ms[a]).astype(float)
    f = np.where(span > 0, (tt - ms[a]) / np.where(span > 0, span, 1), 0.0)   # [nt_in]
    lat = np.asarray([p[0] for p in points], float)
    lon = np.asarray([p[1] for p in points], float)
    la, lo, gy, gx = (X_LAT_N, X_LON_W, X_NY, X_NX) if coast == "west" else (LAT_N, LON_W, NY, NX)
    fy, fx = (la - lat) / STEP, (lon - lo) / STEP
    ok = (fy >= 0) & (fy <= gy - 1) & (fx >= 0) & (fx <= gx - 1)
    y0 = np.clip(np.floor(fy).astype(int), 0, gy - 2)
    x0 = np.clip(np.floor(fx).astype(int), 0, gx - 2)
    dy, dx = fy - y0, fx - x0
    k00 = y0 * gx + x0
    corners = np.stack([k00, k00 + 1, k00 + gx, k00 + gx + 1], 1)          # [npt, 4]
    w = np.stack([(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx], 1)   # [npt, 4]

    def _bilinear(field):                                                # [nt_in, npt]
        ca = field[a][:, corners].astype(float) / SCALE                  # [nt_in, npt, 4]
        cb = field[b][:, corners].astype(float) / SCALE
        c = ca * (1 - f)[:, None, None] + cb * f[:, None, None]
        return (c * w[None]).sum(2)

    u, v = _bilinear(s["u"]), _bilinear(s["v"])
    spd = np.hypot(u, v)
    dirn = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    # gust: a step without one contributes nothing; both missing → NaN
    ga = s["g"][a][:, corners].astype(float)
    gb = s["g"][b][:, corners].astype(float)
    ga_ok, gb_ok = ga[:, :, 0] >= 0, gb[:, :, 0] >= 0                     # per step, grid-wide
    fa = np.where(gb_ok, 1 - f[:, None], 1.0) * ga_ok
    fb = np.where(ga_ok, f[:, None], 1.0) * gb_ok
    gust = ((np.maximum(ga, 0) / SCALE * w[None]).sum(2) * fa
            + (np.maximum(gb, 0) / SCALE * w[None]).sum(2) * fb)
    gust = np.where(ga_ok | gb_ok, np.maximum(gust, spd), np.nan)
    spd[:, ~ok] = np.nan; dirn[:, ~ok] = np.nan; gust[:, ~ok] = np.nan
    out["speed_ms"][inside] = spd
    out["dir_deg"][inside] = dirn
    out["gust_ms"][inside] = gust
    return out


def status() -> dict:
    return {m: {**_status.get(m, {}), "series": (series(m) or {}).get("meta", {}).get("series"),
                "west_series": (series(m, "west") or {}).get("meta", {}).get("series")}
            for m in ("GFS", "EURO")}


# ── updater thread ───────────────────────────────────────────────────────────
_UPDATE_INTERVAL = 600


def _loop():
    for m in ("GFS", "EURO"):
        _load_disk(m)
    for m in ("GFS", "EURO"):
        n = sum(len(r["steps"]) for r in _runs[m].values())
        print(f"[wind_field] {m}: {len(_runs[m])} runs / {n} steps on disk", flush=True)
    while True:
        for m in ("GFS", "EURO"):
            try:
                # data.ecmwf.int answers a burst with 429 (and the S3 mirror
                # with 503 Slow Down); three requests a step, one step a second
                update(m, pause=1.0 if m == "EURO" else 0.15)
            except Exception as e:
                print(f"[wind_field] {m} update failed: {e}", flush=True)
        time.sleep(_UPDATE_INTERVAL)


def start_updater():
    threading.Thread(target=_loop, daemon=True, name="wind-field").start()


if __name__ == "__main__":
    import sys
    for m in ("GFS", "EURO"):
        _load_disk(m)
    models = sys.argv[1:] or ["GFS", "EURO"]
    for m in models:
        t0 = time.time()
        print(m, "changed" if update(m) else "no change", f"{time.time() - t0:.0f}s")
        s = series(m)
        if s:
            md = s["meta"]
            print(f"  series {md['series']}: {len(md['steps'])} steps, "
                  f"{md['steps'][0]['t']} → {md['steps'][-1]['t']}, "
                  f"chunks {[c['bytes'] for c in md['chunks']]}, wide {[c['bytes'] for c in md['wide']['chunks']]}, "
                  f"{sum(x['w'] for x in md['steps'])} steps with the wide grid")
