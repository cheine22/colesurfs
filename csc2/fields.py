"""CSC2 — the per-run field store.

One compressed .npz per model run under `.csc2_data/fields/<source>/<year>/`,
holding everything the feature builder reads from that run:

  gfs      NOAA GFS-Wave, the Atlantic 0.16° grid (gfswave.atlocn.0p16, 0–55°N
           100–50°W): 10 m wind, total sea, wind sea and the three swell
           partitions, at every sample point (csc2.nodes) and on a 1° lattice
           of the basin. 3-hourly to +240 h. One ~0.65 MB file per step.
  ecmwf    ECMWF IFS open data, 0.25°: 10 m wind and sea-level pressure at the
           sample points, the wind on the same 1° lattice (sea points only) and
           at 0.25° over the site's envelope, the pressure at 1° over a wider
           box. 3-hourly to +144 h, 6-hourly to +240 h.
  gfs_msl  GFS sea-level pressure at 1° over that wider box, 6-hourly.

The same `ingest_*` functions serve the historical backfill and each new run,
so a feature is built the same way in training and live.

    python -m csc2.fields gfs   --start 2021-03-23      # newest run first
    python -m csc2.fields ecmwf --start 2025-04-28
    python -m csc2.fields gfs_msl --start 2021-03-23
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from csc2.nodes import sample_points  # noqa: E402
from csc2.schema import CSC2_DATA_DIR, LOGS_DIR  # noqa: E402

FIELDS_DIR = CSC2_DATA_DIR / "fields"
STATIC = FIELDS_DIR / "static.npz"

GFS_AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GFS_NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"
ECMWF_ROOTS = ("https://storage.googleapis.com/ecmwf-open-data",
               "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
               "https://data.ecmwf.int/forecasts")
UA = {"User-Agent": "ColeSurfs/3.2 (surfreport.coleheine.com)"}

GFS_STEPS = list(range(0, 241, 3))
ECMWF_STEPS = list(range(0, 145, 3)) + list(range(150, 241, 6))
MSL_STEPS = list(range(0, 241, 6))
GFS_FIRST = datetime(2021, 3, 23, 0, tzinfo=timezone.utc)     # GFSv16: waves inside the GFS
ECMWF_FIRST = datetime(2024, 3, 1, 0, tzinfo=timezone.utc)    # the 0.25° layout this reads

# ── the GFS Atlantic wave grid ────────────────────────────────────────────────
A_NJ, A_NI = 331, 301
A_LAT0, A_LON0, A_D = 55.0, -100.0, 1.0 / 6.0     # rows north → south, cols west → east
GFS_VARS = ("u", "v", "hs", "tp", "dp", "ww_h", "ww_t", "ww_d",
            "s1_h", "s1_t", "s1_d", "s2_h", "s2_t", "s2_d", "s3_h", "s3_t", "s3_d")
_GFS_SHORT = {"u": "u", "v": "v", "swh": "hs", "perpw": "tp", "dirpw": "dp",
              "shww": "ww_h", "mpww": "ww_t", "wvdir": "ww_d"}
_GFS_PART = {"shts": "h", "mpts": "t", "swdir": "d"}
# int16 scale per variable: 0.01 m, 0.01 s, 0.1°, 0.01 m/s
_SCALE = {v: (10.0 if v.endswith("_d") or v == "dp" else 100.0) for v in GFS_VARS}
NA16 = -32768

# ── the 1° lattice of the basin: 55 × 50 cells of 6 × 6 wave-grid points ──────
G1_NY, G1_NX, G1_K = 55, 50, 6
G1_LAT = A_LAT0 - (np.arange(G1_NY) * G1_K + (G1_K - 1) / 2) * A_D      # cell centres
G1_LON = A_LON0 + (np.arange(G1_NX) * G1_K + (G1_K - 1) / 2) * A_D
G1_WAVE = GFS_VARS[2:]                                                   # sampled, not averaged

# ── ECMWF / GFS 1° pressure box and the 0.25° regional wind box ──────────────
MSL_LAT = np.arange(65.0, -0.5, -1.0)            # 66
MSL_LON = np.arange(-110.0, -29.5, 1.0)          # 81
REG_LAT_N, REG_LAT_S, REG_LON_W, REG_LON_E = 48.0, 30.0, -82.0, -55.0   # = wind_field's envelope
REG_NY, REG_NX = 73, 109


# ── http ──────────────────────────────────────────────────────────────────────

def _session(pool: int = 16):
    import requests
    s = requests.Session()
    a = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=pool)
    s.mount("https://", a)
    s.headers.update(UA)
    return s


def _get(sess, url: str, rng: tuple[int, int] | None = None, timeout: float = 60, tries: int = 5):
    """Body, or None on 404. Retries what can pass (429 / 5xx / network)."""
    h = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else None
    last = None
    for k in range(tries):
        try:
            r = sess.get(url, headers=h, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
            else:
                r.raise_for_status()
                return r.content
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(30, 1.5 * 2 ** k))
    raise RuntimeError(f"{url.rsplit('/', 1)[-1]}: {last}")


def _split_grib2(buf: bytes):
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


# ── paths ─────────────────────────────────────────────────────────────────────

def run_id(init: datetime) -> str:
    return init.strftime("%Y%m%d%H")


def run_path(source: str, init: datetime) -> Path:
    return FIELDS_DIR / source / f"{init:%Y}" / f"{run_id(init)}.npz"


def _save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _q16(a: np.ndarray, scale: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        q = np.rint(a * scale)
    return np.where(np.isfinite(q), np.clip(q, -32767, 32767), NA16).astype(np.int16)


def unq16(a: np.ndarray, scale: float) -> np.ndarray:
    return np.where(a == NA16, np.nan, a.astype(np.float32) / scale)


# ── GFS wave ──────────────────────────────────────────────────────────────────

def gfs_url(init: datetime, step: int, root: str = GFS_AWS) -> str:
    return (f"{root}/gfs.{init:%Y%m%d}/{init:%H}/wave/gridded/"
            f"gfswave.t{init:%H}z.atlocn.0p16.f{step:03d}.grib2")


def _gfs_decode(buf: bytes) -> dict[str, np.ndarray]:
    import eccodes as ec
    out: dict[str, np.ndarray] = {}
    for msg in _split_grib2(buf):
        gid = ec.codes_new_from_message(msg)
        try:
            sn = ec.codes_get(gid, "shortName")
            if sn in _GFS_SHORT:
                key = _GFS_SHORT[sn]
            elif sn in _GFS_PART:
                lv = ec.codes_get(gid, "level")
                if lv not in (1, 2, 3):
                    continue
                key = f"s{lv}_{_GFS_PART[sn]}"
            else:
                continue
            if (ec.codes_get(gid, "Nj"), ec.codes_get(gid, "Ni")) != (A_NJ, A_NI):
                raise ValueError(f"unexpected grid {ec.codes_get(gid, 'Nj')}x{ec.codes_get(gid, 'Ni')}")
            miss = ec.codes_get(gid, "missingValue")
            v = ec.codes_get_values(gid).reshape(A_NJ, A_NI)
            if ec.codes_get(gid, "jScansPositively"):
                v = v[::-1]
            a = v.astype(np.float32)
            a[v == miss] = np.nan
            out[key] = a
        finally:
            ec.codes_release(gid)
    return out


def _nearest_sea(mask: np.ndarray, pts: list[tuple[str, float, float]]) -> np.ndarray:
    """(j, i) of the sea point nearest each (id, lat, lon)."""
    jj, ii = np.nonzero(mask)
    la = A_LAT0 - jj * A_D
    lo = A_LON0 + ii * A_D
    out = np.zeros((len(pts), 2), np.int16)
    for k, (_id, lat, lon) in enumerate(pts):
        d = (la - lat) ** 2 + ((lo - lon) * np.cos(np.radians(lat))) ** 2
        m = int(np.argmin(d))
        out[k] = (jj[m], ii[m])
    return out


def _g1_centres(mask: np.ndarray) -> np.ndarray:
    """(j, i) of the sea point nearest the centre of each 1° cell, -1 where
    the cell is all land."""
    k = G1_K
    blocks = mask[:G1_NY * k, :G1_NX * k].reshape(G1_NY, k, G1_NX, k).transpose(0, 2, 1, 3).reshape(G1_NY, G1_NX, k * k)
    oj, oi = np.divmod(np.arange(k * k), k)
    order = np.argsort((oj - (k - 1) / 2) ** 2 + (oi - (k - 1) / 2) ** 2, kind="stable")
    first = np.argmax(blocks[:, :, order], axis=2)
    pick = order[first]
    out = np.full((G1_NY, G1_NX, 2), -1, np.int16)
    has = blocks.any(axis=2)
    out[..., 0] = np.where(has, np.arange(G1_NY)[:, None] * k + oj[pick], -1)
    out[..., 1] = np.where(has, np.arange(G1_NX)[None, :] * k + oi[pick], -1)
    return out


def static(sess=None) -> dict:
    """The wave grid's sea mask and what is derived from it once: the sample
    points' grid indices and each 1° cell's centre point. Built from one wave
    file the first time it is asked for."""
    if STATIC.exists():
        z = np.load(STATIC, allow_pickle=False)
        ids = [str(x) for x in z["pt_ids"]]
        if ids == [p[0] for p in sample_points()]:
            return {k: z[k] for k in z.files}
    sess = sess or _session()
    buf = None
    init = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=2)
    for back in range(6):
        buf = _get(sess, gfs_url(init - timedelta(days=back), 0))
        if buf:
            break
    if not buf:
        raise RuntimeError("no GFS wave file to build the sea mask from")
    mask = np.isfinite(_gfs_decode(buf)["hs"])
    pts = sample_points()
    s = {"mask": mask, "pt_ids": np.array([p[0] for p in pts]),
         "pt_ll": np.array([(p[1], p[2]) for p in pts], np.float32),
         "pt_ij": _nearest_sea(mask, pts), "g1_ij": _g1_centres(mask)}
    _save(STATIC, **s)
    return s


def ingest_gfs(init: datetime, force: bool = False, root: str = GFS_AWS,
               min_steps: int = 60, threads: int = 6) -> dict:
    """Fetch and store one GFS-Wave run. Returns {run, status, steps}; a run
    with fewer than `min_steps` of its 81 steps is not stored."""
    rid = run_id(init)
    path = run_path("gfs", init)
    if path.exists() and not force:
        return {"run": rid, "status": "have"}
    sess = _session(threads + 2)
    st = static(sess)
    pts = sample_points()
    ij = st["pt_ij"].astype(np.int64)
    g1 = st["g1_ij"].astype(np.int64)
    g1_ok = g1[..., 0] >= 0
    gj, gi = np.where(g1_ok, g1[..., 0], 0), np.where(g1_ok, g1[..., 1], 0)
    k = G1_K
    S, P = len(GFS_STEPS), len(pts)
    pt = np.full((S, P, len(GFS_VARS)), np.nan, np.float32)
    g1w = np.full((S, G1_NY, G1_NX, len(G1_WAVE)), NA16, np.int16)
    g1uv = np.full((S, G1_NY, G1_NX, 2), NA16, np.int16)
    got = np.zeros(S, bool)
    refit = False

    def fetch(step):
        return step, _get(sess, gfs_url(init, step, root))

    with ThreadPoolExecutor(threads) as ex:
        for fut in as_completed([ex.submit(fetch, s) for s in GFS_STEPS]):
            try:
                step, buf = fut.result()
            except Exception:
                continue
            if not buf:
                continue
            try:
                f = _gfs_decode(buf)
            except Exception:
                continue
            if "hs" not in f or "u" not in f:
                continue
            if not refit:
                # an older run's mask can lack a point this one has; move those only
                dry = ~np.isfinite(f["hs"][ij[:, 0], ij[:, 1]])
                if dry.any():
                    fix = _nearest_sea(np.isfinite(f["hs"]), [p for p, d in zip(pts, dry) if d])
                    ij[dry] = fix
                refit = True
            si = GFS_STEPS.index(step)
            for vi, v in enumerate(GFS_VARS):
                a = f.get(v)
                if a is None:
                    continue
                pt[si, :, vi] = a[ij[:, 0], ij[:, 1]]
                if vi >= 2:
                    c = a[gj, gi]
                    c[~g1_ok] = np.nan
                    g1w[si, :, :, vi - 2] = _q16(c, _SCALE[v])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for ui, v in enumerate(("u", "v")):
                    m = np.nanmean(f[v][:G1_NY * k, :G1_NX * k].reshape(G1_NY, k, G1_NX, k), axis=(1, 3))
                    g1uv[si, :, :, ui] = _q16(m, 100.0)
            got[si] = True
    n = int(got.sum())
    if n < min_steps:
        return {"run": rid, "status": "missing" if n == 0 else "short", "steps": n}
    _save(path, steps=np.array(GFS_STEPS, np.int16), got=got, pt=pt, pt_ij=ij.astype(np.int16),
          pt_ids=st["pt_ids"], g1w=g1w, g1uv=g1uv)
    return {"run": rid, "status": "ok", "steps": n}


# ── ECMWF ─────────────────────────────────────────────────────────────────────

def _ec_stems(init: datetime, step: int) -> list[str]:
    f = f"{init:%Y%m%d%H}0000-{step}h-oper-fc"
    return [f"{init:%Y%m%d}/{init:%H}z/ifs/0p25/oper/{f}", f"{init:%Y%m%d}/{init:%H}z/0p25/oper/{f}"]


def _ec_step(sess, init: datetime, step: int) -> dict[str, bytes] | None:
    """{'10u','10v','msl'} GRIB messages for one step, or None when no mirror
    has it."""
    err = None
    for root in ECMWF_ROOTS:
        for stem in _ec_stems(init, step):
            try:
                idx = _get(sess, f"{root}/{stem}.index", timeout=30, tries=3)
                if idx is None:
                    continue
                want = {}
                for ln in idx.decode().splitlines():
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    if r.get("levtype") == "sfc" and r.get("param") in ("10u", "10v", "msl"):
                        want[r["param"]] = r
                if not {"10u", "10v"} <= set(want):
                    raise ValueError("10u/10v not in index")
                return {p: _get(sess, f"{root}/{stem}.grib2",
                                rng=(r["_offset"], r["_offset"] + r["_length"] - 1), timeout=120)
                        for p, r in want.items()}
            except Exception as e:
                err = e
    if err:
        raise RuntimeError(f"ECMWF {run_id(init)} +{step}h: {err}")
    return None


def _global_025(msg: bytes) -> np.ndarray:
    """A global 0.25° field as [721, 1440], rows 90°N → 90°S, cols 180°W → east."""
    import eccodes as ec
    gid = ec.codes_new_from_message(msg)
    try:
        nj, ni = ec.codes_get(gid, "Nj"), ec.codes_get(gid, "Ni")
        if (nj, ni) != (721, 1440):
            raise ValueError(f"unexpected grid {nj}x{ni}")
        v = ec.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
        if ec.codes_get(gid, "jScansPositively"):
            v = v[::-1]
        lon0 = float(ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        shift = int(round(((lon0 + 180.0) % 360.0) / 0.25))
        return np.roll(v, shift, axis=1) if shift else v
    finally:
        ec.codes_release(gid)


def _bilinear_025(a: np.ndarray, ll: np.ndarray) -> np.ndarray:
    r = (90.0 - ll[:, 0]) / 0.25
    c = ((ll[:, 1] + 180.0) % 360.0) / 0.25
    r0 = np.clip(np.floor(r).astype(int), 0, 719)
    c0 = np.floor(c).astype(int) % 1440
    c1 = (c0 + 1) % 1440
    fr, fc = (r - r0).astype(np.float32), (c - np.floor(c)).astype(np.float32)
    return ((a[r0, c0] * (1 - fc) + a[r0, c1] * fc) * (1 - fr)
            + (a[r0 + 1, c0] * (1 - fc) + a[r0 + 1, c1] * fc) * fr)


def _ec_basin_sea(mask: np.ndarray) -> np.ndarray:
    """The wave grid's sea mask read at the 0.25° points of the basin box
    (55°N → 0.25°N, 100°W → 50.25°W): [220, 200]."""
    la = 55.0 - np.arange(G1_NY * 4) * 0.25
    lo = -100.0 + np.arange(G1_NX * 4) * 0.25
    j = np.clip(np.rint((A_LAT0 - la) / A_D).astype(int), 0, A_NJ - 1)
    i = np.clip(np.rint((lo - A_LON0) / A_D).astype(int), 0, A_NI - 1)
    return mask[np.ix_(j, i)]


def ingest_ecmwf(init: datetime, force: bool = False, min_steps: int = 50, threads: int = 10) -> dict:
    rid = run_id(init)
    path = run_path("ecmwf", init)
    if path.exists() and not force:
        return {"run": rid, "status": "have"}
    sess = _session(threads + 2)
    st = static(sess)
    ll = st["pt_ll"].astype(np.float64)
    sea = _ec_basin_sea(st["mask"])
    sea_n = sea.reshape(G1_NY, 4, G1_NX, 4).sum(axis=(1, 3)).astype(np.float32)
    S, P = len(ECMWF_STEPS), len(ll)
    pt = np.full((S, P, 3), np.nan, np.float32)
    g1uv = np.full((S, G1_NY, G1_NX, 2), NA16, np.int16)
    msl = np.full((S, len(MSL_LAT), len(MSL_LON)), NA16, np.int16)
    reg = np.full((S, REG_NY, REG_NX, 2), NA16, np.int16)
    got = np.zeros(S, bool)
    br0, bc0 = int((90 - 55) / 0.25), int((-100 + 180) / 0.25)
    mr = ((90.0 - MSL_LAT) / 0.25).astype(int)
    mc = ((MSL_LON + 180.0) / 0.25).astype(int)
    rr0, rc0 = int((90 - REG_LAT_N) / 0.25), int((REG_LON_W + 180) / 0.25)

    def fetch(step):
        return step, _ec_step(sess, init, step)

    with ThreadPoolExecutor(threads) as ex:
        for fut in as_completed([ex.submit(fetch, s) for s in ECMWF_STEPS]):
            try:
                step, msgs = fut.result()
            except Exception:
                continue
            if not msgs:
                continue
            try:
                f = {p: _global_025(b) for p, b in msgs.items()}
            except Exception:
                continue
            si = ECMWF_STEPS.index(step)
            for ui, p in enumerate(("10u", "10v")):
                a = f[p]
                pt[si, :, ui] = _bilinear_025(a, ll)
                b = a[br0:br0 + G1_NY * 4, bc0:bc0 + G1_NX * 4]
                with np.errstate(invalid="ignore", divide="ignore"):
                    m = np.where(sea, b, 0).reshape(G1_NY, 4, G1_NX, 4).sum(axis=(1, 3)) / sea_n
                g1uv[si, :, :, ui] = _q16(np.where(sea_n > 0, m, np.nan), 100.0)
                reg[si, :, :, ui] = _q16(a[rr0:rr0 + REG_NY, rc0:rc0 + REG_NX], 100.0)
            if "msl" in f:
                pt[si, :, 2] = _bilinear_025(f["msl"], ll) / 100.0
                msl[si] = _q16(f["msl"][np.ix_(mr, mc)] / 100.0, 10.0)
            got[si] = True
    n = int(got.sum())
    if n < min_steps:
        return {"run": rid, "status": "missing" if n == 0 else "short", "steps": n}
    _save(path, steps=np.array(ECMWF_STEPS, np.int16), got=got, pt=pt, pt_ids=st["pt_ids"],
          g1uv=g1uv, msl=msl, reg=reg)
    return {"run": rid, "status": "ok", "steps": n}


# ── GFS sea-level pressure ────────────────────────────────────────────────────

def ingest_gfs_msl(init: datetime, force: bool = False, min_steps: int = 30, threads: int = 8) -> dict:
    """PRMSL is the first message of NCEP's 1° file, so one ranged request a
    step reads it without the index."""
    import eccodes as ec
    rid = run_id(init)
    path = run_path("gfs_msl", init)
    if path.exists() and not force:
        return {"run": rid, "status": "have"}
    sess = _session(threads + 2)
    S = len(MSL_STEPS)
    msl = np.full((S, len(MSL_LAT), len(MSL_LON)), NA16, np.int16)
    got = np.zeros(S, bool)
    rows = (90.0 - MSL_LAT).astype(int)
    cols = (MSL_LON % 360.0).astype(int)

    def fetch(step):
        url = f"{GFS_AWS}/gfs.{init:%Y%m%d}/{init:%H}/atmos/gfs.t{init:%H}z.pgrb2.1p00.f{step:03d}"
        return step, _get(sess, url, rng=(0, 249_999))

    with ThreadPoolExecutor(threads) as ex:
        for fut in as_completed([ex.submit(fetch, s) for s in MSL_STEPS]):
            try:
                step, buf = fut.result()
                msg = next(_split_grib2(buf), None) if buf else None
                if not msg:
                    continue
                gid = ec.codes_new_from_message(msg)
                try:
                    if ec.codes_get(gid, "shortName") != "prmsl" or \
                            (ec.codes_get(gid, "Nj"), ec.codes_get(gid, "Ni")) != (181, 360):
                        continue
                    v = ec.codes_get_values(gid).reshape(181, 360)
                    if ec.codes_get(gid, "jScansPositively"):
                        v = v[::-1]
                finally:
                    ec.codes_release(gid)
            except Exception:
                continue
            si = MSL_STEPS.index(step)
            msl[si] = _q16(v[np.ix_(rows, cols)] / 100.0, 10.0)
            got[si] = True
    n = int(got.sum())
    if n < min_steps:
        return {"run": rid, "status": "missing" if n == 0 else "short", "steps": n}
    _save(path, steps=np.array(MSL_STEPS, np.int16), got=got, msl=msl)
    return {"run": rid, "status": "ok", "steps": n}


INGEST = {"gfs": ingest_gfs, "ecmwf": ingest_ecmwf, "gfs_msl": ingest_gfs_msl}


# ── reading ───────────────────────────────────────────────────────────────────

def load(source: str, init: datetime) -> dict | None:
    p = run_path(source, init)
    if not p.exists():
        return None
    try:
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}
    except Exception:
        return None


def runs_on_disk(source: str) -> list[datetime]:
    d = FIELDS_DIR / source
    out = []
    if d.exists():
        for p in d.glob("*/*.npz"):
            try:
                out.append(datetime.strptime(p.stem, "%Y%m%d%H").replace(tzinfo=timezone.utc))
            except ValueError:
                continue
    return sorted(out)


# ── backfill ──────────────────────────────────────────────────────────────────

def _work(args) -> dict:
    source, ts = args
    init = datetime.fromtimestamp(ts, timezone.utc)
    try:
        return INGEST[source](init)
    except Exception as e:
        return {"run": run_id(init), "status": "error", "error": f"{type(e).__name__}: {e}"}


def backfill(source: str, start: datetime, end: datetime, procs: int) -> dict:
    from multiprocessing import get_context
    from csc2.progress import Job
    FIELDS_DIR.mkdir(parents=True, exist_ok=True)
    static()
    runs = []
    t = end
    while t >= start:
        runs.append(t)
        t -= timedelta(hours=12)
    todo = [r for r in runs if not run_path(source, r).exists()]
    job = Job(source, len(runs))
    job.skip(len(runs) - len(todo), note=f"{start:%Y-%m-%d} → {end:%Y-%m-%d}, newest first")
    counts: dict[str, int] = {}
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log = (LOGS_DIR / f"fields_{source}.log").open("a")
    with get_context("spawn").Pool(procs) as pool:
        for res in pool.imap_unordered(_work, [(source, r.timestamp()) for r in todo]):
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            bad = res["status"] not in ("ok", "have")
            if bad:
                log.write(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {res}\n")
                log.flush()
            job.tick(1, failed=int(bad), note=f"{start:%Y-%m-%d} → {end:%Y-%m-%d}, newest first; at {res['run']}")
    job.finish("done", note=f"{start:%Y-%m-%d} → {end:%Y-%m-%d}; " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    log.write(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} backfill {source} {counts}\n")
    log.close()
    return counts


def latest_cycle(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    return now.replace(hour=0 if now.hour < 12 else 12, minute=0, second=0, microsecond=0)


def main() -> int:
    ap = argparse.ArgumentParser(prog="csc2.fields")
    ap.add_argument("source", choices=sorted(INGEST))
    ap.add_argument("--start", default=None, help="YYYY-MM-DD (UTC); default: the source's first run")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD[THH]; default: the newest finished cycle")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    first = {"gfs": GFS_FIRST, "gfs_msl": GFS_FIRST, "ecmwf": ECMWF_FIRST}[a.source]
    start = datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=timezone.utc) if a.start else first
    if a.end:
        fmt = "%Y-%m-%dT%H" if "T" in a.end else "%Y-%m-%d"
        end = datetime.strptime(a.end, fmt).replace(tzinfo=timezone.utc)
    else:
        end = latest_cycle(datetime.now(timezone.utc) - timedelta(hours=10))
    print(f"[csc2.fields] {a.source}: {start:%Y-%m-%d %HZ} → {end:%Y-%m-%d %HZ}, {a.procs} procs", flush=True)
    counts = backfill(a.source, max(start, first), end, a.procs)
    print(f"[csc2.fields] {a.source} done: {counts}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
