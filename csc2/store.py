"""CSC2 — the run archives as arrays.

The field store keeps one file per run (csc2.fields) and the swell archive one
shard per cycle (csc2.logger); a feature is a lookup across runs (this run, the
one before it, the hours before this run began), so both are laid out here on
one grid:

    cycle index  ci = (cycle − T0) / 12 h       T0 = 2021-03-23 00Z
    step index   si = lead / 3 h                0 … 80
    time index   ti = 4·ci + si                 the 3-hourly clock

`sync()` copies new runs into flat files under `.csc2_data/cache/store/`
(float16, NaN = missing; a run's storm descriptors are computed once, here)
and every reader is then a slice of a memory map.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from csc2 import fields as F
from csc2.nodes import TARGETS, buoy_node, sample_points
from csc2.schema import CSC2_DATA_DIR

T0 = F.GFS_FIRST
N_STEPS = 81
STEP_H = 3
STORE_DIR = CSC2_DATA_DIR / "cache" / "store"
VERSION = 1

POINT_IDS = [p[0] for p in sample_points()]
N_PTS = len(POINT_IDS)
N_GV = len(F.GFS_VARS)

# Fetch descriptors, per target buoy then basin-wide (see _wind_desc).
FETCH_NAMES = ("e_near", "e_mid", "e_far", "area", "umax", "dist", "brg_sin", "brg_cos")
WIND_DESC = [f"{b}_{n}" for b in TARGETS for n in FETCH_NAMES] + ["ws_max", "ws_lat", "ws_lon", "gale_area"]
MSL_DESC = ["p_min", "p_lat", "p_lon"]
NEAR_KM, FAR_KM = 600.0, 1600.0
FETCH_MIN_MS = 8.0          # a cell counts toward the fetch's position past this
FETCH_AREA_MS = 10.0
GALE_MS = 17.2


def cycle_of(ci: int) -> datetime:
    return T0 + timedelta(hours=12 * int(ci))


def ci_of(t: datetime) -> int:
    return int(round((t - T0).total_seconds() / 43200))


def n_cycles_now(now: datetime | None = None) -> int:
    return ci_of(now or datetime.now(timezone.utc)) + 1


# ── geometry of the 1° lattice as each target sees it ────────────────────────

_geom: dict = {}


def _geometry() -> dict:
    """Per target: distance, bearing and open-water visibility of every 1°
    cell, plus the cell areas. A cell is visible when the straight line to the
    buoy stays on water in the wave grid's own sea mask."""
    if _geom:
        return _geom
    mask = F.static()["mask"]
    lat2, lon2 = np.meshgrid(F.G1_LAT, F.G1_LON, indexing="ij")
    area = (111.2 ** 2) * np.cos(np.radians(lat2))                 # km² of a 1° cell
    out = {"area": area.astype(np.float32), "lat": lat2, "lon": lon2}
    for b in TARGETS:
        n = buoy_node(b)
        p1, p2 = np.radians(n["lat"]), np.radians(lat2)
        dl = np.radians(lon2 - n["lon"])
        a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        brg = (np.degrees(np.arctan2(np.sin(dl) * np.cos(p2),
                                     np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) + 360) % 360
        k = np.linspace(0.0, 1.0, 80)[None, None, :]
        la = n["lat"] + (lat2[..., None] - n["lat"]) * k
        lo = n["lon"] + (lon2[..., None] - n["lon"]) * k
        jj = np.clip(np.rint((F.A_LAT0 - la) / F.A_D).astype(int), 0, F.A_NJ - 1)
        ii = np.clip(np.rint((lo - F.A_LON0) / F.A_D).astype(int), 0, F.A_NI - 1)
        wet = mask[jj, ii]
        wet[..., :3] = True                                          # the buoy's own cell
        vis = wet.mean(axis=2) >= 0.97
        # unit vector from the cell toward the buoy, (east, north)
        ex, ey = -np.sin(np.radians(brg)), -np.cos(np.radians(brg))
        out[b] = {"dist": dist.astype(np.float32), "brg": brg.astype(np.float32), "vis": vis,
                  "ex": ex.astype(np.float32), "ey": ey.astype(np.float32),
                  "w": (1.0 / np.maximum(dist, 300.0)).astype(np.float32)}
    out["basin"] = (lon2 >= -82.0) & (lat2 >= 10.0)
    _geom.update(out)
    return _geom


def _wind_desc(g1uv: np.ndarray) -> np.ndarray:
    """[steps, 55, 50, 2] int16 wind on the 1° lattice → [steps, len(WIND_DESC)].

    For each target, the wind component blowing from a visible cell toward the
    buoy, u₊ = max(u·ê, 0): `e_*` = Σ area · u₊² / distance over the cells
    nearer than 600 km, 600–1600 km and beyond; `area` the km² with u₊ ≥ 10
    m/s; `umax` the strongest u₊; `dist` and `brg_*` the u₊²-weighted centre
    of the cells with u₊ ≥ 8 m/s. Basin-wide (east of 82°W, north of 10°N):
    the strongest wind, where it is, and the km² at gale force."""
    g = _geometry()
    u = F.unq16(g1uv[..., 0], 100.0)
    v = F.unq16(g1uv[..., 1], 100.0)
    S = u.shape[0]
    out = np.full((S, len(WIND_DESC)), np.nan, np.float32)
    ok = np.isfinite(u) & np.isfinite(v)
    if not ok.any():
        return out
    u0, v0 = np.where(ok, u, 0.0), np.where(ok, v, 0.0)
    k = 0
    for b in TARGETS:
        gb = g[b]
        up = np.maximum(u0 * gb["ex"] + v0 * gb["ey"], 0.0) * (gb["vis"] & ok)
        e = g["area"] * up ** 2 * gb["w"]
        near, far = gb["dist"] < NEAR_KM, gb["dist"] >= FAR_KM
        out[:, k] = (e * near).sum(axis=(1, 2))
        out[:, k + 1] = (e * (~near & ~far)).sum(axis=(1, 2))
        out[:, k + 2] = (e * far).sum(axis=(1, 2))
        out[:, k + 3] = (g["area"] * (up >= FETCH_AREA_MS)).sum(axis=(1, 2))
        out[:, k + 4] = up.max(axis=(1, 2))
        wgt = np.where(up >= FETCH_MIN_MS, g["area"] * up ** 2, 0.0)
        tot = wgt.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, k + 5] = (wgt * gb["dist"]).sum(axis=(1, 2)) / tot
            s = (wgt * np.sin(np.radians(gb["brg"]))).sum(axis=(1, 2)) / tot
            c = (wgt * np.cos(np.radians(gb["brg"]))).sum(axis=(1, 2)) / tot
        out[:, k + 6], out[:, k + 7] = s, c
        k += len(FETCH_NAMES)
    sp = np.where(ok & g["basin"], np.hypot(u0, v0), -1.0)
    flat = sp.reshape(S, -1)
    am = flat.argmax(axis=1)
    out[:, k] = flat[np.arange(S), am]
    out[:, k + 1] = g["lat"].reshape(-1)[am]
    out[:, k + 2] = g["lon"].reshape(-1)[am]
    out[:, k + 3] = (g["area"] * (sp >= GALE_MS)).sum(axis=(1, 2))
    out[~ok.any(axis=(1, 2))] = np.nan
    return out


_MSL_BOX = ((F.MSL_LAT >= 15.0) & (F.MSL_LAT <= 55.0))[:, None] & ((F.MSL_LON >= -85.0) & (F.MSL_LON <= -45.0))[None, :]


def _msl_desc(msl: np.ndarray) -> np.ndarray:
    """[steps, 66, 81] int16 pressure → the deepest pressure over 15–55°N
    85–45°W and where it is: [steps, 3]."""
    p = F.unq16(msl, 10.0)
    S = p.shape[0]
    out = np.full((S, 3), np.nan, np.float32)
    q = np.where(np.isfinite(p) & _MSL_BOX, p, np.inf).reshape(S, -1)
    am = q.argmin(axis=1)
    val = q[np.arange(S), am]
    good = np.isfinite(val)
    la, lo = np.meshgrid(F.MSL_LAT, F.MSL_LON, indexing="ij")
    out[good, 0] = val[good]
    out[good, 1] = la.reshape(-1)[am][good]
    out[good, 2] = lo.reshape(-1)[am][good]
    return out


def _to_steps(a: np.ndarray, steps: np.ndarray, got: np.ndarray) -> np.ndarray:
    """A run's [its steps, …] array on the 81 three-hourly steps, linear in
    time across a 6-hourly tail; NaN outside what it has."""
    out = np.full((N_STEPS,) + a.shape[1:], np.nan, np.float32)
    have = np.asarray(steps)[np.asarray(got, bool)]
    vals = a[np.asarray(got, bool)].astype(np.float32)
    if len(have) == 0:
        return out
    tgt = np.arange(N_STEPS) * STEP_H
    hi = np.searchsorted(have, tgt, side="left")
    for k, t in enumerate(tgt):
        j = hi[k]
        if j < len(have) and have[j] == t:
            out[k] = vals[j]
        elif 0 < j < len(have) and have[j] - have[j - 1] <= 6:
            f = (t - have[j - 1]) / (have[j] - have[j - 1])
            out[k] = vals[j - 1] * (1 - f) + vals[j] * f
    return out


# ── the flat files ────────────────────────────────────────────────────────────

_SPECS = {
    "gfs_pt":   ((N_STEPS, N_PTS, N_GV), np.float16),
    "gfs_desc": ((N_STEPS, len(WIND_DESC)), np.float32),
    "gmsl_desc": ((N_STEPS, len(MSL_DESC)), np.float32),
    "ec_pt":    ((N_STEPS, N_PTS, 3), np.float16),
    "ec_desc":  ((N_STEPS, len(WIND_DESC) + len(MSL_DESC)), np.float32),
}


def _meta_path() -> Path:
    return STORE_DIR / "meta.json"


def _read_meta() -> dict:
    try:
        m = json.loads(_meta_path().read_text())
    except (OSError, ValueError):
        return {}
    if m.get("version") != VERSION or m.get("points") != POINT_IDS:
        return {}
    return m


def _open(name: str, n_c: int, mode: str = "r"):
    shape, dtype = _SPECS[name]
    p = STORE_DIR / f"{name}.bin"
    need = n_c * int(np.prod(shape)) * np.dtype(dtype).itemsize
    if mode != "r":
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        have = p.stat().st_size if p.exists() else 0
        if have < need:
            # grow with NaN so an unwritten run reads as missing
            with open(p, "ab") as f:
                chunk = np.full(int(np.prod(shape)), np.nan, dtype)
                for _ in range((need - have) // chunk.nbytes):
                    chunk.tofile(f)
    if not p.exists() or p.stat().st_size < need:
        return None
    return np.memmap(p, dtype=dtype, mode=mode, shape=(n_c,) + shape)


def sync(progress=None) -> dict:
    """Bring the flat files up to date with the run files on disk. Returns
    {source: runs added}."""
    meta = _read_meta()
    n_c = max(n_cycles_now(), meta.get("n_c", 0))
    have = {k: set(meta.get("have", {}).get(k, [])) for k in ("gfs", "gfs_msl", "ecmwf")}
    added = {k: 0 for k in have}
    todo = []
    for src in have:
        for init in F.runs_on_disk(src):
            ci = ci_of(init)
            if 0 <= ci < n_c and ci not in have[src]:
                todo.append((src, ci, init))
    if progress:
        progress.total = len(todo)
    arr = {k: _open(k, n_c, "r+") for k in _SPECS}
    for src, ci, init in sorted(todo, key=lambda x: x[1]):
        z = F.load(src, init)
        if z is not None:
            try:
                if src == "gfs":
                    arr["gfs_pt"][ci] = _to_steps(z["pt"], z["steps"], z["got"])
                    arr["gfs_desc"][ci] = _to_steps(_wind_desc(z["g1uv"]), z["steps"], z["got"])
                elif src == "gfs_msl":
                    arr["gmsl_desc"][ci] = _to_steps(_msl_desc(z["msl"]), z["steps"], z["got"])
                else:
                    arr["ec_pt"][ci] = _to_steps(z["pt"], z["steps"], z["got"])
                    d = np.concatenate([_wind_desc(z["g1uv"]), _msl_desc(z["msl"])], axis=1)
                    arr["ec_desc"][ci] = _to_steps(d, z["steps"], z["got"])
                have[src].add(ci)
                added[src] += 1
            except Exception as e:
                print(f"[csc2.store] {src} {F.run_id(init)}: {type(e).__name__}: {e}", flush=True)
        if progress:
            progress.tick(1)
    for a in arr.values():
        a.flush()
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _meta_path().with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": VERSION, "points": POINT_IDS, "n_c": n_c,
                               "have": {k: sorted(v) for k, v in have.items()}}))
    tmp.replace(_meta_path())
    return added


class Store:
    """Read-only view of the flat files."""

    def __init__(self):
        m = _read_meta()
        if not m:
            raise RuntimeError("csc2 store is empty — run csc2.store.sync() first")
        self.n_c = m["n_c"]
        self.have = {k: np.isin(np.arange(self.n_c), v) for k, v in m["have"].items()}
        for k in _SPECS:
            setattr(self, k, _open(k, self.n_c))
        self.pt = {p: i for i, p in enumerate(POINT_IDS)}
        self.gv = {v: i for i, v in enumerate(F.GFS_VARS)}


if __name__ == "__main__":
    import time
    t = time.time()
    print(sync(), f"{time.time() - t:.0f}s")
