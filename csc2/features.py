"""CSC2 — from the archives to the model's table.

A forecast hour is not one number per model. Each model carries several wave
systems there (EURO: two swells and a wind sea; GFS: three swells and a wind
sea), and the buoy will report one of them as its primary. So the unit of the
table is the *candidate system*: a wave system at one buoy, cycle and lead, as
seen by one model or by both when their partitions agree in period and
direction. `build()` returns one row per candidate with

  - what each model says about that system, and how the two differ,
  - how the system behaves along the run and across the runs before it,
  - the hour's context: lead, season, both models' wind at the buoy and along
    the coast, the storm descriptors of csc2.store, what the chain of buoys
    upstream recorded against each model, and each model's recent record at
    the target itself,
  - the labels: which candidate the buoy's primary (and secondary) turned out
    to be, and what the buoy read.

Everything a row uses was in hand when its cycle was issued: the cycle's own
runs, older runs, and buoy readings up to CUTOFF_STEP.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from csc2 import dataset as D
from csc2 import store as S
from csc2.nodes import TARGETS, WIND_POINTS, bearing_deg, buoy_node, distance_km

T0 = pd.Timestamp(S.T0)
N_STEPS = S.N_STEPS

# The chain of context buoys: every one reported in ≥ 93 % of the hours from
# 2025-04-28 to 2027-01-02 (csc2-methods.md § The chain).
NODES = ("44013", "44098", "44091", "44011", "44008", "44014", "41025",
         "41013", "41004", "41009", "41049", "41046", "41043", "41044", "42060")

MIN_LEAD_STEP = 4          # +12 h: the first lead a forecast is judged at
CUTOFF_STEP = 2            # readings to C+6 h are in hand when cycle C is issued
K_E, K_G, S_MAX = 3, 4, 6
MATCH_DT, MATCH_DD = 2.0, 50.0       # two models' partitions are one system within these
LABEL_DT, LABEL_DD = 2.0, 70.0       # a system is what the buoy read within these
T_TOL, H_TOL = 0.75, 1.5             # the accuracy test: ± seconds, ± feet
MIN_H_FT, MIN_T_S = 0.15, 5.0
FT = 3.28084
GROUP_SPEED_KMH = 0.78 * 3.6         # deep-water group speed per second of period
LOOKBACK = 14                        # cycles of history a block loads (7 days)

AREAS = ("li", "ri", "nj", "ma", "mid", "nc", "se")


def _circ(a, b):
    """|a − b| on the circle, degrees."""
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def _sort_energy(a: np.ndarray) -> np.ndarray:
    """[..., K, 4] (h ft, t s, d °, wind-sea flag) sorted by H²·T, absent last."""
    e = a[..., 0] ** 2 * a[..., 1]
    order = np.argsort(-np.where(np.isfinite(e), e, -1.0), axis=-1, kind="stable")
    return np.take_along_axis(a, order[..., None], axis=-2)


def _floor(a: np.ndarray) -> np.ndarray:
    bad = ~((a[..., 0] >= MIN_H_FT) & (a[..., 1] >= MIN_T_S))
    a[bad] = np.nan
    return a


# ── system arrays, [n cycles, 81 steps, K, 4] ────────────────────────────────

def shard_systems(model: str, buoy: str, ci0: int, ci1: int) -> np.ndarray:
    """The logged (dashboard) partitions as systems: the two ranked components
    and the third the ranking left out (the displaced swell, or the wind sea
    when it ranked below both)."""
    out = np.full((ci1 - ci0, N_STEPS, 3, 4), np.nan, np.float32)
    df = D.forecasts(model, buoy)
    if df.empty:
        return out
    ci = ((df.cycle - T0) / pd.Timedelta(hours=12)).round().astype(int).to_numpy()
    si = (df.lead // 3).to_numpy()
    m = (ci >= ci0) & (ci < ci1) & (si < N_STEPS)
    df, ci, si = df[m], ci[m] - ci0, si[m]
    ws1 = (df.p1_type == "windsea").to_numpy()
    ws2 = (df.p2_type == "windsea").to_numpy()
    for k, (pre, ws) in enumerate((("p1", ws1), ("p2", ws2))):
        out[ci, si, k, 0] = df[f"{pre}_h"].to_numpy()
        out[ci, si, k, 1] = df[f"{pre}_t"].to_numpy()
        out[ci, si, k, 2] = df[f"{pre}_d"].to_numpy()
        out[ci, si, k, 3] = np.where(np.isfinite(df[f"{pre}_h"].to_numpy()), ws.astype(np.float32), np.nan)
    has_dp = np.isfinite(df.dp_h.to_numpy())
    ww_out = ~(ws1 | ws2) & np.isfinite(df.ww_h.to_numpy()) & ~has_dp
    for j, col in enumerate(("h", "t", "d")):
        out[ci, si, 2, j] = np.where(has_dp, df[f"dp_{col}"].to_numpy(),
                                     np.where(ww_out, df[f"ww_{col}"].to_numpy(), np.nan))
    out[ci, si, 2, 3] = np.where(has_dp, 0.0, np.where(ww_out, 1.0, np.nan))
    return _sort_energy(_floor(out))


def gfs_systems(st: S.Store, point: str, ci0: int, ci1: int) -> np.ndarray:
    """GFS-Wave's three swell partitions and wind sea at a sample point, from
    the Atlantic 0.16° grid, under the dashboard's own rule (5 s floor, ranked
    by H²·T)."""
    lo, hi = max(ci0, 0), min(ci1, st.n_c)
    out = np.full((ci1 - ci0, N_STEPS, K_G, 4), np.nan, np.float32)
    if hi <= lo:
        return out
    a = np.asarray(st.gfs_pt[lo:hi, :, st.pt[point], :], np.float32)
    g = st.gv
    for k, pre in enumerate(("s1", "s2", "s3", "ww")):
        out[lo - ci0:hi - ci0, :, k, 0] = a[..., g[f"{pre}_h"]] * FT
        out[lo - ci0:hi - ci0, :, k, 1] = a[..., g[f"{pre}_t"]]
        out[lo - ci0:hi - ci0, :, k, 2] = a[..., g[f"{pre}_d"]]
        out[lo - ci0:hi - ci0, :, k, 3] = np.where(np.isfinite(a[..., g[f"{pre}_h"]]), float(pre == "ww"), np.nan)
    return _sort_energy(_floor(out))


_obs_cache: dict = {}


def obs_grid(buoy: str, n_c: int) -> np.ndarray:
    """A buoy's readings on the 3-hourly clock: [4·n_c + 81, 6] (h1 t1 d1 h2
    t2 d2), NaN where it has none."""
    key = (buoy, n_c)
    if key not in _obs_cache:
        times = pd.DatetimeIndex(T0 + pd.to_timedelta(np.arange(4 * n_c + N_STEPS) * 3, unit="h"))
        o = D.observed_at(buoy, pd.Series(times))
        _obs_cache[key] = o[["h1", "t1", "d1", "h2", "t2", "d2"]].to_numpy(np.float32)
    return _obs_cache[key]


# ── lookups on the (cycle, step) grid ─────────────────────────────────────────

def _at(arr: np.ndarray, base: int, ci: np.ndarray, si: np.ndarray, tries: int = 3) -> np.ndarray:
    """arr[ci − base, si] for each row; a negative step reads the hours
    before the run began from the runs before it (the newest that has them)."""
    n = arr.shape[0]
    ti = 4 * ci + si
    hist = si < 0
    out = np.full((len(ci),) + arr.shape[2:], np.nan, np.float32)
    c = np.where(hist, ti // 4, ci)
    s = np.where(hist, ti % 4, si)
    todo = np.ones(len(ci), bool)
    for k in range(tries if hist.any() else 1):
        ok = todo & (c - base >= 0) & (c - base < n) & (s >= 0) & (s < N_STEPS) & (hist | (k == 0))
        if ok.any():
            v = arr[(c - base)[ok], s[ok]]
            out[ok] = v
            filled = np.isfinite(v.reshape(len(v), -1)).any(axis=1)
            idx = np.nonzero(ok)[0]
            todo[idx[filled]] = False
        todo &= hist
        c, s = c - 1, s + 4
    return out


def _nearest_part(parts: np.ndarray, t_ref: np.ndarray, tol: float) -> np.ndarray:
    """From [n, K, 4] partitions, the one nearest `t_ref` in period within
    `tol`: [n, 4], NaN where none."""
    d = np.abs(parts[..., 1] - t_ref[:, None])
    d = np.where(np.isfinite(d), d, np.inf)
    k = d.argmin(axis=1)
    best = np.take_along_axis(parts, k[:, None, None], axis=1)[:, 0, :].copy()
    best[~(d[np.arange(len(k)), k] <= tol)] = np.nan
    return best


# ── matching the two models' partitions into systems ─────────────────────────

def match_systems(E: np.ndarray, G: np.ndarray) -> np.ndarray:
    """[n, K_E, 4] and [n, K_G, 4] → [n, S_MAX, 10]: per system the EURO
    partition (h t d ws), the GFS partition (h t d ws), and each one's rank in
    its own model (NaN where that model has no such system). Sorted by the
    larger of the two energies."""
    n = E.shape[0]
    dT = np.abs(E[:, :, None, 1] - G[:, None, :, 1])
    dD = _circ(E[:, :, None, 2], G[:, None, :, 2])
    cost = dT / MATCH_DT + np.where(np.isfinite(dD), dD, 0.0) / MATCH_DD
    ok = (dT <= MATCH_DT) & ~(dD > MATCH_DD)
    cost = np.where(ok, cost, np.inf).reshape(n, K_E * K_G)
    slots = np.full((n, K_E + K_E + K_G, 10), np.nan, np.float32)
    used_e = np.zeros((n, K_E), bool)
    used_g = np.zeros((n, K_G), bool)
    r = np.arange(n)
    for it in range(K_E):
        k = cost.argmin(axis=1)
        good = np.isfinite(cost[r, k])
        ei, gi = np.divmod(k, K_G)
        slots[good, it, 0:4] = E[r, ei][good]
        slots[good, it, 4:8] = G[r, gi][good]
        slots[good, it, 8] = ei[good]
        slots[good, it, 9] = gi[good]
        used_e[r[good], ei[good]] = True
        used_g[r[good], gi[good]] = True
        c3 = cost.reshape(n, K_E, K_G)
        c3[r[good], ei[good], :] = np.inf
        c3[r[good], :, gi[good]] = np.inf
    for k in range(K_E):
        free = ~used_e[:, k] & np.isfinite(E[:, k, 0])
        slots[free, K_E + k, 0:4] = E[free, k]
        slots[free, K_E + k, 8] = k
    for k in range(K_G):
        free = ~used_g[:, k] & np.isfinite(G[:, k, 0])
        slots[free, 2 * K_E + k, 4:8] = G[free, k]
        slots[free, 2 * K_E + k, 9] = k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        en = np.fmax(slots[..., 0] ** 2 * slots[..., 1], slots[..., 4] ** 2 * slots[..., 5])
    order = np.argsort(-np.where(np.isfinite(en), en, -1.0), axis=1, kind="stable")[:, :S_MAX]
    return np.take_along_axis(slots, order[:, :, None], axis=1)


def _label(sys: np.ndarray, t_obs: np.ndarray, d_obs: np.ndarray, taken: np.ndarray | None = None) -> np.ndarray:
    """The system the buoy's reading belongs to (slot index), −1 for none."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dT = np.fmin(np.abs(sys[..., 1] - t_obs[:, None]), np.abs(sys[..., 5] - t_obs[:, None]))
        dD = np.fmin(_circ(sys[..., 2], d_obs[:, None]), _circ(sys[..., 6], d_obs[:, None]))
    ok = (dT <= LABEL_DT) & ~(dD > LABEL_DD)
    cost = np.where(ok, dT + np.where(np.isfinite(dD), dD, 0.0) / 90.0, np.inf)
    if taken is not None:
        cost[np.arange(len(taken))[taken >= 0], taken[taken >= 0]] = np.inf
    k = cost.argmin(axis=1)
    return np.where(np.isfinite(cost[np.arange(len(k)), k]), k, -1).astype(np.int8)


# ── the block builder ─────────────────────────────────────────────────────────

class Block:
    """Everything loaded for cycles [ci0, ci1) of one target, with LOOKBACK
    cycles of history before it."""

    def __init__(self, st: S.Store, buoy: str, ci0: int, ci1: int, gfs_source: str = "atl"):
        self.st, self.buoy, self.ci0, self.ci1 = st, buoy, ci0, ci1
        self.base = ci0 - LOOKBACK
        self.node = buoy_node(buoy)
        b0, b1 = self.base, ci1
        self.E = shard_systems("EURO", buoy, b0, b1)
        self.G = (gfs_systems(st, buoy, b0, b1) if gfs_source == "atl"
                  else np.pad(shard_systems("GFS", buoy, b0, b1), ((0, 0), (0, 0), (0, 1), (0, 0)),
                              constant_values=np.nan))
        self.Gd = shard_systems("GFS", buoy, b0, b1)       # raw GFS as the dashboard shows it
        self.obs = obs_grid(buoy, st.n_c)
        self._nodes: dict = {}

    def node_systems(self, node: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if node not in self._nodes:
            self._nodes[node] = (shard_systems("EURO", node, self.base, self.ci1),
                                 gfs_systems(self.st, node, self.base, self.ci1),
                                 obs_grid(node, self.st.n_c))
        return self._nodes[node]


def _wind_dir_from(u, v):
    return (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0


def build(st: S.Store, buoy: str, ci0: int, ci1: int, gfs_source: str = "atl",
          families: tuple[str, ...] | None = None, lead_steps: np.ndarray | None = None) -> dict:
    """Candidate table for cycles [ci0, ci1) of `buoy`.

    Returns {"X": float32 [n, f], "names": [...], "meta": DataFrame}. `meta`
    holds row (an id shared by a forecast hour's candidates), buoy, ci, si,
    slot, the fused references t_ref / h_ref / d_ref, the labels is1 / is2
    (this candidate is the buoy's primary / secondary) and the readings.
    `families` limits the optional feature families (default: all)."""
    fam = set(families if families is not None else FAMILIES)
    B = Block(st, buoy, ci0, ci1, gfs_source)
    n_c = ci1 - ci0
    steps = np.arange(MIN_LEAD_STEP, N_STEPS) if lead_steps is None else np.asarray(lead_steps)
    ci = np.repeat(np.arange(ci0, ci1), len(steps))
    si = np.tile(steps, n_c)
    lb = ci - B.base
    E, G = B.E[lb, si], B.G[lb, si]
    has = np.isfinite(E[:, 0, 0]) | np.isfinite(G[:, 0, 0])
    ci, si, lb, E, G = ci[has], si[has], lb[has], E[has], G[has]
    n = len(ci)
    if n == 0:
        return {"X": np.zeros((0, 0), np.float32), "names": [], "meta": pd.DataFrame()}
    sys = match_systems(E, G)
    ti = 4 * ci + si
    ob = B.obs[ti]
    lab1 = _label(sys, ob[:, 1], ob[:, 2])
    lab1[~np.isfinite(ob[:, 1])] = -1
    lab2 = _label(sys, ob[:, 4], ob[:, 5], taken=lab1)
    lab2[~np.isfinite(ob[:, 4])] = -1

    exist = np.isfinite(sys[..., 0]) | np.isfinite(sys[..., 4])
    row, slot = np.nonzero(exist)
    c = sys[row, slot]                                   # [n_cand, 10]
    nc = len(row)
    f: dict[str, np.ndarray] = {}

    eh, et, ed, ews, gh, gt, gd, gws, erank, grank = (c[:, k] for k in range(10))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t_ref = np.nanmean(np.stack([et, gt]), axis=0)
        h_ref = np.nanmean(np.stack([eh, gh]), axis=0)
        rad = np.radians(np.stack([ed, gd]))
        d_ref = (np.degrees(np.arctan2(np.nanmean(np.sin(rad), axis=0), np.nanmean(np.cos(rad), axis=0))) + 360) % 360
        e_en, g_en = eh ** 2 * et, gh ** 2 * gt
        e_tot = np.nansum(sys[..., 0] ** 2 * sys[..., 1], axis=1)[row]
        g_tot = np.nansum(sys[..., 4] ** 2 * sys[..., 5], axis=1)[row]

    # ── the system itself ────────────────────────────────────────────────────
    f["lead"] = (si[row] * 3).astype(np.float32)
    f["buoy_bis"] = np.full(nc, float(buoy == "44097"), np.float32)
    f["slot"] = slot.astype(np.float32)
    f["n_sys"] = exist.sum(axis=1)[row].astype(np.float32)
    f["e_h"], f["e_t"], f["e_d"], f["e_ws"], f["e_rank"] = eh, et, ed, ews, erank
    f["g_h"], f["g_t"], f["g_d"], f["g_ws"], f["g_rank"] = gh, gt, gd, gws, grank
    f["both"] = (np.isfinite(eh) & np.isfinite(gh)).astype(np.float32)
    f["d_h"], f["d_t"] = eh - gh, et - gt
    f["d_d"] = ((ed - gd + 180.0) % 360.0 - 180.0).astype(np.float32)
    f["t_ref"], f["h_ref"], f["d_ref"] = t_ref, h_ref, d_ref
    f["d_sin"], f["d_cos"] = np.sin(np.radians(d_ref)), np.cos(np.radians(d_ref))
    with np.errstate(invalid="ignore", divide="ignore"):
        f["e_share"] = e_en / e_tot
        f["g_share"] = g_en / g_tot
        f["steep"] = h_ref / t_ref ** 2
    # the strongest other system in the hour, relative to this one
    en = np.where(exist, np.fmax(np.nan_to_num(sys[..., 0] ** 2 * sys[..., 1], nan=-1.0),
                                 np.nan_to_num(sys[..., 4] ** 2 * sys[..., 5], nan=-1.0)), -1.0)
    me = en[row, slot]
    en_o = en[row]
    en_o[np.arange(nc), slot] = -1.0
    ko = en_o.argmax(axis=1)
    other = sys[row, ko]
    o_best = en_o[np.arange(nc), ko]
    o_ok = o_best > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        o_t = np.where(o_ok, np.nanmean(np.stack([other[:, 1], other[:, 5]]), axis=0), np.nan)
        o_h = np.where(o_ok, np.nanmean(np.stack([other[:, 0], other[:, 4]]), axis=0), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["en_ratio_other"] = np.where(o_ok, me / o_best, np.nan)
    f["other_dt"], f["other_dh"] = o_t - t_ref, o_h - h_ref

    # ── season and clock ─────────────────────────────────────────────────────
    valid = T0 + pd.to_timedelta(ti[row] * 3, unit="h")
    doy = valid.dayofyear.to_numpy() / 365.25 * 2 * np.pi
    f["doy_sin"], f["doy_cos"] = np.sin(doy).astype(np.float32), np.cos(doy).astype(np.float32)
    hr = ((valid.hour.to_numpy() - 5) % 24) / 24 * 2 * np.pi      # Eastern standard clock
    f["hod_sin"], f["hod_cos"] = np.sin(hr).astype(np.float32), np.cos(hr).astype(np.float32)

    R = {"ci": ci[row], "si": si[row], "lb": lb[row], "ti": ti[row]}
    ctx = dict(B=B, R=R, sys=c, t_ref=t_ref, h_ref=h_ref, d_ref=d_ref, nc=nc)
    for name in FAMILIES:
        if name in fam:
            f.update(_FAMILY_FN[name](**ctx))

    names = list(f)
    X = np.column_stack([np.asarray(f[k], np.float32) for k in names])
    obr = ob[row]
    meta = pd.DataFrame({
        "row": (ci[row].astype(np.int64) * 100 + si[row]) * 2 + int(buoy == "44097"),
        "buoy": buoy, "ci": ci[row], "si": si[row], "slot": slot.astype(np.int8),
        "t_ref": t_ref, "h_ref": h_ref, "d_ref": d_ref,
        "e_t": et, "e_h": eh, "e_d": ed, "g_t": gt, "g_h": gh, "g_d": gd,
        "is1": (lab1[row] == slot), "is2": (lab2[row] == slot),
        "o_h1": obr[:, 0], "o_t1": obr[:, 1], "o_d1": obr[:, 2],
        "o_h2": obr[:, 3], "o_t2": obr[:, 4], "o_d2": obr[:, 5],
    })
    # raw references on the same rows, for scoring: each model's primary as displayed
    lbr, sir = lb[row], si[row]
    for tag, arr in (("re", B.E), ("rg", B.Gd)):
        meta[f"{tag}_h"], meta[f"{tag}_t"], meta[f"{tag}_d"] = (arr[lbr, sir, 0, k] for k in range(3))
        meta[f"{tag}_h2"], meta[f"{tag}_t2"] = arr[lbr, sir, 1, 0], arr[lbr, sir, 1, 1]
    return {"X": X, "names": names, "meta": meta}


# ── feature families ──────────────────────────────────────────────────────────

def _fam_run(B, R, sys, t_ref, h_ref, d_ref, nc) -> dict:
    """How the system moves along its run (±3 h, ±6 h) and how the hour's
    primary sits in its swell event, per model."""
    f = {}
    lb, si = R["lb"], R["si"]
    for tag, arr, ko in (("e", B.E, 0), ("g", B.G, 4)):
        t_own = sys[:, ko + 1]
        nb = {}
        for d in (-2, -1, 1, 2):
            s2 = si + d
            ok = (s2 >= 0) & (s2 < N_STEPS)
            parts = np.full((nc, arr.shape[2], 4), np.nan, np.float32)
            parts[ok] = arr[lb[ok], s2[ok]]
            nb[d] = _nearest_part(parts, t_own, 1.5)
        f[f"{tag}_dh3"] = (nb[1][:, 0] - nb[-1][:, 0]) / 2.0
        f[f"{tag}_dh6"] = (nb[2][:, 0] - nb[-2][:, 0]) / 4.0
        f[f"{tag}_dt6"] = (nb[2][:, 1] - nb[-2][:, 1]) / 4.0
        f[f"{tag}_persist"] = sum(np.isfinite(nb[d][:, 0]).astype(np.float32) for d in nb)
        # the run's primary energy around this hour: where in the event are we
        p = arr[:, :, 0, 0]                                     # [cycles, steps] primary height
        win = 8                                                 # ±24 h
        idx = np.clip(si[:, None] + np.arange(-win, win + 1)[None, :], 0, N_STEPS - 1)
        w = p[lb[:, None], idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mx = np.nanmax(w, axis=1)
            am = np.nanargmax(np.where(np.isfinite(w), w, -1.0), axis=1)
            now = p[lb, si]
            f[f"{tag}_ev_peak"] = mx
            f[f"{tag}_ev_to_peak"] = ((am - win) * 3.0).astype(np.float32)
            f[f"{tag}_ev_frac"] = now / mx
            f[f"{tag}_ev_dur"] = (w >= 0.6 * mx[:, None]).sum(axis=1).astype(np.float32) * 3.0
            f[f"{tag}_ev_rise"] = (w[:, win] - w[:, win - 4])       # change over the 12 h before
    return f


def _fam_prev(B, R, sys, t_ref, h_ref, d_ref, nc) -> dict:
    """The same system in the runs issued 12 and 24 h earlier: how far each
    model has moved on it, and whether it was there at all."""
    f = {}
    lb, si = R["lb"], R["si"]
    for tag, arr, ko in (("e", B.E, 0), ("g", B.G, 4)):
        t_own, h_own = sys[:, ko + 1], sys[:, ko]
        for back, lab in ((1, "12"), (2, "24")):
            l2, s2 = lb - back, si + 4 * back
            ok = (l2 >= 0) & (s2 < N_STEPS)
            parts = np.full((nc, arr.shape[2], 4), np.nan, np.float32)
            parts[ok] = arr[l2[ok], s2[ok]]
            prev = _nearest_part(parts, t_own, 2.0)
            f[f"{tag}_p{lab}_dh"] = h_own - prev[:, 0]
            f[f"{tag}_p{lab}_dt"] = t_own - prev[:, 1]
            ran = np.isfinite(parts[:, 0, 0])
            f[f"{tag}_p{lab}_gone"] = np.where(ran & np.isfinite(t_own), (~np.isfinite(prev[:, 0])).astype(np.float32), np.nan)
    return f


def _fam_wind(B, R, sys, t_ref, h_ref, d_ref, nc) -> dict:
    """Both models' 10 m wind at the buoy (now, and over the 6 and 24 h
    before), how it sits against the system's direction, and the wind along
    each stretch of coast."""
    f = {}
    st, ci, si = B.st, R["ci"], R["si"]
    pi = st.pt[B.buoy]
    uvs = {}
    for tag, arr, iu, iv in (("g", st.gfs_pt, st.gv["u"], st.gv["v"]), ("e", st.ec_pt, 0, 1)):
        def uv(lag, _arr=arr, _iu=iu, _iv=iv, _p=pi):
            a = _at_store(_arr, ci, si - lag, _p)
            return a[:, _iu], a[:, _iv]
        u0, v0 = uv(0)
        u6 = np.nanmean(np.stack([uv(k)[0] for k in (0, 1, 2)]), axis=0)
        v6 = np.nanmean(np.stack([uv(k)[1] for k in (0, 1, 2)]), axis=0)
        u24 = np.nanmean(np.stack([uv(k)[0] for k in (2, 4, 6, 8)]), axis=0)
        v24 = np.nanmean(np.stack([uv(k)[1] for k in (2, 4, 6, 8)]), axis=0)
        sp = np.hypot(u0, v0)
        wd = _wind_dir_from(u0, v0)
        f[f"w{tag}_spd"], f[f"w{tag}_sin"], f[f"w{tag}_cos"] = sp, np.sin(np.radians(wd)), np.cos(np.radians(wd))
        f[f"w{tag}_spd6"] = np.hypot(u6, v6)
        f[f"w{tag}_spd24"] = np.hypot(u24, v24)
        wd24 = _wind_dir_from(u24, v24)
        f[f"w{tag}_sin24"], f[f"w{tag}_cos24"] = np.sin(np.radians(wd24)), np.cos(np.radians(wd24))
        # the wind blowing the same way the system travels: its local generation
        f[f"w{tag}_along"] = sp * np.cos(np.radians(wd - d_ref))
        f[f"w{tag}_along6"] = np.hypot(u6, v6) * np.cos(np.radians(_wind_dir_from(u6, v6) - d_ref))
        u_1, v_1 = uv(2)
        f[f"w{tag}_dspd6"] = sp - np.hypot(u_1, v_1)
        f[f"w{tag}_turn6"] = ((wd - _wind_dir_from(u_1, v_1) + 180.0) % 360.0 - 180.0)
        uvs[tag] = (u0, v0, sp, wd)
    f["w_dspd"] = uvs["e"][2] - uvs["g"][2]
    f["w_ddir"] = ((uvs["e"][3] - uvs["g"][3] + 180.0) % 360.0 - 180.0)
    # along the coast: the mean offshore-point wind of each area, and how much
    # of it blows onshore there
    for area in AREAS:
        pts = [(st.pt[f"o:{w[0]}"], w[4]) for w in WIND_POINTS if w[5] == area]
        idx = np.array([p[0] for p in pts])
        normal = np.radians(np.array([p[1] for p in pts], np.float32))
        for tag, arr, iu, iv in (("g", st.gfs_pt, st.gv["u"], st.gv["v"]), ("e", st.ec_pt, 0, 1)):
            a = _at_store(arr, ci, si, idx)                       # [n, pts, vars]
            u, v = a[..., iu], a[..., iv]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                um, vm = np.nanmean(u, axis=1), np.nanmean(v, axis=1)
                # onshore = wind blowing from the sea toward the land = against the seaward bearing
                on = np.nanmean(-(u * np.sin(normal)[None, :] + v * np.cos(normal)[None, :]), axis=1)
            f[f"a_{area}_{tag}_spd"] = np.hypot(um, vm)
            wd = _wind_dir_from(um, vm)
            f[f"a_{area}_{tag}_sin"], f[f"a_{area}_{tag}_cos"] = np.sin(np.radians(wd)), np.cos(np.radians(wd))
            f[f"a_{area}_{tag}_on"] = on
    return f


def _at_store(arr, ci: np.ndarray, si: np.ndarray, pts) -> np.ndarray:
    """Store array [n_c, 81, points, vars] read at (ci, si, pts) with the
    history rule of `_at`. Reads one cycle slab at a time: the array is a
    memory map and rows arrive sorted by cycle."""
    n_c = arr.shape[0]
    ti = 4 * ci + si
    hist = si < 0
    c = np.where(hist, ti // 4, ci)
    s = np.where(hist, ti % 4, si)
    shape = (len(ci),) + ((len(pts),) if np.ndim(pts) else ()) + (arr.shape[3],)
    out = np.full(shape, np.nan, np.float32)
    todo = np.ones(len(ci), bool)
    for k in range(3 if hist.any() else 1):
        ok = todo & (c >= 0) & (c < n_c) & (s >= 0) & (s < N_STEPS) & (hist | (k == 0))
        if ok.any():
            idx = np.nonzero(ok)[0]
            cu, inv = np.unique(c[idx], return_inverse=True)
            slab = np.asarray(arr[cu.min():cu.max() + 1][:, :, pts], np.float32) if len(cu) else None
            v = slab[c[idx] - cu.min(), s[idx]]
            out[idx] = v
            filled = np.isfinite(v.reshape(len(v), -1)).any(axis=1)
            todo[idx[filled]] = False
        todo &= hist
        c, s = c - 1, s + 4
    return out


def _desc_at(arr, ci, si) -> np.ndarray:
    """Descriptor array [n_c, 81, nd] at (ci, si), history rule included."""
    n_c = arr.shape[0]
    ti = 4 * ci + si
    hist = si < 0
    c = np.where(hist, ti // 4, ci)
    s = np.where(hist, ti % 4, si)
    out = np.full((len(ci), arr.shape[2]), np.nan, np.float32)
    todo = np.ones(len(ci), bool)
    lo, hi = max(int(ci.min()) - 40, 0), min(int(ci.max()) + 1, n_c)
    slab = np.asarray(arr[lo:hi], np.float32)
    for k in range(3 if hist.any() else 1):
        ok = todo & (c >= lo) & (c < hi) & (s >= 0) & (s < N_STEPS) & (hist | (k == 0))
        if ok.any():
            idx = np.nonzero(ok)[0]
            v = slab[c[idx] - lo, s[idx]]
            out[idx] = v
            todo[idx[np.isfinite(v).any(axis=1)]] = False
        todo &= hist
        c, s = c - 1, s + 4
    return out


def _fam_storm(B, R, sys, t_ref, h_ref, d_ref, nc) -> dict:
    """The storm behind the hour, per model: the fetch aimed at this buoy
    (near, mid-range and far) over the hours its waves would have needed to
    arrive, how fast it grew, how big and how far it was; the basin's
    strongest wind and deepest low a day earlier, where they were, and how
    fast the low deepened and moved."""
    f = {}
    st, ci, si = B.st, R["ci"], R["si"]
    k0 = TARGETS.index(B.buoy) * len(S.FETCH_NAMES)
    nw = len(S.WIND_DESC)
    per = {}
    for tag, arr, msl, m0 in (("g", st.gfs_desc, st.gmsl_desc, 0), ("e", st.ec_desc, st.ec_desc, nw)):
        lags = {k: _desc_at(arr, ci, si - k) for k in (0, 4, 8, 12, 16, 24, 32, 40, 48)}
        def col(j, ks):
            return np.stack([lags[k][:, j] for k in ks])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            near = col(k0, (0, 4, 8))                         # the last 24 h
            mid = col(k0 + 1, (4, 8, 12, 16, 24))             # 12–72 h before
            far = col(k0 + 2, (12, 16, 24, 32, 40, 48))       # 36–144 h before
            f[f"s{tag}_near"] = np.log1p(np.nanmax(near, axis=0))
            f[f"s{tag}_mid"] = np.log1p(np.nanmax(mid, axis=0))
            f[f"s{tag}_far"] = np.log1p(np.nanmax(far, axis=0))
            tot = np.stack([lags[k][:, k0] + lags[k][:, k0 + 1] + lags[k][:, k0 + 2] for k in (0, 4, 8, 12, 16, 24, 32, 40, 48)])
            am = np.nanargmax(np.where(np.isfinite(tot), tot, -1.0), axis=0)
            lagh = np.array([0, 12, 24, 36, 48, 72, 96, 120, 144], np.float32)
            f[f"s{tag}_peak_lag"] = lagh[am]
            r = np.arange(nc)
            peak = tot[am, r]
            before = tot[np.minimum(am + 2, 8), r]              # one to two days before the peak
            f[f"s{tag}_growth"] = np.log1p(peak) - np.log1p(before)
            f[f"s{tag}_dur"] = (tot >= 0.5 * peak[None, :]).sum(axis=0).astype(np.float32)
            stackk = (0, 4, 8, 12, 16, 24, 32, 40, 48)
            def at_peak(j):
                a = np.stack([lags[k][:, j] for k in stackk])
                return a[am, r]
            f[f"s{tag}_area"] = np.log1p(at_peak(k0 + 3))
            f[f"s{tag}_umax"] = at_peak(k0 + 4)
            f[f"s{tag}_dist"] = at_peak(k0 + 5)
            f[f"s{tag}_bsin"], f[f"s{tag}_bcos"] = at_peak(k0 + 6), at_peak(k0 + 7)
            # the fetch's bearing against the system's own direction
            fb = (np.degrees(np.arctan2(at_peak(k0 + 6), at_peak(k0 + 7))) + 360.0) % 360.0
            f[f"s{tag}_brg_vs_sys"] = _circ(fb, d_ref)
        b = len(TARGETS) * len(S.FETCH_NAMES)
        f[f"s{tag}_ws"] = lags[8][:, b]
        f[f"s{tag}_ws_lat"], f[f"s{tag}_ws_lon"] = lags[8][:, b + 1], lags[8][:, b + 2]
        f[f"s{tag}_gale"] = np.log1p(lags[8][:, b + 3])
        m = {k: _desc_at(msl, ci, si - k)[:, m0:m0 + 3] for k in (0, 8, 16)}
        f[f"s{tag}_pmin"] = m[8][:, 0]
        f[f"s{tag}_plat"], f[f"s{tag}_plon"] = m[8][:, 1], m[8][:, 2]
        f[f"s{tag}_deepen"] = m[8][:, 0] - m[16][:, 0]          # hPa per 24 h, negative = deepening
        with np.errstate(invalid="ignore"):
            f[f"s{tag}_move"] = np.hypot((m[8][:, 1] - m[16][:, 1]) * 111.2,
                                         (m[8][:, 2] - m[16][:, 2]) * 111.2 * np.cos(np.radians(m[8][:, 1])))
        per[tag] = (f[f"s{tag}_near"], f[f"s{tag}_mid"], f[f"s{tag}_far"], m[8])
    f["s_d_near"], f["s_d_mid"], f["s_d_far"] = (per["e"][k] - per["g"][k] for k in range(3))
    f["s_d_pmin"] = per["e"][3][:, 0] - per["g"][3][:, 0]
    with np.errstate(invalid="ignore"):
        f["s_d_ppos"] = np.hypot((per["e"][3][:, 1] - per["g"][3][:, 1]) * 111.2,
                                 (per["e"][3][:, 2] - per["g"][3][:, 2]) * 111.2 * np.cos(np.radians(per["e"][3][:, 1])))
    return f


def _fam_chain(B, R, sys, t_ref, h_ref, d_ref, nc) -> dict:
    """The chain of buoys upstream. For each node lying in the direction the
    system comes from, the hour its energy would have passed there is
    distance ÷ group speed before this one. Per model: the system's height and
    period there then; and, where that hour is already in the past, what the
    buoy read against what the model had."""
    f = {}
    ci, si = R["ci"], R["si"]
    tgt = B.node
    acc = {k: np.zeros(nc, np.float64) for k in
           ("w_e", "h_e", "dt_e", "w_g", "h_g", "dt_g", "wo", "oh", "ot",
            "wo_e", "eh_e", "et_e", "wo_g", "eh_g", "et_g")}
    speed = GROUP_SPEED_KMH * np.clip(t_ref, 5.0, 22.0)
    for node in NODES:
        nd = buoy_node(node)
        dist = distance_km(tgt["lat"], tgt["lon"], nd["lat"], nd["lon"])
        brg = bearing_deg(tgt["lat"], tgt["lon"], nd["lat"], nd["lon"])
        w = np.maximum(np.cos(np.radians(brg - d_ref)), 0.0) ** 2
        w = np.where(np.isfinite(w) & (w > 0.05), w, 0.0)
        if not w.any():
            continue
        lag = np.clip(np.rint(dist / speed / 3.0), 0, 56).astype(int)
        En, Gn, On = B.node_systems(node)
        s_src = si - lag
        use = w > 0
        idx = np.nonzero(use)[0]
        tr = t_ref[idx]
        pe = _nearest_part(_at(En, B.base, ci[idx], s_src[idx]), tr, 2.5)
        pg = _nearest_part(_at(Gn, B.base, ci[idx], s_src[idx]), tr, 2.5)
        ti_src = 4 * ci[idx] + s_src[idx]
        past = ti_src <= 4 * ci[idx] + CUTOFF_STEP
        o = np.full((len(idx), 6), np.nan, np.float32)
        okt = past & (ti_src >= 0) & (ti_src < len(On))
        o[okt] = On[ti_src[okt]]
        # the buoy's partition nearest the system in period
        d1, d2 = np.abs(o[:, 1] - tr), np.abs(o[:, 4] - tr)
        first = ~(d2 < d1)
        oh = np.where(first, o[:, 0], o[:, 3])
        ot = np.where(first, o[:, 1], o[:, 4])
        bad = ~(np.where(first, d1, d2) <= 2.5)
        oh[bad], ot[bad] = np.nan, np.nan
        wi = w[idx]
        for tag, p in (("e", pe), ("g", pg)):
            ok = np.isfinite(p[:, 0])
            acc[f"w_{tag}"][idx[ok]] += wi[ok]
            acc[f"h_{tag}"][idx[ok]] += wi[ok] * p[ok, 0]
            acc[f"dt_{tag}"][idx[ok]] += wi[ok] * (p[ok, 1] - tr[ok])
            ok2 = ok & np.isfinite(oh)
            acc[f"wo_{tag}"][idx[ok2]] += wi[ok2]
            acc[f"eh_{tag}"][idx[ok2]] += wi[ok2] * np.log((oh[ok2] + 0.3) / (p[ok2, 0] + 0.3))
            acc[f"et_{tag}"][idx[ok2]] += wi[ok2] * (ot[ok2] - p[ok2, 1])
        ok = np.isfinite(oh)
        acc["wo"][idx[ok]] += wi[ok]
        acc["oh"][idx[ok]] += wi[ok] * oh[ok]
        acc["ot"][idx[ok]] += wi[ok] * (ot[ok] - tr[ok])
    with np.errstate(invalid="ignore", divide="ignore"):
        for tag in ("e", "g"):
            f[f"c{tag}_w"] = acc[f"w_{tag}"]
            f[f"c{tag}_h"] = acc[f"h_{tag}"] / acc[f"w_{tag}"]
            f[f"c{tag}_dt"] = acc[f"dt_{tag}"] / acc[f"w_{tag}"]
            f[f"c{tag}_decay"] = np.log((sys[:, 0 if tag == "e" else 4] + 0.3) / (f[f"c{tag}_h"] + 0.3))
            f[f"c{tag}_ow"] = acc[f"wo_{tag}"]
            f[f"c{tag}_err_h"] = acc[f"eh_{tag}"] / acc[f"wo_{tag}"]
            f[f"c{tag}_err_t"] = acc[f"et_{tag}"] / acc[f"wo_{tag}"]
        f["co_w"] = acc["wo"]
        f["co_h"] = acc["oh"] / acc["wo"]
        f["co_dt"] = acc["ot"] / acc["wo"]
    return {k: np.asarray(v, np.float32) for k, v in f.items()}


def _fam_recent(B, R, sys, t_ref, h_ref, d_ref, nc) -> dict:
    """The target's own last day: what it is reading now, how that has moved,
    whether this system is the one in the water, and how each model's newest
    runs have scored against it since the previous cycle."""
    f = {}
    ci = R["ci"]
    obs = B.obs
    t_cut = 4 * ci + CUTOFF_STEP
    now = obs[t_cut]
    day = obs[t_cut - 8]
    f["r_h"], f["r_t"], f["r_d"] = now[:, 0], now[:, 1], now[:, 2]
    f["r_h2"], f["r_t2"] = now[:, 3], now[:, 4]
    f["r_dh24"], f["r_dt24"] = now[:, 0] - day[:, 0], now[:, 1] - day[:, 1]
    d1, d2 = np.abs(now[:, 1] - t_ref), np.abs(now[:, 4] - t_ref)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f["r_sys_dt"] = np.fmin(d1, d2)
    first = ~(d2 < d1)
    f["r_sys_h"] = np.where(first, now[:, 0], now[:, 3]) - h_ref
    f["r_sys_first"] = np.where(np.isfinite(f["r_sys_dt"]), first.astype(np.float32), np.nan)
    # each model's primary against the buoy over the seven 3-hourly readings to
    # the cutoff: the cycle's own first hours, and before that the previous run
    for tag, arr in (("e", B.E), ("g", B.G)):
        dts, dhs, hits = [], [], []
        for back in range(0, 7):
            s_src = np.full(nc, CUTOFF_STEP - back)
            p = _at(arr[:, :, 0, :], B.base, ci, s_src)
            o = obs[t_cut - back]
            dts.append(o[:, 1] - p[:, 1])
            dhs.append(np.log((o[:, 0] + 0.3) / (p[:, 0] + 0.3)))
            hits.append(np.where(np.isfinite(o[:, 1]) & np.isfinite(p[:, 1]),
                                 ((np.abs(o[:, 1] - p[:, 1]) <= T_TOL) & (np.abs(o[:, 0] - p[:, 0]) <= H_TOL)).astype(np.float32),
                                 np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f[f"r{tag}_dt"] = np.nanmedian(np.stack(dts), axis=0)
            f[f"r{tag}_dh"] = np.nanmedian(np.stack(dhs), axis=0)
            f[f"r{tag}_hit"] = np.nanmean(np.stack(hits), axis=0)
            f[f"r{tag}_dt_now"] = dts[0]
            f[f"r{tag}_dh_now"] = dhs[0]
    return {k: np.asarray(v, np.float32) for k, v in f.items()}


_FAMILY_FN = {"run": _fam_run, "prev": _fam_prev, "wind": _fam_wind,
              "storm": _fam_storm, "chain": _fam_chain, "recent": _fam_recent}
FAMILIES = tuple(_FAMILY_FN)


FAMILY_OF = {"run": ("e_dh", "g_dh", "e_dt6", "g_dt6", "e_persist", "g_persist", "e_ev_", "g_ev_"),
             "prev": ("e_p12", "e_p24", "g_p12", "g_p24"),
             "wind": ("wg_", "we_", "w_d", "a_"),
             "storm": ("sg_", "se_", "s_d_"),
             "chain": ("cg_", "ce_", "co_"),
             "recent": ("r_", "rg_", "re_")}


def family_of(name: str) -> str:
    for fam, pre in FAMILY_OF.items():
        if name.startswith(pre):
            return fam
    if name in ("lead", "doy_sin", "doy_cos", "hod_sin", "hod_cos", "buoy_bis"):
        return "clock"
    return "euro" if name.startswith("e_") else "gfs" if name.startswith("g_") else "system"
