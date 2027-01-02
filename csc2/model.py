"""CSC2 — the model.

Three stages over the candidate table of csc2.features:

  Stage 1, fusion.  Given that a candidate system IS what the buoy will
      report, how big will the buoy read it, and from where? Gradient-boosted
      quantile regressions of the reading's height (and a median regression of
      its direction) on the two models' views of the system and the hour's
      context, trained on the candidates the buoy's primary or secondary
      swell was matched to.

  Stage 2, placement.  Where will the buoy's primary period land relative to
      this candidate? A multiclass model over half-second bins of (buoy
      period − candidate period), with one more class for "the height misses
      by more than the tolerance". It is trained on every candidate, matched
      or not, so the bins beyond ±2.25 s hold the hours the buoy reported a
      different system. Three neighbouring bins span the ±0.75 s tolerance,
      so the best three-bin window of a candidate is at once where to put its
      period and the chance that lands inside the tolerance on both counts.
      The forecast is the candidate with the best window; that chance, passed
      through an isotonic calibration fitted out of fold, is the confidence.

  Stage 3, bands.  Quantile regressions of the out-of-fold forecasts' own
      errors on the forecast's lead, confidence and size: the 80 % range the
      reading falls in, widened by one factor per lead bucket until it holds
      80 % out of fold.

The buoys report period on a coarse lattice (0.6–1.0 s steps at swell
periods), which is why stage 2 predicts bins instead of a value: a forecast
placed between two lattice steps verifies against either.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from csc2.features import H_TOL, T_TOL

QUANTILES = (0.1, 0.5, 0.9)
LEAD_BUCKETS = ((12, 24, "12–24 h"), (27, 48, "27–48 h"), (51, 72, "51–72 h"),
                (75, 120, "3–5 d"), (123, 168, "5–7 d"), (171, 240, "7–10 d"))
H_EPS = 0.3          # feet added before the log ratio of heights
EMBARGO_STEPS = 24   # 3 days of valid time kept out of training on each side of a test block

# Stage 2's classes: the buoy's primary period minus the candidate's, in
# half-second bins. 0 and N_BINS − 1 are the open tails; HMISS is "the fused
# height is off by more than the tolerance", whatever the period did.
BIN_W = 0.5
N_INNER = 9
BIN_EDGES = (np.arange(N_INNER + 1) - N_INNER / 2) * BIN_W          # −2.25 … +2.25
N_BINS = N_INNER + 2
HMISS = N_BINS
N_CLASS = N_BINS + 1
WIN = int(round(2 * T_TOL / BIN_W))                                 # 3 bins = the ±0.75 s window
WIN_STARTS = np.arange(1, N_INNER - WIN + 2)                        # windows of inner bins only
WIN_CENTRE = BIN_EDGES[WIN_STARTS - 1] + T_TOL                      # offset of each window's middle

S1_PARAMS = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=150, feature_fraction=0.6,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, max_bin=127, verbose=-1,
                 num_threads=6, seed=7, deterministic=True, force_row_wise=True)
S2_PARAMS = dict(objective="multiclass", num_class=N_CLASS, learning_rate=0.08, num_leaves=31,
                 min_data_in_leaf=300, feature_fraction=0.4, bagging_fraction=0.5, bagging_freq=1,
                 lambda_l2=10.0, max_bin=63, verbose=-1, num_threads=6, seed=7, deterministic=True,
                 force_row_wise=True)
S3_PARAMS = dict(learning_rate=0.05, num_leaves=15, min_data_in_leaf=400, lambda_l2=10.0, max_bin=63,
                 verbose=-1, num_threads=6, seed=7, deterministic=True, force_row_wise=True)
S1_ROUNDS, S2_ROUNDS, S3_ROUNDS = 350, 220, 200

S1_OUT = [f"h_q{int(q * 100)}" for q in QUANTILES] + ["d_hat"]


def _circ(a, b):
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0


# ── stage 1: fusion ───────────────────────────────────────────────────────────

def stage1_targets(meta: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Rows stage 1 learns from (a candidate the buoy's primary or secondary
    was matched to), the residual targets on them, and the row weights."""
    is1, is2 = meta.is1.to_numpy(), meta.is2.to_numpy()
    use = is1 | is2
    oh = np.where(is1, meta.o_h1, meta.o_h2)[use]
    od = np.where(is1, meta.o_d1, meta.o_d2)[use]
    m = meta[use]
    y = {"h": np.log((oh + H_EPS) / (m.h_ref.to_numpy() + H_EPS)),
         "d": _circ(od, m.d_ref.to_numpy())}
    return use, y, np.where(is1[use], 1.0, 0.6)


def fit_stage1(X: np.ndarray, names: list[str], meta: pd.DataFrame, rounds: int = S1_ROUNDS) -> dict:
    import lightgbm as lgb
    use, y, w = stage1_targets(meta)
    Xu = X[use]
    out = {}
    ok = np.isfinite(y["h"])
    ds = lgb.Dataset(Xu[ok], label=y["h"][ok], weight=w[ok], feature_name=names, free_raw_data=False)
    for q in QUANTILES:
        out[f"h_q{int(q * 100)}"] = lgb.train({**S1_PARAMS, "objective": "quantile", "alpha": q}, ds, rounds)
    ok = np.isfinite(y["d"])
    out["d_hat"] = lgb.train({**S1_PARAMS, "objective": "regression_l1"},
                             lgb.Dataset(Xu[ok], label=y["d"][ok], weight=w[ok], feature_name=names), rounds)
    return out


def predict_stage1(s1: dict, X: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Each candidate's fused reading: quantiles of height (ft), monotone
    across the quantiles, and direction (°)."""
    h_ref, d_ref = meta.h_ref.to_numpy(), meta.d_ref.to_numpy()
    hq = np.sort(np.column_stack([s1[f"h_q{int(q * 100)}"].predict(X) for q in QUANTILES]), axis=1)
    out = {f"h_q{int(q * 100)}": np.maximum((h_ref + H_EPS) * np.exp(hq[:, k]) - H_EPS, 0.0)
           for k, q in enumerate(QUANTILES)}
    out["d_hat"] = (d_ref + s1["d_hat"].predict(X)) % 360.0
    return pd.DataFrame(out, index=meta.index).astype(np.float32)


# ── stage 2: placement ────────────────────────────────────────────────────────

S2_EXTRA = ["s1_dh", "s1_h", "s1_h_w80", "s1_gap_t", "s1_gap_h", "s1_n_close"]


def stage2_matrix(X: np.ndarray, names: list[str], meta: pd.DataFrame, p1: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Stage 2's inputs: stage 1's inputs, its fused height, and how the
    candidate sits among the hour's others (the nearest one in period, and
    how many share its window)."""
    t, h = meta.t_ref.to_numpy(np.float64), p1.h_q50.to_numpy(np.float64)
    row = meta.row.to_numpy()
    order = np.argsort(row, kind="stable")
    rs, ts, hs = row[order], t[order], h[order]
    starts = np.r_[0, np.nonzero(np.diff(rs))[0] + 1]
    ends = np.r_[starts[1:], len(rs)]
    gap_t = np.full(len(rs), np.nan, np.float32)
    gap_h = np.full(len(rs), np.nan, np.float32)
    close = np.zeros(len(rs), np.float32)
    for a, b in zip(starts, ends):
        if b - a < 2:
            continue
        tt, hh = ts[a:b], hs[a:b]
        dt = np.abs(tt[:, None] - tt[None, :])
        np.fill_diagonal(dt, np.inf)
        k = dt.argmin(axis=1)
        gap_t[a:b] = tt[k] - tt
        gap_h[a:b] = hh[k] - hh
        close[a:b] = (dt <= 2 * T_TOL).sum(axis=1)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    extra = np.column_stack([
        h - meta.h_ref.to_numpy(), h, p1.h_q90 - p1.h_q10,
        gap_t[inv], gap_h[inv], close[inv]]).astype(np.float32)
    return np.hstack([X, extra]), names + S2_EXTRA


def bin_labels(meta: pd.DataFrame, p1: pd.DataFrame, which: int = 1) -> np.ndarray:
    """Stage 2's class for each candidate against the buoy's primary
    (which=1) or secondary (2) swell; −1 without a reading."""
    ot, oh = meta[f"o_t{which}"].to_numpy(float), meta[f"o_h{which}"].to_numpy(float)
    cls = np.digitize(ot - meta.t_ref.to_numpy(float), BIN_EDGES)
    cls[np.abs(p1.h_q50.to_numpy(float) - oh) > H_TOL] = HMISS
    cls[~(np.isfinite(ot) & np.isfinite(oh))] = -1
    return cls.astype(np.int32)


def fit_stage2(X2: np.ndarray, names2: list[str], y: np.ndarray, rounds: int = S2_ROUNDS):
    import lightgbm as lgb
    ok = y >= 0
    return lgb.train(S2_PARAMS, lgb.Dataset(X2[ok], label=y[ok], feature_name=names2), rounds)


def best_window(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each candidate, the three-bin window with the most probability:
    (that probability, the period offset of the window's middle)."""
    w = np.column_stack([prob[:, j:j + WIN].sum(axis=1) for j in WIN_STARTS])
    k = w.argmax(axis=1)
    return w[np.arange(len(k)), k], WIN_CENTRE[k]


# ── from candidates to one forecast per hour ─────────────────────────────────

def assemble(meta: pd.DataFrame, p1: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """One forecast per hour: the candidate whose best window holds the most
    probability, its period placed at that window's middle, its fused height
    and direction. The secondary swell is the best remaining candidate more
    than a window away in period."""
    m, off = best_window(prob)
    df = pd.DataFrame({"row": meta.row.to_numpy(), "p": m, "t_hat": meta.t_ref.to_numpy() + off,
                       "h_hat": p1.h_q50.to_numpy(), "d_hat": p1.d_hat.to_numpy(),
                       "h_w80": (p1.h_q90 - p1.h_q10).to_numpy()}, index=meta.index)
    top = df.groupby("row").p.idxmax()
    out = meta.loc[top, ["row", "buoy", "ci", "si", "slot", "o_h1", "o_t1", "o_d1", "o_h2", "o_t2", "o_d2",
                         "re_h", "re_t", "re_d", "rg_h", "rg_t", "rg_d", "re_h2", "re_t2", "rg_h2", "rg_t2",
                         "t_ref", "h_ref", "e_t", "g_t"]].copy()
    ch = df.loc[top]
    out["t"], out["h"], out["d"] = ch.t_hat.to_numpy(), ch.h_hat.to_numpy(), ch.d_hat.to_numpy()
    out["p_raw"], out["h_w80"] = ch.p.to_numpy(), ch.h_w80.to_numpy()
    out["is1"] = meta.loc[top, "is1"].to_numpy()
    out["n_cand"] = df.groupby("row").p.size().reindex(out.row).to_numpy()
    rest = df.drop(index=top).join(pd.Series(ch.t_hat.to_numpy(), index=ch.row.to_numpy(), name="t_top"), on="row")
    out["p_next"] = rest.groupby("row").p.max().reindex(out.row).fillna(0.0).to_numpy()
    rest = rest[(rest.t_hat - rest.t_top).abs() > 2 * T_TOL]
    if len(rest):
        top2 = rest.groupby("row").p.idxmax()
        sec = rest.loc[top2, ["row", "t_hat", "h_hat", "d_hat"]].rename(
            columns={"t_hat": "t2", "h_hat": "h2", "d_hat": "d2"})
        out = out.merge(sec, on="row", how="left")
    else:
        out["t2"] = out["h2"] = out["d2"] = np.nan
    return out.reset_index(drop=True)


def lead_bucket(si: np.ndarray) -> np.ndarray:
    lead = np.asarray(si) * 3
    b = np.full(len(lead), -1, int)
    for k, (lo, hi, _) in enumerate(LEAD_BUCKETS):
        b[(lead >= lo) & (lead <= hi)] = k
    return b


# ── scoring ───────────────────────────────────────────────────────────────────

def hit(h, t, oh, ot) -> np.ndarray:
    return (np.abs(np.asarray(h, float) - oh) <= H_TOL) & (np.abs(np.asarray(t, float) - ot) <= T_TOL)


def score(fc: pd.DataFrame) -> dict:
    """Held-out scores of a forecast frame (assemble's output) against the
    buoy, beside raw EURO and raw GFS as the dashboard shows them, on the
    hours where all three made a forecast."""
    f = fc[np.isfinite(fc.o_t1) & np.isfinite(fc.o_h1)]
    both = f[np.isfinite(f.re_t) & np.isfinite(f.rg_t)]
    out = {"n": int(len(f)), "n_common": int(len(both))}
    bk = lead_bucket(both.si.to_numpy())

    def block(sub):
        oh, ot, od = sub.o_h1.to_numpy(), sub.o_t1.to_numpy(), sub.o_d1.to_numpy()
        r = {}
        for tag, (h, t, d) in {"csc2": (sub.h, sub.t, sub.d), "euro": (sub.re_h, sub.re_t, sub.re_d),
                               "gfs": (sub.rg_h, sub.rg_t, sub.rg_d)}.items():
            h, t, d = (np.asarray(x, float) for x in (h, t, d))
            r[tag] = {"hit": float(hit(h, t, oh, ot).mean()),
                      "hit_t": float((np.abs(t - ot) <= T_TOL).mean()),
                      "hit_h": float((np.abs(h - oh) <= H_TOL).mean()),
                      "mae_t": float(np.mean(np.abs(t - ot))), "mae_h": float(np.mean(np.abs(h - oh))),
                      "mae_d": float(np.nanmean(np.abs(_circ(d, od)))),
                      "bias_t": float(np.mean(t - ot)), "bias_h": float(np.mean(h - oh))}
        r["n"] = int(len(sub))
        return r

    out["all"] = block(both)
    out["by_lead"] = [dict(block(both[bk == k]), label=LEAD_BUCKETS[k][2]) for k in range(len(LEAD_BUCKETS)) if (bk == k).any()]
    out["by_buoy"] = {b: block(both[both.buoy == b]) for b in sorted(both.buoy.unique())}
    big = both[both.o_h1 >= 3.0]
    if len(big):
        out["big"] = block(big)
    if "t_lo" in f:
        out["band_t"] = float(((f.o_t1 >= f.t_lo) & (f.o_t1 <= f.t_hi)).mean())
        out["band_h"] = float(((f.o_h1 >= f.h_lo) & (f.o_h1 <= f.h_hi)).mean())
        out["band_t_width"] = float((f.t_hi - f.t_lo).median())
        out["band_h_width"] = float((f.h_hi - f.h_lo).median())
    if {"t2", "h2", "re_t2", "rg_t2"} <= set(f.columns):
        # the secondary swell, on the hours the buoy had one and all three offered one
        s = f[np.isfinite(f.o_t2) & np.isfinite(f.o_h2) & np.isfinite(f.t2) & np.isfinite(f.re_t2) & np.isfinite(f.rg_t2)]
        oh, ot = s.o_h2.to_numpy(), s.o_t2.to_numpy()
        out["secondary"] = {"n": int(len(s)), "share_with_forecast": float(np.isfinite(f.t2).mean())}
        if len(s):
            out["secondary"].update(hit=float(hit(s.h2, s.t2, oh, ot).mean()),
                                    euro=float(hit(s.re_h2, s.re_t2, oh, ot).mean()),
                                    gfs=float(hit(s.rg_h2, s.rg_t2, oh, ot).mean()))
    return out


def fmt_score(s: dict, title: str = "") -> str:
    lines = [f"{title}  n={s['n_common']:,}"]
    lines.append(f"{'':12s}" + "".join(f"{x:>9s}" for x in ("CSC2", "EURO", "GFS")))

    def row(label, blk, key, pct=True):
        return f"{label:12s}" + "".join(
            f"{blk[m][key] * 100:>9.1f}" if pct else f"{blk[m][key]:>9.2f}" for m in ("csc2", "euro", "gfs"))
    lines.append(row("hit %", s["all"], "hit"))
    for b in s["by_lead"]:
        lines.append(row("  " + b["label"], b, "hit"))
    for b, blk in s["by_buoy"].items():
        lines.append(row(f"  {b}", blk, "hit"))
    if "big" in s:
        lines.append(row("  ≥3 ft", s["big"], "hit"))
    lines.append(row("period hit", s["all"], "hit_t"))
    lines.append(row("height hit", s["all"], "hit_h"))
    lines.append(row("MAE T (s)", s["all"], "mae_t", pct=False))
    lines.append(row("MAE H (ft)", s["all"], "mae_h", pct=False))
    lines.append(row("MAE D (°)", s["all"], "mae_d", pct=False))
    if "band_t" in s:
        lines.append(f"80% band holds: period {s['band_t'] * 100:.0f}% (median width {s['band_t_width']:.1f} s)  "
                     f"height {s['band_h'] * 100:.0f}% ({s['band_h_width']:.1f} ft)")
    if s.get("secondary", {}).get("hit") is not None:
        z = s["secondary"]
        lines.append(f"secondary swell: CSC2 {z['hit'] * 100:.1f}%  EURO {z['euro'] * 100:.1f}%  GFS {z['gfs'] * 100:.1f}%  on {z['n']:,} hours")
    return "\n".join(lines)


# ── cross-validation ──────────────────────────────────────────────────────────

def time_folds(ti: np.ndarray, k: int, lo: int | None = None, hi: int | None = None) -> list[tuple[int, int]]:
    """k contiguous blocks of the 3-hourly clock covering [lo, hi)."""
    lo = int(ti.min()) if lo is None else lo
    hi = int(ti.max()) + 1 if hi is None else hi
    edges = np.linspace(lo, hi, k + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(k)]


def cross_fit(X: np.ndarray, names: list[str], meta: pd.DataFrame, folds: list[tuple[int, int]],
              always_train: np.ndarray | None = None, log=print,
              rounds: tuple[int, int] = (S1_ROUNDS, S2_ROUNDS), holdout_last: bool = True) -> dict:
    """Out-of-fold stage-1 output, stage-2 probabilities and forecasts for
    every candidate whose valid time falls in a fold.

    Training for a fold is everything outside it and its embargo. With
    `holdout_last` the last fold is the held-out season: it is scored by
    models trained on what came before it, and nothing from it (or after its
    start) trains any other fold either, so every number that comes out of
    this function was produced without sight of the held-out season.
    `always_train` marks candidates that train every fold and are never
    scored (the GFS-only years)."""
    ti = (4 * meta.ci + meta.si).to_numpy()
    n = len(meta)
    extra = np.zeros(n, bool) if always_train is None else always_train
    fold_of = np.full(n, -1, int)
    for k, (a, b) in enumerate(folds):
        fold_of[(ti >= a) & (ti < b) & ~extra] = k
    have = fold_of >= 0
    cap = folds[-1][0] - EMBARGO_STEPS if holdout_last else np.inf

    def train_mask(a, b):
        return (((ti < a - EMBARGO_STEPS) | (ti >= b + EMBARGO_STEPS)) & have & (ti < cap)) | extra

    p1 = pd.DataFrame(np.nan, index=meta.index, columns=S1_OUT, dtype=np.float32)
    for k, (a, b) in enumerate(folds):
        tr, te = train_mask(a, b), fold_of == k
        s1 = fit_stage1(X[tr], names, meta[tr], rounds[0])
        p1.loc[te] = predict_stage1(s1, X[te], meta[te]).to_numpy()
        log(f"  fusion, block {k + 1}/{len(folds)}: trained on {int(tr.sum()):,} candidates, scored {int(te.sum()):,}")
    if extra.any():
        # the always-train rows need a stage-1 output to train stage 2: theirs
        # comes from a model fitted without them (and without the held-out season)
        base = have & (ti < cap)
        s1x = fit_stage1(X[base], names, meta[base], rounds[0])
        p1.loc[extra] = predict_stage1(s1x, X[extra], meta[extra]).to_numpy()
    X2, names2 = stage2_matrix(X, names, meta, p1)
    y = bin_labels(meta, p1, 1)
    prob = np.full((n, N_CLASS), np.nan, np.float32)
    for k, (a, b) in enumerate(folds):
        tr, te = train_mask(a, b), fold_of == k
        prob[te] = fit_stage2(X2[tr], names2, y[tr], rounds[1]).predict(X2[te])
        log(f"  placement, block {k + 1}/{len(folds)}")
    fc = assemble(meta[have], p1[have], prob[have])
    return {"p1": p1, "prob": prob, "fc": fc, "fold_of": fold_of, "X2": X2, "names2": names2, "y": y}


# ── calibration and bands ─────────────────────────────────────────────────────

BAND_FEATURES = ["lead", "p_raw", "p_next", "n_cand", "t", "h", "h_w80", "bis", "doy_sin", "doy_cos"]


def _band_matrix(fc: pd.DataFrame) -> np.ndarray:
    doy = ((4 * fc.ci.to_numpy() + fc.si.to_numpy()) * 3 / 24.0 + 82.0) / 365.25 * 2 * np.pi   # T0 is day 82 of its year
    return np.column_stack([fc.si.to_numpy() * 3.0, fc.p_raw, fc.p_next, fc.n_cand, fc.t, fc.h, fc.h_w80,
                            (fc.buoy == "44097").astype(float), np.sin(doy), np.cos(doy)]).astype(np.float32)


def fit_calibration(fc: pd.DataFrame, rounds: int = S3_ROUNDS) -> dict:
    """From out-of-fold forecasts: the isotonic map from stage 2's window
    probability to the observed hit rate; quantile models of the forecast's
    own error (the 10 % and 90 % points, for period and for height); and per
    lead bucket the factor that makes those bands hold 80 %."""
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    f = fc[np.isfinite(fc.o_t1) & np.isfinite(fc.o_h1)]
    y = hit(f.h, f.t, f.o_h1.to_numpy(), f.o_t1.to_numpy()).astype(float)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(f.p_raw.to_numpy(float), y)
    grid = np.linspace(0, 1, 201)
    cal = {"p_x": grid.tolist(), "p_y": iso.predict(grid).tolist(), "band": {}, "band_models": {}}
    Xb = _band_matrix(f)
    err = {"t": (f.o_t1 - f.t).to_numpy(float), "h": (f.o_h1 - f.h).to_numpy(float)}
    q = {}
    for v in ("t", "h"):
        for a, tag in ((0.1, "lo"), (0.9, "hi")):
            b = lgb.train({**S3_PARAMS, "objective": "quantile", "alpha": a},
                          lgb.Dataset(Xb, label=err[v], feature_name=BAND_FEATURES), rounds)
            cal["band_models"][f"{v}_{tag}"] = b.model_to_string()
            q[f"{v}_{tag}"] = b.predict(Xb)
    bk = lead_bucket(f.si.to_numpy())
    for k in range(len(LEAD_BUCKETS)):
        m = bk == k
        fac = {}
        for v in ("t", "h"):
            lo, hi, e = np.minimum(q[f"{v}_lo"][m], -1e-3), np.maximum(q[f"{v}_hi"][m], 1e-3), err[v][m]
            need = np.where(e >= 0, e / hi, e / lo)          # how far out the reading fell, in band half-widths
            fac[v] = float(np.clip(np.quantile(need, 0.8), 0.6, 3.0)) if m.sum() > 50 else 1.0
        cal["band"][str(k)] = fac
    return cal


def apply_calibration(fc: pd.DataFrame, cal: dict) -> pd.DataFrame:
    import lightgbm as lgb
    out = fc.copy()
    out["conf"] = np.interp(out.p_raw.to_numpy(float), cal["p_x"], cal["p_y"]).astype(np.float32)
    Xb = _band_matrix(out)
    bk = lead_bucket(out.si.to_numpy())
    for v in ("t", "h"):
        fac = np.array([cal["band"].get(str(k), {}).get(v, 1.0) if k >= 0 else 1.0 for k in bk])
        lo = np.minimum(lgb.Booster(model_str=cal["band_models"][f"{v}_lo"]).predict(Xb), 0.0) * fac
        hi = np.maximum(lgb.Booster(model_str=cal["band_models"][f"{v}_hi"]).predict(Xb), 0.0) * fac
        out[f"{v}_lo"] = (out[v].to_numpy(float) + lo).astype(np.float32)
        out[f"{v}_hi"] = (out[v].to_numpy(float) + hi).astype(np.float32)
    out["h_lo"] = np.maximum(out.h_lo, 0.0)
    return out


def reliability(fc: pd.DataFrame, bins: int = 10) -> list[dict]:
    """Stated confidence against the observed hit rate, in equal-count bins."""
    f = fc[np.isfinite(fc.o_t1) & np.isfinite(fc.o_h1) & np.isfinite(fc.conf)]
    if len(f) < bins * 20:
        return []
    y = hit(f.h, f.t, f.o_h1.to_numpy(), f.o_t1.to_numpy())
    q = pd.qcut(f.conf, bins, duplicates="drop")
    g = pd.DataFrame({"conf": f.conf.to_numpy(), "hit": y}).groupby(q.to_numpy(), observed=True)
    return [{"conf": float(a.conf.mean()), "hit": float(a.hit.mean()), "n": int(len(a))} for _, a in g]


def typical(meta: pd.DataFrame) -> dict:
    """The floor a forecast is judged against: per buoy, the one (period,
    height) that would have landed inside the tolerance most often had it
    been forecast every hour, and how often that is."""
    out = {}
    r = meta.drop_duplicates("row")
    r = r[np.isfinite(r.o_t1) & np.isfinite(r.o_h1)]
    grid = np.arange(4.0, 20.01, 0.05)
    for b, g in r.groupby("buoy"):
        t = np.sort(g.o_t1.to_numpy(float))
        cnt = np.searchsorted(t, grid + T_TOL + 1e-9) - np.searchsorted(t, grid - T_TOL - 1e-9)
        tc = float(grid[cnt.argmax()])
        hc = float(np.median(g.o_h1))
        out[b] = {"t": round(tc, 2), "h": round(hc, 1),
                  "hit": float(hit(np.full(len(g), hc), np.full(len(g), tc), g.o_h1.to_numpy(), g.o_t1.to_numpy()).mean())}
    return out


# ── the fitted model on disk ──────────────────────────────────────────────────

def save(path: Path, names: list[str], names2: list[str], s1: dict, s2, cal: dict, info: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for k, b in s1.items():
        b.save_model(str(path / f"s1_{k}.txt"))
    s2.save_model(str(path / "s2_placement.txt"))
    (path / "features.json").write_text(json.dumps({"stage1": names, "stage2": names2}))
    (path / "calibration.json").write_text(json.dumps(cal))
    (path / "meta.json").write_text(json.dumps(info, indent=1))


def load(path: Path) -> dict:
    import lightgbm as lgb
    feats = json.loads((path / "features.json").read_text())
    return {"names": feats["stage1"], "names2": feats["stage2"],
            "s1": {k: lgb.Booster(model_file=str(path / f"s1_{k}.txt")) for k in S1_OUT},
            "s2": lgb.Booster(model_file=str(path / "s2_placement.txt")),
            "cal": json.loads((path / "calibration.json").read_text()),
            "info": json.loads((path / "meta.json").read_text())}


def _align(bundle: dict, X: np.ndarray, names: list[str]) -> np.ndarray:
    if names == bundle["names"]:
        return X
    idx = {n: i for i, n in enumerate(names)}
    missing = [n for n in bundle["names"] if n not in idx]
    if missing:
        raise ValueError(f"table lacks model features: {missing[:5]}…")
    return X[:, [idx[n] for n in bundle["names"]]]


def predict(bundle: dict, X: np.ndarray, names: list[str], meta: pd.DataFrame, explain: bool = False) -> pd.DataFrame:
    """Forecast frame for a candidate table, from a loaded model. With
    `explain`, a `why` column: per hour, what moved the chosen candidate's
    score between "lands in the window" and "misses", by input family."""
    X = _align(bundle, X, names)
    p1 = predict_stage1(bundle["s1"], X, meta)
    X2, names2 = stage2_matrix(X, bundle["names"], meta, p1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob = bundle["s2"].predict(X2)
    fc = apply_calibration(assemble(meta, p1, prob), bundle["cal"])
    if explain:
        from csc2.features import family_of
        key = pd.Series(np.arange(len(meta)), index=pd.MultiIndex.from_arrays([meta.row, meta.slot]))
        pick = key.reindex(pd.MultiIndex.from_arrays([fc.row, fc.slot])).to_numpy()
        nf = len(names2) + 1
        c = bundle["s2"].predict(X2[pick], pred_contrib=True).reshape(len(pick), N_CLASS, nf)[:, :, :-1]
        _, off = best_window(prob[pick])
        mid = np.searchsorted(WIN_CENTRE, off) + 2                 # the window's middle bin
        miss = c[:, [0, N_BINS - 1, HMISS], :].mean(axis=1)
        d = c[np.arange(len(pick)), mid, :] - miss
        fams = ["fused" if n.startswith("s1_") else family_of(n) for n in names2]
        uniq = sorted(set(fams))
        agg = np.column_stack([d[:, [i for i, f in enumerate(fams) if f == u]].sum(axis=1) for u in uniq])
        why = []
        for r in range(len(pick)):
            top = np.argsort(-np.abs(agg[r]))[:5]
            why.append(json.dumps({uniq[k]: round(float(agg[r, k]), 2) for k in top}))
        fc["why"] = why
    return fc
