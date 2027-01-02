"""CSC2 trainer.

    python -m csc2.train                 # the monthly retrain: everything below
    python -m csc2.train --ablate        # also score the model without each input family
    python -m csc2.train --deep          # with the GFS-only years (default: USE_DEEP)

What a run does, in order (each stage reports to csc2.progress):

  1. brings the array store up to date with the run files (csc2.store.sync);
  2. builds the candidate table (csc2.features) for both targets over the
     paired era (every cycle since 2025-04-28 with a EURO or GFS run), and
     over the GFS-only years before it;
  3. cross-fits the two stages over blocks of valid time (csc2.model). The
     last block is the most recent HOLDOUT_DAYS: nothing that scores it was
     trained on anything later, so it is the model's forecast record on a
     season it had not seen. The blocks before it are ordinary blocked
     cross-validation;
  4. fits the calibration on all out-of-fold forecasts, then the model that
     goes into service on every row;
  5. writes the model and its report (scores, reliability, what each input
     family is worth) under `.csc2_models/ne/<name>/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from csc2 import features as FT  # noqa: E402
from csc2.features import family_of  # noqa: E402
from csc2 import model as M  # noqa: E402
from csc2 import store as S  # noqa: E402
from csc2.nodes import TARGETS  # noqa: E402
from csc2.progress import Job  # noqa: E402
from csc2.schema import CSC2_DATA_DIR, CSC2_MODELS_DIR  # noqa: E402

MODELS_DIR = CSC2_MODELS_DIR / "ne"
TABLE_DIR = CSC2_DATA_DIR / "cache" / "table"
PAIRED_FIRST = datetime(2025, 4, 28, tzinfo=timezone.utc)
# Whether the GFS-only years train the model in service. Set from the
# comparison recorded in ne/deep_experiment.json (csc2-methods.md § 6.3).
USE_DEEP = False
HOLDOUT_DAYS = 80
CV_FOLDS = 6
# Training hours: every 3 h to +72 h, every 6 h beyond (neighbouring long
# leads of one cycle are near copies of each other). The forecast itself is
# made at every 3-hourly lead. The GFS-only years add 00Z cycles at 6-hourly
# leads: they are there for what GFS alone can teach, not to outweigh the
# paired era.
LEAD_STEPS = np.r_[np.arange(FT.MIN_LEAD_STEP, 25), np.arange(26, FT.N_STEPS, 2)]
DEEP_LEAD_STEPS = np.arange(FT.MIN_LEAD_STEP, FT.N_STEPS, 2)

class _Quiet:
    """Stands in for a progress Job when a run should not report (experiments)."""
    total = 0

    def tick(self, *a, **k):
        pass

    def finish(self, *a, **k):
        pass


def build_table(st: S.Store, ci0: int, ci1: int, tag: str, gfs_source: str = "atl",
                families: tuple[str, ...] | None = None, lead_steps=None, cycle_step: int = 1,
                job: Job | None = None, chunk: int = 240, reuse: bool = True):
    """The candidate table for both targets over cycles [ci0, ci1), built in
    chunks of cycles and kept under `.csc2_data/cache/table/<tag>.*`."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fx, fm, fn = TABLE_DIR / f"{tag}.npy", TABLE_DIR / f"{tag}.parquet", TABLE_DIR / f"{tag}.json"
    sig = {"ci0": ci0, "ci1": ci1, "gfs_source": gfs_source, "families": list(families or FT.FAMILIES),
           "lead_steps": None if lead_steps is None else [int(x) for x in lead_steps], "cycle_step": cycle_step,
           "have": {k: int(v[:ci1].sum()) for k, v in st.have.items()}}
    if reuse and fx.exists() and fm.exists() and fn.exists():
        j = json.loads(fn.read_text())
        if j.get("sig") == sig:
            return np.load(fx, mmap_mode="r"), j["names"], pd.read_parquet(fm)
    Xs, metas, names = [], [], None
    edges = list(range(ci0, ci1, chunk)) + [ci1]
    for buoy in TARGETS:
        for a, b in zip(edges[:-1], edges[1:]):
            out = FT.build(st, buoy, a, b, gfs_source=gfs_source, families=families, lead_steps=lead_steps)
            if len(out["meta"]):
                keep = np.ones(len(out["meta"]), bool)
                if cycle_step > 1:
                    keep = (out["meta"].ci.to_numpy() % cycle_step) == 0
                Xs.append(out["X"][keep])
                metas.append(out["meta"][keep])
                names = out["names"]
            if job:
                job.tick(b - a, note=f"{tag}: {buoy} at {S.cycle_of(b - 1):%Y-%m-%d}")
    X = np.vstack(Xs)
    meta = pd.concat(metas, ignore_index=True)
    np.save(fx, X)
    meta.to_parquet(fm, index=False)
    fn.write_text(json.dumps({"sig": sig, "names": names}))
    return X, names, meta


def family_importance(s1: dict, s2, names: list[str], names2: list[str]) -> dict:
    """Share of each stage's total split gain by input family."""
    out = {}
    for stage, boosters, nm in (("fusion", list(s1.values()), names), ("placement", [s2], names2)):
        gain: dict[str, float] = {}
        for b in boosters:
            g = b.feature_importance(importance_type="gain")
            tot = g.sum() or 1.0
            for n, v in zip(nm, g):
                fam = "fused" if n.startswith("s1_") else family_of(n)
                gain[fam] = gain.get(fam, 0.0) + float(v) / tot / len(boosters)
        out[stage] = dict(sorted(gain.items(), key=lambda kv: -kv[1]))
    return out


ABLATION_ROUNDS = (200, 150)
ABLATED = ("clock",) + FT.FAMILIES


def ablation(X: np.ndarray, names: list[str], meta: pd.DataFrame, extra: np.ndarray, t_hold: int, step) -> dict:
    """What each input family is worth: the model refitted without it and
    scored on the held-out season. One split instead of a cross-fit (train on
    everything before the held-out season less the embargo, score the
    season), with fewer trees, so its numbers compare with each other and
    with its own `full` entry, not with the report's main scores."""
    ti = (4 * meta.ci + meta.si).to_numpy()
    tr = (ti < t_hold - M.EMBARGO_STEPS) | extra
    te = (ti >= t_hold) & ~extra
    out = {}
    for fam in ("full",) + ABLATED:
        keep = [i for i, n in enumerate(names) if fam == "full" or family_of(n) != fam]
        Xk, nk = X[:, keep], [names[i] for i in keep]
        s1 = M.fit_stage1(Xk[tr], nk, meta[tr], ABLATION_ROUNDS[0])
        p1 = M.predict_stage1(s1, Xk, meta)
        X2, names2 = M.stage2_matrix(Xk, nk, meta, p1)
        s2 = M.fit_stage2(X2[tr], names2, M.bin_labels(meta, p1, 1)[tr], ABLATION_ROUNDS[1])
        fc = M.assemble(meta[te], p1[te], s2.predict(X2[te]))
        out[fam] = M.score(fc)["all"]["csc2"]
        step(f"held-out season {'with every family' if fam == 'full' else 'without ' + fam}")
    return out


def table_stats(meta: pd.DataFrame, paired: np.ndarray) -> dict:
    """Plain facts about the paired era's table, for the methods page."""
    m = meta[paired]
    rows = m.drop_duplicates("row")
    with_obs = m[np.isfinite(m.o_t1)]
    matched = with_obs.groupby("row").is1.any()
    top = with_obs[with_obs.is1].slot.eq(0).mean()
    out = {"candidates_per_hour": round(len(m) / max(len(rows), 1), 2),
           "matched_share": float(matched.mean()), "matched_is_top_share": float(top),
           "seen_by_both_share": float((np.isfinite(m.e_t) & np.isfinite(m.g_t)).mean()), "persistence": {}}
    for b in TARGETS:
        o = FT.obs_grid(b, int(m.ci.max()) + 2)
        lo, hi = 4 * int(m.ci.min()), 4 * int(m.ci.max())
        a, c = o[lo + 1:hi], o[lo:hi - 1]
        ok = np.isfinite(a[:, 1]) & np.isfinite(c[:, 1])
        out["persistence"][b] = float(M.hit(c[ok, 0], c[ok, 1], a[ok, 0], a[ok, 1]).mean())
    return out


def train(deep: bool = True, ablate: bool = False, gfs_source: str = "atl", name: str | None = None,
          families: tuple[str, ...] | None = None, quick: bool = False, log=print,
          progress: bool = True, save: bool = True, tag: str = "", paired_first: datetime = PAIRED_FIRST,
          activate: bool = True) -> Path | dict:
    t_start = time.time()
    S.sync()
    st = S.Store()
    now = datetime.now(timezone.utc)
    ci_end = S.ci_of(now) + 1
    ci_paired = S.ci_of(paired_first)
    rounds = (120, 150) if quick else (M.S1_ROUNDS, M.S2_ROUNDS)

    n_units = (ci_end - ci_paired) * len(TARGETS) + (ci_paired * len(TARGETS) if deep else 0)
    job = Job("features", n_units, unit="cycle-buoys") if progress else _Quiet()
    X, names, meta = build_table(st, ci_paired, ci_end, f"paired{tag}", gfs_source, families,
                                 lead_steps=LEAD_STEPS, job=job)
    X = np.asarray(X)
    extra = np.zeros(len(meta), bool)
    if deep:
        Xd, names_d, meta_d = build_table(st, FT.LOOKBACK, ci_paired, f"deep{tag}", gfs_source, families,
                                          lead_steps=DEEP_LEAD_STEPS, cycle_step=2, job=job)
        assert names_d == names
        X = np.vstack([X, np.asarray(Xd)])
        meta = pd.concat([meta, meta_d], ignore_index=True)
        extra = np.r_[extra, np.ones(len(meta_d), bool)]
    job.finish("done", note=f"{len(meta):,} candidate systems over {meta.row.nunique():,} forecast hours, {len(names)} inputs")
    log(f"[table] {len(meta):,} candidates, {meta.row.nunique():,} hours, {len(names)} features "
        f"({int(extra.sum()):,} GFS-only)  {time.time() - t_start:.0f}s")

    ti = (4 * meta.ci + meta.si).to_numpy()
    paired = ~extra
    have_obs = np.isfinite(meta.o_t1.to_numpy())
    t_last = int(ti[paired & have_obs].max())
    t_hold = t_last - HOLDOUT_DAYS * 8
    folds = M.time_folds(ti[paired], CV_FOLDS, hi=t_hold) + [(t_hold, t_last + 1)]
    n_fits = len(folds) * 2 + 2 + (len(ABLATED) + 1 if ablate else 0)
    tj = Job("train", n_fits, unit="fits") if progress else _Quiet()

    def step(msg):
        log(msg)
        tj.tick(1, note=msg.strip())

    cf = M.cross_fit(X, names, meta, folds, always_train=extra, log=step, rounds=rounds)
    fc = cf["fc"]
    fti = (4 * fc.ci + fc.si).to_numpy()
    is_hold = fti >= t_hold
    cal_cv = M.fit_calibration(fc[~is_hold])
    fc_cv, fc_hold = M.apply_calibration(fc[~is_hold], cal_cv), M.apply_calibration(fc[is_hold], cal_cv)
    report = {
        "folds": [{"from": str(FT.T0 + pd.Timedelta(hours=3 * a))[:10], "to": str(FT.T0 + pd.Timedelta(hours=3 * b))[:10]} for a, b in folds],
        "cv": M.score(fc_cv), "holdout": M.score(fc_hold),
        "holdout_reliability": M.reliability(fc_hold),
        "typical": M.typical(meta[paired]),
        "table": table_stats(meta, paired),
    }
    try:
        report["deep_experiment"] = json.loads((MODELS_DIR / "deep_experiment.json").read_text())
    except (OSError, ValueError):
        pass
    log(M.fmt_score(report["cv"], "cross-validation"))
    log(M.fmt_score(report["holdout"], f"last {HOLDOUT_DAYS} days, trained only on what came before"))
    log("typical-swell floor: " + ", ".join(f"{b} {v['t']} s / {v['h']} ft hits {v['hit'] * 100:.1f}%" for b, v in report["typical"].items()))

    if ablate:
        report["ablation"] = ablation(X, names, meta, extra, t_hold, step)
        for fam, r in report["ablation"].items():
            log(f"  {fam}: held-out hit {r['hit'] * 100:.1f}%")

    name = name or f"CSC2-{now:%y%m%d}"
    if not save:
        report["fc"] = pd.concat([fc_cv.assign(holdout=False), fc_hold.assign(holdout=True)], ignore_index=True)
        return report

    # the model that goes into service: every row, calibration from all out-of-fold forecasts
    cal = M.fit_calibration(fc)
    train_rows = (cf["fold_of"] >= 0) | extra
    s1 = M.fit_stage1(X[train_rows], names, meta[train_rows], rounds[0])
    step("final fusion fit")
    s2 = M.fit_stage2(cf["X2"][train_rows], cf["names2"], cf["y"][train_rows], rounds[1])
    step("final placement fit")

    report["importance"] = family_importance(s1, s2, names, cf["names2"])
    fc_all = M.apply_calibration(fc, cal)
    report["reliability"] = M.reliability(fc_all)
    info = {
        "name": name, "trained_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "targets": list(TARGETS), "nodes": list(FT.NODES), "gfs_source": gfs_source,
        "families": list(families or FT.FAMILIES), "n_features": len(names),
        "n_candidates": int(train_rows.sum()), "n_hours": int(meta[train_rows].row.nunique()),
        "n_candidates_gfs_only": int(extra.sum()),
        "n_cycles_paired": int(meta[paired].ci.nunique()), "n_cycles_gfs_only": int(meta[extra].ci.nunique()),
        "paired_from": f"{paired_first:%Y-%m-%d}", "trained_through": str(FT.T0 + pd.Timedelta(hours=3 * t_last))[:16],
        "holdout_from": str(FT.T0 + pd.Timedelta(hours=3 * t_hold))[:10], "holdout_days": HOLDOUT_DAYS,
        "tolerance": {"period_s": FT.T_TOL, "height_ft": FT.H_TOL},
        "rounds": list(rounds), "elapsed_s": round(time.time() - t_start), "report": report,
    }
    out = MODELS_DIR / name
    M.save(out, names, cf["names2"], s1, s2, cal, info)
    fc_all["holdout"] = is_hold
    fc_all.to_parquet(out / "oof_forecasts.parquet", index=False)
    if activate:
        (MODELS_DIR / "current.json").write_text(json.dumps({"name": name}))
    tj.finish("done", note=f"{name}: held-out hit rate {report['holdout']['all']['csc2']['hit'] * 100:.1f}% "
              f"(EURO {report['holdout']['all']['euro']['hit'] * 100:.1f}%, GFS {report['holdout']['all']['gfs']['hit'] * 100:.1f}%)")
    log(f"[save] {out}  {time.time() - t_start:.0f}s")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(prog="csc2.train")
    ap.add_argument("--deep", action="store_true", help="train with the GFS-only years, whatever USE_DEEP says")
    ap.add_argument("--no-deep", action="store_true", help="train on the paired era only, whatever USE_DEEP says")
    ap.add_argument("--ablate", action="store_true", help="also score the model without each input family")
    ap.add_argument("--quick", action="store_true", help="fewer boosting rounds (a smoke test)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--gfs-source", default="atl", choices=["atl", "dash"])
    # kept so the launchd job's old command line still parses
    ap.add_argument("--version", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--force", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    deep = True if a.deep else False if a.no_deep else USE_DEEP
    train(deep=deep, ablate=a.ablate, gfs_source=a.gfs_source, name=a.name, quick=a.quick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
