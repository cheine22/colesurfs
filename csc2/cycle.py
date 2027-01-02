"""CSC2 — a forecast cycle, and the record of how the forecasts turned out.

`run()` is what the `com.colesurfs.csc2-eval` job does several times a day
(through csc2.eval_live, whose command line the job keeps):

  1. find the newest 00Z / 12Z cycle whose GFS and ECMWF runs are published;
  2. ingest it — the field files (csc2.fields), the EURO swell series at the
     targets and the chain of buoys (csc2.logger), the chain's readings;
  3. build that cycle's candidate table and run the model in service;
  4. write `.csc2_data/latest/<buoy>.json` (what `/csc` draws), keep the
     forecast under `.csc2_data/predictions/`, and re-score every kept
     forecast the buoys have since answered (`verification.json`).

It is safe to run at any time: a cycle already forecast from the same inputs
is not redone, and an input that is not out yet is waited for, not guessed.
The page never calls any of this; it reads the files.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from csc2 import dataset as D  # noqa: E402
from csc2 import features as FT  # noqa: E402
from csc2 import fields as F  # noqa: E402
from csc2 import model as M  # noqa: E402
from csc2 import store as S  # noqa: E402
from csc2.nodes import TARGETS, buoy_node  # noqa: E402
from csc2.schema import CSC2_DATA_DIR, CSC2_MODELS_DIR, LOGS_DIR  # noqa: E402

LATEST_DIR = CSC2_DATA_DIR / "latest"
PRED_DIR = CSC2_DATA_DIR / "predictions"
MODELS_DIR = CSC2_MODELS_DIR / "ne"
STALE_AFTER_H = 40          # the job fails (and the watchdog alerts) only once the page is this old
EURO_WAIT_H = 10            # a cycle is forecast from GFS alone only once its EURO bulletin is this late
VERIFY_DAYS = 60
PAST_DAYS = 6               # how much of the past the page's chart carries


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def _num(x, nd=2):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def current_model() -> tuple[Path, dict] | None:
    try:
        name = json.loads((MODELS_DIR / "current.json").read_text())["name"]
        path = MODELS_DIR / name
        return path, M.load(path)
    except Exception:
        return None


# ── what is published ─────────────────────────────────────────────────────────

def _exists(sess, url: str) -> bool:
    try:
        r = sess.get(url, headers={"Range": "bytes=0-15"}, timeout=20)
        return r.status_code in (200, 206)
    except Exception:
        return False


def newest_ready_cycle(now: datetime | None = None, back: int = 4) -> datetime | None:
    """The newest cycle whose last GFS-Wave step and last ECMWF step are out."""
    now = now or datetime.now(timezone.utc)
    sess = F._session(4)
    c = F.latest_cycle(now)
    for _ in range(back):
        gfs = (F.run_path("gfs", c).exists()
               or _exists(sess, F.gfs_url(c, 240)) or _exists(sess, F.gfs_url(c, 240, F.GFS_NOMADS)))
        ec = F.run_path("ecmwf", c).exists() or any(
            _exists(sess, f"{root}/{F._ec_stems(c, 240)[0]}.index") for root in F.ECMWF_ROOTS[:2])
        if gfs and ec:
            return c
        c -= timedelta(hours=12)
    return None


# ── ingest ────────────────────────────────────────────────────────────────────

def ingest(cycle: datetime, log=print) -> dict:
    """Everything the cycle's features read, fetched if not already on disk."""
    status = {}
    for src in ("gfs", "ecmwf", "gfs_msl"):
        try:
            r = F.INGEST[src](cycle)
            if src == "gfs" and r["status"] not in ("ok", "have"):
                r = F.ingest_gfs(cycle, root=F.GFS_NOMADS)
            status[src] = r["status"]
        except Exception as e:
            status[src] = f"error: {type(e).__name__}: {e}"
        log(f"  {src}: {status[src]}")
    try:
        from csc2.logger import log_euro_points
        pts = [(b, buoy_node(b)["lat"], buoy_node(b)["lon"]) for b in TARGETS + FT.NODES]
        e = log_euro_points(pts)
        cyc = sorted(set(e["cycles"].values()))
        status["euro"] = {"cycles": cyc, "written": e["written"], "errors": len(e["errors"])}
        for err in e["errors"][:5]:
            log(f"  euro: {err}")
    except Exception as e:
        status["euro"] = f"error: {type(e).__name__}: {e}"
    log(f"  euro: {status['euro']}")
    try:
        from concurrent.futures import ThreadPoolExecutor
        from csc2.ndbc_spectral_backfill import process_buoy_realtime
        with ThreadPoolExecutor(3) as ex:
            res = list(ex.map(lambda b: process_buoy_realtime(b, force=True), FT.NODES))
        status["chain_obs"] = sum(1 for r in res if r.get("rows"))
    except Exception as e:
        status["chain_obs"] = f"error: {type(e).__name__}: {e}"
    log(f"  chain readings: {status['chain_obs']} of {len(FT.NODES)} buoys")
    S.sync()
    return status


# ── forecast ──────────────────────────────────────────────────────────────────

def forecast(cycle: datetime, bundle: dict, model_name: str, log=print) -> dict:
    """Run the model for one cycle; returns {buoy: payload} and keeps the
    forecast frame under predictions/."""
    st = S.Store()
    ci = S.ci_of(cycle)
    frames, payloads = [], {}
    for buoy in TARGETS:
        t = FT.build(st, buoy, ci, ci + 1)
        if not len(t["meta"]):
            log(f"  {buoy}: no candidates for {cycle:%Y-%m-%d %HZ}")
            continue
        fc = M.predict(bundle, t["X"], t["names"], t["meta"], explain=True)
        fc["src"] = np.where(np.isfinite(fc.e_t) & np.isfinite(fc.g_t), "both",
                             np.where(np.isfinite(fc.e_t), "euro", "gfs"))
        fc["cycle"] = pd.Timestamp(cycle)
        fc["model"] = model_name
        frames.append(fc)
        payloads[buoy] = fc
    if frames:
        out = pd.concat(frames, ignore_index=True)
        p = PRED_DIR / f"{cycle:%Y}" / f"{F.run_id(cycle)}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        out.to_parquet(tmp, index=False)
        tmp.replace(p)
    return payloads


def _hour_rows(fc: pd.DataFrame) -> list[dict]:
    rows = []
    for r in fc.itertuples(index=False):
        t = FT.T0 + pd.Timedelta(hours=3 * (4 * int(r.ci) + int(r.si)))
        rows.append({
            "t": t.strftime("%Y-%m-%dT%H:%MZ"), "lead": int(r.si) * 3,
            "h": _num(r.h), "p": _num(r.t), "d": _num(r.d, 0),
            "h_lo": _num(r.h_lo), "h_hi": _num(r.h_hi), "p_lo": _num(r.t_lo), "p_hi": _num(r.t_hi),
            "conf": _num(r.conf, 3),
            "h2": _num(getattr(r, "h2", None)), "p2": _num(getattr(r, "t2", None)), "d2": _num(getattr(r, "d2", None), 0),
            "euro": [_num(r.re_h), _num(r.re_t), _num(r.re_d, 0)],
            "gfs": [_num(r.rg_h), _num(r.rg_t), _num(r.rg_d, 0)],
            "src": r.src, "dp": _num(r.t - r.t_ref), "dh": _num(r.h - r.h_ref),
            "why": json.loads(r.why),
        })
    return rows


def _observed(buoy: str, since: pd.Timestamp) -> list[dict]:
    o = D.observations(buoy)
    o = o[o.t >= since]
    # one reading an hour is plenty for the chart
    o = o.groupby(o.t.dt.floor("h"), as_index=False).last()
    return [{"t": r.t.strftime("%Y-%m-%dT%H:%MZ"), "h": _num(r.h1), "p": _num(r.t1), "d": _num(r.d1, 0),
             "h2": _num(r.h2), "p2": _num(r.t2)} for r in o.itertuples(index=False)]


def kept_forecasts(days: int = VERIFY_DAYS, model_path: Path | None = None) -> pd.DataFrame:
    """Every kept forecast of the last `days`, with the readings that have
    since come in. Before the model entered service these are its
    out-of-fold forecasts for the held-out season (trained only on what came
    earlier), so the record does not start empty."""
    now = pd.Timestamp.now(tz="UTC")
    since = now - pd.Timedelta(days=days)
    parts = []
    if PRED_DIR.exists():
        for p in sorted(PRED_DIR.glob("*/*.parquet")):
            try:
                c = datetime.strptime(p.stem, "%Y%m%d%H").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if c >= since - pd.Timedelta(days=11):
                d = pd.read_parquet(p)
                d["live"] = True
                parts.append(d)
    if model_path is not None and (model_path / "oof_forecasts.parquet").exists():
        o = pd.read_parquet(model_path / "oof_forecasts.parquet")
        o = o[o.holdout].copy()
        o["live"] = False
        parts.append(o)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("live").drop_duplicates(subset=["buoy", "ci", "si"], keep="last")
    df["valid"] = FT.T0 + pd.to_timedelta((4 * df.ci + df.si) * 3, unit="h")
    df = df[(df.valid >= since) & (df.valid <= now)]
    for buoy in df.buoy.unique():
        m = df.buoy == buoy
        ob = D.observed_at(buoy, df.loc[m, "valid"])
        for a, b in (("o_h1", "h1"), ("o_t1", "t1"), ("o_d1", "d1")):
            df.loc[m, a] = ob[b].to_numpy()
    return df


def verify(model_path: Path | None = None) -> dict:
    """The forecast record: CSC2 beside raw EURO and raw GFS on the kept
    forecasts the buoys have answered."""
    df = kept_forecasts(VERIFY_DAYS, model_path)
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "days": VERIFY_DAYS}
    if df.empty:
        return out
    out["score"] = M.score(df)
    out["reliability"] = M.reliability(df, 8) if "conf" in df else []
    live = df[df.live]
    out["n_live"] = int(len(live))
    if len(live) > 200:
        out["score_live"] = M.score(live)
    out["first_live"] = live.valid.min().strftime("%Y-%m-%d") if len(live) else None
    return out


def _past_trace(df: pd.DataFrame, buoy: str, since: pd.Timestamp) -> list[dict]:
    """For the chart: what CSC2 said about each past hour two days ahead,
    and what the buoy then read."""
    d = df[(df.buoy == buoy) & (df.valid >= since) & (df.si >= 12) & (df.si <= 20)]
    d = d.sort_values("si").drop_duplicates("valid", keep="first").sort_values("valid")
    out = []
    for r in d.itertuples(index=False):
        ok = np.isfinite(r.o_h1) and np.isfinite(r.o_t1)
        out.append({"t": r.valid.strftime("%Y-%m-%dT%H:%MZ"), "lead": int(r.si) * 3, "h": _num(r.h), "p": _num(r.t),
                    "h_lo": _num(r.h_lo), "h_hi": _num(r.h_hi), "p_lo": _num(r.t_lo), "p_hi": _num(r.t_hi),
                    "conf": _num(r.conf, 3), "oh": _num(r.o_h1), "op": _num(r.o_t1), "od": _num(r.o_d1, 0),
                    "hit": bool(M.hit(r.h, r.t, r.o_h1, r.o_t1)) if ok else None})
    return out


def chain_snapshot(cycle: datetime) -> list[dict]:
    """Each chain buoy's newest reading in hand when the cycle is issued,
    beside what each model's newest run had as its primary for that hour."""
    st = S.Store()
    ci = S.ci_of(cycle)
    t_cut = 4 * ci + FT.CUTOFF_STEP
    out = []
    for node in FT.NODES:
        row = {"id": node, "label": buoy_node(node)["label"], "obs": None, "euro": None, "gfs": None}
        try:
            obs = FT.obs_grid(node, st.n_c)
            back = next((b for b in range(4) if np.isfinite(obs[t_cut - b, 1])), None)
            if back is not None:
                o = obs[t_cut - back]
                row["obs"] = [_num(o[0]), _num(o[1]), _num(o[2], 0)]
                c, sidx = np.array([ci]), np.array([FT.CUTOFF_STEP - back])
                for tag, arr in (("euro", FT.shard_systems("EURO", node, ci - 4, ci + 1)),
                                 ("gfs", FT.gfs_systems(st, node, ci - 4, ci + 1))):
                    p = FT._at(arr[:, :, 0, :], ci - 4, c, sidx)[0]
                    if np.isfinite(p[0]):
                        row[tag] = [_num(p[0]), _num(p[1]), _num(p[2], 0)]
        except Exception as e:
            row["error"] = type(e).__name__
        out.append(row)
    return out


def publish(cycle: datetime, payloads: dict, model_path: Path, info: dict, status: dict) -> None:
    now = datetime.now(timezone.utc)
    chain = chain_snapshot(cycle)
    since = pd.Timestamp(now) - pd.Timedelta(days=PAST_DAYS)
    kept = kept_forecasts(PAST_DAYS + 1, model_path)
    for buoy, fc in payloads.items():
        euro_run = sorted({c for c in (status.get("euro") or {}).get("cycles", [])} if isinstance(status.get("euro"), dict) else [])
        _write_json(LATEST_DIR / f"{buoy}.json", {
            "buoy": buoy, "label": buoy_node(buoy)["label"],
            "cycle": cycle.strftime("%Y-%m-%dT%H:%MZ"), "issued": now.strftime("%Y-%m-%dT%H:%MZ"),
            "model": info.get("name"),
            "inputs": {"gfs": status.get("gfs"), "ecmwf": status.get("ecmwf"), "euro_runs": euro_run,
                       "euro_in_cycle": bool((fc.src != "gfs").any()), "chain_obs": status.get("chain_obs")},
            "tolerance": info.get("tolerance"),
            "hours": _hour_rows(fc),
            "observed": _observed(buoy, since),
            "past": _past_trace(kept, buoy, since) if len(kept) else [],
            "chain": chain,
        })
    _write_json(LATEST_DIR / "verification.json", verify(model_path))


# ── the job ───────────────────────────────────────────────────────────────────

def _state() -> dict:
    try:
        return json.loads((LATEST_DIR / "state.json").read_text())
    except (OSError, ValueError):
        return {}


def run(force: bool = False, log=print) -> int:
    t0 = time.time()
    now = datetime.now(timezone.utc)
    cm = current_model()
    if cm is None:
        log("[csc2.cycle] no model in service — nothing to run")
        return 0
    model_path, bundle = cm
    info = bundle["info"]
    state = _state()
    try:
        cycle = newest_ready_cycle(now)
        if cycle is None:
            raise RuntimeError("no cycle with both GFS and ECMWF published")
        log(f"[csc2.cycle] {cycle:%Y-%m-%d %HZ} with {info.get('name')}")
        status = ingest(cycle, log)
        sig = json.dumps({"cycle": F.run_id(cycle), "model": info.get("name"),
                          "gfs": status.get("gfs") in ("ok", "have"), "ecmwf": status.get("ecmwf") in ("ok", "have"),
                          "euro": (status.get("euro") or {}).get("cycles") if isinstance(status.get("euro"), dict) else None},
                         sort_keys=True)
        if sig == state.get("sig") and not force:
            _write_json(LATEST_DIR / "verification.json", verify(model_path))
            log(f"[csc2.cycle] nothing new since {state.get('issued')}; record refreshed  {time.time() - t0:.0f}s")
            return 0
        if status.get("gfs") not in ("ok", "have"):
            raise RuntimeError(f"GFS run not ingested: {status.get('gfs')}")
        euro = status.get("euro") if isinstance(status.get("euro"), dict) else {}
        if f"{cycle:%Y%m%dT%HZ}" not in euro.get("cycles", []) and now < cycle + timedelta(hours=EURO_WAIT_H):
            # the forecast already up has both models behind it; a GFS-only one waits its turn
            _write_json(LATEST_DIR / "verification.json", verify(model_path))
            log(f"[csc2.cycle] EURO's {cycle:%HZ} bulletin is not out; keeping the forecast of {state.get('cycle')}")
            return 0
        payloads = forecast(cycle, bundle, info.get("name"), log)
        if not payloads:
            raise RuntimeError("no forecast produced")
        publish(cycle, payloads, model_path, info, status)
        _write_json(LATEST_DIR / "state.json", {"sig": sig, "cycle": cycle.strftime("%Y-%m-%dT%H:%MZ"),
                                                "issued": now.strftime("%Y-%m-%dT%H:%MZ"), "status": status})
        log(f"[csc2.cycle] published {', '.join(payloads)}  {time.time() - t0:.0f}s")
        return 0
    except Exception:
        traceback.print_exc()
        issued = state.get("issued")
        age_h = ((now - datetime.strptime(issued, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)).total_seconds() / 3600
                 if issued else 1e9)
        log(f"[csc2.cycle] failed; the page's forecast is {age_h:.0f} h old")
        return 1 if age_h > STALE_AFTER_H else 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="csc2.cycle")
    ap.add_argument("--force", action="store_true", help="forecast again even if nothing changed")
    a = ap.parse_args()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    return run(force=a.force)


if __name__ == "__main__":
    sys.exit(main())
