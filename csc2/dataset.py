"""CSC2 — readers for the two archives every model stage shares.

  forecasts(model, buoy)   the logged cycle shards (`.csc2_data/forecasts/`),
                           one row per (cycle, 3-hourly valid time)
  observations(buoy)       every decomposed buoy reading, at its own time
  observed_at(buoy, times) the reading nearest each valid time

Both are read once into one parquet per buoy under `.csc2_data/cache/` and
re-read from the shards only when those have changed.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from csc2.schema import CSC2_DATA_DIR, FORECASTS_DIR, PROJECT_ROOT

CACHE_DIR = CSC2_DATA_DIR / "cache"
OBS_HIST_DIR = PROJECT_ROOT / ".csc_data" / "observations"
OBS_LIVE_DIR = PROJECT_ROOT / ".csc_data" / "live_log" / "observations"
FT_PER_M = 3.28084

MAX_LEAD_H = 240
# Readings the live logger stamped with its own clock, up to 40 min late
# (docs/csc2.md § Known data edges). The archives cover those months.
LIVE_LOG_TRUSTED_FROM = pd.Timestamp("2026-09-09", tz="UTC")
# A reading stands for a valid time when it is within this of it.
OBS_TOL = pd.Timedelta(minutes=35)

_FC_COLS = ["cycle_utc", "valid_utc", "lead_hours",
            "sw1_height_ft", "sw1_period_s", "sw1_direction_deg", "sw1_type",
            "sw2_height_ft", "sw2_period_s", "sw2_direction_deg", "sw2_type",
            "ww_height_ft", "ww_period_s", "ww_direction_deg",
            "displaced_height_ft", "displaced_period_s", "displaced_direction_deg",
            "combined_height_m", "combined_period_s", "combined_direction_deg"]
_FC_RENAME = {"lead_hours": "lead",
              "sw1_height_ft": "p1_h", "sw1_period_s": "p1_t", "sw1_direction_deg": "p1_d", "sw1_type": "p1_type",
              "sw2_height_ft": "p2_h", "sw2_period_s": "p2_t", "sw2_direction_deg": "p2_d", "sw2_type": "p2_type",
              "ww_height_ft": "ww_h", "ww_period_s": "ww_t", "ww_direction_deg": "ww_d",
              "displaced_height_ft": "dp_h", "displaced_period_s": "dp_t", "displaced_direction_deg": "dp_d",
              "combined_period_s": "cb_t", "combined_direction_deg": "cb_d"}


def _stamp(files: list[Path]) -> str:
    if not files:
        return "0"
    return f"{len(files)}-{int(max(f.stat().st_mtime for f in files))}"


def _cached(name: str, stamp: str, build) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p, s = CACHE_DIR / f"{name}.parquet", CACHE_DIR / f"{name}.stamp"
    if p.exists() and s.exists() and s.read_text() == stamp:
        return pd.read_parquet(p)
    df = build()
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    s.write_text(stamp)
    return df


def forecasts(model: str, buoy_id: str) -> pd.DataFrame:
    """Every logged cycle of `model` at `buoy_id`, 3-hourly valid times to
    +240 h. Columns: cycle, valid (UTC datetimes), lead, and for the two
    ranked components p1_* / p2_*, the wind sea ww_*, the displaced swell
    dp_* and the combined sea cb_* (h in feet, t in seconds, d in degrees)."""
    root = FORECASTS_DIR / f"model={model}" / f"buoy={buoy_id}"
    files = sorted(root.rglob("cycle=*.parquet")) if root.exists() else []

    def build() -> pd.DataFrame:
        parts = []
        for f in files:
            try:
                d = pd.read_parquet(f)
            except Exception:
                continue
            for c in _FC_COLS:
                if c not in d.columns:
                    d[c] = None
            parts.append(d[_FC_COLS])
        if not parts:
            return pd.DataFrame(columns=["cycle", "valid"] + list(_FC_RENAME.values()) + ["cb_h"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            df = pd.concat(parts, ignore_index=True)
        df["cycle"] = pd.to_datetime(df.pop("cycle_utc").astype(str), format="%Y%m%dT%HZ", utc=True)
        df["valid"] = pd.to_datetime(df.pop("valid_utc").astype(str), utc=True, errors="coerce")
        df = df.dropna(subset=["valid"])
        df = df[(df.valid.dt.hour % 3 == 0) & (df.valid.dt.minute == 0)]
        df = df.rename(columns=_FC_RENAME)
        df["lead"] = ((df.valid - df.cycle).dt.total_seconds() / 3600).round().astype(int)
        df = df[(df.lead >= 0) & (df.lead <= MAX_LEAD_H)]
        df["cb_h"] = pd.to_numeric(df.pop("combined_height_m"), errors="coerce") * FT_PER_M
        for c in df.columns:
            if c.endswith(("_h", "_t", "_d")):
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        return (df.drop_duplicates(subset=["cycle", "valid"], keep="last")
                  .sort_values(["cycle", "valid"]).reset_index(drop=True))

    return _cached(f"fc_{model}_{buoy_id}", _stamp(files), build)


def observations(buoy_id: str) -> pd.DataFrame:
    """Every primary / secondary reading of a buoy: t (its own UTC time),
    h1 t1 d1 and h2 t2 d2 (feet, seconds, degrees; the second NaN when the
    decomposition found one system)."""
    files = []
    for root in (OBS_HIST_DIR, OBS_LIVE_DIR):
        p = root / f"buoy={buoy_id}"
        if p.exists():
            files += sorted(p.rglob("*.parquet"))

    def build() -> pd.DataFrame:
        parts = []
        for f in files:
            try:
                d = pd.read_parquet(f, columns=["valid_utc", "partition", "hs_m", "tp_s", "dp_deg", "ingest_utc"])
            except Exception:
                continue
            d = d[d.partition.isin([1, 2])]
            if d.empty:
                continue
            d["live"] = OBS_LIVE_DIR in f.parents
            parts.append(d)
        cols = ["t", "h1", "t1", "d1", "h2", "t2", "d2"]
        if not parts:
            return pd.DataFrame(columns=cols)
        df = pd.concat(parts, ignore_index=True)
        df["t"] = pd.to_datetime(df.valid_utc.astype(str), utc=True, errors="coerce")
        df = df.dropna(subset=["t", "hs_m", "tp_s"])
        df = df[~(df.live & (df.t < LIVE_LOG_TRUSTED_FROM))]
        # an archive row outranks the live log's for the same reading; then the newest ingest
        df = (df.sort_values(["live", "ingest_utc"], ascending=[False, True])
                .drop_duplicates(subset=["t", "partition"], keep="last"))
        df["h"] = df.hs_m.astype(float) * FT_PER_M
        wide = df.pivot(index="t", columns="partition", values=["h", "tp_s", "dp_deg"])
        out = pd.DataFrame({"t": wide.index})
        for part in (1, 2):
            for src, dst in (("h", "h"), ("tp_s", "t"), ("dp_deg", "d")):
                col = (src, part)
                out[f"{dst}{part}"] = (wide[col].to_numpy(dtype="float32") if col in wide.columns
                                       else np.float32(np.nan))
        return out.dropna(subset=["h1", "t1"]).sort_values("t").reset_index(drop=True)

    return _cached(f"obs_{buoy_id}", _stamp(files), build)


def observed_at(buoy_id: str, times: pd.Series | pd.DatetimeIndex, obs: pd.DataFrame | None = None) -> pd.DataFrame:
    """The reading nearest each time, within OBS_TOL (a tie goes to the later
    one). Indexed like `times`; NaN rows where the buoy has nothing."""
    obs = observations(buoy_id) if obs is None else obs
    t = pd.Series(pd.to_datetime(times, utc=True)).reset_index(drop=True)
    q = pd.DataFrame({"valid": t, "_i": np.arange(len(t))}).dropna(subset=["valid"]).sort_values("valid")
    cols = ["h1", "t1", "d1", "h2", "t2", "d2"]
    if obs.empty or q.empty:
        return pd.DataFrame(np.nan, index=getattr(times, "index", None), columns=cols + ["obs_dt_min"])
    o = obs.sort_values("t")
    fwd = pd.merge_asof(q, o, left_on="valid", right_on="t", direction="forward", tolerance=OBS_TOL)
    bwd = pd.merge_asof(q, o, left_on="valid", right_on="t", direction="backward", tolerance=OBS_TOL)
    df_f = (fwd.t - fwd.valid).abs()
    df_b = (bwd.valid - bwd.t).abs()
    use_f = df_f.notna() & (df_b.isna() | (df_f <= df_b))
    m = bwd.copy()
    m.loc[use_f.to_numpy(), cols + ["t"]] = fwd.loc[use_f.to_numpy(), cols + ["t"]].to_numpy()
    m["obs_dt_min"] = ((m.t - m.valid).dt.total_seconds() / 60).astype("float32")
    m = m.sort_values("_i")
    out = m[cols + ["obs_dt_min"]].reset_index(drop=True)
    if hasattr(times, "index"):
        out.index = times.index
    return out


def circ_diff(a, b):
    """Signed smallest difference a − b in degrees, in [−180, 180)."""
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0
