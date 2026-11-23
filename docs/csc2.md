# CSC2
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

- `csc2/schema.py` — buoy scope (5 east + 3 west), path layout, forecast-row
  columns. Every csc2 module imports `BUOYS` / paths from here. The
  `CSC2_DATA_DIR` env var redirects the whole tree, so a backfill can build a
  parallel archive without touching the live one.
- `csc2/logger.py` — live forecast logger (`com.colesurfs.csc2-logger`,
  3 AM + 3 PM ET). Pulls CMEMS + GFS via `waves_cmems.fetch_cmems_point` /
  `waves.fetch_wave_forecast` and writes per-cycle parquet shards. **Cycle
  ids:** GFS is tagged by the clock (`_cycle_id`, 00Z at the 07Z capture,
  12Z at 19Z — correct, Open-Meteo has each run within ~5 h). EURO is tagged
  from the data (`euro_cycle_id`): CMEMS ANFC ships two bulletins a day, the
  00Z run at ~08:30Z (reaches D+10 00Z, 240 h) and the 12Z run at ~20:50Z
  (also reaches D+10 00Z, 228 h), so the 07Z capture holds the PREVIOUS
  day's 12Z run and the 19Z capture the same day's 00Z run. Run day = last
  valid − 10 d; run hour = 12 once past ~20:30Z on that day. The logger
  fetches EURO fresh (`fetch_cmems_point.__wrapped__`, not the dashboard's
  TTL cache, which can hand it a series that predates the newest bulletin),
  asks the CMEMS file listing for the newest bulletin
  (`latest_euro_bulletin`, 120 s cap, clock rule on failure) to settle the
  run hour, and skips a series identical to the buoy's latest shard
  (`_same_series`) instead of logging one bulletin twice. Shards from a
  morning capture may start with negative `lead_hours` (analysis hours of a
  12Z run when the series window began at local midnight) — correct, not a
  label error. The logger still writes the `combined_*` columns alongside
  the raw partitions. (Label is `csc2-logger`, not `csc2-log`: the old
  label's launchd state became unspawnable — persistent EX_CONFIG even after
  re-bootstrap — while identical plist content ran under a new label. Old
  plist kept as `.disabled-poisoned-label`.)
- `csc2/obs_logger.py` — live NDBC observation logger
  (`com.colesurfs.csc2-obs`, every 30 min). Appends to the shared
  `.csc_data/live_log/observations/` tree with dedup on (valid_utc,
  partition), stamping the NDBC observation time. Also logs the dashboard
  buoys outside CSC2 scope (`EXTRA_BUOYS`: 44025, 44018) for `fun_days.py`;
  `archive_status` and the trainers still iterate `BUOYS` only.
- `csc2/train.py` — trainer for both architectures (`--scope`, `--version`,
  `--lead-smoothing` default ±2 h, `--holdout-frac` 0.15, `--force`).
  Asserts the time split (max train cycle < min test cycle) and records
  per-target row counts + the inclusion rule in `meta.json`.
  `_apply_dashboard_fallback_gfs` keeps its name and the `gfs_sw1_source`
  column but only tags rows ("partition" / "missing"); missing rows are
  excluded from training.
- `csc2/predict.py` — inference (`predict_for_cycle`).
- `csc2/registry.py` — model discovery (`list_models` only reads directories
  holding a `meta.json`, so archived generations are invisible) +
  `select_top3` ranking. The #1 slot additionally requires sw1_height skill
  ≥ 0 (`SW1_HEIGHT_SKILL_FLOOR`) — a high composite can't mask a model
  that's worse than raw EURO on primary height (that component carries only
  25 % of the composite).
- `csc2/eval_live.py` — daily live-eval pass (`com.colesurfs.csc2-eval`,
  5 AM ET). For every model under `.csc2_models/east/`, re-runs inference on
  cycles that post-date its training run, compares against obs that have
  since landed, and appends one row per (model, eval_date) to
  `.csc2_data/live_eval/<model_name>.parquet`. The registry's composite skill
  stays training-holdout-based; live-eval is informational. Not yet built:
  surfacing live skill on `/csc`, and a drift watchdog (flag when rolling-30d
  skill drops ~25 % below training-holdout skill).
- `csc2/gee_backfill.py` — historical EURO backfill via Google Earth Engine
  ImageCollection (`COPERNICUS/MARINE/WAV/ANFC_0_083DEG_PT3H`).
  Cycle-preserving archive back to 2025-04-28 (00Z cycles).
- `csc2/aws_gfs_backfill.py` — historical GFS backfill via AWS S3
  (`noaa-gfs-bdp-pds`) with byte-range GRIB2 fetches driven by `.idx`
  sidecars (SWELL/SWPER/SWDIR levels 1–3 + surface WVHGT/WVPER/WVDIR).
  Nearest-gridpoint indexes are resolved once and cached (`_NEAREST_IDX`) —
  per-message `codes_grib_find_nearest` was ~95 % of the wall clock. Row
  `time` must be written as New York local (what `records_to_rows` reads) —
  a UTC string there stamps every row 4–5 h late. The archive holds every
  00Z/12Z cycle from 2025-04-28 with the wind-sea columns: 3 h lead steps
  before 2026-04-21, 1 h steps to f120 after it so the live-logger era keeps
  its hourly rows.
- `csc2/ndbc_backfill.py` — historical buoy-obs backfill from NDBC stdmet
  yearly archives (partition=0 / combined sea only).
- `csc2/ndbc_spectral_backfill.py` — historical buoy spectral decomposition
  (partition=1 / partition=2). Reuses dashboard-identical
  `_spectral_components` from `buoy.py`. Three sources, in fallback order:
  yearly closed (`data/historical/swden,swdir/`), monthly closed
  (`data/swden,swdir/<Mon>/`), realtime (~45 days). Buoys 44091/44097/44098
  are not NDBC-archived (USACE/UCONN/UNH-owned), so realtime is their only
  source — invoke `--realtime` to cover them. Output:
  `.csc_data/observations/buoy=<id>/year=Y/spectral[-YYYY-MM | -realtime].parquet`
  with the same schema as stdmet, populated for partition=1/2 only.
- `csc2/cdip_spectral_backfill.py` — CDIP-sourced spectral backfill for
  west-coast buoys.
- `csc2/archive_status.py` — paired-cycle coverage per buoy with file cache
  (`BUOY_OBS_PARTITIONS = (1, 2)`); backs `/api/csc2/archive_status`.

### Current model set and retrain rules

- East and west each hold `CSC2+baseline_260919_0.85_v8` and
  `CSC2+ML_260919_0.85_v8`, trained on the wind-sea-ranked archive after the
  GFS/EURO re-pull. East baseline is #1 (raw-EURO primary-height MAE 0.58 ft
  on the holdout, baseline 0.54 ft → SW1 height skill +0.07, composite
  0.116); west baseline v8 is #1 on its track.
- Archived generations: `.csc2_models/<scope>/_pre-relabel/` (v1–v5: learned
  lead hours 12 h short on the live half of their EURO rows, before cycles
  were labelled from the data) and `_pre-v1134/` (v6, v7: learned late-stamped
  AWS GFS rows and a swell-only SW1, composites scored on a different
  holdout — the registry would otherwise keep v6 on top). The v7 lesson:
  against full-spectrum buoy partitions, partition 1 is a sub-6 s windsea on
  ~15 % of hours, which the models file under wind sea rather than SW1, so a
  swell-only model ranking can't beat raw EURO on primary height (skill
  ≈ 0 / −0.02); ranking the wind sea as a candidate is what closed that gap.
- Retrain cadence: quarterly via `com.colesurfs.csc2-retrain` (1st of
  Mar/Jun/Sep/Dec at 04:00 local). Wipes the archive-status cache,
  recomputes coverage, then runs `python -m csc2.train --version v1 --force`
  for both scopes; auto-derives YYMMDD + coverage. The quarterly job still
  passes `--version v1`; the date in the name is what orders models, so that
  is harmless, but bump the tag by hand whenever the data rules change.
- Consider an off-cycle retrain when: the top performer's live skill drops
  ≥ 25 % for 3+ consecutive days, east-pool paired-cycle coverage gains
  ≥ 30 days since last train, a new buoy-data source is backfilled (new
  `spectral-*.parquet` under `.csc_data/observations/`), or any processing
  rule changes (partitioning, ranking, cycle labelling) — then re-pull or
  relabel the archive first and park the old generation in a `_pre-*`
  directory.
- Known data edges: ~165 live-only EURO cycles per buoy (mostly 12Z,
  2026-04-21 → 2026-09-18) and all of 46268 have no historical source and
  stay swell-only-ranked with null `ww_*` / `displaced_*` / `sw*_type`. Live
  obs-log rows from 2026-04-24 to 2026-09-08 are ingest-stamped (the logger
  then read a key `fetch_buoy` never returned — up to ~40 min late, half
  snapping to the wrong hour in `train._snap_to_hour_iso`, each observation
  under two timestamps); the backfills' latest-ingest-wins dedupe replaced
  everything they could reach, and rows on NOAA-owned buoys between
  2026-04-24 and the start of the realtime window stay on the old
  pre-full-spectrum convention.

### Nomenclature

- **CSC2** refers to the *training dataset* (full GFS + EURO model runs
  paired with buoy obs), not any model. A "CSC2 model" is always a trained
  instance with a name following the convention below.
- **Model instance name:** `CSC2+{baseline|ML}_{YYMMDD}_{coverage}_v{N}`
  - `baseline` vs `ML` — architecture per README § CSC2 ("CSC2 baseline" =
    per-[buoy × lead-hour × variable] linear bias correction; "CSC2 ML" =
    LightGBM GBT over EURO/GFS/delta features + lead hour + DOY). The
    baseline supports count-weighted lead-hour bias smoothing
    (`--lead-smoothing`, default ±2 h; 0 disables).
  - `YYMMDD` — train date in UTC, sorts lexicographically (e.g. `260919`).
  - `coverage` — fraction of 365 (always 365, not 366) where the
    **east-coast pool has ≥1 paired GFS + EURO + spectral-swell-buoy day**,
    rounded to 0.01. "Spectral-swell-buoy" means partition=1 (primary swell)
    or partition=2 (secondary swell) from the dashboard's spectral
    decomposition (`buoy._spectral_components`); partition=0 (combined sea,
    basic NDBC stdmet) is **not** trainable because it doesn't match the
    dashboard quantity the model is predicting against. Computed as
    `len(histograms.combined_east.paired_by_doy) / 365` from
    `archive_status_cache.json`. The metric counts unique paired calendar
    dates uncollapsed across years, so once we cross into year 2 the value
    can exceed 1.0.
  - `v{N}` — architecture / hyperparameter / data-rule variant. Bump for any
    structural change (different feature set, LightGBM params, baseline
    binning, partition or labelling rules).
- **Examples:** `CSC2+baseline_260919_0.85_v8`, `CSC2+ML_260919_0.85_v8`.
- **Weights land in:** `.csc2_models/east/<full-name>/`. The west track uses
  the identical convention under `.csc2_models/west/<full-name>/` and never
  surfaces on the dashboard until explicitly promoted.

### Wind sea is a ranked candidate

Both wave models file a sea under their *wind-wave* partition for as long as
the local wind is still driving it (wave-age test), so during an onshore gale
every swell partition reads exactly 0 m while the model's own combined sea is
10 ft @ 10 s; the hour the wind drops, the same energy is relabelled swell.
The buoy decomposition has no wind-sea concept — it reports that sea as
partition 1 — so a swell-only model ranking disagrees with the buoy on
exactly the biggest days. The wind-sea partition therefore competes with the
swell partitions under the same rules (5 s floor, H²·T) and carries
`type: "windsea"`; the frontend leads such a line with a wind glyph
(`.ws-glyph`, `_WIND_SEA_GLYPH`). Known cost: an offshore blow's chop can
take the record's primary slot (e.g. 8 ft @ 7 s NNE at Block Island Sound
over a 3.8 ft @ 8 s E swell) — the buoy reads the same thing; on the page it
is listed after the swell and never rated (below). Records also carry `wind_sea` (the candidate wherever it ranked)
and `displaced_swell` (the swell it pushed out of the top 2), logged as
`ww_*` / `displaced_*` / `sw{1,2}_type`, so a swell-only ranking is
rebuildable from any shard without a re-pull. **/gland is opted out**
(`wind_sea=False`): its window scoring needs both swell partitions, and the
SE trade windsea would take a top-2 slot.

**Shown, not rated (v2.0.4).** The ranking above is the DATA order — what
the records carry, what CSC2 logs and trains on, what `/csc` and the
historical ✓ compare against the buoy's energy-ranked partition 1. The
PRESENTATION applies one rule on top, at read time, never by reordering the
record: the wind sea never sets a cell's rating and never leads it. On the
page `_displayComps` lists the swells in their order and the wind-sea line
last (the glyph goes with it), and `_ratedHP` rates the first swell —
`_NO_SWELL_HP` (0 ft @ 10 s, FLAT, the "—" cell's reading) when the wind sea
is all the record holds, so a lone sea shows its line alone in FLAT's
colours. The cell colour, Fun+ Days (`_primaryHP`) and the swell agreement
chip read it; the map's arrows follow `_displayComps`, and a wind-sea arrow
is drawn in FLAT's colour (`unrated`), never its own category's. `app.py _rated_hp` is the server twin for the Fun+ Days widget
(`_widget_overview`) and the live widget's swell trend (`_live_payload`);
change either side and the other. Don't move the rule into
`rank_with_wind_sea` / the wave modules: `test_windsea_invariants` locks the
data order and a reorder would make the next logger shard disagree with the
archive the models learned.

