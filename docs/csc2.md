# CSC2
> Reference for working in `csc2/`. Rules live in CLAUDE.md; how the model
> works, and why, is `docs/csc2-methods.md` (served at `/csc-model`).

CSC2 (v3.2.0) forecasts the primary swell two buoys will report, NY Harbor
Entrance (44065) and Block Island Sound (44097), every 3 h to +240 h from
each 00Z and 12Z cycle, with the chance each hour lands within ±0.75 s and
±1.5 ft. Everything before v3.2.0 (the per-cell bias "baseline", the
one-row LightGBM "ML", the registry, eight target buoys on two coasts) is
gone from the code; its models are kept under `.csc2_models/east/_pre-3.2/`
and `.csc2_models/west/_pre-3.2/`.

### Modules

- `csc2/schema.py` — paths, the eight **logged** buoys (`BUOYS`), the swell
  shard's columns. The `CSC2_DATA_DIR` env var redirects the whole tree.
  Other tools import `FORECASTS_DIR` and `buoy_meta` from here: keep them.
- `csc2/nodes.py` — where the model looks: `TARGETS`, every candidate chain
  buoy (`BUOY_NODES`), the wind points (`WIND_POINTS`: each read at the spot
  and 12 km offshore along its seaward bearing), `sample_points()` in the
  order the stores keep them. **Fixed per model version** (CLAUDE.md).
- `csc2/logger.py` — the swell-shard logger (`com.colesurfs.csc2-logger`,
  3 AM + 3 PM ET): dashboard-identical EURO and GFS rows at the eight logged
  buoys. **Cycle ids:** GFS is tagged by the clock (`_cycle_id`, 00Z at the
  07Z capture, 12Z at 19Z). EURO is tagged from the data (`euro_cycle_id`):
  CMEMS ships the 00Z run at ~08:30Z and the 12Z run at ~20:50Z, both
  reaching D+10 00Z, so the run day is the last valid time minus ten days
  and the run hour comes from the bulletin listing (`latest_euro_bulletin`)
  or, failing that, the clock. `log_euro_points()` does the EURO half for
  any list of points: the forecast cycle calls it for the targets and the
  chain as soon as a bulletin is out, and the logger later finds those
  shards already there. (Label is `csc2-logger`, not `csc2-log`: the old
  label's launchd state is poisoned on this Mac.)
- `csc2/obs_logger.py` — buoy readings every 30 min (`com.colesurfs.csc2-obs`)
  into `.csc_data/live_log/observations/`, for the logged buoys and the
  dashboard's other two (`EXTRA_BUOYS`, for `fun_days.py`).
- `csc2/fields.py` — the per-run field store, one `.npz` per run under
  `.csc2_data/fields/<source>/<year>/`: `gfs` (GFS-Wave's Atlantic 0.16°
  file, one whole ~0.65 MB file per step: wind, total sea, wind sea and three
  swell partitions at every sample point and on a 1° lattice), `ecmwf` (IFS
  open data by byte range: 10 m wind and pressure at the points, on the
  lattice, and the wind at 0.25° over the site's envelope), `gfs_msl`
  (PRMSL, the first message of NCEP's 1° file). `ingest_*` serve backfill
  and live alike. `python -m csc2.fields <source> --start YYYY-MM-DD` is
  newest-first and resumable; a run with too few steps is not stored and is
  retried on the next pass (`fields_<source>.log`).
- `csc2/store.py` — the run files as memory-mapped arrays on one grid
  (`ci` = cycle index from 2021-03-23 00Z, `si` = lead / 3 h, `ti` =
  4·ci + si) under `.csc2_data/cache/store/`; `sync()` adds new runs and
  computes each run's storm descriptors once (`_wind_desc`, `_msl_desc`).
  Delete the directory to rebuild it (about 5 minutes).
- `csc2/dataset.py` — readers with a per-buoy parquet cache: `forecasts()`
  (the swell shards, 3-hourly), `observations()` (every reading at its own
  time; live-log rows before 2026-09-09 are dropped, see Known data edges),
  `observed_at()` (the reading nearest a valid time, within 35 min).
- `csc2/features.py` — runs → candidate wave systems (`match_systems`) →
  labels (`_label`) → the input families (`_fam_*`). `NODES` is the chain in
  use. `build(store, buoy, ci0, ci1)` returns the candidate table for a
  block of cycles; training and the live cycle call the same function.
- `csc2/model.py` — the three stages (fusion, placement, bands), `assemble`
  (candidates → one forecast an hour), `score`, `cross_fit` (blocks of valid
  time with an embargo), calibration, `save` / `load` / `predict`.
- `csc2/train.py` — the retrain (`python -m csc2.train [--ablate]
  [--no-deep]`): store sync, tables (cached under `cache/table/`),
  cross-fit, report, the model in service. Writes
  `.csc2_models/ne/<name>/` (`meta.json` holds the report) and
  `ne/current.json`.
- `csc2/cycle.py` — one forecast cycle (`com.colesurfs.csc2-eval`, through
  `csc2/eval_live.py`, whose command line the job keeps): newest cycle with
  GFS and ECMWF out → ingest → `features.build` → `model.predict` →
  `.csc2_data/latest/<buoy>.json` + `predictions/<year>/<cycle>.parquet` →
  `verification.json`. Idempotent (`state.json` holds the input signature).
- `csc2/report.py` — what the site shows: `/api/csc2/forecast`,
  `/api/csc2/summary`, and `/csc-model` (`methods_html()` fills the
  `{{tokens}}` of `docs/csc2-methods.md` from the model's report).
- `csc2/progress.py` — progress of the long jobs (one JSON per job under
  `.csc2_data/build/`); `python -m csc2.progress [--watch | --serve PORT]`.
- Backfills: `gee_backfill.py` (EURO bulletins from Google Earth Engine;
  `--nodes` samples every chain buoy of a cycle in one request),
  `aws_gfs_backfill.py` (the logged buoys' dashboard-identical GFS shards),
  `ndbc_spectral_backfill.py` (`--nodes` for the chain; NDBC names October
  to December `a`, `b`, `c`), `ndbc_backfill.py`, `cdip_spectral_backfill.py`.

### The model in service, retraining, archiving

- A model is a directory `.csc2_models/ne/CSC2-YYMMDD/`: six fusion
  boosters, the placement booster, `calibration.json` (the isotonic map and
  the band models), `features.json`, `meta.json` (what it was trained on and
  its report) and `oof_forecasts.parquet` (its out-of-fold forecasts; the
  held-out ones seed the page's record). `ne/current.json` names the one in
  service; to go back to an older one, write its name there.
- Retrain: monthly (`com.colesurfs.csc2-retrain`). Retrain off-cycle after
  any change to partitioning, ranking, cycle labelling, `nodes.py`, a
  feature family, or a backfill that changes the past.
- The GFS-only years (2021-03-23 to 2025-04-27) train as candidates with
  every EURO input missing, at 00Z cycles and 6-hourly leads; they are used
  only if the paired-era blocks score better with them
  (`ne/deep_experiment.json` records the comparison, `train.USE_DEEP` the
  outcome).
- Known data edges: ~165 live-only EURO cycles per logged buoy (mostly 12Z,
  2026-04-21 → 2026-09-18) are swell-only-ranked with null `ww_*` /
  `displaced_*` / `sw*_type`. At the chain buoys EURO exists for 00Z cycles
  only before 2027-01-02. Live obs-log rows from 2026-04-24 to 2026-09-08
  are ingest-stamped (up to ~40 min late) and `dataset.observations` drops
  them; the archives cover those months. Block Island Sound's archive is
  decomposed from CDIP's spectra and its live readings from NDBC's copy,
  whose bands differ slightly. Masonboro Inlet (41110) has no EURO sea point.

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

