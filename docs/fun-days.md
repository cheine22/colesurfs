# Observed fun+ ledger (fun_days.py)
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

Behind the "days since last fun+" line in the Fun+ Days cell (`today`,
`34d ago`, or `250+d ago` when none is on record; `_funSince` in
`templates/index.html`), the
regional-view "fun+ days this year" row, `/review` and `/seasons`. Applies
`computeModelOverview`'s rule to buoy readings: 3 h windows, night skipped
(sunrise −30 / sunset +30 via astral), primary swell (spectral partition 1,
stdmet partition 0 fallback) categorized via `swell_rules`, wind-gated per
region via `wind_rules` (≥1 spot Textured-or-better), ≥2 windows per tier;
the day's category is the highest tier with ≥2 windows (SOLID = "≥2 windows
at SOLID or better"). Wind history is the same `ecmwf_ifs` model the wind
cells use, pulled from Open-Meteo's historical-forecast API into
`.csc_data/wind_archive/year=Y.parquet` (back to 2019); ledgers land in
`.csc_data/fun_days/buoy=<id>/year=Y.parquet` (built 2019–2026 for every
buoy; other years on demand when the buoy has obs shards). `/api/fun_days`
serves `all_summaries()` (10-min TTL, warmed): ledger rows plus a live
re-derivation of the trailing 3 days, with today's gate hours taken from the
cached EURO region-wind payload. Cape Cod (44018) has no 2026 data at NDBC;
the UI shows `no obs` rather than a zero tally. Ledger rows also carry the
day's peak reading (max H²·T over every obs in the local day, readings
< `PEAK_MIN_H_FT` = 0.5 ft excluded — the proxy otherwise crowns a 0.2 ft @
27 s noise partition) for `/review`.

**Energy is H²·T everywhere** (buoy.py, wave_common, fun_days peak,
/review, /gland) — the wave-power convention Surfline uses. The buoy modal
alone draws T²·H, display only (v3.1.17).

`droughts(fun_dates)` is the shared drought rule (non-fun+ days between
consecutive runs of fun+ days): `summary()` reports the trailing-365-day
longest gap vs the open gap since the last fun+ day (`drought`,
`current_is_longest`), and `season_tables()` adds `mean_drought` +
`median_drought` per season-year, where the gap set ALSO includes the
season's edge runs (first observed day → first fun+ day, last fun+ day →
last observed day; a season with no fun+ day is one drought) so a straddling
drought lands in both seasons. `review.html` re-implements the same rule
(edge runs included) as `droughtsOf` for the gap histogram — keep the two in
step. `droughts()` itself stays closed-gaps-only for the dashboard's
trailing-365-day longest-drought line.

Daily job `com.colesurfs.fun-days` (04:20 local): `python fun_days.py
--topup --rebuild` — 7-day wind-archive top-up, then full recompute of this
year + last for every dashboard buoy; older years are static once built
(`--rebuild --year YYYY` to redo one).

