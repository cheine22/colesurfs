# Data & caching
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

Data flows through these caches; a staleness bug could live in any of them:

1. **Origin TTL cache** (`cache.py` → `@ttl_cache`) — in-memory dict with
   write-through to `.cache/*.json` on disk. Per-fetcher TTLs:
   - `fetch_buoy` 600 s; `fetch_buoy_history`, `fetch_buoy_historical_context`
     1800 s
   - GFS waves, spot winds, region winds, tide predictions 3600 s
   - `fetch_cmems_point` (EURO waves): `@model_aware_cache`, 24 h hard TTL,
     invalidated on `MODEL_UPDATE_HOURS_UTC` (10/21 UTC) — new runs land
     within one 30-min warmer cycle; upstream is hard-capped at 2 cycles/day.
     Re-fetches never hold the dashboard's EURO request more than 6 s and
     back off 15 min after a failure (see `cache.py`)
   - `.cache/euro_runs.json`: the last EURO series' run per point
     (`waves_cmems._run_tag`), how a day's 12Z bulletin is told from its 00Z.
     Not a cache entry: a refresh leaves it
   - `fetch_spot_weather` (live widget dawn weather) 3600 s
   - Tides: month-anchored ~4-month window per station, 45-day TTL
     (`tide._fetch_station_window`), sliced locally per request from the
     coast's own date (`COAST_TZ`), never the server's
   - `/socal` (`?coast=west`): the coast-aware fetchers take a `coast` (or,
     for `fetch_cmems_point` / `fetch_wave_forecast`, a `tz`) keyword only for
     the west, so the west has its own entries and the east's keys are what
     they were before v3.1
   - `/api/conditions_at` (`conditions_at.py`): a day's wind 180 days once
     it is more than `SETTLED_DAYS` old, 1 h before that; model swell
     (`kind=gland` / `model`) 180 days; tide windows 365 days (all
     write-through, so they persist); a buoy-month of
     observations and a year of the fun+ wind archive in memory, read again
     whenever their files change and kept for good once the period ended
     more than `SETTLED_DAYS` ago (`_archived`)
   - `fun_days.all_summaries` / `review_payload` 600 s, `season_tables`
     3600 s
   - `/api/csc2/forecast` and `/api/csc2/summary` are not in this cache:
     they read files `csc2.cycle` and `csc2.train` wrote and re-read one
     only when its modification time changes (`csc2/report.py`)
   - The map's wind fields are NOT in this cache: `wind_field.py` keeps its
     own run store on disk and an in-memory series (rebuilt on a new run or
     hourly)
2. **CDN edge + browser cache — intentionally DISABLED for data.**
   `_add_cache_headers` sends `no-store` on all `/api/*` GETs (except
   `/api/wind_field/data` and `/api/weather_field/data`, series id in the
   URL, 1 day; their `&wide=1` responses are the same paths and cache the
   same way), `no-cache` on
   HTML, `/widget/*` and the icons; tiles set their own headers (immutable
   hits, `no-store` misses; a provisional tile, drawn from the fallback
   source while NOAA is down, `max-age=3600`, see `docs/map.md`). An edge policy of `s-maxage` +
   `stale-while-revalidate` + browser `max-age` makes a new model run take
   2–3 reloads to appear (SWR serves stale while revalidating; browser
   max-age then re-serves that stale copy). Do not re-add edge caching
   without solving that. Freshness is bounded by the origin TTL cache alone;
   the warmer keeps origin hits fast.
3. **Frontend in-memory** — `historicalData[buoy_id]`, populated by
   `preloadHistoricalData()` when history is turned on or is about to be
   (`_historyIntent`), not on every load; `refreshAll()` re-pulls it only
   if it had been loaded.
4. **Shared between the two modes** — `sharedJson(url, ttl = 30000)` in
   `templates/_swell_marks.html`: a `Map` of URL → `{at, promise}` on the
   window (the frame's document reaches it through `window.parent`).
   `/api/forecast/<model>` goes through it on both pages, so the dashboard
   and `/weather`'s buoys make one download between them when they ask
   within 30 s of each other, which a page load and a foreground refresh
   both are. A failed fetch is dropped from the map. It is not a freshness
   cache: 30 s is shorter than the 60 s the foreground refresh waits, so
   one page never serves itself its own old copy. Readers must not modify
   the object they are handed; the other mode holds the same one.

An installed web app resumes its frozen page on re-open without reloading,
so `index.html` has a foreground-refresh hook (`_softRefresh`, on
`visibilitychange` / `pageshow` with `persisted`): when the app becomes
visible and the last successful `loadAll` is > 60 s old, it runs
`refreshAll()` — the full re-fetch/re-render path through plain GETs. The
`POST /api/refresh` origin bust and the "No new model data available"
short-circuit belonged to the manual Refresh button; both left the page
with it in v3.0.2. `/weather` has the same hook (`softRefresh`). Both
documents hear the event, the window and the other mode's frame, so the
hidden one waits 4 s (`_softRefreshSoon` / `softRefreshSoon`, on
`window.__csHidden`) and the mode on screen has the connection first.

The background cache warmer (`_cache_warmer_loop` in `app.py`) runs every
1800 s: GFS waves, CMEMS, Open-Meteo region winds (sequential within the
group — no concurrent-429 risk), buoys and tides concurrently, then the CSC2
forecast per east buoy, then `fun_days` (after the wind group so today's gate
hours come from the fresh EURO region-wind entry). The tides group warms both
keys in use: the page's (`past_days=0`) and the widget's (no arguments).
`/socal`'s sources are warmed after the east's groups, one at a time
(`_warm_west`), so the east's upstream pattern is what it was. It piggybacks on the TTL
cache, so a fetcher's TTL must be shorter than 1800 s for the warmer to
reliably refresh it. Startup also calls `bathy.prewarm_async()` and
`wind_field.start_updater()`.

To force-clear all caches at runtime: `POST /api/refresh` from the machine
itself (it 404s any other caller since v3.1.16; 1 call per 30 s). It and tuner saves remove only the cache's own
md5-named files — never the on-disk last-known-good forecast.

Fault tolerance:
- The last-known-good forecast fallback persists to
  `.cache/lkg_forecast.json` (`_stash_lkg` writes through a per-writer
  `mkstemp` temp file, since a second process sharing `.cache/` could
  interleave into a fixed `.tmp` name before `os.replace`) and is served
  with `_status: "stale"` when a live fetch fails. It holds `EURO` and `GFS`
  for the east and `EURO:west` / `GFS:west` for `/socal`, and is rewritten
  only when a forecast changed (for EURO, when any buoy's cached list is a
  new object).
- **A dead CMEMS login must fail fast.** app.py sets
  `COPERNICUSMARINE_HTTPS_RETRIES=1` / `COPERNICUSMARINE_HTTPS_TIMEOUT=20`
  for the server process before the toolkit loads (defaults: 5 retries with
  backoff, 60 s — ~93 s per refused login; a host that hangs instead still
  costs ~2 min a fetch, which only the capped wait hides). With the cache's
  capped wait and backoff this is what kept the 2026-10-13 Copernicus login outage from
  becoming a page outage (every EURO request had queued ~25 min behind
  failing re-fetches → the page's 9 s timeout → DATA UNAVAILABLE, both
  widgets hung). The csc2 logger and gland-euro jobs keep the defaults —
  they can afford to wait. Don't remove either half.
- Partially populated payloads (`/api/forecast/*`, `/api/wind`) carry
  `_status: "partial"` so the frontend can badge degraded data (badge UI
  pending design approval — see `development-assets/design-demo/index.html`).
- The frontend stashes the last good payload set in
  `sessionStorage['cs_snapshot_v1']` (≤ 6 h; `/socal`'s is
  `cs_snapshot_v1_west` with `cs_snapshot_ts_west`, and when a save doesn't
  fit, the other coast's snapshot is dropped) and instant-paints the table
  from it on reload before fresh fetches land. Beside it, per tab:
  `cs_snapshot_ts` (the snapshot's time; the dashboard's head script reads it
  to decide whether to hide the loader and hold the first paint),
  `cs_stamps` and `cs_stamps_wx` (the last run stamps as drawn, for the
  dashboard and `/weather`, painted before the status fetch returns) and
  `cs_mode_carry` (model, resolution and time handed across a mode switch
  that has to navigate, before `ModePeer`'s frame is up; read once, valid
  60 s). `cs_snapshot_v1` is written by the dashboard alone. See
  `docs/dashboard-landmarks.md` § Loading and `docs/weather.md` § Switching
  modes.

Local-only data directories (gitignored):
- `.cache/bathy_tiles/<STYLE>/<style>[@<dpr>x]/z/x/y.png` — rendered tiles;
  `.cache/bathy_tiles/<STYLE>/provisional/<z>/<bx>_<by>` marks a group drawn
  from the fallback source
- `.cache/weather_field/<MODEL>/<YYYYMMDDHH>.npz` — `/weather`'s decoded runs, kept 36 h (`docs/weather.md`); its `/api/weather_field/data` is the second cacheable `/api/` path, series id in the URL
- `.cache/wind_field/<MODEL>/<YYYYMMDDHH>.npz` — decoded wind runs (the envelope's `u` / `v` / `g`, since v3.0.2 the wide grid's `uw` / `vw`, and since v3.1 the west box's `xu` / `xv` / `xg` with a per-step `xok`)
- `.cache/widget_png/` — rendered widget images + tiles
- `.csc_data/observations/`, `.csc_data/live_log/observations/` — buoy obs
- `.csc_data/wind_archive/year=Y.parquet` — per-spot hourly ECMWF wind (fun_days gate)
- `.csc_data/fun_days/buoy=<id>/year=Y.parquet` — observed fun+ ledger, one row per day
- `.csc2_data/forecasts/model={EURO,GFS}/buoy=<id>/year=Y/month=M/cycle=*.parquet` — forecast shards
- `.csc2_data/fields/{gfs,ecmwf,gfs_msl}/<year>/<run>.npz` — CSC2's per-run field store
- `.csc2_data/cache/` — rebuildable: the array store, per-buoy frames, training tables
- `.csc2_data/latest/` — what `/csc` draws (`<buoy>.json`, `verification.json`, `state.json`), written by `csc2.cycle`
- `.csc2_data/predictions/<year>/<cycle>.parquet` — every CSC2 forecast issued
- `.csc2_models/ne/<name>/` — CSC2 models (`ne/current.json` names the one in service); `east/`, `west/` hold the pre-3.2 generations
- `.gland_data/euro_archive.json` — /gland rolling EURO archive

