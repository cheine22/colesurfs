# CLAUDE.md — colesurfs

Guidance for Claude when editing this repo. Everything here describes the
code as it is; the historical record is `README.md` § Changelog.

## What this is

Single-page Flask app (v3.2.0; `app.VERSION` is the one place the version
is set, every page reads it) that aggregates surf-forecast data — NOAA
NDBC buoys, NOAA CO-OPS tides, Copernicus Marine / Open-Meteo wave models —
and renders it as a swell table synced to a wind map whose field comes
straight from the GFS and ECMWF IFS GRIB grids; the table's spot winds are
that same field read at each spot. No
build step and no bundler: `templates/index.html` inlines all of the
dashboard's JS and CSS in one file, but for what it shares with
`/weather`: the menus (`templates/_menus.html`) and the buoys' swell arrows
(`templates/_swell_marks.html`), two Jinja partials.

Alongside the dashboard, `csc2/` is CSC2 (rebuilt in v3.2.0): a model of what
two buoys, NY Harbor Entrance (44065) and Block Island Sound (44097), will
report as their primary swell, every 3 h to 10 days, with the chance each
hour lands within ±0.75 s and ±1.5 ft. It reads every EURO and GFS run in
full (each wave system, the wind, the storm behind the swell) and a chain of
15 context buoys. `/csc` is its forecast page and `/csc-model` its methods
paper (`docs/csc2-methods.md`, rendered). Models live in `.csc2_models/ne/`;
a job writes the forecast to `.csc2_data/latest/` and the page only reads
it. The dashboard itself only links to `/csc` — there is no CSC2 toggle on
the main table.

`/socal` (v3.1) is the same dashboard template for Southern California: the
regions with `coast: west` in `regions.yaml`, in Pacific time. The data routes
take `?coast=west`; without it they serve the east exactly as before (the
coast-aware fetchers get no `coast` keyword then, so the east's cache keys are
unchanged). Everything not coast-aware — fun+ days, widgets, the reviewer,
CSC2, `/api/conditions_at` — reads `config.SPOTS` / `WIND_SPOTS`, the east's.
In the page, wall-clock keys go through `keyMs` / `msKey` / `tzParts` (the
coast's zone), never the browser's local `Date`.

Other pages: `/weather` (weather mode, v3.0: clouds, precipitation and
temperature in one view for eight fixed locations; see `docs/weather.md`), `/review` (Conditions Reviewer), `/seasons` (Seasonal
Analysis), `/gland` (+ `/gland/tuner`), `/tuner`, `/csc-model`,
`/palette-preview`. The iOS widgets are served from `/widget/*` and
`/api/widget*`.

## Conventions

- No build step — `index.html` inlines all JS/CSS. Do not introduce a
  framework or bundler. The exceptions are two partials both pages include,
  so the two cannot drift: `templates/_menus.html` (the markup and script of
  the menus both modes show) and `templates/_swell_marks.html` (the swell
  arrows, their labels and the category rule both maps draw buoys with).
- No comments unless the *why* is non-obvious. Existing comments are terse
  and justified; match that tone.
- Prefer editing files in place over introducing new modules.
- Python style: follow whatever the file already uses.
- **Dashboard / CSC2 identity**: every logged swell shard
  (`.csc2_data/forecasts/`) must match the dashboard byte-for-byte for the
  same (buoy, valid_utc, model) tuple, so it passes through `waves_cmems` /
  `waves` exactly the way the live dashboard does.
  `raw_rows_to_hourly_records` in `waves_cmems.py` is the canonical entry
  point for historical EURO sources; `waves.py` `_build_components` is the
  canonical processor for GFS. The EURO and GFS lines on `/csc`, and the
  "EURO" and "GFS" every CSC2 score is compared with, are those shards. If
  one disagrees with a dashboard cell for the same hour/buoy, something is
  wrong — not a model difference. CSC2's own inputs beyond them (GFS-Wave's
  Atlantic grid, wind, pressure: `csc2/fields.py`) are read from the models'
  GRIB files, with the same rule applied to partitions (5 s floor, ranked by
  H²·T with the wind sea competing): `csc2.features.gfs_systems`.
- **Energy is H²·T everywhere.** Never reintroduce H·T² on any side. The
  two exceptions are display-only, Cole's choice, and rank, rate and train
  nothing: /socal's equal-weight secondary check (`_buildSwellInner`,
  `.sw-eq`, v3.1.8) and the buoy modal's two charts with its "Max single
  swell" (`_t2h`, v3.1.17).
- **The widget mockups are the spec.** `widget_live_render.html` is
  direction B of `development-assets/design-demo/widget-glass.html` (the
  round-2 sea glass; the page also holds the A chart-glass and C wind-glass
  directions and the panel's `?variant=` stylesheets, none shipped);
  `widget_render.html` keeps the Fun+ Days widget's tinted design, whose
  CSS now lives in the template alone; `widget_combo_render.html`
  (`nyc-ipad-mini`) is direction A of
  `development-assets/design-demo/widget-ipad.html`. Change the mockup and
  the template together. Widget tiles stay ≤ 290 px a side.
- Buoys in user-facing output use the location label ("NY Harbor
  Entrance"), with the station number in parentheses only for
  disambiguation. Model-vs-model comparisons show the dashboard quantity —
  primary-swell Hs/Tp/Dp — never combined sea.
- Model-publication facts live in `config.py` (`MODEL_UPDATE_HOURS_UTC`,
  `WIND_UPDATE_HOURS_UTC`); the page's run badge reads the true run.
- Keep `README.md`, this file and `interface-guide.png` in step with
  visible changes; append the version to README's Changelog rather than
  rewriting history.

## Launchd jobs on the production Mac mini

Changes are made on the Mac mini and pushed to `main`; the laptop is kept
for edge cases and runs none of these jobs.
Production runs as user-agent plists at `~/Library/LaunchAgents/` — full
setup/troubleshooting detail in the private `hosting.md`:

- `com.colesurfs.server` — Flask + Waitress on :5151 (log `/tmp/colesurfs.log`)
- `com.colesurfs.autopull` — `autopull.sh` every 90 s, a stub for the
  machine's own pull script: a push to `main` always goes live. Local edits
  in its way are saved under `refs/autopull/`, merged when they fit and set
  aside when they don't; it logs only pulls and problems (`MERGED`,
  `SET ASIDE`, `WAIT`, `FAIL`). The
  server then restarts itself onto the new commit (`app.py` § Self-restart).
  Anything committed to `main` is live about 2–4 minutes later — never commit
  or push unless asked.
  - **How:** the server polls HEAD every 30 s. A new commit that has held for
    one poll, with no git operation open and at least 120 s of uptime, is
    preflighted in a separate process and then re-exec'd in place. The PID
    does not change, so launchd and the watchdog see nothing.
  - **Preflight:** imports `app` and the modules in `_PREFLIGHT_IMPORTS`
    (those a route imports only when called), compiles every template and
    renders the pages in `_PREFLIGHT_PAGES` offline. A commit that fails is not served:
    the old code keeps running, `/api/status` shows
    `build.autorestart: "rejected:<hash>"`, and it is re-tried hourly or when
    HEAD moves. Add a new page route to `_PREFLIGHT_PAGES`.
  - **Not covered:** `/api/*` and widget routes, page JavaScript, and the
    `__main__` block. Keep `__main__` small. After a self-restart an error
    there is logged and the server carries on, re-trying `serve()` every
    60 s; the PID stays, so the watchdog does not alert on it.
  - **Where it runs:** only under `python app.py` on port 5151 without
    `COLESURFS_DEBUG=1`. `COLESURFS_AUTORESTART=0` turns it off;
    `COLESURFS_AUTORESTART=1` turns it on at another port.
    `colesurfs-dev-quiet` imports `app` and never runs it; `colesurfs-dev`
    (:5252) does not run it either.
  - **Checking a deploy:**
    `curl -s https://surfreport.coleheine.com/api/status | jq .build`.
    `commit` should be the pushed short hash and `started` later than the
    push. An unchanged `commit` with `"on"` means the pull has not landed.
    The log (`/tmp/colesurfs.log`) carries `[autorestart]` lines.
  - **Still manual:** uncommitted edits on the mini need
    `launchctl kickstart -k gui/$(id -u)/com.colesurfs.server`. Never
    `sys.exit` or kill the server to deploy.
  - **Don't add import-time side effects** (threads, network, writes) to
    `app.py` or the modules it imports: the preflight imports the tree while
    production is serving.
- `com.cloudflare.cloudflared` — the tunnel `cphwebserver_tunnel`, shared by every public site on the mini (`surfreport.coleheine.com` and the others)
- `com.colesurfs.csc2-logger` — swell-shard logger @ 3 AM + 3 PM ET (eight buoys, every region)
- `com.colesurfs.csc2-obs` — buoy-reading logger every 30 min
- `com.colesurfs.csc2-eval` — CSC2's forecast cycle (`python -m csc2.eval_live`
  → `csc2.cycle`) @ 5:00 AM, 6:30 AM, 5:30 PM and 7:00 PM local: ingest the
  newest cycle, forecast, write `.csc2_data/latest/`, re-score the kept
  forecasts. It exits non-zero (and the watchdog alerts) only once the
  page's forecast is 40 h old.
- `com.colesurfs.csc2-retrain` — monthly retrain, the 1st at 4 AM
  (`python -m csc2.train`; see CSC2, `docs/csc2.md`)
- `com.colesurfs.fun-days` — observed fun+ ledger, daily 04:20 local
- `com.colesurfs.gland-euro` — /gland EURO archive top-up every 6 h
  (`python -m gland_euro_archive`)

To reload any service after a code change:
`launchctl kickstart -k gui/$(id -u)/<label>`. `com.colesurfs.server` needs
this only for uncommitted edits; a commit on `main` restarts it by itself.

### Interpreter, working tree and tests

- Every Python job above is `bash -lc` → `conda activate colesurfs` →
  `python …` with `CONDA_BASE=/opt/homebrew/Caskroom/miniconda/base`, so the
  interpreter is
  `/opt/homebrew/Caskroom/miniconda/base/envs/colesurfs/bin/python` (3.11;
  the running server's executable, and the path `.claude/launch.json` uses).
  Bare `python3` here is the miniconda base (3.13) with none of the app's
  dependencies — no Flask, Waitress, PyYAML, eccodes or pytest — so run
  scripts and the golden tests (`development-assets/tests`) with the env
  interpreter.
- `com.colesurfs.server` runs `python app.py` from this working tree
  (`WorkingDirectory` and `COLE_SURFS_DIR` both point here), so a kickstart
  serves whatever is on disk, committed or not.
- **Develop in a separate clone, not the served tree.** A self-restart
  re-execs whatever is checked out in the served tree, uncommitted edits
  included, and the server reads its templates from that tree's files (each
  one on first use after a start), so work in progress there can go live
  with the next commit's restart. Change and test in another clone on the
  mini, and reach the served tree only through `main`.

### Dev servers (`.claude/launch.json`, gitignored; as of 2026-11-23, checked 2026-12-14)

- `colesurfs-dev` — :5252, `COLESURFS_PORT=5252 … python app.py`: the full
  app, its own cache warmer and wind-field updater included. Does not set
  `COLESURFS_DEBUG`.
- `colesurfs-dev-quiet` — also :5252 (only one of the two can run), and the
  only config that sets `COLESURFS_DEBUG=1` (templates auto-reload; Python
  edits still need the dev server restarted). It serves `app` through
  Waitress on 127.0.0.1 directly, so the `__main__` block never runs: no
  cache warmer, no `bathy.prewarm_async()`, no `wind_field.start_updater()`
  or `weather_field.start_updater()`.
- `design-demo` — static `http.server` on :5353 over
  `development-assets/design-demo`.
- `colesurfs` — not a server: tails `/tmp/colesurfs.log` with the preview on
  production's :5151.

A dev instance started from the served checkout shares `.cache/` with
production (one started from a separate clone has its own `.cache/` beside
it): `cache.py` anchors the directory to its own location, and the wind-field run
store (`.cache/wind_field/`), basemap tiles (`.cache/bathy_tiles/`), widget
PNGs (`.cache/widget_png/`) and `lkg_forecast.json` all live under it. Stop
the dev server when done. `POST /api/refresh` (→ `cache.clear_all()`) from a
dev instance, or `clear_all()` from a scratch script that imports the live
modules, deletes the on-disk entries production restores at boot; merely
importing `cache` prunes the expired ones.

### Consumers and monitors outside the repo (checked 2026-11-23)

Their file locations on the mini are in the private hosting docs, not here
(this repo is public).

- `com.cole.surprise-waves` — every 30 min runs the surprise-waves script
  (outside the repo) in the `colesurfs` env. It GETs
  `http://localhost:5151/api/buoy_historical_context?station_id=<id>&days=1`
  and reads `records[].timestamp` / `observed_cat`; imports `swell_rules`
  and `csc2.schema` (`FORECASTS_DIR`, `buoy_meta`) from this checkout; reads
  the `.csc2_data/forecasts/` cycle shards (`valid_utc`, and for `sw1` and
  `sw2` the `_height_ft`, `_period_s` and `_type` columns), rating each model
  hour as `_rated_hp` does: first swell partition, wind sea alone is FLAT.
  Change that payload, those names, the shard layout or the rating rule and
  the alert must change with it.
- A private session log (outside the repo, its own launchd jobs and port)
  GETs `http://127.0.0.1:5151/api/conditions_at` for each logged session and
  `/api/review?start&end` for the ledger rows it scores against. It reads
  `swell.primary` / `secondary` (with its own `category`) / `peak` / `peak_ground` / `category` / `scale`, `wind`
  (`speed_mph`, `gust_mph`, `direction_deg`, `rating`, `hours`), `tide`
  (`start_ft`, `mid_ft`, `end_ft`, `stage`, `pct`, `events`), `day`,
  `windows` (each window's `category`, `h_ft`, `p_s`, `d_deg`, `h2_ft`,
  `p2_s`, `d2_deg`, `category2`, `wind_ok`), `best_window`, `session_windows`, `caught_fun_window`, `buoy`
  and `complete`. Rename or reshape any of those and it must change with
  them; `/review`'s ledger columns likewise. The route answers three calls at
  a time and 503s the rest (`Retry-After: 5`). It also GETs
  `/api/buoy_readings` (`buoy`, `buoy_fallback`, `start`, `end`, `tz`: whole
  local days; same three slots) for its buoy viewer: `days[]` `date` /
  `start` / `end` / `buoy` and `readings[]` `t` (epoch) / `h` / `p` / `d` /
  `h2` / `p2` / `d2` / `category` / `category2`. Its forecast page also GETs
  `/api/forecast/GFS` and `/api/forecast/EURO` (per buoy name: `time`, and
  `components[]` `type` / `height_ft` / `period_s` / `direction_deg`, else
  `wave_height_ft` / `wave_period_s` / `wave_direction_deg`), `/api/config`
  (`spots[]` `name` / `buoy_id` / `lat` / `lon`, `swell_bands`,
  `swell_categories[].name`) and `/api/sun`, and reads the
  `.csc2_data/forecasts/` cycle shards read only
  (`model=*/buoy=*/year=*/month=*/cycle=*.parquet`: `valid_utc`, and for
  `sw1` and `sw2` the `_height_ft`, `_period_s`, `_direction_deg` and
  `_type` columns), rating each hour as `_rated_hp` does. Change those, the
  shard layout or the rating rule and it must change with them.
- `com.cole.launchd-watchdog` — every 5 min reads `launchctl list` by label:
  `com.colesurfs.server` must have a PID; `com.colesurfs.autopull`,
  `csc2-logger`, `csc2-obs`, `csc2-eval` and `csc2-retrain` must be loaded
  with last exit status 0. A new failure sends a Pushover alert, so a
  renamed or unloaded label, or a job that exits non-zero, raises one.
  `com.colesurfs.fun-days` and `com.colesurfs.gland-euro` are not on its
  lists.
- `com.cole.pushover-notify` — fires when its alert file (outside the repo)
  changes and sends it. Reads nothing from colesurfs; it is the delivery leg
  of the surprise-waves alert.
- Obsidian `site-ops` plugin (outside the repo) —
  GETs `http://127.0.0.1:5151/api/buoys` and reads each buoy's
  `components[0..1]`, `wave_height_ft`, `wave_period_s`, `water_temp_c` and
  `timestamp`; probes `:5151/` and `surfreport.coleheine.com`; lists the
  server, autopull and four csc2 jobs by label with their logs under
  `.csc2_data/logs/`; tails `/tmp/colesurfs.log`.

## Pitfalls — don't re-propose

- **Never fetch upstream inside a page request without a bound.** Every page
  shares Waitress's 16 threads: a request that waits on NOAA, Copernicus or
  any slow source holds one, and a burst (a map view fires ~40 tile requests
  at once) stops the whole site. Missing basemap tiles render on bathy's pool
  and answer 503 (2026-12-16 outage, `docs/map.md`); the page's EURO request
  waits at most `REFRESH_WAIT_S` even when nothing is cached.

- **Nothing a visitor chooses may grow the server without a bound** (the
  v3.1.16 audit):
  - A `ttl_cache` fetcher whose arguments come from the query string (a
    date range, a day count) takes `max_entries`; `cache.py` sweeps expired
    entries from memory and disk every 5 minutes.
  - A widget picture not drawn yet needs a place in the render budget
    (`_widget_may_render`: 12 a minute, 8 per address; a failed render waits
    a minute); past it the route answers 503 at once and the widget keeps
    its last tiles. Never make a request wait on `_widget_render_lock`
    without it. `/widget/*.png` has its own 240/min limit per address.
  - `/api/review` computes two ranges it doesn't hold at a time and 503s
    the rest (`Retry-After: 5`).
  - `POST /api/refresh` answers this machine only (`_loopback_caller`).
- **A tuner save comes from the tuner's own page, as JSON, and is checked
  before it replaces a scheme** (`_restrict_tuner`, `_own_page_write`): any
  page open in a browser on the mini or the home network can post a form to
  it. Both saves write, reload and rate a few swells, and put the old file
  back if that fails. G-Land's `category` must be one of
  `GLAND_CATEGORIES`.
- **A page's inline JSON goes through `_inline_json`** (`{{ inline_config |
  safe }}`), never bare `json.dumps`: it escapes `<`, `>` and `&` so a value
  can't close the script element.
- **The CDN files carry `integrity` hashes** (Leaflet, leaflet-rotate, in
  `index.html`, `weather.html`, `gland.html`). Change a version and its
  hash together in all three.
- **This repo is public: the private session log is never named here**, in
  code, comments or docs.
- **Pages carry a weak `ETag`** (`_page_etag`) and answer a matching
  `If-None-Match` with a 304, on the machine and the home network only.
  Through Cloudflare the tag never arrives: Web Analytics (on for the
  zone) adds its beacon to every page, and a page Cloudflare has rewritten
  loses its tag. A Configuration Rule turning Email Obfuscation, Automatic
  HTTPS Rewrites and Server-side Excludes off for this host changed
  nothing (tried 2026-12-20, then removed). Public 304s would take
  analytics off this host, or the beacon placed in the templates by hand
  with automatic injection off: not done, and not worth re-trying without
  that decision.

- **Never hard-code the tile style in the page.** It comes from
  `/api/config` `tile_style` (= `bathy.STYLE`); a stale literal 404s every
  tile after a bump. Bump `STYLE` for any palette / ramp / mask / line change.
- **Never reintroduce a period cutoff BEFORE spectral partitioning.** A
  pre-cut deletes 5–6 s primaries outright (the standard summer SE windswell
  at NY Harbor Entrance) and promotes a long-period remnant (0.9 ft @ 9.3 s
  where Surfline read 2.2 ft @ 6 s). Partition the whole spectrum, then
  filter at `MIN_SWELL_PERIOD_S`.
- **Direction gates for wind sea were simulated and rejected.** A
  shore-normal cone is a no-op for regions with east/north-facing spots and
  blocks a due-E gale sea at NY Harbor Entrance; a swell-coherence gate lets
  a 0.2 ft trace partition veto an 8 ft sea. Don't re-propose them without
  new evidence.
- **The GFS combined-sea fallback must stay removed.** Open-Meteo serves
  GFS-Wave partitions for the full 10 days (the archive's null-sw1 share is a
  flat 4–5 % at every lead) and never provides `wave_peak_period` for GFS,
  so a synthesized primary is always at the mean period and only ever
  touches hours where every swell partition is 0 m — which it drew as a FUN
  "primary swell". Those hours are pure wind sea, which the wind-sea ranking
  (`docs/csc2.md` § Wind sea is a ranked candidate)
  now shows honestly; both models are honest-empty otherwise.
- **Don't seed the observed fun+ ledger from model swell.** Its whole point
  is that it is observed.
- **EURO cycles are labelled from the data**, never from the capture clock —
  the clock rule put every live EURO cycle 12 h late and understated lead
  hours on half the archive. Retrain after any relabel.
- **The run stamp is read from the data too**, never the clock: each forecast
  list's first record carries `run` (`waves_cmems._run_tag`,
  `waves._served_run`), read by `wave_common.shown_run` and the page's
  `_shownRun`. An unknown EURO hour is left out, not guessed.
- **Open-Meteo dense grids blow the quota.** The map's wind comes from the
  GRIB sources (`wind_field.py`); never add Open-Meteo grid fetches
  (`fetch_wind_grid`, `/api/wind_forecast` and `config.GRID_*` are gone,
  and so are `WIND_BANDS`, the pill legend, `windCurrent` / `windForecast` /
  `windByTime` and the IDW spot particles). `/api/wind` serves spot winds
  only, and the dashboard no longer calls it: it rendered nothing from it,
  and a slow fallback behind Open-Meteo 429s timed the page out into a
  false PARTIAL DATA OUTAGE modal.
- **Don't put the table's wind back on Open-Meteo point forecasts, and never
  fall back across models.** v2.0 read the cells from Open-Meteo while the
  map drew the GRIB field: Open-Meteo snaps a beach to its nearest LAND cell
  (and GFS-seamless is a different grid), so cells disagreed with the colour
  under the dot by up to 2×, and when the `models=` request failed the
  fetcher silently served Open-Meteo's default blend as "EURO" — the EURO
  column was GFS wind for hours at a time. The cells are now
  `wind_field.sample()` of the map's series; Open-Meteo is only for history
  older than the store and only ever the same model. The wind-rating
  thresholds (`wind-categorization-scheme.toml`) were tuned on the land-cell
  values, so coastal spots now rate a step windier on sea breezes — retune
  there, not by changing the source. The observed fun+ ledger's archive
  (`fun_days.py`, Open-Meteo historical `ecmwf_ifs`) still holds land-cell
  winds; the live tail it overlays from the dashboard payload is now the
  GRIB read — a known seam.
- **Don't re-add edge / browser caching of `/api/*`** without solving the
  2–3-reload staleness it causes (see Data & caching, `docs/data-caching.md`).
- **`_add_cache_headers` must not touch `/tiles/`** — misses are
  `no-store`, hits immutable; an edge-cached 404 would blank a tile for a
  year.
- **`.csc2_models` archives go in `_pre-*` directories**, never deleted.
  The model in service is the one `.csc2_models/ne/current.json` names;
  the pre-3.2 generations are under `east/_pre-3.2/` and `west/_pre-3.2/`.
- **`/csc` computes nothing and fetches nothing.** `/api/csc2/forecast` and
  `/api/csc2/summary` read files the cycle job and the trainer wrote
  (`csc2/report.py`, re-read on change). Don't move a model run, a table
  build or an upstream fetch into a request.
- **CSC2 is scored by blocks of valid time, never by rows**
  (`csc2.model.cross_fit`, 3-day embargo). Neighbouring hours and cycles
  describe the same waves; a random split reads as a large gain that is
  not there. Its comparison is always EURO's and GFS's primary swell as the
  dashboard shows them, on the tolerance of ±0.75 s and ±1.5 ft.
- **Every CSC2 input must be in hand when its cycle is issued**: the cycle's
  own runs, older runs, and buoy readings to C+6 h (`features.CUTOFF_STEP`).
  A feature that looks at a reading after that, or at a later run, is a leak.
- **CSC2's sample points are fixed per model version** (`csc2/nodes.py`):
  the store's files are laid out by that list and features are named after
  it. Adding or moving a point means re-ingesting the field store and
  retraining.
- **`overflow-x` stays on `html`** on the review/seasons pages; on `body` it
  breaks the sticky header. `th.th-spot` stays `position: sticky`.
- **The installed web app's layout must not change** when fixing Safari-tab
  issues — gate on `display-mode: browser`. The phone's `.content` is
  pinned by its edges (`position: fixed`, `top` / `bottom`), not sized
  from `vh` or `svh`. The phone map's height in a browser tab IS the
  `100svh` / `100vh` calc (the owner's size: don't replace it with a
  percentage); the other mode's frame has no such units, so the window
  measures its own map box and hands the frame the pixels (`ModePeer.size`
  → `--peer-map`, read by `html.embed .map-section`).
- **`/gland` keeps its own offshore node, its own thresholds, exact degrees,
  swell-only EURO and server-side section scoring** (see G-Land landmarks,
  `docs/gland.md`).
  Its upstream translation never takes model input.
- **AWS GFS backfill rows are stamped in New York local**, not UTC strings;
  a UTC string there shifts every row 4–5 h.
- **Don't use `DEM_all`** for bathymetry; it is coastal-only and wrong at
  zoom ≤ 6.
- **`/weather` reads the dashboard's stylesheet out of `templates/index.html`** and carries a verbatim copy of `WindField` / `WindRenderer` (and its own copy of the dashboard's tile retries and prefetch, `tileRetries` / `pfPump` against `_tileRetries` / `_prefetchPump`: the same backoff and pause). A change to the dashboard's table, footer or phone CSS, or to its particle code, must be checked (and for the JS, copied) there. The menus are not copied: both pages include `templates/_menus.html`, and the menus' CSS is in `index.html`'s stylesheet, so it reaches `/weather` the same way.
- **The two templates also share these; change both together** (`docs/weather.md` § Switching modes):
  - `ModePeer` is one block, identical in both. The page that was opened loads the other mode in `iframe.mode-peer` over itself (`/weather?embed=1` or `/?embed=1`), and a mode link then only shows or hides that frame (`ModePeer.go()`); nothing navigates. Each page hands it hooks: `_modeCarry` / `_modeEnter` on the dashboard (`_armModePeer`, from `_loader.finish`), `modeCarry` / `modeEnter` on `/weather` (at the end of `boot()`). Run on the production Mac mini (2026-12-14, Chrome): in place on localhost and the public URL, model, time and map view carried both ways, 16–79 ms of script a switch. Not on a real iPhone or in Safari.
  - The hidden side sets `window.__csHidden`, and `WindRenderer._start` refuses to run while it is set; keep that test in both copies of `WindRenderer`. An embedded page's head script adds `<base target="_top">`, so its ordinary links open in the window.
  - The state handed over in place is an object: `model`, `res`, `t`, `at`, `theme`, and `view` (the map's centre, zoom and bearing, applied by `_modeView` on the dashboard and `modeView` on `/weather`, one function kept identical in both). `t` is Eastern wall clock read as UTC ms (`_wallMs` / `WX.wallMs`), never an epoch. On the dashboard `_modeEnter` lands the carried time before the model and resolution switches, because those rebuilds keep the time in hand; `/weather`'s `modeEnter` sets its state first and lands the time last (`landTime`).
  - Before the frame is ready a mode link navigates as it did: the click handler on each page writes `sessionStorage.cs_mode_carry` (`model`, `res`, `t`, `at`; no `theme` or `view`), the other page reads it once, and the link goes through `location.replace` (on the top window when the page is embedded).
  - `weatherRestView()` is `/weather`'s alone (the dashboard's unused copy is gone), and its phone branch repeats the dashboard's `MAP_CENTER_MOBILE` / `MAP_ZOOM_MOBILE`. It sets `/weather`'s first view and its RECENTER; after a switch in place the map's centre and zoom follow the visitor, on every screen size.
  - The snapshot `cs_snapshot_v1` is the dashboard's alone (`_saveSnapshot`, for reloads). `/weather`'s `warmDashboard` and the dashboard's `_armWeatherWarm` / `_warmWeather` are gone; the frame replaces both. Don't bring them back.
  - The view-transition names (`cs-header`, `cs-controls`, `cs-map`, `cs-slider`, `cs-mobbar`, `cs-footer`) are set only under `html.vt`: a name makes a stacking context, and the map holds Leaflet's z-indexed panes. They apply to the navigation a mode link falls back to.
  - `<i id="boot-end">` stays after the last script on both pages; it is the `rel=expect` target that holds the first paint.
  - Each page's head script sets the saved theme before first paint. The dashboard's § 23 reads `data-theme` back from it and must not resolve the theme again.
  - The menus are shared through one file, not two copies: `templates/_menus.html` (`{% set mode = 'surf' %}{% include '_menus.html' %}` on the dashboard, `mode = 'weather'` on `/weather`) holds MORE, site info, the legend and the iOS widget notes, with `Menus` and `installSwipeDown`. `mode` switches only the page's own tiles (SIDE BY SIDE and SHOW HISTORICAL DATA on SURF, the theme button's id) and the legend's key. Don't put a menu's markup or script back in either template. Checked on the production Mac mini (2026-12-14, Chrome at 1440 and 375 px): MORE as a popover and as a bottom sheet, the legend pop-out. Not on a real iPhone or in Safari.
- **Every sky colour on `/weather` comes from `WX.sky(cloud, elevation)`** and every sun position from `WX.sun` / `WX.elev`, for the map and the table alike. Don't add a second ramp or a second solar function.
- **`/weather` has one precipitation style and one view.** The map always paints the sky under broken cloud with precipitation over it by rate and type; the style is the `WET` constant, read through `WX.ps()` / `WX.psP()` by everything that paints precipitation. The temporary style switch (`WX.pstyles`, `?pstyle=`, `localStorage['wx-pstyle']`, the PRECIP COLOURS (PREVIEW) row) and the PRECIP / CLOUDS views (`?view=`, `localStorage['wx-view']`, `body.dataset.view`) are gone; don't bring either back.
- **The two modes are SURF and WEATHER, in that order.** Desktop and iPad: a switch at the far LEFT of the controls bar, ahead of EURO / GFS, with the Conditions Reviewer link at the far right, on both pages. Phones: two glyph buttons at the far left of the bottom bar, EURO / GFS on the centre line, MORE at the right, as three segmented controls of one height. The footer carries the run stamps and MORE. The phone bar has no BUOY or 1hr / 3hr buttons; hourly / 3-hour is in the More modal there. Change the switch on both pages.
- **The wide 1° grid is for the zoomed-out map only** (`wind_field.W_*`, `weather_field`'s `w_` planes; `docs/map.md` § The wide grid). Its points are points of the model's 0.25° grid, so it agrees with the envelope where the envelope is painted over it; keep that. GFS takes it from NCEP's 1° files on the 3-hourly steps only (`_gfs_wide`, `_wide_due`), ECMWF from every fourth point of the global field it already downloads; never ask the 0.25° NOMADS filter for the wide box (269 KB a step for wind and 625 KB for weather, against 17 and 42 KB). `wok` is per step and false by design on GFS's other steps. `sample()`, the table, the ratings and the widgets never read it, and the page fetches it only once the map's bounds reach past the envelope (`needWide`). `bathy.ZMIN`, both maps' `minZoom` and both tile prefetchers' lower bound are 4; change them together. Past `bathy.WIDE_ZMAX` (7) tiles exist only inside the original envelope. On the production Mac mini since 2026-12-14; the updaters backfilled it into the runs stored before then within about ten minutes of the restart.
- **Don't launch a CSC2 logger under the label `csc2-log`** — launchd's
  state for it is poisoned on this Mac.
- **Pillow is not a dependency**; don't add it for PNG/TIFF work (own
  readers exist in `bathy.py` and `app.py`).
- **The More modal is the only home for theme / side-by-side / history
  toggles** (and, on phones, the hourly / 3-hour switch) — the footer carries
  the signature with the version beside it, the run stamps and `MORE`,
  nothing else. MORE is the same menu on both pages
  (`templates/_menus.html`); a tile is relabelled with `Menus.label(btn,
  text)`, never `textContent`, which would drop its glyph slot. The key,
  the colour legends and the data provenance are in the legend pop-out (a
  tap on the map's legend, MORE → LEGEND beside SITE INFO, or the link in
  site info), not in MORE or site info themselves. On SURF its swell
  categories link to the swell ratings pop-up (`#ratings-modal-overlay`):
  the categorization matrix drawn by `drawRatingMatrix` (`_menus.html`,
  kept identical in Cole's session log) through `swellCategoryOf`, so it is
  always the live rule. The map's legend must keep
  `pointer-events: auto`: with `none` the tap falls through to the map.
  There is no "Refresh model now"
  button on either page; `refreshAll` and `/weather`'s `reload` serve the
  automatic refreshes only.
- **A page load fetches nothing twice; keep it so** (`docs/dashboard-landmarks.md` § What a load fetches, `docs/data-caching.md`):
  - `/api/forecast/<model>` goes through `sharedJson` on both pages, so the dashboard and `/weather`'s buoys share one download. Don't fetch it with a bare `fetch`, and never modify the object it returns: the other mode holds the same one.
  - `init()` sets `cs_show_history` to `'0'` before `loadAll()`. Reset after it, the flip re-fetched both models' spot winds and rebuilt the table twice on every visit.
  - History's buoy context loads on intent (`_historyIntent`), not on idle after every load.
  - On a return to the foreground the hidden mode refreshes 4 s after the one on screen (`_softRefreshSoon`, `softRefreshSoon`).
  - Measured in the local preview (2026-12-13). On the production Mac mini (2026-12-14) a dashboard visit asked for each forecast and each model's spot winds once, and the WEATHER frame for neither.
- **`installSwipeDown` is bound to the sheet it moves**, never to the
  table's host or another scrolling ancestor: its `touchmove` listener is
  non-passive, and on `/weather`'s table host it made every scroll wait on
  script.
- **Tide corrections are fixed constants** calibrated once (2026-04-01)
  against Surfline; the known limitation stands.

## Repository map (one line per file)

- `app.py` — Flask routes (`grep @app.route`), cache headers, rate limits, cache warmer, `/api/config`, the self-restart watcher and `/api/status` build stamp.
- `buoy.py` — NDBC fetch and spectral swell decomposition (whole-spectrum partition, top 2 by H²·T).
- `waves.py` — Open-Meteo GFS-Wave partitions; `_build_components` is the canonical GFS processor.
- `waves_cmems.py` — Copernicus Marine EURO fetch; `raw_rows_to_hourly_records` is the canonical historical entry point.
- `wave_common.py` — shared record schema, `MIN_SWELL_PERIOD_S`, `rank_with_wind_sea`.
- `wind.py` — per-spot winds sampled from the map's series; Open-Meteo for older history; widget weather.
- `wind_field.py` — the map's gridded wind, read from GFS and ECMWF IFS GRIB: the 0.25° envelope, the west coast's 0.25° box (`/socal`), and a wide 1° grid for the zoomed-out map.
- `bathy.py` — self-rendered basemap and coastline tiles; `STYLE` versions them; a wider envelope up to zoom 7, prewarmed under the fields' wide box.
- `tide.py` — CO-OPS harmonic tide predictions with per-spot Surfline offsets.
- `sun.py` — sunrise/sunset computed locally (astral); `compute_twilight` adds nautical first / last light for `/weather`.
- `weather_field.py` — `/weather`'s cloud, precipitation, temperature and pressure fields from the same GRIB files, on both of `wind_field`'s grids; the eight pins (`LOCATIONS`); own store under `.cache/weather_field/`.
- `templates/weather.html` — weather mode: the dashboard's stylesheet inlined by the route, its own copy of `WindField` / `WindRenderer` and of `ModePeer`; includes `_menus.html`.
- `templates/_swell_marks.html` — what both maps draw at a buoy: `drawSwellArrows`, `swellArrowsOf`, the label placer, `swellCategoryOf`, `_displayComps` (all pure), and `sharedJson`, through which both pages fetch the forecast. Included by both pages.
- `cache.py` — TTL cache with disk write-through to `.cache/`, single-flight locks, run-aware refresh.
- `config.py` — loads `regions.yaml` (per coast: `COASTS`; `SPOTS` etc. are the east's); palette, model ids, unit helpers, model-update hours.
- `regions.yaml` — single source of truth for regions, buoys and spots.
- `swell_rules.py` + `swell-categorization-scheme.toml` — swell → category thresholds and colours.
- `wind_rules.py` + `wind-categorization-scheme.toml` — wind → rating thresholds (sustained only).
- `fun_days.py` — the observed fun+ ledger behind `/api/fun_days`, `/review` and `/seasons`.
- `conditions_at.py` — `/api/conditions_at` and `/api/buoy_readings` (loopback only): observed swell, wind, tide and the day's fun+ windows at a point and time, and a buoy's archived readings over a run of days, for local tools.
- `gland.py` + `templates/gland.html` — the `/gland` page (Grajagan), on its own data sources.
- `gland-swell-categorization.toml` + `templates/gland-tuner.html` — G-Land's own thresholds and their tuner.
- `gland_euro_archive.py` — rolling 14-day EURO archive for `/gland` history (`.gland_data/`).
- `csc2/` — the CSC2 package: nodes, loggers, backfills, the field store and its arrays, features, the three-stage model, train, the forecast cycle, report, progress.
- `templates/index.html` — the dashboard: all JS and CSS inline, in numbered script sections; `ModePeer` keeps the other mode loaded in a frame; includes `_menus.html`.
- `templates/_menus.html` — Jinja partial both pages include: MORE, site info, the legend and the iOS widget notes, with `Menus` and `installSwipeDown`; its CSS is in `index.html`.
- `templates/review.html`, `templates/seasons.html` — Conditions Reviewer and Seasonal Analysis pages.
- `templates/csc.html`, `templates/csc-model.html` — CSC2's forecast page; its methods paper (renders `docs/csc2-methods.md`).
- `templates/tuner.html`, `templates/palette-preview.html` — threshold editor; static palette comparison.
- `templates/widget_render.html`, `templates/widget_live_render.html`, `templates/widget_combo_render.html` — the widgets' designs, rendered to PNG.
- `widget/colesurfs.js` — the Scriptable script for the iOS widgets, served `no-store`.
- `favicon.svg`, `favicon-{16,32,192}.png`, `apple-touch-icon*.png` — the liquid-glass icon set.
- `interface-guide.png` — annotated production screenshot; regenerate after any visible UI change.
- `development-assets/` — dev-only, gitignored: golden tests, design mockups, doc sources, old icons.
- `purgatory/`, `_hold/` — shelved loading-screen work; staging for files awaiting manual review.
- `hosting.md` — deployment specifics; local-only and gitignored.
- `requirements.txt` — dependencies; Pillow is deliberately not one.
- `autopull.sh` — production autopull (`com.colesurfs.autopull`): a stub that calls the machine's own pull script, kept outside the repo so a push can't break it; restarts nothing.

Full descriptions, with each module's invariants and tests:
`docs/repository-map.md`.

## Reference docs (read before working in that area)

These were sections of this file until 2026-11-23 and moved to `docs/`
verbatim. They are not loaded into context automatically: open the matching
doc before you edit in its area.

| Doc | What it covers | Read it before |
|---|---|---|
| `docs/repository-map.md` | Full per-file descriptions: what each module owns, its canonical functions, invariants and golden tests | Editing `buoy.py`, `waves.py`, `waves_cmems.py`, `wave_common.py`, `wind.py`, `tide.py`, `cache.py`, `config.py`, a rules module or `regions.yaml`; adding a route, region, dependency or icon; regenerating `interface-guide.png` |
| `docs/map.md` | The v2.0 wind map: `wind_field.py` GRIB pipeline and run store, the wide grid for the zoomed-out map, `bathy.py` tiles, the page's tile handling, frontend wind raster and particles, legend and controls | Editing `wind_field.py`, `bathy.py` or `templates/index.html` §§ 3–6, 8, 16; any palette, ramp, mask or tile change; touching `/api/wind_field/*` or `/tiles/` |
| `docs/data-caching.md` | Every cache layer and its TTLs, why edge and browser caching of data is disabled, the frontend's in-memory state, the CMEMS fail-fast rule | Changing a TTL, a `@ttl_cache` / `@model_aware_cache` fetcher, `_add_cache_headers` or the warmer; debugging stale, missing or slow data |
| `docs/fun-days.md` | The observed fun+ ledger: the day rule, wind gating, the archives under `.csc_data/`, `/api/fun_days` | Editing `fun_days.py` or the `com.colesurfs.fun-days` job; changing the Fun+ rule (`computeModelOverview`) or anything `/review` and `/seasons` read |
| `docs/csc2.md` | Each `csc2/` module, cycle labelling, the archives and how to rebuild them, the forecast cycle and its files, retrain rules, the wind-sea ranking and its shown-not-rated rule | Editing anything in `csc2/`, `templates/csc.html` or `/api/csc2/*`; training, retraining or archiving in `.csc2_models/`; backfilling `.csc2_data/`; touching `rank_with_wind_sea`, `_displayComps`, `_ratedHP` or `_rated_hp` |
| `docs/csc2-methods.md` | CSC2's methods as a paper (served at `/csc-model`): the accuracy test, data, candidate systems, every input family, the three stages, validation, results (filled from the model's report through `{{tokens}}`), limits | Changing what the model reads or how it is fitted or scored: the paper describes the code as it is and ships with it |
| `docs/gland.md` | `/gland` landmarks: the offshore swell node, traced geography, its own thresholds, swell-only EURO, section scoring, the upstream translation | Editing `gland.py`, `templates/gland.html`, `gland-swell-categorization.toml`, `gland_euro_archive.py` or `/api/gland/*` |
| `docs/widgets.md` | The iOS widgets: `/api/widget*`, the server-side port of the Fun+ rule, PNG rendering, the live widget, the iPad's combined widget and half-point sizes, the mockups as spec | Editing `widget/colesurfs.js`, `templates/widget_render.html`, `templates/widget_live_render.html`, `templates/widget_combo_render.html`, or `api_widget` and the `/widget/*` routes in `app.py`; changing `computeModelOverview` (the server port must agree) |
| `docs/weather.md` | Weather mode: `weather_field.py` sources, store, compositing and precipitation rules, its wide grid, the page's layers, the buoys on its map, merged cells, the SNOW column, sky and precipitation colours, sun rules, switching modes (`ModePeer`) | Editing `weather_field.py`, `templates/weather.html`, `sun.compute_twilight` or `/api/weather*`; changing the dashboard's stylesheet, particle code or mode switch, or `templates/_menus.html` |
| `docs/review-seasons.md` | `/review` and `/seasons`: the cards, review periods, the season definition, `/api/review*` | Editing `templates/review.html`, `templates/seasons.html`, `fun_days.season_of` or `/api/review*` |
| `docs/dashboard-landmarks.md` | `templates/index.html` landmarks: loading, table cells, the Fun+ Days column, agreement chips, the menus (`templates/_menus.html`: MORE, site info, the legend, the widget notes), historical strip, the phone content box, mobile and Safari-tab layouts, buoy modal | Any edit to `templates/index.html` outside the map code, or to `templates/_menus.html`: the table, menus, modals, loading, mobile or Safari-tab layout |
