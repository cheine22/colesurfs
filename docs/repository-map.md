# Repository map
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

- `app.py` — Flask routes (listed in its docstring), the self-restart
  watcher (§ Self-restart on a new commit: `_autorestart_loop` polls HEAD,
  preflights a new commit in a separate process against `_PREFLIGHT_PAGES`
  and re-execs in place; started only from `__main__` on port 5151 without
  `COLESURFS_DEBUG`, or as `COLESURFS_AUTORESTART` says; `/api/status`
  carries `build: {commit, started, autorestart}`; rules in CLAUDE.md
  § Launchd jobs), `_add_cache_headers`,
  rate limits (`/api/*` 240/min per IP, `/api/conditions_at` and `/api/buoy_readings` aside;
  the widget pictures 240/min per IP and a render budget;
  `POST /api/refresh` this machine only, 1 per 30 s), the LAN-only `_restrict_tuner` gate (`/tuner`, `/gland/tuner` and
  their save routes), the background cache warmer, `/api/config` (one
  `_config_payload(coast)` served and inlined into `index.html`: `coast`,
  `tz`, `view` (the west's default map view), spots, `map_panel_buoy`,
  `focus`, swell categories + bands, `wind_rating`,
  `tile_style = bathy.STYLE`, `model_colors`, `wind_spots`, `region_views`),
  `VERSION` (the site's version, a Jinja global every page reads), `/api/buoy_historical_context`
  (per-hour observed + model-agreement record, backed by
  `.csc2_data/forecasts/` reads for CSC2 buoys; null agreement elsewhere),
  the widget routes, `/api/csc2/*`, `/api/gland/*`, `/api/review*`,
  `/api/fun_days`. `COLESURFS_DEBUG=1` enables `/api/debug/spectral/<id>`
  and Jinja `TEMPLATES_AUTO_RELOAD`. `COLESURFS_PORT` / `COLESURFS_HOST`
  override the bind (0.0.0.0:5151 so LAN devices reach `/tuner`; public
  traffic arrives via the Cloudflare tunnel → loopback).
- `buoy.py` — NDBC fetch + spectral swell decomposition. `fetch_buoy_history`
  defaults to a 10-day range; each record carries a raw
  `spectrum: [[freq_hz, energy_density_m2/Hz, direction_deg | null], …]`
  field, sourced from the same `.data_spec` + `.swdir` bytes already parsed
  for component decomposition (no extra HTTP). `_spectral_components`
  partitions the WHOLE spectrum (valley watershed; peaks merged when < 35°
  apart, the valley ≥ 70 % of the smaller peak AND within a 1.5× frequency
  ratio — without the ratio guard a small 10 s swell on a 5 s windsea's
  shoulder merges into it), reports each partition's **peak period** and
  **peak-bin direction** (Surfline's conventions — energy-weighted mean
  period / circular-mean direction read ~0.3 s long and 10–15° off), then
  drops partitions under `wave_common.MIN_SWELL_PERIOD_S` (5.0 s, same floor
  as the models) or under 0.2 ft and keeps the top 2 by H²·T. Peak period is
  quantised to NDBC bins, so a reading can hop 5.6 ↔ 5.9 ↔ 6.3 s. stdmet ↔
  spectrum pairing is ONE rule, `_nearest_spectral_key` (≤ 30 min,
  inclusive), used by both `fetch_buoy` (BUOY NOW cell, CSC2 obs logger) and
  `fetch_buoy_history` (modal) — NDBC posts the two files minutes apart.
  Golden test: `development-assets/tests/test_buoy_decomposition.py`. Obs
  shards store partitions only (no raw spectrum).
- `waves.py` — Open-Meteo GFS-Wave partition fetch (EURO lives in CMEMS):
  three swell partitions + the wind-sea partition (`wind_wave_*`);
  `_build_components` is the canonical GFS processor. No combined-sea
  fallback (see Pitfalls); an empty component list is an empty cell.
- `waves_cmems.py` — Copernicus Marine ANFC EURO fetch + shared processing
  pipeline (Tm01 × 1.20, 5 s floor, energy-sorted top-2) over SW1/SW2 + the
  wind-sea partition (`V*_WW`). `wind_sea=False` (keyword on
  `fetch_cmems_point` / `raw_rows_to_hourly_records`, part of the cache key)
  ranks swell only — `/gland` uses it. `raw_rows_to_hourly_records` is the
  canonical entry point for historical EURO sources.
- `wave_common.py` — shared `_safe` / component builder / record schema used
  by both wave modules. `rank_with_wind_sea` ranks the model's wind-sea
  partition as one more candidate (`type: "windsea"`), same 5 s floor and
  H²·T order — see "Wind sea is a ranked candidate". Behaviour locked by
  `development-assets/tests/test_wave_identity.py` (golden fixtures);
  regenerate goldens only for intentional changes via
  `development-assets/tests/regen_golden.py`.
- `wind.py` — the per-spot winds (table cells, ratings, Fun+ gate,
  regional map labels, widgets): `fetch_region_wind_forecasts(model,
  past_days)` samples the MAP'S OWN SERIES at every WIND_SPOT
  (`wind_field.sample`: u/v/gust linear between the two steps bracketing
  the hour, bilinear in the grid — the arithmetic the page runs under the
  spot's pixel), hourly from local midnight (minus `past_days`) to the
  series' last step, memoised on (model, past_days, series id, hour). Only
  hours the series cannot give — history older than its three-day reach
  (`past_days` up to 30) and everything before the first run lands — come
  from `_open_meteo_region_hours` (Open-Meteo point forecast for the SAME
  model, `config.WIND_MODELS`: EURO → `ecmwf_ifs`, GFS → `gfs_seamless`;
  TTL 1 h, 429 negative-cached 30 min). There is NO cross-model fallback:
  a model's column is that model or empty. `fetch_all_spot_winds` /
  `fetch_spot_wind` / `fetch_spot_wind_forecasts` are the Open-Meteo
  "current" and WIND-row fetchers behind `/api/wind` / `/api/wind_spots`
  (the dashboard calls neither); `model_run_info`
  splits the served run (`wave_common.shown_run`) for the run indicator;
  `make_new_run_checker` drives smart refresh.
  `fetch_spot_weather(lat, lon)` is the live widget's dawn-patrol weather
  (nothing on the site shows it): Open-Meteo hourly `weather_code` (+ cloud,
  precipitation, snowfall as stand-ins) for `ecmwf_ifs` and `gfs_seamless`,
  `cell_selection=nearest` (the default land cell put Lido ~10 km inland),
  hours fetched as Unix times and keyed in local time here (Open-Meteo's
  local labels carry one offset per response and drift an hour across a
  DST change), mapped by `weather_kind` to `WEATHER_KINDS` (sunny / partly /
  cloudy / rainy / snowy); TTL 1 h, any failure negative-cached 30 min.
- `wind_field.py` — the map's gridded wind: the 0.25° envelope, the west coast's own 0.25° box (`X_*`, run fields `xu`/`xv`/`xg`/`xok`, cut from the same GRIB records; `series(model, "west")`, `sample(…, coast="west")`; no wide grid) and the wide 1° grid for the zoomed-out map. See "The map".
- `weather_field.py` — `/weather`'s gridded cloud, precipitation, temperature and pressure on both of `wind_field`'s grids, its point series and the eight pins. Reuses `wind_field`'s pure helpers. See `docs/weather.md`.
- `templates/weather.html` — weather mode's page; includes
  `templates/_menus.html`. See `docs/weather.md`.
- `bathy.py` — self-rendered basemap + coastline tiles. See "The map".
- `tide.py` — CO-OPS harmonic predictions with the per-spot Surfline
  offsets from `regions.yaml`. `_fetch_station_window` pulls a
  month-anchored ~4-month window per station (31 days back, 62–92 forward)
  cached 45 days, sliced locally per request. `_annotate` stamps each
  high/low event's corrected time and height (`hilo_iso`,
  `hilo_height_ft`) — the live widget's chart labels use them.
- `sun.py` — sunrise/sunset computed locally (astral).
- `cache.py` — TTL cache + disk write-through + API-call counter
  (`record_api_calls`). Per-key single-flight locks so concurrent misses
  can't stampede a slow upstream (CMEMS cold fetch ≈ 90 s). Expired
  entries are swept from memory and disk every 5 minutes (`sweep`), and
  `ttl_cache(max_entries=N)` bounds a fetcher keyed by a visitor's
  arguments.
  `model_aware_cache` adds run-hour invalidation (EURO waves): a due
  re-fetch runs on a background pool, single-flight per key, and callers
  wait for it — except inside `refresh_wait(s)`, where a caller holding the
  previous run waits at most s and takes the cached run. Only
  `/api/forecast/EURO` does that (`REFRESH_WAIT_S`, 6 s, under the page's
  9 s fetch timeout); the warmer, widgets and `/gland` must wait, or
  their own TTL caches would keep the replaced run for 30–60 min and a
  widget's parallel tiles could straddle two runs. A failed re-fetch is not
  retried for `REFRESH_BACKOFF_S` (15 min), the cached run served meanwhile
  (None once the hard TTL lapses → the caller's last-known-good);
  `clear_all()` forgets the backoff with the values.
- `config.py` — loads `regions.yaml` into `COASTS` (east / west, each with
  its regions, spots and views; `COAST_TZ`, `coast_spots()`,
  `coast_wind_spots()`) and, for the east, `SPOTS` (one per buoy region),
  `WIND_SPOTS` (one per surf spot: tide station + offsets, shore normal,
  Surfline URL), `REGION_VIEWS` (map centre/zoom, phone variants); palette,
  model ids, unit helpers, `MODEL_UPDATE_HOURS_UTC` (GFS 4/10/16/22, EURO
  10/21 — CMEMS ANFC publishes the 00Z run ~08:30Z and the 12Z run ~20:50Z;
  upstream is hard-capped at 2 cycles/day), `WIND_UPDATE_HOURS_UTC`.
- `regions.yaml` — single source of truth for regions / buoys / spots (seven
  east regions: NY Harbor Entrance, Block Island Sound, Long Island, Cape Cod,
  Massachusetts, Barnegat, NH & North Shore, MA; three `coast: west` ones for
  `/socal`: Santa Monica Bay, Topanga Nearshore (buoy readings only:
  `MAP_PANEL_BUOY`, no spots, no forecast), San Pedro South). Adding a
  region needs no code.
- `swell_rules.py` + `swell-categorization-scheme.toml` — swell → category
  (period bands, height thresholds; `always` / `never` / `>=N` markers) and
  the per-category colours (`COLORS`; FLAT dark is `#17171b` / `#5c5c72`,
  lifted so the cell doesn't vanish into the page).
- `wind_rules.py` + `wind-categorization-scheme.toml` — wind → rating
  (sustained-only thresholds; `gust_mph` is accepted and ignored; legacy
  `*_gust_max` keys read as sustained). Both schemes reload live on a tuner
  save or `POST /api/refresh`.
- `fun_days.py` — observed fun+ ledger. See "Observed fun+ ledger".
- `conditions_at.py` — what the water was doing at a place and time, from
  the archives the ledger already keeps; behind `/api/conditions_at`, and
  `/api/buoy_readings` (`readings_over`: every archived reading over a run of
  local days, 45 at most).
  - **Who may ask:** loopback callers only. `_loopback_caller()` in `app.py`
    404s any request with a Cloudflare header or a non-loopback address, so
    neither the tunnel nor the LAN reaches it. It is exempt from the
    240/min `/api/*` limit for the same reason, and answers three calls at
    a time (`_CONDITIONS_AT_SLOTS`; the rest get 503 with `Retry-After: 5`),
    since a cold call waits on upstreams in its server thread.
  - **Inputs:** `lat`, `lon`, `tz`, and either `start` + `end` (local
    ISO minutes; a missing `end` is `start` + 2 h; only `start`'s day is
    read, so keep a session within one day) or `date` (the day's daylight). `kind`
    picks the swell source: `buoy` (`buoy`, optional `buoy_fallback`),
    `gland` (`gland.py`'s offshore node and `categorize_gland`) or `model`
    (`node_lat` / `node_lon`, GFS-Wave via Open-Meteo Marine, uncategorized).
    `shore` rates the wind with `wind_rules`; `tide_station`, `tide_hi`,
    `tide_lo` use `tide.py`'s station and offsets.
  - **Swell:** observations from `.csc_data/observations` (spectral primary
    and secondary, stdmet combined as the fallback, the precedence
    `load_obs` applies), the median over the session, circular-mean
    direction, energy H²·T, categorized by `swell_rules`. With no reading
    inside the session the nearest one that day stands in. `peak` is the
    reading with the most energy; `peak_ground` the most energetic reading
    of 9 s or longer in either partition (`GROUND_S`): the groundswell a
    distant storm sends, which the overall peak can miss under local wind
    sea. Model points
    older than GFS-Wave's history at Open-Meteo (it starts in 2024) take
    Open-Meteo's default blend, labelled `om-blend`, never `gfs-wave`.
  - **Wind:** Open-Meteo historical `ecmwf_ifs`, the ledger's archive model
    (land-cell values: the seam noted under Pitfalls).
  - **The day:** the ledger row (`fun_days.rows_between`) and the 3 h
    windows by the ledger's own rule (daylight, ±90 min nearest reading,
    region wind gate), with which windows the session overlapped and
    whether one of them was fun+.
  - **Caching:** a day's wind 180 days once it is more than `SETTLED_DAYS`
    (3) old, an hour before that; model swell 180 days; tide windows 365
    days. Observations (per buoy-month) and the fun+ wind archive (per
    year) stay in memory and are read again whenever their files change;
    a month or year that ended more than `SETTLED_DAYS` ago is kept for
    good (`_archived`). `complete` is false until two hours after the
    session ends.
- `gland.py` + `templates/gland.html` — the `/gland` page (Grajagan, East
  Java). Deliberately NOT wired through `regions.yaml`: there is no NDBC
  buoy and no CO-OPS station within thousands of km, so the dashboard's
  data spine is inapplicable. Its own sources: GFS-Wave via Open-Meteo
  Marine, ECMWF-WAM via `waves_cmems.fetch_cmems_point` (lat/lon-generic),
  Open-Meteo `sea_level_height_msl` for tide, Open-Meteo for wind, AODN/IMOS
  near-real-time wave buoys off Western Australia as upstream sentinels. See
  "G-Land landmarks".
- `gland-swell-categorization.toml` + `templates/gland-tuner.html` — G-Land's
  OWN FLAT..MONSTRO thresholds and the `/gland/tuner` page that edits them.
  A separate file from `swell-categorization-scheme.toml` on purpose: the
  site-wide scheme is tuned for NY/NJ beach breaks, G-Land is a long-period
  Indian Ocean point break. `gland.load_gland_bands()` / `categorize_gland()`
  keep their own cache and never call `swell_rules.load_bands()`, so editing
  one scheme cannot move the other (verified by a 924-cell height × period
  sweep). Only the category *names* and *colours* are shared.
- `gland_euro_archive.py` — rolling 14-day CMEMS EURO archive at G-Land's
  offshore node (`.gland_data/euro_archive.json`, `com.colesurfs.gland-euro`
  every 6 h) so `/gland` history mode has EURO alongside GFS. Pulls its own
  explicit UTC window (not `fetch_cmems_point`, which is pinned to the
  forecast window) but processes through
  `waves_cmems.raw_rows_to_hourly_records`.
- `csc2/` — the CSC2 package. See "CSC2".
- `templates/index.html` — the dashboard, ~6.5 k lines. Script sections are
  numbered (`═══ N.`): 0 loader, 1 state, 3 theme + tile helpers, 4 wind
  field / raster / particles, 5 scheduler, 6 wind target tracking, 7 data
  loading, 8 legend, 9 table, 10 cells, 11 hover sync, 12 sun, 13 swell
  arrows, 14 regional wind markers, 15 coast-angle diagnostic, 16 map, 17
  regional mode, 18 controls, 19 theme, 21 side-by-side, 22 helpers, 23
  startup. The menus' markup and script are not in it (next entry); their
  CSS is. See "Dashboard landmarks".
- `templates/_swell_marks.html` — the other Jinja partial both pages
  include, ahead of their own scripts: what both maps draw at a buoy
  (`_displayComps`, `swellCategoryOf`, `swellArrowsOf`, `drawSwellArrows`,
  the label placer `_placeLabelsNoOverlap` / `_resolveLabelOverlapsDOM`),
  all pure, and `sharedJson(url, ttl)`, through which both pages fetch
  `/api/forecast/<model>` so one download serves the two modes
  (`docs/data-caching.md`). Its label styles are in `index.html`'s
  stylesheet.
- `templates/_menus.html` — a Jinja partial, one of the two exceptions to
  "the dashboard is one file": the menus both modes show, included by
  `templates/index.html` (`{% set mode = 'surf' %}{% include '_menus.html'
  %}`) and `templates/weather.html` (`mode = 'weather'`) so the two pages
  cannot drift. Markup for MORE (`#about-modal-overlay`), site info
  (`#info-modal-overlay`), the legend (`#legend-modal-overlay`) and the iOS
  widget notes (`#widget-modal-overlay`), then one script:
  `installSwipeDown(sheet, opts)` (a bottom sheet that closes on a swipe
  down; `/weather`'s day sheet uses it too) and `Menus` (`open`, `close`,
  `isOpen`, `label`, `on`). `mode` switches only the tiles that belong to
  one page and the legend's key. Its styles stay in `index.html`'s
  stylesheet, which `/weather` inlines. See "Dashboard landmarks" § Menus.
- `templates/review.html`, `templates/seasons.html` — see "Review / Seasons".
- `templates/csc.html` — CSC2's forecast page: it draws `/api/csc2/forecast`
  and `/api/csc2/summary` (files the cycle job and the trainer wrote) and
  nothing else; `templates/csc-model.html` — the methods paper, which is
  `docs/csc2-methods.md` rendered by `csc2.report.methods_html()`.
- `templates/tuner.html` — threshold editor; `templates/palette-preview.html`
  — static palette comparison, no save action.
- `templates/widget_render.html`, `templates/widget_live_render.html`,
  `templates/widget_combo_render.html` — the widgets' CSS, rendered to PNG:
  the Fun+ Days widget's tinted panes (v1.14), the live widget's sea glass
  (v2.0.3) and the iPad's combined square, `nyc-ipad-mini` (v2.0.7). See
  "Widgets".
- `widget/colesurfs.js` — the Scriptable script, served `no-store` (Cloudflare turns `no-cache` into a four-hour client cache).
- `favicon.svg` + `favicon-{16,32,192}.png` + `apple-touch-icon*.png` — the
  liquid-glass icon set. Glass layers (edge refraction with chromatic fringe,
  convex sheen, lip highlight + tube caustic, foam frost, rim light, depth
  grade) are pure SVG over the wave photo embedded in `favicon.svg`; the
  PNGs are re-exported from it (32 px drops the fringe/spray, 16 px keeps
  only grade + lip + sheen; apple-touch is square full-bleed since iOS masks
  it). Prior icon sets: `development-assets/old-icons/`. Icons are served
  `no-cache` so a swap can't stick in the edge.
- `interface-guide.png` — annotated production screenshot at repo root,
  maintained like README: regenerate whenever a visible UI change lands.
  `node development-assets/docs/guide_capture.mjs` loads the dashboard in
  headless Chrome (dark, 1440×1026 at 2×), screenshots it and records where
  every annotated element sits; `make_interface_guide.py` beside it (run
  with the base miniconda `python3`, which has Pillow) places the badges
  and insets from those measurements and writes the PNG. A control that is
  added or removed needs its badge and note edited in the script. Capture
  from the LAN address (the dashboard forces light mode on localhost):
  `guide_capture.mjs http://<LAN-IP>:5151/ [columns]`, where `columns` hides
  that many leading forecast columns when they hold no M chip for the
  agreement insets (v3.0.2's guide, 2026-12-14, hid 4).
- `development-assets/` — dev-only, gitignored, never synced: golden-fixture
  tests (`tests/`, with `conftest.py`), design mockups (`design-demo/` — the
  widget mockups and the agreement-chip variants live here), doc sources
  (`docs/`: `data-flow.svg`, `gland-cheatsheet.md` — the researched notes
  behind the page's cheat-sheet panel, `guide_capture.mjs`,
  `make_interface_guide.py`), icon
  archive, local-dev launcher.
- `purgatory/` — shelved loading-screen work, gitignored; don't revive it
  unasked. `_hold/` — staging for files awaiting manual review/deletion.
- `hosting.md` — deployment specifics (how the app is served, restarted,
  tunneled); local-only and gitignored. Check the working directory for it
  when deploy questions come up.
- `requirements.txt` — Flask / Waitress / requests / PyYAML / astral,
  eccodes (GRIB), scipy (coast mask), the CSC2 stack (pandas, pyarrow,
  LightGBM, scikit-learn, duckdb, netCDF4), copernicusmarine + xarray,
  markdown (the methods page).
  Pillow is NOT a dependency: `bathy.py` has its own TIFF reader and PNG
  writer, `app.py` its own PNG decoder for widget tiles.

