# Weather mode (`/weather`, v3.0)

Read this before editing `weather_field.py`, `templates/weather.html`,
`sun.compute_twilight`, `/api/weather*`, or the dashboard's mode switch,
stylesheet, particle code, slider or map setup (the weather page copies or
inlines all of them).

## What it is

The dashboard's bones (map + table) for eight fixed locations instead of
buoys: cloud cover or precipitation from GFS and ECMWF IFS, daily totals, the
four sun times, clear sunrises and sunsets marked in gold, and a chip where
the two models disagree. No history, no rating categories, no Fun+.

There are three modes, in this order everywhere: **SURF** (the dashboard),
**PRECIP** and **CLOUDS** (both `/weather`, `?view=precip|clouds`). Desktop and
iPad: `.mode-switch`, a segmented switch at the right of the controls bar
(glyphs only under 1280 px). Phones: three glyph buttons on the bottom bar
(`.mob-mode`). On the dashboard the other two modes are links; on `/weather`
PRECIP and CLOUDS switch in place and SURF is the link. The run stamps and
Refresh that used to sit at the right of the dashboard's controls bar are in
the footer beside MORE on both pages. The phone's hourly / 3-hour switch is a
button in the More modal on both pages (`#pref-res`), and the phone bar has no
BUOY button (the buoy modal opens from a BUOY NOW cell).

The mockups (`development-assets/design-demo/weather.html`, variant C) were
the starting spec; the page has since been revised from the owner's notes
(2026-12-11) and the template is now ahead of the mockup.

## `weather_field.py`

- **Sources.** The same GRIB files `wind_field.py` reads. GFS: one NOMADS
  grib-filter request a step (`TCDC`, `APCP`, `CRAIN` / `CSNOW` / `CICEP` /
  `CFRZR`, `TMP` 2 m, `PRMSL`; about 80 KB), AWS `.idx` byte ranges as the
  fallback. ECMWF: `tcc`, `tp`, `sf`, `ptype`, `2t`, `msl` by byte range from
  the open-data mirrors (about 3 MB a step). It imports `wind_field`'s pure
  helpers (`_split_grib2`, `_decode`, `_cut`, `_get`, `_candidates`,
  `_planned_steps`, the envelope and the mirror list) and shares none of its
  state, lock or store; a refactor of those helpers must keep this module
  working. Cloud is one figure, total sky cover; no layers are fetched.
- **The NOMADS filter returns instant and averaged records together** (and two
  `APCP`s: the 6 h bucket and the run total). `_decode_all` keeps `stepType` /
  `stepRange` and `_norm` takes the instantaneous cloud and flags and the
  total-since-init precipitation. Never difference the bucket.
- **Store.** `.cache/weather_field/<MODEL>/<YYYYMMDDHH>.npz`, compressed,
  planes per step: cloud % (u8), run-total precipitation and snow water
  (u16, 0.1 mm), the rain / snow / ice flags (u8), °F × 10 and hPa × 10 (i16).
  Runs are kept 36 h: the newest, the one before, and the last 00/12Z for the
  tail behind a short 06/18Z ECMWF run. `cache.clear_all()` does not touch it.
- **Updater.** `start_updater()` (a daemon thread started in `app.py`'s
  `__main__`) builds the series from disk at once, waits two minutes so the
  wind field's pass at the same hosts goes first, then every 10 minutes tops
  up the two newest cycles at one step a second. It also wakes two seconds
  into every hour to rebuild the series, which is keyed to the hour, so a
  visitor never pays for the build. The store loads lazily on the first
  `series()`, so the quiet dev server (no updaters) still serves `/weather`
  from disk. `python weather_field.py [GFS|EURO]` runs one pass by hand.
- **`series(model)`** composites newest-run-wins over every valid time from
  local midnight today and builds, from that one composite:
  - `points` (`/api/weather/points`, and inlined in the page as
    `window.__WX_POINTS`): an hourly axis of 24 wall-clock slots a day for 11
    days, so `index // 24` is the day and `index % 24` the local hour (on the
    two DST days one slot repeats or skips an hour). Cloud and temperature are
    linear between steps. Precipitation is each run's own accumulation
    differenced over its step and spread evenly over that step's hours, so a
    day's cells sum to the day's total; it is never interpolated. Each day
    carries the four sun events per pin (`sun.compute_twilight`: nautical
    first / last light, sunrise, sunset, epoch ms).
  - the map's frames (`/api/weather_field/meta` + `/data?step=|chunk=`): from
    one step before now. A frame is cloud to 4 % (u8), rate as
    `sqrt(mm/h) × 40` (u8), the type code 0–4 (u8) and pressure at half
    resolution as int16 x-deltas with the high bytes split from the low (the
    wind field's encoding); about 8 KB gzip'd. Three chunks: to +24 h, to
    +72 h, the tail. The series id is in the data URL, so that route is
    cacheable, the second `/api/` exception in `_add_cache_headers`; a stale
    id answers 409.
- **Rain / snow / ice.** ECMWF: snow water is its `sf` field, ice is the
  non-snow part where `ptype` is freezing rain, ice pellets or freezing
  drizzle at the step's ends. GFS has no accumulated-snow field: the step's
  precipitation is split by its type flags at both ends (no flag set: snow at
  or below 33.5 °F). Snow depth is snow water × 10. Sleet and freezing rain
  are shown together as ICE.
- **`LOCATIONS`** holds the eight pins (geocoded 2026-12-10). They are not in
  `regions.yaml`: that file is regions, buoys and surf spots, and its
  consumers iterate it. `/api/config` carries their bounding box
  (`weather_bounds`) for the dashboard's tile warm-up.

## `templates/weather.html`

- **Stylesheet.** The dashboard's own `<style>` block is read out of
  `templates/index.html` by the route (`_dashboard_css`, cached by mtime) and
  inlined first, so tokens, bars, the mode switch, the table frame and the
  phone / tablet layouts have one source. The page's own rules follow it. A
  change to the dashboard's CSS reaches `/weather` on the next request; check
  both pages.
- **Copied from the dashboard, verbatim or name-for-name. Keep in step.**
  - `WindField` and `WindRenderer` (§ 4), fed the dashboard's own
    `/api/wind_field` series. One departure: strokes are light in dark mode,
    because clear sky and dry air leave the dark chart showing where dark
    strokes vanish.
  - The map (§ 3, § 16): leaflet-rotate at bearing 0, the panes, tile options,
    tile retries and prefetch, the legend with RECENTER above it (offered only
    off the rest view), touch double-tap zoom, stop-on-zoomstart /
    restart-on-zoomend-or-moveend for the particles, the 30 ms scheduler. The
    raster and the isobars are canvases that behave as `WindRaster` does:
    viewport plus a 25 % margin, scaled with the map through a zoom animation
    or a pinch, repainted at rest.
  - The table's behaviours (§ 11, § 18, § 21): a column lights the instant the
    pointer enters and the map follows 40 ms later; leaving the table clears
    the light and **keeps the map's time**; a model switch keeps the time and
    the scroll position; the phone's slider with its LIVE slot, velocity scrub
    (`FINE` / `¼×` / `½×`), date ticks and double-tap reset; the sideways
    scroll lock; `--table-tx` on phones; the 150 ms resize handler; the
    foreground refresh. The table element persists across rebuilds, as the
    dashboard's does. Deliberate differences: a resolution switch keeps the
    time in view (the dashboard keeps the pixel offset), and the slider's LIVE
    slot also returns the map to now.
- **Rest view.** `weatherRestView()` (the pins' bounds with padding for their
  chips, integer zoom as `_getBoundsCenterZoom` gives it) exists in both
  templates and must stay identical: the dashboard uses it to warm the tiles.
- **Map layers**, bottom to top: base tiles, the cloud or precipitation raster
  (pane `windRaster`, 350), coast tiles (380), isobars every 4 hPa with H / L
  (390), particles, pins. Cloud is drawn as broken cloud: a rank-equalised
  noise tile thresholded at the cover, so the share of sky painted tracks the
  model's figure. The tile style comes from the route (`bathy.STYLE`), never a
  literal.
- **Table.** Rows are the pins, columns are time from now (the first column
  is NOW). Clouds view: the cloud %, on the sky's colour for that hour.
  Precip view: the temperature, with the amount and type under it when
  something falls, on that precipitation's colour. Temperature is shown only
  in the precip view (cells and pin chips). No day columns in the grid.
- **Chips**, top right in the dashboard's agreement-chip geometry:
  - a gold sun on the cell holding that pin's **clear** sunrise or sunset:
    total cloud ≤ 20 % at that pin at that minute (`CLEAR_MAX`); 21–45 % is
    "mostly clear" and marked only on the day cards;
  - the other model's initial, on the other model's colour for the cell, where
    the models **disagree**: clouds, one ≤ 25 % and the other ≥ 75 %; precip,
    one at ≥ .05″ per 3 h while the other is dry, or both wet with one ≥ 2.5×
    the other and ≥ .10″ per 3 h, or rain against snow / ice (`AGREE_*` in
    `WX.rules`). No chip means the models tell the same story. On the run of
    2026-12-11 that marks 11 % of cells in clouds and 12 % in precip.
- **Sun rail.** One strip under the time header for the selected pin, spanning
  every column: the sky from night through twilight to day to the minute, and
  the four events marked where they fall (dawn reads "first light | sunrise",
  dusk "sunset | last light"). Drawn after the table from the measured width
  (`T.drawRail`), redrawn on resize.
- **Day deck.** Ten or eleven cards for the selected pin above the table on
  desktop and iPad (sky strip, hi / lo, totals, the four times, gold when
  clear); on phones a sheet opened from the location's name. A card takes the
  table and the map to that day.
- **Keys.** A one-line strip under the table (desktop, iPad); the More modal's
  key section explains the chips and shows how snow, ice and a mix read
  (examples, labelled as such).

## Loading

- The route inlines both models' point series, so the table paints with no
  API round trip; `/api/weather/points` serves refreshes.
- The map asks for the frame in view on its own first (`step=`, about 8 KB),
  then the chunks.
- Once the dashboard has finished loading and the browser is idle
  (`_armWeatherWarm` in `_loader.finish`), it warms `/weather` at low
  priority: the server's render, the first frame and first chunk for the
  active model (served from the HTTP cache when `/weather` asks for the same
  URLs), and the rest view's tiles. The wind series is the dashboard's own and
  already cached. Nothing is requested before the dashboard is up.

## Pitfalls

- Do not pace the fetch faster than one step a second or start it before the
  wind field's pass: both share NOMADS and the ECMWF mirrors, and a throttled
  IP costs the dashboard its wind top-ups.
- Do not interpolate or thin accumulated precipitation; difference within one
  run.
- The mode buttons are not `.sw-btn`: `setModel()` strips `.active` from every
  `.sw-btn`.
- The data URLs the dashboard warms must match the ones `/weather` requests
  character for character (`model`, `series`, then `step` or `chunk`).
- `/nextgen` in `app.py` serves the gitignored mockups for review on other
  devices; it is not part of weather mode.
