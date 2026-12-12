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
iPad: `.mode-switch`, a segmented switch at the far left of the controls bar,
ahead of EURO / GFS (glyphs only under 1280 px), with the Conditions Reviewer
link (`a.ctrl-review`, hidden at 1079 px and narrower) at the far right on
both pages. Phones: three glyph buttons at the left of the bottom bar
(`.mob-mode`), EURO / GFS on the centre line, MORE at the right. On the
dashboard the other two modes are links; on `/weather` PRECIP and CLOUDS
switch in place (`history.replaceState`) and SURF is the link. See Switching
modes, below, for what a switch carries and paints. The run stamps and
Refresh are in the footer beside MORE on both pages. The phone's hourly /
3-hour switch is a button in the More modal on both pages (`#pref-res`), and
the phone bar has no BUOY button (the buoy modal opens from a BUOY NOW cell).
The shared controls (mode switch, EURO / GFS, HOURLY / 3-HOUR, the reviewer
link, the footer stamp) sit at the same x on both pages.

The mockups (`development-assets/design-demo/weather.html`, variant C) were
the starting spec; the page has since been revised from the owner's notes
(2026-12-11, and v3.0.2's on 2026-12-12) and the template is now ahead of
the mockup.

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
    `/api/wind_field` series. One departure: `apply()` calls
    `WindRenderer.setTheme(lightInk(map centre))`, so strokes are light in
    dark mode (clear sky and dry air leave the dark chart showing, where dark
    strokes vanish) and over a night sky in light mode. The whole layer takes
    one ink, judged at the map's centre.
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
- **Rest view.** `weatherRestView()` exists in both templates and must stay
  identical: the dashboard uses it to warm the tiles. Above 600 px it is the
  pins' bounds with padding for their chips, integer zoom as
  `_getBoundsCenterZoom` gives it. On phones it is the dashboard's phone
  overview (40.70, −72.35, zoom 7: `MAP_CENTER_MOBILE` / `MAP_ZOOM_MOBILE`,
  repeated as literals), so the map does not move on a mode switch; on a map
  too short to hold the northernmost pin (375 × 667 and smaller) the centre
  moves north just enough to put that pin 20 px inside. The page no longer
  overrides the phone map's height: the box is the dashboard's in all three
  modes. Tablet portrait still has its own basis
  (`body[data-variant="c"].sbs .map-section`, 39 % against the dashboard's
  44 %), which is what keeps all eight rows in view at 744 px.
- **Pin chips on phones.** A chip sits at its pin's `label_side`. After each
  render and on every `moveend`, `M.updatePins` resets it there and measures
  it: one that would cross the map's left or right edge moves above its pin
  (below, when there is no room above), one that would cross the top edge
  moves below, and a moved chip is slid sideways (`margin-left`) to stay 3 px
  inside. A chip the selected pin's chip covers is hidden.
- **Map layers**, bottom to top: base tiles, the cloud or precipitation raster
  (pane `windRaster`, 350), coast tiles (380), isobars every 4 hPa with H / L
  (390), particles, pins. Cloud is drawn as broken cloud: a rank-equalised
  noise tile thresholded at the cover, so the share of sky painted tracks the
  model's figure. The tile style comes from the route (`bathy.STYLE`), never a
  literal.
  - **The clouds raster is the sky** (see Sky colour): `paintRaster` works
    out the sun per pixel as `sin(elevation) = sl[row] + cl[row] × cha[col]`
    (latitude and longitude tables built once a paint from `WX.sun`) and
    reads the colour and alpha from `WX.skyLut()`, so the terminator crosses
    the map. Alpha runs from the theme's `clearA` (day / horizon / night) to
    `cloudA` with the cover.
  - **Inks follow the sky.** `lightInk(lat, lon)` is true in dark theme, and
    in light theme where the raster is the sky and the sun is below −2.5°.
    `paintLines` draws each isobar level as two paths, dark ink and light,
    chosen per grid cell, and the label plates and H / L take the same test.
  - **The coast pane is blended `multiply` in light theme while the raster is
    the sky** (set in `apply()`): the coast tile's white land wash read as
    cloud and left land paler than sea at night; multiply drops the wash and
    keeps the line. Dark theme and a precip raster with no sky under it leave
    the blend alone. Not seen on a real iPhone; if a pane blend misbehaves
    there, fade the pane instead.
  - **Precipitation** is painted by the active style (see Precipitation
    styles): the dry base, then the wet colour from a per-type lookup table
    composited over it, with flecks for snow, hatching for ice and stripes
    for a mix anchored to the chart where the style has them.
- **Table.** Rows are the pins, columns are time from now (the first column
  is NOW). Clouds view: the cloud %, on the sky over that cell's span
  (`WX.skySpan`: a flat colour, or a gradient sampled every 15 minutes when
  the sun is between −12° and +6° inside the span). Precip view: the
  temperature, with the amount and type under it when something falls, on
  that precipitation's colour. Temperature is shown only in the precip view
  (cells and pin chips). No day columns in the grid.
  - **Cell classes.** `sky` (a clouds cell, or a dry cell under a style whose
    dry base is a colour), `wet`, `dry`, plus `lo` on a `sky` or `wet` cell
    whose ink contrast is under 4.5 : 1. A `dry` cell is `--bg1` with hairline
    rules (`--dry-rule`: `--border0` in light, `--border1` in dark; a bottom
    border and an inset left line, none on `.day-start`). A `lo` cell gets
    weight 800, a three-layer halo of the other ink (`--halo`) and its unit at
    full strength.
  - **Ink** is the better of the page's dark and light inks by WCAG contrast
    against every colour under the figure (`inkOn`); for a gradient cell that
    is the middle half of the span, where the figure sits. The worst case is
    3.87 : 1 near the horizon, which is what `lo` is for. The three new
    precip styles pass pure black and white as the pair; `now` keeps its
    luminance flip.
  - **Cell contents are centred** (`.wxc td.wx-cell .cell-inner`), with the
    chips overlaying the top-right corner.
- **Chips**, top right in the dashboard's agreement-chip geometry:
  - a sun on the cell holding that pin's **clear** sunrise or sunset: a gold
    glyph on a plate with a keyline (`--sun-chip`, `--sun-chip-ink`,
    `--sun-chip-edge`), so it shows on an orange cell;
    total cloud ≤ 20 % at that pin at that minute (`CLEAR_MAX`); 21–45 % is
    "mostly clear" and marked only on the day cards;
  - an asterisk (`STAR`, an inline SVG, so no font can shift it; `role="img"`
    with an `aria-label` and a tooltip that name the other model), on the
    other model's colour for the cell (in clouds view, its sky at the cell
    centre's sun elevation), where
    the models **disagree**: clouds, one ≤ 25 % and the other ≥ 75 %; precip,
    one at ≥ .05″ per 3 h while the other is dry, or both wet with one ≥ 2.5×
    the other and ≥ .10″ per 3 h, or rain against snow / ice (`AGREE_*` in
    `WX.rules`). No chip means the models tell the same story. On the run of
    2026-12-11 that marks 11 % of cells in clouds and 12 % in precip.
- **Sun rail.** One strip under the time header for the selected pin, spanning
  every column: the clear sky from night through twilight to day
  (`WX.skyStops` at 10-minute steps), and
  the four events marked where they fall (dawn reads "first light | sunrise",
  dusk "sunset | last light"). Drawn after the table from the measured width
  (`T.drawRail`), redrawn on resize.
- **Day deck.** Ten or eleven cards for the selected pin above the table on
  desktop and iPad (sky strip, hi / lo, totals, the four times, gold when
  clear); on phones a sheet opened from the location's name. A card takes the
  table and the map to that day. In clouds view the strip is one gradient
  from `WX.skyStops` at 15-minute steps under the model's cloud; in precip
  view it is the hours' cell colours.
- **Keys.** The map's legend: in clouds view three clear → overcast rows
  (day, sunrise / sunset, night), the row the map's centre is in lit; in
  precip view a bar per type built from the style's stops, plus, where the
  style has them, a log axis (.01 to 1 in / h), the textures, a MIX row (not
  on phones) and a DRY row. A one-line strip under the table (desktop, iPad):
  in clouds view the same three groups of swatches, which drop the lead-in
  and the 25 % / 75 % swatches at 1300 px and narrower and shorten "sunrise /
  sunset" to "rise / set" at 1100 px (it still wraps at 920). The More
  modal's key section shows the sky swatches, explains the chips and shows
  how snow, ice and a mix read (examples, labelled as such).

## Sky colour

One function colours every sky on the page: `WX.sky(cloud %, elevation°)`.
The map, the cells, the agreement chip, the sun rail, the day strips, the
legend and both keys call it; nothing else holds a sky colour.

- **The sun.** `WX.sun(ms)` gives declination and the hour angle at longitude
  0 (NOAA's series, cached per instant); `WX.elev(lat, lon, ms)` the
  geometric elevation in degrees (sunrise and sunset are at −0.83);
  `WX.elevAt(pin, ms)` the same for a pin. It agrees with the server's sun
  events (`sun.compute_twilight`) to within about 0.65 min for the December
  2026 series at all pins checked. `WX.phase` survives only for the
  `night-col` headers and glyphs.
- **The ramp.** Per theme, `WX.pal[theme].skyE` is clear sky and `cloudE`
  overcast, each a list of (elevation, colour) stops. Night is below −12°
  (`E_NIGHT`), full day from +6° (`E_DAY`). Stops are interpolated in OKLab
  and clear is mixed toward overcast in OKLab by the cover, so orange reaches
  blue through peach and periwinkle and never through grey.

  | Theme | `skyE` (clear) | `cloudE` (overcast) | `clearA` day / horizon / night | `cloudA` |
  |---|---|---|---|---|
  | Light | −12 #203270 · −7 #3f3a8c · −4 #8a4f96 · −2 #d8706e · −0.5 #f59a52 · +1.5 #f6b27c · +2.75 #eaa9b9 · +4 #a9a8f4 · +6 #5caaff | −12 #33353d · −6 #5c5c68 · −0.5 #cfc6c2 · +3 #dedcdf · +6 #e2e4ea | .66 / .70 / .90 | .92 |
  | Dark | −12 #0d1330 · −7 #2d2a6c · −4 #6a3a78 · −2 #b45a5c · −0.5 #de8244 · +1.5 #dc9668 · +2.75 #c88a9a · +4 #8f88e0 · +6 #5494f8 | −12 #2a2b33 · −6 #44444f · −0.5 #8a8284 · +6 #9ea4b4 | .45 / .62 / 0 | .74 |

  Dark theme's clear night is alpha 0: the dark chart is the night sky.
- **Callers.** `WX.skyColor(cloud, e)` adds the ink (the second argument is
  an elevation, no longer a phase name). `WX.skySpan(pin, cloud, t0, t1)` is
  a cell's background. `WX.skyStops(pin, t0, t1, step, cloud, p0, p1)` is a
  de-duplicated list of CSS gradient stops for the rail and the day strips.
  `WX.skyLut()` is the map's table, per theme: 256 steps of sin(elevation)
  from −13° to +7° by 64 steps of cover, packed RGBA with the alpha above.

## Precipitation styles (temporary, v3.0.2)

Four ways to colour the precip view sit behind one switch until the owner
picks one: `?pstyle=now|radar|ground|sky`, or the PRECIP COLOURS (PREVIEW) row
in the More modal (`#wx-ps`). The choice is kept in
`localStorage['wx-pstyle']`; `now` (the default, v3.0's colours) removes the
key. `WX.pstyles` holds one entry a style (flags, and a light and a dark
palette); the comment above it lists every flag and what to delete once one
is chosen: the other entries, `WX.setPstyle` and its click listener, the
`#wx-ps` row and the `.wx-ps` rules.

- **`now`**: a dry pixel paints nothing; rain, snow and ice in the site's
  own hues.
- **`radar`**: dry paints nothing; rain green to gold to red, snow violet,
  ice pink; a wet cell is its stop laid over the page's paper. The legend
  says "dry in view" when no pixel in view is wet.
- **`ground`**: dry is flat grey with faint cloud on it (`WX.groundLut`);
  rain aqua to teal to amber to red.
- **`sky`**: dry is the clouds view's sky (`WX.skyLut`, the same per-pixel
  sun), with green-to-red rain over it; a dry cell is `WX.skySpan`.

Everything that paints precipitation reads the active style through
`WX.ps()` (the entry) and `WX.psP()` (its palette for the theme):
`WX.precipColor` (which returns `fill` as well as `bg`), `WX.dryColor`,
`WX.wetLut`, `WX.groundLut`, the legend, the keys, the pin dots and the
agreement chip. The three new styles also add snow flecks and ice hatching on
the map, a type glyph in the pin chips, a halo on H / L in precip view, and
set the text tokens `--c-rain` / `--c-ice` on `body` from the palette's
`tok`. Known rough edges while the preview lasts: those tokens also apply in
clouds view, and `now` runs through the shared lookup table (rate quantised
to a quarter code) and was not pixel-compared with v3.0.

## Loading

- The route inlines both models' point series, so the table paints with no
  API round trip; `/api/weather/points` serves refreshes.
- Nothing paints before `boot()` has drawn the page:
  `<link rel="expect" href="#boot-end" blocking="render">` in the head, and
  `<i id="boot-end">` after the last script. Three inline scripts run ahead
  of it: the head's (theme, the view-transition handlers), one after `<body>`
  that sets `body.sbs` above 600 px, and one after the footer that paints the
  last run stamps from `sessionStorage.cs_stamps_wx` (written by
  `syncControls`).
- The map asks for the frame in view on its own first (`step=`, about 8 KB),
  then the chunks.
- Once the dashboard has finished loading and the browser is idle
  (`_armWeatherWarm` in `_loader.finish`), it warms `/weather` at low
  priority: the server's render, the first frame and first chunk for the
  active model (served from the HTTP cache when `/weather` asks for the same
  URLs), and the rest view's tiles. The wind series is the dashboard's own and
  already cached. Nothing is requested before the dashboard is up.
- The other direction: `warmDashboard()` runs 3 s after `boot()`, when idle.
  If the tab holds no dashboard snapshot under 6 h old
  (`sessionStorage.cs_snapshot_ts`) it fetches what the dashboard's `loadAll`
  would (`/api/buoys`, `/api/forecast/EURO`, `/api/forecast/GFS`,
  `/api/region_wind` for both models, `/api/tides`, `/api/sun`) at low
  priority and writes `cs_snapshot_v1` in the shape `_saveSnapshot` writes in
  `templates/index.html`, so SURF opens without its loader. Skipped when the
  tab is hidden or on Save-Data, and never saved from an outage. It does not
  fetch `/api/status`, so the dashboard's stamps read "Run: —" for a moment
  after a weather-first visit.

## Switching modes

- **Navigation.** PRECIP ↔ CLOUDS is in place. SURF (the switch, the phone
  glyph and the logo) and the dashboard's two weather links are caught by a
  click handler on each page that writes the carry and calls
  `location.replace`, so the three modes are one history entry and Back
  leaves them. Modified clicks fall through to the link.
- **The carry.** `sessionStorage.cs_mode_carry` = `{model, res, t, at}`,
  read once, removed before it is parsed, and ignored unless `at` is 0–60 s
  old. `t` is the column's Eastern wall-clock time read as UTC ms
  (`WX.wallMs` here, `_wallMs` on the dashboard), so it lands on the same
  column in any browser time zone. Precedence here: `?model=` / `?res=`, then
  the carry, then the defaults. The time lands at the end of `boot()` on its
  nearest column: `sliderApplyPct` on phones; on desktop `WX.set({t})`, and
  the table scrolls only if that column would open off-screen to the right.
  Map centre, zoom and the selected pin are not carried.
- **The transition.** The dashboard's stylesheet opts both pages into
  cross-document view transitions (`@view-transition { navigation: auto }`,
  inside `prefers-reduced-motion: no-preference`; Chrome 126+, Safari 18.2+,
  a plain navigation elsewhere). The head's `pageswap` / `pagereveal`
  handlers add `html.vt` only while one runs, and the names
  (`cs-header`, `cs-controls`, `cs-map`, `cs-slider`, `cs-mobbar`,
  `cs-footer`) apply only under it: a name makes a stacking context and the
  map wrapper holds Leaflet's z-indexed panes. Groups run 150 ms; the new map
  fades in over the old one in 0.3 s.
- **Not verified on Safari, iOS or the installed web app** as of v3.0.2:
  headless Chrome only.

## Pitfalls

- Do not pace the fetch faster than one step a second or start it before the
  wind field's pass: both share NOMADS and the ECMWF mirrors, and a throttled
  IP costs the dashboard its wind top-ups.
- Do not interpolate or thin accumulated precipitation; difference within one
  run.
- The mode buttons are not `.sw-btn`, and the dashboard's `setModel()` clears
  `.active` only from `.sw-btn[data-model]`.
- Every sky colour comes from `WX.sky`, every sun position from `WX.sun` /
  `WX.elev`, every precipitation colour from `WX.ps()`. Do not add a second
  ramp, a second solar function or a literal colour in a consumer.
- `weatherRestView`, the snapshot shape (`warmDashboard` / `_saveSnapshot`),
  the `cs_mode_carry` handlers and the view-transition names exist on both
  pages; change them together. `#boot-end` stays after the last script.
- The data URLs the dashboard warms must match the ones `/weather` requests
  character for character (`model`, `series`, then `step` or `chunk`).
