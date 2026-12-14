# Weather mode (`/weather`, v3.0)

Read this before editing `weather_field.py`, `templates/weather.html`,
`sun.compute_twilight`, `/api/weather*`, or the dashboard's mode switch,
stylesheet, particle code, slider or map setup (the weather page copies or
inlines all of them), or `templates/_menus.html` (the menus both pages
include).

## What it is

The dashboard's bones (map + table) for eight fixed locations instead of
buoys: cloud cover, precipitation and temperature from GFS and ECMWF IFS in
one view, daily totals, the four sun times, clear sunrises and sunsets marked
in gold, and a chip where the two models disagree. No history, no rating
categories, no Fun+.

There are two modes, in this order everywhere: **SURF** (the dashboard) and
**WEATHER** (`/weather`, a sun-behind-cloud glyph). The page has one view:
v3.0's PRECIP and CLOUDS were merged in v3.0.2, and `?view=`,
`localStorage['wx-view']`, `body.dataset.view` and the `view` state are gone
(an old `?view=` link still loads `/weather`; the parameter is ignored).
Desktop and iPad: `.mode-switch`, a segmented switch at the far left of the
controls bar, ahead of EURO / GFS (glyphs only under 1280 px), with the
Conditions Reviewer link (`a.ctrl-review`, hidden at 1079 px and narrower) at
the far right on both pages. Phones: two glyph buttons at the left of the
bottom bar (`.mob-mode`), EURO / GFS on the centre line, MORE at the right,
as three segmented controls of one height (`.mob-section`, 24 px). On each
page the other mode is a link and the page's own is a lit `span`. See
Switching modes, below, for what a switch carries and paints. The run stamps
are in the footer beside MORE on both pages; neither page has a Refresh
button (`reload` here and `refreshAll` on the dashboard serve the automatic
refreshes). The phone's hourly /
3-hour switch is a button in the More modal on both pages (`#pref-res`), and
the phone bar has no BUOY button (the buoy modal opens from a BUOY NOW cell).
The shared controls (mode switch, EURO / GFS, HOURLY / 3-HOUR, the reviewer
link, the footer stamp) sit at the same x on both pages, and the version
sits beside the signature on both (`.sig-version`; the footer's centre cell
is empty). The header says the
mode beside the logo in grey text after a divider (`.wx-mode-tag`: a 1 px
`--border1` rule at its left, `--text2` ink, 10 px; `margin-left: 4px`,
`padding-left: 8px`). The accent pill it wore earlier in v3.0.2 is gone.
The logo opens site info (`data-menu-open="info"`), as the dashboard's
does; it no longer links to the dashboard. MORE, site info, the legend and
the widget notes are the dashboard's own, from the partial both pages
include (`templates/_menus.html`, see Menus below): the same pages and
settings on both, less SIDE BY SIDE and the history button, which are
SURF's. The key, its examples and the sources are no longer in MORE; they
are in the legend pop-out.

The mockups (`development-assets/design-demo/weather.html`, variant C) were
the starting spec; the page has since been revised from the owner's notes
(2026-12-11, and v3.0.2's on 2026-12-12) and the template is now ahead of
the mockup.

## `weather_field.py`

- **Sources.** The same GRIB files `wind_field.py` reads. GFS: one NOMADS
  grib-filter request a step (`TCDC`, `APCP`, `CRAIN` / `CSNOW` / `CICEP` /
  `CFRZR`, `TMP` 2 m, `PRMSL`) over the envelope (`wind_field.BOX`; 78 KB,
  measured 2026-12-12), AWS `.idx` byte ranges as the fallback. The wide
  grid's GFS planes come from a second, small request to NCEP's 1° file
  (see The wide grid). ECMWF: `tcc`, `tp`, `sf`, `ptype`, `2t`, `msl` by byte
  range from the open-data mirrors (about 3 MB a step). It imports
  `wind_field`'s pure helpers (`_split_grib2`, `_decode`, `_cut`, `_get`,
  `_candidates`, `_planned_steps`, the envelope, the wide grid, `BOX` and the
  mirror list) and shares none of its state, lock or store; a refactor of
  those helpers must keep this module working. Cloud is one figure, total sky
  cover; no layers are fetched.
- **The NOMADS filter returns instant and averaged records together** (and two
  `APCP`s: the 6 h bucket and the run total). `_decode_all` keeps `stepType` /
  `stepRange` and `_norm` takes the instantaneous cloud and flags and the
  total-since-init precipitation. Never difference the bucket.
- **Store.** `.cache/weather_field/<MODEL>/<YYYYMMDDHH>.npz`, compressed,
  planes per step: cloud % (u8), run-total precipitation and snow water
  (u16, 0.1 mm), the rain / snow / ice flags (u8), °F × 10 and hPa × 10 (i16);
  the same planes on the wide grid under a `w_` prefix, and a per-step `wok`
  flag (see The wide grid).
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
    id answers 409. `&wide=1` on the data route serves the same frames on the
    wide grid (see The wide grid).
- **Rain / snow / ice.** ECMWF: snow water is its `sf` field, ice is the
  non-snow part where `ptype` is freezing rain, ice pellets or freezing
  drizzle at the step's ends. GFS has no accumulated-snow field: the step's
  precipitation is split by its type flags at both ends (no flag set: snow at
  or below 33.5 °F). Snow depth is snow water × 10. Sleet and freezing rain
  are shown together as ICE.
- **`LOCATIONS`** holds the eight pins (geocoded 2026-12-10). They are not in
  `regions.yaml`: that file is regions, buoys and surf spots, and its
  consumers iterate it. `/api/config` no longer carries their bounding box
  (`weather_bounds`): the dashboard read it to warm this page's tiles, and
  it was removed after the warm-up (see Loading).

### The wide grid (v3.0.2)

The map's `minZoom` is 4, three levels out from its default 7, and the
0.25° envelope covers only the middle of that view. Every plane is therefore
also kept on `wind_field`'s wide grid: 1° over 6–62° N × 102–34° W, 57 × 69
points (`wf.W_GRID`; `docs/map.md` § The wide grid has the sources, the
costs and the check that the two grids agree). On the production Mac mini since 2026-12-14; the updaters backfilled it into the runs stored before then after the restart.

- **Where it comes from.** GFS: `wf._gfs_wide` asks NCEP's 1° file for
  the wide box on the 3-hourly steps (`wf._wide_due`), the same variables
  as the 0.25° request. One step measured 2026-12-12 at f006: the
  envelope 78 KB, the wide box from the 1° file 42 KB; the wide box from
  the 0.25° filter, the first version, was 625 KB and was dropped. ECMWF
  and the GFS AWS fallback are global 0.25° fields, and the wide grid is
  cut from the same records. `_decode_all(buf, which)` cuts `a` (the
  envelope), `aw` (the wide grid) or `both`; `_planes(model, recs, step,
  wrecs)` returns `FIELDS`, plus the same names under `w_` (`WIDE`) when
  `wrecs` has them. A 1° request that fails or is not yet published leaves
  the step stored without its wide planes and it is asked for again on a
  later pass.
- **Store.** The `.npz` gains the `w_` planes, quantised as the others,
  and `wok`, one flag a step: whether that step came with the wide grid.
  It is false by design on GFS's steps that are not 3-hourly. `complete`,
  and the "already fetched" test in `_fetch_run`, read it as
  `wok or not wf._wide_due(model, step)`. A file written before the wide
  grid loads with `wok` all false and zero planes, so the steps due the
  wide grid in the two newest cycles are fetched again, once, after the
  deploy; an older run still in its 36 h serves without wide frames.
- **Frames.** A frame's `w` is its own step's `wok`; a frame without the
  wide grid goes out as `W_STEP_BYTES` of zeros. `_wide_run(run)` is a
  view of the run restricted to the steps that carry the wide grid, their
  planes under the plain `FIELDS` names, so precipitation is differenced
  between those steps (`_rate_type(model, wr, j)`, the same `_intervals`):
  a GFS wide frame's rate is over the three hours ending there. Wide
  pressure is not thinned: the grid is coarse already
  (`_frame_bytes(..., thin=1)`), so `W_STEP_BYTES` is `W_NY × W_NX × 5`,
  three u8 planes and two bytes of pressure a point.
- **Meta and route.** `meta.wide` = `{grid, grid2, step_bytes, chunks}`
  (`grid2` is `grid`, pressure being at full wide resolution), each frame
  carries `w`, and the series id's tag hashes `w` with the run and lead, so
  a step gaining its wide grid is a new id.
  `/api/weather_field/data?model=&series=&wide=1&chunk=k|step=i` serves it,
  chunked on the same bounds as the envelope's frames.
- **The page.** `WX.field.needWide(bounds)`, called on `moveend zoomend`,
  starts the wide fetch the first time the map's bounds reach past the
  envelope, for every model loaded then or later (`loadWide`: the frame nearest
  `now_index` that carries the wide grid, then the chunks; a failure is logged and leaves the
  envelope's frames standing). `WX.field.frame` returns the envelope's
  planes with `wide` beside them: the wide planes of the nearest loaded
  frame that has them (`wsrc`, decoded once and cached on that step as
  `wf`), since only some frames carry the wide grid. It is a new object
  when that source changes, so the map repaints. `paintRaster` paints the wide frame first and
  the envelope over it when the canvas reaches past the envelope.
  `paintLines` reads all its pressure from the wide grid when the view
  reaches past the envelope, so no isobar breaks at the seam, and there an
  H / L centre is the extremum of a 7° window (4.5° on the envelope's
  half-resolution grid). The page's `WindField` copy does the same for the
  particles (`WindField.needWide` on the same events).

## `templates/weather.html`

- **Stylesheet.** The dashboard's own `<style>` block is read out of
  `templates/index.html` by the route (`_dashboard_css`, cached by mtime) and
  inlined first, so tokens, bars, the mode switch, the table frame and the
  phone / tablet layouts have one source. The page's own rules follow it. A
  change to the dashboard's CSS reaches `/weather` on the next request; check
  both pages.
- **Menus.** `{% set mode = 'weather' %}{% include '_menus.html' %}` puts
  the four menus' markup and the `Menus` / `installSwipeDown` script on the
  page; `docs/dashboard-landmarks.md` § Menus describes them. The partial
  is shared, not copied, so there is nothing to keep in step; its CSS comes
  with the inlined stylesheet. This page's side:
  - `mode` leaves out SIDE BY SIDE and the history button, gives the theme
    tile the id `#wx-more-theme`, and puts this page's key in the legend.
  - The click handler in `boot()` opens MORE from `.footer-btn` and
    `.mob-pref-btn` (`Menus.open('more')`) and handles `#wx-more-theme` and
    `#pref-res`; `Menus.on('more', syncControls)` relabels the tiles before
    the menu shows. Tiles are relabelled with `Menus.label` (the glyph goes
    in its own slot), never with `textContent`.
  - The legend's `#wx-more-key` is filled with `T.moreKey()` at boot and
    again on a theme change. A tap on the map's legend (`.wx-legend`) opens
    the legend pop-out.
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
- **Rest view.** `weatherRestView()` is this page's alone (the dashboard's
  copy placed the tiles the removed warm-up fetched, and is gone). It is
  this page's first view and where RECENTER returns. Above 600 px it is the
  pins' bounds with padding for their chips, integer zoom as
  `_getBoundsCenterZoom` gives it. On phones it is the dashboard's phone
  overview (40.70, −72.35, zoom 7: `MAP_CENTER_MOBILE` / `MAP_ZOOM_MOBILE`,
  repeated as literals); on a map
  too short to hold the northernmost pin (375 × 667 and smaller) the centre
  moves north just enough to put that pin 20 px inside. A mode switch made
  in place then sets the map to the centre, zoom and bearing the visitor
  left the other mode on, at every width (see Switching modes). The page
  does not override the phone map's height: the box is the dashboard's in
  both modes, pinned between the header and the bars, and the map's height
  inside the frame is the pixels the window measured for its own
  (`--peer-map`; `docs/dashboard-landmarks.md` § Phone content box), so it
  is the same to the pixel whichever page is the frame. Tablet portrait
  still has its own basis
  (`body[data-variant="c"].sbs .map-section`, 39 % against the dashboard's
  44 %), which is what keeps all eight rows in view at 744 px.
- **Pin chips on phones.** A chip sits at its pin's `label_side`. After each
  render and on every `moveend`, `M.updatePins` resets it there and measures
  it: one that would cross the map's left or right edge moves above its pin
  (below, when there is no room above), one that would cross the top edge
  moves below, and a moved chip is slid sideways (`margin-left`) to stay 3 px
  inside. A chip the selected pin's chip covers is hidden.
- **Pin chips read what the cells read.** Wet: the amount at the map's hour
  (snow as depth) with `″`, `/h` off phones, and the type's glyph, and the
  pin's dot takes the precipitation's colour. Dry: the cloud % and the cloud
  glyph. The temperature follows on desktop and iPad, and on phones for the
  selected pin only.
- **Map layers**, bottom to top: base tiles, the raster (pane `windRaster`,
  350: the sky under broken cloud, precipitation over it), coast tiles
  (380), isobars every 4 hPa with H / L (390), particles, pins. Cloud is
  drawn as broken cloud: a rank-equalised noise tile thresholded at the
  cover, so the share of sky painted tracks the model's figure. The tile
  style comes from the route (`bathy.STYLE`), never a literal. The map's
  `minZoom` is 4, as the dashboard's; past the 0.25° envelope it draws the
  wide grid (see The wide grid, above).
  - **Buoys.** The dashboard's buoys, drawn by the dashboard's own code
    (`templates/_swell_marks.html`, included by both pages): the purple
    dot, an arrow into it for the first partition and for a second one that
    is big enough, in their categories' colours, and the `Xft @Ys` labels
    with the same collision avoidance. `M.loadBuoys()` takes the config
    (the spots and the category scheme) from the dashboard's inlined
    `__INLINE_CFG` when this page is its frame, else from `/api/config`, and
    the swell from `/api/forecast/<model>`, the dashboard's own payload,
    through `sharedJson` (see Loading). `M.loadBuoys(true)`, from a
    `reload()` that found a new series, fetches the swell again; the old
    readings stand until the new land;
    `M.updateBuoys()`, called from `apply()` and on `zoomend`, takes each
    buoy's record nearest the map's time (none when it is more than 3 h
    away), turns it into arrows as the dashboard's forecast branch does
    (`_displayComps`, `swellArrowsOf`; a reading filtered from the table is
    a muted arrow with no label) and calls `drawSwellArrows`, seeding the
    label placer with the pins' chips so the labels keep off them. One
    difference from SURF: the reading is always the model's, at NOW too,
    where the dashboard shows the buoy's own. Times are matched on Eastern
    wall clock: `WX.wallMs` of the map's time against the record's `time`
    string. The layer is redrawn only when the readings, the zoom or the
    theme change. Nothing of this reaches the table. See Loading for when
    it is fetched.
  - **The raster is always the sky** (see Sky colour): `paintRaster` works
    out the sun per pixel as `sin(elevation) = sl[row] + cl[row] × cha[col]`
    (latitude and longitude tables built once a paint from `WX.sun`) and
    reads the colour and alpha from `WX.skyLut()`, so the terminator crosses
    the map. Alpha runs from the theme's `clearA` (day / horizon / night) to
    `cloudA` with the cover.
  - **Inks follow the sky.** `lightInk(lat, lon)` is true in dark theme, and
    in light theme where the sun is below −2.5°.
    `paintLines` draws each isobar level as two paths, dark ink and light,
    chosen per grid cell, and the label plates and H / L take the same test;
    H and L are stroked in the other ink so the letter keeps its edge over
    precipitation.
  - **The coast pane is blended `multiply` in light theme** (set in
    `apply()`): the coast tile's white land wash read as cloud and left land
    paler than sea at night; multiply drops the wash and keeps the line.
    Dark theme leaves the blend alone. Not seen on a real iPhone; if a pane
    blend misbehaves there, fade the pane instead.
  - **Precipitation** is composited over the sky in the same pixel (see
    Precipitation colours): the wet colour from a per-type lookup table
    (`WX.wetLut`), with flecks for snow, hatching for ice and stripes of
    rain and snow for a mix, all anchored to the chart.
- **Table.** Rows are the pins, columns are time from now (the first column
  is NOW). One cell says three things (`cell()`): the headline (`.wx-h`) is
  what falls, else the cloud cover; the line under it (`.wx-s`) is the
  temperature. No day columns in the grid.
  - **SNOW TOTAL column**, only when both models have a storm.
    `WX.snowStorm(pin, m)` is one model's biggest storm at a pin: the run
    of consecutive days with at least `WX.rules.SNOW_DAY` (0.1″) of snow
    each whose summed depth is largest. `WX.snowStorms()` takes no model:
    per pin it returns the two models' totals as a range, `{lo, hi, agree,
    d0, d1, a, b, by}` (`d0`–`d1` the days either storm covers, `by` each
    model's figure as text; a model with no storm there counts as 0), or
    null for a pin with no storm in either. `agree` is true when both
    models have a storm there, the two overlap or touch (one may end the
    day before the other starts) and the smaller total is over
    `WX.rules.SNOW_COL` (2″). The whole result is null unless some pin
    agrees, and with fewer than two models loaded, so one model's storm
    alone never raises the column and it does not change with EURO / GFS.
    When it returns storms, `build()` puts one column between LOCATION and
    the first time column (`th.th-snow`, `rowspan` 2, a snow glyph over
    SNOW TOTAL; `td.wx-snow`). A cell is the range in whole inches (`5–7″`,
    or one figure when the two round alike) over its day span (`SAT`, or
    `SAT–MON`), with the dates and each model's figure in the tooltip:
    filled in the snow colour (`WX.precipColor('snow', 0.12)`, class `big`)
    where the models agree, smaller and unfilled where they do not, a dash
    when neither model has a snow day at the pin. The column is not sticky
    and its cells carry no `data-ci`, so the column highlight, `firstRow`
    and the slider count time columns only, and it scrolls away with them.
  - **Dry**: a cloud glyph and the cloud %, on the sky over that cell's span
    (`WX.dryColor` → `WX.skySpan`: a flat colour, or a gradient sampled
    every 15 minutes when the sun is between −12° and +6° inside the span).
  - **Wet**: the amount in that column in inches (snow as depth) and the
    rain / snow / ice glyph, on that precipitation's colour
    (`WX.precipColor`; a mix is striped). The cloud % joins the temperature
    on the sub line only when the cover is under `WX.rules.CLEARISH` (50):
    rain from a mostly clear sky.
  - **Cell classes.** `wet` or `sky`, plus `lo` when the ink's contrast is
    under 4.5 : 1. A `lo` cell gets weight 800, a three-layer halo of the
    other ink (`--halo`) and its unit at full strength. There is no `dry`
    class and no ruled sheet any more: a dry cell is always the sky.
  - **Ink** is the better of two inks by WCAG contrast against every colour
    under the figure (`inkOn`); for a gradient cell that is the middle half
    of the span, where the figure sits. A sky cell chooses between the
    page's dark and light inks; the worst case is 3.87 : 1 near the horizon,
    which is what `lo` is for. A wet cell chooses between pure black and
    white.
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
    other model's colour for the cell (its precipitation's colour, or when
    it is dry its sky at the cell centre's sun elevation), where the models
    **disagree** (`WX.agree`, `AGREE_*` in `WX.rules`). The precipitation
    rule is applied first: one at ≥ .05″ per 3 h while the other is dry, or
    both wet with one ≥ 2.5× the other and ≥ .10″ per 3 h, or rain against
    snow / ice. The cloud rule (one ≤ 25 % and the other ≥ 75 %) applies
    only when both models are dry. No chip means the models tell the same
    story. (On the run of 2026-12-11 the two rules, then applied in separate
    views, marked 11 % of cells for cloud and 12 % for precipitation; the
    merged rule has not been counted.)
- **Sun rail.** One strip under the time header for the selected pin, spanning
  every column: the clear sky from night through twilight to day
  (`WX.skyStops` at 10-minute steps), and
  the four events marked where they fall (dawn reads "first light | sunrise",
  dusk "sunset | last light"). Drawn after the table from the measured width
  (`T.drawRail`), redrawn on resize.
- **Day deck.** Ten or eleven cards for the selected pin above the table on
  desktop and iPad (sky strip, hi / lo, totals, the four times, gold when
  clear); on phones a sheet opened from the location's name (`.c-sheet`,
  below). A card takes the
  table and the map to that day. The strip (`dayStrip`, one path) is the
  day's 24 hours, each its cell's colour: the precipitation's where
  something falls, else the sky at that hour's middle under the model's
  cloud.
- **The phone sheet** (`.c-sheet`, a row per day).
  - It slides up only when a tap opened it: the tap sets `sheetAnim`,
    `showSheet` adds `in` to `.c-sheet-wrap` (`c-sheet-in`, 0.22 s; the
    backdrop fades in) and clears the flag, so a rebuild puts the open sheet
    back without motion. Off under `prefers-reduced-motion`.
  - The swipe is `installSwipeDown(sheet, opts)`, the helper in
    `templates/_menus.html` that the menus' bottom sheets use, bound to the
    `.c-sheet` element each time `showSheet` inserts it. A downward drag
    that starts on the grab bar, on the head, or on the rows when they are
    scrolled to their top (`opts.scroller`: the `.c-rows` box) moves the
    sheet with the finger and fades the backdrop (`opts.back`). Released
    past 70 px, or on a flick (over 24 px at more than 0.5 px/ms over the
    whole drag), it slides out and closes (`opts.dismiss`); short of that
    it springs back. A drag on rows that are mid-scroll is a scroll, and
    from the rows only a pull down of more than 6 px takes over.
  - Never bind it to the table's host. The earlier `installSheetSwipe` did
    (it is gone): its non-passive `touchmove` listener sat on the host, so
    every scroll of the weather table waited on script.
  - The grab bar (`.c-grab`) is a 34 × 4 px bar drawn in a 140 × 24 px touch
    target; a tap on it, on the backdrop or on ✕ closes the sheet
    (`data-close`). The bar and the head have `touch-action: none`.
- **Keys.**
  - The map's legend (`M.updateLegend`) is one horizontal band along the
    foot of the map (`.wx-legend`; the bottom-right control corner is
    stretched to the map's width, RECENTER floats right above it): the
    displayed time, then four groups, SKY (clear → cloud under the sun at
    the map's centre), RAIN (a log axis, .01 to 1″/h), SNOW (with its
    flecks) and ICE (with its hatching), the last two ticked light / heavy.
    On phones SNOW and ICE lose their ticks. There is no MIX or DRY row.
    A tap on it opens the legend pop-out (`Menus`, a capture-phase click
    on `.wx-legend`).
  - A one-line strip under the table (`T.key`; desktop and iPad, nothing on
    phones) explains the three readings with a specimen each (cloud cover,
    the amount falling in the hour or the 3 hours, temperature), then day
    and night sky swatches, rain, snow and ice swatches, the clear-sunrise
    chip and the asterisk. Under 1280 px the sky, snow and ice swatches
    (`.c-wide`) drop out, and at 1100 px and narrower "sunrise / sunset"
    shortens to "rise / set".
  - The legend pop-out (`#legend-modal-overlay` in `templates/_menus.html`;
    a tap on the map's legend, or the link in site info; no tile in MORE) holds the key
    (`#wx-more-key`, still `T.moreKey()`), which says the same in sentences:
    a dry cell is the sky and reads the cloud cover with the temperature
    under it; a wet cell takes the precipitation's colour and reads the
    amount with the temperature under it, the cloud cover added only under
    50 %; then the two chips, and how snow, ice and a mix read (examples,
    labelled as such). Under it are three notes on the map (the sky and
    what falls, the isobars and the wind strokes, the buoys) and
    the complete data provenance, the same list as on SURF. MORE itself no
    longer carries the key or the sources.

## Sky colour

One function colours every sky on the page: `WX.sky(cloud %, elevation°)`.
The map, the dry cells, the agreement chip, the sun rail, the day strips, the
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

## Precipitation colours

One style, drawn over the sky: rain green to yellow to red, snow violet with
flecks, ice pink with hatching, a mix striped rain and snow; none of them a
colour the sky uses. It is the `sky` candidate of the four that sat behind a
temporary switch earlier in v3.0.2. The switch is gone: `WX.pstyles`,
`WX.setPstyle`, `?pstyle=`, `localStorage['wx-pstyle']`, the More modal's
PRECIP COLOURS (PREVIEW) row, the `now`, `radar` and `ground` styles and
`WX.groundLut`.

The style is one constant, `WET`: `floor` and `edge` (the rate-plane code
where wet starts and the codes it fades in over), and a light and a dark
palette, each with `rain` / `snow` / `ice` stops (rate in in / h, colour,
the map's alpha), the `fleck` and `hatch` colours and `tok`, the text tokens
set on `body` (`--c-rain`). `WX.ps()` returns it and `WX.psP()` its palette
for the theme, and everything that paints precipitation reads those:
`WX.precipColor` (`bg`, `fill`, which is striped for a mix, and the ink),
`WX.wetLut` (per type, 1024 packed RGBA by rate code × 4), the legend, the
keys, the pin dots and the agreement chip. `WX.dryColor(pin, cloud, t0, t1)`
is the other half: the sky at the pin (`WX.skySpan`, or `WX.skyColor` at one
instant).

## Loading

- The route inlines both models' point series, so the table paints with no
  API round trip; `/api/weather/points` serves refreshes.
- Nothing paints before `boot()` has drawn the page:
  `<link rel="expect" href="#boot-end" blocking="render">` in the head, and
  `<i id="boot-end">` after the last script. Three inline scripts run ahead
  of it: the head's (theme, `<base target="_top">` when the page is embedded,
  the view-transition handlers), one after `<body>`
  that sets `body.sbs` above 600 px, and one after the footer that paints the
  last run stamps from `sessionStorage.cs_stamps_wx` (written by
  `syncControls`).
- The map asks for the frame in view on its own first (`step=`, about 8 KB),
  then the chunks.
- The buoys load after the page is up: `boot()` calls
  `WX.map.loadBuoys()` on a 1.5 s timer, and it does nothing under
  Save-Data. They usually cost no request of their own. The swell is
  `/api/forecast/<model>` for the model in view, the dashboard's whole
  payload (about 800 KB, 113 KB compressed for EURO), fetched through
  `sharedJson(url)` (`templates/_swell_marks.html`): a `Map` on the window,
  reached from the frame through `window.parent`, in which a download
  either mode made in the last 30 s serves the other. The dashboard fetches
  both models' forecasts on every load, so with the two modes loaded
  together this page reuses its copy, whichever of the two is the window;
  it downloads its own only when the dashboard is not there (Save-Data, or
  the frame has not loaded). The config is the dashboard's `__INLINE_CFG`
  when this page is its frame, else one `/api/config` request. A model
  switch (`M.loadModel`) takes the other model's forecast the same way,
  once; a `reload()` that finds a new series takes it again
  (`loadBuoys(true)`), where it used to keep the first copy for the life of
  the page. Measured in the local preview (2026-12-13): the frame's
  forecast and config requests went from two to none. On the production
  Mac mini (2026-12-14) the frame made none.
- A return to the foreground refreshes both documents. The hidden one waits
  4 s (`softRefreshSoon`, `_softRefreshSoon` on the dashboard) so the mode
  on screen goes first. `reload()` takes no argument and says nothing: the
  toasts belonged to the Refresh button.
- Neither page warms the other with fetches any more. The dashboard's
  `_armWeatherWarm` / `_warmWeather` (the server's render, the first frame
  and chunk, the rest view's tiles) and this page's `warmDashboard` (which
  wrote the dashboard's snapshot, `cs_snapshot_v1`) are removed: the page
  that was opened loads the other whole, in a frame, once it is up and idle
  (`ModePeer`, see Switching modes). The dashboard still saves its own
  snapshot (`_saveSnapshot`) and paints from it on a reload.

## Switching modes

- **The other mode is already loaded** (`ModePeer`, one block kept
  identical in both templates; its header comment is the summary). SURF and
  WEATHER are two documents. The page that was opened creates
  `iframe.mode-peer` over itself (fixed, full window, `z-index: 5000`,
  `visibility: hidden` until it has class `on`) with `src` `/?embed=1` here
  and `/weather?embed=1` on the dashboard, about 1.2 s after its own boot
  (`ModePeer.init`, then `requestIdleCallback` with a 4 s timeout), and not
  at all under Save-Data. `init` is called at the end of `boot()` here and
  from `_loader.finish()` on the dashboard (`_armModePeer`). The embedded
  page's own `init` calls `parent.__csPeerReady()`, which marks the frame
  ready.
- **A switch.** SURF here and WEATHER on the dashboard (the switch and the
  phone glyph on each; this page's logo opens site info and is no longer a
  mode link) are caught by a
  click handler on each page; modified clicks fall through to the link. The
  handler calls `ModePeer.go()` first. On the outer page that is `show()`:
  hand the state to the frame (`__csEnter`), stop this page's particles,
  add `on`, then `history.replaceState` to the other mode's path and its
  title. In the frame it is `parent.__csReturn(state)`, which hides the
  frame, stops its particles (`__csLeave`) and lets the outer page take the
  state. Nothing loads and nothing navigates, so the two modes are still
  one history entry and Back leaves them. Measured in the local preview, a
  switch is about 15–70 ms of script; on the production Mac mini
  (2026-12-14, Chrome) 16–79 ms.
- **The state handed over** is an object, `{model, res, t, at, theme,
  view}`, from each page's `carry` hook and taken by its `enter` hook:
  `modeCarry` / `modeEnter` here, `_modeCarry` / `_modeEnter` on the
  dashboard. `t` is the column's Eastern wall-clock time read as UTC ms
  (`WX.wallMs` here, `_wallMs` on the dashboard), or null for now, so it
  lands on the same column in any browser time zone. `view` is the map's
  centre, zoom and bearing, applied on arrival at every width through
  `modeView` here and `_modeView` on the dashboard, one function kept
  identical in both templates: `invalidateSize` (the frame may have been
  laid out at another size), the bearing, then `setView`.
  `modeEnter` here sets theme, model and resolution in one `WX.set`, then
  the view, then lands the time (`landTime(t, true)`: the nearest column,
  by `sliderApplyPct` on phones and `WX.set({t})` on desktop, scrolling the
  table only if that column would open off-screen to the right; with no
  time it returns the page to now), then repaints the map. The dashboard's
  `_modeEnter` lands the time first, then the resolution and the model,
  because its rebuilds keep the time in hand. The selected pin, the
  dashboard's region mode and its history-on are not carried.
- **The hidden side** has `window.__csHidden` set, and
  `WindRenderer._start` refuses to run while it is (both copies), so a
  hidden map draws no particles; `enter` restarts them. Its data keeps
  fresh as before: this page's foreground refresh and hourly check, the
  dashboard's foreground refresh. An embedded page's head script adds
  `<base target="_top">`, so its ordinary links (the reviewer, the More
  modal's pages) open in the window, not the frame.
- **Before the frame is ready** (`go()` returns false: the frame is not
  made yet or still loading, Save-Data, or a frame that failed) a mode link
  is the navigation it was. The handler writes `sessionStorage.cs_mode_carry` = `{model, res, t,
  at}` (no `theme` or `view`) and calls `location.replace`, on the top
  window if the page is embedded. The other page reads the carry once,
  removes it before parsing it and ignores it unless `at` is 0–60 s old.
  Precedence here: `?model=` / `?res=`, then the carry, then the defaults;
  the time lands at the end of `boot()` (`landTime(WX.carryT, false)`).
- **The transition** applies to that navigation only; a switch in place has
  none. The dashboard's stylesheet opts both pages into
  cross-document view transitions (`@view-transition { navigation: auto }`,
  inside `prefers-reduced-motion: no-preference`; Chrome 126+, Safari 18.2+,
  a plain navigation elsewhere). The head's `pageswap` / `pagereveal`
  handlers add `html.vt` only while one runs, and the names
  (`cs-header`, `cs-controls`, `cs-map`, `cs-slider`, `cs-mobbar`,
  `cs-footer`) apply only under it: a name makes a stacking context and the
  map wrapper holds Leaflet's z-indexed panes. Groups run 150 ms; the new map
  fades in over the old one in 0.3 s.
- **Not verified on Safari, iOS or the installed web app** as of v3.0.2:
  headless Chrome only. The frame and the switch in place, the sheet's
  swipe and slide, the More modal's motion, the phone bar's sizes and the
  SNOW column have not run on a real iPhone or in Safari either; the
  switch was timed in the local preview (2026-12-12) and on the production
  Mac mini (2026-12-14). The same holds
  for the shared menus (`templates/_menus.html`): MORE as a popover, the
  bottom sheets and their swipe, the legend pop-out; and for the buoys on
  the map, the two-model SNOW column, the pinned phone content box and the
  carried bearing, all checked in the local preview at phone and desktop
  sizes. On the production Mac mini (2026-12-14, Chrome at 1440 and
  375 px) the switch in place with the carried model, time and view, MORE
  as a popover and as a bottom sheet, the legend pop-out, the buoys on the
  map, the pinned phone map box and the zoomed-out map on the wide grid
  all worked; the sheets' swipe, the More modal's motion and the SNOW
  column (no two-model storm in the forecast) were not exercised there.

## Pitfalls

- Do not pace the fetch faster than one step a second or start it before the
  wind field's pass: both share NOMADS and the ECMWF mirrors, and a throttled
  IP costs the dashboard its wind top-ups.
- Do not interpolate or thin accumulated precipitation; difference within one
  run. The wide frames difference between the steps that carry the wide
  grid (`_wide_run`), never across a step that lacks it.
- The wide grid's points must stay points of the model's 0.25° grid, so the
  two rasters agree where the envelope is painted over the wide frame. Do
  not ask the 0.25° NOMADS filter for the wide box: it was 625 KB a step
  here against 42 KB from the 1° file.
- The mode buttons are not `.sw-btn`, and the dashboard's `setModel()` clears
  `.active` only from `.sw-btn[data-model]`.
- Every sky colour comes from `WX.sky`, every sun position from `WX.sun` /
  `WX.elev`, every precipitation colour from `WX.ps()`. Do not add a second
  ramp, a second solar function or a literal colour in a consumer.
- `ModePeer`, `modeView` / `_modeView`, the foreground refresh's 4 s wait
  for the hidden side, the
  `cs_mode_carry` handlers, the
  `__csHidden` test in `WindRenderer._start` and the view-transition names
  exist on both pages; change them together. `#boot-end` stays after the
  last script.
- The menus are not copied: change them in `templates/_menus.html` and
  both pages follow. Do not put a menu's markup or script back into either
  template.
- Bind `installSwipeDown` to the sheet, never to the table's host or
  anything else that scrolls.
- A new piece of state that should survive a mode switch goes in both
  `carry` hooks and both `enter` hooks; the `cs_mode_carry` fallback is
  separate and carries less.
- Each page runs whole inside the other's frame. Do not add a
  `frame-ancestors` or `X-Frame-Options` header that would refuse a
  same-origin frame, and do not let the hidden side animate.
