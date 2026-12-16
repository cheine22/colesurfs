# The map (v2.0)
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

### wind_field.py — the gridded wind

Pulls the models' own 0.25° 10 m u/v AND gust straight from GRIB: GFS
through NOMADS' grib filter (a subregion cut of UGRD/VGRD at 10 m + GUST at
the surface over the envelope, `BOX`, 32 KB a step measured 2026-12-12 —
since v3.1 over both coasts' boxes, `BOX_BOTH`, 99 KB;
AWS `noaa-gfs-bdp-pds` `.idx` byte ranges as the fallback), ECMWF IFS through the open-data `.index` files + byte ranges
(global `10u`, `10v` and the gust — `10fg` to +90 h and on the 6-hourly tail, `10fg3` from +93 to +144 — per step, ~3 MB) from Google's mirror
(`storage.googleapis.com/ecmwf-open-data`), then AWS, then `data.ecmwf.int`
— ECMWF's own server answers bursts with 429 and the AWS mirror with 503
Slow Down. EURO steps are paced one a second. Steps: GFS hourly to 120 then
3-hourly to 240; ECMWF 3-hourly to 144 then 6-hourly to 240 (06/18Z stop at
90). Each run is decoded with eccodes (`_decode` normalises row order N→S
and longitudes to −180..180; `_cut` slices the envelope 30–48° N × 82–55° W,
73 × 109), quantised to 0.05 m/s int16 (`SCALE` 20; gust `NO_GUST` = −1
where a step has none — an ECMWF +0 h `10fg` is a constant field and GFS
`GUST` can sit under the 10 m wind, which `sample()` floors) and written to
`.cache/wind_field/<MODEL>/<YYYYMMDDHH>.npz` as soon as its first steps
land, with a per-step `gok` flag (fetched by the gust-aware fetcher). A file
from before gusts loads with `gok` all false, so the updater refills the two
newest cycles with gusts and the older ones keep serving the past gust-less
(gust `—` in those history cells). Runs are kept `KEEP_DAYS` = 4 days (the
composite only reaches back 3).

#### The west box (v3.1, /socal)

`/socal` needs the same 0.25° field over Southern California, so each step
also keeps a west box: `X_LAT_N, X_LAT_S, X_LON_W, X_LON_E` = 42, 28, −130,
−112, `X_NY` × `X_NX` = 57 × 73 (`X_GRID`), cut by `_cut(field, west=True)`
from the same records as the envelope. NOAA's 0.25° filter is now asked for
the box around both (`BOX_BOTH`: 28–48° N × 130–55° W; `BOX`, the
envelope alone, stays what `weather_field.py` asks for): one request a step as
before, 99 KB instead of 33 KB (measured 2026-12-16 at f012; the two boxes
asked for separately are 33 + 16 KB, but that doubles the request rate
against NOMADS' per-minute limit). ECMWF and the GFS AWS fallback are global
fields already. A run's `.npz` gains `xu`, `xv`, `xg` and a per-step `xok`;
`complete` and `_fetch_run`'s "already fetched" test require `xok`, so the
two newest cycles are fetched again once after the deploy (as for the wide
grid) and older runs have no west steps — `series(model, "west")` skips
those, so the west map's past starts at the deploy. The west series has no
wide grid (`meta.wide` is null: past the box the map is bare), its step
labels are Pacific time, and its series id carries `-west`.
`/api/wind_field/meta|data?coast=west` serve it; `sample(…, coast="west")`
reads it for the west spots' table winds.

#### The wide grid (v3.0.2)

Both maps have `minZoom: 4`, three levels out from the default 7, and at
that zoom the envelope is a patch in the middle of the view. So each step
is also kept on a second, coarse grid: `W_LAT_N, W_LAT_S, W_LON_W, W_LON_E`
= 62, 6, −102, −34 (6–62° N × 102–34° W, south of the Caribbean to
Labrador, Oklahoma to the mid-Atlantic) at `W_STEP` = 1.0°, `W_NY` × `W_NX`
= 57 × 69, described to the page by `W_GRID`. On the production Mac mini
since 2026-12-14; the updaters backfilled it into the runs stored before then
within about ten minutes of the restart.

- **Where it comes from.** GFS: NCEP's own 1° files, through a second
  NOMADS filter (`NOMADS_1P00`, `filter_gfs_1p00.pl`, file
  `pgrb2.1p00.fHHH`, subregion `W_BOX`), in `_gfs_wide`, and only on the
  steps where `_wide_due(model, step)` is true: every ECMWF step, GFS
  steps divisible by 3 (the 1° files are 3-hourly). The 0.25° filter is
  asked for the envelope only (`BOX`), as before v3.0.2. ECMWF, and the
  GFS AWS fallback, already download a global 0.25° field, and
  `_uvg_from(buf, wide)` cuts the wide grid from the same records:
  `_cut(field, True)` works out the stride from the field's own spacing,
  every fourth point of a 0.25° field, every point of a 1° one.
- **What it costs.** One GFS step, measured 2026-12-12 at f006: the
  envelope from the 0.25° filter 32 KB, the wide box from the 1° file
  17 KB. Asking the 0.25° filter for the wide box, the first version of
  this, was 269 KB a step and was dropped. A GFS run is about 18 MB for
  the envelope plus about 5 MB for the wide grid (81 three-hourly steps),
  where the dropped version would have been about 144 MB.
- **The two grids agree where they meet.** A wide point is a point of the
  model's 0.25° grid. For ECMWF it is the same record's value. For GFS it
  is NCEP's 1° file, which carries the same values at those points:
  checked on live data, the largest difference was 0.008 m/s in u (and for
  `weather_field.py`'s planes 0 in cloud and 0.001 hPa in pressure).
- **A missing 1° file does not hold a step back.** A failed or unpublished
  1° request leaves the envelope's step in place with `wok` false, and the
  step is asked for again on a later pass.
- **Store.** A run's `.npz` gains `uw`, `vw` (int16, as `u` / `v`) and a
  per-step `wok` flag, which is false by design on GFS's steps that are not
  3-hourly. `complete`, and the "already fetched" test in `_fetch_run`, read
  it as `wok or not _wide_due(model, step)` (beside `gok`, as before). A
  file written before the wide grid loads with `wok` all false, so the
  steps that are due the wide grid in the two newest cycles are fetched
  again once after the deploy, and older runs keep serving the past with
  no wide field there.
- **Gust is not kept on the wide grid**, and `sample()` (the table's spot
  winds) never reads the wide grid: the table, the ratings and the widgets
  are the 0.25° envelope only.
- **Series and route.** `series()` meta gains `wide: {grid, chunks}` (the
  same chunk bounds as the envelope's, `_encode` with the wide shape) and
  each step a `w` flag, set only where that step has the wide grid; the
  id's content tag hashes `w` with the run and lead, so a step gaining its
  wide grid is a new id.
  `/api/wind_field/data?model=&series=&wide=1&chunk=k|step=i` serves it.
  A step with `w` 0 goes out as zeros and the page leaves it out.
- **The page fetches it lazily.** `WindField.needWide(bounds)`, hooked to
  `moveend zoomend`, does nothing until the map's bounds reach past the
  envelope; from then on every model's series also loads its wide steps
  (`_loadWide`: the step nearest `now_index` that carries the wide grid,
  then the chunks; a failure leaves the fine field standing). A visit that never zooms out never asks for it.
  See Frontend wind for how the raster and the particles use it.

`update()` runs every 10 min (`start_updater`, a daemon thread; `_loop`
loads the disk store first) and fetches or tops up the two newest cycles
that should be published (`READY_AFTER`: GFS +3 h 30, EURO +6 h 40; cycles
00/06/12/18Z), stopping at the first unpublished step past +24 h since
sources publish in order (a lone skipped file is tolerated; three misses in
a row stop the pass).

`series()` composites the newest run for every valid hour in [now − 3 d,
newest run + 240 h] — newest-run-wins, hours beyond +48 h and past hours
kept 3-hourly, the first 48 h at the model's cadence — and pre-builds gzip'd
chunks (A: now − 3 h → +48 h, B: the tail, C: the past). Cached until a run
changes or an hour passes (the window and `now_index` move). The series id
is `{model}-{newest run}-{n steps}-{YYYYMMDDHH}-{blake2b tag}`; the tag
hashes which run supplies each step, so a top-up that only re-sources hours
the previous cycle already covered is a new id. Wire format `_encode`: per
field, int16 x-deltas within each row (first column raw), the high bytes of
every value then the low bytes; the client prefix-sums each row (int16
wraparound cancels exactly). Only u and v go over the wire (and, on request,
the wide grid's `uw` / `vw`); the gust plane (`g`) and the step epochs (`ms`)
stay server-side for `sample()`.

`sample(model, points, times_ms)` is the table's read of the series: for
each epoch it takes the two bracketing steps (`searchsorted` on `ms`),
lerps u and v, reads the four grid corners bilinearly and takes
`hypot` / `atan2(−u, −v)` from the interpolated components — the same
arithmetic as `WindField.fieldAt` + `WindRaster.render` under the spot's
pixel, so the cell and the colour agree to rounding. NaN outside the series
window or the grid; gust from whichever bracketing step has one, floored at
the speed, NaN when neither does. **Keep `sample()` and the page's
interpolation identical** — if one changes (e.g. nearest-step instead of
linear), change both.

Routes (app.py): `/api/wind_field/meta?model=` (grid, steps with local ISO
+ epoch ms + run + lead, `now_index`, chunk layout, runs; 503 until the
first run lands), `/api/wind_field/data?model=&series=&chunk=k|step=i`
(`&wide=1` for the wide grid's planes;
409 when the series id moved — the client refetches meta; cacheable
`public, max-age=86400` because the id is in the URL, the one `/api/`
exception in `_add_cache_headers`), `/api/wind_field/status`. Nothing here
touches Open-Meteo. `python wind_field.py [GFS|EURO]` runs one pass by hand.
`/api/region_wind?model=&past_days=` (wind.py) is where the series meets
the table.

### bathy.py — basemap and coastline tiles

Per tile, raw float32 elevation from NOAA NCEI `DEM_global_mosaic`
(exportImage, no key — NOT `DEM_all`, which is coastal-only and sparse/wrong
at zoom ≤ 6), fetched with `MARGIN` (32 px at the 2× render) of neighbour
context. `STYLE` is `"v6"`; bump it for ANY palette / ramp / mask / line
change — the route sends immutable cache headers and 404s any other style.

Styles: `dark` / `light` (the base: land painted flat from the cleaned
mask, sea shaded by depth — half the ramp across the shelf 0–200 m, half
down the slope to 4 km) and `coast-dark` / `coast-light` (transparent except
an anti-aliased line on the land/sea boundary — black in both themes — plus
a translucent land wash, `COAST[*]["wash"]`, lighter and muted so land
stands apart from the sea), drawn ABOVE the wind colour field so wind shows
over land and the coast stays a clean edge. `?dpr=1|2` picks the variant:
the dpr-2 (retina) coast tile is emitted at the full 2× render, 512 × 512 px,
with no downsample (`COAST_HALF_WIDTH[2]` = 2.8 px at that render), so a
DPR-2 screen is 1:1 and a DPR-3 phone downsamples instead of blurring a
256 px tile up — a crisp ~1 CSS px line; the dpr-1 variant is box-filtered
2× → 1× to 256 px (`COAST_HALF_WIDTH[1]` = 2.6). `COAST_EDGE` keeps the core
crisp. The base tiles are always box-filtered to 256 px. One line weight at
every zoom — the mask cleanup is what keeps zoom ≥ 10 quiet.

`_coast_mask` cleans the raw 0 m contour in METRES before tracing, with
floors so a rule under a pixel is skipped rather than rounded up (Block
Island would otherwise vanish at zoom 7): scipy opening removes land
specks/hairlines < ~40 m (≤ 4 iterations), closing fills creeks < ~120 m
(≤ 6), enclosed ponds < 0.25 km² are filled, islands < 1.5 km² dropped —
`hole_px` / `speck_px` clipped to [4, `MAX_COMPONENT_PX` = 600] so a
component is only ever removed when every neighbouring tile's margin window
sees all of it too (that is what keeps seams clean); components touching the
window edge are kept. Pond filling is by size, not edge contact, so a pond
straddling a seam is treated alike on both sides. The base tile paints land
from the same mask (`_render(elev, theme, mask)`), otherwise filled creeks
ghost through the wind field as dark lines.

One NOAA fetch covers a `BLOCK` × `BLOCK` (2 × 2) group of tiles plus margin
and renders every variant of each (`_render_block`); NOAA is tried twice
(10 s connect, 45 s read, 1.5 s apart).

**Rendering never runs on a request thread (v3.1.3).** Before, a missing
tile was fetched and rendered inside the request, behind a per-group lock,
with three 60 s tries and a single-tile retry: with NOAA failing, one
`/socal` visit (every SoCal tile uncached) filled all 16 Waitress threads
and the whole site stopped answering (2026-12-16; reproduced offline,
`/robots.txt` 33 s median, Waitress at its connection limit). Now renders run
on a pool of `RENDER_WORKERS` (2), single-flight per group (`_submit`); a
request waits at most `RENDER_WAIT_S` (4 s) for its group and only `WAITERS`
(6) requests wait at once — the rest, and anything the pool can't take
(`MAX_QUEUED`), get `TileUnavailable` → **503 with `Retry-After: 30`** at
once while the render goes on. A group whose render failed isn't tried again
for `FAIL_BACKOFF_S` (10 min); `BREAKER_FAILS` (3) failed renders in a row
open that source's breaker (`source_available(src)`) for `BREAKER_OPEN_S`
(5 min) in which nothing is fetched from it. Same offline storm afterwards:
`/robots.txt` 5 ms median whether NOAA fails fast, hangs 30 s, or is healthy
(then all 50 visible tiles render within 11 s).

**Fallback source (v3.1.5).** NOAA's GIS server went down on 2026-12-16
(every endpoint 503, "maintenance downtime"), before any SoCal tile had
been rendered, so /socal's map was blank. A group NOAA can't serve is now
rendered from AWS Terrain Tiles' GeoTIFFs (`AWS_TILES`; 512 px per tile, the
render's own resolution, same Web Mercator tiling; int16 metres, DEFLATE,
horizontal predictor → `_parse_tiff_i16`): the group's tiles and the ring
around them, mosaicked and cut to the margin (`_fetch_elev_aws`). Such a
group is **provisional** — a marker under `provisional/<z>/<bx>_<by>`, its
tiles served with `max-age=PROVISIONAL_MAX_AGE` (1 h) instead of immutable —
and prewarm renders it again from NOAA once NOAA answers (`upgrade=True`:
NOAA or nothing), which drops the marker. The marker is written after the
AWS fetch and before the first tile (`_render_block`'s `before_write`), so a
tile asked for mid-write never goes out immutable (v3.1.9), and a failed
fetch leaves none. Offline storm with NOAA failing
and AWS real: all 50 visible tiles in 23 s, `/robots.txt` 4 ms median; both
failing: immediate 503s, 4 ms.

PNGs persist under `.cache/bathy_tiles/<STYLE>/<style>[@<dpr>x]/z/x/y.png`,
zooms 4–13 (`ZMIN` 4 = the page's minZoom, `ZMAX` 13 = its maxZoom 12 +
detectRetina) inside an envelope (`_in_envelope`, so the route is not an
open proxy). The envelope depends on the zoom (v3.0.2): up to `WIDE_ZMAX`
= 7 (the view's zoom 6 on a retina screen) it is `WIDE_ENVELOPE`,
140–0° W × 8° S–66° N, the fields' wide box with room for a desktop map at
zoom 4 to fill its corners; deeper zooms keep the original 86–55° W ×
28–50° N and, for `/socal` (v3.1), `WEST_ENVELOPE` 125–114° W × 30–37.5° N,
so past zoom 7 the map is drawn only inside those: the wide area
is for looking at from afar, not for zooming into. `WIDE_FIELDS` is the
fields' own wide box (`wind_field.W_*`), and `_wide_tiles()` lists every
tile under it at zooms 4–7 (about 950 tiles, 240 groups); `prewarm()` ends
with a "wide" pass that renders them, so panning the zoomed-out map does
not wait on NOAA. Tiles outside `WIDE_FIELDS` but inside `WIDE_ENVELOPE`
still render on demand. `STYLE` was not bumped:
no existing tile changed. The route:
misses (out of range, 404), not-yet-renderable tiles (503) and failures
(502) are sent `Cache-Control: no-store` so no edge ever caches one; hits are
`public, max-age=31536000, immutable`.

`prewarm_async()` starts `PREWARM_DELAY_S` (3 min) after boot, so the
warmer and the wind updater go first, and renders one group at a time
through the same pool (pages and prewarm together never fetch more than
`RENDER_WORKERS` groups from NOAA at once), `PREWARM_PAUSE_S` apart: the
default view (desktop + phone framing, z 6–9) and every regional view (its
zoom and zoom + 1 for retina) first (both coasts'), then the whole `CORE` box
(−76..−68.5, 38.3..43.6) at zooms 6–11, then `WEST_CORE` (−120..−117,
32.9..34.7) the same way, then the "wide" pass (`_wide_tiles()`, zooms 4–7
under `WIDE_FIELDS`), then every provisional group on disk
(`_provisional_groups()`, wherever it was drawn, a page's render included)
again from NOAA, until NOAA's breaker opens (v3.1.10; before, only groups in
prewarm's own lists were redrawn). It stops while the breaker is open and
tries the rest again every `PREWARM_RETRY_S` (30 min) until every group is
on disk from NOAA.

### The page's tile handling (index.html § 3)

- `_tileStyle()` reads `CFG.tile_style` — never hard-code the version; a
  stale literal 404s every tile after a style bump. `_tileUrl()` →
  `/tiles/bathy/<style>/<dark|light>/…`, `_coastUrl()` →
  `/tiles/bathy/<style>/coast-<theme>/…?dpr=<1|2 by L.Browser.retina>`;
  `_tileOpts` = `maxZoom 12, detectRetina`. The map itself is created with
  `minZoom: 4` (§ 16 `initMap`; `/weather`'s map has the same).
- `_tileRetries(layer)` (`/weather`: `tileRetries`, the same rule since
  v3.1.9) re-requests a tile that errored up to 6× with
  backoff (1.5 s doubling to 30 s, about a minute: a tile still rendering
  answers 503 at once) and an `r=` cache-buster so the browser can't hand
  back the failed response — Leaflet itself never retries; the outline must
  never be seen to vanish.
- `_prefetchTiles` warms the browser cache on moveend/zoomend (600 ms
  debounce): the ring just outside the viewport at the current zoom (pad
  0.6), the viewport one zoom in, a ring one zoom out (pad 0.5), both
  layers; `fetchPriority` low, four at a time, the queue rebuilt on every
  move (a generation counter abandons the old one), abandoned if > 260 tiles.
  A failed prefetch (the server hasn't rendered this ground) empties the
  queue and pauses prefetching for a minute (v3.1.3; `/weather`'s
  `prefetchTiles` since v3.1.9).
  It asks only for zooms 4–13 (literals that repeat `bathy.ZMIN` / `ZMAX`;
  it started at 5 before v3.0.2), on both pages. Immutable caching makes
  the real request free.
- Leaflet attribution is hidden site-wide; NOAA NCEI, NOAA NCEP and ECMWF
  are credited in the legend pop-out's provenance list
  (`templates/_menus.html`, on both pages; site info carries a three-line
  summary and a link to it). CARTO watermarks
  key-less raster tiles ("API KEY REQUIRED"); Esri's gray canvas and terrain
  base were tried and rejected (state names, land relief baked in).

### Frontend wind (index.html §§ 4–6, 8)

Four objects, all fed one field at a time:

- **`WindField`** — loads a model's series from `/api/wind_field/meta` +
  `/data`: the step at `now_index` first (one ~15 KB request → first paint,
  `load()` resolves), then chunks A/B/C in the background, `onUpdate` as
  they land. A generation token (`rec.gen`) lets a superseded stream
  (invalidate / 409 / a second load) exit silently; a 409 or
  `invalidate()` marks the record stale and re-reads meta in 250 ms (not an
  error); real failures retry with backoff `min(60 s × failures, 5 min)`,
  `loading` staying set meanwhile so callers don't pile on. Loaded steps are
  kept when the series id is unchanged. Decodes the byte planes into
  `Int16Array`s; `fieldAt(model, ms)` lerps the two nearest loaded steps
  into `Float32Array` m/s, clamped to the loaded range, and names the pair
  (`pair`) and the exact key so a chunk landing only re-renders when it
  changes the pair; `clamped` + `pending` flag a stand-in field while the
  hovered hour's step is still streaming (the status line says "loading
  wind…"). `state(model)` → idle / loading / ok / error. The wide grid
  has its own bracketing pair, because only some steps carry it: the
  loaded steps either side of the time that have `uw`. `fieldAt` lerps
  between those into `wide: {u, v, grid}`, and `pair` ends in
  `:w<ms>:<ms>` of that pair, so the arrival of wide planes re-renders
  only when it changes them. `needWide(bounds)` starts the fetch (§ The
  wide grid).
- **`WindRaster`** — an `L.Layer` whose canvas lives in the custom
  `windRaster` pane (z-index 350, created INSIDE leaflet-rotate's
  `rotatePane`, which is a stacking context — a pane created on `mapPane`
  sorts under every tile). Paints speed per screen pixel: one latitude per
  canvas row, one longitude per column (painted for bearing 0: touch
  rotation is off, though leaflet-rotate's default Shift + wheel still
  turns the map on a desktop, and the canvas, inside `rotatePane`, turns
  with it), bilinear in
  the grid, `RES` = 2 CSS px per sample, viewport + `PAD` 25 % margin,
  positioned in layer space so it pans with the tiles. 512-entry LUT to
  40 m/s over `WIND_RAMP` (stops written in mph in `_RAMP_MPH`, converted to
  m/s; one ramp for both themes; the legend is rebuilt from it): bands Cole
  set — purples to 5 mph (indigo → `--accent`), blues to 15 (the WEAK blue
  family), greens to 30 (the FUN green), then orange and red, lightening past
  50 — at `_alpha` 0.78 dark / 0.8 light. A Windy-style rainbow,
  muted/saturated variants and a ramp with the purples running to ~18 mph
  were tried and rejected: the map stays in the site's palette on these
  bands. Events:
  `zoomanim` scales it like an image
  overlay (`_latLngBoundsToNewLayerBounds`), `zoom` keeps it fitted through
  a pinch (leaflet-rotate drives fractional zooms with no zoomanim),
  zoomend / moveend / resize repaint; `setField` of the same field is a
  no-op. When the canvas reaches past the envelope and the field has
  `wide`, `render` paints the wide grid first and the envelope over it, in
  the same image, with the same arithmetic and LUT; inside the envelope it
  paints the fine grid alone, as before. With no wide field yet, pixels
  outside the envelope stay clear.
- **`WindRenderer`** — the particle canvas appended to `overlayPane`
  (viewport + 25 % margin), restarted by `_resubmitWind` on zoomend /
  moveend / theme / resize. Dark strokes in both themes (`rgba(26,26,36,…)`
  dark, `rgba(14,14,30,…)` light), `VEL_SCALE` 0.012 (scaled by viewport
  size and ∛dpr), `MAX_AGE` 90, `TRAIL_LEN` 11; trails drawn in batched
  paths — one `stroke()` per trail position, not per segment. `setData` is
  synchronous (stop → clear → resize → init → start); no internal timers.
  `_start` returns at once while `window.__csHidden` is set: the mode that
  is not on screen (`ModePeer`, `docs/weather.md` § Switching modes) draws
  no particles, and its `enter` hook restarts them with `_resubmitWind`.
  `_interpolate` reads the envelope where a particle is inside it and falls
  back to the field's wide grid outside (no wind there without one).
- **`WindScheduler`** — 30 ms debounce that pushes one field to raster +
  particles + the time label + the status line (`_setWindRunTag`).
  `reset()` + `WindRaster.clear()` on a model switch so the old model's wind
  never sits beside the new table, then `loadWindForecast` (instant once
  loaded) and back to the user's time.

`_requestWind` / `_resubmitWind` track the current target so map events
re-render without recalculating; `syncToNow` / `syncByTime` →
`_syncWindTo(ms)`. Regional mode draws the same grid; labels/dots are the
spot winds from `/api/region_wind` — the same series read at the spot — so
a label matches the colour under its dot; dots one colour (`SPOT_DOT`).
`WindField` re-reads a model's meta when it is older than `META_TTL`
(10 min) or invalidated, carries over steps the new series still composes
from the same (ms, run, lead), and fires `onSeriesChange` when the id moved;
§ 6 answers it with `_refreshRegionWind()` (one in-flight fetch of both
models' spot winds, then `buildTable` + the regional labels), so a new run
reaches the map and the table together. The outage banner does not watch
the map wind; the status line does. The loader counts the wind field as one
of its nine steps.

Panes bottom → top: bathy tiles (tilePane) → `windRaster` (350) → `coast`
tiles (380) → particles / SVG vectors (overlayPane) → markers. `/weather`
uses the same panes and, in light theme (its raster is always the sky), sets
`mix-blend-mode: multiply` on the `coast` pane so the tile's white land wash
drops out (`docs/weather.md` § Map layers); the dashboard never blends it.

### Legend and controls (§ 8, § 16)

The legend is one Leaflet control (`LegendControl`, bottomright) added
BEFORE `RecenterControl` (Leaflet inserts later bottom controls above
earlier ones), so it sits directly under `⊙ RECENTER` and wears the
button's clothes: `background var(--bg1)`, `1px solid var(--border1)`,
5 px radius, the same shadow; 150 px wide (118 px on phones). It holds the
displayed time (`#map-time-overlay`, set by `_setWindTimeLabel` — NOW or the
hovered column; there is no separate time badge) above `#wss-body`, which
`buildWindScale` fills with the colour bar (0–50 mph from `windRampColor`)
and the mph ticks, once per theme (`dataset.built`). `_setWindRunTag` only
surfaces `#wind-status` — "loading wind…" / "wind unavailable" — beneath
the bar while there is nothing on the map. A tap on the control
(`.wind-speed-scale`, `cursor: pointer`) opens the legend pop-out: `Menus`
in `templates/_menus.html` listens for the click in the capture phase,
since a Leaflet control may stop it on its way up
(`docs/dashboard-landmarks.md` § Menus). `/weather`'s legend (`.wx-legend`)
does the same.

`⊙ RECENTER` is offered only off the default view: `_defaultView()` is the
one definition of where the map rests for the overview or the current
region (desktop/phone centre + zoom from `MAP_CENTER*` / `REGION_VIEWS`, or
`_getBoundsCenterZoom` for a region without a view — exactly what
`fitBounds` would do); `recenterMap()` sets it; `_syncRecenter()` on
moveend/zoomend/resize (and after entering/leaving a region) adds
`.is-home` (display none) when the zoom matches and the default centre is
within 6 px of the map's middle. There is no OVERVIEW button:
`enterRegionMode(name)` on the already-active region calls
`exitRegionMode()`, i.e. regional mode is left by clicking the active
region's name again.

