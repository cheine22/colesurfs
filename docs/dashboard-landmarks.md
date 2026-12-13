# Dashboard landmarks (templates/index.html)
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

- **Loading** — `_loader` counts nine steps (interface, buoys, EURO, GFS,
  region wind, alt wind, tides, table, wind field); the page
  instant-paints from `sessionStorage['cs_snapshot_v1']` when present.
  - **Head script** (before the stylesheet): sets `data-theme` from
    `localStorage['wave-theme']` (§ 23 only reads it back to label the
    button, so a blocked `localStorage` no longer stops the page). If
    `sessionStorage.cs_snapshot_ts` is under 6 h old it adds `html.warm`
    (`html.warm .loading-overlay { display: none }`) and appends
    `<link rel="expect" href="#boot-end" blocking="render">`, so a warm load
    paints nothing until `init()` has drawn the table from the snapshot;
    `<i id="boot-end">` is the last element of the file. A cold load gets
    neither and paints its loader at once. If the restore fails, `init()`
    removes `warm` and the loader shows.
  - **Before first paint, inline:** a script after `<body>` adds `body.sbs`
    above 600 px; one after `</footer>` paints the last run stamps from
    `sessionStorage.cs_stamps`, which `_refreshStatus` writes.
    `_refreshStatus` is called at the start of `init()`, alongside the data.
  - **Snapshot.** `_saveSnapshot` writes `{ts, model, buoyData, forecastData,
    regionWindData, regionWindAlt, regionTideData, sunData}` and
    `cs_snapshot_ts` beside it; `model` says whose region wind
    `regionWindData` is, and `_restoreSnapshot` swaps the two when the page
    opens on the other model. Only this page writes it now, for its own
    reloads: `/weather`'s `warmDashboard` is gone (see Mode switching).
  - **`_loader`.** `step()` returns once `finish()` has run (`_finished`): a
    snapshot load finishes first, and later steps ran the counter backwards.
  - **UPDATING** on the snapshot path is deferred 1.5 s
    (`_updatingChipTimer`), so it shows only when the refresh is slow.
- **Mode switching** — `a.mode-btn` and `.mob-mode a` are caught by one
  delegated click handler (§ 18); modified clicks fall through. It calls
  `ModePeer.go()` first, and when that returns true the switch is done in
  place: `/weather` was already loaded in a frame over this page and is
  only shown (or, when this page is the one in the frame, hidden again).
  `docs/weather.md` § Switching modes has the whole mechanism.
  - **`ModePeer`** (the Instant modes block after the click handler,
    identical in `templates/weather.html`). `_armModePeer()` runs from
    `_loader.finish()` and hands it this page's hooks: `carry` =
    `_modeCarry`, `enter` = `_modeEnter`, `leave` = `WindRenderer.stop`.
    About 1.2 s later, when idle and not under Save-Data, it appends
    `iframe.mode-peer` with `src` `/weather?embed=1`. The frame's CSS sits
    beside the More modal's (`.mode-peer`, shown by class `on`).
  - **`_modeCarry()`** returns `{model, res, at, t, theme, view}`. `t` is
    the displayed column's Eastern wall clock read as UTC ms (`_wallMs`),
    never an epoch, so it survives a browser in another zone; `view` is the
    map's centre and zoom.
  - **`_modeEnter(c)`** takes that object from `/weather`: the theme
    (`toggleTheme` if it differs), then the time (`_carryT` and
    `_landCarriedTime()`, or back to now when none was handed over), then
    the resolution (`setResolution`) and the model (`setModelMobile`), then
    `map.setView` to the carried view, then `_resubmitWind()`. The time goes
    first because a model or resolution switch rebuilds around the time in
    hand.
  - **Hidden.** While `/weather` is shown, or while this page is the hidden
    frame, `window.__csHidden` is set and `WindRenderer._start` returns at
    once. The foreground refresh still runs.
  - **Embedded.** As the frame (`?embed=1` and not the top window) the head
    script adds `<base target="_top">`, so links open in the window.
  - **Fallback.** Until the frame is ready the handler does what it always
    did: it writes `sessionStorage.cs_mode_carry` = `{model, res, t, at}`
    (no `theme` or `view`) and calls `location.replace(href)`, on the top
    window if embedded. On arrival § 1 reads the carry once (`_carry`;
    removed before parsing, ignored unless 0–60 s old) into `activeModel`,
    `resolution` and `_carryT`; a § 23 IIFE sets the EURO / GFS and HOURLY /
    3-HOUR buttons to match; `_landCarriedTime()` (after the snapshot table
    and after `loadAll`'s) lands on the nearest column: `buildScrubber` on
    phones, `syncByTime` on desktop, scrolling the table only when that
    column would open off-screen to the right. The cross-document view
    transition (`@view-transition`, the `cs-*` names under `html.vt`, the
    `pageswap` / `pagereveal` handlers in the head script, which skip it on
    a cold load) belongs to this path only.
  - On desktop the time is hover-driven, so the carried time is the last
    column the pointer crossed. Region mode and history-on are not carried
    on either path.
- **Table header** — the top-left cell reads **BUOY/REGION** in overview
  mode and **SPOT** in regional mode. Up to two partitions per cell
  (`.comp-line.p1/.p2`): the swells in energy order, then the wind-sea line
  led by `.ws-glyph` (`_displayComps`); the cell's colour is the first
  swell's rating (`_ratedHP`, FLAT when only the wind sea remains). The
  record's own order is never changed on the page.
- **Fun+ Days column** — `computeModelOverview(spotName)` samples both
  models on a fixed 3-hour stride regardless of UI resolution; tracks best
  `min(GFS_cat, EURO_cat)` for the cell colour and counts days with ≥ 2
  daytime windows ≥ FUN. A window additionally passes a region-wind gate
  on BOTH models: `regionWindData` and `regionWindAlt` must each put ≥ 1
  spot in the buoy's region at Textured-or-better (`windCondition`) at that
  hour (not necessarily the same spot), so the count never moves with the
  model toggle. A model with no region-wind records sits out
  ("honest-empty"); neither loaded → swell alone. `_widget_overview` in
  app.py applies the identical rule. Denominator = span of
  sampled future times in days. Cell rendered between `spot-cell` and
  `buoy-col` with class `model-overview`.
- **Observed fun+ figures** — `funDaysData[buoy_id]` (from `/api/fun_days`,
  loaded by `loadFunDays()` off the loader's critical path). The Fun+ Days
  cell's second line is `_funSinceHtml()` (text from `_funSince()`: `34d
  ago`; `250+d ago` when no fun+ day is on record in the searched span;
  `today` when today already qualifies, said rather than left blank, which
  read as a broken counter; hover for date and category); regional view
  appends a `tr.fun-year-row` whose `.fun-year-inner` (`_funYearHtml()`:
  tally, per-category pills, coverage, the drought sentence, the two review
  links) is `position: sticky; left: 0` with `max-width` set from the
  scroller's `clientWidth`; on phones, where the table is translated
  instead of scrolled, it is `position: relative` and counter-translated by
  `--table-tx` like the spot column, so the recap stays put while the
  slider moves the table. `_applyFunDays()` patches both IN PLACE (called
  from `_afterBuildTable`, the resize handler, and on fetch) — the data must
  never trigger a table rebuild, which would jog the scroll anchor.
- **Region clean-wind** — `_regionCleanWind(region, data=regionWindData)`
  computes, per region per hour, whether ≥ 1 spot rates Glassy/Groomed/Clean
  (`clean`) or Textured-or-better (`surfable`, the Fun+ Days gate) for
  whichever wind model's data is passed. `_windHatchState(region, t, data)`
  returns tri-state `'solid'` (≥ 1 clean) / `'hatched'` (known, none clean)
  / `null` (no wind record — fetch gap or hour outside the wind window).
  Drives the white wind agreement chip, evaluated against BOTH
  `regionWindData` (active) and `regionWindAlt` (hidden model).
  `_cleanWindCache` is a WeakMap keyed on the wind-data object, so each
  model's data caches independently and model switches / refreshes /
  snapshot loads invalidate automatically. `setShowHistory` re-fetches both
  models' region_wind with `past_days` in ALL modes (not just Regional) so
  historical hours are covered. The state name `hatched` is vestigial —
  there is no visual hatch overlay.
- **Agreement chips** — `_agreementChips(spotName, t)` renders up to two
  small tinted letter chips (`.agreement-chip`) stacked vertically in a
  forecast cell's top-right corner (`.agreement-chips`, a right-aligned flex
  column; only from `buildWaveCell`, including the "—" below-threshold path
  — not on buoy-now or historical cells). Each chip is its letter in colour
  `col` on a `color-mix(in srgb, col 13%, transparent)` wash.
  **Swell agreement chip ("M", `.swell`):** a SOLID block in the HIDDEN
  (non-active) model's category colour (`_swellAgreementColors` returns
  `[fill, ink]` = that category's text colour + cell background, so the
  letter is knocked out of the fill) — matches the cell's own colour when
  the models agree, reveals the other model's rating when they diverge (a
  peek without a model switch). Shown ONLY for poor-or-better hidden reads
  (WEAK+); a FLAT or below-threshold hidden read, or a missing alt record,
  → no swell chip. The visibility problem is a *contrast* problem, solved by
  the solid fill — a `min(active, hidden) ≥ FUN` gate to suppress WEAK/FUN
  splits left ~2 chips per 1 600 spot-hours and was reverted; variants are
  weighed in `development-assets/design-demo/agreement-chip.html`.
  **Wind agreement chip ("W", `.wind`):** `col` is neutral-white
  (`var(--text0)`, white in dark mode, near-black in light), shown ONLY when
  BOTH models report ≥ 1 clean spot in the region at that hour
  (`_windHatchState` === `'solid'` for both `regionWindData` AND
  `regionWindAlt`) — a cross-model clean-wind agreement; if either model is
  missing data or reads not-clean → no wind chip. This is why the alt-model
  region-wind fetch (`regionWindAlt`) is loaded alongside `regionWindData`
  everywhere the latter is (re)loaded. Readings are vertically centred
  (`.cell-inner` justify-content: center). The info modal legend
  (`_populateAboutLegends`) renders the same M/W chips.
  **No-overlap:** forecast cells carry a `wave-cell` class;
  `td.cell.wave-cell .cell-inner` gets a right gutter (`padding-right` 13 px
  desktop / 12 px mobile) so the swell reading never runs under the chips;
  spacing inside a reading is `.comp-line { gap: 3px }`, no `&nbsp;`.
  Rejected predecessors: a full-width `.model-agree` text pill (landed on
  ~88 % of cells, buried the reading), filled colour dots, cross-model hatch
  *concordance* (both agree either way), active-model-only clean wind.
- **Wind rating colours** — `windCondColor(cond)` is a LIGHTNESS scale, not
  hues: four tiers of surface lightness from Glassy/Groomed/Clean (light) to
  Blown Out (dark), the ink nearly constant (it flips to light only on light
  mode's darkest tier) so adjacent cells read as one quiet scale beside the
  coloured swell cells; the good tier takes a wider step than the rest so it
  reads as the exception, the lower three stay evenly spaced. No bold on
  good-wind cells. Dark mode keeps the order with the surface sinking below
  the page background and the ink fading toward it. `buildWindCell` sets
  `--wc-text` / `--wc-sub` / `--wc-tide` on the td so `.wind-line` /
  `.wind-gust` / `.wind-tide` take the rating's ink (the tide line is the
  accent mixed 55 % toward that ink). Mirrored in `widget_live_render.html`
  (`WIND`), the tuner's `wind_colors` in app.py and `/gland`'s wind row
  (`windColors` / `_WIND_TIER` in gland.html); the map's speed ramp is
  a different thing entirely.
- **The two modes** — SURF, WEATHER, in that order. Desktop and
  iPad: `.mode-switch` at the far left of the controls bar (SURF an active
  `span`; WEATHER a link to `/weather`; glyphs only under 1280 px, and
  from 601 to 919 px the bar's buttons give up 5 px a side so it stays one
  row at 744). The SURF glyph is a wave barrel, WEATHER's a sun behind a
  cloud; the glyphs are 15 px in the
  switch (`.mode-btn svg`, with a negative margin so the switch stays the
  height of EURO / GFS) and 18 px on the phone bar.
  The mode buttons are not `.sw-btn`; `setModel` and `setModelMobile` clear
  `.active` only from `.sw-btn[data-model]`, so a model click leaves the
  HOURLY / 3-HOUR and History highlights alone. `/weather` inlines this
  page's stylesheet and wears the same switch.
- **Controls bar order** — `.mode-switch`, `.sep.sep-mode` (hidden from 601
  to 919 px), EURO / GFS, HOURLY / 3-HOUR, BUOY SPECTRA, History, then
  `a.sw-btn.ctrl-review` (▤ CONDITIONS REVIEWER) pushed to the far right by
  `.controls-bar a.ctrl-review { margin-left: auto }`. `/weather` has the
  same row without BUOY SPECTRA and History, so the shared controls sit at
  the same x on both pages.
- **Phone bottom bar** — `.mobile-bottom-bar` is a three-cell grid
  (`1fr auto 1fr`, `padding: 0 18px` to clear the screen's rounded corners):
  `.mob-mode` at the left (`justify-self: start`), EURO / GFS on the true
  centre line, `.mob-meta` (MORE) at the right. The modes and EURO / GFS
  are each one segmented control (`.mob-section`: 24 px high, one border,
  7 px radius, `.mob-btn`s divided by hairlines; 58 px minimum width, 46 in
  `.mob-mode`), and MORE is dressed to match (`.mob-pref-btn`: 24 px high,
  76 px minimum width). Under 340 px the ends drop to
  12 px and the buttons to 48 px (42 in `.mob-mode`). The bar has no BUOY
  and no 1hr / 3hr buttons. The bar's own height (46 px) and bottom offset
  are as before.
- **Run stamps** — `.status-bar` holds `#model-run-tag` alone and sits in
  the footer beside MORE; the tablet rules still hide the tag from 601 to
  1279 px (the header shows it) and the whole bar at 1079 px and narrower.
  There is no "Refresh model now" button, in the footer or in the More
  modal. `refreshAll()` stays, called only by the foreground refresh
  (`_softRefresh`, `{soft: true}`); its non-soft branch (the "no new model
  data" check and `POST /api/refresh`) has no caller left on the page. The
  `.btn-refresh` rules are still in the stylesheet and style nothing.
- **The other mode's frame** — `_armModePeer()` runs from
  `_loader.finish()`; see Mode switching. It replaced the weather prewarm
  (`_armWeatherWarm` / `_warmWeather`, removed).
  `weatherRestView()` (above `_loader`) is `/weather`'s rest view, kept
  identical in `templates/weather.html`; nothing on this page calls it any
  more. Its phone
  branch repeats `MAP_CENTER_MOBILE` / `MAP_ZOOM_MOBILE` as literals, so a
  change to those constants (§ 16) must be made there too, in both files.
- **More modal** — `#about-modal-overlay`, opened by the `MORE` button
  (footer on desktop, bottom bar on mobile; the footer carries no other
  buttons). Two `.more-group` blocks: pages (▤ CONDITIONS REVIEWER,
  ✈︎ G-LAND, ∿ CSC (BETA)) above settings (`#sbs-btn` desktop-only,
  `#theme-btn`, `#pref-res` and the `#pref-show-history` button
  mobile-only, ⇞ DEV, which is the link to `/tuner`, ▣ IOS WIDGETS).
  Seasonal Analysis is not listed: `/review` links to it, and the regional
  recap row links to both. Labels are actions: theme
  reads "switch to <other> mode" (`_themeLabel`), history reads show/hide
  (`_syncHistoryBtn`). On phones it centres in the lower part of the screen
  (18 vh top padding, safe-area aware) so the buttons are thumb-reachable.
  The desktop toolbar carries ▤ CONDITIONS REVIEWER (hidden at 1079 px and
  narrower, see Tablet widths); the info modal's
  provenance list credits every source including the map's.
  - **Tiles.** `.more-group` is a two-column grid (7 px gap) and each
    `.info-modal-refresh` in it a left-aligned tile at least 38 px tall on
    `--bg2`, 8 px radius; pressed, it scales to .97 in the accent.
  - **Motion.** `.about-modal-overlay` is always laid out (`display: flex`)
    and hidden by `visibility` / `opacity` / `pointer-events`; `open` shows
    it. Only opacity and transform change, so nothing is re-laid-out. The
    backdrop fades in over .18 s and out over .14 s. The panel starts 18 px
    low at scale .965 with its origin at the bottom-right corner and
    settles in .26 s. Its children and each group's tiles come in on the
    `more-in` keyframes (7 px rise, .28 s) with delays from 20 to 160 ms.
    The backdrop blur applies from 601 px up only, so phones composite no
    blur. `prefers-reduced-motion` turns the transitions and the stagger
    off. `/weather` gets all of this through the inlined stylesheet, and
    the iOS widgets modal shares the overlay class and so the motion.
- **Historical strip** — `_buildHistoricalCellsHtml(stationId,
  resolutionHours)` + `buildHistoricalCell(obs, cellTime)`: a 240 h window
  ending now, `✓` overlay when `model_agreement === true`. Cells carry
  `data-time` so the mobile slider's `_sliderTimes` array picks them up
  alongside forecast cells. Toggle state lives in
  `localStorage['cs_show_history']`. `setShowHistory(val)` syncs the desktop
  toolbar pill-switch (`#desktop-history-switch`) and the More modal's
  history button (`#pref-show-history`), then anchors the rebuild on the
  model-overview column to keep its viewport-x stable across toggles.
- **Background preload** — `preloadHistoricalData()` fires
  `/api/buoy_historical_context` for every buoy in `CFG.spots` after initial
  render (idle-callback). `_scheduleHistRebuild()` debounces re-renders as
  data arrives.
- **Mobile slider** — `_colIndexFromPct(pct)` and `_pctFromColIndex(idx)`
  switch between two mappings based on `localStorage['cs_show_history']`:
  history-off keeps the "small buoy slot at pct=0" buoy view; history-on
  maps `pct ∈ [0, 1]` linearly across the full timeline so pct=0 lands on
  the oldest historical cell. `_sliderResetToNow()` is the canonical "snap
  to now" action (called by double-tap and on the first build via the
  `_sliderResetDone` one-shot). Scrubbing is velocity-scaled.
- **Mobile spot column** — `.swell-table` is translated by `--table-tx`
  (the slider) and `td.spot-cell` counter-translated with
  `position: relative`; `th.th-spot` must stay `position: sticky; top: 0`
  with the same counter-translate — vertical sticky survives
  `overflow-x: hidden`, only the left anchor is lost. Demoting it to
  relative lets the SPOT header scroll away. The regional recap row's
  `.fun-year-inner` takes the same counter-translate
  (`.table-scroll .fun-year-inner`).
- **Safari-tab-only mobile layout** — one block at the end of the
  stylesheet, `@media (max-width: 600px) and (display-mode: browser)`. The
  installed web app reports `display-mode: standalone` and must not change,
  so nothing above that block is touched: in a Safari tab the content box
  uses `100svh` (the `100vh` layout ran under the toolbar), the map's
  flex-basis absorbs the whole toolbar difference so the table keeps the web
  app's height (45 % of `100vh − chrome`), and the signature strip drops the
  21 px home-indicator reserve to 12 px. The bottom bar therefore sits 9 px
  lower there, and `.mobile-time-scrubber { bottom: calc(46px + 12px) }` in
  the same block keeps the slider on it.
- **Tablet widths** — one group of media queries just above the Safari-tab
  block, built for the iPad mini (744 px portrait, 1133 px landscape); the
  spec is variant A of `development-assets/design-demo/ipad-mini.html`. The
  controls bar needs about 1245 px on one row, so from 601 to 1279 px
  `#model-run-tag` is hidden and `.header-mob-meta` (the two spans
  `_refreshStatus` already fills for the phone) shows the run times inline
  beside the logo. At 1079 px and narrower the bar also drops `.ctrl-review`
  (the reviewer link, which is in the More modal) and the footer's
  `.status-bar` (its run tag is already hidden at these widths). Portrait up
  to 919 px keeps `body.sbs` but stacks
  it: map on top at 44 % of the content height, table below at full width.
  `(pointer: coarse)` at 601 px and wider grows `.mode-btn`, `.sw-btn`
  and `.footer-btn` to finger size; a mouse keeps the desktop sizes. The
  phone layout and anything 1280 px and wider are untouched. `_isMobile()`
  and `shouldBeSbs()` still switch at 600 px.
- **Touch-action lock** — `.table-scroll *` carries
  `touch-action: pan-y !important` so any descendant cell can't initiate a
  horizontal pan. Combined with `overscroll-behavior: contain`,
  `-webkit-overflow-scrolling: auto`, and `transform: translateZ(0)` on
  `td.spot-cell`, this is the mobile-scroll-stability stack. Its JS half,
  `_installTableScrollLock()` (cancels any sideways touch pan that starts in
  the table), checks `_isMobile()` on every gesture: above 600 px the table
  scrolls natively, and running the lock there left an iPad unable to scroll
  the table sideways at all.
- **Map double-tap** — Leaflet 1.9 dropped its legacy touch `tap` handler
  and iOS Safari never synthesizes `dblclick`, so the page implements
  touch double-tap-to-zoom itself (§ 16).
- **Buoy modal** — two stacked canvases (`#buoy-popup-canvas-bot` for the
  spectrum on top visually, `#buoy-popup-canvas-top` for the energy history
  below), fed by `/api/buoy_history/<id>?days=3`. `_drawBuoyChartTop`
  renders the energy line (H²·T, ft²·s). `_drawBuoySpectrum` renders the static
  spectrum at the scrubbed time (default x-axis 0–22 s, auto-extends if
  energy/components reach further). `_updateBuoyTimeLabel` and
  `_updateBuoyInfoStrip` keep the date/time label above the charts and the
  swell readout below in sync on both hover (`_attachChartHover`) and scrub
  (`_buoyScrubApply`). Component labels on the spectrum use a four-candidate
  placement loop to avoid overlap.
- **Interface guide** — regenerate `interface-guide.png` after visible UI
  changes (see Repository map). As of v3.0.2 it is out of date: it shows the
  mode switch at the right of the controls bar, the old SURF glyph and the
  footer's Refresh button.

