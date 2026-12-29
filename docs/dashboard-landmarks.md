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
  - **What a load fetches.** `loadAll()`: `/api/buoys`, both models'
    `/api/forecast/<model>`, both models' `/api/region_wind`, `/api/tides`,
    then `/api/sun` when the snapshot did not bring the sun times; beside it `/api/status` for each model, the wind
    field's meta and data, and `/api/fun_days` after the first build. Twelve
    requests reach the network on a repeat visit, the hidden mode's two
    metas included (the wind data comes from the browser's cache), where
    v3.0.2's first cut made twenty-three. Three things were taken out:
    - `init()` sets `localStorage.cs_show_history` to `'0'` before anything
      is fetched or built, and the `setShowHistory(false)` after `loadAll()`
      then only syncs the two switches. Set after the load, as it was, the
      flip re-fetched both models' spot winds and rebuilt the table twice
      more on every visit.
    - The two forecasts go through `sharedJson(url)`
      (`templates/_swell_marks.html`) inside `_sharedWithTimeout`: one
      download serves this page and `/weather`'s buoys, whichever of the
      two asks first. See `docs/weather.md` § Loading.
    - History's buoy context is not preloaded (see Historical strip).
    Measured in the local preview (2026-12-13). On the production Mac mini
    (2026-12-14) a visit asked for each forecast and each model's spot
    winds once, and the WEATHER frame for neither.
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
    map's centre, zoom and bearing.
  - **`_modeEnter(c)`** takes that object from `/weather`: the theme
    (`toggleTheme` if it differs), then the time (`_carryT` and
    `_landCarriedTime()`, or back to now when none was handed over), then
    the resolution (`setResolution`) and the model (`setModelMobile`), then
    `_modeView(map, c.view)`, then `_resubmitWind()`. The time goes
    first because a model or resolution switch rebuilds around the time in
    hand.
  - **`_modeView(m, v)`** puts the map exactly where the other mode had it:
    `invalidateSize` first (the frame may have been laid out at another
    size), then the bearing if it differs, then `setView` to the centre and
    zoom. `modeView` in `templates/weather.html` is the same function; keep
    the two identical.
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
  (`.cell-inner` justify-content: center). The legend pop-out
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
  row at 744). The SURF glyph is a wave barrel drawn as two stroked paths
  (the barrel and a baseline under it), WEATHER's a sun behind a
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
- **/socal's focus** — `CFG.focus` (`config.FOCUS_VIEW`) unless `localStorage.cs_reveal_spots === '1'` (`_focus()`; More → REVEAL OTHER SPOTS, `setRevealSpots`). Focused: `_tableSpots()` keeps `focus.buoys`, `_overviewWindSpots()` is `focus.spots` in its order (revealed, none: the overview is buoys only), `_defaultView()` (also the map's first view) is the focus's centre and zoom, `_syncBuoyDots()` shows only the table's buoys and the panel buoy, buoy rows don't open a region, and `buildRegionWindMarkers` places labels with `_landSidePlacements` (centred above the dot, greedy tiers west to east, a leader to each) instead of the collision solver.
- **The map's buoy panel (/socal)** — `CFG.map_panel_buoy` (`config.MAP_PANEL_BUOY`, Topanga Nearshore) has no table row and no map label: `_tableSpots()` leaves it out of `buildTable` and `buildSwellArrows`. Its reading is a bottom-left Leaflet control, `#buoy-panel`, in `.wind-speed-scale`'s clothes, filled by `_syncBuoyPanel` (called from `buildSwellArrows`); a tap calls `openBuoyPopup`. Its dot stays on the map, and it stays in the spectra picker, where picking it opens its spectra only (`switchBuoyPopup` skips `enterRegionMode` for it). It has no forecast (`config.coast_forecast_spots` leaves it out of both models' fetches) and no region view or spots of its own.
- **Phone bottom bar** — `.mobile-bottom-bar` is a three-cell grid
  (`1fr auto 1fr`, `padding: 0 18px` to clear the screen's rounded corners):
  `.mob-mode` at the left (`justify-self: start`; on /socal, which has no
  modes, `a.mob-home`, the purple `← NE` way home, 24 px high), EURO / GFS on
  the true centre line, `.mob-meta` (MORE) at the right. The modes and EURO / GFS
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
  The version sits beside the signature (`.sig-version`, in `.footer-sig`
  and in the phone's `.mobile-sig-text`), on `/weather` too; the footer's
  centre cell (`.footer-center`) is empty. Every page writes it as
  `{{ version }}`, the Jinja global `app.VERSION` sets; never a literal.
  There is no "Refresh model now" button, in the footer or in the More
  modal. `refreshAll()` takes no arguments and is the foreground refresh's
  path alone (`_softRefresh`): plain GETs, with the origin's TTL cache
  deciding what is fresh. The manual button's branch (the "no new model
  data" check, `POST /api/refresh`, `_lastModelRun`, `showToast` and
  `#toast-msg`) and its styles (`.btn-refresh`, `.toast`,
  `.footer-version`, `.info-modal-close`, `.info-modal-version`) were
  removed with it. The server's `POST /api/refresh` route stays.
- **The other mode's frame** — `_armModePeer()` runs from
  `_loader.finish()`; see Mode switching. It replaced the weather prewarm
  (`_armWeatherWarm` / `_warmWeather`, removed), and this page's copy of
  `weatherRestView()` went with it: the function is `/weather`'s alone now.
  Its phone branch repeats `MAP_CENTER_MOBILE` / `MAP_ZOOM_MOBILE` as
  literals, so a change to those constants (§ 16) must be made in
  `templates/weather.html` too.
- **Menus** — MORE, site info, the legend and the iOS widget notes are
  one partial, `templates/_menus.html`, included here
  (`{% set mode = 'surf' %}{% include '_menus.html' %}`) and by
  `templates/weather.html` (`mode = 'weather'`), so the two pages cannot
  drift. It holds the four menus' markup and their script; their CSS is
  still in this file's stylesheet, which `/weather` inlines. `mode` switches
  only the tiles that belong to one page and the legend's key. This is the
  one exception to "this file inlines everything".
  - **`Menus`** (the partial's script): `open(name)`, `close(name)`,
    `isOpen(name)`, `label(btn, text)` and `on(name, fn)`; the names are
    `more` (`#about-modal-overlay`), `info` (`#info-modal-overlay`),
    `legend` (`#legend-modal-overlay`) and `widget`
    (`#widget-modal-overlay`). One document-level click handler does the
    rest: `[data-menu-open="name"]` opens, `[data-menu-close]` and a click
    on the backdrop close, `[data-copy-loader]` copies the widget loader.
    Escape closes them all. One menu is open at a time: `open` closes the
    others, runs the hook the page set with `Menus.on(name, fn)`, resets
    the panel's transform and scroll, then adds `open`.
  - **This page's side.** `openInfoModal`, `closeInfoModal`,
    `openAboutModal`, `closeAboutModal` and `openWidgetModal` are one-line
    wrappers over `Menus` (the logo, the MORE buttons and `#pref-res` still
    call them). `Menus.on('legend', …)` runs `_populateAboutLegends` and
    `Menus.on('more', …)` runs `_syncHistoryBtn`. `copyWidgetLoader`,
    `closeWidgetModal` and the three `close…Outside` functions are gone.
  - **MORE** — `#about-modal-overlay`, opened by the `MORE` button (footer
    on desktop, bottom bar on mobile; the footer carries no other buttons).
    It is the same on both pages. Two `.more-group` blocks: pages (▤
    CONDITIONS REVIEWER, ✈︎ G-LAND, ∿ CSC (BETA), ⓘ SITE INFO) above
    settings (the theme button, `#theme-btn` here and `#wx-more-theme` on
    `/weather`; `#pref-res`, phones only; `#sbs-btn`, SURF only and not on
    phones; `#pref-show-history`, SURF only and phones only; ▦ LEGEND;
    ▣ IOS WIDGETS; ⇞ DEV, which is the link to `/tuner`). Seasonal Analysis
    is not listed: `/review` links to it, and the regional recap row links
    to both. Labels are actions: theme reads "switch to <other> mode"
    (`_themeLabel`), history reads show/hide (`_syncHistoryBtn`). The
    desktop toolbar carries ▤ CONDITIONS REVIEWER (hidden at 1079 px and
    narrower, see Tablet widths).
  - **Tiles.** `.more-group` is a two-column grid (7 px gap) and each
    `.info-modal-refresh` in it a left-aligned tile at least 38 px tall on
    `--bg2`, 8 px radius; pressed, it scales to .97 in the accent. A tile's
    glyph sits in its own slot (`.mi`: 20 px wide, 17 px, accent) beside
    the label (`.ml`), 9 px apart. Code that relabels a tile never sets
    `textContent`: it calls `Menus.label(btn, '◑ SWITCH TO DARK MODE')`,
    which puts the text before the first space in `.mi` and the rest in
    `.ml`.
  - **Wider than a phone MORE is a popover** (601 px or wider; `popover()`
    in `Menus`, `pointer()` for a mouse): no backdrop and no ✕, bottom-right
    beside its footer button, at most 372 px wide. Pointing at
    `.footer-btn` opens it; it closes 260 ms after the pointer has left
    both the button and the menu, or on a click anywhere else. The overlay
    takes no pointer events there, so the page under it stays live. On a
    touch tablet a tap on MORE opens it and another closes it (a capture
    click handler), and a touch anywhere else closes it (`pointerdown`, since
    iOS sends no click from the page's plain parts). The other three menus
    are centred modals at every width above 600 px.
  - **On phones every menu is a bottom sheet**: full width, at most 86 % of
    the height, 14 px top corners, a grab bar (`.sheet-grab`, a 34 × 4 px
    bar in a 140 × 24 px target; a tap on it closes), sliding up in .26 s
    and down in .16 s. A swipe down closes it (`installSwipeDown(sheet,
    opts)`, also in the partial): the sheet follows the finger and closes
    past 70 px or on a flick (over 24 px at more than 0.5 px/ms), and
    springs back short of that. A drag that starts on the grab bar always
    moves the sheet; one that starts in the sheet's own scrolling content
    is a scroll unless the content is at its top and the finger goes down
    more than 6 px. The listeners are on the sheet element alone; the
    touchmove is non-passive, and on anything wider it would make every
    scroll under it wait on script. `/weather`'s day sheet uses the same
    helper (`docs/weather.md` § The phone sheet).
  - **Motion.** `.about-modal-overlay` is always laid out (`display: flex`)
    and hidden by `visibility` / `opacity` / `pointer-events`; `open` shows
    it. Only opacity and transform change, so nothing is re-laid-out. The
    backdrop fades in over .18 s and out over .14 s. Above 600 px the panel
    starts 18 px low at scale .965 with its origin at the bottom-right
    corner and settles in .26 s; on phones it slides up from below the
    screen instead. Its children and each group's tiles come in on the
    `more-in` keyframes (7 px rise, .28 s) with delays from 20 to 160 ms.
    The backdrop blur applies from 601 px up only, so phones composite no
    blur. `prefers-reduced-motion` turns the transitions and the stagger
    off. All four menus share the overlay class and so the motion, on both
    pages.
  - **Site info** — `#info-modal-overlay`, opened by the header logo
    (`openInfoModal()` here, `data-menu-open="info"` on `/weather`, whose
    logo no longer links to the dashboard) and by MORE → SITE INFO. The
    welcome text, the tips, and a three-line data summary (swell; wind and
    weather; buoys and tides) with a link to the legend. On `/socal`
    (`coast == 'west'`) the welcome line names Southern California, the
    buoy tip starts from REVEAL OTHER SPOTS (focused rows don't open a
    region), and the weather tip is left out. It is an
    `.about-modal` like the others; the old `.info-modal-overlay` /
    `.info-modal` rules are gone, and `.info-modal-close` and
    `.info-modal-version` style nothing.
  - **The legend** — `#legend-modal-overlay` (`.legend-modal`, at most
    470 px wide), opened by a tap on the map's own legend (`.wind-speed-scale`
    here, `.wx-legend` on `/weather`; a capture-phase click listener in
    `Menus`, because a Leaflet control may stop the click on its way up;
    both have `cursor: pointer`, `pointer-events: auto` and
    `L.DomEvent.disableClickPropagation`, so the tap reaches the legend and
    not the map), by MORE → LEGEND (beside SITE INFO) and by the link in
    site info. On SURF: the swell categories (with a link to the swell
    ratings pop-up, `#ratings-modal-overlay`: `drawRatingMatrix` draws the
    matrix through `swellCategoryOf` once the sheet is open, `_drawRatings`)
    and wind classifications (`#about-swell-legend`,
    `#about-wind-legend`, filled by `_populateAboutLegends` each time it
    opens), two notes on the map, then the complete data provenance, which
    credits every source including the map's. On `/weather` the first part
    is its key and examples instead (`#wx-more-key`); the provenance list
    is the same.
  - **iOS widgets** — `#widget-modal-overlay`, from MORE → IOS WIDGETS:
    setup steps, the loader with its copy button, the parameter table.
  - **Not run on a device** (2026-12-12): the shared menus, the popover,
    the bottom sheets and their swipe, and the legend pop-out were checked
    in the local preview at phone and desktop sizes, not on a real iPhone
    or in Safari. On the production Mac mini (2026-12-14, Chrome) the
    popover opened on hover at 1440 px, MORE was a bottom sheet at 375 px
    and the legend pop-out opened on a click; the swipe was not exercised
    there.
- **Historical strip** — `_buildHistoricalCellsHtml(stationId,
  resolutionHours)` + `buildHistoricalCell(obs, cellTime)`: a 240 h window
  ending now, `✓` overlay when `model_agreement === true`. Cells carry
  `data-time` so the mobile slider's `_sliderTimes` array picks them up
  alongside forecast cells. Toggle state lives in
  `localStorage['cs_show_history']`. `setShowHistory(val)` syncs the desktop
  toolbar pill-switch (`#desktop-history-switch`) and the More modal's
  history button (`#pref-show-history`), then anchors the rebuild on the
  model-overview column to keep its viewport-x stable across toggles.
- **History's data is fetched on intent** — `preloadHistoricalData()` fires
  `/api/buoy_historical_context` for every buoy in `CFG.spots`, and
  `_historyIntent()` calls it when nothing is loaded yet: from
  `_afterBuildTable` when history is on, on `pointerenter` of
  `#desktop-history-switch` (a mouse over it, or a finger going down on
  it), and when a phone opens MORE, where its history tile is. It is no
  longer fetched on idle after every load: that was eight requests and
  1.4 MB of JSON a visit for columns that start hidden. The first flip to
  ON can therefore show empty history cells for a moment;
  `_scheduleHistRebuild()` debounces the re-renders as the data arrives.
  `refreshAll()` re-fetches it only if it had been loaded, and each buoy's
  new context replaces the old as it lands.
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
- **The page does not scroll on a phone** — at 600 px and narrower `html`
  is `height: 100%; overflow: hidden` and `body` is `position: fixed;
  inset: 0; overflow: hidden`, both with `overscroll-behavior: none`.
  Everything on the page is pinned, but the body was `min-height: 100vh`,
  taller than a Safari tab shows, so a drag nothing else took (on an open
  menu's backdrop) scrolled the document and carried the header off.
- **Phone content box** — at 600 px and narrower `.content` is not sized
  from a viewport unit: it is `position: fixed` and pinned by its edges,
  `top: 38px` (the header) and `bottom: calc(34px + 46px + 21px)` (the time
  slider, the bottom bar, the signature strip), with `height: auto`. It
  hangs from the same fixed box as the slider and the bar, so the table
  cannot run under the slider, and the box is the same size whether the
  page is the window or the other mode's frame (`ModePeer`). Inside the
  frame `vh` and `svh` are the frame's, not the window's, which is what
  made the phone map a different size in the two modes while the box was
  `calc(100vh − …)`. The map takes 55 % of the box (`.map-section`,
  `flex: 0 0 55%`) and the table the rest; in a browser tab the map's
  height is its own calc (below). A page inside the frame cannot work
  either out — its viewport units are the frame's — so the window measures
  its own `.map-section` and sets the pixels on the frame's root
  (`ModePeer`'s `size()`, on ready, on resize and before each show:
  `--peer-map`), and the frame's stylesheet reads them
  (`html.embed .map-section { flex-basis: var(--peer-map, 55%) }`; the
  head script adds `embed`). `/weather` inlines these rules
  and does not override them. Checked in the local preview (2026-12-12)
  and on the production Mac mini (2026-12-14, Chrome at 375 px: the map
  box 379 px tall at the same place in both modes); not on a real iPhone
  or in Safari.
- **Safari-tab-only mobile layout** — one block at the end of the
  stylesheet, `@media (max-width: 600px) and (display-mode: browser)`. The
  installed web app reports `display-mode: standalone` and must not change,
  so nothing above that block is touched. In a browser tab the signature
  strip drops the 21 px home-indicator reserve to 12 px, the content box
  follows it down (`.content { bottom: calc(34px + 46px + 12px) }`), and
  the map keeps the size it has always had there (`.map-section {
  flex-basis: calc(100svh − 38px − 34px − 46px − 12px − 0.45 × (100vh −
  38px − 34px − 46px − 21px)) }`): the small-viewport box less the table
  the web app has, so the map absorbs the browser's bars and the table
  takes what is left of the pinned box. A 50 % split was tried on
  2026-12-12 and reverted the next day: it shrank the SURF map. WEATHER
  gets the same height through `--peer-map` (above), so the two are the
  same to the pixel whichever of them is the frame. The bottom bar sits
  9 px lower there, and `.mobile-time-scrubber { bottom: calc(46px + 12px) }`
  in the same block keeps the slider on it. (Before the box was pinned, this
  block also sized `.content` from `100svh`.)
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
  renders period² × height (T²·H, ft·s², `_t2h`; display only, by Cole's
  choice since v3.1.17: ranking stays H²·T) with, under it, a lane of arrows
  each for the leading and second swell pointing where it heads
  (`_drawDirLanes`). `_drawBuoySpectrum` renders the static
  spectrum at the scrubbed time (default x-axis 0–22 s, auto-extends if
  energy/components reach further). `_updateBuoyTimeLabel` and
  `_updateBuoyInfoStrip` keep the date/time label above the charts and the
  swell readout below in sync on both hover (`_attachChartHover`) and scrub
  (`_buoyScrubApply`). Component labels on the spectrum use a four-candidate
  placement loop to avoid overlap.
- **Interface guide** — regenerate `interface-guide.png` after visible UI
  changes (see Repository map). As of v3.0.2 it is out of date: it shows the
  mode switch at the right of the controls bar, the old SURF glyph, the
  footer's Refresh button and the version on the footer's centre line.

