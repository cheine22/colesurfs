# G-Land landmarks (gland.py)
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

- **Swell is sampled offshore, not at the spot** (`SWELL_NODE_LAT/LON` =
  −9.00, 114.25, ~32 km SSW). The Blambangan peninsula shadows the inshore
  model cells: GFS-Wave at the cell the pin snaps to (−8.75, 114.25) reads
  11.3 s from 180° while the next cell south reads 15.3 s from 209° in the
  same hour — the inshore cell has lost the long-period SSW entirely. Both
  models read the offshore node, which matches Surfline's deepwater
  convention and keeps GFS-vs-EURO like-for-like. **Wind and tide still come
  from the spot itself** — only waves move offshore. Do not "fix" the node
  back to the pin.
- **Geography is traced, not invented.** `SECTIONS[*].lat/lon`, `REEF_LINE`,
  `HARBOUR_CHANNEL` and `POINT_TIP` were read off Esri World Imagery by
  pixel→latlng conversion, validated by the trace landing on Surfline's pin
  to 4 decimal places. The point tip is at the **SW**; the reef runs
  **north-east** into Grajagan Bay, so sections order Kongs → Moneytrees →
  Speed Reef → (harbour channel) → Chickens → Tiger Tracks with longitude
  increasing. An earlier schematic had this backwards.
- **`SWELL_BANDS` overlap on purpose.** 165–190 outer / 190–210 Speedies /
  **205**–250 Moneytrees / 250–285 outer — so 205–210° feeds Speedies *and*
  Moneytrees. Consumers must handle multiple matches (`bandsFor()` returns a
  list, not a hit); the dial splits overlapping bands radially via the
  `ring` field so both light up. Keep in sync with `SECTIONS[*].best_dir` —
  the dial legend and the scoring must not disagree.
- **The forecast table prints exact degrees, not compass points** — a
  deliberate departure from the dashboard's `toCard()`. At G-Land the
  section a swell feeds turns on a few degrees (the 205–210° overlap), and a
  22.5°-wide compass point cannot resolve that. Don't "harmonise" it back.
- **The point map carries no live data.** Section markers and cards show
  *preferred* size/direction/period/tide only. Live rating and wind belong
  in the forecast table, not on the map.
- **EURO is fetched swell-only** (`fetch_cmems_point(..., wind_sea=False)`,
  and the same flag in `gland_euro_archive`); verified byte-identical to the
  pre-wind-sea output over 264 timeline hours.
- **Swell-window filtering (`pick_gland_swell`)** — the reason this page is
  its own module. The dashboard's energy-sorted "primary swell" is *wrong*
  at G-Land: in the dry season the largest partition is routinely a 7–8 s SE
  trade windsea that the west-facing point never sees, while the surf is a
  smaller 16 s SSW line. Partitions are scored as `H²·T · window_fit`, with
  a hard 9 s period floor (`MIN_GROUNDSWELL_PERIOD`) and a direction taper
  across `WINDOW_EDGE` (165–285°) peaking over `WINDOW_CORE` (190–250°).
  Both models are ranked the same way so model-vs-model stays
  apples-to-apples.
- **`rank_sections`** — G-Land is five waves, not one, so the page ranks
  the reef rather than rating the spot. Score is
  `(dir 30 + period ≤ 15 + tide 30 + wind 25) × size_fit × ceiling ×
  prestige`. **Size is a multiplicative gate, not an additive term** —
  Speedies on a 3 ft day must be 0, not "a bit off"; an additive version
  gave it 27/100 off good wind and tide alone. `_quality_ceiling` caps the
  whole reef by absolute swell size so a relative winner in marginal surf
  still reads marginal. `prestige` encodes that Moneytrees/Speed Reef are
  world-class and Chickens is, per Surfline, "a slightly lame little left".
- **Per-section wind** — there is no single shore-normal here. The tip faces
  due west and the shoreline swings to NNW as the wave wraps, so each
  section carries its own `offshore` bearing (Kongs wants E, inside wants
  SE; ESE is best overall). `wind_for_section` rates against that.
- **Section scoring is server-side only.** `_build_timeline` merges all
  sources onto one hourly timeline and emits a compact `sec_gfs` /
  `sec_euro` score array per hour in `SECTIONS` order. `gland.html` renders
  those numbers and never recomputes them — a draft that duplicated the
  scoring in JS drifted immediately.
- **Translation layer (`translate_upstream`)** — turns WA buoy readings into
  a G-Land arrival, following Collard/Ardhuin/Chapron (2009) swell tracking:
  back-project each buoy along its great circle at `cg = gT/4π`, triangulate
  the single storm position that explains *every* buoy's direction **and**
  agrees on when it radiated (`_fit_source`, coarse 2° grid then 0.5°
  refine), then forward-project that source to G-Land. Height uses geometric
  spreading only (`_spread_factor`, energy ∝ 1/[α·sin α]); dissipation is
  deliberately unmodelled rather than fudged. Picking each buoy's source
  independently by a storm-belt heuristic and averaging scatters sources by
  3,700 km and is meaningless: **confidence must come from rays actually
  converging** (`bearing_err_deg`, `time_spread_h`), not from how many buoys
  share a period bin; a lone buoy always fits perfectly and means nothing.
  **Unvalidated.** There is no backtest — no archive of past buoy readings
  paired with what G-Land actually did. The only check so far is a
  single-instant comparison against GFS/EURO (2026-07-29): height within
  0.2 ft and period carried through, but **arrival direction 18–23° off the
  models**, wider than the 20°-wide Speedies band — so it cannot be trusted
  to say which section a swell will feed. Sensitivity: 500 km of
  source-position error moves arrival bearing only 6.5° but shifts ETA by
  13 h, so ETA is the fragile output. Treat the whole layer as a cross-check
  on the models, never as a replacement, and don't let the UI wording drift
  toward claiming more.
- **`compare_translation_to_models`** puts that cross-check on the page: for
  each in-window cluster it looks up the timeline row at the hour the swell
  is predicted to land (arrive_epoch is UTC; timeline keys are WIB = UTC+7,
  no DST — the +7 h shift and the round-to-nearest-hour are easy to get
  wrong) and reports signed ΔHs / ΔT / ΔDir against GFS and EURO with an
  agree/close/diverge verdict. Per-cell colours are per-axis while the
  verdict combines them, so a green ΔHs next to a red verdict is correct,
  not a bug. The comparison is legitimate rather than circular **because the
  translation has no wave model anywhere in its chain** — in-situ readings
  plus geometry. If anyone seeds the translation from model data, this panel
  stops meaning anything.
- **`fetch_upstream_model_swell` uses COMBINED sea state on purpose.** A
  waverider reports total Hs/Tp/Dp, so combined is the like-for-like against
  an observation. This is the one place on the page that touches combined
  values, and it is model-vs-buoy; the G-Land forecast table stays on
  primary swell, where model-vs-model belongs. Don't "unify" the two.
- **Upstream buoys are sentinels, not intercepts.** `UPSTREAM_BUOYS` are
  2,300–2,900 km away down the WA coast and NOT on G-Land's swell rays; the
  page says so explicitly. `north_offset` is how far off due north G-Land
  sits from each buoy, and `transit_hours` is a distance scale reference,
  not an ETA. Don't let either get relabelled into a promise about arrival.
- Tide events are parabola-refined (`tide_events`); the Tide card lists the
  day's turn times, orders first and spans the grid below 720 px. The `✈︎`
  glyph is `U+2708` + `U+FE0E` (VS15) so WebKit keeps it monochrome text.
- `/gland` shares the review page's shell (sticky header with crumb, cards,
  the `--gap` rhythm, safe-area footer `← DASHBOARD · MORE`, More modal with
  theme + version). G-Land is a trip destination, not part of the NY/NJ/NE
  forecast: it has no row on the dashboard and is reached from the More
  modal only.

