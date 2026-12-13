# Review / Seasons pages
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

- `templates/review.html` — `/review`, the Conditions Reviewer: per region,
  a days-per-rating histogram, gap histogram ("Days between fun+ swells",
  weekly bins <7 … 35+, captioned with count, average and median), daily
  peak energy (ft²·s, coloured by the day's rating) and daily peak period
  (with the day's period range behind it), one card each, over a review
  period (calendar year / trailing 365 d / season in progress "(so far)",
  listed first / last completed seasons / custom or season + year back to
  2019). Seasons run equinox to solstice on fixed dates — Mar/Jun/Sep/Dec
  21; winter is named for the year of its Jan–Mar part — via
  `fun_days.season_of` and the page's `seasonRange()`, not calendar months;
  the two definitions must stay in step. Reads `/api/review?start&end` →
  `fun_days.review_payload` (10-min TTL), which builds missing ledger years
  on demand when the buoy has obs shards for that year. Charts are
  hand-drawn canvas (no chart library — the page inlines everything like the
  rest of the site); theme key is the dashboard's `wave-theme` so the choice
  follows the user between pages. Layout runs on one `--gap` custom property
  (18 px / 12 px phone) shared by the wrap padding, panel margins and the
  empty-collapsing `.status` line; footer is `← DASHBOARD · MORE` inside
  safe-area insets, version lives in the More modal. The period's fun+ count
  sits once, top-right of the histogram card. `renderFunDef` writes the fun+
  threshold sentence from `CFG.swell_bands` and the surfable-wind sentence
  from `CFG.wind_rating` (duplicated verbatim in `seasons.html` — change
  both); it is minimized by default behind a "How fun+ days and droughts are
  counted" toggle. Links to the Seasonal Analysis under the descriptor.
- `templates/seasons.html` — `/seasons`, Seasonal Analysis: region picker
  only, four season-by-year tables (Flat / Fun+ / `Solid/Firing` = days
  rated SOLID or FIRING / drought length as `avg (med)` days; each column
  shaded by value with its maximum bold, a muted `n/N d` marker on seasons
  the buoy only partly covered, cards two across below 1400 px) from
  `/api/review/seasons` → `fun_days.season_tables` (1 h TTL; overlays the
  same live tail as `rows_between` so the season in progress matches
  `/review` to today's row; persisted to `.cache/` — delete the md5 file for
  key `fun_days.season_tables:():[]` after changing the row schema or the
  restart serves the old shape for up to an hour). Fall 2019 onward — winter
  2019 would need Dec 2018, which isn't archived; `SEASONS_FIRST_YEAR`. Links
  to `/review?region=` at the bottom and in its More modal.
- Both pages share the shell (54 px header, 46 px on phones, logo + page
  name persistent at 18 px; the region select slides into the header's right
  side / its own phone row once the primary selector scrolls under —
  `initCondensedHeader`, `body.condensed`), the remembered region key
  `cs_review_region`, `?region=<buoy_id>` deep links, the More modal
  placement (lower on phones: 18 vh top padding, safe-area aware) and
  `_review_inline_config()` in app.py (the route inlines
  `swell_rules.load_bands()` / `wind_rules.load_config()`, so neither page
  hard-codes either scheme). Neither shows the full rating-scale legend.
  `overflow-x` must stay on `html` only — on `body` it breaks the sticky
  header. The dashboard's More modal (and `/weather`'s) lists
  ▤ CONDITIONS REVIEWER only; Seasonal Analysis is reached from `/review`
  (the link under the descriptor and its More modal) and from the regional
  view's fun+ summary row, which still links to both (two text buttons on
  their own line under the tally and drought text).

