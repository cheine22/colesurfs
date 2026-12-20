# Widgets
> Reference material moved verbatim from CLAUDE.md on 2026-11-23. Rules live in CLAUDE.md.

`widget/colesurfs.js` + `/api/widget` — the iOS home-screen widgets
(Scriptable). `api_widget` in app.py is a server-side port of
`computeModelOverview` (the Fun+ Days cell: 3 h stride from now, night
skipped, min(EURO, GFS) category, region-wind gate on both models, ≥ 2
windows per day) — change the JS rule and this together, they must agree exactly;
`_rated_hp` is the server twin of the page's `_ratedHP` (first swell
partition, the wind sea never rates).
`last_update` is the OLDER of the two model runs, labelled "today 0Z" /
"yesterday 12Z" by the run's own UTC date compared with today's local date
(the forecasters' convention — today's 00Z run is 8 PM the previous evening
here, and labelling it by its local day read "yesterday 0Z", which Cole took
for a stale run); a run dated past local today still reads "today". The phone holds a two-line loader that `await eval`s
`/widget/colesurfs.js` (served `no-store`, like every `/widget/*` response — Cloudflare
rewrites a `no-cache` `.js` or `.png` to `max-age=14400` for the client, which kept a
device on the old script and old tiles for up to four hours; the script body is one async IIFE
because `eval` parses a classic script, where top-level await is a syntax
error), so edits ship through autopull. Small = 1 region, medium = 2,
large = 4.

**The widget is an image, and the widget mockups are the spec:**
Scriptable can't load the fonts or draw the glass, so `/widget/image.png`
renders `templates/widget_render.html` (the mockup's CSS verbatim, one
widget at the mockup's own px size — `_WIDGET_DIMS` small 170×170, medium
360×170, large 360×376 — iOS rounds the corners) with headless Chrome
(`_CHROME`, writes the PNG then lingers — the route polls for the file and
kills it) at 3×, cached by content hash under `.cache/widget_png/`;
`/widget/render` serves the HTML for debugging. The script asks for the PNG
at the widget's point size × screen scale (`w`, `h`, `scale`; the template
zooms the mockup layout to that box) and, because Scriptable recompresses
any image a widget LOADS above ~500 k px (a 507² small survives, a 1080×507
medium does not — on-phone slicing can't help), the phone fetches
`/widget/tile.png` tiles (`cols`×`rows` ≤ 8, **≤ 290 px a side**,
`MAX_TILE_PX`) that the server crops from the one full render with
`_png_decode` (own reader; sips ignores a 0 crop offset) and lays them edge
to edge at 1:1. `_widget_render_lock` single-flights the Chrome run and the
decode since a widget's tiles arrive as 8–16 parallel requests. A picture
already drawn is served without the lock; one not drawn yet needs a place
in the render budget (`_widget_may_render`: 12 new pictures a minute, 8 per
address, a failed one not retried for a minute), else the route answers
503 and the widget shows its last tiles. The folder keeps 1,500 files at
most. `_widget_payload_memo` holds the Fun+ overview for 60 s, as
`_live_payload_memo` does the live payload. Point sizes
come from a screen-width table; the parameter `size=WxH` pins them and
`calibrate` shows a point ruler to read a phone's real size. Numerals
containing a 0 use Archivo (JetBrains Mono has no plain zero). FLAT's ink is
lifted on the Fun+ Days widget (`_FLAT_DARK_INK` / `_FLAT_LIGHT_INK`; the live widget's own `CAT` table lifts it to `#8c8ca6`). Tap opens the
site in Safari: a home-screen web app has no URL scheme and Shortcuts' Open
App can't target one either (tried 2026-10), so `OPEN_SHORTCUT` stays empty;
the server sends each widget's target as `X-Tap-Url` on every tile.

**Live widget** (parameters `live-lido` / `live-landing` / `live-southampton`,
medium only, `kind=live` on the image/tile routes, `/api/widget/live` →
`_live_payload`, `templates/widget_live_render.html` = direction B of the
mockup `development-assets/design-demo/widget-glass.html`, "sea glass",
round 2 — the mockup is the spec): **one constant slab, never tinted by a
rating.** Dark: the home screen's slate (`#3b475f → #262f40 → #161c28`, a
fog highlight top-left, a shade bottom-right); light: the wallpaper's bright
cloud band (`#c4ccd6 → #adb6c3 → #97a2b1`, a mid slate, never white — the
fog-white slab read as a jarring card). A grain of frost over it, then the
icon's glass pared down: dark = the gradient rim (the one glass cue), one
faint lip, the navy depth grade, no sheen / top highlight / chromatic fringe
/ inner glow (the full stack read as too much on a widget); light = a soft
cloud sheen, hairline edge, low inner frost glow, depth grade, rim fading to
the sky's blue-grey, on a slab-coloured canvas. Left =
the region buoy's partitions in the BUOY NOW cell grammar — the category
word is the hero in its category colour (`--cat`: dark = the dashboard's
cell text, FLAT lifted to `#8c8ca6`; light = the `lw` set re-lit for the
slab, FUN `#128038`, FLAT `#565965`, FIRING `#ae1d1f`, HECTIC `#4c3ddb`…,
since the dashboard's light inks went muddy on a mid slate), with a glow
(light: a halo of the category's pale cell tint `--cat-ink`), starred —
`SOLID*` — when the buoy reads FUN or better and the wind rating the
sentence leads with (the dawn hour's after sunset) is outside the good tier
(`buoy.star`, set beside `wind_tint_cat` in `_live_payload`), a light-leak
in the pane's lower-left corner (`.lk`: the colour; in light mode the pale
tint) and a meniscus along
the bottom edge (light mode borrows the dark widget's bar colour
`--cat-glow`, FLAT's its hero ink, so both themes share one bar); the swells
beneath (every category reads the way FLAT does; FLAT keeps only the
primary; a reading with no period keeps the reading-as-hero layout) +
"Swell trending X" = the worst primary rating either model forecasts in the
window, floored at the buoy ("Swell staying X" when that is the buoy's own
rating). Right = the spot's tide now + today's curve in `--tide` with the
CO-OPS highs/lows (`hilo_iso` / `hilo_height_ft`; the payload rebuilds them
from `hilo_time` while an older cached tide dict is live), then wind.
Window = the rest of today's daylight; after sunset (or before sunrise) it
is the coming daylight and the pane shows "dawn patrol wind" chips at the
sunrise hour (both models' ratings, `×2` when they agree) instead of the
outlook sentence, the label led by a weather glyph for that same hour
(`lido.weather`: `fetch_spot_weather`, the worse of the two models' kinds
by `WEATHER_KINDS` order; `WX` in the template, stroked in `--ink` like
`.ws-glyph`, no emoji; no glyph when neither model has one). The mockup
previews any glyph with `?wx=`. **The sentence leads with the rating now** — the better
model's word, starred when the two models sit in different tiers
("Textured* now"), since the slab no longer carries it — then the trend.
Tiers: good = Glassy/Groomed/Clean, Textured, bad = Messy/Blown Out; not
good → first hour either model turns good ("Messy now, trending glassy at
4 PM"), bad → first textured hour; good → first hour either model leaves
good ("Clean now, deteriorating at…" for bad, "…trending textured at…");
else "…holding for rest of day" / "…holding tomorrow" —
`_live_wind_sentence`; the mockup carries the output strings. It is set at
9 px and wraps naturally; at that size every form fits in two lines. The
wind-rating
lightness scale is the template's `WIND` / `WINDL` maps (dark inks one
step brighter than the table's; light chips pull 30 % toward `--ink` with
a lifted fill so every tier sits at or above ~4.3:1 where the chips land).
The widget is drawn at a 28 px radius, iOS's corner mask measured on a
home-screen screenshot, so the rim follows the curve. The halves lean
toward the seam (20 px outer / 10 px inner inset).

**Combined widget** (parameter `nyc-ipad-mini`, large only, `kind=combo` on
the image/tile routes, `templates/widget_combo_render.html` = direction A of
the mockup `development-assets/design-demo/widget-ipad.html` — the mockup is
the spec; added v2.0.7 for the iPad mini, whose large widget is a 305.5 pt
square): the live widget's sea-glass slab and pieces rearranged, nothing
tinted. Top-left = the live widget's buoy pane (hero word, swells, swell
trend, the corner light-leak; no meniscus). Top-right = Fun+ Days for the
spot's `buoy_region` — the count over the window in the category's hero
colour, then a strip with one cell per date the count looked at
(`_widget_overview`'s `days`: every date with at least one daylight window
from now on, so after sunset it starts tomorrow), a fun+ day lit in the
category colour with its weekday letter at full ink, then the run stamp.
Below a hairline, the spot's tide line and chart across the full width
(`TIDE_W` 266) and the wind on one row: the outlook sentence by day, the
dawn-patrol label and chips after sunset. The render context is
`_live_payload_memo(spot)` plus that one region's `/api/widget` entry; the
tap target is the dashboard. On an iPhone's taller large widget the bottom
pane takes the extra height and the tide chart grows with it.

**Half-point sizes.** An iPad's widget widths carry half points (305.5,
320.5, 327.5, 378.5 — `IPAD_SIZES` in the script, Apple's table keyed by the
screen's short × long side, picked when `Device.isPad()`), and Chrome's
window is whole CSS px. When `w` or `h` is fractional `_widget_dims_arg`
lays the page out in device px instead (window = size × scale at device
scale 1, the zoom carrying the scale; the context's `px` flag tells the PNG
and tile routes that `w`/`h` are already pixels), and the script splits the
tiles in pixels so each is a whole number of them; whole-point sizes keep
the point split, so an iPhone's requests are byte-for-byte what they were.
On an iPad the Fun+ Days and live widgets now ask for the iPad's own sizes
(the phone table had left margins); `; size=` accepts half points.

**The backdrop (iPad only).** On the iPad mini the first `nyc-ipad-mini`
widget showed a dark cross-hair where the tiles meet. The server's picture
was clean and its tiles reassembled to it byte for byte, so the seam is drawn
on the device: a tile that lands a fraction of a pixel off the screen's grid
has its edge blended with whatever is behind it, which was the widget's
near-black backing colour on a slate slab. When `Device.isPad()` the script
now also fetches the whole picture (`/widget/image.png` at the tiles' own
size and scale, so the same cached render) and sets it as the widget's
`backgroundImage`, and a seam shows the picture instead. Scriptable may
soften an image that large; under a hairline that does not show. The backing
colour itself is now the slab's tone for the two sea-glass widgets
(`BACKING`: `#262f40` dark, `#adb6c3` light) and unchanged for Fun+ Days.
Phones do not fetch the backdrop: their tiles sit on whole pixels.

Parameters: empty / `forecast-nyc` (regions in yaml order), `forecast-bi`
(Block Island Sound first; anything unrecognised = default), the three live
spots (`spot=` on `/api/widget/live` and the image routes; any `WIND_SPOTS`
entry with a tide station + shore normal works, the buoy is its
`buoy_region`), `nyc-ipad-mini` (Lido Beach; `COMBO_SPOTS` in the script),
`calibrate`; `; size=WxH` appends to any. The More modal's
▣ IOS WIDGETS button (`#widget-modal-overlay`) carries the setup steps, a
copyable loader and this table — keep it in step with the script's header
comment.

