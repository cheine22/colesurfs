"""Self-rendered bathymetry basemap tiles.

CARTO started watermarking key-less raster tiles (2026-08), and every
key-free alternative bakes labels, roads or land relief into the image. So
the dashboard draws its own: NOAA NCEI's DEM_global_mosaic (coastal relief
models over an ETOPO base; DEM_all is coastal-only and returns sparse,
wrong-valued blocks at zoom ≤ 6) supplies raw float32 elevation for each
tile's bbox, land is painted
flat and the sea is shaded by depth in the theme palette. Nothing else is
drawn. Rendered PNGs are cached on disk for good under
.cache/bathy_tiles/<STYLE>/ — bump STYLE for any palette/ramp change so
browsers (immutable cache headers) and the disk cache both roll over.
"""
import math
import os
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout

import numpy as np
import requests

from cache import record_api_calls, _DISK_CACHE_DIR

STYLE = "v6"                 # v6: retina coast tiles emitted at the full 512 px render
TILE = 256
ZMIN, ZMAX = 4, 13            # 4 = the map's minZoom; 13 = maxZoom 12 + detectRetina
# Render envelope (lon/lat); tiles wholly outside 404 so this isn't an open proxy.
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = -86.0, -55.0, 28.0, 50.0
# The west coast's (v3.1, /socal): Southern California and its approaches.
WEST_ENVELOPE = (-125.0, -114.0, 30.0, 37.5)   # lon min, lon max, lat min, lat max
# The zoomed-out map (v3.0.2) reaches well past that: up to WIDE_ZMAX the
# envelope is the wide box below — the fields' 1° grid (wind_field.W_*) with
# room for a desktop map at zoom 4 to fill its corners. Past WIDE_ZMAX the
# map is only drawn inside the envelope above: the wide area is for looking
# at from afar, not for zooming into. The tiles under the fields' own box
# (WIDE_FIELDS) are pre-rendered, so panning the zoomed-out map never waits
# on NOAA.
WIDE_ZMAX = 7                 # the view's zoom 6 on a retina screen
WIDE_ENVELOPE = (-140.0, 0.0, -8.0, 66.0)   # lon min, lon max, lat min, lat max
WIDE_FIELDS = (-102.0, -34.0, 6.0, 62.0)    # wind_field.W_LON_W, W_LON_E, W_LAT_S, W_LAT_N
NOAA_URL = ("https://gis.ngdc.noaa.gov/arcgis/rest/services/"
            "DEM_mosaics/DEM_global_mosaic/ImageServer/exportImage")
TILE_DIR = os.path.join(_DISK_CACHE_DIR, "bathy_tiles", STYLE)

# Depth ramp: the shelf (0–SHELF m) gets half the ramp so nearshore bathymetry
# reads, the slope/canyons (SHELF–DEEP m) get the other half.
SHELF, DEEP = 200.0, 4000.0
PALETTES = {
    "dark":  {"land": (0x2e, 0x2e, 0x3c), "shallow": (0x12, 0x12, 0x19), "deep": (0x05, 0x05, 0x0a)},
    "light": {"land": (0xf7, 0xf7, 0xf9), "shallow": (0xdc, 0xe1, 0xea), "deep": (0xb0, 0xbb, 0xcd)},
}
# Coastline-only styles (transparent except an anti-aliased line on the
# land/sea boundary) drawn ABOVE the wind colour field so the coast stays a
# clean edge while wind shows over land and sea alike. `dpr` picks the line
# weight: with detectRetina a tile pixel is half a CSS pixel.
COAST = {
    "coast-dark":  {"rgb": (0x06, 0x06, 0x0c), "alpha": 0.82, "wash": (0x9c, 0x9c, 0xac), "wash_alpha": 0.26},
    "coast-light": {"rgb": (0x14, 0x14, 0x2a), "alpha": 0.78, "wash": (0xff, 0xff, 0xff), "wash_alpha": 0.36},
}
# `wash` is a translucent land fill drawn with the line: land reads muted and
# (as in the v1 basemap) lighter than the sea while the wind still shows
# through it. Line half-widths are px at the 2× render; the dpr-2 variant is
# displayed at half size, so it draws thicker to land at ~1 CSS px.
COAST_HALF_WIDTH = {1: 2.6, 2: 2.8}   # dpr 2 is emitted at the 2× render itself (512 px), so no doubling
COAST_EDGE = 2.6                       # steeper ramp → a crisp core, anti-aliased only by the 2× → 1× box filter
STYLES = list(PALETTES) + list(COAST)
MARGIN = 32                            # px of neighbour context at the 2× render (seam-free cleanup)
# A connected component may only be filled/dropped when it is small enough
# to lie wholly inside every neighbour's margin window too — otherwise the
# tile that sees all of it removes it and the tile that sees part of it
# keeps it, and the seam shows. 600 px ≈ a 28 px disc, under MARGIN.
MAX_COMPONENT_PX = 600
BLOCK = 2                              # tiles per side fetched from NOAA in one request (2×2 → 4 tiles)

_R = 6378137.0
_ORIGIN = math.pi * _R


def _tile_bbox(z, x, y):
    size = 2 * _ORIGIN / (2 ** z)
    xmin = -_ORIGIN + x * size
    ymax = _ORIGIN - y * size
    return xmin, ymax - size, xmin + size, ymax


def _in_envelope(z, x, y):
    xmin, ymin, xmax, ymax = _tile_bbox(z, x, y)
    lon0, lon1 = xmin / _ORIGIN * 180, xmax / _ORIGIN * 180
    lat0 = math.degrees(math.atan(math.sinh(ymin / _R)))
    lat1 = math.degrees(math.atan(math.sinh(ymax / _R)))
    boxes = (WIDE_ENVELOPE,) if z <= WIDE_ZMAX else ((LON_MIN, LON_MAX, LAT_MIN, LAT_MAX), WEST_ENVELOPE)
    return any(lon1 > a and lon0 < b and lat1 > c and lat0 < d for a, b, c, d in boxes)


def _lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


# ── minimal TIFF (uncompressed float32) reader — Pillow isn't a dependency ──
_TIFF_TYPES = {1: ("B", 1), 3: ("H", 2), 4: ("I", 4), 11: ("f", 4), 12: ("d", 8), 16: ("Q", 8)}


def _tiff_tags(buf):
    """(byte order, {tag: values}) of a classic TIFF's first IFD."""
    bo = {b"II": "<", b"MM": ">"}[buf[:2]]
    if struct.unpack(bo + "H", buf[2:4])[0] != 42:
        raise ValueError("not a classic TIFF")
    ifd = struct.unpack(bo + "I", buf[4:8])[0]
    n = struct.unpack(bo + "H", buf[ifd:ifd + 2])[0]
    tags = {}
    for i in range(n):
        off = ifd + 2 + i * 12
        tag, typ, cnt = struct.unpack(bo + "HHI", buf[off:off + 8])
        if typ not in _TIFF_TYPES:
            continue
        fmt, sz = _TIFF_TYPES[typ]
        total = sz * cnt
        if total <= 4:
            data = buf[off + 8:off + 8 + total]
        else:
            p = struct.unpack(bo + "I", buf[off + 8:off + 12])[0]
            data = buf[p:p + total]
        tags[tag] = struct.unpack(bo + fmt * cnt, data)
    return bo, tags


def _parse_tiff_f32(buf):
    bo, tags = _tiff_tags(buf)
    w, h = tags[256][0], tags[257][0]
    if tags.get(259, (1,))[0] != 1 or tags.get(258, (32,))[0] != 32 or tags.get(339, (3,))[0] != 3:
        raise ValueError("unexpected TIFF encoding (need uncompressed float32)")
    dt = np.dtype(bo + "f4")
    if 273 in tags:                      # strips
        raw = b"".join(buf[o:o + c] for o, c in zip(tags[273], tags[279]))
        return np.frombuffer(raw, dtype=dt, count=w * h).reshape(h, w)
    # tiled layout; a zero byte count is a sparse (absent) block → NaN
    tw, th = tags[322][0], tags[323][0]
    out = np.full((h, w), np.nan, dtype=np.float32)
    per_row = math.ceil(w / tw)
    for i, (o, c) in enumerate(zip(tags[324], tags[325])):
        if c == 0:
            continue
        t = np.frombuffer(buf[o:o + c], dtype=dt, count=tw * th).reshape(th, tw)
        r, col = (i // per_row) * th, (i % per_row) * tw
        out[r:r + th, col:col + tw] = t[:min(th, h - r), :min(tw, w - col)]
    return out


def _parse_tiff_i16(buf):
    """Metres from an AWS Terrain Tiles GeoTIFF: 16-bit integers, DEFLATE
    (or none), horizontal differencing predictor, tiled or striped."""
    bo, tags = _tiff_tags(buf)
    w, h = tags[256][0], tags[257][0]
    comp, pred = tags.get(259, (1,))[0], tags.get(317, (1,))[0]
    if tags.get(258, (16,))[0] != 16 or tags.get(277, (1,))[0] != 1 or comp not in (1, 8, 32946) or pred not in (1, 2):
        raise ValueError("unexpected TIFF encoding (need 16-bit, deflate, predictor 1|2)")
    signed = tags.get(339, (1,))[0] == 2
    dt = np.dtype(bo + ("i2" if signed else "u2"))

    def block(raw, bw, bh):
        if comp != 1:
            raw = zlib.decompress(raw)
        a = np.frombuffer(raw, dtype=dt, count=bw * bh).reshape(bh, bw)
        if pred == 2:                     # each sample is the difference from its left neighbour, mod 2^16
            a = np.cumsum(a.astype(np.uint16), axis=1, dtype=np.uint16).view(np.int16 if signed else np.uint16)
        return a.astype(np.float32)

    out = np.full((h, w), np.nan, dtype=np.float32)
    if 273 in tags:                       # strips
        rps = tags.get(278, (h,))[0]
        for i, (o, c) in enumerate(zip(tags[273], tags[279])):
            r = i * rps
            n = min(rps, h - r)
            out[r:r + n] = block(buf[o:o + c], w, n)
        return out
    tw, th = tags[322][0], tags[323][0]
    per_row = math.ceil(w / tw)
    for i, (o, c) in enumerate(zip(tags[324], tags[325])):
        if c == 0:
            continue
        r, col = (i // per_row) * th, (i % per_row) * tw
        out[r:r + th, col:col + tw] = block(buf[o:o + c], tw, th)[:min(th, h - r), :min(tw, w - col)]
    return out


def _fetch_elev(bbox, px, margin=0):
    """Float32 elevation for the tile bbox, optionally with `margin` extra
    pixels of context on every side (the bbox is widened to match)."""
    if margin:
        xmin, ymin, xmax, ymax = bbox
        m = (xmax - xmin) * margin / px
        bbox, px = (xmin - m, ymin - m, xmax + m, ymax + m), px + 2 * margin
    params = {
        "bbox": ",".join(f"{v:.3f}" for v in bbox), "bboxSR": 3857, "imageSR": 3857,
        "size": f"{px},{px}", "format": "tiff", "pixelType": "F32",
        "interpolation": "RSP_BilinearInterpolation", "f": "image",
    }
    for attempt in (1, 2):
        try:
            r = requests.get(NOAA_URL, params=params, timeout=(10, 45))
            r.raise_for_status()
            record_api_calls("bathy_tiles", 1)
            elev = _parse_tiff_f32(r.content)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5)
    if elev.shape != (px, px):
        raise ValueError(f"NOAA returned {elev.shape}, wanted {(px, px)}")
    return elev


# Fallback elevation (v3.1.5): AWS Terrain Tiles' GeoTIFFs — 512 px per tile,
# the render's own resolution (TILE × 2) in the same Web Mercator tiling — for
# when NOAA can't serve a group (NOAA's GIS server has been down since
# 2026-12-16). Sources (SoCal): USGS 3DEP, SRTM, ETOPO1, INEGI (Baja).
AWS_TILES = "https://s3.amazonaws.com/elevation-tiles-prod/geotiff/{z}/{x}/{y}.tif"
_aws = requests.Session()


def _fetch_elev_aws(z, bx, by, size, margin):
    """Elevation for the size×size group at (bx, by) plus `margin` px on every
    side, as one float32 array: the group's tiles and the ring around them,
    mosaicked and cut."""
    px, n = TILE * 2, 2 ** z
    k = size + 2                                   # the group and one tile around it
    mosaic = np.empty((k * px, k * px), np.float32)
    for j in range(k):
        y = by - 1 + j
        for i in range(k):
            x = (bx - 1 + i) % n
            if not 0 <= y < n:                     # past the poles: no data (a gap in the cut raises)
                mosaic[j * px:(j + 1) * px, i * px:(i + 1) * px] = np.nan
                continue
            r = _aws.get(AWS_TILES.format(z=z, x=x, y=y), headers={"User-Agent": "colesurfs basemap"},
                         timeout=(10, 30))
            r.raise_for_status()
            record_api_calls("bathy_tiles_aws", 1)
            t = _parse_tiff_i16(r.content)
            if t.shape != (px, px):
                raise ValueError(f"AWS tile {z}/{x}/{y} is {t.shape}, wanted {(px, px)}")
            mosaic[j * px:(j + 1) * px, i * px:(i + 1) * px] = t
    elev = mosaic[px - margin:(size + 1) * px + margin, px - margin:(size + 1) * px + margin]
    if np.isnan(elev).any():
        raise ValueError("AWS mosaic has gaps")
    return np.ascontiguousarray(elev)


def _png(rgb):
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def _png_rgba(rgba):
    h, w, _ = rgba.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgba.reshape(h, w * 4)], axis=1).tobytes()

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def _clean(elev):
    e = np.nan_to_num(elev.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    e[e < -20000] = 0.0                  # nodata sentinel
    return e


def _box(a, r):
    """Separable box mean, window 2r+1, edges replicated."""
    r = int(r)
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(p, axis=0)
    c = np.concatenate([np.zeros((1, c.shape[1]), c.dtype), c], axis=0)
    a = (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1)
    c = np.cumsum(a, axis=1)
    c = np.concatenate([np.zeros((c.shape[0], 1), c.dtype), c], axis=1)
    return (c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)


def _coast_mask(elev, z):
    """Land mask for the coastline: the raw 0 m contour turns tidal marsh and
    coastal ponds into a tangle at zoom ≥ 10, so land specks / hairlines
    narrower than ~40 m are opened away, water channels narrower than ~120 m
    are closed (the bays and inlets stay, the marsh creeks go), enclosed
    ponds under ~0.25 km² are filled and islands under ~1.5 km² (never less
    than 0.1 % of the tile) are dropped — all in metres, so every zoom gets
    the same geography: a rule finer than a pixel is skipped rather than
    rounded up (Block Island would otherwise vanish at zoom 7). The
    elevation carries MARGIN px of neighbour context so the cleanup sees
    across tile seams; callers crop afterwards. Pond filling is by size, not
    by edge contact, so a pond straddling a seam is treated alike on both
    sides."""
    from scipy import ndimage
    land = _clean(elev) >= 0
    m_per_px = 156543.03 * 0.77 / (2 ** z) / 2          # 2× render, cos(40°) for this envelope
    m2_per_px = m_per_px ** 2
    struct = np.ones((3, 3), bool)
    it = int(20 / m_per_px)                              # floor: a rule under one pixel is skipped, not rounded up
    if it:
        land = ndimage.binary_opening(land, struct, iterations=min(it, 4))
    it = int(60 / m_per_px)
    if it:
        land = ndimage.binary_closing(land, struct, iterations=min(it, 6))
    hole_px = int(np.clip(2.5e5 / m2_per_px, 4, MAX_COMPONENT_PX))
    speck_px = int(np.clip(1.5e6 / m2_per_px, 4, MAX_COMPONENT_PX))
    for inv in (True, False):                      # water holes, then land specks
        a = ~land if inv else land
        lab, n = ndimage.label(a)
        if not n:
            continue
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        sizes = np.bincount(lab.ravel())
        small = sizes < (hole_px if inv else speck_px)
        small[edge] = False
        small[0] = False
        if inv:
            land = land | small[lab]
        else:
            land = land & ~small[lab]
    return land


def _render_coast(mask, style, dpr, z=0):
    """The land wash plus a line along the cleaned land/sea boundary: the
    land mask box-blurred gives a ramp across the coast, 1 − |2·blur − 1|
    peaks on the boundary, and the 2× → 1× box filter anti-aliases both like
    the bathymetry's coast. Composited premultiplied so the line sits on
    the wash. The same weight at every zoom — the mask cleanup is what
    keeps zoom ≥ 10 quiet."""
    c = COAST[style]
    land = mask.astype(np.float32)
    ramp = _box(land, COAST_HALF_WIDTH[dpr])
    line = np.clip((1.0 - np.abs(2.0 * ramp - 1.0)) * COAST_EDGE, 0.0, 1.0)
    line[(ramp < 1e-3) | (ramp > 1 - 1e-3)] = 0.0
    crop = (slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))
    la = line[crop] * c["alpha"]
    wa = land[crop] * c["wash_alpha"]
    a = la + wa * (1.0 - la)
    pre = (np.array(c["rgb"], np.float32) * la[..., None]
           + np.array(c["wash"], np.float32) * (wa * (1.0 - la))[..., None])
    h, w = a.shape
    if dpr == 2:
        # the retina variant ships the 2× render itself: a 512 px tile Leaflet
        # shows at 128 CSS px, so a DPR-2 screen is 1:1 and a DPR-3 phone
        # downsamples instead of blurring a 256 px tile up
        a2, pre2 = a, pre
    else:
        a2 = a.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
        pre2 = pre.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    rgba = np.zeros(a2.shape + (4,), np.uint8)
    nz = a2 > 1e-4
    rgba[..., :3][nz] = np.clip((pre2[nz] / a2[nz][:, None]).round(), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip((a2 * 255).round(), 0, 255).astype(np.uint8)
    return _png_rgba(rgba)


def _render(elev, theme, mask):
    """elev is rendered at 2× and box-filtered down, which anti-aliases the
    coast. Land is the cleaned coast mask, not the raw 0 m contour, so the
    creeks the coastline layer has filled don't ghost through the wind field
    as unexplained dark lines."""
    p = PALETTES[theme]
    e = _clean(elev)[MARGIN:-MARGIN, MARGIN:-MARGIN]
    land_mask = mask[MARGIN:-MARGIN, MARGIN:-MARGIN]
    depth = np.clip(-e, 0, None)
    t = (0.5 * np.sqrt(np.minimum(depth, SHELF) / SHELF)
         + 0.5 * np.sqrt(np.clip(depth - SHELF, 0, DEEP - SHELF) / (DEEP - SHELF)))
    shallow, deep = np.array(p["shallow"], np.float32), np.array(p["deep"], np.float32)
    sea = shallow + (deep - shallow) * t[..., None]
    rgb = np.where(land_mask[..., None], np.array(p["land"], np.float32), sea)
    h, w, _ = rgb.shape
    rgb = rgb.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    return _png(np.clip(rgb.round(), 0, 255).astype(np.uint8))


def _variants():
    for th in PALETTES:
        yield th, 1
    for st in COAST:
        for dpr in COAST_HALF_WIDTH:
            yield st, dpr


def _render_variant(elev, style, dpr, z, mask):
    return _render(elev, style, mask) if style in PALETTES else _render_coast(mask, style, dpr, z)


def _path(style, z, x, y, dpr=1):
    name = style if style in PALETTES else f"{style}@{dpr}x"
    return os.path.join(TILE_DIR, name, str(z), str(x), f"{y}.png")


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


# ── Rendering never runs on a page's request thread (v3.1.3) ──────────────────
# A tile not on disk needs a NOAA fetch (~5 MB for a group) and a render. Done
# inside the request, as before, a failing or slow NOAA held a server thread
# for minutes per tile (three 60 s tries, then a single-tile retry, all behind
# the group's lock); one /socal visit — every SoCal tile uncached, NOAA
# answering 503 — filled all 16 Waitress threads and the whole site stopped
# answering (2026-12-16; reproduced offline: /robots.txt took 33 s). Now:
#  - renders run on a pool of RENDER_WORKERS (prewarm shares it); a request
#    waits at most RENDER_WAIT_S for its group, and only WAITERS requests wait
#    at once — the rest get an immediate 503 (TileUnavailable → Retry-After)
#    while the render goes on behind them;
#  - a group whose render failed is not tried again for FAIL_BACKOFF_S;
#  - BREAKER_FAILS failed renders in a row mean NOAA is down: for
#    BREAKER_OPEN_S nothing is fetched and every missing tile is a 503 at once;
#  - at most MAX_QUEUED groups wait for the pool; past that, a 503.
RENDER_WORKERS = 2
RENDER_WAIT_S = 4.0
WAITERS = 6
FAIL_BACKOFF_S = 600
BREAKER_FAILS = 3
BREAKER_OPEN_S = 300
MAX_QUEUED = 64
PROVISIONAL_MAX_AGE = 3600     # s browsers keep a fallback tile (NOAA's are immutable)


class TileUnavailable(Exception):
    """The tile is not on disk and can't be had right now (being rendered, both
    sources down, or a recent failure). The route answers 503 with Retry-After."""


_render_pool = ThreadPoolExecutor(max_workers=RENDER_WORKERS, thread_name_prefix="bathy-render")
_render_guard = threading.Lock()
_render_inflight: dict = {}       # (z, bx, by) → Future of its render
_render_failed: dict = {}         # (z, bx, by) → monotonic time its last render failed on every source
_breakers = {"noaa": {"fails": 0, "open_until": 0.0}, "aws": {"fails": 0, "open_until": 0.0}}
_waiters = threading.BoundedSemaphore(WAITERS)


def source_available(src: str) -> bool:
    """False while that source's breaker is open (BREAKER_FAILS failures running)."""
    return time.monotonic() >= _breakers[src]["open_until"]


def noaa_available() -> bool:
    return source_available("noaa")


def _note(src, ok, err=None):
    with _render_guard:
        b = _breakers[src]
        if ok:
            b["fails"] = 0
            return
        b["fails"] += 1
        if b["fails"] >= BREAKER_FAILS and time.monotonic() >= b["open_until"]:
            b["open_until"] = time.monotonic() + BREAKER_OPEN_S
            print(f"[bathy] {src} failing ({b['fails']} renders in a row): no fetches from it for "
                  f"{BREAKER_OPEN_S // 60} min; last: {err}", flush=True)


def _recently_failed(key) -> bool:
    t = _render_failed.get(key)
    return t is not None and time.monotonic() - t < FAIL_BACKOFF_S


# A group rendered from the fallback is provisional: a marker file says so,
# its tiles go out with a short max-age, and prewarm renders it again from
# NOAA once NOAA answers (then the marker goes and the tiles are immutable).
def _provisional_path(z, bx, by):
    return os.path.join(TILE_DIR, "provisional", str(z), f"{bx}_{by}")


def is_provisional(z, x, y) -> bool:
    return os.path.exists(_provisional_path(z, x - x % BLOCK, y - y % BLOCK))


def _mark_provisional(z, bx, by):
    mark = _provisional_path(z, bx, by)
    os.makedirs(os.path.dirname(mark), exist_ok=True)
    open(mark, "w").close()


def _provisional_groups() -> list:
    """Every group with a marker on disk, wherever it was drawn (a page's
    render or prewarm's), lowest zoom first."""
    root, out = os.path.join(TILE_DIR, "provisional"), []
    try:
        zooms = os.listdir(root)
    except OSError:
        return out
    for zd in zooms:
        try:
            names = os.listdir(os.path.join(root, zd))
        except OSError:
            continue
        for n in names:
            bx, _, by = n.partition("_")
            if zd.isdigit() and bx.isdigit() and by.isdigit():
                out.append((int(zd), int(bx), int(by)))
    return sorted(out)


def _render_job(z, bx, by, upgrade=False):
    """Render one group on a pool thread: from NOAA, else (unless this is an
    upgrade of a provisional group) from AWS, skipping a source whose breaker
    is open."""
    key, last = (z, bx, by), None
    if source_available("noaa"):
        try:
            _render_block(z, bx, by, source="noaa")
            _note("noaa", True)
            try:
                os.remove(_provisional_path(z, bx, by))
            except OSError:
                pass
            with _render_guard:
                _render_failed.pop(key, None)
            return
        except Exception as e:
            _note("noaa", False, e)
            last = e
    if upgrade:
        raise TileUnavailable("NOAA unavailable")  # keep the provisional tiles
    if source_available("aws"):
        try:
            # marked once the fetch has worked and before the first tile is
            # written: a tile served mid-write must not go out immutable
            _render_block(z, bx, by, source="aws", before_write=lambda: _mark_provisional(z, bx, by))
            _note("aws", True)
            with _render_guard:
                _render_failed.pop(key, None)
            return
        except Exception as e:
            _note("aws", False, e)
            last = e
    with _render_guard:
        _render_failed[key] = time.monotonic()
    raise last if last is not None else TileUnavailable("no source available")


def _submit(z, bx, by, upgrade=False):
    """The render of group (z, bx, by) — single-flight — started if none is."""
    key = (z, bx, by)
    with _render_guard:
        fut = _render_inflight.get(key)
        if fut is not None and not fut.done():
            return fut
        if len(_render_inflight) > MAX_QUEUED:
            for k in [k for k, f in _render_inflight.items() if f.done()]:
                del _render_inflight[k]
            if len(_render_inflight) >= MAX_QUEUED:
                raise TileUnavailable("render queue full")
        fut = _render_inflight[key] = _render_pool.submit(_render_job, z, bx, by, upgrade)
        return fut


def _block_bbox(z, bx, by, size=BLOCK):
    """Mercator bbox of the size×size tile group whose top-left tile is (bx, by)."""
    xmin, _, _, ymax = _tile_bbox(z, bx, by)
    _, ymin, xmax, _ = _tile_bbox(z, bx + size - 1, by + size - 1)
    return xmin, ymin, xmax, ymax


def _render_block(z, bx, by, size=BLOCK, source="noaa", before_write=None):
    """Fetch one size×size group of tiles from NOAA or the AWS fallback (plus
    MARGIN around the group) and write every style variant of every tile in
    it. Each tile's own margin window is a slice of the group, so the cleanup
    stays seam-free. `before_write` runs between the fetch and the first write."""
    px = TILE * 2
    if source == "aws":
        elev = _fetch_elev_aws(z, bx, by, size, MARGIN)
    else:
        elev = _fetch_elev(_block_bbox(z, bx, by, size), px * size, MARGIN)
    if before_write:
        before_write()
    for i in range(size):
        for j in range(size):
            x, y = bx + j, by + i
            if not (0 <= x < 2 ** z and 0 <= y < 2 ** z) or not _in_envelope(z, x, y):
                continue
            sub = elev[i * px:i * px + px + 2 * MARGIN, j * px:j * px + px + 2 * MARGIN]
            mask = _coast_mask(sub, z)               # once per tile, shared by the four coast variants
            for st, d in _variants():
                _write(_path(st, z, x, y, d), _render_variant(sub, st, d, z, mask))


def tile_png(style, z, x, y, dpr=1):
    """PNG bytes for one tile, or None when out of range; TileUnavailable when
    it isn't on disk and can't be rendered within RENDER_WAIT_S. One NOAA
    fetch renders every style variant of a BLOCK×BLOCK group of tiles, so a
    theme switch never refetches and a pan over fresh ground costs a quarter
    of the requests; the render is single-flight per group, on the pool.
    `style` is a PALETTES theme or a COAST style (then `dpr` 1 | 2)."""
    dpr = 2 if dpr == 2 else 1
    if style not in STYLES or not (ZMIN <= z <= ZMAX) or not (0 <= x < 2 ** z and 0 <= y < 2 ** z):
        return None
    path = _path(style, z, x, y, dpr)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    if not _in_envelope(z, x, y):
        return None
    bx, by = x - x % BLOCK, y - y % BLOCK
    if _recently_failed((z, bx, by)):
        raise TileUnavailable("failed recently")
    if not (source_available("noaa") or source_available("aws")):
        raise TileUnavailable("no source available")
    fut = _submit(z, bx, by)
    if not _waiters.acquire(blocking=False):
        raise TileUnavailable("rendering")        # enough requests are waiting already
    try:
        fut.result(timeout=RENDER_WAIT_S)
    except _FutureTimeout:
        raise TileUnavailable("rendering")
    except TileUnavailable:
        raise
    except Exception as e:
        raise TileUnavailable(f"render failed: {e}")
    finally:
        _waiters.release()
    if not os.path.exists(path):
        raise TileUnavailable("not rendered")
    with open(path, "rb") as f:
        return f.read()


def _default_view_tiles():
    """Tiles under the dashboard's default desktop + mobile framing, z 6–9
    (retina fetches one zoom deeper than the view)."""
    lon0, lon1, lat0, lat1 = -75.6, -68.8, 38.6, 43.2
    for z in range(6, 10):
        x0, y0 = _lonlat_to_tile(lon0, lat1, z)
        x1, y1 = _lonlat_to_tile(lon1, lat0, z)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                yield z, x, y


def _region_view_tiles():
    """Tiles under every regional view (desktop and phone framing) at its zoom
    and one deeper for retina — a region's first open shouldn't wait on NOAA."""
    from config import COASTS
    for rv in (v for c in COASTS.values() for v in c["region_views"].values()):
        for center, zoom in ((rv["center"], rv["zoom"]),
                             (rv.get("mobile_center", rv["center"]), rv.get("mobile_zoom", rv["zoom"]))):
            lat, lon = center
            for z in (zoom, zoom + 1):
                if not (ZMIN <= z <= ZMAX):
                    continue
                half = 520 * 360 / (256 * 2 ** z)          # ≈ half a 1040 px map, in degrees of lon
                lon0, lon1 = lon - half, lon + half
                lat0, lat1 = lat - half * 0.75, lat + half * 0.75
                x0, y0 = _lonlat_to_tile(lon0, lat1, z)
                x1, y1 = _lonlat_to_tile(lon1, lat0, z)
                for x in range(x0, x1 + 1):
                    for y in range(y0, y1 + 1):
                        yield z, x, y


# Every tile of the NY / New England core at the zooms a user pans through
# (6–11; 12+ only under the regional views), rendered once. WEST_CORE: the
# same for /socal, Ventura to Trestles.
CORE = (-76.0, -68.5, 38.3, 43.6)
WEST_CORE = (-120.0, -117.0, 32.9, 34.7)


def _core_tiles(box=CORE):
    lon0, lon1, lat0, lat1 = box
    for z in range(6, 12):
        x0, y0 = _lonlat_to_tile(lon0, lat1, z)
        x1, y1 = _lonlat_to_tile(lon1, lat0, z)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                yield z, x, y


def _wide_tiles():
    """Every tile under the fields' wide box at the zoomed-out zooms (about
    950 tiles, 240 groups), lowest zoom first."""
    lon0, lon1, lat0, lat1 = WIDE_FIELDS
    for z in range(ZMIN, WIDE_ZMAX + 1):
        x0, y0 = _lonlat_to_tile(lon0, lat1, z)
        x1, y1 = _lonlat_to_tile(lon1, lat0, z)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                yield z, x, y


PREWARM_DELAY_S = 180      # after boot: the warmer and the wind updater go first
PREWARM_PAUSE_S = 0.5      # between groups
PREWARM_RETRY_S = 1800     # a pass that could not finish (NOAA down) runs again


def prewarm():
    """The default + regional views first (a fresh install is usable within
    a few minutes), then the core boxes, then the wide box: every group not
    on disk (from NOAA, or AWS when NOAA can't). Then every provisional group
    on disk, wherever it was drawn, again from NOAA once NOAA answers. One
    group at a time through the render pool (with pages' renders never more
    than RENDER_WORKERS fetches at once). Returns True once every group is
    on disk from NOAA."""
    complete = True
    for label, tiles in (("views", list(_default_view_tiles()) + list(_region_view_tiles())),
                         ("core", list(_core_tiles())),
                         ("west core", list(_core_tiles(WEST_CORE))),
                         ("wide", list(_wide_tiles()))):
        groups = list(dict.fromkeys((z, x - x % BLOCK, y - y % BLOCK) for z, x, y in tiles if _in_envelope(z, x, y)))
        missing = [g for g in groups if not os.path.exists(_path("dark", *g))]
        if not missing:
            continue
        print(f"[bathy] pre-rendering {label}: {len(missing)} groups missing…", flush=True)
        done = 0
        for g in missing:
            if not (source_available("noaa") or source_available("aws")):
                print(f"[bathy] pre-render {label} paused, no source available; again in "
                      f"{PREWARM_RETRY_S // 60} min", flush=True)
                return False
            if _recently_failed(g):
                complete = False
                continue
            try:
                _submit(*g).result()
                done += 1
            except Exception:
                complete = False
            time.sleep(PREWARM_PAUSE_S)
        print(f"[bathy] pre-render {label}: {done}/{len(missing)} groups", flush=True)
    provisional = _provisional_groups()
    if provisional:
        print(f"[bathy] {len(provisional)} provisional groups to redraw from NOAA…", flush=True)
        done = 0
        for g in provisional:
            if not noaa_available():
                break                                # upgrades wait for NOAA; the next pass retries
            try:
                _submit(*g, upgrade=True).result()
                done += 1
            except Exception:
                pass
            time.sleep(PREWARM_PAUSE_S)
        print(f"[bathy] provisional groups redrawn from NOAA: {done}/{len(provisional)}", flush=True)
    return complete and not _provisional_groups()


def _prewarm_loop(delay):
    time.sleep(delay)
    while True:
        try:
            if prewarm():
                return
        except Exception as e:
            print(f"[bathy] pre-render error: {e}", flush=True)
        time.sleep(PREWARM_RETRY_S)


def prewarm_async(delay=PREWARM_DELAY_S):
    threading.Thread(target=_prewarm_loop, args=(delay,), daemon=True, name="bathy-prewarm").start()
