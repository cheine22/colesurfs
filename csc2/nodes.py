"""CSC2 — where the model looks.

The two target buoys, the chain of context buoys the model reads each run at
and scores each run against, and the wind sample points. Static on purpose:
features are named after these ids, so a change here is a new model version.

Coordinates are NDBC's station table (2027-01-02) for the buoys and
`regions.yaml` for the labelled spots; the added wind points (NJ south of
Manasquan, the Mid-Atlantic, the Carolinas, Florida) are model inputs only and
appear nowhere on the site.
"""

from __future__ import annotations

import math

TARGETS = ("44065", "44097")

# (id, label, lat, lon, group). Every buoy that could serve as a context node;
# csc2.features.NODES is the subset whose record is complete enough to use.
BUOY_NODES = [
    ("44065", "NY Harbor Entrance",   40.369, -73.703, "target"),
    ("44097", "Block Island Sound",   40.969, -71.127, "target"),
    # Gulf of Maine and the northeast shelf
    ("44013", "Boston",               42.346, -70.651, "ne"),
    ("44098", "Jeffrey's Ledge",      42.798, -70.168, "ne"),
    ("44018", "Cape Cod",             42.203, -70.154, "ne"),
    ("44005", "Gulf of Maine",        43.201, -69.127, "ne"),
    ("44007", "Portland",             43.525, -70.140, "ne"),
    ("44027", "Jonesport",            44.284, -67.301, "ne"),
    ("44011", "Georges Bank",         41.088, -66.546, "ne"),
    ("44008", "Nantucket",            40.500, -69.254, "ne"),
    ("44017", "Montauk Point",        40.693, -72.049, "ne"),
    ("44025", "Long Island",          40.258, -73.175, "ne"),
    # New Jersey to Cape Hatteras
    ("44091", "Barnegat",             39.778, -73.770, "mid"),
    ("44066", "Texas Tower",          39.618, -72.644, "mid"),
    ("44009", "Delaware Bay",         38.460, -74.692, "mid"),
    ("44089", "Wallops Island",       37.756, -75.325, "mid"),
    ("44099", "Cape Henry",           36.915, -75.722, "mid"),
    ("44014", "Virginia Beach",       36.603, -74.837, "mid"),
    ("44100", "Duck",                 36.257, -75.593, "mid"),
    ("44095", "Oregon Inlet",         35.750, -75.330, "mid"),
    ("41025", "Diamond Shoals",       35.026, -75.380, "mid"),
    ("41001", "East Hatteras",        34.738, -72.503, "mid"),
    # The Carolinas to Florida
    ("41159", "Onslow Bay",           34.211, -76.944, "se"),
    ("41110", "Masonboro Inlet",      34.144, -77.715, "se"),
    ("41013", "Frying Pan Shoals",    33.436, -77.764, "se"),
    ("41004", "Edisto",               32.502, -79.099, "se"),
    ("41002", "South Hatteras",       31.743, -74.955, "se"),
    ("41008", "Grays Reef",           31.400, -80.866, "se"),
    ("41112", "Fernandina Beach",     30.709, -81.292, "se"),
    ("41117", "St. Augustine",        29.999, -81.079, "se"),
    ("41009", "Canaveral",            28.508, -80.185, "se"),
    ("41010", "Canaveral East",       28.860, -78.478, "se"),
    ("41114", "Fort Pierce",          27.564, -80.215, "se"),
    # Offshore and the tropics
    ("41048", "West Bermuda",         31.878, -69.722, "off"),
    ("41047", "NE Bahamas",           27.557, -71.480, "off"),
    ("41046", "East Bahamas",         23.840, -68.340, "off"),
    ("41049", "South Bermuda",        27.505, -62.271, "off"),
    ("41043", "NE Puerto Rico",       21.083, -64.853, "off"),
    ("41044", "NE St. Martin",        21.582, -58.630, "off"),
    ("41040", "North Equatorial",     14.568, -53.037, "off"),
    ("42060", "Caribbean Valley",     16.428, -63.210, "off"),
    ("42059", "Eastern Caribbean",    15.255, -67.621, "off"),
    ("41115", "Rincon",               18.376, -67.280, "off"),
    ("41053", "San Juan",             18.474, -66.099, "off"),
]

# (id, label, lat, lon, seaward bearing °, area). The wind is read at the
# spot and again OFFSHORE_KM out along the bearing: a 0.16–0.25° cell on a
# beach is part land, and the two models draw that line differently.
OFFSHORE_KM = 12.0
WIND_POINTS = [
    # Long Island (NY Harbor Entrance's spots, then the east end)
    ("lido",       "Lido Beach",           40.5845, -73.6306, 174, "li"),
    ("pacific",    "Pacific Blvd.",        40.5827, -73.6411, 183, "li"),
    ("rockaway",   "90th St. Rockaway",    40.5828, -73.8109, 154, "li"),
    ("roadg",      "Road G",               40.8431, -72.4617, 152, "li"),
    ("flying",     "Flying Point",         40.8868, -72.3380, 153, "li"),
    ("radars",     "Radars",               41.0628, -71.8632, 140, "li"),
    # Rhode Island and Block Island
    ("matunuck",   "Matunuck",             41.3727, -71.5387, 177, "ri"),
    ("monahans",   "Monahans",             41.4223, -71.4539,  88, "ri"),
    ("landing",    "The Landing",          41.4758, -71.1480, 158, "ri"),
    ("mansion",    "Mansion Beach (BI)",   41.2036, -71.5571, 115, "ri"),
    # New Jersey
    ("sandyhook",  "Sandy Hook",           40.4300, -73.9800,  90, "nj"),
    ("oceangrove", "Ocean Grove",          40.2129, -74.0000, 105, "nj"),
    ("manasquan",  "Manasquan Inlet",      40.1126, -74.0306,  98, "nj"),
    ("seaside",    "Seaside Heights",      39.9400, -74.0700, 100, "nj"),
    ("lbi",        "Ship Bottom (LBI)",    39.6400, -74.1800, 125, "nj"),
    ("atlantic",   "Atlantic City",        39.3500, -74.4200, 140, "nj"),
    ("oceancity",  "Ocean City, NJ",       39.2700, -74.5700, 140, "nj"),
    ("capemay",    "Cape May",             38.9300, -74.9100, 170, "nj"),
    # Massachusetts and New Hampshire
    ("marconi",    "Marconi",              41.9140, -69.9694,  75, "ma"),
    ("peggotty",   "Peggotty Beach",       42.1902, -70.7137,  89, "ma"),
    ("allerton",   "Point Allerton",       42.3091, -70.8817,  90, "ma"),
    ("goodharbor", "Good Harbor Beach",    42.6157, -70.6294, 141, "ma"),
    ("ryerocks",   "Rye Rocks",            42.9688, -70.7684, 113, "ma"),
    ("nantucket",  "Nantucket south shore", 41.2400, -70.1000, 180, "ma"),
    # Delaware to Virginia
    ("indianriver", "Indian River Inlet",  38.6100, -75.0600,  90, "mid"),
    ("ocmd",       "Ocean City, MD",       38.3300, -75.0800, 100, "mid"),
    ("vabeach",    "Virginia Beach",       36.8500, -75.9700,  80, "mid"),
    # North Carolina
    ("kittyhawk",  "Kitty Hawk",           36.0700, -75.6900,  70, "nc"),
    ("rodanthe",   "Rodanthe",             35.5900, -75.4600,  80, "nc"),
    ("buxton",     "Buxton",               35.2600, -75.5200, 110, "nc"),
    ("frisco",     "Frisco",               35.2300, -75.6300, 170, "nc"),
    ("wrightsville", "Wrightsville Beach", 34.2100, -77.7900, 130, "nc"),
    # South Carolina to Florida
    ("folly",      "Folly Beach",          32.6500, -79.9400, 150, "se"),
    ("jaxbeach",   "Jacksonville Beach",   30.2800, -81.3900,  90, "se"),
    ("newsmyrna",  "New Smyrna",           29.0300, -80.8900,  70, "se"),
    ("cocoa",      "Cocoa Beach",          28.3200, -80.6100,  90, "se"),
    ("sebastian",  "Sebastian Inlet",      27.8600, -80.4500,  80, "se"),
    ("palmbeach",  "Palm Beach",           26.7000, -80.0300,  90, "se"),
]


def offshore(lat: float, lon: float, bearing: float, km: float = OFFSHORE_KM) -> tuple[float, float]:
    th = math.radians(bearing)
    return (lat + km * math.cos(th) / 111.2,
            lon + km * math.sin(th) / (111.2 * math.cos(math.radians(lat))))


def sample_points() -> list[tuple[str, float, float]]:
    """(id, lat, lon) of every point a field is read at, in the order the
    stores keep them: the buoys, then each wind point at the spot (`w:<id>`)
    and offshore (`o:<id>`)."""
    pts = [(b[0], b[2], b[3]) for b in BUOY_NODES]
    for wid, _label, lat, lon, brg, _area in WIND_POINTS:
        pts.append((f"w:{wid}", lat, lon))
        pts.append((f"o:{wid}", *offshore(lat, lon, brg)))
    return pts


def buoy_node(buoy_id: str) -> dict:
    for b in BUOY_NODES:
        if b[0] == buoy_id:
            return {"id": b[0], "label": b[1], "lat": b[2], "lon": b[3], "group": b[4]}
    raise KeyError(buoy_id)


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2, degrees true."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360.0
