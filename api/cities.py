"""
Cities and 1 km zones, as in the published paper (analysis/multi_city_spatial_autocorrelation.py): a box around the
centre, a grid of 1 km cells, zones = cells with at least 15 public transport stops, the city's main operator.
"""
import math

CITIES = {
    "oslo": {"name": "Oslo", "operator": "RUT", "airport": "OSL", "lat_c": 59.925, "lon_c": 10.725, "dlat": 0.075, "dlon": 0.125},
    "bergen": {"name": "Bergen", "operator": "SKY", "airport": "BGO", "lat_c": 60.39, "lon_c": 5.32, "dlat": 0.075, "dlon": 0.125},
    "trondheim": {"name": "Trondheim", "operator": "ATB", "airport": "TRD", "lat_c": 63.43, "lon_c": 10.39, "dlat": 0.075, "dlon": 0.125},
    "stavanger": {"name": "Stavanger", "operator": "KOL", "airport": "SVG", "lat_c": 58.97, "lon_c": 5.73, "dlat": 0.075, "dlon": 0.125},
    "kristiansand": {"name": "Kristiansand", "operator": "AKT", "airport": "KRS", "lat_c": 58.15, "lon_c": 7.99, "dlat": 0.06, "dlon": 0.10},
    "tromso": {"name": "Tromsø", "operator": "TRO", "airport": "TOS", "lat_c": 69.65, "lon_c": 18.96, "dlat": 0.06, "dlon": 0.10},
}
CELL_KM = 1.0
MIN_STOPS_PER_CELL = 15
PEAK_HOURS = (7, 8, 9, 15, 16, 17)  # local time, Monday to Friday (paper, section 3.4)


def bbox(city: str) -> tuple[float, float, float, float]:
    """(lat_lo, lat_hi, lon_lo, lon_hi), bounds exclusive as in the paper."""
    c = CITIES[city]
    return c["lat_c"] - c["dlat"], c["lat_c"] + c["dlat"], c["lon_c"] - c["dlon"], c["lon_c"] + c["dlon"]


def cell_size_deg(city: str) -> tuple[float, float]:
    c = CITIES[city]
    return CELL_KM / 111.0, CELL_KM / (111.0 * math.cos(math.radians(c["lat_c"])))


def in_box_sql(city: str, lat: str, lon: str) -> str:
    c = CITIES[city]
    return f"abs({lat} - {c['lat_c']}) < {c['dlat']} AND abs({lon} - {c['lon_c']}) < {c['dlon']}"


def cell_sql(city: str, lat: str, lon: str) -> tuple[str, str]:
    """SQL for the grid indices (cx along latitude, cy along longitude) of a point."""
    lat_lo, _, lon_lo, _ = bbox(city)
    dlat, dlon = cell_size_deg(city)
    return f"floor(({lat} - {lat_lo}) / {dlat})::INT", f"floor(({lon} - {lon_lo}) / {dlon})::INT"


def cell_polygon(city: str, cx: int, cy: int) -> list[list[list[float]]]:
    """GeoJSON polygon coordinates ([lon, lat], closed ring) of a cell."""
    lat_lo, _, lon_lo, _ = bbox(city)
    dlat, dlon = cell_size_deg(city)
    a, b = lat_lo + cx * dlat, lon_lo + cy * dlon
    ring = [[b, a], [b + dlon, a], [b + dlon, a + dlat], [b, a + dlat], [b, a]]
    return [[[round(x, 6), round(y, 6)] for x, y in ring]]


def zone_id(city: str, cx: int, cy: int) -> str:
    return f"{city}_{cx}_{cy}"
