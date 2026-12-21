"""Small dependency-free geometry helpers (WGS84 lon/lat)."""
from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_MI = 3958.7613
METERS_PER_MILE = 1609.344


def haversine_miles(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles. Accepts scalars or numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def _point_in_ring(x: float, y: float, ring) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / ((yj - yi) or 1e-15) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def point_in_polygon_rings(x: float, y: float, rings) -> bool:
    """GeoJSON Polygon coordinates: first ring is the shell, the rest are holes."""
    if not rings or not _point_in_ring(x, y, rings[0]):
        return False
    return not any(_point_in_ring(x, y, hole) for hole in rings[1:])


def point_in_geojson_geometry(x: float, y: float, geometry: dict) -> bool:
    t = geometry.get("type")
    if t == "Polygon":
        return point_in_polygon_rings(x, y, geometry["coordinates"])
    if t == "MultiPolygon":
        return any(point_in_polygon_rings(x, y, p) for p in geometry["coordinates"])
    return False


def miles_to_degrees_lat(miles: float) -> float:
    return miles / 69.0


def miles_to_degrees_lon(miles: float, lat: float) -> float:
    return miles / (69.172 * max(math.cos(math.radians(lat)), 1e-6))


def distance_to_lines_miles(lats, lons, lines, chunk: int = 400) -> np.ndarray:
    """Shortest distance in miles from each point to any of the polylines ([[lon, lat], ...] each).

    Uses a local equirectangular projection centred on the lines, accurate to well under 1% over a county.
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    segs = [(a, b) for line in lines for a, b in zip(line[:-1], line[1:])]
    if not segs or not len(lats):
        return np.full(len(lats), np.inf)
    s = np.array([[a[0], a[1], b[0], b[1]] for a, b in segs], dtype=float)
    lat0 = float(np.mean(s[:, [1, 3]]))
    ky = 2 * math.pi * EARTH_RADIUS_MI / 360.0
    kx = ky * math.cos(math.radians(lat0))
    ax, ay, bx, by = s[:, 0] * kx, s[:, 1] * ky, s[:, 2] * kx, s[:, 3] * ky
    dx, dy = bx - ax, by - ay
    len2 = np.where(dx * dx + dy * dy > 0, dx * dx + dy * dy, 1e-12)
    px, py = lons * kx, lats * ky
    out = np.empty(len(lats))
    for i in range(0, len(lats), chunk):
        x, y = px[i:i + chunk, None], py[i:i + chunk, None]
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / len2, 0.0, 1.0)
        out[i:i + chunk] = np.sqrt((x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2).min(axis=1)
    return out
