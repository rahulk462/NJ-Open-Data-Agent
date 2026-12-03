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
