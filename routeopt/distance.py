"""Haversine distances and travel-time matrices.

Node 0 is the depot; node i+1 is Problem.stops[i].
Distances are great-circle km multiplied by a road-circuity factor; this is an
approximation, not a road-network distance.
"""
from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def haversine_matrix(lats, lons) -> np.ndarray:
    lat = np.radians(np.asarray(lats, dtype=float))
    lon = np.radians(np.asarray(lons, dtype=float))
    dphi = lat[:, None] - lat[None, :]
    dlmb = lon[:, None] - lon[None, :]
    a = np.sin(dphi / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlmb / 2) ** 2
    d = 2 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    np.fill_diagonal(d, 0.0)
    return d


class Matrices:
    """Pre-computed road-km and travel-minute matrices for a Problem."""

    def __init__(self, problem) -> None:
        lats = [problem.depot.lat] + [s.lat for s in problem.stops]
        lons = [problem.depot.lon] + [s.lon for s in problem.stops]
        self.km = haversine_matrix(lats, lons) * problem.fleet.road_factor
        self.minutes = self.km / problem.fleet.speed_kmh * 60.0
        # plain python lists are much faster than numpy for scalar lookups in loops
        self.km_l = self.km.tolist()
        self.min_l = self.minutes.tolist()
