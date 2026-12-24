"""Synthetic last-mile instance generator (no real addresses or customers)."""
from __future__ import annotations

import math

import numpy as np

from .distance import haversine_km
from .models import CostModel, Depot, Fleet, Problem, Stop

# delivery slots in minutes after 08:00: 08-10, 10-12, 12-14, 14-16, 16-18
SLOTS = [(0, 120), (120, 240), (240, 360), (360, 480), (480, 600)]


def generate_instance(n_stops: int = 80, seed: int = 7, center=(45.0, 7.5),
                      radius_km: float = 12.0, n_clusters: int = 4,
                      fleet: Fleet | None = None, cost: CostModel | None = None,
                      name: str | None = None) -> Problem:
    """Create a reproducible CVRPTW instance.

    ~60% of stops sit in residential clusters, the rest are spread uniformly.
    ~45% have an "anytime" window, the rest a 2-hour slot. Every stop is
    individually reachable from the depot within its window and shift.
    """
    rng = np.random.default_rng(seed)
    fleet = fleet or Fleet()
    cost = cost or CostModel()
    depot = Depot("DEPOT", center[0], center[1], 0, 600)
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * math.cos(math.radians(center[0]))

    cluster_centres = []
    for _ in range(n_clusters):
        r = radius_km * math.sqrt(rng.uniform(0.15, 0.8))
        a = rng.uniform(0, 2 * math.pi)
        cluster_centres.append((r * math.cos(a), r * math.sin(a)))

    stops = []
    for k in range(n_stops):
        if rng.random() < 0.6:
            cx, cy = cluster_centres[rng.integers(n_clusters)]
            x, y = cx + rng.normal(0, 1.5), cy + rng.normal(0, 1.5)
        else:
            r = radius_km * math.sqrt(rng.random())
            a = rng.uniform(0, 2 * math.pi)
            x, y = r * math.cos(a), r * math.sin(a)
        lat = center[0] + y / km_per_deg_lat
        lon = center[1] + x / km_per_deg_lon
        demand = int(rng.integers(1, 7))
        service = int(rng.integers(3, 9))
        if rng.random() < 0.45:
            tw = (0, 600)
        else:
            tw = SLOTS[int(rng.integers(len(SLOTS)))]
        # guarantee single-stop feasibility (reach in time, return before close)
        travel = haversine_km(center[0], center[1], lat, lon) * fleet.road_factor / fleet.speed_kmh * 60
        tw_start, tw_end = tw
        tw_end = max(tw_end, math.ceil(travel) + 1)
        latest_end = depot.close_min - service - math.ceil(travel) - 1
        tw_end = min(tw_end, latest_end)
        tw_start = min(tw_start, tw_end)
        stops.append(Stop(f"S{k + 1:03d}", round(lat, 6), round(lon, 6), demand,
                          int(tw_start), int(tw_end), service))
    return Problem(depot, stops, fleet, cost, name or f"synthetic-{n_stops}-seed{seed}")
