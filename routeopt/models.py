"""Core data structures and JSON (de)serialisation.

Time is expressed in minutes after the depot opens (0 = shift start, e.g. 08:00).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Depot:
    id: str
    lat: float
    lon: float
    open_min: int = 0          # earliest departure
    close_min: int = 600       # latest return (end of driver shift)
    start_clock: str = "08:00"  # wall-clock label for minute 0


@dataclass(frozen=True)
class Stop:
    id: str
    lat: float
    lon: float
    demand: int
    tw_start: int
    tw_end: int
    service_min: int = 5

    def __post_init__(self) -> None:
        if self.demand < 0:
            raise ValueError(f"stop {self.id}: demand must be >= 0")
        if self.tw_end < self.tw_start:
            raise ValueError(f"stop {self.id}: tw_end < tw_start")
        if self.service_min < 0:
            raise ValueError(f"stop {self.id}: service_min must be >= 0")


@dataclass(frozen=True)
class Fleet:
    capacity: int = 40          # parcels per van
    max_vehicles: int = 20
    speed_kmh: float = 30.0      # average urban speed
    road_factor: float = 1.3     # straight-line -> road distance multiplier


@dataclass(frozen=True)
class CostModel:
    fixed_per_vehicle: float = 60.0   # daily van + dispatch overhead
    per_km: float = 0.45              # fuel + wear
    per_hour: float = 18.0            # driver wage per hour on route


@dataclass
class Problem:
    depot: Depot
    stops: list[Stop]
    fleet: Fleet = field(default_factory=Fleet)
    cost: CostModel = field(default_factory=CostModel)
    name: str = "unnamed"

    def __post_init__(self) -> None:
        ids = [s.id for s in self.stops]
        if len(ids) != len(set(ids)):
            raise ValueError("stop ids must be unique")
        too_big = [s.id for s in self.stops if s.demand > self.fleet.capacity]
        if too_big:
            raise ValueError(f"stops exceed vehicle capacity: {too_big}")

    @property
    def n(self) -> int:
        return len(self.stops)

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "depot": asdict(self.depot),
            "fleet": asdict(self.fleet),
            "cost": asdict(self.cost),
            "stops": [asdict(s) for s in self.stops],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Problem":
        return cls(
            depot=Depot(**d["depot"]),
            stops=[Stop(**s) for s in d["stops"]],
            fleet=Fleet(**d.get("fleet", {})),
            cost=CostModel(**d.get("cost", {})),
            name=d.get("name", "unnamed"),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Problem":
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass
class Route:
    vehicle: int
    stops: list[int]  # indices into Problem.stops


@dataclass
class Solution:
    method: str
    routes: list[list[int]]          # each route: list of stop indices (depot implicit)
    unassigned: list[int] = field(default_factory=list)
    runtime_s: float = 0.0
    enforce_time_windows: bool = True

    def nonempty_routes(self) -> list[list[int]]:
        return [r for r in self.routes if r]
