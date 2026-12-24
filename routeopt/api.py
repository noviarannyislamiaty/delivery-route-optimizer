"""FastAPI service: POST /solve with a stops JSON, get routes + KPIs back.

Run:  uvicorn routeopt.api:app --reload
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .distance import Matrices
from .evaluate import simulate_route, solution_metrics
from .models import CostModel, Depot, Fleet, Problem, Stop
from .output import clock
from .solver import METHODS, solve


class StopIn(BaseModel):
    id: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    demand: int = Field(ge=0)
    tw_start: int = Field(ge=0)
    tw_end: int = Field(ge=0)
    service_min: int = Field(default=5, ge=0)


class DepotIn(BaseModel):
    id: str = "DEPOT"
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    open_min: int = 0
    close_min: int = 600
    start_clock: str = "08:00"


class FleetIn(BaseModel):
    capacity: int = Field(default=40, gt=0)
    max_vehicles: int = Field(default=20, gt=0)
    speed_kmh: float = Field(default=30.0, gt=0)
    road_factor: float = Field(default=1.3, ge=1.0)


class CostIn(BaseModel):
    fixed_per_vehicle: float = 60.0
    per_km: float = 0.45
    per_hour: float = 18.0


class SolveRequest(BaseModel):
    depot: DepotIn
    stops: list[StopIn] = Field(min_length=1, max_length=2000)
    fleet: FleetIn = FleetIn()
    cost: CostIn = CostIn()
    method: str = "ils"
    time_limit_s: float = Field(default=5.0, gt=0, le=120)
    ils_iterations: int = Field(default=30, ge=0, le=1000)


class StopVisit(BaseModel):
    stop_id: str
    arrival: str
    service_start: str
    late_min: float


class RouteOut(BaseModel):
    driver: str
    departure: str
    return_time: str
    load: int
    km: float
    stops: list[StopVisit]


class SolveResponse(BaseModel):
    method: str
    metrics: dict
    routes: list[RouteOut]
    unassigned: list[str]
    note: Optional[str] = None


app = FastAPI(title="Delivery Route Optimizer", version="1.0.0",
              description="Capacitated VRP with time windows for last-mile delivery.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "methods": list(METHODS)}


@app.post("/solve", response_model=SolveResponse)
def solve_endpoint(req: SolveRequest) -> SolveResponse:
    if req.method not in METHODS:
        raise HTTPException(422, f"unknown method; choose from {list(METHODS)}")
    try:
        problem = Problem(Depot(**req.depot.model_dump()), [Stop(**s.model_dump()) for s in req.stops],
                          Fleet(**req.fleet.model_dump()), CostModel(**req.cost.model_dump()), name="api")
        M = Matrices(problem)
        sol = solve(problem, req.method, time_limit_s=req.time_limit_s, M=M, ils_iterations=req.ils_iterations)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(422, str(e)) from e
    routes = []
    for k, r in enumerate(sol.nonempty_routes(), start=1):
        sch = simulate_route(problem, M, r)
        routes.append(RouteOut(
            driver=f"D{k:02d}", departure=clock(problem, sch.departure),
            return_time=clock(problem, sch.return_time), load=sch.load, km=round(sch.km, 2),
            stops=[StopVisit(stop_id=problem.stops[i].id, arrival=clock(problem, a),
                             service_start=clock(problem, st), late_min=round(lt, 1))
                   for i, a, st, lt in zip(r, sch.arrivals, sch.starts, sch.lateness)]))
    note = "baseline ignores time windows" if req.method == "baseline" else None
    return SolveResponse(method=sol.method, metrics=solution_metrics(problem, sol, M), routes=routes,
                         unassigned=[problem.stops[i].id for i in sol.unassigned], note=note)
