"""Route simulation, feasibility checks, cost and KPI computation."""
from __future__ import annotations

from dataclasses import dataclass, field

from .distance import Matrices
from .models import Problem, Solution

EPS = 1e-6


@dataclass
class RouteSchedule:
    route: list[int]
    departure: float
    arrivals: list[float]
    starts: list[float]      # service start per stop
    waits: list[float]
    lateness: list[float]    # minutes past tw_end at service start (0 if on time)
    load: int
    km: float
    return_time: float
    loads_after: list[int] = field(default_factory=list)

    @property
    def duration_min(self) -> float:
        return self.return_time - self.departure if self.route else 0.0


def _drive(problem: Problem, M: Matrices, route: list[int], departure: float):
    stops = problem.stops
    t = departure
    prev = 0
    km = 0.0
    load = 0
    arrivals, starts, waits, late, loads = [], [], [], [], []
    for i in route:
        node = i + 1
        s = stops[i]
        t += M.min_l[prev][node]
        km += M.km_l[prev][node]
        arrivals.append(t)
        start = max(t, float(s.tw_start))
        waits.append(start - t)
        starts.append(start)
        late.append(max(0.0, start - s.tw_end))
        load += s.demand
        loads.append(load)
        t = start + s.service_min
        prev = node
    t += M.min_l[prev][0]
    km += M.km_l[prev][0]
    return RouteSchedule(route, departure, arrivals, starts, waits, late, load, km, t, loads)


def simulate_route(problem: Problem, M: Matrices, route: list[int]) -> RouteSchedule:
    """Drive a route: depot -> stops -> depot, waiting if early, recording lateness if late.

    Departure is first set so the van reaches its first stop exactly at the window
    opening, then pushed later by the largest shift that removes idle waiting
    without making any stop late (Savelsbergh forward time slack).
    """
    depot = problem.depot
    if not route:
        return RouteSchedule(route, depot.open_min, [], [], [], [], 0, 0.0, depot.open_min)
    first = route[0]
    departure = max(float(depot.open_min), problem.stops[first].tw_start - M.min_l[0][first + 1])
    sch = _drive(problem, M, route, departure)
    if any(lt > EPS for lt in sch.lateness):
        return sch  # infeasible schedules (baseline) are reported as-is
    W = 0.0
    F = float("inf")
    for i, start, w in zip(route, sch.starts, sch.waits):
        W += w
        F = min(F, W + problem.stops[i].tw_end - start)
    F = min(F, W + depot.close_min - sch.return_time)
    shift = max(0.0, min(F, W))
    if shift > EPS:
        sch = _drive(problem, M, route, departure + shift)
    return sch


def route_is_feasible(problem: Problem, M: Matrices, route: list[int]) -> bool:
    return route_cost(problem, M, route) is not None


def route_cost(problem: Problem, M: Matrices, route: list[int], enforce_tw: bool = True):
    """Variable + fixed cost of one route, or None if infeasible.

    Hot path of the local search, so it is written as a tight loop rather than
    calling simulate_route.
    """
    if not route:
        return 0.0
    stops = problem.stops
    cap = problem.fleet.capacity
    load = 0
    for i in route:
        load += stops[i].demand
    if load > cap:
        return None
    mins = M.min_l
    kms = M.km_l
    first = route[0]
    departure = problem.depot.open_min
    t0 = stops[first].tw_start - mins[0][first + 1]
    if t0 > departure:
        departure = t0
    t = departure
    prev = 0
    km = 0.0
    W = 0.0                 # cumulative waiting
    F = float("inf")        # forward time slack (how much later we could leave)
    for i in route:
        node = i + 1
        t += mins[prev][node]
        km += kms[prev][node]
        s = stops[i]
        if t < s.tw_start:
            W += s.tw_start - t
            t = s.tw_start
        elif enforce_tw and t > s.tw_end + EPS:
            return None
        slack = W + s.tw_end - t
        if slack < F:
            F = slack
        t += s.service_min
        prev = node
    t += mins[prev][0]
    km += kms[prev][0]
    if enforce_tw and t > problem.depot.close_min + EPS:
        return None
    F = min(F, W + problem.depot.close_min - t)
    shift = max(0.0, min(F, W))
    c = problem.cost
    return c.fixed_per_vehicle + c.per_km * km + c.per_hour * (t - departure - shift) / 60.0


def validate_solution(problem: Problem, sol: Solution, M: Matrices | None = None,
                      check_time_windows: bool = True) -> list[str]:
    """Return a list of human-readable violations (empty list == fully feasible)."""
    M = M or Matrices(problem)
    errors: list[str] = []
    seen: dict[int, int] = {}
    for r_idx, r in enumerate(sol.routes):
        for i in r:
            if not 0 <= i < problem.n:
                errors.append(f"route {r_idx}: invalid stop index {i}")
                continue
            if i in seen:
                errors.append(f"stop {problem.stops[i].id} visited twice (routes {seen[i]} and {r_idx})")
            seen[i] = r_idx
    for i in sol.unassigned:
        if i in seen:
            errors.append(f"stop {problem.stops[i].id} both routed and unassigned")
    covered = set(seen) | set(sol.unassigned)
    missing = [problem.stops[i].id for i in range(problem.n) if i not in covered]
    if missing:
        errors.append(f"stops missing from solution: {missing}")
    used = len(sol.nonempty_routes())
    if used > problem.fleet.max_vehicles:
        errors.append(f"{used} vehicles used > fleet size {problem.fleet.max_vehicles}")
    for r_idx, r in enumerate(sol.routes):
        if not r:
            continue
        sch = simulate_route(problem, M, r)
        if sch.load > problem.fleet.capacity:
            errors.append(f"route {r_idx}: load {sch.load} > capacity {problem.fleet.capacity}")
        if check_time_windows:
            for i, lt in zip(r, sch.lateness):
                if lt > EPS:
                    errors.append(f"route {r_idx}: stop {problem.stops[i].id} late by {lt:.1f} min")
            if sch.return_time > problem.depot.close_min + EPS:
                errors.append(f"route {r_idx}: returns at {sch.return_time:.1f} > depot close {problem.depot.close_min}")
    return errors


def solution_metrics(problem: Problem, sol: Solution, M: Matrices | None = None) -> dict:
    """KPIs used for reporting and method comparison."""
    M = M or Matrices(problem)
    c = problem.cost
    routes = sol.nonempty_routes()
    total_km = 0.0
    total_min = 0.0
    on_time = 0
    late_stops = 0
    max_late = 0.0
    overtime_routes = 0
    max_load_pct = 0.0
    for r in routes:
        sch = simulate_route(problem, M, r)
        total_km += sch.km
        total_min += sch.duration_min
        for lt in sch.lateness:
            if lt > EPS:
                late_stops += 1
                max_late = max(max_late, lt)
            else:
                on_time += 1
        if sch.return_time > problem.depot.close_min + EPS:
            overtime_routes += 1
        max_load_pct = max(max_load_pct, 100.0 * sch.load / problem.fleet.capacity)
    vehicles = len(routes)
    cost = c.fixed_per_vehicle * vehicles + c.per_km * total_km + c.per_hour * total_min / 60.0
    return {
        "method": sol.method,
        "stops": problem.n,
        "served": sum(len(r) for r in routes),
        "unassigned": len(sol.unassigned),
        "vehicles": vehicles,
        "total_km": round(total_km, 2),
        "driver_hours": round(total_min / 60.0, 2),
        "on_time_pct": round(100.0 * on_time / problem.n, 2) if problem.n else 100.0,
        "late_stops": late_stops,
        "max_late_min": round(max_late, 1),
        "overtime_routes": overtime_routes,
        "max_load_pct": round(max_load_pct, 1),
        "total_cost": round(cost, 2),
        "runtime_s": round(sol.runtime_s, 3),
        "feasible": not validate_solution(problem, sol, M),
    }
