"""Optional Google OR-Tools backend (used only if `ortools` is installed).

Travel times are rounded *up* to whole seconds, so any route OR-Tools accepts is
also feasible under the float evaluator in evaluate.py.
"""
from __future__ import annotations

import math

from .distance import Matrices
from .models import Problem

try:  # pragma: no cover - import guard
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    HAVE_ORTOOLS = True
except Exception:  # pragma: no cover
    HAVE_ORTOOLS = False


def solve_ortools(problem: Problem, M: Matrices, time_limit_s: int = 10) -> tuple[list[list[int]], list[int]]:
    if not HAVE_ORTOOLS:
        raise RuntimeError("ortools is not installed: pip install ortools")
    n_nodes = problem.n + 1
    V = problem.fleet.max_vehicles
    stops = problem.stops
    sec = [[math.ceil(M.min_l[i][j] * 60) for j in range(n_nodes)] for i in range(n_nodes)]
    service = [0] + [s.service_min * 60 for s in stops]
    SCALE = 1000  # cost units: 1/1000 of a currency unit
    cents = [[int(round(problem.cost.per_km * M.km_l[i][j] * SCALE)) for j in range(n_nodes)] for i in range(n_nodes)]

    manager = pywrapcp.RoutingIndexManager(n_nodes, V, 0)
    routing = pywrapcp.RoutingModel(manager)

    def cost_cb(fi, ti):
        return cents[manager.IndexToNode(fi)][manager.IndexToNode(ti)]

    def time_cb(fi, ti):
        f, t = manager.IndexToNode(fi), manager.IndexToNode(ti)
        return sec[f][t] + service[f]

    def demand_cb(fi):
        node = manager.IndexToNode(fi)
        return 0 if node == 0 else stops[node - 1].demand

    routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitCallback(cost_cb))
    routing.SetFixedCostOfAllVehicles(int(round(problem.cost.fixed_per_vehicle * SCALE)))

    dem_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(dem_idx, 0, [problem.fleet.capacity] * V, True, "Load")

    t_idx = routing.RegisterTransitCallback(time_cb)
    horizon = problem.depot.close_min * 60
    routing.AddDimension(t_idx, horizon, horizon, False, "Time")
    tdim = routing.GetDimensionOrDie("Time")
    # driver wage on elapsed route time (cost units per second)
    tdim.SetSpanCostCoefficientForAllVehicles(max(1, int(round(problem.cost.per_hour * SCALE / 3600))))
    for node in range(1, n_nodes):
        s = stops[node - 1]
        idx = manager.NodeToIndex(node)
        tdim.CumulVar(idx).SetRange(s.tw_start * 60, s.tw_end * 60)
        routing.AddDisjunction([idx], 1_000_000_000)  # allow dropping only if truly infeasible
    for v in range(V):
        tdim.CumulVar(routing.Start(v)).SetRange(problem.depot.open_min * 60, horizon)
        tdim.CumulVar(routing.End(v)).SetRange(problem.depot.open_min * 60, horizon)
        routing.AddVariableMinimizedByFinalizer(tdim.CumulVar(routing.Start(v)))

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = int(time_limit_s)
    sol = routing.SolveWithParameters(params)
    if sol is None:
        return [], list(range(problem.n))
    routes = []
    served = set()
    for v in range(V):
        idx = routing.Start(v)
        r = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node:
                r.append(node - 1)
                served.add(node - 1)
            idx = sol.Value(routing.NextVar(idx))
        if r:
            routes.append(r)
    unassigned = [i for i in range(problem.n) if i not in served]
    return routes, unassigned
