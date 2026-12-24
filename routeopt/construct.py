"""Construction heuristics: naive sweep baseline, time-oriented nearest neighbour,
and Clarke-Wright savings with time-window-aware merges."""
from __future__ import annotations

import math

from .distance import Matrices
from .evaluate import route_cost
from .models import Problem


def _angle(problem: Problem, i: int) -> float:
    s = problem.stops[i]
    return math.atan2(s.lat - problem.depot.lat, s.lon - problem.depot.lon)


def sweep_baseline(problem: Problem, M: Matrices) -> tuple[list[list[int]], list[int]]:
    """Naive 'manual dispatch' baseline.

    Stops are sorted by polar angle around the depot (like assigning postcode
    sectors to drivers) and packed into vans by capacity only. Visits follow the
    sweep order; time windows are ignored, so stops can be served late.
    """
    order = sorted(range(problem.n), key=lambda i: (_angle(problem, i), M.km_l[0][i + 1]))
    routes: list[list[int]] = []
    cur: list[int] = []
    load = 0
    for i in order:
        d = problem.stops[i].demand
        if load + d > problem.fleet.capacity and cur:
            routes.append(cur)
            cur, load = [], 0
        cur.append(i)
        load += d
    if cur:
        routes.append(cur)
    return routes, []


def nearest_neighbor(problem: Problem, M: Matrices) -> tuple[list[list[int]], list[int]]:
    """Time-oriented nearest neighbour: repeatedly extend the current van with the
    feasible stop that can be started soonest (with a small urgency bonus)."""
    stops = problem.stops
    unvisited = set(range(problem.n))
    unassigned = [i for i in range(problem.n) if route_cost(problem, M, [i]) is None]
    unvisited -= set(unassigned)
    routes: list[list[int]] = []
    while unvisited:
        route: list[int] = []
        t = None
        prev = 0
        while True:
            best, best_score = None, math.inf
            for c in unvisited:
                cand = route + [c]
                if route_cost(problem, M, cand) is None:
                    continue
                if t is None:
                    arrive = max(problem.depot.open_min, stops[c].tw_start - M.min_l[0][c + 1]) + M.min_l[0][c + 1]
                    base = arrive - M.min_l[0][c + 1]
                else:
                    arrive = t + M.min_l[prev][c + 1]
                    base = t
                start = max(arrive, stops[c].tw_start)
                score = (start - base) + 0.15 * (stops[c].tw_end - start)
                if score < best_score:
                    best, best_score = c, score
            if best is None:
                break
            if t is None:
                t = max(problem.depot.open_min, stops[best].tw_start - M.min_l[0][best + 1])
            arrive = t + M.min_l[prev][best + 1]
            t = max(arrive, stops[best].tw_start) + stops[best].service_min
            prev = best + 1
            route.append(best)
            unvisited.discard(best)
        if not route:  # should not happen: singletons were checked
            unassigned.extend(sorted(unvisited))
            break
        routes.append(route)
    return routes, sorted(unassigned)


def clarke_wright(problem: Problem, M: Matrices) -> tuple[list[list[int]], list[int]]:
    """Parallel Clarke-Wright savings. A merge is accepted only when the merged
    route still respects capacity, every time window and the depot closing time."""
    n = problem.n
    unassigned = [i for i in range(n) if route_cost(problem, M, [i]) is None]
    bad = set(unassigned)
    route_of: dict[int, int] = {}
    routes: dict[int, list[int]] = {}
    for i in range(n):
        if i not in bad:
            routes[i] = [i]
            route_of[i] = i
    km = M.km_l
    savings = []
    for i in range(n):
        if i in bad:
            continue
        for j in range(i + 1, n):
            if j in bad:
                continue
            s = km[0][i + 1] + km[0][j + 1] - km[i + 1][j + 1]
            if s > 0:
                savings.append((s, i, j))
    savings.sort(reverse=True)
    for _, i, j in savings:
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        candidates = []
        if a[-1] == i and b[0] == j:
            candidates.append(a + b)
        if b[-1] == j and a[0] == i:
            candidates.append(b + a)
        best, best_c = None, math.inf
        for m in candidates:
            c = route_cost(problem, M, m)
            if c is not None and c < best_c:
                best, best_c = m, c
        if best is None:
            continue
        routes[ri] = best
        del routes[rj]
        for k in b:
            route_of[k] = ri
    return list(routes.values()), sorted(unassigned)
