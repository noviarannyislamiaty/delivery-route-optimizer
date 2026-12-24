"""Local search improvement for CVRPTW.

Operators (all keep every route feasible, only strictly improving moves are applied):
  * 2-opt        - reverse a segment inside one route
  * relocate     - move one stop to another position / route
  * swap         - exchange two stops between routes
  * 2-opt*       - exchange the tails of two routes
  * route-elim   - try to empty the cheapest-to-remove route (saves a vehicle)
The objective is the CostModel total: fixed cost per used van + km + driver hours.
"""
from __future__ import annotations

import time

from .distance import Matrices
from .evaluate import route_cost
from .models import Problem

IMPROVE_EPS = 1e-7


class LocalSearch:
    def __init__(self, problem: Problem, M: Matrices, routes: list[list[int]],
                 time_limit_s: float = 20.0) -> None:
        self.p = problem
        self.M = M
        self.routes = [list(r) for r in routes if r]
        self.costs = [self._cost(r) for r in self.routes]
        if any(c is None for c in self.costs):
            raise ValueError("local search needs a feasible starting solution")
        self.deadline = time.perf_counter() + time_limit_s
        self.stats = {"2opt": 0, "relocate": 0, "swap": 0, "2opt*": 0, "route_elim": 0, "passes": 0}

    def _cost(self, r):
        return route_cost(self.p, self.M, r)

    def total(self) -> float:
        return sum(self.costs)

    def _timeout(self) -> bool:
        return time.perf_counter() > self.deadline

    # ------------------------------------------------------------------
    def two_opt(self) -> bool:
        improved = False
        for k, r in enumerate(self.routes):
            n = len(r)
            if n < 3:
                continue
            changed = True
            while changed and not self._timeout():
                changed = False
                for i in range(n - 1):
                    for j in range(i + 1, n):
                        cand = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                        c = self._cost(cand)
                        if c is not None and c < self.costs[k] - IMPROVE_EPS:
                            self.routes[k] = r = cand
                            self.costs[k] = c
                            self.stats["2opt"] += 1
                            changed = improved = True
        return improved

    def relocate(self) -> bool:
        improved = False
        a = 0
        while a < len(self.routes):
            pos = 0
            while pos < len(self.routes[a]):
                if self._timeout():
                    return improved
                ra = self.routes[a]
                stop = ra[pos]
                rem = ra[:pos] + ra[pos + 1:]
                c_rem = self._cost(rem)
                if c_rem is None:  # removing can break a TW only through waiting; skip
                    pos += 1
                    continue
                best = None
                best_delta = -IMPROVE_EPS
                for b in range(len(self.routes)):
                    base = rem if b == a else self.routes[b]
                    old_b = 0.0 if b == a else self.costs[b]
                    for q in range(len(base) + 1):
                        if b == a and q == pos:
                            continue
                        cand = base[:q] + [stop] + base[q:]
                        c = self._cost(cand)
                        if c is None:
                            continue
                        if b == a:
                            delta = c - self.costs[a]
                        else:
                            delta = (c_rem + c) - (self.costs[a] + old_b)
                        if delta < best_delta:
                            best_delta, best = delta, (b, cand, c)
                if best is None:
                    pos += 1
                    continue
                b, cand, c = best
                if b == a:
                    self.routes[a], self.costs[a] = cand, c
                else:
                    self.routes[a], self.costs[a] = rem, c_rem
                    self.routes[b], self.costs[b] = cand, c
                self.stats["relocate"] += 1
                improved = True
                if not self.routes[a]:
                    del self.routes[a], self.costs[a]
                    pos = 0
                    if a >= len(self.routes):
                        break
            a += 1
        return improved

    def swap(self) -> bool:
        improved = False
        R = len(self.routes)
        for a in range(R):
            for b in range(a + 1, R):
                for i in range(len(self.routes[a])):
                    for j in range(len(self.routes[b])):
                        if self._timeout():
                            return improved
                        ra, rb = self.routes[a], self.routes[b]
                        if i >= len(ra) or j >= len(rb):
                            continue
                        na = ra[:i] + [rb[j]] + ra[i + 1:]
                        ca = self._cost(na)
                        if ca is None:
                            continue
                        nb = rb[:j] + [ra[i]] + rb[j + 1:]
                        cb = self._cost(nb)
                        if cb is None:
                            continue
                        if ca + cb < self.costs[a] + self.costs[b] - IMPROVE_EPS:
                            self.routes[a], self.costs[a] = na, ca
                            self.routes[b], self.costs[b] = nb, cb
                            self.stats["swap"] += 1
                            improved = True
        return improved

    def two_opt_star(self) -> bool:
        improved = False
        R = len(self.routes)
        for a in range(R):
            for b in range(a + 1, R):
                ra, rb = self.routes[a], self.routes[b]
                best = None
                best_val = self.costs[a] + self.costs[b] - IMPROVE_EPS
                for i in range(len(ra) + 1):
                    for j in range(len(rb) + 1):
                        if self._timeout():
                            return improved
                        na = ra[:i] + rb[j:]
                        nb = rb[:j] + ra[i:]
                        ca = self._cost(na)
                        if ca is None:
                            continue
                        cb = self._cost(nb)
                        if cb is None:
                            continue
                        if ca + cb < best_val:
                            best_val, best = ca + cb, (na, ca, nb, cb)
                if best:
                    self.routes[a], self.costs[a], self.routes[b], self.costs[b] = best
                    self.stats["2opt*"] += 1
                    improved = True
        self._drop_empty()
        return improved

    def route_elimination(self) -> bool:
        """Try to dissolve each route (smallest first) by cheapest feasible insertion."""
        improved = False
        order = sorted(range(len(self.routes)), key=lambda k: len(self.routes[k]))
        for k in order:
            if self._timeout() or k >= len(self.routes) or not self.routes[k]:
                continue
            trial = [list(r) for r in self.routes]
            trial_costs = list(self.costs)
            moving = trial[k]
            trial[k] = []
            trial_costs[k] = 0.0
            ok = True
            for s in sorted(moving, key=lambda i: self.p.stops[i].tw_end - self.p.stops[i].tw_start):
                best = None
                for b, rb in enumerate(trial):
                    if b == k:
                        continue
                    for q in range(len(rb) + 1):
                        cand = rb[:q] + [s] + rb[q:]
                        c = self._cost(cand)
                        if c is not None and (best is None or c - trial_costs[b] < best[0]):
                            best = (c - trial_costs[b], b, cand, c)
                if best is None:
                    ok = False
                    break
                _, b, cand, c = best
                trial[b], trial_costs[b] = cand, c
            if ok and sum(trial_costs) < self.total() - IMPROVE_EPS:
                self.routes, self.costs = trial, trial_costs
                self.stats["route_elim"] += 1
                improved = True
        self._drop_empty()
        return improved

    def _drop_empty(self) -> None:
        keep = [k for k, r in enumerate(self.routes) if r]
        self.routes = [self.routes[k] for k in keep]
        self.costs = [self.costs[k] for k in keep]

    # ------------------------------------------------------------------
    def run(self, max_passes: int = 50) -> list[list[int]]:
        for _ in range(max_passes):
            if self._timeout():
                break
            self.stats["passes"] += 1
            changed = False
            changed |= self.route_elimination()
            changed |= self.relocate()
            changed |= self.swap()
            changed |= self.two_opt_star()
            changed |= self.two_opt()
            if not changed:
                break
        self._drop_empty()
        return self.routes


def improve(problem: Problem, M: Matrices, routes: list[list[int]],
            time_limit_s: float = 20.0, max_passes: int = 50) -> tuple[list[list[int]], dict]:
    ls = LocalSearch(problem, M, routes, time_limit_s=time_limit_s)
    out = ls.run(max_passes=max_passes)
    return out, ls.stats


def _cheapest_insert(problem: Problem, M: Matrices, routes, costs, stop: int) -> None:
    best = None
    for b, rb in enumerate(routes):
        for q in range(len(rb) + 1):
            cand = rb[:q] + [stop] + rb[q:]
            c = route_cost(problem, M, cand)
            if c is not None and (best is None or c - costs[b] < best[0]):
                best = (c - costs[b], b, cand, c)
    if best is None:  # open a new van (singletons are feasible by construction)
        routes.append([stop])
        costs.append(route_cost(problem, M, [stop]))
        return
    _, b, cand, c = best
    routes[b], costs[b] = cand, c


def ruin_and_recreate(problem: Problem, M: Matrices, routes: list[list[int]],
                      iterations: int = 60, ruin_frac: float = 0.15, seed: int = 0,
                      time_limit_s: float = 20.0) -> tuple[list[list[int]], dict]:
    """Iterated local search: remove a random neighbourhood of stops (ruin),
    reinsert them greedily (recreate), polish with local search, keep if cheaper."""
    import random

    rng = random.Random(seed)
    deadline = time.perf_counter() + time_limit_s
    best_routes, _ = improve(problem, M, routes, time_limit_s=max(1.0, time_limit_s / 4))
    best_cost = sum(route_cost(problem, M, r) for r in best_routes)
    stats = {"iterations": 0, "accepted": 0, "start_cost": round(best_cost, 2)}
    all_stops = [i for r in best_routes for i in r]
    k = max(2, int(len(all_stops) * ruin_frac))
    for _ in range(iterations):
        if time.perf_counter() > deadline:
            break
        stats["iterations"] += 1
        seed_stop = rng.choice(all_stops)
        # remove the k stops nearest to a random seed stop (spatially related ruin)
        removed = sorted(all_stops, key=lambda i: M.km_l[seed_stop + 1][i + 1])[:k]
        rset = set(removed)
        cur = [[i for i in r if i not in rset] for r in best_routes]
        cur = [r for r in cur if r]
        costs = [route_cost(problem, M, r) for r in cur]
        if any(c is None for c in costs):  # removal can't break TWs, but stay safe
            continue
        rng.shuffle(removed)
        removed.sort(key=lambda i: problem.stops[i].tw_end - problem.stops[i].tw_start)
        for s in removed:
            _cheapest_insert(problem, M, cur, costs, s)
        remaining = max(0.5, deadline - time.perf_counter())
        cur, _ = improve(problem, M, cur, time_limit_s=min(5.0, remaining))
        c = sum(route_cost(problem, M, r) for r in cur)
        if c < best_cost - IMPROVE_EPS:
            best_routes, best_cost = cur, c
            stats["accepted"] += 1
    stats["final_cost"] = round(best_cost, 2)
    return best_routes, stats
