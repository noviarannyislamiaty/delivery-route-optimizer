"""High-level entry points: solve(problem, method) and compare_methods(problem)."""
from __future__ import annotations

import time

from .construct import clarke_wright, nearest_neighbor, sweep_baseline
from .distance import Matrices
from .evaluate import route_cost, solution_metrics
from .local_search import improve, ruin_and_recreate
from .models import Problem, Solution
from .ortools_backend import HAVE_ORTOOLS, solve_ortools

METHODS = {
    "baseline": "Sweep by sector, capacity-only (ignores time windows)",
    "nearest": "Time-oriented nearest neighbour",
    "nearest+ls": "Nearest neighbour + local search",
    "savings": "Clarke-Wright savings (time-window aware)",
    "savings+ls": "Clarke-Wright savings + local search",
    "ils": "Best of NN+LS / savings+LS, then ruin-and-recreate ILS",
    "ortools": "Google OR-Tools (guided local search), optional",
}


def solve(problem: Problem, method: str = "ils", time_limit_s: float = 20.0,
          M: Matrices | None = None, ils_iterations: int = 60, seed: int = 0) -> Solution:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
    M = M or Matrices(problem)
    t0 = time.perf_counter()
    stats: dict = {}
    if method == "baseline":
        routes, un = sweep_baseline(problem, M)
        sol = Solution(method, routes, un, enforce_time_windows=False)
        sol.runtime_s = time.perf_counter() - t0
        return sol
    if method == "ortools":
        if not HAVE_ORTOOLS:
            raise RuntimeError("ortools is not installed (pip install ortools)")
        routes, un = solve_ortools(problem, M, time_limit_s=max(1, int(time_limit_s)))
    elif method == "ils":
        starts = []
        for build in (nearest_neighbor, clarke_wright):
            r0, un = build(problem, M)
            r1, _ = improve(problem, M, r0, time_limit_s=time_limit_s / 4)
            starts.append((sum(route_cost(problem, M, r) for r in r1), r1, un))
        _, r1, un = min(starts, key=lambda x: x[0])
        routes, stats = ruin_and_recreate(problem, M, r1, iterations=ils_iterations,
                                          seed=seed, time_limit_s=time_limit_s)
    else:
        base = method.split("+")[0]
        routes, un = (nearest_neighbor if base == "nearest" else clarke_wright)(problem, M)
        if method.endswith("+ls"):
            routes, stats = improve(problem, M, routes, time_limit_s=time_limit_s)
    sol = Solution(method, routes, un)
    sol.runtime_s = time.perf_counter() - t0
    sol.ls_stats = stats  # type: ignore[attr-defined]
    return sol


def compare_methods(problem: Problem, methods: list[str] | None = None,
                    time_limit_s: float = 20.0, ils_iterations: int = 60) -> tuple[list[dict], dict[str, Solution]]:
    if methods is None:
        methods = [m for m in METHODS if m != "ortools" or HAVE_ORTOOLS]
    M = Matrices(problem)
    rows, sols = [], {}
    for m in methods:
        s = solve(problem, m, time_limit_s=time_limit_s, M=M, ils_iterations=ils_iterations)
        sols[m] = s
        rows.append(solution_metrics(problem, s, M))
    return rows, sols
