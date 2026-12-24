"""Command-line interface.

  python -m routeopt generate --stops 80 --seed 7 -o data/sample_stops.json
  python -m routeopt solve data/sample_stops.json --method ils --out output/
  python -m routeopt compare data/sample_stops.json --out output/
"""
from __future__ import annotations

import argparse
import json
import sys

from .data import generate_instance
from .distance import Matrices
from .evaluate import solution_metrics, validate_solution
from .models import Problem
from .output import plot_comparison, plot_route_map, plot_schedule, write_manifests, write_metrics_csv
from .solver import METHODS, compare_methods, solve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="routeopt", description="Last-mile CVRPTW optimizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="create a synthetic instance JSON")
    g.add_argument("--stops", type=int, default=80)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("-o", "--output", required=True)

    s = sub.add_parser("solve", help="solve an instance and write manifests/charts")
    s.add_argument("instance")
    s.add_argument("--method", default="ils", choices=list(METHODS))
    s.add_argument("--time-limit", type=float, default=20.0)
    s.add_argument("--iterations", type=int, default=60, help="ILS iterations")
    s.add_argument("--out", default="output")
    s.add_argument("--no-plots", action="store_true")

    c = sub.add_parser("compare", help="run several methods and compare KPIs")
    c.add_argument("instance")
    c.add_argument("--methods", nargs="*", default=None)
    c.add_argument("--time-limit", type=float, default=20.0)
    c.add_argument("--iterations", type=int, default=60)
    c.add_argument("--out", default="output")

    a = ap.parse_args(argv)
    if a.cmd == "generate":
        p = generate_instance(a.stops, a.seed)
        p.save(a.output)
        print(f"wrote {a.output} ({p.n} stops)")
        return 0
    problem = Problem.load(a.instance)
    M = Matrices(problem)
    if a.cmd == "solve":
        sol = solve(problem, a.method, time_limit_s=a.time_limit, M=M, ils_iterations=a.iterations)
        m = solution_metrics(problem, sol, M)
        paths = write_manifests(problem, sol, a.out, M)
        if not a.no_plots:
            plot_route_map(problem, [(sol, m)], f"{a.out}/route_map.png", M)
            plot_schedule(problem, sol, f"{a.out}/schedule.png", M)
        print(json.dumps(m, indent=2))
        print(f"wrote {len(paths)} manifest files to {a.out}/")
        errs = validate_solution(problem, sol, M, check_time_windows=sol.enforce_time_windows)
        for e in errs[:10]:
            print("VIOLATION:", e, file=sys.stderr)
        return 0 if not errs else 2
    rows, _ = compare_methods(problem, a.methods, time_limit_s=a.time_limit, ils_iterations=a.iterations)
    write_metrics_csv(rows, f"{a.out}/comparison.csv")
    plot_comparison(rows, f"{a.out}/comparison.png")
    cols = ["method", "vehicles", "total_km", "driver_hours", "on_time_pct", "total_cost", "runtime_s", "feasible"]
    print(" | ".join(f"{c:>12}" for c in cols))
    for r in rows:
        print(" | ".join(f"{str(r[c]):>12}" for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
