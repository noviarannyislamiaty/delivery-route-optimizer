"""Reproduce every number and figure quoted in the README.

  python scripts/run_demo.py            # full demo (~1-2 min with OR-Tools installed)
  python scripts/run_demo.py --quick    # skip the multi-seed study
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from routeopt.data import generate_instance  # noqa: E402
from routeopt.distance import Matrices  # noqa: E402
from routeopt.evaluate import solution_metrics  # noqa: E402
from routeopt.models import Problem  # noqa: E402
from routeopt.ortools_backend import HAVE_ORTOOLS  # noqa: E402
from routeopt.output import (plot_comparison, plot_route_map, plot_schedule,  # noqa: E402
                             write_manifests, write_metrics_csv)
from routeopt.solver import compare_methods, solve  # noqa: E402

TIME_LIMIT = 10.0
ILS_ITERS = 60


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    docs, out = ROOT / "docs", ROOT / "output"
    sample = ROOT / "data" / "sample_stops.json"
    if not sample.exists():
        generate_instance(80, 7).save(sample)
    problem = Problem.load(sample)
    M = Matrices(problem)

    rows, sols = compare_methods(problem, time_limit_s=TIME_LIMIT, ils_iterations=ILS_ITERS)
    write_metrics_csv(rows, docs / "comparison.csv")
    plot_comparison(rows, docs / "comparison.png")
    by = {r["method"]: r for r in rows}
    plot_route_map(problem, [(sols["baseline"], by["baseline"]), (sols["ils"], by["ils"])],
                   docs / "route_map.png", M)
    plot_schedule(problem, sols["ils"], docs / "schedule.png", M)
    plot_schedule(problem, sols["baseline"], docs / "schedule_baseline.png", M)
    write_manifests(problem, sols["ils"], out, M)
    for r in rows:
        print(r)

    results = {"instance": problem.name, "stops": problem.n, "time_limit_s": TIME_LIMIT,
               "ils_iterations": ILS_ITERS, "ortools_available": HAVE_ORTOOLS,
               "python": platform.python_version(), "comparison": rows}

    if not a.quick:
        study = []
        for seed in range(1, 6):
            p = generate_instance(80, seed)
            Mp = Matrices(p)
            row = {"seed": seed}
            for m in ["baseline", "ils"] + (["ortools"] if HAVE_ORTOOLS else []):
                s = solve(p, m, time_limit_s=TIME_LIMIT, M=Mp, ils_iterations=ILS_ITERS)
                k = solution_metrics(p, s, Mp)
                row.update({f"{m}_cost": k["total_cost"], f"{m}_km": k["total_km"],
                            f"{m}_vans": k["vehicles"], f"{m}_on_time": k["on_time_pct"],
                            f"{m}_feasible": k["feasible"], f"{m}_runtime": k["runtime_s"]})
            study.append(row)
            print(row)
        write_metrics_csv(study, docs / "multi_seed.csv")
        results["multi_seed"] = study
        results["multi_seed_summary"] = {
            "mean_cost_reduction_vs_baseline_pct": round(statistics.mean(
                100 * (r["baseline_cost"] - r["ils_cost"]) / r["baseline_cost"] for r in study), 1),
            "mean_baseline_on_time_pct": round(statistics.mean(r["baseline_on_time"] for r in study), 1),
            "ils_all_feasible": all(r["ils_feasible"] for r in study),
        }
        if HAVE_ORTOOLS:
            results["multi_seed_summary"]["mean_ils_gap_vs_ortools_pct"] = round(statistics.mean(
                100 * (r["ils_cost"] - r["ortools_cost"]) / r["ortools_cost"] for r in study), 2)
        big = generate_instance(200, 11)
        Mb = Matrices(big)
        s = solve(big, "ils", time_limit_s=30, M=Mb, ils_iterations=ILS_ITERS)
        results["large_200"] = solution_metrics(big, s, Mb)
        sb = solve(big, "baseline", M=Mb)
        results["large_200_baseline"] = solution_metrics(big, sb, Mb)
        print(results["large_200"])
    (docs / "demo_results.json").write_text(json.dumps(results, indent=2))
    print("figures + results written to docs/, manifests to output/")


if __name__ == "__main__":
    main()
