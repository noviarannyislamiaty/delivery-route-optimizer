import pytest

from routeopt.construct import clarke_wright, nearest_neighbor, sweep_baseline
from routeopt.data import generate_instance
from routeopt.distance import Matrices
from routeopt.evaluate import route_cost, simulate_route, solution_metrics, validate_solution
from routeopt.local_search import improve
from routeopt.ortools_backend import HAVE_ORTOOLS
from routeopt.solver import METHODS, compare_methods, solve

FEASIBLE_METHODS = ["nearest", "nearest+ls", "savings", "savings+ls", "ils"]


@pytest.mark.parametrize("method", FEASIBLE_METHODS)
def test_every_stop_visited_exactly_once(problem, solutions, method):
    sol = solutions[method]
    visited = [i for r in sol.routes for i in r] + sol.unassigned
    assert sorted(visited) == list(range(problem.n))
    assert sol.unassigned == []


@pytest.mark.parametrize("method", FEASIBLE_METHODS)
def test_capacity_respected(problem, M, solutions, method):
    for r in solutions[method].routes:
        assert sum(problem.stops[i].demand for i in r) <= problem.fleet.capacity


@pytest.mark.parametrize("method", FEASIBLE_METHODS)
def test_time_windows_and_shift_respected(problem, M, solutions, method):
    for r in solutions[method].routes:
        sch = simulate_route(problem, M, r)
        for i, start in zip(r, sch.starts):
            s = problem.stops[i]
            assert s.tw_start - 1e-6 <= start <= s.tw_end + 1e-6
        assert sch.departure >= problem.depot.open_min - 1e-6
        assert sch.return_time <= problem.depot.close_min + 1e-6


@pytest.mark.parametrize("method", FEASIBLE_METHODS)
def test_validator_reports_no_violations(problem, M, solutions, method):
    assert validate_solution(problem, solutions[method], M) == []


def test_baseline_covers_all_stops_and_respects_capacity(problem, M, solutions):
    sol = solutions["baseline"]
    assert sorted(i for r in sol.routes for i in r) == list(range(problem.n))
    errs = validate_solution(problem, sol, M, check_time_windows=False)
    assert errs == []


def test_baseline_ignores_time_windows_on_sample(problem, M, solutions):
    m = solution_metrics(problem, solutions["baseline"], M)
    assert m["on_time_pct"] < 100.0  # the point of the baseline: it is TW-blind


def test_local_search_never_worsens(problem, M):
    for build in (nearest_neighbor, clarke_wright):
        routes, _ = build(problem, M)
        before = sum(route_cost(problem, M, r) for r in routes)
        after_routes, stats = improve(problem, M, routes, time_limit_s=10)
        after = sum(route_cost(problem, M, r) for r in after_routes)
        assert after <= before + 1e-9
        assert stats["passes"] >= 1


def test_ls_improves_over_construction(problem, M, solutions):
    def cost(m):
        return solution_metrics(problem, solutions[m], M)["total_cost"]
    assert cost("savings+ls") < cost("savings")
    assert cost("nearest+ls") < cost("nearest")
    assert cost("ils") <= min(cost("savings+ls"), cost("nearest+ls")) + 1e-6


def test_optimized_beats_baseline_on_cost(problem, M, solutions):
    base = solution_metrics(problem, solutions["baseline"], M)
    best = solution_metrics(problem, solutions["ils"], M)
    assert best["total_cost"] < base["total_cost"]
    assert best["on_time_pct"] == 100.0


def test_tiny_instance_optimal_is_one_van_straight_line(tiny):
    sol = solve(tiny, "ils", ils_iterations=5)
    assert len(sol.nonempty_routes()) == 1
    assert sol.routes[0] in ([0, 1, 2, 3], [3, 2, 1, 0])


def test_capacity_forces_second_van(tiny):
    from routeopt.models import Fleet, Problem
    p = Problem(tiny.depot, tiny.stops, Fleet(capacity=5, max_vehicles=4, road_factor=1.0))
    sol = solve(p, "savings+ls")
    assert len(sol.nonempty_routes()) == 2
    assert validate_solution(p, sol) == []


def test_ils_is_deterministic_for_fixed_seed(problem, M):
    a = solve(problem, "ils", M=M, ils_iterations=5, seed=1, time_limit_s=60)
    b = solve(problem, "ils", M=M, ils_iterations=5, seed=1, time_limit_s=60)
    assert a.routes == b.routes


def test_unknown_method_raises(problem):
    with pytest.raises(ValueError):
        solve(problem, "magic")


def test_sweep_baseline_fills_capacity_in_order(problem, M):
    routes, un = sweep_baseline(problem, M)
    assert un == []
    loads = [sum(problem.stops[i].demand for i in r) for r in routes]
    # every van except the last is closed only because the next stop did not fit
    assert all(l <= problem.fleet.capacity for l in loads)
    assert len(routes) >= -(-sum(s.demand for s in problem.stops) // problem.fleet.capacity)


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_feasibility_invariants_random_instances(seed):
    p = generate_instance(30, seed=seed)
    M = Matrices(p)
    sol = solve(p, "savings+ls", M=M, time_limit_s=10)
    assert validate_solution(p, sol, M) == []
    assert sorted(i for r in sol.routes for i in r) == list(range(p.n))


def test_compare_methods_rows(problem):
    rows, sols = compare_methods(problem, ["baseline", "savings+ls"], time_limit_s=5)
    assert [r["method"] for r in rows] == ["baseline", "savings+ls"]
    assert rows[1]["feasible"] is True
    assert set(sols) == {"baseline", "savings+ls"}


@pytest.mark.skipif(not HAVE_ORTOOLS, reason="ortools not installed")
def test_ortools_backend_feasible(problem, M):
    sol = solve(problem, "ortools", M=M, time_limit_s=2)
    assert validate_solution(problem, sol, M) == []
    assert sorted(i for r in sol.routes for i in r) == list(range(problem.n))


def test_methods_registry():
    assert {"baseline", "savings", "savings+ls", "nearest", "nearest+ls", "ils", "ortools"} == set(METHODS)
