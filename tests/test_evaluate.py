import pytest

from routeopt.distance import Matrices
from routeopt.evaluate import route_cost, simulate_route, solution_metrics, validate_solution
from routeopt.models import Problem, Solution, Stop, Fleet, Depot


def test_simulate_route_timeline(tiny):
    M = Matrices(tiny)
    sch = simulate_route(tiny, M, [0, 1, 2, 3])
    leg = M.minutes[0, 1]
    assert sch.departure == 0
    assert sch.arrivals[0] == pytest.approx(leg)
    assert sch.starts[1] == pytest.approx(leg + 5 + M.minutes[1, 2])
    assert sch.load == 8
    assert sch.loads_after == [2, 4, 6, 8]
    assert sch.km == pytest.approx(2 * M.km[0, 4])
    assert sch.return_time == pytest.approx(sch.starts[-1] + 5 + M.minutes[4, 0])
    assert all(w == 0 for w in sch.waits)


def test_route_cost_matches_simulation(problem, M, solutions):
    c = problem.cost
    for r in solutions["ils"].routes:
        sch = simulate_route(problem, M, r)
        expected = c.fixed_per_vehicle + c.per_km * sch.km + c.per_hour * sch.duration_min / 60
        assert route_cost(problem, M, r) == pytest.approx(expected)


def test_capacity_violation_detected(tiny):
    M = Matrices(tiny)
    p = Problem(tiny.depot, tiny.stops, Fleet(capacity=6, road_factor=1.0))
    assert route_cost(p, M, [0, 1, 2, 3]) is None
    errs = validate_solution(p, Solution("x", [[0, 1, 2, 3]]), M)
    assert any("capacity" in e for e in errs)


def test_time_window_violation_detected():
    d = Depot("D", 0, 0, 0, 600)
    # far stop first makes the near stop with an early window late
    stops = [Stop("far", 0, 0.3, 1, 0, 600, 5), Stop("early", 0, 0.01, 1, 0, 10, 5)]
    p = Problem(d, stops, Fleet(road_factor=1.0))
    M = Matrices(p)
    assert route_cost(p, M, [0, 1]) is None
    assert route_cost(p, M, [1, 0]) is not None
    errs = validate_solution(p, Solution("x", [[0, 1]]), M)
    assert any("late" in e for e in errs)


def test_waiting_when_early_then_departure_shift():
    d = Depot("D", 0, 0, 0, 600)
    stops = [Stop("a", 0, 0.01, 1, 0, 600, 5), Stop("b", 0, 0.02, 1, 300, 360, 5)]
    p = Problem(d, stops, Fleet(road_factor=1.0))
    M = Matrices(p)
    sch = simulate_route(p, M, [0, 1])
    assert sch.starts[1] == pytest.approx(300)
    # the van leaves late enough that it does not idle before stop b
    assert sum(sch.waits) == pytest.approx(0, abs=1e-6)
    assert sch.duration_min < 60


def test_shift_end_violation_detected():
    d = Depot("D", 0, 0, 0, 30)
    stops = [Stop("a", 0, 0.1, 1, 0, 30, 5)]  # ~22 min each way -> return after close
    p = Problem(d, stops, Fleet(road_factor=1.0))
    M = Matrices(p)
    assert route_cost(p, M, [0]) is None
    assert any("depot close" in e for e in validate_solution(p, Solution("x", [[0]]), M))


def test_validate_detects_duplicates_and_missing(tiny):
    M = Matrices(tiny)
    errs = validate_solution(tiny, Solution("x", [[0, 1], [1, 2]]), M)
    assert any("twice" in e for e in errs)
    assert any("missing" in e for e in errs)


def test_validate_detects_fleet_limit(tiny):
    M = Matrices(tiny)
    p = Problem(tiny.depot, tiny.stops, Fleet(capacity=10, max_vehicles=2, road_factor=1.0))
    errs = validate_solution(p, Solution("x", [[0], [1], [2], [3]]), M)
    assert any("fleet size" in e for e in errs)


def test_metrics_fields_and_cost_consistency(problem, M, solutions):
    m = solution_metrics(problem, solutions["ils"], M)
    c = problem.cost
    expected = c.fixed_per_vehicle * m["vehicles"] + c.per_km * m["total_km"] + c.per_hour * m["driver_hours"]
    assert m["total_cost"] == pytest.approx(expected, abs=0.5)
    assert m["served"] + m["unassigned"] == problem.n
    assert m["on_time_pct"] == 100.0 and m["late_stops"] == 0
