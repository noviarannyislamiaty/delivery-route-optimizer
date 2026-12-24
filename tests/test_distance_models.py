import json
import math

import numpy as np
import pytest

from routeopt.distance import Matrices, haversine_km, haversine_matrix
from routeopt.models import Depot, Fleet, Problem, Stop


def test_haversine_zero():
    assert haversine_km(10, 20, 10, 20) == 0


def test_haversine_one_degree_latitude():
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.05)


def test_haversine_known_pair():
    # London (51.5074,-0.1278) to Paris (48.8566,2.3522) ~ 343.5 km great-circle
    assert haversine_km(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(343.5, abs=1.0)


def test_matrix_symmetric_zero_diag_and_matches_scalar():
    lats, lons = [0, 0.1, -0.2, 0.05], [0, 0.2, 0.1, -0.3]
    m = haversine_matrix(lats, lons)
    assert np.allclose(m, m.T)
    assert np.all(np.diag(m) == 0)
    assert m[1, 2] == pytest.approx(haversine_km(lats[1], lons[1], lats[2], lons[2]))


def test_triangle_inequality(problem, M):
    k = M.km
    n = len(k)
    for i in range(0, n, 7):
        for j in range(0, n, 5):
            for h in range(0, n, 3):
                assert k[i, j] <= k[i, h] + k[h, j] + 1e-9


def test_road_factor_and_speed(tiny):
    M = Matrices(tiny)
    expected_km = haversine_km(0, 0, 0, 0.01)
    assert M.km[0, 1] == pytest.approx(expected_km)
    assert M.minutes[0, 1] == pytest.approx(expected_km / 30 * 60)
    p2 = Problem(tiny.depot, tiny.stops, Fleet(capacity=10, road_factor=1.5, speed_kmh=30))
    assert Matrices(p2).km[0, 1] == pytest.approx(1.5 * expected_km)


def test_stop_validation():
    with pytest.raises(ValueError):
        Stop("x", 0, 0, -1, 0, 10)
    with pytest.raises(ValueError):
        Stop("x", 0, 0, 1, 20, 10)


def test_problem_rejects_duplicate_ids_and_oversized_demand():
    d = Depot("D", 0, 0)
    with pytest.raises(ValueError):
        Problem(d, [Stop("a", 0, 0, 1, 0, 10), Stop("a", 0, 0, 1, 0, 10)])
    with pytest.raises(ValueError):
        Problem(d, [Stop("a", 0, 0, 99, 0, 10)], Fleet(capacity=10))


def test_json_roundtrip(tmp_path, problem):
    path = tmp_path / "p.json"
    problem.save(path)
    again = Problem.load(path)
    assert again.to_dict() == problem.to_dict()
    assert json.loads(path.read_text())["stops"][0]["id"] == problem.stops[0].id


def test_generator_is_reproducible_and_valid():
    from routeopt.data import generate_instance
    a, b = generate_instance(30, seed=5), generate_instance(30, seed=5)
    c = generate_instance(30, seed=6)
    assert a.to_dict() == b.to_dict()
    assert a.to_dict() != c.to_dict()
    for s in a.stops:
        assert 0 <= s.tw_start <= s.tw_end <= a.depot.close_min
        assert 1 <= s.demand <= a.fleet.capacity
        # within ~radius of the depot
        assert haversine_km(a.depot.lat, a.depot.lon, s.lat, s.lon) < 25


def test_every_generated_stop_is_individually_feasible():
    from routeopt.data import generate_instance
    from routeopt.evaluate import route_is_feasible
    p = generate_instance(120, seed=9)
    M = Matrices(p)
    assert all(route_is_feasible(p, M, [i]) for i in range(p.n))
    assert math.isclose(M.km[0, 0], 0)
