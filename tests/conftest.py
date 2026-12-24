import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from routeopt.data import generate_instance  # noqa: E402
from routeopt.distance import Matrices  # noqa: E402
from routeopt.models import Depot, Fleet, Problem, Stop  # noqa: E402


@pytest.fixture(scope="session")
def problem():
    return generate_instance(40, seed=3)


@pytest.fixture(scope="session")
def M(problem):
    return Matrices(problem)


@pytest.fixture(scope="session")
def solutions(problem, M):
    from routeopt.solver import solve
    out = {}
    for m in ["baseline", "nearest", "nearest+ls", "savings", "savings+ls"]:
        out[m] = solve(problem, m, M=M, time_limit_s=10)
    out["ils"] = solve(problem, "ils", M=M, time_limit_s=10, ils_iterations=10)
    return out


@pytest.fixture
def tiny():
    """Hand-made 4-stop instance on a line east of the depot (~1.1 km apart)."""
    depot = Depot("D", 0.0, 0.0, 0, 600)
    stops = [Stop(f"S{k}", 0.0, 0.01 * k, 2, 0, 600, 5) for k in range(1, 5)]
    return Problem(depot, stops, Fleet(capacity=10, max_vehicles=4, speed_kmh=30, road_factor=1.0))
