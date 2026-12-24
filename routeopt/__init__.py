"""routeopt - capacitated vehicle routing with time windows (CVRPTW) for last-mile delivery."""

from .models import Depot, Stop, Fleet, CostModel, Problem, Solution, Route
from .solver import solve, compare_methods, METHODS

__all__ = [
    "Depot", "Stop", "Fleet", "CostModel", "Problem", "Solution", "Route",
    "solve", "compare_methods", "METHODS",
]
__version__ = "1.0.0"
