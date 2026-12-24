import csv
import json

import pytest
from fastapi.testclient import TestClient

from routeopt.api import app
from routeopt.cli import main
from routeopt.output import (clock, plot_comparison, plot_route_map, plot_schedule,
                             write_manifests)
from routeopt.evaluate import solution_metrics


def test_clock_labels(problem):
    assert clock(problem, 0) == "08:00"
    assert clock(problem, 135) == "10:15"
    assert clock(problem, 600) == "18:00"


def test_manifests_one_file_per_driver(tmp_path, problem, M, solutions):
    sol = solutions["ils"]
    paths = write_manifests(problem, sol, tmp_path, M)
    assert len(paths) == len(sol.nonempty_routes()) + 1
    with open(tmp_path / "all_routes.csv") as f:
        rows = list(csv.DictReader(f))
    stop_rows = [r for r in rows if r["stop_id"] != problem.depot.id]
    assert sorted(r["stop_id"] for r in stop_rows) == sorted(s.id for s in problem.stops)
    assert all(float(r["late_min"]) == 0 for r in stop_rows)
    # load decreases along each route and reaches 0 after the last stop
    with open(tmp_path / "manifest_D01.csv") as f:
        d1 = list(csv.DictReader(f))
    loads = [int(r["load_after"]) for r in d1[:-1]]
    assert loads == sorted(loads, reverse=True) and loads[-1] == 0


def test_plots_written(tmp_path, problem, M, solutions):
    m = solution_metrics(problem, solutions["ils"], M)
    rows = [solution_metrics(problem, solutions[k], M) for k in ("baseline", "ils")]
    for p in (plot_route_map(problem, [(solutions["ils"], m)], tmp_path / "map.png", M),
              plot_schedule(problem, solutions["baseline"], tmp_path / "gantt.png", M),
              plot_comparison(rows, tmp_path / "cmp.png")):
        assert p.exists() and p.stat().st_size > 10_000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def _payload(problem, **kw):
    d = problem.to_dict()
    body = {"depot": d["depot"], "stops": d["stops"][:15], "fleet": d["fleet"], "method": "savings+ls",
            "time_limit_s": 3}
    body.update(kw)
    return body


def test_api_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and "ils" in r.json()["methods"]


def test_api_solve_returns_feasible_routes(client, problem):
    r = client.post("/solve", json=_payload(problem))
    assert r.status_code == 200
    body = r.json()
    assert body["metrics"]["feasible"] is True
    ids = [s["stop_id"] for route in body["routes"] for s in route["stops"]]
    assert sorted(ids) == sorted(s.id for s in problem.stops[:15])
    assert all(":" in route["departure"] for route in body["routes"])


def test_api_rejects_bad_input(client, problem):
    assert client.post("/solve", json=_payload(problem, method="nope")).status_code == 422
    bad = _payload(problem)
    bad["stops"][0] = dict(bad["stops"][0], demand=-3)
    assert client.post("/solve", json=bad).status_code == 422
    dup = _payload(problem)
    dup["stops"][1] = dict(dup["stops"][1], id=dup["stops"][0]["id"])
    assert client.post("/solve", json=dup).status_code == 422


def test_cli_generate_solve_compare(tmp_path, capsys):
    inst = tmp_path / "i.json"
    assert main(["generate", "--stops", "20", "--seed", "2", "-o", str(inst)]) == 0
    assert len(json.loads(inst.read_text())["stops"]) == 20
    out = tmp_path / "out"
    assert main(["solve", str(inst), "--method", "savings+ls", "--out", str(out)]) == 0
    assert (out / "route_map.png").exists() and (out / "manifest_D01.csv").exists()
    assert main(["compare", str(inst), "--methods", "baseline", "nearest+ls", "--out", str(out)]) == 0
    assert (out / "comparison.csv").exists()
    assert "nearest+ls" in capsys.readouterr().out
