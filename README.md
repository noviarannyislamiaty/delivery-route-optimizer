# Delivery Route Optimizer (VRP + Time Windows)

Route planning for a last-mile courier. The problem is a **capacitated vehicle routing problem
with time windows (CVRPTW)**. The solver is pure Python, with an optional Google OR-Tools backend.
It includes a CLI, a FastAPI endpoint, per-driver CSV manifests, a route map, a driver
schedule chart and 63 automated tests.

> **Client (fictional):** *Larkspur Parcel Co.*, a small same-day courier with one depot,
> about 80 drops a day, 40-parcel vans and customer-booked 2-hour delivery slots.
> All data in this repo is **synthetic**. There are no real addresses or customers.

---

## 1. The client problem

The dispatcher was splitting the day's drops into postcode sectors and giving each van a sector
until it was full. Vans were loaded correctly, but delivery slots were ignored. As a result:

* about **one in three stops were delivered outside their booked slot** (see the baseline below);
* drivers drove to a sector early and then sat idle waiting for afternoon slots;
* some vans came back after the depot closed.

The brief: *"Give us routes that hit every booked slot, use as few vans and driver hours as
possible, and hand each driver a printable manifest."*

## 2. Solution

| Layer | What it does |
|---|---|
| **Data model** (`models.py`) | Depot (open/close), stops (lat/lon, demand, time window, service time), fleet (capacity, max vans, speed, road factor), cost model (generic cost units: fixed per van, per km, per driver-hour). JSON in/out. |
| **Distances** (`distance.py`) | Vectorised haversine matrix × road-circuity factor (default 1.3) → km and minutes at an average speed (default 30 km/h). |
| **Feasibility & KPIs** (`evaluate.py`) | Simulates each route (waits if early, flags lateness), checks capacity, windows and depot closing time, and moves each van's departure later by the *forward time slack* so drivers do not sit idle. `validate_solution` lists every violation. |
| **Construction** (`construct.py`) | Naive sector-sweep **baseline** (capacity only, ignores windows), **time-oriented nearest neighbour**, **Clarke-Wright savings**. Savings only merges routes when the merged route still fits every window. |
| **Improvement** (`local_search.py`) | Local search with **2-opt, relocate, swap, 2-opt\*, route elimination**, only feasible and strictly improving moves. On top of it, an **iterated ruin-and-recreate** step (removes the 15% of stops nearest a random stop, reinserts them cheaply, polishes again). |
| **OR-Tools backend** (`ortools_backend.py`, optional) | Same model in OR-Tools Routing (capacity + time dimension, fixed van cost, driver-hour span cost, guided local search). Travel times are rounded **up**, so its routes also pass our validator. |
| **Outputs** (`output.py`) | `manifest_DXX.csv` per driver + `all_routes.csv`, route map PNG, Gantt-style schedule PNG, KPI comparison PNG. |
| **Interfaces** | `python -m routeopt …` CLI and a FastAPI app (`POST /solve`, `GET /health`). |

Objective (what "better" means): `fixed_per_vehicle × vans + per_km × km + per_hour × driver hours`,
with defaults 60 / 0.45 / 18 cost units. Time windows, capacity and the depot closing time are **hard**
constraints for every method except the baseline.

### Architecture

```
stops.json ──► Problem ──► Matrices (haversine × road factor)
                    │
                    ├─► construct: baseline | nearest | savings
                    │                    │
                    │                    ▼
                    │        local_search: 2-opt / relocate / swap / 2-opt* / route-elim
                    │                    │
                    │                    ▼
                    │        ruin & recreate ILS  (method "ils", default)
                    │
                    ├─► ortools_backend (optional)
                    ▼
            evaluate: simulate → validate → KPIs
                    ▼
     CSV manifests · route_map.png · schedule.png · comparison.png · JSON (API)
```

## 3. How to run

```bash
python3 -m pip install -r requirements.txt      # optional: pip install ortools

# tests (63 tests, ~5 s)
python3 -m pytest -q

# make an instance, solve it, compare methods
python3 -m routeopt generate --stops 80 --seed 7 -o data/sample_stops.json
python3 -m routeopt solve data/sample_stops.json --method ils --out output/
python3 -m routeopt compare data/sample_stops.json --out output/

# regenerate every figure and number in this README (~2 min with OR-Tools)
python3 scripts/run_demo.py

# API
uvicorn routeopt.api:app --reload
curl -X POST localhost:8000/solve -H 'content-type: application/json' -d @request.json
```

`POST /solve` body: `{"depot": {...}, "stops": [{"id","lat","lon","demand","tw_start","tw_end","service_min"}], "fleet": {...}, "method": "ils", "time_limit_s": 5}`.
Times are minutes after the depot opens (0 = 08:00). The response has KPIs and, for each driver,
the stops with arrival and service-start clock times.

Methods: `baseline`, `nearest`, `nearest+ls`, `savings`, `savings+ls`, `ils` (default), `ortools`.

## 4. Measured demo results

All numbers come from `scripts/run_demo.py` on this repo's synthetic data. The machine was a
4-vCPU Intel Xeon @ 2.30 GHz with Python 3.13 and OR-Tools 9.15. The raw output is in
`docs/demo_results.json`, `docs/comparison.csv` and `docs/multi_seed.csv`.

### Sample day: 80 stops, `data/sample_stops.json` (seed 7)

| Method | Vans | km | Driver h | On-time | Cost | Runtime | Feasible |
|---|---:|---:|---:|---:|---:|---:|:-:|
| baseline (sector sweep, ignores windows) | 7 | 417.39 | 54.98 | **67.5 %** (26 late, worst 422 min) | 1597.52 | <0.01 s | no |
| nearest neighbour | 9 | 553.81 | 25.68 | 100 % | 1251.40 | 0.01 s | yes |
| nearest + local search | 7 | 375.34 | 20.14 | 100 % | 951.46 | 0.27 s | yes |
| Clarke-Wright savings | 10 | 348.74 | 59.37 | 100 % | 1825.54 | <0.01 s | yes |
| savings + local search | 7 | 380.12 | 20.53 | 100 % | 960.66 | 0.29 s | yes |
| **ILS (default)** | **7** | **367.12** | **19.89** | **100 %** | **943.25** | 4.3 s | yes |
| OR-Tools (10 s, GLS) | 7 | 373.62 | 19.86 | 100 % | 945.65 | 10.0 s | yes |

Compared with the baseline, the default ILS hits **every** slot (67.5 % → 100 % on time) with the
same 7 vans, **12.0 % fewer km** and **63.8 % fewer driver hours**, so modelled daily cost falls **41.0 %**.
On this instance the pure-Python ILS ends within 0.3 % of OR-Tools' 10-second result (slightly cheaper here).

![Route map: baseline vs optimized](docs/route_map.png)
![Driver schedule](docs/schedule.png)
![KPI comparison](docs/comparison.png)

(`docs/schedule_baseline.png` shows the baseline's idle time and late stops.)

### Robustness: 5 more random 80-stop days (seeds 1-5)

| Seed | Baseline cost / on-time | ILS cost / vans | OR-Tools 10 s cost / vans |
|---|---|---|---|
| 1 | 1581.85 / 58.8 % | 979.81 / 8 | 975.27 / 8 |
| 2 | 1719.06 / 70.0 % | 979.38 / 8 | 973.89 / 8 |
| 3 | 1620.08 / 73.8 % | 941.16 / 8 | 941.02 / 8 |
| 4 | 1650.89 / 67.5 % | 1050.94 / 8 | 1049.20 / 8 |
| 5 | 1501.07 / 51.3 % | 898.81 / 7 | 931.97 / 7 |

* The ILS was 100 % on time and passed the validator on all 5 days. The baseline averaged **64.2 %** on time.
* Mean cost reduction vs baseline: **39.9 %**.
* Mean ILS cost vs OR-Tools (10 s): **−0.47 %**. The ILS is within 0.6 % on seeds 1-4 and 3.6 % cheaper on seed 5.
  OR-Tools stops on a time limit, so its numbers can differ slightly from run to run.

### Larger day: 200 stops (seed 11)

ILS: **18 vans, 627.37 km, 100 % on time, cost 2072.04, 34.2 s**. Baseline: 19 vans,
960.14 km, 76.5 % on time, 3 vans back after closing, cost 3685.48.

## 5. Tests

`python3 -m pytest -q` → **63 passed in about 5 s** (the OR-Tools test is skipped if `ortools` is not installed). The tests cover:

* **feasibility invariants** for every heuristic (and on extra random instances): every stop visited exactly once,
  van capacity, every service start inside its window, departure after opening and return before closing,
  and a validator that reports zero violations;
* the validator itself: it catches duplicates, missing stops, capacity, lateness, shift end and fleet-size breaches;
* distances (known city pair, symmetry, triangle inequality, road factor and speed);
* the route simulation timeline, the departure shift that removes idle waiting, and cost consistency;
* that local search never makes a solution worse, that the ILS is reproducible with a fixed seed, and that optimized beats baseline;
* the tiny hand-checkable instance (the optimum is one van in a straight line), and a capacity limit that forces a second van;
* CSV manifests (all stops, load falls to 0), PNG outputs, the FastAPI endpoint (valid and invalid input) and the CLI.

## 6. Honest limitations

* **No real road network.** Distances are straight-line (haversine) × 1.3, and travel time assumes a
  constant 30 km/h. No traffic, turn restrictions or one-way streets. For production, replace the matrix with an
  OSRM/Valhalla/commercial matrix; the solver only needs `Matrices.km` and `Matrices.minutes`.
* **Synthetic data only**, one depot, identical vans, hard time windows, no driver breaks.
  Each route is counted as its own van and shift. Several waves per van are not modelled, though the
  schedule chart shows some short morning and afternoon routes that could be combined.
* The cost figures are model units from the default `CostModel`, not money that was actually saved.
* The ILS is a heuristic with no optimality guarantee. Compared against OR-Tools with a 10 s limit,
  it is not compared with a proven optimum.

## Project layout

```
routeopt/        models, distance, evaluate, construct, local_search, ortools_backend, solver, output, api, cli
scripts/run_demo.py   reproduces all figures and numbers
data/sample_stops.json  synthetic 80-stop instance
docs/            PNG figures, comparison.csv, multi_seed.csv, demo_results.json
output/          sample per-driver manifests (ILS solution of the sample day)
tests/           63 pytest tests
```
