"""Driver manifests (CSV) and charts (PNG)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .distance import Matrices  # noqa: E402
from .evaluate import EPS, simulate_route  # noqa: E402
from .models import Problem, Solution  # noqa: E402

# validated categorical palette (fixed order, light surface)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CRITICAL = "#dc3c3d"
NEUTRAL = "#b3b3b3"

MANIFEST_FIELDS = ["driver", "seq", "stop_id", "lat", "lon", "demand", "load_after",
                   "tw_start", "tw_end", "arrival", "service_start", "wait_min",
                   "late_min", "service_min", "departure_after", "leg_km"]


def clock(problem: Problem, minute: float) -> str:
    h0, m0 = (int(x) for x in problem.depot.start_clock.split(":"))
    total = int(round(h0 * 60 + m0 + minute))
    return f"{(total // 60) % 24:02d}:{total % 60:02d}"


def manifest_rows(problem: Problem, sol: Solution, M: Matrices | None = None) -> list[dict]:
    M = M or Matrices(problem)
    rows = []
    for v, r in enumerate(sol.nonempty_routes(), start=1):
        sch = simulate_route(problem, M, r)
        driver = f"D{v:02d}"
        rows.append({"driver": driver, "seq": 0, "stop_id": problem.depot.id, "lat": problem.depot.lat,
                     "lon": problem.depot.lon, "demand": 0, "load_after": sch.load, "tw_start": "",
                     "tw_end": "", "arrival": "", "service_start": "", "wait_min": 0, "late_min": 0,
                     "service_min": 0, "departure_after": clock(problem, sch.departure), "leg_km": 0})
        prev = 0
        for k, i in enumerate(r):
            s = problem.stops[i]
            rows.append({
                "driver": driver, "seq": k + 1, "stop_id": s.id, "lat": s.lat, "lon": s.lon,
                "demand": s.demand, "load_after": sch.load - sch.loads_after[k],
                "tw_start": clock(problem, s.tw_start), "tw_end": clock(problem, s.tw_end),
                "arrival": clock(problem, sch.arrivals[k]), "service_start": clock(problem, sch.starts[k]),
                "wait_min": round(sch.waits[k], 1), "late_min": round(sch.lateness[k], 1),
                "service_min": s.service_min, "departure_after": clock(problem, sch.starts[k] + s.service_min),
                "leg_km": round(M.km_l[prev][i + 1], 2),
            })
            prev = i + 1
        rows.append({"driver": driver, "seq": len(r) + 1, "stop_id": problem.depot.id, "lat": problem.depot.lat,
                     "lon": problem.depot.lon, "demand": 0, "load_after": 0, "tw_start": "", "tw_end": "",
                     "arrival": clock(problem, sch.return_time), "service_start": "", "wait_min": 0,
                     "late_min": 0, "service_min": 0, "departure_after": "", "leg_km": round(M.km_l[prev][0], 2)})
    return rows


def write_manifests(problem: Problem, sol: Solution, out_dir: str | Path,
                    M: Matrices | None = None) -> list[Path]:
    """One CSV per driver plus all_routes.csv. 'load_after' = parcels still on board."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = manifest_rows(problem, sol, M)
    paths = []
    all_path = out / "all_routes.csv"
    with all_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    paths.append(all_path)
    for d in sorted({r["driver"] for r in rows}):
        p = out / f"manifest_{d}.csv"
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            w.writeheader()
            w.writerows([r for r in rows if r["driver"] == d])
        paths.append(p)
    return paths


def write_metrics_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _route_style(k: int):
    """Colour follows the vehicle; vans 9+ reuse the palette with a dashed line
    (composite encoding) and every route is direct-labelled."""
    return SERIES[k % len(SERIES)], ("-" if k < len(SERIES) else "--")


def _draw_routes(ax, problem: Problem, sol: Solution, M: Matrices, title: str):
    _style(ax)
    d = problem.depot
    late_pts = []
    for k, r in enumerate(sol.nonempty_routes()):
        color, ls = _route_style(k)
        xs = [d.lon] + [problem.stops[i].lon for i in r] + [d.lon]
        ys = [d.lat] + [problem.stops[i].lat for i in r] + [d.lat]
        ax.plot(xs, ys, color=color, linewidth=2, linestyle=ls, alpha=0.9, zorder=2)
        ax.scatter(xs[1:-1], ys[1:-1], s=26, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        sch = simulate_route(problem, M, r)
        late_pts += [(problem.stops[i].lon, problem.stops[i].lat) for i, lt in zip(r, sch.lateness) if lt > EPS]
        mid = r[len(r) // 2]
        ax.annotate(f"D{k + 1:02d}", (problem.stops[mid].lon, problem.stops[mid].lat), xytext=(4, 4),
                    textcoords="offset points", fontsize=7, color=INK, zorder=5)
    if late_pts:
        ax.scatter(*zip(*late_pts), s=70, facecolors="none", edgecolors=CRITICAL, linewidths=1.6,
                   zorder=4, label=f"late stop ({len(late_pts)})")
        ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=INK2)
    ax.scatter([d.lon], [d.lat], marker="s", s=90, color=INK, edgecolors="white", linewidths=2, zorder=6)
    ax.annotate("Depot", (d.lon, d.lat), xytext=(6, -12), textcoords="offset points", fontsize=8,
                color=INK, fontweight="bold", zorder=6)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("longitude", fontsize=8, color=INK2)
    ax.set_ylabel("latitude", fontsize=8, color=INK2)
    ax.set_aspect(1 / max(0.2, math.cos(math.radians(d.lat))))


def plot_route_map(problem: Problem, sols: list[tuple[Solution, dict]], path: str | Path,
                   M: Matrices | None = None) -> Path:
    """Small multiples: one panel per (solution, metrics) pair."""
    M = M or Matrices(problem)
    fig, axes = plt.subplots(1, len(sols), figsize=(6.2 * len(sols), 6.2), squeeze=False)
    for ax, (sol, m) in zip(axes[0], sols):
        title = (f"{sol.method}: {m['vehicles']} vans, {m['total_km']:.0f} km, "
                 f"{m['on_time_pct']:.1f}% on time")
        _draw_routes(ax, problem, sol, M, title)
    fig.suptitle("Delivery routes (straight-line legs; synthetic service area)", fontsize=11,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def plot_schedule(problem: Problem, sol: Solution, path: str | Path, M: Matrices | None = None) -> Path:
    """Gantt-like chart: driving, waiting and service time per driver."""
    M = M or Matrices(problem)
    routes = sol.nonempty_routes()
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(routes) + 1.8))
    _style(ax)
    ax.grid(axis="y", visible=False)
    c_drive, c_service, c_wait = SERIES[0], SERIES[1], "#d9d9d9"
    for k, r in enumerate(routes):
        y = len(routes) - k
        sch = simulate_route(problem, M, r)
        t = sch.departure
        for idx, i in enumerate(r):
            ax.barh(y, sch.arrivals[idx] - t, left=t, height=0.5, color=c_drive, edgecolor="white", linewidth=1)
            if sch.waits[idx] > 0.05:
                ax.barh(y, sch.waits[idx], left=sch.arrivals[idx], height=0.5, color=c_wait, edgecolor="white", linewidth=1)
            color = CRITICAL if sch.lateness[idx] > EPS else c_service
            ax.barh(y, problem.stops[i].service_min, left=sch.starts[idx], height=0.5, color=color,
                    edgecolor="white", linewidth=1)
            t = sch.starts[idx] + problem.stops[i].service_min
        ax.barh(y, sch.return_time - t, left=t, height=0.5, color=c_drive, edgecolor="white", linewidth=1)
        ax.text(sch.return_time + 4, y, f"{len(r)} stops, {sch.km:.0f} km", va="center", fontsize=7, color=INK2)
    ax.axvline(problem.depot.close_min, color=INK2, linewidth=1, linestyle=":")
    ax.text(problem.depot.close_min, len(routes) + 0.6, "depot closes", fontsize=7, color=INK2, ha="right")
    ax.set_yticks(range(len(routes), 0, -1), [f"D{k + 1:02d}" for k in range(len(routes))])
    ticks = list(range(problem.depot.open_min, problem.depot.close_min + 1, 60))
    ax.set_xticks(ticks, [clock(problem, x) for x in ticks])
    ax.set_xlim(problem.depot.open_min - 5, problem.depot.close_min + 70)
    from matplotlib.patches import Patch
    handles = [Patch(color=c_drive, label="driving"), Patch(color=c_wait, label="waiting for window"),
               Patch(color=c_service, label="service at stop")]
    if any(lt > EPS for r in routes for lt in simulate_route(problem, M, r).lateness):
        handles.append(Patch(color=CRITICAL, label="service (late)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(handles),
              fontsize=8, frameon=False, labelcolor=INK2)
    ax.set_title(f"Driver schedule - {sol.method}", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def plot_comparison(rows: list[dict], path: str | Path) -> Path:
    """Small multiples of KPIs per method (one measure per panel, no dual axes)."""
    kpis = [("total_cost", "Daily cost (cost units)"), ("total_km", "Distance (km)"),
            ("driver_hours", "Driver hours"), ("vehicles", "Vans used"), ("on_time_pct", "On-time stops (%)")]
    methods = [r["method"] for r in rows]
    fig, axes = plt.subplots(1, len(kpis), figsize=(3.3 * len(kpis), 3.8))
    for ax, (key, label) in zip(axes, kpis):
        _style(ax)
        ax.grid(axis="y", visible=False)
        vals = [r[key] for r in rows]
        colors = [NEUTRAL if m == "baseline" else SERIES[0] for m in methods]
        ax.barh(range(len(methods))[::-1], vals, color=colors, height=0.6)
        ax.set_yticks(range(len(methods))[::-1], methods if ax is axes[0] else [""] * len(methods))
        for y, v in zip(range(len(methods))[::-1], vals):
            ax.text(v, y, f" {v:g}", va="center", fontsize=7, color=INK)
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, max(vals) * 1.3 if max(vals) else 1)
    fig.suptitle("Method comparison (grey = naive baseline, ignores time windows)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path
