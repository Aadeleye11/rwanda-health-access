"""Animated GIF of the placement result for the README: 50 new health centres, added one at a time, under both goals.

Usage (from the repo root, after notebook 04): python -m src.make_gif

Each frame recomputes walking times exactly (a Dijkstra from the new site, keeping whichever is nearer: the old care
or the new site), so the counters are exact. The site order comes from data/processed/placement_sites.csv.
"""

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # noqa: E402

from src import config, data, districts as dist, download, traveltime as tt  # noqa: E402

OUT = config.FIGURES_DIR / "placement_animation.gif"
COLORS = {"coverage": "#257de0", "time": "#f47230"}
TITLES = {"coverage": "Coverage goal", "time": "Walking-time goal"}
FAR, LAND, INK, INK2 = "#c9c9c5", "#ececea", "#191919", "#666666"
THRESHOLD = 60
N_SITES = 50


def sequence_of_times(graph, start: np.ndarray, site_cells: np.ndarray) -> list[np.ndarray]:
    """Walking times after adding 0, 1, ..., len(site_cells) sites (each step exact)."""
    out = [start.copy()]
    times = start.copy()
    for cell in site_cells:
        times = np.minimum(times, dijkstra(graph, directed=True, indices=int(cell)))
        out.append(times.copy())
    return out


def main() -> None:
    paths = download.fetch_all()
    grid = data.read_grid(paths["friction_walking"])
    adm2 = gpd.read_file(paths["adm2"])
    ids = dist.district_grid(adm2, grid.shape, grid.transform)
    population = np.where(ids >= 0, np.load(config.PROCESSED_DIR / "population_on_grid.npy"), 0.0).ravel()
    start = np.load(config.PROCESSED_DIR / "traveltime_walking_care.npy").astype("float64").ravel()
    graph = tt.build_graph(grid.values, grid.transform)
    sites = pd.read_csv(config.PROCESSED_DIR / "placement_sites.csv")
    facilities = pd.read_csv(config.PROCESSED_DIR / "facilities.csv").query("level in ['health_centre', 'hospital']")

    runs = {}
    for goal in COLORS:
        s = sites.query("strategy == @goal").sort_values("order").head(N_SITES)
        cells = tt.cells_of(s["lon"].to_numpy(), s["lat"].to_numpy(), grid.transform, grid.shape)
        times = sequence_of_times(graph, start, cells)
        beyond0 = population[start > THRESHOLD].sum()
        runs[goal] = {
            "lon": s["lon"].to_numpy(), "lat": s["lat"].to_numpy(), "times": times,
            "people": [beyond0 - population[t > THRESHOLD].sum() for t in times],
            "avg": [(population * t).sum() / population.sum() for t in times],
        }
        print(f"{goal}: {runs[goal]['people'][-1]:,.0f} people brought within 1 h, average walk {runs[goal]['avg'][-1]:.2f} min")

    rows, cols = np.nonzero(ids >= 0)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    t = grid.transform
    extent = [t.c + c0 * t.a, t.c + c1 * t.a, t.f + r1 * t.e, t.f + r0 * t.e]
    inhabited = (population > 0).reshape(grid.shape)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), dpi=90)
    fig.patch.set_facecolor("white")
    layers, markers, counters = {}, {}, {}
    for ax, goal in zip(axes, COLORS):
        ax.set_axis_off()
        ax.imshow(np.where(ids >= 0, 0.0, np.nan)[r0:r1, c0:c1], extent=extent, cmap=ListedColormap([LAND]), vmin=0, vmax=1)
        layers[goal] = ax.imshow(np.full((r1 - r0, c1 - c0), np.nan), extent=extent, cmap=ListedColormap([FAR]), vmin=0, vmax=1)
        adm2.boundary.plot(ax=ax, color="#b5b5b0", linewidth=0.3)
        ax.scatter(facilities["lon"], facilities["lat"], s=0.6, color=INK2, linewidth=0)
        markers[goal] = ax.scatter([], [], s=34, color=COLORS[goal], edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_title(TITLES[goal], color=COLORS[goal], fontsize=12, fontweight="bold", loc="left")
        counters[goal] = ax.text(0.0, -0.06, "", transform=ax.transAxes, fontsize=10, color=INK, va="top")
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    heading = fig.suptitle("", fontsize=13, color=INK, x=0.02, ha="left", y=0.97)
    fig.text(0.02, 0.015, "Grey: residents still more than 1 hour's walk from a health centre or hospital.   "
             "Dots: existing facilities.   Rwanda, official facility list (2019).", fontsize=8, color=INK2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.14, wspace=0.05)

    frames = list(range(N_SITES + 1)) + [N_SITES] * 12  # hold the final frame

    def draw(n: int):
        heading.set_text(f"{n} new health centres, placed by a computer under two goals")
        for goal, run in runs.items():
            far = (run["times"][n].reshape(grid.shape) > THRESHOLD) & inhabited
            layers[goal].set_data(np.where(far, 0.0, np.nan)[r0:r1, c0:c1])
            markers[goal].set_offsets(np.c_[run["lon"][:n], run["lat"][:n]] if n else np.empty((0, 2)))
            counters[goal].set_text(f"{run['people'][n]:,.0f} people brought within 1 hour\n"
                                    f"average walk {run['avg'][n]:.1f} min")
        return []

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(OUT, writer=PillowWriter(fps=6))
    plt.close(fig)
    print(f"Saved {OUT.relative_to(config.ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
