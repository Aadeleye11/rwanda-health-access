"""Builds notebooks/04_placement.ipynb. Usage (from the repo root): python notebooks/build_04.py"""
from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# 04 · Where would new health centres help most?

**Question:** if Rwanda built N new health centres, where should they go?

The answer depends on what "help most" means, so we use **two goals** and compare them:

| Goal | Counts as success | Favours |
|---|---|---|
| **Coverage** | each person brought from *beyond* 1 hour's walk to *within* 1 hour | places with many people just past the hour |
| **Walking time** | every minute of walking saved, by everyone (person-minutes) | places where many people save a lot of time, wherever they are |

A small example of how they differ: a village of 100 people at 65 minutes vs a hamlet of 30 people at 5 hours. Coverage
picks the village (100 people cross the 1-hour line); walking time picks the hamlet (9,000 person-minutes saved vs
6,500). Neither is "right": it's a policy choice, and this notebook shows how much it changes the answer.

**Method: greedy placement.** Add one centre at a time, each time at the site with the biggest gain given the centres
already added. It's simple, fast and transparent. For the coverage goal it's proven to reach at least about 63% of the
best possible result (Nemhauser, Wolsey & Fisher 1978, *Mathematical Programming* 14: 265-294), and usually much more.

**Compared with two simple rules:**
- **Random:** N random inhabited cells (100 draws), the "no planning" benchmark.
- **Farthest-first:** each centre goes where the walk is currently longest. It sounds sensible, and it's a common instinct.

**Scope:** baseline = official facility list (health centres + hospitals). Candidate sites = any inhabited 1 km cell.
N up to 50, about 10% more health centres than the 486 in the official list."""),
    code("""import sys
import time
from pathlib import Path

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from src import config, data, download, districts as dist, placement as pl, traveltime as tt

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
COLORS = {"coverage": "#257de0", "time": "#f47230", "farthest": "#00b894", "random": "#9c9c9c"}
LABELS = {"coverage": "Greedy: coverage goal", "time": "Greedy: walking-time goal",
          "farthest": "Farthest-first", "random": "Random (median, 5-95% band)"}
INK = "#191919"
THRESHOLD, N_SITES, N_RANDOM, LIMIT = 60, 50, 100, 120

paths = download.fetch_all()
grid = data.read_grid(paths["friction_walking"])
adm1 = gpd.read_file(paths["adm1"])
adm2 = gpd.read_file(paths["adm2"])
ids = dist.district_grid(adm2, grid.shape, grid.transform)
in_district = (ids >= 0).ravel()
population = np.where(in_district, np.load(config.PROCESSED_DIR / "population_on_grid.npy").ravel(), 0.0)
current = np.load(config.PROCESSED_DIR / "traveltime_walking_care.npy").astype("float64").ravel()
current = np.where(in_district, current, 0.0)  # cells outside Rwanda's districts have no people and play no part
facilities = pd.read_csv(config.PROCESSED_DIR / "facilities.csv")
care = facilities[facilities["level"].isin(["health_centre", "hospital"])]
total_pop = population.sum()
print(f"Population in districts: {total_pop:,.0f} | beyond {THRESHOLD} min now: {population[current > THRESHOLD].sum():,.0f} "
      f"| average walk now: {(population * current).sum() / total_pop:.2f} min")"""),
    md("""## 1. Candidate sites and the reach table

Every inhabited 1 km cell (WorldPop counts at least one person) is a candidate. For each candidate we compute walking
times to every cell within **120 minutes** (Dijkstra with a cut-off) and keep them in a sparse table.

**Why a cut-off:** without one, each candidate would need times to all 60,000 cells, far too much to store. With it,
each candidate keeps a few hundred cells. The cost: a new centre more than 2 hours' walk from a cell is treated as not
helping that cell. That only matters for the walking-time goal (coverage only needs 1 hour), and section 4 checks it
against an exact calculation."""),
    code("""candidates = np.flatnonzero(in_district & (population > 0))
graph = tt.build_graph(grid.values, grid.transform)
start = time.time()
reach = pl.reach_table(graph, candidates, limit=LIMIT)
cells_per_candidate = np.diff(reach.indptr)
print(f"{len(candidates):,} candidate sites | reach table: {reach.nnz:,} entries "
      f"(median {np.median(cells_per_candidate):.0f} cells within {LIMIT} min per site) | {time.time() - start:.0f} s")"""),
    md("""## 2. Run the four strategies

Greedy runs once per goal, up to 50 sites. Because each greedy step builds on the last, the first 10 sites of the
50-site run are exactly the 10-site answer, so one run gives every N from 1 to 50. The same is true of farthest-first
and of each random draw (we take the first N of a random order)."""),
    code("""sites = {}
start = time.time()
for goal in pl.OBJECTIVES:
    sites[goal] = pl.greedy(reach, current, population, goal, N_SITES, THRESHOLD)
sites["farthest"] = pl.farthest_first(reach, current, candidates, N_SITES)
print(f"Greedy and farthest-first: {time.time() - start:.0f} s")

curves = {name: pl.evaluate_sequence(reach, current, population, s, THRESHOLD) for name, s in sites.items()}
rng = np.random.default_rng(2026)
random_runs = [pl.evaluate_sequence(reach, current, population,
                                    list(rng.choice(len(candidates), N_SITES, replace=False)), THRESHOLD)
               for _ in range(N_RANDOM)]
random_beyond = np.array([b for b, _ in random_runs])
random_pmin = np.array([pm for _, pm in random_runs])"""),
    md("""## 3. Results

For each strategy and number of new centres: people brought within 1 hour's walk, and the average walking time
(population-weighted, minutes)."""),
    code("""beyond_now = curves["coverage"][0][0]
pmin_now = curves["coverage"][1][0]
rows = []
for n in [5, 10, 25, 50]:
    for name in ["coverage", "time", "farthest"]:
        b, pm = curves[name]
        rows.append({"new centres": n, "strategy": LABELS[name], "people brought within 1 h": beyond_now - b[n],
                     "average walk (min)": pm[n] / total_pop})
    rows.append({"new centres": n, "strategy": "Random (median of 100)",
                 "people brought within 1 h": np.median(beyond_now - random_beyond[:, n]),
                 "average walk (min)": np.median(random_pmin[:, n]) / total_pop})
results = pd.DataFrame(rows)
print(f"Now: {beyond_now:,.0f} people beyond 1 hour; average walk {pmin_now / total_pop:.2f} min")
results.style.format({"people brought within 1 h": "{:,.0f}", "average walk (min)": "{:.2f}"}).hide(axis="index")"""),
    code("""n_axis = np.arange(N_SITES + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (which, ylabel, transform) in zip(axes, [
        (0, "People brought within 1 hour's walk (thousands)", lambda v: (beyond_now - v) / 1000),
        (1, "Average walking time to care (minutes)", lambda v: v / total_pop)]):
    rnd = transform(random_beyond if which == 0 else random_pmin)
    ax.fill_between(n_axis, np.percentile(rnd, 5, axis=0), np.percentile(rnd, 95, axis=0), color=COLORS["random"],
                    alpha=0.25, lw=0)
    ax.plot(n_axis, np.median(rnd, axis=0), color=COLORS["random"], lw=2, label=LABELS["random"])
    for name in ["coverage", "time", "farthest"]:
        ax.plot(n_axis, transform(curves[name][which]), color=COLORS[name], lw=2, label=LABELS[name])
    ax.set_xlabel("Number of new health centres")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, N_SITES)
axes[0].set_ylim(0, None)
axes[0].set_title("More people within an hour (higher is better)", loc="left", fontsize=11, color=INK)
axes[1].set_title("Shorter average walk (lower is better)", loc="left", fontsize=11, color=INK)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=9)
fig.savefig(config.FIGURES_DIR / "placement_curves.png")
plt.show()"""),
    md("""**Reading this:**
- **Planning matters a lot.** Both greedy goals beat random placement by a wide margin: 10 well-placed centres bring
  about seven times as many people within an hour as 10 random ones (see the table).
- **The "obvious" rule fails.** Farthest-first does *worse* than random. The places with the longest walks are mostly
  at the edges of forests, parks and lakes, where few people live. A centre there helps a handful of people a lot,
  and almost no one else.
- **Each goal wins on its own measure, by a modest margin.** The coverage goal brings more people within the hour.
  The walking-time goal cuts the average walk more. The two curves stay close in both charts, so the choice of goal
  changes *where* some centres go more than *how much* they help overall (next section)."""),
    md("""## 4. Checking the cut-off approximation

The curves above use the reach table, which ignores help from a new centre more than 2 hours away. Here we recompute
travel time **exactly** (full Dijkstra from all existing facilities plus the new sites) for both greedy answers at
50 sites, and compare."""),
    code("""existing = tt.cells_of(care["lon"].to_numpy(), care["lat"].to_numpy(), grid.transform, grid.shape)
checks = []
for goal in pl.OBJECTIVES:
    exact = tt.travel_time(graph, np.r_[existing, candidates[sites[goal]]], grid.shape).ravel()
    exact = np.where(in_district, exact, 0.0)
    b, pm = curves[goal]
    checks.append({"goal": goal, "beyond 1 h (table)": b[-1], "beyond 1 h (exact)": population[exact > THRESHOLD].sum(),
                   "average walk (table)": pm[-1] / total_pop, "average walk (exact)": (population * exact).sum() / total_pop})
pd.DataFrame(checks).style.format({c: "{:,.0f}" for c in ["beyond 1 h (table)", "beyond 1 h (exact)"]}
                                  | {c: "{:.3f}" for c in ["average walk (table)", "average walk (exact)"]}).hide(axis="index")"""),
    md("""**Reading this:** the coverage counts match exactly (coverage only needs times up to 1 hour, well inside the
2-hour cut-off), and the average walk differs by a few hundredths of a minute. The reach table is safe to use."""),
    md("""## 5. Where do the sites go?

The first 25 sites under each goal, on top of the areas currently more than 1 hour's walk from care. Numbers show the
order in which greedy chose them (1 = biggest gain)."""),
    code("""lonlat = lambda cand_rows: (grid.transform * (candidates[cand_rows] % grid.shape[1] + 0.5,
                                              candidates[cand_rows] // grid.shape[1] + 0.5))
extent = [grid.transform.c, grid.transform.c + grid.transform.a * grid.shape[1],
          grid.transform.f + grid.transform.e * grid.shape[0], grid.transform.f]
far_now = np.where((current > THRESHOLD) & (population > 0), 1.0, np.nan).reshape(grid.shape)
fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
for ax, goal in zip(axes, pl.OBJECTIVES):
    ax.imshow(far_now, extent=extent, cmap=ListedColormap(["#d9d9d6"]), vmin=0, vmax=1)
    adm2.boundary.plot(ax=ax, color="#9c9c9c", linewidth=0.4)
    ax.scatter(care["lon"], care["lat"], s=2, color="#666666", linewidth=0)
    x, y = lonlat(np.array(sites[goal][:25]))
    ax.scatter(x, y, s=70, color=COLORS[goal], edgecolor="white", linewidth=1, zorder=3)
    for i in range(5):
        ax.annotate(str(i + 1), (x[i], y[i]), ha="center", va="center", fontsize=6.5, color="white",
                    fontweight="bold", zorder=4)
    ax.set_xlim(adm2.total_bounds[[0, 2]]); ax.set_ylim(adm2.total_bounds[[1, 3]])
    ax.set_axis_off()
    ax.set_title(LABELS[goal] + ": first 25 sites", fontsize=11, color=INK)
handles = [plt.Rectangle((0, 0), 1, 1, color="#d9d9d6"),
           Line2D([], [], marker="o", ls="", color="#666666", markersize=3),
           Line2D([], [], marker="o", ls="", color=COLORS["coverage"], markersize=8),
           Line2D([], [], marker="o", ls="", color=COLORS["time"], markersize=8)]
fig.legend(handles, ["More than 1 hour's walk now", "Existing facility", "New site, coverage goal",
                     "New site, walking-time goal"], loc="lower center", ncol=4, fontsize=9)
fig.suptitle("Where greedy places new health centres (numbers 1-5 = first picks)", fontsize=13, y=0.98)
fig.savefig(config.FIGURES_DIR / "placement_maps.png")
plt.show()"""),
    code("""names = adm2["shapeName"].to_numpy()
province_of = dict(zip(adm2["shapeName"], gpd.sjoin(
    adm2.assign(geometry=adm2.to_crs(config.METRIC_CRS).representative_point().to_crs(4326)),
    adm1[["shapeName", "geometry"]].rename(columns={"shapeName": "province"}), predicate="within")["province"]))

def district_of(cand_rows):
    return names[ids.ravel()[candidates[cand_rows]]]

by_district = pd.DataFrame({LABELS[g]: pd.Series(district_of(np.array(sites[g][:25]))).value_counts()
                            for g in ["coverage", "time", "farthest"]}).fillna(0).astype(int)
by_district["province"] = by_district.index.map(province_of)
print("Of the first 25 sites, how many in each province:")
print(by_district.groupby("province").sum().to_string())
by_district.sort_values(LABELS["coverage"], ascending=False)"""),
    md("""**Reading this:** both goals send most of the first 25 sites to **Eastern Province**, the same districts
notebook 03 found worst served (Nyagatare first). The clearest difference is **Kigali**: the walking-time goal puts
3 of its first 25 sites there and the coverage goal none. In dense city neighbourhoods, many people each saving a
few minutes adds up to a lot of person-minutes, even though almost none of them are beyond the 1-hour line.

Whether a new centre in Kigali is "one of the best places" therefore depends entirely on the goal. It also depends on
an assumption: city residents have more transport options than walking, so the walking-time goal probably
overstates the benefit there. Farthest-first spreads its sites to the forest and park edges (8 of its first 25 are in
Nyaruguru, which borders Nyungwe forest)."""),
    md("""### How different are the two greedy answers?

Two sites count as "the same place" if they are within 3 km of each other (close enough that one centre would serve
both catchments)."""),
    code("""def same_place_share(a, b, km=3.0):
    pa = gpd.GeoSeries(gpd.points_from_xy(*lonlat(np.array(a))), crs=4326).to_crs(config.METRIC_CRS)
    pb = gpd.GeoSeries(gpd.points_from_xy(*lonlat(np.array(b))), crs=4326).to_crs(config.METRIC_CRS)
    return np.mean([pb.distance(p).min() <= km * 1000 for p in pa])

for n in [10, 25, 50]:
    print(f"First {n:2d} sites: {same_place_share(sites['coverage'][:n], sites['time'][:n]):.0%} of coverage-goal sites "
          f"are within 3 km of a walking-time-goal site")"""),
    md("""**Reading this:** roughly half to two-thirds of the coverage-goal sites have a walking-time-goal site nearby.
So the core of the answer (the east, starting with Nyagatare) is robust to the goal, and the rest depends on it."""),
    md("""## 6. Sensitivity: do some "new" sites already exist?

Notebook 02 found 56 health centres in OpenStreetMap that aren't on the 2019 official list. If greedy's sites land
next to them, part of the "need" may already have been met. Two checks:
1. How many greedy sites are within 3 km of one of those OSM health centres?
2. Rerun the coverage goal with those centres counted as existing: how much does the gain from 50 new sites shrink?"""),
    code("""osm_hc = pd.read_csv(config.PROCESSED_DIR / "osm_health_centres_added.csv")
osm_pts = gpd.GeoSeries(gpd.points_from_xy(osm_hc["lon"], osm_hc["lat"]), crs=4326).to_crs(config.METRIC_CRS)
for goal in pl.OBJECTIVES:
    pts = gpd.GeoSeries(gpd.points_from_xy(*lonlat(np.array(sites[goal]))), crs=4326).to_crs(config.METRIC_CRS)
    near = np.array([osm_pts.distance(p).min() <= 3000 for p in pts])
    print(f"{LABELS[goal]}: {near[:25].sum()} of the first 25 sites and {near.sum()} of 50 are within 3 km of an "
          f"OSM-only health centre")

current_plus = np.load(config.PROCESSED_DIR / "traveltime_walking_care_plus.npy").astype("float64").ravel()
current_plus = np.where(in_district, current_plus, 0.0)
sites_plus = pl.greedy(reach, current_plus, population, "coverage", N_SITES, THRESHOLD)
b_plus, pm_plus = pl.evaluate_sequence(reach, current_plus, population, sites_plus, THRESHOLD)
b_off = curves["coverage"][0]
print(f"\\nPeople beyond 1 hour now: official list {b_off[0]:,.0f} | official + OSM {b_plus[0]:,.0f}")
for n in [10, 25, 50]:
    print(f"{n:2d} new sites, coverage goal: brings {b_off[0] - b_off[n]:>9,.0f} within 1 h (official baseline) vs "
          f"{b_plus[0] - b_plus[n]:>9,.0f} (official + OSM baseline)")
plus_provinces = pd.Series(district_of(np.array(sites_plus[:25]))).map(province_of).value_counts()
print("\\nFirst 25 sites with the official + OSM baseline, by province:", plus_provinces.to_dict())"""),
    md("""**Reading this:** a few greedy sites sit next to a health centre that exists in OpenStreetMap but not in the
2019 list, more often for the walking-time goal. So some recommended places may already have a centre. Counting
those centres as existing, the gain from new sites shrinks (by about 13% at 50 sites) but stays large, and Eastern
Province still gets most of the sites (printed above). **Before using any site in practice, check it against the current facility list.**

## Limitations of this placement analysis
- **Any inhabited cell can host a centre.** Land, road access, building cost and staff are ignored. The sites are
  *areas to look at*, not plots to build on.
- **No capacity limit.** A centre is assumed to serve everyone within reach, however many people that is. Rwanda's
  planning norms on catchment size are not modelled (TODO: find the official norm before discussing it).
- **Walking only, 1-hour threshold.** Both are choices, and a different threshold would move some sites.
- **Greedy is not guaranteed to be optimal.** It is close for problems like this, but a different method could find
  slightly better combinations.
- **Data dates:** facility list around 2019, population 2020. Health posts are not counted; some sites may already
  have one.
- **Same caveats as before:** modelled travel times, public facilities only."""),
    md("""## 7. Checkpoint 3: key numbers"""),
    code("""for n in [10, 50]:
    cov = beyond_now - curves["coverage"][0][n]
    tim = beyond_now - curves["time"][0][n]
    rnd = np.median(beyond_now - random_beyond[:, n])
    print(f"{n} new centres: coverage goal brings {cov:,.0f} people within 1 h ({cov / beyond_now:.0%} of those beyond it); "
          f"walking-time goal {tim:,.0f}; random median {rnd:,.0f}; farthest-first {beyond_now - curves['farthest'][0][n]:,.0f}")
print(f"Average walk now {pmin_now / total_pop:.2f} min; after 50 sites: coverage goal "
      f"{curves['coverage'][1][-1] / total_pop:.2f}, walking-time goal {curves['time'][1][-1] / total_pop:.2f}")"""),
    md("""## 8. Save the sites (for the README and the interactive explorer)"""),
    code("""rows = []
for name in ["coverage", "time", "farthest"]:
    x, y = lonlat(np.array(sites[name]))
    b, pm = curves[name]
    for k, cand_row in enumerate(sites[name]):
        rows.append({"strategy": name, "order": k + 1, "lon": round(x[k], 5), "lat": round(y[k], 5),
                     "district": district_of(np.array([cand_row]))[0],
                     "people_brought_within_1h_cumulative": round(beyond_now - b[k + 1]),
                     "average_walk_min_after": round(pm[k + 1] / total_pop, 3)})
out = pd.DataFrame(rows)
out.to_csv(config.PROCESSED_DIR / "placement_sites.csv", index=False)
print(f"Saved placement_sites.csv: {len(out)} rows")"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent / "04_placement.ipynb"
nbf.write(nb, out)
print("wrote", out)
