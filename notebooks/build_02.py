"""Builds notebooks/02_traveltime.ipynb. Usage (from the repo root): python notebooks/build_02.py"""
from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# 02 · Travel time to care: engine, validation, sensitivity

**What this notebook does:**
1. Computes walking (and motorised) travel time from every ~1 km cell in Rwanda to the nearest health centre or
   hospital, and to the nearest hospital.
2. **Validates** the calculation against the Malaria Atlas Project's published travel-time maps.
3. Tests how much the answer changes if we add health centres that appear in OpenStreetMap but not in the official
   list (the **sensitivity check** agreed after notebook 01).
4. Produces the first headline numbers (Checkpoint 1)."""),
    code("""import sys
from pathlib import Path

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from rasterio.features import geometry_mask

from src import config, data, download, traveltime as tt

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
paths = download.fetch_all()
friction = {"walking": data.read_grid(paths["friction_walking"]), "motorised": data.read_grid(paths["friction_motorised"])}
map_tt = {"walking": data.read_grid(paths["map_traveltime_walking"]), "motorised": data.read_grid(paths["map_traveltime_motorised"])}
population = np.load(config.PROCESSED_DIR / "population_on_grid.npy").astype("float64")
facilities = pd.read_csv(config.PROCESSED_DIR / "facilities.csv")
grid = friction["walking"]
adm1 = gpd.read_file(paths["adm1"])
adm2 = gpd.read_file(paths["adm2"])
rwanda = adm1.dissolve().geometry.iloc[0]
inside = geometry_mask([rwanda], out_shape=grid.shape, transform=grid.transform, invert=True)
print(f"Cells inside Rwanda: {inside.sum():,} | population inside: {population[inside].sum():,.0f} "
      f"(of {population.sum():,.0f} on the grid)")"""),
    md("""**Why "population inside Rwanda" can differ slightly from the WorldPop total:** a cell counts as inside if its
centre falls within the border, so a few border cells are split one way or the other. All shares below use the
population of cells inside Rwanda.

## 1. The engine

`src/traveltime.py` treats the friction grid as a network: each cell connects to its 8 neighbours, and moving between
two cells costs *average friction x distance* (east-west distances shrink with latitude; diagonals use Pythagoras).
Dijkstra's shortest-path algorithm, started from every facility at once, gives each cell the time to its **nearest**
facility. The engine is unit-tested on small grids with hand-checked answers (`pytest -q`)."""),
    code("""care = facilities[facilities["level"].isin(["health_centre", "hospital"])]
hospitals = facilities[facilities["level"] == "hospital"]
graphs = {mode: tt.build_graph(g.values, g.transform) for mode, g in friction.items()}

def times_to(points: pd.DataFrame, mode: str) -> np.ndarray:
    cells = tt.cells_of(points["lon"].to_numpy(), points["lat"].to_numpy(), grid.transform, grid.shape)
    return tt.travel_time(graphs[mode], cells, grid.shape)

times = {
    ("walking", "care"): times_to(care, "walking"),
    ("walking", "hospital"): times_to(hospitals, "walking"),
    ("motorised", "care"): times_to(care, "motorised"),
    ("motorised", "hospital"): times_to(hospitals, "motorised"),
}
print(f"Facilities used: {len(care)} health centres + hospitals ({len(hospitals)} hospitals)")
for key, t in times.items():
    print(f"{key[0]:9s} to nearest {key[1]:8s}: unreachable cells inside Rwanda = {np.isinf(t[inside]).sum()}")"""),
    md("""## 2. Validation against MAP's published maps

MAP's maps use the same friction surfaces but **their own facility list**, which includes facilities across the border
and possibly more small facilities. So we don't expect identical numbers. We expect:
- a very high correlation, especially away from the border, and
- our times slightly **longer**, if anything (fewer facilities can only make the nearest one farther)."""),
    code("""interior = geometry_mask([gpd.GeoSeries([rwanda], crs=4326).to_crs(config.METRIC_CRS).buffer(-10_000).to_crs(4326).iloc[0]],
                         out_shape=grid.shape, transform=grid.transform, invert=True)
rows = []
for mode in ["walking", "motorised"]:
    ours, theirs = times[(mode, "care")], map_tt[mode].values
    for zone, mask in [("all of Rwanda", inside), ("more than 10 km from the border", interior)]:
        a, b, w = ours[mask], theirs[mask], population[mask]
        rows.append({"mode": mode, "zone": zone, "correlation": np.corrcoef(a, b)[0, 1],
                     "ours: pop-weighted mean (min)": np.average(a, weights=w),
                     "MAP: pop-weighted mean (min)": np.average(b, weights=w),
                     "cells where ours > MAP + 5 min": f"{np.mean(a > b + 5):.0%}"})
validation = pd.DataFrame(rows)
validation.round(3)"""),
    code("""thresholds = config.THRESHOLDS_MIN
share = lambda t_: tt.population_within(np.where(inside, t_, np.inf), np.where(inside, population, 0), thresholds)
comparison = pd.DataFrame({
    "ours (walking)": share(times[("walking", "care")]),
    "MAP (walking)": share(map_tt["walking"].values),
    "ours (motorised)": share(times[("motorised", "care")]),
    "MAP (motorised)": share(map_tt["motorised"].values),
}).rename(index=lambda t: f"within {t} min")
print("Share of Rwanda's population within each travel time of a health centre or hospital:")
(comparison * 100).round(1)"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, mode in zip(axes, ["walking", "motorised"]):
    a, b = times[(mode, "care")][inside], map_tt[mode].values[inside]
    lim = np.percentile(np.concatenate([a, b]), 99.5)
    hb = ax.hexbin(b, a, gridsize=45, extent=(0, lim, 0, lim), mincnt=1, bins="log", cmap="Blues")
    ax.plot([0, lim], [0, lim], color="#666666", lw=1)
    r = np.corrcoef(a, b)[0, 1]
    ax.set_title(f"{mode.capitalize()} (r = {r:.3f})")
    ax.set_xlabel("MAP published travel time (min)")
    ax.set_ylabel("Our travel time (min)")
    ax.grid(False)
fig.colorbar(hb, ax=axes, label="Number of 1 km cells (log scale)", fraction=0.03)
fig.suptitle("Validation: our travel times vs MAP's, every 1 km cell in Rwanda (line = perfect agreement)", y=1.02)
config.FIGURES_DIR.mkdir(exist_ok=True)
fig.savefig(config.FIGURES_DIR / "validation_vs_map.png")
plt.show()"""),
    md("""### Where do we differ most?

If our extra minutes concentrate near the border, that supports the explanation (MAP counts facilities in
neighbouring countries; we count only Rwandan public facilities)."""),
    code("""diff = times[("walking", "care")] - map_tt["walking"].values
border_band = inside & ~interior
for zone, mask in [("border band (0-10 km)", border_band), ("interior", interior)]:
    print(f"{zone:22s}: median extra minutes (ours - MAP) = {np.median(diff[mask]):5.1f} | "
          f"95th percentile = {np.percentile(diff[mask], 95):5.1f}")

extent = [grid.transform.c, grid.transform.c + grid.transform.a * grid.shape[1],
          grid.transform.f + grid.transform.e * grid.shape[0], grid.transform.f]
fig, ax = plt.subplots(figsize=(7, 6))
shown = np.where(inside, np.clip(diff, -60, 60), np.nan)
im = ax.imshow(shown, extent=extent, cmap="RdBu_r", vmin=-60, vmax=60)
adm2.boundary.plot(ax=ax, color="#9a9a96", linewidth=0.4)
ax.set_xlim(adm1.total_bounds[[0, 2]]); ax.set_ylim(adm1.total_bounds[[1, 3]])
ax.set_title("Walking time: ours minus MAP's (red = ours longer)")
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°)"); ax.grid(False)
fig.colorbar(im, ax=ax, label="Difference (minutes, clipped at ±60)", fraction=0.04)
plt.show()"""),
    md("""## 3. Sensitivity: adding health centres found in OpenStreetMap

Notebook 01 found OSM features **named** as health centres, inside Rwanda, more than 2 km from any facility in the
official list. They are likely newer health centres the 2019 list misses (or locations wrong in one source).
We add them and recompute. The official list stays the main result; this shows how much the answer could change."""),
    code("""osm = data.load_osm_care(paths["osm_facilities"])
osm["kind"] = osm["name"].map(data.osm_kind)
osm["in_rwanda"] = osm.within(rwanda)
osm["nearest_listed_m"] = data.nearest_distance_m(osm, gpd.GeoDataFrame(care, geometry=gpd.points_from_xy(care.lon, care.lat), crs=4326))
osm_hc = osm[(osm["kind"] == "health centre") & osm["in_rwanda"] & (osm["nearest_listed_m"] > 2000)].copy()
osm_hc["lon"], osm_hc["lat"] = osm_hc.geometry.x, osm_hc.geometry.y
print(f"OSM health centres added: {len(osm_hc)}")

care_plus = pd.concat([care[["name", "lon", "lat"]].assign(source="official"),
                       osm_hc[["name", "lon", "lat"]].assign(source="OpenStreetMap")], ignore_index=True)
times[("walking", "care_plus")] = times_to(care_plus, "walking")

sens = pd.DataFrame({
    "official list": share(times[("walking", "care")]),
    "official + OSM health centres": share(times[("walking", "care_plus")]),
}).rename(index=lambda t: f"within {t} min")
sens["change (points)"] = (sens.iloc[:, 1] - sens.iloc[:, 0]) * 100
print("Share of population within walking time of a health centre or hospital:")
(sens.assign(**{c: sens[c] * 100 for c in sens.columns[:2]})).round(1)"""),
    md("""### Does MAP's map support the OSM additions?

If the added health centres are real (and in MAP's facility list), adding them should bring our times **closer** to
MAP's. We check both directions: cells where we're much slower than MAP (missing facilities) and the overall gap."""),
    code("""for name in ["care", "care_plus"]:
    a, b, w = times[("walking", name)][inside], map_tt["walking"].values[inside], population[inside]
    print(f"{'official' if name == 'care' else 'official + OSM':15s} correlation {np.corrcoef(a, b)[0, 1]:.3f} | "
          f"pop-weighted mean |ours - MAP| {np.average(np.abs(a - b), weights=w):.2f} min | "
          f"cells > 5 min slower than MAP {np.mean(a > b + 5):.1%} | cells > 5 min faster than MAP {np.mean(a < b - 5):.1%}")"""),
    md("""**Reading this:** adding the OSM health centres removes some of the places where we were slower than MAP (so some
of them match facilities MAP also knows about), but creates new places where we're *faster* than MAP (facilities MAP
doesn't have). Overall the gap grows slightly. So MAP **neither confirms nor rules out** the additions as a group.
That's why the official list stays the main result, with the OSM version reported as a sensitivity range."""),
    md("""## 4. First headline numbers (Checkpoint 1)

Counts of **people**, not just shares: this is what makes the result concrete. Walking is the main measure,
because many rural Rwandans don't have a vehicle; motorised time is a best case."""),
    code("""pop_rw = np.where(inside, population, 0)
total = pop_rw.sum()
rows = []
for (mode, target), t in times.items():
    label = {"care": "health centre or hospital (official)", "care_plus": "health centre or hospital (+ OSM)",
             "hospital": "hospital"}[target]
    row = {"mode": mode, "to nearest": label}
    for th in [30, 60, 120]:
        row[f"people beyond {th} min"] = pop_rw[t > th].sum()
        row[f"share beyond {th} min"] = pop_rw[t > th].sum() / total
    rows.append(row)
headline = pd.DataFrame(rows)
pd.options.display.float_format = "{:,.3f}".format
print(f"Population inside Rwanda: {total:,.0f}\\n")
for _, r in headline.iterrows():
    print(f"{r['mode']:9s} to {r['to nearest']:38s} | beyond 30 min: {r['people beyond 30 min']:>11,.0f} ({r['share beyond 30 min']:5.1%})"
          f" | beyond 60 min: {r['people beyond 60 min']:>10,.0f} ({r['share beyond 60 min']:5.1%})"
          f" | beyond 120 min: {r['people beyond 120 min']:>10,.0f} ({r['share beyond 120 min']:5.1%})")"""),
    md("""### Hospitals: a worst case and a best case, not one number

For health centres, walking is the right measure: they're meant to be reached on foot. Hospitals are different.
People usually reach a hospital after a referral, often by ambulance, moto-taxi or bus. So neither single number is
the truth:
- **Worst case (walking):** everyone has to walk the whole way.
- **Best case (motorised):** everyone has a vehicle the moment they need one, on the fastest roads.

Real access lies somewhere between the two. The 2-hour threshold echoes the Lancet Commission on Global Surgery's
first indicator: the share of the population within 2 hours of a facility that can perform caesarean section,
laparotomy and treatment of an open fracture, with a target of 80% by 2030 (Meara et al. 2015, *The Lancet*
386: 569-624). **Our hospital list is not verified to offer those procedures**, so this is a rough proxy inspired by
that benchmark, not a measurement of the indicator.

**Known error in the hospital list:** Kirinda and Muhororo District Hospitals share identical coordinates (notebook
01), so one of them is mislocated, and people near the real site may appear farther from a hospital than they are."""),
    code("""hosp = headline[headline["to nearest"] == "hospital"].set_index("mode")
for case, mode in [("Worst case (everyone walks)", "walking"), ("Best case (everyone has a vehicle)", "motorised")]:
    print(f"{case:36s}: {hosp.loc[mode, 'people beyond 120 min']:>10,.0f} people "
          f"({hosp.loc[mode, 'share beyond 120 min']:.1%}) more than 2 hours from a hospital")"""),
    md("""### Map

Cells where WorldPop counts **no residents** (Lake Kivu, Nyungwe forest, Akagera National Park) are shown in grey.
Otherwise they would appear in the darkest colour and make the map look worse than the population numbers above."""),
    code("""bins = [0, 30, 60, 120, np.inf]
colors = ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]
NO_RESIDENTS = "#d9d9d6"
cmap, norm = ListedColormap(colors), BoundaryNorm(bins[:-1] + [10_000], len(colors))
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, (target, title) in zip(axes, [("care", "Nearest health centre or hospital"), ("hospital", "Nearest hospital")]):
    t = np.where(inside & (population > 0), times[("walking", target)], np.nan)
    ax.imshow(np.where(inside & (population == 0), 1.0, np.nan), extent=extent,
              cmap=ListedColormap([NO_RESIDENTS]), vmin=0, vmax=1)
    ax.imshow(t, extent=extent, cmap=cmap, norm=norm)
    adm2.boundary.plot(ax=ax, color="white", linewidth=0.5)
    pts = care if target == "care" else hospitals
    ax.scatter(pts["lon"], pts["lat"], s=3 if target == "care" else 14, color="#f47230", linewidth=0)
    ax.set_xlim(adm1.total_bounds[[0, 2]]); ax.set_ylim(adm1.total_bounds[[1, 3]])
    ax.set_title(f"Walking time: {title.lower()}"); ax.set_axis_off()
handles = ([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors + [NO_RESIDENTS]]
           + [plt.Line2D([], [], marker="o", ls="", color="#f47230")])
fig.legend(handles, ["under 30 min", "30-60 min", "1-2 hours", "over 2 hours", "no residents", "facility"],
           loc="lower center", ncol=6)
fig.suptitle("How long it takes to walk to care in Rwanda (official facility list, 2019)", y=0.98, fontsize=13)
fig.savefig(config.FIGURES_DIR / "walking_time_maps.png")
plt.show()"""),
    md("""## 5. Save travel-time grids for the analysis and the explorer"""),
    code("""for (mode, target), t in times.items():
    np.save(config.PROCESSED_DIR / f"traveltime_{mode}_{target}.npy", np.where(np.isinf(t), np.nan, t).astype("float32"))
np.save(config.PROCESSED_DIR / "inside_rwanda.npy", inside)
osm_hc[["name", "lon", "lat"]].to_csv(config.PROCESSED_DIR / "osm_health_centres_added.csv", index=False)
print("Saved:", sorted(p.name for p in config.PROCESSED_DIR.glob("traveltime_*.npy")))"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent / "02_traveltime.ipynb"
nbf.write(nb, out)
print("wrote", out)
