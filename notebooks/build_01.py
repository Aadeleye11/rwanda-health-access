"""Builds notebooks/01_data.ipynb. Kept in the repo so the notebook's structure is reviewable as code.

Usage (from the repo root): python notebooks/build_01.py
"""
from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# 01 · Data: facilities, travel friction, population

**Project question:** who in Rwanda lives far from a health centre or hospital, where are they, and where would new
facilities help most?

This notebook downloads every input (cached in `data/raw/`, so it reruns offline), inspects each one before using it,
and saves clean inputs for the travel-time step."""),
    code("""import sys
from pathlib import Path

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data, download

pd.set_option("display.width", 120)
paths = download.fetch_all()
for name, path in paths.items():
    print(f"{name:26s} {path.relative_to(config.ROOT)}")"""),
    md("""## 1. Health facilities

**Source:** the WHO/KEMRI master list of public health facilities in sub-Saharan Africa (CC BY), compiled from
government and other sources around 2019. It's public sector only: private clinics are not included.

We group facility types into the levels of care we analyse:
- **Health centre:** nurse-led primary care, including births and treatment of common illnesses.
- **Hospital:** district, provincial and referral hospitals (doctors, surgery, emergencies).
- **Health post:** the smallest level. The list has very few of them, and Rwanda has been building many more,
  so we **don't analyse health posts** and state this as a limitation."""),
    code("""facilities = data.load_facilities(paths["facilities"])
print("Rwanda facilities:", len(facilities))
print("\\nBy type:")
print(facilities.groupby(["level", "type"]).size().to_string())
print("\\nOwnership:", facilities["ownership"].value_counts().to_dict())
print("Province code:", facilities["province_code"].value_counts().to_dict())
facilities.head()"""),
    md("""### Location quality

How each facility was located matters: a GPS point is precise; a "Geonames" point is usually the centre of the
village or place with that name, which could be off by a few kilometres."""),
    code("""print("Location source:", facilities["location_source"].value_counts().to_dict())
print(f"GPS-located: {(facilities['location_source'] == 'GPS').mean():.0%}")

adm0 = gpd.read_file(paths["adm1"]).to_crs(facilities.crs).dissolve()
print("All facilities inside Rwanda:", bool(facilities.within(adm0.geometry.iloc[0]).all()))

shared = facilities[facilities.duplicated(["lat", "lon"], keep=False)].sort_values(["lat", "name"])
print(f"\\nFacilities sharing exact coordinates: {len(shared)}")
print(shared[["name", "type", "lat", "lon", "location_source"]].to_string(index=False))"""),
    md("""**Reading this:** three pairs are a health centre on a hospital site (Gakoma, Masaka, Gahini), which is normal.
But **Kirinda and Muhororo District Hospitals have identical coordinates**, and they are in different districts
(Karongi and Ngororero). One of them is mislocated. We keep both and flag it rather than guess a correction: it
can only shorten or lengthen hospital travel times locally, and the README will say so."""),
    md("""### Cross-check with OpenStreetMap

OpenStreetMap's facility tags are too messy to use as the main list, but they can reveal **gaps**: an OSM clinic or
hospital that's far from every facility in the master list is probably something the list is missing (most likely a
private clinic or a newer facility). Pharmacies, dentists and labs are excluded."""),
    code("""osm = data.load_osm_care(paths["osm_facilities"])
print("OSM features tagged as clinical care:", len(osm))
care = facilities[facilities["level"] != "health_post"]
osm["nearest_listed_m"] = data.nearest_distance_m(osm, care)
for km in [1, 2, 5]:
    print(f"  more than {km} km from any listed health centre/hospital: {(osm['nearest_listed_m'] > km * 1000).sum()}")
far = osm[osm["nearest_listed_m"] > 2000].sort_values("nearest_listed_m", ascending=False)
print("\\nFarthest examples:")
print(far[["name", "amenity", "healthcare", "nearest_listed_m"]].head(12).round(0).to_string(index=False))"""),
    md("""OSM's type tags are unreliable (health posts and health centres are often tagged "hospital"), so we classify the
far-away features by their **names**, and keep only those inside Rwanda."""),
    code("""adm0_osm = adm0.to_crs(osm.crs).geometry.iloc[0]
osm["in_rwanda"] = osm.within(adm0_osm)
osm["kind"] = osm["name"].map(data.osm_kind)
far_rw = osm[(osm["nearest_listed_m"] > 2000) & osm["in_rwanda"]]
print(f"OSM care features inside Rwanda: {osm['in_rwanda'].sum()} of {len(osm)}")
print(f"More than 2 km from any listed health centre/hospital, inside Rwanda: {len(far_rw)}")
print(far_rw["kind"].value_counts().to_string())
print("\\nFarthest named health centres:")
print(far_rw[far_rw["kind"] == "health centre"].sort_values("nearest_listed_m", ascending=False)
      [["name", "nearest_listed_m"]].head(10).round(0).to_string(index=False))"""),
    md("""**What this tells us:**
- About a hundred **health posts** in OSM aren't near any listed facility. That confirms the list's health post gap.
- About fifty features **named as health centres** are more than 2 km from any listed facility. They may be health
  centres built or relocated since the list was compiled (~2019), or locations that are wrong in one of the sources.
- So the master list likely **understates access** somewhat. How much it matters is tested in notebook 02 by
  recomputing travel times with these OSM health centres added (a sensitivity check)."""),
    md("""## 2. Travel friction: how slow is it to cross each square kilometre?

**Source:** the Malaria Atlas Project's 2020 accessibility surfaces (Weiss et al. 2020), 1 km grid. Each cell holds
the **minutes needed to cross one metre**, based on terrain, land cover and roads. Two versions:
- **Walking only:** the realistic case for many rural Rwandans.
- **Motorised:** best case, assuming a vehicle wherever there's a road.

Travel time to the nearest facility = the cheapest path across this grid (computed in notebook 02).
MAP also publishes its own travel-time-to-healthcare maps from the same surfaces. We'll use them to **validate** our
calculation."""),
    code("""friction_walk = data.read_grid(paths["friction_walking"])
friction_motor = data.read_grid(paths["friction_motorised"])
map_tt_walk = data.read_grid(paths["map_traveltime_walking"])
map_tt_motor = data.read_grid(paths["map_traveltime_motorised"])

for name, g in [("walking friction", friction_walk), ("motorised friction", friction_motor),
                ("MAP walking travel time", map_tt_walk), ("MAP motorised travel time", map_tt_motor)]:
    v = g.values[np.isfinite(g.values)]
    print(f"{name:26s} shape {g.shape} | missing {np.isnan(g.values).sum()} | min {v.min():.4g} | "
          f"median {np.median(v):.4g} | max {v.max():.4g}")
print("All four grids identical in position:", all(
    g.transform == friction_walk.transform and g.shape == friction_walk.shape
    for g in [friction_motor, map_tt_walk, map_tt_motor]))"""),
    md("""**Sanity check on units:** the most common walking friction is 0.012 minutes per metre, i.e. 1 km in 12 minutes,
or **5 km/h**: a normal walking pace. Slower cells (up to ~0.45 min/m) are steep or difficult terrain. Motorised
friction drops to ~0.0007 min/m on main roads (about 90 km/h)."""),
    code("""speeds = 60 / (1000 * friction_walk.values[np.isfinite(friction_walk.values)])  # km/h
print(f"Walking speed implied by friction: median {np.median(speeds):.1f} km/h, "
      f"5th percentile {np.percentile(speeds, 5):.1f} km/h, slowest {speeds.min():.2f} km/h")
road = 60 / (1000 * np.nanmin(friction_motor.values))
print(f"Fastest motorised speed: {road:.0f} km/h")"""),
    md("""## 3. Population on the travel grid

**Source:** WorldPop 2020, 1 km, adjusted to UN national totals (CC BY 4.0). 2020 is the closest WorldPop year to the
~2019 facility list.

The WorldPop grid is offset from MAP's grid by a fraction of a cell, so we split each WorldPop cell across the MAP
cells it overlaps (summing people). The national total must not change."""),
    code("""population = data.population_on_grid(paths["population"], friction_walk)
raw_total = data.raw_population_total(paths["population"])
print(f"WorldPop total: {raw_total:,.0f} | on MAP grid: {population.sum():,.0f} | "
      f"difference: {100 * (population.sum() - raw_total) / raw_total:+.4f}%")
print("People in cells with missing friction:", f"{population[np.isnan(friction_walk.values)].sum():,.0f}")"""),
    md("""## 4. Overview map"""),
    code("""adm2 = gpd.read_file(paths["adm2"])
fig, ax = plt.subplots(figsize=(8, 7))
extent = [friction_walk.transform.c, friction_walk.transform.c + friction_walk.transform.a * friction_walk.shape[1],
          friction_walk.transform.f + friction_walk.transform.e * friction_walk.shape[0], friction_walk.transform.f]
ax.imshow(np.log10(population + 1), extent=extent, cmap="Greys", alpha=0.55)
adm2.boundary.plot(ax=ax, color="#9a9a96", linewidth=0.5)
style = {"health_centre": ("#257de0", 10, "Health centre"), "hospital": ("#f47230", 40, "Hospital"),
         "health_post": ("#00b894", 10, "Health post")}
for level, (color, size, label) in style.items():
    d = facilities[facilities["level"] == level]
    ax.scatter(d["lon"], d["lat"], s=size, color=color, edgecolor="white", linewidth=0.4, label=f"{label} ({len(d)})")
ax.set_xlim(adm2.total_bounds[0] - 0.05, adm2.total_bounds[2] + 0.05)
ax.set_ylim(adm2.total_bounds[1] - 0.05, adm2.total_bounds[3] + 0.05)
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°)")
ax.set_title("Public health facilities in Rwanda (grey: population density)")
ax.legend(loc="lower left", frameon=False)
plt.tight_layout()
plt.show()"""),
    md("""## 5. Save clean inputs"""),
    code("""config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
facilities.drop(columns="geometry").to_csv(config.PROCESSED_DIR / "facilities.csv", index=False)
np.save(config.PROCESSED_DIR / "population_on_grid.npy", population.astype("float32"))
print("Saved facilities.csv and population_on_grid.npy")"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent / "01_data.ipynb"
nbf.write(nb, out)
print("wrote", out)
