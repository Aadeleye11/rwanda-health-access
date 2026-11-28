"""Builds notebooks/03_districts.ipynb. Usage (from the repo root): python notebooks/build_03.py"""
from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# 03 · Who is far from care? District by district

**Questions for this notebook:**
1. Which districts have the most people far from a health centre or hospital, both as a **share** of residents
   and as a **number** of people? The two rankings answer different questions: share asks where access is worst,
   and number asks where most of the affected people live.
2. Does poor access go together with **steep terrain**, **poverty** or **remoteness** from Kigali?

It uses the travel-time grids from notebook 02. **Main measure: walking time to the nearest health centre or
hospital, with 1 hour as the threshold.** Health centres are the first point of care and are meant to be reached
on foot."""),
    code("""import sys
from pathlib import Path

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from src import config, context, data, download, districts as dist, traveltime as tt

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"
pd.set_option("display.width", 140)

paths = download.fetch_all()
grid = data.read_grid(paths["friction_walking"])
population = np.load(config.PROCESSED_DIR / "population_on_grid.npy").astype("float64")
times = {name: np.load(config.PROCESSED_DIR / f"traveltime_{name}.npy").astype("float64")
         for name in ["walking_care", "walking_care_plus", "walking_hospital", "motorised_care", "motorised_hospital"]}
facilities = pd.read_csv(config.PROCESSED_DIR / "facilities.csv")
adm1 = gpd.read_file(paths["adm1"])
adm2 = gpd.read_file(paths["adm2"])[["shapeName", "geometry"]].rename(columns={"shapeName": "district"})
print(f"{len(adm2)} districts; travel-time grids: {list(times)}")"""),
    md("""## 1. Putting every 1 km cell into a district

Each cell goes to the district that contains its centre. That's simple and loses almost nothing at 1 km: the check
below compares the population counted in districts with the "inside Rwanda" population from notebook 02 (which
used the country outline, so a few border cells fall differently).

Districts' provinces come from the province boundaries (geoBoundaries ADM2 has no province column)."""),
    code("""points = adm2.copy()
points["geometry"] = adm2.to_crs(config.METRIC_CRS).representative_point().to_crs(4326)
adm2["province"] = gpd.sjoin(points, adm1[["shapeName", "geometry"]], predicate="within")["shapeName"]
adm2["province"] = adm2["province"].str.replace(" Province", "")

ids = dist.district_grid(adm2, grid.shape, grid.transform)
n = len(adm2)
inside = np.load(config.PROCESSED_DIR / "inside_rwanda.npy")
adm2["population"] = dist.population_by_district(population, ids, n)
print(f"People in districts: {adm2['population'].sum():,.0f} | inside Rwanda (notebook 02): {population[inside].sum():,.0f}")
print(adm2.groupby("province")["district"].count().to_string())"""),
    md("""## 2. People far from care, per district

For every district: people beyond 30 min, 1 hour and 2 hours' walk from the nearest health centre or hospital,
and the population-weighted average walking time (the time the average resident needs). The OpenStreetMap
sensitivity version (official list + 56 OSM health centres, notebook 02) gives a range for the 1-hour figure."""),
    code("""for th in config.THRESHOLDS_MIN:
    adm2[f"beyond_{th}"] = dist.people_beyond(times["walking_care"], population, ids, n, th)
adm2["share_beyond_60"] = adm2["beyond_60"] / adm2["population"]
adm2["share_beyond_60_osm"] = dist.people_beyond(times["walking_care_plus"], population, ids, n, 60) / adm2["population"]
adm2["mean_walk_min"] = dist.weighted_mean(times["walking_care"], population, ids, n)

# Facilities per district (point in polygon).
fac = gpd.GeoDataFrame(facilities, geometry=gpd.points_from_xy(facilities.lon, facilities.lat), crs=4326)
fac = gpd.sjoin(fac, adm2[["district", "geometry"]], predicate="within")
counts = fac.pivot_table(index="district", columns="level", values="name", aggfunc="count", fill_value=0)
adm2["health_centres"] = adm2["district"].map(counts["health_centre"]).fillna(0).astype(int)
adm2["hospitals"] = adm2["district"].map(counts["hospital"]).fillna(0).astype(int)
adm2["area_km2"] = adm2.to_crs(config.METRIC_CRS).area / 1e6
adm2["people_per_hc"] = adm2["population"] / adm2["health_centres"]

print(f"Check: people beyond 1 hour, summed over districts = {adm2['beyond_60'].sum():,.0f} "
      f"(notebook 02, whole country: 1,465,470)")
print(f"Facilities placed in a district: {len(fac)} of {len(facilities)}")"""),
    md("""### Ranking: share vs number of people

Sorted by the **share** of residents more than 1 hour's walk from care. The last column ranks by the **number**
of such people (1 = most)."""),
    code("""table = adm2.assign(rank_by_number=adm2["beyond_60"].rank(ascending=False).astype(int))
cols = ["district", "province", "population", "beyond_60", "share_beyond_60", "share_beyond_60_osm",
        "mean_walk_min", "health_centres", "people_per_hc", "rank_by_number"]
ranked = table.sort_values("share_beyond_60", ascending=False)[cols].reset_index(drop=True)
ranked.index += 1
ranked.style.format({"population": "{:,.0f}", "beyond_60": "{:,.0f}", "share_beyond_60": "{:.1%}",
                     "share_beyond_60_osm": "{:.1%}", "mean_walk_min": "{:.0f}", "people_per_hc": "{:,.0f}"})"""),
    code("""top_share = set(ranked.head(5)["district"])
top_number = set(ranked.sort_values("beyond_60", ascending=False).head(5)["district"])
top5_number_people = ranked.sort_values("beyond_60", ascending=False).head(5)["beyond_60"].sum()
print("Top 5 by share :", ", ".join(ranked.head(5)["district"]))
print("Top 5 by number:", ", ".join(ranked.sort_values("beyond_60", ascending=False).head(5)["district"]))
print(f"In both lists  : {', '.join(sorted(top_share & top_number)) or 'none'}")
print(f"The top 5 districts by number hold {top5_number_people:,.0f} of the {adm2['beyond_60'].sum():,.0f} people "
      f"beyond 1 hour ({top5_number_people / adm2['beyond_60'].sum():.0%}).")

by_province = adm2.groupby("province")[["population", "beyond_60"]].sum()
by_province["share of population"] = by_province["population"] / by_province["population"].sum()
by_province["share of people beyond 1 hour"] = by_province["beyond_60"] / by_province["beyond_60"].sum()
by_province["share of residents beyond 1 hour"] = by_province["beyond_60"] / by_province["population"]
by_province.style.format({"population": "{:,.0f}", "beyond_60": "{:,.0f}", "share of population": "{:.0%}",
                          "share of people beyond 1 hour": "{:.0%}", "share of residents beyond 1 hour": "{:.1%}"})"""),
    md("""**Reading this:** the same five districts top both rankings, and all five are in **Eastern Province**. Together
they hold about half of everyone more than 1 hour's walk from care, and Eastern Province as a whole holds a far
larger share of these people than of the population. Kigali's three districts have almost no one beyond 1 hour.

So "where are the people far from care?" has a fairly simple first answer: mostly in the east."""),
    md("""### Figure: share of residents beyond 1 hour's walk, by district

Each district shows the official-list value (filled dot) and the value after adding the OpenStreetMap health centres
(hollow dot). The line between them is how much the answer depends on which facility list is right."""),
    code("""order = adm2.sort_values("share_beyond_60")
y = np.arange(len(order))
fig, ax = plt.subplots(figsize=(7.5, 8.5))
ax.hlines(y, order["share_beyond_60_osm"] * 100, order["share_beyond_60"] * 100, color="#c2c2c2", lw=1.5, zorder=1)
ax.scatter(order["share_beyond_60"] * 100, y, s=42, color=BLUE, zorder=3, label="Official facility list (2019)")
ax.scatter(order["share_beyond_60_osm"] * 100, y, s=42, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=2,
           label="+ 56 health centres found only in OpenStreetMap")
ax.set_yticks(y, [f"{d}  ({p})" for d, p in zip(order["district"], order["province"])], fontsize=9)
ax.set_xlabel("Residents more than 1 hour's walk from a health centre or hospital (%)")
ax.set_xlim(0, None); ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("Share of each district's residents beyond 1 hour's walk from care", loc="left", fontsize=12, color=INK)
fig.savefig(config.FIGURES_DIR / "district_share_beyond_1h.png")
plt.show()"""),
    md("""**Reading this:** the facility list matters most where the gap between the two dots is long, notably
Nyagatare, Kayonza, Muhanga and Rusizi. If the OpenStreetMap health centres there are real and open, those districts
are better served than the official list suggests. The **ranking** barely changes: the eastern districts stay at the
top either way."""),
    md("""### Figure: where are they? Share vs number, on the map

Left: the share of residents beyond 1 hour (where access is worst). Right: the number of people beyond 1 hour (where
most of them live). Each map uses its own one-colour scale, binned so that districts can be compared by eye."""),
    code("""def choropleth(ax, values, bins, colors, labels, title):
    cmap, norm = ListedColormap(colors), BoundaryNorm(bins, len(colors))
    adm2.assign(v=values).plot(column="v", ax=ax, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.8)
    ax.set_title(title, fontsize=11, color=INK); ax.set_axis_off()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(colors), fontsize=8,
              handlelength=1.2, columnspacing=1.0)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
choropleth(axes[0], adm2["share_beyond_60"] * 100, [0, 5, 10, 20, 30, 100],
           ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
           ["under 5%", "5-10%", "10-20%", "20-30%", "30% or more"], "Share of residents beyond 1 hour")
choropleth(axes[1], adm2["beyond_60"] / 1000, [0, 25, 50, 75, 100, 1000],
           ["#fde3d3", "#fbbf9c", "#f7955f", "#e0621f", "#a8410e"],
           ["under 25k", "25-50k", "50-75k", "75-100k", "100k or more"], "Number of people beyond 1 hour")
fig.suptitle("Walking more than 1 hour to a health centre or hospital, by district (official list)", fontsize=13, y=0.98)
fig.savefig(config.FIGURES_DIR / "district_maps_beyond_1h.png")
plt.show()"""),
    md("""## 3. Hospitals: worst case and best case by district

As in notebook 02: **worst case** = everyone walks, **best case** = everyone has a vehicle. The share of residents
more than 2 hours from a hospital in each case."""),
    code("""adm2["hosp_beyond_120_walk"] = dist.people_beyond(times["walking_hospital"], population, ids, n, 120) / adm2["population"]
adm2["hosp_beyond_120_motor"] = dist.people_beyond(times["motorised_hospital"], population, ids, n, 120) / adm2["population"]
adm2["hosp_beyond_60_motor"] = dist.people_beyond(times["motorised_hospital"], population, ids, n, 60) / adm2["population"]
hosp = adm2.sort_values("hosp_beyond_120_walk", ascending=False)[
    ["district", "province", "hospitals", "hosp_beyond_120_walk", "hosp_beyond_120_motor", "hosp_beyond_60_motor"]]
print(f"Worst case: districts where most residents are more than 2 hours' walk from a hospital: "
      f"{(adm2['hosp_beyond_120_walk'] > 0.5).sum()} of {n}")
print(f"Best case: highest share of residents more than 1 hour's drive from a hospital, in any district: "
      f"{adm2['hosp_beyond_60_motor'].max():.1%}")
hosp.reset_index(drop=True).style.format({c: "{:.1%}" for c in hosp.columns if c.startswith("hosp_beyond")})"""),
    md("""**Reading this:** the gap between the two cases is the story. On foot, in 11 of the 30 districts most residents
are more than 2 hours from a hospital. With a vehicle, almost everyone is within an hour. So hospital access in Rwanda is mainly a question of
**transport** (ambulances, referral transport, cost of a moto-taxi), not of where hospitals are. The three
worst districts on foot are again eastern (Nyagatare, Kirehe, Bugesera), each with a single hospital in the list."""),
    md("""## 4. Does poor access go with terrain, poverty or remoteness?

Three district characteristics, each chosen because there is a plausible reason it could matter:

| Measure | Source | Why it might matter |
|---|---|---|
| **Terrain:** average slope where people live (degrees) | Copernicus DEM, 90 m | Steep hills slow walking and make facilities harder to site |
| **Poverty:** % of residents below the poverty line, 2024 | NISR EICV7 Poverty Profile, Annex B | Poorer areas may have been served later or less |
| **Remoteness:** average drive time to central Kigali (minutes) | our engine, motorised friction | Distance from the capital and its road network |

**Why slope is computed at 90 m, then averaged:** averaging elevation to 1 km first would flatten Rwanda's hills
(a 1 km cell can contain a whole valley side). All three measures are **population-weighted**: they describe where
people actually live, not empty forest or lake.

**Is terrain already built into the walking times?** If MAP's walking friction were mostly slope, a terrain link
would be circular. We check directly: across populated cells, how strongly does walking friction track slope?"""),
    code("""dem_tiles = [p for k, p in paths.items() if k.startswith("dem_")]
elevation, slope = context.terrain_on_grid(dem_tiles, grid)
populated = (ids >= 0) & (population > 0)
rho_cells = spearmanr(grid.values[populated], slope[populated]).statistic
print(f"Populated cells: {populated.sum():,} | slope median {np.median(slope[populated]):.1f} deg, "
      f"90th percentile {np.percentile(slope[populated], 90):.1f} deg")
print(f"Spearman correlation, walking friction vs slope (populated cells): {rho_cells:.2f}")"""),
    md("""**Reading this:** in populated cells, MAP's walking friction is essentially unrelated to slope (correlation near
zero). So a link between terrain and access, if we find one, would **not** be built into the walking times by
construction."""),
    code("""graph_motor = tt.build_graph(data.read_grid(paths["friction_motorised"]).values, grid.transform)
kigali_cell = tt.cells_of([config.KIGALI_CENTRE_LONLAT[0]], [config.KIGALI_CENTRE_LONLAT[1]], grid.transform, grid.shape)
to_kigali = tt.travel_time(graph_motor, kigali_cell, grid.shape)

poverty, national = context.parse_annex_b(context.pdf_page_text(paths["eicv7_poverty_profile"], context.EICV7_ANNEX_B_PAGE))
adm2["slope_deg"] = dist.weighted_mean(slope, population, ids, n)
adm2["elevation_m"] = dist.weighted_mean(elevation, population, ids, n)
adm2["drive_to_kigali_min"] = dist.weighted_mean(to_kigali, population, ids, n)
adm2 = adm2.merge(poverty, on="district", how="left", validate="1:1")
assert adm2["poverty_2024"].notna().all(), "a district name didn't match the EICV7 table"
print(f"EICV7 national poverty rate (from the table): {national['poverty_2024']}% in 2024, "
      f"{national['poverty_2017_modelled']}% in 2017 (modelled)")
adm2[["district", "slope_deg", "elevation_m", "drive_to_kigali_min", "poverty_2024"]].describe().round(1)"""),
    md("""### Correlations (Spearman, 30 districts)

**Why Spearman:** it compares *rankings* (is a hillier district usually a worse-served one?), so one extreme district
can't dominate it the way it can a straight-line (Pearson) correlation. **Why also without Kigali:** Kigali's three
districts are urban, rich, close to everything and very well served, so they alone can create a correlation across
the country. Repeating the test on the 27 other districts shows whether the pattern holds outside the capital.

With only 30 (or 27) districts, correlations are imprecise; the p-values are shown for that reason, not as proof."""),
    code("""context_vars = {"slope_deg": "Average slope (degrees)", "poverty_2024": "Poverty rate 2024 (%)",
                "drive_to_kigali_min": "Drive time to Kigali (min)"}
not_kigali = adm2["province"] != "City of Kigali"
rows = []
for var, label in context_vars.items():
    for subset, mask in [("all 30 districts", adm2.index == adm2.index), ("27, without Kigali", not_kigali)]:
        r = spearmanr(adm2.loc[mask, var], adm2.loc[mask, "share_beyond_60"])
        rows.append({"measure": label, "districts": subset, "spearman_rho": r.statistic, "p_value": r.pvalue})
corr = pd.DataFrame(rows)
# Robustness: the 2017 (modelled) poverty rate is closer in time to the 2019 facility list.
r17 = spearmanr(adm2["poverty_2017_modelled"], adm2["share_beyond_60"])
print(f"Robustness: poverty 2017 (modelled) vs share beyond 1 hour, all 30: rho = {r17.statistic:.2f}, p = {r17.pvalue:.3f}")
corr.round(3)"""),
    code("""fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
for ax, (var, label) in zip(axes, context_vars.items()):
    k = adm2[~not_kigali]; o = adm2[not_kigali]
    ax.scatter(o[var], o["share_beyond_60"] * 100, s=40, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
    ax.scatter(k[var], k["share_beyond_60"] * 100, s=40, facecolor="white", edgecolor=GREY, lw=1.5, zorder=3)
    for _, r in adm2.nlargest(3, "share_beyond_60").iterrows():
        ax.annotate(r["district"], (r[var], r["share_beyond_60"] * 100), xytext=(5, 3), textcoords="offset points",
                    fontsize=8, color="#666666")
    rho_all = corr.query("measure == @label and districts == 'all 30 districts'")["spearman_rho"].iloc[0]
    rho_27 = corr.query("measure == @label and districts == '27, without Kigali'")["spearman_rho"].iloc[0]
    ax.set_title(f"{label}\\nrho = {rho_all:.2f} (all 30), {rho_27:.2f} (without Kigali)", fontsize=10, color=INK)
    ax.set_xlabel(label)
axes[0].set_ylabel("Residents beyond 1 hour's walk (%)")
handles = [Line2D([], [], marker="o", ls="", color=BLUE, markersize=7, label="District"),
           Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=GREY, markersize=7,
                  label="Kigali district (Gasabo, Kicukiro, Nyarugenge)")]
fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), fontsize=9)
fig.suptitle("Share of residents beyond 1 hour's walk from care vs three district characteristics", fontsize=12, y=1.03)
fig.savefig(config.FIGURES_DIR / "district_context_scatter.png")
plt.show()"""),
    md("""**Reading this:** none of the three characteristics is a strong or reliable link with poor access.
- **Terrain** points the *opposite* way to the hypothesis: the worst-served districts (the eastern ones) are among
  the flattest. The link is weak and not statistically clear either way.
- **Poverty** and **remoteness** show a weak positive link across all 30 districts, but it almost disappears
  without Kigali. Most of it reflects Kigali being rich, central *and* well served, not a pattern across the
  rest of the country. The 2017 (modelled) poverty rate, closer in time to the facility list, gives a similar result.

**What this does *not* show:** these are district averages (an "ecological" comparison). A district can be poor on
average while its poorest households live next to a health centre, or the reverse. And 30 districts is a small
sample: a real but modest link could be missed."""),
    md("""### Exploratory: what do the five eastern districts have in common?

**This was not planned in advance.** It was suggested by the ranking above, so treat it as a lead, not a finding.
The eastern districts are flatter, but they are also **more thinly populated**.

**How density is measured:** people per km² of *inhabited* land (1 km cells where WorldPop counts anyone). Using the
district's total area would make districts with lakes or national parks (Lake Kivu, Akagera) look sparser than the
places people actually live. The total-area version is printed too, for comparison. If health centres were spread
roughly in proportion to *people*, each centre in a sparse district would cover a larger *area*, and its residents
would walk farther. Two checks:
- Does access track **population density** (people per km²)?
- Does access track **people per health centre**? If centres were spread by population, it shouldn't much."""),
    code("""width, height = tt.cell_sizes_m(grid.transform, grid.shape[0])
cell_km2 = np.broadcast_to(width[:, None] * height / 1e6, grid.shape)
adm2["inhabited_km2"] = dist.sum_by_district(np.where(population > 0, cell_km2, 0.0), ids, n)
adm2["density_per_km2"] = adm2["population"] / adm2["inhabited_km2"]
adm2["density_total_area"] = adm2["population"] / adm2["area_km2"]
adm2["km2_per_hc"] = adm2["area_km2"] / adm2["health_centres"]
for var, label in [("density_per_km2", "density (inhabited land)"), ("density_total_area", "density (total area)"),
                   ("people_per_hc", "people per health centre"),
                   ("km2_per_hc", "area per health centre")]:
    r_all = spearmanr(adm2[var], adm2["share_beyond_60"])
    r_27 = spearmanr(adm2.loc[not_kigali, var], adm2.loc[not_kigali, "share_beyond_60"])
    print(f"{label:25s} vs share beyond 1 hour: rho = {r_all.statistic:5.2f} (p = {r_all.pvalue:.3f}) all 30 | "
          f"{r_27.statistic:5.2f} (p = {r_27.pvalue:.3f}) without Kigali")

fig, ax = plt.subplots(figsize=(7, 4.6))
k, o = adm2[~not_kigali], adm2[not_kigali]
ax.scatter(o["density_per_km2"], o["share_beyond_60"] * 100, s=40, color=BLUE, edgecolor="white", lw=0.8, zorder=3,
           label="District")
ax.scatter(k["density_per_km2"], k["share_beyond_60"] * 100, s=40, facecolor="white", edgecolor=GREY, lw=1.5,
           zorder=3, label="Kigali district")
offsets = {"Kayonza": (6, -11)}  # Bugesera and Kayonza sit almost on top of each other
for _, r in adm2.nlargest(5, "share_beyond_60").iterrows():
    ax.annotate(r["district"], (r["density_per_km2"], r["share_beyond_60"] * 100),
                xytext=offsets.get(r["district"], (5, 3)), textcoords="offset points", fontsize=8, color="#666666")
ax.set_xscale("log")
ax.set_xticks([300, 500, 1000, 2000, 3000], ["300", "500", "1,000", "2,000", "3,000"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("People per km² of inhabited land (log scale)")
ax.set_ylabel("Residents beyond 1 hour's walk (%)")
ax.legend(fontsize=9, loc="upper right")
ax.set_title("Thinly populated districts have more people far from care (exploratory)", loc="left", fontsize=11,
             color=INK)
fig.savefig(config.FIGURES_DIR / "district_density_scatter.png")
plt.show()"""),
    md("""**Reading this:** population density is the strongest link we found, and it holds without Kigali: the
sparser the district, the larger the share of residents far from care. People per health centre is only weakly
linked. Area per health centre tracks access closely, but that is close to the definition (fewer centres per km²
means a longer walk), so it isn't an explanation by itself.

Together this fits the idea that health centres were spread more by **population** than by **distance**, which
leaves sparse rural areas with long walks. But this notebook can't show *why* centres are where they are. That
would need the Ministry of Health's planning rules (TODO: find the official catchment norms before claiming
anything about them). It also points to the next step: in sparse districts, a new centre reaches fewer people
but saves each of them a lot of walking, which is exactly the trade-off the placement step (notebook 04) has to
handle."""),
    md("""## 5. Checkpoint 2: key numbers

Printed here so the README can quote them directly."""),
    code("""east = by_province.loc["Eastern"]
worst = ranked.iloc[0]
print(f"People more than 1 hour's walk from a health centre or hospital: {adm2['beyond_60'].sum():,.0f}")
print(f"Eastern Province: {east['share of population']:.0%} of the population, "
      f"{east['share of people beyond 1 hour']:.0%} of the people beyond 1 hour")
print(f"Worst district by share: {worst['district']}, {worst['share_beyond_60']:.1%} of residents "
      f"({worst['beyond_60']:,.0f} people); with OSM health centres {worst['share_beyond_60_osm']:.1%}")
print(f"Kigali's three districts: {adm2.loc[~not_kigali, 'beyond_60'].sum():,.0f} people beyond 1 hour")"""),
    md("""## 6. Save the district table

Used by the README and the interactive explorer."""),
    code("""out = adm2.drop(columns="geometry")
out.to_csv(config.PROCESSED_DIR / "district_access.csv", index=False)
print(f"Saved district_access.csv: {out.shape[0]} districts x {out.shape[1]} columns")"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent / "03_districts.ipynb"
nbf.write(nb, out)
print("wrote", out)
