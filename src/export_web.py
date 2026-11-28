"""Export compact data files for the interactive explorer in docs/ (served as a static site).

Usage (from the repo root): python -m src.export_web

Writes to docs/data/:
- grid.json: grid shape, transform, cell sizes (metres) and the window that contains Rwanda.
- friction_walking.bin, friction_motorised.bin: float32 minutes per metre (NaN = no data), row-major.
- population.bin: float32 people per cell (only cells inside a district; 0 elsewhere).
- district_ids.bin: int8 district number per cell (-1 outside every district).
- facilities.json, osm_health_centres.json: facility points.
- placement.json: the greedy and farthest-first site sequences from notebook 04.
- districts.geojson: simplified district outlines. districts.json: per-district numbers from notebooks 02-04,
  plus the walking-time distribution of each district's residents (for the ridgeline chart).

The browser recomputes walking times itself (docs/js/engine.js); tests check that it agrees with Python.
"""

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from src import config, data, districts as dist, download
from src.traveltime import cell_sizes_m

WEB_DATA_DIR = config.ROOT / "docs" / "data"
RIDGE_STEP_MIN: float = 2.0  # the smoothed curve is evaluated every 2 minutes
RIDGE_MAX_MIN: float = 180.0  # the chart runs to 3 hours; the share beyond is reported separately
RIDGE_BANDWIDTH_MIN: float = 5.0
SIMPLIFY_DEG: float = 0.002  # ~200 m: plenty for a country-scale map


def ridgeline_density(times: np.ndarray, population: np.ndarray, district_ids: np.ndarray, n_districts: int,
                      step: float = RIDGE_STEP_MIN, max_minutes: float = RIDGE_MAX_MIN,
                      bandwidth: float = RIDGE_BANDWIDTH_MIN) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed distribution of each district's residents over walking time, for the ridgeline chart.

    Why smooth: on a 1 km grid walking times come in steps (0 min in a facility's own cell, ~12 min one cell away,
    ~17 min diagonally...), so a fine histogram is spiky for reasons that have nothing to do with access.
    A Gaussian kernel (`bandwidth` minutes), weighted by population, gives the shape without the grid artefact.
    The kernel is reflected at 0 so no weight leaks below 0 minutes.

    Returns (density, share_beyond): density has shape (n_districts, n_points) evaluated at 0, step, ..., max_minutes,
    in "share of residents per minute"; share_beyond is each district's share of residents beyond `max_minutes`.
    """
    xs = np.arange(0, max_minutes + step / 2, step)
    density = np.zeros((n_districts, len(xs)))
    share_beyond = np.zeros(n_districts)
    norm = 1 / (bandwidth * np.sqrt(2 * np.pi))
    for i in range(n_districts):
        mask = (district_ids == i) & (population > 0)
        t, w = times[mask], population[mask]
        total = w.sum()
        if total == 0:
            continue
        t = np.where(np.isfinite(t), t, np.inf)
        share_beyond[i] = w[t > max_minutes].sum() / total
        t, w = t[np.isfinite(t)], w[np.isfinite(t)]
        z1 = (xs[:, None] - t[None, :]) / bandwidth
        z2 = (xs[:, None] + t[None, :]) / bandwidth  # reflection at 0
        density[i] = (norm * (np.exp(-0.5 * z1**2) + np.exp(-0.5 * z2**2)) * w[None, :]).sum(axis=1) / total
    return density, share_beyond


def _round(values, digits: int = 1) -> list:
    return [None if not np.isfinite(v) else round(float(v), digits) for v in values]


def export() -> None:
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = download.fetch_all()
    walk = data.read_grid(paths["friction_walking"])
    motor = data.read_grid(paths["friction_motorised"])
    adm2 = gpd.read_file(paths["adm2"])
    ids = dist.district_grid(adm2, walk.shape, walk.transform)
    n = len(adm2)
    population = np.where(ids >= 0, np.load(config.PROCESSED_DIR / "population_on_grid.npy"), 0.0)
    rows, cols = np.nonzero(ids >= 0)
    width, height = cell_sizes_m(walk.transform, walk.shape[0])

    grid_meta = {
        "rows": walk.shape[0], "cols": walk.shape[1],
        "transform": {"a": walk.transform.a, "c": walk.transform.c, "e": walk.transform.e, "f": walk.transform.f},
        "cellWidthM": [float(w) for w in width], "cellHeightM": float(height),
        "window": {"row0": int(rows.min()), "row1": int(rows.max()) + 1, "col0": int(cols.min()), "col1": int(cols.max()) + 1},
    }
    (WEB_DATA_DIR / "grid.json").write_text(json.dumps(grid_meta))
    walk.values.astype("<f4").tofile(WEB_DATA_DIR / "friction_walking.bin")
    motor.values.astype("<f4").tofile(WEB_DATA_DIR / "friction_motorised.bin")
    population.astype("<f4").tofile(WEB_DATA_DIR / "population.bin")
    ids.astype("int8").tofile(WEB_DATA_DIR / "district_ids.bin")

    facilities = pd.read_csv(config.PROCESSED_DIR / "facilities.csv")
    care = facilities[facilities["level"].isin(["health_centre", "hospital"])]
    (WEB_DATA_DIR / "facilities.json").write_text(json.dumps(
        [{"name": r.name, "level": r.level, "lon": round(r.lon, 5), "lat": round(r.lat, 5)} for r in care.itertuples()]))
    osm = pd.read_csv(config.PROCESSED_DIR / "osm_health_centres_added.csv")
    (WEB_DATA_DIR / "osm_health_centres.json").write_text(json.dumps(
        [{"name": r.name, "lon": round(r.lon, 5), "lat": round(r.lat, 5)} for r in osm.itertuples()]))

    sites = pd.read_csv(config.PROCESSED_DIR / "placement_sites.csv")
    (WEB_DATA_DIR / "placement.json").write_text(json.dumps({
        s: g.sort_values("order")[["lon", "lat", "district", "people_brought_within_1h_cumulative",
                                   "average_walk_min_after"]].to_dict(orient="records")
        for s, g in sites.groupby("strategy")}))

    table = pd.read_csv(config.PROCESSED_DIR / "district_access.csv").set_index("district")
    walk_care = np.load(config.PROCESSED_DIR / "traveltime_walking_care.npy").astype("float64")
    cell_km2 = width[:, None] * height / 1e6 * np.ones(walk.shape)
    area_beyond_60 = dist.sum_by_district(np.where(walk_care > 60, cell_km2, 0.0), ids, n)
    walk_hosp = np.load(config.PROCESSED_DIR / "traveltime_walking_hospital.npy").astype("float64")
    motor_hosp = np.load(config.PROCESSED_DIR / "traveltime_motorised_hospital.npy").astype("float64")
    hosp_walk_120 = dist.people_beyond(walk_hosp, population, ids, n, 120)
    hosp_motor_120 = dist.people_beyond(motor_hosp, population, ids, n, 120)
    ridges, beyond_max = ridgeline_density(walk_care, population, ids, n)
    median_walk = [float(dist.weighted_median(walk_care, population, ids, i)) for i in range(n)]

    records = []
    for i, name in enumerate(adm2["shapeName"]):
        row = table.loc[name]
        records.append({
            "id": i, "district": name, "province": row["province"],
            "population": round(float(row["population"])),
            "beyond30": round(float(row["beyond_30"])), "beyond60": round(float(row["beyond_60"])),
            "beyond120": round(float(row["beyond_120"])),
            "share60": round(float(row["share_beyond_60"]), 4), "share60Osm": round(float(row["share_beyond_60_osm"]), 4),
            "areaBeyond60Km2": round(float(area_beyond_60[i]), 1), "areaKm2": round(float(row["area_km2"]), 1),
            "meanWalkMin": round(float(row["mean_walk_min"]), 1), "medianWalkMin": round(median_walk[i], 1),
            "shareBeyondRidgeMax": round(float(beyond_max[i]), 4),
            "hospWalkBeyond120": round(float(hosp_walk_120[i])), "hospMotorBeyond120": round(float(hosp_motor_120[i])),
            "healthCentres": int(row["health_centres"]), "hospitals": int(row["hospitals"]),
            "poverty2024": float(row["poverty_2024"]),
            "ridge": _round(ridges[i], 5),
        })
    (WEB_DATA_DIR / "districts.json").write_text(json.dumps(
        {"ridgeStepMin": RIDGE_STEP_MIN, "ridgeMaxMin": RIDGE_MAX_MIN, "ridgeBandwidthMin": RIDGE_BANDWIDTH_MIN,
         "districts": records}))

    outlines = adm2[["shapeName", "geometry"]].rename(columns={"shapeName": "district"}).copy()
    outlines["id"] = range(n)
    outlines["geometry"] = outlines.geometry.simplify(SIMPLIFY_DEG, preserve_topology=True)
    (WEB_DATA_DIR / "districts.geojson").write_text(outlines.to_json(drop_id=True, to_wgs84=True))

    sizes = {p.name: p.stat().st_size for p in sorted(WEB_DATA_DIR.iterdir())}
    print(f"Wrote {len(sizes)} files to {WEB_DATA_DIR.relative_to(config.ROOT)} "
          f"({sum(sizes.values()) / 1e6:.2f} MB): " + ", ".join(f"{k} {v / 1e3:.0f} kB" for k, v in sizes.items()))


if __name__ == "__main__":
    export()
