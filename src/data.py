"""Load and tidy the raw datasets: facilities, the travel grid, and population on that grid."""

import re
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject

from src import config

# Master-list facility types grouped into the two levels of care we analyse.
HEALTH_CENTRE_TYPES = {"Health Centre"}
HOSPITAL_TYPES = {"District Hospital", "Provincial Hospital", "Referral Hospital", "National Referral Hospital"}
HEALTH_POST_TYPES = {"Health Post", "Secondary Health Post"}

# OSM tags that mean "a place you can get clinical care" (pharmacies, dentists, labs excluded).
OSM_CARE_AMENITY = {"hospital", "clinic", "doctors"}
OSM_CARE_HEALTHCARE = {"hospital", "clinic", "centre", "doctor"}


def load_facilities(path: Path) -> gpd.GeoDataFrame:
    """Rwanda rows of the WHO/KEMRI master list, with tidy column names and a `level` column.

    level: 'health_centre', 'hospital' or 'health_post'. Raises if a facility type isn't recognised,
    so a new category can't be silently dropped.
    """
    raw = gpd.read_file(f"zip://{path}")
    rw = raw[raw["Country"] == "Rwanda"].rename(columns={
        "Admin1": "province_code", "Facility n": "name", "Facility t": "type", "Ownership": "ownership",
        "Lat": "lat", "Long": "lon", "LL source": "location_source",
    })
    unknown = set(rw["type"]) - HEALTH_CENTRE_TYPES - HOSPITAL_TYPES - HEALTH_POST_TYPES
    if unknown:
        raise ValueError(f"Unrecognised facility types: {unknown}")
    rw["level"] = np.select(
        [rw["type"].isin(HEALTH_CENTRE_TYPES), rw["type"].isin(HOSPITAL_TYPES)],
        ["health_centre", "hospital"], default="health_post",
    )
    cols = ["name", "type", "level", "ownership", "province_code", "lat", "lon", "location_source", "geometry"]
    return rw[cols].reset_index(drop=True)


def load_osm_care(path: Path) -> gpd.GeoDataFrame:
    """OpenStreetMap features tagged as clinical care (used only to cross-check the master list)."""
    osm = gpd.read_file(f"zip://{path}!health_facilities.geojson")
    is_care = osm["amenity"].isin(OSM_CARE_AMENITY) | osm["healthcare"].isin(OSM_CARE_HEALTHCARE)
    care = osm[is_care].copy()
    care["geometry"] = care.to_crs(config.METRIC_CRS).geometry.representative_point().to_crs(osm.crs)
    return care[["name", "amenity", "healthcare", "geometry"]].reset_index(drop=True)


def osm_kind(name: object) -> str:
    """Guess what kind of facility an OSM feature is from its name (OSM's own type tags are unreliable here).

    Order matters: 'Health Post' must not be caught by the 'health' in 'Health Centre'.
    """
    n = name.lower() if isinstance(name, str) else ""
    if not n:
        return "unnamed"
    if re.search(r"\bpost\b|\bposte\b", n):
        return "health post"
    if re.search(r"centre|center|sant[eé]|\bcs\b", n):
        return "health centre"
    if re.search(r"hospital|h[oô]pital", n):
        return "hospital"
    if re.search(r"clinic|clinique|polyclin|dispens|cabinet|medical", n):
        return "clinic (likely private)"
    return "other name"


@dataclass
class Grid:
    """A raster grid: values plus where each cell sits on the Earth."""
    values: np.ndarray
    transform: Affine
    crs: object
    nodata: float | None

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape


def read_grid(path: Path) -> Grid:
    """Read band 1 of a GeoTIFF as float64, with nodata turned into NaN."""
    with rasterio.open(path) as src:
        values = src.read(1).astype("float64")
        if src.nodata is not None:
            values[values == src.nodata] = np.nan
        return Grid(values, src.transform, src.crs, src.nodata)


def population_on_grid(pop_path: Path, target: Grid) -> np.ndarray:
    """Sum WorldPop people into the cells of `target` (the friction grid).

    The two 1 km grids are offset by a fraction of a cell, so each WorldPop cell is split across the
    target cells it overlaps (`Resampling.sum`). Total population is preserved (checked in notebook 01).
    """
    with rasterio.open(pop_path) as src:
        source = src.read(1).astype("float64")
        source[source == src.nodata] = 0.0
        out = np.zeros(target.shape, dtype="float64")
        reproject(source=source, destination=out, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=target.transform, dst_crs=target.crs, resampling=Resampling.sum)
    return out


def raw_population_total(pop_path: Path) -> float:
    """Total people in the WorldPop file, for checking the regridding."""
    with rasterio.open(pop_path) as src:
        values = src.read(1).astype("float64")
        return float(values[values != src.nodata].sum())


def nearest_distance_m(points: gpd.GeoDataFrame, targets: gpd.GeoDataFrame) -> pd.Series:
    """Straight-line distance (metres) from each point to the nearest target, computed in UTM 35S."""
    joined = gpd.sjoin_nearest(points.to_crs(config.METRIC_CRS), targets.to_crs(config.METRIC_CRS)[["geometry"]],
                               how="left", distance_col="distance_m")
    return joined.groupby(level=0)["distance_m"].min()
