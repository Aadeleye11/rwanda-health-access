"""Summarise 1 km grids by district: people beyond a travel time, and population-weighted averages.

Every cell is assigned to the district that contains its centre. Sums use np.bincount, which adds up the values
of all cells sharing a district number in one step.
"""

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import rasterize

OUTSIDE: int = -1


def district_grid(districts: gpd.GeoDataFrame, shape: tuple[int, int], transform: Affine) -> np.ndarray:
    """Grid of district numbers (row position in `districts`), OUTSIDE (-1) where no district covers a cell centre."""
    shapes = ((geom, i) for i, geom in enumerate(districts.geometry))
    return rasterize(shapes, out_shape=shape, transform=transform, fill=OUTSIDE, dtype="int32")


def sum_by_district(values: np.ndarray, district_ids: np.ndarray, n_districts: int) -> np.ndarray:
    """Sum of a grid's values over the cells of each district (cells outside every district are ignored)."""
    inside = district_ids >= 0
    return np.bincount(district_ids[inside], weights=values[inside], minlength=n_districts)


def population_by_district(population: np.ndarray, district_ids: np.ndarray, n_districts: int) -> np.ndarray:
    """Total people in each district."""
    return sum_by_district(population, district_ids, n_districts)


def people_beyond(times: np.ndarray, population: np.ndarray, district_ids: np.ndarray, n_districts: int,
                  minutes: float) -> np.ndarray:
    """People in each district living more than `minutes` from care (unreachable cells count as beyond)."""
    beyond = ~(times <= minutes)  # NaN/inf compare as False, so they count as beyond
    return sum_by_district(np.where(beyond, population, 0.0), district_ids, n_districts)


def weighted_mean(values: np.ndarray, population: np.ndarray, district_ids: np.ndarray, n_districts: int) -> np.ndarray:
    """Population-weighted mean of `values` in each district: what the average resident experiences.

    Cells with a missing value are skipped (their people are left out of that district's average).
    """
    ok = np.isfinite(values)
    weights = np.where(ok, population, 0.0)
    total = sum_by_district(weights, district_ids, n_districts)
    weighted = sum_by_district(np.where(ok, values, 0.0) * weights, district_ids, n_districts)
    with np.errstate(invalid="ignore", divide="ignore"):
        return weighted / total


def weighted_median(values: np.ndarray, population: np.ndarray, district_ids: np.ndarray, district: int) -> float:
    """Population-weighted median of `values` in one district: half its residents are below, half above."""
    mask = (district_ids == district) & (population > 0) & np.isfinite(values)
    v, w = values[mask], population[mask]
    if w.sum() == 0:
        return float("nan")
    order = np.argsort(v)
    cum = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cum, cum[-1] / 2)])
