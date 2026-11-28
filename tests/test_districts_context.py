"""Tests for district summaries and the context helpers (slope, EICV7 table parsing)."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import context, districts  # noqa: E402
from src.traveltime import cell_sizes_m  # noqa: E402

RES = 0.01
T = Affine(RES, 0, 0.0, 0, -RES, 0.0)  # 3x4 grid with its top-left corner at (0, 0)


def two_districts() -> gpd.GeoDataFrame:
    # West district covers columns 0-1, east covers columns 2-3, both all three rows.
    return gpd.GeoDataFrame({"name": ["West", "East"]},
                            geometry=[box(0.0, -0.03, 0.02, 0.0), box(0.02, -0.03, 0.04, 0.0)], crs=4326)


def test_district_grid_assigns_cells_by_centre():
    ids = districts.district_grid(two_districts(), (3, 4), T)
    assert ids.tolist() == [[0, 0, 1, 1]] * 3


def test_district_grid_marks_uncovered_cells():
    one = two_districts().iloc[[0]]
    ids = districts.district_grid(one, (3, 4), T)
    assert (ids[:, 2:] == districts.OUTSIDE).all()


def test_people_beyond_and_population():
    ids = np.array([[0, 0, 1, 1]])
    pop = np.array([[10.0, 20.0, 30.0, 40.0]])
    times = np.array([[10.0, 90.0, np.nan, 30.0]])  # NaN = unreachable, counts as beyond
    assert districts.population_by_district(pop, ids, 2).tolist() == [30.0, 70.0]
    assert districts.people_beyond(times, pop, ids, 2, 60).tolist() == [20.0, 30.0]


def test_people_beyond_ignores_cells_outside_districts():
    ids = np.array([[0, districts.OUTSIDE]])
    pop = np.array([[5.0, 100.0]])
    times = np.array([[120.0, 120.0]])
    assert districts.people_beyond(times, pop, ids, 1, 60).tolist() == [5.0]


def test_weighted_mean_skips_missing_values():
    ids = np.array([[0, 0, 0, 1]])
    pop = np.array([[1.0, 3.0, 50.0, 0.0]])
    values = np.array([[10.0, 20.0, np.nan, 5.0]])
    means = districts.weighted_mean(values, pop, ids, 2)
    assert means[0] == pytest.approx((10 * 1 + 20 * 3) / 4)
    assert np.isnan(means[1])  # no people -> no average


def test_slope_of_a_tilted_plane():
    # Elevation rises 10 m per cell going south: slope = atan(10 / cell height).
    elevation = np.repeat(np.arange(5)[:, None] * 10.0, 5, axis=1)
    slope = context.slope_degrees(elevation, T)
    _, height = cell_sizes_m(T, 5)
    assert slope[2, 2] == pytest.approx(np.degrees(np.arctan(10 / height)))
    assert context.slope_degrees(np.zeros((4, 4)), T).max() == 0


ANNEX_B_SAMPLE = """
 Rank   District           Porverty rate                Percentage points decrease
                           EICV5                EICV7
 30     Nyamagabe          67.6                 51.4    16.2
 14     Rwamagana          29.6                 23.8    5.7
        Rwanda             39.8                 27.4    12.4
"""


def test_parse_annex_b_needs_all_30_districts():
    with pytest.raises(ValueError, match="Expected 30"):
        context.parse_annex_b(ANNEX_B_SAMPLE)


def test_parse_annex_b_reads_rows_and_checks_decrease():
    names = [f"District{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(28)]  # Districtaa, Districtab, ...
    lines = [f" {i + 1}  {n}   40.0   30.0   10.0" for i, n in enumerate(names)]
    table, national = context.parse_annex_b(ANNEX_B_SAMPLE + "\n".join(lines))
    assert len(table) == 30
    row = table.set_index("district").loc["Rwamagana"]  # published decrease 5.7 vs 5.8 from the rates: rounding
    assert (row["poverty_2017_modelled"], row["poverty_2024"], row["poverty_rank_2024"]) == (29.6, 23.8, 14)
    assert national["poverty_2024"] == 27.4
    with pytest.raises(ValueError, match="disagrees"):
        context.parse_annex_b(ANNEX_B_SAMPLE.replace("51.4", "41.4") + "\n".join(lines))


def test_weighted_median():
    ids = np.array([[0, 0, 0, 1]])
    pop = np.array([[1.0, 1.0, 10.0, 0.0]])
    values = np.array([[5.0, 50.0, 20.0, 99.0]])
    assert districts.weighted_median(values, pop, ids, 0) == 20.0  # 10 of 12 people are at 20 min
    assert np.isnan(districts.weighted_median(values, pop, ids, 1))  # no residents
