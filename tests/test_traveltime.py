"""Tests for the travel-time engine on tiny grids where the answer can be worked out by hand."""

import sys
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import traveltime as tt  # noqa: E402

RES = 0.01  # degrees per cell
EQUATOR = Affine(RES, 0, 0.0, 0, -RES, 0.005)  # one-row-high band centred on the equator for row 0


def grid_transform(top_lat: float = 0.0) -> Affine:
    return Affine(RES, 0, 0.0, 0, -RES, top_lat)


def test_straight_line_on_uniform_friction():
    friction = np.full((1, 5), 0.012)  # 5 km/h
    graph = tt.build_graph(friction, EQUATOR)
    times = tt.travel_time(graph, [0], (1, 5)).ravel()
    width = tt.cell_sizes_m(EQUATOR, 1)[0][0]
    assert times[0] == 0
    assert times == pytest.approx([k * 0.012 * width for k in range(5)])


def test_diagonal_step_uses_pythagoras():
    friction = np.full((2, 2), 0.01)
    t = grid_transform(0.0)
    width, height = tt.cell_sizes_m(t, 2)
    times = tt.travel_time(tt.build_graph(friction, t), [0], (2, 2))
    expected = 0.01 * np.sqrt(((width[0] + width[1]) / 2) ** 2 + height**2)
    assert times[1, 1] == pytest.approx(expected)


def test_cost_is_mean_of_the_two_cells():
    friction = np.array([[0.01, 0.03]])
    times = tt.travel_time(tt.build_graph(friction, EQUATOR), [0], (1, 2)).ravel()
    width = tt.cell_sizes_m(EQUATOR, 1)[0][0]
    assert times[1] == pytest.approx(0.02 * width)


def test_route_goes_around_a_slow_barrier():
    # Middle column is very slow except the bottom cell: the fastest route detours through the gap.
    friction = np.full((3, 3), 0.01)
    friction[0:2, 1] = 10.0
    t = grid_transform(0.0)
    times = tt.travel_time(tt.build_graph(friction, t), [0], (3, 3))
    direct_cost = (0.01 + 10.0) / 2 * tt.cell_sizes_m(t, 3)[0][0] * 2  # straight through the barrier
    assert times[0, 2] < direct_cost


def test_nearest_of_several_sources_and_missing_cells():
    friction = np.full((1, 7), 0.01)
    friction[0, 6] = np.nan  # unreachable
    times = tt.travel_time(tt.build_graph(friction, EQUATOR), [0, 5], (1, 7)).ravel()
    w = tt.cell_sizes_m(EQUATOR, 1)[0][0] * 0.01
    assert times[:6] == pytest.approx([0, w, 2 * w, 2 * w, w, 0])
    assert np.isinf(times[6])


def test_cells_of_maps_points_and_rejects_outside():
    t = grid_transform(0.0)
    cells = tt.cells_of([0.005, 0.025], [-0.005, -0.015], t, (3, 3))
    assert cells.tolist() == [0, 1 * 3 + 2]
    with pytest.raises(ValueError):
        tt.cells_of([5.0], [5.0], t, (3, 3))


def test_population_within():
    times = np.array([[0, 30, 90]])
    pop = np.array([[100, 50, 50]])
    shares = tt.population_within(times, pop, [30, 60])
    assert shares[30] == pytest.approx(0.75)
    assert shares[60] == pytest.approx(0.75)
