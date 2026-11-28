"""Tests for placement: reach table, gains under both goals, greedy, farthest-first, evaluation."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import placement as pl  # noqa: E402


def line_graph(n: int, step: float = 10.0) -> csr_matrix:
    """n cells in a row, `step` minutes between neighbours."""
    rows = np.r_[np.arange(n - 1), np.arange(1, n)]
    cols = np.r_[np.arange(1, n), np.arange(n - 1)]
    return csr_matrix((np.full(len(rows), step), (rows, cols)), shape=(n, n))


def test_reach_table_keeps_zero_distance_and_respects_limit():
    reach = pl.reach_table(line_graph(6), np.array([0, 3]), limit=20, batch=1)
    assert reach.shape == (2, 6)
    row0 = dict(zip(reach.indices[reach.indptr[0]:reach.indptr[1]], reach.data[reach.indptr[0]:reach.indptr[1]]))
    assert row0 == {0: 0.0, 1: 10.0, 2: 20.0}  # own cell stored as 0; cell 3 (30 min) out of reach
    assert reach.getrow(1).nnz == 5  # cells 1-5 within 20 min of cell 3


def test_coverage_and_time_gains():
    reach = pl.reach_table(line_graph(3), np.array([0, 1, 2]), limit=100)
    current = np.array([70.0, 50.0, 200.0])
    population = np.array([10.0, 20.0, 1.0])
    cov = pl.gains(reach, current, population, "coverage", threshold=60)
    # A site at cell 0 brings cell 0 (70 -> 0) within 60: 10 people; cell 2 is 20 min away from cell 0.
    assert cov.tolist() == [11.0, 11.0, 11.0]
    t = pl.gains(reach, current, population, "time", threshold=60)
    # Site at cell 2: cell 2 saves 200 min x 1 person; cell 0: 70 -> 20 saves 50 x 10; cell 1: 50 -> 10 saves 40 x 20
    assert t[2] == pytest.approx(200 * 1 + 50 * 10 + 40 * 20)
    with pytest.raises(ValueError):
        pl.gains(reach, current, population, "distance", threshold=60)


def test_the_two_goals_can_pick_different_sites():
    # Cell 0: a village of 100 people at 65 min (just beyond the hour). Cell 4: 30 people at 300 min.
    # Cells are 100 min apart, so one site can only help one of them.
    reach = pl.reach_table(line_graph(5, step=100.0), np.arange(5), limit=50)
    current = np.array([65.0, 0.0, 0.0, 0.0, 300.0])
    population = np.array([100.0, 0.0, 0.0, 0.0, 30.0])
    assert pl.greedy(reach, current, population, "coverage", 1, threshold=60) == [0]  # 100 people covered
    assert pl.greedy(reach, current, population, "time", 1, threshold=60) == [4]  # 9,000 vs 6,500 person-minutes


def test_greedy_does_not_double_count():
    # Two candidates reach the same 50 people; a third reaches 30 others. Second pick must be the third.
    reach = csr_matrix((np.array([5.0, 5.0, 5.0], dtype="float32"), np.array([1, 1, 2]), np.array([0, 1, 2, 3])),
                       shape=(3, 3))
    current = np.array([0.0, 120.0, 120.0])
    population = np.array([0.0, 50.0, 30.0])
    assert pl.greedy(reach, current, population, "coverage", 2, threshold=60) == [0, 2]


def test_farthest_first_and_evaluate_sequence():
    reach = pl.reach_table(line_graph(4), np.arange(4), limit=15)
    current = np.array([0.0, 30.0, 90.0, 80.0])
    population = np.array([5.0, 5.0, 5.0, 5.0])
    sites = pl.farthest_first(reach, current, np.arange(4), 2)
    # 90 min first (cell 2). The new site brings cells 1 and 3 to 10 min; on a tie the first cell wins.
    assert sites == [2, 1]
    beyond, person_min = pl.evaluate_sequence(reach, current, population, sites, threshold=60)
    assert beyond.tolist() == [10.0, 0.0, 0.0]
    assert person_min[0] == pytest.approx(5 * (0 + 30 + 90 + 80))
    assert person_min[1] == pytest.approx(5 * (0 + 10 + 0 + 10))
