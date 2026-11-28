"""Tests for the explorer's data export."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.export_web import ridgeline_density  # noqa: E402


def test_ridgeline_density_integrates_to_share_below_max():
    times = np.array([[0.0, 12.0, 17.0, 40.0, 90.0, 250.0]])
    population = np.array([[100.0, 50.0, 50.0, 100.0, 100.0, 100.0]])
    ids = np.zeros_like(times, dtype=int)
    density, beyond = ridgeline_density(times, population, ids, 1, step=0.5, max_minutes=300, bandwidth=5)
    assert beyond[0] == pytest.approx(0.0)
    # Area under the curve = share of residents (reflection at 0 keeps the mass near 0 minutes inside the chart)
    assert np.trapezoid(density[0], dx=0.5) == pytest.approx(1.0, abs=0.01)
    density, beyond = ridgeline_density(times, population, ids, 1, step=0.5, max_minutes=180, bandwidth=5)
    assert beyond[0] == pytest.approx(100 / 500)


def test_ridgeline_density_skips_empty_districts():
    times = np.array([[10.0, 20.0]])
    population = np.array([[5.0, 0.0]])
    ids = np.array([[0, 1]])
    density, beyond = ridgeline_density(times, population, ids, 2)
    assert density[1].sum() == 0 and beyond[1] == 0
