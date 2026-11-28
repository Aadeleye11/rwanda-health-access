"""Travel time to the nearest facility over a friction grid (cost-distance with Dijkstra's algorithm).

The friction grid gives, for each ~1 km cell, the minutes needed to cross one metre (walking or motorised).
Every cell is a node; each node connects to its 8 neighbours. Moving between two neighbouring cells costs:

    minutes = (friction_a + friction_b) / 2  x  distance between the cell centres (metres)

Distances account for latitude: on a lat/lon grid a cell is ~111 km x res tall, and its width shrinks with
cos(latitude). Diagonal moves use Pythagoras. Running Dijkstra from every facility at once gives each cell the
time to its NEAREST facility. This is the same cost-distance idea behind MAP's published travel-time maps.
"""

import numpy as np
from affine import Affine
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

METRES_PER_DEG_LAT: float = 110_574.0
METRES_PER_DEG_LON_EQUATOR: float = 111_320.0

# (row offset, col offset) for the 8 neighbours; only 4 are needed because edges are added in both directions.
_HALF_NEIGHBOURS: list[tuple[int, int]] = [(0, 1), (1, 0), (1, 1), (1, -1)]


def cell_sizes_m(transform: Affine, n_rows: int) -> tuple[np.ndarray, float]:
    """Cell width (per row, metres) and height (metres) for a north-up lat/lon grid."""
    res_x, res_y = transform.a, -transform.e
    row_centre_lat = transform.f - res_y * (np.arange(n_rows) + 0.5)
    width = res_x * METRES_PER_DEG_LON_EQUATOR * np.cos(np.radians(row_centre_lat))
    height = res_y * METRES_PER_DEG_LAT
    return width, height


def build_graph(friction: np.ndarray, transform: Affine) -> csr_matrix:
    """Sparse graph of minutes between neighbouring cells. Cells with NaN friction are left unconnected.

    Args:
        friction: minutes per metre, shape (rows, cols).
        transform: the grid's affine transform (lat/lon degrees, north-up).

    Returns:
        (rows*cols) x (rows*cols) sparse matrix; entry (i, j) = minutes to move from cell i to cell j.
    """
    n_rows, n_cols = friction.shape
    width, height = cell_sizes_m(transform, n_rows)
    idx = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    sources, targets, costs = [], [], []
    for dr, dc in _HALF_NEIGHBOURS:
        r0 = slice(0, n_rows - dr)
        r1 = slice(dr, n_rows)
        c0 = slice(max(0, -dc), n_cols - max(0, dc))
        c1 = slice(max(0, dc), n_cols - max(0, -dc))
        a, b = friction[r0, c0], friction[r1, c1]
        # Distance between centres: width uses the mean latitude of the two rows.
        row_width = (width[r0] + width[r1]) / 2 if dr else width[r0]
        dx = np.abs(dc) * row_width[:, None]
        dy = dr * height
        distance = np.sqrt(dx**2 + dy**2) * np.ones_like(a)
        cost = (a + b) / 2 * distance
        ok = np.isfinite(cost)
        for s, t in [(idx[r0, c0], idx[r1, c1]), (idx[r1, c1], idx[r0, c0])]:
            sources.append(s[ok])
            targets.append(t[ok])
            costs.append(cost[ok])
    n = n_rows * n_cols
    return csr_matrix((np.concatenate(costs), (np.concatenate(sources), np.concatenate(targets))), shape=(n, n))


def cells_of(lons: np.ndarray, lats: np.ndarray, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    """Flat cell index for each (lon, lat) point. Raises if a point falls outside the grid."""
    # column = (lon - left edge) / cell width; row = (lat - top edge) / (negative) cell height
    cols = np.floor((np.asarray(lons, dtype=float) - transform.c) / transform.a).astype(int)
    rows = np.floor((np.asarray(lats, dtype=float) - transform.f) / transform.e).astype(int)
    outside = (rows < 0) | (rows >= shape[0]) | (cols < 0) | (cols >= shape[1])
    if outside.any():
        raise ValueError(f"{outside.sum()} point(s) fall outside the grid")
    return rows * shape[1] + cols


def travel_time(graph: csr_matrix, source_cells: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Minutes from every cell to the nearest source cell. Unreachable cells are inf.

    The graph is symmetric, so "time from a facility to a cell" equals "time from the cell to the facility".
    """
    sources = np.unique(np.asarray(source_cells))
    times = dijkstra(graph, directed=True, indices=sources, min_only=True)
    return times.reshape(shape)


def population_within(times: np.ndarray, population: np.ndarray, thresholds: list[float]) -> dict[float, float]:
    """Share of total population living within each travel-time threshold (minutes)."""
    total = population.sum()
    return {t: float(population[times <= t].sum() / total) for t in thresholds}
