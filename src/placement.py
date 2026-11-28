"""Where should N new health centres go? Greedy placement under two different goals, plus simple comparisons.

Setup: every inhabited 1 km cell is a candidate site. For each candidate we precompute the walking time to every cell
within `limit` minutes (Dijkstra with a cut-off). This "reach table" is stored as a sparse matrix:
row = candidate, column = grid cell, value = minutes.

Two goals (objectives):
- "coverage": bring as many people as possible within `threshold` minutes (e.g. 60). Someone already within the
  threshold counts for nothing; someone at 61 minutes counts the same as someone at 5 hours.
- "time": cut total walking time as much as possible (person-minutes saved, i.e. the population-weighted average
  walk). Every minute saved counts, wherever it is.

Greedy algorithm (for both): add one site at a time, each time the candidate with the largest gain given the sites
already chosen. Greedy is the standard method for this kind of problem: simple, fast, and for the coverage goal it is
guaranteed to reach at least ~63% of the best possible coverage (in practice usually much closer).

Approximation: times are only known within `limit` minutes of a candidate. A new site more than `limit` minutes away
from a cell is treated as not helping it. The notebook checks this against an exact recomputation.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

OBJECTIVES = ("coverage", "time")


def reach_table(graph: csr_matrix, candidate_cells: np.ndarray, limit: float, batch: int = 250) -> csr_matrix:
    """Sparse (n_candidates x n_cells) matrix of walking minutes from each candidate to every cell within `limit`.

    Distances of exactly 0 (the candidate's own cell) are stored explicitly, so "no entry" always means "out of reach".
    """
    n_cells = graph.shape[0]
    indptr, indices, data = [0], [], []
    for start in range(0, len(candidate_cells), batch):
        times = dijkstra(graph, directed=True, indices=candidate_cells[start:start + batch], limit=limit)
        for row in times:
            cols = np.flatnonzero(np.isfinite(row))
            indices.append(cols)
            data.append(row[cols])
            indptr.append(indptr[-1] + len(cols))
    return csr_matrix((np.concatenate(data).astype("float32"), np.concatenate(indices), np.array(indptr)),
                      shape=(len(candidate_cells), n_cells))


def _row_of_entry(reach: csr_matrix) -> np.ndarray:
    return np.repeat(np.arange(reach.shape[0]), np.diff(reach.indptr))


def gains(reach: csr_matrix, current: np.ndarray, population: np.ndarray, objective: str, threshold: float,
          rows: np.ndarray | None = None) -> np.ndarray:
    """Gain from adding each candidate on its own, given the current times (flat arrays over cells).

    coverage: people now beyond `threshold` who would be within it.  time: person-minutes of walking saved.
    """
    if rows is None:
        rows = _row_of_entry(reach)
    cur = current[reach.indices]
    pop = population[reach.indices]
    if objective == "coverage":
        contrib = np.where((cur > threshold) & (reach.data <= threshold), pop, 0.0)
    elif objective == "time":
        contrib = pop * np.clip(cur - reach.data, 0.0, None)
    else:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    return np.bincount(rows, weights=contrib, minlength=reach.shape[0])


def add_site(reach: csr_matrix, current: np.ndarray, candidate: int) -> np.ndarray:
    """New times after adding a site at `candidate`: each cell keeps whichever is nearer, old care or the new site."""
    new = current.copy()
    start, end = reach.indptr[candidate], reach.indptr[candidate + 1]
    cols = reach.indices[start:end]
    new[cols] = np.minimum(new[cols], reach.data[start:end])
    return new


def greedy(reach: csr_matrix, current: np.ndarray, population: np.ndarray, objective: str, n_sites: int,
           threshold: float) -> list[int]:
    """Choose `n_sites` candidates one at a time, each time the one with the largest gain. Returns candidate rows."""
    rows = _row_of_entry(reach)
    times = np.where(np.isfinite(current), current, np.inf)
    chosen = []
    for _ in range(n_sites):
        best = int(np.argmax(gains(reach, times, population, objective, threshold, rows)))
        chosen.append(best)
        times = add_site(reach, times, best)
    return chosen


def farthest_first(reach: csr_matrix, current: np.ndarray, candidate_cells: np.ndarray, n_sites: int) -> list[int]:
    """The 'obvious' rule: each new site goes to the inhabited cell with the longest walk right now."""
    times = np.where(np.isfinite(current), current, np.inf)
    chosen = []
    for _ in range(n_sites):
        best = int(np.argmax(times[candidate_cells]))
        chosen.append(best)
        times = add_site(reach, times, best)
    return chosen


def evaluate_sequence(reach: csr_matrix, current: np.ndarray, population: np.ndarray, sites: list[int],
                      threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """People beyond `threshold`, and total person-minutes of walking, after adding 0, 1, ..., len(sites) sites."""
    times = np.where(np.isfinite(current), current, np.inf)
    beyond, person_minutes = [], []
    for k in range(len(sites) + 1):
        if k:
            times = add_site(reach, times, sites[k - 1])
        beyond.append(population[times > threshold].sum())
        person_minutes.append((population * np.where(np.isfinite(times), times, 0.0)).sum())
    return np.array(beyond), np.array(person_minutes)
