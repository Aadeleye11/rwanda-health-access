"""The browser engine (docs/js/engine.js) must give the same answers as the Python engine.

Runs the JavaScript under Node (skipped if Node isn't installed). The real-data tests need `python -m src.export_web`
to have been run (skipped otherwise).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from affine import Affine

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, traveltime as tt  # noqa: E402

SCRIPT = ROOT / "tests" / "js" / "check_engine.mjs"
DATA = ROOT / "docs" / "data"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
needs_export = pytest.mark.skipif(not (DATA / "grid.json").exists(), reason="run python -m src.export_web first")


def js_times(tmp_path: Path, meta: dict, sources: list[int], friction: np.ndarray | None = None,
             friction_file: Path | None = None) -> np.ndarray:
    spec = {"meta": meta, "sources": [int(s) for s in sources]}
    if friction_file is not None:
        spec["frictionFile"] = str(friction_file)
    else:
        spec["friction"] = [None if np.isnan(v) else float(v) for v in friction.ravel()]
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    subprocess.run(["node", str(SCRIPT), "times", str(tmp_path / "spec.json"), str(tmp_path / "out.bin")], check=True)
    return np.fromfile(tmp_path / "out.bin", dtype="<f8").reshape(meta["rows"], meta["cols"])


def meta_for(transform: Affine, shape: tuple[int, int]) -> dict:
    width, height = tt.cell_sizes_m(transform, shape[0])
    return {"rows": shape[0], "cols": shape[1], "cellWidthM": width.tolist(), "cellHeightM": float(height),
            "transform": {"a": transform.a, "c": transform.c, "e": transform.e, "f": transform.f}}


@needs_node
def test_small_grid_with_gaps_matches_python(tmp_path):
    rng = np.random.default_rng(1)
    friction = rng.uniform(0.005, 0.05, size=(9, 11))
    friction[rng.random(friction.shape) < 0.1] = np.nan  # some cells with no data
    friction[4, 5] = 0.01
    transform = Affine(0.01, 0, 29.0, 0, -0.01, -1.5)
    sources = [4 * 11 + 5, 0]
    expected = tt.travel_time(tt.build_graph(friction, transform), sources, friction.shape)
    got = js_times(tmp_path, meta_for(transform, friction.shape), sources, friction=friction)
    assert np.array_equal(np.isinf(got), np.isinf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-9)


@needs_node
@needs_export
def test_real_grid_walking_times_match_notebook_02(tmp_path):
    meta = json.loads((DATA / "grid.json").read_text())
    facilities = json.loads((DATA / "facilities.json").read_text())
    transform = Affine(meta["transform"]["a"], 0, meta["transform"]["c"], 0, meta["transform"]["e"], meta["transform"]["f"])
    shape = (meta["rows"], meta["cols"])
    sources = tt.cells_of([f["lon"] for f in facilities], [f["lat"] for f in facilities], transform, shape)
    got = js_times(tmp_path, meta, sources, friction_file=DATA / "friction_walking.bin")
    expected = np.load(config.PROCESSED_DIR / "traveltime_walking_care.npy").astype("float64")
    population = np.fromfile(DATA / "population.bin", dtype="<f4").reshape(shape)
    people = population > 0
    # Notebook 02 stored float32 times computed from float64 friction; the browser uses float32 friction.
    assert np.nanmax(np.abs(got[people] - expected[people])) < 0.01
    assert population[got > 60].sum() == pytest.approx(population[expected > 60].sum(), abs=1)


@needs_node
@needs_export
@pytest.mark.parametrize("goal", ["coverage", "time"])
def test_browser_suggestions_match_notebook_04(tmp_path, goal):
    out = tmp_path / "greedy.json"
    subprocess.run(["node", str(SCRIPT), "greedy", goal, "10", str(out)], check=True)
    steps = json.loads(out.read_text())["steps"]
    meta = json.loads((DATA / "grid.json").read_text())
    transform = Affine(meta["transform"]["a"], 0, meta["transform"]["c"], 0, meta["transform"]["e"], meta["transform"]["f"])
    sites = pd.read_csv(config.PROCESSED_DIR / "placement_sites.csv").query("strategy == @goal").head(10)
    python_cells = tt.cells_of(sites["lon"].to_numpy(), sites["lat"].to_numpy(), transform, (meta["rows"], meta["cols"]))
    # Same ten sites. (The walking-time goal can swap two near-tied picks: Python's gains use the 2-hour reach table,
    # the browser's are exact.)
    assert sorted(s["cell"] for s in steps) == sorted(python_cells.tolist())
    beyond_now = 1_466_721  # notebook 03/04: people beyond 1 hour in districts
    assert beyond_now - steps[-1]["beyond"] == pytest.approx(sites["people_brought_within_1h_cumulative"].iloc[-1], abs=2)
