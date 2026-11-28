"""District context for explaining access: terrain (from the Copernicus DEM) and poverty (NISR EICV7).

Terrain: slope is computed on the 90 m elevation grid, where it describes real hillsides, and only then averaged
to the 1 km travel grid. Averaging elevation to 1 km first and computing slope afterwards would flatten Rwanda's
hills, because a 1 km cell can contain a whole valley side.

Poverty: the EICV7 Poverty Profile (NISR, 2025) publishes district headcount poverty rates in Annex B: the 2024
survey value (EICV7) and a 2017 value re-estimated with the new method (EICV5, modelled), so the two are comparable.
"""

import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject

from src.data import Grid
from src.traveltime import cell_sizes_m

EICV7_ANNEX_B_PAGE: int = 46  # PDF page number (printed page 44)


def slope_degrees(elevation: np.ndarray, transform: Affine) -> np.ndarray:
    """Slope (degrees) of each cell of a north-up lat/lon elevation grid (metres).

    Uses central differences (np.gradient), with east-west spacing corrected for latitude.
    """
    width, height = cell_sizes_m(transform, elevation.shape[0])
    dz_dy = np.gradient(elevation, axis=0) / height
    dz_dx = np.gradient(elevation, axis=1) / width[:, None]
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def terrain_on_grid(tile_paths: list[Path], target: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Mean elevation (m) and mean slope (degrees) of the 90 m DEM within each cell of `target`."""
    sources = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, transform = merge(sources)
        crs = sources[0].crs
    finally:
        for src in sources:
            src.close()
    elevation = mosaic[0].astype("float64")
    slope = slope_degrees(elevation, transform)
    out = []
    for layer in (elevation, slope):
        dest = np.full(target.shape, np.nan)
        reproject(source=layer, destination=dest, src_transform=transform, src_crs=crs,
                  dst_transform=target.transform, dst_crs=target.crs, resampling=Resampling.average)
        out.append(dest)
    return out[0], out[1]


def pdf_page_text(pdf_path: Path, page: int) -> str:
    """Text of one PDF page, keeping the table layout (uses the `pdftotext` command from poppler-utils)."""
    result = subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), "-layout", str(pdf_path), "-"],
                            capture_output=True, text=True, check=True)
    return result.stdout


_ROW = re.compile(r"^\s*(\d{1,2})?\s+([A-Z][a-z]+)\s+(\d+\.\d)\s+(\d+\.\d)\s+(-?\d+\.\d)\s*$")


def parse_annex_b(text: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Parse the EICV7 Annex B table into one row per district, plus the national row.

    Each row reads: rank, district, poverty rate 2017 (EICV5, modelled), poverty rate 2024 (EICV7), decrease.
    Checks: exactly 30 districts, and each published decrease equals the difference of the two rates
    (to within rounding), which catches a misread number.
    """
    rows, national = [], {}
    for line in text.splitlines():
        m = _ROW.match(line)
        if not m:
            continue
        rank, name, rate_2017, rate_2024, decrease = m.groups()
        record = {"poverty_2017_modelled": float(rate_2017), "poverty_2024": float(rate_2024),
                  "decrease_published": float(decrease)}
        if name == "Rwanda":
            national = record
        else:
            rows.append({"district": name, "poverty_rank_2024": int(rank), **record})
    table = pd.DataFrame(rows)
    if len(table) != 30 or not national:
        raise ValueError(f"Expected 30 districts and a national row, found {len(table)} and {bool(national)}")
    gap = (table["poverty_2017_modelled"] - table["poverty_2024"] - table["decrease_published"]).abs()
    if (gap > 0.15).any():
        raise ValueError(f"Decrease column disagrees with the rates for: {table.loc[gap > 0.15, 'district'].tolist()}")
    return table.drop(columns="decrease_published"), national
