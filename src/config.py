"""Project-wide paths and constants. Anything that might change lives here, not in notebooks."""

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DIR: Path = ROOT / "data" / "raw"
PROCESSED_DIR: Path = ROOT / "data" / "processed"
FIGURES_DIR: Path = ROOT / "figures"

COUNTRY_ISO3: str = "RWA"

# Rwanda's bounding box padded by ~0.1 degrees, so border districts and nearby facilities are covered.
# (Rwanda spans roughly lon 28.86-30.90, lat -2.84 to -1.05.)
BBOX: tuple[float, float, float, float] = (28.8, -2.9, 31.0, -1.0)  # min lon, min lat, max lon, max lat

METRIC_CRS: str = "EPSG:32735"  # UTM zone 35S, metres
LATLON_CRS: str = "EPSG:4326"

POPULATION_YEAR: int = 2020  # WorldPop UN-adjusted 1 km; closest available year to the ~2019 facility list

# Travel-time thresholds (minutes) used in summaries.
THRESHOLDS_MIN: list[int] = [30, 60, 120]

# Approximate centre of Kigali (Nyarugenge business district), used to measure remoteness as drive time to the capital.
KIGALI_CENTRE_LONLAT: tuple[float, float] = (30.0619, -1.9441)
