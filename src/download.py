"""Download every external dataset once and cache it in data/raw/. Notebooks call `fetch_all()`.

Sources (all public, no key needed):
- WHO/KEMRI "Health Facilities in Sub-Saharan Africa" master list (HDX, CC BY): primary facility list.
- OpenStreetMap health facilities, Humanitarian OpenStreetMap Team export (HDX, ODbL): cross-checks only.
- Malaria Atlas Project accessibility surfaces (2020 release), via MAP's public WCS:
  walking and motorised friction (minutes per metre), and MAP's own travel time to healthcare (minutes).
- WorldPop 2020, 1 km, UN-adjusted (CC BY 4.0): people per cell.
- geoBoundaries ADM1/ADM2 (CC BY 4.0): provinces and districts.
- Copernicus DEM GLO-90 (90 m elevation), (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018,
  provided under COPERNICUS by the European Union and ESA; free to use with attribution. Public tiles on AWS.
- NISR EICV7 Poverty Profile (2025): district poverty rates, 2024 (survey) and 2017 (modelled), Annex B.
"""

import json
import time
from pathlib import Path

import requests

from src import config

FACILITY_LIST_URL = (
    "https://data.humdata.org/dataset/eb1ba830-9464-43c8-9370-28cee0c99f5d/resource/"
    "341668a3-7066-46e4-aca0-fe09c57f9314/download/suhsharan_health_facilities.zip"
)
OSM_FACILITIES_URL = (
    "https://production-raw-data-api.s3.amazonaws.com/ISO3/RWA/health_facilities/"
    "hotosm_rwa_health_facilities_osm_geojson.zip"
)
WORLDPOP_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj/{year}/RWA/"
    "rwa_ppp_{year}_1km_Aggregated_UNadj.tif"
)
GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/RWA/{level}/"
MAP_WCS = "https://data.malariaatlas.org/geoserver/ows"

DEM_TILE_URL = (
    "https://copernicus-dem-90m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_30_{lat}_00_{lon}_00_DEM/Copernicus_DSM_COG_30_{lat}_00_{lon}_00_DEM.tif"
)
# 1x1 degree tiles named by their lower-left corner ('S02_E029' covers lat -2 to -1, lon 29 to 30).
# Rwanda spans lat -2.84 to -1.05 and lon 28.86 to 30.90, so six tiles cover it.
DEM_TILES: list[tuple[str, str]] = [(lat, lon) for lat in ("S02", "S03") for lon in ("E028", "E029", "E030")]
# The www. host serves a certificate for a different name; the bare host serves the same file correctly.
EICV7_POVERTY_PROFILE_URL = (
    "https://statistics.gov.rw/sites/default/files/documents/2025-07/EICV7_Poverty%20Profile.pdf"
)

# Our short name -> MAP coverage id
MAP_COVERAGES: dict[str, str] = {
    "friction_walking": "Accessibility__202001_Global_Walking_Only_Friction_Surface",
    "friction_motorised": "Accessibility__202001_Global_Motorized_Friction_Surface",
    "map_traveltime_walking": "Accessibility__202001_Global_Walking_Only_Travel_Time_To_Healthcare",
    "map_traveltime_motorised": "Accessibility__202001_Global_Motorized_Travel_Time_to_Healthcare",
}


def cached_download(url: str, path: Path, params: dict | None = None, timeout: int = 180, retries: int = 3) -> Path:
    """Download `url` to `path` unless it already exists. Retries with backoff and checks the body isn't empty."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            if not response.content:
                raise requests.RequestException("empty response")
            path.write_bytes(response.content)
            print(f"[download] {path.relative_to(config.ROOT)} ({len(response.content) / 1e6:.2f} MB)")
            time.sleep(1)
            return path
        except requests.RequestException as error:
            print(f"[retry {attempt}/{retries}] {path.name}: {error}")
            if attempt == retries:
                raise
            time.sleep(2**attempt)
    return path


def fetch_map_surface(name: str) -> Path:
    """Download one MAP accessibility surface clipped to the Rwanda bounding box (GeoTIFF)."""
    min_lon, min_lat, max_lon, max_lat = config.BBOX
    params = [
        ("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"),
        ("coverageId", MAP_COVERAGES[name]),
        ("subset", f"Long({min_lon},{max_lon})"), ("subset", f"Lat({min_lat},{max_lat})"),
        ("format", "image/tiff"),
    ]
    path = config.RAW_DIR / "map" / f"{name}.tif"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(MAP_WCS, params=params, timeout=300)
    response.raise_for_status()
    if not response.content.startswith((b"II", b"MM")):  # TIFF magic bytes; anything else is an error page
        raise RuntimeError(f"MAP WCS did not return a GeoTIFF for {name}: {response.content[:200]!r}")
    path.write_bytes(response.content)
    print(f"[download] {path.relative_to(config.ROOT)} ({len(response.content) / 1e6:.2f} MB)")
    time.sleep(1)
    return path


def fetch_boundaries(level: str) -> Path:
    """geoBoundaries GeoJSON for ADM1 or ADM2, plus its metadata (for the citation)."""
    path = config.RAW_DIR / "boundaries" / f"rwa_{level.lower()}.geojson"
    meta_path = path.with_name(f"rwa_{level.lower()}_meta.json")
    if not meta_path.exists():
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta = requests.get(GEOBOUNDARIES_API.format(level=level), timeout=60).json()
        meta_path.write_text(json.dumps(meta, indent=2))
    meta = json.loads(meta_path.read_text())
    return cached_download(meta["gjDownloadURL"], path)


def fetch_all() -> dict[str, Path]:
    """Download (or find cached) every dataset. Returns {name: path}."""
    paths = {
        "facilities": cached_download(FACILITY_LIST_URL, config.RAW_DIR / "facilities" / "ssa_health_facilities.zip"),
        "osm_facilities": cached_download(OSM_FACILITIES_URL, config.RAW_DIR / "facilities" / "hotosm_rwa_health_facilities.zip"),
        "population": cached_download(WORLDPOP_URL.format(year=config.POPULATION_YEAR),
                                      config.RAW_DIR / "population" / f"rwa_ppp_{config.POPULATION_YEAR}_1km_UNadj.tif"),
        "adm1": fetch_boundaries("ADM1"),
        "adm2": fetch_boundaries("ADM2"),
    }
    for name in MAP_COVERAGES:
        paths[name] = fetch_map_surface(name)
    for lat, lon in DEM_TILES:  # one key per tile, e.g. "dem_S02_E029"
        paths[f"dem_{lat}_{lon}"] = cached_download(
            DEM_TILE_URL.format(lat=lat, lon=lon), config.RAW_DIR / "dem" / f"copernicus_dem90_{lat}_{lon}.tif")
    paths["eicv7_poverty_profile"] = cached_download(
        EICV7_POVERTY_PROFILE_URL, config.RAW_DIR / "poverty" / "EICV7_Poverty_Profile.pdf")
    return paths
