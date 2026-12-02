"""Per-chip geophysical covariates for the input-level (U_I) uncertainty signal.

SHRUG-FM's U_I scores how unusual a sample's geophysical setting is relative
to the data the model was built on: percentile ranks of terrain and
hydrological covariates (Copernicus DEM GLO-30 derivatives and HydroATLAS
basin attributes), plus a spatial density of reference locations. This script
produces the raw covariate table; ranking against a reference set happens at
evaluation time (scripts/evaluate_covariates.py), so the reference choice can
change without re-extracting.

Terrain: the DEM is read straight from the public cloud-optimised GeoTIFFs
(AWS open data, no account), windowed to each chip's footprint, so no bulk
download is needed. Elevations are on the native 1-arcsecond geographic grid;
slopes use the local metre-per-degree scaling at the chip latitude. 1-degree
tiles missing from GLO-30 are open ocean and are filled with 0 m.

Basin attributes (optional, --hydroatlas): the attributes of the finest
(level-12) BasinATLAS basin containing the chip centre.

Output: <output>.npz with chip_id, coords [lat, lon], feature_names and a
(n_chips, n_features) float array `covariates`, over ALL chips of the dataset
(splits are joined later by chip_id).
"""
from __future__ import annotations

import argparse
import functools
import math
import time
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DEM_URL = (
    "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_{name}_00_DEM/Copernicus_DSM_COG_10_{name}_00_DEM.tif"
)
DEM_RES_DEG = 1.0 / 3600.0
METRES_PER_DEG_LAT = 110_574.0
METRES_PER_DEG_LON_EQUATOR = 111_320.0
FLAT_SLOPE_DEG = 2.0

TERRAIN_FEATURES = [
    "elevation_mean",
    "elevation_std",
    "relief_p95_p5",
    "slope_mean",
    "slope_p90",
    "flat_fraction",
]

# Level-12 BasinATLAS attributes: climate, hydrology, land cover, soils,
# human footprint. Suffix codes follow the HydroATLAS catalogue
# (s = sub-basin, u = upstream; av/yr/se/mj = annual mean / extent / majority).
HYDROATLAS_FEATURES = [
    "run_mm_syr",  # land-surface runoff
    "inu_pc_slt",  # long-term maximum inundation extent
    "lka_pc_sse",  # limnicity (lake area share)
    "gwt_cm_sav",  # groundwater table depth
    "pre_mm_syr",  # precipitation
    "tmp_dc_syr",  # air temperature
    "ari_ix_sav",  # global aridity index
    "snw_pc_syr",  # snow cover extent
    "for_pc_sse",  # forest cover extent
    "crp_pc_sse",  # cropland extent
    "pst_pc_sse",  # pasture extent
    "wet_pc_sg1",  # wetland extent (grouped classes)
    "cly_pc_sav",  # clay fraction in soil
    "snd_pc_sav",  # sand fraction in soil
    "ppd_pk_sav",  # population density
]


# --------------------------------------------------------------------- terrain


def dem_tile_names(west: float, south: float, east: float, north: float) -> list:
    """Names of the GLO-30 1-degree tiles intersecting a lon/lat box,
    e.g. 'N34_00_W119' for the tile spanning 34..35 N, 119..118 W."""
    names = []
    for lat in range(math.floor(south), math.floor(north - 1e-12) + 1):
        for lon in range(math.floor(west), math.floor(east - 1e-12) + 1):
            ns = f"N{lat:02d}" if lat >= 0 else f"S{-lat:02d}"
            ew = f"E{lon:03d}" if lon >= 0 else f"W{-lon:03d}"
            names.append(f"{ns}_00_{ew}")
    return names


def terrain_features(dem: np.ndarray, lat_centre: float, res_deg: float = DEM_RES_DEG) -> np.ndarray:
    """Six terrain descriptors of one chip from a DEM window on a geographic grid."""
    dem = dem.astype(np.float64)
    dx = res_deg * METRES_PER_DEG_LON_EQUATOR * math.cos(math.radians(lat_centre))
    dy = res_deg * METRES_PER_DEG_LAT
    grad_y, grad_x = np.gradient(dem, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
    p5, p95 = np.percentile(dem, [5, 95])
    return np.array(
        [
            dem.mean(),
            dem.std(),
            p95 - p5,
            slope.mean(),
            np.percentile(slope, 90),
            float((slope < FLAT_SLOPE_DEG).mean()),
        ]
    )


@functools.lru_cache(maxsize=None)
def dem_tile_exists(name: str) -> bool:
    """True if the GLO-30 tile exists, False only on a definite HTTP 404 (GLO-30
    omits all-ocean tiles). Any other failure raises, so a network error can
    never be silently recorded as sea level."""
    import urllib.error
    import urllib.request

    url = DEM_URL.format(name=name)[len("/vsicurl/"):]
    for attempt in range(5):
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30)
            return True
        except urllib.error.HTTPError as err:
            if err.code in (403, 404):  # S3 answers 403 for absent keys without list permission
                return False
            last = err
        except OSError as err:
            last = err
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"cannot reach DEM tile {name}: {last!r}")


def read_dem_window(west: float, south: float, east: float, north: float) -> np.ndarray:
    """DEM mosaic over a lon/lat box at 1 arcsec, read remotely (ocean tiles -> 0 m)."""
    import rasterio
    from rasterio.merge import merge

    sources = []
    for name in dem_tile_names(west, south, east, north):
        if not dem_tile_exists(name):
            continue  # tile absent from GLO-30 = open ocean
        sources.append(rasterio.open(DEM_URL.format(name=name)))
    if not sources:
        n_rows = max(2, round((north - south) / DEM_RES_DEG))
        n_cols = max(2, round((east - west) / DEM_RES_DEG))
        return np.zeros((n_rows, n_cols))
    try:
        mosaic, _ = merge(sources, bounds=(west, south, east, north), res=DEM_RES_DEG, nodata=np.nan)
    finally:
        for src in sources:
            src.close()
    dem = mosaic[0]
    return np.where(np.isfinite(dem), dem, 0.0)


# ------------------------------------------------------------------ footprints


def chip_footprints(dataset: str, root: str) -> list:
    """[(chip_id, path)] for every chip of the dataset, raw GeoTIFF path."""
    import glob

    if dataset == "burn_scars":
        paths = sorted(glob.glob(os.path.join(root, "training", "*_merged.tif")))
        paths += sorted(glob.glob(os.path.join(root, "validation", "*_merged.tif")))
        return [(os.path.basename(p)[: -len("_merged.tif")], p) for p in paths]
    paths = sorted(glob.glob(os.path.join(root, "S2Hand", "*_S2Hand.tif")))
    return [(os.path.basename(p)[: -len("_S2Hand.tif")], p) for p in paths]


def lonlat_bounds_and_centre(path: str) -> tuple:
    import rasterio
    from rasterio.warp import transform, transform_bounds

    with rasterio.open(path) as src:
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        x, y = src.xy(src.height // 2, src.width // 2)
        lon, lat = transform(src.crs, "EPSG:4326", [x], [y])
    return bounds, (float(lat[0]), float(lon[0]))


def chip_terrain(item: tuple) -> tuple:
    chip_id, path = item
    (west, south, east, north), (lat, lon) = lonlat_bounds_and_centre(path)
    dem = read_dem_window(west, south, east, north)
    return chip_id, (lat, lon), terrain_features(dem, lat)


# ------------------------------------------------------------------ hydroatlas


def hydroatlas_at_points(source: str, layer: str, coords: np.ndarray, columns: list) -> tuple:
    """Attributes of the level-12 basin containing each (lat, lon) point.
    Points falling outside every basin (open water) get NaN. Column names are
    matched case-insensitively; requested attributes absent from the file are
    reported and dropped. Returns (values, found_column_names)."""
    import fiona
    import geopandas
    import shapely

    with fiona.open(source, layer=layer) as src:
        available = {name.lower(): name for name in src.schema["properties"]}
    missing = [c for c in columns if c.lower() not in available]
    if missing:
        print(f"HydroATLAS attributes not in {layer}, dropped: {missing}")
    found = [c for c in columns if c.lower() in available]
    file_cols = [available[c.lower()] for c in found]

    out = np.full((len(coords), len(found)), np.nan)
    for i, (lat, lon) in enumerate(coords):
        eps = 0.05
        frame = geopandas.read_file(source, layer=layer, bbox=(lon - eps, lat - eps, lon + eps, lat + eps))
        if len(frame) == 0:
            continue
        point = shapely.Point(lon, lat)
        hit = frame[frame.geometry.contains(point)]
        if len(hit) == 0:
            hit = frame.iloc[[int(np.argmin(frame.geometry.distance(point).to_numpy()))]]
        out[i] = hit.iloc[0][file_cols].to_numpy(dtype=float)
    return out, found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["burn_scars", "sen1floods11"], required=True)
    parser.add_argument("--root", required=True, help="raw dataset dir, e.g. data/burn_scars")
    parser.add_argument("--output", required=True)
    parser.add_argument("--hydroatlas", default=None, help="BasinATLAS file (gdb/shp/gpkg); omit for terrain only")
    parser.add_argument("--hydroatlas-layer", default="BasinATLAS_v10_lev12")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")

    if os.path.exists(args.output):
        # Terrain already extracted: reuse it (the DEM pass is the slow part).
        with np.load(args.output) as data:
            chip_ids, coords = data["chip_id"], data["coords"]
            names = [str(n) for n in data["feature_names"]][: len(TERRAIN_FEATURES)]
            covariates = data["covariates"][:, : len(TERRAIN_FEATURES)]
        print("reusing terrain from", args.output, covariates.shape)
    else:
        items = chip_footprints(args.dataset, args.root)
        print(f"{len(items)} chips")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(chip_terrain, items))
        chip_ids = np.array([r[0] for r in results])
        coords = np.array([r[1] for r in results], dtype=float)
        covariates = np.stack([r[2] for r in results])
        names = list(TERRAIN_FEATURES)
        print("terrain done", covariates.shape)

    if args.hydroatlas:
        hydro, found = hydroatlas_at_points(args.hydroatlas, args.hydroatlas_layer, coords, HYDROATLAS_FEATURES)
        print("hydroatlas done; points without a basin:", int(np.isnan(hydro).any(axis=1).sum()))
        covariates = np.concatenate([covariates, hydro], axis=1)
        names += found

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(args.output, chip_id=chip_ids, coords=coords, feature_names=np.array(names), covariates=covariates)
    print("saved", args.output)


if __name__ == "__main__":
    main()
