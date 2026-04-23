"""Load and subset the global 1 km NetCDF rasters.

The raw dataset (Li & Bisht 2024, PNNL) stores each land-surface parameter
in a separate NetCDF-4 file at 1/120° resolution on a regular lat-lon grid.
This module exposes two operations:

    open_var(short_name) -> xarray.DataArray  (global, lazily loaded)
    uk_subset(da)        -> xarray.DataArray  (cropped to the study bbox)

and a high-level `build_feature_cube(cfg)` that stitches everything into a
single `(C, H, W)` float32 array plus the target, ready for ML.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import xarray as xr

from .config import CFG, Config, SOIL_BOTTOM_DEPTHS_6
from .utils import get_logger

log = get_logger(__name__)


# -- Mapping from short name to NetCDF file path --------------------------
def _topo_path(var: str, root: Path) -> Path:
    return root / f"{var}_1k_c230606.nc"


def _lulc_path(var: str, year: int, root: Path) -> Path:
    return root / "LULC" / f"{var}_{year}_1k_c230606.nc"


def _soil_path(var: str, root: Path) -> Path:
    return root / f"{var}_6layer_1k_c230606.nc"


def open_var(short_name: str, *, cfg: Config = CFG, year: int = 2020) -> xr.DataArray:
    """Open a global raster by short variable name and return a DataArray.

    Covers: topography (ELEVATION, SLOPE, ASPECT, STDEV_ELEV, SKY_VIEW_FACTOR,
    TERRAIN_CONFIG), canopy (CANOPY_HEIGHT_TOP, CANOPY_HEIGHT_BOT), soil
    (PCT_CLAY, PCT_SAND, ORGANIC — all 6-layer) and LULC (PCT_NATVEG,
    PCT_NAT_PFT_INDEX, PCT_URBAN, PCT_LAKE, PCT_WETLAND, PCT_GLACIER).
    """
    root = cfg.data_root
    topo = {"ELEVATION", "SLOPE", "ASPECT", "STDEV_ELEV",
            "SKY_VIEW_FACTOR", "TERRAIN_CONFIG"}
    canopy = {"CANOPY_HEIGHT_TOP", "CANOPY_HEIGHT_BOT"}
    soil_6 = {"PCT_CLAY", "PCT_SAND", "ORGANIC"}
    lulc = {"PCT_NATVEG", "PCT_NAT_PFT_INDEX", "PCT_URBAN",
            "PCT_LAKE", "PCT_WETLAND", "PCT_GLACIER"}

    if short_name in topo or short_name in canopy:
        path = _topo_path(short_name, root)
    elif short_name in soil_6:
        path = _soil_path(short_name, root)
    elif short_name in lulc:
        path = _lulc_path(short_name, year, root)
    else:
        raise ValueError(f"Unknown variable short_name={short_name!r}")

    if not path.exists():
        raise FileNotFoundError(f"Expected raster not found: {path}")

    ds = xr.open_dataset(path)
    # NetCDF variable name is identical to short_name for this dataset.
    return ds[short_name]


def uk_subset(da: xr.DataArray, *, cfg: Config = CFG) -> xr.DataArray:
    """Crop a global DataArray to the configured UK bounding box."""
    return da.sel(
        lat=slice(cfg.lat_min, cfg.lat_max),
        lon=slice(cfg.lon_min, cfg.lon_max),
    )


# -- Soil depth-weighted mean ---------------------------------------------
def _soil_depth_weights() -> np.ndarray:
    """Return layer thickness (metres) per 6-layer SoilGrids layer."""
    bottoms = np.array(SOIL_BOTTOM_DEPTHS_6, dtype=np.float64)
    tops = np.concatenate([[0.0], bottoms[:-1]])
    thick = bottoms - tops
    return thick / thick.sum()


def _depth_average_soil(short_name: str, cfg: Config) -> np.ndarray:
    """Depth-weighted mean of a 6-layer soil variable, cropped to UK, as float32 (H, W)."""
    da = open_var(short_name, cfg=cfg)
    # shape: (layer, lat, lon)
    sub = da.sel(lat=slice(cfg.lat_min, cfg.lat_max),
                 lon=slice(cfg.lon_min, cfg.lon_max))
    arr = sub.values.astype(np.float32)                  # (6, H, W)
    w = _soil_depth_weights().astype(np.float32)         # (6,)
    out = np.tensordot(w, arr, axes=(0, 0))              # (H, W)
    return out


# -- Main entry point -----------------------------------------------------
def build_feature_cube(cfg: Config = CFG) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Assemble the full UK feature cube.

    Returns
    -------
    X        : float32 (C, H, W) — feature channels in order cfg.feature_names
    y        : int64   (H, W)    — target PFT class in [0, NUM_CLASSES-1]; -1 where no label
    mask     : bool    (H, W)    — True where target is valid (vegetated land, not water)
    meta     : dict    — lat, lon coordinate arrays and provenance
    """
    log.info("Building UK feature cube: bbox lat=[%.1f,%.1f] lon=[%.1f,%.1f]",
             cfg.lat_min, cfg.lat_max, cfg.lon_min, cfg.lon_max)

    # ---------- Topography & canopy (plain subsets) ------------------------
    def _subset_f32(short: str) -> np.ndarray:
        return uk_subset(open_var(short, cfg=cfg), cfg=cfg).values.astype(np.float32)

    elevation   = _subset_f32("ELEVATION")
    slope       = _subset_f32("SLOPE")
    aspect_deg  = _subset_f32("ASPECT")
    stdev_elev  = _subset_f32("STDEV_ELEV")
    skyview     = _subset_f32("SKY_VIEW_FACTOR")
    canopy_top  = _subset_f32("CANOPY_HEIGHT_TOP")
    canopy_bot  = _subset_f32("CANOPY_HEIGHT_BOT")

    # Aspect is angular — decompose into sin/cos so the model sees a continuous topology.
    rad = np.deg2rad(aspect_deg, where=np.isfinite(aspect_deg))
    aspect_sin = np.sin(rad).astype(np.float32)
    aspect_cos = np.cos(rad).astype(np.float32)
    # ASPECT is undefined on flat terrain; leave NaN → imputed downstream.

    # ---------- Soil (depth-weighted means) -------------------------------
    clay_mean    = _depth_average_soil("PCT_CLAY", cfg)
    sand_mean    = _depth_average_soil("PCT_SAND", cfg)
    organic_mean = _depth_average_soil("ORGANIC",  cfg)

    # ---------- Context land-cover ----------------------------------------
    urban_da = open_var("PCT_URBAN", cfg=cfg)
    # The urban raster has a leading density-class dimension (TBD/HD/MD) — sum to
    # total urban fraction. The exact dim name varies across files, so take the
    # first non-spatial dim if present.
    non_spatial = [d for d in urban_da.dims if d not in ("lat", "lon")]
    if non_spatial:
        urban_da = urban_da.sum(dim=non_spatial[0], skipna=True)
    pct_urban = uk_subset(urban_da, cfg=cfg).values.astype(np.float32)

    channels = {
        "elevation":         elevation,
        "slope":             slope,
        "aspect_sin":        aspect_sin,
        "aspect_cos":        aspect_cos,
        "stdev_elev":        stdev_elev,
        "sky_view_factor":   skyview,
        "canopy_height_top": canopy_top,
        "canopy_height_bot": canopy_bot,
        "clay_mean":         clay_mean,
        "sand_mean":         sand_mean,
        "organic_mean":      organic_mean,
        "pct_urban":         pct_urban,
    }
    # Stack in the fixed channel order from cfg.feature_names.
    missing = [n for n in cfg.feature_names if n not in channels]
    if missing:
        raise RuntimeError(f"Feature names not assembled: {missing}")
    X = np.stack([channels[n] for n in cfg.feature_names], axis=0)  # (C, H, W)

    # ---------- Target and mask -------------------------------------------
    pft     = _subset_f32("PCT_NAT_PFT_INDEX")     # float 0..16
    natveg  = _subset_f32("PCT_NATVEG")            # 0 or 100
    lake    = _subset_f32("PCT_LAKE")              # 0 or 100
    wetland = _subset_f32("PCT_WETLAND")           # 0 or 100
    glacier = _subset_f32("PCT_GLACIER")           # 0 or 100

    mask = (natveg > 50) & (lake < 50) & (wetland < 50) & (glacier < 50) & np.isfinite(pft)
    y = np.where(mask, pft, -1).astype(np.int64)

    # ---------- Coordinates for reporting ---------------------------------
    elev_da = uk_subset(open_var("ELEVATION", cfg=cfg), cfg=cfg)
    meta = {
        "lat": elev_da.lat.values.astype(np.float32),
        "lon": elev_da.lon.values.astype(np.float32),
        "feature_names": list(cfg.feature_names),
        "bbox": (cfg.lat_min, cfg.lat_max, cfg.lon_min, cfg.lon_max),
    }

    log.info("Feature cube ready: X=%s y=%s  |  land pixels=%d / %d",
             X.shape, y.shape, int(mask.sum()), mask.size)
    return X, y, mask, meta


def save_cube(X: np.ndarray, y: np.ndarray, mask: np.ndarray, meta: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=X,
        y=y,
        mask=mask,
        lat=meta["lat"],
        lon=meta["lon"],
        feature_names=np.asarray(meta["feature_names"]),
        bbox=np.asarray(meta["bbox"]),
    )


def load_cube(path: Path):
    with np.load(path, allow_pickle=False) as f:
        return {
            "X": f["X"],
            "y": f["y"],
            "mask": f["mask"],
            "lat": f["lat"],
            "lon": f["lon"],
            "feature_names": [str(s) for s in f["feature_names"].tolist()],
            "bbox": tuple(f["bbox"].tolist()),
        }
