"""Central configuration for the map-based land-cover segmentation project.

A single `Config` instance is imported by every script so that paths,
random seeds, the study bounding-box, and model hyper-parameters stay in sync.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/Volumes/Crucial/Geo/10815170")


# ---- Plant Functional Type labels (0-16) --------------------------------
PFT_LABELS = {
    0:  "bare soil",
    1:  "needleleaf evergreen, temperate",
    2:  "needleleaf evergreen, boreal",
    3:  "needleleaf deciduous",
    4:  "broadleaf evergreen, tropical",
    5:  "broadleaf evergreen, temperate",
    6:  "broadleaf deciduous, tropical",
    7:  "broadleaf deciduous, temperate",
    8:  "broadleaf deciduous, boreal",
    9:  "broadleaf evergreen shrub, temperate",
    10: "broadleaf deciduous shrub, temperate",
    11: "broadleaf deciduous shrub, boreal",
    12: "C3 grass, arctic",
    13: "C3 grass",
    14: "C4 grass",
    15: "crop",
    16: "irrigated cropland",
}
NUM_CLASSES = len(PFT_LABELS)  # 17


# ---- Soil 6-layer depths (metres, bottom) --------------------------------
# Layer thicknesses (weights for depth-average):  diff of cumulative depths.
SOIL_BOTTOM_DEPTHS_6 = (0.05, 0.15, 0.30, 0.60, 1.00, 2.00)


@dataclass(frozen=True)
class Config:
    # ---- Paths -----------------------------------------------------------
    data_root: Path = DATA_ROOT
    lulc_dir: Path = DATA_ROOT / "LULC"
    project_root: Path = PROJECT_ROOT
    outputs: Path = PROJECT_ROOT / "outputs"
    figures: Path = PROJECT_ROOT / "outputs" / "figures"
    models_dir: Path = PROJECT_ROOT / "outputs" / "models"
    reports_dir: Path = PROJECT_ROOT / "outputs" / "reports"
    cube_npz: Path = PROJECT_ROOT / "outputs" / "data" / "uk_cube.npz"

    # ---- Study region (UK + Ireland + shelf) -----------------------------
    lat_min: float = 49.0
    lat_max: float = 61.0
    lon_min: float = -11.0
    lon_max: float = 3.0

    # ---- Reproducibility -------------------------------------------------
    seed: int = 1337

    # ---- Spatial block split ---------------------------------------------
    block_size: int = 64
    split_train: float = 0.70
    split_val:   float = 0.15
    split_test:  float = 0.15

    # ---- CNN hyper-parameters --------------------------------------------
    patch_size: int = 128
    batch_size: int = 8
    epochs: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-5
    base_channels: int = 24   # U-Net base channel count
    num_workers: int = 0

    # ---- Feature list (channel order is stable) --------------------------
    feature_names: Tuple[str, ...] = field(default_factory=lambda: (
        "elevation",
        "slope",
        "aspect_sin",
        "aspect_cos",
        "stdev_elev",
        "sky_view_factor",
        "canopy_height_top",
        "canopy_height_bot",
        "clay_mean",
        "sand_mean",
        "organic_mean",
        "pct_urban",
    ))


CFG = Config()
