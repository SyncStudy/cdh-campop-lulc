# Map-Based Semantic Segmentation of Land Cover from Geospatial Rasters

A portfolio project demonstrating applied computer vision, geospatial data handling, and rigorous ML engineering for the **CDH / CAMPOP Machine Learning Engineer** post (Cambridge Digital Humanities, 2026).

The task is framed to mirror the advertised role — *"extracting information from map-based planning documents at scale"* — by treating a stack of geospatial rasters as a multi-channel image and learning to segment land-cover class per pixel.

## Task in one line

Given a stack of topography, canopy and soil rasters over Great Britain & Ireland at 1 km resolution, predict the Plant Functional Type (PFT) class of each land pixel.

## Why this exercises the job's stated skills

| Advert requirement                              | How this project exercises it                           |
| ----------------------------------------------- | ------------------------------------------------------- |
| Computer vision                                 | Semantic segmentation with a U-Net in PyTorch           |
| Machine learning pipelines in Python            | `src/` package, deterministic scripts, unit tests       |
| Map-based image analysis                        | NetCDF rasters read, cropped, aligned, stacked as image |
| Geospatial data / GIS (desirable)               | `xarray` + lat/lon slicing, UK bounding box             |
| Broader ML beyond CV (desirable)                | Classical baselines (Random Forest, HistGB) for comparison |
| Independence, prototype → practical workflow    | Reproducible scripts 01–06 that run end-to-end          |

## Data

1 km global land-surface parameters from PNNL (Li & Bisht, 2024), NetCDF-4:

- **Topography (5 layers):** elevation, slope, aspect, std-dev of elevation, sky-view factor, terrain configuration
- **Canopy (2 layers):** top and bottom canopy height
- **Soil (3 layers × 6 depths → 3 depth-weighted means):** organic density, % clay, % sand
- **Land-cover context (4 layers):** % natural vegetation, % urban, % lake, % wetland
- **Target:** `PCT_NAT_PFT_INDEX` — a 17-class plant-functional-type label per 1 km cell

Study region: `lon ∈ [-11°, 3°]`, `lat ∈ [49°, 61°]` (Great Britain, Ireland, surrounding shelf), 1680 × 1440 pixels.

## Reproducible pipeline

```
scripts/01_prepare_data.py   # build the UK feature cube → outputs/data/uk_cube.npz
scripts/02_eda.py            # maps, histograms, correlations → outputs/figures/
scripts/03_train_baseline.py # RandomForest + HistGradientBoosting → outputs/models/baseline.pkl
scripts/04_train_cnn.py      # U-Net semantic segmentation → outputs/models/unet.pt
scripts/05_evaluate.py       # side-by-side maps + metrics → outputs/reports/
scripts/06_update_cv.py      # splice real project results into Dequn_Teng_CV_CDH_CAMPOP.docx
```

All scripts are idempotent and self-documenting (`python scripts/01_prepare_data.py --help`).

## Software engineering standards observed

- Pure-function core (`src/`) separated from orchestration (`scripts/`)
- Deterministic seeding, spatial block cross-validation to avoid autocorrelation leakage
- Unit tests under `tests/`
- Explicit `requirements.txt`
- Every figure and report is regenerable from code
- No notebooks in the critical path — scripts are the source of truth

## Full write-up

See [`PROJECT.md`](./PROJECT.md) for the construct mapping, mathematical formulation, and results tables.
