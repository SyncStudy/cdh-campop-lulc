# Map-Based Semantic Segmentation of Land Cover from Geospatial Rasters

An applied machine-learning project that treats a stack of 1 km global
land-surface rasters as a multi-channel image and learns to predict
Plant Functional Type (PFT) class per land pixel over Great Britain,
Ireland, and the surrounding continental shelf.

## Task in one line

Given a stack of topography, canopy and soil rasters over Great Britain
& Ireland at 1 km resolution, predict the PFT class of each land pixel.

## Research questions

| Question | Method |
| --- | --- |
| Can a CNN match pixel-wise classical baselines on a sparse, imbalanced 17-way geospatial target? | Depth-3 U-Net vs. Random Forest + HistGradientBoosting |
| How much does a naive random-pixel train/test split overstate accuracy on spatially-autocorrelated data? | Explicit spatial-block cross-validation, with a block-size sensitivity sweep |
| Which channels of a multi-layer raster stack carry the most class-relevant signal? | Permutation importance, impurity importance, and mutual information |
| Are the predicted probabilities trustworthy? | Reliability diagram and expected calibration error |
| What is inference cost at continent scale? | Throughput benchmark (pixels / s) for each model |

## Data

1 km global land-surface parameters (Li, Bisht, & Leung, 2024), NetCDF-4:

- **Topography (6 layers):** elevation, slope, aspect, std-dev of elevation, sky-view factor, terrain configuration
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
scripts/07_deep_analysis.py  # bootstrap CIs, feature importance, calibration, sensitivity, throughput
```

All scripts are idempotent and self-documenting (`python scripts/01_prepare_data.py --help`).

## Engineering standards

- Pure-function core (`src/`) separated from orchestration (`scripts/`)
- Deterministic seeding, spatial block cross-validation to avoid autocorrelation leakage
- Unit tests under `tests/`
- Explicit `requirements.txt`
- Every figure and every reported number is regenerable from code
- No notebooks in the critical path — scripts are the source of truth

## Full write-up

See [`PROJECT.md`](./PROJECT.md) for the mathematical formulation, variable
definitions, and method details.
