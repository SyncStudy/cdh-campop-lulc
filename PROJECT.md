# Project Specification

*Semantic segmentation of plant-functional-type from multi-channel geospatial rasters as a proxy for map-based document analysis.*

## 1. Construct mapping — job advert → this project

The advertised post is for applied computer vision on **map-based planning documents**. Planning documents are raster images carrying spatially-registered categorical and continuous information; the task is to read them and emit structured outputs.

The construct we need to demonstrate is: *"treat a geospatial raster as a multi-channel image and produce a per-pixel structured label."* The table below shows how each feature of the real job maps onto a directly analogous feature of this proxy.

| Construct from the advert                    | Realisation in this project                                                    |
| --------------------------------------------- | ------------------------------------------------------------------------------ |
| Map-based document (scanned planning map)     | Multi-channel raster stack over the UK at 1 km resolution                      |
| Structured information to extract             | Plant-functional-type class per pixel (17-way categorical)                     |
| Scale (continent-wide / national archive)     | 1680 × 1440 pixels ≈ 2.4 M cells; pipeline streams tiles for CNN inference     |
| Need for robust ML pipeline                   | `src/` package, `scripts/` orchestration, unit tests, deterministic seeds      |
| Model evaluation for accuracy and reliability | Spatial block cross-validation, per-class F1 and IoU, confusion matrices       |
| Geospatial data / GIS                         | NetCDF-4 rasters via `xarray`, lat/lon slicing, georeferenced output maps      |
| Prototype → practical workflow                | Numbered reproducible scripts; outputs materialise to `outputs/` deterministically |

## 2. Mathematical formulation

### 2.1 Per-pixel classification

Let the study region be a lat–lon grid `Ω ⊂ ℤ²` of size `H × W`. For each pixel `(i,j) ∈ Ω` we observe a feature vector

$$
\mathbf{x}_{ij} \in \mathbb{R}^{C}, \qquad C = \text{number of input channels}
$$

and (over the *vegetated-land* mask `M ⊆ Ω`) a target class

$$
y_{ij} \in \{0, 1, \dots, K-1\}, \qquad K = 17 \text{ (plant-functional-type index)}.
$$

We seek a mapping `f_\theta : \mathbb{R}^{C} \to \Delta^{K-1}` such that the expected cross-entropy over `M` is minimised:

$$
\mathcal{L}(\theta) \;=\; \frac{1}{|M|}\sum_{(i,j)\in M} -\log\bigl(f_\theta(\mathbf{x}_{ij})\bigr)_{y_{ij}}.
$$

Two families of estimators are compared:

- **Pixel-wise baseline.** `f_\theta` ignores spatial structure; each pixel is classified independently.
  - Random Forest: `f_\theta(x) = \frac{1}{B}\sum_{b=1}^B p_b(x)` with `p_b` a decision-tree softmax.
  - Histogram-Gradient-Boosted trees: `f_\theta(x) = \mathrm{softmax}\bigl(\sum_{m=1}^M \eta\, h_m(x)\bigr)`, `h_m` fitted to the negative gradient of multinomial deviance.
- **Convolutional baseline.** `f_\theta` takes a patch `X_{B} \in \mathbb{R}^{C\times h\times w}` and returns a per-pixel class tensor. We use a U-Net of depth 3:

$$
\mathbf{z}^{(\ell)} = \mathrm{Conv}_{3\times3}\bigl(\mathrm{BN}(\mathrm{ReLU}(\mathbf{z}^{(\ell-1)}))\bigr), \qquad
\mathbf{u}^{(\ell)} = \mathrm{ConvT}_{2\times2}\bigl(\mathbf{u}^{(\ell+1)}\bigr) \oplus \mathbf{z}^{(\ell)}
$$

with a 1×1 convolution to `K` logits in the final layer. Loss: pixel-mean cross-entropy with `ignore_index = -1` on the masked complement.

### 2.2 Honest generalisation via spatial block CV

Because neighbouring pixels are spatially auto-correlated, an i.i.d. pixel split gives optimistically biased error estimates. We therefore tile the grid into disjoint blocks of size `b × b` (default `b = 64`) and assign each block to train / val / test with fixed proportions `(0.70, 0.15, 0.15)` using a seeded random permutation. The loss and metrics reported in `outputs/reports/` are always computed on the held-out spatial blocks.

### 2.3 Metrics

For class `k ∈ {0,…,K-1}` let `TP_k, FP_k, FN_k` denote counts on the test mask. We report:

- Overall accuracy `(\sum_k TP_k) / |test|`
- Macro-F1 `\frac{1}{K'}\sum_{k\in K'} \frac{2 TP_k}{2 TP_k + FP_k + FN_k}` where `K'` is the set of classes actually present
- Per-class IoU `IoU_k = TP_k / (TP_k + FP_k + FN_k)` and the mean-IoU
- Confusion matrix, both absolute and row-normalised

## 3. Independent vs. dependent variables

### 3.1 Independent variables `X` — `C ≈ 12` channels

| Group  | Channel                | Unit      | Static? | File                                  |
| ------ | ---------------------- | --------- | ------- | ------------------------------------- |
| Topo   | `elevation`            | m         | yes     | `ELEVATION_1k_c230606.nc`             |
| Topo   | `slope`                | degrees   | yes     | `SLOPE_1k_c230606.nc`                 |
| Topo   | `aspect_sin`           | unit-free | derived | from `ASPECT_1k_c230606.nc`           |
| Topo   | `aspect_cos`           | unit-free | derived | from `ASPECT_1k_c230606.nc`           |
| Topo   | `stdev_elev`           | m         | yes     | `STDEV_ELEV_1k_c230606.nc`            |
| Topo   | `sky_view_factor`      | unit-free | yes     | `SKY_VIEW_FACTOR_1k_c230606.nc`       |
| Canopy | `canopy_height_top`    | m         | yes     | `CANOPY_HEIGHT_TOP_1k_c230606.nc`     |
| Canopy | `canopy_height_bot`    | m         | yes     | `CANOPY_HEIGHT_BOT_1k_c230606.nc`     |
| Soil   | `clay_mean`            | %         | weighted-mean over 6 depths | `PCT_CLAY_6layer_1k_c230606.nc`   |
| Soil   | `sand_mean`            | %         | weighted-mean over 6 depths | `PCT_SAND_6layer_1k_c230606.nc`   |
| Soil   | `organic_mean`         | kg/m³     | weighted-mean over 6 depths | `ORGANIC_6layer_1k_c230606.nc`    |
| Context| `pct_urban`            | %         | 2020    | `PCT_URBAN_2020_1k_c230606.nc`        |

Aspect is decomposed into `(sin, cos)` to respect the circular angular topology. Layered soil variables are collapsed to a depth-weighted mean (weights ∝ layer thickness) so that the model sees one scalar per property per pixel.

### 3.2 Dependent variable `y`

`PCT_NAT_PFT_INDEX_2020` — integer code in `{0, …, 16}`, defined on the vegetated-land mask

$$
M = \{(i,j) : \text{PCT\_NATVEG}_{ij} > 0 \text{ and } \text{PCT\_LAKE}_{ij} = 0 \text{ and } \text{PCT\_WETLAND}_{ij} = 0\}.
$$

Classes present in the UK study region (sparse set, determined at data-prep time): a subset of `{0, 1, 2, 3, 5, 7, 8, 11, 12, 13, 14, 15}` — bare soil, needleleaf conifers, broadleaf deciduous, deciduous shrubs, grasses, and crops. The full 17-way head is kept for portability but only the present-class subset contributes to loss.

## 4. Pipeline and reproducibility

All scripts are parameterised by a single `src.config.Config` dataclass. Every figure and every reported number is regenerable from the scripts in order. Random seeds are fixed (`SEED = 1337`). A full end-to-end run, CPU-only, takes on the order of a few minutes.
