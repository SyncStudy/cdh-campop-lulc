"""Stage 02 — exploratory data analysis and visualisation.

Produces:
    outputs/figures/features_grid.png     — all input channels mapped
    outputs/figures/target_map.png        — PFT map with legend
    outputs/figures/class_histogram.png   — target class counts
    outputs/figures/feature_correlation.png
    outputs/figures/per_class_feature_box.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG, PFT_LABELS
from src.data_loader import load_cube
from src.utils import get_logger, set_seed


def _extent(bbox):
    lat_min, lat_max, lon_min, lon_max = bbox
    return [lon_min, lon_max, lat_min, lat_max]


def plot_feature_grid(cube, out_path: Path) -> None:
    X = cube["X"]
    names = cube["feature_names"]
    n = X.shape[0]
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), constrained_layout=True)
    axes = np.atleast_2d(axes)
    ext = _extent(cube["bbox"])
    for k, name in enumerate(names):
        ax = axes[k // cols, k % cols]
        arr = X[k]
        # robust colour scale per channel
        valid = arr[np.isfinite(arr)]
        if valid.size:
            lo, hi = np.percentile(valid, [2, 98])
        else:
            lo, hi = 0.0, 1.0
        im = ax.imshow(arr, extent=ext, origin="lower", vmin=lo, vmax=hi,
                       aspect="auto", cmap="viridis")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("lon"); ax.set_ylabel("lat")
        fig.colorbar(im, ax=ax, shrink=0.8)
    for k in range(n, rows * cols):
        axes[k // cols, k % cols].axis("off")
    fig.suptitle("UK feature stack — robust 2–98 percentile scaling per channel", fontsize=12)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_target_map(cube, out_path: Path) -> None:
    y = cube["y"]
    mask = cube["mask"]
    labels_in_order = [k for k in sorted(PFT_LABELS.keys())]
    present = sorted({int(v) for v in np.unique(y[mask])})
    cmap = plt.get_cmap("tab20", len(labels_in_order))
    disp = np.where(mask, y, np.nan)

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    im = ax.imshow(disp, extent=_extent(cube["bbox"]), origin="lower",
                   cmap=cmap, vmin=-0.5, vmax=len(labels_in_order) - 0.5, aspect="auto")
    ax.set_title("Target — Plant Functional Type index (2020), UK & Ireland")
    ax.set_xlabel("lon"); ax.set_ylabel("lat")

    # Legend: one handle per class actually present
    from matplotlib.patches import Patch
    handles = [Patch(color=cmap(k), label=f"{k}: {PFT_LABELS[k]}") for k in present]
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1.0), loc="upper left",
              fontsize=8, frameon=False)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_class_histogram(cube, out_path: Path) -> None:
    y = cube["y"]; mask = cube["mask"]
    vals, counts = np.unique(y[mask], return_counts=True)
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    bars = ax.bar([str(int(v)) for v in vals], counts, color="steelblue")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c, f"{c/total:.1%}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("PFT class id"); ax.set_ylabel("pixel count")
    ax.set_title(f"Class distribution on land pixels (total = {total:,})")
    ax.set_yscale("log")
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_feature_correlation(cube, out_path: Path) -> None:
    X = cube["X"]; mask = cube["mask"]
    names = cube["feature_names"]
    flat = X[:, mask]                     # (C, N)
    # Impute per-channel medians so nan pixels don't kill pearsonr
    for c in range(flat.shape[0]):
        col = flat[c]
        med = np.nanmedian(col)
        col[~np.isfinite(col)] = med
        flat[c] = col
    corr = np.corrcoef(flat)
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr[i,j]) > 0.5 else "black")
    ax.set_title("Pearson correlation of input features (land pixels)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_per_class_boxplots(cube, out_path: Path, features=("elevation", "slope",
                                                            "canopy_height_top",
                                                            "sand_mean")) -> None:
    X = cube["X"]; y = cube["y"]; mask = cube["mask"]
    names = cube["feature_names"]
    classes = sorted({int(v) for v in np.unique(y[mask])})
    n_feat = len(features)
    fig, axes = plt.subplots(1, n_feat, figsize=(4 * n_feat, 4.5), constrained_layout=True)
    if n_feat == 1:
        axes = [axes]
    for ax, fname in zip(axes, features):
        k = names.index(fname)
        data = []
        for c in classes:
            sel = mask & (y == c)
            vals = X[k][sel]
            vals = vals[np.isfinite(vals)]
            data.append(vals if vals.size else np.array([np.nan]))
        ax.boxplot(data, tick_labels=[str(c) for c in classes],
                   showfliers=False, patch_artist=True)
        ax.set_title(fname); ax.set_xlabel("PFT class")
    fig.suptitle("Per-class feature distributions (land pixels, outliers hidden)", fontsize=12)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, default=CFG.cube_npz)
    args = parser.parse_args()

    set_seed(CFG.seed)
    log = get_logger("02_eda")
    CFG.figures.mkdir(parents=True, exist_ok=True)
    cube = load_cube(args.cube)

    log.info("Plotting feature grid")
    plot_feature_grid(cube, CFG.figures / "features_grid.png")
    log.info("Plotting target map")
    plot_target_map(cube, CFG.figures / "target_map.png")
    log.info("Plotting class histogram")
    plot_class_histogram(cube, CFG.figures / "class_histogram.png")
    log.info("Plotting feature correlation")
    plot_feature_correlation(cube, CFG.figures / "feature_correlation.png")
    log.info("Plotting per-class boxplots")
    plot_per_class_boxplots(cube, CFG.figures / "per_class_feature_box.png")

    log.info("EDA figures written to %s", CFG.figures)


if __name__ == "__main__":
    main()
