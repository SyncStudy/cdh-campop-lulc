"""Stage 05 — evaluate baseline and U-Net on the held-out spatial test blocks.

Produces:
    outputs/reports/final_metrics.json
    outputs/reports/final_report.md
    outputs/figures/confusion_unet.png
    outputs/figures/prediction_vs_truth.png
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG, NUM_CLASSES, PFT_LABELS
from src.data_loader import load_cube
from src.models import UNet
from src.preprocessing import ChannelScaler, spatial_block_split
from src.utils import (confusion_matrix, get_logger, macro_f1, overall_accuracy,
                       per_class_f1, per_class_iou, set_seed)


def plot_cm(cm: np.ndarray, classes, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{norm[i,j]:.2f}", ha="center", va="center",
                        color="white" if norm[i,j] > 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(out_path, dpi=140); plt.close(fig)


def tile_predict(model, Xs, patch, device, num_classes):
    """Run the U-Net over the full (C, H, W) cube in tiles and return argmax map."""
    model.eval()
    C, H, W = Xs.shape
    pred = np.zeros((H, W), dtype=np.int64)
    with torch.no_grad():
        for r0 in range(0, H, patch):
            for c0 in range(0, W, patch):
                r1 = min(r0 + patch, H); c1 = min(c0 + patch, W)
                # pad to patch×patch
                buf = np.zeros((C, patch, patch), dtype=np.float32)
                buf[:, :r1 - r0, :c1 - c0] = Xs[:, r0:r1, c0:c1]
                t = torch.from_numpy(buf).unsqueeze(0).to(device)
                logits = model(t)[0].cpu().numpy()       # (K, p, p)
                p = logits.argmax(axis=0)
                pred[r0:r1, c0:c1] = p[:r1 - r0, :c1 - c0]
    return pred


def render_sxs(cube, y_true, y_pred_unet, test_m, out_path: Path) -> None:
    """Side-by-side qualitative map: true / U-Net prediction / error, restricted to test blocks.

    * Panels 1 and 2 share a categorical PFT colour scheme.
    * Panel 3 highlights per-pixel agreement (grey = correct, red = wrong) so
      disagreement is visually unambiguous even when adjacent class ids render
      in similar hues.
    * The geographic aspect ratio is set from the mean latitude so the UK is
      not stretched.
    """
    from matplotlib.patches import Patch
    labels = [k for k in sorted(PFT_LABELS.keys())]
    # Use a large discrete palette so adjacent ids are visually distinct.
    cmap = plt.get_cmap("tab20", len(labels))

    disp_true = np.where(test_m, y_true, np.nan).astype(float)
    disp_pred = np.where(test_m, y_pred_unet, np.nan).astype(float)
    agree = (y_true == y_pred_unet).astype(float)
    disp_err = np.where(test_m, 1.0 - agree, np.nan)   # 0 = correct, 1 = wrong

    lat_min, lat_max, lon_min, lon_max = cube["bbox"]
    ext = [lon_min, lon_max, lat_min, lat_max]
    # Correct aspect at mid-latitude so 1° lon ≠ 1° lat visually.
    lat_mid = 0.5 * (lat_min + lat_max)
    geo_aspect = 1.0 / np.cos(np.deg2rad(lat_mid))

    fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)

    for ax, img, title in [
        (axes[0], disp_true, "Ground truth (test blocks only)"),
        (axes[1], disp_pred, "U-Net prediction (test blocks only)"),
    ]:
        ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5,
                  extent=ext, origin="lower", aspect=geo_aspect, interpolation="nearest")
        ax.set_title(title); ax.set_xlabel("lon"); ax.set_ylabel("lat")

    # Third panel: error map on the same test pixels.
    err_cmap = plt.get_cmap("RdGy_r").copy()
    im_err = axes[2].imshow(disp_err, cmap=err_cmap, vmin=0, vmax=1,
                            extent=ext, origin="lower", aspect=geo_aspect,
                            interpolation="nearest")
    n_err = int(np.nansum(disp_err))
    n_tot = int(test_m.sum())
    axes[2].set_title(f"U-Net errors (red = misclassified)\n"
                      f"{n_err:,} / {n_tot:,} wrong  ({n_err / n_tot:.1%})")
    axes[2].set_xlabel("lon"); axes[2].set_ylabel("lat")

    present = sorted({int(v) for v in np.unique(y_true[test_m])})
    handles = [Patch(color=cmap(k), label=f"{k}: {PFT_LABELS[k]}") for k in present]
    axes[1].legend(handles=handles, bbox_to_anchor=(1.02, 1.0), loc="upper left",
                   fontsize=8, frameon=False)

    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, default=CFG.cube_npz)
    parser.add_argument("--unet", type=Path, default=CFG.models_dir / "unet.pt")
    parser.add_argument("--baseline", type=Path, default=CFG.models_dir / "baseline.pkl")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    log = get_logger("05_evaluate")
    set_seed(CFG.seed)
    cube = load_cube(args.cube)
    X = cube["X"]; y = cube["y"]; mask = cube["mask"]
    train_m, val_m, test_m = spatial_block_split(mask, cfg=CFG)

    # ---- Baseline (already trained with same split + scaler) --------------
    with open(args.baseline, "rb") as f:
        blob = pickle.load(f)
    scaler: ChannelScaler = blob["scaler"]
    Xs = scaler.transform(X)

    results = {}

    # RF on test pixels
    rf = blob["random_forest"]
    X_test = Xs[:, test_m].T
    y_test = y[test_m]
    y_hat_rf = rf.predict(X_test)
    cm_rf = confusion_matrix(y_test, y_hat_rf, NUM_CLASSES)
    results["random_forest"] = {
        "overall_accuracy": overall_accuracy(cm_rf),
        "macro_f1":         macro_f1(cm_rf),
        "macro_iou":        float(np.nanmean(per_class_iou(cm_rf))),
    }

    # HGB on test pixels
    hgb = blob["hist_gradient_boosting"]
    y_hat_hgb = hgb.predict(X_test)
    cm_hgb = confusion_matrix(y_test, y_hat_hgb, NUM_CLASSES)
    results["hist_gradient_boosting"] = {
        "overall_accuracy": overall_accuracy(cm_hgb),
        "macro_f1":         macro_f1(cm_hgb),
        "macro_iou":        float(np.nanmean(per_class_iou(cm_hgb))),
    }

    # ---- U-Net ------------------------------------------------------------
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log.info("U-Net eval on device=%s", device)

    ckpt = torch.load(args.unet, map_location=device, weights_only=False)
    model = UNet(in_channels=ckpt["in_channels"], num_classes=ckpt["num_classes"],
                 base=ckpt["base"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    y_pred_map = tile_predict(model, Xs, CFG.patch_size, device, NUM_CLASSES)

    y_hat_cnn = y_pred_map[test_m]
    cm_cnn = confusion_matrix(y[test_m], y_hat_cnn, NUM_CLASSES)
    results["unet"] = {
        "overall_accuracy": overall_accuracy(cm_cnn),
        "macro_f1":         macro_f1(cm_cnn),
        "macro_iou":        float(np.nanmean(per_class_iou(cm_cnn))),
        "per_class_f1":     {int(k): float(v) for k, v in enumerate(per_class_f1(cm_cnn))
                             if not np.isnan(v)},
        "per_class_iou":    {int(k): float(v) for k, v in enumerate(per_class_iou(cm_cnn))
                             if not np.isnan(v)},
    }

    # ---- Figures ----------------------------------------------------------
    present = sorted({int(v) for v in np.unique(y[test_m])})
    sub_cm_cnn = cm_cnn[np.ix_(present, present)]
    plot_cm(sub_cm_cnn, present,
            CFG.figures / "confusion_unet.png",
            "U-Net — test-set confusion (row-normalised)")

    render_sxs(cube, y, y_pred_map, test_m, CFG.figures / "prediction_vs_truth.png")

    # ---- Save reports -----------------------------------------------------
    CFG.reports_dir.mkdir(parents=True, exist_ok=True)
    with open(CFG.reports_dir / "final_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    lines = ["# Final evaluation report", "",
             f"Study region: bbox lat [{cube['bbox'][0]:.1f}, {cube['bbox'][1]:.1f}], "
             f"lon [{cube['bbox'][2]:.1f}, {cube['bbox'][3]:.1f}].",
             f"Test pixels (spatial blocks): **{int(test_m.sum()):,}**.",
             "",
             "| Model | Overall acc | Macro-F1 | Macro-IoU |",
             "| --- | --- | --- | --- |"]
    for name in ("random_forest", "hist_gradient_boosting", "unet"):
        r = results[name]
        lines.append(f"| {name} | {r['overall_accuracy']:.3f} | {r['macro_f1']:.3f} | "
                     f"{r['macro_iou']:.3f} |")
    lines += ["", "## Per-class IoU (U-Net)", "",
              "| class id | label | IoU |", "| --- | --- | --- |"]
    for k, v in sorted(results["unet"]["per_class_iou"].items()):
        lines.append(f"| {k} | {PFT_LABELS[int(k)]} | {v:.3f} |")
    (CFG.reports_dir / "final_report.md").write_text("\n".join(lines))

    for name in ("random_forest", "hist_gradient_boosting", "unet"):
        r = results[name]
        log.info("%-22s  acc=%.3f  macroF1=%.3f  mIoU=%.3f", name,
                 r["overall_accuracy"], r["macro_f1"], r["macro_iou"])
    log.info("Wrote final_report.md, final_metrics.json, confusion_unet.png, prediction_vs_truth.png")


if __name__ == "__main__":
    main()
