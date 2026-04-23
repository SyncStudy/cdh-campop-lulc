"""Stage 03 — classical baselines (pixel-wise Random Forest + HistGradientBoosting).

Reports:
    outputs/reports/baseline_metrics.json
    outputs/figures/confusion_baseline.png
    outputs/models/baseline.pkl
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG, NUM_CLASSES
from src.data_loader import load_cube
from src.preprocessing import ChannelScaler, spatial_block_split
from src.utils import (confusion_matrix, get_logger, macro_f1, overall_accuracy,
                       per_class_f1, per_class_iou, set_seed)


def _flatten(X_cube: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # (C, H, W) + (H, W) -> (N, C)
    return X_cube[:, mask].T.astype(np.float32)


def plot_cm(cm: np.ndarray, classes, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    # Row-normalise for readability
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{norm[i,j]:.2f}", ha="center", va="center",
                        color="white" if norm[i,j] > 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, default=CFG.cube_npz)
    parser.add_argument("--rf-trees", type=int, default=200)
    parser.add_argument("--hgb-iter",  type=int, default=200)
    parser.add_argument("--subsample-train", type=int, default=300_000,
                        help="Cap on training pixels for tractability (RF is O(N log N)).")
    args = parser.parse_args()

    log = get_logger("03_baseline")
    set_seed(CFG.seed)
    cube = load_cube(args.cube)
    X = cube["X"]; y = cube["y"]; mask = cube["mask"]

    # ---- Spatial block split ---------------------------------------------
    train_m, val_m, test_m = spatial_block_split(mask, cfg=CFG)
    log.info("Split sizes — train=%d  val=%d  test=%d",
             int(train_m.sum()), int(val_m.sum()), int(test_m.sum()))

    scaler = ChannelScaler.fit(X, train_m)
    Xs = scaler.transform(X)

    X_train = _flatten(Xs, train_m); y_train = y[train_m]
    X_test  = _flatten(Xs, test_m);  y_test  = y[test_m]

    # Subsample training pixels to a tractable size for RF
    rng = np.random.default_rng(CFG.seed)
    if X_train.shape[0] > args.subsample_train:
        idx = rng.choice(X_train.shape[0], size=args.subsample_train, replace=False)
        X_train = X_train[idx]; y_train = y_train[idx]
    log.info("Fitting on %d train pixels, %d features", X_train.shape[0], X_train.shape[1])

    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

    results: dict = {}

    # ---- Random Forest ----------------------------------------------------
    log.info("Training RandomForest (%d trees) …", args.rf_trees)
    rf = RandomForestClassifier(
        n_estimators=args.rf_trees,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=CFG.seed,
        class_weight="balanced_subsample",
    )
    rf.fit(X_train, y_train)
    y_hat_rf = rf.predict(X_test)
    cm_rf = confusion_matrix(y_test, y_hat_rf, NUM_CLASSES)
    results["random_forest"] = {
        "overall_accuracy": overall_accuracy(cm_rf),
        "macro_f1":         macro_f1(cm_rf),
        "per_class_f1":     {int(k): float(v) for k, v in enumerate(per_class_f1(cm_rf))
                             if not np.isnan(v)},
        "per_class_iou":    {int(k): float(v) for k, v in enumerate(per_class_iou(cm_rf))
                             if not np.isnan(v)},
    }
    log.info("RF  acc=%.3f  macroF1=%.3f",
             results["random_forest"]["overall_accuracy"],
             results["random_forest"]["macro_f1"])

    # ---- HistGradientBoosting --------------------------------------------
    log.info("Training HistGradientBoosting (%d iter) …", args.hgb_iter)
    hgb = HistGradientBoostingClassifier(
        max_iter=args.hgb_iter,
        learning_rate=0.1,
        max_depth=None,
        min_samples_leaf=20,
        random_state=CFG.seed,
    )
    hgb.fit(X_train, y_train)
    y_hat_hgb = hgb.predict(X_test)
    cm_hgb = confusion_matrix(y_test, y_hat_hgb, NUM_CLASSES)
    results["hist_gradient_boosting"] = {
        "overall_accuracy": overall_accuracy(cm_hgb),
        "macro_f1":         macro_f1(cm_hgb),
        "per_class_f1":     {int(k): float(v) for k, v in enumerate(per_class_f1(cm_hgb))
                             if not np.isnan(v)},
        "per_class_iou":    {int(k): float(v) for k, v in enumerate(per_class_iou(cm_hgb))
                             if not np.isnan(v)},
    }
    log.info("HGB acc=%.3f  macroF1=%.3f",
             results["hist_gradient_boosting"]["overall_accuracy"],
             results["hist_gradient_boosting"]["macro_f1"])

    # ---- Persist ----------------------------------------------------------
    CFG.models_dir.mkdir(parents=True, exist_ok=True)
    CFG.reports_dir.mkdir(parents=True, exist_ok=True)

    with open(CFG.models_dir / "baseline.pkl", "wb") as f:
        pickle.dump({"random_forest": rf, "hist_gradient_boosting": hgb,
                     "scaler": scaler}, f)
    with open(CFG.reports_dir / "baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    present = sorted({int(v) for v in np.unique(y_test)})
    sub_cm_rf  = cm_rf[np.ix_(present, present)]
    sub_cm_hgb = cm_hgb[np.ix_(present, present)]
    plot_cm(sub_cm_rf,  present, CFG.figures / "confusion_baseline_rf.png",
            "Baseline — Random Forest (row-normalised)")
    plot_cm(sub_cm_hgb, present, CFG.figures / "confusion_baseline_hgb.png",
            "Baseline — HistGradientBoosting (row-normalised)")
    log.info("Saved baselines + metrics.")


if __name__ == "__main__":
    main()
