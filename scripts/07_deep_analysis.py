"""Stage 07 — deeper, data-driven analysis of the UK land-cover models.

Every number produced here is written to ``outputs/reports/analysis.json``
as the single canonical artefact that the LaTeX report consumes. Figures
are written to ``outputs/figures/``. This script is deterministic (seeded
from ``CFG.seed``) and runs in a few minutes on CPU.

Sections
--------
A. Class distribution, majority baseline, Cohen's kappa.
B. Bootstrap 95% CIs for overall accuracy and macro-F1 (all three models).
C. Per-class precision / recall / F1 / IoU / support, for all three models.
D. Spatial-block vs random-pixel split comparison on the same RF (leakage demo).
E. Permutation feature importance on the RF (test set).
F. Mutual information between each feature and the target.
G. RF probability calibration: reliability diagram + expected-calibration-error.
H. Spatial error maps for RF and U-Net (errors on the held-out test blocks).
I. Spatial-block-size sensitivity sweep.
J. Random Forest learning curve.
K. Inference throughput (pixels / second) for RF, HGB, U-Net.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

log = get_logger("07_deep_analysis")


# ---- helpers --------------------------------------------------------------
def per_class_support(cm: np.ndarray) -> np.ndarray:
    return cm.sum(axis=1)


def per_class_precision(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    denom = tp + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fn = cm.sum(axis=1) - tp
    denom = tp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def cohen_kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    row = cm.sum(axis=1) / n
    col = cm.sum(axis=0) / n
    pe = float((row * col).sum())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                 n_iter: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> Dict[str, Tuple[float, float]]:
    """Return {'accuracy': (lo, hi), 'macro_f1': (lo, hi)} bootstrap CIs."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = np.empty(n_iter, dtype=np.float64)
    mf1s = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        idx = rng.integers(0, n, size=n)
        cm = confusion_matrix(y_true[idx], y_pred[idx], NUM_CLASSES)
        accs[i] = overall_accuracy(cm)
        mf1s[i] = macro_f1(cm)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "accuracy": (float(np.percentile(accs, lo)), float(np.percentile(accs, hi))),
        "macro_f1": (float(np.percentile(mf1s, lo)), float(np.percentile(mf1s, hi))),
    }


def random_pixel_split(mask: np.ndarray, seed: int, train_frac=0.70, val_frac=0.15):
    """I.i.d. per-pixel 3-way split (deliberately leaky, for comparison only)."""
    H, W = mask.shape
    flat = mask.ravel()
    idx_land = np.flatnonzero(flat)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(idx_land))
    n_tr = int(round(train_frac * len(idx_land)))
    n_va = int(round(val_frac   * len(idx_land)))
    tr_idx = idx_land[perm[:n_tr]]
    va_idx = idx_land[perm[n_tr:n_tr + n_va]]
    te_idx = idx_land[perm[n_tr + n_va:]]

    def _to_mask(ix):
        m = np.zeros(H * W, dtype=bool); m[ix] = True
        return m.reshape(H, W)
    return _to_mask(tr_idx), _to_mask(va_idx), _to_mask(te_idx)


def ece(probs: np.ndarray, preds: np.ndarray, truth: np.ndarray, bins: int = 10) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Expected calibration error on top-class confidence (Guo et al. 2017)."""
    conf = probs.max(axis=1)
    correct = (preds == truth).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    mean_conf = np.zeros(bins); mean_acc = np.zeros(bins); counts = np.zeros(bins)
    total = 0.0
    N = len(conf)
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        sel = (conf >= lo) & (conf < hi if b < bins - 1 else conf <= hi)
        if sel.sum() == 0:
            continue
        mean_conf[b] = conf[sel].mean()
        mean_acc[b]  = correct[sel].mean()
        counts[b]    = sel.sum()
        total += sel.sum() / N * abs(mean_acc[b] - mean_conf[b])
    return float(total), mean_conf, mean_acc, counts


# ---- main -----------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, default=CFG.cube_npz)
    parser.add_argument("--baseline", type=Path, default=CFG.models_dir / "baseline.pkl")
    parser.add_argument("--unet", type=Path, default=CFG.models_dir / "unet.pt")
    parser.add_argument("--bootstrap-iter", type=int, default=1000)
    parser.add_argument("--mi-subsample", type=int, default=50_000)
    parser.add_argument("--perm-n-repeats", type=int, default=5)
    args = parser.parse_args()

    set_seed(CFG.seed)
    cube = load_cube(args.cube)
    X = cube["X"]; y = cube["y"]; mask = cube["mask"]
    feature_names = list(cube["feature_names"])

    train_m, val_m, test_m = spatial_block_split(mask, cfg=CFG)

    with open(args.baseline, "rb") as f:
        blob = pickle.load(f)
    rf  = blob["random_forest"]
    hgb = blob["hist_gradient_boosting"]
    scaler: ChannelScaler = blob["scaler"]
    Xs = scaler.transform(X)

    # U-Net
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(args.unet, map_location=device, weights_only=False)
    unet = UNet(in_channels=ckpt["in_channels"], num_classes=ckpt["num_classes"],
                base=ckpt["base"]).to(device)
    unet.load_state_dict(ckpt["state_dict"])
    unet.eval()

    X_train = Xs[:, train_m].T; y_train = y[train_m]
    X_test  = Xs[:, test_m].T;  y_test  = y[test_m]

    # U-Net full-grid prediction
    def _tile_predict(model, Xs_, patch, device):
        C, H, W = Xs_.shape
        pred = np.zeros((H, W), dtype=np.int64)
        with torch.no_grad():
            for r0 in range(0, H, patch):
                for c0 in range(0, W, patch):
                    r1 = min(r0 + patch, H); c1 = min(c0 + patch, W)
                    buf = np.zeros((C, patch, patch), dtype=np.float32)
                    buf[:, :r1 - r0, :c1 - c0] = Xs_[:, r0:r1, c0:c1]
                    t = torch.from_numpy(buf).unsqueeze(0).to(device)
                    logits = model(t)[0].cpu().numpy()
                    pr = logits.argmax(axis=0)
                    pred[r0:r1, c0:c1] = pr[:r1 - r0, :c1 - c0]
        return pred

    log.info("Running U-Net over full cube ...")
    unet_pred_map = _tile_predict(unet, Xs, CFG.patch_size, device)

    # Predictions restricted to test
    y_pred_rf  = rf.predict(X_test)
    y_pred_hgb = hgb.predict(X_test)
    y_pred_un  = unet_pred_map[test_m]

    preds_by_model = {
        "random_forest":            y_pred_rf,
        "hist_gradient_boosting":   y_pred_hgb,
        "unet":                     y_pred_un,
    }

    present = sorted({int(v) for v in np.unique(y_test)})
    analysis: Dict = {
        "meta": {
            "n_test_pixels": int(test_m.sum()),
            "n_train_pixels": int(train_m.sum()),
            "n_val_pixels":   int(val_m.sum()),
            "n_land_pixels":  int(mask.sum()),
            "classes_present": present,
            "class_labels":    {int(k): PFT_LABELS[int(k)] for k in present},
            "feature_names":   feature_names,
            "study_bbox":      list(cube["bbox"]),
            "seed":            CFG.seed,
            "block_size":      CFG.block_size,
        },
    }

    # ---- A. Class distribution & majority baseline -----------------------
    vals, cnts = np.unique(y_test, return_counts=True)
    class_dist = {int(v): int(c) for v, c in zip(vals, cnts)}
    tot = int(cnts.sum())
    majority_class = int(vals[np.argmax(cnts)])
    majority_acc = float(cnts.max() / tot)
    analysis["class_distribution"] = {
        "test_counts":     class_dist,
        "test_proportions": {int(v): float(c / tot) for v, c in zip(vals, cnts)},
        "majority_class":       majority_class,
        "majority_baseline_accuracy": majority_acc,
        "n_classes_present": len(vals),
    }
    log.info("Majority-class baseline accuracy on test = %.3f (class=%d)",
             majority_acc, majority_class)

    # ---- B + C. Main + per-class metrics with bootstrap CI ---------------
    models_block: Dict = {}
    for name, ypred in preds_by_model.items():
        cm = confusion_matrix(y_test, ypred, NUM_CLASSES)
        prec = per_class_precision(cm); rec = per_class_recall(cm)
        f1   = per_class_f1(cm);        iou = per_class_iou(cm)
        sup  = per_class_support(cm)
        ci   = bootstrap_ci(y_test, ypred, n_iter=args.bootstrap_iter, seed=CFG.seed)
        models_block[name] = {
            "overall_accuracy": overall_accuracy(cm),
            "macro_f1":         macro_f1(cm),
            "macro_iou":        float(np.nanmean(iou)),
            "cohen_kappa":      cohen_kappa(cm),
            "bootstrap_ci_95": {
                "accuracy":  [ci["accuracy"][0], ci["accuracy"][1]],
                "macro_f1":  [ci["macro_f1"][0], ci["macro_f1"][1]],
            },
            "per_class": {
                int(c): {
                    "precision": (None if np.isnan(prec[c]) else float(prec[c])),
                    "recall":    (None if np.isnan(rec[c])  else float(rec[c])),
                    "f1":        (None if np.isnan(f1[c])   else float(f1[c])),
                    "iou":       (None if np.isnan(iou[c])  else float(iou[c])),
                    "support":   int(sup[c]),
                } for c in present
            },
        }
        log.info("%-24s acc=%.3f  macroF1=%.3f  kappa=%.3f  "
                 "[acc CI %.3f,%.3f] [F1 CI %.3f,%.3f]",
                 name,
                 models_block[name]["overall_accuracy"],
                 models_block[name]["macro_f1"],
                 models_block[name]["cohen_kappa"],
                 ci["accuracy"][0], ci["accuracy"][1],
                 ci["macro_f1"][0], ci["macro_f1"][1])
    analysis["models"] = models_block

    # ---- D. Spatial vs random split on the same RF -----------------------
    from sklearn.ensemble import RandomForestClassifier
    log.info("D. Comparing spatial-block vs random-pixel split on a fresh RF ...")

    # Use a smaller RF for speed (10 trees) just to illustrate the gap.
    SMALL_RF = dict(n_estimators=60, min_samples_leaf=5, n_jobs=-1,
                    random_state=CFG.seed, class_weight="balanced_subsample")
    SUBSAMPLE = 200_000

    def _fit_eval(tr_m, te_m, rng_seed):
        rng = np.random.default_rng(rng_seed)
        Xtr = Xs[:, tr_m].T; ytr = y[tr_m]
        if Xtr.shape[0] > SUBSAMPLE:
            idx = rng.choice(Xtr.shape[0], size=SUBSAMPLE, replace=False)
            Xtr = Xtr[idx]; ytr = ytr[idx]
        model = RandomForestClassifier(**SMALL_RF).fit(Xtr, ytr)
        Xte = Xs[:, te_m].T; yte = y[te_m]
        yp  = model.predict(Xte)
        cm  = confusion_matrix(yte, yp, NUM_CLASSES)
        return overall_accuracy(cm), macro_f1(cm), len(yte)

    acc_sp, f1_sp, n_sp = _fit_eval(train_m, test_m, CFG.seed)
    tr_rand, va_rand, te_rand = random_pixel_split(mask, CFG.seed)
    acc_rd, f1_rd, n_rd = _fit_eval(tr_rand, te_rand, CFG.seed)
    analysis["split_sensitivity"] = {
        "spatial_block": {"test_accuracy": acc_sp, "macro_f1": f1_sp, "n_test": n_sp,
                          "block_size": CFG.block_size},
        "random_pixel":  {"test_accuracy": acc_rd, "macro_f1": f1_rd, "n_test": n_rd},
        "delta_accuracy": float(acc_rd - acc_sp),
        "delta_macro_f1": float(f1_rd - f1_sp),
    }
    log.info("  spatial-block: acc=%.3f  macroF1=%.3f", acc_sp, f1_sp)
    log.info("  random-pixel : acc=%.3f  macroF1=%.3f", acc_rd, f1_rd)
    log.info("  Δacc = %.3f  Δmacro-F1 = %.3f (random – spatial)",
             acc_rd - acc_sp, f1_rd - f1_sp)

    # ---- E. Permutation feature importance on RF -------------------------
    from sklearn.inspection import permutation_importance
    log.info("E. Permutation feature importance on RF (test set) ...")
    PERM_N = min(50_000, X_test.shape[0])
    idx_perm = np.random.default_rng(CFG.seed).choice(X_test.shape[0], size=PERM_N, replace=False)
    pim = permutation_importance(rf, X_test[idx_perm], y_test[idx_perm],
                                 n_repeats=args.perm_n_repeats,
                                 random_state=CFG.seed, n_jobs=-1)
    analysis["feature_importance"] = {
        "rf_impurity": {feature_names[i]: float(v) for i, v in enumerate(rf.feature_importances_)},
        "rf_permutation_mean": {feature_names[i]: float(pim.importances_mean[i])
                                for i in range(len(feature_names))},
        "rf_permutation_std":  {feature_names[i]: float(pim.importances_std[i])
                                for i in range(len(feature_names))},
        "n_samples_permutation": PERM_N,
        "n_repeats":             args.perm_n_repeats,
    }

    # ---- F. Mutual information per feature -------------------------------
    from sklearn.feature_selection import mutual_info_classif
    log.info("F. Mutual information (subsample %d) ...", args.mi_subsample)
    n_mi = min(args.mi_subsample, X_train.shape[0])
    idx_mi = np.random.default_rng(CFG.seed).choice(X_train.shape[0], size=n_mi, replace=False)
    mi = mutual_info_classif(X_train[idx_mi], y_train[idx_mi],
                             discrete_features=False,
                             random_state=CFG.seed)
    analysis["mutual_information"] = {
        feature_names[i]: float(mi[i]) for i in range(len(feature_names))
    }

    # ---- G. Calibration — RF top-class reliability diagram ---------------
    log.info("G. RF calibration ...")
    probs_rf = rf.predict_proba(X_test)
    ece_val, mc, ma, ct = ece(probs_rf, y_pred_rf, y_test, bins=10)
    analysis["calibration_rf"] = {
        "expected_calibration_error": float(ece_val),
        "bins_mean_confidence": mc.tolist(),
        "bins_mean_accuracy":   ma.tolist(),
        "bins_count":           ct.tolist(),
    }
    fig, ax = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ok = ct > 0
    ax.plot(mc[ok], ma[ok], "o-", color="steelblue", label=f"RF (ECE={ece_val:.3f})")
    ax.set_xlabel("mean predicted top-class confidence")
    ax.set_ylabel("mean empirical accuracy")
    ax.set_title("Reliability diagram — Random Forest (test set)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend()
    fig.savefig(CFG.figures / "calibration_rf.png", dpi=140); plt.close(fig)

    # ---- H. Spatial error maps -------------------------------------------
    log.info("H. Spatial error maps ...")
    err_rf_map = np.full(mask.shape, np.nan)
    err_un_map = np.full(mask.shape, np.nan)
    err_rf_map[test_m] = (y[test_m] != y_pred_rf).astype(float)
    err_un_map[test_m] = (y[test_m] != y_pred_un).astype(float)

    lat_min, lat_max, lon_min, lon_max = cube["bbox"]
    ext = [lon_min, lon_max, lat_min, lat_max]
    geo_aspect = 1.0 / np.cos(np.deg2rad(0.5 * (lat_min + lat_max)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    for ax, emap, title in [(axes[0], err_rf_map, "RF errors on test blocks"),
                            (axes[1], err_un_map, "U-Net errors on test blocks")]:
        ax.imshow(emap, cmap=plt.get_cmap("RdGy_r"), vmin=0, vmax=1,
                  extent=ext, origin="lower", aspect=geo_aspect, interpolation="nearest")
        n_err = int(np.nansum(emap)); n_tot = int(test_m.sum())
        ax.set_title(f"{title}\n{n_err:,} / {n_tot:,} wrong ({n_err/n_tot:.1%})")
        ax.set_xlabel("lon"); ax.set_ylabel("lat")
    fig.savefig(CFG.figures / "spatial_error_maps.png", dpi=140); plt.close(fig)

    analysis["spatial_errors"] = {
        "rf_error_rate":   float(np.nanmean(err_rf_map)),
        "unet_error_rate": float(np.nanmean(err_un_map)),
    }

    # ---- I. Block-size sensitivity ---------------------------------------
    log.info("I. Block-size sensitivity sweep ...")
    from dataclasses import replace
    sweep = {}
    for bs in (16, 32, 64, 128, 256):
        cfg_bs = replace(CFG, block_size=bs)
        tr_m, _, te_m = spatial_block_split(mask, cfg=cfg_bs)
        acc, f1_, _ = _fit_eval(tr_m, te_m, CFG.seed + bs)
        sweep[bs] = {"n_test": int(te_m.sum()), "accuracy": acc, "macro_f1": f1_}
        log.info("  block_size=%4d  n_test=%d  acc=%.3f  F1=%.3f", bs, int(te_m.sum()), acc, f1_)
    analysis["block_size_sensitivity"] = sweep

    bs_vals = sorted(sweep.keys())
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    ax.plot(bs_vals, [sweep[b]["accuracy"] for b in bs_vals], "o-", label="test accuracy")
    ax.plot(bs_vals, [sweep[b]["macro_f1"]  for b in bs_vals], "s-", label="macro-F1")
    ax.axhline(acc_rd, color="grey", ls="--", label="random-pixel upper bound")
    ax.set_xscale("log")
    ax.set_xlabel("spatial block size (pixels, log scale)")
    ax.set_ylabel("held-out metric")
    ax.set_title("Sensitivity to spatial-block size (fresh small RF)")
    ax.legend()
    fig.savefig(CFG.figures / "block_size_sensitivity.png", dpi=140); plt.close(fig)

    # ---- J. Learning curve on RF ----------------------------------------
    log.info("J. Learning curve ...")
    lc_sizes = [10_000, 30_000, 100_000, 200_000, 300_000]
    lc_out: List[Tuple[int, float, float]] = []
    rng_lc = np.random.default_rng(CFG.seed)
    for n_tr in lc_sizes:
        if X_train.shape[0] < n_tr:
            break
        idx = rng_lc.choice(X_train.shape[0], size=n_tr, replace=False)
        m = RandomForestClassifier(**SMALL_RF).fit(X_train[idx], y_train[idx])
        yp = m.predict(X_test)
        cm = confusion_matrix(y_test, yp, NUM_CLASSES)
        lc_out.append((n_tr, overall_accuracy(cm), macro_f1(cm)))
        log.info("  n_train=%6d  acc=%.3f  F1=%.3f", n_tr, lc_out[-1][1], lc_out[-1][2])
    analysis["learning_curve_rf"] = [
        {"n_train": n, "accuracy": a, "macro_f1": f} for (n, a, f) in lc_out
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    ns = [x[0] for x in lc_out]
    ax.plot(ns, [x[1] for x in lc_out], "o-", label="test accuracy")
    ax.plot(ns, [x[2] for x in lc_out], "s-", label="macro-F1")
    ax.set_xlabel("number of training pixels")
    ax.set_ylabel("held-out metric")
    ax.set_title("Random-Forest learning curve (spatial-block test set)")
    ax.set_xscale("log"); ax.legend()
    fig.savefig(CFG.figures / "learning_curve.png", dpi=140); plt.close(fig)

    # ---- K. Inference throughput ----------------------------------------
    log.info("K. Inference throughput ...")
    throughput = {}
    N_BENCH = min(200_000, X_test.shape[0])
    Xb = X_test[:N_BENCH]
    t0 = time.perf_counter(); _ = rf.predict(Xb); dt = time.perf_counter() - t0
    throughput["random_forest_pix_per_s"] = float(N_BENCH / dt)
    t0 = time.perf_counter(); _ = hgb.predict(Xb); dt = time.perf_counter() - t0
    throughput["hist_gradient_boosting_pix_per_s"] = float(N_BENCH / dt)
    # U-Net: measure one full tile-prediction pass per call size (128×128 tile)
    one_tile = torch.from_numpy(Xs[:, :CFG.patch_size, :CFG.patch_size]
                                 .astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        _ = unet(one_tile)           # warm up
        t0 = time.perf_counter()
        for _ in range(20):
            _ = unet(one_tile)
        dt = (time.perf_counter() - t0) / 20
    throughput["unet_pix_per_s"] = float((CFG.patch_size ** 2) / dt)
    analysis["inference_throughput"] = throughput
    log.info("  RF=%.0f  HGB=%.0f  U-Net=%.0f  pixels/s",
             throughput["random_forest_pix_per_s"],
             throughput["hist_gradient_boosting_pix_per_s"],
             throughput["unet_pix_per_s"])

    # ---- additional summary figures --------------------------------------
    # Feature-importance bar chart (RF permutation)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    perms = [(n, analysis["feature_importance"]["rf_permutation_mean"][n],
              analysis["feature_importance"]["rf_permutation_std"][n])
             for n in feature_names]
    perms.sort(key=lambda t: t[1], reverse=True)
    xs = np.arange(len(perms))
    means = [p[1] for p in perms]; stds = [p[2] for p in perms]
    ax.bar(xs, means, yerr=stds, color="seagreen", capsize=3)
    ax.set_xticks(xs); ax.set_xticklabels([p[0] for p in perms], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("permutation Δ accuracy")
    ax.set_title("Random-Forest permutation feature importance (test set)")
    fig.savefig(CFG.figures / "feature_importance.png", dpi=140); plt.close(fig)

    # Mutual-information bar chart
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    mi_items = sorted(analysis["mutual_information"].items(), key=lambda kv: kv[1], reverse=True)
    xs = np.arange(len(mi_items))
    ax.bar(xs, [v for _, v in mi_items], color="steelblue")
    ax.set_xticks(xs); ax.set_xticklabels([k for k, _ in mi_items], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("mutual information (nats)")
    ax.set_title("Mutual information between each feature and the PFT target")
    fig.savefig(CFG.figures / "mutual_information.png", dpi=140); plt.close(fig)

    # Per-class F1 comparison across models
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    w = 0.26
    xs = np.arange(len(present))
    for i, (name, mdl) in enumerate(models_block.items()):
        f1s = [mdl["per_class"][c]["f1"] if mdl["per_class"][c]["f1"] is not None else 0.0
               for c in present]
        ax.bar(xs + (i - 1) * w, f1s, w, label=name)
    ax.set_xticks(xs); ax.set_xticklabels([str(c) for c in present])
    ax.set_xlabel("PFT class id"); ax.set_ylabel("F1")
    ax.set_title("Per-class F1 across models (held-out spatial-block test set)")
    ax.legend()
    fig.savefig(CFG.figures / "per_class_f1_comparison.png", dpi=140); plt.close(fig)

    # ---- Write analysis JSON ---------------------------------------------
    CFG.reports_dir.mkdir(parents=True, exist_ok=True)
    with open(CFG.reports_dir / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, sort_keys=False)
    log.info("Wrote %s", CFG.reports_dir / "analysis.json")


if __name__ == "__main__":
    main()
