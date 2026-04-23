"""Stage 04 — train a U-Net for per-pixel PFT segmentation.

Saves:
    outputs/models/unet.pt
    outputs/reports/unet_train_log.json
    outputs/figures/unet_training_curves.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG, NUM_CLASSES
from src.data_loader import load_cube
from src.models import UNet
from src.preprocessing import ChannelScaler, spatial_block_split
from src.utils import (confusion_matrix, get_logger, macro_f1, overall_accuracy,
                       per_class_iou, set_seed)


class PatchDataset(Dataset):
    """Yield (patch, label_patch) tensors from the global feature cube.

    Only patches whose centre lies in `center_mask` are enumerated. Labels
    outside `valid_mask` are set to `-1` so cross-entropy with
    `ignore_index=-1` skips them.

    If `augment=True`, random horizontal/vertical flip and 90° rotations are
    applied consistently to both the feature patch and its label patch — a
    form-preserving augmentation that is safe for geospatial rasters when
    the absolute lat/lon direction is not itself a feature (aspect is
    already decomposed into sin/cos, so flipping flips it correctly).
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, valid_mask: np.ndarray,
                 center_mask: np.ndarray, patch: int, augment: bool = False):
        self.X = X                            # (C, H, W) float32 scaled
        self.y = y                            # (H, W) int64 in [-1, NUM_CLASSES-1]
        self.valid_mask = valid_mask          # (H, W) bool
        self.patch = int(patch)
        self.augment = bool(augment)
        self._rng = np.random.default_rng()
        # Exhaustive tile grid (no random overlap) — every (pi, pj) produces
        # one patch covering rows[pi*patch : (pi+1)*patch] etc. A patch is
        # kept if at least one labelled pixel of this split lies inside it.
        H, W = y.shape
        self.coords: List[Tuple[int, int]] = []
        for r0 in range(0, H, self.patch):
            for c0 in range(0, W, self.patch):
                r1 = min(r0 + self.patch, H); c1 = min(c0 + self.patch, W)
                if center_mask[r0:r1, c0:c1].any():
                    self.coords.append((r0, c0))

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int):
        r0, c0 = self.coords[idx]
        p = self.patch
        H, W = self.y.shape

        x = np.zeros((self.X.shape[0], p, p), dtype=np.float32)
        lab = -np.ones((p, p), dtype=np.int64)          # -1 = ignore

        r1 = min(r0 + p, H); c1 = min(c0 + p, W)
        rows = r1 - r0; cols = c1 - c0
        x[:, :rows, :cols] = self.X[:, r0:r1, c0:c1]
        sub_y = self.y[r0:r1, c0:c1]
        sub_v = self.valid_mask[r0:r1, c0:c1]
        lab_sub = np.where(sub_v, sub_y, -1)
        lab[:rows, :cols] = lab_sub

        if self.augment:
            if self._rng.random() < 0.5:
                x = x[:, :, ::-1].copy(); lab = lab[:, ::-1].copy()
            if self._rng.random() < 0.5:
                x = x[:, ::-1, :].copy(); lab = lab[::-1, :].copy()
            k = int(self._rng.integers(0, 4))
            if k:
                x = np.rot90(x, k=k, axes=(1, 2)).copy()
                lab = np.rot90(lab, k=k, axes=(0, 1)).copy()

        return torch.from_numpy(x), torch.from_numpy(lab)


def iterate_val(model, loader, device) -> Tuple[float, np.ndarray]:
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-1)
    total_loss = 0.0
    n_batches = 0
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, lab in loader:
            x = x.to(device); lab = lab.to(device)
            logits = model(x)
            loss = loss_fn(logits, lab)
            total_loss += float(loss.item()); n_batches += 1
            pred = logits.argmax(dim=1).cpu().numpy()
            cm += confusion_matrix(lab.cpu().numpy().ravel(),
                                   pred.ravel(), NUM_CLASSES)
    return total_loss / max(n_batches, 1), cm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, default=CFG.cube_npz)
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--lr", type=float, default=CFG.lr)
    parser.add_argument("--patch", type=int, default=CFG.patch_size)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    log = get_logger("04_train_cnn")
    set_seed(CFG.seed)
    cube = load_cube(args.cube)
    X = cube["X"]; y = cube["y"]; mask = cube["mask"]

    train_m, val_m, test_m = spatial_block_split(mask, cfg=CFG)
    scaler = ChannelScaler.fit(X, train_m)
    Xs = scaler.transform(X)

    train_ds = PatchDataset(Xs, y, valid_mask=train_m, center_mask=train_m,
                            patch=args.patch, augment=True)
    val_ds   = PatchDataset(Xs, y, valid_mask=val_m,   center_mask=val_m,
                            patch=args.patch, augment=False)
    log.info("Train patches=%d  Val patches=%d", len(train_ds), len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=CFG.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=CFG.num_workers)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log.info("Training on device=%s", device)

    model = UNet(in_channels=X.shape[0], num_classes=NUM_CLASSES, base=CFG.base_channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=CFG.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-1)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_iou": []}
    best_val = float("inf")
    CFG.models_dir.mkdir(parents=True, exist_ok=True)
    CFG.reports_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0; n = 0
        for x, lab in train_loader:
            x = x.to(device); lab = lab.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, lab)
            loss.backward()
            opt.step()
            total += float(loss.item()); n += 1
        tr = total / max(n, 1)
        sched.step()
        vl, cm = iterate_val(model, val_loader, device)
        acc = overall_accuracy(cm); mIoU = float(np.nanmean(per_class_iou(cm)))
        history["train_loss"].append(tr); history["val_loss"].append(vl)
        history["val_acc"].append(acc);   history["val_macro_iou"].append(mIoU)
        log.info("epoch %2d  train=%.3f  val=%.3f  acc=%.3f  mIoU=%.3f",
                 ep, tr, vl, acc, mIoU)
        if vl < best_val:
            best_val = vl
            torch.save({"state_dict": model.state_dict(),
                        "feature_names": cube["feature_names"],
                        "scaler": {"median": scaler.median, "mean": scaler.mean, "std": scaler.std},
                        "in_channels": X.shape[0],
                        "num_classes": NUM_CLASSES,
                        "base": CFG.base_channels,
                        }, CFG.models_dir / "unet.pt")
            log.info("  → new best; checkpoint saved.")

    with open(CFG.reports_dir / "unet_train_log.json", "w") as f:
        json.dump({"history": history, "best_val_loss": best_val,
                   "epochs_run": args.epochs}, f, indent=2)

    # ---- training-curve plot ---------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"],   label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cross-entropy"); ax[0].legend()
    ax[0].set_title("U-Net loss")
    ax[1].plot(history["val_acc"],       label="val acc")
    ax[1].plot(history["val_macro_iou"], label="val mIoU")
    ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].set_title("U-Net val metrics")
    fig.savefig(CFG.figures / "unet_training_curves.png", dpi=140)
    plt.close(fig)
    log.info("Training complete, best val loss=%.3f", best_val)


if __name__ == "__main__":
    main()
