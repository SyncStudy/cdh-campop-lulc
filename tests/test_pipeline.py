"""Pytest-style unit tests for the core pipeline.

Runs in a few seconds with no external data — tests use synthetic cubes.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.config import CFG, NUM_CLASSES
from src.models import UNet
from src.preprocessing import ChannelScaler, spatial_block_split
from src.utils import confusion_matrix, macro_f1, overall_accuracy, per_class_iou


def _synth_cube(C=4, H=128, W=96, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(C, H, W)).astype(np.float32)
    X[0, :10, :10] = np.nan                      # inject NaNs → imputation test
    y_full = rng.integers(0, n_classes, size=(H, W)).astype(np.int64)
    mask = rng.random((H, W)) > 0.2
    y = np.where(mask, y_full, -1)
    return X, y, mask


def test_scaler_fits_and_transforms():
    X, _, mask = _synth_cube()
    scaler = ChannelScaler.fit(X, mask)
    Xs = scaler.transform(X)
    assert Xs.shape == X.shape
    assert np.all(np.isfinite(Xs)), "Transform must yield finite values (NaNs imputed)."
    # On the fit mask, per-channel mean should be near 0 and std near 1
    for c in range(X.shape[0]):
        vals = Xs[c][mask]
        assert abs(vals.mean()) < 1e-1, f"channel {c} mean {vals.mean():.3f} not centred"
        assert abs(vals.std() - 1.0) < 2e-1, f"channel {c} std {vals.std():.3f} not ≈1"


def test_spatial_block_split_is_disjoint_and_respects_mask():
    X, y, mask = _synth_cube(H=192, W=192)
    cfg = replace(CFG, block_size=32)
    tr, va, te = spatial_block_split(mask, cfg=cfg)
    # Disjoint
    assert not (tr & va).any()
    assert not (tr & te).any()
    assert not (va & te).any()
    # Union covers all land pixels
    assert np.array_equal(tr | va | te, mask)
    # Rough proportions
    tot = mask.sum()
    assert 0.55 < tr.sum() / tot < 0.85
    assert 0.05 < va.sum() / tot < 0.25
    assert 0.05 < te.sum() / tot < 0.25


def test_spatial_block_split_is_deterministic():
    _, y, mask = _synth_cube(H=160, W=160)
    tr1, _, _ = spatial_block_split(mask, cfg=CFG)
    tr2, _, _ = spatial_block_split(mask, cfg=CFG)
    assert np.array_equal(tr1, tr2)


def test_unet_preserves_spatial_shape():
    C = 6
    model = UNet(in_channels=C, num_classes=NUM_CLASSES, base=8)
    x = torch.randn(2, C, 128, 96)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, NUM_CLASSES, 128, 96)


@pytest.mark.parametrize("H,W", [(64, 64), (128, 160)])
def test_unet_handles_variable_sizes(H, W):
    model = UNet(in_channels=3, num_classes=4, base=4)
    x = torch.randn(1, 3, H, W)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 4, H, W)


def test_confusion_matrix_metrics_consistent():
    y_true = np.array([0, 0, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 2, 0])
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm.shape == (3, 3)
    assert cm.sum() == len(y_true)
    # Accuracy = 5/7
    assert abs(overall_accuracy(cm) - 5 / 7) < 1e-9
    iou = per_class_iou(cm)
    # Class 1: TP=2, FP=1 (from class 0), FN=0 → IoU = 2 / 3
    assert abs(iou[1] - 2 / 3) < 1e-9
    assert 0.0 < macro_f1(cm) <= 1.0
