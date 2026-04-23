"""Feature imputation, standardisation, and spatial block splits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .config import Config, CFG


@dataclass
class ChannelScaler:
    """Per-channel median-impute + z-score, fit on train pixels only."""
    median: np.ndarray   # (C,)
    mean:   np.ndarray   # (C,)
    std:    np.ndarray   # (C,)

    @classmethod
    def fit(cls, X: np.ndarray, fit_mask: np.ndarray) -> "ChannelScaler":
        # X: (C, H, W); fit_mask: (H, W) bool for training pixels.
        C = X.shape[0]
        median = np.zeros(C, dtype=np.float32)
        mean   = np.zeros(C, dtype=np.float32)
        std    = np.ones(C,  dtype=np.float32)
        for c in range(C):
            vals = X[c][fit_mask]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            median[c] = np.nanmedian(vals)
            mean[c]   = np.nanmean(vals)
            sd = np.nanstd(vals)
            std[c] = float(sd) if sd > 1e-6 else 1.0
        return cls(median=median, mean=mean, std=std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy()
        C = X.shape[0]
        for c in range(C):
            arr = X[c]
            arr = np.where(np.isfinite(arr), arr, self.median[c])
            arr = (arr - self.mean[c]) / self.std[c]
            X[c] = arr
        return X.astype(np.float32, copy=False)


def _block_ids(H: int, W: int, block: int) -> np.ndarray:
    """Give every pixel an integer id identifying its `block × block` tile."""
    rows = np.arange(H) // block
    cols = np.arange(W) // block
    nrows = rows.max() + 1
    ncols = cols.max() + 1
    ii, jj = np.meshgrid(rows, cols, indexing="ij")
    return (ii * ncols + jj).astype(np.int64), int(nrows * ncols)


def spatial_block_split(
    mask: np.ndarray,
    *,
    cfg: Config = CFG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return three disjoint (H, W) bool masks: train, val, test.

    Pixels are grouped into `cfg.block_size × cfg.block_size` tiles; each tile
    is assigned to one of the three splits using a seeded permutation with
    proportions (cfg.split_train, cfg.split_val, cfg.split_test). Only land
    pixels (where `mask` is True) are populated in the output masks.
    """
    rng = np.random.default_rng(cfg.seed)
    H, W = mask.shape
    block_id, n_blocks = _block_ids(H, W, cfg.block_size)

    perm = rng.permutation(n_blocks)
    n_train = int(round(cfg.split_train * n_blocks))
    n_val   = int(round(cfg.split_val   * n_blocks))
    train_blocks = set(perm[:n_train].tolist())
    val_blocks   = set(perm[n_train:n_train + n_val].tolist())
    # rest -> test

    # Vectorise membership lookup via a lookup table.
    lookup = np.zeros(n_blocks, dtype=np.int8)   # 0=test, 1=train, 2=val
    for b in train_blocks:
        lookup[b] = 1
    for b in val_blocks:
        lookup[b] = 2
    assignment = lookup[block_id]

    train_mask = (assignment == 1) & mask
    val_mask   = (assignment == 2) & mask
    test_mask  = (assignment == 0) & mask
    return train_mask, val_mask, test_mask
